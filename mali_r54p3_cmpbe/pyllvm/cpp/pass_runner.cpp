#include "mir_bridge.h"
#include "pyllvm_c_api.h"
#include "valhall_target.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/CodeGen/ScheduleDAGMutation.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/InitializePasses.h"
#include "llvm/PassRegistry.h"
#include "llvm/Support/Signals.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using namespace llvm;

namespace pyllvm {

namespace {

void ensureLLVMPassesInitialized() {
  static std::once_flag once;
  std::call_once(once, []() {
    llvm::sys::PrintStackTraceOnErrorSignal("pyllvm");
    PassRegistry &PR = *PassRegistry::getPassRegistry();
    initializeCore(PR);
    initializeCodeGen(PR);
    initializeMachineDominatorTreePass(PR);
    initializeMachineLoopInfoPass(PR);
    initializeSlotIndexesPass(PR);
    initializeLiveIntervalsPass(PR);
    initializeAAResultsWrapperPassPass(PR);
  });
}

char *dupString(const std::string &s) {
  char *p = static_cast<char *>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

void setErr(char **err_out, const std::string &msg) {
  if (err_out) *err_out = dupString(msg);
}

// ============================================================================
// Valhall DAG Mutations (matching libGLES_mali.so createValhallMachineScheduler)
// ============================================================================

// Clusters COPY instructions that feed/drain physical registers (calling conv)
// matching ValhallCallConvClusterDAGMutation (0x1f81110).
class ValhallCallConvClusterDAGMutation final : public ScheduleDAGMutation {
public:
  void apply(ScheduleDAGInstrs *DAG) override {
    SmallVector<std::pair<SUnit *, SUnit *>, 8> Edges;
    for (SUnit &SU : DAG->SUnits) {
      MachineInstr *MI = SU.getInstr();
      if (!MI || !MI->isCopy()) continue;
      if (MI->getNumOperands() < 2) continue;
      const MachineOperand &Dst = MI->getOperand(0);
      if (!Dst.isReg() || !Dst.getReg().isPhysical()) continue;
      // Add weak cluster edges from predecessors of physreg COPYs
      for (const SDep &Pred : SU.Preds) {
        if (Pred.getKind() == SDep::Data && Pred.getSUnit()) {
          Edges.push_back({Pred.getSUnit(), &SU});
        }
      }
    }
    for (auto &E : Edges) {
      if (!DAG->IsReachable(E.first, E.second) &&
          !DAG->IsReachable(E.second, E.first)) {
        E.second->addPred(SDep(E.first, SDep::Cluster));
      }
    }
  }
};

// ============================================================================
// ValhallPreRASchedulingStrategy (subclasses llvm::GenericScheduler)
// Mirrors ValhallPreRASchedulingStrategy::customTryCandidate (0x1fa0290)
// and MaliPreRASchedulingStrategy::checkEarly (0x1fa05d0).
// ============================================================================

class ValhallPreRASchedulingStrategy final : public GenericScheduler {
public:
  ValhallPreRASchedulingStrategy(const MachineSchedContext *C,
                                 const ValhallInstrInfo *TII,
                                 const ValhallRegisterInfo *TRI,
                                 uint32_t shader_stage,
                                 bool enable_tex_early)
      : GenericScheduler(C),
        VTII_(TII),
        VTRI_(TRI),
        ShaderStage_(shader_stage),
        EnableTexEarly_(enable_tex_early) {}

  void initPolicy(MachineBasicBlock::iterator Begin,
                  MachineBasicBlock::iterator End,
                  unsigned NumRegionInstrs) override {
    RegionPolicy.ShouldTrackPressure = true;
    RegionPolicy.ShouldTrackLaneMasks = true;
    RegionPolicy.OnlyTopDown = false;
    RegionPolicy.OnlyBottomUp = true;
  }

  void initialize(ScheduleDAGMI *dag) override {
    GenericScheduler::initialize(dag);
  }

protected:
  bool isCheckEarly(const SUnit *SU) const {
    if (!SU || !SU->getInstr()) return false;
    const auto *m = VTII_->getOpcodeMeta(SU->getInstr()->getOpcode());
    if (!m) return false;
    if (m->flags & (PYLLVM_OPF_CHECK_EARLY | PYLLVM_OPF_DISCARD)) return true;
    if (EnableTexEarly_ && (m->flags & PYLLVM_OPF_TEX_EARLY)) return true;
    return false;
  }

  bool tryCandidate(SchedCandidate &Cand,
                    SchedCandidate &TryCand,
                    SchedBoundary *Zone) const override {
    // Initialize the candidate if needed (same as GenericScheduler).
    if (!Cand.isValid()) {
      TryCand.Reason = NodeOrder;
      return true;
    }

    // Step 1: MaliPreRASchedulingStrategy::checkEarly (0x1fa05d0)
    // Prefer DISCARD / FAU_STORE (and ATEST / ZS_EMIT when EnableTexEarly)
    // when scheduling top-down (or defer bottom-up).
    bool try_early = isCheckEarly(TryCand.SU);
    bool cand_early = isCheckEarly(Cand.SU);
    if (try_early != cand_early) {
      if (Zone && Zone->isTop()) {
        if (try_early) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }
    }

    // Step 2: Low-RP Depth override (0x1fa0290)
    // When tracking pressure, if CriticalMax increases pressure AND current
    // pressure <= 40% of PSet 0 limit, break by smaller SU->getDepth().
    if (Zone && DAG->isTrackingPressure() && Cand.RPDelta.CriticalMax.isValid()) {
      unsigned pset_id = Cand.RPDelta.CriticalMax.getPSet();
      unsigned limit = VTRI_->getRegPressureSetLimit(DAG->MF, pset_id);
      const auto &curr_p = Zone->isTop()
                               ? DAG->getTopRPTracker().getRegSetPressureAtPos()
                               : DAG->getBotRPTracker().getRegSetPressureAtPos();
      unsigned curr_val = (pset_id < curr_p.size()) ? curr_p[pset_id] : 0;
      if (static_cast<float>(curr_val) <= 0.4f * static_cast<float>(limit) &&
          Cand.RPDelta.CriticalMax.getUnitInc() > 0) {
        if (TryCand.SU->getDepth() != Cand.SU->getDepth()) {
          if (TryCand.SU->getDepth() < Cand.SU->getDepth()) {
            TryCand.Reason = TopDepthReduce;
            return true;
          }
          return false;
        }
      }
    }

    // Step 3: Fall through to stock upstream LLVM 15 GenericScheduler::tryCandidate!
    return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
  }

private:
  const ValhallInstrInfo *VTII_;
  const ValhallRegisterInfo *VTRI_;
  uint32_t ShaderStage_;
  bool EnableTexEarly_;
};

// ============================================================================
// Helper: compute per-block max GP16Regs pressure via real RegPressureTracker
// ============================================================================

uint32_t computeBlockMaxGP16Pressure(const MachineBasicBlock &MBB,
                                     const LiveIntervals &LIS,
                                     const RegisterClassInfo &RCI) {
  if (MBB.empty()) return 0;
  IntervalPressure RP;
  RegPressureTracker Tracker(RP);
  Tracker.init(MBB.getParent(), &RCI, &LIS, &MBB, MBB.end(),
               /*TrackLaneMasks=*/true, /*TrackUntiedDefs=*/true);
  for (auto I = MBB.end(), B = MBB.begin(); I != B;) {
    --I;
    if (I->isDebugInstr()) continue;
    Tracker.recede();
  }
  Tracker.closeTop();
  return RP.MaxSetPressure.empty() ? 0u : RP.MaxSetPressure[0];
}

// ============================================================================
// Pass pipeline wrapper passes
// ============================================================================

enum class RunMode {
  RoundTrip,
  LiveIntervalsOnly,
  MachineScheduler,
};

struct PassSharedState {
  const PyLLVMFunction *fn = nullptr;
  ValhallTargetMachine *TM = nullptr;
  RunMode mode = RunMode::RoundTrip;

  BuiltMFMapping mapping;
  PyLLVMStatus status = PYLLVM_OK;
  std::string err_msg;

  PyLLVMSchedResult *sched_out = nullptr;
  PyLLVMLiveInfoResult *live_out = nullptr;
};

class PyLLVMPopulatePass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;

  explicit PyLLVMPopulatePass(PassSharedState *S = nullptr)
      : MachineFunctionPass(ID), State(S) {}

  StringRef getPassName() const override { return "PyLLVM Populate MF"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    State->status = buildMachineFunction(*State->fn, *State->TM, MF,
                                         State->mapping, State->err_msg);
    return true;
  }
};
char PyLLVMPopulatePass::ID = 0;

class PyLLVMExecutePass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;

  explicit PyLLVMExecutePass(PassSharedState *S = nullptr)
      : MachineFunctionPass(ID), State(S) {}

  StringRef getPassName() const override { return "PyLLVM Execute Pass"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    if (State && State->mode != RunMode::RoundTrip) {
      AU.addRequired<MachineDominatorTree>();
      AU.addRequired<MachineLoopInfo>();
      AU.addRequired<SlotIndexes>();
      AU.addRequired<LiveIntervals>();
    }
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (State->status != PYLLVM_OK) return false;

    if (State->mode == RunMode::RoundTrip) {
      std::vector<uint32_t> rp(MF.size(), 0u);
      State->status = exportSchedResult(*State->fn, MF, State->mapping, rp,
                                        *State->sched_out, State->err_msg);
      return false;
    }

    auto &LIS = getAnalysis<LiveIntervals>();
    auto &MDT = getAnalysis<MachineDominatorTree>();
    auto &MLI = getAnalysis<MachineLoopInfo>();

    RegisterClassInfo RCI;
    RCI.runOnMachineFunction(MF);

    if (State->mode == RunMode::LiveIntervalsOnly) {
      auto &out = *State->live_out;
      std::memset(&out, 0, sizeof(out));
      uint32_t nv = State->fn->num_vregs;
      uint32_t nb = static_cast<uint32_t>(MF.size());
      out.num_vregs = nv;
      out.num_blocks = nb;
      out.vregs = static_cast<PyLLVMVRegLiveInfo *>(
          std::calloc(nv ? nv : 1, sizeof(PyLLVMVRegLiveInfo)));
      out.block_max_gp16_pressure = static_cast<uint32_t *>(
          std::calloc(nb ? nb : 1, sizeof(uint32_t)));

      for (uint32_t i = 0; i < nv; ++i) {
        uint32_t mir_id = State->fn->vregs[i].mir_vreg_id;
        out.vregs[i].mir_vreg_id = mir_id;
        auto it = State->mapping.mir_to_llvm_vreg.find(mir_id);
        if (it != State->mapping.mir_to_llvm_vreg.end() &&
            LIS.hasInterval(it->second)) {
          const LiveInterval &LI = LIS.getInterval(it->second);
          out.vregs[i].num_segments = static_cast<uint32_t>(LI.size());
          uint32_t nsub = 0;
          uint64_t combined = 0;
          for (const auto &SR : LI.subranges()) {
            ++nsub;
            combined |= SR.LaneMask.getAsInteger();
          }
          out.vregs[i].num_subranges = nsub;
          out.vregs[i].combined_lane_mask = combined;
          if (!LI.empty()) {
            SlotIndex zero = LIS.getSlotIndexes()->getZeroIndex();
            out.vregs[i].start_slot = static_cast<uint32_t>(zero.distance(LI.beginIndex()));
            out.vregs[i].end_slot = static_cast<uint32_t>(zero.distance(LI.endIndex()));
          }
        }
      }

      uint32_t bi = 0;
      for (const MachineBasicBlock &MBB : MF) {
        out.block_max_gp16_pressure[bi++] =
            computeBlockMaxGP16Pressure(MBB, LIS, RCI);
      }
      return false;
    }

    // RunMode::MachineScheduler: Real upstream ScheduleDAGMILive +
    // ValhallPreRASchedulingStrategy + Valhall DAG mutations!
    MachineSchedContext Ctx;
    Ctx.MF = &MF;
    Ctx.MLI = &MLI;
    Ctx.MDT = &MDT;
    Ctx.LIS = &LIS;
    Ctx.RegClassInfo->runOnMachineFunction(MF);

    const auto &ST = State->TM->getValhallSubtarget();
    const auto *TII = ST.getInstrInfo();
    const auto *TRI = ST.getRegisterInfo();

    auto Strategy = std::make_unique<ValhallPreRASchedulingStrategy>(
        &Ctx, TII, TRI, State->fn->shader_stage,
        State->fn->enable_tex_early != 0);

    ScheduleDAGMILive DAG(&Ctx, std::move(Strategy));
    DAG.addMutation(createCopyConstrainDAGMutation(TII, TRI));
    DAG.addMutation(std::make_unique<ValhallCallConvClusterDAGMutation>());

    std::vector<uint32_t> block_max_rp;
    block_max_rp.reserve(MF.size());

    for (MachineBasicBlock &MBB : MF) {
      if (MBB.empty()) {
        block_max_rp.push_back(0u);
        continue;
      }

      DAG.startBlock(&MBB);
      uint32_t max_rp = 0;

      // Mirror upstream MachineSchedulerBase::scheduleRegions
      MachineBasicBlock::iterator RegionEnd = MBB.end();
      while (RegionEnd != MBB.begin()) {
        // Skip trailing scheduling boundaries (terminators/barriers/debug)
        auto I = RegionEnd;
        while (I != MBB.begin()) {
          --I;
          if (!I->isDebugInstr() && !TII->isSchedulingBoundary(*I, &MBB, MF)) {
            ++I;
            break;
          }
          RegionEnd = I;
        }
        if (RegionEnd == MBB.begin()) break;

        // Walk backward to find the start of this scheduling region
        MachineBasicBlock::iterator RegionBegin = RegionEnd;
        unsigned NumRegionInstrs = 0;
        while (RegionBegin != MBB.begin()) {
          --RegionBegin;
          if (TII->isSchedulingBoundary(*RegionBegin, &MBB, MF)) {
            ++RegionBegin;
            break;
          }
          if (!RegionBegin->isDebugInstr()) ++NumRegionInstrs;
        }

        if (NumRegionInstrs > 1) {
          DAG.enterRegion(&MBB, RegionBegin, RegionEnd, NumRegionInstrs);
          DAG.schedule();
          const auto &RP = DAG.getRegPressure();
          if (!RP.MaxSetPressure.empty()) {
            max_rp = std::max(max_rp, RP.MaxSetPressure[0]);
          }
          DAG.exitRegion();
        }
        RegionEnd = RegionBegin;
      }

      DAG.finishBlock();
      if (max_rp == 0) {
        max_rp = computeBlockMaxGP16Pressure(MBB, LIS, RCI);
      }
      block_max_rp.push_back(max_rp);
    }

    State->status = exportSchedResult(*State->fn, MF, State->mapping,
                                      block_max_rp, *State->sched_out,
                                      State->err_msg);
    return true;
  }
};
char PyLLVMExecutePass::ID = 0;

PyLLVMStatus runPipeline(const PyLLVMFunction *fn,
                         RunMode mode,
                         PyLLVMSchedResult *sched_out,
                         PyLLVMLiveInfoResult *live_out,
                         char **err_out) {
  if (!fn) {
    setErr(err_out, "PyLLVMFunction pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  if (fn->num_blocks == 0) {
    if (sched_out) std::memset(sched_out, 0, sizeof(*sched_out));
    if (live_out) std::memset(live_out, 0, sizeof(*live_out));
    return PYLLVM_OK;
  }
  ensureLLVMPassesInitialized();

  LLVMContext Ctx;
  Module Mod("pyllvm_module", Ctx);
  ValhallTargetMachine TM(fn->rp_limit ? fn->rp_limit : 128);
  Mod.setDataLayout(TM.createDataLayout());

  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Ctx), false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage,
                                 fn->name ? fn->name : "shader", &Mod);
  // Add an entry IR block so MachineModuleInfo creates the MachineFunction
  BasicBlock::Create(Ctx, "entry", F);

  PassSharedState State;
  State.fn = fn;
  State.TM = &TM;
  State.mode = mode;
  State.sched_out = sched_out;
  State.live_out = live_out;

  legacy::PassManager PM;
  PM.add(new MachineModuleInfoWrapperPass(&TM));
  PM.add(new PyLLVMPopulatePass(&State));
  PM.add(new PyLLVMExecutePass(&State));
  PM.run(Mod);

  if (State.status != PYLLVM_OK) {
    setErr(err_out, State.err_msg.empty() ? "pyllvm pass execution failed"
                                          : State.err_msg);
  }
  return State.status;
}

}  // namespace
}  // namespace pyllvm

// ============================================================================
// Extern "C" API
// ============================================================================

extern "C" {

uint32_t pyllvm_abi_version(void) { return PYLLVM_ABI_VERSION; }

const char *pyllvm_llvm_version(void) { return LLVM_VERSION_STRING; }

int pyllvm_query_reg_info(const char *reg_class,
                          const char *subreg,
                          uint32_t *out_weight,
                          uint64_t *out_lane_mask,
                          char **err_out) {
  pyllvm::ValhallRegisterInfo TRI;
  const TargetRegisterClass *RC = TRI.lookupRegClass(reg_class);
  if (!RC) {
    pyllvm::setErr(err_out, std::string("Unknown Valhall register class: ") +
                                (reg_class ? reg_class : "<null>"));
    return PYLLVM_ERR_UNKNOWN_REGCLASS;
  }
  unsigned weight = TRI.getRegClassHalfregWeight(RC);
  LaneBitmask mask = RC->getLaneMask();
  if (subreg && subreg[0] != '\0') {
    unsigned sidx = TRI.lookupSubReg(subreg);
    if (sidx == ~0u) {
      pyllvm::setErr(err_out, std::string("Unknown Valhall subregister: ") + subreg);
      return PYLLVM_ERR_UNKNOWN_SUBREG;
    }
    mask = TRI.getSubRegIndexLaneMask(sidx) & RC->getLaneMask();
  }
  if (out_weight) *out_weight = weight;
  if (out_lane_mask) *out_lane_mask = mask.getAsInteger();
  return PYLLVM_OK;
}

int pyllvm_roundtrip_mir(const PyLLVMFunction *fn,
                         PyLLVMSchedResult *out,
                         char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMSchedResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RoundTrip, out, nullptr, err_out);
}

int pyllvm_run_live_intervals(const PyLLVMFunction *fn,
                              PyLLVMLiveInfoResult *out,
                              char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMLiveInfoResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::LiveIntervalsOnly, nullptr,
                             out, err_out);
}

int pyllvm_run_machine_scheduler(const PyLLVMFunction *fn,
                                 PyLLVMSchedResult *out,
                                 char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMSchedResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::MachineScheduler, out,
                             nullptr, err_out);
}

void pyllvm_free_sched_result(PyLLVMSchedResult *res) {
  if (!res) return;
  std::free(res->blocks);
  std::free(res->ordered_orig_indices);
  std::free(res->updated_op_flags);
  std::memset(res, 0, sizeof(*res));
}

void pyllvm_free_live_result(PyLLVMLiveInfoResult *res) {
  if (!res) return;
  std::free(res->vregs);
  std::free(res->block_max_gp16_pressure);
  std::memset(res, 0, sizeof(*res));
}

void pyllvm_free_string(char *s) { std::free(s); }

}  // extern "C"
