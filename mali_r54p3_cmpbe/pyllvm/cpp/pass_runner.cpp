#include "mir_bridge.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "pyllvm_c_api.h"
#include "valhall_ragreedy.h"
#include "valhall_instruction_patcher.h"
#include "valhall_spill_vectorizer.h"
#include "valhall_post_ra_sched.h"
#include "valhall_convergence.h"
#include "mali_fi_elimination.h"
#include "valhall_finalize.h"
#include "valhall_postra_optimize_node.h"
namespace pyllvm {
llvm::MachineFunctionPass *createValhallLegalizeEmptyBlocksPass();
llvm::MachineFunctionPass *createValhallSingleBackEdgePass();
llvm::MachineFunctionPass *createValhallExpandViewportTransformPass();
llvm::MachineFunctionPass *createValhallFixedWaitsPass();
llvm::MachineFunctionPass *createValhallStaticInstrCountPass();
llvm::MachineFunctionPass *createValhallPreAntiDepSchedPass();
}
#include "valhall_target.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/ScopedNoAliasAA.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/CodeGen/ScheduleDAGMutation.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/CodeGen/TargetPassConfig.h"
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
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace llvm;

namespace pyllvm {

namespace {

// Exact Valhall cl::opt defaults extracted from libGLES_mali.so ctor 0x24d2804:
constexpr float kValhallLowRPFactor = 0.4f;          // 0x31697c0
constexpr unsigned kValhallTexRootFactor = 11u;      // 0x3169960
constexpr unsigned kValhallTexRegionSizeLimit = 400u;// 0x3169a30
constexpr unsigned kValhallTexRegLimit = 128u;       // 0x3169b00
constexpr float kValhallTexRPFactor = 3.0f;          // 0x3169ca0
constexpr unsigned kValhallTexSingleLatency = 5u;    // 0x3169d70
constexpr unsigned kValhallLoadLatency = 5u;         // 0x3169e40
constexpr float kValhallClusterRatioThresh = 0.1f;   // 0x314f070

void ensureLLVMPassesInitialized() {
  static std::once_flag once;
  std::call_once(once, []() {
    llvm::sys::PrintStackTraceOnErrorSignal("pyllvm");
    PassRegistry &PR = *PassRegistry::getPassRegistry();
    initializeCore(PR);
    initializeTypeBasedAAWrapperPassPass(PR);
    initializeScopedNoAliasAAWrapperPassPass(PR);
    initializeBasicAAWrapperPassPass(PR);
    initializeAAResultsWrapperPassPass(PR);
    initializeCodeGen(PR);
    initializeMachineDominatorTreePass(PR);
    initializeMachineLoopInfoPass(PR);
    initializeSlotIndexesPass(PR);
    initializeLiveIntervalsPass(PR);
    initializeRegisterCoalescerPass(PR);
    initializeRenameIndependentSubregsPass(PR);
    initializeRAGreedyPass(PR);
    initializeVirtRegMapPass(PR);
    initializeVirtRegRewriterPass(PR);
    initializeStackSlotColoringPass(PR);
    initializeLiveStacksPass(PR);
    initializeLiveRegMatrixPass(PR);
    initializeEdgeBundlesPass(PR);
    initializeSpillPlacementPass(PR);
    initializeLiveDebugVariablesPass(PR);
    initializeMachineBlockFrequencyInfoPass(PR);
    initializeMachineOptimizationRemarkEmitterPassPass(PR);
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
// Valhall DAG Mutations (matching libGLES_mali.so createMachineScheduler 0x1f59ff0)
// Order:
//   1. ValhallClusterDAGMutation (0x1f80010)
//   2. ValhallCallConvClusterDAGMutation (0x1f81110)
//   3. ValhallVectorLoadOrderDAGMutation (0x1f81420)
//   4. createCopyConstrainDAGMutation(TII, TRI)
// ============================================================================

// 1. ValhallClusterDAGMutation (0x1f80010)
class ValhallClusterDAGMutation final : public ScheduleDAGMutation {
public:
  ValhallClusterDAGMutation(const ValhallInstrInfo *TII,
                            const ValhallRegisterInfo *TRI)
      : VTII_(TII), VTRI_(TRI) {}

  void apply(ScheduleDAGInstrs *DAG) override {
    const unsigned N = static_cast<unsigned>(DAG->SUnits.size());
    if (N < 4) return;

    // Step 1: Collect backward cone of message-passing / mayStore SUnits and max Depth
    std::vector<bool> cone(N, false);
    unsigned max_depth = 0;
    bool has_msg = false;

    for (SUnit &SU : DAG->SUnits) {
      if (SU.isBoundaryNode()) continue;
      MachineInstr *MI = SU.getInstr();
      if (!MI) continue;
      // Match libGLES_mali.so ValhallClusterDAGMutation::apply (0x1f80124..0x1f801a4):
      // Seed backward cone from stores, side-effecting ops (BLEND/ATEST/DISCARD/BARRIER),
      // and physreg-def COPYs (0x1f80154..0x1f80174); do NOT seed from pure loads/TEX.
      bool is_msg = MI->mayStore() || MI->hasUnmodeledSideEffects() ||
                    (MI->isCopy() && MI->getNumOperands() > 0 &&
                     MI->getOperand(0).isReg() && MI->getOperand(0).getReg().isPhysical());
      if (!is_msg) continue;

      has_msg = true;
      unsigned d = SU.getDepth();
      if (d > max_depth) max_depth = d;

      if (!cone[SU.NodeNum]) {
        SmallVector<SUnit *, 32> stack;
        stack.push_back(&SU);
        cone[SU.NodeNum] = true;
        while (!stack.empty()) {
          SUnit *U = stack.pop_back_val();
          for (const SDep &P : U->Preds) {
            // Match libGLES_mali.so 0x1f80e50..0x1f80e5c: skip SDep::Order edges
            // when building the backward cone of message-passing / store ops.
            if (P.getKind() == SDep::Order) continue;
            SUnit *PSU = P.getSUnit();
            if (PSU && !PSU->isBoundaryNode() && PSU->NodeNum < N &&
                !cone[PSU->NodeNum]) {
              cone[PSU->NodeNum] = true;
              stack.push_back(PSU);
            }
          }
        }
      }
    }
    if (!has_msg) return;

    unsigned cone_size = 0;
    for (bool b : cone) if (b) ++cone_size;
    if (cone_size == 0) return;
    if (static_cast<float>(max_depth) / static_cast<float>(cone_size) >
        kValhallClusterRatioThresh) {
      return;
    }

    const MachineRegisterInfo &MRI = DAG->MF.getRegInfo();
    auto vregWeight = [&](Register R) -> unsigned {
      if (!R.isVirtual()) return 0;
      const TargetRegisterClass *RC = MRI.getRegClassOrNull(R);
      return RC ? VTRI_->getRegClassHalfregWeight(RC) : 2u;
    };

    struct Cluster {
      SmallVector<SUnit *, 4> sus;
      SmallVector<Register, 8> preds;
      std::unordered_set<unsigned> pred_set;
      bool valid = true;
    };
    std::vector<Cluster> clusters;
    std::unordered_map<unsigned, int> vreg_to_cluster;

    auto poisonPredVRegs = [&](const SUnit &SU) {
      for (const SDep &P : SU.Preds) {
        if (P.getKind() != SDep::Data) continue;
        Register PR = P.getReg();
        auto vit = vreg_to_cluster.find(PR.id());
        if (vit != vreg_to_cluster.end() && vit->second >= 0) {
          clusters[vit->second].valid = false;
        }
        vreg_to_cluster[PR.id()] = -1;
      }
    };

    for (SUnit &SU : DAG->SUnits) {
      if (SU.isBoundaryNode()) continue;
      bool eligible = cone[SU.NodeNum];
      MachineInstr *MI = SU.getInstr();
      if (eligible) {
        if (!MI || MI->getNumExplicitDefs() != 1) {
          eligible = false;
        } else {
          const MachineOperand &Def0 = MI->getOperand(0);
          if (!Def0.isReg() || !Def0.isDef() || !Def0.getReg().isVirtual() ||
              !MRI.hasOneDef(Def0.getReg())) {
            eligible = false;
          }
        }
      }

      SmallVector<Register, 3> dp_regs;
      int state = 0;
      int cid = -1;
      if (eligible) {
        if (SU.Preds.empty() || SU.Preds.size() > 3) {
          eligible = false;
        } else {
          for (const SDep &P : SU.Preds) {
            if (P.getKind() != SDep::Data || !P.getSUnit() ||
                P.getSUnit()->isBoundaryNode() ||
                !Register(P.getReg()).isVirtual()) {
              eligible = false;
              break;
            }
            Register PR = P.getReg();
            auto it = vreg_to_cluster.find(PR.id());
            if (it == vreg_to_cluster.end()) {
              if (state == 0) state = 1;
              else if (state != 1) { eligible = false; break; }
            } else {
              int ec = it->second;
              if (ec == -1) { eligible = false; break; }
              if (state == 0) { state = 2; cid = ec; }
              else if (state != 2 || cid != ec) { eligible = false; break; }
            }
            dp_regs.push_back(PR);
          }
        }
      }

      if (eligible && state == 2 && clusters[cid].sus.size() >= 4) {
        eligible = false;
      }

      if (!eligible) {
        poisonPredVRegs(SU);
        continue;
      }

      if (state == 1) {
        cid = static_cast<int>(clusters.size());
        clusters.emplace_back();
      }

      Cluster &cl = clusters[cid];
      cl.sus.push_back(&SU);
      if (!dp_regs.empty()) {
        cl.preds.push_back(dp_regs[0]);
      }
      for (Register PR : dp_regs) {
        cl.pred_set.insert(PR.id());
        vreg_to_cluster[PR.id()] = cid;
      }
    }

    if (clusters.empty()) return;

    std::unordered_map<unsigned, int> su_to_cluster;
    for (int cid = 0; cid < static_cast<int>(clusters.size()); ++cid) {
      for (SUnit *SU : clusters[cid].sus) {
        su_to_cluster[SU->NodeNum] = cid;
      }
    }
    // Invalidate clusters whose predecessor vregs are used outside the cluster
    for (SUnit &SU : DAG->SUnits) {
      if (SU.isBoundaryNode()) continue;
      auto sit = su_to_cluster.find(SU.NodeNum);
      int my_cid = (sit != su_to_cluster.end()) ? sit->second : -1;
      for (const SDep &P : SU.Preds) {
        if (P.getKind() != SDep::Data || !Register(P.getReg()).isVirtual()) continue;
        auto vit = vreg_to_cluster.find(P.getReg());
        if (vit != vreg_to_cluster.end() && vit->second >= 0 &&
            vit->second != my_cid) {
          clusters[vit->second].valid = false;
        }
      }
    }

    // Also invalidate clusters whose predecessor vregs have uses outside the
    // cluster (e.g., live-out to another basic block or another region), since
    // clustering cannot free a vreg that remains live after the cluster.
    for (Cluster &cl : clusters) {
      if (!cl.valid || cl.sus.size() < 2) continue;
      std::unordered_set<const MachineInstr *> cl_mis;
      for (SUnit *SU : cl.sus) cl_mis.insert(SU->getInstr());
      for (unsigned pr_id : cl.pred_set) {
        Register PR(pr_id);
        for (const MachineInstr &UseMI : MRI.use_nodbg_instructions(PR)) {
          if (cl_mis.find(&UseMI) == cl_mis.end()) {
            cl.valid = false;
            break;
          }
        }
        if (!cl.valid) break;
      }
    }

    // Apply cluster edges for valid clusters where def_w <= pred_w
    for (const Cluster &cl : clusters) {
      if (!cl.valid || cl.sus.size() < 2) continue;
      unsigned def_w = 0, pred_w = 0;
      for (SUnit *SU : cl.sus) {
        def_w += vregWeight(SU->getInstr()->getOperand(0).getReg());
      }
      for (Register PR : cl.preds) {
        pred_w += vregWeight(PR);
      }
      if (def_w > pred_w) continue;

      bool ok = true;
      for (size_t idx = 1; idx < cl.sus.size(); ++idx) {
        SUnit *A = cl.sus[idx - 1];
        SUnit *B = cl.sus[idx];
        if (!DAG->addEdge(B, SDep(A, SDep::Cluster))) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;

      for (size_t idx = 0; idx + 1 < cl.sus.size(); ++idx) {
        SUnit *A = cl.sus[idx];
        SUnit *B = cl.sus[idx + 1];
        SmallVector<SUnit *, 8> a_succs;
        for (const SDep &S : A->Succs) {
          if (S.getSUnit() && !S.getSUnit()->isBoundaryNode() &&
              S.getSUnit() != B) {
            a_succs.push_back(S.getSUnit());
          }
        }
        for (SUnit *S : a_succs) {
          if (!DAG->addEdge(S, SDep(B, SDep::Artificial))) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
      }
    }
  }

private:
  const ValhallInstrInfo *VTII_;
  const ValhallRegisterInfo *VTRI_;
};

// 2. ValhallCallConvClusterDAGMutation (0x1f81110)
// Exact match to valhall_callconv_dag_mut.md:
//   Case A: COPY with physreg source and 0 preds -> add Cluster edge from COPY to each Succ
//   Case B: COPY with physreg dest -> for each Order(Barrier) Succ that is Call or Return,
//           add Cluster edge from COPY to Succ.
class ValhallCallConvClusterDAGMutation final : public ScheduleDAGMutation {
public:
  void apply(ScheduleDAGInstrs *DAG) override {
    SmallVector<std::pair<SUnit *, SUnit *>, 8> ArgEdges;
    SmallVector<std::pair<SUnit *, SUnit *>, 8> CallEdges;

    for (SUnit &SU : DAG->SUnits) {
      if (SU.isBoundaryNode()) continue;
      MachineInstr *MI = SU.getInstr();
      if (!MI || !MI->isCopy() || MI->getNumOperands() < 2) continue;
      const MachineOperand &Dst = MI->getOperand(0);
      const MachineOperand &Src = MI->getOperand(1);

      // Case A: physreg source (incoming arg COPY) with no preds
      if (Src.isReg() && Src.getReg().isPhysical() && SU.Preds.empty()) {
        for (const SDep &Succ : SU.Succs) {
          if (Succ.getSUnit() && !Succ.getSUnit()->isBoundaryNode()) {
            ArgEdges.push_back({Succ.getSUnit(), &SU});
          }
        }
      } else if (Dst.isReg() && Dst.getReg().isPhysical()) {
        // Case B: physreg dest feeding a Call or Return
        for (const SDep &Succ : SU.Succs) {
          if (Succ.getKind() != SDep::Order) continue;
          SUnit *SSU = Succ.getSUnit();
          if (!SSU || SSU->isBoundaryNode() || !SSU->getInstr()) continue;
          MachineInstr *SMI = SSU->getInstr();
          if (SMI->isCall() || SMI->isReturn()) {
            CallEdges.push_back({SSU, &SU});
          }
        }
      }
    }

    for (auto &E : CallEdges) {
      SDep Dep(E.second, SDep::Cluster);
      E.first->addPred(Dep, /*Required=*/true);
    }
    for (auto &E : ArgEdges) {
      SDep Dep(E.second, SDep::Artificial);
      Dep.setLatency(1);
      E.first->addPred(Dep, /*Required=*/true);
    }
  }
};

// 3. ValhallVectorLoadOrderDAGMutation (0x1f81420)
// Exact match to valhall_vecload_dag_mut.md:
//   Groups LOAD_i128 (op 0x2b5) with addrspace 1 and imm offset by their base-pointer
//   Data predecessor SUnit, sorts each group by imm offset, chains them with Cluster edges,
//   and chains across groups by first->NodeNum.
class ValhallVectorLoadOrderDAGMutation final : public ScheduleDAGMutation {
public:
  explicit ValhallVectorLoadOrderDAGMutation(const ValhallInstrInfo *TII)
      : VTII_(TII) {}

  void apply(ScheduleDAGInstrs *DAG) override {
    std::unordered_map<SUnit *, SmallVector<SUnit *, 4>> Groups;
    SmallVector<SUnit *, 8> GroupOrder;

    for (SUnit &SU : DAG->SUnits) {
      if (SU.isBoundaryNode()) continue;
      MachineInstr *MI = SU.getInstr();
      if (!MI) continue;
      const auto *m = VTII_->getOpcodeMeta(MI->getOpcode());
      if (!m || !(m->flags & PYLLVM_OPF_LOAD_I128)) continue;
      if (MI->getNumOperands() < 4) continue;
      if (!MI->getOperand(1).isReg() || !MI->getOperand(3).isImm()) continue;
      if (!MI->hasOneMemOperand()) continue;
      if ((*MI->memoperands_begin())->getAddrSpace() != 1) continue;

      Register BaseReg = MI->getOperand(1).getReg();
      for (const SDep &P : SU.Preds) {
        if (P.getKind() == SDep::Data && P.getReg() == BaseReg &&
            P.getSUnit() && !P.getSUnit()->isBoundaryNode()) {
          auto &vec = Groups[P.getSUnit()];
          if (vec.empty()) GroupOrder.push_back(P.getSUnit());
          vec.push_back(&SU);
          break;
        }
      }
    }

    if (Groups.empty()) return;

    SmallVector<std::pair<SUnit *, SUnit *>, 8> Chains;
    for (SUnit *BaseSU : GroupOrder) {
      auto &Loads = Groups[BaseSU];
      if (Loads.size() <= 1) continue;
      std::sort(Loads.begin(), Loads.end(), [](SUnit *A, SUnit *B) {
        int64_t oa = A->getInstr()->getOperand(3).getImm();
        int64_t ob = B->getInstr()->getOperand(3).getImm();
        if (oa != ob) return oa < ob;
        return A->NodeNum < B->NodeNum;
      });
      bool ok = true;
      for (size_t i = 1; i < Loads.size(); ++i) {
        if (!DAG->addEdge(Loads[i], SDep(Loads[i - 1], SDep::Artificial))) {
          ok = false;
          break;
        }
      }
      if (ok) {
        Chains.push_back({Loads.front(), Loads.back()});
      }
    }

    if (Chains.size() > 1) {
      std::sort(Chains.begin(), Chains.end(),
                [](const std::pair<SUnit *, SUnit *> &A,
                   const std::pair<SUnit *, SUnit *> &B) {
                  return A.first->NodeNum < B.first->NodeNum;
                });
      for (size_t i = 0; i + 1 < Chains.size(); ++i) {
        DAG->addEdge(Chains[i + 1].first,
                     SDep(Chains[i].second, SDep::Artificial));
      }
    }
  }

private:
  const ValhallInstrInfo *VTII_;
};

// ============================================================================
// ValhallPreRASchedulingStrategy (subclasses llvm::GenericScheduler)
// Mirrors:
//   - ValhallPreRASchedulingStrategy::initialize (0x1f9e1c0)
//   - ValhallPreRASchedulingStrategy::tryEnableTexScheduler (0x1f9e4e0)
//   - ValhallPreRASchedulingStrategy::customTryCandidate (0x1fa0290)
//   - MaliPreRASchedulingStrategy::checkEarly (0x1fa05d0)
//   - DiscardPathTrackerBase::compareTrackedPaths
// ============================================================================

class ValhallPreRASchedulingStrategy final : public GenericScheduler {
public:
  ValhallPreRASchedulingStrategy(const MachineSchedContext *C,
                                 const ValhallInstrInfo *TII,
                                 const ValhallRegisterInfo *TRI,
                                 uint32_t shader_stage)
      : GenericScheduler(C),
        VTII_(TII),
        VTRI_(TRI),
        ShaderStage_(shader_stage) {}

  void releaseBottomNode(SUnit *SU) override {
    if (SU->isScheduled)
      return;
    // Match libGLES_mali.so SchedBoundary::releaseNode (0x27cc600, LLVM 15.0.0svn):
    // Mali's LLVM 15.0.0svn does not defer ReadyCycle > CurrCycle to Pending when
    // MicroOpBufferSize == 0; it pushes directly to Available while preserving
    // SU->BotReadyCycle for GenericScheduler::tryCandidate Stall checks.
    SU->isUnbuffered = true;
    Bot.releaseNode(SU, Bot.getCurrCycle(), false);
    BotCand.SU = nullptr;
  }

  void initPolicy(MachineBasicBlock::iterator Begin,
                  MachineBasicBlock::iterator End,
                  unsigned NumRegionInstrs) override {
    GenericScheduler::initPolicy(Begin, End, NumRegionInstrs);
    // Exact match to GenericScheduler::initPolicy (0x27cdb10) + no-op
    // ValhallSubtarget::overrideSchedPolicy (Checkpoint-v132.md):
    RegionPolicy.OnlyBottomUp = true;
    RegionPolicy.OnlyTopDown = false;
  }

  void initialize(ScheduleDAGMI *dag) override {
    GenericScheduler::initialize(dag);

    const unsigned N = static_cast<unsigned>(dag->SUnits.size());
    TexSchedRank_.clear();
    DiscardRank_.clear();
    SubDAGSize_.clear();
    TexSchedEnabled_ = false;
    EnableTexEarly_ = true;
    TraceThisBB_ = false;
    if (N == 0) return;
    const MachineBasicBlock *MBB =
        dag->SUnits[0].getInstr() ? dag->SUnits[0].getInstr()->getParent() : nullptr;
    if (const char *env = std::getenv("PYLLVM_TRACE_BB")) {
      if (env[0] == '*' || (MBB && std::atoi(env) == MBB->getNumber())) {
        TraceThisBB_ = true;
      }
    }

    // 1. Latency overrides (ValhallPreRASchedulingStrategy::initialize 0x1f9e1c0):
    //    - TEX_SINGLE* -> 5 cycles
    //    - LOAD_* (base opcode 0x99) in non-fragment shaders -> 5 cycles
    for (SUnit &SU : dag->SUnits) {
      if (SU.isBoundaryNode() || !SU.getInstr()) continue;
      const auto *m = VTII_->getOpcodeMeta(SU.getInstr()->getOpcode());
      if (!m) continue;
      unsigned override_lat = 0;
      if (m->flags & PYLLVM_OPF_TEX_SINGLE) {
        override_lat = kValhallTexSingleLatency;
      } else if ((m->flags & PYLLVM_OPF_BASE_LOAD) && ShaderStage_ != 1 && ShaderStage_ != 2) {
        override_lat = kValhallLoadLatency;
      }
      if (override_lat == 0) continue;

      for (SDep &Succ : SU.Succs) {
        bool match = (Succ.getKind() == SDep::Data) ||
                     (Succ.getKind() == SDep::Order &&
                      Succ.getLatency() > 0);
        if (!match) continue;
        SUnit *SSU = Succ.getSUnit();
        if (!SSU) continue;
        unsigned old_lat = Succ.getLatency();
        Succ.setLatency(override_lat);
        // Mirror latency update on matching Pred edge of SSU
        for (SDep &Pred : SSU->Preds) {
          if (Pred.getSUnit() == &SU && Pred.getKind() == Succ.getKind() &&
              Pred.getLatency() == old_lat) {
            Pred.setLatency(override_lat);
            break;
          }
        }
        SSU->setDepthDirty();
        SSU->setHeightDirty();
      }
    }

    // 2. tryEnableTexScheduler (0x1f9e4e0)
    TexSchedEnabled_ = runTryEnableTexScheduler(dag);
    EnableTexEarly_ = !TexSchedEnabled_;

    // 3. DiscardPathTracker (fragment shaders, ShaderStage_ == 2)
    constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();
    DiscardRank_.assign(N, kInf);
    if (ShaderStage_ == 2) {
      std::vector<uint32_t> vis(N, 0);
      uint32_t stamp = 0;
      uint32_t disc_idx = 0;
      for (SUnit &SU : dag->SUnits) {
        if (SU.isBoundaryNode() || !SU.getInstr()) continue;
        const auto *m = VTII_->getOpcodeMeta(SU.getInstr()->getOpcode());
        if (!m || !(m->flags & PYLLVM_OPF_DISCARD)) continue;
        ++stamp;
        SmallVector<SUnit *, 32> stack;
        SmallVector<SUnit *, 32> cone;
        stack.push_back(&SU);
        vis[SU.NodeNum] = stamp;
        while (!stack.empty()) {
          SUnit *U = stack.pop_back_val();
          cone.push_back(U);
          for (const SDep &P : U->Preds) {
            SUnit *PSU = P.getSUnit();
            if (PSU && !PSU->isBoundaryNode() && PSU->NodeNum < N &&
                vis[PSU->NodeNum] != stamp) {
              vis[PSU->NodeNum] = stamp;
              stack.push_back(PSU);
            }
          }
        }
        // Rank by cone SubDAGSize first (smaller discard cones execute earlier),
        // matching Mali DiscardPathTrackerBase::compareTrackedPaths (0x2425040).
        uint32_t rank = (static_cast<uint32_t>(cone.size()) << 12) | (disc_idx & 0xFFFu);
        for (SUnit *U : cone) {
          if (DiscardRank_[U->NodeNum] > rank) {
            DiscardRank_[U->NodeNum] = rank;
          }
        }
        ++disc_idx;
      }
    }

    // 4. Precompute SubDAGSize for checkEarly nodes (0x1fa05d0)
    SubDAGSize_.assign(N, 0u);
    SmallVector<SUnit *, 8> early_nodes;
    for (SUnit &SU : dag->SUnits) {
      if (!SU.isBoundaryNode() && isCheckEarly(&SU)) {
        early_nodes.push_back(&SU);
      }
    }
    if (early_nodes.size() >= 2) {
      std::vector<uint32_t> vis(N, 0);
      uint32_t stamp = 0;
      for (SUnit *E : early_nodes) {
        ++stamp;
        SmallVector<SUnit *, 32> stack;
        stack.push_back(E);
        vis[E->NodeNum] = stamp;
        uint32_t cnt = 0;
        while (!stack.empty()) {
          SUnit *U = stack.pop_back_val();
          ++cnt;
          for (const SDep &P : U->Preds) {
            SUnit *PSU = P.getSUnit();
            if (PSU && !PSU->isBoundaryNode() && PSU->NodeNum < N &&
                vis[PSU->NodeNum] != stamp) {
              vis[PSU->NodeNum] = stamp;
              stack.push_back(PSU);
            }
          }
        }
        SubDAGSize_[E->NodeNum] = cnt;
      }
    }

    if (TraceThisBB_) {
      unsigned max_rp = 0;
      if (auto *LiveDAG = static_cast<ScheduleDAGMILive *>(dag)) {
        const auto &RP = LiveDAG->getRegPressure();
        if (!RP.MaxSetPressure.empty()) max_rp = RP.MaxSetPressure[0];
      }
      unsigned lim = VTRI_->getRegPressureSetLimit(dag->MF, 0);
      fprintf(stderr,
              "[PYLLVM_TRACE] bb.%d N=%u max_rp=%u rp_limit=%u stage=%u "
              "tex=%d early_tex=%d track=%d\n",
              MBB ? MBB->getNumber() : -1, N, max_rp, lim,
              ShaderStage_, (int)TexSchedEnabled_, (int)EnableTexEarly_,
              (int)DAG->isTrackingPressure());
    }
  }

  SUnit *pickNode(bool &IsTopNode) override {
    if (!TraceThisBB_) return GenericScheduler::pickNode(IsTopNode);
    std::string avail;
    for (SUnit *SU : Bot.Available) {
      if (!avail.empty()) avail += ",";
      avail += std::to_string(SU->NodeNum);
    }
    SUnit *Picked = GenericScheduler::pickNode(IsTopNode);
    if (Picked && Picked->getInstr()) {
      const auto *m = VTII_->getOpcodeMeta(Picked->getInstr()->getOpcode());
      const char *op = m ? m->name.c_str() : "?";
      unsigned id = Picked->NodeNum;
      unsigned tr = id < TexSchedRank_.size() ? TexSchedRank_[id] : 0;
      fprintf(stderr,
              "[PYLLVM_TRACE] pick SU(%u) %s reason=%d cyc=%u ready=%u "
              "d=%u h=%u exc=%d crit=%d curr=%d texR=%u early=%d avail=[%s]\n",
              id, op, (int)BotCand.Reason, Bot.getCurrCycle(),
              Picked->BotReadyCycle, Picked->getDepth(), Picked->getHeight(),
              BotCand.RPDelta.Excess.isValid() ? BotCand.RPDelta.Excess.getUnitInc() : 0,
              BotCand.RPDelta.CriticalMax.isValid() ? BotCand.RPDelta.CriticalMax.getUnitInc() : 0,
              BotCand.RPDelta.CurrentMax.isValid() ? BotCand.RPDelta.CurrentMax.getUnitInc() : 0,
              tr, (int)isCheckEarly(Picked), avail.c_str());
    }
    return Picked;
  }

protected:
  bool isCheckEarly(const SUnit *SU) const {
    if (!SU || SU->isBoundaryNode() || !SU->getInstr()) return false;
    const auto *m = VTII_->getOpcodeMeta(SU->getInstr()->getOpcode());
    if (!m) return false;
    if (m->flags & PYLLVM_OPF_CHECK_EARLY) return true;
    if (EnableTexEarly_ && (m->flags & PYLLVM_OPF_TEX_EARLY)) return true;
    return false;
  }

  static int compareTexSchedRank(uint32_t rank_cand, uint32_t rank_try) {
    constexpr uint32_t kDefer = 0xFFFFFFFFu;
    if (rank_cand != 0) {
      if (rank_try == 0) return (rank_cand == kDefer) ? 1 : 0;
      if (rank_cand == kDefer) return (rank_try == kDefer) ? 0 : 1;
      if (rank_try == kDefer) return -1;
      if (rank_try < rank_cand) return 1;
      if (rank_cand < rank_try) return -1;
      return 0;
    }
    if (rank_try == kDefer) return -1;
    return 0;
  }

  bool tryCandidate(SchedCandidate &Cand,
                    SchedCandidate &TryCand,
                    SchedBoundary *Zone) const override {
    if (!Cand.isValid()) {
      TryCand.Reason = NodeOrder;
      return true;
    }
    if (!Cand.SU || !TryCand.SU ||
        Cand.SU->isBoundaryNode() || TryCand.SU->isBoundaryNode()) {
      return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
    }

    const unsigned N = static_cast<unsigned>(DiscardRank_.size());
    const unsigned c_id = Cand.SU->NodeNum;
    const unsigned t_id = TryCand.SU->NodeNum;

    // Step 1: DiscardPathTrackerBase::compareTrackedPaths (0x1fa0290 lines 36-44)
    // In bottom-up scheduling, higher discard_rank (non-discard / later discard)
    // is scheduled closer to bottom so earlier discard chains move to the top.
    if (ShaderStage_ == 2 && c_id < N && t_id < N) {
      if (DiscardRank_[t_id] != DiscardRank_[c_id]) {
        if (DiscardRank_[t_id] > DiscardRank_[c_id]) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }
    }

    // Step 2: MaliPreRASchedulingStrategy::checkEarly (0x1fa05d0)
    // In bottom-up scheduling: prefer NON-early over early; if both early,
    // prefer larger SubDAGSize, then larger Depth.
    bool try_early = isCheckEarly(TryCand.SU);
    bool cand_early = isCheckEarly(Cand.SU);
    if (try_early != cand_early) {
      if (!try_early) {
        TryCand.Reason = NodeOrder;
        return true;
      }
      return false;
    }
    if (try_early && cand_early && c_id < SubDAGSize_.size() &&
        t_id < SubDAGSize_.size()) {
      if (SubDAGSize_[t_id] != SubDAGSize_[c_id]) {
        if (SubDAGSize_[t_id] > SubDAGSize_[c_id]) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }
      unsigned td = TryCand.SU->getDepth();
      unsigned cd = Cand.SU->getDepth();
      if (td != cd) {
        if (td > cd) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }
    }

    // Step 3: TexSchedRank (0x1fa0290 lines 102-127)
    if (TexSchedEnabled_ && c_id < TexSchedRank_.size() &&
        t_id < TexSchedRank_.size()) {
      int cmp = compareTexSchedRank(TexSchedRank_[c_id], TexSchedRank_[t_id]);
      if (cmp != 0) {
        if (cmp > 0) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }
    }

    // Step 4: Low-RP Depth override (0x1fa0290 lines 129-165)
    // When tracking pressure, if CriticalMax increases pressure AND current
    // pressure <= 40% of PSet limit, prefer LARGER SU->getDepth() (bottom-up!).
    if (Zone && DAG->isTrackingPressure() && Cand.RPDelta.CriticalMax.isValid()) {
      unsigned pset_id = Cand.RPDelta.CriticalMax.getPSet();
      unsigned limit = VTRI_->getRegPressureSetLimit(DAG->MF, pset_id);
      const auto &curr_p = DAG->getBotRPTracker().getRegSetPressureAtPos();
      unsigned curr_val = (pset_id < curr_p.size()) ? curr_p[pset_id] : 0;
      if (static_cast<float>(curr_val) <= kValhallLowRPFactor * static_cast<float>(limit) &&
          Cand.RPDelta.CriticalMax.getUnitInc() > 0) {
        unsigned cd = Cand.SU->getDepth();
        unsigned td = TryCand.SU->getDepth();
        if (cd < td) {
          TryCand.Reason = RegCritical;
          return true;
        }
        if (td < cd) {
          return false;
        }
      }
    }

    // Step 5: Stock upstream LLVM 15 GenericScheduler::tryCandidate!
    return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
  }

private:
  bool isTexOrLd(const SUnit *SU) const {
    if (!SU || SU->isBoundaryNode() || !SU->getInstr()) return false;
    const auto *m = VTII_->getOpcodeMeta(SU->getInstr()->getOpcode());
    return m && (m->flags & PYLLVM_OPF_IS_TEX_OR_LD);
  }

  bool runTryEnableTexScheduler(ScheduleDAGMI *dag) {
    const unsigned N = static_cast<unsigned>(dag->SUnits.size());
    if (N == 0) return false;

    // Gate: max_rp >= 128 OR N >= 400
    unsigned max_rp = 0;
    if (auto *LiveDAG = static_cast<ScheduleDAGMILive *>(dag)) {
      const auto &RP = LiveDAG->getRegPressure();
      if (!RP.MaxSetPressure.empty()) max_rp = RP.MaxSetPressure[0];
    }
    if (max_rp < kValhallTexRegLimit && N < kValhallTexRegionSizeLimit) {
      return false;
    }

    // 1. Collect ExitRoots
    SmallVector<SUnit *, 16> exit_roots;
    for (SUnit &SU : dag->SUnits) {
      if (SU.isBoundaryNode()) continue;
      bool has_non_boundary_succ = false;
      for (const SDep &S : SU.Succs) {
        if (S.getSUnit() && !S.getSUnit()->isBoundaryNode()) {
          has_non_boundary_succ = true;
          break;
        }
      }
      if (!has_non_boundary_succ || (SU.getInstr() && SU.getInstr()->mayStore())) {
        exit_roots.push_back(&SU);
      }
    }
    if (exit_roots.empty()) return false;

    // 2. Backward DFS for leaf TexRoots
    std::vector<bool> vis(N, false);
    SmallVector<SUnit *, 32> stack(exit_roots.begin(), exit_roots.end());
    SmallVector<SUnit *, 16> cand_roots;
    while (!stack.empty()) {
      SUnit *U = stack.pop_back_val();
      if (U->isBoundaryNode() || U->NodeNum >= N || vis[U->NodeNum]) continue;
      vis[U->NodeNum] = true;
      if (isTexOrLd(U)) {
        cand_roots.push_back(U);
        continue;
      }
      for (const SDep &P : U->Preds) {
        if (P.getSUnit() && !P.getSUnit()->isBoundaryNode() &&
            P.getSUnit()->NodeNum < N && !vis[P.getSUnit()->NodeNum]) {
          stack.push_back(P.getSUnit());
        }
      }
    }
    if (cand_roots.empty()) return false;

    // Filter out roots whose forward data successors reach another TEX/LD
    SmallVector<SUnit *, 16> tex_roots;
    std::vector<uint32_t> fvis(N, 0);
    uint32_t fstamp = 0;
    for (SUnit *R : cand_roots) {
      ++fstamp;
      SmallVector<SUnit *, 32> fstack;
      for (const SDep &S : R->Succs) {
        if (S.getSUnit() && !S.getSUnit()->isBoundaryNode())
          fstack.push_back(S.getSUnit());
      }
      bool reaches_other = false;
      while (!fstack.empty()) {
        SUnit *V = fstack.pop_back_val();
        if (V->NodeNum >= N || fvis[V->NodeNum] == fstamp) continue;
        fvis[V->NodeNum] = fstamp;
        if (isTexOrLd(V)) {
          reaches_other = true;
          break;
        }
        for (const SDep &S : V->Succs) {
          if (S.getSUnit() && !S.getSUnit()->isBoundaryNode())
            fstack.push_back(S.getSUnit());
        }
      }
      if (!reaches_other) tex_roots.push_back(R);
    }
    if (tex_roots.empty()) return false;

    // 3. Activation check
    const MachineRegisterInfo &MRI = dag->MF.getRegInfo();
    unsigned def_h = 0, use_h = 0;
    for (SUnit *R : tex_roots) {
      for (const MachineOperand &MO : R->getInstr()->operands()) {
        if (!MO.isReg() || !MO.getReg().isVirtual()) continue;
        const TargetRegisterClass *RC = MRI.getRegClassOrNull(MO.getReg());
        unsigned w = RC ? VTRI_->getRegClassHalfregWeight(RC) : 2u;
        if (MO.isDef()) def_h += w;
        else use_h += w;
      }
    }
    if (tex_roots.size() < kValhallTexRootFactor * exit_roots.size() &&
        !(static_cast<float>(def_h) > kValhallTexRPFactor * static_cast<float>(use_h))) {
      return false;
    }

    // 4. Sort TexRoots by (Height, -Depth, -NodeNum)
    std::sort(tex_roots.begin(), tex_roots.end(), [](SUnit *A, SUnit *B) {
      unsigned ha = A->getHeight(), hb = B->getHeight();
      if (ha != hb) return ha < hb;
      unsigned da = A->getDepth(), db = B->getDepth();
      if (da != db) return da > db;
      return A->NodeNum > B->NodeNum;
    });

    // 5. Populate TexSchedRank
    TexSchedRank_.assign(N, 0u);
    const uint32_t num_roots = static_cast<uint32_t>(tex_roots.size());
    for (uint32_t idx = 0; idx < num_roots; ++idx) {
      uint32_t r1 = idx + 1;
      SUnit *R = tex_roots[idx];
      SmallVector<SUnit *, 32> st;
      for (const SDep &P : R->Preds) {
        if (P.getSUnit() && !P.getSUnit()->isBoundaryNode())
          st.push_back(P.getSUnit());
      }
      while (!st.empty()) {
        SUnit *U = st.pop_back_val();
        if (U->NodeNum < N && TexSchedRank_[U->NodeNum] == 0) {
          TexSchedRank_[U->NodeNum] = r1;
          for (const SDep &P : U->Preds) {
            if (P.getSUnit() && !P.getSUnit()->isBoundaryNode())
              st.push_back(P.getSUnit());
          }
        }
      }
      for (const SDep &S : R->Succs) {
        if (S.getSUnit() && !S.getSUnit()->isBoundaryNode())
          st.push_back(S.getSUnit());
      }
      while (!st.empty()) {
        SUnit *U = st.pop_back_val();
        if (U->NodeNum < N && TexSchedRank_[U->NodeNum] == 0) {
          TexSchedRank_[U->NodeNum] = r1 + num_roots;
          for (const SDep &S : U->Succs) {
            if (S.getSUnit() && !S.getSUnit()->isBoundaryNode())
              st.push_back(S.getSUnit());
          }
        }
      }
      TexSchedRank_[R->NodeNum] = r1;
    }

    for (SUnit *ER : exit_roots) {
      bool has_succ = false;
      for (const SDep &S : ER->Succs) {
        if (S.getSUnit() && !S.getSUnit()->isBoundaryNode()) {
          has_succ = true;
          break;
        }
      }
      if (has_succ && ER->NodeNum < N) {
        TexSchedRank_[ER->NodeNum] = 0xFFFFFFFFu;
      }
    }
    return true;
  }

  const ValhallInstrInfo *VTII_;
  const ValhallRegisterInfo *VTRI_;
  uint32_t ShaderStage_;
  bool TexSchedEnabled_ = false;
  bool EnableTexEarly_ = true;
  bool TraceThisBB_ = false;
  std::vector<uint32_t> TexSchedRank_;
  std::vector<uint32_t> DiscardRank_;
  std::vector<uint32_t> SubDAGSize_;
};

// ============================================================================
// Helper: compute per-block max GP16Regs pressure via real RegPressureTracker
// ============================================================================

uint32_t computeRegionMaxGP16Pressure(const MachineBasicBlock &MBB,
                                      MachineBasicBlock::const_iterator RegionBegin,
                                      MachineBasicBlock::const_iterator RegionEnd,
                                      const LiveIntervals &LIS,
                                      const RegisterClassInfo &RCI) {
  if (RegionBegin == RegionEnd) return 0;
  IntervalPressure RP;
  RegPressureTracker Tracker(RP);
  Tracker.init(MBB.getParent(), &RCI, &LIS, &MBB, RegionEnd,
               /*TrackLaneMasks=*/true, /*TrackUntiedDefs=*/true);
  Tracker.closeBottom();
  for (auto I = RegionEnd; I != RegionBegin;) {
    --I;
    if (I->isDebugInstr()) continue;
    Tracker.recede();
  }
  Tracker.closeTop();
  return RP.MaxSetPressure.empty() ? 0u : RP.MaxSetPressure[0];
}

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
  ExportRoundTrip,
  LiveIntervalsOnly,
  MachineScheduler,
  RegisterCoalescer,
  RenameIndependentSubregs,
  RegAlloc,
  CodeGenPass,
  Pipeline35To46,
};

struct PassSharedState {
  const PyLLVMFunction *fn = nullptr;
  ValhallTargetMachine *TM = nullptr;
  RunMode mode = RunMode::RoundTrip;
  uint32_t codegen_pass_id = 0;

  BuiltMFMapping mapping;
  PyLLVMStatus status = PYLLVM_OK;
  std::string err_msg;

  PyLLVMSchedResult *sched_out = nullptr;
  PyLLVMLiveInfoResult *live_out = nullptr;
  PyLLVMMIRResult *mir_out = nullptr;
  PyLLVMMIRResult *ra_mir_out = nullptr;
  PyLLVMMIRResult *vr_mir_out = nullptr;
  bool needs_split_fallback = false;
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
    bool preserve_ssa =
        (State->mode == RunMode::Pipeline35To46) ||
        (State->mode == RunMode::CodeGenPass &&
         State->codegen_pass_id != PYLLVM_PASS_TWO_ADDRESS_INSTRUCTION &&
         State->codegen_pass_id != PYLLVM_PASS_POST_MACHINE_SCHEDULER &&
         State->codegen_pass_id != PYLLVM_PASS_POST_RA_MACHINE_SINKING &&
         State->codegen_pass_id != PYLLVM_PASS_SHRINK_WRAP &&
         State->codegen_pass_id != PYLLVM_PASS_PEI &&
         State->codegen_pass_id != PYLLVM_PASS_MACHINE_COPY_PROPAGATION &&
         State->codegen_pass_id != PYLLVM_PASS_EXPAND_POST_RA &&
         State->codegen_pass_id != PYLLVM_PASS_BRANCH_FOLDER);
    State->status = buildMachineFunction(*State->fn, *State->TM, MF,
                                         State->mapping, State->err_msg,
                                         preserve_ssa);
    if (State->status == PYLLVM_OK &&
        State->mode == RunMode::CodeGenPass &&
        State->codegen_pass_id == PYLLVM_PASS_MACHINE_COPY_PROPAGATION) {
      auto *TII = const_cast<ValhallInstrInfo *>(
          static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo()));
      const auto *TRI =
          static_cast<const ValhallRegisterInfo *>(MF.getSubtarget().getRegisterInfo());
      TII->populatePostRAOperandRegClasses(MF, TRI);
    }
    if (State->status != PYLLVM_OK && MF.empty()) {
      // Prevent downstream MachineDominatorTree / LiveIntervals from dereferencing
      // an empty MachineFunction before PyLLVMExecutePass aborts on State->status.
      MF.push_back(MF.CreateMachineBasicBlock(nullptr));
    }
    return true;
  }
};
char PyLLVMPopulatePass::ID = 0;


static void runValhallScheduleOnMF(MachineFunction &MF,
                                   PassSharedState &State,
                                   LiveIntervals &LIS,
                                   MachineDominatorTree &MDT,
                                   MachineLoopInfo &MLI,
                                   AAResults &AA,
                                   RegisterClassInfo &RCI,
                                   std::vector<uint32_t> *block_max_rp_out) {
  MachineSchedContext Ctx;
  Ctx.MF = &MF;
  Ctx.MLI = &MLI;
  Ctx.MDT = &MDT;
  Ctx.LIS = &LIS;
  Ctx.AA = &AA;
  Ctx.RegClassInfo->runOnMachineFunction(MF);

  const auto &ST = State.TM->getValhallSubtarget();
  const auto *TII = ST.getInstrInfo();
  const auto *TRI = ST.getRegisterInfo();
  const unsigned saved_rp_limit = TRI->getRPLimit();

  auto Strategy = std::make_unique<ValhallPreRASchedulingStrategy>(
      &Ctx, TII, TRI, State.fn->shader_stage);

  ScheduleDAGMILive DAG(&Ctx, std::move(Strategy));
  DAG.addMutation(std::make_unique<ValhallClusterDAGMutation>(TII, TRI));
  DAG.addMutation(std::make_unique<ValhallCallConvClusterDAGMutation>());
  DAG.addMutation(std::make_unique<ValhallVectorLoadOrderDAGMutation>(TII));
  DAG.addMutation(createCopyConstrainDAGMutation(TII, TRI));

  if (block_max_rp_out) block_max_rp_out->reserve(MF.size());

  for (MachineBasicBlock &MBB : MF) {
    if (MBB.empty()) {
      if (block_max_rp_out) block_max_rp_out->push_back(0u);
      continue;
    }

    DAG.startBlock(&MBB);
    uint32_t max_rp = 0;

    MachineBasicBlock::iterator RegionEnd = MBB.end();
    while (RegionEnd != MBB.begin()) {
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
        if (State.fn->rp_limit == 0) {
          uint32_t reg_rp = std::max(
              computeRegionMaxGP16Pressure(
                  MBB, RegionBegin, RegionEnd, LIS, *Ctx.RegClassInfo),
              computeBlockMaxGP16Pressure(MBB, LIS, *Ctx.RegClassInfo));
          unsigned target_lim = (reg_rp >= 122u) ? 128u : 64u;
          if (target_lim != TRI->getRPLimit()) {
            const_cast<ValhallRegisterInfo *>(TRI)->setRPLimit(target_lim);
            *Ctx.RegClassInfo = RegisterClassInfo();
            Ctx.RegClassInfo->runOnMachineFunction(MF);
          }
        }
        DAG.enterRegion(&MBB, RegionBegin, RegionEnd, NumRegionInstrs);
        DAG.schedule();
        RegionBegin = DAG.begin();
        const auto &RP = DAG.getRegPressure();
        if (!RP.MaxSetPressure.empty()) {
          max_rp = std::max(max_rp, RP.MaxSetPressure[0]);
        }
        DAG.exitRegion();
      }
      RegionEnd = RegionBegin;
    }

    DAG.finishBlock();
    if (block_max_rp_out) {
      if (max_rp == 0) {
        max_rp = computeBlockMaxGP16Pressure(MBB, LIS, RCI);
      }
      block_max_rp_out->push_back(max_rp);
    }
  }
  if (TRI->getRPLimit() != saved_rp_limit) {
    const_cast<ValhallRegisterInfo *>(TRI)->setRPLimit(saved_rp_limit);
  }
}

class PyLLVMValhallSchedPass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;

  explicit PyLLVMValhallSchedPass(PassSharedState *S = nullptr)
      : MachineFunctionPass(ID), State(S) {}

  StringRef getPassName() const override { return "PyLLVM Valhall MachineScheduler"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<MachineDominatorTree>();
    AU.addPreserved<MachineDominatorTree>();
    AU.addRequired<MachineLoopInfo>();
    AU.addPreserved<MachineLoopInfo>();
    AU.addRequired<SlotIndexes>();
    AU.addPreserved<SlotIndexes>();
    AU.addRequired<LiveIntervals>();
    AU.addPreserved<LiveIntervals>();
    AU.addRequired<AAResultsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!State || State->status != PYLLVM_OK) return false;
    auto &LIS = getAnalysis<LiveIntervals>();
    auto &MDT = getAnalysis<MachineDominatorTree>();
    auto &MLI = getAnalysis<MachineLoopInfo>();
    auto &AA = getAnalysis<AAResultsWrapperPass>().getAAResults();
    RegisterClassInfo RCI;
    RCI.runOnMachineFunction(MF);
    runValhallScheduleOnMF(MF, *State, LIS, MDT, MLI, AA, RCI, nullptr);
    return true;
  }
};
char PyLLVMValhallSchedPass::ID = 0;

class PyLLVMSetRegModePass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;
  bool ReserveMidBank = false;

  explicit PyLLVMSetRegModePass(PassSharedState *S = nullptr, bool Reserve = false)
      : MachineFunctionPass(ID), State(S), ReserveMidBank(Reserve) {}

  StringRef getPassName() const override { return "PyLLVM Set Reg Mode Pass"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!State || !State->TM || State->status != PYLLVM_OK) return false;
    State->TM->getValhallSubtarget().getMutableRegisterInfo()->setReserveMidBank(ReserveMidBank);
    MF.getRegInfo().freezeReservedRegs(MF);
    return false;
  }
};
char PyLLVMSetRegModePass::ID = 0;

class PyLLVMCheckSpillEscalationPass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;

  explicit PyLLVMCheckSpillEscalationPass(PassSharedState *S = nullptr)
      : MachineFunctionPass(ID), State(S) {}

  StringRef getPassName() const override { return "PyLLVM Check Spill Escalation Pass"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!State || State->status != PYLLVM_OK) return false;
    const unsigned orig_objs = State->fn ? State->fn->num_frame_objects : 0u;
    if (MF.getFrameInfo().getNumObjects() > orig_objs) {
      State->needs_split_fallback = true;
    }
    return false;
  }
};
char PyLLVMCheckSpillEscalationPass::ID = 0;

class PyLLVMCaptureRASnapshotPass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;
  PyLLVMMIRResult *TargetOut = nullptr;

  explicit PyLLVMCaptureRASnapshotPass(PassSharedState *S = nullptr,
                                       PyLLVMMIRResult *Out = nullptr)
      : MachineFunctionPass(ID), State(S), TargetOut(Out) {}

  StringRef getPassName() const override { return "PyLLVM Capture Snapshot Pass"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    PyLLVMMIRResult *Out = TargetOut ? TargetOut : (State ? State->ra_mir_out : nullptr);
    if (!State || !Out || State->status != PYLLVM_OK ||
        State->needs_split_fallback) {
      return false;
    }
    bool use_llvm_mbb_nums = (State->mode == RunMode::Pipeline35To46);
    State->status = exportMachineFunction(*State->fn, MF, *State->TM,
                                          State->mapping, /*mutated=*/true,
                                          *Out, State->err_msg,
                                          use_llvm_mbb_nums);
    return false;
  }
};

char PyLLVMCaptureRASnapshotPass::ID = 0;

class PyLLVMExecutePass final : public MachineFunctionPass {
public:
  static char ID;
  PassSharedState *State = nullptr;

  explicit PyLLVMExecutePass(PassSharedState *S = nullptr)
      : MachineFunctionPass(ID), State(S) {}

  StringRef getPassName() const override { return "PyLLVM Execute Pass"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    if (State && (State->mode == RunMode::LiveIntervalsOnly ||
                  State->mode == RunMode::MachineScheduler)) {
      AU.addRequired<MachineDominatorTree>();
      AU.addRequired<MachineLoopInfo>();
      AU.addRequired<SlotIndexes>();
      AU.addRequired<LiveIntervals>();
      AU.addRequired<AAResultsWrapperPass>();
    }
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (State->status != PYLLVM_OK || State->needs_split_fallback) return false;

    if (State->mode == RunMode::RoundTrip) {
      if (State->fn->verify && !MF.verify(this, "pyllvm MachineVerifier", /*AbortOnError=*/false)) {
        State->status = PYLLVM_ERR_VERIFIER;
        State->err_msg = "MachineVerifier failed on input MachineFunction";
        return false;
      }
      std::vector<uint32_t> rp(MF.size(), 0u);
      State->status = exportSchedResult(*State->fn, MF, State->mapping, rp,
                                        *State->sched_out, State->err_msg);
      return false;
    }

    if (State->mode == RunMode::ExportRoundTrip ||
        State->mode == RunMode::RegisterCoalescer ||
        State->mode == RunMode::RenameIndependentSubregs ||
        State->mode == RunMode::RegAlloc ||
        State->mode == RunMode::CodeGenPass ||
        State->mode == RunMode::Pipeline35To46) {
      if (State->fn->verify && !MF.verify(this, "pyllvm MachineVerifier", /*AbortOnError=*/false)) {
        State->status = PYLLVM_ERR_VERIFIER;
        State->err_msg = "MachineVerifier failed after pass execution";
        return false;
      }
      bool mutated = (State->mode != RunMode::ExportRoundTrip);
      bool use_llvm_mbb_nums =
          (State->mode == RunMode::Pipeline35To46) ||
          (State->mode == RunMode::CodeGenPass &&
           (State->codegen_pass_id == PYLLVM_PASS_UNREACHABLE_MBB_ELIM ||
            State->codegen_pass_id == PYLLVM_PASS_BRANCH_FOLDER));
      State->status = exportMachineFunction(*State->fn, MF, *State->TM,
                                            State->mapping, mutated,
                                            *State->mir_out, State->err_msg,
                                            use_llvm_mbb_nums);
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
    // ValhallPreRASchedulingStrategy + exact 4 Valhall DAG mutations in 0x1f59ff0 order!
    std::vector<uint32_t> block_max_rp;
    runValhallScheduleOnMF(MF, *State, LIS, MDT, MLI,
                           getAnalysis<AAResultsWrapperPass>().getAAResults(),
                           RCI, &block_max_rp);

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
                         PyLLVMMIRResult *mir_out,
                         char **err_out,
                         uint32_t codegen_pass_id = 0,
                         PyLLVMMIRResult *ra_mir_out = nullptr,
                         PyLLVMMIRResult *vr_mir_out = nullptr) {
  if (!fn) {
    setErr(err_out, "PyLLVMFunction pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  if (fn->num_blocks == 0) {
    if (sched_out) std::memset(sched_out, 0, sizeof(*sched_out));
    if (live_out) std::memset(live_out, 0, sizeof(*live_out));
    if (mir_out) std::memset(mir_out, 0, sizeof(*mir_out));
    if (ra_mir_out) std::memset(ra_mir_out, 0, sizeof(*ra_mir_out));
    if (vr_mir_out) std::memset(vr_mir_out, 0, sizeof(*vr_mir_out));
    return PYLLVM_OK;
  }
  static std::mutex g_pipeline_mutex;
  std::lock_guard<std::mutex> pipeline_lock(g_pipeline_mutex);
  ensureLLVMPassesInitialized();

  const char *stock_ra_env = std::getenv("PYLLVM_STOCK_RAGREEDY");
  const bool use_stock_ra_escalating =
      (mode == RunMode::RegAlloc || mode == RunMode::Pipeline35To46) &&
      (stock_ra_env != nullptr && stock_ra_env[0] == '1');
  const char *valhall_ra_env = std::getenv("PYLLVM_VALHALL_RAGREEDY");
  const bool use_valhall_ra =
      !use_stock_ra_escalating &&
      (mode == RunMode::RegAlloc || mode == RunMode::Pipeline35To46) &&
      !(valhall_ra_env != nullptr && valhall_ra_env[0] == '0');
  const int max_attempts = (use_valhall_ra || use_stock_ra_escalating) ? 2 : 1;

  for (int attempt = 0; attempt < max_attempts; ++attempt) {
    const bool force_stock_ra = use_stock_ra_escalating || (attempt > 0);
    LLVMContext Ctx;
    Module Mod("pyllvm_module", Ctx);
    const bool enable_alloc_prio = (fn->shader_stage == 0);
    const bool lock_32reg_mode =
        (mode == RunMode::RegAlloc && fn->rp_limit > 0 && fn->rp_limit <= 64);
    const bool reserve_mid_bank =
        use_stock_ra_escalating
            ? (attempt == 0 || lock_32reg_mode)
            : ((!use_valhall_ra || force_stock_ra) && lock_32reg_mode);
    const bool init_reserve_mid_bank =
        (mode == RunMode::Pipeline35To46) ? false : reserve_mid_bank;
    ValhallTargetMachine TM(fn->rp_limit ? fn->rp_limit : 128, enable_alloc_prio, init_reserve_mid_bank);
    Mod.setDataLayout(TM.createDataLayout());

    FunctionType *FTy = FunctionType::get(Type::getVoidTy(Ctx), false);
    Function *F = Function::Create(FTy, Function::ExternalLinkage,
                                   fn->name ? fn->name : "shader", &Mod);
    BasicBlock::Create(Ctx, "entry", F);

    PassSharedState State;
    State.fn = fn;
    State.TM = &TM;
    State.mode = mode;
    State.codegen_pass_id = codegen_pass_id;
    State.sched_out = sched_out;
    State.live_out = live_out;
    State.mir_out = mir_out;
    State.ra_mir_out = ra_mir_out;
    State.vr_mir_out = vr_mir_out;

    legacy::PassManager PM;
    PM.add(createTypeBasedAAWrapperPass());
    PM.add(createScopedNoAliasAAWrapperPass());
    PM.add(createBasicAAWrapperPass());
    PM.add(createAAResultsWrapperPass());
    PM.add(new TargetPassConfig(TM, PM));
    PM.add(new MachineModuleInfoWrapperPass(&TM));
    PM.add(new PyLLVMPopulatePass(&State));
    if (mode == RunMode::RegisterCoalescer) {
      const PassInfo *PI = PassRegistry::getPassRegistry()->getPassInfo(&RegisterCoalescerID);
      if (!PI) {
        setErr(err_out, "LLVM RegisterCoalescer pass not registered");
        return PYLLVM_ERR_INTERNAL;
      }
      PM.add(PI->createPass());
    } else if (mode == RunMode::RenameIndependentSubregs) {
      const PassInfo *PI = PassRegistry::getPassRegistry()->getPassInfo(&RenameIndependentSubregsID);
      if (!PI) {
        setErr(err_out, "LLVM RenameIndependentSubregs pass not registered");
        return PYLLVM_ERR_INTERNAL;
      }
      PM.add(PI->createPass());
    } else if (mode == RunMode::RegAlloc) {
      if (use_valhall_ra && !force_stock_ra) {
        PM.add(createValhallRAGreedyPass(/*start_in_32reg_mode=*/true,
                                         /*allow_mode_escalation=*/!lock_32reg_mode,
                                         &State.needs_split_fallback));
      } else {
        PM.add(createGreedyRegisterAllocator());
        if (use_stock_ra_escalating && attempt == 0 && !lock_32reg_mode) {
          PM.add(new PyLLVMCheckSpillEscalationPass(&State));
        }
      }
      if (ra_mir_out) PM.add(new PyLLVMCaptureRASnapshotPass(&State, ra_mir_out));
      PM.add(createVirtRegRewriter(/*ClearVirtRegs=*/true));
      if (vr_mir_out) PM.add(new PyLLVMCaptureRASnapshotPass(&State, vr_mir_out));
      const PassInfo *SSC = PassRegistry::getPassRegistry()->getPassInfo(&StackSlotColoringID);
      if (SSC) PM.add(SSC->createPass());
    } else if (mode == RunMode::CodeGenPass) {
    const void *pid = nullptr;
    const char *pname = "unknown";
    switch (codegen_pass_id) {
      case PYLLVM_PASS_DETECT_DEAD_LANES:
        pid = &DetectDeadLanesID; pname = "DetectDeadLanes"; break;
      case PYLLVM_PASS_PROCESS_IMPLICIT_DEFS:
        pid = &ProcessImplicitDefsID; pname = "ProcessImplicitDefs"; break;
      case PYLLVM_PASS_UNREACHABLE_MBB_ELIM:
        pid = &UnreachableMachineBlockElimID; pname = "UnreachableMachineBlockElim"; break;
      case PYLLVM_PASS_PHI_ELIMINATION:
        pid = &PHIEliminationID; pname = "PHIElimination"; break;
      case PYLLVM_PASS_TWO_ADDRESS_INSTRUCTION:
        pid = &TwoAddressInstructionPassID; pname = "TwoAddressInstructionPass"; break;
      case PYLLVM_PASS_OPTIMIZE_PHIS:
        pid = &OptimizePHIsID; pname = "OptimizePHIs"; break;
      case PYLLVM_PASS_STACK_COLORING:
        pid = &StackColoringID; pname = "StackColoring"; break;
      case PYLLVM_PASS_LOCAL_STACK_SLOT:
        pid = &LocalStackSlotAllocationID; pname = "LocalStackSlotAllocation"; break;
      case PYLLVM_PASS_DEAD_MI_ELIM:
        pid = &DeadMachineInstructionElimID; pname = "DeadMachineInstructionElim"; break;
      case PYLLVM_PASS_MACHINE_LICM:
        pid = &MachineLICMID; pname = "MachineLICM"; break;
      case PYLLVM_PASS_MACHINE_CSE:
        pid = &MachineCSEID; pname = "MachineCSE"; break;
      case PYLLVM_PASS_MACHINE_SINKING:
        pid = &MachineSinkingID; pname = "MachineSinking"; break;
      case PYLLVM_PASS_PEEPHOLE_OPT:
        pid = &PeepholeOptimizerID; pname = "PeepholeOptimizer"; break;
      case PYLLVM_PASS_EARLY_TAIL_DUPLICATE:
        pid = &EarlyTailDuplicateID; pname = "EarlyTailDuplicate"; break;
      case PYLLVM_PASS_MACHINE_BLOCK_PLACEMENT:
        // Mali's early SSA MachineBlockPlacement does not rotate loop latches
        // before loop headers (0/8 multi-block loops rotated across 100 cached
        // shaders). Setting MinSize on the synthetic wrapper Function disables
        // LLVM 15's speculative rotateLoop while keeping CFG chain layout and
        // terminator rewriting intact (100/100 exact).
        F->addFnAttr(Attribute::MinSize);
        pid = &MachineBlockPlacementID; pname = "MachineBlockPlacement"; break;
      case PYLLVM_PASS_POST_MACHINE_SCHEDULER:
        PM.add(createValhallPostMachineSchedulerPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_POST_RA_MACHINE_SINKING:
        pid = &PostRAMachineSinkingID; pname = "PostRAMachineSinking"; break;
      case PYLLVM_PASS_SHRINK_WRAP:
        pid = &ShrinkWrapID; pname = "ShrinkWrap"; break;
      case PYLLVM_PASS_PEI:
        pid = &PrologEpilogCodeInserterID; pname = "PEI"; break;
      case PYLLVM_PASS_MACHINE_COPY_PROPAGATION:
        pid = &MachineCopyPropagationID; pname = "MachineCopyPropagation"; break;
      case PYLLVM_PASS_EXPAND_POST_RA:
        pid = &ExpandPostRAPseudosID; pname = "ExpandPostRA"; break;
      case PYLLVM_PASS_BRANCH_FOLDER:
        pid = &BranchFolderPassID; pname = "BranchFolderPass"; break;
      case PYLLVM_PASS_POST_RA_TAIL_DUPLICATE:
        pid = &TailDuplicateID; pname = "TailDuplicate"; break;
      case PYLLVM_PASS_VALHALL_INSTRUCTION_PATCHER:
        PM.add(createValhallInstructionPatcherPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_SPILL_VECTORIZER:
        PM.add(createValhallSpillVectorizerPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_LEGALIZE_EMPTY_BLOCKS:
        PM.add(createValhallLegalizeEmptyBlocksPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_PRE_ANTIDEP_SCHED:
        PM.add(createValhallPreAntiDepSchedPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_CONVERGENCE:
        PM.add(createValhallConvergencePass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_MALI_FI_ELIMINATION:
        PM.add(createMaliFIEliminationPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_FINALIZE:
        PM.add(createValhallFinalizePass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_POSTRA_OPTIMIZE_NODE:
        PM.add(createValhallPostRAOptimizeNodePass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_SINGLE_BACK_EDGE:
        PM.add(createValhallSingleBackEdgePass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_EXPAND_VIEWPORT_TRANSFORM:
        PM.add(createValhallExpandViewportTransformPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_FIXED_WAITS:
        PM.add(createValhallFixedWaitsPass());
        pid = nullptr;
        break;
      case PYLLVM_PASS_VALHALL_STATIC_INSTR_COUNT:
        PM.add(createValhallStaticInstrCountPass());
        pid = nullptr;
        break;
      default:
        setErr(err_out, "Unknown PyLLVMCodeGenPass ID");
        return PYLLVM_ERR_INVALID_INPUT;
    }
    if (pid) {
      const PassInfo *PI = PassRegistry::getPassRegistry()->getPassInfo(pid);
      if (!PI) {
        setErr(err_out, std::string("LLVM pass not registered: ") + pname);
        return PYLLVM_ERR_INTERNAL;
      }
      PM.add(PI->createPass());
    }
  } else if (mode == RunMode::Pipeline35To46) {
    auto addRegistered = [&](const void *id, const char *name) -> bool {
      const PassInfo *PI = PassRegistry::getPassRegistry()->getPassInfo(id);
      if (!PI) {
        setErr(err_out, std::string("LLVM pass not registered: ") + name);
        return false;
      }
      PM.add(PI->createPass());
      return true;
    };
    if (!addRegistered(&DetectDeadLanesID, "DetectDeadLanes")) return PYLLVM_ERR_INTERNAL;
    if (!addRegistered(&ProcessImplicitDefsID, "ProcessImplicitDefs")) return PYLLVM_ERR_INTERNAL;
    if (!addRegistered(&UnreachableMachineBlockElimID, "UnreachableMachineBlockElim")) return PYLLVM_ERR_INTERNAL;
    if (!addRegistered(&PHIEliminationID, "PHIElimination")) return PYLLVM_ERR_INTERNAL;
    if (!addRegistered(&TwoAddressInstructionPassID, "TwoAddressInstructionPass")) return PYLLVM_ERR_INTERNAL;
    if (!addRegistered(&RegisterCoalescerID, "RegisterCoalescer")) return PYLLVM_ERR_INTERNAL;
    if (!addRegistered(&RenameIndependentSubregsID, "RenameIndependentSubregs")) return PYLLVM_ERR_INTERNAL;
    PM.add(new PyLLVMValhallSchedPass(&State));
    if (use_valhall_ra && !force_stock_ra) {
      PM.add(createValhallRAGreedyPass(/*start_in_32reg_mode=*/true,
                                       /*allow_mode_escalation=*/true,
                                       &State.needs_split_fallback));
    } else {
      if (use_stock_ra_escalating && reserve_mid_bank) {
        PM.add(new PyLLVMSetRegModePass(&State, /*Reserve=*/true));
      }
      PM.add(createGreedyRegisterAllocator());
      if (use_stock_ra_escalating && attempt == 0 && !lock_32reg_mode) {
        PM.add(new PyLLVMCheckSpillEscalationPass(&State));
      }
    }
    if (ra_mir_out) PM.add(new PyLLVMCaptureRASnapshotPass(&State, ra_mir_out));
    PM.add(createVirtRegRewriter(/*ClearVirtRegs=*/true));
    if (vr_mir_out) PM.add(new PyLLVMCaptureRASnapshotPass(&State, vr_mir_out));
    const PassInfo *SSC = PassRegistry::getPassRegistry()->getPassInfo(&StackSlotColoringID);
    if (SSC) PM.add(SSC->createPass());
  }
  PM.add(new PyLLVMExecutePass(&State));
  PM.run(Mod);

  if (State.needs_split_fallback && attempt + 1 < max_attempts) {
    if (ra_mir_out) pyllvm_free_mir_result(ra_mir_out);
    if (vr_mir_out) pyllvm_free_mir_result(vr_mir_out);
    if (mir_out) pyllvm_free_mir_result(mir_out);
    continue;
  }
  if (State.status != PYLLVM_OK) {
    setErr(err_out, State.err_msg.empty() ? "pyllvm pass execution failed"
                                          : State.err_msg);
  }
  return State.status;
  }
  return PYLLVM_ERR_INTERNAL;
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
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RoundTrip, out, nullptr, nullptr, err_out);
}

int pyllvm_export_roundtrip_mir(const PyLLVMFunction *fn,
                                PyLLVMMIRResult *out,
                                char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::ExportRoundTrip, nullptr, nullptr, out, err_out);
}

int pyllvm_run_live_intervals(const PyLLVMFunction *fn,
                              PyLLVMLiveInfoResult *out,
                              char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMLiveInfoResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::LiveIntervalsOnly, nullptr,
                             out, nullptr, err_out);
}

int pyllvm_run_machine_scheduler(const PyLLVMFunction *fn,
                                 PyLLVMSchedResult *out,
                                 char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMSchedResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::MachineScheduler, out,
                             nullptr, nullptr, err_out);
}

int pyllvm_run_register_coalescer(const PyLLVMFunction *fn,
                                  PyLLVMMIRResult *out,
                                  char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RegisterCoalescer, nullptr,
                             nullptr, out, err_out);
}

int pyllvm_run_rename_independent_subregs(const PyLLVMFunction *fn,
                                          PyLLVMMIRResult *out,
                                          char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RenameIndependentSubregs, nullptr,
                             nullptr, out, err_out);
}

int pyllvm_run_regalloc(const PyLLVMFunction *fn,
                        PyLLVMMIRResult *out,
                        char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RegAlloc, nullptr,
                             nullptr, out, err_out);
}

int pyllvm_run_codegen_pass(const PyLLVMFunction *fn,
                            uint32_t pass_id,
                            PyLLVMMIRResult *out,
                            char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::CodeGenPass, nullptr,
                             nullptr, out, err_out, pass_id);
}

int pyllvm_run_pipeline_35_to_46(const PyLLVMFunction *fn,
                                 PyLLVMMIRResult *out,
                                 char **err_out) {
  if (!out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult out pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::Pipeline35To46, nullptr,
                             nullptr, out, err_out);
}

int pyllvm_run_regalloc_with_ra_snapshot(const PyLLVMFunction *fn,
                                         PyLLVMMIRResult *ra_out,
                                         PyLLVMMIRResult *out,
                                         char **err_out) {
  if (!ra_out || !out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult output pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RegAlloc, nullptr,
                             nullptr, out, err_out, 0, ra_out);
}

int pyllvm_run_pipeline_35_to_46_with_ra_snapshot(const PyLLVMFunction *fn,
                                                  PyLLVMMIRResult *ra_out,
                                                  PyLLVMMIRResult *out,
                                                  char **err_out) {
  if (!ra_out || !out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult output pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::Pipeline35To46, nullptr,
                             nullptr, out, err_out, 0, ra_out);
}

int pyllvm_run_regalloc_with_snapshots(const PyLLVMFunction *fn,
                                       PyLLVMMIRResult *ra_out,
                                       PyLLVMMIRResult *vr_out,
                                       PyLLVMMIRResult *out,
                                       char **err_out) {
  if (!ra_out || !vr_out || !out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult output pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::RegAlloc, nullptr,
                             nullptr, out, err_out, 0, ra_out, vr_out);
}

int pyllvm_run_pipeline_35_to_46_with_snapshots(const PyLLVMFunction *fn,
                                                PyLLVMMIRResult *ra_out,
                                                PyLLVMMIRResult *vr_out,
                                                PyLLVMMIRResult *out,
                                                char **err_out) {
  if (!ra_out || !vr_out || !out) {
    pyllvm::setErr(err_out, "PyLLVMMIRResult output pointer is null");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  return pyllvm::runPipeline(fn, pyllvm::RunMode::Pipeline35To46, nullptr,
                             nullptr, out, err_out, 0, ra_out, vr_out);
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

void pyllvm_free_mir_result(PyLLVMMIRResult *res) {
  if (!res) return;
  std::free(res->string_arena);
  std::free(res->frame_objects);
  std::free(res->vregs);
  std::free(res->operands);
  std::free(res->instrs);
  std::free(res->blocks);
  std::free(res->succs);
  std::free(res->succ_probs);
  std::free(res->liveins);
  std::free(res->preds);
  std::memset(res, 0, sizeof(*res));
}

void pyllvm_free_string(char *s) { std::free(s); }

}  // extern "C"
