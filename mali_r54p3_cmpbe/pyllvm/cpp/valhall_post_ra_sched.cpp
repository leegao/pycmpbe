// ValhallPostMachineScheduler: native C++17 MachineFunctionPass mirroring
// Valhall::createValhallPostMachineScheduler (libGLES_mali.so RVA 0x1f84c80):
//   - ScheduleDAGMIValhall (startBlock 0x1f8e140, enterRegion 0x1f8ede0,
//     exitRegion 0x1f8f870, schedule 0x1f8fcd0) with AggressiveAntiDepBreaker
//   - ValhallMachineSchedStrategy (initialize 0x1f85080, pickNode 0x1f87550,
//     schedNode 0x1f87f30, releaseTopNode 0x1f89300, compareMessagePassing
//     0x1f8bbb0, compareHeight 0x1f8bd60, delayFlushes 0x1f8bdc0,
//     compareRecentDefOfUses 0x1f8be40, getDefCycles 0x1f8c610)
//   - StagingRegisterTracker (needsWaitBefore 0x1f8c040)
//   - ValhallVectorLoadOrderDAGMutation (0x1f81420)

#include "valhall_post_ra_sched.h"
#include "mali_antidep_breaker.h"
#include "valhall_target.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/CodeGen/AntiDepBreaker.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/ScheduleDAG.h"
#include "llvm/CodeGen/ScheduleDAGInstrs.h"
#include "llvm/CodeGen/ScheduleDAGMutation.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llvm {
// Exported by libLLVMCodeGen.a (AggressiveAntiDepBreaker.cpp.o).
AntiDepBreaker *createAggressiveAntiDepBreaker(
    MachineFunction &MFi, const RegisterClassInfo &RCI,
    TargetSubtargetInfo::RegClassVector &CriticalPathRCs);
}  // namespace llvm

using namespace llvm;

namespace pyllvm {

namespace {

// Exact default from libGLES_mali.so _GLOBAL__sub_I_ValhallTargetMachine.cpp
// (0x1f70ea0: mov w10, 0x19 -> valhall-msg-latency = 25).
static constexpr unsigned kValhallMsgLatency = 25u;
// Exact default from libGLES_mali.so _GLOBAL__sub_I_ValhallTargetMachine.cpp
// (0x1f70ef0: valhall-msg-latency-factor = 0.6f, applied to ATEST-tracked succs).
static constexpr float kValhallMsgLatencyFactor = 0.6f;
static constexpr unsigned kValhallSfuLatency = 2u;

// ---------------------------------------------------------------------------
// Opcode classification helpers (matching InstructionDB::getMsgPassInstrInfo)
// ---------------------------------------------------------------------------

/// Returns true if `MI` has Valhall clause type 1 (64-bit integer ALU clause).
/// Decoded directly from `ValhallInsts @ 0x300fd18` via `getClauseTy @ 0x23df110`
/// in `libGLES_mali.so` (exactly 155 opcodes, all 64-bit int/bit/shift/shadd/seg).
static bool isClauseTy1Instr(const MachineInstr &MI, const ValhallInstrInfo *VTII) {
  const auto *m = VTII ? VTII->getOpcodeMeta(MI.getOpcode()) : nullptr;
  if (!m || m->name.empty()) return false;
  llvm::StringRef n(m->name);
  if (!(n.endswith("_i64") || n.endswith("_s64") || n.endswith("_u64"))) return false;
  static const char *const kPrefixes[] = {
      "IADD_", "IMUL_", "ISUB_", "ARSHIFT_", "LROT_", "LSHIFT_",
      "RROT_", "RSHIFT_", "SEG_ADD_", "SEG_SUB_", "SHADD_",
      "NOT_", "AND_", "OR_", "XOR_",
  };
  for (const char *p : kPrefixes) {
    if (n.startswith(p)) return true;
  }
  return false;
}

/// Mirrors `ValhallInstrInfo::avoidDelayingDiscardModOver` (`0x1efebc0`).
/// Returns true for TEX / VAR_TEX instructions without explicit non-default
/// LOD modifier (i.e., computed-LOD texture ops that cannot have discard-mod
/// delayed past them without risking derivative corruption).
static bool avoidDelayingDiscardModOver(const MachineInstr &MI,
                                        const ValhallInstrInfo *VTII) {
  const auto *m = VTII ? VTII->getOpcodeMeta(MI.getOpcode()) : nullptr;
  if (!m || m->name.empty()) return false;
  if (!(m->flags & PYLLVM_OPF_IS_MSG_PASS)) return false;
  llvm::StringRef n(m->name);
  if (n.startswith("ATEST") || n.startswith("BLEND_") || n.startswith("ZS_EMIT")) {
    return false;
  }
  if (n.startswith("TEX_") || n.startswith("VAR_TEX")) {
    // TEX/VAR_TEX with computed LOD (no explicit LOD_ZERO/EXPLICIT) returns true.
    return !n.contains("_LOD_") && !n.contains("FETCH");
  }
  return false;
}

/// Operand-buffer flush state tracked per scheduling region (`+0x448` in
/// `ValhallMachineSchedStrategy`, updated by `getOpdBuffFlushes @ 0x1f8c3b0`).
struct OBFlushState {
  uint32_t FlushFlags = 0;       // +0x448: bit 0 = flush before, bit 1 = flush after
  uint32_t PrevWasClauseTy1 = 0; // +0x44c: 1 if previously scheduled MI had clauseTy == 1
};

static bool isBlendInstr(const MachineInstr &MI, const ValhallInstrInfo *VTII) {
  StringRef name = VTII->getOpcodeName(MI.getOpcode());
  return name.startswith("BLEND_FRAG");
}

static bool isMsgPassInstr(const MachineInstr &MI, const ValhallInstrInfo *VTII) {
  if (MI.isMetaInstruction()) return false;
  StringRef name = VTII->getOpcodeName(MI.getOpcode());
  if (name.startswith("PSEUDO_LOAD_") || name.startswith("PSEUDO_STORE_")) {
    return true;
  }
  if (MI.isPseudo()) return false;
  const auto *meta = VTII->getOpcodeMeta(MI.getOpcode());
  if (meta && (meta->flags & PYLLVM_OPF_IS_MSG_PASS)) return true;
  if (name.startswith("LD_UBO") || name.startswith("LD_FAU") ||
      name.startswith("LD_SHADER")) {
    return false;
  }
  return name.startswith("LOAD_") || name.startswith("STORE_") ||
         name.startswith("LD_") || name.startswith("ST_") ||
         name.startswith("LEA_ATTR") || name.startswith("LEA_BUF") ||
         name.startswith("LEA_TEX") || name.startswith("TEX_") ||
         name.startswith("ATOM_") || name.startswith("ATOM1_") ||
         name.startswith("BLEND_") || name.startswith("ATEST") ||
         name.startswith("ZS_EMIT") || name.startswith("BARRIER") ||
         name.startswith("SEG_ADD") || name.startswith("SEG_SUB");
}

static bool isSfuPipeInstr(const MachineInstr &MI, const ValhallInstrInfo *VTII) {
  // Exact table of all 508 opcodes with InstructionDB::getPipeType(opc, STI) == 3 (pipe_raw in {3,5,6})
  // extracted directly from libGLES_mali.so ValhallInsts @ 0x300fd18 (0x23df060).
  static constexpr const char *kPipe3Opcodes[] = {
#include "valhall_pipe3_opcodes.inc"
  };
  static constexpr size_t kNumPipe3 = sizeof(kPipe3Opcodes) / sizeof(kPipe3Opcodes[0]);
  StringRef name = VTII->getOpcodeName(MI.getOpcode());
  return std::binary_search(kPipe3Opcodes, kPipe3Opcodes + kNumPipe3, name,
                            [](StringRef a, StringRef b) { return a < b; });
}

/// Returns true if `MI` is a cross-lane / convergent instruction whose data
/// ancestors must be prioritized in fragment shaders (ValhallMachineSchedStrategy
/// + 0x410 CrossLaneAncestorsTracker, libGLES_mali.so 0x1f85920 / 0x1f87c90).
static bool isCrossLaneOp(const MachineInstr &MI, const ValhallInstrInfo *VTII) {
  if (MI.isConvergent()) return true;
  StringRef name = VTII->getOpcodeName(MI.getOpcode());
  if (name.startswith("TEX_") && name.contains("_CONV")) return true;
  if (name.startswith("BARRIER") || name.startswith("SUBGROUP_") ||
      name.startswith("QUAD_") || name.startswith("BALLOT") ||
      name.startswith("CLUSTER_") || name.startswith("DDX") ||
      name.startswith("DDY") || name.startswith("FDPD")) {
    return true;
  }
  return false;
}

static bool isFragmentMF(const MachineFunction &MF, const ValhallInstrInfo *VTII) {
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      StringRef name = VTII->getOpcodeName(MI.getOpcode());
      if (name.startswith("LD_VAR_") || name.startswith("BLEND_FRAG") ||
          name.startswith("ATEST") || name.startswith("ZS_EMIT") ||
          name.startswith("DISCARD")) {
        return true;
      }
    }
  }
  return false;
}

/// Returns true if operand `OpIdx` of `MI` is a Valhall staging register
/// (explicit physical GPR/pair/quad/half def of a message-passing instruction).
static bool isStagingDefOperand(const MachineInstr &MI, unsigned OpIdx,
                                const ValhallInstrInfo *VTII,
                                const ValhallRegisterInfo *VTRI) {
  if (!isMsgPassInstr(MI, VTII)) return false;
  if (OpIdx >= MI.getNumOperands()) return false;
  const MachineOperand &MO = MI.getOperand(OpIdx);
  if (!MO.isReg() || !MO.isDef() || MO.isImplicit()) return false;
  Register R = MO.getReg();
  if (!R.isPhysical()) return false;
  const char *rname = VTRI->getName(R);
  if (!rname) return false;
  // GPRs ($h*, $hp*, $r*, $d*, $p*, $q*, $t*, $s*, $sep*, $o*): exclude
  // special/uniform regs like $sample*, $threadlocalpointer*, $ur*, $ud*.
  auto isDigit = [](char c) { return c >= '0' && c <= '9'; };
  char c0 = rname[0], c1 = rname[1];
  if (c0 == 'r' || c0 == 'd' || c0 == 'p' || c0 == 'q' || c0 == 't' || c0 == 'o') {
    return isDigit(c1);
  }
  if (c0 == 'h') {
    return isDigit(c1) || (c1 == 'p' && isDigit(rname[2]));
  }
  if (c0 == 's') {
    return isDigit(c1) || (c1 == 'e' && rname[2] == 'p' && isDigit(rname[3]));
  }
  return false;
}

/// Collects deduplicated RegUnits used (read) by `MI`.
static void getRegUnitUses(const MachineInstr &MI,
                           const TargetRegisterInfo *TRI,
                           SmallVectorImpl<unsigned> &Out) {
  Out.clear();
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.readsReg()) continue;
    Register R = MO.getReg();
    if (!R.isPhysical()) continue;
    for (MCRegUnitIterator U(R, TRI); U.isValid(); ++U) {
      unsigned unit = *U;
      if (std::find(Out.begin(), Out.end(), unit) == Out.end()) {
        Out.push_back(unit);
      }
    }
  }
}

/// Checks if a physical register touches Bank 2 ($r16..$r47) to determine
/// 32-reg vs 64-reg mode (ValhallMachineFunctionInfo::adjustToMatchingRegMode).
static bool touchesMidBank(Register R, const ValhallRegisterInfo *VTRI) {
  return R.isPhysical() && VTRI && VTRI->isMidBankReg(R.asMCReg());
}

static bool mfUsesMidBank(const MachineFunction &MF,
                          const ValhallRegisterInfo *VTRI) {
  for (const MachineBasicBlock &MBB : MF) {
    for (const auto &LI : MBB.liveins()) {
      if (touchesMidBank(LI.PhysReg, VTRI)) return true;
    }
    for (const MachineInstr &MI : MBB) {
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && touchesMidBank(MO.getReg(), VTRI)) return true;
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// StagingRegisterTracker (0x1f8c040 + schedNode 0x1f87f30)
// ---------------------------------------------------------------------------

class StagingRegisterTracker {
public:
  void init(unsigned NumRegUnits) {
    ActiveUnits_.resize(NumRegUnits, false);
    ActiveUnits_.reset();
    UnitToReg_.clear();
  }

  Register getActiveRegForUnit(unsigned Unit) const {
    auto It = UnitToReg_.find(Unit);
    return (It != UnitToReg_.end()) ? It->second : Register();
  }

  void clear() {
    ActiveUnits_.reset();
    UnitToReg_.clear();
  }

  void addStagingReg(Register R, const TargetRegisterInfo *TRI) {
    if (!R.isPhysical()) return;
    for (MCRegUnitIterator U(R, TRI); U.isValid(); ++U) {
      if (*U < ActiveUnits_.size()) {
        ActiveUnits_.set(*U);
        // Mirror ScheduleDAGMIValhall::enterRegion (0x1f8f5f4..0x1f8f600):
        // SmallDenseMap::insert / try_emplace keeps the first predecessor's
        // staging register mapping instead of overwriting it.
        UnitToReg_.try_emplace(*U, R);
      }
    }
  }

  /// Mirrors StagingRegisterTracker::needsWaitBefore (0x1f8c040).
  bool needsWaitBefore(const MachineInstr &MI,
                       const TargetRegisterInfo *TRI) const {
    if (UnitToReg_.empty()) return false;
    for (const MachineOperand &MO : MI.operands()) {
      if (!MO.isReg()) continue;
      Register R = MO.getReg();
      if (!R.isPhysical()) continue;
      for (MCRegUnitIterator U(R, TRI); U.isValid(); ++U) {
        if (*U < ActiveUnits_.size() && ActiveUnits_.test(*U)) return true;
      }
    }
    return false;
  }

  /// Updates tracker after scheduling `MI` (mirrors schedNode 0x1f87f30).
  void updateAfterSched(const MachineInstr &MI, const ValhallInstrInfo *VTII,
                        const ValhallRegisterInfo *VTRI) {
    // 1. Any register operand touching an active staging RegUnit completes
    //    (waits on) the entire staging register associated with that unit.
    if (!UnitToReg_.empty()) {
      SmallVector<Register, 4> CompletedRegs;
      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isReg()) continue;
        Register R = MO.getReg();
        if (!R.isPhysical()) continue;
        for (MCRegUnitIterator U(R, VTRI); U.isValid(); ++U) {
          if (*U < ActiveUnits_.size() && ActiveUnits_.test(*U)) {
            auto It = UnitToReg_.find(*U);
            if (It != UnitToReg_.end()) {
              CompletedRegs.push_back(It->second);
            }
          }
        }
      }
      for (Register StReg : CompletedRegs) {
        for (MCRegUnitIterator U(StReg, VTRI); U.isValid(); ++U) {
          if (*U < ActiveUnits_.size()) ActiveUnits_.reset(*U);
          UnitToReg_.erase(*U);
        }
      }
    }

    // 2. Record newly launched staging def registers of message-passing instrs.
    if (isMsgPassInstr(MI, VTII)) {
      for (unsigned i = 0, e = MI.getNumOperands(); i < e; ++i) {
        if (!isStagingDefOperand(MI, i, VTII, VTRI)) continue;
        Register R = MI.getOperand(i).getReg();
        for (MCRegUnitIterator U(R, VTRI); U.isValid(); ++U) {
          if (*U < ActiveUnits_.size()) {
            ActiveUnits_.set(*U);
            UnitToReg_[*U] = R;
          }
        }
      }
    }
  }

private:
  BitVector ActiveUnits_;
  DenseMap<unsigned, Register> UnitToReg_;
};

// ---------------------------------------------------------------------------
// ValhallVectorLoadOrderDAGMutation (0x1f81420)
// ---------------------------------------------------------------------------

class PostRAVectorLoadOrderMutation final : public ScheduleDAGMutation {
public:
  explicit PostRAVectorLoadOrderMutation(const ValhallInstrInfo *TII)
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
      if (ok) Chains.push_back({Loads.front(), Loads.back()});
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

// ---------------------------------------------------------------------------
// DiscardPathTracker (mirrors llvm::Mali::DiscardPathTrackerBase 0x1f893f0,
// propagateDiscard 0x1f89970, compareTrackedPaths 0x2425040)
// ---------------------------------------------------------------------------

class DiscardPathTracker {
public:
  enum class Kind { Discard, Atest, ZsEmit };

  explicit DiscardPathTracker(Kind K) : Kind_(K) {}

  void initialize(const ScheduleDAGMI &DAG, const ValhallInstrInfo *VTII) {
    Ranks_.clear();
    SmallVector<const SUnit *, 8> Roots;
    for (const SUnit &SU : DAG.SUnits) {
      if (SU.isBoundaryNode() || !SU.getInstr()) continue;
      if (matches(*SU.getInstr(), VTII)) {
        Roots.push_back(&SU);
      }
    }
    if (Roots.empty()) return;

    // Sort roots by ascending ancestor-cone size (libGLES_mali.so 0x1f89ab0 /
    // 0x24251c0 / 0x24252a0) so smaller discard/atest/zs_emit cones finish first.
    DenseMap<const SUnit *, uint32_t> ConeCache;
    auto getConeSize = [&](const SUnit *SU) -> uint32_t {
      auto It = ConeCache.find(SU);
      if (It != ConeCache.end()) return It->second;
      SmallPtrSet<const SUnit *, 32> Visited;
      uint32_t sz = countAncestors(SU, Visited);
      ConeCache[SU] = sz;
      return sz;
    };
    std::stable_sort(Roots.begin(), Roots.end(),
                     [&](const SUnit *A, const SUnit *B) {
                       return getConeSize(A) < getConeSize(B);
                     });

    uint32_t rank = 1u;
    for (const SUnit *Root : Roots) {
      propagateDiscard(Root, rank);
      ++rank;
    }
  }

  bool isTracked(const SUnit *SU) const {
    return SU && Ranks_.count(SU) != 0;
  }

  uint32_t getRank(const SUnit *SU) const {
    auto It = Ranks_.find(SU);
    return (It != Ranks_.end()) ? It->second : ~0u;
  }

  /// Mirrors DiscardPathTrackerBase::compareTrackedPaths (0x2425040).
  /// Returns 1 if A wins, 2 if B wins, 0 if tied or neither is tracked.
  int compareTrackedPaths(const SUnit *A, const SUnit *B) const {
    auto ItA = Ranks_.find(A);
    auto ItB = Ranks_.find(B);
    bool hasA = (ItA != Ranks_.end());
    bool hasB = (ItB != Ranks_.end());
    if (!hasA && !hasB) return 0;
    if (hasA && !hasB) return 1;
    if (!hasA && hasB) return 2;
    if (ItA->second != ItB->second) {
      return (ItA->second < ItB->second) ? 1 : 2;
    }
    return 0;
  }

private:
  bool matches(const MachineInstr &MI, const ValhallInstrInfo *VTII) const {
    StringRef name = VTII->getOpcodeName(MI.getOpcode());
    switch (Kind_) {
      case Kind::Discard:
        return name.startswith("DISCARD");
      case Kind::Atest:
        return name.startswith("ATEST");
      case Kind::ZsEmit:
        return name.startswith("ZS_EMIT");
    }
    return false;
  }

  static uint32_t countAncestors(const SUnit *SU,
                                 SmallPtrSetImpl<const SUnit *> &Visited) {
    if (!SU || SU->isBoundaryNode()) return 0;
    if (!Visited.insert(SU).second) return 0;
    uint32_t sum = 0;
    for (const SDep &P : SU->Preds) {
      sum += countAncestors(P.getSUnit(), Visited);
    }
    return sum + 1u;
  }

  /// Mirrors DiscardPathTrackerBase::propagateDiscard (0x1f89970):
  /// recurses over Data, Anti, Output, and non-Weak/non-Cluster Order preds.
  void propagateDiscard(const SUnit *SU, uint32_t Rank) {
    if (!SU || SU->isBoundaryNode()) return;
    auto It = Ranks_.find(SU);
    if (It != Ranks_.end() && It->second <= Rank) return;
    Ranks_[SU] = Rank;
    for (const SDep &P : SU->Preds) {
      if (P.isWeak() || P.isCluster()) continue;
      propagateDiscard(P.getSUnit(), Rank);
    }
  }

  Kind Kind_;
  DenseMap<const SUnit *, uint32_t> Ranks_;
};

// ---------------------------------------------------------------------------
// ValhallPostRASchedStrategy (mirrors ValhallMachineSchedStrategy 0x1f85080+)
// ---------------------------------------------------------------------------

class ValhallPostRASchedStrategy final : public MachineSchedStrategy {
public:
  ValhallPostRASchedStrategy(const ValhallInstrInfo *VTII,
                             const ValhallRegisterInfo *VTRI)
      : VTII_(VTII), VTRI_(VTRI) {}

  void setFirstRegionInBB(bool V) { IsFirstRegionInBB_ = V; }
  void setEnableCrossLane(bool V) { EnableCrossLane_ = V; }

  void resetStagingForRegion() {
    if (!StagingInited_) {
      StagingTracker_.init(VTRI_->getNumRegUnits());
      StagingInited_ = true;
    } else {
      StagingTracker_.clear();
    }
  }

  void seedCrossBlockStaging(const MachineBasicBlock *MBB) {
    resetStagingForRegion();
    if (!MBB || MBB->pred_empty() || MBB->livein_empty()) return;
    // Mirror ScheduleDAGMIValhall::enterRegion (0x1f8ede0 lines 124-260):
    // simulate StagingRegisterTracker forward through each predecessor block
    // so any read/write of ANY sub-register of a wide staging def (e.g. $r15
    // draining $q6) properly clears the entire staging register before MBB entry.
    for (const MachineBasicBlock *Pred : MBB->predecessors()) {
      StagingRegisterTracker PredTracker;
      PredTracker.init(VTRI_->getNumRegUnits());
      for (const MachineInstr &MI : *Pred) {
        if (MI.isDebugInstr() || MI.isMetaInstruction()) continue;
        PredTracker.updateAfterSched(MI, VTII_, VTRI_);
      }
      for (const auto &LI : MBB->liveins()) {
        Register LIReg = LI.PhysReg;
        if (!LIReg.isPhysical()) continue;
        // Mirror ScheduleDAGMIValhall::enterRegion (0x1f8ede0 lines 154-170):
        // respect LI.LaneMask via MCRegUnitMaskIterator so dead subregisters
        // of partially live super-registers (e.g. $q20:0x3F excluding $r43)
        // do not spuriously seed active staging registers into MBB.
        for (MCRegUnitMaskIterator U(LIReg, VTRI_); U.isValid(); ++U) {
          LaneBitmask Mask = (*U).second;
          if (Mask.any() && (Mask & LI.LaneMask).none()) continue;
          Register SReg = PredTracker.getActiveRegForUnit((*U).first);
          if (SReg.isValid()) {
            StagingTracker_.addStagingReg(SReg, VTRI_);
          }
        }
      }
    }
  }

  void initPolicy(MachineBasicBlock::iterator, MachineBasicBlock::iterator,
                  unsigned) override {}

  bool shouldTrackPressure() const override { return false; }

  void initialize(ScheduleDAGMI *DAG) override {
    DAG_ = DAG;
    ReadyQ_.clear();
    RegUnitUses_.clear();
    DefLiveCounts_.clear();
    DefCycleMap_.clear();
    CurrCycle_ = 0;
    RegionInstrCount_ = 0;
    OBFlushState_ = {};
    CrossLaneRemaining_ = 0;
    AfterCrossLane_ = false;
    SawPostCrossLaneNoWait_ = false;
    if (!StagingInited_) {
      StagingTracker_.init(VTRI_->getNumRegUnits());
      StagingInited_ = true;
    }

    // 0. Three-tier DiscardPathTrackers (ValhallMachineSchedStrategy +0x380,
    //    +0x3b0, +0x3e0 in libGLES_mali.so 0x1f84cd4..0x1f84d80).
    const size_t N = DAG->SUnits.size();
    DiscardTracker_.initialize(*DAG, VTII_);
    AtestTracker_.initialize(*DAG, VTII_);
    ZsEmitTracker_.initialize(*DAG, VTII_);

    // 0b. CrossLaneAncestorsTracker (mirrors ValhallMachineSchedStrategy + 0x410,
    //     libGLES_mali.so 0x1f85920 / 0x1f89880): in fragment shaders, when
    //     DAG+0xb50 (EnableCrossLane_) is set, mark convergent / implicit-derivative
    //     ops and all their non-Weak/non-Cluster predecessor ancestors.
    CrossLaneAncestors_.assign(N, 0);
    if (EnableCrossLane_ && isFragmentMF(DAG->MF, VTII_)) {
      SmallVector<SUnit *, 32> worklist;
      for (SUnit &SU : DAG->SUnits) {
        if (SU.isBoundaryNode() || !SU.getInstr() || SU.NodeNum >= N) continue;
        if (isCrossLaneOp(*SU.getInstr(), VTII_)) {
          if (!CrossLaneAncestors_[SU.NodeNum]) {
            CrossLaneAncestors_[SU.NodeNum] = 1;
            worklist.push_back(&SU);
          }
        }
      }
      while (!worklist.empty()) {
        SUnit *cur = worklist.pop_back_val();
        for (const SDep &P : cur->Preds) {
          if (P.isWeak() || P.isCluster()) continue;
          SUnit *psu = P.getSUnit();
          if (!psu || psu->isBoundaryNode() || psu->NodeNum >= N) continue;
          if (!CrossLaneAncestors_[psu->NodeNum]) {
            CrossLaneAncestors_[psu->NodeNum] = 1;
            worklist.push_back(psu);
          }
        }
      }
    }
    for (uint8_t v : CrossLaneAncestors_) {
      if (v) CrossLaneRemaining_++;
    }

    // 1. Compute per-definition LiveCounts (ValhallMachineSchedStrategy::initialize
    //    0x1f85080 lines 700-1490: +0x348 DefLiveCounts_, +0x360 LiveCounts_).
    //    Seed live-out RegUnits at RegionEnd with -1 (never last-use inside region),
    //    then walk backwards from RegionEnd to RegionBegin recording each MI's
    //    per-def remaining use count before erasing the unit and counting uses.
    {
      MachineBasicBlock *MBB = (DAG->begin() != DAG->end()) ? DAG->begin()->getParent() : nullptr;
      BitVector LiveOut(VTRI_->getNumRegUnits(), false);
      if (MBB) {
        for (const MachineBasicBlock *Succ : MBB->successors()) {
          for (const auto &LI : Succ->liveins()) {
            if (!LI.PhysReg) continue;
            for (MCRegUnitIterator U(LI.PhysReg, VTRI_); U.isValid(); ++U) {
              if (*U < LiveOut.size()) LiveOut.set(*U);
            }
          }
        }
        // Step backwards from MBB->end() to DAG->end() (RegionEnd).
        auto It = MBB->end();
        auto RegEnd = DAG->end();
        while (It != RegEnd) {
          --It;
          const MachineInstr &MI = *It;
          if (MI.isDebugInstr()) continue;
          for (const MachineOperand &MO : MI.operands()) {
            if (!MO.isReg() || !MO.isDef() || !MO.getReg().isPhysical()) continue;
            for (MCRegUnitIterator U(MO.getReg(), VTRI_); U.isValid(); ++U) {
              if (*U < LiveOut.size()) LiveOut.reset(*U);
            }
          }
          for (const MachineOperand &MO : MI.operands()) {
            if (!MO.isReg() || !MO.readsReg() || !MO.getReg().isPhysical()) continue;
            for (MCRegUnitIterator U(MO.getReg(), VTRI_); U.isValid(); ++U) {
              if (*U < LiveOut.size()) LiveOut.set(*U);
            }
          }
        }
      }

      DenseMap<unsigned, int> LocalCounts;
      for (int u = LiveOut.find_first(); u >= 0; u = LiveOut.find_next(u)) {
        LocalCounts[static_cast<unsigned>(u)] = -1;
      }

      // Walk region backwards: RegionEnd -> RegionBegin.
      SmallVector<unsigned, 8> Uses;
      if (MBB) {
        auto It = DAG->end();
        auto RegBegin = DAG->begin();
        while (It != RegBegin) {
          --It;
          const MachineInstr &MI = *It;
          if (MI.isDebugInstr()) continue;

          // Record & erase defs in LocalCounts -> DefLiveCounts_[&MI].
          SmallVector<std::pair<unsigned, int>, 2> DefEntries;
          for (const MachineOperand &MO : MI.operands()) {
            if (!MO.isReg() || !MO.isDef() || !MO.getReg().isPhysical()) continue;
            for (MCRegUnitIterator U(MO.getReg(), VTRI_); U.isValid(); ++U) {
              auto LIt = LocalCounts.find(*U);
              if (LIt != LocalCounts.end()) {
                DefEntries.push_back({*U, LIt->second});
                LocalCounts.erase(LIt);
              }
            }
          }
          if (!DefEntries.empty()) {
            DefLiveCounts_[&MI] = std::move(DefEntries);
          }

          // Increment uses (deduped per MI; -1 stays -1).
          getRegUnitUses(MI, VTRI_, Uses);
          for (unsigned u : Uses) {
            auto LIt = LocalCounts.find(u);
            if (LIt == LocalCounts.end()) {
              LocalCounts[u] = 1;
            } else if (LIt->second != -1) {
              LIt->second += 1;
            }
          }
        }
      }

      // Remaining LocalCounts are live-in RegUnits at RegionBegin.
      for (const auto &KV : LocalCounts) {
        RegUnitUses_[KV.first] = KV.second;
      }
    }

    // 2. Override SDep latencies to match ValhallMachineSchedStrategy::initialize
    //    (0x1f85080 lines 1500-1784):
    //    - Staging-register edges from message-passing instrs -> 25 cycles
    //    - SFU -> SFU Data edges -> 2 cycles
    for (SUnit &SU : DAG->SUnits) {
      if (SU.isBoundaryNode() || !SU.getInstr()) continue;
      const MachineInstr &MI = *SU.getInstr();
      bool miIsMsgPass = isMsgPassInstr(MI, VTII_);
      bool miIsSfu = isSfuPipeInstr(MI, VTII_);

      for (SDep &SuccDep : SU.Succs) {
        SUnit *SuccSU = SuccDep.getSUnit();
        if (!SuccSU || SuccSU->isBoundaryNode()) continue;

        unsigned NewLat = SuccDep.getLatency();
        SDep::Kind K = SuccDep.getKind();
        if (K == SDep::Data && NewLat < 1u) {
          NewLat = 1u;
        }

        // Mirror libGLES_mali.so 0x1f86c68..0x1f86ce8: when SuccSU is tracked
        // by AtestTracker_ (+0x3b0), scale msg latency by 0.6f (25 -> 15) and
        // SFU latency to 1 (instead of 2).
        bool succInAtest = AtestTracker_.isTracked(SuccSU);
        unsigned msgLat = succInAtest
            ? static_cast<unsigned>(static_cast<float>(kValhallMsgLatency) *
                                    kValhallMsgLatencyFactor)
            : kValhallMsgLatency;
        unsigned sfuLat = succInAtest ? 1u : kValhallSfuLatency;

        // Mirror libGLES_mali.so 0x1f86cec..0x1f86e18:
        // - SDep::Anti on $hiddenreg (reg #4) -> msgLat (never staging GPRs)
        // - SDep::Output on $hiddenreg (reg #4) -> msgLat
        // - SDep::Data / SDep::Output on staging def GPR -> msgLat
        const MCRegister HiddenReg = VTRI_->lookupPhysReg("hiddenreg");
        Register DepReg(SuccDep.getReg());
        const bool isHiddenDep = HiddenReg.isValid() && DepReg == Register(HiddenReg);
        if (K == SDep::Anti) {
          if (isHiddenDep && NewLat < msgLat) {
            NewLat = msgLat;
          }
        } else if (K == SDep::Output && isHiddenDep) {
          if (NewLat < msgLat) {
            NewLat = msgLat;
          }
        } else if (miIsMsgPass &&
                   (K == SDep::Data || K == SDep::Output) &&
                   SuccDep.getReg() != 0) {
          bool touchesStaging = false;
          for (unsigned oi = 0, oe = MI.getNumOperands(); oi < oe; ++oi) {
            if (!isStagingDefOperand(MI, oi, VTII_, VTRI_)) continue;
            if (VTRI_->regsOverlap(MI.getOperand(oi).getReg(), DepReg)) {
              touchesStaging = true;
              break;
            }
          }
          if (touchesStaging && NewLat < msgLat) {
            NewLat = msgLat;
          }
        } else if (miIsSfu && K == SDep::Data && SuccSU->getInstr() &&
                   isSfuPipeInstr(*SuccSU->getInstr(), VTII_)) {
          if (NewLat < sfuLat) {
            NewLat = sfuLat;
          }
        }

        if (NewLat > SuccDep.getLatency()) {
          unsigned OldLat = SuccDep.getLatency();
          SuccDep.setLatency(NewLat);
          // Mirror latency update on the matching Pred edge in SuccSU->Preds.
          for (SDep &PredDep : SuccSU->Preds) {
            if (PredDep.getSUnit() == &SU && PredDep.getKind() == K &&
                PredDep.getReg() == SuccDep.getReg() &&
                PredDep.getLatency() == OldLat) {
              PredDep.setLatency(NewLat);
              break;
            }
          }
          SuccSU->setDepthDirty();
          SU.setHeightDirty();
        }
      }
    }
  }

  void releaseTopNode(SUnit *SU) override { ReadyQ_.push_back(SU); }
  void releaseBottomNode(SUnit *) override {}

  SUnit *pickNode(bool &IsTopNode) override {
    IsTopNode = true;
    if (ReadyQ_.empty()) return nullptr;

    static const bool DebugSched = (std::getenv("PYCMPBE_DEBUG_SCHED") != nullptr);
    size_t BestIdx = 0;
    for (size_t i = 1; i < ReadyQ_.size(); ++i) {
      int r = compareCandidates(ReadyQ_[BestIdx], ReadyQ_[i]);
      if (r == 2) {
        BestIdx = i;
      }
    }

    SUnit *Best = ReadyQ_[BestIdx];
    if (DebugSched && ReadyQ_.size() > 1) {
      fprintf(stderr, "[SCHED cyc=%u regCnt=%u] PICK SU(%u) %s (d=%u h=%u xlane=%u disc=%u atest=%u zs=%u) over:",
              CurrCycle_, RegionInstrCount_, Best->NodeNum,
              VTII_->getOpcodeName(Best->getInstr()->getOpcode()),
              Best->getDepth(), Best->getHeight(),
              (Best->NodeNum < CrossLaneAncestors_.size() ? (unsigned)CrossLaneAncestors_[Best->NodeNum] : 0u),
              DiscardTracker_.getRank(Best), AtestTracker_.getRank(Best), ZsEmitTracker_.getRank(Best));
      for (size_t i = 0; i < ReadyQ_.size(); ++i) {
        if (i == BestIdx) continue;
        SUnit *O = ReadyQ_[i];
        fprintf(stderr, " SU(%u:%s d=%u h=%u xl=%u)", O->NodeNum,
                VTII_->getOpcodeName(O->getInstr()->getOpcode()),
                O->getDepth(), O->getHeight(),
                (O->NodeNum < CrossLaneAncestors_.size() ? (unsigned)CrossLaneAncestors_[O->NodeNum] : 0u));
      }
      fprintf(stderr, "\n");
    }
    ReadyQ_.erase(ReadyQ_.begin() + BestIdx);
    return Best;
  }

  void schedNode(SUnit *SU, bool) override {
    unsigned SchedCycle = std::max(CurrCycle_, SU->getDepth());
    SU->setDepthToAtLeast(SchedCycle);
    CurrCycle_ = SchedCycle + 1;

    const MachineInstr *MI = SU->getInstr();
    if (!MI) return;

    // 1. Decrement remaining uses per RegUnit (live-out sentinel -1 unchanged),
    //    then install per-definition LiveCounts for defs of MI (+0x348 -> +0x360,
    //    ValhallMachineSchedStrategy::schedNode 0x1f87f30 lines 290-390).
    SmallVector<unsigned, 8> Uses;
    getRegUnitUses(*MI, VTRI_, Uses);
    for (unsigned u : Uses) {
      auto It = RegUnitUses_.find(u);
      if (It != RegUnitUses_.end() && It->second > 0) {
        It->second -= 1;
        if (It->second == 0) RegUnitUses_.erase(It);
      }
    }
    auto DefIt = DefLiveCounts_.find(MI);
    if (DefIt != DefLiveCounts_.end()) {
      for (const auto &KV : DefIt->second) {
        RegUnitUses_[KV.first] = KV.second;
      }
    }

    // 2. Record non-staging explicit defs in DefCycleMap (0x1f87f30 lines 398-489,
    //    0x1f883d4: skip TSFlags & 1 == 1, i.e., ClauseTy == 1 64-bit ALU ops).
    if (MI->getNumExplicitDefs() > 0 &&
        !MI->isImplicitDef() && !MI->isCopy() &&
        !isClauseTy1Instr(*MI, VTII_) &&
        !isStagingDefOperand(*MI, 0, VTII_, VTRI_)) {
      const MachineOperand &DefMO = MI->getOperand(0);
      if (DefMO.isReg() && DefMO.isDef() && DefMO.getReg().isPhysical()) {
        for (MCRegUnitIterator U(DefMO.getReg(), VTRI_); U.isValid(); ++U) {
          DefCycleMap_[*U] = SchedCycle;
        }
      }
    }

    // 2b. Update OBFlushState via getOpdBuffFlushes (0x1f87f30 lines 392-396).
    OBFlushState_ = computeOpdBuffFlushes(*MI, OBFlushState_, RegionInstrCount_);

    // 2c. Update post-CrossLane discard-mod gating flags (+0x428/+0x429,
    //     0x1f87f30 lines 492-536) BEFORE StagingTracker_.updateAfterSched().
    if (AfterCrossLane_ && !SawPostCrossLaneNoWait_) {
      if (!StagingTracker_.needsWaitBefore(*MI, VTRI_) ||
          avoidDelayingDiscardModOver(*MI, VTII_)) {
        SawPostCrossLaneNoWait_ = true;
      }
    }
    if (!AfterCrossLane_) {
      if (SU->NodeNum < CrossLaneAncestors_.size() &&
          CrossLaneAncestors_[SU->NodeNum]) {
        CrossLaneAncestors_[SU->NodeNum] = 0;
        if (CrossLaneRemaining_ > 0 && --CrossLaneRemaining_ == 0) {
          AfterCrossLane_ = true;
        }
      }
    }

    // 3. Update StagingRegisterTracker.
    StagingTracker_.updateAfterSched(*MI, VTII_, VTRI_);
    RegionInstrCount_++;
  }

private:
  struct DefCycleItem {
    unsigned Cycle;
    bool IsLastUse;
  };

  /// Returns 1 if A is better, 2 if B is better, 0 if tied.
  int compareCandidates(SUnit *A, SUnit *B) const {
    const MachineInstr &MIA = *A->getInstr();
    const MachineInstr &MIB = *B->getInstr();

    // 1. Deprioritize BLEND_FRAG* (MPKind == 2).
    bool aBlend = isBlendInstr(MIA, VTII_);
    bool bBlend = isBlendInstr(MIB, VTII_);
    if (aBlend != bBlend) return aBlend ? 2 : 1;

    // 1b. Three-tier DiscardPathTrackers (0x1f87800..0x1f878b0):
    //     +0x380 DISCARD (unconditional), +0x3b0 ATEST (only if winner->getDepth()
    //     <= CurrCycle_), +0x3e0 ZS_EMIT (unconditional).
    if (int cmp = DiscardTracker_.compareTrackedPaths(A, B)) return cmp;
    if (int cmp = AtestTracker_.compareTrackedPaths(A, B)) {
      const SUnit *Winner = (cmp == 1) ? A : B;
      if (Winner->getDepth() <= CurrCycle_) return cmp;
    }
    if (int cmp = ZsEmitTracker_.compareTrackedPaths(A, B)) return cmp;

    // 1c. Post-CrossLane discard-mod window (+0x428 == 1 && +0x429 == 0,
    //     0x1f87550 lines 211-243): prefer an instruction that neither needs
    //     a staging wait nor triggers avoidDelayingDiscardModOver.
    if (AfterCrossLane_ && !SawPostCrossLaneNoWait_) {
      bool aOk = !avoidDelayingDiscardModOver(MIA, VTII_) &&
                 !StagingTracker_.needsWaitBefore(MIA, VTRI_);
      bool bBad = avoidDelayingDiscardModOver(MIB, VTII_) ||
                  StagingTracker_.needsWaitBefore(MIB, VTRI_);
      if (aOk && bBad) return 1;
      if (!aOk && !bBad) return 2;
    }

    // 2. Depth > CurrCycle: if either candidate is not yet ready at CurrCycle,
    //    prefer the one with smaller getDepth() (0x1f87550 lines 244-265).
    unsigned da = A->getDepth();
    unsigned db = B->getDepth();
    if (da > CurrCycle_ || db > CurrCycle_) {
      if (da != db) return (da < db) ? 1 : 2;
    }

    // 2b. CrossLaneAncestorsTracker (0x1f87550 lines 295-331): prioritize
    //     ancestors of cross-lane/convergent ops when DAG+0xb50 is set.
    if (EnableCrossLane_ &&
        A->NodeNum < CrossLaneAncestors_.size() &&
        B->NodeNum < CrossLaneAncestors_.size()) {
      bool aCross = CrossLaneAncestors_[A->NodeNum] != 0;
      bool bCross = CrossLaneAncestors_[B->NodeNum] != 0;
      if (aCross != bCross) return aCross ? 1 : 2;
    }

    // 3. compareMessagePassing (0x1f8bbb0).
    if (int cmp = compareMessagePassing(A, B)) return cmp;

    // Mali-G615 has Subtarget+0x128 == 1 (v195_postRA_pickNode_full.md:332-361,
    // verified 60/100 vs 4/100 standalone PostMachineScheduler exact on sweep-200),
    // so delayFlushes and compareRecentDefOfUses run BEFORE compareHeight.

    // 4. delayFlushes (0x1f8bdc0): prefer non-flushing instructions.
    if (int cmp = delayFlushes(MIA, MIB)) return cmp;

    // 5. compareRecentDefOfUses (0x1f8be40 + 0x1f8c610).
    if (int cmp = compareRecentDefOfUses(MIA, MIB)) return cmp;

    // 6. compareHeight: prefer greater height (critical path).
    if (A->getHeight() != B->getHeight()) {
      return (A->getHeight() > B->getHeight()) ? 1 : 2;
    }

    // 7. Tie-breaker: prefer earlier program order (smaller NodeNum).
    return (B->NodeNum < A->NodeNum) ? 2 : 1;
  }

  /// Mirrors compareMessagePassing (0x1f8bbb0).
  int compareMessagePassing(const SUnit *A, const SUnit *B) const {
    auto isBlocked = [&](const SUnit *SU) -> bool {
      if (StagingTracker_.needsWaitBefore(*SU->getInstr(), VTRI_)) return true;
      for (const SDep &P : SU->Preds) {
        if (P.getSUnit() && !P.getSUnit()->isBoundaryNode() &&
            P.getSUnit()->getInstr() &&
            isMsgPassInstr(*P.getSUnit()->getInstr(), VTII_)) {
          return true;
        }
      }
      return false;
    };

    bool aBlk = isBlocked(A);
    bool bBlk = isBlocked(B);
    if (aBlk != bBlk) return aBlk ? 2 : 1;

    bool aMP = isMsgPassInstr(*A->getInstr(), VTII_);
    bool bMP = isMsgPassInstr(*B->getInstr(), VTII_);
    if (aMP != bMP) return aMP ? 1 : 2;
    return 0;
  }

  /// Mirrors `llvm::Valhall::getOpdBuffFlushes` (`0x1f8c3b0`, dossier
  /// `v198_getOpdBuffFlushes.md`). Returns the next `OBFlushState` whose
  /// `FlushFlags` encodes bit 0 (flush before) and bit 1 (flush after).
  OBFlushState computeOpdBuffFlushes(const MachineInstr &MI,
                                     const OBFlushState &Prev,
                                     unsigned RegionIdx) const {
    bool isCT1 = isClauseTy1Instr(MI, VTII_);
    uint32_t flags = isCT1 ? (Prev.PrevWasClauseTy1 ^ 1u) : 0u;

    if (isMsgPassInstr(MI, VTII_)) {
      const auto *m = VTII_ ? VTII_->getOpcodeMeta(MI.getOpcode()) : nullptr;
      llvm::StringRef n = (m && !m->name.empty()) ? llvm::StringRef(m->name) : llvm::StringRef();
      if (!n.startswith("ATEST")) {
        if (isBlendInstr(MI, VTII_)) {
          flags |= 2u;
        } else {
          flags = 1u;
        }
      }
    }
    if ((RegionIdx & 0xfu) == 0u) {
      flags |= 1u;
    }
    if (MI.isBranch() || MI.isBarrier() || MI.isTerminator()) {
      flags |= 2u;
    }

    OBFlushState Next;
    Next.FlushFlags = flags | (Prev.FlushFlags >> 1);
    Next.PrevWasClauseTy1 = isCT1 ? 1u : 0u;
    return Next;
  }

  /// Mirrors delayFlushes (0x1f8bdc0 + getOpdBuffFlushes 0x1f8c3b0).
  int delayFlushes(const MachineInstr &MIA, const MachineInstr &MIB) const {
    uint32_t fa = computeOpdBuffFlushes(MIA, OBFlushState_, RegionInstrCount_).FlushFlags;
    uint32_t fb = computeOpdBuffFlushes(MIB, OBFlushState_, RegionInstrCount_).FlushFlags;
    if ((fa & 1u) != (fb & 1u)) return (fa & 1u) ? 2 : 1;
    if ((fa & 2u) != (fb & 2u)) return (fa & 2u) ? 2 : 1;
    return 0;
  }

  /// Mirrors compareRecentDefOfUses (0x1f8be40) + getDefCycles (0x1f8c610).
  int compareRecentDefOfUses(const MachineInstr &MIA,
                             const MachineInstr &MIB) const {
    auto collectDefCycles = [&](const MachineInstr &MI,
                                SmallVectorImpl<DefCycleItem> &Items) {
      SmallVector<unsigned, 8> Uses;
      getRegUnitUses(MI, VTRI_, Uses);
      for (unsigned u : Uses) {
        auto It = DefCycleMap_.find(u);
        if (It == DefCycleMap_.end()) continue;
        unsigned defCyc = It->second;
        if (CurrCycle_ >= defCyc && (CurrCycle_ - defCyc) < 4u) {
          auto UIt = RegUnitUses_.find(u);
          bool lastUse = (UIt != RegUnitUses_.end() && UIt->second == 1);
          Items.push_back({defCyc, lastUse});
        }
      }
      std::sort(Items.begin(), Items.end(),
                [](const DefCycleItem &X, const DefCycleItem &Y) {
                  if (X.Cycle != Y.Cycle) return X.Cycle > Y.Cycle;
                  return X.IsLastUse && !Y.IsLastUse;
                });
    };

    SmallVector<DefCycleItem, 8> DA, DB;
    collectDefCycles(MIA, DA);
    collectDefCycles(MIB, DB);

    size_t n = std::min(DA.size(), DB.size());
    for (size_t i = 0; i < n; ++i) {
      if (DA[i].Cycle != DB[i].Cycle) return (DA[i].Cycle > DB[i].Cycle) ? 1 : 2;
      if (DA[i].IsLastUse != DB[i].IsLastUse) return DA[i].IsLastUse ? 1 : 2;
    }
    if (DA.size() != DB.size()) return (DA.size() > DB.size()) ? 1 : 2;
    return 0;
  }

  const ValhallInstrInfo *VTII_;
  const ValhallRegisterInfo *VTRI_;
  ScheduleDAGMI *DAG_ = nullptr;
  SmallVector<SUnit *, 32> ReadyQ_;
  DenseMap<unsigned, int> RegUnitUses_;
  DenseMap<const MachineInstr *, SmallVector<std::pair<unsigned, int>, 2>> DefLiveCounts_;
  DenseMap<unsigned, unsigned> DefCycleMap_;
  StagingRegisterTracker StagingTracker_;
  bool StagingInited_ = false;
  bool IsFirstRegionInBB_ = false;
  bool EnableCrossLane_ = false;
  unsigned CurrCycle_ = 0;
  unsigned RegionInstrCount_ = 0;
  DiscardPathTracker DiscardTracker_{DiscardPathTracker::Kind::Discard};
  DiscardPathTracker AtestTracker_{DiscardPathTracker::Kind::Atest};
  DiscardPathTracker ZsEmitTracker_{DiscardPathTracker::Kind::ZsEmit};
  std::vector<uint8_t> CrossLaneAncestors_;
  OBFlushState OBFlushState_;
  unsigned CrossLaneRemaining_ = 0;
  bool AfterCrossLane_ = false;
  bool SawPostCrossLaneNoWait_ = false;
};

// ---------------------------------------------------------------------------
// ScheduleDAGMIValhall (0x1f8e140, 0x1f8ede0, 0x1f8f870, 0x1f8fcd0)
// ---------------------------------------------------------------------------

class ScheduleDAGMIValhall final : public ScheduleDAGMI {
public:
  ScheduleDAGMIValhall(MachineSchedContext *C,
                       std::unique_ptr<ValhallPostRASchedStrategy> S,
                       const ValhallInstrInfo *VTII)
      : ScheduleDAGMI(C, std::move(S), /*RemoveKillFlags=*/true),
        ValhallStrat_(static_cast<ValhallPostRASchedStrategy *>(SchedImpl.get())),
        VTII_(VTII) {
    computeLastCrossLaneBlocks();
  }

  void computeLastCrossLaneBlocks() {
    LastCrossLaneBlocks_.clear();
    SmallPtrSet<const MachineBasicBlock *, 16> HasCrossLane;
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        if (isCrossLaneOp(MI, VTII_)) {
          HasCrossLane.insert(&MBB);
          break;
        }
      }
    }
    if (HasCrossLane.empty()) return;
    // Mirror ScheduleDAGMIValhall::startBlock (0x1f8e610..0x1f8ea1c):
    // Reachable = blocks that can reach some BB in HasCrossLane via >= 1 CFG edge.
    SmallPtrSet<const MachineBasicBlock *, 16> Reachable;
    SmallVector<const MachineBasicBlock *, 16> WL;
    for (const MachineBasicBlock *BB : HasCrossLane) {
      for (const MachineBasicBlock *Pred : BB->predecessors()) {
        if (Reachable.insert(Pred).second) WL.push_back(Pred);
      }
    }
    while (!WL.empty()) {
      const MachineBasicBlock *Cur = WL.pop_back_val();
      for (const MachineBasicBlock *Pred : Cur->predecessors()) {
        if (Reachable.insert(Pred).second) WL.push_back(Pred);
      }
    }
    for (const MachineBasicBlock *BB : HasCrossLane) {
      if (!Reachable.count(BB)) LastCrossLaneBlocks_.insert(BB);
    }
  }

  void startBlock(MachineBasicBlock *BB) override {
    ScheduleDAGMI::startBlock(BB);
    ValhallStrat_->setEnableCrossLane(LastCrossLaneBlocks_.count(BB) != 0);
    RegionInstrIdx_ = BB->size();
    RCI_.runOnMachineFunction(MF);
    SmallVector<const TargetRegisterClass *, 1> CriticalPathRCs;
    AntiDepBreaker_ = std::make_unique<MaliAggressiveAntiDepBreaker>(MF, RCI_, CriticalPathRCs);
    if (AntiDepBreaker_) {
      AntiDepBreaker_->StartBlock(BB);
    }
  }

  void enterRegion(MachineBasicBlock *bb, MachineBasicBlock::iterator begin,
                   MachineBasicBlock::iterator end,
                   unsigned regioninstrs) override {
    DidScheduleRegion_ = false;
    NumRegionInstrs_ = regioninstrs;
    ScheduleDAGMI::enterRegion(bb, begin, end, regioninstrs);
    if (AntiDepBreaker_ && end != bb->end() && RegionInstrIdx_ > 0) {
      AntiDepBreaker_->Observe(*end, RegionInstrIdx_ - 1, RegionInstrIdx_);
    }
    bool isFirst = (begin == bb->begin());
    ValhallStrat_->setFirstRegionInBB(isFirst);
    if (isFirst) {
      ValhallStrat_->seedCrossBlockStaging(bb);
    } else {
      ValhallStrat_->resetStagingForRegion();
    }
  }

  void schedule() override {
    if (AntiDepBreaker_) {
      buildSchedGraph(AA);
      AntiDepBreaker_->BreakAntiDependencies(SUnits, RegionBegin, RegionEnd,
                                             RegionInstrIdx_, DbgValues);
      clearDAG();
    }
    ScheduleDAGMI::schedule();
    DidScheduleRegion_ = true;
  }

  void exitRegion() override {
    if (!DidScheduleRegion_ && AntiDepBreaker_) {
      unsigned idx = RegionInstrIdx_;
      for (auto I = RegionEnd; I != RegionBegin;) {
        --I;
        if (idx > 0) --idx;
        AntiDepBreaker_->Observe(*I, idx, RegionInstrIdx_);
      }
    }
    for (auto I = RegionBegin; I != RegionEnd; ++I) {
      if (isCrossLaneOp(*I, VTII_)) {
        ValhallStrat_->setEnableCrossLane(false);
        break;
      }
    }
    if (RegionInstrIdx_ >= NumRegionInstrs_) {
      RegionInstrIdx_ -= NumRegionInstrs_;
    } else {
      RegionInstrIdx_ = 0;
    }
    ScheduleDAGMI::exitRegion();
  }

  void finishBlock() override {
    if (AntiDepBreaker_) {
      AntiDepBreaker_->FinishBlock();
      AntiDepBreaker_.reset();
    }
    ScheduleDAGMI::finishBlock();
  }

private:
  ValhallPostRASchedStrategy *ValhallStrat_;
  const ValhallInstrInfo *VTII_;
  SmallPtrSet<const MachineBasicBlock *, 16> LastCrossLaneBlocks_;
  RegisterClassInfo RCI_;
  std::unique_ptr<AntiDepBreaker> AntiDepBreaker_;
  unsigned RegionInstrIdx_ = 0;
  unsigned NumRegionInstrs_ = 0;
  bool DidScheduleRegion_ = false;
};

// ---------------------------------------------------------------------------
// ValhallPostMachineSchedulerPass
// ---------------------------------------------------------------------------

class ValhallPostMachineSchedulerPass final : public MachineFunctionPass {
public:
  static char ID;
  ValhallPostMachineSchedulerPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "PyLLVM Valhall PostMachineScheduler";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<AAResultsWrapperPass>();
    AU.addRequired<MachineDominatorTree>();
    AU.addPreserved<MachineDominatorTree>();
    AU.addRequired<MachineLoopInfo>();
    AU.addPreserved<MachineLoopInfo>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto &ST = MF.getSubtarget<ValhallSubtarget>();
    const auto *VTII = ST.getInstrInfo();
    const auto *VTRI = ST.getRegisterInfo();

    // Match ValhallMachineFunctionInfo::adjustToMatchingRegMode():
    // keep Bank 2 ($r16..$r47) reserved in 32-reg mode so AggressiveAntiDepBreaker
    // never bumps a 32-reg shader into 64-reg mode.
    const bool usesMid = mfUsesMidBank(MF, VTRI);
    const_cast<ValhallRegisterInfo *>(VTRI)->setReserveMidBank(!usesMid);
    MF.getRegInfo().freezeReservedRegs(MF);

    MachineSchedContext Ctx;
    Ctx.MF = &MF;
    Ctx.MLI = &getAnalysis<MachineLoopInfo>();
    Ctx.MDT = &getAnalysis<MachineDominatorTree>();
    Ctx.AA = &getAnalysis<AAResultsWrapperPass>().getAAResults();
    Ctx.RegClassInfo->runOnMachineFunction(MF);

    auto Strategy = std::make_unique<ValhallPostRASchedStrategy>(VTII, VTRI);
    ScheduleDAGMIValhall DAG(&Ctx, std::move(Strategy), VTII);
    DAG.addMutation(std::make_unique<PostRAVectorLoadOrderMutation>(VTII));

    for (MachineBasicBlock &MBB : MF) {
      if (MBB.empty()) continue;

      DAG.startBlock(&MBB);

      MachineBasicBlock::iterator RegionEnd = MBB.end();
      while (RegionEnd != MBB.begin()) {
        auto I = RegionEnd;
        while (I != MBB.begin()) {
          --I;
          if (!I->isDebugInstr() && !VTII->isSchedulingBoundary(*I, &MBB, MF)) {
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
          if (VTII->isSchedulingBoundary(*RegionBegin, &MBB, MF)) {
            ++RegionBegin;
            break;
          }
          if (!RegionBegin->isDebugInstr()) ++NumRegionInstrs;
        }

        DAG.enterRegion(&MBB, RegionBegin, RegionEnd, NumRegionInstrs);
        if (NumRegionInstrs > 1) {
          DAG.schedule();
        }
        RegionEnd = DAG.begin();
        DAG.exitRegion();
      }

      DAG.finishBlock();
    }

    return true;
  }
};

char ValhallPostMachineSchedulerPass::ID = 0;

}  // namespace

MachineFunctionPass *createValhallPostMachineSchedulerPass() {
  return new ValhallPostMachineSchedulerPass();
}

}  // namespace pyllvm
