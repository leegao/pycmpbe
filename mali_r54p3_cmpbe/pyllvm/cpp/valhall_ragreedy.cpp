#include "valhall_ragreedy.h"
#include "valhall_splitkit.h"
#include "llvm/CodeGen/EdgeBundles.h"
#include "llvm_spill_placement_shim.h"
#include "valhall_target.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/CalcSpillWeights.h"
#include "llvm/CodeGen/LiveInterval.h"
#include "llvm/CodeGen/LiveIntervalUnion.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRangeEdit.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/LiveStacks.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/Spiller.h"
#include "llvm/CodeGen/VirtRegMap.h"
#include <memory>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

using namespace llvm;

namespace pyllvm {
namespace {

/// Cost tuple matching LLVM 15 DefaultEvictionAdvisor::EvictionCost.
struct EvictionCost {
  unsigned BrokenHints = 0;
  float MaxWeight = 0.0f;

  bool isMax() const { return BrokenHints == ~0u; }

  void setMax() { BrokenHints = ~0u; }

  void setBrokenHints(unsigned NHints) { BrokenHints = NHints; }

  bool operator<(const EvictionCost &O) const {
    return std::tie(BrokenHints, MaxWeight) <
           std::tie(O.BrokenHints, O.MaxWeight);
  }
};

struct ValhallAllocationOrder {
  SmallVector<MCPhysReg, 4> Hints;
  SmallVector<MCPhysReg, 64> Order;
  bool UsedDynamicOrder = false;

  bool isHint(MCRegister PhysReg) const {
    return llvm::is_contained(Hints, static_cast<MCPhysReg>(PhysReg.id()));
  }
};

class ValhallRAGreedyPass final : public MachineFunctionPass,
                                  private LiveRangeEdit::Delegate {
public:
  static char ID;

  ValhallRAGreedyPass(bool start_in_32reg_mode = true,
                      bool allow_mode_escalation = true,
                      bool *out_needs_split_fallback = nullptr)
      : MachineFunctionPass(ID),
        StartIn32RegMode_(start_in_32reg_mode),
        AllowModeEscalation_(allow_mode_escalation),
        OutNeedsSplitFallback_(out_needs_split_fallback) {}

  StringRef getPassName() const override {
    return "Valhall Greedy Register Allocator";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<MachineBlockFrequencyInfo>();
    AU.addPreserved<MachineBlockFrequencyInfo>();
    AU.addRequired<MachineDominatorTree>();
    AU.addPreserved<MachineDominatorTree>();
    AU.addRequired<MachineLoopInfo>();
    AU.addPreserved<MachineLoopInfo>();
    AU.addRequired<SlotIndexes>();
    AU.addPreserved<SlotIndexes>();
    AU.addRequired<LiveIntervals>();
    AU.addPreserved<LiveIntervals>();
    AU.addRequired<LiveStacks>();
    AU.addPreserved<LiveStacks>();
    AU.addRequired<VirtRegMap>();
    AU.addPreserved<VirtRegMap>();
    AU.addRequired<LiveRegMatrix>();
    AU.addPreserved<LiveRegMatrix>();
    AU.addRequired<EdgeBundles>();
    AU.addPreserved<EdgeBundles>();
    AU.addRequired<SpillPlacement>();
    AU.addPreserved<SpillPlacement>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (OutNeedsSplitFallback_) *OutNeedsSplitFallback_ = false;

    MF_ = &MF;
    MRI_ = &MF.getRegInfo();
    VTRI_ = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    TII_ = MF.getSubtarget().getInstrInfo();
    LIS_ = &getAnalysis<LiveIntervals>();
    Indexes_ = &getAnalysis<SlotIndexes>();
    VRM_ = &getAnalysis<VirtRegMap>();
    Matrix_ = &getAnalysis<LiveRegMatrix>();
    MBFI_ = &getAnalysis<MachineBlockFrequencyInfo>();
    Loops_ = &getAnalysis<MachineLoopInfo>();
    Bundles_ = &getAnalysis<EdgeBundles>();
    SpillPlacer_ = &getAnalysis<SpillPlacement>();

    MRI_->freezeReservedRegs(MF);
    RCI_.runOnMachineFunction(MF);

    VRAI_ = std::make_unique<VirtRegAuxInfo>(MF, *LIS_, *VRM_, *Loops_, *MBFI_);
    VRAI_->calculateSpillWeightsAndHints();
    Spiller_.reset(createInlineSpiller(*this, MF, *VRM_, *VRAI_));
    SA_ = std::make_unique<ValhallSplitAnalysis>(MF, *LIS_, *VRM_, *Matrix_, *MBFI_, *VTRI_, *TII_);
    SE_ = std::make_unique<ValhallSplitEditor>(*SA_, MF, *LIS_, *VRM_, *VRAI_, *VTRI_, *TII_);
    DeadRemats_.clear();
    RematOrigRegs_.clear();
    SetOfBrokenHints_.clear();

    const unsigned NumVRegs = MRI_->getNumVirtRegs();
    // Mali VirtRegAuxInfo::weightCalcHelper (0x275d9a0..0x275daf4) replaces
    // stock LLVM's 0.5f rematerializable spill-weight multiplier with 0.05f
    // (0x3d4ccccd) whenever InlineSpiller::canRemat(LRE) (0x2810270, including
    // ValhallInstrInfo::allowNonTrivialRemat 0x1efdfe0 for LD_PKA_*) is true.
    for (unsigned i = 0; i < NumVRegs; ++i) {
      Register Reg = Register::index2VirtReg(i);
      if (MRI_->reg_nodbg_empty(Reg) || !LIS_->hasInterval(Reg)) continue;
      LiveInterval &LI = LIS_->getInterval(Reg);
      if (LI.empty() || !LI.isSpillable()) continue;
      if (adjustMaliSpillWeight(LI)) {
        RematOrigRegs_.insert(Reg);
      }
    }
    Cascade_.assign(NumVRegs, 0u);
    Stage_.assign(NumVRegs, RS_Assign);
    NextCascade_ = 1u;
    In32RegMode_ = StartIn32RegMode_;
    const char *trace_env = std::getenv("PYLLVM_TRACE_RA");
    TraceRA_ = (trace_env != nullptr && trace_env[0] >= '1' && trace_env[0] <= '9')
                   ? (trace_env[0] - '0')
                   : 0;
    if (TraceRA_) {
      std::fprintf(stderr, "[ValhallRA] MF=%s NumVRegs=%u Start32=%d EnableAllocPrio=%d\n",
                   MF.getName().str().c_str(), NumVRegs, (int)StartIn32RegMode_,
                   (int)VTRI_->getEnableAllocPrio());
    }

    while (!Queue_.empty()) Queue_.pop();

    // Seed priority queue with all non-empty virtual register intervals.
    for (unsigned i = 0; i < NumVRegs; ++i) {
      Register Reg = Register::index2VirtReg(i);
      if (MRI_->reg_nodbg_empty(Reg)) continue;
      if (!LIS_->hasInterval(Reg)) continue;
      LiveInterval &LI = LIS_->getInterval(Reg);
      if (LI.empty()) continue;
      enqueue(LI);
    }

    SmallVector<Register, 8> NewVRegs;
    while (!Queue_.empty()) {
      auto Top = Queue_.top();
      Queue_.pop();
      Register Reg(~Top.second);
      if (!Reg.isVirtual() || !LIS_->hasInterval(Reg)) continue;
      if (VRM_->hasPhys(Reg)) continue;
      if (MRI_->reg_nodbg_empty(Reg)) {
        LIS_->removeInterval(Reg);
        continue;
      }
      LiveInterval &LI = LIS_->getInterval(Reg);
      if (LI.empty()) continue;
      ensureVRegCapacity(Reg);

      NewVRegs.clear();
      MCRegister PhysReg = selectOrSplit(LI, NewVRegs);
      if (OutNeedsSplitFallback_ && *OutNeedsSplitFallback_) {
        if (TraceRA_) {
          std::fprintf(stderr, "[ValhallRA] FALLBACK triggered on %%%u (%s) size=%u w=%.3f\n",
                       Reg.virtRegIndex(),
                       VTRI_->getRegClassName(MRI_->getRegClass(Reg)),
                       LI.getSize(), LI.weight());
        }
        // Satisfy VirtRegRewriter invariants so the pipeline unwinds cleanly;
        // PyLLVMExecutePass will skip export and caller will re-run stock RAGreedy.
        const unsigned CurNumVRegs = MRI_->getNumVirtRegs();
        for (unsigned j = 0; j < CurNumVRegs; ++j) {
          Register R = Register::index2VirtReg(j);
          if (MRI_->reg_nodbg_empty(R) || VRM_->hasPhys(R)) continue;
          const TargetRegisterClass *RC = MRI_->getRegClass(R);
          if (RC && RC->getNumRegs() > 0) {
            VRM_->assignVirt2Phys(R, *RC->begin());
          }
        }
        return false;
      }
      if (PhysReg) {
        if (TraceRA_) {
          std::fprintf(stderr, "[ValhallRA] pop %%%u (%s) stg=%u prio=0x%08x size=%u in1mbb=%d w=%.6g -> %s (mode32=%d ev=%zu)\n",
                       Reg.virtRegIndex(),
                       VTRI_->getRegClassName(MRI_->getRegClass(Reg)),
                       (unsigned)Stage_[Reg.virtRegIndex()],
                       Top.first, LI.getSize(), (int)(LIS_->intervalIsInOneMBB(LI) != nullptr),
                       LI.weight(), VTRI_->getName(PhysReg), (int)In32RegMode_,
                       NewVRegs.size());
        }
        Matrix_->assign(LI, PhysReg);
      } else if (TraceRA_) {
        std::fprintf(stderr, "[ValhallRA] defer %%%u (%s) -> stg=%u prio=0x%08x size=%u w=%.6g (mode32=%d)\n",
                     Reg.virtRegIndex(),
                     VTRI_->getRegClassName(MRI_->getRegClass(Reg)),
                     (unsigned)Stage_[Reg.virtRegIndex()],
                     Top.first, LI.getSize(), LI.weight(), (int)In32RegMode_);
      }
      for (Register NewReg : NewVRegs) {
        if (LIS_->hasInterval(NewReg)) {
          LiveInterval &NewLI = LIS_->getInterval(NewReg);
          if (!NewLI.empty() && !VRM_->hasPhys(NewReg)) {
            enqueue(NewLI);
          }
        }
      }
    }

    tryHintsRecoloring();

    if (Spiller_) {
      Spiller_->postOptimization();
    }
    postOptimization();
    SE_.reset();
    SA_.reset();
    Spiller_.reset();
    VRAI_.reset();
    return true;
  }

private:
  void ensureVRegCapacity(Register Reg) {
    if (!Reg.isVirtual()) return;
    unsigned Idx = Reg.virtRegIndex();
    if (Idx >= Cascade_.size()) {
      Cascade_.resize(Idx + 1, 0u);
      Stage_.resize(Idx + 1, RS_New);
    }
  }

  /// LiveRangeEdit::Delegate overrides matching upstream RAGreedy.
  bool LRE_CanEraseVirtReg(Register VirtReg) override {
    if (VRM_->hasPhys(VirtReg)) {
      LiveInterval &LI = LIS_->getInterval(VirtReg);
      Matrix_->unassign(LI);
      SetOfBrokenHints_.remove(&LI);
      return true;
    }
    // Unassigned virtreg may still be in Queue_; erase lazily on dequeue.
    return false;
  }

  void LRE_WillShrinkVirtReg(Register VirtReg) override {
    if (!VRM_->hasPhys(VirtReg)) return;
    LiveInterval &LI = LIS_->getInterval(VirtReg);
    Matrix_->unassign(LI);
    SetOfBrokenHints_.remove(&LI);
    ensureVRegCapacity(VirtReg);
    enqueue(LI);
  }

  void LRE_DidCloneVirtReg(Register New, Register Old) override {
    ensureVRegCapacity(New);
    ensureVRegCapacity(Old);
    Stage_[New.virtRegIndex()] = Stage_[Old.virtRegIndex()];
    Cascade_[New.virtRegIndex()] = Cascade_[Old.virtRegIndex()];
  }

  struct HintInfo {
    uint64_t Freq = 0;
    Register Reg;
    MCRegister PhysReg;
  };

  /// Exact Mali RAGreedy::collectHintInfo (0x2806dd0): collects all full COPY
  /// neighbors of Reg with their block frequencies and current physical regs.
  void collectHintInfo(Register Reg, SmallVectorImpl<HintInfo> &Hints) const {
    for (const MachineInstr &MI : MRI_->reg_nodbg_instructions(Reg)) {
      if (!MI.isFullCopy()) continue;
      Register OtherReg = MI.getOperand(0).getReg();
      if (OtherReg == Reg) {
        OtherReg = MI.getOperand(1).getReg();
        if (OtherReg == Reg) continue;
      }
      MCRegister PhysReg;
      if (OtherReg.isPhysical()) {
        PhysReg = OtherReg.asMCReg();
      } else if (OtherReg.isVirtual() && VRM_->hasPhys(OtherReg)) {
        PhysReg = VRM_->getPhys(OtherReg);
      }
      uint64_t Freq = MBFI_->getBlockFreq(MI.getParent()).getFrequency();
      Hints.push_back({Freq, OtherReg, PhysReg});
    }
  }

  /// Exact Mali RAGreedy::tryHintsRecoloring (inlined in runOnMachineFunction
  /// 0x2809478..0x2809a68): walks SetOfBrokenHints_ and recolors connected
  /// full-COPY neighbors to LI's assigned PhysReg whenever free and
  /// CurCost >= NewCost (saturating uint64 block-frequency sum).
  void tryHintsRecoloring() {
    auto satAdd = [](uint64_t A, uint64_t B) -> uint64_t {
      uint64_t Sum = A + B;
      return (Sum < A) ? std::numeric_limits<uint64_t>::max() : Sum;
    };

    for (LiveInterval *LI : SetOfBrokenHints_) {
      if (!LI) continue;
      Register Reg = LI->reg();
      if (!Reg.isVirtual() || !VRM_->hasPhys(Reg)) continue;
      MCRegister PhysReg = VRM_->getPhys(Reg);
      if (!PhysReg.isValid()) continue;

      SmallSet<Register, 4> Visited;
      SmallVector<Register, 4> Worklist;
      SmallVector<HintInfo, 4> Hints;
      Visited.insert(Reg);
      Worklist.push_back(Reg);

      while (!Worklist.empty()) {
        Register Cand = Worklist.pop_back_val();
        if (!Cand.isVirtual() || !VRM_->hasPhys(Cand)) continue;
        LiveInterval &CandLI = LIS_->getInterval(Cand);
        MCRegister CurPhys = VRM_->getPhys(Cand);

        if (CurPhys == PhysReg) {
          Hints.clear();
          collectHintInfo(Cand, Hints);
          for (const HintInfo &H : Hints) {
            if (Visited.insert(H.Reg).second) {
              Worklist.push_back(H.Reg);
            }
          }
          continue;
        }

        if (!MRI_->getRegClass(Cand)->contains(PhysReg)) continue;
        if (Matrix_->checkInterference(CandLI, PhysReg) != LiveRegMatrix::IK_Free) {
          continue;
        }

        Hints.clear();
        collectHintInfo(Cand, Hints);
        uint64_t CurCost = 0;
        uint64_t NewCost = 0;
        for (const HintInfo &H : Hints) {
          if (H.PhysReg != CurPhys) CurCost = satAdd(CurCost, H.Freq);
          if (H.PhysReg != PhysReg) NewCost = satAdd(NewCost, H.Freq);
        }
        // 0x28098a8: cmp CurCost, NewCost; b.cc continue -> recolor iff CurCost >= NewCost.
        if (CurCost < NewCost) continue;

        if (TraceRA_) {
          std::fprintf(stderr, "[ValhallRA] recolor %%%u %s -> %s (curCost=%llu newCost=%llu)\n",
                       Cand.virtRegIndex(), VTRI_->getName(CurPhys),
                       VTRI_->getName(PhysReg),
                       (unsigned long long)CurCost,
                       (unsigned long long)NewCost);
        }
        Matrix_->unassign(CandLI);
        Matrix_->assign(CandLI, PhysReg);
        for (const HintInfo &H : Hints) {
          if (Visited.insert(H.Reg).second) {
            Worklist.push_back(H.Reg);
          }
        }
      }
    }
  }

  void postOptimization() {
    SmallVector<MachineInstr *, 8> ToErase;
    for (MachineInstr *MI : DeadRemats_) {
      if (!MI || !MI->getParent()) continue;
      if (MI->getNumOperands() > 0 && MI->getOperand(0).isReg()) {
        Register R = MI->getOperand(0).getReg();
        if (R.isVirtual() && !MRI_->use_nodbg_empty(R)) continue;
      }
      ToErase.push_back(MI);
    }
    for (MachineInstr *MI : ToErase) {
      if (LIS_->getSlotIndexes()->hasIndex(*MI)) {
        LIS_->RemoveMachineInstrFromMaps(*MI);
      }
      MI->eraseFromParent();
    }
    DeadRemats_.clear();
  }
  /// Exact Mali RAGreedy::enqueueImpl (0x27ff0d0).
  void enqueue(LiveInterval &LI) {
    Register Reg = LI.reg();
    const TargetRegisterClass *RC = MRI_->getRegClass(Reg);
    unsigned Size = LI.getSize();

    // Mali 0x27ff0d0: IsLong = (Size >> 4) > 2 * getNumRegsToCoverRegFile(RC).
    // Uses static MC->RegsSize (16 for gp128regs), never shrunk in 32-reg mode.
    unsigned NumRegs = VTRI_->getNumRegsToCoverRegFile(RC);
    bool IsLong = (Size >> 4) > (2u * NumRegs);

    ensureVRegCapacity(Reg);
    uint8_t Stg = Stage_[Reg.virtRegIndex()];
    if (Stg == RS_New) {
      Stg = RS_Assign;
      Stage_[Reg.virtRegIndex()] = RS_Assign;
    }

    uint32_t Prio = 0;
    if (Stg == RS_Split) {
      // Mali 0x27fecfc..0x27fed00: ONLY RS_Split (2) is deferred to the lower
      // tier (no 0x80000000 bit), ordered by Size.
      Prio = Size;
    } else {
      // Mali 0x27fee34..0x27feea4: RS_Assign (1), RS_Split2 (3), and RS_Spill (4)
      // all enter the upper tier (0xC0000000 if known preference else 0x80000000).
      // Only RS_Assign uses local distance priority; RS_Split2 / RS_Spill always
      // use Size + 0x20000000.
      if (Stg == RS_Assign && !IsLong && !LI.empty() &&
          LIS_->intervalIsInOneMBB(LI)) {
        // reverseLocalAssignment (vtable+0x160 = 0x9b5ae0) is always false on Valhall.
        int64_t Dist = LI.beginIndex().distance(Indexes_->getLastIndex());
        if (Dist < 0) Dist = 0;
        Prio = static_cast<uint32_t>(Dist) >> 2;
        if (VTRI_->getEnableAllocPrio()) {
          Prio |= (static_cast<uint32_t>(RC->AllocationPriority) << 24);
        }
      } else {
        Prio = Size + 0x20000000u;
      }
      Prio |= VRM_->hasKnownPreference(Reg) ? 0xC0000000u : 0x80000000u;
    }

    Queue_.push({Prio, ~Reg.id()});
  }

  /// Build Valhall AllocationOrder matching AllocationOrder::create +
  /// ValhallRegisterInfo::getDynamicOrder (0x1ff26c0) + current 32/64-reg mode.
  ValhallAllocationOrder buildAllocationOrder(Register Reg,
                                              bool UseDynamicOrder) const {
    ValhallAllocationOrder AO;
    const TargetRegisterClass *RC = MRI_->getRegClass(Reg);
    ArrayRef<MCPhysReg> RawOrder = RCI_.getOrder(RC);

    // Collect filtered base order for current register mode (32-reg vs 64-reg).
    SmallVector<MCPhysReg, 64> ModeOrder;
    ModeOrder.reserve(RawOrder.size());
    for (MCPhysReg R : RawOrder) {
      if (In32RegMode_ && VTRI_->isMidBankReg(R)) continue;
      ModeOrder.push_back(R);
    }

    // Dynamic order (0x1ff26c0): for gp128regs, Pass 1 keeps only even quads.
    if (UseDynamicOrder && RC->getID() == RC_gp128regs) {
      for (MCPhysReg R : ModeOrder) {
        if (VTRI_->isEvenQuadReg(R)) {
          AO.Order.push_back(R);
        }
      }
      AO.UsedDynamicOrder = !AO.Order.empty();
    }
    if (!AO.UsedDynamicOrder) {
      AO.Order.assign(ModeOrder.begin(), ModeOrder.end());
    }

    // Query target allocation hints against ModeOrder (full register class
    // order for current mode), matching LLVM 15 AllocationOrder::create:
    // copy hints (e.g. an odd quad for gp128regs) remain valid hints in Pass 1
    // even when dynamic order restricts non-hint candidates to even quads.
    SmallVector<MCPhysReg, 4> RawHints;
    bool HardHints = VTRI_->getRegAllocationHints(
        Reg, ModeOrder, RawHints, *MF_, VRM_, Matrix_);
    (void)HardHints;
    for (MCPhysReg H : RawHints) {
      if (llvm::is_contained(ModeOrder, H) && !llvm::is_contained(AO.Hints, H)) {
        AO.Hints.push_back(H);
      }
    }
    return AO;
  }

  /// Try to assign VirtReg to a free physical register (hints first, then Order).
  /// Mirrors Mali RAGreedy::tryAssign (0x2806f50, 0x2807128..0x2807750): when a
  /// non-hint free register is chosen and MRI->getSimpleHint is a physical reg in
  /// Order, attempts hint eviction and otherwise records &VirtReg in SetOfBrokenHints_.
  MCRegister tryAssign(LiveInterval &VirtReg,
                       const ValhallAllocationOrder &AO,
                       SmallVectorImpl<Register> &NewVRegs) {
    for (MCPhysReg H : AO.Hints) {
      if (Matrix_->checkInterference(VirtReg, H) == LiveRegMatrix::IK_Free) {
        return MCRegister(H);
      }
    }
    for (MCPhysReg R : AO.Order) {
      if (AO.isHint(R)) continue;
      if (Matrix_->checkInterference(VirtReg, R) == LiveRegMatrix::IK_Free) {
        Register Hint = MRI_->getSimpleHint(VirtReg.reg());
        if (Hint.isPhysical() &&
            llvm::is_contained(AO.Order, static_cast<MCPhysReg>(Hint.id()))) {
          EvictionCost Cost;
          Cost.setMax();
          if (!Matrix_->checkRegMaskInterference(VirtReg, Hint) &&
              !Matrix_->checkRegUnitInterference(VirtReg, Hint) &&
              canEvictInterferenceBasedOnCost(VirtReg, Hint, /*IsHint=*/true, Cost)) {
            evictInterference(VirtReg, Hint, NewVRegs);
            return MCRegister(Hint);
          }
          SetOfBrokenHints_.insert(&VirtReg);
        }
        return MCRegister(R);
      }
    }
    return MCRegister();
  }

  /// LLVM 15 RegAllocEvictionAdvisor::canReassign (0x27ff7c0):
  /// Returns true if VirtReg has a free physical register other than PrevReg
  /// in its Pass-1 allocation order.
  bool canReassign(const LiveInterval &VirtReg, MCRegister PrevReg) const {
    ValhallAllocationOrder AO =
        buildAllocationOrder(VirtReg.reg(), /*UseDynamicOrder=*/true);
    for (MCPhysReg H : AO.Hints) {
      if (MCRegister(H) == PrevReg) continue;
      if (Matrix_->checkInterference(VirtReg, H) == LiveRegMatrix::IK_Free) {
        return true;
      }
    }
    for (MCPhysReg R : AO.Order) {
      if (AO.isHint(R)) continue;
      if (MCRegister(R) == PrevReg) continue;
      if (Matrix_->checkInterference(VirtReg, R) == LiveRegMatrix::IK_Free) {
        return true;
      }
    }
    return false;
  }

  /// Check whether VirtReg can evict all interfering vregs on PhysReg under
  /// LLVM 15's DefaultEvictionAdvisor::canEvictInterferenceBasedOnCost
  /// (verified against libGLES_mali.so @ 0x27fc3c0).
  bool canEvictInterferenceBasedOnCost(const LiveInterval &VirtReg,
                                       MCRegister PhysReg,
                                       bool IsHint,
                                       EvictionCost &MaxCost) const {
    if (Matrix_->checkInterference(VirtReg, PhysReg) >
        LiveRegMatrix::IK_VirtReg) {
      return false;
    }

    EvictionCost Cost;
    bool IsLocal = VirtReg.empty() || LIS_->intervalIsInOneMBB(VirtReg);
    unsigned Cascade = (VirtReg.reg().virtRegIndex() < Cascade_.size())
                           ? Cascade_[VirtReg.reg().virtRegIndex()] : 0u;
    if (!Cascade) Cascade = NextCascade_;

    for (MCRegUnitIterator Units(PhysReg, VTRI_); Units.isValid(); ++Units) {
      LiveIntervalUnion::Query &Q = Matrix_->query(VirtReg, *Units);
      if (Q.interferingVRegs().size() >= 10) return false;

      for (const LiveInterval *Intf : llvm::reverse(Q.interferingVRegs())) {
        if (!Intf->isSpillable()) return false;

        // Prevent eviction cascades (livelock); unspillable VirtReg can break
        // cascades with a +10 BrokenHints penalty (0x27fc668..0x27fc7c4).
        bool Forced = false;
        unsigned IntfCascade = (Intf->reg().virtRegIndex() < Cascade_.size())
                                   ? Cascade_[Intf->reg().virtRegIndex()] : 0u;
        if (VirtReg.isSpillable()) {
          if (IntfCascade >= Cascade) return false;
        } else {
          if (IntfCascade >= Cascade) {
            Cost.BrokenHints += 10;
          }
          Forced = true;
        }

        bool IntfHasPref = VRM_->hasPreferredPhys(Intf->reg());
        if (IntfHasPref) {
          Cost.BrokenHints += 1;
        }
        Cost.MaxWeight = std::max(Cost.MaxWeight, Intf->weight());
        if (!(Cost < MaxCost)) return false;

        if (!Forced) {
          // 0x27fc80c..0x27fc844: allow hint eviction of a non-preferred Intf
          // regardless of weight; otherwise require strictly greater weight.
          bool AllowHintEvict = IsHint && !IntfHasPref;
          if (!AllowHintEvict && VirtReg.weight() <= Intf->weight()) {
            return false;
          }
          // 0x27fc848..0x27fc888: EnableLocalReassign guard. Once we already
          // have a candidate (!MaxCost.isMax()), do not let a global (!IsLocal)
          // VirtReg evict a local Intf unless Intf can be freely reassigned.
          if (IsLocal && !MaxCost.isMax() &&
              LIS_->intervalIsInOneMBB(*Intf) &&
              !canReassign(*Intf, PhysReg)) {
            return false;
          }
        }
      }
    }

    MaxCost = Cost;
    return true;
  }

  /// Find best eviction candidate in AO (hints first, then non-hints),
  /// matching DefaultEvictionAdvisor::tryFindEvictionCandidate (0x27fc8b0).
  MCRegister tryFindEvictionCandidate(const LiveInterval &VirtReg,
                                      const ValhallAllocationOrder &AO) const {
    MCRegister BestPhys;
    EvictionCost BestCost;
    BestCost.setMax();

    auto consider = [&](MCPhysReg PhysReg, bool IsOrderHint) {
      if (Matrix_->checkRegMaskInterference(VirtReg, PhysReg)) return;
      if (Matrix_->checkRegUnitInterference(VirtReg, PhysReg)) return;
      EvictionCost PrevBest = BestCost;
      // 0x27fcabc: tryFindEvictionCandidate passes IsHint=false to
      // canEvictInterferenceBasedOnCost; hints still get early-exit priority.
      bool Ok = canEvictInterferenceBasedOnCost(
          VirtReg, PhysReg, /*IsHint=*/false, BestCost);
      if (TraceRA_ >= 2) {
        std::fprintf(stderr, "  [evict-cand] %%%u (w=%.6g) -> %s hint=%d ok=%d cost=(%u,%.6g) prev=(%u,%.6g)\n",
                     VirtReg.reg().virtRegIndex(), VirtReg.weight(),
                     VTRI_->getName(PhysReg), (int)IsOrderHint, (int)Ok,
                     BestCost.BrokenHints, BestCost.MaxWeight,
                     PrevBest.BrokenHints, PrevBest.MaxWeight);
      }
      if (Ok) {
        BestPhys = MCRegister(PhysReg);
      }
    };

    for (MCPhysReg H : AO.Hints) {
      consider(H, /*IsOrderHint=*/true);
      if (BestPhys) return BestPhys;
    }
    for (MCPhysReg R : AO.Order) {
      if (AO.isHint(R)) continue;
      consider(R, /*IsOrderHint=*/false);
    }
    return BestPhys;
  }

  /// Evict all virtual registers interfering with VirtReg on PhysReg and
  /// append them to NewVRegs for re-enqueuing.
  void evictInterference(const LiveInterval &VirtReg,
                         MCRegister PhysReg,
                         SmallVectorImpl<Register> &NewVRegs) {
    ensureVRegCapacity(VirtReg.reg());
    unsigned Cascade = Cascade_[VirtReg.reg().virtRegIndex()];
    if (!Cascade) {
      Cascade = NextCascade_++;
      Cascade_[VirtReg.reg().virtRegIndex()] = Cascade;
    }

    SmallSet<Register, 8> Evicted;
    for (MCRegUnitIterator Units(PhysReg, VTRI_); Units.isValid(); ++Units) {
      LiveIntervalUnion::Query &Q = Matrix_->query(VirtReg, *Units);
      for (const LiveInterval *Intf : Q.interferingVRegs()) {
        Evicted.insert(Intf->reg());
      }
    }

    for (Register EvReg : Evicted) {
      LiveInterval &EvLI = LIS_->getInterval(EvReg);
      Matrix_->unassign(EvLI);
      SetOfBrokenHints_.remove(&EvLI);
      ensureVRegCapacity(EvReg);
      unsigned &EvCascade = Cascade_[EvReg.virtRegIndex()];
      if (EvCascade < Cascade) EvCascade = Cascade;
      NewVRegs.push_back(EvReg);
    }
  }

  /// Mali selectOrSplitImpl (0x2804d00):
  ///   1. tryAssign with Pass 1 dynamic order (even quads for gp128regs).
  ///   2. If Pass 1 used dynamic order, tryAssign with Pass 2 full order.
  ///   3. tryEvict with Pass 1 order.
  ///   4. If still unassigned in 32-reg mode, escalate to 64-reg mode
  ///      (increaseRegisterMode) and retry recursively.
  ///   5. If still unassigned in 64-reg mode, signal split fallback.
  MCRegister selectOrSplit(LiveInterval &VirtReg,
                           SmallVectorImpl<Register> &NewVRegs) {
    ValhallAllocationOrder Order1 =
        buildAllocationOrder(VirtReg.reg(), /*UseDynamicOrder=*/true);
    if (MCRegister PhysReg = tryAssign(VirtReg, Order1, NewVRegs)) {
      return PhysReg;
    }

    if (Order1.UsedDynamicOrder) {
      ValhallAllocationOrder Order2 =
          buildAllocationOrder(VirtReg.reg(), /*UseDynamicOrder=*/false);
      if (MCRegister PhysReg = tryAssign(VirtReg, Order2, NewVRegs)) {
        return PhysReg;
      }
    }

    ensureVRegCapacity(VirtReg.reg());
    // Mali RAGreedy::selectOrSplitImpl (0x2804e90..0x2804e98):
    // Skip tryEvict when Stage == RS_Split (2); RS_Split proceeds straight to
    // trySplit after tryAssign fails.
    if (Stage_[VirtReg.reg().virtRegIndex()] != RS_Split) {
      if (MCRegister PhysReg = tryFindEvictionCandidate(VirtReg, Order1)) {
        evictInterference(VirtReg, PhysReg, NewVRegs);
        // Mali 0x2804f38..0x2804fc8: if SimpleHint is valid and != PhysReg,
        // record &VirtReg in SetOfBrokenHints_ for post-allocation recoloring.
        Register Hint = MRI_->getSimpleHint(VirtReg.reg());
        if (Hint.isValid() && Hint != PhysReg) {
          SetOfBrokenHints_.insert(&VirtReg);
        }
        return PhysReg;
      }
    }

    // Mali RAGreedy::selectOrSplitImpl (0x280501c..0x2805268):
    // In 32-reg mode, before escalating to 64-reg mode (increaseRegsMode),
    // check InlineSpiller::canRemat(LRE). If VirtReg can be rematerialized
    // at all its uses, do NOT escalate yet — defer to RS_Split so it can be
    // rematerialized in 32-reg mode (or allocated in 64-reg mode if a later
    // non-rematerializable vreg triggers escalation).
    if (In32RegMode_ && AllowModeEscalation_) {
      if (VirtReg.isSpillable() && !canRematOrSiblingRemat(VirtReg)) {
        In32RegMode_ = false;
        return selectOrSplit(VirtReg, NewVRegs);
      }
    }

    ensureVRegCapacity(VirtReg.reg());
    unsigned VIdx = VirtReg.reg().virtRegIndex();
    if (Stage_[VIdx] < RS_Split) {
      Stage_[VIdx] = RS_Split;
      NewVRegs.push_back(VirtReg.reg());
      return MCRegister();
    }

    // Region / local splitting before falling through to InlineSpiller
    // (mirrors Mali RAGreedy::selectOrSplitImpl 0x2805270 -> trySplit 0x2802a10).
    if (Stage_[VIdx] < RS_Spill && VirtReg.isSpillable() && SA_ && SE_) {
      // Mali 0x2805350..0x2805368: trySplit receives Order1 (sp+0x70, dynamic
      // even-quad order for gp128regs), NOT Order2 (sp+0x100).
      const size_t PrevSize = NewVRegs.size();
      if (trySplit(VirtReg, Order1, NewVRegs) && NewVRegs.size() > PrevSize) {
        return MCRegister();
      }
    }

    // Spill / rematerialize via upstream LLVM 15 InlineSpiller (0x280d020).
    if (VirtReg.isSpillable() && Spiller_) {
      LiveRangeEdit LRE(&VirtReg, NewVRegs, *MF_, *LIS_, VRM_, this, &DeadRemats_);
      Spiller_->spill(LRE);
      for (Register NewReg : LRE.regs()) {
        ensureVRegCapacity(NewReg);
        Stage_[NewReg.virtRegIndex()] = RS_Spill;
        if (LIS_->hasInterval(NewReg)) {
          adjustMaliSpillWeight(LIS_->getInterval(NewReg));
        }
      }
      if (TraceRA_) {
        std::fprintf(stderr, "[ValhallRA] spilled/remat %%%u (%s) -> %u new vregs (mode32=%d)\n",
                     VirtReg.reg().virtRegIndex(),
                     VTRI_->getRegClassName(MRI_->getRegClass(VirtReg.reg())),
                     LRE.size(), (int)In32RegMode_);
      }
      return MCRegister();
    }

    if (OutNeedsSplitFallback_) {
      *OutNeedsSplitFallback_ = true;
    }
    return MCRegister();
  }

  /// Mali RAGreedy::trySplit (0x2802a10): attempt local or region split via
  /// ValhallSplitAnalysis + ValhallSplitEditor before falling back to spilling.
  bool trySplit(LiveInterval &VirtReg,
                const ValhallAllocationOrder &AO,
                SmallVectorImpl<Register> &NewVRegs) {
    SA_->analyze(VirtReg);

    const uint8_t CurStage = Stage_[VirtReg.reg().virtRegIndex()];
    const uint8_t NextOutStage =
        (CurStage < RS_Split2) ? RS_Split2 : RS_Spill;

    // Build combined candidate order (hints first, then remaining order).
    SmallVector<MCPhysReg, 64> CandOrder;
    CandOrder.reserve(AO.Order.size());
    for (MCPhysReg H : AO.Hints) CandOrder.push_back(H);
    for (MCPhysReg R : AO.Order) {
      if (!AO.isHint(R)) CandOrder.push_back(R);
    }

    LiveRangeEdit LRE(&VirtReg, NewVRegs, *MF_, *LIS_, VRM_, this, &DeadRemats_);
    bool DidSplit = false;
    bool IsRematSplit = false;
    bool IsLocalLLVM15Split = false;
    bool IsBlockLLVM15Split = false;
    Register LocalInnerReg;
    Register BlockCompReg;
    bool MarkInnerSplit2 = false;
    SmallVector<bool, 8> OutIsSingleUse;

    if (SA_->isInOneMBB()) {
      // Faithful LLVM 15 RAGreedy::tryLocalSplit (0x2802a10): handles both
      // rematerializable and non-rematerializable single-MBB intervals via
      // GapWeight scoring + SplitEditor COPY insertion.
      LocalSplitPlan Plan;
      if (SA_->findBestLocalSplitLLVM15(CandOrder, CurStage, Plan)) {
        DidSplit = SE_->splitLocalRange(LRE, Plan, LocalInnerReg);
        IsLocalLLVM15Split = DidSplit;
        MarkInnerSplit2 = Plan.MarkInnerSplit2;
      }
    } else {
      // Faithful LLVM 15 RAGreedy::tryRegionSplit using libLLVM-15 EdgeBundles
      // + SpillPlacement Hopfield network for both remat and non-remat multi-MBB
      // intervals (mirrors libGLES_mali.so 0x2800cc0 + 0x2804558).
      const bool EnableRegionSplit =
          !(std::getenv("PYLLVM_REGION_SPLIT") != nullptr &&
            std::getenv("PYLLVM_REGION_SPLIT")[0] == '0');
      if (EnableRegionSplit && Bundles_ && SpillPlacer_) {
        bool IsRemat = canRematOrSiblingRemat(VirtReg);
        RegionSplitPlan RPlan;
        if (SA_->findBestRegionSplitLLVM15(CandOrder, *Bundles_, *SpillPlacer_,
                                           IsRemat, RPlan)) {
          DidSplit = SE_->splitRegionBundles(LRE, RPlan, *Bundles_);
        } else if (SE_->splitSingleBlocks(LRE, BlockCompReg,
                                          /*OnlyIfSubregNarrows=*/false)) {
          DidSplit = true;
          IsBlockLLVM15Split = true;
        } else if (canRemat(VirtReg)) {
          LocalRematClusterPlan SubPlan;
          if (SA_->findBestMultiMBBSubBlockRematCluster(CandOrder, SubPlan)) {
            DidSplit = SE_->splitMultiMBBSubBlockRematCluster(
                LRE, SubPlan, OutIsSingleUse);
            IsRematSplit = DidSplit;
          }
        }
      } else if (canRemat(VirtReg)) {
        RematRegionPlan Plan;
        if (SA_->findBestRematRegion(CandOrder, Plan)) {
          DidSplit = SE_->splitRematRegion(LRE, Plan, OutIsSingleUse);
          IsRematSplit = DidSplit;
        } else {
          LocalRematClusterPlan SubPlan;
          if (SA_->findBestMultiMBBSubBlockRematCluster(CandOrder, SubPlan)) {
            DidSplit = SE_->splitMultiMBBSubBlockRematCluster(
                LRE, SubPlan, OutIsSingleUse);
            IsRematSplit = DidSplit;
          }
        }
      } else {
        MCRegister BestPhys;
        SmallPtrSet<const MachineBasicBlock *, 16> InRegion;
        SmallVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, 8> Exits;
        if (SA_->findBestNonRematRegion(CandOrder, BestPhys, InRegion, Exits)) {
          DidSplit = SE_->splitNonRematRegion(LRE, InRegion, Exits);
        }
      }
    }

    if (!DidSplit || LRE.empty()) return false;

    for (unsigned i = 0; i < LRE.size(); ++i) {
      Register NewReg = LRE.get(i);
      ensureVRegCapacity(NewReg);
      if (IsLocalLLVM15Split) {
        // Mirror LLVM 15 RAGreedy::tryLocalSplit (0x2803c68..0x2803c9c):
        // split children start at RS_Split (not inheriting RS_Split2 from parent);
        // only the inner interval advances to RS_Split2 when
        // (BestAfter - BestBefore) + NumCopies >= NumGaps.
        Stage_[NewReg.virtRegIndex()] =
            (MarkInnerSplit2 && NewReg == LocalInnerReg)
                ? static_cast<uint8_t>(RS_Split2)
                : static_cast<uint8_t>(RS_Assign);
      } else if (IsBlockLLVM15Split) {
        // Mirror LLVM 15 tryBlockSplit: per-block local intervals start at RS_Assign
        // (RS_New -> RS_Assign), while CompReg advances to RS_Spill.
        Stage_[NewReg.virtRegIndex()] =
            (NewReg == BlockCompReg)
                ? static_cast<uint8_t>(RS_Spill)
                : static_cast<uint8_t>(RS_Assign);
      } else {
        // Strictly advance stage for multi-MBB split children (RS_Split -> RS_Split2 -> RS_Spill)
        // to guarantee termination; single-use remat children go straight to RS_Spill.
        // For single-MBB children produced by a multi-MBB region split (CurStage == RS_Split),
        // keep them at RS_Split (matching LLVM 15 RAGreedy::splitAroundRegion) so tryLocalSplit
        // can accept full-tail splits like [a=1, b=NumGaps] before escalating to RS_Split2.
        bool SingleUseRemat =
            (IsRematSplit && i < OutIsSingleUse.size() && OutIsSingleUse[i]);
        uint8_t ChildStage =
            SingleUseRemat ? static_cast<uint8_t>(RS_Spill) : NextOutStage;
        if (!IsRematSplit && !SingleUseRemat && CurStage == RS_Split &&
            LIS_->hasInterval(NewReg)) {
          const LiveInterval &ChildLI = LIS_->getInterval(NewReg);
          if (!ChildLI.empty() &&
              LIS_->getMBBFromIndex(ChildLI.beginIndex()) ==
                  LIS_->getMBBFromIndex(ChildLI.endIndex().getPrevSlot())) {
            ChildStage = static_cast<uint8_t>(RS_Assign);
          }
        }
        Stage_[NewReg.virtRegIndex()] = ChildStage;
      }
      if (LIS_->hasInterval(NewReg)) {
        adjustMaliSpillWeight(LIS_->getInterval(NewReg));
      }
    }
    if (TraceRA_) {
      std::fprintf(stderr, "[ValhallRA] split %%%u (%s) remat=%d local=%d -> %u new vregs\n",
                   VirtReg.reg().virtRegIndex(),
                   VTRI_->getRegClassName(MRI_->getRegClass(VirtReg.reg())),
                   (int)IsRematSplit, (int)SA_->isInOneMBB(), LRE.size());
    }
    return true;
  }

  /// Approximate Mali InlineSpiller::canRemat (0x2810270):
  /// Returns true if all VNI defs of VirtReg are trivially rematerializable
  /// (MCID::Rematerializable and all non-constant register operands are live
  /// at every use of VirtReg).
  /// Like canRemat, but also traces split siblings via VRM_->getOriginal()
  /// (mirroring Mali InlineSpiller::canRemat -> traceSiblingValue before
  /// deciding whether to escalate from 32-reg to 64-reg mode).
  bool canRematOrSiblingRemat(const LiveInterval &VirtReg) const {
    if (canRemat(VirtReg)) return true;
    Register OrigReg = VRM_ ? VRM_->getOriginal(VirtReg.reg()) : Register();
    if (OrigReg.isValid() && RematOrigRegs_.count(OrigReg)) return true;
    return false;
  }

  /// Mirror Mali ValhallInstrInfo::allowNonTrivialRemat (0x1efdfe0):
  /// returns true when getBaseOpcode(MI) == 0x7c (LD_PKA_* instructions).
  bool isMaliAllowNonTrivialRemat(const MachineInstr &MI) const {
    const auto *VTII = static_cast<const ValhallInstrInfo *>(TII_);
    const char *Name = VTII ? VTII->getOpcodeName(MI.getOpcode()) : nullptr;
    return Name != nullptr && std::strncmp(Name, "LD_PKA_", 7) == 0;
  }

  /// Mirror libLLVM-15 VirtRegAuxInfo::isRematerializable (0x275d0c0 without
  /// Mali's isTrivialToReMaterialize PHI check or allowNonTrivialRemat).
  /// Returns true iff libLLVM-15's VirtRegAuxInfo multiplied LI.weight() by 0.5f.
  bool isLLVM15Rematerializable(const LiveInterval &LI) const {
    Register OrigReg = VRM_ ? VRM_->getOriginal(LI.reg()) : LI.reg();
    for (const VNInfo *VNI : LI.vnis()) {
      if (!VNI || VNI->isUnused()) continue;
      const VNInfo *CurVNI = VNI;
      MachineInstr *DefMI = nullptr;
      unsigned Depth = 0;
      while (Depth++ < 32) {
        if (!CurVNI || CurVNI->isPHIDef() || CurVNI->isUnused()) return false;
        DefMI = LIS_->getInstructionFromIndex(CurVNI->def);
        if (!DefMI) return false;
        if (DefMI->isFullCopy()) {
          Register SrcReg = DefMI->getOperand(1).getReg();
          if (!SrcReg.isVirtual()) return false;
          Register SrcOrig = VRM_ ? VRM_->getOriginal(SrcReg) : SrcReg;
          if (SrcOrig != OrigReg) return false;
          if (!LIS_->hasInterval(SrcReg)) return false;
          CurVNI = LIS_->getInterval(SrcReg).getVNInfoBefore(CurVNI->def);
          continue;
        }
        break;
      }
      if (!DefMI) return false;
      if (DefMI->isImplicitDef()) continue;
      if (!TII_->isTriviallyReMaterializable(*DefMI)) return false;
    }
    return true;
  }

  /// Mirror Mali VirtRegAuxInfo::weightCalcHelper (0x275d9a0..0x275daf4) ->
  /// InlineSpiller::canRemat (0x2810270) + ValhallInstrInfo::isTrivialToReMaterialize
  /// (0x1efc1c0) + ValhallInstrInfo::allowNonTrivialRemat (0x1efdfe0).
  bool isMaliWeightRematerializable(const LiveInterval &LI) const {
    Register OrigReg = VRM_ ? VRM_->getOriginal(LI.reg()) : LI.reg();
    for (const VNInfo *VNI : LI.vnis()) {
      if (!VNI || VNI->isUnused()) continue;
      const VNInfo *CurVNI = VNI;
      MachineInstr *DefMI = nullptr;
      unsigned Depth = 0;
      while (Depth++ < 32) {
        if (!CurVNI || CurVNI->isPHIDef() || CurVNI->isUnused()) return false;
        DefMI = LIS_->getInstructionFromIndex(CurVNI->def);
        if (!DefMI) return false;
        if (DefMI->isFullCopy()) {
          Register SrcReg = DefMI->getOperand(1).getReg();
          if (!SrcReg.isVirtual()) return false;
          Register SrcOrig = VRM_ ? VRM_->getOriginal(SrcReg) : SrcReg;
          if (SrcOrig != OrigReg) return false;
          if (!LIS_->hasInterval(SrcReg)) return false;
          CurVNI = LIS_->getInterval(SrcReg).getVNInfoBefore(CurVNI->def);
          continue;
        }
        break;
      }
      if (!DefMI) return false;
      if (DefMI->isImplicitDef()) continue;
      if (TII_->isTriviallyReMaterializable(*DefMI)) {
        // Mirror ValhallInstrInfo::isTrivialToReMaterialize (0x1efc1c0):
        // return false if any non-dbg use of DefMI's def is a PHI.
        if (DefMI->getNumOperands() > 0 && DefMI->getOperand(0).isReg()) {
          Register DefReg = DefMI->getOperand(0).getReg();
          for (const MachineInstr &UseMI : MRI_->use_nodbg_instructions(DefReg)) {
            if (UseMI.isPHI()) return false;
          }
        }
        continue;
      }
      if (isMaliAllowNonTrivialRemat(*DefMI)) {
        SmallVector<Register, 4> DefUses;
        for (const MachineOperand &MO : DefMI->operands()) {
          if (!MO.isReg() || !MO.readsReg() || MO.isUndef()) continue;
          Register R = MO.getReg();
          if (R.isPhysical()) {
            if (!VTRI_->isConstantPhysReg(R.asMCReg())) return false;
          } else if (R.isVirtual()) {
            if (!LIS_->hasInterval(R)) return false;
            DefUses.push_back(R);
          }
        }
        for (const MachineInstr &UseMI : MRI_->use_nodbg_instructions(LI.reg())) {
          if (UseMI.isPHI()) return false;
          SlotIndex UseIdx = LIS_->getInstructionIndex(UseMI);
          for (Register UR : DefUses) {
            if (!LIS_->getInterval(UR).liveAt(UseIdx)) return false;
          }
        }
        continue;
      }
      return false;
    }
    return true;
  }

  /// Exact 4-case conversion from libLLVM-15's spill weight (0.5f or 1.0f) to
  /// Mali r54p3's spill weight (0.05f or 1.0f). Returns true if MaliRemat.
  bool adjustMaliSpillWeight(LiveInterval &LI) const {
    if (LI.empty() || !LI.isSpillable()) return false;
    const bool LibLLVMRemat = isLLVM15Rematerializable(LI);
    const bool MaliRemat = isMaliWeightRematerializable(LI);
    if (LibLLVMRemat && !MaliRemat) {
      LI.setWeight(LI.weight() / 0.5f);
    } else if (!LibLLVMRemat && MaliRemat) {
      LI.setWeight(LI.weight() * 0.05f);
    } else if (LibLLVMRemat && MaliRemat) {
      LI.setWeight((LI.weight() / 0.5f) * 0.05f);
    }
    return MaliRemat;
  }

  bool canRemat(const LiveInterval &VirtReg) const {
    if (VirtReg.getNumValNums() != 1) return false;
    const VNInfo *VNI = VirtReg.getValNumInfo(0);
    if (!VNI || VNI->isPHIDef() || VNI->isUnused()) return false;
    MachineInstr *DefMI = LIS_->getInstructionFromIndex(VNI->def);
    if (!DefMI) return false;
    if (!TII_->isTriviallyReMaterializable(*DefMI)) return false;

    SmallVector<Register, 4> DefUses;
    for (const MachineOperand &MO : DefMI->operands()) {
      if (!MO.isReg() || !MO.readsReg() || MO.isUndef()) continue;
      Register R = MO.getReg();
      if (R.isPhysical()) {
        if (!VTRI_->isConstantPhysReg(R.asMCReg())) return false;
      } else if (R.isVirtual()) {
        if (!LIS_->hasInterval(R)) return false;
        DefUses.push_back(R);
      }
    }

    if (!DefUses.empty()) {
      for (const MachineInstr &UseMI : MRI_->use_nodbg_instructions(VirtReg.reg())) {
        if (UseMI.isPHI()) return false;
        SlotIndex UseIdx = LIS_->getInstructionIndex(UseMI);
        for (Register UR : DefUses) {
          if (!LIS_->getInterval(UR).liveAt(UseIdx)) return false;
        }
      }
    }
    return true;
  }

  enum RegStage : uint8_t {
    RS_New = 0,
    RS_Assign = 1,
    RS_Split = 2,
    RS_Split2 = 3,
    RS_Spill = 4,
  };

  bool StartIn32RegMode_ = true;
  bool AllowModeEscalation_ = true;
  bool *OutNeedsSplitFallback_ = nullptr;
  bool In32RegMode_ = true;
  int TraceRA_ = 0;

  MachineFunction *MF_ = nullptr;
  MachineRegisterInfo *MRI_ = nullptr;
  const ValhallRegisterInfo *VTRI_ = nullptr;
  const TargetInstrInfo *TII_ = nullptr;
  LiveIntervals *LIS_ = nullptr;
  SlotIndexes *Indexes_ = nullptr;
  VirtRegMap *VRM_ = nullptr;
  LiveRegMatrix *Matrix_ = nullptr;
  MachineBlockFrequencyInfo *MBFI_ = nullptr;
  MachineLoopInfo *Loops_ = nullptr;
  EdgeBundles *Bundles_ = nullptr;
  SpillPlacement *SpillPlacer_ = nullptr;
  RegisterClassInfo RCI_;
  std::unique_ptr<VirtRegAuxInfo> VRAI_;
  std::unique_ptr<Spiller> Spiller_;
  std::unique_ptr<ValhallSplitAnalysis> SA_;
  std::unique_ptr<ValhallSplitEditor> SE_;
  SmallPtrSet<MachineInstr *, 32> DeadRemats_;
  DenseSet<Register> RematOrigRegs_;
  SmallSetVector<LiveInterval *, 8> SetOfBrokenHints_;

  std::priority_queue<std::pair<uint32_t, uint32_t>> Queue_;
  std::vector<unsigned> Cascade_;
  std::vector<uint8_t> Stage_;
  unsigned NextCascade_ = 1u;
};

char ValhallRAGreedyPass::ID = 0;

}  // namespace

MachineFunctionPass *
createValhallRAGreedyPass(bool start_in_32reg_mode,
                          bool allow_mode_escalation,
                          bool *out_needs_split_fallback) {
  return new ValhallRAGreedyPass(start_in_32reg_mode,
                                 allow_mode_escalation,
                                 out_needs_split_fallback);
}

}  // namespace pyllvm
