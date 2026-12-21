#include "valhall_ragreedy.h"
#include "valhall_splitkit.h"
#include "llvm/CodeGen/EdgeBundles.h"
#include "llvm_spill_placement_shim.h"
#include "valhall_target.h"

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

    const unsigned NumVRegs = MRI_->getNumVirtRegs();
    // Mali VirtRegAuxInfo::weightCalcHelper (0x275daf0..0x275db20) replaces
    // stock LLVM's 0.5f rematerializable spill-weight multiplier with 0.05f
    // (0x3d4ccccd) whenever InlineSpiller::canRemat(LRE) is true. Adjust
    // spillable rematerializable intervals from stock 0.5f to Mali's 0.05f.
    for (unsigned i = 0; i < NumVRegs; ++i) {
      Register Reg = Register::index2VirtReg(i);
      if (MRI_->reg_nodbg_empty(Reg) || !LIS_->hasInterval(Reg)) continue;
      LiveInterval &LI = LIS_->getInterval(Reg);
      if (LI.empty() || !LI.isSpillable()) continue;
      if (canRemat(LI)) {
        RematOrigRegs_.insert(Reg);
        LI.setWeight((LI.weight() / 0.5f) * 0.05f);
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
      return true;
    }
    // Unassigned virtreg may still be in Queue_; erase lazily on dequeue.
    return false;
  }

  void LRE_WillShrinkVirtReg(Register VirtReg) override {
    if (!VRM_->hasPhys(VirtReg)) return;
    LiveInterval &LI = LIS_->getInterval(VirtReg);
    Matrix_->unassign(LI);
    ensureVRegCapacity(VirtReg);
    enqueue(LI);
  }

  void LRE_DidCloneVirtReg(Register New, Register Old) override {
    ensureVRegCapacity(New);
    ensureVRegCapacity(Old);
    Stage_[New.virtRegIndex()] = Stage_[Old.virtRegIndex()];
    Cascade_[New.virtRegIndex()] = Cascade_[Old.virtRegIndex()];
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

    uint32_t Prio = 0;
    if (!IsLong && !LI.empty() && LIS_->intervalIsInOneMBB(LI)) {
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

    ensureVRegCapacity(Reg);
    uint8_t Stg = Stage_[Reg.virtRegIndex()];
    if (Stg >= RS_Split) {
      // RS_Split / RS_Spill: lower tier (no 0x80000000 bit), ordered by Size.
      Prio = Size;
    } else {
      // RS_Assign: known preference bit 0xC0000000 else 0x80000000.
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

    // Query target allocation hints and filter them against AO.Order.
    SmallVector<MCPhysReg, 4> RawHints;
    bool HardHints = VTRI_->getRegAllocationHints(
        Reg, AO.Order, RawHints, *MF_, VRM_, Matrix_);
    (void)HardHints;
    for (MCPhysReg H : RawHints) {
      if (llvm::is_contained(AO.Order, H) && !llvm::is_contained(AO.Hints, H)) {
        AO.Hints.push_back(H);
      }
    }
    return AO;
  }

  /// Try to assign VirtReg to a free physical register (hints first, then Order).
  MCRegister tryAssign(const LiveInterval &VirtReg,
                       const ValhallAllocationOrder &AO) const {
    for (MCPhysReg H : AO.Hints) {
      if (Matrix_->checkInterference(VirtReg, H) == LiveRegMatrix::IK_Free) {
        return MCRegister(H);
      }
    }
    for (MCPhysReg R : AO.Order) {
      if (AO.isHint(R)) continue;
      if (Matrix_->checkInterference(VirtReg, R) == LiveRegMatrix::IK_Free) {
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
          // have a candidate (!MaxCost.isMax()), do not let a local VirtReg
          // evict another local Intf unless Intf can be freely reassigned.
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
    if (MCRegister PhysReg = tryAssign(VirtReg, Order1)) {
      return PhysReg;
    }

    if (Order1.UsedDynamicOrder) {
      ValhallAllocationOrder Order2 =
          buildAllocationOrder(VirtReg.reg(), /*UseDynamicOrder=*/false);
      if (MCRegister PhysReg = tryAssign(VirtReg, Order2)) {
        return PhysReg;
      }
    }

    if (MCRegister PhysReg = tryFindEvictionCandidate(VirtReg, Order1)) {
      evictInterference(VirtReg, PhysReg, NewVRegs);
      return PhysReg;
    }

    // Mali RAGreedy::selectOrSplitImpl (0x280501c..0x2805268):
    // In 32-reg mode, before escalating to 64-reg mode (increaseRegsMode),
    // check InlineSpiller::canRemat(LRE). If VirtReg can be rematerialized
    // at all its uses, do NOT escalate yet — defer to RS_Split so it can be
    // rematerialized in 32-reg mode (or allocated in 64-reg mode if a later
    // non-rematerializable vreg triggers escalation).
    if (In32RegMode_ && AllowModeEscalation_) {
      if (!VirtReg.isSpillable() || !canRematOrSiblingRemat(VirtReg)) {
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
      ValhallAllocationOrder SplitOrder =
          Order1.UsedDynamicOrder
              ? buildAllocationOrder(VirtReg.reg(), /*UseDynamicOrder=*/false)
              : Order1;
      const size_t PrevSize = NewVRegs.size();
      if (trySplit(VirtReg, SplitOrder, NewVRegs) && NewVRegs.size() > PrevSize) {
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
          LiveInterval &NewLI = LIS_->getInterval(NewReg);
          if (!NewLI.empty() && NewLI.isSpillable()) {
            if (canRemat(NewLI)) {
              NewLI.setWeight((NewLI.weight() / 0.5f) * 0.05f);
            } else if (canRematOrSiblingRemat(NewLI)) {
              NewLI.setWeight(NewLI.weight() * 0.05f);
            }
          }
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
                                          /*OnlyIfSubregNarrows=*/true)) {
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
                : static_cast<uint8_t>(RS_Split);
      } else if (IsBlockLLVM15Split) {
        // Mirror LLVM 15 tryBlockSplit: per-block local intervals stay at RS_Split
        // (eligible for tryLocalSplit), while CompReg advances to RS_Spill.
        Stage_[NewReg.virtRegIndex()] =
            (NewReg == BlockCompReg)
                ? static_cast<uint8_t>(RS_Split2)
                : static_cast<uint8_t>(RS_Split);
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
            ChildStage = static_cast<uint8_t>(RS_Split);
          }
        }
        Stage_[NewReg.virtRegIndex()] = ChildStage;
      }
      if (LIS_->hasInterval(NewReg)) {
        LiveInterval &NewLI = LIS_->getInterval(NewReg);
        if (!NewLI.empty() && NewLI.isSpillable()) {
          // Apply Mali 0.05f remat weight multiplier to rematerializable
          // and sibling-remat split children (ablation confirmed reverting this
          // regresses sweep-200[:100] from 53/100 to 52/100).
          if (canRemat(NewLI)) {
            NewLI.setWeight((NewLI.weight() / 0.5f) * 0.05f);
          } else if (canRematOrSiblingRemat(NewLI)) {
            NewLI.setWeight(NewLI.weight() * 0.05f);
          }
        }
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
