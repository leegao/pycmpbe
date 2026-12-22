#include "valhall_ragreedy.h"
#include "llvm15_codegen_private.h"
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
    MDT_ = &getAnalysis<MachineDominatorTree>();
    Loops_ = &getAnalysis<MachineLoopInfo>();
    Bundles_ = &getAnalysis<EdgeBundles>();
    SpillPlacer_ = &getAnalysis<SpillPlacement>();

    MRI_->freezeReservedRegs(MF);
    RCI_.runOnMachineFunction(MF);

    VRAI_ = std::make_unique<VirtRegAuxInfo>(MF, *LIS_, *VRM_, *Loops_, *MBFI_);
    VRAI_->calculateSpillWeightsAndHints();
    Spiller_.reset(createInlineSpiller(*this, MF, *VRM_, *VRAI_));
    ICache_.init(&MF, Matrix_->getLiveUnions(), Indexes_, LIS_, VTRI_);
    SA_ = std::make_unique<ValhallSplitAnalysis>(MF, *LIS_, *VRM_, *Matrix_, *MBFI_, *VTRI_, *TII_);
    SA_->setInterferenceCache(&ICache_);
    SE_ = std::make_unique<ValhallSplitEditor>(*SA_, MF, *LIS_, *VRM_, *VRAI_, *VTRI_, *TII_);
    StockSA_ = std::make_unique<llvm::SplitAnalysis>(*VRM_, *LIS_, *Loops_);
    StockSE_ = std::make_unique<llvm::SplitEditor>(
        *StockSA_, *LIS_, *VRM_, *MDT_, *MBFI_, *VRAI_);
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
      // Mali VirtRegAuxInfo::weightCalcHelper (0x275d380) with Spiller != nullptr
      // invokes InlineSpiller::canRemat(&LRE) (including non-trivial LD_PKA_*
      // with virtual-register operands) and multiplies by 0.05f (0x3d4ccccd).
      // Stock libLLVM-15.so multiplied by 0.5f iff VirtRegAuxInfo::isRematerializable.
      const bool StockRemat =
          VirtRegAuxInfo::isRematerializable(LI, *LIS_, *VRM_, *TII_);
      if (StockRemat) {
        RematOrigRegs_.insert(Reg);
        LI.setWeight((LI.weight() / 0.5f) * 0.05f);
      } else if (canRemat(LI)) {
        RematOrigRegs_.insert(Reg);
        LI.setWeight(LI.weight() * 0.05f);
      }
    }
    Cascade_.assign(NumVRegs, 0u);
    Stage_.assign(NumVRegs, RS_Assign);
    NextCascade_ = 1u;
    In32RegMode_ = StartIn32RegMode_;
    const char *trace_env = std::getenv("PYLLVM_TRACE_RA");
    const char *tsplit_env = std::getenv("PYLLVM_TRACE_SPLIT");
    TraceSplit_ = (tsplit_env != nullptr && tsplit_env[0] != '0');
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
    StockSE_.reset();
    StockSA_.reset();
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
    if (Stg == RS_New) {
      Stage_[Reg.virtRegIndex()] = RS_Assign;
      Stg = RS_Assign;
    }
    if (Stg == RS_Split) {
      // Mali RAGreedy::enqueue (0x27fec20): ONLY RS_Split (2) is deferred to the
      // lower tier (no 0x80000000 bit). RS_Assign (1), RS_Split2 (3), and
      // RS_Spill (4) stay in the high tier.
      Prio = Size;
    } else {
      // RS_Assign / RS_Split2 / RS_Spill: known preference bit 0xC0000000 else 0x80000000.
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

    // Query target allocation hints against full ModeOrder (Mali 0x280c930 /
    // 0x1ff26c0: hints are filtered against ModeOrder, not Pass-1 even-quad AO.Order).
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

    ensureVRegCapacity(VirtReg.reg());
    unsigned VIdx = VirtReg.reg().virtRegIndex();

    // Mali RAGreedy::selectOrSplitImpl (0x2804e90..0x2804e98):
    // Skip tryEvict when Stage == RS_Split (2), jumping directly to 0x280501c.
    if (Stage_[VIdx] != RS_Split) {
      if (MCRegister PhysReg = tryFindEvictionCandidate(VirtReg, Order1)) {
        evictInterference(VirtReg, PhysReg, NewVRegs);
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
      // Mali 0x280503c: skip escalation when !VirtReg.isSpillable() or canRemat.
      if (VirtReg.isSpillable() && !canRematOrSiblingRemat(VirtReg)) {
        In32RegMode_ = false;
        return selectOrSplit(VirtReg, NewVRegs);
      }
    }

    if (Stage_[VIdx] < RS_Split) {
      Stage_[VIdx] = RS_Split;
      NewVRegs.push_back(VirtReg.reg());
      return MCRegister();
    }

    // Region / local splitting before falling through to InlineSpiller
    // (mirrors Mali RAGreedy::selectOrSplitImpl 0x2805270 -> trySplit 0x2802a10).
    // Pass Order1 (not Order2), matching libGLES_mali.so 0x2805270.
    if (Stage_[VIdx] < RS_Spill && VirtReg.isSpillable() && SA_ && SE_) {
      const size_t PrevSize = NewVRegs.size();
      if (trySplit(VirtReg, Order1, NewVRegs) && NewVRegs.size() > PrevSize) {
        return MCRegister();
      }
    }

    // Mali LiveRangeEdit LDPKAInfo / LDPKAOpdInfo (0x275f640 / 0x2760a50 / 0x2760ce0):
    // Stock libLLVM-15.so InlineSpiller rejects non-trivial LD_PKA_* with live
    // virtual-register operands. Rematerialize them directly before delegating
    // to stock InlineSpiller so they never spill to a stack slot.
    if (VirtReg.isSpillable() && tryRematNonTrivialLDPKA(VirtReg, NewVRegs)) {
      return MCRegister();
    }

    // Spill / rematerialize via upstream LLVM 15 InlineSpiller (0x280d020).
    if (VirtReg.isSpillable() && Spiller_) {
      LiveRangeEdit LRE(&VirtReg, NewVRegs, *MF_, *LIS_, VRM_, this, &DeadRemats_);
      Spiller_->spill(LRE);
      for (Register NewReg : LRE.regs()) {
        ensureVRegCapacity(NewReg);
        Stage_[NewReg.virtRegIndex()] = RS_Spill;
        if (LIS_->hasInterval(NewReg)) {
          adjustChildSpillWeight(LIS_->getInterval(NewReg));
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

  /// Stock LLVM 15 RAGreedy::calcSpillCost (RegAllocGreedy.cpp).
  BlockFrequency calcSpillCost() const {
    BlockFrequency Cost;
    for (const auto &BI : StockSA_->getUseBlocks()) {
      Cost += MBFI_->getBlockFreq(BI.MBB);
      if (BI.LiveIn && BI.LiveOut && BI.FirstDef.isValid())
        Cost += MBFI_->getBlockFreq(BI.MBB);
    }
    return Cost;
  }

  /// Stock LLVM 15 RAGreedy::addSplitConstraints (libGLES_mali.so @ 0x27ffc90).
  /// Populates SplitConstraints and outputs the minimum local copy/spill cost
  /// (MinCost) across UseBlocks, including MustSpill, PrefSpill, and mid-block
  /// interference between FirstInstr and LastInstr.
  bool addSplitConstraints(
      llvm::InterferenceCache::Cursor &Intf,
      BlockFrequency &MinCost,
      SmallVectorImpl<SpillPlacement::BlockConstraint> &SplitConstraints) const {
    ArrayRef<llvm::SplitAnalysis::BlockInfo> UseBlocks =
        StockSA_->getUseBlocks();
    SplitConstraints.resize(UseBlocks.size());
    BlockFrequency Cost;
    for (unsigned i = 0; i != UseBlocks.size(); ++i) {
      const auto &BI = UseBlocks[i];
      SpillPlacement::BlockConstraint &BC = SplitConstraints[i];
      BC.Number = BI.MBB->getNumber();
      Intf.moveToBlock(BC.Number);
      BC.Entry = BI.LiveIn ? SpillPlacement::PrefReg : SpillPlacement::DontCare;
      BC.Exit = SpillPlacement::DontCare;
      if (BI.LiveOut) {
        const MachineInstr *LastMI = LIS_->getInstructionFromIndex(BI.LastInstr);
        if (!LastMI || !LastMI->isImplicitDef())
          BC.Exit = SpillPlacement::PrefReg;
      }
      BC.ChangesValue = BI.FirstDef.isValid();
      if (!Intf.hasInterference())
        continue;
      unsigned Copies = 0;
      if (BI.LiveIn) {
        if (Intf.first() <= LIS_->getMBBStartIdx(BI.MBB)) {
          BC.Entry = SpillPlacement::MustSpill;
          ++Copies;
        } else if (Intf.first() < BI.FirstInstr) {
          BC.Entry = SpillPlacement::PrefSpill;
          ++Copies;
        } else if (Intf.first() < BI.LastInstr) {
          ++Copies;
        }
      }
      if (BI.LiveOut) {
        if (Intf.last() >= StockSA_->getLastSplitPoint(BC.Number)) {
          BC.Exit = SpillPlacement::MustSpill;
          ++Copies;
        } else if (Intf.last() > BI.LastInstr) {
          BC.Exit = SpillPlacement::PrefSpill;
          ++Copies;
        } else if (Intf.last() > BI.FirstInstr) {
          ++Copies;
        }
      }
      if (Copies) {
        BlockFrequency Freq = MBFI_->getBlockFreq(BI.MBB);
        for (unsigned c = 0; c < Copies; ++c)
          Cost += Freq;
      }
    }
    MinCost = Cost;
    return true;
  }

  /// Stock LLVM 15 RAGreedy::growRegion (libGLES_mali.so @ 0x28000f0):
  /// - When !PhysReg.isValid() (compact region GlobalCand[0]), marks every
  ///   reached live-through block via SpillPlacer->addPrefSpill(Add, true).
  /// - When PhysReg.isValid(), adds non-interfering through-blocks via
  ///   addLinks() and interfering through-blocks via addConstraints() only.
  void growRegion(MCRegister PhysReg,
                  llvm::InterferenceCache::Cursor &Intf,
                  SmallVectorImpl<unsigned> &ActiveBlocks) const {
    BitVector Todo = StockSA_->getThroughBlocks();
    unsigned AddedTo = 0;
    SmallVector<unsigned, 8> NewBundles;
    const unsigned GroupSize = 8;
    for (;;) {
      ArrayRef<unsigned> Recent = SpillPlacer_->getRecentPositive();
      if (Recent.empty())
        break;
      NewBundles.assign(Recent.begin(), Recent.end());
      for (unsigned Bundle : NewBundles) {
        for (unsigned MBBNum : Bundles_->getBlocks(Bundle)) {
          if (!Todo.test(MBBNum))
            continue;
          Todo.reset(MBBNum);
          ActiveBlocks.push_back(MBBNum);
        }
      }
      if (ActiveBlocks.size() == AddedTo)
        break;
      ArrayRef<unsigned> Add = makeArrayRef(ActiveBlocks).slice(AddedTo);
      AddedTo = ActiveBlocks.size();
      if (!PhysReg.isValid()) {
        SpillPlacer_->addPrefSpill(Add, /*Strong=*/true);
      } else {
        unsigned Links[GroupSize];
        unsigned NumLinks = 0;
        SpillPlacement::BlockConstraint BCS[GroupSize];
        unsigned NumBCS = 0;
        for (unsigned Number : Add) {
          Intf.moveToBlock(Number);
          if (!Intf.hasInterference()) {
            if (NumLinks == GroupSize) {
              SpillPlacer_->addLinks(makeArrayRef(Links, NumLinks));
              NumLinks = 0;
            }
            Links[NumLinks++] = Number;
          } else {
            if (NumBCS == GroupSize) {
              SpillPlacer_->addConstraints(makeArrayRef(BCS, NumBCS));
              NumBCS = 0;
            }
            SpillPlacement::BlockConstraint &BC = BCS[NumBCS++];
            BC.Number = Number;
            BC.ChangesValue = false;
            const MachineBasicBlock *MBB = MF_->getBlockNumbered(Number);
            BC.Entry = (Intf.first() <= LIS_->getMBBStartIdx(MBB))
                           ? SpillPlacement::MustSpill
                           : SpillPlacement::PrefSpill;
            BC.Exit = (Intf.last() >= StockSA_->getLastSplitPoint(Number))
                          ? SpillPlacement::MustSpill
                          : SpillPlacement::PrefSpill;
          }
        }
        if (NumLinks > 0)
          SpillPlacer_->addLinks(makeArrayRef(Links, NumLinks));
        if (NumBCS > 0)
          SpillPlacer_->addConstraints(makeArrayRef(BCS, NumBCS));
      }
      SpillPlacer_->iterate();
    }
  }

  /// Stock LLVM 15 RAGreedy::calcGlobalSplitCost (libGLES_mali.so @ 0x2800cc0).
  BlockFrequency calcGlobalSplitCost(
      llvm::InterferenceCache::Cursor &Intf,
      const BitVector &LiveBundles,
      ArrayRef<unsigned> ActiveBlocks,
      ArrayRef<SpillPlacement::BlockConstraint> SplitConstraints) const {
    BlockFrequency GlobalCost;
    for (const auto &BC : SplitConstraints) {
      const unsigned Number = BC.Number;
      const bool In = LiveBundles.test(Bundles_->getBundle(Number, false));
      const bool Out = LiveBundles.test(Bundles_->getBundle(Number, true));
      unsigned Copies = 0;
      if (BC.Entry != SpillPlacement::DontCare)
        Copies += (In != (BC.Entry == SpillPlacement::PrefReg));
      if (BC.Exit != SpillPlacement::DontCare)
        Copies += (Out != (BC.Exit == SpillPlacement::PrefReg));
      if (Copies) {
        BlockFrequency Freq = MBFI_->getBlockFreq(MF_->getBlockNumbered(Number));
        GlobalCost += Freq;
        if (Copies > 1)
          GlobalCost += Freq;
      }
    }
    for (unsigned Number : ActiveBlocks) {
      const bool In = LiveBundles.test(Bundles_->getBundle(Number, false));
      const bool Out = LiveBundles.test(Bundles_->getBundle(Number, true));
      if (!In && !Out)
        continue;
      BlockFrequency Freq = MBFI_->getBlockFreq(MF_->getBlockNumbered(Number));
      if (!In || !Out) {
        GlobalCost += Freq;
      } else {
        Intf.moveToBlock(Number);
        if (Intf.hasInterference()) {
          GlobalCost += Freq;
          GlobalCost += Freq;
        }
      }
    }
    return GlobalCost;
  }

  /// Stock LLVM 15 RAGreedy::calcCompactRegion (RegAllocGreedy.cpp):
  /// Computes a compact region (GlobalCand[0]) covering UseBlocks without
  /// register interference constraints. Returns true iff a non-trivial compact
  /// region exists (SpillPlacer->finish() == false and LiveBundles.any()).
  bool calcCompactRegion(BitVector &CompactBundles,
                         SmallVectorImpl<unsigned> &CompactActiveBlocks) const {
    ArrayRef<llvm::SplitAnalysis::BlockInfo> UseBlocks =
        StockSA_->getUseBlocks();
    if (UseBlocks.empty())
      return false;

    SmallVector<SpillPlacement::BlockConstraint, 16> SplitConstraints;
    SplitConstraints.resize(UseBlocks.size());
    for (unsigned i = 0; i != UseBlocks.size(); ++i) {
      const auto &BI = UseBlocks[i];
      SpillPlacement::BlockConstraint &BC = SplitConstraints[i];
      BC.Number = BI.MBB->getNumber();
      BC.Entry = BI.LiveIn ? SpillPlacement::PrefReg : SpillPlacement::DontCare;
      BC.Exit = BI.LiveOut ? SpillPlacement::PrefReg : SpillPlacement::DontCare;
      BC.ChangesValue = BI.FirstDef.isValid();
    }

    CompactBundles.clear();
    CompactActiveBlocks.clear();
    SpillPlacer_->prepare(CompactBundles);
    SpillPlacer_->addConstraints(SplitConstraints);
    if (!SpillPlacer_->scanActiveBundles())
      return false;

    llvm::InterferenceCache::Cursor EmptyIntf;
    growRegion(MCRegister(), EmptyIntf, CompactActiveBlocks);
    bool Perfect = SpillPlacer_->finish();
    return !Perfect && CompactBundles.any();
  }

  /// Stock LLVM 15 RAGreedy::calculateRegionSplitCost (libGLES_mali.so @ 0x2800cc0).
  bool findBestRegionSplitStock(ArrayRef<MCPhysReg> Order,
                                bool HasCompact,
                                MCRegister &BestPhys,
                                BitVector &BestBundles,
                                SmallVectorImpl<unsigned> &BestActiveBlocks) const {
    if (StockSA_->getUseBlocks().empty())
      return false;

    BlockFrequency BestCost =
        HasCompact ? BlockFrequency::getMaxFrequency() : calcSpillCost();
    if (BestCost.getFrequency() == 0)
      return false;

    bool Found = false;
    SmallVector<SpillPlacement::BlockConstraint, 16> SplitConstraints;
    BitVector LiveBundles;
    SmallVector<unsigned, 16> ActiveBlocks;

    for (MCPhysReg Cand : Order) {
      MCRegister PhysReg(Cand);
      llvm::InterferenceCache::Cursor Intf;
      Intf.setPhysReg(const_cast<llvm::InterferenceCache &>(ICache_), PhysReg);

      BlockFrequency MinCost = BestCost;
      if (!addSplitConstraints(Intf, MinCost, SplitConstraints))
        continue;

      LiveBundles.clear();
      ActiveBlocks.clear();
      SpillPlacer_->prepare(LiveBundles);
      SpillPlacer_->addConstraints(SplitConstraints);
      if (!SpillPlacer_->scanActiveBundles())
        continue;
      growRegion(PhysReg, Intf, ActiveBlocks);
      SpillPlacer_->finish();
      if (!LiveBundles.any())
        continue;

      BlockFrequency Cost = MinCost;
      Cost += calcGlobalSplitCost(
          Intf, LiveBundles, ActiveBlocks, SplitConstraints);
      if (TraceSplit_) {
        std::fprintf(stderr, "  [RegSplitCand] phys=%s cost=%llu best=%llu liveBundles=%d activeBlks=%zu\n",
                     VTRI_->getName(PhysReg), (unsigned long long)Cost.getFrequency(),
                     (unsigned long long)BestCost.getFrequency(),
                     LiveBundles.count(), ActiveBlocks.size());
      }
      if (Cost < BestCost) {
        BestCost = Cost;
        BestPhys = PhysReg;
        BestBundles = LiveBundles;
        BestActiveBlocks.assign(ActiveBlocks.begin(), ActiveBlocks.end());
        Found = true;
      }
    }
    return Found;
  }

  /// Mali RAGreedy::trySplit (0x2802a10): attempt local or region split via
  /// ValhallSplitAnalysis + ValhallSplitEditor before falling back to spilling.
  bool trySplit(LiveInterval &VirtReg,
                const ValhallAllocationOrder &AO,
                SmallVectorImpl<Register> &NewVRegs) {
    const unsigned OrigSize = VirtReg.getSize();
    SA_->analyze(VirtReg);
    StockSA_->analyze(&VirtReg);
    const unsigned OrigLiveBlocks = StockSA_->countLiveBlocks(&VirtReg);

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
    DenseSet<Register> BlockCompRegs;
    DenseSet<Register> RegionCompRegs;
    bool IsRegionBundlesSplit = false;
    bool MarkInnerSplit2 = false;
    SmallVector<bool, 8> OutIsSingleUse;

    // Default to stock LLVM 15 SplitKit.cpp.o (linked from libLLVMCodeGen.a);
    // allow PYLLVM_STOCK_SPLITKIT=0 for A/B ablation against ValhallSplitEditor.
    const bool UseStockSplitKit =
        !(std::getenv("PYLLVM_STOCK_SPLITKIT") != nullptr &&
          std::getenv("PYLLVM_STOCK_SPLITKIT")[0] == '0');

    if (SA_->isInOneMBB()) {
      // Faithful LLVM 15 RAGreedy::tryLocalSplit (0x2802a10): handles both
      // rematerializable and non-rematerializable single-MBB intervals via
      // GapWeight scoring + stock LLVM 15 SplitEditor.
      LocalSplitPlan Plan;
      if (SA_->findBestLocalSplitLLVM15(CandOrder, CurStage, Plan)) {
        if (UseStockSplitKit && !StockSA_->getUseBlocks().empty()) {
          ArrayRef<SlotIndex> LocalSlots = SA_->getLocalUseSlots();
          StockSE_->reset(LRE, llvm::SplitEditor::SM_Partition);
          StockSE_->openIntv();
          SlotIndex SegStart =
              StockSE_->enterIntvBefore(LocalSlots[Plan.BestBefore]);
          SlotIndex SegEnd =
              StockSE_->leaveIntvAfter(LocalSlots[Plan.BestAfter]);
          StockSE_->useIntv(SegStart, SegEnd);
          SmallVector<unsigned, 8> LRMap;
          StockSE_->finish(&LRMap);
          DidSplit = !LRE.empty();
          for (unsigned i = 0; i < LRE.size() && i < LRMap.size(); ++i) {
            if (LRMap[i] != 0) {
              LocalInnerReg = LRE.get(i);
              break;
            }
          }
        } else {
          DidSplit = SE_->splitLocalRange(LRE, Plan, LocalInnerReg);
        }
        IsLocalLLVM15Split = DidSplit;
        MarkInnerSplit2 = Plan.MarkInnerSplit2;
      }
    } else {
      // Faithful LLVM 15 RAGreedy::tryRegionSplit using libLLVM-15 EdgeBundles
      // + SpillPlacement Hopfield network + stock LLVM 15 SplitEditor
      // (mirrors libGLES_mali.so 0x2800cc0 + 0x2804558).
      const bool EnableRegionSplit =
          !(std::getenv("PYLLVM_REGION_SPLIT") != nullptr &&
            std::getenv("PYLLVM_REGION_SPLIT")[0] == '0');
      if (EnableRegionSplit && Bundles_ && SpillPlacer_) {
        if (UseStockSplitKit) {
          SpillPlacer_->setThreshold(BlockFrequency(MBFI_->getEntryFreq()));
          BitVector CompactBundles;
          SmallVector<unsigned, 16> CompactActiveBlocks;
          bool HasCompact = calcCompactRegion(CompactBundles, CompactActiveBlocks);

          MCRegister BestPhys;
          BitVector BestBundles;
          SmallVector<unsigned, 16> BestActiveBlocks;
          bool HasBest = findBestRegionSplitStock(
              CandOrder, HasCompact, BestPhys, BestBundles, BestActiveBlocks);

          if (HasBest || HasCompact) {
            const char *sm_env = std::getenv("PYLLVM_SPLIT_SPILL_MODE");
            auto RegionSM = (sm_env && sm_env[0] == 's')
                                ? llvm::SplitEditor::SM_Size
                                : llvm::SplitEditor::SM_Partition;
            StockSE_->reset(LRE, RegionSM);

            // Mirror RAGreedy::doRegionSplit (libGLES_mali.so @ 0x2801b90):
            // Map each EdgeBundle to its claiming candidate (0=none, 1=Best, 2=Compact).
            SmallVector<unsigned, 32> BundleOwner(Bundles_->getNumBundles(), 0u);
            unsigned BestIntv = 0;
            unsigned CompactIntv = 0;
            if (HasBest) {
              bool Claimed = false;
              for (int B : BestBundles.set_bits()) {
                if (BundleOwner[B] == 0) {
                  BundleOwner[B] = 1u;
                  Claimed = true;
                }
              }
              if (Claimed)
                BestIntv = StockSE_->openIntv();
            }
            if (HasCompact) {
              bool Claimed = false;
              for (int B : CompactBundles.set_bits()) {
                if (BundleOwner[B] == 0) {
                  BundleOwner[B] = 2u;
                  Claimed = true;
                }
              }
              if (Claimed)
                CompactIntv = StockSE_->openIntv();
            }

            llvm::InterferenceCache::Cursor BestIntf;
            if (HasBest && BestIntv != 0)
              BestIntf.setPhysReg(ICache_, BestPhys);

            auto ownerToIntv = [&](unsigned Owner) -> unsigned {
              if (Owner == 1u) return BestIntv;
              if (Owner == 2u) return CompactIntv;
              return 0u;
            };
            auto ownerFirstIntf = [&](unsigned Owner, unsigned MBBNum) -> SlotIndex {
              if (Owner == 1u) {
                BestIntf.moveToBlock(MBBNum);
                return BestIntf.first();
              }
              return SlotIndex();
            };
            auto ownerLastIntf = [&](unsigned Owner, unsigned MBBNum) -> SlotIndex {
              if (Owner == 1u) {
                BestIntf.moveToBlock(MBBNum);
                return BestIntf.last();
              }
              return SlotIndex();
            };

            for (const auto &BI : StockSA_->getUseBlocks()) {
              const unsigned Num = BI.MBB->getNumber();
              const unsigned OwnIn =
                  BI.LiveIn ? BundleOwner[Bundles_->getBundle(Num, false)] : 0u;
              const unsigned OwnOut =
                  BI.LiveOut ? BundleOwner[Bundles_->getBundle(Num, true)] : 0u;
              const unsigned IntvIn = ownerToIntv(OwnIn);
              const unsigned IntvOut = ownerToIntv(OwnOut);
              if (IntvIn == 0 && IntvOut == 0) {
                if (StockSA_->shouldSplitSingleBlock(BI, false))
                  StockSE_->splitSingleBlock(BI);
                continue;
              }
              SlotIndex LeaveBefore = ownerFirstIntf(OwnIn, Num);
              SlotIndex EnterAfter = ownerLastIntf(OwnOut, Num);
              if (IntvIn != 0 && IntvOut != 0) {
                StockSE_->splitLiveThroughBlock(
                    Num, IntvIn, LeaveBefore, IntvOut, EnterAfter);
              } else if (IntvIn != 0) {
                StockSE_->splitRegInBlock(BI, IntvIn, LeaveBefore);
              } else {
                StockSE_->splitRegOutBlock(BI, IntvOut, EnterAfter);
              }
            }

            for (int MBBNum : StockSA_->getThroughBlocks().set_bits()) {
              const unsigned OwnIn =
                  BundleOwner[Bundles_->getBundle(MBBNum, false)];
              const unsigned OwnOut =
                  BundleOwner[Bundles_->getBundle(MBBNum, true)];
              const unsigned IntvIn = ownerToIntv(OwnIn);
              const unsigned IntvOut = ownerToIntv(OwnOut);
              if (IntvIn == 0 && IntvOut == 0)
                continue;
              SlotIndex LeaveBefore = ownerFirstIntf(OwnIn, MBBNum);
              SlotIndex EnterAfter = ownerLastIntf(OwnOut, MBBNum);
              StockSE_->splitLiveThroughBlock(
                  MBBNum, IntvIn, LeaveBefore, IntvOut, EnterAfter);
            }

            SmallVector<unsigned, 8> LRMap;
            StockSE_->finish(&LRMap);
            DidSplit = !LRE.empty();
            for (unsigned i = 0; i < LRE.size() && i < LRMap.size(); ++i) {
              if (LRMap[i] == 0) RegionCompRegs.insert(LRE.get(i));
            }
            IsRegionBundlesSplit = DidSplit;
            if (TraceSplit_) {
              std::fprintf(stderr, "[ValhallSplit] %%%u region phys=%s hasCompact=%d bestIntv=%u compactIntv=%u useBlks=%zu origLiveBlks=%u -> %u children\n",
                           VirtReg.reg().virtRegIndex(),
                           HasBest ? VTRI_->getName(BestPhys) : "none",
                           (int)HasCompact, BestIntv, CompactIntv,
                           StockSA_->getUseBlocks().size(), OrigLiveBlocks, LRE.size());
              for (unsigned ci = 0; ci < LRE.size(); ++ci) {
                Register CR = LRE.get(ci);
                unsigned clb = LIS_->hasInterval(CR) ? StockSA_->countLiveBlocks(&LIS_->getInterval(CR)) : 0;
                unsigned csz = LIS_->hasInterval(CR) ? LIS_->getInterval(CR).getSize() : 0;
                unsigned clrm = (ci < LRMap.size()) ? LRMap[ci] : 999;
                std::fprintf(stderr, "  child %%%u lrMap=%u size=%u liveBlks=%u\n",
                             CR.virtRegIndex(), clrm, csz, clb);
              }
            }
          }
        } else if (!UseStockSplitKit) {
          bool IsRemat = canRematOrSiblingRemat(VirtReg);
          RegionSplitPlan RPlan;
          if (SA_->findBestRegionSplitLLVM15(CandOrder, *Bundles_, *SpillPlacer_,
                                             IsRemat, RPlan)) {
            DidSplit = SE_->splitRegionBundles(LRE, RPlan, *Bundles_, &RegionCompRegs);
            IsRegionBundlesSplit = DidSplit;
          }
        }
        if (!DidSplit && UseStockSplitKit) {
          // Mirror LLVM 15 RAGreedy::tryBlockSplit (SplitSpillMode, default
          // SM_Size), then fall back to tryInstructionSplit (SingleInstrs=true,
          // always SM_Size per RegAllocGreedy.cpp.o).
          const char *sm_env = std::getenv("PYLLVM_SPLIT_SPILL_MODE");
          auto BlockSM = (sm_env && sm_env[0] == 's')
                             ? llvm::SplitEditor::SM_Size
                             : llvm::SplitEditor::SM_Partition;
          bool AnyBlockSplit = false;
          for (const auto &BI : StockSA_->getUseBlocks()) {
            if (StockSA_->shouldSplitSingleBlock(BI, false)) {
              AnyBlockSplit = true;
              break;
            }
          }
          if (AnyBlockSplit) {
            StockSE_->reset(LRE, BlockSM);
            for (const auto &BI : StockSA_->getUseBlocks()) {
              if (StockSA_->shouldSplitSingleBlock(BI, false))
                StockSE_->splitSingleBlock(BI);
            }
            SmallVector<unsigned, 8> LRMap;
            StockSE_->finish(&LRMap);
            DidSplit = !LRE.empty();
            for (unsigned i = 0; i < LRE.size() && i < LRMap.size(); ++i) {
              if (LRMap[i] == 0) BlockCompRegs.insert(LRE.get(i));
            }
            IsBlockLLVM15Split = DidSplit;
          }
          const bool EnableInstrSplit =
              !(std::getenv("PYLLVM_INSTR_SPLIT") != nullptr &&
                std::getenv("PYLLVM_INSTR_SPLIT")[0] == '0');
          if (!DidSplit && EnableInstrSplit) {
            bool AnyInstrSplit = false;
            for (const auto &BI : StockSA_->getUseBlocks()) {
              if (StockSA_->shouldSplitSingleBlock(BI, true)) {
                AnyInstrSplit = true;
                break;
              }
            }
            if (AnyInstrSplit) {
              StockSE_->reset(LRE, llvm::SplitEditor::SM_Size);
              for (const auto &BI : StockSA_->getUseBlocks()) {
                if (StockSA_->shouldSplitSingleBlock(BI, true))
                  StockSE_->splitSingleBlock(BI);
              }
              SmallVector<unsigned, 8> LRMap;
              StockSE_->finish(&LRMap);
              DidSplit = !LRE.empty();
              for (unsigned i = 0; i < LRE.size() && i < LRMap.size(); ++i) {
                if (LRMap[i] == 0) BlockCompRegs.insert(LRE.get(i));
              }
              IsBlockLLVM15Split = DidSplit;
            }
          }
        } else if (SE_->splitSingleBlocks(LRE, BlockCompRegs,
                                          /*OnlyIfSubregNarrows=*/false)) {
          DidSplit = true;
          IsBlockLLVM15Split = true;
        }
        if (!DidSplit && canRemat(VirtReg)) {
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
      const bool NoShrink =
          LIS_->hasInterval(NewReg) &&
          LIS_->getInterval(NewReg).getSize() >= OrigSize;
      if (IsLocalLLVM15Split) {
        // Mirror LLVM 15 RAGreedy::tryLocalSplit (0x2803e20):
        // split children start at RS_New (-> RS_Assign on enqueue); only the
        // inner interval advances to RS_Split2 when (BestAfter - BestBefore) +
        // BeforeCopy + AfterCopy >= NumGaps (or if no size reduction occurred).
        Stage_[NewReg.virtRegIndex()] =
            (MarkInnerSplit2 && NewReg == LocalInnerReg)
                ? static_cast<uint8_t>(RS_Split2)
                : (NoShrink ? NextOutStage : static_cast<uint8_t>(RS_New));
      } else if (IsBlockLLVM15Split) {
        // Mirror LLVM 15 tryBlockSplit: per-block local intervals start at
        // RS_New (-> RS_Assign), while CompReg advances to RS_Spill.
        Stage_[NewReg.virtRegIndex()] =
            BlockCompRegs.count(NewReg)
                ? static_cast<uint8_t>(RS_Spill)
                : (NoShrink ? NextOutStage : static_cast<uint8_t>(RS_New));
      } else if (IsRegionBundlesSplit) {
        // Mirror LLVM 15 RAGreedy::doRegionSplit (libGLES_mali.so @ 0x2801b90):
        // complement interval(s) (LRMap == 0, including splitSeparateComponents)
        // advance to RS_Spill; non-complement region children advance to
        // RS_Split2 when countLiveBlocks(NewLI) >= OrigLiveBlocks, else RS_New.
        const bool RegionNoShrink =
            UseStockSplitKit
                ? (LIS_->hasInterval(NewReg) &&
                   StockSA_->countLiveBlocks(&LIS_->getInterval(NewReg)) >=
                       OrigLiveBlocks)
                : NoShrink;
        Stage_[NewReg.virtRegIndex()] =
            RegionCompRegs.count(NewReg)
                ? static_cast<uint8_t>(RS_Spill)
                : (RegionNoShrink ? NextOutStage
                                  : static_cast<uint8_t>(RS_New));
      } else {
        bool SingleUseRemat =
            (IsRematSplit && i < OutIsSingleUse.size() && OutIsSingleUse[i]);
        Stage_[NewReg.virtRegIndex()] =
            SingleUseRemat ? static_cast<uint8_t>(RS_Spill) : NextOutStage;
      }
      if (LIS_->hasInterval(NewReg)) {
        adjustChildSpillWeight(LIS_->getInterval(NewReg));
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

  /// Adjust split/spill child spill weight from stock libLLVM-15.so to match
  /// Mali LiveRangeEdit::calculateRegClassAndHint (0x2762f80) ->
  /// VirtRegAuxInfo::weightCalcHelper(LI, nullptr, nullptr, /*Spiller=*/nullptr).
  /// Stock libLLVM-15.so multiplies by 0.5f iff VirtRegAuxInfo::isRematerializable;
  /// Mali multiplies by 0.05f (0x3d4ccccd) under the same condition.
  void adjustChildSpillWeight(LiveInterval &NewLI) const {
    if (NewLI.empty() || !NewLI.isSpillable()) return;
    if (VirtRegAuxInfo::isRematerializable(NewLI, *LIS_, *VRM_, *TII_)) {
      NewLI.setWeight((NewLI.weight() / 0.5f) * 0.05f);
    }
  }

  /// Trace a single-VNI virtual register (or split sibling) back through full
  /// COPY chains to its defining non-trivial LD_PKA_* instruction (one with
  /// MCID::Rematerializable && !MCID::CheapAsAMove that reads at least one
  /// virtual register, which stock libLLVM-15.so InlineSpiller refuses to remat).
  /// Mirror ValhallInstrInfo::allowNonTrivialRemat (0x1efdfe0: getBaseOpcode == 0x7c).
  bool isLDPKAInstruction(const MachineInstr &MI) const {
    if (!MI.getDesc().isRematerializable()) return false;
    const auto *VTII = static_cast<const ValhallInstrInfo *>(TII_);
    const char *Name = VTII ? VTII->getOpcodeName(MI.getOpcode()) : nullptr;
    return Name != nullptr && StringRef(Name).startswith("LD_PKA_");
  }

  MachineInstr *findNonTrivialLDPKADef(const LiveInterval &VirtReg,
                                       SlotIndex &OutDefIdx) const {
    if (VirtReg.getNumValNums() != 1) return nullptr;
    const VNInfo *CurVNI = VirtReg.getValNumInfo(0);
    if (!CurVNI || CurVNI->isPHIDef() || CurVNI->isUnused()) return nullptr;
    Register OrigReg = VRM_ ? VRM_->getOriginal(VirtReg.reg()) : VirtReg.reg();
    unsigned Hop = 0;
    while (Hop++ < 64) {
      MachineInstr *MI = LIS_->getInstructionFromIndex(CurVNI->def);
      if (!MI) return nullptr;
      if (MI->isCopy() && MI->getNumOperands() >= 2 &&
          MI->getOperand(0).getSubReg() == 0 &&
          MI->getOperand(1).getSubReg() == 0) {
        Register Src = MI->getOperand(1).getReg();
        if (!Src.isVirtual() || !LIS_->hasInterval(Src)) return nullptr;
        if (VRM_ && VRM_->getOriginal(Src) != OrigReg) return nullptr;
        const LiveInterval &SrcLI = LIS_->getInterval(Src);
        CurVNI = SrcLI.getVNInfoBefore(CurVNI->def);
        if (!CurVNI || CurVNI->isPHIDef() || CurVNI->isUnused()) return nullptr;
        continue;
      }
      // Must be non-trivial LD_PKA_* (ValhallInstrInfo::allowNonTrivialRemat
      // 0x1efdfe0 checks getBaseOpcode == 0x7c = LD_PKA_* ONLY; ALU ops like
      // FMUL_f32/FMA_f32 also carry MCID::Rematerializable but are NOT allowed).
      if (!isLDPKAInstruction(*MI) ||
          TII_->isTriviallyReMaterializable(*MI)) {
        return nullptr;
      }
      bool HasVRegUse = false;
      for (const MachineOperand &MO : MI->operands()) {
        if (MO.isReg() && MO.readsReg() && MO.getReg().isVirtual()) {
          HasVRegUse = true;
          break;
        }
      }
      if (!HasVRegUse) return nullptr;
      OutDefIdx = CurVNI->def;
      return MI;
    }
    return nullptr;
  }

  /// Mirror Mali LiveRangeEdit::LDPKAInfo / LDPKAOpdInfo (0x275f640 / 0x2760a50 /
  /// 0x2760ce0) + ValhallInstrInfo::allowNonTrivialRemat (0x1efdfe0):
  /// Rematerialize a non-trivial LD_PKA_* (reading live virtual register(s)) at
  /// every use of VirtReg into fresh RS_Spill single-use vregs, avoiding stack
  /// spills when stock libLLVM-15.so InlineSpiller would reject it.
  bool tryRematNonTrivialLDPKA(LiveInterval &VirtReg,
                               SmallVectorImpl<Register> &NewVRegs) {
    SlotIndex DefIdx;
    MachineInstr *DefMI = findNonTrivialLDPKADef(VirtReg, DefIdx);
    if (!DefMI) return false;

    const Register Reg = VirtReg.reg();
    const TargetRegisterClass *RC = MRI_->getRegClass(Reg);
    const TargetRegisterClass *DefRC =
        DefMI->getOperand(0).getReg().isVirtual()
            ? MRI_->getRegClass(DefMI->getOperand(0).getReg())
            : RC;
    if (!RC || !DefRC || RC != DefRC) return false;

    // Collect virtual-register operands of DefMI and their VNI at DefIdx.
    SmallVector<std::pair<Register, const VNInfo *>, 4> OpdVNIs;
    for (const MachineOperand &MO : DefMI->operands()) {
      if (!MO.isReg() || !MO.readsReg() || MO.isUndef()) continue;
      Register OpReg = MO.getReg();
      if (!OpReg.isVirtual()) continue;
      if (!LIS_->hasInterval(OpReg)) return false;
      const LiveInterval &OpLI = LIS_->getInterval(OpReg);
      const VNInfo *OpVNI = OpLI.getVNInfoBefore(DefIdx);
      if (!OpVNI || OpVNI->isUnused()) return false;
      OpdVNIs.push_back({OpReg, OpVNI});
    }
    if (OpdVNIs.empty()) return false;

    // Collect unique use instructions of VirtReg and verify all operands live
    // with the exact same VNI at every use.
    SmallVector<MachineInstr *, 8> UseMIs;
    SmallPtrSet<MachineInstr *, 8> SeenUse;
    for (MachineOperand &MO : MRI_->use_nodbg_operands(Reg)) {
      MachineInstr *UseMI = MO.getParent();
      if (!UseMI || UseMI->isPHI()) return false;
      if (!SeenUse.insert(UseMI).second) continue;
      SlotIndex UseIdx = LIS_->getInstructionIndex(*UseMI).getBaseIndex();
      for (const auto &KV : OpdVNIs) {
        const LiveInterval &OpLI = LIS_->getInterval(KV.first);
        if (OpLI.getVNInfoBefore(UseIdx) != KV.second) return false;
      }
      UseMIs.push_back(UseMI);
    }
    if (UseMIs.empty()) return false;

    const Register RootOrig = VRM_ ? VRM_->getOriginal(Reg) : Reg;
    const bool DirectDef = (DefMI->getOperand(0).getReg() == Reg);

    for (MachineInstr *UseMI : UseMIs) {
      Register NewReg = MRI_->createVirtualRegister(RC);
      if (VRM_) {
        VRM_->grow();
        VRM_->setIsSplitFromReg(NewReg, RootOrig);
      }
      ensureVRegCapacity(NewReg);
      Stage_[NewReg.virtRegIndex()] = RS_Spill;

      MachineInstr *CloneMI = MF_->CloneMachineInstr(DefMI);
      CloneMI->getOperand(0).setReg(NewReg);
      CloneMI->getOperand(0).setSubReg(0);
      CloneMI->getOperand(0).setIsDead(false);
      for (unsigned oi = 1; oi < CloneMI->getNumOperands(); ++oi) {
        MachineOperand &CMO = CloneMI->getOperand(oi);
        if (CMO.isReg() && CMO.readsReg()) {
          CMO.setIsKill(false);
        }
      }
      UseMI->getParent()->insert(UseMI->getIterator(), CloneMI);
      LIS_->InsertMachineInstrInMaps(*CloneMI);

      for (MachineOperand &UMO : UseMI->operands()) {
        if (UMO.isReg() && UMO.readsReg() && UMO.getReg() == Reg) {
          UMO.setReg(NewReg);
          UMO.setIsKill(true);
        }
      }

      LiveInterval &NewLI = LIS_->createAndComputeVirtRegInterval(NewReg);
      if (VRAI_) {
        VRAI_->calculateSpillWeightAndHint(NewLI);
        adjustChildSpillWeight(NewLI);
      }
      NewVRegs.push_back(NewReg);
    }

    // Remove the dead original VirtReg def (direct LD_PKA_* or sibling COPY).
    if (MRI_->use_nodbg_empty(Reg)) {
      SmallVector<MachineInstr *, 4> DeadDefs;
      for (MachineInstr &DMI : MRI_->def_instructions(Reg)) {
        DeadDefs.push_back(&DMI);
      }
      for (MachineInstr *DMI : DeadDefs) {
        LIS_->RemoveMachineInstrFromMaps(*DMI);
        DMI->eraseFromParent();
      }
      LIS_->removeInterval(Reg);
      if (DirectDef) {
        for (const auto &KV : OpdVNIs) {
          if (LIS_->hasInterval(KV.first)) {
            LIS_->shrinkToUses(&LIS_->getInterval(KV.first));
          }
        }
      }
    }

    if (TraceRA_) {
      std::fprintf(stderr, "[ValhallRA] remat-ldpka %%%u (%s) -> %zu new vregs (mode32=%d)\n",
                   Reg.virtRegIndex(),
                   VTRI_->getRegClassName(RC),
                   UseMIs.size(), (int)In32RegMode_);
    }
    return true;
  }

  bool canRemat(const LiveInterval &VirtReg) const {
    if (VirtReg.getNumValNums() != 1) return false;
    const VNInfo *VNI = VirtReg.getValNumInfo(0);
    if (!VNI || VNI->isPHIDef() || VNI->isUnused()) return false;
    MachineInstr *DefMI = LIS_->getInstructionFromIndex(VNI->def);
    if (!DefMI) return false;
    // Mali LiveRangeEdit::anyRematerializable (0x275f640) + allowNonTrivialRemat
    // (0x1efdfe0: getBaseOpcode == 0x7c = LD_PKA_* ONLY).
    if (!TII_->isTriviallyReMaterializable(*DefMI) &&
        !isLDPKAInstruction(*DefMI)) {
      return false;
    }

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
  bool TraceSplit_ = false;

  MachineFunction *MF_ = nullptr;
  MachineRegisterInfo *MRI_ = nullptr;
  const ValhallRegisterInfo *VTRI_ = nullptr;
  const TargetInstrInfo *TII_ = nullptr;
  LiveIntervals *LIS_ = nullptr;
  SlotIndexes *Indexes_ = nullptr;
  VirtRegMap *VRM_ = nullptr;
  LiveRegMatrix *Matrix_ = nullptr;
  MachineBlockFrequencyInfo *MBFI_ = nullptr;
  MachineDominatorTree *MDT_ = nullptr;
  MachineLoopInfo *Loops_ = nullptr;
  EdgeBundles *Bundles_ = nullptr;
  SpillPlacement *SpillPlacer_ = nullptr;
  RegisterClassInfo RCI_;
  std::unique_ptr<VirtRegAuxInfo> VRAI_;
  std::unique_ptr<Spiller> Spiller_;
  std::unique_ptr<ValhallSplitAnalysis> SA_;
  std::unique_ptr<ValhallSplitEditor> SE_;
  llvm::InterferenceCache ICache_;
  std::unique_ptr<llvm::SplitAnalysis> StockSA_;
  std::unique_ptr<llvm::SplitEditor> StockSE_;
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
