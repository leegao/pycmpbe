#include "valhall_ragreedy.h"
#include "valhall_target.h"

#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/CalcSpillWeights.h"
#include "llvm/CodeGen/LiveInterval.h"
#include "llvm/CodeGen/LiveIntervalUnion.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/VirtRegMap.h"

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

class ValhallRAGreedyPass final : public MachineFunctionPass {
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
    AU.addRequired<MachineLoopInfo>();
    AU.addPreserved<MachineLoopInfo>();
    AU.addRequired<SlotIndexes>();
    AU.addPreserved<SlotIndexes>();
    AU.addRequired<LiveIntervals>();
    AU.addPreserved<LiveIntervals>();
    AU.addRequired<VirtRegMap>();
    AU.addPreserved<VirtRegMap>();
    AU.addRequired<LiveRegMatrix>();
    AU.addPreserved<LiveRegMatrix>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (OutNeedsSplitFallback_) *OutNeedsSplitFallback_ = false;

    MF_ = &MF;
    MRI_ = &MF.getRegInfo();
    VTRI_ = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    LIS_ = &getAnalysis<LiveIntervals>();
    Indexes_ = &getAnalysis<SlotIndexes>();
    VRM_ = &getAnalysis<VirtRegMap>();
    Matrix_ = &getAnalysis<LiveRegMatrix>();
    MBFI_ = &getAnalysis<MachineBlockFrequencyInfo>();
    Loops_ = &getAnalysis<MachineLoopInfo>();

    MRI_->freezeReservedRegs(MF);
    RCI_.runOnMachineFunction(MF);

    VirtRegAuxInfo VRAI(MF, *LIS_, *VRM_, *Loops_, *MBFI_);
    VRAI.calculateSpillWeightsAndHints();

    const unsigned NumVRegs = MRI_->getNumVirtRegs();
    Cascade_.assign(NumVRegs, 0u);
    NextCascade_ = 1u;
    In32RegMode_ = StartIn32RegMode_;
    TraceRA_ = (std::getenv("PYLLVM_TRACE_RA") != nullptr &&
                std::getenv("PYLLVM_TRACE_RA")[0] == '1');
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
      LiveInterval &LI = LIS_->getInterval(Reg);
      if (LI.empty()) continue;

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
        for (unsigned j = 0; j < NumVRegs; ++j) {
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
          std::fprintf(stderr, "[ValhallRA] pop %%%u (%s) prio=0x%08x size=%u in1mbb=%d w=%.3f -> %s (mode32=%d ev=%zu)\n",
                       Reg.virtRegIndex(),
                       VTRI_->getRegClassName(MRI_->getRegClass(Reg)),
                       Top.first, LI.getSize(), (int)(LIS_->intervalIsInOneMBB(LI) != nullptr),
                       LI.weight(), VTRI_->getName(PhysReg), (int)In32RegMode_,
                       NewVRegs.size());
        }
        Matrix_->assign(LI, PhysReg);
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

    return true;
  }

private:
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

    // Known preference bit: 0xC0000000 if VRM->hasKnownPreference, else 0x80000000.
    Prio |= VRM_->hasKnownPreference(Reg) ? 0xC0000000u : 0x80000000u;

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

  /// Check whether VirtReg can evict all interfering vregs on PhysReg under
  /// LLVM 15's DefaultEvictionAdvisor cost model.
  bool canEvictInterferenceBasedOnCost(const LiveInterval &VirtReg,
                                       MCRegister PhysReg,
                                       bool IsHint,
                                       EvictionCost &MaxCost) const {
    EvictionCost Cost;
    unsigned Cascade = Cascade_[VirtReg.reg().virtRegIndex()];

    for (MCRegUnitIterator Units(PhysReg, VTRI_); Units.isValid(); ++Units) {
      LiveIntervalUnion::Query &Q = Matrix_->query(VirtReg, *Units);
      if (Q.interferingVRegs().size() >= 10) return false;

      for (const LiveInterval *Intf : llvm::reverse(Q.interferingVRegs())) {
        if (!Intf->isSpillable()) return false;

        bool IsLocal = LIS_->intervalIsInOneMBB(*Intf);
        if (Intf->weight() >= VirtReg.weight()) {
          // Equal weight: only allow if Intf is local and VirtReg is global,
          // or if VirtReg is a hint (handled below).
          if (!IsHint && !(Intf->weight() == VirtReg.weight() &&
                           IsLocal && !LIS_->intervalIsInOneMBB(VirtReg))) {
            return false;
          }
        }

        // Prevent eviction cascades (livelock) for non-hint evictions.
        unsigned IntfCascade = Cascade_[Intf->reg().virtRegIndex()];
        if (Cascade && IntfCascade >= Cascade) {
          if (!IsHint) return false;
        }

        if (VRM_->hasPreferredPhys(Intf->reg())) {
          Cost.BrokenHints += 1;
        }
        Cost.MaxWeight = std::max(Cost.MaxWeight, Intf->weight());
        if (!(Cost < MaxCost)) return false;
      }
    }

    if (IsHint) {
      // Hint eviction: allowed only if we break at most 0 existing preferred
      // hints and every interfering vreg has strictly lower weight (or equal
      // weight when it doesn't have a preferred physreg).
      if (Cost.BrokenHints > 0) return false;
      if (Cost.MaxWeight > VirtReg.weight()) return false;
    }

    MaxCost = Cost;
    return true;
  }

  /// Find best eviction candidate in AO (hints first, then non-hints).
  MCRegister tryFindEvictionCandidate(const LiveInterval &VirtReg,
                                      const ValhallAllocationOrder &AO) const {
    MCRegister BestPhys;
    EvictionCost BestCost;
    BestCost.setMax();

    auto consider = [&](MCPhysReg PhysReg, bool IsHint) {
      if (Matrix_->checkRegMaskInterference(VirtReg, PhysReg)) return;
      if (Matrix_->checkRegUnitInterference(VirtReg, PhysReg)) return;
      if (canEvictInterferenceBasedOnCost(VirtReg, PhysReg, IsHint, BestCost)) {
        BestPhys = MCRegister(PhysReg);
      }
    };

    for (MCPhysReg H : AO.Hints) {
      consider(H, /*IsHint=*/true);
      if (BestPhys) return BestPhys;
    }
    for (MCPhysReg R : AO.Order) {
      if (AO.isHint(R)) continue;
      consider(R, /*IsHint=*/false);
    }
    return BestPhys;
  }

  /// Evict all virtual registers interfering with VirtReg on PhysReg and
  /// append them to NewVRegs for re-enqueuing.
  void evictInterference(const LiveInterval &VirtReg,
                         MCRegister PhysReg,
                         SmallVectorImpl<Register> &NewVRegs) {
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

    if (In32RegMode_ && AllowModeEscalation_) {
      In32RegMode_ = false;
      return selectOrSplit(VirtReg, NewVRegs);
    }

    if (OutNeedsSplitFallback_) {
      *OutNeedsSplitFallback_ = true;
    }
    return MCRegister();
  }

  bool StartIn32RegMode_ = true;
  bool AllowModeEscalation_ = true;
  bool *OutNeedsSplitFallback_ = nullptr;
  bool In32RegMode_ = true;
  bool TraceRA_ = false;

  MachineFunction *MF_ = nullptr;
  MachineRegisterInfo *MRI_ = nullptr;
  const ValhallRegisterInfo *VTRI_ = nullptr;
  LiveIntervals *LIS_ = nullptr;
  SlotIndexes *Indexes_ = nullptr;
  VirtRegMap *VRM_ = nullptr;
  LiveRegMatrix *Matrix_ = nullptr;
  MachineBlockFrequencyInfo *MBFI_ = nullptr;
  MachineLoopInfo *Loops_ = nullptr;
  RegisterClassInfo RCI_;

  std::priority_queue<std::pair<uint32_t, uint32_t>> Queue_;
  std::vector<unsigned> Cascade_;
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
