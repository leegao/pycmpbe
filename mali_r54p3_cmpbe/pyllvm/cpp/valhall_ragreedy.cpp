#include "valhall_ragreedy.h"
#include "llvm15_codegen_private.h"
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
    SetOfBrokenHints_.clear();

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

      // Snapshot pre-selectOrSplit metrics so TraceRA_ never dereferences
      // a LiveInterval removed by tryRematNonTrivialLDPKA / InlineSpiller
      // and logs pre-split size matching Oracle's select trace.
      const unsigned PreSize = TraceRA_ ? LI.getSize() : 0u;
      const float PreWeight = TraceRA_ ? LI.weight() : 0.0f;
      const int PreIn1MBB =
          (TraceRA_ && LIS_->intervalIsInOneMBB(LI) != nullptr) ? 1 : 0;

      NewVRegs.clear();
      MCRegister PhysReg = selectOrSplit(LI, NewVRegs);
      if (OutNeedsSplitFallback_ && *OutNeedsSplitFallback_) {
        if (TraceRA_) {
          std::fprintf(stderr, "[ValhallRA] FALLBACK triggered on %%%u (%s) size=%u w=%.3f\n",
                       Reg.virtRegIndex(),
                       VTRI_->getRegClassName(MRI_->getRegClass(Reg)),
                       PreSize, PreWeight);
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
                       Top.first, PreSize, PreIn1MBB,
                       PreWeight, VTRI_->getName(PhysReg), (int)In32RegMode_,
                       NewVRegs.size());
        }
        Matrix_->assign(LI, PhysReg);
      } else if (TraceRA_) {
        std::fprintf(stderr, "[ValhallRA] defer %%%u (%s) -> stg=%u prio=0x%08x size=%u w=%.6g (mode32=%d)\n",
                     Reg.virtRegIndex(),
                     VTRI_->getRegClassName(MRI_->getRegClass(Reg)),
                     (unsigned)Stage_[Reg.virtRegIndex()],
                     Top.first, PreSize, PreWeight, (int)In32RegMode_);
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

  struct HintInfo {
    uint64_t Freq;
    Register Reg;
    MCRegister PhysReg;
  };

  /// Exact Mali RAGreedy::collectHintInfo (0x2806dd0): collects all full COPY
  /// neighbors of Reg with their block frequencies and assigned PhysRegs.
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

    for (Register Reg : SetOfBrokenHints_) {
      if (!Reg.isVirtual() || !LIS_->hasInterval(Reg) || !VRM_->hasPhys(Reg)) continue;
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
        // 0x28098a8: recolor iff CurCost >= NewCost.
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
  /// Exact Mali RAGreedy::enqueue (libGLES_mali.so @ 0x27fec20).
  void enqueue(LiveInterval &LI) {
    Register Reg = LI.reg();
    unsigned Size = LI.getSize();

    ensureVRegCapacity(Reg);
    uint8_t Stg = Stage_[Reg.virtRegIndex()];
    uint32_t Prio = 0;
    if (Stg == RS_Memory) {
      Prio = MemoryPrioCounter_++;
    } else if (Stg == RS_Split) {
      // ONLY RS_Split (2) is deferred to the lower tier (bit 31 = 0).
      Prio = Size;
    } else {
      if (Stg == RS_New) {
        Stage_[Reg.virtRegIndex()] = RS_Assign;
        Stg = RS_Assign;
      }
      const TargetRegisterClass *RC = MRI_->getRegClass(Reg);
      // Mali 0x27fec20: IsLong = (Size >> 4) > 2 * getNumRegsToCoverRegFile(RC).
      // Uses static MC->RegsSize (16 for gp128regs), never shrunk in 32-reg mode.
      unsigned NumRegs = VTRI_->getNumRegsToCoverRegFile(RC);
      bool IsLong = (Size >> 4) > (2u * NumRegs);

      // ONLY local RS_Assign (Stg == RS_Assign && !IsLong && inOneMBB) uses the
      // local distance/AllocPrio tier (bit 29 = 0). Global RS_Assign, IsLong,
      // RS_Split2 (3), and RS_Spill (4) ALL get Size + 0x20000000u (bit 29 = 1)
      // so spill-created RS_Spill w=inf vregs pop ahead of local RS_Assign.
      if (Stg == RS_Assign && !IsLong && !LI.empty() &&
          LIS_->intervalIsInOneMBB(LI)) {
        // reverseLocalAssignment (vtable+0x160) is always false on Valhall.
        int64_t Dist = LI.beginIndex().distance(Indexes_->getLastIndex());
        if (Dist < 0) Dist = 0;
        Prio = static_cast<uint32_t>(Dist) >> 2;
        if (VTRI_->getEnableAllocPrio()) {
          Prio |= (static_cast<uint32_t>(RC->AllocationPriority) << 24);
        }
      } else {
        Prio = Size + 0x20000000u;
      }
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
  /// Mirrors Mali RAGreedy::tryAssign (0x2804d00): when a non-hint free register
  /// is chosen and MRI->getSimpleHint is a physical reg in Order, attempts hint
  /// eviction (IsHint=true) and otherwise records &VirtReg in SetOfBrokenHints_.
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
          bool RegMaskBad = Matrix_->checkRegMaskInterference(VirtReg, Hint);
          bool RegUnitBad = !RegMaskBad && Matrix_->checkRegUnitInterference(VirtReg, Hint);
          bool CanEv = !RegMaskBad && !RegUnitBad &&
                       canEvictInterferenceBasedOnCost(VirtReg, Hint, /*IsHint=*/true, Cost);
          if (TraceRA_ >= 2 && !CanEv) {
            std::fprintf(stderr, "    [hint-reject] %%%u hint=%s free=%s reason=%s\n",
                         VirtReg.reg().virtRegIndex(), VTRI_->getName(Hint),
                         VTRI_->getName(R),
                         RegMaskBad ? "regMask" : (RegUnitBad ? "regUnit" : "canEvict"));
          }
          if (CanEv) {
            evictInterference(VirtReg, Hint, NewVRegs);
            return MCRegister(Hint);
          }
          SetOfBrokenHints_.insert(VirtReg.reg());
        } else if (TraceRA_ >= 2 && Hint.isPhysical()) {
          std::fprintf(stderr, "    [hint-reject] %%%u hint=%s free=%s reason=notInOrder\n",
                       VirtReg.reg().virtRegIndex(), VTRI_->getName(Hint), VTRI_->getName(R));
        }
        return MCRegister(R);
      }
    }
    return MCRegister();
  }

  /// LLVM 15 RegAllocEvictionAdvisor::canReassign (libGLES_mali.so @ 0x27ff7c0):
  /// Returns true if VirtReg has a free physical register other than PrevReg
  /// in its Pass-1 allocation order. Matches 0x27ff8d0..0x27ff954 verbatim:
  /// checks main-range interference per regunit via LiveIntervalUnion::Query
  /// (not subrange-aware LiveRegMatrix::checkInterference).
  bool canReassign(const LiveInterval &VirtReg, MCRegister PrevReg) const {
    auto isPhysRegFreeMainRange = [&](MCPhysReg R) -> bool {
      for (MCRegUnitIterator Units(R, VTRI_); Units.isValid(); ++Units) {
        if (Matrix_->query(VirtReg, *Units).checkInterference()) {
          return false;
        }
      }
      return true;
    };
    ValhallAllocationOrder AO =
        buildAllocationOrder(VirtReg.reg(), /*UseDynamicOrder=*/true);
    for (MCPhysReg H : AO.Hints) {
      if (MCRegister(H) == PrevReg) continue;
      if (isPhysRegFreeMainRange(H)) {
        return true;
      }
    }
    for (MCPhysReg R : AO.Order) {
      if (AO.isHint(R)) continue;
      if (MCRegister(R) == PrevReg) continue;
      if (isPhysRegFreeMainRange(R)) {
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
      if (Q.interferingVRegs().size() >= 10) {
        if (TraceRA_ >= 2) {
          std::fprintf(stderr, "    [evict-reject] %%%u -> %s reason=qsize(%zu)\n",
                       VirtReg.reg().virtRegIndex(), VTRI_->getName(PhysReg),
                       Q.interferingVRegs().size());
        }
        return false;
      }

      for (const LiveInterval *Intf : llvm::reverse(Q.interferingVRegs())) {
        // Prevent eviction cascades (livelock) and enforce LLVM 15's
        // unspillable-vs-unspillable constrained-class rule (0x27fc668..0x27fc7c4).
        bool Forced = false;
        unsigned IntfCascade = (Intf->reg().virtRegIndex() < Cascade_.size())
                                   ? Cascade_[Intf->reg().virtRegIndex()] : 0u;
        if (VirtReg.isSpillable()) {
          // 0x27fc67c..0x27fc698: LLVM 15 only checks Cascade > IntfCascade here;
          // unspillable Intf (w=inf) is still blocked for non-hint eviction by
          // VirtReg.weight() <= Intf->weight() below, while IsHint eviction of a
          // non-preferred Intf (IntfStage < RS_Spill) is allowed to evict w=inf.
          if (IntfCascade >= Cascade) {
            if (TraceRA_ >= 2) {
              std::fprintf(stderr, "    [evict-reject] %%%u -> %s intf=%%%u reason=cascade(%u>=%u)\n",
                           VirtReg.reg().virtRegIndex(), VTRI_->getName(PhysReg),
                           Intf->reg().virtRegIndex(), IntfCascade, Cascade);
            }
            return false;
          }
        } else {
          if (!Intf->isSpillable()) {
            const TargetRegisterClass *VRC = MRI_->getRegClass(VirtReg.reg());
            const TargetRegisterClass *IRC = MRI_->getRegClass(Intf->reg());
            bool MoreConstrained =
                RCI_.getNumAllocatableRegs(VRC) < RCI_.getNumAllocatableRegs(IRC);
            if (Cascade <= IntfCascade) {
              if (!MoreConstrained) {
                if (TraceRA_ >= 2) {
                  std::fprintf(stderr, "    [evict-reject] %%%u -> %s intf=%%%u reason=unspillable-vs-unspillable\n",
                               VirtReg.reg().virtRegIndex(), VTRI_->getName(PhysReg),
                               Intf->reg().virtRegIndex());
                }
                return false;
              }
              Cost.BrokenHints += 10;
              Forced = true;
            } else {
              Forced = MoreConstrained;
            }
          } else {
            if (IntfCascade >= Cascade) {
              Cost.BrokenHints += 10;
            }
            Forced = true;
          }
        }

        bool IntfHasPref = VRM_->hasPreferredPhys(Intf->reg());
        if (IntfHasPref) {
          Cost.BrokenHints += 1;
        }
        Cost.MaxWeight = std::max(Cost.MaxWeight, Intf->weight());
        if (!(Cost < MaxCost)) {
          if (TraceRA_ >= 2) {
            std::fprintf(stderr, "    [evict-reject] %%%u -> %s intf=%%%u reason=cost(bh=%u,w=%g vs max bh=%u,w=%g)\n",
                         VirtReg.reg().virtRegIndex(), VTRI_->getName(PhysReg),
                         Intf->reg().virtRegIndex(),
                         Cost.BrokenHints, Cost.MaxWeight,
                         MaxCost.BrokenHints, MaxCost.MaxWeight);
          }
          return false;
        }

        if (!Forced) {
          // 0x27fc80c..0x27fc844: allow hint eviction of a non-preferred Intf
          // only when IntfStage < RS_Spill; otherwise require strictly greater weight.
          uint8_t IntfStage = (Intf->reg().virtRegIndex() < Stage_.size())
                                  ? Stage_[Intf->reg().virtRegIndex()]
                                  : static_cast<uint8_t>(RS_New);
          bool AllowHintEvict =
              IsHint && !IntfHasPref && IntfStage < RS_Spill;
          if (!AllowHintEvict && VirtReg.weight() <= Intf->weight()) {
            if (TraceRA_ >= 2) {
              std::fprintf(stderr, "    [evict-reject] %%%u -> %s intf=%%%u reason=weight(v=%g<=i=%g hint=%d pref=%d stg=%u)\n",
                           VirtReg.reg().virtRegIndex(), VTRI_->getName(PhysReg),
                           Intf->reg().virtRegIndex(),
                           VirtReg.weight(), Intf->weight(),
                           (int)IsHint, (int)IntfHasPref, (unsigned)IntfStage);
            }
            return false;
          }
          // 0x27fc848..0x27fc888: EnableLocalReassign guard. Once we already
          // have a candidate (!MaxCost.isMax()), do not let a local VirtReg
          // evict another local Intf unless Intf can be freely reassigned.
          if (IsLocal && !MaxCost.isMax() &&
              LIS_->intervalIsInOneMBB(*Intf)) {
            bool CanR = canReassign(*Intf, PhysReg);
            if (TraceRA_ >= 2) {
              std::fprintf(stderr, "    [local-reassign] %%%u -> %s intf=%%%u canReassign=%d\n",
                           VirtReg.reg().virtRegIndex(), VTRI_->getName(PhysReg),
                           Intf->reg().virtRegIndex(), (int)CanR);
            }
            if (!CanR) return false;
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
    unsigned VIdx = VirtReg.reg().virtRegIndex();

    // Mali RAGreedy::selectOrSplitImpl (0x2804e90..0x2804e98):
    // Skip tryEvict when Stage == RS_Split (2), jumping directly to 0x280501c.
    if (Stage_[VIdx] != RS_Split) {
      if (MCRegister PhysReg = tryFindEvictionCandidate(VirtReg, Order1)) {
        evictInterference(VirtReg, PhysReg, NewVRegs);
        // Mali 0x2804f38..0x2804fc8: record &VirtReg in SetOfBrokenHints_ if
        // SimpleHint is valid and != PhysReg.
        Register Hint = MRI_->getSimpleHint(VirtReg.reg());
        if (Hint.isValid() && Hint != PhysReg) {
          SetOfBrokenHints_.insert(VirtReg.reg());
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
    if (VirtReg.isSpillable() && tryRematCopyCst64(VirtReg, NewVRegs)) {
      return MCRegister();
    }

    // Spill / rematerialize via upstream LLVM 15 InlineSpiller (0x280d020).
    if (VirtReg.isSpillable() && Spiller_) {
      // Mirror Mali InlineSpiller::spillAroundUses (libGLES_mali.so @ 0x280eca0..0x280ecc8):
      // stock LLVM 15 computes HasLiveDef |= !MO.isDead() without ignoring
      // internal subreg defs (isInternalRead() && getSubReg() != 0), causing
      // phantom spill stores after dead bundled SplitKit subreg copies.
      // InlineSpiller calls Edit->createFrom(Original) -> MRI_NoteNewVirtualRegister
      // right after reMaterializeAll() marks bundle-header defs dead and right
      // before spillAroundUses() scans Ops for HasLiveDef. Temporarily marking
      // those internal subreg defs dead makes stock LLVM 15 skip
      // storeRegToStackSlot and HoistSpillHelper registration identically to Mali.
      struct DeadBundleSpillDelegate final
          : public MachineRegisterInfo::Delegate {
        MachineRegisterInfo &MRI;
        MachineRegisterInfo::Delegate &Inner;
        Register SpillingReg;
        SmallVector<MachineOperand *, 8> TempDeadOps;
        DeadBundleSpillDelegate(MachineRegisterInfo &M,
                                MachineRegisterInfo::Delegate &I, Register R)
            : MRI(M), Inner(I), SpillingReg(R) {}
        void MRI_NoteNewVirtualRegister(Register NewReg) override {
          Inner.MRI_NoteNewVirtualRegister(NewReg);
          if (!SpillingReg.isVirtual())
            return;
          for (MachineInstr &DefMI : MRI.def_instructions(SpillingReg)) {
            if (!DefMI.isBundledWithSucc())
              continue;
            bool SawDeadDef = false;
            bool SawLiveNonInternalDef = false;
            SmallVector<MachineOperand *, 4> InternalSubDefs;
            MachineBasicBlock *MBB = DefMI.getParent();
            for (auto BI = DefMI.getIterator(), BE = MBB->instr_end();
                 BI != BE; ++BI) {
              for (MachineOperand &MO : BI->operands()) {
                if (MO.isReg() && MO.getReg() == SpillingReg && MO.isDef()) {
                  if (MO.isDead()) {
                    SawDeadDef = true;
                  } else if (MO.isInternalRead() && MO.getSubReg() != 0) {
                    InternalSubDefs.push_back(&MO);
                  } else {
                    SawLiveNonInternalDef = true;
                  }
                }
              }
              if (!BI->isBundledWithSucc())
                break;
            }
            if (SawDeadDef && !SawLiveNonInternalDef) {
              for (MachineOperand *MO : InternalSubDefs) {
                MO->setIsDead(true);
                TempDeadOps.push_back(MO);
              }
            }
          }
        }
      };

      LiveRangeEdit LRE(&VirtReg, NewVRegs, *MF_, *LIS_, VRM_, this, &DeadRemats_);
      auto *LREDel = (MachineRegisterInfo::Delegate *)&LRE;
      DeadBundleSpillDelegate SpillDel(*MRI_, *LREDel, VirtReg.reg());
      MRI_->resetDelegate(LREDel);
      MRI_->setDelegate(&SpillDel);
      Spiller_->spill(LRE);
      MRI_->resetDelegate(&SpillDel);
      MRI_->setDelegate(LREDel);
      for (MachineOperand *MO : SpillDel.TempDeadOps)
        MO->setIsDead(false);
      if (TraceSplit_) {
        auto ParentHint = MRI_->getRegAllocationHint(VirtReg.reg());
        std::fprintf(stderr, "[ValhallSpill] %%%u hint=(%u,%u) -> %zu children\n",
                     VirtReg.reg().virtRegIndex(),
                     ParentHint.first.id(), ParentHint.second.id(), NewVRegs.size());
        for (Register SR : NewVRegs) {
          auto SH = MRI_->getRegAllocationHint(SR);
          unsigned ssz = LIS_->hasInterval(SR) ? LIS_->getInterval(SR).getSize() : 0;
          float sw = LIS_->hasInterval(SR) ? LIS_->getInterval(SR).weight() : 0.0f;
          std::fprintf(stderr, "  spill_child %%%u size=%u w=%g hasPref=%d hint=(%u,%u)",
                       SR.virtRegIndex(), ssz, sw, (int)VRM_->hasKnownPreference(SR),
                       SH.first.id(), SH.second.id());
          if (LIS_->hasInterval(SR)) {
            const auto &SLI = LIS_->getInterval(SR);
            std::fprintf(stderr, " segs(%zu)=[", SLI.size());
            for (size_t si = 0; si < SLI.segments.size(); ++si) {
              if (si) std::fprintf(stderr, ",");
              std::fprintf(stderr, "%ld..%ld",
                           (long)Indexes_->getZeroIndex().distance(SLI.segments[si].start),
                           (long)Indexes_->getZeroIndex().distance(SLI.segments[si].end));
            }
            std::fprintf(stderr, "] ops=[");
            bool first_op = true;
            for (const MachineInstr &MI : MRI_->reg_instructions(SR)) {
              if (!first_op) std::fprintf(stderr, ",");
              first_op = false;
              std::fprintf(stderr, "%s", static_cast<const ValhallInstrInfo *>(TII_)->getOpcodeName(MI.getOpcode()));
            }
            std::fprintf(stderr, "]");
          }
          std::fprintf(stderr, "\n");
        }
      }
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
    // libGLES_mali.so @ 0x2802d74: skip compact region when ThroughBlocks is empty.
    if (StockSA_->getThroughBlocks().none())
      return false;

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
    SpillPlacer_->finish();
    return CompactBundles.any();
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
        if (TraceSplit_ && DidSplit) {
          ArrayRef<SlotIndex> LS = SA_->getLocalUseSlots();
          std::fprintf(stderr, "[ValhallSplit] %%%u local phys=%s before=%u after=%u nslots=%zu markSplit2=%d -> %u children\n",
                       VirtReg.reg().virtRegIndex(), VTRI_->getName(Plan.PhysReg),
                       Plan.BestBefore, Plan.BestAfter, LS.size(),
                       (int)Plan.MarkInnerSplit2, LRE.size());
          for (size_t si = 0; si < LS.size(); ++si) {
            std::fprintf(stderr, "  slot[%zu]=%ld", si,
                         (long)Indexes_->getZeroIndex().distance(LS[si]));
          }
          std::fprintf(stderr, "\n");
        }
      }
    } else {
      // Faithful LLVM 15 RAGreedy::tryRegionSplit using libLLVM-15 EdgeBundles
      // + SpillPlacement Hopfield network + stock LLVM 15 SplitEditor
      // (mirrors libGLES_mali.so 0x2800cc0 + 0x2804558).
      const bool EnableRegionSplit =
          !(std::getenv("PYLLVM_REGION_SPLIT") != nullptr &&
            std::getenv("PYLLVM_REGION_SPLIT")[0] == '0');
      if (EnableRegionSplit && Bundles_ && SpillPlacer_) {
        // libGLES_mali.so @ 0x2802c24: skip tryRegionSplit when CurStage > RS_Split
        // (RS_Split2 goes straight to tryBlockSplit / tryInstructionSplit).
        if (CurStage <= RS_Split && UseStockSplitKit) {
          SpillPlacer_->setThreshold(BlockFrequency(MBFI_->getEntryFreq()));
          BitVector CompactBundles;
          SmallVector<unsigned, 16> CompactActiveBlocks;
          bool HasCompact = (CurStage == RS_Split) &&
                            calcCompactRegion(CompactBundles, CompactActiveBlocks);

          MCRegister BestPhys;
          BitVector BestBundles;
          SmallVector<unsigned, 16> BestActiveBlocks;
          bool HasBest = findBestRegionSplitStock(
              CandOrder, HasCompact, BestPhys, BestBundles, BestActiveBlocks);

          if (TraceSplit_ && !HasBest && !HasCompact) {
            std::fprintf(stderr, "[ValhallSplit] %%%u NO region split: useBlks=%zu throughBlks=%u spillCost=%llu origLiveBlks=%u\n",
                         VirtReg.reg().virtRegIndex(),
                         StockSA_->getUseBlocks().size(),
                         StockSA_->getThroughBlocks().count(),
                         (unsigned long long)calcSpillCost().getFrequency(),
                         OrigLiveBlocks);
          }
          if (HasBest || HasCompact) {
            // libGLES_mali.so _GLOBAL__sub_I_RegAllocGreedy.cpp @ 0x280b860
            // initializes SplitSpillMode (*0x3175a60) to SM_Speed (2), which
            // doRegionSplit (@ 0x2801d14) passes directly to SplitEditor::reset.
            const char *sm_env = std::getenv("PYLLVM_SPLIT_SPILL_MODE");
            auto RegionSM = llvm::SplitEditor::SM_Speed;
            if (sm_env) {
              if (sm_env[0] == 'p') RegionSM = llvm::SplitEditor::SM_Partition;
              else if (sm_env[0] == 'z') RegionSM = llvm::SplitEditor::SM_Size;
            }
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
                std::fprintf(stderr, "  child %%%u lrMap=%u size=%u liveBlks=%u",
                             CR.virtRegIndex(), clrm, csz, clb);
                if (LIS_->hasInterval(CR)) {
                  const auto &CLI = LIS_->getInterval(CR);
                  std::fprintf(stderr, " segs(%zu)=[", CLI.size());
                  for (size_t si = 0; si < CLI.segments.size(); ++si) {
                    if (si) std::fprintf(stderr, ",");
                    std::fprintf(stderr, "%ld..%ld", (long)Indexes_->getZeroIndex().distance(CLI.segments[si].start), (long)Indexes_->getZeroIndex().distance(CLI.segments[si].end));
                  }
                  std::fprintf(stderr, "]");
                }
                std::fprintf(stderr, "\n");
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
          // Mirror Mali r54p3 RAGreedy::tryBlockSplit (@ 0x2804700, passes
          // SplitSpillMode *0x3175a60 == SM_Speed = 2), then fall back to
          // tryInstructionSplit (@ 0x28040b8, always passes SM_Size = 1).
          const char *sm_env = std::getenv("PYLLVM_SPLIT_SPILL_MODE");
          auto BlockSM = llvm::SplitEditor::SM_Speed;
          if (sm_env) {
            if (sm_env[0] == 'p') BlockSM = llvm::SplitEditor::SM_Partition;
            else if (sm_env[0] == 'z') BlockSM = llvm::SplitEditor::SM_Size;
          }
          // libGLES_mali.so @ 0x28045d8..0x2804758: SingleInstrs is
          // RCI_.isProperSubClass(RC) (never an unconditional true fallback).
          const bool SingleInstrs =
              RCI_.isProperSubClass(MRI_->getRegClass(VirtReg.reg()));
          bool AnyBlockSplit = false;
          for (const auto &BI : StockSA_->getUseBlocks()) {
            if (StockSA_->shouldSplitSingleBlock(BI, SingleInstrs)) {
              AnyBlockSplit = true;
              break;
            }
          }
          if (AnyBlockSplit) {
            StockSE_->reset(LRE, BlockSM);
            for (const auto &BI : StockSA_->getUseBlocks()) {
              if (StockSA_->shouldSplitSingleBlock(BI, SingleInstrs))
                StockSE_->splitSingleBlock(BI);
            }
            SmallVector<unsigned, 8> LRMap;
            StockSE_->finish(&LRMap);
            DidSplit = !LRE.empty();
            for (unsigned i = 0; i < LRE.size() && i < LRMap.size(); ++i) {
              if (LRMap[i] == 0) BlockCompRegs.insert(LRE.get(i));
            }
            IsBlockLLVM15Split = DidSplit;
            if (TraceSplit_) {
              std::fprintf(stderr, "[ValhallSplit] %%%u block singleInstrs=%d origSize=%u origLiveBlks=%u -> %u children\n",
                           VirtReg.reg().virtRegIndex(), (int)SingleInstrs, OrigSize, OrigLiveBlocks, LRE.size());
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

    // Phase B2: Mirror Mali SplitEditor::defFromParent -> LiveRangeEdit::LDPKAInfo
    // (0x2847830 / 0x275f640): fold split-enter full COPYs from non-trivial LD_PKA_*
    // siblings directly into rematerialized LD_PKA_* when address operands are live.
    if (UseStockSplitKit && !IsLocalLLVM15Split) {
      tryFoldSplitLDPKACopies(LRE, VirtReg.reg());
    }

    for (unsigned i = 0; i < LRE.size(); ++i) {
      Register NewReg = LRE.get(i);
      ensureVRegCapacity(NewReg);
      const bool NoShrink =
          LIS_->hasInterval(NewReg) &&
          LIS_->getInterval(NewReg).getSize() >= OrigSize;
      if (IsLocalLLVM15Split) {
        // Mirror Mali r54p3 RAGreedy::tryLocalSplit (@ 0x2803c40..0x2803cac):
        // split children start at RS_New (-> RS_Assign on enqueue); only the
        // inner interval advances to RS_Split2 when (BestAfter - BestBefore) +
        // BeforeCopy + AfterCopy >= NumGaps. Outer interval is never promoted
        // to RS_Split2 even if its size equals OrigSize.
        Stage_[NewReg.virtRegIndex()] =
            (MarkInnerSplit2 && NewReg == LocalInnerReg)
                ? static_cast<uint8_t>(RS_Split2)
                : static_cast<uint8_t>(RS_New);
      } else if (IsBlockLLVM15Split) {
        // Mirror Mali r54p3 tryBlockSplit (@ 0x2804a50..0x2804b04): per-block
        // local intervals start at RS_New (-> RS_Assign), while complement
        // intervals (LRMap[i] == 0) unconditionally advance to RS_Spill (4).
        Stage_[NewReg.virtRegIndex()] =
            BlockCompRegs.count(NewReg)
                ? static_cast<uint8_t>(RS_Spill)
                : static_cast<uint8_t>(RS_New);
      } else if (IsRegionBundlesSplit) {
        // Mirror Mali r54p3 RAGreedy::doRegionSplit (@ 0x2801b90): complement
        // intervals (LRMap[i] == 0) advance to RS_Spill (4).
        const uint8_t CompStage = static_cast<uint8_t>(RS_Spill);
        const bool RegionNoShrink =
            UseStockSplitKit
                ? (LIS_->hasInterval(NewReg) &&
                   StockSA_->countLiveBlocks(&LIS_->getInterval(NewReg)) >=
                       OrigLiveBlocks)
                : NoShrink;
        Stage_[NewReg.virtRegIndex()] =
            RegionCompRegs.count(NewReg)
                ? CompStage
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
      if (TraceRA_ >= 2) {
        const char *kind = IsLocalLLVM15Split ? "local"
                         : IsRegionBundlesSplit ? "region"
                         : IsBlockLLVM15Split ? "block"
                         : IsRematSplit ? "remat"
                         : "other";
        std::fprintf(stderr, "    [split-kind] %%%u kind=%s stg=%u -> %u children\n",
                     VirtReg.reg().virtRegIndex(), kind, (unsigned)CurStage, LRE.size());
      }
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

    // Remove the dead original VirtReg def (direct LD_PKA_* or sibling COPY),
    // and shrink any source vreg whose use was removed (mirroring LLVM
    // LiveRangeEdit::eliminateDeadDefs -> RAGreedy::LRE_WillShrinkVirtReg).
    if (MRI_->use_nodbg_empty(Reg)) {
      SmallVector<MachineInstr *, 4> DeadDefs;
      SmallSetVector<Register, 4> ShrinkRegs;
      for (MachineInstr &DMI : MRI_->def_instructions(Reg)) {
        DeadDefs.push_back(&DMI);
        for (const MachineOperand &MO : DMI.operands()) {
          if (MO.isReg() && MO.readsReg() && !MO.isUndef() &&
              MO.getReg().isVirtual() && MO.getReg() != Reg) {
            ShrinkRegs.insert(MO.getReg());
          }
        }
      }
      for (MachineInstr *DMI : DeadDefs) {
        LIS_->RemoveMachineInstrFromMaps(*DMI);
        DMI->eraseFromParent();
      }
      LIS_->removeInterval(Reg);
      (void)DirectDef;
      for (Register UR : ShrinkRegs) {
        if (!LIS_->hasInterval(UR)) continue;
        LiveInterval &ULI = LIS_->getInterval(UR);
        bool WasAssigned = VRM_ && VRM_->hasPhys(UR);
        if (WasAssigned) {
          Matrix_->unassign(ULI);
        }
        LIS_->shrinkToUses(&ULI);
        if (WasAssigned && !ULI.empty()) {
          NewVRegs.push_back(UR);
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

  /// Mali ValhallInstrInfo::isMovImm32 (libGLES_mali.so @ 0x01eff010).
  bool isMovImm32(const MachineInstr &MI) const {
    const auto *VTII = static_cast<const ValhallInstrInfo *>(TII_);
    const char *Name = VTII ? VTII->getOpcodeName(MI.getOpcode()) : nullptr;
    return Name != nullptr && StringRef(Name) == "MOV_IMM_i32";
  }

  /// Mali ValhallInstrInfo::isMovFau32 (libGLES_mali.so @ 0x01eff040).
  bool isMovFau32(const MachineInstr &MI) const {
    const auto *VTII = static_cast<const ValhallInstrInfo *>(TII_);
    const char *Name = VTII ? VTII->getOpcodeName(MI.getOpcode()) : nullptr;
    if (!Name || StringRef(Name) != "MOV_i32") return false;
    if (MI.getNumOperands() < 2 || !MI.getOperand(1).isReg()) return false;
    Register Src = MI.getOperand(1).getReg();
    return Src.isPhysical() && VTRI_->isConstantPhysReg(Src.asMCReg());
  }

  bool isMovImmOrFau32(const MachineInstr &MI) const {
    return isMovImm32(MI) || isMovFau32(MI);
  }

  struct CopyCst64Info {
    MachineInstr *OtherDefMI = nullptr;
    MachineInstr *MainDefMI = nullptr;
    unsigned OtherSubIdx = 0;
    unsigned MainSubIdx = 0;
  };

  /// Mali LiveRangeEdit::tryGetOther32MovCstFauUndefDef (libGLES_mali.so @ 0x0275f250).
  MachineInstr *tryGetOther32MovCstFauUndefDef(const LiveInterval &OrigLI,
                                               Register Reg,
                                               unsigned SubIdx,
                                               SlotIndex DefIdx) const {
    if (!OrigLI.hasSubRanges() || SubIdx == 0) return nullptr;
    LaneBitmask SubMask = VTRI_->getSubRegIndexLaneMask(SubIdx);
    MachineInstr *OtherMI = nullptr;
    for (const LiveInterval::SubRange &SR : OrigLI.subranges()) {
      if ((SR.LaneMask & ~SubMask).none()) continue;
      const LiveRange::Segment *Seg = SR.find(DefIdx);
      if (!Seg || !Seg->contains(DefIdx) || !Seg->valno ||
          Seg->valno->isPHIDef() || Seg->valno->isUnused()) {
        return nullptr;
      }
      MachineInstr *MI = LIS_->getInstructionFromIndex(Seg->valno->def);
      if (!MI) return nullptr;
      if (!OtherMI) {
        OtherMI = MI;
      } else if (OtherMI != MI) {
        return nullptr;
      }
    }
    if (!OtherMI || OtherMI->getNumOperands() < 1 || !OtherMI->getOperand(0).isReg())
      return nullptr;
    if (OtherMI->getOperand(0).getReg() != Reg) return nullptr;
    if (!OtherMI->getOperand(0).isUndef()) return nullptr;
    if (!isMovImmOrFau32(*OtherMI)) return nullptr;
    return OtherMI;
  }

  /// Mali LiveRangeEdit::tryInitCstCopyInfo + anyRematerializable CopyCst64Info
  /// (libGLES_mali.so @ 0x0275f3e0 / 0x0275f640).
  bool findCopyCst64Info(const LiveInterval &VirtReg,
                         CopyCst64Info &Out) const {
    if (VirtReg.getNumValNums() != 1) return false;
    const TargetRegisterClass *RC = MRI_->getRegClass(VirtReg.reg());
    if (!RC || RC->getID() != RC_gp64regs) return false;
    const VNInfo *CurVNI = VirtReg.getValNumInfo(0);
    if (!CurVNI || CurVNI->isPHIDef() || CurVNI->isUnused()) return false;

    Register OrigReg = VRM_ ? VRM_->getOriginal(VirtReg.reg()) : VirtReg.reg();
    if (!OrigReg.isVirtual() || !LIS_->hasInterval(OrigReg)) return false;
    const LiveInterval &OrigLI = LIS_->getInterval(OrigReg);

    // Trace full COPY chains within the same RootOrig.
    unsigned Hop = 0;
    MachineInstr *DefMI = nullptr;
    SlotIndex DefIdx;
    while (Hop++ < 64) {
      DefIdx = CurVNI->def;
      DefMI = LIS_->getInstructionFromIndex(DefIdx);
      if (!DefMI) return false;
      if (DefMI->isFullCopy()) {
        Register Src = DefMI->getOperand(1).getReg();
        if (!Src.isVirtual() || !LIS_->hasInterval(Src)) return false;
        if (VRM_ && VRM_->getOriginal(Src) != OrigReg) return false;
        CurVNI = LIS_->getInterval(Src).getVNInfoBefore(DefIdx);
        if (!CurVNI || CurVNI->isPHIDef() || CurVNI->isUnused()) return false;
        continue;
      }
      break;
    }
    if (!DefMI || DefMI->getNumOperands() < 1 || !DefMI->getOperand(0).isReg())
      return false;

    const MachineOperand &DstMO = DefMI->getOperand(0);
    const unsigned DstSub = DstMO.getSubReg();
    if (DstSub == 0 || DstMO.isUndef()) return false;
    Register DefReg = DstMO.getReg();
    if (!DefReg.isVirtual()) return false;
    const TargetRegisterClass *DefRC = MRI_->getRegClass(DefReg);
    if (!DefRC || DefRC->getID() != RC_gp64regs) return false;
    const LiveInterval &DefLI = LIS_->hasInterval(DefReg)
                                    ? LIS_->getInterval(DefReg)
                                    : OrigLI;

    // Pattern 2: Direct 32-bit MOV_IMM_i32 / MOV_i32(FAU) defining one half.
    if (isMovImmOrFau32(*DefMI)) {
      MachineInstr *OtherMI = tryGetOther32MovCstFauUndefDef(
          DefLI, DefReg, DstSub, DefIdx.getRegSlot());
      if (!OtherMI) return false;
      Out.OtherDefMI = OtherMI;
      Out.MainDefMI = DefMI;
      Out.OtherSubIdx = OtherMI->getOperand(0).getSubReg();
      Out.MainSubIdx = DstSub;
      return Out.OtherSubIdx != 0;
    }

    // Pattern 1: Subreg COPY from another gp64regs whose source subrange is MOV_IMM_i32 / MOV_i32(FAU).
    if (DefMI->isCopy() && DefMI->getNumOperands() >= 2 && DefMI->getOperand(1).isReg()) {
      const MachineOperand &SrcMO = DefMI->getOperand(1);
      Register SrcReg = SrcMO.getReg();
      unsigned SrcSub = SrcMO.getSubReg();
      if (!SrcReg.isVirtual() || SrcSub == 0 || !LIS_->hasInterval(SrcReg))
        return false;
      const TargetRegisterClass *SrcRC = MRI_->getRegClass(SrcReg);
      if (!SrcRC || SrcRC->getID() != RC_gp64regs) return false;
      const LiveInterval &SrcLI = LIS_->getInterval(SrcReg);
      if (!SrcLI.hasSubRanges()) return false;
      LaneBitmask SrcMask = VTRI_->getSubRegIndexLaneMask(SrcSub);
      MachineInstr *SrcMI = nullptr;
      for (const LiveInterval::SubRange &SR : SrcLI.subranges()) {
        if ((SR.LaneMask & SrcMask).none()) continue;
        const LiveRange::Segment *Seg = SR.find(DefIdx.getRegSlot());
        if (!Seg || !Seg->contains(DefIdx.getRegSlot()) || !Seg->valno ||
            Seg->valno->isPHIDef() || Seg->valno->isUnused()) {
          return false;
        }
        MachineInstr *Cand = LIS_->getInstructionFromIndex(Seg->valno->def);
        if (!Cand) return false;
        if (!SrcMI) SrcMI = Cand;
        else if (SrcMI != Cand) return false;
      }
      if (!SrcMI || !isMovImmOrFau32(*SrcMI)) return false;
      MachineInstr *OtherMI = tryGetOther32MovCstFauUndefDef(
          DefLI, DefReg, DstSub, DefIdx.getRegSlot());
      if (!OtherMI) return false;
      Out.OtherDefMI = OtherMI;
      Out.MainDefMI = SrcMI;
      Out.OtherSubIdx = OtherMI->getOperand(0).getSubReg();
      Out.MainSubIdx = DstSub;
      return Out.OtherSubIdx != 0;
    }
    return false;
  }

  /// Mali LiveRangeEdit::rematerializeAt CopyCst64Info path (0x02760ce0):
  /// Rematerialize only the needed 32-bit half(s) of a gp64regs constant/FAU
  /// pair at each use of VirtReg instead of spilling to a stack slot.
  bool tryRematCopyCst64(LiveInterval &VirtReg,
                         SmallVectorImpl<Register> &NewVRegs) {
    CopyCst64Info Info;
    if (!findCopyCst64Info(VirtReg, Info)) return false;

    const Register Reg = VirtReg.reg();
    const TargetRegisterClass *RC = MRI_->getRegClass(Reg);
    SmallVector<MachineInstr *, 8> UseMIs;
    SmallPtrSet<MachineInstr *, 8> SeenUse;
    for (MachineOperand &MO : MRI_->use_nodbg_operands(Reg)) {
      MachineInstr *UseMI = MO.getParent();
      if (!UseMI || UseMI->isPHI()) return false;
      if (SeenUse.insert(UseMI).second) {
        UseMIs.push_back(UseMI);
      }
    }
    if (UseMIs.empty()) return false;

    const Register RootOrig = VRM_ ? VRM_->getOriginal(Reg) : Reg;
    for (MachineInstr *UseMI : UseMIs) {
      bool NeedOther = false;
      bool NeedMain = false;
      for (const MachineOperand &UMO : UseMI->operands()) {
        if (!UMO.isReg() || !UMO.readsReg() || UMO.getReg() != Reg) continue;
        unsigned Sub = UMO.getSubReg();
        if (Sub == 0) {
          NeedOther = true;
          NeedMain = true;
        } else if (Sub == Info.OtherSubIdx) {
          NeedOther = true;
        } else if (Sub == Info.MainSubIdx) {
          NeedMain = true;
        } else {
          NeedOther = true;
          NeedMain = true;
        }
      }
      if (!NeedOther && !NeedMain) continue;

      Register NewReg = MRI_->createVirtualRegister(RC);
      if (VRM_) {
        VRM_->grow();
        VRM_->setIsSplitFromReg(NewReg, RootOrig);
      }
      ensureVRegCapacity(NewReg);
      Stage_[NewReg.virtRegIndex()] = RS_Spill;

      bool EmittedFirst = false;
      auto emitHalf = [&](MachineInstr *SrcMI, unsigned SubIdx) {
        MachineInstr *CloneMI = MF_->CloneMachineInstr(SrcMI);
        MachineOperand &DefMO = CloneMI->getOperand(0);
        DefMO.setReg(NewReg);
        DefMO.setSubReg(SubIdx);
        DefMO.setIsDead(false);
        DefMO.setIsUndef(!EmittedFirst);
        EmittedFirst = true;
        UseMI->getParent()->insert(UseMI->getIterator(), CloneMI);
        LIS_->InsertMachineInstrInMaps(*CloneMI);
      };
      if (NeedOther) emitHalf(Info.OtherDefMI, Info.OtherSubIdx);
      if (NeedMain) emitHalf(Info.MainDefMI, Info.MainSubIdx);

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
    }

    if (TraceRA_) {
      std::fprintf(stderr, "[ValhallRA] remat-cst64 %%%u (%s) -> %zu new vregs (mode32=%d)\n",
                   Reg.virtRegIndex(), VTRI_->getRegClassName(RC),
                   UseMIs.size(), (int)In32RegMode_);
    }
    return true;
  }

  /// Phase B2: Mirror Mali SplitEditor::defFromParent -> LiveRangeEdit::LDPKAInfo
  /// (0x2847830 / 0x275f640 / 0x2760ce0). After StockSE_->finish(), fold any
  /// split-enter full COPY defining a split child of a non-trivial LD_PKA_*
  /// original into a rematerialized LD_PKA_* when all address vreg operands
  /// carry the exact same VNI at the COPY slot.
  void tryFoldSplitLDPKACopies(LiveRangeEdit &LRE, Register OrigReg) {
    Register RootOrig = VRM_ ? VRM_->getOriginal(OrigReg) : OrigReg;
    if (!RootOrig.isVirtual() || !LIS_->hasInterval(RootOrig)) return;
    SlotIndex DefIdx;
    MachineInstr *DefMI = findNonTrivialLDPKADef(LIS_->getInterval(RootOrig), DefIdx);
    if (!DefMI) return;

    const TargetRegisterClass *DefRC =
        DefMI->getOperand(0).getReg().isVirtual()
            ? MRI_->getRegClass(DefMI->getOperand(0).getReg())
            : nullptr;
    if (!DefRC) return;

    SmallVector<std::pair<Register, const VNInfo *>, 4> OpdVNIs;
    for (const MachineOperand &MO : DefMI->operands()) {
      if (!MO.isReg() || !MO.readsReg() || MO.isUndef()) continue;
      Register OpReg = MO.getReg();
      if (!OpReg.isVirtual()) continue;
      if (!LIS_->hasInterval(OpReg)) return;
      const VNInfo *OpVNI = LIS_->getInterval(OpReg).getVNInfoBefore(DefIdx);
      if (!OpVNI || OpVNI->isUnused()) return;
      OpdVNIs.push_back({OpReg, OpVNI});
    }
    if (OpdVNIs.empty()) return;

    SmallSet<Register, 4> ModifiedSrcs;
    for (Register NewReg : LRE.regs()) {
      if (!NewReg.isVirtual() || !LIS_->hasInterval(NewReg)) continue;
      if (MRI_->getRegClass(NewReg) != DefRC) continue;
      MachineInstr *CopyMI = nullptr;
      unsigned DefCount = 0;
      for (MachineInstr &DMI : MRI_->def_instructions(NewReg)) {
        CopyMI = &DMI;
        ++DefCount;
      }
      if (DefCount != 1 || !CopyMI || !CopyMI->isFullCopy()) continue;
      Register SrcReg = CopyMI->getOperand(1).getReg();
      if (!SrcReg.isVirtual()) continue;
      if (VRM_ && VRM_->getOriginal(SrcReg) != RootOrig) continue;

      SlotIndex CopyIdx = LIS_->getInstructionIndex(*CopyMI).getBaseIndex();
      bool AllLive = true;
      for (const auto &KV : OpdVNIs) {
        if (LIS_->getInterval(KV.first).getVNInfoBefore(CopyIdx) != KV.second) {
          AllLive = false;
          break;
        }
      }
      if (!AllLive) continue;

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
      CopyMI->getParent()->insert(CopyMI->getIterator(), CloneMI);
      LIS_->ReplaceMachineInstrInMaps(*CopyMI, *CloneMI);
      CopyMI->eraseFromParent();
      ModifiedSrcs.insert(SrcReg);

      if (TraceSplit_) {
        std::fprintf(stderr, "  [ValhallSplit] folded LD_PKA split-copy for %%%u (orig %%%u)\n",
                     NewReg.virtRegIndex(), RootOrig.virtRegIndex());
      }
    }

    for (Register S : ModifiedSrcs) {
      if (LIS_->hasInterval(S)) {
        LIS_->shrinkToUses(&LIS_->getInterval(S));
      }
    }
  }

  bool canRemat(const LiveInterval &VirtReg) const {
    if (VirtReg.getNumValNums() != 1) return false;
    const VNInfo *VNI = VirtReg.getValNumInfo(0);
    if (!VNI || VNI->isPHIDef() || VNI->isUnused()) return false;
    MachineInstr *DefMI = LIS_->getInstructionFromIndex(VNI->def);
    if (!DefMI) return false;
    // Mali LiveRangeEdit::anyRematerializable (0x275f640) + allowNonTrivialRemat
    // (0x1efdfe0: getBaseOpcode == 0x7c = LD_PKA_* ONLY).
    CopyCst64Info Cst64;
    if (findCopyCst64Info(VirtReg, Cst64)) {
      for (const MachineInstr &UseMI : MRI_->use_nodbg_instructions(VirtReg.reg())) {
        if (UseMI.isPHI()) return false;
      }
      return true;
    }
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

    for (const MachineInstr &UseMI : MRI_->use_nodbg_instructions(VirtReg.reg())) {
      if (UseMI.isPHI()) return false;
      if (!DefUses.empty()) {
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
    RS_Memory = 5,
  };

  bool StartIn32RegMode_ = true;
  bool AllowModeEscalation_ = true;
  bool *OutNeedsSplitFallback_ = nullptr;
  bool In32RegMode_ = true;
  int TraceRA_ = 0;
  bool TraceSplit_ = false;
  uint32_t MemoryPrioCounter_ = 0;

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
  SmallSetVector<Register, 8> SetOfBrokenHints_;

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
