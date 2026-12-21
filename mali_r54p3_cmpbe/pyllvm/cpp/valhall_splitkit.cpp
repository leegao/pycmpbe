#include "valhall_splitkit.h"

#include "llvm/CodeGen/CalcSpillWeights.h"
#include "llvm/CodeGen/LiveIntervalUnion.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetOpcodes.h"

#include <algorithm>
#include <cstdint>

using namespace llvm;

namespace pyllvm {

namespace {

/// Rewrite all operands matching OldReg on MI to NewReg, clearing kill flags
/// so LiveIntervals::computeVirtRegInterval recomputes exact liveness.
void rewriteOperandsOnInstr(MachineInstr &MI, Register OldReg, Register NewReg) {
  for (MachineOperand &MO : MI.operands()) {
    if (MO.isReg() && MO.getReg() == OldReg) {
      MO.setReg(NewReg);
      if (MO.isUse()) {
        MO.setIsKill(false);
      }
    }
  }
}

/// Return true if MI is a non-debug instruction that reads Reg.
bool instrReadsReg(const MachineInstr &MI, Register Reg) {
  if (MI.isDebugInstr()) return false;
  for (const MachineOperand &MO : MI.operands()) {
    if (MO.isReg() && MO.readsReg() && !MO.isUndef() && MO.getReg() == Reg) {
      return true;
    }
  }
  return false;
}

/// Create or recompute the exact LiveInterval for Reg from its defs/uses.
void recomputeInterval(LiveIntervals &LIS, Register Reg) {
  if (LIS.hasInterval(Reg)) {
    LIS.removeInterval(Reg);
  }
  LIS.createAndComputeVirtRegInterval(Reg);
}

}  // namespace

ValhallSplitAnalysis::ValhallSplitAnalysis(
    MachineFunction &MF,
    LiveIntervals &LIS,
    LiveRegMatrix &Matrix,
    const MachineBlockFrequencyInfo &MBFI,
    const TargetRegisterInfo &TRI,
    const TargetInstrInfo &TII)
    : MF_(MF),
      MRI_(MF.getRegInfo()),
      LIS_(LIS),
      Matrix_(Matrix),
      MBFI_(MBFI),
      TRI_(TRI),
      TII_(TII) {}

void ValhallSplitAnalysis::analyze(const LiveInterval &LI) {
  CurLI_ = &LI;
  SingleVNI_ = false;
  InOneMBB_ = false;
  DefMBB_ = nullptr;
  DefSlot_ = SlotIndex();
  LiveMBBs_.clear();
  UseMBBs_.clear();
  LocalUseInstrs_.clear();

  if (LI.empty()) return;
  InOneMBB_ = (LIS_.intervalIsInOneMBB(LI) != nullptr);

  if (LI.getNumValNums() == 1) {
    const VNInfo *VNI = LI.getValNumInfo(0);
    if (VNI && !VNI->isPHIDef() && !VNI->isUnused()) {
      MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
      if (DefMI && DefMI->getParent()) {
        SingleVNI_ = true;
        DefMBB_ = DefMI->getParent();
        DefSlot_ = VNI->def;
      }
    }
  }

  for (const MachineBasicBlock &MBB : MF_) {
    SlotIndex Start = LIS_.getMBBStartIdx(&MBB);
    SlotIndex End = LIS_.getMBBEndIdx(&MBB);
    if (LI.overlaps(Start, End)) {
      LiveMBBs_.insert(&MBB);
    }
  }

  Register Reg = LI.reg();
  for (MachineInstr &UseMI : MRI_.use_nodbg_instructions(Reg)) {
    if (UseMI.getParent()) {
      UseMBBs_.insert(UseMI.getParent());
    }
  }

  if (InOneMBB_ && SingleVNI_ && DefMBB_) {
    for (MachineInstr &MI : *DefMBB_) {
      if (instrReadsReg(MI, Reg)) {
        LocalUseInstrs_.push_back(&MI);
      }
    }
  }
}

bool ValhallSplitAnalysis::isPhysRegFreeInRange(MCRegister PhysReg,
                                                SlotIndex Start,
                                                SlotIndex End) const {
  if (!CurLI_ || !Start.isValid() || !End.isValid() || !(Start < End)) {
    return true;
  }

  // Check regmask interference on the whole interval conservatively if any
  // call clobbers PhysReg inside [Start, End).
  if (Matrix_.checkRegMaskInterference(*CurLI_, PhysReg)) {
    return false;
  }

  for (MCRegUnitIterator Units(PhysReg, &TRI_); Units.isValid(); ++Units) {
    // Fixed physical register interference (liveins, fixed defs).
    const LiveRange &UnitLR = LIS_.getRegUnit(*Units);
    if (UnitLR.overlaps(Start, End)) {
      return false;
    }
    // Virtual register interference via LiveRegMatrix.
    LiveIntervalUnion::Query &Q = Matrix_.query(*CurLI_, *Units);
    for (const LiveInterval *Intf : Q.interferingVRegs(~0u)) {
      if (Intf->overlaps(Start, End)) {
        return false;
      }
    }
  }
  return true;
}

bool ValhallSplitAnalysis::findBestRematRegion(
    ArrayRef<MCPhysReg> Order,
    MCRegister &BestPhys,
    SmallPtrSetImpl<const MachineBasicBlock *> &BestInRegion) const {
  BestPhys = MCRegister();
  BestInRegion.clear();

  if (!CurLI_ || !SingleVNI_ || InOneMBB_ || !DefMBB_) return false;
  if (UseMBBs_.size() < 2) return false;


  uint64_t BestScore = 0;

  for (MCPhysReg Cand : Order) {
    MCRegister PhysReg(Cand);
    // Check if DefMBB is free from DefSlot to end of DefMBB.
    SlotIndex DefEnd = LIS_.getMBBEndIdx(DefMBB_);
    if (!isPhysRegFreeInRange(PhysReg, DefSlot_, DefEnd)) continue;

    // Grow connected region from DefMBB along CFG successors inside LiveMBBs_.
    SmallPtrSet<const MachineBasicBlock *, 16> Region;
    SmallVector<const MachineBasicBlock *, 16> Worklist;
    Region.insert(DefMBB_);
    Worklist.push_back(DefMBB_);

    while (!Worklist.empty()) {
      const MachineBasicBlock *MBB = Worklist.pop_back_val();
      for (const MachineBasicBlock *Succ : MBB->successors()) {
        if (Region.count(Succ) || !LiveMBBs_.count(Succ)) continue;
        SlotIndex SStart = LIS_.getMBBStartIdx(Succ);
        SlotIndex SEnd = LIS_.getMBBEndIdx(Succ);
        // If Succ is live-out for CurLI_, require the whole block to be free;
        // otherwise require up to the last use in Succ to be free.
        SlotIndex CheckEnd = SEnd;
        if (!CurLI_->liveAt(SEnd.getPrevIndex())) {
          SlotIndex LastUse = SStart;
          for (const MachineInstr &MI : *Succ) {
            if (instrReadsReg(MI, CurLI_->reg())) {
              SlotIndex Idx = LIS_.getInstructionIndex(MI).getRegSlot();
              if (LastUse < Idx) LastUse = Idx;
            }
          }
          CheckEnd = LastUse;
        }
        if (isPhysRegFreeInRange(PhysReg, SStart, CheckEnd)) {
          Region.insert(Succ);
          Worklist.push_back(Succ);
        }
      }
    }

    // Must cover at least 1 use block and leave at least 1 use block outside.
    unsigned InUses = 0;
    unsigned OutUses = 0;
    uint64_t InFreq = 0;
    for (const MachineBasicBlock *UMBB : UseMBBs_) {
      if (Region.count(UMBB)) {
        ++InUses;
        InFreq += MBFI_.getBlockFreq(UMBB).getFrequency();
      } else {
        ++OutUses;
      }
    }
    if (InUses == 0 || OutUses == 0) continue;

    if (InFreq > BestScore) {
      BestScore = InFreq;
      BestPhys = PhysReg;
      BestInRegion.clear();
      BestInRegion.insert(Region.begin(), Region.end());
    }
  }

  return BestPhys.isValid();
}

bool ValhallSplitAnalysis::findBestLocalSplit(ArrayRef<MCPhysReg> Order,
                                              MCRegister &BestPhys,
                                              unsigned &SplitAfterUseIdx) const {
  BestPhys = MCRegister();
  SplitAfterUseIdx = 0;

  if (!CurLI_ || !SingleVNI_ || !InOneMBB_ || !DefMBB_) return false;
  if (LocalUseInstrs_.size() < 2) return false;

  const unsigned NumUses = LocalUseInstrs_.size();
  int BestIdx = -1;

  for (MCPhysReg Cand : Order) {
    MCRegister PhysReg(Cand);
    // Find the largest use index b in [0, NumUses - 2] such that PhysReg is
    // free over [DefSlot_, UseSlot(b).getRegSlot()].
    int MaxB = -1;
    for (unsigned i = 0; i + 1 < NumUses; ++i) {
      SlotIndex EndIdx = LIS_.getInstructionIndex(*LocalUseInstrs_[i]).getDeadSlot();
      if (!(DefSlot_ < EndIdx)) continue;
      if (isPhysRegFreeInRange(PhysReg, DefSlot_, EndIdx)) {
        MaxB = static_cast<int>(i);
      } else {
        break;
      }
    }
    if (MaxB > BestIdx) {
      BestIdx = MaxB;
      BestPhys = PhysReg;
    }
  }

  if (BestIdx < 0) return false;
  SplitAfterUseIdx = static_cast<unsigned>(BestIdx);
  return true;
}

bool ValhallSplitAnalysis::findBestNonRematRegion(
    ArrayRef<MCPhysReg> Order,
    MCRegister &BestPhys,
    SmallPtrSetImpl<const MachineBasicBlock *> &BestInRegion,
    SmallVectorImpl<std::pair<MachineBasicBlock *, MachineBasicBlock *>> &ExitEdges) const {
  BestPhys = MCRegister();
  BestInRegion.clear();
  ExitEdges.clear();

  if (!CurLI_ || !SingleVNI_ || InOneMBB_ || !DefMBB_) return false;
  if (UseMBBs_.size() < 2) return false;

  int64_t BestNetGain = 0;

  for (MCPhysReg Cand : Order) {
    MCRegister PhysReg(Cand);
    SlotIndex DefEnd = LIS_.getMBBEndIdx(DefMBB_);
    if (!isPhysRegFreeInRange(PhysReg, DefSlot_, DefEnd)) continue;

    // Grow an upward-closed region from DefMBB: a block Succ can enter Region
    // only if PhysReg is free in Succ AND all predecessors of Succ where CurLI_
    // is live-out are already in Region (no re-entry edges from outside).
    SmallPtrSet<const MachineBasicBlock *, 16> Region;
    Region.insert(DefMBB_);

    bool Progress = true;
    while (Progress) {
      Progress = false;
      for (const MachineBasicBlock *MBB : LiveMBBs_) {
        if (Region.count(MBB) || MBB == DefMBB_) continue;
        // Require all live-out predecessors of MBB to be in Region.
        bool AllPredsIn = true;
        bool HasLivePred = false;
        for (const MachineBasicBlock *Pred : MBB->predecessors()) {
          if (LiveMBBs_.count(Pred) &&
              CurLI_->liveAt(LIS_.getMBBEndIdx(Pred).getPrevIndex())) {
            HasLivePred = true;
            if (!Region.count(Pred)) {
              AllPredsIn = false;
              break;
            }
          }
        }
        if (!HasLivePred || !AllPredsIn) continue;

        SlotIndex SStart = LIS_.getMBBStartIdx(MBB);
        SlotIndex SEnd = LIS_.getMBBEndIdx(MBB);
        if (isPhysRegFreeInRange(PhysReg, SStart, SEnd)) {
          Region.insert(MBB);
          Progress = true;
        }
      }
    }

    // Collect exit edges U -> V (U in Region, V not in Region, CurLI_ live-in V).
    SmallVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, 8> CandExits;
    bool CriticalExit = false;
    uint64_t ExitFreq = 0;
    for (const MachineBasicBlock *U : Region) {
      if (!CurLI_->liveAt(LIS_.getMBBEndIdx(U).getPrevIndex())) continue;
      for (const MachineBasicBlock *V : U->successors()) {
        if (Region.count(V)) continue;
        if (!CurLI_->liveAt(LIS_.getMBBStartIdx(V))) continue;
        if (U->succ_size() != 1 && V->pred_size() != 1) {
          CriticalExit = true;
          break;
        }
        CandExits.push_back({const_cast<MachineBasicBlock *>(U),
                             const_cast<MachineBasicBlock *>(V)});
        uint64_t EdgeF = (U->succ_size() == 1)
                             ? MBFI_.getBlockFreq(U).getFrequency()
                             : MBFI_.getBlockFreq(V).getFrequency();
        ExitFreq += EdgeF;
      }
      if (CriticalExit) break;
    }
    if (CriticalExit || CandExits.empty()) continue;

    unsigned InUses = 0;
    unsigned OutUses = 0;
    uint64_t InFreq = 0;
    for (const MachineBasicBlock *UMBB : UseMBBs_) {
      if (Region.count(UMBB)) {
        ++InUses;
        InFreq += MBFI_.getBlockFreq(UMBB).getFrequency();
      } else {
        ++OutUses;
      }
    }
    if (InUses == 0 || OutUses == 0) continue;

    // Require strict positive net frequency gain (in-region uses beat copies).
    int64_t NetGain = static_cast<int64_t>(InFreq) - static_cast<int64_t>(ExitFreq);
    if (NetGain > BestNetGain) {
      BestNetGain = NetGain;
      BestPhys = PhysReg;
      BestInRegion.clear();
      BestInRegion.insert(Region.begin(), Region.end());
      ExitEdges.assign(CandExits.begin(), CandExits.end());
    }
  }

  return BestPhys.isValid();
}

//===----------------------------------------------------------------------===//
// ValhallSplitEditor
//===----------------------------------------------------------------------===//

ValhallSplitEditor::ValhallSplitEditor(const ValhallSplitAnalysis &SA,
                                       MachineFunction &MF,
                                       LiveIntervals &LIS,
                                       VirtRegMap &VRM,
                                       VirtRegAuxInfo &VRAI,
                                       const TargetRegisterInfo &TRI,
                                       const TargetInstrInfo &TII)
    : SA_(SA),
      MF_(MF),
      MRI_(MF.getRegInfo()),
      LIS_(LIS),
      VRM_(VRM),
      VRAI_(VRAI),
      TRI_(TRI),
      TII_(TII) {}

bool ValhallSplitEditor::splitRematRegion(
    LiveRangeEdit &LRE,
    const SmallPtrSetImpl<const MachineBasicBlock *> &InRegion) {
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isSingleVNI()) return false;
  if (!LRE.anyRematerializable()) return false;

  Register OrigReg = CurLI->reg();
  VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
  MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
  if (!DefMI) return false;

  // Verify every out-of-region use can be rematerialized before mutating IR.
  SmallVector<MachineInstr *, 8> InUses;
  SmallVector<MachineInstr *, 8> OutUses;
  for (MachineInstr &UseMI : MRI_.use_nodbg_instructions(OrigReg)) {
    if (InRegion.count(UseMI.getParent())) {
      InUses.push_back(&UseMI);
    } else {
      OutUses.push_back(&UseMI);
    }
  }
  if (InUses.empty() || OutUses.empty()) return false;

  SmallVector<LiveRangeEdit::Remat, 8> Remats;
  Remats.reserve(OutUses.size());
  for (MachineInstr *UseMI : OutUses) {
    SlotIndex UseIdx = LIS_.getInstructionIndex(*UseMI).getRegSlot(false);
    LiveRangeEdit::Remat RM(VNI);
    RM.OrigMI = DefMI;
    if (!LRE.canRematerializeAt(RM, VNI, UseIdx, /*cheapAsAMove=*/false)) {
      return false;
    }
    Remats.push_back(RM);
  }

  // Create IntvIn for original def + in-region uses.
  Register IntvIn = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));
  rewriteOperandsOnInstr(*DefMI, OrigReg, IntvIn);
  for (MachineInstr *UseMI : InUses) {
    rewriteOperandsOnInstr(*UseMI, OrigReg, IntvIn);
  }

  // Rematerialize each out-of-region use into its own short-lived vreg.
  for (size_t i = 0; i < OutUses.size(); ++i) {
    MachineInstr *UseMI = OutUses[i];
    MachineBasicBlock *UseMBB = UseMI->getParent();
    Register RematReg = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));
    LRE.rematerializeAt(*UseMBB, UseMI->getIterator(), RematReg, Remats[i], TRI_,
                        /*Late=*/false);
    rewriteOperandsOnInstr(*UseMI, OrigReg, RematReg);
    recomputeInterval(LIS_, RematReg);
  }

  recomputeInterval(LIS_, IntvIn);
  LRE.calculateRegClassAndHint(MF_, VRAI_);

  if (MRI_.reg_nodbg_empty(OrigReg)) {
    const_cast<LiveInterval *>(CurLI)->clear();
  }
  return true;
}

bool ValhallSplitEditor::splitLocal(LiveRangeEdit &LRE,
                                    unsigned SplitAfterUseIdx) {
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isSingleVNI() || !SA_.isInOneMBB()) return false;

  ArrayRef<MachineInstr *> Uses = SA_.getLocalUseInstrs();
  if (SplitAfterUseIdx + 1 >= Uses.size()) return false;

  Register OrigReg = CurLI->reg();
  VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
  MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
  if (!DefMI) return false;

  MachineInstr *SplitAfterMI = Uses[SplitAfterUseIdx];
  MachineBasicBlock *MBB = SplitAfterMI->getParent();
  if (!MBB || SplitAfterMI->isTerminator()) return false;

  Register IntvA = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));
  Register IntvB = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));

  rewriteOperandsOnInstr(*DefMI, OrigReg, IntvA);
  for (unsigned i = 0; i <= SplitAfterUseIdx; ++i) {
    rewriteOperandsOnInstr(*Uses[i], OrigReg, IntvA);
  }
  for (unsigned i = SplitAfterUseIdx + 1; i < Uses.size(); ++i) {
    rewriteOperandsOnInstr(*Uses[i], OrigReg, IntvB);
  }

  // Insert IntvB = COPY IntvA right after SplitAfterMI.
  auto InsertPt = std::next(SplitAfterMI->getIterator());
  MachineInstr *CopyMI =
      BuildMI(*MBB, InsertPt, SplitAfterMI->getDebugLoc(),
              TII_.get(TargetOpcode::COPY), IntvB)
          .addReg(IntvA);
  LIS_.InsertMachineInstrInMaps(*CopyMI);

  recomputeInterval(LIS_, IntvA);
  recomputeInterval(LIS_, IntvB);
  LRE.calculateRegClassAndHint(MF_, VRAI_);

  if (MRI_.reg_nodbg_empty(OrigReg)) {
    const_cast<LiveInterval *>(CurLI)->clear();
  }
  return true;
}

bool ValhallSplitEditor::splitNonRematRegion(
    LiveRangeEdit &LRE,
    const SmallPtrSetImpl<const MachineBasicBlock *> &InRegion,
    ArrayRef<std::pair<MachineBasicBlock *, MachineBasicBlock *>> ExitEdges) {
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isSingleVNI() || ExitEdges.empty()) return false;

  Register OrigReg = CurLI->reg();
  VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
  MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
  if (!DefMI) return false;

  SmallVector<MachineInstr *, 8> InUses;
  SmallVector<MachineInstr *, 8> OutUses;
  for (MachineInstr &UseMI : MRI_.use_nodbg_instructions(OrigReg)) {
    if (InRegion.count(UseMI.getParent())) {
      InUses.push_back(&UseMI);
    } else {
      OutUses.push_back(&UseMI);
    }
  }
  if (InUses.empty() || OutUses.empty()) return false;

  Register IntvIn = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));
  Register IntvOut = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));

  rewriteOperandsOnInstr(*DefMI, OrigReg, IntvIn);
  for (MachineInstr *UseMI : InUses) {
    rewriteOperandsOnInstr(*UseMI, OrigReg, IntvIn);
  }
  for (MachineInstr *UseMI : OutUses) {
    rewriteOperandsOnInstr(*UseMI, OrigReg, IntvOut);
  }

  for (auto [U, V] : ExitEdges) {
    MachineBasicBlock *CopyMBB = nullptr;
    MachineBasicBlock::iterator InsertPt;
    if (U->succ_size() == 1) {
      CopyMBB = U;
      InsertPt = U->getFirstTerminator();
    } else {
      CopyMBB = V;
      InsertPt = V->SkipPHIsLabelsAndDebug(V->begin());
    }
    MachineInstr *CopyMI =
        BuildMI(*CopyMBB, InsertPt, DebugLoc(),
                TII_.get(TargetOpcode::COPY), IntvOut)
            .addReg(IntvIn);
    LIS_.InsertMachineInstrInMaps(*CopyMI);
  }

  recomputeInterval(LIS_, IntvIn);
  recomputeInterval(LIS_, IntvOut);
  LRE.calculateRegClassAndHint(MF_, VRAI_);

  if (MRI_.reg_nodbg_empty(OrigReg)) {
    const_cast<LiveInterval *>(CurLI)->clear();
  }
  return true;
}

}  // namespace pyllvm
