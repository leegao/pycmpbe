#include "valhall_splitkit.h"

#include "llvm/CodeGen/CalcSpillWeights.h"
#include "llvm/CodeGen/LiveIntervalUnion.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetOpcodes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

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

/// Erase a now-dead DefMI and shrink any virtual register operands it read.
void eraseDeadDefMI(MachineInstr *DefMI, LiveIntervals &LIS) {
  if (!DefMI || !DefMI->getParent()) return;
  SmallVector<Register, 4> ReadVRegs;
  for (const MachineOperand &MO : DefMI->operands()) {
    if (MO.isReg() && MO.readsReg() && !MO.isUndef() && MO.getReg().isVirtual()) {
      ReadVRegs.push_back(MO.getReg());
    }
  }
  if (LIS.getSlotIndexes()->hasIndex(*DefMI)) {
    LIS.RemoveMachineInstrFromMaps(*DefMI);
  }
  DefMI->eraseFromParent();
  for (Register R : ReadVRegs) {
    if (LIS.hasInterval(R)) {
      LIS.shrinkToUses(&LIS.getInterval(R));
    }
  }
}

/// Collect all non-debug instructions reading Reg inside MBB in program order.
void collectUsesInMBB(const MachineBasicBlock &MBB,
                      Register Reg,
                      SmallVectorImpl<MachineInstr *> &Out) {
  for (const MachineInstr &MI : MBB) {
    if (instrReadsReg(MI, Reg)) {
      Out.push_back(const_cast<MachineInstr *>(&MI));
    }
  }
}

/// Compute the live lane bitmask of LI at SlotIndex Idx (falling back to
/// RC->LaneMask if LI has no subranges, RC is <= 32-bit, or no subrange is
/// live at Idx).
LaneBitmask computeLiveMaskAt(const LiveInterval *LI,
                              const TargetRegisterClass *RC,
                              const TargetRegisterInfo &TRI,
                              SlotIndex Idx) {
  if (!RC) return LaneBitmask::getNone();
  const LaneBitmask FullMask = RC->LaneMask;
  if (!LI || !LI->hasSubRanges() || !Idx.isValid() ||
      TRI.getRegSizeInBits(*RC) <= 32) {
    return FullMask;
  }
  LaneBitmask M;
  for (const LiveInterval::SubRange &SR : LI->subranges()) {
    if (SR.liveAt(Idx)) {
      M |= SR.LaneMask;
    }
  }
  M &= FullMask;
  return M.any() ? M : FullMask;
}

/// Emit a covering sub-register COPY sequence (mirroring LLVM 15
/// SplitEditor::buildCopy using TRI.getCoveringSubRegIndexes) for LiveMask,
/// falling back to a full-register COPY when all lanes are live or no covering
/// subreg set exists. Returns the last emitted COPY instruction.
MachineInstr *emitCoveringCopy(MachineBasicBlock &MBB,
                               MachineBasicBlock::iterator Pt,
                               const DebugLoc &DL,
                               Register DstReg,
                               Register SrcReg,
                               const TargetRegisterClass *RC,
                               LaneBitmask LiveMask,
                               const TargetRegisterInfo &TRI,
                               const TargetInstrInfo &TII,
                               const MachineRegisterInfo &MRI,
                               LiveIntervals &LIS,
                               SmallVectorImpl<MachineInstr *> *OutMIs = nullptr) {
  if (RC && LiveMask.any() && LiveMask != RC->LaneMask &&
      TRI.getRegSizeInBits(*RC) > 32) {
    SmallVector<unsigned, 4> SubRegs;
    if (TRI.getCoveringSubRegIndexes(MRI, RC, LiveMask, SubRegs) &&
        !SubRegs.empty()) {
      MachineInstr *LastMI = nullptr;
      for (unsigned i = 0; i < SubRegs.size(); ++i) {
        const unsigned SubIdx = SubRegs[i];
        const unsigned DefFlags =
            RegState::Define | (i == 0 ? static_cast<unsigned>(RegState::Undef) : 0u);
        MachineInstr *CopyMI =
            BuildMI(MBB, Pt, DL, TII.get(TargetOpcode::COPY))
                .addReg(DstReg, DefFlags, SubIdx)
                .addReg(SrcReg, 0, SubIdx);
        LIS.InsertMachineInstrInMaps(*CopyMI);
        if (OutMIs) OutMIs->push_back(CopyMI);
        LastMI = CopyMI;
      }
      return LastMI;
    }
  }
  MachineInstr *CopyMI =
      BuildMI(MBB, Pt, DL, TII.get(TargetOpcode::COPY), DstReg).addReg(SrcReg);
  LIS.InsertMachineInstrInMaps(*CopyMI);
  if (OutMIs) OutMIs->push_back(CopyMI);
  return CopyMI;
}

}  // namespace

ValhallSplitAnalysis::ValhallSplitAnalysis(
    MachineFunction &MF,
    LiveIntervals &LIS,
    VirtRegMap &VRM,
    LiveRegMatrix &Matrix,
    const MachineBlockFrequencyInfo &MBFI,
    const TargetRegisterInfo &TRI,
    const TargetInstrInfo &TII)
    : MF_(MF),
      MRI_(MF.getRegInfo()),
      LIS_(LIS),
      VRM_(VRM),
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
  LocalMBB_ = nullptr;
  LocalLiveIn_ = false;
  LocalLiveOut_ = false;
  LocalInstrs_.clear();
  LocalUseSlots_.clear();

  if (LI.empty()) return;
  LocalMBB_ = LIS_.intervalIsInOneMBB(LI);
  InOneMBB_ = (LocalMBB_ != nullptr);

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

  if (InOneMBB_ && LocalMBB_) {
    SlotIndex MBBStart = LIS_.getMBBStartIdx(LocalMBB_);
    SlotIndex MBBEnd = LIS_.getMBBEndIdx(LocalMBB_);
    LocalLiveIn_ = LI.liveAt(MBBStart);
    LocalLiveOut_ = LI.liveAt(MBBEnd.getPrevIndex());
    for (MachineInstr &MI : *LocalMBB_) {
      if (MI.isDebugInstr()) continue;
      bool Touches = false;
      bool Reads = false;
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && MO.getReg() == Reg) {
          Touches = true;
          if (MO.readsReg() && !MO.isUndef()) {
            Reads = true;
          }
        }
      }
      if (Touches) {
        LocalInstrs_.push_back(&MI);
        LocalUseSlots_.push_back(LIS_.getInstructionIndex(MI).getRegSlot());
      }
      if (Reads && SingleVNI_ && LocalMBB_ == DefMBB_) {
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
    // Virtual register interference via LiveRegMatrix (subrange-aware).
    LiveIntervalUnion::Query &Q = Matrix_.query(*CurLI_, *Units);
    for (const LiveInterval *Intf : Q.interferingVRegs(~0u)) {
      if (Intf->hasSubRanges() && VRM_.hasPhys(Intf->reg())) {
        MCRegister AssignedPhys = VRM_.getPhys(Intf->reg());
        LaneBitmask UnitMask = LaneBitmask::getNone();
        for (MCRegUnitMaskIterator MUnits(AssignedPhys, &TRI_); MUnits.isValid(); ++MUnits) {
          if ((*MUnits).first == *Units) {
            UnitMask = (*MUnits).second;
            break;
          }
        }
        if (UnitMask.any()) {
          bool SubOverlaps = false;
          for (const LiveInterval::SubRange &SR : Intf->subranges()) {
            if ((SR.LaneMask & UnitMask).any() && SR.overlaps(Start, End)) {
              SubOverlaps = true;
              break;
            }
          }
          if (SubOverlaps) return false;
          continue;
        }
      }
      if (Intf->overlaps(Start, End)) {
        return false;
      }
    }
  }
  return true;
}

SlotIndex ValhallSplitAnalysis::findFirstInterferenceInRange(
    MCRegister PhysReg, SlotIndex Start, SlotIndex End) const {
  SlotIndex FirstIntf;
  if (!CurLI_ || !Start.isValid() || !End.isValid() || !(Start < End)) {
    return FirstIntf;
  }

  auto record = [&](SlotIndex S) {
    if (S < Start) S = Start;
    if (S < End && (!FirstIntf.isValid() || S < FirstIntf)) {
      FirstIntf = S;
    }
  };

  for (MCRegUnitIterator Units(PhysReg, &TRI_); Units.isValid(); ++Units) {
    const LiveRange &UnitLR = LIS_.getRegUnit(*Units);
    for (const LiveRange::Segment &Seg : UnitLR) {
      if (Seg.end <= Start) continue;
      if (Seg.start >= End) break;
      record(Seg.start);
      break;
    }
    LiveIntervalUnion::Query &Q = Matrix_.query(*CurLI_, *Units);
    for (const LiveInterval *Intf : Q.interferingVRegs(~0u)) {
      if (Intf->hasSubRanges() && VRM_.hasPhys(Intf->reg())) {
        MCRegister AssignedPhys = VRM_.getPhys(Intf->reg());
        LaneBitmask UnitMask = LaneBitmask::getNone();
        for (MCRegUnitMaskIterator MUnits(AssignedPhys, &TRI_); MUnits.isValid(); ++MUnits) {
          if ((*MUnits).first == *Units) {
            UnitMask = (*MUnits).second;
            break;
          }
        }
        if (UnitMask.any()) {
          for (const LiveInterval::SubRange &SR : Intf->subranges()) {
            if ((SR.LaneMask & UnitMask).any()) {
              for (const LiveRange::Segment &Seg : SR) {
                if (Seg.end <= Start) continue;
                if (Seg.start >= End) break;
                record(Seg.start);
                break;
              }
            }
          }
          continue;
        }
      }
      for (const LiveRange::Segment &Seg : *Intf) {
        if (Seg.end <= Start) continue;
        if (Seg.start >= End) break;
        record(Seg.start);
        break;
      }
    }
  }
  return FirstIntf;
}

SlotIndex ValhallSplitAnalysis::findLastInterferenceInRange(
    MCRegister PhysReg, SlotIndex Start, SlotIndex End) const {
  SlotIndex LastIntf;
  if (!CurLI_ || !Start.isValid() || !End.isValid() || !(Start < End)) {
    return LastIntf;
  }

  auto record = [&](SlotIndex E) {
    if (E > End) E = End;
    if (E > Start && (!LastIntf.isValid() || E > LastIntf)) {
      LastIntf = E;
    }
  };

  for (MCRegUnitIterator Units(PhysReg, &TRI_); Units.isValid(); ++Units) {
    const LiveRange &UnitLR = LIS_.getRegUnit(*Units);
    for (const LiveRange::Segment &Seg : UnitLR) {
      if (Seg.end <= Start) continue;
      if (Seg.start >= End) break;
      record(Seg.end);
    }
    LiveIntervalUnion::Query &Q = Matrix_.query(*CurLI_, *Units);
    for (const LiveInterval *Intf : Q.interferingVRegs(~0u)) {
      if (Intf->hasSubRanges() && VRM_.hasPhys(Intf->reg())) {
        MCRegister AssignedPhys = VRM_.getPhys(Intf->reg());
        LaneBitmask UnitMask = LaneBitmask::getNone();
        for (MCRegUnitMaskIterator MUnits(AssignedPhys, &TRI_); MUnits.isValid(); ++MUnits) {
          if ((*MUnits).first == *Units) {
            UnitMask = (*MUnits).second;
            break;
          }
        }
        if (UnitMask.any()) {
          for (const LiveInterval::SubRange &SR : Intf->subranges()) {
            if ((SR.LaneMask & UnitMask).any()) {
              for (const LiveRange::Segment &Seg : SR) {
                if (Seg.end <= Start) continue;
                if (Seg.start >= End) break;
                record(Seg.end);
              }
            }
          }
          continue;
        }
      }
      for (const LiveRange::Segment &Seg : *Intf) {
        if (Seg.end <= Start) continue;
        if (Seg.start >= End) break;
        record(Seg.end);
      }
    }
  }
  return LastIntf;
}

bool ValhallSplitAnalysis::findBestRematRegion(ArrayRef<MCPhysReg> Order,
                                               RematRegionPlan &Plan) const {
  Plan = RematRegionPlan();

  if (!CurLI_ || !SingleVNI_ || InOneMBB_ || !DefMBB_) return false;
  if (UseMBBs_.empty()) return false;

  // Precompute per-UseMBB use count and [FirstUseSlot, LastUseSlot] in program order.
  struct MBBUseInfo {
    unsigned Count = 0;
    SlotIndex FirstUse;
    SlotIndex LastUse;
  };
  std::unordered_map<const MachineBasicBlock *, MBBUseInfo> UseInfo;
  unsigned TotalUses = 0;
  for (const MachineBasicBlock *UMBB : UseMBBs_) {
    MBBUseInfo Info;
    for (const MachineInstr &MI : *UMBB) {
      if (instrReadsReg(MI, CurLI_->reg())) {
        SlotIndex Idx = LIS_.getInstructionIndex(MI).getRegSlot();
        if (Info.Count == 0) Info.FirstUse = Idx;
        Info.LastUse = LIS_.getInstructionIndex(MI).getDeadSlot();
        ++Info.Count;
        ++TotalUses;
      }
    }
    if (Info.Count > 0) {
      UseInfo[UMBB] = Info;
    }
  }
  if (TotalUses < 2) return false;

  // Precompute block frequencies and live-out flags once.
  std::unordered_map<const MachineBasicBlock *, uint64_t> BlockFreq;
  std::unordered_map<const MachineBasicBlock *, bool> LiveOut;
  for (const MachineBasicBlock *MBB : LiveMBBs_) {
    BlockFreq[MBB] = MBFI_.getBlockFreq(MBB).getFrequency();
    SlotIndex SEnd = LIS_.getMBBEndIdx(MBB);
    LiveOut[MBB] = CurLI_->liveAt(SEnd.getPrevIndex());
  }

  // Helper: evaluate KeepOrigDef or non-def anchors for a single PhysReg using
  // cached per-block freedom (O(|LiveMBBs|) matrix queries per PhysReg).
  auto searchPass = [&](bool KeepOrigDef) {
    uint64_t BestScore = 0;
    for (MCPhysReg Cand : Order) {
      MCRegister PhysReg(Cand);

      if (KeepOrigDef) {
        SlotIndex DefEnd = LIS_.getMBBEndIdx(DefMBB_);
        if (!isPhysRegFreeInRange(PhysReg, DefSlot_, DefEnd)) continue;

        SmallPtrSet<const MachineBasicBlock *, 16> Region;
        SmallVector<const MachineBasicBlock *, 16> Worklist;
        Region.insert(DefMBB_);
        Worklist.push_back(DefMBB_);
        SmallPtrSet<const MachineBasicBlock *, 16> Checked;
        Checked.insert(DefMBB_);

        while (!Worklist.empty()) {
          const MachineBasicBlock *MBB = Worklist.pop_back_val();
          for (const MachineBasicBlock *Succ : MBB->successors()) {
            if (Checked.count(Succ) || !LiveMBBs_.count(Succ)) continue;
            Checked.insert(Succ);
            SlotIndex SStart = LIS_.getMBBStartIdx(Succ);
            SlotIndex SEnd = LIS_.getMBBEndIdx(Succ);
            SlotIndex CheckEnd = SEnd;
            if (!LiveOut[Succ]) {
              auto UIt = UseInfo.find(Succ);
              if (UIt != UseInfo.end() && UIt->second.LastUse.isValid()) {
                CheckEnd = UIt->second.LastUse;
              }
            }
            if (isPhysRegFreeInRange(PhysReg, SStart, CheckEnd)) {
              Region.insert(Succ);
              Worklist.push_back(Succ);
            }
          }
        }

        unsigned InUses = 0;
        unsigned OutUses = 0;
        uint64_t InFreq = 0;
        for (const auto &KV : UseInfo) {
          if (Region.count(KV.first)) {
            InUses += KV.second.Count;
            InFreq += BlockFreq[KV.first];
          } else {
            OutUses += KV.second.Count;
          }
        }
        if (InUses == 0 || OutUses == 0) continue;

        if (InFreq > BestScore) {
          BestScore = InFreq;
          Plan.PhysReg = PhysReg;
          Plan.AnchorMBB = DefMBB_;
          Plan.KeepOrigDef = true;
          Plan.InRegion.clear();
          Plan.InRegion.insert(Region.begin(), Region.end());
        }
        continue;
      }

      // Non-def-block remat regions: cache per-block freedom ONCE per PhysReg.
      SmallPtrSet<const MachineBasicBlock *, 16> BlockFree;
      for (const MachineBasicBlock *MBB : LiveMBBs_) {
        SlotIndex SStart = LIS_.getMBBStartIdx(MBB);
        SlotIndex SEnd = LIS_.getMBBEndIdx(MBB);
        SlotIndex CheckEnd = SEnd;
        if (!LiveOut[MBB]) {
          auto UIt = UseInfo.find(MBB);
          if (UIt != UseInfo.end() && UIt->second.LastUse.isValid()) {
            CheckEnd = UIt->second.LastUse;
          }
        }
        if (isPhysRegFreeInRange(PhysReg, SStart, CheckEnd)) {
          BlockFree.insert(MBB);
        }
      }

      for (const auto &AnchorKV : UseInfo) {
        const MachineBasicBlock *AnchorMBB = AnchorKV.first;
        const MBBUseInfo &AInfo = AnchorKV.second;
        SlotIndex AnchorEnd = LIS_.getMBBEndIdx(AnchorMBB);

        SmallPtrSet<const MachineBasicBlock *, 16> Region;
        Region.insert(AnchorMBB);

        bool AnchorFreeToEnd =
            BlockFree.count(AnchorMBB) ||
            isPhysRegFreeInRange(PhysReg, AInfo.FirstUse, AnchorEnd);
        if (AnchorFreeToEnd) {
          // BFS forward adding successors whose CFG predecessors are all in Region.
          SmallVector<const MachineBasicBlock *, 16> Worklist;
          Worklist.push_back(AnchorMBB);
          while (!Worklist.empty()) {
            const MachineBasicBlock *MBB = Worklist.pop_back_val();
            for (const MachineBasicBlock *Succ : MBB->successors()) {
              if (Region.count(Succ) || !BlockFree.count(Succ)) continue;
              bool AllPredsIn = true;
              for (const MachineBasicBlock *Pred : Succ->predecessors()) {
                if (!Region.count(Pred)) {
                  AllPredsIn = false;
                  break;
                }
              }
              if (AllPredsIn) {
                Region.insert(Succ);
                Worklist.push_back(Succ);
              }
            }
          }
        } else {
          if (AInfo.Count < 2 ||
              !isPhysRegFreeInRange(PhysReg, AInfo.FirstUse, AInfo.LastUse)) {
            continue;
          }
        }

        unsigned InUses = 0;
        uint64_t InFreq = 0;
        for (const auto &KV : UseInfo) {
          if (Region.count(KV.first)) {
            InUses += KV.second.Count;
            InFreq += BlockFreq[KV.first] * KV.second.Count;
          }
        }
        if (InUses < 2) continue;
        uint64_t RematCost = BlockFreq[AnchorMBB];
        if (InFreq <= RematCost) continue;
        InFreq -= RematCost;

        if (InFreq > BestScore) {
          BestScore = InFreq;
          Plan.PhysReg = PhysReg;
          Plan.AnchorMBB = const_cast<MachineBasicBlock *>(AnchorMBB);
          Plan.KeepOrigDef = false;
          Plan.InRegion.clear();
          Plan.InRegion.insert(Region.begin(), Region.end());
        }
      }
    }
  };

  // 1. Prefer a region anchored at DefMBB keeping original DefMI.
  searchPass(/*KeepOrigDef=*/true);
  if (Plan.PhysReg.isValid()) return true;

  // 2. Otherwise search non-def-block remat regions anchored at any use MBB.
  searchPass(/*KeepOrigDef=*/false);
  return Plan.PhysReg.isValid();
}

bool ValhallSplitAnalysis::findBestLocalRematCluster(
    ArrayRef<MCPhysReg> Order,
    LocalRematClusterPlan &Plan) const {
  Plan = LocalRematClusterPlan();

  if (!CurLI_ || !SingleVNI_ || !InOneMBB_ || !DefMBB_) return false;
  const unsigned NumUses = LocalUseInstrs_.size();
  if (NumUses < 2) return false;

  SmallVector<SlotIndex, 16> UseStartSlots;
  SmallVector<SlotIndex, 16> UseEndSlots;
  UseStartSlots.reserve(NumUses);
  UseEndSlots.reserve(NumUses);
  for (MachineInstr *MI : LocalUseInstrs_) {
    SlotIndex Idx = LIS_.getInstructionIndex(*MI);
    UseStartSlots.push_back(Idx.getRegSlot());
    UseEndSlots.push_back(Idx.getDeadSlot());
  }

  // O(|Order| * NumUses) linear scan for both KeepOrigDef prefix and
  // remat cluster [a..b] (b > a).
  unsigned BestSavings = 0;

  for (MCPhysReg Cand : Order) {
    MCRegister PhysReg(Cand);

    // 1. Check KeepOrigDef prefix [DefSlot_, UseEndSlots[b]] via incremental gaps.
    int MaxPrefix = -1;
    SlotIndex PrevEnd = DefSlot_;
    for (unsigned b = 0; b + 1 < NumUses; ++b) {
      if (PrevEnd < UseEndSlots[b] &&
          isPhysRegFreeInRange(PhysReg, PrevEnd, UseEndSlots[b])) {
        MaxPrefix = static_cast<int>(b);
        PrevEnd = UseEndSlots[b];
      } else {
        break;
      }
    }
    if (MaxPrefix >= 0) {
      unsigned Savings = static_cast<unsigned>(MaxPrefix + 1);
      if (Savings > BestSavings) {
        BestSavings = Savings;
        Plan.PhysReg = PhysReg;
        Plan.StartUseIdx = 0;
        Plan.EndUseIdx = static_cast<unsigned>(MaxPrefix);
        Plan.KeepOrigDef = true;
      }
    }

    // 2. Linear-scan maximal contiguous free use cluster [RunStart..i].
    unsigned RunStart = 0;
    bool InRun = false;
    for (unsigned i = 0; i < NumUses; ++i) {
      if (!InRun) {
        if (isPhysRegFreeInRange(PhysReg, UseStartSlots[i], UseEndSlots[i])) {
          RunStart = i;
          InRun = true;
        }
      } else {
        // Extend run from i-1 to i if [UseEndSlots[i-1], UseEndSlots[i]] is free.
        if (isPhysRegFreeInRange(PhysReg, UseEndSlots[i - 1], UseEndSlots[i])) {
          unsigned Savings = i - RunStart;
          if (Savings > BestSavings) {
            BestSavings = Savings;
            Plan.PhysReg = PhysReg;
            Plan.StartUseIdx = RunStart;
            Plan.EndUseIdx = i;
            Plan.KeepOrigDef = false;
          }
        } else if (isPhysRegFreeInRange(PhysReg, UseStartSlots[i], UseEndSlots[i])) {
          RunStart = i;
          InRun = true;
        } else {
          InRun = false;
        }
      }
    }
  }

  return Plan.PhysReg.isValid();
}

bool ValhallSplitAnalysis::findBestMultiMBBSubBlockRematCluster(
    ArrayRef<MCPhysReg> Order,
    LocalRematClusterPlan &Plan) const {
  Plan = LocalRematClusterPlan();

  if (!CurLI_ || !SingleVNI_ || InOneMBB_ || !DefMBB_) return false;
  if (UseMBBs_.empty()) return false;

  struct CandidateBlock {
    MachineBasicBlock *MBB = nullptr;
    uint64_t Freq = 0;
    SmallVector<SlotIndex, 16> UseStartSlots;
    SmallVector<SlotIndex, 16> UseEndSlots;
  };
  SmallVector<CandidateBlock, 8> Blocks;
  for (MachineBasicBlock &MBB : MF_) {
    if (!UseMBBs_.count(&MBB)) continue;
    SmallVector<MachineInstr *, 16> MBBUses;
    collectUsesInMBB(MBB, CurLI_->reg(), MBBUses);
    if (MBBUses.size() < 2) continue;
    CandidateBlock CB;
    CB.MBB = &MBB;
    CB.Freq = MBFI_.getBlockFreq(&MBB).getFrequency();
    if (CB.Freq == 0) CB.Freq = 1;
    CB.UseStartSlots.reserve(MBBUses.size());
    CB.UseEndSlots.reserve(MBBUses.size());
    for (MachineInstr *MI : MBBUses) {
      SlotIndex Idx = LIS_.getInstructionIndex(*MI);
      CB.UseStartSlots.push_back(Idx.getRegSlot());
      CB.UseEndSlots.push_back(Idx.getDeadSlot());
    }
    Blocks.push_back(std::move(CB));
  }
  if (Blocks.empty()) return false;

  uint64_t BestScore = 0;
  for (MCPhysReg Cand : Order) {
    MCRegister PhysReg(Cand);
    for (const CandidateBlock &CB : Blocks) {
      const unsigned NumUses = CB.UseStartSlots.size();
      unsigned RunStart = 0;
      bool InRun = false;
      for (unsigned i = 0; i < NumUses; ++i) {
        if (!InRun) {
          if (isPhysRegFreeInRange(PhysReg, CB.UseStartSlots[i], CB.UseEndSlots[i])) {
            RunStart = i;
            InRun = true;
          }
        } else {
          if (isPhysRegFreeInRange(PhysReg, CB.UseEndSlots[i - 1], CB.UseEndSlots[i])) {
            bool CanKeepDef = (CB.MBB == DefMBB_ && RunStart == 0 &&
                               DefSlot_.isValid() &&
                               isPhysRegFreeInRange(PhysReg, DefSlot_, CB.UseStartSlots[0]));
            unsigned Savings = (i - RunStart) + (CanKeepDef ? 1u : 0u);
            uint64_t Score = CB.Freq * static_cast<uint64_t>(Savings);
            if (Score > BestScore) {
              BestScore = Score;
              Plan.PhysReg = PhysReg;
              Plan.StartUseIdx = RunStart;
              Plan.EndUseIdx = i;
              Plan.KeepOrigDef = CanKeepDef;
              Plan.TargetMBB = CB.MBB;
            }
          } else if (isPhysRegFreeInRange(PhysReg, CB.UseStartSlots[i], CB.UseEndSlots[i])) {
            RunStart = i;
            InRun = true;
          } else {
            InRun = false;
          }
        }
      }
    }
  }

  return Plan.PhysReg.isValid() && Plan.TargetMBB != nullptr;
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
    // free over [DefSlot_, UseSlot(b).getDeadSlot()].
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

bool ValhallSplitAnalysis::findBestLocalSplitLLVM15(
    ArrayRef<MCPhysReg> Order,
    uint8_t Stage,
    LocalSplitPlan &Plan) const {
  Plan = LocalSplitPlan();
  if (!CurLI_ || !InOneMBB_ || !LocalMBB_) return false;
  if (LocalUseSlots_.size() <= 2) return false;

  const unsigned NumGaps = static_cast<unsigned>(LocalUseSlots_.size()) - 1u;
  const uint64_t EntryFreq = MBFI_.getEntryFreq();
  const float RelFreq =
      EntryFreq ? (static_cast<float>(MBFI_.getBlockFreq(LocalMBB_).getFrequency()) /
                   static_cast<float>(EntryFreq))
                : 1.0f;
  // Exact IEEE-754 float constant 0x3f7ae000 (2007/2048) from libGLES_mali.so 0x2803688.
  constexpr float Hysteresis = 0.97998047f;

  // Precompute regmask interference gaps once if the interval crosses any call.
  SmallVector<unsigned, 4> RegMaskGaps;
  if (Matrix_.checkRegMaskInterference(*CurLI_, MCRegister())) {
    const auto &Slots = LIS_.getRegMaskSlotsInBlock(LocalMBB_->getNumber());
    for (SlotIndex RMSlot : Slots) {
      for (unsigned g = 0; g < NumGaps; ++g) {
        if (RMSlot >= LocalUseSlots_[g].getBaseIndex() &&
            RMSlot <= LocalUseSlots_[g + 1].getDeadSlot()) {
          RegMaskGaps.push_back(g);
        }
      }
    }
  }

  float BestDiff = 0.0f;
  unsigned BestBefore = 0;
  unsigned BestAfter = 0;
  MCRegister BestPhys;

  // Mirror libGLES_mali.so RAGreedy::tryLocalSplit (0x2803028..0x2803048):
  // FirstSlot = LiveIn ? Uses[0].getBaseIndex() : Uses[0]
  // LastSlot  = LiveOut ? Uses[NumGaps].getDeadSlot() : Uses[NumGaps]
  const SlotIndex FirstSlot =
      LocalLiveIn_ ? LocalUseSlots_[0].getBaseIndex() : LocalUseSlots_[0];
  const SlotIndex LastSlot =
      LocalLiveOut_ ? LocalUseSlots_[NumGaps].getDeadSlot() : LocalUseSlots_[NumGaps];

  struct UnitSeg {
    SlotIndex Start;
    SlotIndex End;
    float Weight;
  };
  SmallVector<UnitSeg, 32> UnitSegs;

  const char *tsplit_env = std::getenv("PYLLVM_TRACE_SPLIT");
  const bool TraceLocalDetail = (tsplit_env != nullptr && tsplit_env[0] >= '2');
  SmallVector<float, 32> GapWeight;
  for (MCPhysReg Cand : Order) {
    GapWeight.assign(NumGaps, 0.0f);
    MCRegister PhysReg(Cand);

    for (MCRegUnitIterator Units(PhysReg, &TRI_); Units.isValid(); ++Units) {
      // 1. Assigned virtual register interference from LiveRegMatrix, walked in
      //    sorted LiveIntervalUnion segment order with a monotonic Gap cursor
      //    matching libGLES_mali.so RAGreedy::tryLocalSplit (0x2803178..0x28032a4).
      LiveIntervalUnion::Query &Q = Matrix_.query(*CurLI_, *Units);
      UnitSegs.clear();
      for (const LiveInterval *Intf : Q.interferingVRegs(~0u)) {
        const float W = Intf->weight();
        auto collectSeg = [&](const LiveRange::Segment &Seg) {
          if (Seg.end <= FirstSlot) return;
          if (Seg.start >= LastSlot) return;
          UnitSegs.push_back({Seg.start, Seg.end, W});
        };
        if (Intf->hasSubRanges() && VRM_.hasPhys(Intf->reg())) {
          MCRegister AssignedPhys = VRM_.getPhys(Intf->reg());
          LaneBitmask UnitMask = LaneBitmask::getNone();
          for (MCRegUnitMaskIterator MUnits(AssignedPhys, &TRI_); MUnits.isValid(); ++MUnits) {
            if ((*MUnits).first == *Units) {
              UnitMask = (*MUnits).second;
              break;
            }
          }
          if (UnitMask.any()) {
            for (const LiveInterval::SubRange &SR : Intf->subranges()) {
              if ((SR.LaneMask & UnitMask).any()) {
                for (const LiveRange::Segment &Seg : SR) collectSeg(Seg);
              }
            }
            continue;
          }
        }
        for (const LiveRange::Segment &Seg : *Intf) {
          if (Seg.start >= LastSlot) break;
          collectSeg(Seg);
        }
      }
      if (!UnitSegs.empty()) {
        std::sort(UnitSegs.begin(), UnitSegs.end(),
                  [](const UnitSeg &A, const UnitSeg &B) {
                    return A.Start < B.Start;
                  });
        unsigned Gap = 0;
        for (const UnitSeg &S : UnitSegs) {
          if (S.Start >= LastSlot) break;
          while (LocalUseSlots_[Gap + 1].getDeadSlot() < S.Start) {
            if (++Gap == NumGaps) break;
          }
          if (Gap == NumGaps) break;
          do {
            if (S.Weight > GapWeight[Gap]) GapWeight[Gap] = S.Weight;
          } while (++Gap < NumGaps && LocalUseSlots_[Gap].getBaseIndex() < S.End);
          --Gap;
        }
      }

      // 2. Fixed physical register unit interference (monotonic Gap cursor,
      //    matching libGLES_mali.so 0x28033a0..0x280348c).
      const LiveRange &UnitLR = LIS_.getRegUnit(*Units);
      unsigned FGap = 0;
      for (const LiveRange::Segment &Seg : UnitLR) {
        if (Seg.end <= FirstSlot) continue;
        if (Seg.start >= LastSlot) break;
        while (LocalUseSlots_[FGap + 1].getDeadSlot() < Seg.start) {
          if (++FGap == NumGaps) break;
        }
        if (FGap == NumGaps) break;
        do {
          GapWeight[FGap] = HUGE_VALF;
        } while (++FGap < NumGaps && LocalUseSlots_[FGap].getBaseIndex() < Seg.end);
        --FGap;
      }
    }

    // 3. Regmask interference.
    if (!RegMaskGaps.empty() && Matrix_.checkRegMaskInterference(*CurLI_, PhysReg)) {
      for (unsigned g : RegMaskGaps) {
        GapWeight[g] = HUGE_VALF;
      }
    }

    // 4. Sliding-window search over contiguous gap ranges [a, b] matching
    //    libGLES_mali.so RAGreedy::tryLocalSplit (0x28035b4..0x2803800).
    unsigned a = 0;
    unsigned b = 1;
    float MaxWeight = GapWeight[0];
    for (;;) {
      const bool NeedsBefore = (a > 0u || LocalLiveIn_);
      const bool NeedsAfter = (b < NumGaps || LocalLiveOut_);
      if (a == 0u && b == NumGaps && !NeedsBefore && !NeedsAfter) {
        break;
      }
      const unsigned NumCopies = (NeedsBefore ? 1u : 0u) + (NeedsAfter ? 1u : 0u);
      const bool Acceptable =
          ((b - a) + NumCopies < NumGaps) || (Stage < 3u /* RS_Split2 */);
      if (Acceptable && !std::isinf(MaxWeight)) {
        int64_t Dist = LocalUseSlots_[a].distance(LocalUseSlots_[b]);
        if (Dist < 0) Dist = 0;
        const float Weight =
            (RelFreq * static_cast<float>((b - a + 1u) + NumCopies)) /
            static_cast<float>(Dist +
                               static_cast<int64_t>(NumCopies) * SlotIndex::InstrDist +
                               25 * SlotIndex::InstrDist);
        if (MaxWeight <= Weight * Hysteresis) {
          const float Diff = Weight - MaxWeight;
          if (Diff > BestDiff) {
            if (TraceLocalDetail) {
              std::fprintf(stderr, "  [local-cand] %%%u phys=%s [%u..%u] dist=%ld W=%.8f maxW=%.8f diff=%.8f prevBest=%.8f gaps=[",
                           CurLI_->reg().virtRegIndex(), TRI_.getName(PhysReg), a, b, (long)Dist,
                           Weight, MaxWeight, Diff, BestDiff);
              for (unsigned gi = 0; gi < NumGaps; ++gi) {
                std::fprintf(stderr, "%s%.6f", gi ? "," : "", GapWeight[gi]);
              }
              std::fprintf(stderr, "]\n");
            }
            BestDiff = Diff * Hysteresis;
            BestBefore = a;
            BestAfter = b;
            BestPhys = PhysReg;
          }
          if (b >= NumGaps) break;
          if (GapWeight[b] > MaxWeight) MaxWeight = GapWeight[b];
          ++b;
          continue;
        }
      }

      if (a + 1u >= b) {
        if (b >= NumGaps) break;
        a = b;
        b = a + 1u;
        MaxWeight = GapWeight[a];
      } else {
        const float OldGap = GapWeight[a];
        ++a;
        if (OldGap >= MaxWeight) {
          MaxWeight = GapWeight[a];
          for (unsigned g = a + 1u; g < b; ++g) {
            if (GapWeight[g] > MaxWeight) MaxWeight = GapWeight[g];
          }
        }
      }
    }
  }

  if (!BestPhys.isValid()) return false;
  Plan.PhysReg = BestPhys;
  Plan.BestBefore = BestBefore;
  Plan.BestAfter = BestAfter;
  Plan.NeedsBefore = (BestBefore > 0u || LocalLiveIn_);
  Plan.NeedsAfter = (BestAfter < NumGaps || LocalLiveOut_);
  const unsigned BestCopies =
      (Plan.NeedsBefore ? 1u : 0u) + (Plan.NeedsAfter ? 1u : 0u);
  Plan.MarkInnerSplit2 = ((BestAfter - BestBefore) + BestCopies >= NumGaps);
  return true;
}

bool ValhallSplitAnalysis::findBestRegionSplitLLVM15(
    ArrayRef<MCPhysReg> Order,
    const EdgeBundles &Bundles,
    SpillPlacement &SpillPlacer,
    bool IsRemat,
    RegionSplitPlan &Plan) const {
  Plan = RegionSplitPlan();
  if (!CurLI_ || CurLI_->empty() || InOneMBB_) return false;

  const Register Reg = CurLI_->reg();

  struct BlockUseInfo {
    const MachineBasicBlock *MBB = nullptr;
    unsigned Number = 0;
    SlotIndex Start;
    SlotIndex End;
    SlotIndex FirstInstr;
    SlotIndex LastInstr;
    bool HasDef = false;
    bool HasUse = false;
    unsigned NumUses = 0;
    bool FirstIsUse = false;
    bool LiveIn = false;
    bool LiveOut = false;
    uint64_t Freq = 1;
  };

  SmallVector<BlockUseInfo, 16> UseBlocks;
  SmallVector<const MachineBasicBlock *, 16> ThroughBlocks;
  SmallPtrSet<const MachineBasicBlock *, 16> UseBlockSet;

  for (const MachineBasicBlock &MBB : MF_) {
    if (!LiveMBBs_.count(&MBB)) continue;
    SlotIndex MBBStart = LIS_.getMBBStartIdx(&MBB);
    SlotIndex MBBEnd = LIS_.getMBBEndIdx(&MBB);
    bool LiveIn = CurLI_->liveAt(MBBStart);
    bool LiveOut = CurLI_->liveAt(MBBEnd.getPrevIndex());

    SlotIndex FirstInstr, LastInstr;
    bool HasDef = false;
    bool HasUse = false;
    unsigned NumUses = 0;
    bool FirstIsUse = false;

    for (const MachineInstr &MI : MBB) {
      if (MI.isDebugInstr()) continue;
      bool Touches = false;
      bool Reads = false;
      bool Writes = false;
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && MO.getReg() == Reg) {
          Touches = true;
          if (MO.readsReg() && !MO.isUndef()) Reads = true;
          if (MO.isDef()) Writes = true;
        }
      }
      if (!Touches) continue;
      SlotIndex Idx = LIS_.getInstructionIndex(MI).getRegSlot();
      if (!FirstInstr.isValid()) {
        FirstInstr = Idx;
        FirstIsUse = Reads;
      }
      LastInstr = Idx;
      if (Reads) {
        HasUse = true;
        ++NumUses;
      }
      if (Writes) HasDef = true;
    }

    if (FirstInstr.isValid()) {
      BlockUseInfo BUI;
      BUI.MBB = &MBB;
      BUI.Number = static_cast<unsigned>(MBB.getNumber());
      BUI.Start = MBBStart;
      BUI.End = MBBEnd;
      BUI.FirstInstr = FirstInstr;
      BUI.LastInstr = LastInstr;
      BUI.HasDef = HasDef;
      BUI.HasUse = HasUse;
      BUI.NumUses = NumUses;
      BUI.FirstIsUse = FirstIsUse;
      BUI.LiveIn = LiveIn;
      BUI.LiveOut = LiveOut;
      uint64_t F = MBFI_.getBlockFreq(&MBB).getFrequency();
      BUI.Freq = F ? F : 1u;
      UseBlocks.push_back(BUI);
      UseBlockSet.insert(&MBB);
    } else if (LiveIn && LiveOut) {
      ThroughBlocks.push_back(&MBB);
    }
  }

  if (UseBlocks.empty()) return false;

  // Compute baseline spill cost (all LiveBundles = false).
  uint64_t SpillCost = 0;
  for (const BlockUseInfo &BI : UseBlocks) {
    if (BI.HasUse) SpillCost += BI.Freq;
    if (!IsRemat && BI.HasDef && BI.LiveOut) SpillCost += BI.Freq;
  }
  if (SpillCost == 0) return false;

  SpillPlacer.setThreshold(BlockFrequency(MBFI_.getEntryFreq()));

  uint64_t BestCost = SpillCost;
  MCRegister BestPhys;
  BitVector BestBundles;

  SmallVector<SpillPlacement::BlockConstraint, 16> Constraints;
  SmallVector<unsigned, 16> ActiveLinks;
  BitVector LiveBundles;

  for (MCPhysReg Cand : Order) {
    MCRegister PhysReg(Cand);
    Constraints.clear();
    ActiveLinks.clear();

    // Query exact per-block [First, Last] interference bounds via stock
    // LLVM 15 InterferenceCache (linked from libLLVMCodeGen.a).
    InterferenceCache::Cursor IntfCursor;
    if (ICache_) IntfCursor.setPhysReg(*ICache_, PhysReg);

    // Build per-block BorderConstraints for SpillPlacement Hopfield network.
    SmallVector<bool, 16> UseBlockAllOK;
    UseBlockAllOK.reserve(UseBlocks.size());

    for (const BlockUseInfo &BI : UseBlocks) {
      bool CursorNoIntf = false;
      SlotIndex CursorFirst, CursorLast;
      if (ICache_) {
        IntfCursor.moveToBlock(BI.Number);
        if (!IntfCursor.hasInterference()) {
          CursorNoIntf = true;
        } else {
          CursorFirst = IntfCursor.first();
          CursorLast = IntfCursor.last();
        }
      }
      // Compute FirstSplitPoint (after PHIs) and LastSplitPoint (before first terminator).
      auto *MBB = const_cast<MachineBasicBlock *>(BI.MBB);
      auto FirstIt = MBB->SkipPHIsLabelsAndDebug(MBB->begin());
      SlotIndex FirstSplitPt = (FirstIt != MBB->end())
                                   ? LIS_.getInstructionIndex(*FirstIt).getBaseIndex()
                                   : BI.End;
      auto LastIt = MBB->getFirstTerminator();
      SlotIndex LastSplitPt = (LastIt != MBB->end())
                                  ? LIS_.getInstructionIndex(*LastIt).getBaseIndex()
                                  : BI.End;

      bool BoundaryEntryFree =
          CursorNoIntf || !BI.LiveIn ||
          (CursorFirst.isValid() && CursorFirst >= FirstSplitPt.getRegSlot()) ||
          isPhysRegFreeInRange(PhysReg, BI.Start, FirstSplitPt.getRegSlot());
      bool EntryOK =
          CursorNoIntf || !BI.LiveIn ||
          (CursorFirst.isValid() && CursorFirst >= BI.FirstInstr.getDeadSlot()) ||
          isPhysRegFreeInRange(PhysReg, BI.Start, BI.FirstInstr.getDeadSlot());
      bool BoundaryExitFree =
          CursorNoIntf || !BI.LiveOut ||
          (CursorLast.isValid() && CursorLast <= LastSplitPt) ||
          isPhysRegFreeInRange(PhysReg, LastSplitPt, BI.End);
      bool ExitOK =
          CursorNoIntf || !BI.LiveOut ||
          (CursorLast.isValid() && CursorLast <= BI.LastInstr.getBaseIndex()) ||
          isPhysRegFreeInRange(PhysReg, BI.LastInstr.getBaseIndex(), BI.End);
      bool AllOK = CursorNoIntf || isPhysRegFreeInRange(PhysReg, BI.Start, BI.End);
      UseBlockAllOK.push_back(AllOK);

      SpillPlacement::BlockConstraint BC;
      BC.Number = BI.Number;
      BC.Entry = SpillPlacement::DontCare;
      BC.Exit = SpillPlacement::DontCare;
      BC.ChangesValue = !AllOK || BI.HasDef;

      if (BI.LiveIn) {
        if (!BoundaryEntryFree) {
          BC.Entry = SpillPlacement::MustSpill;
        } else if (!EntryOK) {
          BC.Entry = SpillPlacement::PrefSpill;
        } else if (BI.FirstIsUse) {
          BC.Entry = SpillPlacement::PrefReg;
        } else {
          BC.Entry = SpillPlacement::PrefSpill;
        }
      }
      if (BI.LiveOut) {
        if (!BoundaryExitFree) {
          BC.Exit = SpillPlacement::MustSpill;
        } else if (!ExitOK) {
          BC.Exit = SpillPlacement::PrefSpill;
        } else {
          BC.Exit = SpillPlacement::PrefReg;
        }
      }
      if (BC.Entry != SpillPlacement::DontCare ||
          BC.Exit != SpillPlacement::DontCare) {
        Constraints.push_back(BC);
      }
    }

    SmallVector<bool, 16> ThroughAllOK;
    ThroughAllOK.reserve(ThroughBlocks.size());
    for (const MachineBasicBlock *TMBB : ThroughBlocks) {
      SlotIndex TStart = LIS_.getMBBStartIdx(TMBB);
      SlotIndex TEnd = LIS_.getMBBEndIdx(TMBB);
      unsigned Num = static_cast<unsigned>(TMBB->getNumber());
      bool AllOK = isPhysRegFreeInRange(PhysReg, TStart, TEnd);
      ThroughAllOK.push_back(AllOK);
      if (AllOK) {
        ActiveLinks.push_back(Num);
      } else {
        auto *MBB = const_cast<MachineBasicBlock *>(TMBB);
        auto FirstIt = MBB->SkipPHIsLabelsAndDebug(MBB->begin());
        SlotIndex FirstSplitPt = (FirstIt != MBB->end())
                                     ? LIS_.getInstructionIndex(*FirstIt).getBaseIndex()
                                     : TEnd;
        auto LastIt = MBB->getFirstTerminator();
        SlotIndex LastSplitPt = (LastIt != MBB->end())
                                    ? LIS_.getInstructionIndex(*LastIt).getBaseIndex()
                                    : TEnd;
        bool BEntryFree = isPhysRegFreeInRange(PhysReg, TStart, FirstSplitPt.getRegSlot());
        bool BExitFree = isPhysRegFreeInRange(PhysReg, LastSplitPt, TEnd);
        SpillPlacement::BlockConstraint BC;
        BC.Number = Num;
        BC.Entry = BEntryFree ? SpillPlacement::PrefSpill : SpillPlacement::MustSpill;
        BC.Exit = BExitFree ? SpillPlacement::PrefSpill : SpillPlacement::MustSpill;
        BC.ChangesValue = true;
        Constraints.push_back(BC);
      }
    }

    SpillPlacer.prepare(LiveBundles);
    SpillPlacer.addConstraints(Constraints);
    SpillPlacer.addLinks(ActiveLinks);
    SpillPlacer.scanActiveBundles();
    SpillPlacer.iterate();
    // SpillPlacement::finish() returns true only when ALL active bundles are
    // assigned to registers (perfect); a normal region split has finish()==false
    // with LiveBundles.any()==true.
    SpillPlacer.finish();
    if (!LiveBundles.any()) continue;

    // Evaluate total split cost for this candidate's LiveBundles, matching
    // LLVM 15 RAGreedy::calcGlobalSplitCost (libGLES_mali.so @ 0x2800cc0).
    uint64_t Cost = 0;
    bool AnyIn = false;
    bool AnyOut = false;

    for (size_t i = 0; i < UseBlocks.size(); ++i) {
      const BlockUseInfo &BI = UseBlocks[i];
      const bool In =
          BI.LiveIn && LiveBundles.test(Bundles.getBundle(BI.Number, false));
      const bool Out =
          BI.LiveOut && LiveBundles.test(Bundles.getBundle(BI.Number, true));
      if (In || Out) AnyIn = true;
      if (!In || !Out || !UseBlockAllOK[i]) AnyOut = true;

      if (In && Out) {
        if (!UseBlockAllOK[i]) {
          // Mid-block exit + re-entry copy.
          Cost += (IsRemat ? BI.Freq : 2u * BI.Freq);
        }
      } else if (In && !Out) {
        bool PrefixCoversAll =
            isPhysRegFreeInRange(PhysReg, BI.Start, BI.LastInstr.getDeadSlot());
        bool NeedsLeave = BI.LiveOut || !PrefixCoversAll;
        if (NeedsLeave && !IsRemat) {
          Cost += BI.Freq;
        }
        if (!PrefixCoversAll) {
          // Remaining use(s) after interference must reload/remat from CompReg.
          Cost += BI.Freq;
        }
      } else if (!In && Out) {
        bool SuffixCoversAll =
            isPhysRegFreeInRange(PhysReg, BI.FirstInstr.getBaseIndex(), BI.End);
        if (BI.LiveIn) {
          // Enter InReg from CompReg; if interference precedes the suffix,
          // earlier use(s) in this block also remain on CompReg (+1x Freq).
          Cost += SuffixCoversAll ? BI.Freq : 2u * BI.Freq;
        } else if (!SuffixCoversAll) {
          // Def before interference must spill (unless remat) + re-enter InReg.
          Cost += (IsRemat ? BI.Freq : 2u * BI.Freq);
        }
      } else {
        // !In && !Out: block stays in complement interval.
        if (BI.HasUse) Cost += BI.Freq;
        if (!IsRemat && BI.HasDef && BI.LiveOut) Cost += BI.Freq;
      }
    }

    for (size_t i = 0; i < ThroughBlocks.size(); ++i) {
      const MachineBasicBlock *TMBB = ThroughBlocks[i];
      unsigned Num = static_cast<unsigned>(TMBB->getNumber());
      bool In = LiveBundles.test(Bundles.getBundle(Num, false));
      bool Out = LiveBundles.test(Bundles.getBundle(Num, true));
      uint64_t F = MBFI_.getBlockFreq(TMBB).getFrequency();
      uint64_t Freq = F ? F : 1u;
      if (!In && Out) {
        Cost += Freq;
      } else if (In && !Out) {
        if (!IsRemat) Cost += Freq;
      } else if (In && Out && !ThroughAllOK[i]) {
        Cost += (IsRemat ? Freq : 2u * Freq);
      }
    }

    if (!AnyIn || !AnyOut) continue;
    if (Cost < BestCost) {
      BestCost = Cost;
      BestPhys = PhysReg;
      BestBundles = LiveBundles;
    }
  }

  if (!BestPhys.isValid()) return false;
  Plan.PhysReg = BestPhys;
  Plan.LiveBundles = std::move(BestBundles);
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
    const RematRegionPlan &Plan,
    SmallVectorImpl<bool> &OutIsSingleUse) {
  OutIsSingleUse.clear();
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isSingleVNI() || !Plan.AnchorMBB) return false;
  if (!LRE.anyRematerializable()) return false;

  Register OrigReg = CurLI->reg();
  VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
  MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
  if (!DefMI) return false;

  // Partition uses into InRegion and per-MBB OutUse groups (in program order).
  SmallVector<MachineInstr *, 8> InUses;
  SmallVector<MachineBasicBlock *, 8> OutMBBOrder;
  std::unordered_map<MachineBasicBlock *, SmallVector<MachineInstr *, 4>> OutByMBB;
  MachineInstr *AnchorFirstUse = nullptr;

  for (MachineBasicBlock &MBB : MF_) {
    SmallVector<MachineInstr *, 4> MBBUses;
    collectUsesInMBB(MBB, OrigReg, MBBUses);
    if (MBBUses.empty()) continue;
    if (Plan.InRegion.count(&MBB)) {
      if (&MBB == Plan.AnchorMBB) {
        AnchorFirstUse = MBBUses.front();
      }
      InUses.append(MBBUses.begin(), MBBUses.end());
    } else {
      OutMBBOrder.push_back(&MBB);
      OutByMBB[&MBB] = std::move(MBBUses);
    }
  }
  if (InUses.empty()) return false;
  if (Plan.KeepOrigDef && OutMBBOrder.empty()) return false;
  if (!Plan.KeepOrigDef && !AnchorFirstUse) return false;

  // Verify every needed rematerialization point BEFORE mutating IR.
  LiveRangeEdit::Remat AnchorRM(VNI);
  AnchorRM.OrigMI = DefMI;
  if (!Plan.KeepOrigDef) {
    SlotIndex AnchorIdx = LIS_.getInstructionIndex(*AnchorFirstUse).getRegSlot(false);
    if (!LRE.canRematerializeAt(AnchorRM, VNI, AnchorIdx, /*cheapAsAMove=*/false)) {
      return false;
    }
  }

  SmallVector<LiveRangeEdit::Remat, 8> OutRemats;
  OutRemats.reserve(OutMBBOrder.size());
  for (MachineBasicBlock *OMBB : OutMBBOrder) {
    MachineInstr *FirstUseMI = OutByMBB[OMBB].front();
    SlotIndex UseIdx = LIS_.getInstructionIndex(*FirstUseMI).getRegSlot(false);
    LiveRangeEdit::Remat RM(VNI);
    RM.OrigMI = DefMI;
    if (!LRE.canRematerializeAt(RM, VNI, UseIdx, /*cheapAsAMove=*/false)) {
      return false;
    }
    OutRemats.push_back(RM);
  }

  // 1. Materialize IntvIn for InRegion.
  Register IntvIn = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));
  OutIsSingleUse.push_back(false);
  if (Plan.KeepOrigDef) {
    rewriteOperandsOnInstr(*DefMI, OrigReg, IntvIn);
  } else {
    LRE.rematerializeAt(*Plan.AnchorMBB, AnchorFirstUse->getIterator(), IntvIn,
                        AnchorRM, TRI_, /*Late=*/false);
  }
  for (MachineInstr *UseMI : InUses) {
    rewriteOperandsOnInstr(*UseMI, OrigReg, IntvIn);
  }

  // 2. Materialize one remat per out-of-region MBB (inserted before its first use).
  for (size_t i = 0; i < OutMBBOrder.size(); ++i) {
    MachineBasicBlock *OMBB = OutMBBOrder[i];
    auto &MBBUses = OutByMBB[OMBB];
    Register RematReg = MRI_.createVirtualRegister(MRI_.getRegClass(OrigReg));
    OutIsSingleUse.push_back(MBBUses.size() == 1);
    LRE.rematerializeAt(*OMBB, MBBUses.front()->getIterator(), RematReg,
                        OutRemats[i], TRI_, /*Late=*/false);
    for (MachineInstr *UseMI : MBBUses) {
      rewriteOperandsOnInstr(*UseMI, OrigReg, RematReg);
    }
    recomputeInterval(LIS_, RematReg);
  }

  recomputeInterval(LIS_, IntvIn);

  // If we did not keep DefMI, erase the now-dead original def.
  if (!Plan.KeepOrigDef && MRI_.use_nodbg_empty(OrigReg)) {
    eraseDeadDefMI(DefMI, LIS_);
  }

  LRE.calculateRegClassAndHint(MF_, VRAI_);

  if (MRI_.reg_nodbg_empty(OrigReg)) {
    const_cast<LiveInterval *>(CurLI)->clear();
  }
  return true;
}

bool ValhallSplitEditor::splitLocalRematCluster(
    LiveRangeEdit &LRE,
    const LocalRematClusterPlan &Plan,
    SmallVectorImpl<bool> &OutIsSingleUse) {
  OutIsSingleUse.clear();
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isSingleVNI() || !SA_.isInOneMBB()) return false;
  if (!LRE.anyRematerializable()) return false;

  ArrayRef<MachineInstr *> Uses = SA_.getLocalUseInstrs();
  const unsigned NumUses = Uses.size();
  if (NumUses < 2 || Plan.EndUseIdx >= NumUses || Plan.StartUseIdx > Plan.EndUseIdx) {
    return false;
  }
  if (Plan.KeepOrigDef && Plan.EndUseIdx + 1 >= NumUses) return false;
  if (!Plan.KeepOrigDef && Plan.StartUseIdx == Plan.EndUseIdx) return false;

  Register OrigReg = CurLI->reg();
  VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
  MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
  if (!DefMI) return false;
  MachineBasicBlock *MBB = DefMI->getParent();
  if (!MBB) return false;

  // Verify remat legality at cluster start (if !KeepOrigDef) and post-cluster
  // tail (if EndUseIdx + 1 < NumUses) BEFORE mutating IR.
  LiveRangeEdit::Remat ClusterRM(VNI);
  ClusterRM.OrigMI = DefMI;
  if (!Plan.KeepOrigDef) {
    SlotIndex Idx = LIS_.getInstructionIndex(*Uses[Plan.StartUseIdx]).getRegSlot(false);
    if (!LRE.canRematerializeAt(ClusterRM, VNI, Idx, /*cheapAsAMove=*/false)) {
      return false;
    }
  }

  const bool HasPost = (Plan.EndUseIdx + 1 < NumUses);
  LiveRangeEdit::Remat PostRM(VNI);
  PostRM.OrigMI = DefMI;
  if (HasPost) {
    SlotIndex Idx = LIS_.getInstructionIndex(*Uses[Plan.EndUseIdx + 1]).getRegSlot(false);
    if (!LRE.canRematerializeAt(PostRM, VNI, Idx, /*cheapAsAMove=*/false)) {
      return false;
    }
  }

  const bool HasPre = (!Plan.KeepOrigDef && Plan.StartUseIdx > 0);
  const TargetRegisterClass *RC = MRI_.getRegClass(OrigReg);

  // 1. Cluster interval [StartUseIdx..EndUseIdx].
  Register IntvCluster = MRI_.createVirtualRegister(RC);
  OutIsSingleUse.push_back(false);
  if (Plan.KeepOrigDef) {
    rewriteOperandsOnInstr(*DefMI, OrigReg, IntvCluster);
  } else {
    LRE.rematerializeAt(*MBB, Uses[Plan.StartUseIdx]->getIterator(), IntvCluster,
                        ClusterRM, TRI_, /*Late=*/false);
  }
  for (unsigned i = Plan.StartUseIdx; i <= Plan.EndUseIdx; ++i) {
    rewriteOperandsOnInstr(*Uses[i], OrigReg, IntvCluster);
  }

  // 2. Pre-cluster uses [0..StartUseIdx-1] (kept on original DefMI).
  Register IntvPre;
  if (HasPre) {
    IntvPre = MRI_.createVirtualRegister(RC);
    OutIsSingleUse.push_back(Plan.StartUseIdx == 1);
    rewriteOperandsOnInstr(*DefMI, OrigReg, IntvPre);
    for (unsigned i = 0; i < Plan.StartUseIdx; ++i) {
      rewriteOperandsOnInstr(*Uses[i], OrigReg, IntvPre);
    }
  }

  // 3. Post-cluster uses [EndUseIdx+1..NumUses-1] (single remat before first tail use).
  Register IntvPost;
  if (HasPost) {
    const unsigned TailCount = NumUses - (Plan.EndUseIdx + 1);
    IntvPost = MRI_.createVirtualRegister(RC);
    OutIsSingleUse.push_back(TailCount == 1);
    LRE.rematerializeAt(*MBB, Uses[Plan.EndUseIdx + 1]->getIterator(), IntvPost,
                        PostRM, TRI_, /*Late=*/false);
    for (unsigned i = Plan.EndUseIdx + 1; i < NumUses; ++i) {
      rewriteOperandsOnInstr(*Uses[i], OrigReg, IntvPost);
    }
  }

  recomputeInterval(LIS_, IntvCluster);
  if (IntvPre.isValid()) recomputeInterval(LIS_, IntvPre);
  if (IntvPost.isValid()) recomputeInterval(LIS_, IntvPost);

  if (!Plan.KeepOrigDef && !HasPre && MRI_.use_nodbg_empty(OrigReg)) {
    eraseDeadDefMI(DefMI, LIS_);
  }

  LRE.calculateRegClassAndHint(MF_, VRAI_);

  if (MRI_.reg_nodbg_empty(OrigReg)) {
    const_cast<LiveInterval *>(CurLI)->clear();
  }
  return true;
}

bool ValhallSplitEditor::splitMultiMBBSubBlockRematCluster(
    LiveRangeEdit &LRE,
    const LocalRematClusterPlan &Plan,
    SmallVectorImpl<bool> &OutIsSingleUse) {
  OutIsSingleUse.clear();
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isSingleVNI() || SA_.isInOneMBB() || !Plan.TargetMBB) {
    return false;
  }
  if (!LRE.anyRematerializable()) return false;

  Register OrigReg = CurLI->reg();
  VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
  MachineInstr *DefMI = LIS_.getInstructionFromIndex(VNI->def);
  if (!DefMI) return false;

  SmallVector<MachineInstr *, 16> TargetUses;
  collectUsesInMBB(*Plan.TargetMBB, OrigReg, TargetUses);
  const unsigned NumTargetUses = TargetUses.size();
  if (NumTargetUses < 2 || Plan.EndUseIdx >= NumTargetUses ||
      Plan.StartUseIdx >= Plan.EndUseIdx) {
    return false;
  }

  LiveRangeEdit::Remat ClusterRM(VNI);
  ClusterRM.OrigMI = DefMI;
  SlotIndex ClusterIdx =
      LIS_.getInstructionIndex(*TargetUses[Plan.StartUseIdx]).getRegSlot(false);
  if (!LRE.canRematerializeAt(ClusterRM, VNI, ClusterIdx, /*cheapAsAMove=*/false)) {
    return false;
  }

  // Collect all remaining uses (outside [StartUseIdx..EndUseIdx] in TargetMBB
  // plus all uses in other MBBs) before mutating IR.
  SmallPtrSet<MachineInstr *, 16> ClusterSet;
  for (unsigned i = Plan.StartUseIdx; i <= Plan.EndUseIdx; ++i) {
    ClusterSet.insert(TargetUses[i]);
  }
  SmallVector<MachineInstr *, 16> RemUses;
  for (MachineInstr &UseMI : MRI_.use_nodbg_instructions(OrigReg)) {
    if (!ClusterSet.count(&UseMI)) {
      RemUses.push_back(&UseMI);
    }
  }

  const TargetRegisterClass *RC = MRI_.getRegClass(OrigReg);

  // If Plan.KeepOrigDef and there is a subsequent use in TargetMBB (which
  // dominates all remaining uses since TargetMBB == DefMBB), keep DefMI on
  // IntvCluster and rematerialize IntvRem at TargetUses[EndUseIdx + 1].
  bool RematRemInTarget = false;
  LiveRangeEdit::Remat RemRM(VNI);
  RemRM.OrigMI = DefMI;
  if (Plan.KeepOrigDef && !RemUses.empty() && Plan.EndUseIdx + 1 < NumTargetUses) {
    SlotIndex RemIdx =
        LIS_.getInstructionIndex(*TargetUses[Plan.EndUseIdx + 1]).getRegSlot(false);
    if (LRE.canRematerializeAt(RemRM, VNI, RemIdx, /*cheapAsAMove=*/false)) {
      RematRemInTarget = true;
    }
  }

  // 1. Materialize IntvCluster.
  Register IntvCluster = MRI_.createVirtualRegister(RC);
  OutIsSingleUse.push_back(false);
  if (RematRemInTarget) {
    // Rematerialize IntvRem first while DefMI still defines OrigReg, then move DefMI.
    Register IntvRem = MRI_.createVirtualRegister(RC);
    OutIsSingleUse.push_back(RemUses.size() == 1);
    LRE.rematerializeAt(*Plan.TargetMBB, TargetUses[Plan.EndUseIdx + 1]->getIterator(),
                        IntvRem, RemRM, TRI_, /*Late=*/false);
    rewriteOperandsOnInstr(*DefMI, OrigReg, IntvCluster);
    for (unsigned i = Plan.StartUseIdx; i <= Plan.EndUseIdx; ++i) {
      rewriteOperandsOnInstr(*TargetUses[i], OrigReg, IntvCluster);
    }
    for (MachineInstr *UseMI : RemUses) {
      rewriteOperandsOnInstr(*UseMI, OrigReg, IntvRem);
    }
    recomputeInterval(LIS_, IntvCluster);
    recomputeInterval(LIS_, IntvRem);
  } else {
    LRE.rematerializeAt(*Plan.TargetMBB, TargetUses[Plan.StartUseIdx]->getIterator(),
                        IntvCluster, ClusterRM, TRI_, /*Late=*/false);
    for (unsigned i = Plan.StartUseIdx; i <= Plan.EndUseIdx; ++i) {
      rewriteOperandsOnInstr(*TargetUses[i], OrigReg, IntvCluster);
    }
    recomputeInterval(LIS_, IntvCluster);

    // 2. Keep original DefMI for all remaining uses on a shrunken IntvRem.
    if (!RemUses.empty()) {
      Register IntvRem = MRI_.createVirtualRegister(RC);
      OutIsSingleUse.push_back(RemUses.size() == 1);
      rewriteOperandsOnInstr(*DefMI, OrigReg, IntvRem);
      for (MachineInstr *UseMI : RemUses) {
        rewriteOperandsOnInstr(*UseMI, OrigReg, IntvRem);
      }
      recomputeInterval(LIS_, IntvRem);
    } else if (MRI_.use_nodbg_empty(OrigReg)) {
      eraseDeadDefMI(DefMI, LIS_);
    }
  }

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

bool ValhallSplitEditor::splitLocalRange(LiveRangeEdit &LRE,
                                         const LocalSplitPlan &Plan,
                                         Register &OutInnerReg) {
  OutInnerReg = Register();
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || !SA_.isInOneMBB()) return false;

  MachineBasicBlock *MBB = SA_.getLocalMBB();
  ArrayRef<MachineInstr *> Instrs = SA_.getLocalInstrs();
  if (!MBB || Instrs.size() <= 2) return false;
  if (Plan.BestBefore >= Plan.BestAfter || Plan.BestAfter >= Instrs.size()) {
    return false;
  }

  MachineInstr *FirstMI = Instrs[Plan.BestBefore];
  MachineInstr *LastMI = Instrs[Plan.BestAfter];
  if (!FirstMI || !LastMI) return false;

  // Check exact liveness across the entry/exit boundaries BEFORE mutating IR.
  const SlotIndex EnterIdx = LIS_.getInstructionIndex(*FirstMI);
  const SlotIndex LeaveIdx = LIS_.getInstructionIndex(*LastMI);
  const bool NeedEnterCopy =
      CurLI->liveAt(EnterIdx.getBaseIndex()) && !FirstMI->isPHI();
  const bool NeedLeaveCopy =
      CurLI->liveAt(LeaveIdx.getDeadSlot()) && !LastMI->isTerminator();

  const Register OrigReg = CurLI->reg();
  const TargetRegisterClass *RC = MRI_.getRegClass(OrigReg);

  // Compute live lane masks at entry/exit BEFORE mutating IR, mirroring
  // LLVM 15 SplitEditor::buildCopy with TracksSubRegLiveness.
  const LaneBitmask EnterLiveMask =
      NeedEnterCopy ? computeLiveMaskAt(CurLI, RC, TRI_, EnterIdx.getBaseIndex())
                    : LaneBitmask::getNone();
  const LaneBitmask LeaveLiveMask =
      NeedLeaveCopy ? computeLiveMaskAt(CurLI, RC, TRI_, LeaveIdx.getDeadSlot())
                    : LaneBitmask::getNone();

  // Check if the entering value can be trivially rematerialized at FirstMI
  // instead of emitting InnerReg = COPY CompReg (mirrors LLVM 15
  // SplitEditor::enterIntvBefore -> rematValue).
  bool CanRematEnter = false;
  llvm::Optional<LiveRangeEdit::Remat> EnterRM;
  MachineInstr *OrigDefMI = nullptr;
  if (NeedEnterCopy && SA_.isSingleVNI()) {
    VNInfo *VNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
    OrigDefMI = VNI ? LIS_.getInstructionFromIndex(VNI->def) : nullptr;
    // Trace through full-register COPY split chains (matching LLVM 15
    // SplitEditor / InlineSpiller::traceSiblingValue) to find the root
    // trivially rematerializable definition.
    MachineInstr *RematDefMI = OrigDefMI;
    for (unsigned Depth = 0; Depth < 8 && RematDefMI && RematDefMI->isCopy(); ++Depth) {
      if (RematDefMI->getOperand(0).getSubReg() != 0 ||
          RematDefMI->getOperand(1).getSubReg() != 0) {
        RematDefMI = nullptr;
        break;
      }
      Register SrcR = RematDefMI->getOperand(1).getReg();
      if (!SrcR.isVirtual()) {
        RematDefMI = nullptr;
        break;
      }
      RematDefMI = MRI_.getUniqueVRegDef(SrcR);
    }
    // Note: LLVM 15 SplitEditor::enterIntvBefore only rematerializes when
    // cheapAsAMove=true (not LD_PKA_* loads); InlineSpiller handles load remat
    // when CompReg spills. Keep cheapAsAMove=true here to match Oracle.
    if (RematDefMI && RematDefMI == OrigDefMI &&
        TII_.isTriviallyReMaterializable(*RematDefMI) &&
        LRE.anyRematerializable()) {
      EnterRM.emplace(VNI);
      EnterRM->OrigMI = RematDefMI;
      if (LRE.canRematerializeAt(*EnterRM, VNI, EnterIdx.getRegSlot(false),
                                 /*cheapAsAMove=*/true)) {
        CanRematEnter = true;
      }
    }
  }

  // RegIdx 0 = complement interval, RegIdx 1 = inner split interval.
  // Use LRE.createFrom(OrigReg) so VirtRegMap records split provenance for
  // InlineSpiller::traceSiblingValue rematerialization across COPY chains.
  const Register CompReg = LRE.createFrom(OrigReg);
  const Register InnerReg = LRE.createFrom(OrigReg);

  // Emit LeaveCopy BEFORE rewriting OrigReg -> CompReg so that OrigDef (before
  // the inner interval) is prepended to the head of CompReg's MRI def list
  // (valno 0), matching upstream SplitEditor::finish -> splitSeparateComponents
  // component ordering: [CompReg=BEFORE, InnerReg=INNER, SplitReg=AFTER].
  if (NeedLeaveCopy) {
    emitCoveringCopy(*MBB, std::next(LastMI->getIterator()), LastMI->getDebugLoc(),
                     CompReg, InnerReg, RC, LeaveLiveMask, TRI_, TII_, MRI_, LIS_);
  }

  for (unsigned k = 0; k < Instrs.size(); ++k) {
    if (k >= Plan.BestBefore && k <= Plan.BestAfter) {
      rewriteOperandsOnInstr(*Instrs[k], OrigReg, InnerReg);
    } else {
      rewriteOperandsOnInstr(*Instrs[k], OrigReg, CompReg);
    }
  }

  if (NeedEnterCopy) {
    if (CanRematEnter) {
      LRE.rematerializeAt(*MBB, FirstMI->getIterator(), InnerReg, *EnterRM, TRI_,
                          /*Late=*/false);
    } else {
      emitCoveringCopy(*MBB, FirstMI->getIterator(), FirstMI->getDebugLoc(),
                       InnerReg, CompReg, RC, EnterLiveMask, TRI_, TII_, MRI_, LIS_);
    }
  }

  if (CanRematEnter && OrigDefMI && MRI_.use_nodbg_empty(CompReg)) {
    eraseDeadDefMI(OrigDefMI, LIS_);
  }
  if (!MRI_.reg_nodbg_empty(CompReg)) {
    recomputeInterval(LIS_, CompReg);
    // Split any disconnected components in the complement interval (mirrors
    // SplitEditor::finish -> LiveIntervals::splitSeparateComponents in libLLVM-15).
    SmallVector<LiveInterval *, 4> SplitLIs;
    LIS_.splitSeparateComponents(LIS_.getInterval(CompReg), SplitLIs);
    for (LiveInterval *SLI : SplitLIs) {
      VRM_.setIsSplitFromReg(SLI->reg(), VRM_.getOriginal(OrigReg));
    }
  }
  if (!MRI_.reg_nodbg_empty(InnerReg)) {
    recomputeInterval(LIS_, InnerReg);
  }

  LRE.calculateRegClassAndHint(MF_, VRAI_);

  // Keep OrigLI intact in LiveIntervals (matching upstream SplitEditor::finish)
  // so InlineSpiller::traceSiblingValue and HoistSpillHelper can query
  // OrigLI.getVNInfoAt() for rematerialization across COPY split chains.
  OutInnerReg = InnerReg;
  return true;
}

bool ValhallSplitEditor::splitRegionBundles(
    LiveRangeEdit &LRE,
    const RegionSplitPlan &Plan,
    const EdgeBundles &Bundles,
    DenseSet<Register> *OutCompRegs) {
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || CurLI->empty() || !Plan.LiveBundles.any()) return false;

  const Register OrigReg = CurLI->reg();
  const Register CompReg = LRE.createFrom(OrigReg);
  const Register InReg = LRE.createFrom(OrigReg);
  const Register RootOrig = VRM_.getOriginal(OrigReg);

  // Mirror LLVM 15 SplitEditor::enterIntvBefore / rematValue: if OrigReg is a
  // single-VNI interval whose root definition (tracing through full-reg COPY
  // split chains) is trivially rematerializable, rematerialize directly into
  // InReg instead of copying from CompReg, and prune dead LeaveCopies.
  VNInfo *OrigVNI = nullptr;
  MachineInstr *OrigDefMI = nullptr;
  MachineInstr *RematDefMI = nullptr;
  if (SA_.isSingleVNI()) {
    OrigVNI = const_cast<LiveInterval *>(CurLI)->getValNumInfo(0);
    OrigDefMI = OrigVNI ? LIS_.getInstructionFromIndex(OrigVNI->def) : nullptr;
    MachineInstr *CurDef = OrigDefMI;
    for (unsigned Depth = 0; Depth < 8 && CurDef && CurDef->isCopy(); ++Depth) {
      if (CurDef->getOperand(0).getSubReg() != 0 ||
          CurDef->getOperand(1).getSubReg() != 0) {
        CurDef = nullptr;
        break;
      }
      Register SrcR = CurDef->getOperand(1).getReg();
      if (!SrcR.isVirtual()) {
        CurDef = nullptr;
        break;
      }
      CurDef = MRI_.getUniqueVRegDef(SrcR);
    }
    if (CurDef && TII_.isTriviallyReMaterializable(*CurDef)) {
      RematDefMI = CurDef;
    }
  }

  const TargetRegisterClass *RC = MRI_.getRegClass(OrigReg);
  const bool HasDirectRemat =
      (RematDefMI && RematDefMI == OrigDefMI && LRE.anyRematerializable());
  bool DidRematEnter = false;
  auto emitEnter = [&](MachineBasicBlock &MBB, MachineBasicBlock::iterator Pt,
                       const DebugLoc &DL, SlotIndex EnterSlot) {
    if (HasDirectRemat && OrigVNI && EnterSlot.isValid()) {
      LiveRangeEdit::Remat RM(OrigVNI);
      RM.OrigMI = RematDefMI;
      if (LRE.canRematerializeAt(RM, OrigVNI, EnterSlot,
                                 /*cheapAsAMove=*/false)) {
        LRE.rematerializeAt(MBB, Pt, InReg, RM, TRI_, /*Late=*/false);
        DidRematEnter = true;
        return;
      }
    }
    const LaneBitmask LiveMask = computeLiveMaskAt(CurLI, RC, TRI_, EnterSlot);
    emitCoveringCopy(MBB, Pt, DL, InReg, CompReg, RC, LiveMask, TRI_, TII_,
                     MRI_, LIS_);
  };

  SmallVector<MachineInstr *, 8> LeaveCopies;
  auto emitLeave = [&](MachineBasicBlock &MBB, MachineBasicBlock::iterator Pt,
                       const DebugLoc &DL, SlotIndex LeaveSlot) -> MachineInstr * {
    const LaneBitmask LiveMask = computeLiveMaskAt(CurLI, RC, TRI_, LeaveSlot);
    return emitCoveringCopy(MBB, Pt, DL, CompReg, InReg, RC, LiveMask, TRI_,
                            TII_, MRI_, LIS_, &LeaveCopies);
  };

  // Resolve leaveIntvBefore(FirstIntf) / leaveIntvAtTop inside MBB.
  auto resolveLeavePt = [&](MachineBasicBlock &MBB, SlotIndex FirstIntf,
                            DebugLoc &OutDL) -> MachineBasicBlock::iterator {
    OutDL = DebugLoc();
    if (FirstIntf.isValid()) {
      if (MachineInstr *IntfMI = LIS_.getInstructionFromIndex(FirstIntf)) {
        if (IntfMI->getParent() == &MBB && !IntfMI->isPHI()) {
          OutDL = IntfMI->getDebugLoc();
          return IntfMI->getIterator();
        }
      }
      // Interference starts at block entry (live-in) -> leaveIntvAtTop.
      return MBB.SkipPHIsLabelsAndDebug(MBB.begin());
    }
    return MBB.getFirstTerminator();
  };

  // Resolve enterIntvAfter(LastIntf) / enterIntvAtEnd inside MBB.
  auto resolveEnterPt = [&](MachineBasicBlock &MBB, SlotIndex LastIntf,
                            DebugLoc &OutDL) -> MachineBasicBlock::iterator {
    OutDL = DebugLoc();
    auto TermPt = MBB.getFirstTerminator();
    if (LastIntf.isValid()) {
      if (MachineInstr *IntfMI = LIS_.getInstructionFromIndex(LastIntf)) {
        if (IntfMI->getParent() == &MBB && !IntfMI->isTerminator()) {
          OutDL = IntfMI->getDebugLoc();
          auto AfterPt = std::next(IntfMI->getIterator());
          if (TermPt != MBB.end() && AfterPt != MBB.end() &&
              LIS_.getInstructionIndex(*AfterPt) >
                  LIS_.getInstructionIndex(*TermPt)) {
            return TermPt;
          }
          return AfterPt;
        }
      }
    }
    return TermPt;
  };

  for (MachineBasicBlock &MBB : MF_) {
    const SlotIndex MBBStart = LIS_.getMBBStartIdx(&MBB);
    const SlotIndex MBBEnd = LIS_.getMBBEndIdx(&MBB);
    if (!CurLI->overlaps(MBBStart, MBBEnd)) continue;

    const unsigned Num = static_cast<unsigned>(MBB.getNumber());
    const bool LiveIn = CurLI->liveAt(MBBStart);
    const bool LiveOut = CurLI->liveAt(MBBEnd.getPrevIndex());
    const bool In = LiveIn && Plan.LiveBundles.test(Bundles.getBundle(Num, false));
    const bool Out = LiveOut && Plan.LiveBundles.test(Bundles.getBundle(Num, true));

    SmallVector<MachineInstr *, 16> MBBInstrs;
    for (MachineInstr &MI : MBB) {
      if (MI.isDebugInstr()) continue;
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && MO.getReg() == OrigReg) {
          MBBInstrs.push_back(&MI);
          break;
        }
      }
    }

    if (MBBInstrs.empty()) {
      // Live-through block with no uses/defs (LLVM 15 SplitEditor::splitLiveThroughBlock).
      if (In && Out) {
        if (!SA_.isPhysRegFreeInRange(Plan.PhysReg, MBBStart, MBBEnd)) {
          SlotIndex FirstIntf =
              SA_.findFirstInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
          SlotIndex LastIntf =
              SA_.findLastInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
          DebugLoc LeaveDL, EnterDL;
          auto LeavePt = resolveLeavePt(MBB, FirstIntf, LeaveDL);
          SlotIndex LeaveSlot =
              (LeavePt != MBB.end())
                  ? LIS_.getInstructionIndex(*LeavePt).getBaseIndex()
                  : MBBEnd.getPrevSlot();
          MachineInstr *LastLeaveMI = emitLeave(MBB, LeavePt, LeaveDL, LeaveSlot);

          auto EnterPt = resolveEnterPt(MBB, LastIntf, EnterDL);
          if (LastLeaveMI && EnterPt != MBB.end() &&
              LIS_.getInstructionIndex(*EnterPt) <=
                  LIS_.getInstructionIndex(*LastLeaveMI)) {
            EnterPt = std::next(LastLeaveMI->getIterator());
          }
          SlotIndex EnterSlot =
              (EnterPt != MBB.end())
                  ? LIS_.getInstructionIndex(*EnterPt).getRegSlot(false)
                  : MBBEnd.getPrevSlot();
          emitEnter(MBB, EnterPt, EnterDL, EnterSlot);
        }
      } else if (In && !Out) {
        SlotIndex FirstIntf =
            SA_.findFirstInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
        DebugLoc LeaveDL;
        auto LeavePt = resolveLeavePt(MBB, FirstIntf, LeaveDL);
        SlotIndex LeaveSlot =
            (LeavePt != MBB.end())
                ? LIS_.getInstructionIndex(*LeavePt).getBaseIndex()
                : MBBEnd.getPrevSlot();
        emitLeave(MBB, LeavePt, LeaveDL, LeaveSlot);
      } else if (!In && Out) {
        SlotIndex LastIntf =
            SA_.findLastInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
        DebugLoc EnterDL;
        auto EnterPt = resolveEnterPt(MBB, LastIntf, EnterDL);
        SlotIndex EnterSlot =
            (EnterPt != MBB.end())
                ? LIS_.getInstructionIndex(*EnterPt).getRegSlot(false)
                : MBBEnd.getPrevSlot();
        emitEnter(MBB, EnterPt, EnterDL, EnterSlot);
      }
      continue;
    }

    if (In && Out) {
      if (SA_.isPhysRegFreeInRange(Plan.PhysReg, MBBStart, MBBEnd)) {
        for (MachineInstr *MI : MBBInstrs) {
          rewriteOperandsOnInstr(*MI, OrigReg, InReg);
        }
      } else {
        // Mid-block interference: keep prefix in InReg, leave to CompReg before
        // FirstIntf, re-enter InReg after LastIntf for suffix.
        int PrefixEnd = -1;
        for (unsigned k = 0; k < MBBInstrs.size(); ++k) {
          SlotIndex Idx = LIS_.getInstructionIndex(*MBBInstrs[k]).getDeadSlot();
          if (SA_.isPhysRegFreeInRange(Plan.PhysReg, MBBStart, Idx)) {
            PrefixEnd = static_cast<int>(k);
          } else {
            break;
          }
        }
        int SuffixStart = static_cast<int>(MBBInstrs.size());
        for (int k = static_cast<int>(MBBInstrs.size()) - 1; k > PrefixEnd; --k) {
          SlotIndex Idx = LIS_.getInstructionIndex(*MBBInstrs[k]).getBaseIndex();
          if (SA_.isPhysRegFreeInRange(Plan.PhysReg, Idx, MBBEnd)) {
            SuffixStart = k;
          } else {
            break;
          }
        }

        for (int k = 0; k < static_cast<int>(MBBInstrs.size()); ++k) {
          Register Dst = (k <= PrefixEnd || k >= SuffixStart) ? InReg : CompReg;
          rewriteOperandsOnInstr(*MBBInstrs[k], OrigReg, Dst);
        }

        SlotIndex FirstIntf =
            SA_.findFirstInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
        SlotIndex LastIntf =
            SA_.findLastInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);

        DebugLoc LeaveDL;
        auto LeavePt = resolveLeavePt(MBB, FirstIntf, LeaveDL);
        if (PrefixEnd >= 0 && !MBBInstrs[PrefixEnd]->isTerminator()) {
          SlotIndex PrefixSlot =
              LIS_.getInstructionIndex(*MBBInstrs[PrefixEnd]).getDeadSlot();
          if (LeavePt == MBB.end() ||
              LIS_.getInstructionIndex(*LeavePt) <= PrefixSlot) {
            LeavePt = std::next(MBBInstrs[PrefixEnd]->getIterator());
            LeaveDL = MBBInstrs[PrefixEnd]->getDebugLoc();
          }
        }
        SlotIndex LeaveSlot =
            (LeavePt != MBB.end())
                ? LIS_.getInstructionIndex(*LeavePt).getBaseIndex()
                : MBBEnd.getPrevSlot();
        MachineInstr *LastLeaveMI = emitLeave(MBB, LeavePt, LeaveDL, LeaveSlot);

        DebugLoc EnterDL;
        MachineBasicBlock::iterator EnterPt = resolveEnterPt(MBB, LastIntf, EnterDL);
        if (SuffixStart < static_cast<int>(MBBInstrs.size()) &&
            !MBBInstrs[SuffixStart]->isPHI()) {
          SlotIndex SufSlot = LIS_.getInstructionIndex(*MBBInstrs[SuffixStart]);
          if (EnterPt == MBB.end() ||
              LIS_.getInstructionIndex(*EnterPt) > SufSlot) {
            EnterPt = MBBInstrs[SuffixStart]->getIterator();
            EnterDL = MBBInstrs[SuffixStart]->getDebugLoc();
          }
        }
        if (LastLeaveMI && EnterPt != MBB.end() &&
            LIS_.getInstructionIndex(*EnterPt) <=
                LIS_.getInstructionIndex(*LastLeaveMI)) {
          EnterPt = std::next(LastLeaveMI->getIterator());
        }
        SlotIndex EnterSlot =
            (EnterPt != MBB.end())
                ? LIS_.getInstructionIndex(*EnterPt).getRegSlot(false)
                : MBBEnd.getPrevSlot();
        emitEnter(MBB, EnterPt, EnterDL, EnterSlot);
      }
    } else if (In && !Out) {
      int PrefixEnd = -1;
      for (unsigned k = 0; k < MBBInstrs.size(); ++k) {
        SlotIndex Idx = LIS_.getInstructionIndex(*MBBInstrs[k]).getDeadSlot();
        if (SA_.isPhysRegFreeInRange(Plan.PhysReg, MBBStart, Idx)) {
          PrefixEnd = static_cast<int>(k);
        } else {
          break;
        }
      }
      for (int k = 0; k < static_cast<int>(MBBInstrs.size()); ++k) {
        rewriteOperandsOnInstr(*MBBInstrs[k], OrigReg,
                               (k <= PrefixEnd) ? InReg : CompReg);
      }
      // Mirror LLVM 15 SplitEditor::leaveIntvBefore(Intf.first()): leave InReg
      // right before the first interference on Plan.PhysReg in this block (rather
      // than immediately after PrefixEnd) so InReg stays live as long as possible
      // and CompReg does not start prematurely across unrelated high-pressure code.
      const bool NeedsLeave =
          LiveOut || (PrefixEnd + 1 < static_cast<int>(MBBInstrs.size()));
      if (NeedsLeave) {
        SlotIndex FirstIntf =
            SA_.findFirstInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
        DebugLoc LeaveDL;
        auto LeavePt = resolveLeavePt(MBB, FirstIntf, LeaveDL);
        if (PrefixEnd >= 0 && !MBBInstrs[PrefixEnd]->isTerminator()) {
          SlotIndex PrefixSlot =
              LIS_.getInstructionIndex(*MBBInstrs[PrefixEnd]).getDeadSlot();
          if (LeavePt == MBB.end() ||
              LIS_.getInstructionIndex(*LeavePt) <= PrefixSlot) {
            LeavePt = std::next(MBBInstrs[PrefixEnd]->getIterator());
            LeaveDL = MBBInstrs[PrefixEnd]->getDebugLoc();
          }
        }
        if (LeavePt != MBB.end()) {
          SlotIndex LeaveSlot = LIS_.getInstructionIndex(*LeavePt).getBaseIndex();
          emitLeave(MBB, LeavePt, LeaveDL, LeaveSlot);
        }
      }
    } else if (!In && Out) {
      int SuffixStart = static_cast<int>(MBBInstrs.size());
      for (int k = static_cast<int>(MBBInstrs.size()) - 1; k >= 0; --k) {
        SlotIndex Idx = LIS_.getInstructionIndex(*MBBInstrs[k]).getBaseIndex();
        if (SA_.isPhysRegFreeInRange(Plan.PhysReg, Idx, MBBEnd)) {
          SuffixStart = k;
        } else {
          break;
        }
      }
      for (int k = 0; k < static_cast<int>(MBBInstrs.size()); ++k) {
        rewriteOperandsOnInstr(*MBBInstrs[k], OrigReg,
                               (k >= SuffixStart) ? InReg : CompReg);
      }
      if (SuffixStart >= static_cast<int>(MBBInstrs.size())) {
        SlotIndex LastIntf =
            SA_.findLastInterferenceInRange(Plan.PhysReg, MBBStart, MBBEnd);
        DebugLoc EnterDL;
        auto EnterPt = resolveEnterPt(MBB, LastIntf, EnterDL);
        // Ensure EnterPt is strictly after the last OrigReg instruction in MBB.
        if (!MBBInstrs.empty() && !MBBInstrs.back()->isTerminator()) {
          SlotIndex LastUseSlot =
              LIS_.getInstructionIndex(*MBBInstrs.back()).getDeadSlot();
          if (EnterPt != MBB.end() &&
              LIS_.getInstructionIndex(*EnterPt) <= LastUseSlot) {
            EnterPt = std::next(MBBInstrs.back()->getIterator());
            EnterDL = MBBInstrs.back()->getDebugLoc();
          }
        }
        SlotIndex EnterSlot =
            (EnterPt != MBB.end())
                ? LIS_.getInstructionIndex(*EnterPt).getRegSlot(false)
                : MBBEnd.getPrevSlot();
        emitEnter(MBB, EnterPt, EnterDL, EnterSlot);
      } else {
        SlotIndex EnterIdx = LIS_.getInstructionIndex(*MBBInstrs[SuffixStart]);
        if (CurLI->liveAt(EnterIdx.getBaseIndex()) &&
            !MBBInstrs[SuffixStart]->isPHI()) {
          emitEnter(MBB, MBBInstrs[SuffixStart]->getIterator(),
                    MBBInstrs[SuffixStart]->getDebugLoc(),
                    EnterIdx.getRegSlot(false));
        }
      }
    } else {
      // !In && !Out: complement interval.
      for (MachineInstr *MI : MBBInstrs) {
        rewriteOperandsOnInstr(*MI, OrigReg, CompReg);
      }
    }
  }

  if (DidRematEnter && !LeaveCopies.empty()) {
    if (MRI_.use_nodbg_empty(CompReg)) {
      for (MachineInstr *LC : LeaveCopies) {
        eraseDeadDefMI(LC, LIS_);
      }
      if (OrigDefMI && !OrigDefMI->isPHI()) {
        bool DefsComp = false;
        for (const MachineOperand &MO : OrigDefMI->operands()) {
          if (MO.isReg() && MO.isDef() && MO.getReg() == CompReg) {
            DefsComp = true;
            break;
          }
        }
        if (DefsComp && MRI_.use_nodbg_empty(CompReg)) {
          eraseDeadDefMI(OrigDefMI, LIS_);
        }
      }
    } else if (!MRI_.reg_nodbg_empty(CompReg)) {
      recomputeInterval(LIS_, CompReg);
      LiveInterval &CompLI = LIS_.getInterval(CompReg);
      bool ErasedAny = false;
      for (MachineInstr *LC : LeaveCopies) {
        SlotIndex LSlot = LIS_.getInstructionIndex(*LC);
        if (CompLI.Query(LSlot).isDeadDef()) {
          eraseDeadDefMI(LC, LIS_);
          ErasedAny = true;
        }
      }
      if (ErasedAny && MRI_.reg_nodbg_empty(CompReg) && LIS_.hasInterval(CompReg)) {
        LIS_.removeInterval(CompReg);
      }
    }
  }

  if (!MRI_.reg_nodbg_empty(CompReg)) {
    if (OutCompRegs) OutCompRegs->insert(CompReg);
    recomputeInterval(LIS_, CompReg);
    SmallVector<LiveInterval *, 4> SplitLIs;
    LIS_.splitSeparateComponents(LIS_.getInterval(CompReg), SplitLIs);
    for (LiveInterval *SLI : SplitLIs) {
      VRM_.setIsSplitFromReg(SLI->reg(), RootOrig);
      if (OutCompRegs) OutCompRegs->insert(SLI->reg());
    }
  }
  if (!MRI_.reg_nodbg_empty(InReg)) {
    recomputeInterval(LIS_, InReg);
    SmallVector<LiveInterval *, 4> SplitLIs;
    LIS_.splitSeparateComponents(LIS_.getInterval(InReg), SplitLIs);
    for (LiveInterval *SLI : SplitLIs) {
      VRM_.setIsSplitFromReg(SLI->reg(), RootOrig);
    }
  }

  LRE.calculateRegClassAndHint(MF_, VRAI_);
  return true;
}

bool ValhallSplitEditor::splitSingleBlocks(LiveRangeEdit &LRE,
                                           DenseSet<Register> &OutCompRegs,
                                           bool OnlyIfSubregNarrows) {
  OutCompRegs.clear();
  const LiveInterval *CurLI = SA_.getCurLI();
  if (!CurLI || SA_.isInOneMBB()) return false;
  Register OrigReg = CurLI->reg();
  const TargetRegisterClass *RC = MRI_.getRegClass(OrigReg);
  if (!RC) return false;

  // Collect per-MBB touching instructions in program order.
  struct BlockOps {
    MachineBasicBlock *MBB = nullptr;
    SmallVector<MachineInstr *, 8> Instrs;
    bool LiveIn = false;
    bool LiveOut = false;
    bool HasDef = false;
    bool HasUse = false;
  };
  SmallVector<BlockOps, 8> Blocks;
  unsigned SplitCount = 0;

  for (MachineBasicBlock &MBB : MF_) {
    SlotIndex MBBStart = LIS_.getMBBStartIdx(&MBB);
    SlotIndex MBBEnd = LIS_.getMBBEndIdx(&MBB);
    if (!CurLI->liveAt(MBBStart) && !CurLI->liveAt(MBBEnd.getPrevIndex())) {
      // Still check if defined and killed inside MBB.
    }
    BlockOps BO;
    BO.MBB = &MBB;
    BO.LiveIn = CurLI->liveAt(MBBStart);
    BO.LiveOut = CurLI->liveAt(MBBEnd.getPrevIndex());
    for (MachineInstr &MI : MBB) {
      if (MI.isDebugInstr()) continue;
      bool Touches = false;
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && MO.getReg() == OrigReg) {
          Touches = true;
          if (MO.isDef()) BO.HasDef = true;
          if (MO.readsReg() && !MO.isUndef()) BO.HasUse = true;
        }
      }
      if (Touches) BO.Instrs.push_back(&MI);
    }
    if (!BO.Instrs.empty()) {
      // Split blocks with 2+ touching instructions (or multi-use local span).
      // Single-instruction blocks (e.g. a pure def-only block or a single-use
      // tail block) stay on CompReg so InlineSpiller can remat/reload directly.
      if (BO.Instrs.size() >= 2 && !BO.Instrs.front()->isPHI() &&
          !(BO.HasDef && BO.LiveOut && BO.Instrs.back()->isTerminator())) {
        ++SplitCount;
      }
      Blocks.push_back(std::move(BO));
    }
  }

  if (SplitCount == 0) return false;

  // Check if all non-def-block uses (including any other split block that
  // would read CompReg via an enter COPY) reference a single narrower
  // subregister (e.g., gp128regs -> subreg_0 -> gpregs), mirroring LLVM 15
  // SplitEditor / LiveRangeEdit::calculateRegClassAndHint subreg narrowing.
  // Require SplitCount == 1 with a single def-only split block (HasDef &&
  // !LiveIn) so no second split block emits a full-width `Local = COPY Comp`
  // reading undefined lanes.
  unsigned CommonCompSubIdx = 0;
  bool CompHasUses = false;
  bool CompSingleSubIdx = (SplitCount == 1);
  if (CompSingleSubIdx) {
    for (const BlockOps &BO : Blocks) {
      bool ShouldSplitBlock = (BO.Instrs.size() >= 2 && !BO.Instrs.front()->isPHI() &&
                               !(BO.HasDef && BO.LiveOut && BO.Instrs.back()->isTerminator()));
      if (ShouldSplitBlock) {
        if (!BO.HasDef || BO.LiveIn || !BO.LiveOut) {
          CompSingleSubIdx = false;
          break;
        }
        continue;
      }
      for (const MachineInstr *MI : BO.Instrs) {
        for (const MachineOperand &MO : MI->operands()) {
          if (!MO.isReg() || MO.getReg() != OrigReg) continue;
          if (MO.isDef()) {
            CompSingleSubIdx = false;
            break;
          }
          CompHasUses = true;
          unsigned Sub = MO.getSubReg();
          if (Sub == 0) {
            CompSingleSubIdx = false;
            break;
          }
          if (CommonCompSubIdx == 0) {
            CommonCompSubIdx = Sub;
          } else if (CommonCompSubIdx != Sub) {
            CompSingleSubIdx = false;
            break;
          }
        }
        if (!CompSingleSubIdx) break;
      }
      if (!CompSingleSubIdx) break;
    }
  }

  const TargetRegisterClass *NarrowRC = nullptr;
  if (CompHasUses && CompSingleSubIdx && CommonCompSubIdx != 0) {
    const TargetRegisterClass *SubRC = TRI_.getMatchingSuperRegClass(RC, RC, CommonCompSubIdx);
    (void)SubRC;
    // Resolve subreg class by inspecting the subreg of the first reg in RC.
    if (RC->getNumRegs() > 0) {
      MCRegister SampleSub = TRI_.getSubReg(*RC->begin(), CommonCompSubIdx);
      if (SampleSub.isValid()) {
        for (const TargetRegisterClass *CandRC : TRI_.regclasses()) {
          if (CandRC->contains(SampleSub) &&
              TRI_.getRegSizeInBits(*CandRC) < TRI_.getRegSizeInBits(*RC)) {
            if (!NarrowRC || CandRC->getNumRegs() > NarrowRC->getNumRegs()) {
              NarrowRC = CandRC;
            }
          }
        }
      }
    }
  }
  if (OnlyIfSubregNarrows) {
    if (!NarrowRC) return false;
    // Require each split block's uses to form a tight cluster (no large
    // internal gap that should be sub-block split first).
    for (const BlockOps &BO : Blocks) {
      bool ShouldSplitBlock = (BO.Instrs.size() >= 2 && !BO.Instrs.front()->isPHI() &&
                               !(BO.HasDef && BO.LiveOut && BO.Instrs.back()->isTerminator()));
      if (!ShouldSplitBlock) continue;
      for (size_t k = 1; k < BO.Instrs.size(); ++k) {
        SlotIndex Prev = LIS_.getInstructionIndex(*BO.Instrs[k - 1]);
        SlotIndex Curr = LIS_.getInstructionIndex(*BO.Instrs[k]);
        if (Prev.distance(Curr) > 32 * SlotIndex::InstrDist) {
          return false;
        }
      }
    }
  }

  Register RootOrig = VRM_.getOriginal(OrigReg);
  if (!RootOrig.isValid()) RootOrig = OrigReg;

  // Create CompReg for cross-MBB / unsplit instructions (preserving OrigReg's
  // RC so TracksSubRegLiveness allocates CompReg in RC with only CommonCompSubIdx
  // live, matching LLVM 15 SplitEditor).
  Register CompReg = LRE.createEmptyInterval().reg();
  VRM_.setIsSplitFromReg(CompReg, RootOrig);
  OutCompRegs.insert(CompReg);

  SmallVector<Register, 8> LocalRegs;
  for (BlockOps &BO : Blocks) {
    bool ShouldSplitBlock = (BO.Instrs.size() >= 2 && !BO.Instrs.front()->isPHI() &&
                             !(BO.HasDef && BO.LiveOut && BO.Instrs.back()->isTerminator()));
    if (!ShouldSplitBlock) {
      for (MachineInstr *MI : BO.Instrs) {
        rewriteOperandsOnInstr(*MI, OrigReg, CompReg);
      }
      continue;
    }

    Register LocalReg = LRE.createEmptyInterval().reg();
    VRM_.setIsSplitFromReg(LocalReg, RootOrig);
    LocalRegs.push_back(LocalReg);

    MachineInstr *FirstMI = BO.Instrs.front();
    MachineInstr *LastMI = BO.Instrs.back();
    SlotIndex FirstIdx = LIS_.getInstructionIndex(*FirstMI);
    SlotIndex LastIdx = LIS_.getInstructionIndex(*LastMI);
    bool FirstReadsOrig = false;
    for (const MachineOperand &MO : FirstMI->operands()) {
      if (MO.isReg() && MO.getReg() == OrigReg && MO.readsReg() && !MO.isUndef()) {
        FirstReadsOrig = true;
        break;
      }
    }
    bool NeedEnterCopy = BO.LiveIn && FirstReadsOrig &&
                         CurLI->liveAt(FirstIdx.getBaseIndex());
    // Only re-export LocalReg -> CompReg if this block actually defines OrigReg;
    // read-only blocks leave CompReg intact so SSA/VNI dominance is preserved.
    bool NeedLeaveCopy = BO.HasDef && BO.LiveOut &&
                         CurLI->liveAt(LastIdx.getDeadSlot()) &&
                         !LastMI->isTerminator();

    for (MachineInstr *MI : BO.Instrs) {
      rewriteOperandsOnInstr(*MI, OrigReg, LocalReg);
    }

    if (NeedEnterCopy) {
      MachineInstr *EnterCopy =
          BuildMI(*BO.MBB, FirstMI->getIterator(), FirstMI->getDebugLoc(),
                  TII_.get(TargetOpcode::COPY), LocalReg)
              .addReg(CompReg);
      LIS_.InsertMachineInstrInMaps(*EnterCopy);
    }
    if (NeedLeaveCopy) {
      if (NarrowRC) {
        // Insert subreg-lane COPY right before LastMI (or after LastMI if
        // LastMI itself defines LocalReg):
        //   undef %comp.subreg_k = COPY %local.subreg_k
        // (matching LLVM 15 SplitEditor::leaveIntvBefore with TracksSubRegLiveness).
        bool LastDefinesLocal = false;
        for (const MachineOperand &MO : LastMI->operands()) {
          if (MO.isReg() && MO.getReg() == LocalReg && MO.isDef()) {
            LastDefinesLocal = true;
            break;
          }
        }
        auto LeavePt = LastDefinesLocal ? std::next(LastMI->getIterator())
                                        : LastMI->getIterator();
        MachineInstr *LeaveCopy =
            BuildMI(*BO.MBB, LeavePt, LastMI->getDebugLoc(),
                    TII_.get(TargetOpcode::COPY))
                .addReg(CompReg, RegState::Define | RegState::Undef, CommonCompSubIdx)
                .addReg(LocalReg, 0, CommonCompSubIdx);
        LIS_.InsertMachineInstrInMaps(*LeaveCopy);
      } else {
        MachineInstr *LeaveCopy =
            BuildMI(*BO.MBB, std::next(LastMI->getIterator()), LastMI->getDebugLoc(),
                    TII_.get(TargetOpcode::COPY), CompReg)
                .addReg(LocalReg);
        LIS_.InsertMachineInstrInMaps(*LeaveCopy);
      }
    }
  }

  // Recompute intervals for CompReg and all LocalRegs.
  if (!MRI_.reg_nodbg_empty(CompReg)) {
    recomputeInterval(LIS_, CompReg);
    SmallVector<LiveInterval *, 4> SplitLIs;
    LIS_.splitSeparateComponents(LIS_.getInterval(CompReg), SplitLIs);
    for (LiveInterval *SLI : SplitLIs) {
      VRM_.setIsSplitFromReg(SLI->reg(), RootOrig);
      OutCompRegs.insert(SLI->reg());
    }
  }
  for (Register LR : LocalRegs) {
    if (!MRI_.reg_nodbg_empty(LR)) {
      recomputeInterval(LIS_, LR);
    }
  }

  LRE.calculateRegClassAndHint(MF_, VRAI_);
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
