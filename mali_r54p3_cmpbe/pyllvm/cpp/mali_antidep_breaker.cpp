// Mali Valhall custom AggressiveAntiDepBreaker implementation matching
// llvm::Mali::AggressiveAntiDepBreaker in libGLES_mali.so (0x023ffdf0..0x024035d0).

#include "mali_antidep_breaker.h"
#include "valhall_target.h"

#include "llvm/ADT/SmallSet.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

#include <algorithm>
#include <cstring>

using namespace llvm;

namespace pyllvm {

namespace {

// Determine if a Valhall opcode constrains a 16-bit half-register operand to
// gp16loregs (even $h regs: $h0, $h2, ..., $h94).
static bool isLoHalfRegOperand(const ValhallInstrInfo *VTII,
                               const MachineInstr &MI, unsigned OpIdx) {
  if (!VTII) return false;
  StringRef name = VTII->getOpcodeName(MI.getOpcode());
  if (name.empty()) return false;
  if (OpIdx == 0) {
    if (name.startswith("MOV_IMM_HX_") || name.startswith("ST_CVT_CO_HXXX_") ||
        name.startswith("ST_CVT_HXXX_") || name == "BRANCH_HX" ||
        name.startswith("AND_HHH_") || name.startswith("CSEL_HHHHH_")) {
      return true;
    }
  }
  return false;
}

static bool isHiHalfRegOperand(const ValhallInstrInfo *VTII,
                               const MachineInstr &MI, unsigned OpIdx) {
  if (!VTII) return false;
  StringRef name = VTII->getOpcodeName(MI.getOpcode());
  if (name.empty()) return false;
  if (name.startswith("MOV_IMM_XH_") && OpIdx == 0) return true;
  return false;
}

// Helper: check if Super is a strict super-register of Sub.
static bool isSuperRegOf(const TargetRegisterInfo *TRI, unsigned Super,
                         unsigned Sub) {
  for (MCSuperRegIterator SI(Sub, TRI, /*IncludeSelf=*/false); SI.isValid();
       ++SI) {
    if (*SI == Super) return true;
  }
  return false;
}

} // namespace

// ============================================================================
// MaliAggressiveAntiDepState
// ============================================================================

MaliAggressiveAntiDepState::MaliAggressiveAntiDepState(
    const TargetRegisterInfo *TRI, const TargetInstrInfo *TII,
    unsigned NumInstrs)
    : TRI_(TRI), TII_(TII), UnitStates_(TRI->getNumRegUnits()) {
  for (auto &us : UnitStates_) {
    us.DefIndex = NumInstrs;
    us.KillIndex = ~0u;
    us.Group = -1;
  }
  Groups_.reserve(TRI->getNumRegs());
}

int MaliAggressiveAntiDepState::getGroup(unsigned Reg) const {
  if (!Reg || !Register::isPhysicalRegister(Reg)) return -1;
  for (MCRegUnitIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
    int g = UnitStates_[*UI].Group;
    if (g != -1) return g;
  }
  return -1;
}

int MaliAggressiveAntiDepState::getGroupForMask(unsigned Reg,
                                                LaneBitmask Mask) const {
  if (!Reg || !Register::isPhysicalRegister(Reg)) return -1;
  for (MCRegUnitMaskIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
    auto [Unit, UnitMask] = *UI;
    if ((UnitMask.none() || (UnitMask & Mask).any()) &&
        UnitStates_[Unit].Group != -1) {
      return UnitStates_[Unit].Group;
    }
  }
  return -1;
}

void MaliAggressiveAntiDepState::keepGroup(unsigned Reg) {
  int g = getGroup(Reg);
  if (g >= 0 && static_cast<size_t>(g) < Groups_.size()) {
    Groups_[g].Renameable = false;
  }
}

void MaliAggressiveAntiDepState::keepGroupForMask(unsigned Reg,
                                                  LaneBitmask Mask) {
  int g = getGroupForMask(Reg, Mask);
  if (g >= 0 && static_cast<size_t>(g) < Groups_.size()) {
    Groups_[g].Renameable = false;
  }
}

bool MaliAggressiveAntiDepState::isGroupLiveAcross(int GroupIdx) const {
  if (GroupIdx < 0 || static_cast<size_t>(GroupIdx) >= Groups_.size())
    return false;
  for (unsigned R : Groups_[GroupIdx].Regs) {
    for (MCRegUnitIterator UI(R, TRI_); UI.isValid(); ++UI) {
      const auto &us = UnitStates_[*UI];
      if (us.KillIndex != ~0u && us.DefIndex == ~0u) return true;
    }
  }
  return false;
}

unsigned MaliAggressiveAntiDepState::unionGroups(unsigned G1, unsigned G2) {
  if (G1 == G2) return G1;
  RegisterGroup &Dst = Groups_[G1];
  RegisterGroup &Src = Groups_[G2];

  // Merge Src.Regs into Dst.Regs, keeping only maximal super-registers.
  for (unsigned SR : Src.Regs) {
    bool covered = false;
    for (unsigned DR : Dst.Regs) {
      if (DR == SR || isSuperRegOf(TRI_, DR, SR)) {
        covered = true;
        break;
      }
    }
    if (covered) continue;
    // Remove any Dst.Regs covered by SR.
    SmallVector<unsigned, 2> nextRegs;
    for (unsigned DR : Dst.Regs) {
      if (!isSuperRegOf(TRI_, SR, DR)) nextRegs.push_back(DR);
    }
    nextRegs.push_back(SR);
    Dst.Regs = std::move(nextRegs);
  }

  // Merge Refs and Renameable.
  Dst.Renameable = Dst.Renameable && Src.Renameable;
  Dst.Refs.append(Src.Refs.begin(), Src.Refs.end());
  Src.Refs.clear();

  // Re-point all RegUnits of Src.Regs to G1.
  for (unsigned SR : Src.Regs) {
    for (MCRegUnitIterator UI(SR, TRI_); UI.isValid(); ++UI) {
      if (UnitStates_[*UI].Group == static_cast<int>(G2)) {
        UnitStates_[*UI].Group = static_cast<int>(G1);
      }
    }
  }
  Src.Regs.clear();
  return G1;
}

void MaliAggressiveAntiDepState::handleUse(unsigned Count, unsigned Reg,
                                           MachineOperand *MO,
                                           LaneBitmask Mask) {
  if (!Reg || !Register::isPhysicalRegister(Reg)) return;

  // If a specific sub-register LaneBitmask was passed (e.g. from MBB liveins),
  // narrow Reg to the sub-register matching Mask if one exists.
  if (Mask != LaneBitmask::getAll()) {
    for (MCSubRegIndexIterator SRI(Reg, TRI_); SRI.isValid(); ++SRI) {
      if (TRI_->getSubRegIndexLaneMask(SRI.getSubRegIndex()) == Mask) {
        if (SRI.getSubReg() != 0) Reg = SRI.getSubReg();
        break;
      }
    }
  }

  // Find or union existing groups across all RegUnits of Reg.
  int GroupIdx = -1;
  for (MCRegUnitIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
    int UG = UnitStates_[*UI].Group;
    if (UG != -1) {
      if (GroupIdx == -1) {
        GroupIdx = UG;
      } else {
        GroupIdx = static_cast<int>(
            unionGroups(static_cast<unsigned>(GroupIdx),
                        static_cast<unsigned>(UG)));
      }
    }
  }

  if (GroupIdx == -1) {
    GroupIdx = static_cast<int>(Groups_.size());
    RegisterGroup G;
    G.Regs.push_back(Reg);
    G.Renameable = true;
    Groups_.push_back(std::move(G));
  } else {
    RegisterGroup &G = Groups_[GroupIdx];
    bool covered = false;
    for (unsigned ER : G.Regs) {
      if (ER == Reg || isSuperRegOf(TRI_, ER, Reg)) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      bool coversAll = true;
      for (unsigned ER : G.Regs) {
        if (!isSuperRegOf(TRI_, Reg, ER)) {
          coversAll = false;
          break;
        }
      }
      if (coversAll) {
        G.Regs.clear();
        G.Regs.push_back(Reg);
      } else {
        G.Regs.push_back(Reg);
      }
    }
  }

  // Mark all RegUnits of Reg as live (DefIndex = ~0u, KillIndex = Count if new).
  for (MCRegUnitIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
    auto &us = UnitStates_[*UI];
    us.DefIndex = ~0u;
    if (us.Group == -1) {
      us.KillIndex = Count;
    }
    us.Group = GroupIdx;
  }

  if (MO) {
    Groups_[GroupIdx].Refs.push_back(MO);
  }
}

void MaliAggressiveAntiDepState::discardDeadGroups(const MachineInstr *MI) {
  SmallSet<unsigned, 8> UsedRegs;
  for (const MachineOperand &MO : MI->operands()) {
    if (MO.isReg() && MO.isUse() && MO.getReg().isPhysical() &&
        !TRI_->isConstantPhysReg(MO.getReg())) {
      UsedRegs.insert(MO.getReg().id());
    }
  }

  for (const MachineOperand &MO : MI->operands()) {
    if (!MO.isReg() || !MO.isDef() || !MO.getReg().isPhysical()) continue;
    unsigned Reg = MO.getReg().id();
    int G = getGroup(Reg);
    if (G == -1) continue;
    if (isGroupLiveAcross(G)) continue;
    if (UsedRegs.count(Reg)) continue;

    // Discard group: reset Group index on all RegUnits of all Regs in group.
    for (unsigned GR : Groups_[G].Regs) {
      for (MCRegUnitIterator UI(GR, TRI_); UI.isValid(); ++UI) {
        UnitStates_[*UI].Group = -1;
      }
    }
  }
}

// ============================================================================
// MaliAggressiveAntiDepBreaker
// ============================================================================

MaliAggressiveAntiDepBreaker::MaliAggressiveAntiDepBreaker(
    MachineFunction &MF, const RegisterClassInfo &RCI,
    TargetSubtargetInfo::RegClassVector &CriticalPathRCs)
    : MF_(MF), MRI_(MF.getRegInfo()), TII_(MF.getSubtarget().getInstrInfo()),
      TRI_(MF.getSubtarget().getRegisterInfo()), RCI_(RCI),
      AllocatableSet_(TRI_->getAllocatableSet(MF)) {
  for (const TargetRegisterClass *RC : CriticalPathRCs) {
    if (CriticalPathSet_.empty())
      CriticalPathSet_ = TRI_->getAllocatableSet(MF, RC);
    else
      CriticalPathSet_ |= TRI_->getAllocatableSet(MF, RC);
  }

  // Mirror Mali::AggressiveAntiDepBreaker ctor (0x2400120..0x2400220):
  // find the unique BLEND_FRAG_TERM_* terminator in MF (disable if >= 2).
  auto *VTII = static_cast<const ValhallInstrInfo *>(TII_);
  if (VTII) {
    MachineInstr *Found = nullptr;
    unsigned Op1 = 0, Op2 = 0;
    bool Multiple = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto It = MBB.getFirstTerminator(); It != MBB.end(); ++It) {
        llvm::StringRef Name = VTII->getOpcodeName(It->getOpcode());
        if (Name.startswith("BLEND_FRAG_TERM_")) {
          if (Found != nullptr) {
            Multiple = true;
            break;
          }
          Found = &*It;
          Op1 = 0;
          Op2 = 0;
          // Dual-source blend terminators carry a second color operand if present.
          if (Name.contains("DUAL") && It->getNumOperands() > 2 &&
              It->getOperand(2).isReg() && It->getOperand(2).getReg().isPhysical()) {
            Op2 = 2;
          }
        }
      }
      if (Multiple) break;
    }
    if (Found && !Multiple && Found->getNumOperands() > Op1 &&
        Found->getOperand(Op1).isReg() && Found->getOperand(Op1).getReg().isPhysical()) {
      BlendTermMI_ = Found;
      BlendOp1Idx_ = Op1;
      BlendOp1OrigReg_ = Found->getOperand(Op1).getReg().id();
      BlendOp2Idx_ = Op2;
      BlendOp2OrigReg_ = Found->getOperand(Op2).getReg().id();
    }
  }
}

MaliAggressiveAntiDepBreaker::~MaliAggressiveAntiDepBreaker() = default;

void MaliAggressiveAntiDepBreaker::StartBlock(MachineBasicBlock *BB) {
  CurrentBB_ = BB;
  unsigned NumInstrs = BB->size();
  State_ = std::make_unique<MaliAggressiveAntiDepState>(TRI_, TII_, NumInstrs);

  bool IsReturnBlock = !BB->empty() && BB->back().isReturn();

  // Mark live-ins of all successor blocks as live-out and un-renameable,
  // except blend-fallback input registers in BlendTermMI_'s block
  // (libGLES_mali.so StartBlock 0x24006e8..0x2400870).
  for (MachineBasicBlock *Succ : BB->successors()) {
    for (const auto &LI : Succ->liveins()) {
      State_->handleUse(NumInstrs, LI.PhysReg, nullptr, LI.LaneMask);
      bool SkipKeep = false;
      if (BlendTermMI_ && BB == BlendTermMI_->getParent()) {
        int G = State_->getGroupForMask(LI.PhysReg, LI.LaneMask);
        if (G >= 0 &&
            ((BlendOp1OrigReg_ && G == State_->getGroup(BlendOp1OrigReg_)) ||
             (BlendOp2OrigReg_ && G == State_->getGroup(BlendOp2OrigReg_)))) {
          SkipKeep = true;
        }
      }
      if (!SkipKeep) {
        State_->keepGroupForMask(LI.PhysReg, LI.LaneMask);
      }
    }
  }

  // Mark callee-saved / pristine registers as live-out and un-renameable.
  BitVector Pristine = MF_.getFrameInfo().getPristineRegs(MF_);
  const MCPhysReg *CSRegs = MRI_.getCalleeSavedRegs();
  if (CSRegs) {
    for (unsigned i = 0; CSRegs[i]; ++i) {
      unsigned Reg = CSRegs[i];
      if (IsReturnBlock) {
        State_->handleUse(NumInstrs, Reg, nullptr, LaneBitmask::getAll());
        State_->keepGroup(Reg);
      } else if (Pristine.test(Reg)) {
        for (MCRegUnitIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
          for (MCRegUnitRootIterator RI(*UI, TRI_); RI.isValid(); ++RI) {
            if (Pristine.test(*RI)) {
              State_->handleUse(NumInstrs, *RI, nullptr, LaneBitmask::getAll());
              State_->keepGroup(*RI);
            }
          }
        }
      }
    }
  }
}

void MaliAggressiveAntiDepBreaker::FinishBlock() {
  // Mirror Mali::AggressiveAntiDepBreaker::FinishBlock (0x240153c..0x24015a4)
  // + helper 0x24011a0..0x240150c: if BLEND_FRAG_TERM_* input reg was renamed,
  // update blend-fallback successor liveins and insert restore copyPhysReg.
  if (BlendTermMI_ && CurrentBB_ == BlendTermMI_->getParent() &&
      !CurrentBB_->succ_empty()) {
    MachineBasicBlock *Succ = *CurrentBB_->succ_begin();
    auto handleBlendOp = [&](unsigned OpIdx, unsigned OrigReg) {
      if (!OrigReg || OpIdx >= BlendTermMI_->getNumOperands()) return;
      const MachineOperand &MO = BlendTermMI_->getOperand(OpIdx);
      if (!MO.isReg() || !MO.getReg().isPhysical()) return;
      unsigned NewReg = MO.getReg().id();
      if (NewReg == OrigReg) return;
      Succ->removeLiveIn(OrigReg);
      Succ->addLiveIn(NewReg);
      TII_->copyPhysReg(*Succ, Succ->begin(), BlendTermMI_->getDebugLoc(),
                        OrigReg, NewReg, /*KillSrc=*/false);
    };
    handleBlendOp(BlendOp1Idx_, BlendOp1OrigReg_);
    if (BlendOp2Idx_ != BlendOp1Idx_) {
      handleBlendOp(BlendOp2Idx_, BlendOp2OrigReg_);
    }
    BlendTermMI_ = nullptr;
  }
  CurrentBB_ = nullptr;
  State_.reset();
}

void MaliAggressiveAntiDepBreaker::prescanInstruction(MachineInstr &MI,
                                                      unsigned Count) {
  // Pass 1: register all def operands in their groups.
  for (MachineOperand &MO : MI.operands()) {
    if (MO.isReg() && MO.isDef() && MO.getReg().isPhysical()) {
      State_->handleUse(Count + 1, MO.getReg().id(), &MO,
                        LaneBitmask::getAll());
    }
  }

  // Pass 2: record DefIndex and pin non-renameable defs.
  bool PinDef = MI.isCall() || MI.hasExtraDefRegAllocReq() ||
                TII_->isPredicated(MI) || MI.isInlineAsm() || MI.isPHI();
  for (MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.isDef() || !MO.getReg().isPhysical()) continue;
    unsigned Reg = MO.getReg().id();
    // Normal non-implicit/non-dead/non-undef/non-earlyclobber defs close the
    // liveness interval at Count.
    if (!MO.isDead() && !MO.isUndef() && !MO.isEarlyClobber() &&
        !MO.isImplicit()) {
      for (MCRegUnitIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
        State_->getUnitStates()[*UI].DefIndex = Count;
      }
    }
    if (PinDef) {
      State_->keepGroup(Reg);
    }
  }
}

void MaliAggressiveAntiDepBreaker::scanInstruction(MachineInstr &MI,
                                                   unsigned Count) {
  bool Keep = MI.isCall() || MI.hasExtraSrcRegAllocReq() ||
              TII_->isPredicated(MI) || MI.isInlineAsm() || MI.isPHI();
  for (MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.isUse() || !MO.getReg().isPhysical()) continue;
    unsigned Reg = MO.getReg().id();
    if (TRI_->isConstantPhysReg(Reg)) continue;
    State_->handleUse(Count, Reg, &MO, LaneBitmask::getAll());
    if (Keep) {
      State_->keepGroup(Reg);
    }
  }

  // For COPY instructions, pin source operands.
  if (MI.isCopy()) {
    unsigned Seen = 0;
    for (MachineOperand &MO : MI.operands()) {
      if (!MO.isReg() || !MO.getReg().isPhysical()) continue;
      if (TRI_->isConstantPhysReg(MO.getReg())) continue;
      if (Seen > 0) {
        State_->keepGroup(MO.getReg().id());
      }
      ++Seen;
    }
  }
}

void MaliAggressiveAntiDepBreaker::Observe(MachineInstr &MI, unsigned Count,
                                           unsigned /*InsertPosIndex*/) {
  prescanInstruction(MI, Count);
  State_->discardDeadGroups(&MI);
  scanInstruction(MI, Count);

  // Any non-reserved register still live across MI cannot be renamed.
  unsigned NumRegs = TRI_->getNumRegs();
  for (unsigned Reg = 1; Reg < NumRegs; ++Reg) {
    if (MRI_.isReserved(Reg)) continue;
    for (MCRegUnitIterator UI(Reg, TRI_); UI.isValid(); ++UI) {
      const auto &us = State_->getUnitStates()[*UI];
      if (us.KillIndex != ~0u && us.DefIndex == ~0u) {
        bool SkipKeep = false;
        if (BlendTermMI_ && &MI == BlendTermMI_) {
          int G = State_->getGroup(Reg);
          if (G >= 0 &&
              ((BlendOp1OrigReg_ && G == State_->getGroup(BlendOp1OrigReg_)) ||
               (BlendOp2OrigReg_ && G == State_->getGroup(BlendOp2OrigReg_)))) {
            SkipKeep = true;
          }
        }
        if (!SkipKeep) {
          State_->keepGroup(Reg);
        }
        break;
      }
    }
  }
}

const TargetRegisterClass *MaliAggressiveAntiDepBreaker::getOperandRegClass(
    const MachineInstr &MI, unsigned OpIdx, unsigned Reg) const {
  auto *VTRI = static_cast<const ValhallRegisterInfo *>(TRI_);
  auto *VTII = static_cast<const ValhallInstrInfo *>(TII_);

  // Check explicit 16-bit half-reg bank constraints (gp16loregs / gp16hiregs).
  const TargetRegisterClass *MinRC =
      VTRI->getMinimalRegClassForPhysReg(static_cast<MCPhysReg>(Reg));
  if (MinRC && MinRC->getID() == RC_gp16regs) {
    if (isLoHalfRegOperand(VTII, MI, OpIdx)) {
      return VTRI->getRegClass(RC_gp16loregs);
    }
    if (isHiHalfRegOperand(VTII, MI, OpIdx)) {
      return VTRI->getRegClass(RC_gp16hiregs);
    }
  }

  const TargetRegisterClass *OpRC =
      TII_->getRegClass(MI.getDesc(), OpIdx, TRI_, MF_);
  if (OpRC) return OpRC;
  return MinRC;
}

unsigned MaliAggressiveAntiDepBreaker::BreakAntiDependencies(
    const std::vector<SUnit> &SUnits, MachineBasicBlock::iterator Begin,
    MachineBasicBlock::iterator End, unsigned InsertPosIndex,
    DbgValueVector &DbgValues) {
  if (SUnits.empty() || Begin == End) return 0;

  // Build MI -> SUnit* map.
  DenseMap<MachineInstr *, const SUnit *> MISUnitMap;
  MISUnitMap.reserve(SUnits.size());
  for (const SUnit &SU : SUnits) {
    if (SU.getInstr()) MISUnitMap[SU.getInstr()] = &SU;
  }

  // Per-RC round-robin cursor, initialized to ~0u (mirrors 0x02401eb0).
  std::vector<unsigned> NextIdx(TRI_->getNumRegClasses(), ~0u);

  // Critical path tracking (only active if CriticalPathSet_ is non-empty).
  const SUnit *CriticalPathSU = nullptr;
  MachineInstr *CriticalPathMI = nullptr;
  if (CriticalPathSet_.any()) {
    for (const SUnit &SU : SUnits) {
      if (!CriticalPathSU ||
          (SU.getDepth() + SU.Latency >
           CriticalPathSU->getDepth() + CriticalPathSU->Latency)) {
        CriticalPathSU = &SU;
      }
    }
    if (CriticalPathSU) CriticalPathMI = CriticalPathSU->getInstr();
  }

  unsigned Broken = 0;
  unsigned Count = InsertPosIndex;
  auto I = End;
  while (I != Begin) {
    --I;
    MachineInstr &MI = *I;
    --Count;

    if (MI.isDebugInstr()) continue;

    prescanInstruction(MI, Count);

    // Collect deduplicated Anti/Output SDeps of SU.
    SmallVector<const SDep *, 4> AntiDeps;
    const SUnit *SU = MISUnitMap.lookup(&MI);
    if (SU) {
      SmallSet<unsigned, 4> SeenRegs;
      for (const SDep &Pred : SU->Preds) {
        if (Pred.getKind() == SDep::Anti || Pred.getKind() == SDep::Output) {
          if (SeenRegs.insert(Pred.getReg()).second) {
            AntiDeps.push_back(&Pred);
          }
        }
      }
    }

    // Advance critical path pointer if needed.
    const BitVector *CritSet = nullptr;
    if (&MI == CriticalPathMI) {
      if (CriticalPathSU) {
        const SDep *NextDep = nullptr;
        unsigned MaxDepth = 0;
        for (const SDep &Pred : CriticalPathSU->Preds) {
          unsigned D = Pred.getSUnit()->getDepth() + Pred.getLatency();
          if (D > MaxDepth || (D == MaxDepth && Pred.getKind() == SDep::Anti)) {
            MaxDepth = D;
            NextDep = &Pred;
          }
        }
        CriticalPathSU = NextDep ? NextDep->getSUnit() : nullptr;
        CriticalPathMI = CriticalPathSU ? CriticalPathSU->getInstr() : nullptr;
      }
    } else if (CriticalPathSet_.any()) {
      CritSet = &CriticalPathSet_;
    }

    if (!MI.isCopy() && SU && !AntiDeps.empty()) {
      for (const SDep *AD : AntiDeps) {
        if (AD->getKind() != SDep::Anti && AD->getKind() != SDep::Output)
          continue;
        unsigned Reg = AD->getReg();
        if (!Reg || !Register::isPhysicalRegister(Reg)) continue;
        if (MRI_.isReserved(Reg)) continue;
        if (CritSet && CritSet->test(Reg)) continue;

        int GroupIdx = State_->getGroup(Reg);
        if (GroupIdx < 0) continue;
        auto &Group = State_->getGroups()[GroupIdx];
        if (!Group.Renameable) continue;
        if (Group.Regs.size() != 1) continue;
        if (State_->isGroupLiveAcross(GroupIdx)) continue;

        int DefIdx = MI.findRegisterDefOperandIdx(Reg, /*isDead=*/false,
                                                  /*Overlap=*/false, nullptr);
        if (DefIdx == -1 || MI.getOperand(DefIdx).isEarlyClobber()) continue;

        // Verify anti-dep relationship with AD->getSUnit() and no other Data
        // dep on Reg (mirrors 0x024024f0..0x02402620).
        const SUnit *PredSU = AD->getSUnit();
        unsigned AntiDepReg = Reg;
        bool Valid = true;
        for (const SDep &P : SU->Preds) {
          if (P.getSUnit() == PredSU) {
            if (P.getKind() != SDep::Anti || P.getReg() != Reg) {
              AntiDepReg = 0;
              break;
            }
          } else if (P.getKind() == SDep::Data && P.getReg() == Reg) {
            AntiDepReg = 0;
            break;
          }
        }
        if (AntiDepReg == 0) continue;
        for (const SDep &P : SU->Preds) {
          if (P.getSUnit() == PredSU) {
            if (P.getKind() != SDep::Anti && P.getKind() != SDep::Output) {
              Valid = false;
              break;
            }
          } else if (P.getKind() == SDep::Data && P.getReg() == AntiDepReg) {
            Valid = false;
            break;
          }
        }
        if (!Valid) continue;

        unsigned SuperReg = Group.Regs[0];

        // Compute common TargetRegisterClass across all operands in Group.Refs.
        auto *VTRI = static_cast<const ValhallRegisterInfo *>(TRI_);
        const TargetRegisterClass *SuperMinRC =
            VTRI->getMinimalRegClassForPhysReg(static_cast<MCPhysReg>(SuperReg));
        if (!SuperMinRC) SuperMinRC = TRI_->getMinimalPhysRegClass(SuperReg);

        const TargetRegisterClass *CommonRC = nullptr;
        for (MachineOperand *MO : Group.Refs) {
          MachineInstr *Parent = MO->getParent();
          if (!Parent) continue;
          unsigned OpIdx = static_cast<unsigned>(MO - &Parent->getOperand(0));
          const TargetRegisterClass *OpRC =
              getOperandRegClass(*Parent, OpIdx, MO->getReg().id());
          if (!OpRC) continue;
          if (MO->getReg().id() != SuperReg) {
            unsigned SubIdx = TRI_->getSubRegIndex(SuperReg, MO->getReg().id());
            if (SubIdx != 0 && SuperMinRC) {
              const TargetRegisterClass *SuperRC =
                  TRI_->getMatchingSuperRegClass(SuperMinRC, OpRC, SubIdx);
              if (SuperRC) OpRC = SuperRC;
            }
          }
          if (!CommonRC)
            CommonRC = OpRC;
          else
            CommonRC = TRI_->getCommonSubClass(CommonRC, OpRC);
        }
        if (!CommonRC) {
          CommonRC = SuperMinRC;
        }
        if (!CommonRC) continue;

        ArrayRef<MCPhysReg> Order = RCI_.getOrder(CommonRC);
        if (Order.empty()) continue;

        unsigned RCId = CommonRC->getID();
        unsigned RegSizeBits = TRI_->getRegSizeInBits(*CommonRC);
        unsigned OrderSize = static_cast<unsigned>(Order.size());

        if (NextIdx[RCId] == ~0u) {
          NextIdx[RCId] = OrderSize;
        }
        unsigned StartIdx = NextIdx[RCId];
        // Mirrors 0x02402a90: 96-bit and 128-bit RCs step back by 1 extra.
        if (RegSizeBits == 128 || RegSizeBits == 96) {
          if (StartIdx != OrderSize && StartIdx != 0) {
            StartIdx = StartIdx - 1;
          }
        }
        unsigned EndIdx = (StartIdx == OrderSize) ? 0u : StartIdx;

        // Compute MaxKill across all RegUnits of SuperReg.
        unsigned MaxKill = 0;
        for (MCRegUnitIterator UI(SuperReg, TRI_); UI.isValid(); ++UI) {
          unsigned k = State_->getUnitStates()[*UI].KillIndex;
          if (k != ~0u && k > MaxKill) MaxKill = k;
        }

        // Scan Order BACKWARDS from StartIdx (wrapping around) to EndIdx.
        unsigned Idx = StartIdx;
        unsigned NewReg = 0;
        do {
          if (Idx == 0) Idx = OrderSize;
          --Idx;
          MCPhysReg Cand = Order[Idx];
          if (Cand == SuperReg) continue;
          if (MRI_.isReserved(Cand)) continue;
          if (!AllocatableSet_.test(Cand)) continue;

          // Check all RegUnits of Cand are free across [Count, MaxKill].
          bool Free = true;
          for (MCRegUnitIterator UI(Cand, TRI_); UI.isValid(); ++UI) {
            const auto &us = State_->getUnitStates()[*UI];
            if ((us.KillIndex != ~0u && us.DefIndex == ~0u) ||
                us.Group != -1 || us.DefIndex < MaxKill) {
              Free = false;
              break;
            }
          }
          if (!Free) continue;

          // Check operand-level legality on every MO in Group.Refs.
          bool Legal = true;
          MachineInstr *PredMI = PredSU ? PredSU->getInstr() : nullptr;
          for (MachineOperand *MO : Group.Refs) {
            unsigned NewSubReg = Cand;
            if (MO->getReg().id() != SuperReg) {
              unsigned SubIdx =
                  TRI_->getSubRegIndex(SuperReg, MO->getReg().id());
              NewSubReg = TRI_->getSubReg(Cand, SubIdx);
              if (!NewSubReg) {
                Legal = false;
                break;
              }
            }
            if (PredMI) {
              for (unsigned di = 0, de = PredMI->getNumExplicitDefs(); di < de;
                   ++di) {
                const MachineOperand &PDO = PredMI->getOperand(di);
                if (PDO.isReg() && PDO.getReg().isPhysical() &&
                    TRI_->regsOverlap(PDO.getReg(), Cand)) {
                  Legal = false;
                  break;
                }
              }
              if (!Legal) break;
            }
            MachineInstr *Parent = MO->getParent();
            if (Parent) {
              int ECIdx = Parent->findRegisterDefOperandIdx(
                  NewSubReg, /*isDead=*/false, /*Overlap=*/true, TRI_);
              if (ECIdx != -1 && Parent->getOperand(ECIdx).isEarlyClobber()) {
                Legal = false;
                break;
              }
              if (MO->isDef() && MO->isTied()) {
                if (Parent->findRegisterUseOperandIdx(NewSubReg, false, TRI_) !=
                    -1) {
                  Legal = false;
                  break;
                }
              }
            }
          }
          if (!Legal) continue;

          NewReg = Cand;
          NextIdx[RCId] = Idx;
          break;
        } while (Idx != EndIdx);

        if (NewReg != 0) {
          // Apply rename to all operands in Group.Refs (and strip renamable).
          for (MachineOperand *MO : Group.Refs) {
            unsigned NewSubReg = NewReg;
            if (MO->getReg().id() != SuperReg) {
              unsigned SubIdx =
                  TRI_->getSubRegIndex(SuperReg, MO->getReg().id());
              NewSubReg = TRI_->getSubReg(NewReg, SubIdx);
            }
            MO->setReg(NewSubReg);
            MO->setIsRenamable(false);
          }

          // Transfer RegUnit liveness state from SuperReg to NewReg.
          MCRegUnitIterator OldUI(SuperReg, TRI_);
          MCRegUnitIterator NewUI(NewReg, TRI_);
          for (; OldUI.isValid() && NewUI.isValid(); ++OldUI, ++NewUI) {
            auto &OldS = State_->getUnitStates()[*OldUI];
            auto &NewS = State_->getUnitStates()[*NewUI];
            NewS.DefIndex = OldS.DefIndex;
            NewS.KillIndex = OldS.KillIndex;
            NewS.Group = -1;
            OldS.DefIndex = OldS.KillIndex;
            OldS.KillIndex = ~0u;
            OldS.Group = -1;
          }
          ++Broken;
        }
      }
    }

    State_->discardDeadGroups(&MI);
    scanInstruction(MI, Count);
  }

  return Broken;
}

} // namespace pyllvm
