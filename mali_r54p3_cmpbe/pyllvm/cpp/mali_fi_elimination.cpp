// MaliFIElimination: native C++17 MachineFunctionPass lowering FrameIndex
// operands (%stack.N) via ValhallRegisterInfo::eliminateFrameIndex and
// splitting wide PSEUDO_LOAD_iN / PSEUDO_STORE_iN (>128-bit) into 128-bit
// plus remainder LOAD_i{128,96,64,32} / STORE_i{128,96,64,32} chunks.

#include "mali_fi_elimination.h"
#include "valhall_target.h"

#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"

#include <string>

using namespace llvm;

namespace pyllvm {

namespace {

static bool parsePseudoMemOp(StringRef Name, bool &IsLoad, unsigned &TotalBits) {
  if (Name.startswith("PSEUDO_LOAD_i")) {
    IsLoad = true;
    return !Name.drop_front(13).getAsInteger(10, TotalBits) && TotalBits > 128 &&
           (TotalBits % 32 == 0);
  }
  if (Name.startswith("PSEUDO_STORE_i")) {
    IsLoad = false;
    return !Name.drop_front(14).getAsInteger(10, TotalBits) && TotalBits > 128 &&
           (TotalBits % 32 == 0);
  }
  return false;
}

static bool getBaseGprIndex(const ValhallRegisterInfo *VTRI, MCRegister Reg,
                            unsigned &BaseR) {
  // Find the lowest $rN (32-bit GPR) that is a sub-register of Reg.
  unsigned MinR = ~0u;
  for (MCSubRegIterator SI(Reg, VTRI, /*IncludeSelf=*/true); SI.isValid(); ++SI) {
    std::string RNS = VTRI->getPhysRegName(*SI);
    StringRef RN(RNS);
    if (RN.startswith("$")) RN = RN.drop_front(1);
    if (RN.startswith("r") && RN.size() > 1) {
      unsigned Idx = 0;
      if (!RN.drop_front(1).getAsInteger(10, Idx) && Idx < 64) {
        if (Idx < MinR) MinR = Idx;
      }
    }
  }
  if (MinR == ~0u) return false;
  BaseR = MinR;
  return true;
}

static MCRegister lookupChunkReg(const ValhallRegisterInfo *VTRI,
                                 unsigned BaseR, unsigned ChunkBits) {
  std::string Name;
  if (ChunkBits == 128) {
    Name = "q" + std::to_string(BaseR / 2);
  } else if (ChunkBits == 96) {
    Name = "p" + std::to_string(BaseR / 2);
  } else if (ChunkBits == 64) {
    Name = "d" + std::to_string(BaseR / 2);
  } else if (ChunkBits == 32) {
    Name = "r" + std::to_string(BaseR);
  } else {
    return MCRegister();
  }
  return VTRI->lookupPhysReg(Name.c_str());
}

static bool splitPseudoLoadStore(MachineBasicBlock &MBB,
                                 MachineBasicBlock::iterator It,
                                 unsigned FIOpIdx,
                                 const ValhallInstrInfo *VTII,
                                 const ValhallRegisterInfo *VTRI) {
  MachineInstr &MI = *It;
  StringRef OpName = VTII->getOpcodeName(MI.getOpcode());
  bool IsLoad = false;
  unsigned TotalBits = 0;
  if (!parsePseudoMemOp(OpName, IsLoad, TotalBits)) return false;

  if (MI.getNumOperands() < (IsLoad ? 6u : 7u)) return false;
  if (!MI.getOperand(0).isReg() || !MI.getOperand(0).getReg().isPhysical())
    return false;

  MCRegister OrigReg = MI.getOperand(0).getReg().asMCReg();
  unsigned BaseR = 0;
  if (!getBaseGprIndex(VTRI, OrigReg, BaseR)) return false;

  MachineFunction &MF = *MBB.getParent();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  int FI = MI.getOperand(FIOpIdx).getIndex();
  int64_t FrameOff = MFI.getObjectOffset(FI);
  int64_t ImmOff = MI.getOperand(FIOpIdx + 2).getImm() + FrameOff;
  int64_t ModImm = MI.getOperand(FIOpIdx + 4).getImm();
  MCRegister TlpReg = VTRI->lookupPhysReg("threadlocalpointer");
  if (!TlpReg) return false;

  MachineMemOperand *OrigMMO =
      MI.memoperands().empty() ? nullptr : *MI.memoperands_begin();
  DebugLoc DL = MI.getDebugLoc();

  unsigned RemBits = TotalBits;
  unsigned CurR = BaseR;
  int64_t CurByteOff = 0;
  while (RemBits > 0) {
    unsigned ChunkBits = (RemBits >= 128) ? 128 : RemBits;
    bool IsLast = (RemBits == ChunkBits);
    unsigned NewOpc = IsLoad ? VTII->getSpillLoadOpcode(ChunkBits / 8)
                             : VTII->getSpillStoreOpcode(ChunkBits / 8);
    MCRegister ChunkReg = lookupChunkReg(VTRI, CurR, ChunkBits);
    if (!NewOpc || !ChunkReg) return false;

    MachineInstrBuilder MIB = BuildMI(MBB, It, DL, VTII->get(NewOpc));
    if (IsLoad) {
      MIB.addReg(ChunkReg, RegState::Define)
         .addReg(TlpReg)
         .addImm(0)
         .addImm(ImmOff + CurByteOff)
         .addImm(0)
         .addImm(ModImm);
      if (IsLast) {
        MIB.addReg(OrigReg, RegState::ImplicitDefine);
      }
    } else {
      MIB.addReg(ChunkReg)
         .addImm(0)
         .addReg(TlpReg)
         .addImm(0)
         .addImm(ImmOff + CurByteOff)
         .addImm(0)
         .addImm(ModImm);
    }
    if (OrigMMO) {
      MIB.addMemOperand(
          MF.getMachineMemOperand(OrigMMO, CurByteOff, ChunkBits / 8));
    }

    RemBits -= ChunkBits;
    CurR += ChunkBits / 32;
    CurByteOff += static_cast<int64_t>(ChunkBits / 8);
  }

  MI.eraseFromParent();
  return true;
}

class MaliFIEliminationPass final : public MachineFunctionPass {
public:
  static char ID;
  MaliFIEliminationPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "PyLLVM MaliFIElimination"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    const auto *VTRI = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    bool Changed = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto It = MBB.begin(), End = MBB.end(); It != End;) {
        MachineInstr &MI = *It;
        auto NextIt = std::next(It);
        for (unsigned i = 0, e = MI.getNumOperands(); i < e; ++i) {
          if (MI.getOperand(i).isFI()) {
            if (!splitPseudoLoadStore(MBB, It, i, VTII, VTRI)) {
              VTRI->eliminateFrameIndex(It, /*SPAdj=*/0, i, /*RS=*/nullptr);
            }
            Changed = true;
            break;
          }
        }
        It = NextIt;
      }
    }
    return Changed;
  }
};

char MaliFIEliminationPass::ID = 0;

}  // namespace

MachineFunctionPass *createMaliFIEliminationPass() {
  return new MaliFIEliminationPass();
}

}  // namespace pyllvm
