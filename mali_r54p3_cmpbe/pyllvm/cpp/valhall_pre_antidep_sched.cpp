// ValhallPreAntiDepSched: native C++17 MachineFunctionPass mirroring
// (anonymous namespace)::ValhallPreAntiDepSched::runOnMachineFunction
// (libGLES_mali.so RVA 0x1f372f0, helper lambda __3 at 0x1f37c80).
//
// Operates strictly on the entry MachineBasicBlock (MF.front()):
//   1. Collects two lists in forward order:
//        - ldVarList (MPKind 0xe: LD_VAR* except LD_VAR_SPECIAL*): every
//          explicit source operand (op 1..N-1) is an immediate, a uniform
//          register ($ud0..63, $ur0..127, $uh0..255), or reserved in MRI.
//        - texList (MPKind 0xb: TEX_*): operand 3 is an immediate, uniform
//          register, or reserved in MRI.
//   2. Hoists each MI in ldVarList upward past non-conflicting instructions
//      (stopping at PSEUDO_ATEST*, ATEST*, DISCARD*, ZS_EMIT*, or any MI
//      with a WAR/WAW/RAW register overlap against MI's implicit operands +
//      op0). If unobstructed to MBB.begin(), moves MI to MBB.begin().
//   3. Hoists each MI in texList upward with the same barrier and overlap
//      checks against MI's implicit operands + op0 + op1. Per 0x1f37a60,
//      only splices when stopped by a preceding instruction inside MBB.

#include "valhall_target.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"

#include <cstring>

using namespace llvm;

namespace pyllvm {

namespace {

static bool isLDVarMPKind(StringRef name) {
  return name.startswith("LD_VAR") && !name.startswith("LD_VAR_SPECIAL");
}

static bool isTexMPKind(StringRef name) {
  return name.startswith("TEX_");
}

static bool isPreAntiDepBarrier(StringRef name) {
  if (name == "PSEUDO_ATEST" || name == "PSEUDO_ATEST_XHX") return true;
  if (name.startswith("ATEST")) return true;
  if (name.startswith("DISCARD")) return true;
  if (name.startswith("ZS_EMIT")) return true;
  return false;
}

static bool isUniformOrReservedReg(Register reg,
                                   const ValhallRegisterInfo *VTRI,
                                   const MachineRegisterInfo &MRI) {
  if (!reg.isPhysical()) return false;
  if (MRI.isReserved(reg)) return true;
  const char *rname = VTRI->getName(reg);
  if (!rname) return false;
  // Matches 0x1f372f0 ranges: UD0..UD63, UR0..UR127, UH0..UH255.
  if (rname[0] == 'u' &&
      (rname[1] == 'r' || rname[1] == 'd' || rname[1] == 'h') &&
      rname[2] >= '0' && rname[2] <= '9') {
    return true;
  }
  return false;
}

static bool isConstOrUniformOperand(const MachineOperand &MO,
                                    const ValhallRegisterInfo *VTRI,
                                    const MachineRegisterInfo &MRI) {
  if (MO.isImm()) return true;
  if (MO.isReg()) {
    return isUniformOrReservedReg(MO.getReg(), VTRI, MRI);
  }
  return false;
}

// Mirrors lambda __3 (0x1f37c80): returns true iff `Cur` has NO register
// conflict with `Deps` (safe to hoist past `Cur`).
static bool canHoistPast(const MachineInstr &Cur,
                         const SmallVectorImpl<MachineOperand> &Deps,
                         const TargetRegisterInfo *TRI) {
  if (Cur.getNumOperands() == 0 || Deps.empty()) return true;
  for (const MachineOperand &CO : Cur.operands()) {
    if (!CO.isReg()) continue;
    Register cReg = CO.getReg();
    if (!cReg.isValid()) continue;
    if (!CO.isDef()) {
      // Cur reads cReg: conflicts with any DEF in Deps (WAR).
      for (const MachineOperand &DO : Deps) {
        if (!DO.isReg() || !DO.isDef()) continue;
        Register dReg = DO.getReg();
        if (!dReg.isValid()) continue;
        if (cReg == dReg || (cReg.isPhysical() && dReg.isPhysical() &&
                             TRI->regsOverlap(cReg, dReg))) {
          return false;
        }
      }
    } else {
      // Cur writes cReg: conflicts with any DEF or USE in Deps (WAW / RAW).
      for (const MachineOperand &DO : Deps) {
        if (!DO.isReg()) continue;
        Register dReg = DO.getReg();
        if (!dReg.isValid()) continue;
        if (cReg == dReg || (cReg.isPhysical() && dReg.isPhysical() &&
                             TRI->regsOverlap(cReg, dReg))) {
          return false;
        }
      }
    }
  }
  return true;
}

class ValhallPreAntiDepSchedPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallPreAntiDepSchedPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallPreAntiDepSched"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (MF.empty()) return false;

    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    const auto *VTRI = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    if (!VTII || !VTRI) return false;

    const MachineRegisterInfo &MRI = MF.getRegInfo();
    MachineBasicBlock &EntryMBB = MF.front();

    SmallVector<MachineInstr *, 16> ldVarList;
    SmallVector<MachineInstr *, 16> texList;

    for (MachineInstr &MI : EntryMBB) {
      const char *rawName = VTII->getOpcodeName(MI.getOpcode());
      StringRef name = rawName ? StringRef(rawName) : StringRef();
      if (isTexMPKind(name)) {
        if (MI.getNumOperands() > 3 &&
            isConstOrUniformOperand(MI.getOperand(3), VTRI, MRI)) {
          texList.push_back(&MI);
        }
      } else if (isLDVarMPKind(name)) {
        unsigned nExpl = MI.getNumExplicitOperands();
        bool allConst = true;
        for (unsigned i = 1; i < nExpl; ++i) {
          if (!isConstOrUniformOperand(MI.getOperand(i), VTRI, MRI)) {
            allConst = false;
            break;
          }
        }
        if (allConst) {
          ldVarList.push_back(&MI);
        }
      }
    }

    // Phase 1: Hoist LD_VAR* instructions (0x1f37540..0x1f37840).
    for (MachineInstr *MI : ldVarList) {
      SmallVector<MachineOperand, 8> deps;
      unsigned nExpl = MI->getNumExplicitOperands();
      for (unsigned i = nExpl; i < MI->getNumOperands(); ++i) {
        deps.push_back(MI->getOperand(i));
      }
      if (MI->getNumOperands() > 0) {
        deps.push_back(MI->getOperand(0));
      }

      auto it = MachineBasicBlock::iterator(MI);
      bool hitBegin = false;
      MachineBasicBlock::iterator stopIt = it;
      while (true) {
        if (it == EntryMBB.begin()) {
          hitBegin = true;
          break;
        }
        --it;
        const char *rawCur = VTII->getOpcodeName(it->getOpcode());
        StringRef curName = rawCur ? StringRef(rawCur) : StringRef();
        if (isPreAntiDepBarrier(curName) || !canHoistPast(*it, deps, VTRI)) {
          stopIt = it;
          break;
        }
      }

      if (hitBegin) {
        if (MachineBasicBlock::iterator(MI) != EntryMBB.begin()) {
          EntryMBB.splice(EntryMBB.begin(), &EntryMBB, MI);
        }
      } else {
        auto insertPos = std::next(stopIt);
        if (insertPos != MachineBasicBlock::iterator(MI)) {
          EntryMBB.splice(insertPos, &EntryMBB, MI);
        }
      }
    }

    // Phase 2: Hoist TEX_* instructions (0x1f37880..0x1f37c20).
    for (MachineInstr *MI : texList) {
      SmallVector<MachineOperand, 8> deps;
      unsigned nExpl = MI->getNumExplicitOperands();
      for (unsigned i = nExpl; i < MI->getNumOperands(); ++i) {
        deps.push_back(MI->getOperand(i));
      }
      if (MI->getNumOperands() > 0) {
        deps.push_back(MI->getOperand(0));
      }
      if (MI->getNumOperands() > 1) {
        deps.push_back(MI->getOperand(1));
      }

      auto it = MachineBasicBlock::iterator(MI);
      bool hitBegin = false;
      MachineBasicBlock::iterator stopIt = it;
      while (true) {
        if (it == EntryMBB.begin()) {
          hitBegin = true;
          break;
        }
        --it;
        const char *rawCur = VTII->getOpcodeName(it->getOpcode());
        StringRef curName = rawCur ? StringRef(rawCur) : StringRef();
        if (isPreAntiDepBarrier(curName) || !canHoistPast(*it, deps, VTRI)) {
          stopIt = it;
          break;
        }
      }

      if (!hitBegin) {
        auto insertPos = std::next(stopIt);
        if (insertPos != MachineBasicBlock::iterator(MI)) {
          EntryMBB.splice(insertPos, &EntryMBB, MI);
        }
      }
    }

    return true;
  }
};

char ValhallPreAntiDepSchedPass::ID = 0;

} // namespace

MachineFunctionPass *createValhallPreAntiDepSchedPass() {
  return new ValhallPreAntiDepSchedPass();
}

} // namespace pyllvm
