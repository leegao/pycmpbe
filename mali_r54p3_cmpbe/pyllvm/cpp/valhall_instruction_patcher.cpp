// ValhallInstructionPatcher — C++17 reimplementation of libGLES_mali.so
// _anonymous_namespace_::ValhallInstructionPatcher::runOnMachineFunction (0x1f009e0).
//
// Post-RA pass executing after ExpandPostRA (MIR #57):
//   1. Strips `killed` flags from all register operands.
//   2. Folds `VARYING_MODE_UPDATE` into the first `LD_VAR_IMM_W_*` (converting
//      `implicit $hiddenreg` -> `implicit-def $hiddenreg`) and rewrites trailing
//      `[320, 288]` modifiers to `[274]` (MOD_VAR_NO_MODE) on all subsequent
//      `LD_VAR_IMM_W_*` instructions function-wide.
//   3. Strips super-register `implicit-def` operands on `MOV_i32` / `SWZ_HH_v2i16`
//      left behind by wide-register `copyPhysReg` expansion.
//   4. Calls `setForceModifier` (appends modifier 108 / MOD_FORCE, packed 110593)
//      on all `STORE_i*` instructions (base opcode 199 / opcodes 0x324..0x32b).
//   5. Lowers any residual physical `COPY` via `ValhallInstrInfo::copyPhysReg`.
//   6. Expands `PSEUDO_CALL_BLEND_IND_i32` (0x78f) and
//      `PSEUDO_CALL_BLEND_IND_NORET_i32` (0x790) into stack-pointer init
//      (`$r52/$r53`), return-PC setup (`$r54`), and `CALL_NOSTACK` /
//      `CALL_NOSTACK_NORET_BLEND`.

#include "valhall_instruction_patcher.h"
#include "valhall_target.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineOperand.h"

#include <cstdint>

using namespace llvm;

namespace pyllvm {
namespace {

constexpr uint32_t kModForce = 108u;       // 0x6c -> packed single mod = 110593
constexpr uint32_t kModVarNoMode = 274u;   // 0x112
constexpr uint32_t kModVarMode0 = 320u;    // 0x140
constexpr uint32_t kModVarMode1 = 288u;    // 0x120

static SmallVector<uint32_t, 8> unpackValhallMods(uint64_t val) {
  SmallVector<uint32_t, 8> mods;
  unsigned count = static_cast<unsigned>(val & 0x3FFu);
  if (count == 0 || count > 6) return mods;
  for (unsigned k = 0; k < count; ++k) {
    mods.push_back(static_cast<uint32_t>((val >> (10u + 9u * k)) & 0x1FFu));
  }
  return mods;
}

static int64_t packValhallMods(ArrayRef<uint32_t> mods) {
  if (mods.empty()) return 0;
  uint64_t val = static_cast<uint64_t>(mods.size() & 0x3FFu);
  for (unsigned k = 0; k < mods.size() && k < 6; ++k) {
    val |= (static_cast<uint64_t>(mods[k] & 0x1FFu) << (10u + 9u * k));
  }
  return static_cast<int64_t>(val);
}

class ValhallInstructionPatcherPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallInstructionPatcherPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallInstructionPatcher"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (MF.getRegInfo().getNumVirtRegs() != 0) {
      return false;
    }

    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    const auto *VTRI = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    if (!VTII || !VTRI) return false;

    const MCRegister hiddenReg = VTRI->lookupPhysReg("hiddenreg");
    const MCRegister regR52 = VTRI->lookupPhysReg("r52");
    const MCRegister regR53 = VTRI->lookupPhysReg("r53");
    const MCRegister regR54 = VTRI->lookupPhysReg("r54");
    const MCRegister regD26 = VTRI->lookupPhysReg("d26");
    const MCRegister regTLP0 = VTRI->lookupPhysReg("threadlocalpointerw0");
    const MCRegister regTLP1 = VTRI->lookupPhysReg("threadlocalpointerw1");
    const MCRegister regPCW0 = VTRI->lookupPhysReg("pcw0");

    // Function-wide check for VARYING_MODE_UPDATE.
    bool hasVMU = false;
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        if (StringRef(VTII->getOpcodeName(MI.getOpcode())) ==
            "VARYING_MODE_UPDATE") {
          hasVMU = true;
          break;
        }
      }
      if (hasVMU) break;
    }

    bool changed = false;
    bool needFirstLdVar = false;

    // Compute 16-byte aligned frame size for emitStackInit (0x1f01a00).
    // Prefer PEI's persisted MFI.getStackSize() (ValhallSpillVectorizer updates
    // object offsets without shrinking MFI.getStackSize()).
    const MachineFrameInfo &MFI = MF.getFrameInfo();
    uint64_t stackSize = MFI.getStackSize();
    if (stackSize == 0)
    for (int fi = MFI.getObjectIndexBegin(); fi < MFI.getObjectIndexEnd(); ++fi) {
      if (MFI.isDeadObjectIndex(fi)) continue;
      int64_t sz = MFI.getObjectSize(fi);
      if (sz <= 0) continue;
      int64_t off = MFI.getObjectOffset(fi);
      uint64_t end = (off > 0 ? static_cast<uint64_t>(off) : 0ULL) +
                     static_cast<uint64_t>(sz);
      if (end > stackSize) stackSize = end;
    }
    if (stackSize > 0) {
      stackSize = (stackSize + 15ULL) & ~15ULL;
    }

    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : make_early_inc_range(MBB)) {
        // 1. Strip `killed` flags on all register operands.
        for (MachineOperand &MO : MI.operands()) {
          if (MO.isReg() && MO.isKill()) {
            MO.setIsKill(false);
            changed = true;
          }
        }

        // 1b. Erase post-RA KILL pseudo instructions (0x1f009e0).
        if (MI.isKill()) {
          MI.eraseFromParent();
          changed = true;
          continue;
        }

        const StringRef opName(VTII->getOpcodeName(MI.getOpcode()));

        // 2. Delete VARYING_MODE_UPDATE (folded into next LD_VAR_IMM_W_*).
        if (opName == "VARYING_MODE_UPDATE") {
          needFirstLdVar = true;
          MI.eraseFromParent();
          changed = true;
          continue;
        }

        // 3. Function-wide LD_VAR_IMM_W_* patching when VARYING_MODE_UPDATE was present.
        if (hasVMU && opName.startswith("LD_VAR_IMM_W_")) {
          if (needFirstLdVar) {
            needFirstLdVar = false;
            if (hiddenReg.isValid()) {
              for (MachineOperand &MO : MI.operands()) {
                if (MO.isReg() && MO.getReg() == hiddenReg &&
                    MO.isImplicit() && !MO.isDef()) {
                  MO.setIsDef(true);
                  changed = true;
                }
              }
            }
          } else {
            // Subsequent LD_VAR_IMM_W_*: replace trailing [320, 288] with [274].
            unsigned numExp = MI.getNumExplicitOperands();
            for (int i = static_cast<int>(numExp) - 1; i >= 0; --i) {
              MachineOperand &MO = MI.getOperand(i);
              if (!MO.isImm()) continue;
              uint64_t immVal = static_cast<uint64_t>(MO.getImm());
              if (immVal <= (1ULL << 30)) continue;
              auto mods = unpackValhallMods(immVal);
              if (mods.size() >= 2 &&
                  mods[mods.size() - 2] == kModVarMode0 &&
                  mods[mods.size() - 1] == kModVarMode1) {
                mods.pop_back();
                mods.back() = kModVarNoMode;
                MO.setImm(packValhallMods(mods));
                changed = true;
              }
              break;
            }
          }
        }

        // 4. Strip super-register `implicit-def` operands on MOV_i32 / SWZ_HH_v2i16.
        if ((opName == "MOV_i32" || opName == "SWZ_HH_v2i16") &&
            MI.getNumOperands() > 1 && MI.getOperand(0).isReg() &&
            MI.getOperand(0).isDef() && MI.getOperand(0).getReg().isPhysical()) {
          MCRegister def0 = MI.getOperand(0).getReg().asMCReg();
          for (int i = static_cast<int>(MI.getNumOperands()) - 1; i >= 1; --i) {
            const MachineOperand &MO = MI.getOperand(i);
            if (MO.isReg() && MO.isImplicit() && MO.isDef() &&
                MO.getReg().isPhysical() &&
                VTRI->isSuperRegister(def0, MO.getReg().asMCReg())) {
              MI.removeOperand(i);
              changed = true;
            }
          }
        }

        // 5. setForceModifier on stack-slot (FI) STORE_i* instructions (0x1f009e0 lines 1060 & 1433).
        if (opName.startswith("STORE_") &&
            MI.getNumExplicitOperands() >= 3 && MI.getOperand(2).isFI()) {
          unsigned numExp = MI.getNumExplicitOperands();
          for (int i = static_cast<int>(numExp) - 1; i >= 0; --i) {
            MachineOperand &MO = MI.getOperand(i);
            if (!MO.isImm()) break;
            uint64_t immVal = static_cast<uint64_t>(MO.getImm());
            auto mods = unpackValhallMods(immVal);
            if (!llvm::is_contained(mods, kModForce) && mods.size() < 6) {
              mods.push_back(kModForce);
              MO.setImm(packValhallMods(mods));
              changed = true;
            }
            break;
          }
        }

        // 5b. Expand IMM_SEQUENCE_* (restoreMovImmRemat @ 0x1f009e0 line 244).
        if (opName.startswith("IMM_SEQUENCE_") && MI.getNumOperands() >= 3 &&
            MI.getOperand(0).isReg() && MI.getOperand(0).isDef() &&
            MI.getOperand(0).getReg().isPhysical()) {
          MCRegister dstReg = MI.getOperand(0).getReg().asMCReg();
          const DebugLoc DL = MI.getDebugLoc();
          auto InsertPt = MI.getIterator();
          unsigned numExp = MI.getNumExplicitOperands();
          for (unsigned i = 1; i + 1 < numExp; i += 2) {
            const MachineOperand &immMO = MI.getOperand(i);
            const MachineOperand &subMO = MI.getOperand(i + 1);
            if (!immMO.isImm() || !subMO.isImm()) continue;
            unsigned sidx = static_cast<unsigned>(subMO.getImm());
            MCRegister subReg = VTRI->getSubReg(dstReg, sidx);
            if (!subReg.isValid()) continue;
            BuildMI(MBB, InsertPt, DL, VTII->get(VTII->getMovImmI32Opcode()), subReg)
                .addImm(immMO.getImm())
                .addImm(0)
                .addImm(0);
          }
          MI.eraseFromParent();
          changed = true;
          continue;
        }

        // 6. Lower residual physical COPY -> MOV_i32 via copyPhysReg.
        if (MI.isCopy() && MI.getNumOperands() >= 2 &&
            MI.getOperand(0).isReg() && MI.getOperand(1).isReg() &&
            MI.getOperand(0).getReg().isPhysical() &&
            MI.getOperand(1).getReg().isPhysical()) {
          VTII->copyPhysReg(MBB, MI.getIterator(), MI.getDebugLoc(),
                            MI.getOperand(0).getReg().asMCReg(),
                            MI.getOperand(1).getReg().asMCReg(), false);
          MI.eraseFromParent();
          changed = true;
          continue;
        }

        // 7. Lower PSEUDO_CALL_BLEND_IND_i32 (0x78f) & PSEUDO_CALL_BLEND_IND_NORET_i32 (0x790).
        const bool isBlendRet = (opName == "PSEUDO_CALL_BLEND_IND_i32");
        const bool isBlendNoRet = (opName == "PSEUDO_CALL_BLEND_IND_NORET_i32");
        if (isBlendRet || isBlendNoRet) {
          const DebugLoc DL = MI.getDebugLoc();
          auto InsertPt = MI.getIterator();

          // emitStackInit when !needsStackPointer(MF):
          //   $r52 = MOV_i32 $threadlocalpointerw0, 0, 0
          //   $r53 = MOV_i32 $threadlocalpointerw1, 0, 0
          if (regR52.isValid() && regR53.isValid() &&
              regTLP0.isValid() && regTLP1.isValid()) {
            if (stackSize > 0) {
              BuildMI(MBB, InsertPt, DL, VTII->get(VTII->getIAddImmI32Opcode()), regR52)
                  .addReg(regTLP0)
                  .addImm(0)
                  .addImm(static_cast<int64_t>(stackSize))
                  .addImm(0)
                  .addImm(0);
            } else {
              BuildMI(MBB, InsertPt, DL, VTII->get(VTII->getMovI32Opcode()), regR52)
                  .addReg(regTLP0)
                  .addImm(0)
                  .addImm(0);
            }
            BuildMI(MBB, InsertPt, DL, VTII->get(VTII->getMovI32Opcode()), regR53)
                .addReg(regTLP1)
                .addImm(0)
                .addImm(0);
          }

          // Return address / zero setup in $r54:
          if (isBlendRet && regR54.isValid() && regPCW0.isValid()) {
            BuildMI(MBB, InsertPt, DL, VTII->get(VTII->getIAddImmI32Opcode()), regR54)
                .addReg(regPCW0)
                .addImm(0)
                .addImm(8)
                .addImm(0)
                .addImm(0);
          } else if (isBlendNoRet && regR54.isValid()) {
            BuildMI(MBB, InsertPt, DL, VTII->get(VTII->getMovImmI32Opcode()), regR54)
                .addImm(0)
                .addImm(0)
                .addImm(0);
          }

          const unsigned callOp = isBlendRet
              ? VTII->getCallNoStackOpcode()
              : VTII->getCallNoStackNoRetBlendOpcode();
          MachineInstrBuilder CallMIB = BuildMI(MBB, InsertPt, DL, VTII->get(callOp));

          // Copy explicit descriptor operand 0 (stripping kill), then 0, 0.
          if (MI.getNumOperands() > 0) {
            MachineOperand op0 = MI.getOperand(0);
            if (op0.isReg()) op0.setIsKill(false);
            CallMIB.add(op0);
          }
          CallMIB.addImm(0);
          CallMIB.addImm(0);

          // Add `implicit $r54` before copying implicit operands.
          if (regR54.isValid()) {
            CallMIB.addReg(regR54, RegState::Implicit);
          }

          // Copy implicit operands from pseudo, skipping `implicit-def $d26`
          // (removed at 0x1f01a78) and appending `implicit $d26` at the end
          // when stack init was emitted.
          for (unsigned i = MI.getNumExplicitOperands(); i < MI.getNumOperands(); ++i) {
            const MachineOperand &MO = MI.getOperand(i);
            if (MO.isReg() && MO.isImplicit() && MO.isDef() &&
                regD26.isValid() && MO.getReg() == regD26) {
              continue;
            }
            CallMIB.add(MO);
          }
          if (regD26.isValid()) {
            CallMIB.addReg(regD26, RegState::Implicit);
          }

          MI.eraseFromParent();
          changed = true;
          continue;
        }
      }
    }

    return changed;
  }
};

char ValhallInstructionPatcherPass::ID = 0;

}  // namespace

MachineFunctionPass *createValhallInstructionPatcherPass() {
  return new ValhallInstructionPatcherPass();
}

}  // namespace pyllvm
