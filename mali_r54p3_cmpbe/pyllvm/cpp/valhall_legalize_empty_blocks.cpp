// ValhallLegalizeEmptyBlocks: native C++17 MachineFunctionPass mirroring
// (anonymous namespace)::ValhallLegalizeEmptyBlocks::runOnMachineFunction
// (libGLES_mali.so RVA 0x01f0a240).
//
// For each MachineBasicBlock:
//   1. Erase all TargetOpcode::IMPLICIT_DEF instructions.
//   2. If the block is now empty, emit `NOP 0`.

#include "valhall_target.h"

#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetOpcodes.h"

using namespace llvm;

namespace pyllvm {

namespace {

class ValhallLegalizeEmptyBlocksPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallLegalizeEmptyBlocksPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallLegalizeEmptyBlocks"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    if (!VTII) return false;

    bool changed = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto it = MBB.begin(), e = MBB.end(); it != e;) {
        MachineInstr &MI = *it++;
        if (MI.getOpcode() == TargetOpcode::IMPLICIT_DEF) {
          MI.eraseFromParent();
          changed = true;
        }
      }
      if (MBB.empty()) {
        unsigned nopOp = VTII->getNopOpcode();
        BuildMI(MBB, MBB.end(), DebugLoc(), VTII->get(nopOp)).addImm(0);
        changed = true;
      }
    }
    return changed;
  }
};

char ValhallLegalizeEmptyBlocksPass::ID = 0;

} // namespace

MachineFunctionPass *createValhallLegalizeEmptyBlocksPass() {
  return new ValhallLegalizeEmptyBlocksPass();
}

} // namespace pyllvm
