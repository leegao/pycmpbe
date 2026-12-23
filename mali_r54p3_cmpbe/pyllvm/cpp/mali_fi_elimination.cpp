// MaliFIElimination: native C++17 MachineFunctionPass lowering FrameIndex
// operands (%stack.N) via ValhallRegisterInfo::eliminateFrameIndex.

#include "mali_fi_elimination.h"
#include "valhall_target.h"

#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"

using namespace llvm;

namespace pyllvm {

namespace {

class MaliFIEliminationPass final : public MachineFunctionPass {
public:
  static char ID;
  MaliFIEliminationPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "PyLLVM MaliFIElimination"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
    bool Changed = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto It = MBB.begin(), End = MBB.end(); It != End;) {
        MachineInstr &MI = *It;
        auto NextIt = std::next(It);
        for (unsigned i = 0, e = MI.getNumOperands(); i < e; ++i) {
          if (MI.getOperand(i).isFI()) {
            TRI->eliminateFrameIndex(It, /*SPAdj=*/0, i, /*RS=*/nullptr);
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
