#ifndef PYLLVM_VALHALL_FINALIZE_H
#define PYLLVM_VALHALL_FINALIZE_H

#include "llvm/CodeGen/MachineFunctionPass.h"

namespace pyllvm {

/// Native C++17 MachineFunctionPass mirroring ValhallFinalize::runOnMachineFunction
/// (libGLES_mali.so RVA 0x1e6bc10): 3-slot greedy scoreboard allocation, wait mask
/// placement + dead-wait elimination, control-flow modifiers (END/RECONVERGE/SKIP),
/// subregister opcode canonicalization, and final kill-flag propagation.
llvm::MachineFunctionPass *createValhallFinalizePass();

}  // namespace pyllvm

#endif  // PYLLVM_VALHALL_FINALIZE_H
