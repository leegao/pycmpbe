#ifndef PYLLVM_MALI_FI_ELIMINATION_H
#define PYLLVM_MALI_FI_ELIMINATION_H

#include "llvm/CodeGen/MachineFunctionPass.h"

namespace pyllvm {

/// Native C++17 MachineFunctionPass mirroring MaliFIElimination: replaces
/// FrameIndex operands (%stack.N) with $threadlocalpointer + stack offset.
llvm::MachineFunctionPass *createMaliFIEliminationPass();

}  // namespace pyllvm

#endif  // PYLLVM_MALI_FI_ELIMINATION_H
