#ifndef PYLLVM_VALHALL_INSTRUCTION_PATCHER_H
#define PYLLVM_VALHALL_INSTRUCTION_PATCHER_H

#include "llvm/CodeGen/MachineFunctionPass.h"

namespace pyllvm {

llvm::MachineFunctionPass *createValhallInstructionPatcherPass();

}  // namespace pyllvm

#endif  // PYLLVM_VALHALL_INSTRUCTION_PATCHER_H
