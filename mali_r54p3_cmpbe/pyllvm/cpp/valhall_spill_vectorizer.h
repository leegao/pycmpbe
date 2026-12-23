#ifndef PYLLVM_VALHALL_SPILL_VECTORIZER_H
#define PYLLVM_VALHALL_SPILL_VECTORIZER_H

#include "llvm/CodeGen/MachineFunctionPass.h"

namespace pyllvm {

llvm::MachineFunctionPass *createValhallSpillVectorizerPass();

}  // namespace pyllvm

#endif  // PYLLVM_VALHALL_SPILL_VECTORIZER_H
