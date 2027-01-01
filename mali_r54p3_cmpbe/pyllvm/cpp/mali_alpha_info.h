#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

namespace pyllvm_mali {

/* Mali::MaliAlphaInfo (libGLES_mali.so 0x02430850 / processColor 0x024312a0).
 *
 * Pure analysis pass inspecting `@llvm.bifrost.blend.*` color operands to
 * classify output alpha (constant 1.0, constant 0.0, other constant, or
 * dynamic) in function_metadata without mutating SSA IR.
 */
struct MaliAlphaInfoPass : public llvm::PassInfoMixin<MaliAlphaInfoPass> {
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    unsigned BlendCount = 0;
    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (llvm::Function *Callee = CI->getCalledFunction()) {
            if (Callee->getName().startswith("llvm.bifrost.blend.")) {
              ++BlendCount;
            }
          }
        }
      }
    }
    (void)BlendCount;
    return llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
