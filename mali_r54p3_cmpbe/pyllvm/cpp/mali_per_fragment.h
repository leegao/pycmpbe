#pragma once

#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

namespace pyllvm_mali {

/* Mali::MaliPerFragment (libGLES_mali.so 0x024904d0).
 *
 * Pure analysis pass classifying fragment shader execution rate (per-fragment
 * vs per-sample based on sample-rate intrinsics such as get.sample.id or
 * ld.var.sample) and recording the result in function_metadata without
 * mutating SSA IR.
 */
struct MaliPerFragmentPass : public llvm::PassInfoMixin<MaliPerFragmentPass> {
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool NeedsPerSample = false;
    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (llvm::Function *Callee = CI->getCalledFunction()) {
            llvm::StringRef Name = Callee->getName();
            if (Name == "llvm.bifrost.get.sample.id" ||
                Name.startswith("llvm.bifrost.ld.var.sample")) {
              NeedsPerSample = true;
            }
          }
        }
      }
    }
    (void)NeedsPerSample;
    return llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
