#pragma once

#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

#include <vector>

namespace pyllvm_mali {

/* Mali::ValhallSIMDConv (libGLES_mali.so 0x1f9ab40):
 *   1. Eliminates round-trip `bitcast i32 (bitcast <2 x half> %x to i32) to <2 x half>`.
 *   2. Eliminates redundant `fpext <2 x half> (fptrunc <2 x float> %x to <2 x half>) to <2 x float>`.
 */
struct ValhallSIMDConvPass : public llvm::PassInfoMixin<ValhallSIMDConvPass> {
  static bool isV2Half(llvm::Type *T) {
    auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(T);
    return VT && VT->getNumElements() == 2 && VT->getElementType()->isHalfTy();
  }
  static bool isV2Float(llvm::Type *T) {
    auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(T);
    return VT && VT->getNumElements() == 2 && VT->getElementType()->isFloatTy();
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool Changed = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(I)) {
          if (isV2Half(FPE->getSrcTy()) && isV2Float(FPE->getDestTy())) {
            if (auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(FPE->getOperand(0));
                FT && isV2Float(FT->getSrcTy()) && isV2Half(FT->getDestTy())) {
              FPE->replaceAllUsesWith(FT->getOperand(0));
              FPE->eraseFromParent();
              Changed = true;
              continue;
            }
          }
        } else if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(I)) {
          if (BC->getSrcTy()->isIntegerTy(32) && isV2Half(BC->getDestTy())) {
            if (auto *BC0 = llvm::dyn_cast<llvm::BitCastInst>(BC->getOperand(0));
                BC0 && isV2Half(BC0->getSrcTy()) && BC0->getDestTy()->isIntegerTy(32)) {
              BC->replaceAllUsesWith(BC0->getOperand(0));
              BC->eraseFromParent();
              Changed = true;
              continue;
            }
          }
        }
      }
    }
    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

/* Mali::MaliOptimizeBarrier (libGLES_mali.so 0x24880f0):
 * Eliminates redundant consecutive `@llvm.bifrost.barrier*` calls within a
 * basic block when no memory-accessing or side-effecting instruction intervenes.
 */
struct MaliOptimizeBarrierPass
    : public llvm::PassInfoMixin<MaliOptimizeBarrierPass> {
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool Changed = false;
    for (auto &BB : F) {
      bool BarrierActive = false;
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (auto *Callee = CI->getCalledFunction();
              Callee && Callee->getName().startswith("llvm.bifrost.barrier")) {
            if (BarrierActive) {
              CI->eraseFromParent();
              Changed = true;
              continue;
            }
            BarrierActive = true;
            continue;
          }
        }
        if (I->mayReadOrWriteMemory() || I->mayHaveSideEffects()) {
          BarrierActive = false;
        }
      }
    }
    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
