#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/PassManager.h"

#include <vector>

namespace pyllvm_mali {

/* Mali::MaliOptimizeNode (libGLES_mali.so slot_rva=0x02f732d0).
 *
 * Algebraic peepholes on LLVM-IR:
 *   1. fneg(fneg(x)) -> x
 *   2. extractelement(insertelement(v, x, i32 K), i32 K) -> x
 *   3. @llvm.fma(a, b, c) with nsz & zero/one constant operands:
 *        fma(0, b, c) / fma(a, 0, c) -> c (when nsz)
 *        fma(a, b, 0) -> fmul a, b (when nsz)
 *        fma(1, b, c) -> fadd b, c; fma(a, 1, c) -> fadd a, c
 *   4. fpext half (@llvm.bifrost.{si,ui}tofp.te.f16.i16(x)) to float
 *        -> {si,ui}tofp i16 x to float
 *   5. @llvm.bifrost.{ui,si}tofp.te.f32.i32(zext/sext i16 x to i32)
 *        -> uitofp/sitofp i16 x to float
 *   6. Dead extractelement/insertelement cleanup for simplified chains.
 */
struct MaliOptimizeNodePass : public llvm::PassInfoMixin<MaliOptimizeNodePass> {
  static bool isZeroFP(llvm::Value *V) {
    if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V))
      return CFP->isZero();
    return false;
  }

  static bool isOneFP(llvm::Value *V) {
    if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V))
      return CFP->isExactlyValue(1.0);
    return false;
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool Changed = false;
    std::vector<llvm::Instruction *> ToErase;

    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;

        // 1. fneg(fneg(x)) -> x
        if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(I)) {
          if (UO->getOpcode() == llvm::Instruction::FNeg) {
            if (auto *Inner = llvm::dyn_cast<llvm::UnaryOperator>(UO->getOperand(0));
                Inner && Inner->getOpcode() == llvm::Instruction::FNeg) {
              UO->replaceAllUsesWith(Inner->getOperand(0));
              ToErase.push_back(UO);
              Changed = true;
              continue;
            }
          }
        }

        // 2. extractelement(insertelement(v, x, K), K) -> x
        if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(I)) {
          if (auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(EE->getVectorOperand())) {
            auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(EE->getIndexOperand());
            auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(IE->getOperand(2));
            if (C1 && C2 && C1->getZExtValue() == C2->getZExtValue()) {
              EE->replaceAllUsesWith(IE->getOperand(1));
              ToErase.push_back(EE);
              Changed = true;
              continue;
            }
          }
        }

        // 3. @llvm.fma.* algebraic simplifications
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (auto *Callee = CI->getCalledFunction()) {
            llvm::StringRef Name = Callee->getName();
            if (Callee->getIntrinsicID() == llvm::Intrinsic::fma &&
                CI->arg_size() == 3) {
              llvm::FastMathFlags FMF = CI->getFastMathFlags();
              llvm::Value *A = CI->getArgOperand(0);
              llvm::Value *B = CI->getArgOperand(1);
              llvm::Value *C = CI->getArgOperand(2);
              if (FMF.noSignedZeros() && (isZeroFP(A) || isZeroFP(B))) {
                CI->replaceAllUsesWith(C);
                ToErase.push_back(CI);
                Changed = true;
                continue;
              }
              if (FMF.noSignedZeros() && isZeroFP(C)) {
                llvm::IRBuilder<> IRB(CI);
                IRB.setFastMathFlags(FMF);
                llvm::Value *Mul = IRB.CreateFMul(A, B);
                CI->replaceAllUsesWith(Mul);
                ToErase.push_back(CI);
                Changed = true;
                continue;
              }
              if (isOneFP(A)) {
                llvm::IRBuilder<> IRB(CI);
                IRB.setFastMathFlags(FMF);
                llvm::Value *Add = IRB.CreateFAdd(B, C);
                CI->replaceAllUsesWith(Add);
                ToErase.push_back(CI);
                Changed = true;
                continue;
              }
              if (isOneFP(B)) {
                llvm::IRBuilder<> IRB(CI);
                IRB.setFastMathFlags(FMF);
                llvm::Value *Add = IRB.CreateFAdd(A, C);
                CI->replaceAllUsesWith(Add);
                ToErase.push_back(CI);
                Changed = true;
                continue;
              }
            }

            // 5. @llvm.bifrost.{ui,si}tofp.te.f32.i32(zext/sext i16 %x to i32)
            if ((Name == "llvm.bifrost.uitofp.te.f32.i32" ||
                 Name == "llvm.bifrost.sitofp.te.f32.i32") &&
                CI->arg_size() == 1) {
              bool IsSigned = (Name == "llvm.bifrost.sitofp.te.f32.i32");
              if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(CI->getArgOperand(0));
                  ZE && ZE->getSrcTy()->isIntegerTy(16)) {
                llvm::IRBuilder<> IRB(CI);
                llvm::Value *Conv = IRB.CreateUIToFP(ZE->getOperand(0), CI->getType());
                CI->replaceAllUsesWith(Conv);
                ToErase.push_back(CI);
                Changed = true;
                continue;
              }
              if (IsSigned) {
                if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(CI->getArgOperand(0));
                    SE && SE->getSrcTy()->isIntegerTy(16)) {
                  llvm::IRBuilder<> IRB(CI);
                  llvm::Value *Conv = IRB.CreateSIToFP(SE->getOperand(0), CI->getType());
                  CI->replaceAllUsesWith(Conv);
                  ToErase.push_back(CI);
                  Changed = true;
                  continue;
                }
              }
            }
          }
        }

        // 4. fpext half (@llvm.bifrost.{si,ui}tofp.te.f16.i16(x)) to float
        if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(I)) {
          if (FPE->getSrcTy()->isHalfTy() && FPE->getDestTy()->isFloatTy()) {
            if (auto *CI = llvm::dyn_cast<llvm::CallInst>(FPE->getOperand(0));
                CI && CI->arg_size() == 1) {
              if (auto *Callee = CI->getCalledFunction()) {
                llvm::StringRef Name = Callee->getName();
                if (Name == "llvm.bifrost.sitofp.te.f16.i16" ||
                    Name == "llvm.bifrost.uitofp.te.f16.i16") {
                  llvm::IRBuilder<> IRB(FPE);
                  llvm::Value *Conv = (Name == "llvm.bifrost.sitofp.te.f16.i16")
                                          ? IRB.CreateSIToFP(CI->getArgOperand(0), FPE->getType())
                                          : IRB.CreateUIToFP(CI->getArgOperand(0), FPE->getType());
                  FPE->replaceAllUsesWith(Conv);
                  ToErase.push_back(FPE);
                  Changed = true;
                  continue;
                }
              }
            }
          }
        }
      }
    }

    if (!Changed)
      return llvm::PreservedAnalyses::all();

    for (auto *I : ToErase)
      I->eraseFromParent();

    // Sweep dead extractelement / insertelement left behind by simplification.
    bool Dropped = true;
    while (Dropped) {
      Dropped = false;
      for (auto &BB : F) {
        for (auto It = BB.begin(); It != BB.end();) {
          llvm::Instruction *I = &*It++;
          if ((llvm::isa<llvm::ExtractElementInst>(I) ||
               llvm::isa<llvm::InsertElementInst>(I)) &&
              I->use_empty()) {
            I->eraseFromParent();
            Dropped = true;
          }
        }
      }
    }

    return llvm::PreservedAnalyses::none();
  }
};

}  // namespace pyllvm_mali
