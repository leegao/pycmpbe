#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

#include <vector>

namespace pyllvm_mali {

/* Mali::ValhallPromotePrecision (libGLES_mali.so 0x1f967b0):
 *   1. Eliminates single-use `fpext half (fptrunc float %x to half) to float`.
 *   2. Promotes single-use `half` fadd/fsub/fmul whose operands come from
 *      `fptrunc float -> half` (or ConstantFP) and whose sole user is
 *      `fpext half -> float` directly to `float` arithmetic.
 */
struct ValhallPromotePrecisionPass
    : public llvm::PassInfoMixin<ValhallPromotePrecisionPass> {
  static llvm::Value *promoteHalfOperand(llvm::Value *V, llvm::Type *F32) {
    if (auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(V)) {
      if (FT->getSrcTy()->isFloatTy() && FT->getDestTy()->isHalfTy())
        return FT->getOperand(0);
      return nullptr;
    }
    if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V)) {
      llvm::APFloat Val = CFP->getValueAPF();
      bool LosesInfo = false;
      Val.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
                  &LosesInfo);
      return llvm::ConstantFP::get(F32, Val);
    }
    return nullptr;
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool Changed = false;
    llvm::Type *F32 = llvm::Type::getFloatTy(F.getContext());
    std::vector<llvm::Instruction *> MaybeDead;

    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(&*It++);
        if (!FPE || !FPE->getSrcTy()->isHalfTy() || !FPE->getDestTy()->isFloatTy())
          continue;
        llvm::Value *Src = FPE->getOperand(0);
        if (auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(Src)) {
          if (FT->getSrcTy()->isFloatTy() && FT->hasOneUse()) {
            FPE->replaceAllUsesWith(FT->getOperand(0));
            FPE->eraseFromParent();
            FT->eraseFromParent();
            Changed = true;
            continue;
          }
        }
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Src)) {
          unsigned Opc = BO->getOpcode();
          if ((Opc == llvm::Instruction::FAdd || Opc == llvm::Instruction::FSub ||
               Opc == llvm::Instruction::FMul) &&
              BO->hasOneUse()) {
            llvm::Value *A = promoteHalfOperand(BO->getOperand(0), F32);
            llvm::Value *B = promoteHalfOperand(BO->getOperand(1), F32);
            if (A && B) {
              llvm::IRBuilder<> IRB(FPE);
              IRB.setFastMathFlags(BO->getFastMathFlags());
              llvm::Value *NewBO = IRB.CreateBinOp(
                  static_cast<llvm::Instruction::BinaryOps>(Opc), A, B);
              auto *Op0I = llvm::dyn_cast<llvm::Instruction>(BO->getOperand(0));
              auto *Op1I = llvm::dyn_cast<llvm::Instruction>(BO->getOperand(1));
              FPE->replaceAllUsesWith(NewBO);
              FPE->eraseFromParent();
              BO->eraseFromParent();
              if (Op0I) MaybeDead.push_back(Op0I);
              if (Op1I) MaybeDead.push_back(Op1I);
              Changed = true;
            }
          }
        }
      }
    }

    for (auto *I : MaybeDead) {
      if (I->use_empty())
        I->eraseFromParent();
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
