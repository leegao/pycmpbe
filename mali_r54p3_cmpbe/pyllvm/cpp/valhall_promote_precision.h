#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Transforms/Utils/Local.h"

namespace pyllvm_mali {

/* Mali::ValhallPromotePrecision (libGLES_mali.so 0x01f967b0):
 * Grounded in r2ghidra (pdg) decompilation of:
 *   - llvm::Mali::ValhallPromotePrecision::run (0x01f967b0)
 *   - ValhallPromotePrecisionImpl::promoteInst (0x01f97860)
 *   - ValhallPromotePrecisionImpl::promoteOperand (0x01f9a060)
 *   - ValhallPromotePrecisionImpl::operandNeedsTruncInst (0x01f98430)
 *   - ValhallPromotePrecisionImpl::anyUserNeedsExtraInst (0x01f99910)
 *   - outputNeedsExtraInst (0x01f99b30)
 *   - ValhallTTIImpl::isFPExtFree (0x01f698d0)
 *   - ValhallTTIImpl::hasWideningInputModifier (0x01f6ce90)
 *
 * Promotes scalar `half` instructions (FNeg, FAdd, FSub, FMul, FCmp, PHI,
 * Select, and FP intrinsics fabs/fma/minnum/maxnum/minimum/maximum) to `float`
 * whenever:
 *   1. Any user is an `fpext half -> float` whose own user does not have a free
 *      Valhall widening input modifier (`!isFPExtFree(UU)` or minnum/maxnum), OR
 *   2. Any operand comes from an `fptrunc float -> half` whose producer does not
 *      have a free Valhall narrowing output modifier (`operandNeedsTruncInst`), OR
 *   3. A `select half` has an `fcmp float` condition (free-standing half select
 *      fed by an f32 comparison).
 *
 * Runs unhooked in libGLES_mali.so between MaliOptimizeNode(2) and MaliIC(2).
 */
struct ValhallPromotePrecisionPass
    : public llvm::PassInfoMixin<ValhallPromotePrecisionPass> {

  static bool isPromotableIntrinsic(const llvm::IntrinsicInst *II) {
    switch (II->getIntrinsicID()) {
      case llvm::Intrinsic::fabs:
      case llvm::Intrinsic::fma:
      case llvm::Intrinsic::fmuladd:
      case llvm::Intrinsic::minnum:
      case llvm::Intrinsic::maxnum:
      case llvm::Intrinsic::minimum:
      case llvm::Intrinsic::maximum:
        return true;
      default:
        return false;
    }
  }

  static bool canPromote(const llvm::Instruction *I) {
    if (!I) return false;
    unsigned Opc = I->getOpcode();
    switch (Opc) {
      case llvm::Instruction::FNeg:
      case llvm::Instruction::FAdd:
      case llvm::Instruction::FSub:
      case llvm::Instruction::FMul:
      case llvm::Instruction::PHI:
      case llvm::Instruction::Select:
        return I->getType()->isHalfTy();
      case llvm::Instruction::FCmp:
        return I->getOperand(0)->getType()->isHalfTy();
      case llvm::Instruction::Call:
        if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I))
          return isPromotableIntrinsic(II) && I->getType()->isHalfTy();
        return false;
      default:
        return false;
    }
  }

  // ValhallTTIImpl::hasWideningInputModifier (0x01f6ce90)
  static bool hasWideningInputModifier(const llvm::Instruction *I) {
    if (!I) return false;
    switch (I->getOpcode()) {
      case llvm::Instruction::FAdd:
      case llvm::Instruction::FSub:
      case llvm::Instruction::FMul:
      case llvm::Instruction::FCmp:
        return true;
      case llvm::Instruction::Call:
        if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I)) {
          switch (II->getIntrinsicID()) {
            case llvm::Intrinsic::fabs:
            case llvm::Intrinsic::fma:
            case llvm::Intrinsic::fmuladd:
            case llvm::Intrinsic::minnum:
            case llvm::Intrinsic::maxnum:
            case llvm::Intrinsic::minimum:
            case llvm::Intrinsic::maximum:
            case llvm::Intrinsic::floor:
            case llvm::Intrinsic::ceil:
            case llvm::Intrinsic::trunc:
            case llvm::Intrinsic::round:
            case llvm::Intrinsic::rint:
            case llvm::Intrinsic::nearbyint:
              return true;
            default:
              return false;
          }
        }
        return false;
      default:
        return false;
    }
  }

  // ValhallTTIImpl::hasNarrowingOutputModifier
  static bool hasNarrowingOutputModifier(const llvm::Instruction *I) {
    if (!I) return false;
    switch (I->getOpcode()) {
      case llvm::Instruction::FAdd:
      case llvm::Instruction::FSub:
      case llvm::Instruction::FMul:
        return true;
      case llvm::Instruction::Call:
        if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I)) {
          switch (II->getIntrinsicID()) {
            case llvm::Intrinsic::fma:
            case llvm::Intrinsic::fmuladd:
            case llvm::Intrinsic::minnum:
            case llvm::Intrinsic::maxnum:
            case llvm::Intrinsic::minimum:
            case llvm::Intrinsic::maximum:
              return true;
            default:
              return false;
          }
        }
        return false;
      default:
        return false;
    }
  }

  // outputNeedsExtraInst (0x01f99b30)
  static bool outputNeedsExtraInst(const llvm::Instruction *U) {
    if (!hasWideningInputModifier(U))
      return true;
    if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(U)) {
      if (II->getIntrinsicID() == llvm::Intrinsic::minnum ||
          II->getIntrinsicID() == llvm::Intrinsic::maxnum)
        return true;
    }
    return false;
  }

  // ValhallPromotePrecisionImpl::anyUserNeedsExtraInst (0x01f99910)
  static bool anyUserNeedsExtraInst(const llvm::Instruction *I) {
    for (const llvm::User *U : I->users()) {
      if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(U)) {
        if (!FPE->getDestTy()->isFloatTy())
          continue;
        for (const llvm::User *UU : FPE->users()) {
          if (auto *UUI = llvm::dyn_cast<llvm::Instruction>(UU)) {
            if (outputNeedsExtraInst(UUI))
              return true;
          }
        }
      }
    }
    return false;
  }

  static bool allUsersAreInsertElementInst(const llvm::Instruction *I) {
    if (I->use_empty()) return false;
    for (const llvm::User *U : I->users()) {
      if (!llvm::isa<llvm::InsertElementInst>(U))
        return false;
    }
    return true;
  }

  static bool anyUserIsInsertElementInst(const llvm::Instruction *I) {
    for (const llvm::User *U : I->users()) {
      if (llvm::isa<llvm::InsertElementInst>(U))
        return true;
    }
    return false;
  }

  static llvm::Value *peekFNegFAbs(llvm::Value *V) {
    if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(V)) {
      if (UO->getOpcode() == llvm::Instruction::FNeg)
        return UO->getOperand(0);
    }
    if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(V)) {
      if (II->getIntrinsicID() == llvm::Intrinsic::fabs)
        return II->getArgOperand(0);
    }
    return V;
  }

  // ValhallPromotePrecisionImpl::operandNeedsTruncInst (0x01f98430)
  static bool operandNeedsTruncInst(llvm::Value *V) {
    V = peekFNegFAbs(V);
    V = peekFNegFAbs(V);
    auto *I = llvm::dyn_cast<llvm::Instruction>(V);
    if (!I) return false;
    if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(I)) {
      I = llvm::dyn_cast<llvm::Instruction>(peekFNegFAbs(EE->getVectorOperand()));
      if (!I) return false;
    }
    auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(I);
    if (!FT) return false;
    auto *Src = llvm::dyn_cast<llvm::Instruction>(peekFNegFAbs(FT->getOperand(0)));
    if (!Src) return false;
    if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(Src)) {
      Src = llvm::dyn_cast<llvm::Instruction>(peekFNegFAbs(EE->getVectorOperand()));
      if (!Src) return false;
    }
    if (!hasNarrowingOutputModifier(Src))
      return true;
    for (const llvm::User *U : Src->users()) {
      if (!llvm::isa<llvm::FPTruncInst>(U))
        return true;
    }
    return false;
  }

  // ValhallPromotePrecisionImpl::promoteOperand (0x01f9a060)
  static llvm::Value *promoteOperand(
      llvm::IRBuilder<> &IRB, llvm::Value *V, llvm::Type *F32,
      llvm::SmallVectorImpl<llvm::WeakVH> &Worklist) {
    if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(V)) {
      if (auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(EE->getVectorOperand())) {
        llvm::Value *SrcVec = FT->getOperand(0);
        if (auto *VTy = llvm::dyn_cast<llvm::VectorType>(SrcVec->getType())) {
          if (VTy->getElementType()->isFloatTy())
            return IRB.CreateExtractElement(SrcVec, EE->getIndexOperand());
        }
      }
    }
    if (auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(V)) {
      if (FT->getSrcTy()->isFloatTy())
        return FT->getOperand(0);
    }
    if (auto *I = llvm::dyn_cast<llvm::Instruction>(V)) {
      if (canPromote(I))
        Worklist.push_back(llvm::WeakVH(I));
    }
    return IRB.CreateFPExt(V, F32);
  }

  // ValhallPromotePrecisionImpl::promoteInst (0x01f97860)
  static void promoteInst(llvm::IRBuilder<> &IRB, llvm::Instruction *I,
                          llvm::Type *F32,
                          llvm::SmallVectorImpl<llvm::WeakVH> &Worklist) {
    IRB.SetInsertPoint(I);
    llvm::Value *NewVal = nullptr;
    unsigned Opc = I->getOpcode();

    if (Opc == llvm::Instruction::FNeg) {
      llvm::Value *Op0 = promoteOperand(IRB, I->getOperand(0), F32, Worklist);
      NewVal = IRB.CreateFNegFMF(Op0, I);
    } else if (auto *PN = llvm::dyn_cast<llvm::PHINode>(I)) {
      auto *NewPN = IRB.CreatePHI(F32, PN->getNumIncomingValues());
      llvm::SmallDenseMap<llvm::BasicBlock *, llvm::Value *, 4> PromotedByBB;
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
        llvm::BasicBlock *IncBB = PN->getIncomingBlock(i);
        auto It = PromotedByBB.find(IncBB);
        if (It != PromotedByBB.end()) {
          NewPN->addIncoming(It->second, IncBB);
        } else {
          IRB.SetInsertPoint(IncBB->getTerminator());
          llvm::Value *IncV =
              promoteOperand(IRB, PN->getIncomingValue(i), F32, Worklist);
          NewPN->addIncoming(IncV, IncBB);
          PromotedByBB[IncBB] = IncV;
        }
      }
      NewVal = NewPN;
    } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
      llvm::Value *TV = promoteOperand(IRB, SI->getTrueValue(), F32, Worklist);
      llvm::Value *FV = promoteOperand(IRB, SI->getFalseValue(), F32, Worklist);
      NewVal = IRB.CreateSelect(SI->getCondition(), TV, FV);
      if (auto *NewI = llvm::dyn_cast<llvm::Instruction>(NewVal))
        NewI->copyFastMathFlags(SI);
    } else if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I)) {
      llvm::SmallVector<llvm::Value *, 4> Args;
      for (unsigned i = 0, e = II->arg_size(); i != e; ++i)
        Args.push_back(promoteOperand(IRB, II->getArgOperand(i), F32, Worklist));
      llvm::Function *Decl = llvm::Intrinsic::getDeclaration(
          I->getModule(), II->getIntrinsicID(), {F32});
      auto *NewCall = IRB.CreateCall(Decl, Args);
      NewCall->copyFastMathFlags(II);
      NewVal = NewCall;
    } else if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(I)) {
      llvm::Value *Op0 = promoteOperand(IRB, FC->getOperand(0), F32, Worklist);
      llvm::Value *Op1 = promoteOperand(IRB, FC->getOperand(1), F32, Worklist);
      NewVal = IRB.CreateFCmp(FC->getPredicate(), Op0, Op1);
      if (auto *NewI = llvm::dyn_cast<llvm::Instruction>(NewVal))
        NewI->copyFastMathFlags(FC);
    } else if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
      llvm::Value *Op0 = promoteOperand(IRB, BO->getOperand(0), F32, Worklist);
      llvm::Value *Op1 = promoteOperand(IRB, BO->getOperand(1), F32, Worklist);
      NewVal = IRB.CreateBinOp(BO->getOpcode(), Op0, Op1);
      if (auto *NewI = llvm::dyn_cast<llvm::Instruction>(NewVal))
        NewI->copyFastMathFlags(BO);
    } else {
      return;
    }

    if (llvm::isa<llvm::FCmpInst>(I)) {
      I->replaceAllUsesWith(NewVal);
    } else {
      llvm::SmallVector<llvm::FPExtInst *, 8> FPExts;
      for (llvm::User *U : I->users()) {
        if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(U)) {
          if (FPE->getDestTy()->isFloatTy())
            FPExts.push_back(FPE);
        }
      }
      for (llvm::FPExtInst *FPE : FPExts) {
        FPE->replaceAllUsesWith(NewVal);
        FPE->eraseFromParent();
      }
      if (!llvm::isInstructionTriviallyDead(I)) {
        if (llvm::isa<llvm::PHINode>(I))
          IRB.SetInsertPoint(I->getParent()->getFirstNonPHI());
        else
          IRB.SetInsertPoint(I);
        llvm::Value *Trunc = IRB.CreateFPTrunc(NewVal, I->getType());
        I->replaceAllUsesWith(Trunc);
        for (llvm::User *U : Trunc->users()) {
          if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U)) {
            if (canPromote(UI))
              Worklist.push_back(llvm::WeakVH(UI));
          }
        }
      }
    }

    llvm::RecursivelyDeleteTriviallyDeadInstructions(I);
  }

  static bool shouldPromote(llvm::Instruction *I) {
    unsigned Opc = I->getOpcode();
    if (Opc == llvm::Instruction::PHI) {
      if (allUsersAreInsertElementInst(I))
        return false;
      if (anyUserNeedsExtraInst(I))
        return true;
      for (llvm::Value *Op : I->operands()) {
        if (operandNeedsTruncInst(Op))
          return true;
      }
      return false;
    }
    if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
      if (anyUserNeedsExtraInst(SI))
        return true;
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(
              peekFNegFAbs(SI->getCondition()))) {
        if (FC->getOperand(0)->getType()->isFloatTy())
          return true;
      }
      if (operandNeedsTruncInst(SI->getTrueValue()) ||
          operandNeedsTruncInst(SI->getFalseValue()))
        return true;
      return false;
    }
    if (Opc == llvm::Instruction::FAdd || Opc == llvm::Instruction::FSub ||
        Opc == llvm::Instruction::FMul) {
      if (anyUserNeedsExtraInst(I))
        return true;
      for (llvm::Value *Op : I->operands()) {
        if (operandNeedsTruncInst(Op))
          return true;
      }
      return false;
    }
    if (Opc == llvm::Instruction::FNeg) {
      llvm::Value *Inner = peekFNegFAbs(I);
      if (llvm::isa<llvm::FPTruncInst>(Inner) && !anyUserIsInsertElementInst(I))
        return true;
      return false;
    }
    if (Opc == llvm::Instruction::FCmp) {
      for (llvm::Value *Op : I->operands()) {
        if (operandNeedsTruncInst(Op))
          return true;
      }
      for (const llvm::User *U : I->users()) {
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U)) {
          if (SI->getType()->isFloatTy())
            return true;
        }
      }
      return false;
    }
    if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I)) {
      if (II->getIntrinsicID() == llvm::Intrinsic::fabs) {
        llvm::Value *Inner = peekFNegFAbs(I);
        if (llvm::isa<llvm::FPTruncInst>(Inner) && !anyUserIsInsertElementInst(I))
          return true;
        return false;
      }
      if (anyUserNeedsExtraInst(I))
        return true;
      for (unsigned i = 0, e = II->arg_size(); i != e; ++i) {
        if (operandNeedsTruncInst(II->getArgOperand(i)))
          return true;
      }
      return false;
    }
    return false;
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool Changed = false;
    llvm::Type *F32 = llvm::Type::getFloatTy(F.getContext());
    llvm::IRBuilder<> IRB(F.getContext());
    llvm::SmallVector<llvm::WeakVH, 32> Worklist;

    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (llvm::isInstructionTriviallyDead(I)) {
          I->eraseFromParent();
          Changed = true;
          continue;
        }
        if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(I)) {
          if (FPE->getSrcTy()->isHalfTy() && FPE->getDestTy()->isFloatTy()) {
            if (auto *FT = llvm::dyn_cast<llvm::FPTruncInst>(FPE->getOperand(0))) {
              if (FT->getSrcTy()->isFloatTy() && FT->hasOneUse()) {
                FPE->replaceAllUsesWith(FT->getOperand(0));
                FPE->eraseFromParent();
                FT->eraseFromParent();
                Changed = true;
                continue;
              }
            }
          }
        }
        if (canPromote(I))
          Worklist.push_back(llvm::WeakVH(I));
      }

      while (!Worklist.empty()) {
        llvm::WeakVH VH = Worklist.pop_back_val();
        auto *I = llvm::dyn_cast_or_null<llvm::Instruction>(
            static_cast<llvm::Value *>(VH));
        if (!I || !I->getParent())
          continue;
        if (!canPromote(I))
          continue;
        if (shouldPromote(I)) {
          promoteInst(IRB, I, F32, Worklist);
          Changed = true;
        }
      }
    }

    if (Changed) {
      llvm::PreservedAnalyses PA;
      PA.preserveSet<llvm::CFGAnalyses>();
      return PA;
    }
    return llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
