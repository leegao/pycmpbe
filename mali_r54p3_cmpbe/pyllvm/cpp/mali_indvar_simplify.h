#ifndef MALI_R54P3_CMPBE_PYLLVM_CPP_MALI_INDVAR_SIMPLIFY_H_
#define MALI_R54P3_CMPBE_PYLLVM_CPP_MALI_INDVAR_SIMPLIFY_H_

// Native C++ re-implementation of Mali::MaliIndVarSimplify
// (libGLES_mali.so r54p3: Mali::MaliIndVarSimplify::run @ 0x02464910,
//  (anonymous namespace)::analyzePhi @ 0x02466ec0).
//
// Runs as a LoopPass inside FunctionToLoopPassAdaptor immediately before
// MaliTripcountTracking in DummyModulePass::runOnModule (0x01f5d854).
// Performs four induction-variable normalizations on loop-simplify loops:
//   1. Narrow i64 induction variables with small constant init/step/bound to i32.
//   2. Hoist constant-amount `shl %iv, K` into a scaled i32 PHI (step << K).
//   3. Merge a single-use counter PHI with another header IV sharing the same
//      initial value by scaling the counter step and exit bound.
//   4. Rewrite 0-based single-use i32 count-up loops (`add +step; icmp eq/ne N`)
//      into count-down-to-zero loops (`sub -step; icmp eq/ne 0`).

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Utils/Local.h"

namespace pyllvm_mali {

namespace detail {

struct MaliIVPhiInfo {
  llvm::Value *InitVal = nullptr;
  llvm::BinaryOperator *IncInst = nullptr;
  bool HasExitCmp = false;
  llvm::ICmpInst *ExitCmp = nullptr;
  llvm::BranchInst *ExitBr = nullptr;
  llvm::BasicBlock *PreheaderBB = nullptr;
  llvm::BasicBlock *LatchBB = nullptr;
  bool Valid = false;
};

// Re-implementation of (anonymous namespace)::analyzePhi (0x02466ec0).
inline MaliIVPhiInfo analyzeMaliIVPhi(llvm::Loop *L, llvm::PHINode *PN) {
  MaliIVPhiInfo Info;
  if (PN->getNumIncomingValues() != 2)
    return Info;

  llvm::BasicBlock *BB0 = PN->getIncomingBlock(0);
  llvm::BasicBlock *BB1 = PN->getIncomingBlock(1);
  bool BB0InLoop = L->contains(BB0);
  unsigned LatchIdx = BB0InLoop ? 0u : 1u;
  unsigned PreIdx = BB0InLoop ? 1u : 0u;

  llvm::Value *LatchVal = PN->getIncomingValue(LatchIdx);
  auto *Inc = llvm::dyn_cast_or_null<llvm::BinaryOperator>(LatchVal);
  if (!Inc || Inc->getOpcode() != llvm::Instruction::Add)
    return Info;
  if (Inc->getOperand(0) != PN || !llvm::isa<llvm::ConstantInt>(Inc->getOperand(1)))
    return Info;

  Info.InitVal = PN->getIncomingValue(PreIdx);
  Info.IncInst = Inc;
  Info.PreheaderBB = PN->getIncomingBlock(PreIdx);
  Info.LatchBB = PN->getIncomingBlock(LatchIdx);
  Info.Valid = true;

  if (!Inc->hasNUses(2))
    return Info;

  llvm::User *U0 = nullptr;
  llvm::User *U1 = nullptr;
  for (llvm::User *U : Inc->users()) {
    if (!U0)
      U0 = U;
    else
      U1 = U;
  }
  llvm::User *OtherUser = nullptr;
  if (U0 == PN)
    OtherUser = U1;
  else if (U1 == PN)
    OtherUser = U0;
  else
    return Info;

  auto *Cmp = llvm::dyn_cast_or_null<llvm::ICmpInst>(OtherUser);
  if (!Cmp || !Cmp->hasOneUse())
    return Info;
  auto *Br = llvm::dyn_cast<llvm::BranchInst>(*Cmp->user_begin());
  if (!Br || !Br->isConditional())
    return Info;

  llvm::BasicBlock *HeaderBB = PN->getParent();
  llvm::BasicBlock *TrueBB = Br->getSuccessor(0);
  llvm::BasicBlock *FalseBB = Br->getSuccessor(1);
  if (TrueBB != HeaderBB && FalseBB != HeaderBB)
    return Info;

  llvm::BasicBlock *ExitBB = (TrueBB == HeaderBB) ? FalseBB : TrueBB;
  if (L->contains(ExitBB))
    return Info;

  llvm::ICmpInst::Predicate Pred = Cmp->getPredicate();
  if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
    return Info;

  llvm::BasicBlock *ContinueBB =
      (Pred == llvm::ICmpInst::ICMP_EQ) ? FalseBB : TrueBB;
  if (ContinueBB != HeaderBB)
    return Info;

  Info.HasExitCmp = true;
  Info.ExitCmp = Cmp;
  Info.ExitBr = Br;
  return Info;
}

}  // namespace detail

class MaliIndVarSimplifyPass
    : public llvm::PassInfoMixin<MaliIndVarSimplifyPass> {
public:
  llvm::PreservedAnalyses run(llvm::Loop &L, llvm::LoopAnalysisManager &,
                              llvm::LoopStandardAnalysisResults &,
                              llvm::LPMUpdater &) {
    if (!L.isLoopSimplifyForm())
      return llvm::PreservedAnalyses::all();

    llvm::BasicBlock *Header = L.getHeader();
    llvm::SmallVector<llvm::WeakTrackingVH, 8> Worklist;
    for (llvm::PHINode &PN : Header->phis())
      Worklist.emplace_back(&PN);

    if (Worklist.empty())
      return llvm::PreservedAnalyses::all();

    bool Changed = false;
    while (!Worklist.empty()) {
      llvm::Value *V = Worklist.pop_back_val();
      auto *PN = llvm::dyn_cast_or_null<llvm::PHINode>(V);
      if (!PN)
        continue;

      detail::MaliIVPhiInfo Info = detail::analyzeMaliIVPhi(&L, PN);
      if (!Info.Valid || !Info.HasExitCmp)
        continue;

      llvm::Type *I32Ty = llvm::Type::getInt32Ty(PN->getContext());
      llvm::Type *I64Ty = llvm::Type::getInt64Ty(PN->getContext());

      // Transform 2 (0x02466300..0x02466690): Narrow i64 IV with small
      // constant init/step/bound to i32.
      if (PN->getType() == I64Ty) {
        auto *InitCI = llvm::dyn_cast<llvm::ConstantInt>(Info.InitVal);
        auto *BoundCI =
            llvm::dyn_cast<llvm::ConstantInt>(Info.ExitCmp->getOperand(1));
        auto *StepCI =
            llvm::dyn_cast<llvm::ConstantInt>(Info.IncInst->getOperand(1));
        if (InitCI && BoundCI && StepCI) {
          int64_t InitS = InitCI->getSExtValue();
          int64_t BoundS = BoundCI->getSExtValue();
          int64_t StepS = StepCI->getSExtValue();
          if (static_cast<uint64_t>(InitS + 0x8000000LL) >> 31 == 0 &&
              static_cast<uint64_t>(BoundS + 0x40000000LL) >> 31 == 0 &&
              static_cast<uint64_t>(StepS + 0x40000000LL) >> 31 == 0) {
            llvm::IRBuilder<> Builder(PN);
            llvm::PHINode *NewPN = Builder.CreatePHI(I32Ty, 2);
            llvm::Value *NewInit = Builder.CreateTrunc(InitCI, I32Ty);
            NewPN->addIncoming(NewInit, Info.PreheaderBB);

            Builder.SetInsertPoint(PN->getParent()->getFirstNonPHI());
            llvm::Value *ExtPN = Builder.CreateSExt(NewPN, PN->getType());
            PN->replaceAllUsesWith(ExtPN);

            Builder.SetInsertPoint(Info.IncInst);
            llvm::Value *NewStep = Builder.CreateTrunc(StepCI, I32Ty);
            llvm::Value *NewIncV = Builder.CreateAdd(NewPN, NewStep);
            if (auto *NewIncBO = llvm::dyn_cast<llvm::BinaryOperator>(NewIncV)) {
              if (Info.IncInst->hasNoSignedWrap())
                NewIncBO->setHasNoSignedWrap(true);
              if (Info.IncInst->hasNoUnsignedWrap())
                NewIncBO->setHasNoUnsignedWrap(true);
            }
            NewPN->addIncoming(NewIncV, Info.LatchBB);
            llvm::Value *ExtInc =
                Builder.CreateSExt(NewIncV, Info.IncInst->getType());
            Info.IncInst->replaceAllUsesWith(ExtInc);

            Builder.SetInsertPoint(Info.ExitCmp);
            llvm::Value *NewBound = Builder.CreateTrunc(BoundCI, I32Ty);
            llvm::Value *NewCmp = Builder.CreateICmp(
                Info.ExitCmp->getPredicate(), NewIncV, NewBound);
            Info.ExitCmp->replaceAllUsesWith(NewCmp);

            PN->eraseFromParent();
            llvm::RecursivelyDeleteTriviallyDeadInstructions(Info.ExitCmp);
            llvm::RecursivelyDeleteTriviallyDeadInstructions(Info.IncInst);

            Worklist.emplace_back(NewPN);
            Changed = true;
            continue;
          }
        }
      }

      // Transform 3 (0x02465150..0x02466a50): Hoist `shl i32 %iv, C` into a
      // scaled i32 PHI with step `(Step << C)` at latch terminator.
      if (PN->getType() == I32Ty) {
        llvm::BinaryOperator *ShlInst = nullptr;
        for (llvm::User *U : PN->users()) {
          auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(U);
          if (!BO || BO->getOpcode() != llvm::Instruction::Shl)
            continue;
          if (!llvm::isa<llvm::ConstantInt>(BO->getOperand(1)))
            continue;
          if (!L.contains(BO->getParent()))
            continue;
          ShlInst = BO;
          break;
        }
        if (ShlInst) {
          llvm::Value *ShAmt = ShlInst->getOperand(1);
          llvm::IRBuilder<> Builder(PN);
          llvm::PHINode *NewPN = Builder.CreatePHI(I32Ty, 2);

          Builder.SetInsertPoint(Info.PreheaderBB->getTerminator());
          llvm::Value *NewInit = Builder.CreateShl(Info.InitVal, ShAmt);

          Builder.SetInsertPoint(Info.LatchBB->getTerminator());
          llvm::Value *NewStep =
              Builder.CreateShl(Info.IncInst->getOperand(1), ShAmt);
          llvm::Value *NewInc = Builder.CreateAdd(NewPN, NewStep);

          NewPN->addIncoming(NewInit, Info.PreheaderBB);
          NewPN->addIncoming(NewInc, Info.LatchBB);

          ShlInst->replaceAllUsesWith(NewPN);
          ShlInst->eraseFromParent();

          if (PN->hasOneUse() && Info.IncInst->hasOneUse()) {
            PN->removeIncomingValue(Info.LatchBB, /*DeletePHIIfEmpty=*/false);
            Info.IncInst->eraseFromParent();
            PN->eraseFromParent();
          } else {
            Worklist.emplace_back(PN);
          }
          Worklist.emplace_back(NewPN);
          Changed = true;
          continue;
        }
      }

      // Transform 4 (0x024650fc..0x02465720): Merge a single-use counter PHI
      // with another header IV sharing the same non-negative constant init.
      if (PN->hasNUses(1)) {
        auto *InitCI = llvm::dyn_cast<llvm::ConstantInt>(Info.InitVal);
        auto *StepCI =
            llvm::dyn_cast<llvm::ConstantInt>(Info.IncInst->getOperand(1));
        if (InitCI && !InitCI->isNegative() && StepCI && !StepCI->isNegative()) {
          llvm::Value *Bound =
              (Info.ExitCmp->getOperand(0) == Info.IncInst)
                  ? Info.ExitCmp->getOperand(1)
                  : Info.ExitCmp->getOperand(0);
          llvm::ConstantInt *MaxBoundCI =
              llvm::dyn_cast<llvm::ConstantInt>(Bound);
          if (!MaxBoundCI) {
            if (auto *Sel = llvm::dyn_cast<llvm::SelectInst>(Bound)) {
              if (auto *SelCmp =
                      llvm::dyn_cast<llvm::ICmpInst>(Sel->getCondition())) {
                if (SelCmp->getPredicate() == llvm::ICmpInst::ICMP_ULT &&
                    SelCmp->getOperand(0) == Sel->getTrueValue() &&
                    SelCmp->getOperand(1) == Sel->getFalseValue()) {
                  MaxBoundCI =
                      llvm::dyn_cast<llvm::ConstantInt>(Sel->getFalseValue());
                }
              }
            }
          }
          if (MaxBoundCI) {
            bool Merged = false;
            for (llvm::PHINode &OtherPN : Header->phis()) {
              if (&OtherPN == PN)
                continue;
              detail::MaliIVPhiInfo OtherInfo =
                  detail::analyzeMaliIVPhi(&L, &OtherPN);
              if (!OtherInfo.Valid || OtherInfo.InitVal != Info.InitVal ||
                  !OtherInfo.IncInst->hasNUses(1))
                continue;
              auto *OtherStepCI = llvm::dyn_cast<llvm::ConstantInt>(
                  OtherInfo.IncInst->getOperand(1));
              if (!OtherStepCI || OtherStepCI->isNegative())
                continue;
              bool Overflow = false;
              llvm::APInt ScaledBound =
                  OtherStepCI->getValue().umul_ov(MaxBoundCI->getValue(),
                                                  Overflow);
              if (Overflow)
                continue;

              Info.IncInst->setOperand(1, OtherStepCI);
              if (auto *BoundInst = llvm::dyn_cast<llvm::Instruction>(Bound)) {
                llvm::IRBuilder<> Builder(BoundInst->getParent(),
                                          std::next(BoundInst->getIterator()));
                llvm::Value *MulV = Builder.CreateMul(BoundInst, OtherStepCI);
                BoundInst->replaceAllUsesWith(MulV);
                if (auto *MulU = llvm::dyn_cast<llvm::User>(MulV))
                  MulU->replaceUsesOfWith(MulV, BoundInst);
              } else {
                unsigned BoundOpIdx =
                    (Info.ExitCmp->getOperand(0) == Info.IncInst) ? 1u : 0u;
                Info.ExitCmp->setOperand(
                    BoundOpIdx,
                    llvm::ConstantInt::get(MaxBoundCI->getType(), ScaledBound));
              }
              OtherPN.replaceAllUsesWith(PN);
              Merged = true;
              Changed = true;
              break;
            }
            if (Merged)
              continue;
          }
        }
      }

      // Transform 5 (0x02465370..0x02465500): Rewrite 0-based single-use i32
      // count-up loop (`add +step; icmp eq/ne N`) into count-down-to-zero
      // (`sub -step; icmp eq/ne 0`).
      if (PN->getType()->isIntegerTy(32)) {
        auto *InitCI = llvm::dyn_cast<llvm::ConstantInt>(Info.InitVal);
        if (InitCI && InitCI->isZero() && PN->hasOneUse() &&
            Info.IncInst->hasNUses(2)) {
          llvm::ICmpInst::Predicate Pred = Info.ExitCmp->getPredicate();
          if (Pred == llvm::ICmpInst::ICMP_EQ ||
              Pred == llvm::ICmpInst::ICMP_NE) {
            llvm::Value *Bound =
                (Info.ExitCmp->getOperand(0) == Info.IncInst)
                    ? Info.ExitCmp->getOperand(1)
                    : Info.ExitCmp->getOperand(0);
            bool InvChanged = false;
            if (L.makeLoopInvariant(Bound, InvChanged)) {
              llvm::IRBuilder<> Builder(PN);
              llvm::PHINode *NewPN = Builder.CreatePHI(PN->getType(), 2);
              NewPN->addIncoming(Bound, Info.PreheaderBB);

              Builder.SetInsertPoint(Info.IncInst);
              llvm::Value *NewDecV =
                  Builder.CreateSub(NewPN, Info.IncInst->getOperand(1));
              if (auto *NewDecBO =
                      llvm::dyn_cast<llvm::BinaryOperator>(NewDecV)) {
                if (Info.IncInst->hasNoSignedWrap())
                  NewDecBO->setHasNoSignedWrap(true);
                if (Info.IncInst->hasNoUnsignedWrap())
                  NewDecBO->setHasNoUnsignedWrap(true);
              }
              NewPN->addIncoming(NewDecV, Info.LatchBB);

              Builder.SetInsertPoint(Info.ExitCmp);
              llvm::Value *NewCmp = Builder.CreateICmp(Pred, NewDecV, InitCI);
              Info.ExitCmp->replaceAllUsesWith(NewCmp);
              Info.ExitCmp->eraseFromParent();

              PN->removeIncomingValue(Info.LatchBB, /*DeletePHIIfEmpty=*/false);
              PN->removeIncomingValue(Info.PreheaderBB,
                                      /*DeletePHIIfEmpty=*/false);
              Info.IncInst->eraseFromParent();
              NewPN->takeName(PN);
              PN->eraseFromParent();

              Worklist.emplace_back(NewPN);
              Changed = true;
            }
          }
        }
      }
    }

    if (!Changed)
      return llvm::PreservedAnalyses::all();
    return llvm::getLoopPassPreservedAnalyses();
  }
};

}  // namespace pyllvm_mali

#endif  // MALI_R54P3_CMPBE_PYLLVM_CPP_MALI_INDVAR_SIMPLIFY_H_
