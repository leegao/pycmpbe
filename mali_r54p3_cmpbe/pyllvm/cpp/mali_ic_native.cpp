/*
 * mali_ic_native.cpp — Native C++ MaliIC engine (`PYLLVM_NEWPM_MALI_IC[_PRE|_POST_PILOT]`).
 */

#include "newpm_internal.h"

#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pyllvm::newpm {

/* ============================================================================
 * Native C++ MaliIC Engine (`PYLLVM_NEWPM_MALI_IC`)
 *
 * Grounded in libGLES_mali.so r54p3 (`Mali::MaliIC::run` @ 0x2325970,
 * `Mali::MaliInstCombiner` subclass of `llvm::InstCombinerImpl`).
 * Uses real LLVM 15 IR APIs: PatternMatch, IRBuilder, simplifyInstruction,
 * computeKnownBits, DominatorTree.
 * ========================================================================== */
/* Helper: check whether `SI` is an integer min/max select pattern
 * (`icmp slt/sle/sgt/sge/ult/ule/ugt/uge A, B` feeding `select C, A, B` or `B, A`). */
static bool is_int_minmax_select(const llvm::SelectInst *SI) {
  const auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
  if (!IC || IC->isEquality())
    return false;
  const llvm::Value *L = IC->getOperand(0);
  const llvm::Value *R = IC->getOperand(1);
  const llvm::Value *TV = SI->getTrueValue();
  const llvm::Value *FV = SI->getFalseValue();
  return (TV == L && FV == R) || (TV == R && FV == L);
}

/* Helper: check whether `V` can be inverted for free (`hasOneUse()` ICmp, FCmp,
 * or `xor i1 X, true`), matching Mali's `freelyInvertAllUsersOf` (0x22608a0). */
static bool can_freely_invert(llvm::Value *V) {
  if (!V || !V->hasOneUse())
    return false;
  if (llvm::isa<llvm::CmpInst>(V))
    return true;
  llvm::Value *X = nullptr;
  if (llvm::PatternMatch::match(V, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(X))))
    return true;
  return false;
}

/* Invert a freely-invertible i1 value in-place (or unwrap `xor X, true`). */
static llvm::Value *do_freely_invert(llvm::Value *V) {
  if (auto *Cmp = llvm::dyn_cast<llvm::CmpInst>(V)) {
    Cmp->setPredicate(Cmp->getInversePredicate());
    return Cmp;
  }
  llvm::Value *X = nullptr;
  if (llvm::PatternMatch::match(V, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(X)))) {
    return X;
  }
  return nullptr;
}

/* Transform 1: InstCombinerImpl::foldPHIArgOpIntoPHI (0x2318a30) for BitCastInst.
 * Rewrites `phi DstTy [ (bitcast SrcTy %x to DstTy), %BB1 ], [ ConstC, %BB2 ]`
 * into `phi SrcTy [ %x, %BB1 ], [ bitcast(ConstC), %BB2 ]` + trailing bitcast
 * (canceling reverse bitcast users of the PHI directly). */
static bool fold_phi_arg_bitcast(llvm::Function &F, const llvm::DataLayout &DL) {
  bool changed = false;
  std::vector<llvm::PHINode *> phis;
  for (auto &BB : F) {
    for (auto &PN : BB.phis()) {
      phis.push_back(&PN);
    }
  }

  for (llvm::PHINode *PN : phis) {
    if (PN->getNumIncomingValues() < 2)
      continue;
    llvm::Type *DstTy = PN->getType();
    if (!DstTy->isIntegerTy() && !DstTy->isFloatingPointTy() && !DstTy->isVectorTy())
      continue;

    llvm::Type *SrcTy = nullptr;
    bool all_ok = true;
    bool all_one_use_bc = true;
    std::vector<llvm::BitCastInst *> incoming_bcs;

    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(InV)) {
        llvm::Type *T = BC->getSrcTy();
        if (!SrcTy) {
          SrcTy = T;
        } else if (SrcTy != T) {
          all_ok = false;
          break;
        }
        if (!BC->hasOneUse())
          all_one_use_bc = false;
        incoming_bcs.push_back(BC);
      } else if (auto *C = llvm::dyn_cast<llvm::Constant>(InV)) {
        (void)C;
      } else {
        all_ok = false;
        break;
      }
    }

    if (!all_ok || !SrcTy || SrcTy == DstTy || incoming_bcs.empty())
      continue;
    if (DL.getTypeSizeInBits(SrcTy) != DL.getTypeSizeInBits(DstTy))
      continue;
    if (!SrcTy->isFirstClassType() || SrcTy->isPointerTy() || DstTy->isPointerTy())
      continue;

    /* Check if all users of PN are BitCastInst back to SrcTy, or at least one
     * incoming BitCastInst is single-use. */
    bool all_users_reverse_bc = !PN->use_empty();
    for (llvm::User *U : PN->users()) {
      auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
      if (!UBC || UBC->getDestTy() != SrcTy) {
        all_users_reverse_bc = false;
        break;
      }
    }
    if (!all_one_use_bc && !all_users_reverse_bc)
      continue;
    if (incoming_bcs.size() == 1 && !all_users_reverse_bc)
      continue;

    /* Verify all constant incoming values can be bitcast to SrcTy. */
    std::vector<llvm::Value *> new_incomings;
    new_incomings.reserve(PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(InV)) {
        new_incomings.push_back(BC->getOperand(0));
      } else if (auto *C = llvm::dyn_cast<llvm::Constant>(InV)) {
        if (!llvm::CastInst::isBitCastable(C->getType(), SrcTy)) {
          all_ok = false;
          break;
        }
        new_incomings.push_back(llvm::ConstantExpr::getBitCast(C, SrcTy));
      }
    }
    if (!all_ok)
      continue;

    llvm::IRBuilder<> B(PN);
    llvm::PHINode *NewPN = B.CreatePHI(SrcTy, PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      NewPN->addIncoming(new_incomings[i], PN->getIncomingBlock(i));
    }

    /* Replace reverse-bitcast users directly with NewPN; create a single
     * post-PHI bitcast for any remaining users. */
    std::unordered_set<llvm::BitCastInst *> rev_bcs;
    bool has_other_users = false;
    for (llvm::User *U : PN->users()) {
      if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
          UBC && UBC->getDestTy() == SrcTy) {
        rev_bcs.insert(UBC);
      } else {
        has_other_users = true;
      }
    }
    for (llvm::BitCastInst *UBC : rev_bcs) {
      UBC->replaceAllUsesWith(NewPN);
      UBC->eraseFromParent();
    }
    if (has_other_users) {
      llvm::IRBuilder<> PostB(&*PN->getParent()->getFirstInsertionPt());
      llvm::Value *CastBack = PostB.CreateBitCast(NewPN, DstTy);
      PN->replaceAllUsesWith(CastBack);
    }
    PN->eraseFromParent();
    std::unordered_set<llvm::BitCastInst *> unique_in_bcs(
        incoming_bcs.begin(), incoming_bcs.end());
    for (llvm::BitCastInst *BC : unique_in_bcs) {
      if (BC->use_empty())
        BC->eraseFromParent();
    }
    return true;
  }

  /* Also handle PHI whose ONLY users are BitCastInst to the same TargetTy and
   * all incoming values except 1 are Constant (e.g. poison/undef): sink/hoist
   * a single bitcast to the end of that predecessor block. */
  for (llvm::PHINode *PN : phis) {
    if (PN->getNumIncomingValues() < 2 || PN->use_empty())
      continue;
    llvm::Type *DstTy = PN->getType();
    if (!DstTy->isIntegerTy() && !DstTy->isFloatingPointTy())
      continue;
    llvm::Type *TargetTy = nullptr;
    bool all_same_bc = true;
    std::unordered_set<llvm::BitCastInst *> rev_bcs;
    for (llvm::User *U : PN->users()) {
      auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
      if (!UBC) { all_same_bc = false; break; }
      if (!TargetTy) TargetTy = UBC->getDestTy();
      else if (TargetTy != UBC->getDestTy()) { all_same_bc = false; break; }
      rev_bcs.insert(UBC);
    }
    if (!all_same_bc || !TargetTy || TargetTy == DstTy ||
        !llvm::CastInst::isBitCastable(DstTy, TargetTy))
      continue;
    int non_const_idx = -1;
    bool ok = true;
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (llvm::isa<llvm::Constant>(InV))
        continue;
      if (non_const_idx != -1) { ok = false; break; }
      non_const_idx = static_cast<int>(i);
    }
    if (!ok || non_const_idx == -1)
      continue;
    llvm::BasicBlock *PredBB = PN->getIncomingBlock(non_const_idx);
    llvm::Value *InVal = PN->getIncomingValue(non_const_idx);
    llvm::Instruction *Term = PredBB->getTerminator();
    if (!Term || Term->getNumSuccessors() != 1)
      continue;
    llvm::IRBuilder<> PredB(Term);
    llvm::Value *HoistedBC = PredB.CreateBitCast(InVal, TargetTy);
    llvm::IRBuilder<> PhiB(PN);
    llvm::PHINode *NewPN = PhiB.CreatePHI(TargetTy, PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      if (static_cast<int>(i) == non_const_idx) {
        NewPN->addIncoming(HoistedBC, PredBB);
      } else {
        auto *C = llvm::cast<llvm::Constant>(PN->getIncomingValue(i));
        NewPN->addIncoming(llvm::ConstantExpr::getBitCast(C, TargetTy),
                           PN->getIncomingBlock(i));
      }
    }
    for (llvm::BitCastInst *UBC : rev_bcs) {
      UBC->replaceAllUsesWith(NewPN);
      UBC->eraseFromParent();
    }
    PN->eraseFromParent();
    return true;
  }
  return changed;
}

/* Transform 2: InstCombinerImpl::foldOpIntoSelect (0x22bc490) for BinaryOperator
 * with a single-use SelectInst operand and a Constant operand where one arm of
 * the SelectInst is also a Constant. Preserves Mali's no-FMF-on-select rule. */
static bool fold_binop_into_select(llvm::Function &F, const llvm::SimplifyQuery &SQ) {
  bool changed = false;
  std::vector<llvm::BinaryOperator *> work;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I))
        work.push_back(BO);
    }
  }

  for (llvm::BinaryOperator *BO : work) {
    if (BO->use_empty())
      continue;
    llvm::Value *Op0 = BO->getOperand(0);
    llvm::Value *Op1 = BO->getOperand(1);
    llvm::SelectInst *SI = nullptr;
    llvm::Constant *OtherC = nullptr;
    bool sel_is_lhs = true;

    if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Op0)) {
      if (auto *C = llvm::dyn_cast<llvm::Constant>(Op1)) {
        SI = S;
        OtherC = C;
        sel_is_lhs = true;
      }
    } else if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Op1)) {
      if (auto *C = llvm::dyn_cast<llvm::Constant>(Op0)) {
        SI = S;
        OtherC = C;
        sel_is_lhs = false;
      }
    }
    if (!SI || !SI->hasOneUse() || SI->getParent() != BO->getParent())
      continue;
    if (is_int_minmax_select(SI))
      continue;

    llvm::Value *TV = SI->getTrueValue();
    llvm::Value *FV = SI->getFalseValue();
    bool tv_const = llvm::isa<llvm::Constant>(TV);
    bool fv_const = llvm::isa<llvm::Constant>(FV);
    if (!tv_const && !fv_const)
      continue; /* Need at least one constant arm to avoid duplicating ops. */

    if (tv_const && fv_const) {
      llvm::FastMathFlags FMF =
          llvm::isa<llvm::FPMathOperator>(BO) ? BO->getFastMathFlags() : llvm::FastMathFlags();
      llvm::Value *FT = sel_is_lhs ? llvm::simplifyBinOp(BO->getOpcode(), TV, OtherC, FMF, SQ)
                                   : llvm::simplifyBinOp(BO->getOpcode(), OtherC, TV, FMF, SQ);
      llvm::Value *FF = sel_is_lhs ? llvm::simplifyBinOp(BO->getOpcode(), FV, OtherC, FMF, SQ)
                                   : llvm::simplifyBinOp(BO->getOpcode(), OtherC, FV, FMF, SQ);
      if (FT && FF && llvm::isa<llvm::Constant>(FT) && llvm::isa<llvm::Constant>(FF)) {
        llvm::SelectInst *NewSel = llvm::SelectInst::Create(SI->getCondition(), FT, FF, "", BO);
        BO->replaceAllUsesWith(NewSel);
        BO->eraseFromParent();
        if (SI->use_empty())
          SI->eraseFromParent();
        changed = true;
      }
      continue;
    }

    /* Only fold safe FP/int ops where constant arm simplifies cleanly. */
    llvm::Value *ConstArm = tv_const ? TV : FV;
    llvm::Value *FoldedArm =
        sel_is_lhs
            ? llvm::simplifyBinOp(BO->getOpcode(), ConstArm, OtherC,
                                  llvm::isa<llvm::FPMathOperator>(BO)
                                      ? BO->getFastMathFlags()
                                      : llvm::FastMathFlags(),
                                  SQ)
            : llvm::simplifyBinOp(BO->getOpcode(), OtherC, ConstArm,
                                  llvm::isa<llvm::FPMathOperator>(BO)
                                      ? BO->getFastMathFlags()
                                      : llvm::FastMathFlags(),
                                  SQ);
    if (!FoldedArm || !llvm::isa<llvm::Constant>(FoldedArm))
      continue;

    llvm::Value *VarArm = tv_const ? FV : TV;
    llvm::IRBuilder<> B(BO);
    llvm::Instruction *NewOp = llvm::BinaryOperator::Create(
        BO->getOpcode(), sel_is_lhs ? VarArm : OtherC, sel_is_lhs ? OtherC : VarArm,
        "", BO);
    NewOp->copyIRFlags(BO);
    llvm::Value *NewT = tv_const ? FoldedArm : NewOp;
    llvm::Value *NewF = tv_const ? NewOp : FoldedArm;
    /* MaliInstCombiner does NOT propagate FMF onto SelectInst here. */
    llvm::SelectInst *NewSel = llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", BO);
    BO->replaceAllUsesWith(NewSel);
    BO->eraseFromParent();
    if (SI->use_empty())
      SI->eraseFromParent();
    changed = true;
  }
  return changed;
}

/* Transform 3: MaliInstCombiner boolean select -> or/and & De Morgan's Law
 * (0x2277db0, 0x22608a0 freelyInvertAllUsersOf, 0x22a37c0 sinkNotIntoOtherHandOfAndOrOr). */
static bool fold_bool_select_and_demorgan(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      /* 3a. select i1 C, i1 true, i1 Y  -> or i1 C, Y
       *     select i1 C, i1 Y, i1 false -> and i1 C, Y
       *     select i1 C, i1 Y, i1 true  -> or i1 !C, Y (when C freely invertible)
       *     select i1 C, i1 false, i1 Y -> and i1 !C, Y (when C freely invertible) */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        if (SI->getType()->isIntegerTy(1)) {
          llvm::Value *C = SI->getCondition();
          llvm::Value *TV = SI->getTrueValue();
          llvm::Value *FV = SI->getFalseValue();
          llvm::IRBuilder<> B(SI);
          if (match(TV, m_One())) {
            llvm::Value *OrV = B.CreateOr(C, FV);
            SI->replaceAllUsesWith(OrV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (match(FV, m_Zero())) {
            llvm::Value *AndV = B.CreateAnd(C, TV);
            SI->replaceAllUsesWith(AndV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (match(FV, m_One()) && can_freely_invert(C)) {
            llvm::Value *InvC = do_freely_invert(C);
            llvm::Value *OrV = B.CreateOr(InvC, TV);
            SI->replaceAllUsesWith(OrV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (match(TV, m_Zero()) && can_freely_invert(C)) {
            llvm::Value *InvC = do_freely_invert(C);
            llvm::Value *AndV = B.CreateAnd(InvC, FV);
            SI->replaceAllUsesWith(AndV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* 3b. De Morgan's Law:
       *     xor (or (xor A, true), B), true  -> and A, !B  (B freely invertible)
       *     xor (and (xor A, true), B), true -> or  A, !B  (B freely invertible) */
      llvm::Value *Inner = nullptr;
      if (match(&I, m_Not(m_Value(Inner))) && I.getType()->isIntegerTy(1) &&
          Inner->hasOneUse()) {
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inner);
        if (BO && (BO->getOpcode() == llvm::Instruction::Or ||
                   BO->getOpcode() == llvm::Instruction::And)) {
          llvm::Value *L = BO->getOperand(0);
          llvm::Value *R = BO->getOperand(1);
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          bool a_is_lhs = false;
          if (match(L, m_Not(m_Value(A))) && can_freely_invert(R)) {
            B = R;
            a_is_lhs = true;
          } else if (match(R, m_Not(m_Value(A))) && can_freely_invert(L)) {
            B = L;
            a_is_lhs = false;
          }
          if (A && B) {
            bool both_not = match(L, m_Not(m_Value())) &&
                            match(R, m_Not(m_Value()));
            llvm::Value *InvB = do_freely_invert(B);
            llvm::Value *NewL = a_is_lhs ? A : InvB;
            llvm::Value *NewR = a_is_lhs ? InvB : A;
            if (both_not && llvm::isa<llvm::ICmpInst>(NewL) &&
                llvm::isa<llvm::FCmpInst>(NewR)) {
              std::swap(NewL, NewR);
            }
            llvm::IRBuilder<> Builder(BO);
            llvm::Value *NewV =
                (BO->getOpcode() == llvm::Instruction::Or)
                    ? Builder.CreateAnd(NewL, NewR)
                    : Builder.CreateOr(NewL, NewR);
            I.replaceAllUsesWith(NewV);
            I.eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* 3c. De Morgan on single-use `or/and (xor A, true), B` feeding a SelectInst
       *     or BranchInst condition (`freelyInvertAllUsersOf` 0x22608a0). */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          BO && (BO->getOpcode() == llvm::Instruction::Or ||
                 BO->getOpcode() == llvm::Instruction::And) &&
          BO->getType()->isIntegerTy(1) && BO->hasOneUse()) {
        llvm::User *OnlyU = *BO->user_begin();
        auto *UseSel = llvm::dyn_cast<llvm::SelectInst>(OnlyU);
        auto *UseBr = llvm::dyn_cast<llvm::BranchInst>(OnlyU);
        bool is_sel_cond = (UseSel && UseSel->getCondition() == BO);
        bool is_br_cond = (UseBr && UseBr->isConditional() && UseBr->getCondition() == BO);
        if (is_sel_cond || is_br_cond) {
          llvm::Value *L = BO->getOperand(0);
          llvm::Value *R = BO->getOperand(1);
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          if (match(L, m_Not(m_Value(A))) && can_freely_invert(R)) {
            B = R;
          } else if (match(R, m_Not(m_Value(A))) && can_freely_invert(L)) {
            B = L;
          }
          if (A && B) {
            bool both_not = match(L, m_Not(m_Value())) &&
                            match(R, m_Not(m_Value()));
            llvm::Value *InvB = do_freely_invert(B);
            llvm::Value *NewL = A;
            llvm::Value *NewR = InvB;
            if (both_not && llvm::isa<llvm::ICmpInst>(NewL) &&
                llvm::isa<llvm::FCmpInst>(NewR)) {
              std::swap(NewL, NewR);
            }
            llvm::IRBuilder<> Builder(BO);
            llvm::Value *NewV =
                (BO->getOpcode() == llvm::Instruction::Or)
                    ? Builder.CreateAnd(NewL, NewR)
                    : Builder.CreateOr(NewL, NewR);
            BO->replaceAllUsesWith(NewV);
            if (is_sel_cond) {
              UseSel->swapValues();
            } else if (is_br_cond) {
              UseBr->swapSuccessors();
            }
            BO->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* 3d. Reassociate + De Morgan (LLVM 15 InstCombinerImpl::visitAnd/visitOr):
       *     and (and A, !B), !C -> and A, !(or B, C)  (when inner and & !B are single-use)
       *     or  (or  A, !B), !C -> or  A, !(and B, C) (when inner or  & !B are single-use) */
      if (auto *Outer = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Outer && (Outer->getOpcode() == llvm::Instruction::And ||
                    Outer->getOpcode() == llvm::Instruction::Or) &&
          Outer->getType()->isIntegerTy(1)) {
        auto Opc = Outer->getOpcode();
        auto DualOpc = (Opc == llvm::Instruction::And)
                           ? llvm::Instruction::Or
                           : llvm::Instruction::And;
        auto try_reassoc = [&](llvm::Value *InnerV, llvm::Value *NotCV) -> bool {
          auto *InnerBO = llvm::dyn_cast<llvm::BinaryOperator>(InnerV);
          llvm::Value *C = nullptr;
          if (!InnerBO || InnerBO->getOpcode() != Opc || !InnerBO->hasOneUse())
            return false;
          if (!match(NotCV, m_Not(m_Value(C))))
            return false;
          llvm::Value *IL = InnerBO->getOperand(0);
          llvm::Value *IR = InnerBO->getOperand(1);
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          if (match(IR, m_Not(m_Value(B))) && IR->hasOneUse()) {
            A = IL;
          } else if (match(IL, m_Not(m_Value(B))) && IL->hasOneUse()) {
            A = IR;
          } else {
            return false;
          }
          llvm::IRBuilder<> Builder(Outer);
          llvm::Value *Dual = Builder.CreateBinOp(DualOpc, B, C);
          llvm::Value *NotDual = Builder.CreateNot(Dual);
          llvm::Value *NewOuter = Builder.CreateBinOp(Opc, A, NotDual);
          Outer->replaceAllUsesWith(NewOuter);
          Outer->eraseFromParent();
          if (InnerBO->use_empty())
            InnerBO->eraseFromParent();
          return true;
        };
        if (try_reassoc(Outer->getOperand(0), Outer->getOperand(1)) ||
            try_reassoc(Outer->getOperand(1), Outer->getOperand(0))) {
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* Transform 4: Safe llvm::simplifyInstruction + dead-instruction sweep. */
/* RE: LLVM 15 InstCombinePHI.cpp::isDeadPHICycle (called from
 * InstCombinerImpl::visitPHINode at libGLES_mali.so 0x0231b7f0).
 * Detects dead PHI cycles where every PHI in the cycle has at most one user
 * (hasOneUse), while leaving multi-use dead PHI webs intact. */
static bool is_dead_phi_cycle(llvm::PHINode *PN,
                              llvm::SmallPtrSetImpl<llvm::PHINode *> &Visited) {
  if (PN->use_empty())
    return true;
  if (!PN->hasOneUse()) {
    /* Also allow single-PHI self-cycle where PN uses itself multiple times. */
    for (llvm::User *U : PN->users()) {
      if (U != PN)
        return false;
    }
    return true;
  }
  if (!Visited.insert(PN).second)
    return true;
  if (auto *U = llvm::dyn_cast<llvm::PHINode>(PN->user_back()))
    return is_dead_phi_cycle(U, Visited);
  return false;
}

static bool simplify_and_sweep_dead(llvm::Function &F, const llvm::SimplifyQuery &SQ) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(&I)) {
        llvm::SmallPtrSet<llvm::PHINode *, 8> Visited;
        if (is_dead_phi_cycle(PN, Visited)) {
          PN->replaceAllUsesWith(llvm::PoisonValue::get(PN->getType()));
          PN->eraseFromParent();
          changed = true;
          break;
        }
        continue;
      }
      if (I.use_empty() && !I.mayHaveSideEffects() && !I.isTerminator()) {
        I.eraseFromParent();
        changed = true;
        continue;
      }
      /* Only apply strictly safe identity simplifications that never alter
       * Mali's custom canonicalization (bitcast(bitcast), xor(xor), select x,x). */
      if (llvm::isa<llvm::BitCastInst>(&I) || llvm::isa<llvm::SelectInst>(&I) ||
          (I.getOpcode() == llvm::Instruction::Xor && I.getType()->isIntegerTy(1))) {
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
            SI && SI->getType()->isIntegerTy(32)) {
          auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (CT && CF && CT->isZero() && CF->isOne()) {
            llvm::IRBuilder<> B(SI);
            llvm::Value *NotC = B.CreateXor(SI->getCondition(), llvm::ConstantInt::getTrue(SI->getContext()));
            llvm::Value *ZE = B.CreateZExt(NotC, SI->getType());
            SI->replaceAllUsesWith(ZE);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (CT && CF && CT->isOne() && CF->isZero()) {
            llvm::IRBuilder<> B(SI);
            llvm::Value *ZE = B.CreateZExt(SI->getCondition(), SI->getType());
            SI->replaceAllUsesWith(ZE);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
        }
        if (llvm::Value *V = llvm::simplifyInstruction(&I, SQ)) {
          I.replaceAllUsesWith(V);
          I.eraseFromParent();
          changed = true;
        }
      }
    }
  }
  return changed;
}

/* Transform 5 (Cluster A): Replace `select i1 C, TV, FV` with `TV` (or `FV`)
 * whenever every transitive same-BB pure use chain terminates exclusively in
 * the matching arm of `select i1 C, ...` instructions (foldSelectValueEquivalence). */
/* Direct 1-hop foldSelectValueEquivalence for `select C, BinOp(select C, A, B, X), D`
 * (and false arm) even when the inner select has multiple uses (6e94d979babc, c9347347d707). */
static bool fold_select_value_equiv_binop(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || !BO->hasOneUse())
        continue;
      /* Check if BO has at least one SelectInst operand Inner(Cond, T, F). */
      for (unsigned k = 0; k < 2; ++k) {
        auto *Inner = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(k));
        if (!Inner)
          continue;
        llvm::Value *Cond = Inner->getCondition();
        /* Verify every user of BO (directly or through a single-use BitCastInst)
         * is the same arm (true or false) of a SelectInst on Cond in BB. */
        int common_arm = -1;
        bool all_ok = true;
        auto *TermBr = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
        auto is_not_pair = [](llvm::Value *A, llvm::Value *B) -> bool {
          auto check_xor = [](llvm::Value *X, llvm::Value *Y) -> bool {
            auto *XO = llvm::dyn_cast<llvm::BinaryOperator>(X);
            if (!XO || XO->getOpcode() != llvm::Instruction::Xor)
              return false;
            auto is_true = [](llvm::Value *V) {
              auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V);
              return CI && CI->isOne();
            };
            return (XO->getOperand(0) == Y && is_true(XO->getOperand(1))) ||
                   (XO->getOperand(1) == Y && is_true(XO->getOperand(0)));
          };
          return check_xor(A, B) || check_xor(B, A);
        };
        auto check_sel_use = [&](const llvm::Use &U) -> bool {
          auto *Outer = llvm::dyn_cast<llvm::SelectInst>(U.getUser());
          if (!Outer || Outer->getParent() != &BB)
            return false;
          llvm::Value *OuterCond = Outer->getCondition();
          bool inverted = false;
          if (OuterCond != Cond) {
            if (is_not_pair(OuterCond, Cond))
              inverted = true;
            else
              return false;
          }
          int outer_arm = -1;
          if (U.getOperandNo() == 1) outer_arm = 0;
          else if (U.getOperandNo() == 2) outer_arm = 1;
          else return false;
          /* If BB ends with `br i1 OuterCond, T, F` and Outer is used exclusively in
           * the single-predecessor successor for `outer_arm` (no same-block user like
           * a bitcast), LLVM 15 TryToSinkInstruction sinks Outer into Succ and
           * dominating-branch select elimination replaces Outer with BO before
           * visitSelectInst/foldSelectValueEquivalence runs (4ad31901, d0625ed6). */
          if (TermBr && TermBr->isConditional() && TermBr->getCondition() == OuterCond &&
              TermBr->getSuccessor(0) != TermBr->getSuccessor(1) && !Outer->use_empty()) {
            llvm::BasicBlock *Succ = TermBr->getSuccessor(outer_arm);
            if (Succ->getSinglePredecessor() == &BB) {
              bool all_in_succ = true;
              for (const llvm::User *OU : Outer->users()) {
                auto *OI = llvm::dyn_cast<llvm::Instruction>(OU);
                if (!OI || OI->getParent() != Succ || llvm::isa<llvm::PHINode>(OI)) {
                  all_in_succ = false;
                  break;
                }
              }
              if (all_in_succ)
                return false;
            }
          }
          int arm = inverted ? (1 - outer_arm) : outer_arm;
          if (common_arm == -1) common_arm = arm;
          else if (common_arm != arm) return false;
          return true;
        };
        bool has_sel = false;
        for (const llvm::Use &U : BO->uses()) {
          if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(U.getUser());
              BC && BC->hasOneUse() && BC->getParent() == &BB) {
            const llvm::Use &BCU = *BC->use_begin();
            if (!check_sel_use(BCU)) {
              all_ok = false;
              break;
            }
            /* Only treat BO -> BC -> Outer as a direct select equivalence if Outer
             * itself has a same-block BitCastInst back to BO's type (which turns
             * Outer into a direct select on BO in-place before sinking), and Outer's
             * other arm is not a bitcast of Inner itself (otherwise dropping Inner to
             * 1-use prematurely pushes that bitcast into Inner, 8a59cf49/ac60bcce). */
            if (auto *Outer = llvm::dyn_cast<llvm::SelectInst>(BCU.getUser())) {
              llvm::Value *OtherArm = Outer->getOperand(3 - BCU.getOperandNo());
              bool other_is_bc_inner = false;
              if (auto *OtherBC = llvm::dyn_cast<llvm::BitCastInst>(OtherArm)) {
                if (OtherBC->getOperand(0) == Inner)
                  other_is_bc_inner = true;
              }
              if (!other_is_bc_inner && Outer->hasOneUse()) {
                if (auto *OBC = llvm::dyn_cast<llvm::BitCastInst>(*Outer->user_begin());
                    OBC && OBC->getParent() == &BB && OBC->getType() == BO->getType()) {
                  has_sel = true;
                }
              }
            }
          } else if (check_sel_use(U)) {
            has_sel = true;
          } else {
            all_ok = false;
            break;
          }
        }
        if (all_ok && has_sel && common_arm != -1) {
          BO->setOperand(k, (common_arm == 0) ? Inner->getTrueValue() : Inner->getFalseValue());
          changed = true;
        }
      }
    }
  }
  return changed;
}

static bool fold_select_under_same_cond(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->hasOneUse())
        continue;
      if (!llvm::isa<llvm::Constant>(SI->getTrueValue()) &&
          !llvm::isa<llvm::Constant>(SI->getFalseValue()))
        continue;
      llvm::Value *Cond = SI->getCondition();

      bool saw_true = false;
      bool saw_false = false;
      bool ok = true;
      std::vector<llvm::Value *> queue;
      std::unordered_set<llvm::Value *> visited;
      queue.push_back(SI);
      visited.insert(SI);

      for (size_t qi = 0; qi < queue.size() && ok; ++qi) {
        if (visited.size() > 32) {
          ok = false;
          break;
        }
        llvm::Value *Cur = queue[qi];
        if (Cur->use_empty()) {
          ok = false;
          break;
        }
        for (llvm::Use &U : Cur->uses()) {
          auto *Usr = llvm::dyn_cast<llvm::Instruction>(U.getUser());
          if (!Usr || Usr->getParent() != &BB) {
            ok = false;
            break;
          }
          if (auto *LeafSel = llvm::dyn_cast<llvm::SelectInst>(Usr)) {
            if (LeafSel->getCondition() == Cond && U.getOperandNo() != 0) {
              if (U.getOperandNo() == 1)
                saw_true = true;
              else if (U.getOperandNo() == 2)
                saw_false = true;
              continue;
            }
          }
          /* First hop from SI must be a SelectInst or BinaryOperator with a Constant
           * operand (so foldOpIntoSelect fires before foldSelectValueEquivalence);
           * subsequent hops may traverse any pure arithmetic/cast/select. */
          if (Cur == SI) {
            auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Usr);
            if (!BO || (!llvm::isa<llvm::Constant>(BO->getOperand(0)) &&
                        !llvm::isa<llvm::Constant>(BO->getOperand(1)))) {
              ok = false;
              break;
            }
          }
          if (Usr->mayHaveSideEffects() || Usr->isTerminator() ||
              llvm::isa<llvm::PHINode>(Usr) || llvm::isa<llvm::CallBase>(Usr) ||
              llvm::isa<llvm::BitCastInst>(Usr)) {
            ok = false;
            break;
          }
          if (visited.insert(Usr).second) {
            queue.push_back(Usr);
          }
        }
      }

      if (ok && (saw_true != saw_false)) {
        llvm::Value *Repl = saw_true ? SI->getTrueValue() : SI->getFalseValue();
        SI->replaceAllUsesWith(Repl);
        SI->eraseFromParent();
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::foldSelectValueEquivalence (backward walk from LeafSel):
   * For `LeafSel = select C, RootBO, ConstantFP`, walk backward through pure
   * single-use FP `fmul` chains (depth <= 2) in the non-constant arm and
   * replace any operand `select C, A, B` (with distinct operands) with `A`/`B`. */
  for (auto &BB : F) {
    for (auto &Inst : BB) {
      auto *LeafSel = llvm::dyn_cast<llvm::SelectInst>(&Inst);
      if (!LeafSel || !LeafSel->getType()->isFloatingPointTy())
        continue;
      llvm::Value *Cond = LeafSel->getCondition();
      for (int arm = 0; arm < 2; ++arm) {
        llvm::Value *OtherArm = arm == 0 ? LeafSel->getFalseValue()
                                         : LeafSel->getTrueValue();
        if (!llvm::isa<llvm::ConstantFP>(OtherArm))
          continue;
        llvm::Value *Root = arm == 0 ? LeafSel->getTrueValue()
                                     : LeafSel->getFalseValue();
        auto *RootBO = llvm::dyn_cast<llvm::BinaryOperator>(Root);
        if (!RootBO || RootBO->getOpcode() != llvm::Instruction::FMul ||
            !RootBO->hasOneUse() || RootBO->getParent() != &BB)
          continue;
        llvm::SmallVector<std::pair<llvm::BinaryOperator *, unsigned>, 4> Work;
        Work.push_back({RootBO, 0});
        while (!Work.empty()) {
          auto [CurBO, depth] = Work.pop_back_val();
          if (depth >= 2)
            continue;
          if (CurBO->getOperand(0) == CurBO->getOperand(1))
            continue;
          for (unsigned oi = 0, oe = CurBO->getNumOperands(); oi != oe; ++oi) {
            llvm::Value *Op = CurBO->getOperand(oi);
            if (auto *InnerSel = llvm::dyn_cast<llvm::SelectInst>(Op);
                InnerSel && InnerSel->getCondition() == Cond) {
              llvm::Value *Repl = arm == 0 ? InnerSel->getTrueValue()
                                           : InnerSel->getFalseValue();
              CurBO->setOperand(oi, Repl);
              changed = true;
              if (InnerSel->use_empty()) {
                llvm::Instruction *DeadOther = llvm::dyn_cast<llvm::Instruction>(
                    arm == 0 ? InnerSel->getFalseValue()
                             : InnerSel->getTrueValue());
                InnerSel->eraseFromParent();
                if (DeadOther && DeadOther->use_empty() &&
                    !DeadOther->mayHaveSideEffects() &&
                    !DeadOther->isTerminator())
                  DeadOther->eraseFromParent();
              }
            } else if (auto *SubBO = llvm::dyn_cast<llvm::BinaryOperator>(Op);
                       SubBO && SubBO->getOpcode() == llvm::Instruction::FMul &&
                       SubBO->hasOneUse() && SubBO->getParent() == &BB) {
              Work.push_back({SubBO, depth + 1});
            }
          }
        }
      }
    }
  }
  return changed;
}

/* Transform 6 (Cluster D): SimplifyAssociativeOrCommutative for `or`:
 * `or (or X, ConstC), Y` (where inner `or` is single-use and `Y` is non-const)
 * -> `or (or X, Y), ConstC`. */
static bool reassociate_const_or(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::Or)
        continue;
      llvm::Value *Op0 = BO->getOperand(0);
      llvm::Value *Op1 = BO->getOperand(1);
      if (llvm::isa<llvm::Constant>(Op0) || llvm::isa<llvm::Constant>(Op1))
        continue;

      llvm::BinaryOperator *Inner = nullptr;
      llvm::Value *Other = nullptr;
      if (auto *B0 = llvm::dyn_cast<llvm::BinaryOperator>(Op0);
          B0 && B0->getOpcode() == llvm::Instruction::Or && B0->hasOneUse() &&
          B0->getParent() == &BB && llvm::isa<llvm::ConstantInt>(B0->getOperand(1))) {
        Inner = B0;
        Other = Op1;
      } else if (auto *B1 = llvm::dyn_cast<llvm::BinaryOperator>(Op1);
                 B1 && B1->getOpcode() == llvm::Instruction::Or && B1->hasOneUse() &&
                 B1->getParent() == &BB && llvm::isa<llvm::ConstantInt>(B1->getOperand(1)) &&
                 !llvm::isa<llvm::BinaryOperator>(Op0)) {
        Inner = B1;
        Other = Op0;
      }
      if (!Inner || llvm::isa<llvm::SelectInst>(Other))
        continue;

      llvm::Value *X = Inner->getOperand(0);
      llvm::Value *C = Inner->getOperand(1);
      llvm::IRBuilder<> B(BO);
      llvm::Value *NewInner = B.CreateOr(X, Other);
      llvm::Value *NewOuter = B.CreateOr(NewInner, C);
      BO->replaceAllUsesWith(NewOuter);
      BO->eraseFromParent();
      changed = true;
    }
  }
  /* InstCombinerImpl::visitFSub -> getNegatedExpression on SelectInst:
   * fsub X, (single-use select C, (fneg Y), Y) -> fadd (select C, Y, (fneg Y)), X
   * fsub X, (single-use select C, Y, (fneg Y)) -> fadd (select C, (fneg Y), Y), X */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *FSub = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!FSub || FSub->getOpcode() != llvm::Instruction::FSub)
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(FSub->getOperand(1));
      if (!SI || !SI->hasOneUse())
        continue;
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto is_fneg_of = [](llvm::Value *A, llvm::Value *B) -> bool {
        auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(A);
        return UO && UO->getOpcode() == llvm::Instruction::FNeg &&
               UO->hasAllowContract() && UO->getOperand(0) == B;
      };
      if (!is_fneg_of(TV, FV) && !is_fneg_of(FV, TV))
        continue;
      SI->swapValues();
      if (FSub->hasNoNaNs())
        SI->setHasNoNaNs(true);
      llvm::IRBuilder<> B(FSub);
      llvm::Value *X = FSub->getOperand(0);
      llvm::Value *LHS = llvm::isa<llvm::Constant>(X) ? static_cast<llvm::Value *>(SI) : X;
      llvm::Value *RHS = llvm::isa<llvm::Constant>(X) ? X : static_cast<llvm::Value *>(SI);
      auto *FAdd = llvm::cast<llvm::BinaryOperator>(B.CreateFAdd(LHS, RHS));
      FAdd->copyFastMathFlags(FSub);
      FSub->replaceAllUsesWith(FAdd);
      FSub->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Transform 7 (Cluster G): Floating-point fneg/fmul/fcmp canonicalizations:
 *  - `fneg ConstantFP C` -> `-C`
 *  - `fmul [fmf] X, -1.0` -> `fneg [fmf] X`
 *  - `fcmp [fmf] Pred (fneg X), ConstantFP C` (1-use fneg) -> `fcmp [fmf] swap(Pred) X, -C`
 *  - `fneg (fadd [fmf] (fneg A), B)` (1-use fadd) -> `fsub [fmf] A, B` */
/* visitFNeg: fneg (single-use [bitcast] (single-use select C, [bitcast](fneg Y), [bitcast] Y))
 * -> select [nnan] C, Y, (fneg Y) before InstCombine's fadd(fneg X, C) -> fsub(C, X) hides the fneg. */
static bool fold_fneg_select_of_fneg(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&*It++);
      if (!UO || UO->getOpcode() != llvm::Instruction::FNeg)
        continue;
      llvm::Value *InnerV = UO->getOperand(0);
      auto *OuterBC = llvm::dyn_cast<llvm::BitCastInst>(InnerV);
      if (!OuterBC || !OuterBC->hasOneUse() || !UO->hasOneUse())
        continue;
      auto *FAddUser = llvm::dyn_cast<llvm::BinaryOperator>(*UO->user_begin());
      if (!FAddUser || FAddUser->getOpcode() != llvm::Instruction::FAdd)
        continue;
      auto *Sel = llvm::dyn_cast<llvm::SelectInst>(OuterBC->getOperand(0));
      if (!Sel || !Sel->hasOneUse())
        continue;
      auto unwrap_to_ty = [&](llvm::Value *V) -> llvm::Value * {
        if (V->getType() == UO->getType())
          return V;
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V))
          if (BC->hasOneUse() && BC->getOperand(0)->getType() == UO->getType())
            return BC->getOperand(0);
        return nullptr;
      };
      llvm::Value *TV = unwrap_to_ty(Sel->getTrueValue());
      llvm::Value *FV = unwrap_to_ty(Sel->getFalseValue());
      auto is_fneg_of = [](llvm::Value *A, llvm::Value *B) -> bool {
        auto *N = llvm::dyn_cast<llvm::UnaryOperator>(A);
        return N && N->getOpcode() == llvm::Instruction::FNeg &&
               N->getOperand(0) == B;
      };
      if (!TV || !FV)
        continue;
      auto *NegArm = is_fneg_of(TV, FV)
                         ? llvm::cast<llvm::UnaryOperator>(TV)
                         : (is_fneg_of(FV, TV)
                                ? llvm::cast<llvm::UnaryOperator>(FV)
                                : nullptr);
      if (!NegArm || NegArm->hasAllowContract())
        continue;
      llvm::Value *PosArm = (NegArm == TV) ? FV : TV;
      llvm::IRBuilder<> Builder(UO);
      llvm::Value *NewNeg = Builder.CreateFNegFMF(PosArm, UO);
      llvm::Value *NewTV = (NegArm == TV) ? PosArm : NewNeg;
      llvm::Value *NewFV = (NegArm == TV) ? NewNeg : PosArm;
      auto *NewSel = llvm::cast<llvm::SelectInst>(
          Builder.CreateSelect(Sel->getCondition(), NewTV, NewFV));
      if (UO->hasNoNaNs())
        NewSel->setHasNoNaNs(true);
      if (NegArm->hasAllowContract())
        NewSel->setHasAllowContract(true);
      UO->replaceAllUsesWith(NewSel);
      UO->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

static bool fold_fneg_fmul_fcmp(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&I);
          UO && UO->getOpcode() == llvm::Instruction::FNeg) {
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(UO->getOperand(0))) {
          llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
          UO->replaceAllUsesWith(NegC);
          UO->eraseFromParent();
          changed = true;
          continue;
        }
        /* fneg (fadd (fneg A), B) -> fsub A, B */
        if (auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(UO->getOperand(0));
            Add && Add->getOpcode() == llvm::Instruction::FAdd && Add->hasOneUse()) {
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          if (auto *NegA = llvm::dyn_cast<llvm::UnaryOperator>(Add->getOperand(0));
              NegA && NegA->getOpcode() == llvm::Instruction::FNeg) {
            A = NegA->getOperand(0);
            B = Add->getOperand(1);
          } else if (auto *NegB = llvm::dyn_cast<llvm::UnaryOperator>(Add->getOperand(1));
                     NegB && NegB->getOpcode() == llvm::Instruction::FNeg) {
            A = NegB->getOperand(0);
            B = Add->getOperand(0);
          }
          if (A && B) {
            llvm::IRBuilder<> Builder(UO);
            Builder.setFastMathFlags(UO->getFastMathFlags());
            llvm::Value *Sub = Builder.CreateFSub(A, B);
            UO->replaceAllUsesWith(Sub);
            UO->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* fmul X, -1.0 -> fneg X; fmul (fneg X), ConstFP C (1-use fneg) -> fmul X, -C */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          BO && BO->getOpcode() == llvm::Instruction::FMul) {
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(BO->getOperand(1))) {
          if (CFP->isExactlyValue(-1.0)) {
            llvm::IRBuilder<> Builder(BO);
            Builder.setFastMathFlags(BO->getFastMathFlags());
            llvm::Value *Neg = Builder.CreateFNeg(BO->getOperand(0));
            BO->replaceAllUsesWith(Neg);
            BO->eraseFromParent();
            changed = true;
            continue;
          }
          if (auto *Neg = llvm::dyn_cast<llvm::UnaryOperator>(BO->getOperand(0));
              Neg && Neg->getOpcode() == llvm::Instruction::FNeg && Neg->hasOneUse()) {
            llvm::IRBuilder<> Builder(BO);
            Builder.setFastMathFlags(BO->getFastMathFlags());
            llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
            llvm::Value *NewMul = Builder.CreateFMul(Neg->getOperand(0), NegC);
            BO->replaceAllUsesWith(NewMul);
            BO->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* fcmp Pred (fneg X), ConstC -> fcmp swap(Pred) X, -ConstC */
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
        if (auto *Neg = llvm::dyn_cast<llvm::UnaryOperator>(FC->getOperand(0));
            Neg && Neg->getOpcode() == llvm::Instruction::FNeg && Neg->hasOneUse()) {
          if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FC->getOperand(1))) {
            llvm::IRBuilder<> Builder(FC);
            Builder.setFastMathFlags(FC->getFastMathFlags());
            llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
            llvm::Value *NewFC =
                Builder.CreateFCmp(FC->getSwappedPredicate(), Neg->getOperand(0), NegC);
            FC->replaceAllUsesWith(NewFC);
            FC->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}

/* Transform 8: InstCombinerImpl::foldSelectOpOp (0x227d910) for BitCastInst.
 * Folds `select i1 C, (bitcast SrcTy A to DstTy), (bitcast SrcTy B to DstTy)`
 * when at least one bitcast arm is single-use and all users of the select are
 * reverse bitcasts back to SrcTy. */
static bool fold_select_bitcast_op_op(llvm::Function &F, llvm::SmallPtrSetImpl<llvm::SelectInst *> *created_sels = nullptr) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty())
        continue;
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      auto *C1 = llvm::dyn_cast<llvm::Constant>(SI->getTrueValue());
      auto *C2 = llvm::dyn_cast<llvm::Constant>(SI->getFalseValue());
      llvm::Type *SrcTy = nullptr;
      llvm::Value *NewTV = nullptr;
      llvm::Value *NewFV = nullptr;
      bool both_one_use = false;
      if (BC1 && BC2) {
        if (BC1->getSrcTy() != BC2->getSrcTy())
          continue;
        both_one_use = BC1->hasOneUse() && BC2->hasOneUse();
        if (!BC1->hasOneUse() && !BC2->hasOneUse())
          continue;
        if (!both_one_use && !SI->hasOneUse())
          continue;
        /* Mirror LLVM 15 worklist order when a local multi-use bitcast in BB feeds
         * two same-condition selects in BB: defer the earlier select one iteration so
         * the later select unwraps and folds to PHI first (0b961156ffbd). */
        if (!both_one_use) {
          llvm::BitCastInst *MultiBC = BC1->hasOneUse() ? BC2 : BC1;
          if (MultiBC->getParent() == &BB) {
            bool has_later_same_cond_sel = false;
            for (llvm::User *MU : MultiBC->users()) {
              if (auto *OSI = llvm::dyn_cast<llvm::SelectInst>(MU);
                  OSI && OSI != SI && OSI->getParent() == &BB &&
                  OSI->getCondition() == SI->getCondition() &&
                  SI->comesBefore(OSI)) {
                has_later_same_cond_sel = true;
                break;
              }
            }
            if (has_later_same_cond_sel)
              continue;
          }
        }
        SrcTy = BC1->getSrcTy();
        NewTV = BC1->getOperand(0);
        NewFV = BC2->getOperand(0);
      } else if (BC1 && C2 && BC1->hasOneUse() && (SI->getType()->isFloatingPointTy() || !SI->hasOneUse())) {
        SrcTy = BC1->getSrcTy();
        if (!llvm::CastInst::isBitCastable(C2->getType(), SrcTy))
          continue;
        both_one_use = true;
        NewTV = BC1->getOperand(0);
        NewFV = llvm::ConstantExpr::getBitCast(C2, SrcTy);
      } else if (BC2 && C1 && BC2->hasOneUse() && (SI->getType()->isFloatingPointTy() || !SI->hasOneUse())) {
        SrcTy = BC2->getSrcTy();
        if (!llvm::CastInst::isBitCastable(C1->getType(), SrcTy))
          continue;
        both_one_use = true;
        NewTV = llvm::ConstantExpr::getBitCast(C1, SrcTy);
        NewFV = BC2->getOperand(0);
      } else {
        continue;
      }
      bool all_rev = true;
      std::unordered_set<llvm::BitCastInst *> rev_bcs;
      for (llvm::User *U : SI->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (!UBC || UBC->getDestTy() != SrcTy) {
          all_rev = false;
          break;
        }
        rev_bcs.insert(UBC);
      }
      bool is_const_arm_int = !(BC1 && BC2) && !SI->getType()->isFloatingPointTy();
      if (is_const_arm_int && all_rev && !rev_bcs.empty()) {
        for (llvm::BitCastInst *UBC : rev_bcs) {
          if (UBC->getParent() == SI->getParent()) {
            all_rev = false;
            break;
          }
        }
      }
      if (!all_rev || rev_bcs.empty()) {
        /* Also unwrap `select i1 C, float 0.0, (single-use bitcast i32 (zext i1) to float)`
         * (symmetric) into `bitcast (select i1 C, i32 0, (zext i1)) to float` so
         * `fold_zext_i1_mul_shl_and_nested_select` folds it to `zext i1 (!C & X)` (8c5d06e7d68d). */
        auto is_zero_zext_pair = [&](llvm::BitCastInst *BC, llvm::Constant *C) -> bool {
          if (!BC || !C || !BC->hasOneUse() || !SrcTy->isIntegerTy())
            return false;
          auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(C);
          auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(BC->getOperand(0));
          return CFP && CFP->isZero() && ZE && ZE->getSrcTy()->isIntegerTy(1);
        };
        if (is_zero_zext_pair(BC1, C2) || is_zero_zext_pair(BC2, C1)) {
          bool zero_is_true = is_zero_zext_pair(BC2, C1);
          auto *ZE = llvm::cast<llvm::ZExtInst>((zero_is_true ? BC2 : BC1)->getOperand(0));
          llvm::Value *Cond = SI->getCondition();
          llvm::Value *X = ZE->getOperand(0);
          llvm::IRBuilder<> IRB(SI);
          llvm::Value *NewI1 = nullptr;
          if (zero_is_true) {
            /* select C, 0, zext(X) -> zext(!C & X); if X = !Y, zext(!(C | Y)) */
            llvm::Value *Y = nullptr;
            if (auto *XBO = llvm::dyn_cast<llvm::BinaryOperator>(X);
                XBO && XBO->getOpcode() == llvm::Instruction::Xor) {
              if (auto *XC1 = llvm::dyn_cast<llvm::ConstantInt>(XBO->getOperand(1)); XC1 && XC1->isOne())
                Y = XBO->getOperand(0);
              else if (auto *XC0 = llvm::dyn_cast<llvm::ConstantInt>(XBO->getOperand(0)); XC0 && XC0->isOne())
                Y = XBO->getOperand(1);
            }
            if (Y) {
              /* Reuse an existing `or C, Y` / `or Y, C` in the function if one dominates SI. */
              llvm::Value *OrV = nullptr;
              for (llvm::User *CU : Cond->users()) {
                if (auto *OB = llvm::dyn_cast<llvm::BinaryOperator>(CU);
                    OB && OB->getOpcode() == llvm::Instruction::Or &&
                    ((OB->getOperand(0) == Cond && OB->getOperand(1) == Y) ||
                     (OB->getOperand(0) == Y && OB->getOperand(1) == Cond))) {
                  OrV = OB;
                  break;
                }
              }
              if (!OrV)
                OrV = IRB.CreateOr(Cond, Y);
              NewI1 = IRB.CreateXor(OrV, llvm::ConstantInt::getTrue(F.getContext()));
            } else {
              llvm::Value *NotC = IRB.CreateXor(Cond, llvm::ConstantInt::getTrue(F.getContext()));
              NewI1 = IRB.CreateAnd(NotC, X);
            }
          } else {
            NewI1 = IRB.CreateAnd(Cond, X);
          }
          llvm::Value *NewZ = IRB.CreateZExt(NewI1, SrcTy);
          auto *NewBC = new llvm::BitCastInst(NewZ, SI->getType(), "", SI);
          SI->replaceAllUsesWith(NewBC);
          SI->eraseFromParent();
          if (BC1 && BC1->use_empty()) BC1->eraseFromParent();
          if (BC2 && BC2->use_empty()) BC2->eraseFromParent();
          if (ZE->use_empty()) ZE->eraseFromParent();
          changed = true;
        }
        continue;
      }
      bool same_cond_nested_bc = false;
      if (auto *ST0 = llvm::dyn_cast<llvm::SelectInst>(NewTV);
          ST0 && ST0->getCondition() == SI->getCondition())
        same_cond_nested_bc = true;
      if (auto *SF0 = llvm::dyn_cast<llvm::SelectInst>(NewFV);
          SF0 && SF0->getCondition() == SI->getCondition())
        same_cond_nested_bc = true;
      llvm::Instruction *InsPt =
          (both_one_use || same_cond_nested_bc)
              ? static_cast<llvm::Instruction *>(SI)
              : static_cast<llvm::Instruction *>(*rev_bcs.begin());
      if (rev_bcs.size() == 1 && (*rev_bcs.begin())->getParent() != SI->getParent() &&
          !same_cond_nested_bc) {
        InsPt = *rev_bcs.begin();
      }
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(
          SI->getCondition(), NewTV, NewFV, "", InsPt);
      if (created_sels)
        created_sels->insert(NewSel);
      if (auto *ST = llvm::dyn_cast<llvm::SelectInst>(NewTV)) {
        if (auto *SF = llvm::dyn_cast<llvm::SelectInst>(NewFV)) {
          if (ST != SF && ST->hasOneUse() && SF->hasOneUse() &&
              ST->getParent() == SI->getParent() && SF->getParent() == SI->getParent() &&
              llvm::isa<llvm::ConstantFP>(ST->getTrueValue()) &&
              llvm::isa<llvm::ConstantFP>(ST->getFalseValue()) &&
              llvm::isa<llvm::ConstantFP>(SF->getTrueValue()) &&
              llvm::isa<llvm::ConstantFP>(SF->getFalseValue())) {
            ST->moveBefore(NewSel);
            SF->moveBefore(NewSel);
          }
        }
      }
      for (llvm::BitCastInst *UBC : rev_bcs) {
        UBC->replaceAllUsesWith(NewSel);
        UBC->eraseFromParent();
      }
      SI->eraseFromParent();
      return true;
    }
  }
  return changed;
}

/* Transform 9: InstCombinerImpl::foldOpIntoSelect for FPTruncInst / FPExtInst
 * when the select is single-use in the same BB and at least one arm is a
 * ConstantFP (e.g., `fptrunc float (select C, -1.0, %x) to half` ->
 * `select C, half -1.0, half (fptrunc %x)`). */
/* Detect fragment shaders from Bifrost intrinsics, matching DDK
 * MaliInstCombiner::commonCastTransforms (0x22b1ef0 -> [vtable+0x148] 0x226ee60:
 * `stage != 2` allows FPExt FoldOpIntoSelect unconditionally on non-fragment
 * shaders, whereas fragment shaders fall through to [vtable+0x130] 0x226ee00). */
static bool is_fragment_shader_fn(const llvm::Function &F) {
  for (const auto &BB : F) {
    for (const auto &I : BB) {
      if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (const auto *Callee = CB->getCalledFunction()) {
          llvm::StringRef N = Callee->getName();
          if (N.startswith("llvm.bifrost.ld.var.") ||
              N.startswith("llvm.bifrost.get.sample.") ||
              N.startswith("llvm.bifrost.get.cumulative.coverage") ||
              N.startswith("llvm.bifrost.blend.") ||
              N.startswith("llvm.bifrost.st.tile.") ||
              N.startswith("llvm.bifrost.discard") ||
              N.startswith("llvm.bifrost.get.pixel.") ||
              N.startswith("llvm.bifrost.get.frag.") ||
              N.startswith("llvm.bifrost.ddx.") ||
              N.startswith("llvm.bifrost.ddy."))
            return true;
        }
      }
    }
  }
  return false;
}

static bool fold_fptrunc_fpext_into_select(llvm::Function &F,
                                           bool do_trunc = true,
                                           bool do_ext = true) {
  const bool is_frag = do_ext ? is_fragment_shader_fn(F) : false;
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *CI = llvm::dyn_cast<llvm::CastInst>(&*It++);
      if (!CI)
        continue;
      bool is_trunc = do_trunc && llvm::isa<llvm::FPTruncInst>(CI);
      bool is_ext = do_ext && llvm::isa<llvm::FPExtInst>(CI);
      if (!is_trunc && !is_ext)
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(CI->getOperand(0));
      if (!SI || !SI->hasOneUse() || SI->getParent() != &BB)
        continue;
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto *CT = llvm::dyn_cast<llvm::ConstantFP>(TV);
      auto *CF = llvm::dyn_cast<llvm::ConstantFP>(FV);
      /* Require >=1 constant arm for FPExt/FPTrunc (matching LLVM 15
       * InstCombinerImpl::foldOpIntoSelect for CastInst). Skip FPExt when a
       * non-constant arm is itself a SelectInst (chained half selects). */
      if (is_ext && ((!CT && !CF) || (CT && CF && (is_frag || !CI->hasOneUse())) ||
                     llvm::isa<llvm::SelectInst>(TV) ||
                     llvm::isa<llvm::SelectInst>(FV)))
        continue;
      if (is_trunc && !CT && !CF)
        continue;
      llvm::Type *DstTy = CI->getDestTy();
      llvm::IRBuilder<> B(CI);
      llvm::Value *NewT =
          CT ? llvm::ConstantExpr::getCast(CI->getOpcode(), CT, DstTy)
             : B.CreateCast(CI->getOpcode(), TV, DstTy);
      llvm::Value *NewF =
          CF ? llvm::ConstantExpr::getCast(CI->getOpcode(), CF, DstTy)
             : B.CreateCast(CI->getOpcode(), FV, DstTy);
      llvm::SelectInst *NewSel =
          llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", CI);
      CI->replaceAllUsesWith(NewSel);
      CI->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      return true;
    }
  }
  return changed;
}

/* Helper: recursively check whether `V` is guaranteed non-negative (>= 0.0 or NaN),
 * matching LLVM 15 `cannotBeOrderedLessThanZero` (ValueTracking.cpp). */
static bool cannot_be_ordered_lt_zero(const llvm::Value *V, unsigned depth = 0) {
  if (!V || depth > 6)
    return false;
  if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V)) {
    return !CFP->isNegative() || CFP->isZero();
  }
  if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(V)) {
    switch (II->getIntrinsicID()) {
    case llvm::Intrinsic::fabs:
      return true;
    case llvm::Intrinsic::maxnum:
      return cannot_be_ordered_lt_zero(II->getArgOperand(0), depth + 1) ||
             cannot_be_ordered_lt_zero(II->getArgOperand(1), depth + 1);
    case llvm::Intrinsic::minnum:
      return cannot_be_ordered_lt_zero(II->getArgOperand(0), depth + 1) &&
             cannot_be_ordered_lt_zero(II->getArgOperand(1), depth + 1);
    default:
      return false;
    }
  }
  if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(V)) {
    return cannot_be_ordered_lt_zero(SI->getTrueValue(), depth + 1) &&
           cannot_be_ordered_lt_zero(SI->getFalseValue(), depth + 1);
  }
  if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
    if (auto *InnerSel = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0))) {
      auto *B1 = llvm::dyn_cast<llvm::BitCastInst>(InnerSel->getTrueValue());
      auto *B2 = llvm::dyn_cast<llvm::BitCastInst>(InnerSel->getFalseValue());
      if (B1 && B2 && B1->getSrcTy() == BC->getDestTy() && B2->getSrcTy() == BC->getDestTy()) {
        return cannot_be_ordered_lt_zero(B1->getOperand(0), depth + 1) &&
               cannot_be_ordered_lt_zero(B2->getOperand(0), depth + 1);
      }
    }
  }
  return false;
}

static bool is_bitcast_or_bitcast_select(const llvm::Value *V, llvm::Type *SrcTy,
                                         unsigned depth = 0,
                                         const llvm::Instruction *BeforeCtx = nullptr) {
  if (!V || depth > 3)
    return false;
  if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
    if (BC->getSrcTy() != SrcTy)
      return false;
    if (depth > 0 && BeforeCtx && !BC->hasOneUse()) {
      /* Check if BC still has another live user when BeforeCtx (the SelectInst)
       * is visited in LLVM 15 forward RPO order. A PHINode in an earlier block
       * with a BitCast user to SrcTy, or an earlier same-condition SelectInst
       * in the same block, has already folded and dropped its use of BC. */
      const llvm::BasicBlock *CtxBB = BeforeCtx->getParent();
      const llvm::Function *Fn = CtxBB->getParent();
      auto bb_precedes = [&](const llvm::BasicBlock *A, const llvm::BasicBlock *B) {
        if (A == B) return false;
        for (const auto &BB : *Fn) {
          if (&BB == A) return true;
          if (&BB == B) return false;
        }
        return false;
      };
      const auto *CtxSel = llvm::dyn_cast<llvm::SelectInst>(BeforeCtx);
      for (const llvm::User *U : BC->users()) {
        if (U == BeforeCtx)
          continue;
        if (auto *UPN = llvm::dyn_cast<llvm::PHINode>(U)) {
          if (bb_precedes(UPN->getParent(), CtxBB)) {
            bool phi_has_bc = false;
            for (const llvm::User *PU : UPN->users()) {
              if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(PU);
                  PBC && PBC->getDestTy() == SrcTy) {
                phi_has_bc = true;
                break;
              }
            }
            if (phi_has_bc)
              continue;
          }
        }
        if (CtxSel) {
          if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(U);
              USI && USI->getParent() == CtxBB && USI->comesBefore(BeforeCtx) &&
              USI->getCondition() == CtxSel->getCondition()) {
            continue;
          }
        }
        return false;
      }
    }
    return true;
  }
  if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(V)) {
    if (BeforeCtx) {
      for (const llvm::User *U : SI->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (!UBC || UBC->getDestTy() != SrcTy)
          continue;
        if (UBC->getParent() != BeforeCtx->getParent() || UBC->comesBefore(BeforeCtx))
          return true;
      }
      if (!SI->hasOneUse())
        return false;
    }
    return is_bitcast_or_bitcast_select(SI->getTrueValue(), SrcTy, depth + 1,
                                         BeforeCtx ? SI : nullptr) &&
           is_bitcast_or_bitcast_select(SI->getFalseValue(), SrcTy, depth + 1,
                                         BeforeCtx ? SI : nullptr);
  }
  if (BeforeCtx) {
    if (auto *PN = llvm::dyn_cast<llvm::PHINode>(V)) {
      if (PN->getNumIncomingValues() == 0)
        return false;
      /* Check if PN has a BitCastInst user to SrcTy that precedes BeforeCtx
       * (either in a different block or earlier in the same block), so LLVM 15's
       * forward RPO scan already folded PN before visiting BeforeCtx. */
      bool has_earlier_bc = false;
      for (const llvm::User *U : PN->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (!UBC || UBC->getDestTy() != SrcTy)
          continue;
        if (UBC->getParent() != BeforeCtx->getParent() || UBC->comesBefore(BeforeCtx)) {
          has_earlier_bc = true;
          break;
        }
      }
      if (!has_earlier_bc)
        return false;
      if (depth > 0) {
        unsigned non_bc_uses = 0;
        for (const llvm::User *U : PN->users()) {
          auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
          if (UBC && UBC->getDestTy() == SrcTy)
            continue;
          if (++non_bc_uses > 1)
            return false;
        }
      }
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
        const llvm::Value *IV = PN->getIncomingValue(i);
        if (llvm::isa<llvm::Constant>(IV))
          continue;
        if (!is_bitcast_or_bitcast_select(IV, SrcTy, depth + 1, nullptr))
          return false;
      }
      return true;
    }
  }
  return false;
}

/* Pre-pass (`PYLLVM_NEWPM_MALI_IC_PRE`): LLVM 15 `getComplexity` canonicalization
 * on `fmul` before `bitcast(select)` folds away: BitCastInst (complexity 2) on
 * LHS vs CallInst/BinaryOperator/SelectInst/PHINode/ExtractElementInst (3) on RHS. */
static llvm::Value *match_not_i1(llvm::Value *V) {
  auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (!BO || BO->getOpcode() != llvm::Instruction::Xor)
    return nullptr;
  if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      CI && CI->isOne())
    return BO->getOperand(0);
  if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
      CI && CI->isOne())
    return BO->getOperand(1);
  return nullptr;
}

/* SimplifySelectInst: `select !C, A, (select C, B, X)` -> `select C, B, A`
 * (and symmetric forms) + recursively erase ONLY instructions made dead by
 * the dropped select/condition operands (never touching unrelated dead IR). */
/* InstCombinerImpl::foldSelectValueEquivalence for the common MaliIC pattern:
 *   %s1  = select i1 %C, float %A, float %B
 *   %op  = fmul float %K, %s1     (or %s1, %K) -- single-use -> bitcast -> %s2
 *   %bc1 = bitcast float %op to i32
 *   %bc2 = bitcast float %s1 to i32
 *   %s2  = select i1 %C, i32 %bc1, i32 %bc2   (or float select without bitcasts)
 * Inside the true arm of %s2, %C is true so %s1 == %A; replacing %s1 with %A
 * in %op drops %s1's second use so %bc2/%s1 fold cleanly with %s2. */
static bool fold_select_arm_binop_equivalence(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *S2 = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!S2)
        continue;
      llvm::Value *C = S2->getCondition();
      for (int arm = 0; arm < 2; ++arm) {
        auto *ArmBC = llvm::dyn_cast<llvm::BitCastInst>(
            (arm == 0) ? S2->getTrueValue() : S2->getFalseValue());
        auto *OtherBC = llvm::dyn_cast<llvm::BitCastInst>(
            (arm == 0) ? S2->getFalseValue() : S2->getTrueValue());
        if (!ArmBC || !ArmBC->hasOneUse() || !OtherBC)
          continue;
        auto *OtherSI = llvm::dyn_cast<llvm::SelectInst>(OtherBC->getOperand(0));
        if (!OtherSI || OtherSI->getCondition() != C)
          continue;
        llvm::Value *PassArm = (arm == 0) ? OtherSI->getFalseValue() : OtherSI->getTrueValue();
        if (llvm::isa<llvm::Constant>(PassArm))
          continue;
        llvm::Value *ArmCore = ArmBC->getOperand(0);
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(ArmCore);
        if (!BO || !BO->hasOneUse())
          continue;
        llvm::Value *Repl = (arm == 0) ? OtherSI->getTrueValue() : OtherSI->getFalseValue();
        bool replaced = false;
        for (unsigned oi = 0; oi < 2; ++oi) {
          if (BO->getOperand(oi) == OtherSI) {
            BO->setOperand(oi, Repl);
            replaced = true;
          }
        }
        if (replaced)
          changed = true;
      }
      /* InstCombinerImpl::simplifyWithOpReplaced on SelectInst:
       * select C, (single-use BO(..., single-use select C, A, B)), D
       *   -> select C, (BO(..., A)), D (and symmetric false arm) (`9f605a6a`),
       * including through single-use BitCast(Select(C, BitCast(A), _)) (`5dc6ff6232bc`). */
      for (int arm = 0; arm < 2; ++arm) {
        llvm::Value *ArmV = (arm == 0) ? S2->getTrueValue() : S2->getFalseValue();
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(ArmV);
        if (!BO || !BO->hasOneUse())
          continue;
        for (unsigned oi = 0; oi < 2; ++oi) {
          llvm::Value *Op = BO->getOperand(oi);
          llvm::Value *UnwrappedOp = Op;
          if (auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(UnwrappedOp)) {
            if (auto *BC0 = llvm::dyn_cast<llvm::BitCastInst>(BC1->getOperand(0));
                BC0 && BC0->getSrcTy() == BC1->getDestTy()) {
              UnwrappedOp = BC0->getOperand(0);
            }
          }
          if (auto *InnerSI = llvm::dyn_cast<llvm::SelectInst>(UnwrappedOp);
              InnerSI && InnerSI->getCondition() == C &&
              (InnerSI->hasOneUse() ||
               (!llvm::isa<llvm::Constant>(InnerSI->getTrueValue()) &&
                !llvm::isa<llvm::Constant>(InnerSI->getFalseValue())))) {
            llvm::Value *Repl = (arm == 0) ? InnerSI->getTrueValue() : InnerSI->getFalseValue();
            BO->setOperand(oi, Repl);
            if (InnerSI->use_empty())
              InnerSI->eraseFromParent();
            changed = true;
          } else if (oi == 0) {
            if (auto *OpBC = llvm::dyn_cast<llvm::BitCastInst>(Op);
                OpBC && OpBC->hasOneUse()) {
              if (auto *InnerSI = llvm::dyn_cast<llvm::SelectInst>(OpBC->getOperand(0));
                  InnerSI && !InnerSI->hasOneUse() && InnerSI->getCondition() == C &&
                  !llvm::isa<llvm::Constant>(InnerSI->getTrueValue()) &&
                  !llvm::isa<llvm::Constant>(InnerSI->getFalseValue())) {
              bool all_users_bc_or_sel = true;
              for (llvm::User *IU : InnerSI->users()) {
                if (llvm::isa<llvm::BitCastInst>(IU) || llvm::isa<llvm::SelectInst>(IU))
                  continue;
                all_users_bc_or_sel = false;
                break;
              }
              llvm::Value *ArmInner = (arm == 0) ? InnerSI->getTrueValue() : InnerSI->getFalseValue();
              auto *ArmInnerBC = llvm::dyn_cast<llvm::BitCastInst>(ArmInner);
                if (all_users_bc_or_sel && ArmInnerBC && ArmInnerBC->getSrcTy() == OpBC->getDestTy()) {
                  BO->setOperand(oi, ArmInnerBC->getOperand(0));
                  bool inner_has_persistent_use = false;
                  for (llvm::User *IU : InnerSI->users()) {
                    if (IU == OpBC)
                      continue;
                    if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(IU);
                        USI && USI->getCondition() == InnerSI->getCondition() &&
                        USI->getParent() == OpBC->getParent() &&
                        USI->comesBefore(OpBC))
                      continue;
                    inner_has_persistent_use = true;
                    break;
                  }
                  auto *IBC1 = llvm::dyn_cast<llvm::BitCastInst>(InnerSI->getTrueValue());
                  auto *IBC2 = llvm::dyn_cast<llvm::BitCastInst>(InnerSI->getFalseValue());
                  bool inner_folds_opop = IBC1 && IBC2 &&
                      IBC1->getSrcTy() == IBC2->getSrcTy() &&
                      (IBC1->hasOneUse() || IBC2->hasOneUse());
                  if (BO->isCommutative() && inner_has_persistent_use &&
                      !inner_folds_opop &&
                      llvm::isa<llvm::CallInst>(BO->getOperand(1)))
                    BO->swapOperands();
                  if (OpBC->use_empty())
                    OpBC->eraseFromParent();
                  changed = true;
                }
              }
            }
          }
        }
      }
    }
  }
  return changed;
}

static bool fold_arm_guarded_binop_select(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    /* Generalized arm-guarded binop operand replacement (`09ff37a9f59b`):
     * When BO in BB uses InnerSI = select C, A, B (and all users of InnerSI are BO),
     * and EVERY use of BO only observes BO when C == true (or every use only when C == false)
     * — via SelectInst(C, BO, _)/(C, _, BO) or a unique-pred branch edge of `br i1 C` —
     * replace InnerSI in BO with A (or B). */
    auto *BrTerm = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->use_empty())
        continue;
      for (unsigned oi = 0; oi < 2; ++oi) {
        auto *InnerSI = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(oi));
        if (!InnerSI)
          continue;
        bool all_inner_uses_in_bo = true;
        for (llvm::User *U : InnerSI->users()) {
          if (U != BO) {
            all_inner_uses_in_bo = false;
            break;
          }
        }
        if (!all_inner_uses_in_bo)
          continue;
        llvm::Value *C = InnerSI->getCondition();
        if (llvm::isa<llvm::Constant>(InnerSI->getTrueValue()) ||
            llvm::isa<llvm::Constant>(InnerSI->getFalseValue()))
          continue;
        for (int arm = 0; arm < 2; ++arm) {
          bool all_guarded = true;
          bool has_sel_user = false;
          for (llvm::Use &U : BO->uses()) {
            llvm::User *Usr = U.getUser();
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Usr)) {
              if (SI->getCondition() == C &&
                  U.getOperandNo() == (arm == 0 ? 1u : 2u)) {
                has_sel_user = true;
                continue;
              }
            }
            if (auto *UI = llvm::dyn_cast<llvm::Instruction>(Usr);
                UI && UI->getParent() != &BB && BrTerm && BrTerm->isConditional() &&
                BrTerm->getCondition() == C &&
                BrTerm->getSuccessor(0) != BrTerm->getSuccessor(1)) {
              llvm::BasicBlock *ExpectedSucc = BrTerm->getSuccessor(arm == 0 ? 0 : 1);
              if (UI->getParent() == ExpectedSucc &&
                  ExpectedSucc->getUniquePredecessor() == &BB)
                continue;
            }
            all_guarded = false;
            break;
          }
          if (all_guarded && has_sel_user) {
            llvm::Value *Repl = (arm == 0) ? InnerSI->getTrueValue() : InnerSI->getFalseValue();
            for (unsigned oj = 0; oj < 2; ++oj) {
              if (BO->getOperand(oj) == InnerSI)
                BO->setOperand(oj, Repl);
            }
            if (InnerSI->use_empty())
              InnerSI->eraseFromParent();
            changed = true;
            break;
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::visitSExt + visitCallInst(llvm.abs) on multi-use power-of-2
 * bit tests:
 *   %and = and i32 %X, (1<<K)   [multi-use, 1 <= K <= 30]
 *   %ic  = icmp ne/sgt i32 %and, 0
 *   %se  = sext i1 %ic to i32   (or select i1 %ic, i32 -1, i32 0)
 *   -> %shl = shl nuw i32 %and, (31-K); %ashr = ashr exact i32 %shl, 31
 * And `llvm.abs.i32(sub 0, %x, false)` -> `llvm.abs.i32(%x, false)`. */
static bool fold_multiuse_pow2_sext_abs(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      llvm::Value *Cond = nullptr;
      if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Inst)) {
        if (SE->getSrcTy()->isIntegerTy(1) && SE->getDestTy()->isIntegerTy(32))
          Cond = SE->getOperand(0);
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inst)) {
        if (SI->getType()->isIntegerTy(32)) {
          auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (TC && FC && TC->isAllOnesValue() && FC->isZero())
            Cond = SI->getCondition();
        }
      }
      if (!Cond)
        continue;
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Cond);
      if (!IC || !IC->hasOneUse())
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_NE && Pred != llvm::ICmpInst::ICMP_SGT)
        continue;
      auto *CZ = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!CZ || !CZ->isZero())
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And || AndI->hasOneUse())
        continue;
      auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!Mask || Mask->getBitWidth() != 32)
        continue;
      uint32_t mval = static_cast<uint32_t>(Mask->getZExtValue());
      if (mval == 0 || (mval & (mval - 1)) != 0 || mval == 1 || mval == 0x80000000u)
        continue;
      unsigned bit = __builtin_ctz(mval);
      unsigned shamt = 31 - bit;
      llvm::IRBuilder<> B(Inst);
      auto *Shl = llvm::cast<llvm::BinaryOperator>(
          B.CreateShl(AndI, llvm::ConstantInt::get(Inst->getType(), shamt), "", /*HasNUW=*/true));
      auto *AShr = llvm::cast<llvm::BinaryOperator>(
          B.CreateAShr(Shl, llvm::ConstantInt::get(Inst->getType(), 31), "", /*IsExact=*/true));
      Inst->replaceAllUsesWith(AShr);
      Inst->eraseFromParent();
      if (IC->use_empty()) {
        if (&*It == IC) ++It;
        IC->eraseFromParent();
      }
      changed = true;
    }
  }
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *CI = llvm::dyn_cast<llvm::CallInst>(&*It++);
      if (!CI || CI->getIntrinsicID() != llvm::Intrinsic::abs)
        continue;
      auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(CI->getArgOperand(0));
      if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub)
        continue;
      auto *CZ = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
      auto *IntMinPoison = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(1));
      llvm::Value *SubOp = Sub->getOperand(1);
      bool subop_ok = false;
      if (auto *BOp = llvm::dyn_cast<llvm::BinaryOperator>(SubOp);
          BOp && BOp->getOpcode() == llvm::Instruction::AShr) {
        subop_ok = true;
      } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(SubOp);
                 SE && SE->getSrcTy()->isIntegerTy(1)) {
        bool is_and1_cond = false;
        if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SE->getOperand(0))) {
          if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); C0 && C0->isZero()) {
            if (auto *AI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
                AI && AI->getOpcode() == llvm::Instruction::And) {
              if (auto *M = llvm::dyn_cast<llvm::ConstantInt>(AI->getOperand(1)); M && M->getValue().isPowerOf2())
                is_and1_cond = true;
            }
          }
        }
        if (!is_and1_cond)
          subop_ok = true;
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(SubOp); SI && !SI->hasOneUse()) {
        auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        bool is_and1_cond = false;
        if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition())) {
          if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); C0 && C0->isZero()) {
            if (auto *AI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
                AI && AI->getOpcode() == llvm::Instruction::And) {
              if (auto *M = llvm::dyn_cast<llvm::ConstantInt>(AI->getOperand(1)); M && M->isOne())
                is_and1_cond = true;
            }
          }
        }
        if (!is_and1_cond && TC && FC && ((TC->isAllOnesValue() && FC->isZero()) ||
                                          (FC->isAllOnesValue() && TC->isZero())))
          subop_ok = true;
      }
      if (CZ && CZ->isZero() && IntMinPoison && IntMinPoison->isZero() && subop_ok) {
        CI->setArgOperand(0, SubOp);
        if (Sub->use_empty()) {
          if (&*It == Sub) ++It;
          Sub->eraseFromParent();
        }
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::visitAShr / SimplifyDemandedBits:
   * ashr [exact] (and iN X, INT_MIN), N-1 -> ashr iN X, N-1 (sign bit only). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!AShr || AShr->getOpcode() != llvm::Instruction::AShr)
        continue;
      auto *ShAmt = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
      unsigned BW = AShr->getType()->getIntegerBitWidth();
      if (!ShAmt || ShAmt->getZExtValue() != BW - 1)
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(AShr->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And)
        continue;
      auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!Mask || !Mask->isMinValue(/*isSigned=*/true))
        continue;
      AShr->setOperand(0, AndI->getOperand(0));
      AShr->setIsExact(false);
      if (AndI->use_empty()) {
        if (&*It == AndI) ++It;
        AndI->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

static bool simplify_complementary_selects(llvm::Function &F, llvm::SmallPtrSetImpl<const llvm::SelectInst *> *rewritten = nullptr) {
  bool changed = false;
  llvm::SmallVector<llvm::Instruction *, 16> dead_wl;
  auto push_if_inst = [&](llvm::Value *V) {
    if (auto *I = llvm::dyn_cast<llvm::Instruction>(V))
      dead_wl.push_back(I);
  };
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Value *C = SI->getCondition();
      llvm::Value *NotC = match_not_i1(C);
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      if (TV == FV) {
        SI->replaceAllUsesWith(TV);
        SI->eraseFromParent();
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(TV)) {
          llvm::SmallVector<llvm::BitCastInst *, 4> rev_bcs;
          for (llvm::User *U : BC->users()) {
            if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
                UBC && UBC->getDestTy() == BC->getSrcTy()) {
              rev_bcs.push_back(UBC);
            }
          }
          for (llvm::BitCastInst *UBC : rev_bcs) {
            if (&*It == UBC) ++It;
            UBC->replaceAllUsesWith(BC->getOperand(0));
            UBC->eraseFromParent();
          }
          if (BC->use_empty())
            push_if_inst(BC);
        }
        changed = true;
        continue;
      }
      if (auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(FV)) {
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FBC->getOperand(0));
            FSI && FSI->hasOneUse() && FSI->getCondition() == C) {
          if (auto *InnerBC = llvm::dyn_cast<llvm::BitCastInst>(FSI->getFalseValue());
              InnerBC && InnerBC->getSrcTy() == SI->getType()) {
            /* select C, A, (bitcast (select C, X, (bitcast B))) -> select C, A, B */
            (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setFalseValue(InnerBC->getOperand(0));
            push_if_inst(FBC);
            changed = true;
            continue;
          }
        }
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FBC->getOperand(0));
            FBC->hasOneUse() && FSI && FSI->hasOneUse() &&
            FSI->getParent() == SI->getParent()) {
          /* Upstream LLVM 15 foldSelectOpOp + SimplifySelectInst:
           * When SI = select C, (1u bitcast fpTy A to intTy), (1u bitcast fpTy FSI to intTy)
           * and FSI = select !C, ConstFP K, NonBC (where NonBC is NOT a reverse bitcast from
           * intTy so visitBitCast(FBC) did NOT fold FBC into select intTy first),
           * foldSelectOpOp lifts both single-use bitcasts out of SI into
           *   bitcast fpTy (select C, fpTy A, fpTy K) to intTy. */
          auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(TV);
          auto *FXor = llvm::dyn_cast<llvm::BinaryOperator>(FSI->getCondition());
          bool fsi_is_not_c =
              (NotC && FSI->getCondition() == NotC) ||
              (FXor && FXor->getOpcode() == llvm::Instruction::Xor &&
               ((FXor->getOperand(0) == C &&
                 llvm::isa<llvm::ConstantInt>(FXor->getOperand(1)) &&
                 llvm::cast<llvm::ConstantInt>(FXor->getOperand(1))->isOne()) ||
                (FXor->getOperand(1) == C &&
                 llvm::isa<llvm::ConstantInt>(FXor->getOperand(0)) &&
                 llvm::cast<llvm::ConstantInt>(FXor->getOperand(0))->isOne())));
          auto *NonBC = FSI->getFalseValue();
          auto *InnerRevBC = llvm::dyn_cast<llvm::BitCastInst>(NonBC);
          bool fbc_folds_first =
              InnerRevBC && InnerRevBC->getSrcTy() == SI->getType();
          if (TBC && TBC->hasOneUse() && TBC->getSrcTy() == FBC->getSrcTy() &&
              TBC->getSrcTy()->isFloatingPointTy() &&
              SI->getType()->isIntegerTy() && fsi_is_not_c && !fbc_folds_first &&
              llvm::isa<llvm::ConstantFP>(FSI->getTrueValue())) {
            llvm::IRBuilder<> B(SI);
            /* Upstream LLVM 15 visitSelectInst swaps `select !X, A, B -> select X, B, A`
             * before foldSelectOpOp, keeping X live (preserving e.g. fcmp oeq 0.0). */
            llvm::Value *NewSel =
                NotC ? B.CreateSelect(NotC, FSI->getTrueValue(), TBC->getOperand(0))
                     : B.CreateSelect(C, TBC->getOperand(0), FSI->getTrueValue());
            llvm::Value *NewBC = B.CreateBitCast(NewSel, SI->getType());
            SI->replaceAllUsesWith(NewBC);
            SI->eraseFromParent();
            if (TBC->use_empty()) push_if_inst(TBC);
            if (FBC->use_empty()) push_if_inst(FBC);
            if (FSI->use_empty()) push_if_inst(FSI);
            changed = true;
            continue;
          }
        }
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FBC->getOperand(0));
            SI->hasOneUse() && FSI && FSI->hasOneUse() &&
            FSI->getParent() == SI->getParent() && NotC &&
            FSI->getCondition() == NotC) {
          /* select !X, A, (bitcast (select X, ConstFP B, dead)) -> select X, bitcast(B), A */
          if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FSI->getTrueValue());
              CFP && SI->getType()->isIntegerTy(32) && CFP->getType()->isFloatTy()) {
            /* Check if SI's block is a triangle merge for NotC (2 preds: P0 branches
             * on NotC to P1 and BB, P1 branches unconditionally to BB, and BB has a PHI).
             * If FSI's false arm is NOT a surviving reverse bitcast (e.g. it's a bitcast
             * of a single-use load that combines to load float), visitSelectInst(FSI) folds
             * FSI to a float PHI before visitSelectInst(SI) runs. */
            llvm::BasicBlock *BB = SI->getParent();
            bool is_tri_merge = false;
            llvm::BasicBlock *TriTruePred = nullptr;
            llvm::BasicBlock *TriFalsePred = nullptr;
            if (llvm::isa<llvm::PHINode>(BB->front())) {
              llvm::SmallVector<llvm::BasicBlock *, 4> Preds(llvm::predecessors(BB));
              if (Preds.size() == 2) {
                for (int pi = 0; pi < 2; ++pi) {
                  auto *P0 = Preds[pi];
                  auto *P1 = Preds[1 - pi];
                  auto *Br0 = llvm::dyn_cast<llvm::BranchInst>(P0->getTerminator());
                  auto *Br1 = llvm::dyn_cast<llvm::BranchInst>(P1->getTerminator());
                  if (Br0 && Br0->isConditional() && Br0->getCondition() == NotC &&
                      Br1 && Br1->isUnconditional() && Br1->getSuccessor(0) == BB) {
                    if (Br0->getSuccessor(0) == P1 && Br0->getSuccessor(1) == BB) {
                      is_tri_merge = true;
                      TriTruePred = P1;
                      TriFalsePred = P0;
                      break;
                    }
                    if (Br0->getSuccessor(1) == P1 && Br0->getSuccessor(0) == BB) {
                      is_tri_merge = true;
                      TriTruePred = P0;
                      TriFalsePred = P1;
                      break;
                    }
                  }
                }
              }
            }
            uint32_t bits = static_cast<uint32_t>(
                CFP->getValueAPF().bitcastToAPInt().getZExtValue());
            llvm::Constant *BitsC = llvm::ConstantInt::get(SI->getType(), bits);
            if (is_tri_merge) {
              bool f_is_surviving_rev_bc = false;
              if (auto *FRevBC = llvm::dyn_cast<llvm::BitCastInst>(FSI->getFalseValue());
                  FRevBC && FRevBC->getSrcTy() == SI->getType()) {
                auto *FLI = llvm::dyn_cast<llvm::LoadInst>(FRevBC->getOperand(0));
                if (!FLI || !FLI->hasOneUse())
                  f_is_surviving_rev_bc = true;
              }
              if (!f_is_surviving_rev_bc)
                continue;
              /* Fold directly into a triangle-merge PHI at BB->begin() before
               * visitBitCast(user of SI) can push the bitcast into the select. */
              auto *TVI = llvm::dyn_cast<llvm::Instruction>(TV);
              if (!TVI || TVI->getParent() != BB) {
                auto *PN = llvm::PHINode::Create(SI->getType(), 2, "", &BB->front());
                /* Preserve existing PHI predecessor order in BB. */
                auto *FirstPN = llvm::cast<llvm::PHINode>(&BB->front());
                llvm::BasicBlock *FirstPred =
                    (FirstPN == PN) ? TriFalsePred : FirstPN->getIncomingBlock(0);
                if (FirstPred == TriTruePred) {
                  PN->addIncoming(BitsC, TriTruePred);
                  PN->addIncoming(TV, TriFalsePred);
                } else {
                  PN->addIncoming(TV, TriFalsePred);
                  PN->addIncoming(BitsC, TriTruePred);
                }
                SI->replaceAllUsesWith(PN);
                SI->eraseFromParent();
                push_if_inst(C);
                push_if_inst(FBC);
                changed = true;
                continue;
              }
            }
            SI->setCondition(NotC);
            (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setTrueValue(BitsC);
            (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setFalseValue(TV);
            push_if_inst(C);
            push_if_inst(FBC);
            changed = true;
            continue;
          }
        }
        /* Forward-RPO SimplifySelectInst through a cross-block 1-use BitCastInst
         * (int -> fp) of a 1-use SelectInst whose arm is a fp->int bitcast or a
         * PHINode (which visitBitCast + optimizeBitCastFromPhi turns into a fp select
         * in FSI's dominating block before visitSelectInst reaches SI):
         *   select C, TV, (bitcast (select !C, A, B)) -> select C, TV, (bitcast A)
         *   select C, TV, (bitcast (select  C, A, B)) -> select C, TV, (bitcast B) */
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FBC->getOperand(0));
            FBC->hasOneUse() && FSI && FSI->hasOneUse() &&
            SI->getType()->isFloatingPointTy() && FSI->getType()->isIntegerTy() &&
            FBC->getParent() != SI->getParent() &&
            (llvm::isa<llvm::PHINode>(FSI->getTrueValue()) ||
             llvm::isa<llvm::PHINode>(FSI->getFalseValue()))) {
          llvm::Value *FCond = FSI->getCondition();
          llvm::Value *InnerRepl = nullptr;
          if (FCond == C) {
            InnerRepl = FSI->getFalseValue();
          } else if (NotC && FCond == NotC) {
            InnerRepl = FSI->getTrueValue();
          } else if (llvm::Value *FNot = match_not_i1(FCond); FNot && FNot == C) {
            InnerRepl = FSI->getTrueValue();
          }
          if (InnerRepl) {
            FBC->setOperand(0, InnerRepl);
            push_if_inst(FSI);
            push_if_inst(FBC);
            push_if_inst(SI);
            changed = true;
            continue;
          }
        }
      }
      if (auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(TV);
          TBC && TBC->hasOneUse()) {
        if (auto *TSI = llvm::dyn_cast<llvm::SelectInst>(TBC->getOperand(0));
            TSI && TSI->hasOneUse() &&
            SI->getType()->isFloatingPointTy() && TSI->getType()->isIntegerTy() &&
            TBC->getParent() != SI->getParent() &&
            (llvm::isa<llvm::PHINode>(TSI->getTrueValue()) ||
             llvm::isa<llvm::PHINode>(TSI->getFalseValue()))) {
          llvm::Value *TCond = TSI->getCondition();
          llvm::Value *InnerRepl = nullptr;
          if (TCond == C) {
            InnerRepl = TSI->getTrueValue();
          } else if (NotC && TCond == NotC) {
            InnerRepl = TSI->getFalseValue();
          } else if (llvm::Value *TNot = match_not_i1(TCond); TNot && TNot == C) {
            InnerRepl = TSI->getFalseValue();
          }
          if (InnerRepl) {
            TBC->setOperand(0, InnerRepl);
            push_if_inst(TSI);
            push_if_inst(TBC);
            push_if_inst(SI);
            changed = true;
            continue;
          }
        }
      }
      if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FV)) {
        if (FSI->getCondition() == C) {
          /* Forward-RPO InstCombine: symmetric guard to TSI below — if FSI is a
           * single-use i32 select whose arms are float->i32 bitcasts (or a float-bitcast
           * select) with >=1 single-use bitcast, visitSelectInst(FSI) fires foldSelectOpOp
           * before visitSelectInst(SI), turning FSI into `bitcast float (select float) to i32`
           * which blocks SimplifySelectInst when TV is a raw non-bitcast i32 value. */
          auto is_float_bc_or_sel = [](llvm::Value *V) -> bool {
            if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V))
              return BC->getSrcTy()->isFloatTy();
            if (auto *S = llvm::dyn_cast<llvm::SelectInst>(V)) {
              auto *B1 = llvm::dyn_cast<llvm::BitCastInst>(S->getTrueValue());
              auto *B2 = llvm::dyn_cast<llvm::BitCastInst>(S->getFalseValue());
              return B1 && B2 && B1->getSrcTy()->isFloatTy() && B2->getSrcTy()->isFloatTy();
            }
            return false;
          };
          auto is_1use_float_bc = [](llvm::Value *V) -> bool {
            auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
            return BC && BC->getSrcTy()->isFloatTy() && BC->hasOneUse();
          };
          if (SI->getType()->isIntegerTy(32) && FSI->hasOneUse() &&
              is_float_bc_or_sel(FSI->getTrueValue()) &&
              is_float_bc_or_sel(FSI->getFalseValue()) &&
              (is_1use_float_bc(FSI->getTrueValue()) || is_1use_float_bc(FSI->getFalseValue())) &&
              !llvm::isa<llvm::Constant>(TV) && !is_float_bc_or_sel(TV)) {
            continue;
          }
          if (SI->getType()->isIntegerTy(32) && !FSI->hasOneUse() &&
              is_1use_float_bc(FSI->getTrueValue()) &&
              is_1use_float_bc(FSI->getFalseValue())) {
            continue;
          }
          /* Forward-RPO InstCombine: when FSI is a multi-use select with a
           * BitCastInst user in the same block and a multi-use BitCastInst arm
           * (so visitSelectInst(FSI) cannot fire foldSelectOpOp when re-queued),
           * collapsing SI in run_mali_ic_pre would make FSI single-use before
           * iteration 1, prematurely folding FSI's BitCastInst user into a
           * SelectInst before downstream same-cond selects are visited. */
          if (!FSI->hasOneUse() && FSI->getParent() == SI->getParent()) {
            bool fsi_has_bc_user = false;
            for (llvm::User *FU : FSI->users()) {
              if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(FU);
                  UBC && UBC->getParent() == FSI->getParent()) {
                fsi_has_bc_user = true;
                break;
              }
            }
            auto is_multiuse_bc = [](llvm::Value *V) -> bool {
              auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
              return BC && !BC->hasOneUse();
            };
            if (fsi_has_bc_user &&
                (is_multiuse_bc(FSI->getTrueValue()) || is_multiuse_bc(FSI->getFalseValue()))) {
              continue;
            }
          }
          /* SimplifySelectInst: select C, A, (select C, dead, B) -> select C, A, B */
          (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setFalseValue(FSI->getFalseValue());
          push_if_inst(FSI);
          changed = true;
          continue;
        }
        if (NotC && FSI->getCondition() == NotC) {
          /* SimplifySelectInst: select !X, A, (select X, B, dead):
           * If !X has a single use (this select), preserve !X so visitXor can
           * invert a single-use icmp/fcmp; if !X has multiple uses, canonicalize
           * this select to `select X, B, A` (matching InstCombine visitSelectInst). */
          auto *FC = llvm::dyn_cast<llvm::FCmpInst>(NotC);
          bool is_minmax_fcmp = false;
          if (FC && FC->getPredicate() == llvm::CmpInst::FCMP_OLT &&
              FC->hasNoSignedZeros() && FC->hasNoNaNs()) {
            auto strip_bc = [](llvm::Value *V) -> llvm::Value * {
              if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V))
                return BC->getOperand(0);
              return V;
            };
            llvm::Value *FL = strip_bc(FC->getOperand(0));
            llvm::Value *FR = strip_bc(FC->getOperand(1));
            llvm::Value *A0 = strip_bc(TV);
            llvm::Value *B0 = strip_bc(FSI->getTrueValue());
            if (A0 == FR && B0 == FL) {
              is_minmax_fcmp = true;
            } else if (A0 == FL && B0 == FR) {
              bool fc_feeds_and = false;
              for (llvm::User *FU : FC->users()) {
                if (auto *FBO = llvm::dyn_cast<llvm::BinaryOperator>(FU);
                    FBO && FBO->getOpcode() == llvm::Instruction::And) {
                  fc_feeds_and = true;
                  break;
                }
              }
              if (C->hasOneUse() || fc_feeds_and)
                is_minmax_fcmp = true;
            }
          }
          if (TV == FSI->getTrueValue()) {
            SI->replaceAllUsesWith(TV);
            SI->eraseFromParent();
            push_if_inst(FSI);
            push_if_inst(C);
            if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(TV)) {
              llvm::SmallVector<llvm::BitCastInst *, 4> rev_bcs;
              for (llvm::User *U : BC->users()) {
                if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
                    UBC && UBC->getDestTy() == BC->getSrcTy()) {
                  rev_bcs.push_back(UBC);
                }
              }
              for (llvm::BitCastInst *UBC : rev_bcs) {
                if (&*It == UBC) ++It;
                UBC->replaceAllUsesWith(BC->getOperand(0));
                UBC->eraseFromParent();
              }
              if (BC->use_empty())
                push_if_inst(BC);
            }
            changed = true;
            continue;
          }
          if ((C->hasOneUse() && !llvm::isa<llvm::FCmpInst>(NotC)) || is_minmax_fcmp) {
            (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setFalseValue(FSI->getTrueValue());
          } else {
            SI->setCondition(NotC);
            (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setTrueValue(FSI->getTrueValue());
            (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setFalseValue(TV);
            push_if_inst(C);
          }
          push_if_inst(FSI);
          changed = true;
          continue;
        }
        if (llvm::Value *FNot = match_not_i1(FSI->getCondition()); FNot && FNot == C) {
          /* select C, A, (select !C, B, dead) -> select C, A, B (when C is false, !C is true) */
          (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setFalseValue(FSI->getTrueValue());
          push_if_inst(FSI);
          changed = true;
          continue;
        }
      }
      if (auto *TSI = llvm::dyn_cast<llvm::SelectInst>(TV)) {
        if (TSI->getCondition() == C) {
          /* Forward-RPO InstCombine: if TSI is a single-use i32 select whose arms are
           * float->i32 bitcasts (or a float-bitcast select) with >=1 single-use bitcast,
           * visitSelectInst(TSI) fires foldSelectOpOp before visitSelectInst(SI), turning
           * TSI into `bitcast float (select float) to i32` which blocks SimplifySelectInst
           * when FV is a raw non-bitcast i32 value (e.g. load i32). */
          auto is_float_bc_or_sel = [](llvm::Value *V) -> bool {
            if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V))
              return BC->getSrcTy()->isFloatTy();
            if (auto *S = llvm::dyn_cast<llvm::SelectInst>(V)) {
              auto *B1 = llvm::dyn_cast<llvm::BitCastInst>(S->getTrueValue());
              auto *B2 = llvm::dyn_cast<llvm::BitCastInst>(S->getFalseValue());
              return B1 && B2 && B1->getSrcTy()->isFloatTy() && B2->getSrcTy()->isFloatTy();
            }
            return false;
          };
          auto is_1use_float_bc = [](llvm::Value *V) -> bool {
            auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
            return BC && BC->getSrcTy()->isFloatTy() && BC->hasOneUse();
          };
          if (SI->getType()->isIntegerTy(32) && TSI->hasOneUse() &&
              is_float_bc_or_sel(TSI->getTrueValue()) &&
              is_float_bc_or_sel(TSI->getFalseValue()) &&
              (is_1use_float_bc(TSI->getTrueValue()) || is_1use_float_bc(TSI->getFalseValue())) &&
              !llvm::isa<llvm::Constant>(FV) && !is_float_bc_or_sel(FV)) {
            continue;
          }
          if (SI->getType()->isIntegerTy(32) && !TSI->hasOneUse() &&
              is_1use_float_bc(TSI->getTrueValue()) &&
              is_1use_float_bc(TSI->getFalseValue())) {
            continue;
          }
          /* SimplifySelectInst: select C, (select C, A, dead), B -> select C, A, B */
          (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setTrueValue(TSI->getTrueValue());
          push_if_inst(TSI);
          changed = true;
          continue;
        }
        if (NotC && TSI->getCondition() == NotC) {
          /* select !X, (select X, dead, B), A -> select !X, B, A */
          (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setTrueValue(TSI->getFalseValue());
          push_if_inst(TSI);
          changed = true;
          continue;
        }
        if (llvm::Value *TNot = match_not_i1(TSI->getCondition()); TNot && TNot == C) {
          /* select C, (select !C, dead, B), A -> select C, B, A */
          (rewritten ? (void)rewritten->insert(SI) : (void)0), SI->setTrueValue(TSI->getFalseValue());
          push_if_inst(TSI);
          changed = true;
          continue;
        }
      }
    }
  }
  llvm::SmallPtrSet<llvm::Instruction *, 32> erased;
  while (!dead_wl.empty()) {
    llvm::Instruction *I = dead_wl.pop_back_val();
    if (erased.count(I))
      continue;
    if (I->use_empty() && !I->mayHaveSideEffects() && !I->isTerminator() &&
        !llvm::isa<llvm::CallBase>(I)) {
      for (unsigned k = 0; k < I->getNumOperands(); ++k) {
        if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(I->getOperand(k)))
          dead_wl.push_back(OpI);
      }
      erased.insert(I);
      I->eraseFromParent();
    }
  }
  return changed;
}

static bool fold_select_of_select_native(llvm::Function &F);

/* InstCombinerImpl::visitFNeg on single-use fmul chains:
 * `fneg [fmf] (fmul X, Y)` -> `fmul [fmf|orig] (fneg [fmf] X), Y` (recursing into
 * single-use LHS fmul, swapping operands when Y has higher complexity e.g. CallInst). */
static bool fold_fneg_of_fmul_native(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&*It++);
      if (!UO || UO->getOpcode() != llvm::Instruction::FNeg)
        continue;
      auto *Mul = llvm::dyn_cast<llvm::BinaryOperator>(UO->getOperand(0));
      if (!Mul || Mul->getOpcode() != llvm::Instruction::FMul || !Mul->hasOneUse())
        continue;
      if (Mul->getParent() != UO->getParent())
        continue;
      /* Fast-path (InstCombine Negator): fneg (fmul X, ConstantFP C) ->
       * fmul X, -C (in-place, copying FMF from UO, 0 new instructions). */
      if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(Mul->getOperand(1))) {
        Mul->setOperand(1, llvm::ConstantExpr::getFNeg(CFP));
        Mul->copyFastMathFlags(UO);
        Mul->moveBefore(UO);
        UO->replaceAllUsesWith(Mul);
        UO->eraseFromParent();
        changed = true;
        continue;
      }
      if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(Mul->getOperand(0))) {
        Mul->setOperand(0, llvm::ConstantExpr::getFNeg(CFP));
        Mul->copyFastMathFlags(UO);
        Mul->moveBefore(UO);
        UO->replaceAllUsesWith(Mul);
        UO->eraseFromParent();
        changed = true;
        continue;
      }
      /* Walk down single-use LHS fmul chain to find root operand to negate. */
      llvm::SmallVector<llvm::BinaryOperator *, 4> chain;
      llvm::BinaryOperator *Cur = Mul;
      while (Cur && Cur->getOpcode() == llvm::Instruction::FMul &&
             Cur->hasOneUse() && Cur->getParent() == UO->getParent()) {
        chain.push_back(Cur);
        auto *LHS = llvm::dyn_cast<llvm::BinaryOperator>(Cur->getOperand(0));
        if (LHS && LHS->getOpcode() == llvm::Instruction::FMul &&
            LHS->hasOneUse() && LHS->getParent() == UO->getParent()) {
          Cur = LHS;
        } else {
          break;
        }
      }
      llvm::BinaryOperator *Bottom = chain.back();
      /* In LLVM 15 forward RPO order, visitFMul(Bottom) runs before visitFNeg(UO)
       * and commutes a BitCastInst LHS (complexity 2) past a CallInst RHS
       * (complexity 3) when the BitCastInst will not fold to SelectInst/PHINode. */
      if (auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(Bottom->getOperand(0));
          LBC && llvm::isa<llvm::CallInst>(Bottom->getOperand(1))) {
        bool will_fold = false;
        if (auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0))) {
          llvm::Value *ST = LSel->getTrueValue();
          llvm::Value *SF = LSel->getFalseValue();
          llvm::Type *DestTy = LBC->getDestTy();
          bool has_su =
              llvm::isa<llvm::Constant>(ST) || llvm::isa<llvm::Constant>(SF) ||
              (llvm::isa<llvm::BitCastInst>(ST) && ST->hasOneUse()) ||
              (llvm::isa<llvm::BitCastInst>(SF) && SF->hasOneUse());
          if (has_su &&
              (llvm::isa<llvm::Constant>(ST) || is_bitcast_or_bitcast_select(ST, DestTy)) &&
              (llvm::isa<llvm::Constant>(SF) || is_bitcast_or_bitcast_select(SF, DestTy)))
            will_fold = true;
        }
        if (!will_fold)
          Bottom->swapOperands();
      }
      llvm::Value *Leaf = Bottom->getOperand(0);
      /* Position new fneg and rewritten fmul chain at UO (InstCombine Builder
       * insertion point for visitFNeg), preserving exact instruction order.
       * Upstream LLVM 15 Negator::Negate(fneg X) cancels directly to X without
       * emitting a double-fneg or spuriously swapping X past a CallInst RHS. */
      if (auto *LeafNeg = llvm::dyn_cast<llvm::UnaryOperator>(Leaf);
          LeafNeg && LeafNeg->getOpcode() == llvm::Instruction::FNeg) {
        llvm::Value *Unneg = LeafNeg->getOperand(0);
        Bottom->setOperand(0, Unneg);
        if (llvm::isa<llvm::BitCastInst>(Unneg) &&
            llvm::isa<llvm::CallInst>(Bottom->getOperand(1))) {
          Bottom->swapOperands();
        }
      } else {
        llvm::IRBuilder<> B(UO);
        auto *NewNeg = llvm::cast<llvm::Instruction>(B.CreateFNeg(Leaf));
        NewNeg->copyFastMathFlags(UO);
        Bottom->setOperand(0, NewNeg);
        /* Swap operands if RHS is a CallInst (complexity 3 > FNeg complexity 2),
         * unless fneg(Leaf) folds immediately to a complexity-3 FSub
         * (`fneg(fsub(x, y))` or `fneg(fadd(x, fneg(y)))`). */
        bool neg_folds_to_fsub = false;
        if (auto *LBO = llvm::dyn_cast<llvm::BinaryOperator>(Leaf);
            LBO && LBO->hasOneUse()) {
          if (LBO->getOpcode() == llvm::Instruction::FSub) {
            neg_folds_to_fsub = true;
          } else if (LBO->getOpcode() == llvm::Instruction::FAdd) {
            auto is_fneg = [](llvm::Value *V) {
              auto *U = llvm::dyn_cast<llvm::UnaryOperator>(V);
              return U && U->getOpcode() == llvm::Instruction::FNeg;
            };
            if (is_fneg(LBO->getOperand(0)) || is_fneg(LBO->getOperand(1)))
              neg_folds_to_fsub = true;
          }
        }
        if (!neg_folds_to_fsub && llvm::isa<llvm::CallInst>(Bottom->getOperand(1))) {
          Bottom->swapOperands();
        }
      }
      llvm::FastMathFlags neg_fmf = UO->getFastMathFlags();
      for (auto ItC = chain.rbegin(); ItC != chain.rend(); ++ItC) {
        llvm::BinaryOperator *M = *ItC;
        llvm::FastMathFlags mf = M->getFastMathFlags();
        mf |= neg_fmf;
        M->setFastMathFlags(mf);
        M->moveBefore(UO);
      }
      UO->replaceAllUsesWith(Mul);
      UO->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Mirror MaliInstCombiner's logical-or + not + select lowering:
 * When `%s = select i1 %a, i1 true, i1 %b` (non-poison %b, >=2 uses) feeds
 * `%n = xor i1 %s, true` whose sole user is `select i1 %n, %tv, %fv`,
 * MaliIC lowers `%s` to `or i1 %a, %b` and separately inverts `%n` into a
 * fresh `or i1 %a, %b` while swapping the outer select arms (without CSE, so
 * nested same-condition select simplification does not fire). */
static bool fold_logical_or_not_select(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->getType()->isIntegerTy(1) || SI->use_empty() || SI->hasOneUse())
        continue;
      if (!match(SI->getTrueValue(), m_One()))
        continue;
      llvm::Value *A = SI->getCondition();
      llvm::Value *B = SI->getFalseValue();
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(B);
      if (!FC || FC->hasNoInfs())
        continue;
      llvm::Instruction *NotUser = nullptr;
      llvm::SelectInst *OuterSel = nullptr;
      for (llvm::User *U : SI->users()) {
        auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
        llvm::Value *Inner = nullptr;
        if (UI && match(UI, m_Not(m_Value(Inner))) && Inner == SI && UI->hasOneUse()) {
          if (auto *OS = llvm::dyn_cast<llvm::SelectInst>(*UI->user_begin());
              OS && OS->getCondition() == UI) {
            NotUser = UI;
            OuterSel = OS;
            break;
          }
        }
      }
      if (!NotUser || !OuterSel)
        continue;
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(A);
          IC && IC->getPredicate() == llvm::ICmpInst::ICMP_UGT &&
          match(IC->getOperand(1), m_Zero()) && IC->hasOneUse()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_NE);
      }
      llvm::IRBuilder<> B1(SI);
      llvm::Value *Or1 = B1.CreateOr(A, B);
      llvm::IRBuilder<> B2(NotUser);
      llvm::Value *Or2 = B2.CreateOr(A, B);
      OuterSel->setCondition(Or2);
      llvm::Value *OldT = OuterSel->getTrueValue();
      llvm::Value *OldF = OuterSel->getFalseValue();
      OuterSel->setTrueValue(OldF);
      OuterSel->setFalseValue(OldT);
      SI->replaceAllUsesWith(Or1);
      if (NotUser->use_empty()) {
        if (It != BB.end() && &*It == NotUser)
          ++It;
        NotUser->eraseFromParent();
      }
      SI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Fold `xor i1 %phi, true` and `select i1 %phi, ConstantFP C1, ConstantFP C2`
 * into `%phi` (mirroring LLVM 15 `InstCombinerImpl::foldOpIntoPhi`) when
 * `%phi` is single-use in the same block and has at most one non-constant
 * incoming value whose predecessor has a single successor (or is already a
 * `xor i1 %x, true` that cancels). */
static bool fold_xor_select_into_phi(llvm::Function &F) {
  bool any_changed = false;
  for (int pass = 0; pass < 2; ++pass) {
    bool changed = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
          if (BO->getOpcode() != llvm::Instruction::Xor ||
              !BO->getType()->isIntegerTy(1))
            continue;
          auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          auto *PN = llvm::dyn_cast<llvm::PHINode>(BO->getOperand(0));
          if (!C || !C->isOne() || !PN || PN->getParent() != &BB ||
              !PN->hasOneUse())
            continue;
          if (BO->hasOneUse()) {
            llvm::User *OnlyU = *BO->user_begin();
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(OnlyU);
                SI && SI->getCondition() == BO)
              continue;
            if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(OnlyU);
                Br && Br->isConditional() && Br->getCondition() == BO)
              continue;
          }
          unsigned non_const = 0;
          bool ok = true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            if (llvm::isa<llvm::ConstantInt>(V))
              continue;
            ++non_const;
            if (non_const > 1) {
              ok = false;
              break;
            }
            if (!match_not_i1(V)) {
              llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
              if (!Pred || !Pred->getTerminator() ||
                  Pred->getTerminator()->getNumSuccessors() != 1) {
                ok = false;
                break;
              }
            }
          }
          if (!ok || non_const == 0)
            continue;
          llvm::LLVMContext &Ctx = F.getContext();
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V)) {
              PN->setIncomingValue(
                  i, llvm::ConstantInt::get(Ctx, ~CI->getValue()));
            } else if (llvm::Value *Inner = match_not_i1(V)) {
              PN->setIncomingValue(i, Inner);
              if (auto *VI = llvm::dyn_cast<llvm::Instruction>(V);
                  VI && VI->use_empty())
                VI->eraseFromParent();
            } else {
              llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
              llvm::Value *Inv = llvm::BinaryOperator::CreateXor(
                  V, llvm::ConstantInt::getTrue(Ctx), "",
                  Pred->getTerminator());
              PN->setIncomingValue(i, Inv);
            }
          }
          BO->replaceAllUsesWith(PN);
          BO->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
          auto *PN = llvm::dyn_cast<llvm::PHINode>(SI->getCondition());
          auto *CT = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
          auto *CF = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
          if (!PN || !CT || !CF || PN->getParent() != &BB || !PN->hasOneUse())
            continue;
          unsigned non_const = 0;
          bool ok = true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            if (llvm::isa<llvm::ConstantInt>(V))
              continue;
            ++non_const;
            if (non_const > 1) {
              ok = false;
              break;
            }
            llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
            if (!Pred || !Pred->getTerminator() ||
                Pred->getTerminator()->getNumSuccessors() != 1) {
              ok = false;
              break;
            }
          }
          if (!ok || non_const == 0)
            continue;
          auto *NewPN = llvm::PHINode::Create(
              CT->getType(), PN->getNumIncomingValues(), "", PN);
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
            if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V)) {
              NewPN->addIncoming(CI->isOne() ? CT : CF, Pred);
            } else {
              auto *PredSel = llvm::SelectInst::Create(
                  V, CT, CF, "", Pred->getTerminator());
              NewPN->addIncoming(PredSel, Pred);
            }
          }
          SI->replaceAllUsesWith(NewPN);
          SI->eraseFromParent();
          PN->eraseFromParent();
          changed = true;
        }
      }
    }
    if (!changed)
      break;
    any_changed = true;
  }
  return any_changed;
}

/* Fold `icmp eq/ne iN (sub 0, (sext i1 %A to iN)), (sub 0, (sext i1 %B to iN))`
 * (mirroring LLVM 15 `visitICmpInst` neg-neg + sext-sext -> `icmp eq/ne i1` ->
 * `xor i1`). */

/* InstCombinerImpl::visitBitCast -> optimizeBitCastFromPhi (libGLES_mali.so 0x022b8340,
 * lines 942-1138): Given `BC = bitcast SrcTy (PN = phi SrcTy ...) to DestTy`, collect the
 * connected web of PHINodes whose users are all either PHIs in the web or BitCastInsts to
 * DestTy, and whose incoming values are strictly one of:
 *   - Constant (ConstantExpr::getBitCast)
 *   - Single-use non-atomic non-volatile LoadInst (rewritten to bitcast ptr + load DestTy)
 *   - BitCastInst from DestTy to SrcTy (unwrapped)
 *   - Another PHINode in the web.
 * Rejects any other incoming instruction (e.g. SelectInst). */
// RE: MaliInstCombiner::visitAnd / optimizeAndBoolean (0x02275720, lines 179-245)
// Folds: and (fcmp P, A, C), (fcmp P, B, C) -> fcmp P, @llvm.{maximum,minimum}(A, B), C
// for ordered relational predicates {OGT, OGE -> minimum; OLT, OLE -> maximum}
// when both FCmps are single-use (or both A, B are Constants).
// Upstream LLVM 15 InstCombinerImpl::visitStoreInst (combineStoreToValueType):
// store DstTy (bitcast SrcTy %V to DstTy), (bitcast T* %P to DstTy*)
// -> store SrcTy %V, (bitcast T* %P to SrcTy*)
// when non-atomic, non-volatile, pointer bitcast is single-use, and SrcTy is scalar/vector FP/Int.
static bool combine_store_of_bitcast(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(), End = BB.end(); It != End; ) {
      auto *SI = llvm::dyn_cast<llvm::StoreInst>(&*It++);
      if (!SI || SI->isAtomic() || SI->isVolatile()) continue;
      auto *ValBC = llvm::dyn_cast<llvm::BitCastInst>(SI->getValueOperand());
      if (!ValBC) continue;
      auto *PtrBC = llvm::dyn_cast<llvm::BitCastInst>(SI->getPointerOperand());
      auto *PtrCE = llvm::dyn_cast<llvm::ConstantExpr>(SI->getPointerOperand());
      bool isCEBitCast = (PtrCE && PtrCE->getOpcode() == llvm::Instruction::BitCast);
      if (!PtrBC && !isCEBitCast) continue;
      if (PtrBC && !PtrBC->hasOneUse()) continue;
      llvm::Type *SrcTy = ValBC->getSrcTy();
      llvm::Type *DstTy = ValBC->getDestTy();
      if (!SrcTy || !DstTy || SrcTy == DstTy) continue;
      if (SrcTy->isPointerTy() || DstTy->isPointerTy()) continue;
      if (!SrcTy->isIntOrIntVectorTy() && !SrcTy->isFPOrFPVectorTy()) continue;
      if (SrcTy->isVectorTy() != DstTy->isVectorTy()) continue;
      auto *PtrTy = llvm::dyn_cast<llvm::PointerType>(SI->getPointerOperand()->getType());
      if (!PtrTy) continue;
      llvm::PointerType *NewPtrTy = llvm::PointerType::get(SrcTy, PtrTy->getAddressSpace());
      llvm::Value *NewPtr = nullptr;
      if (PtrBC) {
        llvm::IRBuilder<> B(PtrBC);
        NewPtr = B.CreateBitCast(PtrBC->getOperand(0), NewPtrTy);
      } else {
        NewPtr = llvm::ConstantExpr::getBitCast(PtrCE->getOperand(0), NewPtrTy);
      }
      auto *NewSI = new llvm::StoreInst(ValBC->getOperand(0), NewPtr, false,
                                        SI->getAlign(), SI);
      NewSI->copyMetadata(*SI);
      SI->eraseFromParent();
      if (PtrBC && PtrBC->use_empty()) PtrBC->eraseFromParent();
      if (ValBC->use_empty()) ValBC->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}


// Upstream LLVM 15 InstCombinerImpl::SimplifyDemandedUseBits for LShr(Xor(A, B), C):
// If computeKnownBits shows all demanded bits [C, BW-1] of A are known zero,
// LShr(Xor(A, B), C) -> LShr(B, C) (and symmetrically for B).
static bool simplify_lshr_xor_known_zero(llvm::Function &F) {
  const llvm::DataLayout &DL = F.getParent()->getDataLayout();
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(), End = BB.end(); It != End;) {
      auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!LShr || LShr->getOpcode() != llvm::Instruction::LShr ||
          !LShr->getType()->isIntegerTy())
        continue;
      auto *ShCI = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
      auto *XorI = llvm::dyn_cast<llvm::BinaryOperator>(LShr->getOperand(0));
      if (!ShCI || !XorI || XorI->getOpcode() != llvm::Instruction::Xor)
        continue;
      unsigned BW = LShr->getType()->getIntegerBitWidth();
      unsigned Sh = ShCI->getZExtValue();
      if (Sh == 0 || Sh >= BW)
        continue;
      llvm::APInt Demanded = llvm::APInt::getHighBitsSet(BW, BW - Sh);
      llvm::KnownBits K0 = llvm::computeKnownBits(XorI->getOperand(0), DL, 0, nullptr, LShr);
      if (Demanded.isSubsetOf(K0.Zero)) {
        LShr->setOperand(0, XorI->getOperand(1));
        if (XorI->use_empty()) XorI->eraseFromParent();
        changed = true;
        continue;
      }
      llvm::KnownBits K1 = llvm::computeKnownBits(XorI->getOperand(1), DL, 0, nullptr, LShr);
      if (Demanded.isSubsetOf(K1.Zero)) {
        LShr->setOperand(0, XorI->getOperand(0));
        if (XorI->use_empty()) XorI->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}

// Upstream LLVM 15 InstCombinerImpl::visitFPExt -> foldOpIntoPhi:
// Single-use `fpext half (phi [C0, bb0], [sel, bb1], ...) to float` where every
// incoming value is either ConstantFP or a select of ConstantFPs whose only uses
// are this PHI -> widen the select(s) and PHI to float and eliminate fpext.
static bool fold_fpext_into_phi_const_select(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(), End = BB.end(); It != End;) {
      auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(&*It++);
      if (!FPE || !FPE->getSrcTy()->isHalfTy() || !FPE->getDestTy()->isFloatTy())
        continue;
      auto *PN = llvm::dyn_cast<llvm::PHINode>(FPE->getOperand(0));
      if (!PN || !PN->hasOneUse())
        continue;
      llvm::Type *DstTy = FPE->getDestTy();
      llvm::SmallPtrSet<llvm::SelectInst *, 4> SelsToWiden;
      unsigned NumNonConstEdges = 0;
      bool Ok = true;
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i < e; ++i) {
        llvm::Value *IV = PN->getIncomingValue(i);
        if (llvm::isa<llvm::ConstantFP>(IV))
          continue;
        /* RE: libGLES_mali.so 0x22612c0 (InstCombinerImpl::foldOpIntoPhi)
         * returns nullptr when a second non-constant incoming edge is seen
         * (NonConstBB != nullptr), even if it carries the same Value *. */
        if (++NumNonConstEdges > 1) {
          Ok = false;
          break;
        }
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(IV)) {
          if (llvm::isa<llvm::ConstantFP>(SI->getTrueValue()) &&
              llvm::isa<llvm::ConstantFP>(SI->getFalseValue())) {
            bool OnlyUsedByPN = true;
            for (const llvm::User *U : SI->users()) {
              if (U != PN) {
                OnlyUsedByPN = false;
                break;
              }
            }
            if (OnlyUsedByPN) {
              SelsToWiden.insert(SI);
              continue;
            }
          }
        }
        Ok = false;
        break;
      }
      if (!Ok || SelsToWiden.empty())
        continue;
      llvm::DenseMap<llvm::SelectInst *, llvm::SelectInst *> WidenedSels;
      for (auto *SI : SelsToWiden) {
        llvm::IRBuilder<> SB(SI);
        auto *CT = llvm::ConstantExpr::getFPExtend(
            llvm::cast<llvm::ConstantFP>(SI->getTrueValue()), DstTy);
        auto *CF = llvm::ConstantExpr::getFPExtend(
            llvm::cast<llvm::ConstantFP>(SI->getFalseValue()), DstTy);
        auto *NewSI = llvm::cast<llvm::SelectInst>(
            SB.CreateSelect(SI->getCondition(), CT, CF));
        NewSI->copyFastMathFlags(SI);
        WidenedSels[SI] = NewSI;
      }
      auto *NewPN = llvm::PHINode::Create(DstTy, PN->getNumIncomingValues(), "", PN);
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i < e; ++i) {
        llvm::Value *IV = PN->getIncomingValue(i);
        llvm::BasicBlock *IBB = PN->getIncomingBlock(i);
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(IV)) {
          NewPN->addIncoming(llvm::ConstantExpr::getFPExtend(CFP, DstTy), IBB);
        } else {
          NewPN->addIncoming(WidenedSels[llvm::cast<llvm::SelectInst>(IV)], IBB);
        }
      }
      FPE->replaceAllUsesWith(NewPN);
      FPE->eraseFromParent();
      PN->eraseFromParent();
      for (auto *SI : SelsToWiden) {
        if (SI->use_empty())
          SI->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

static bool optimize_and_boolean_fcmp(llvm::Function &F) {
  bool changed = false;
  llvm::Module *M = F.getParent();
  if (!M) return false;
  for (int round = 0; round < 32; ++round) {
    bool round_changed = false;
    for (auto &BB : F) {
      for (auto it = BB.begin(), end = BB.end(); it != end; ) {
        auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(&*it++);
        if (!AndI || AndI->getOpcode() != llvm::Instruction::And) continue;
        auto *FC1 = llvm::dyn_cast<llvm::FCmpInst>(AndI->getOperand(0));
        auto *FC2 = llvm::dyn_cast<llvm::FCmpInst>(AndI->getOperand(1));
        if (!FC1 || !FC2) continue;
        auto P1 = FC1->getPredicate();
        auto P2 = FC2->getPredicate();
        llvm::Value *A1 = FC1->getOperand(0), *B1 = FC1->getOperand(1);
        llvm::Value *A2 = FC2->getOperand(0), *B2 = FC2->getOperand(1);
        if (P1 == llvm::CmpInst::getSwappedPredicate(P2)) {
          std::swap(A2, B2);
          P2 = P1;
        } else if (P1 != P2) {
          continue;
        }
        if (A1 == A2) {
          std::swap(A1, B1);
          std::swap(A2, B2);
          P1 = llvm::CmpInst::getSwappedPredicate(P1);
        }
        if (B1 != B2) continue;
        if (A1->getType() != A2->getType() || !A1->getType()->isFPOrFPVectorTy()) continue;
        llvm::Intrinsic::ID IntrinID = llvm::Intrinsic::not_intrinsic;
        if (P1 == llvm::CmpInst::FCMP_OGT || P1 == llvm::CmpInst::FCMP_OGE) {
          IntrinID = llvm::Intrinsic::minimum;
        } else if (P1 == llvm::CmpInst::FCMP_OLT || P1 == llvm::CmpInst::FCMP_OLE) {
          IntrinID = llvm::Intrinsic::maximum;
        } else {
          continue;
        }
        bool both_const = llvm::isa<llvm::Constant>(A1) && llvm::isa<llvm::Constant>(A2);
        if (!both_const && !(FC1->hasOneUse() && FC2->hasOneUse())) continue;
        llvm::IRBuilder<> B(AndI);
        llvm::Function *Decl = llvm::Intrinsic::getDeclaration(M, IntrinID, {A1->getType()});
        llvm::Value *MinMax = B.CreateCall(Decl, {A1, A2});
        llvm::Value *NewCmp = B.CreateFCmp(P1, MinMax, B1);
        AndI->replaceAllUsesWith(NewCmp);
        AndI->eraseFromParent();
        if (FC1->use_empty()) FC1->eraseFromParent();
        if (FC2 != FC1 && FC2->use_empty()) FC2->eraseFromParent();
        round_changed = true;
        changed = true;
        break;
      }
      if (round_changed) break;
    }
    if (!round_changed) break;
  }
  return changed;
}

// Upstream LLVM 15 InstCombinerImpl::visitFAdd:
// fadd X, (one-use fmul Y, (fneg Z)) -> fsub X, (fmul Y, Z)
// and commuted forms (when fneg Z is on either operand of fmul, or fmul is on LHS of fadd).
static bool fold_fadd_fmul_fneg(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto it = BB.begin(), end = BB.end(); it != end; ) {
      auto *FA = llvm::dyn_cast<llvm::BinaryOperator>(&*it++);
      if (!FA || FA->getOpcode() != llvm::Instruction::FAdd) continue;
      auto match_neg_fmul = [](llvm::Value *V, llvm::BinaryOperator *&Mul,
                               llvm::Value *&Unneg, llvm::Value *&Other) -> bool {
        auto *M = llvm::dyn_cast<llvm::BinaryOperator>(V);
        if (!M || M->getOpcode() != llvm::Instruction::FMul || !M->hasOneUse()) return false;
        for (unsigned k = 0; k < 2; ++k) {
          if (auto *FN = llvm::dyn_cast<llvm::UnaryOperator>(M->getOperand(k))) {
            if (FN->getOpcode() == llvm::Instruction::FNeg) {
              Mul = M;
              Unneg = FN->getOperand(0);
              Other = M->getOperand(1 - k);
              return true;
            }
          }
        }
        return false;
      };
      llvm::BinaryOperator *Mul = nullptr;
      llvm::Value *Unneg = nullptr, *Other = nullptr, *X = nullptr;
      if (match_neg_fmul(FA->getOperand(1), Mul, Unneg, Other)) {
        X = FA->getOperand(0);
      } else if (match_neg_fmul(FA->getOperand(0), Mul, Unneg, Other)) {
        X = FA->getOperand(1);
      } else {
        continue;
      }
      llvm::IRBuilder<> B(FA);
      auto *NewMul = llvm::BinaryOperator::CreateFMul(Unneg, Other, "", FA);
      NewMul->copyFastMathFlags(Mul);
      auto *NewSub = llvm::BinaryOperator::CreateFSub(X, NewMul, "", FA);
      NewSub->copyFastMathFlags(FA);
      FA->replaceAllUsesWith(NewSub);
      llvm::Value *OldFNeg = (Mul->getOperand(0) == Other) ? Mul->getOperand(1) : Mul->getOperand(0);
      FA->eraseFromParent();
      if (Mul->use_empty()) Mul->eraseFromParent();
      if (auto *FNI = llvm::dyn_cast<llvm::Instruction>(OldFNeg)) {
        if (FNI->use_empty()) FNI->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

static bool optimize_bitcast_from_phi(llvm::Function &F) {
  bool any = false;
  llvm::DenseMap<const llvm::BasicBlock *, unsigned> bb_pos;
  unsigned bb_idx = 0;
  for (const auto &BB : F)
    bb_pos[&BB] = bb_idx++;
  for (unsigned round = 0; round < 512; ++round) {
    bool round_changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&*It++);
      if (!BC)
        continue;
      auto *RootPN = llvm::dyn_cast<llvm::PHINode>(BC->getOperand(0));
      if (!RootPN)
        continue;
      llvm::Type *SrcTy = BC->getSrcTy();
      llvm::Type *DestTy = BC->getDestTy();
      if (SrcTy == DestTy || DestTy->isPointerTy() || SrcTy->isPointerTy())
        continue;
      if (SrcTy->isVectorTy() || DestTy->isVectorTy())
        continue;
      /* Collect connected web of PHINodes */
      llvm::SmallVector<llvm::PHINode *, 8> Worklist;
      llvm::SmallPtrSet<llvm::PHINode *, 8> Visited;
      Worklist.push_back(RootPN);
      Visited.insert(RootPN);
      bool ok = true;
      bool has_load_or_bc = false;
      /* Phase 1 (0x022b8340 lines 942-995): walk ONLY incoming PHINodes backward. */
      for (unsigned wi = 0; wi < Worklist.size() && ok; ++wi) {
        llvm::PHINode *PN = Worklist[wi];
        if (PN->getType() != SrcTy) {
          ok = false;
          break;
        }
        /* Every incoming value must be Constant, single-use non-atomic non-volatile Load,
         * BitCast(DestTy->SrcTy), or PHINode (added to web). */
        for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *V = PN->getIncomingValue(i);
          if (llvm::isa<llvm::Constant>(V)) {
            continue;
          } else if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(V)) {
            if (!LI->hasOneUse() || LI->isAtomic() || LI->isVolatile()) {
              ok = false;
              break;
            }
            has_load_or_bc = true;
          } else if (auto *IBC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
            if (IBC->getSrcTy() != DestTy || IBC->getDestTy() != SrcTy) {
              ok = false;
              break;
            }
            if (auto *Sel = llvm::dyn_cast<llvm::SelectInst>(IBC->getOperand(0));
                Sel && Sel->hasOneUse()) {
              auto is_1u_bc_from = [&](llvm::Value *Arm) {
                auto *ABC = llvm::dyn_cast<llvm::BitCastInst>(Arm);
                return ABC && ABC->hasOneUse() && ABC->getSrcTy() == SrcTy &&
                       !llvm::isa<llvm::Constant>(ABC->getOperand(0));
              };
              /* RE: InstCombinerImpl::commonCastTransforms (0x022b1e60) ->
               * FoldOpIntoSelect (0x02260d50) folds `bitcast (select C, Const, X)`
               * in RPO order before visitPHINode reaches downstream PHIs whenever
               * C is not a CmpInst comparing Sel's type; IBC then becomes a
               * SelectInst rather than a BitCastInst. */
              auto is_same_ty_cmp = [&](llvm::Value *Cond) {
                auto *CI = llvm::dyn_cast<llvm::CmpInst>(Cond);
                return CI && CI->getOperand(0)->getType() == Sel->getType();
              };
              bool both_const_arms = llvm::isa<llvm::Constant>(Sel->getTrueValue()) &&
                                     llvm::isa<llvm::Constant>(Sel->getFalseValue());
              bool has_const_arm = llvm::isa<llvm::Constant>(Sel->getTrueValue()) ||
                                   llvm::isa<llvm::Constant>(Sel->getFalseValue());
              bool sel_before_root = bb_pos.lookup(Sel->getParent()) < bb_pos.lookup(BC->getParent());
              if (is_1u_bc_from(Sel->getTrueValue()) || is_1u_bc_from(Sel->getFalseValue()) ||
                  ((both_const_arms || (has_const_arm && sel_before_root)) &&
                   !is_same_ty_cmp(Sel->getCondition()))) {
                ok = false;
                break;
              }
            }
            has_load_or_bc = true;
          } else if (auto *IPN = llvm::dyn_cast<llvm::PHINode>(V)) {
            if (IPN->getType() != SrcTy) {
              ok = false;
              break;
            }
            if (Visited.insert(IPN).second)
              Worklist.push_back(IPN);
          } else {
            ok = false;
            break;
          }
        }
      }
      /* Phase 2 (0x022b8340 lines 996-1045): every user of every PN in Worklist must
       * be a BitCast(SrcTy->DestTy) or a PHINode ALREADY in Visited (never pull new user PHIs). */
      for (llvm::PHINode *PN : Worklist) {
        if (!ok)
          break;
        for (llvm::User *U : PN->users()) {
          if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U)) {
            if (UBC->getDestTy() != DestTy) {
              ok = false;
              break;
            }
          } else if (auto *UPN = llvm::dyn_cast<llvm::PHINode>(U)) {
            if (!Visited.count(UPN)) {
              ok = false;
              break;
            }
          } else {
            ok = false;
            break;
          }
        }
      }
      if (!ok || !has_load_or_bc)
        continue;
      /* Create new PHINodes of DestTy right after each old PHINode (matching LLVM 15
       * InstCombinerImpl::optimizeBitCastFromPhi, 0x022b8340). */
      llvm::SmallDenseMap<llvm::PHINode *, llvm::PHINode *, 8> NewPhis;
      for (llvm::PHINode *PN : Worklist) {
        auto *NewPN = llvm::PHINode::Create(DestTy, PN->getNumIncomingValues(), "", PN);
        NewPhis[PN] = NewPN;
      }
      llvm::SmallPtrSet<llvm::LoadInst *, 8> OldLoads;
      llvm::SmallPtrSet<llvm::BitCastInst *, 8> InBCs;
      for (llvm::PHINode *PN : Worklist) {
        llvm::PHINode *NewPN = NewPhis[PN];
        for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *V = PN->getIncomingValue(i);
          llvm::BasicBlock *InBB = PN->getIncomingBlock(i);
          llvm::Value *NewV = nullptr;
          if (auto *C = llvm::dyn_cast<llvm::Constant>(V)) {
            NewV = llvm::ConstantExpr::getBitCast(C, DestTy);
          } else if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(V)) {
            llvm::IRBuilder<> B(LI);
            llvm::Value *Ptr = LI->getPointerOperand();
            /* Unwrap pointer bitcast if it's already a bitcast from a pointer */
            llvm::Type *NewPtrTy = llvm::PointerType::get(DestTy, LI->getPointerAddressSpace());
            llvm::Value *NewPtr = nullptr;
            if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(Ptr)) {
              if (PBC->hasOneUse()) {
                NewPtr = B.CreateBitCast(PBC->getOperand(0), NewPtrTy);
              } else {
                NewPtr = B.CreateBitCast(Ptr, NewPtrTy);
              }
            } else {
              NewPtr = B.CreateBitCast(Ptr, NewPtrTy);
            }
            auto *NewLI = B.CreateAlignedLoad(DestTy, NewPtr, LI->getAlign());
            NewLI->copyMetadata(*LI);
            NewV = NewLI;
            OldLoads.insert(LI);
          } else if (auto *IBC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
            NewV = IBC->getOperand(0);
            InBCs.insert(IBC);
          } else if (auto *IPN = llvm::dyn_cast<llvm::PHINode>(V)) {
            NewV = NewPhis[IPN];
          }
          NewPN->addIncoming(NewV, InBB);
        }
      }
      /* Replace all BitCast users of every PHI in the web */
      llvm::SmallPtrSet<llvm::BitCastInst *, 8> OldBCs;
      for (llvm::PHINode *PN : Worklist) {
        for (llvm::User *U : PN->users()) {
          if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U))
            OldBCs.insert(UBC);
        }
      }
      for (llvm::BitCastInst *UBC : OldBCs) {
        auto *PN = llvm::cast<llvm::PHINode>(UBC->getOperand(0));
        UBC->replaceAllUsesWith(NewPhis[PN]);
        UBC->eraseFromParent();
      }
      /* RE: InstCombinerImpl::optimizeBitCastFromPhi (0x022b8340) does NOT force-erase
       * old PHINodes via RAUW(undef); only acyclic/trivially-dead PHIs (use_empty or
       * 1-node self-cycle) are swept by InstCombine, leaving dead multi-PHI cycles intact. */
      bool erased_phi = true;
      llvm::SmallPtrSet<llvm::PHINode *, 8> ErasedPhis;
      while (erased_phi) {
        erased_phi = false;
        for (llvm::PHINode *PN : Worklist) {
          if (ErasedPhis.count(PN))
            continue;
          llvm::SmallPtrSet<llvm::PHINode *, 8> CycleVisited;
          if (is_dead_phi_cycle(PN, CycleVisited)) {
            if (!PN->use_empty())
              PN->replaceAllUsesWith(llvm::PoisonValue::get(SrcTy));
            PN->eraseFromParent();
            ErasedPhis.insert(PN);
            erased_phi = true;
          }
        }
      }
      for (llvm::LoadInst *LI : OldLoads) {
        llvm::Value *Ptr = LI->getPointerOperand();
        if (LI->use_empty())
          LI->eraseFromParent();
        if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(Ptr)) {
          if (PBC->use_empty())
            PBC->eraseFromParent();
        }
      }
      for (llvm::BitCastInst *IBC : InBCs) {
        if (IBC->use_empty())
          IBC->eraseFromParent();
      }
      any = true;
      round_changed = true;
      break;
    }
    if (round_changed)
      break;
  }
  if (!round_changed)
    break;
  }
  return any;
}

static bool fold_icmp_neg_sext_i1(llvm::Function &F) {
  auto match_neg_sext_i1 = [](llvm::Value *V, llvm::SExtInst *&OutSext,
                              llvm::BinaryOperator *&OutSub) -> llvm::Value * {
    auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub)
      return nullptr;
    auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
    auto *Sext = llvm::dyn_cast<llvm::SExtInst>(Sub->getOperand(1));
    if (!Zero || !Zero->isZero() || !Sext ||
        !Sext->getSrcTy()->isIntegerTy(1))
      return nullptr;
    OutSub = Sub;
    OutSext = Sext;
    return Sext->getOperand(0);
  };
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC || !IC->isEquality())
        continue;
      llvm::SExtInst *LSext = nullptr, *RSext = nullptr;
      llvm::BinaryOperator *LSub = nullptr, *RSub = nullptr;
      llvm::Value *LA = match_neg_sext_i1(IC->getOperand(0), LSext, LSub);
      llvm::Value *RB = match_neg_sext_i1(IC->getOperand(1), RSext, RSub);
      if (LA && !RB) {
        if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
            CI && (CI->isZero() || CI->isOne())) {
          bool want_true = (IC->getPredicate() == llvm::ICmpInst::ICMP_EQ)
                               ? CI->isOne()
                               : CI->isZero();
          llvm::Value *Res = nullptr;
          if (want_true) {
            Res = LA;
          } else if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(LA);
                     FC && FC->hasOneUse() && LSub->hasOneUse() &&
                     LSext->hasOneUse()) {
            FC->setPredicate(FC->getInversePredicate());
            Res = FC;
          } else if (auto *LIC = llvm::dyn_cast<llvm::ICmpInst>(LA);
                     LIC && LIC->hasOneUse() && LSub->hasOneUse() &&
                     LSext->hasOneUse()) {
            LIC->setPredicate(LIC->getInversePredicate());
            Res = LIC;
          } else {
            Res = llvm::BinaryOperator::CreateXor(
                LA, llvm::ConstantInt::getTrue(F.getContext()), "", IC);
          }
          IC->replaceAllUsesWith(Res);
          IC->eraseFromParent();
          auto erase_safe = [&](llvm::Instruction *Dead) {
            if (Dead && Dead->use_empty()) {
              if (It != BB.end() && &*It == Dead)
                ++It;
              Dead->eraseFromParent();
            }
          };
          erase_safe(LSub);
          erase_safe(LSext);
          changed = true;
          continue;
        }
      }
      if (!LA || !RB)
        continue;
      llvm::Value *Res = nullptr;
      if (IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
        Res = llvm::BinaryOperator::CreateXor(LA, RB, "", IC);
      } else {
        llvm::Value *NotLA = nullptr;
        if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(LA);
            FC && FC->hasOneUse() && LSub->hasOneUse() && LSext->hasOneUse()) {
          FC->setPredicate(FC->getInversePredicate());
          NotLA = FC;
        } else {
          NotLA = llvm::BinaryOperator::CreateXor(
              LA, llvm::ConstantInt::getTrue(F.getContext()), "", IC);
        }
        Res = llvm::BinaryOperator::CreateXor(NotLA, RB, "", IC);
      }
      IC->replaceAllUsesWith(Res);
      IC->eraseFromParent();
      auto erase_safe = [&](llvm::Instruction *Dead) {
        if (Dead && Dead->use_empty()) {
          if (It != BB.end() && &*It == Dead)
            ++It;
          Dead->eraseFromParent();
        }
      };
      erase_safe(LSub);
      erase_safe(RSub);
      erase_safe(LSext);
      erase_safe(RSext);
      changed = true;
    }
  }
  return changed;
}

/* Fold `fmul nsz nnan X, (select C, 1.0, 0.0)` -> `select nsz nnan C, X, 0.0`
 * (and 0.0/1.0 or commuted operands) when the select is single-use, before
 * `fneg(fmul)` push-through can split the chain (09ff37a9f59b). */
static bool fold_fmul_select_one_zero(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      if (!BO->hasNoSignedZeros() || !BO->hasNoNaNs())
        continue;
      llvm::SelectInst *SI = nullptr;
      llvm::Value *Other = nullptr;
      if (auto *S = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(1))) {
        SI = S;
        Other = BO->getOperand(0);
      } else if (auto *S = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(0))) {
        SI = S;
        Other = BO->getOperand(1);
      }
      if (!SI || !SI->hasOneUse())
        continue;
      if (!((llvm::isa<llvm::BinaryOperator>(Other) && Other->hasOneUse()) ||
            llvm::isa<llvm::ExtractElementInst>(Other)))
        continue;
      auto *CT = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
      auto *CF = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
      if (!CT || !CF)
        continue;
      llvm::Value *NewT = nullptr;
      llvm::Value *NewF = nullptr;
      if (CT->isExactlyValue(1.0) && CF->isZero()) {
        NewT = Other;
        NewF = CF;
      } else if (CT->isZero() && CF->isExactlyValue(1.0)) {
        NewT = CT;
        NewF = Other;
      } else {
        continue;
      }
      auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", BO);
      NewSel->copyFastMathFlags(BO);
      BO->replaceAllUsesWith(NewSel);
      BO->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

static bool fold_branch_demorgan_pre(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;
  for (auto &BB : F) {
    auto *Br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!Br || !Br->isConditional())
      continue;
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Br->getCondition());
    if (!BO || !BO->hasOneUse() || !BO->getType()->isIntegerTy(1))
      continue;
    if (BO->getOpcode() != llvm::Instruction::And &&
        BO->getOpcode() != llvm::Instruction::Or)
      continue;
    llvm::Value *L = BO->getOperand(0);
    llvm::Value *R = BO->getOperand(1);
    llvm::Value *A = nullptr;
    llvm::Value *B = nullptr;
    if (match(L, m_Not(m_Value(A))) && can_freely_invert(R)) {
      B = R;
    } else if (match(R, m_Not(m_Value(A))) && can_freely_invert(L)) {
      B = L;
    }
    if (!A || !B)
      continue;
    llvm::Value *InvB = do_freely_invert(B);
    llvm::IRBuilder<> Builder(BO);
    llvm::Value *NewV = (BO->getOpcode() == llvm::Instruction::Or)
                            ? Builder.CreateAnd(A, InvB)
                            : Builder.CreateOr(A, InvB);
    BO->replaceAllUsesWith(NewV);
    Br->swapSuccessors();
    BO->eraseFromParent();
    if (auto *NotI = llvm::dyn_cast<llvm::Instruction>(L);
        NotI && NotI->use_empty() && !NotI->mayHaveSideEffects())
      NotI->eraseFromParent();
    else if (auto *NotI = llvm::dyn_cast<llvm::Instruction>(R);
             NotI && NotI->use_empty() && !NotI->mayHaveSideEffects())
      NotI->eraseFromParent();
    changed = true;
  }
  return changed;
}

/* InstCombinerImpl::foldOpIntoPhi for constant-armed PHIs feeding ICmp and Select:
 * 1) `icmp pred (phi iN [C_i, BB_i]), K` (single-use phi, all arms ConstantInt/Undef)
 *    -> `phi i1 [eval(C_i pred K), BB_i]`
 * 2) `select i1 (phi i1 [B_i, BB_i]), TV, FV` (all arms ConstantInt/Undef, TV/FV
 *    available at predecessors or BitCastInst of available values)
 *    -> `phi T [B_i ? TV : FV, BB_i]` */
/* Mirror LLVM 15 InstCombine dominating-branch constant PHI elimination:
 * For a 2-incoming constant PHI `phi [C0, P0], [C1, P1]` in `PhiBB` where
 * `P_br` terminates in `br i1 Cond, T, F`, one edge goes directly to `PhiBB`,
 * the other successor dominates `P_other`, and `P_br` dominates `PhiBB`,
 * replace the PHI with `select i1 Cond, C_true, C_false` (or `Cond`/`!Cond`
 * for i1) when it feeds boolean/bitmask arithmetic that can simplify. */
static bool fold_dominating_cond_const_phi(llvm::Function &F) {
  bool changed = false;
  llvm::DominatorTree DT(F);
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *PN = llvm::dyn_cast<llvm::PHINode>(&*It++);
      if (!PN)
        break;
      if (PN->getNumIncomingValues() != 2)
        continue;
      auto *Ty = llvm::dyn_cast<llvm::IntegerType>(PN->getType());
      if (!Ty)
        continue;
      auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(PN->getIncomingValue(0));
      auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(PN->getIncomingValue(1));
      if (!C0 || !C1 || C0 == C1)
        continue;
      bool is_bool_or_mask =
          Ty->isIntegerTy(1) ||
          ((C0->isZero() || C0->isMinusOne() || C0->isOne()) &&
           (C1->isZero() || C1->isMinusOne() || C1->isOne()));
      if (!is_bool_or_mask)
        continue;
      if (!Ty->isIntegerTy(1)) {
        if (!PN->hasOneUse())
          continue;
        llvm::User *U = *PN->user_begin();
        if (!llvm::isa<llvm::SelectInst>(U) && !llvm::isa<llvm::ICmpInst>(U) &&
            !llvm::isa<llvm::BinaryOperator>(U))
          continue;
      }
      llvm::BasicBlock *P0 = PN->getIncomingBlock(0);
      llvm::BasicBlock *P1 = PN->getIncomingBlock(1);
      auto try_pred = [&](llvm::BasicBlock *PBr, llvm::ConstantInt *CBr,
                          llvm::BasicBlock *POth, llvm::ConstantInt *COth) -> bool {
        auto *BI = llvm::dyn_cast<llvm::BranchInst>(PBr->getTerminator());
        if (!BI || !BI->isConditional())
          return false;
        if (!DT.dominates(PBr, &BB))
          return false;
        llvm::BasicBlock *TSucc = BI->getSuccessor(0);
        llvm::BasicBlock *FSucc = BI->getSuccessor(1);
        llvm::ConstantInt *TrueVal = nullptr;
        llvm::ConstantInt *FalseVal = nullptr;
        if (TSucc == &BB && FSucc != &BB && DT.dominates(FSucc, POth)) {
          TrueVal = CBr;
          FalseVal = COth;
        } else if (FSucc == &BB && TSucc != &BB && DT.dominates(TSucc, POth)) {
          TrueVal = COth;
          FalseVal = CBr;
        } else {
          return false;
        }
        llvm::IRBuilder<> B(&*BB.getFirstInsertionPt());
        llvm::Value *Cond = BI->getCondition();
        llvm::Value *Repl = nullptr;
        if (Ty->isIntegerTy(1)) {
          Repl = TrueVal->isOne() ? Cond : B.CreateNot(Cond);
        } else {
          Repl = B.CreateSelect(Cond, TrueVal, FalseVal);
        }
        PN->replaceAllUsesWith(Repl);
        PN->eraseFromParent();
        return true;
      };
      if (try_pred(P0, C0, P1, C1) || try_pred(P1, C1, P0, C0)) {
        changed = true;
      }
    }
  }
  return changed;
}

static bool fold_const_phi_icmp_select(llvm::Function &F) {
  bool changed = false;
  bool iter_changed = true;
  for (int iter = 0; iter < 6 && iter_changed; ++iter) {
    iter_changed = false;
    for (auto &BB : F) {
      /* Step A: fold single-use constant-armed PHI into ICmpInst in same block */
      for (auto It = BB.begin(); It != BB.end();) {
        auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
        if (!IC)
          continue;
        auto *PN = llvm::dyn_cast<llvm::PHINode>(IC->getOperand(0));
        auto *KC = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
        if (!PN || !KC || !PN->hasOneUse() || PN->getParent() != &BB)
          continue;
        bool all_const = true;
        for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *V = PN->getIncomingValue(i);
          if (!llvm::isa<llvm::ConstantInt>(V) && !llvm::isa<llvm::UndefValue>(V)) {
            all_const = false;
            break;
          }
        }
        if (!all_const)
          continue;
        llvm::PHINode *NewPN = llvm::PHINode::Create(
            IC->getType(), PN->getNumIncomingValues(), "", PN);
        for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
          llvm::Constant *CV = llvm::cast<llvm::Constant>(PN->getIncomingValue(i));
          llvm::Constant *Folded = llvm::ConstantExpr::getICmp(IC->getPredicate(), CV, KC);
          NewPN->addIncoming(Folded, PN->getIncomingBlock(i));
        }
        IC->replaceAllUsesWith(NewPN);
        IC->eraseFromParent();
        PN->eraseFromParent();
        iter_changed = true;
        changed = true;
      }
      /* Step B: fold constant-armed i1 PHI into SelectInst in same block */
      for (auto It = BB.begin(); It != BB.end();) {
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
        if (!SI)
          continue;
        auto *PN = llvm::dyn_cast<llvm::PHINode>(SI->getCondition());
        if (!PN || PN->getParent() != &BB)
          continue;
        bool all_bool_const = true;
        for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *V = PN->getIncomingValue(i);
          if (!llvm::isa<llvm::ConstantInt>(V) && !llvm::isa<llvm::UndefValue>(V)) {
            all_bool_const = false;
            break;
          }
        }
        if (!all_bool_const)
          continue;
        auto is_avail_or_hoistable_bc = [&](llvm::Value *V) -> bool {
          auto *VI = llvm::dyn_cast<llvm::Instruction>(V);
          if (!VI || VI->getParent() != &BB)
            return true;
          if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(VI)) {
            auto *OpI = llvm::dyn_cast<llvm::Instruction>(BC->getOperand(0));
            return !OpI || OpI->getParent() != &BB;
          }
          return false;
        };
        llvm::Value *TV = SI->getTrueValue();
        llvm::Value *FV = SI->getFalseValue();
        if (!is_avail_or_hoistable_bc(TV) || !is_avail_or_hoistable_bc(FV))
          continue;
        /* Check if any needed hoistable BitCastInst would require an unconditional pred or valid insert */
        auto materialize_arm = [&](llvm::Value *Arm, llvm::BasicBlock *Pred) -> llvm::Value * {
          auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Arm);
          if (BC && BC->getParent() == &BB) {
            return new llvm::BitCastInst(BC->getOperand(0), BC->getType(), "", Pred->getTerminator());
          }
          return Arm;
        };
        llvm::PHINode *NewPN = llvm::PHINode::Create(
            SI->getType(), PN->getNumIncomingValues(), "", &BB.front());
        for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *CondV = PN->getIncomingValue(i);
          llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
          if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(CondV)) {
            llvm::Value *Chosen = CI->isOne() ? TV : FV;
            NewPN->addIncoming(materialize_arm(Chosen, Pred), Pred);
          } else {
            NewPN->addIncoming(llvm::PoisonValue::get(SI->getType()), Pred);
          }
        }
        SI->replaceAllUsesWith(NewPN);
        SI->eraseFromParent();
        if (auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(TV); TBC && TBC->use_empty())
          TBC->eraseFromParent();
        if (auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(FV); FBC && FBC->use_empty())
          FBC->eraseFromParent();
        if (PN->use_empty())
          PN->eraseFromParent();
        iter_changed = true;
        changed = true;
      }
      /* Step C: fold dead unused PHIs */
      for (auto It = BB.begin(); It != BB.end();) {
        auto *PN = llvm::dyn_cast<llvm::PHINode>(&*It++);
        if (!PN)
          break;
        if (PN->use_empty()) {
          PN->eraseFromParent();
          iter_changed = true;
          changed = true;
        }
      }
    }
  }
  return changed;
}


static bool simplify_constant_phi_cycles(llvm::Function &F) {
  bool changed = false;
  std::vector<llvm::PHINode *> phis;
  for (auto &BB : F)
    for (auto &PN : BB.phis())
      phis.push_back(&PN);
  if (phis.empty())
    return false;
  for (llvm::PHINode *Start : phis) {
    if (Start->use_empty()) {
      Start->eraseFromParent();
      return true;
    }
    std::unordered_set<llvm::PHINode *> visited;
    llvm::SmallVector<llvm::PHINode *, 8> worklist;
    visited.insert(Start);
    worklist.push_back(Start);
    llvm::Constant *CommonC = nullptr;
    bool ok = true;
    while (!worklist.empty() && ok) {
      llvm::PHINode *Cur = worklist.pop_back_val();
      for (unsigned i = 0, e = Cur->getNumIncomingValues(); i != e; ++i) {
        llvm::Value *IV = Cur->getIncomingValue(i);
        if (auto *IPN = llvm::dyn_cast<llvm::PHINode>(IV)) {
          if (visited.insert(IPN).second)
            worklist.push_back(IPN);
        } else if (auto *C = llvm::dyn_cast<llvm::Constant>(IV)) {
          if (llvm::isa<llvm::UndefValue>(C))
            continue;
          if (!CommonC)
            CommonC = C;
          else if (CommonC != C)
            ok = false;
        } else {
          ok = false;
        }
      }
    }
    if (ok && CommonC) {
      for (llvm::PHINode *PN : visited) {
        PN->replaceAllUsesWith(CommonC);
      }
      for (llvm::PHINode *PN : visited) {
        if (PN->use_empty())
          PN->eraseFromParent();
      }
      changed = true;
      break;
    }
  }
  return changed;
}

/* Mirror LLVM 15 `visitICmpInst` (`icmp eq/ne (and X, Pow2), Pow2 ->
 * icmp ne/eq (and X, Pow2), 0`) + `visitXor` `freelyInvertAllUsersOf`
 * (libGLES_mali.so 0x22608a0) before `select(-1, 0) -> sext` and De Morgan,
 * so multi-use `icmp ne` feeding `select`/`br` + `xor(..., true)` inverts
 * cleanly in-place and eliminates the `xor`. */
static bool fold_icmp_pow2_and_freely_invert_not(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I);
      if (!IC || !IC->isEquality())
        continue;
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!K || !K->getValue().isPowerOf2())
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And)
        continue;
      if (AndI->getOperand(1) != K && AndI->getOperand(0) != K)
        continue;
      IC->setPredicate(IC->getInversePredicate());
      IC->setOperand(1, llvm::ConstantInt::get(K->getType(), 0));
      changed = true;
    }
  }
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I);
      if (!IC || IC->getPredicate() != llvm::ICmpInst::ICMP_NE || IC->use_empty())
        continue;
      llvm::SmallVector<llvm::SelectInst *, 4> sels;
      llvm::SmallVector<llvm::BranchInst *, 4> brs;
      llvm::SmallVector<llvm::BinaryOperator *, 4> xors;
      bool all_inv = true;
      for (llvm::Use &U : IC->uses()) {
        llvm::User *Usr = U.getUser();
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Usr)) {
          if (U.getOperandNo() == 0) {
            sels.push_back(SI);
            continue;
          }
        } else if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(Usr)) {
          if (BI->isConditional() && U.getOperandNo() == 0) {
            brs.push_back(BI);
            continue;
          }
        } else if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Usr)) {
          if (BO->getOpcode() == llvm::Instruction::Xor) {
            llvm::Value *Other = BO->getOperand(1 - U.getOperandNo());
            if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(Other)) {
              if (CI->isOne()) {
                xors.push_back(BO);
                continue;
              }
            }
          }
        }
        all_inv = false;
        break;
      }
      if (!all_inv || xors.empty() || (sels.empty() && brs.empty()))
        continue;
      IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
      for (auto *SI : sels)
        SI->swapValues();
      for (auto *BI : brs)
        BI->swapSuccessors();
      for (auto *XO : xors) {
        XO->replaceAllUsesWith(IC);
        XO->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}


/* InstCombinerImpl::matchDeMorgansLaws (visitOr/visitAnd) + foldNot (visitXor)
 * in forward RPO order:
 *   1) `or/and i1 (not A), (not B)` where both `not`s are single-use and neither
 *      A nor B is a single-use invertible CmpInst -> `not (and/or i1 A, B)`
 *      (even when the outer or/and has multiple uses), then simplify any
 *      `xor i1 (not ...), true` users to `and/or i1 A, B`.
 *   2) `xor i1 (or/and i1 Op0, Op1), true` where one hand is a single-use
 *      `not A` (A not single-use invertible cmp) and the other hand is either a
 *      single-use invertible CmpInst or `not(single-use invertible CmpInst)`:
 *      invert the CmpInst in place (if wrapped in `not`), then emit
 *      `not_cmp = xor i1 Cmp, true; and/or i1 A, not_cmp` for the outer `xor`. */
static bool fold_forward_demorgan_pre(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;

  auto is_single_use_inv_cmp = [](llvm::Value *V,
                                  llvm::Instruction *AtNot = nullptr) -> llvm::CmpInst * {
    auto *CI = llvm::dyn_cast<llvm::CmpInst>(V);
    if (!CI)
      return nullptr;
    if (!CI->hasOneUse()) {
      if (!AtNot)
        return nullptr;
      /* In forward InstCombine order, dead pure users of CI that appear
       * earlier in the same BB than AtNot have already been erased before
       * visitXor(AtNot) runs; dead users AFTER AtNot are still present. */
      std::function<bool(llvm::Instruction *, int)> is_dead_pure_before =
          [&](llvm::Instruction *UI, int depth) -> bool {
        if (!UI || UI == AtNot || depth > 8 || UI->mayHaveSideEffects() ||
            UI->isTerminator() || UI->getParent() != AtNot->getParent() ||
            !UI->comesBefore(AtNot))
          return false;
        for (llvm::User *UU : UI->users()) {
          auto *UUI = llvm::dyn_cast<llvm::Instruction>(UU);
          if (!is_dead_pure_before(UUI, depth + 1))
            return false;
        }
        return true;
      };
      unsigned live_at_not = 0;
      for (llvm::User *U : CI->users()) {
        auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
        if (is_dead_pure_before(UI, 0))
          continue;
        ++live_at_not;
      }
      if (live_at_not != 1)
        return nullptr;
    }
    if (llvm::isa<llvm::ICmpInst>(CI))
      return CI;
    if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(CI)) {
      if (FC->getPredicate() != llvm::CmpInst::FCMP_ORD &&
          FC->getPredicate() != llvm::CmpInst::FCMP_UNO)
        return CI;
    }
    return nullptr;
  };

  for (auto &BB : F) {
    /* Pass 1: matchDeMorgansLaws on `or/and i1 (not A), (not B)`. */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || !BO->getType()->isIntegerTy(1))
        continue;
      if (BO->getOpcode() != llvm::Instruction::Or &&
          BO->getOpcode() != llvm::Instruction::And)
        continue;
      llvm::Value *A = nullptr, *B = nullptr;
      auto *L = llvm::dyn_cast<llvm::Instruction>(BO->getOperand(0));
      auto *R = llvm::dyn_cast<llvm::Instruction>(BO->getOperand(1));
      if (!L || !R)
        continue;
      if (!match(L, m_Not(m_Value(A))) || !match(R, m_Not(m_Value(B))))
        continue;
      /* Check whether all live users of BO are `xor i1 BO, true` (ignoring
       * dead pure users such as unused `select i1 %bo, -1, 0`). When true,
       * De Morgan (`visitXor` / `foldNot`) replaces `not(or/and (not A), (not B))`
       * with `and/or A, B` directly — eliminating both BO and the outer `not`
       * even when L or R has other uses or A/B is a single-use invertible cmp. */
      llvm::SmallVector<llvm::Instruction *, 4> DoubleNots;
      llvm::SmallVector<llvm::Instruction *, 4> DeadPureUsers;
      bool has_other_live_user = false;
      for (llvm::User *U : BO->users()) {
        if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U)) {
          llvm::Value *Dummy = nullptr;
          if (match(UI, m_Not(m_Value(Dummy)))) {
            DoubleNots.push_back(UI);
            continue;
          }
          if (UI->use_empty() && !UI->mayHaveSideEffects() &&
              !UI->isTerminator()) {
            DeadPureUsers.push_back(UI);
            continue;
          }
        }
        has_other_live_user = true;
      }
      bool all_live_are_not = (DoubleNots.size() == 1) && !has_other_live_user;
      if (!all_live_are_not && (!L->hasOneUse() || !R->hasOneUse()))
        continue;
      bool a_inv = is_single_use_inv_cmp(A, L) != nullptr;
      bool b_inv = is_single_use_inv_cmp(B, R) != nullptr;
      if (!all_live_are_not && (a_inv || b_inv))
        continue;
      /* In upstream LLVM InstCombine forward worklist order, if A is a
       * single-use invertible CmpInst, `L = not(A)` folds into A and A
       * inherits L's uses; A is then `isFreeToInvert` iff `L->hasOneUse()`.
       * If A is NOT a single-use invertible CmpInst, `L = not(A)` stays a
       * `xor` which is always `isFreeToInvert` even with multiple uses. */
      if (all_live_are_not && ((a_inv && !L->hasOneUse()) ||
                               (b_inv && !R->hasOneUse())))
        continue;
      /* When one side is a single-use invertible cmp (folds to cmp, complexity
       * 2) and the other is not (stays `xor`, complexity 3), upstream LLVM
       * InstCombine commutes `or/and` by complexity so the non-invertible side
       * comes first before `not(BO)` folds by De Morgan. */
      if (all_live_are_not && a_inv && !b_inv) {
        /* Swap (A, B) unless every other user of B before R is killed by a
         * single-predecessor dominating branch select (`sext -> bitcast ->
         * select(PredBrCond, ...)`), in which case B has only 1 use at R. */
        bool b_has_live_other = false;
        for (llvm::User *U : B->users()) {
          if (U == R)
            continue;
          auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
          if (UI && UI->getParent() == R->getParent() && UI->comesBefore(R)) {
            if (UI->use_empty() && !UI->mayHaveSideEffects() && !UI->isTerminator())
              continue;
            if (UI->hasOneUse()) {
              if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(*UI->user_begin());
                  BC && BC->hasOneUse()) {
                if (auto *Sel = llvm::dyn_cast<llvm::SelectInst>(*BC->user_begin());
                    Sel && Sel->getFalseValue() == BC &&
                    Sel->getParent() == R->getParent() && Sel->comesBefore(R)) {
                  llvm::Value *SCond = Sel->getCondition();
                  std::function<bool(llvm::Instruction *, int)> only_used_when_cond_true =
                      [&](llvm::Instruction *I, int depth) -> bool {
                    if (!I || depth > 6 || I->mayHaveSideEffects() ||
                        llvm::isa<llvm::CallBase>(I) || I->isTerminator() ||
                        I->getParent() != R->getParent() || !I->comesBefore(R))
                      return false;
                    for (llvm::Use &U : I->uses()) {
                      auto *UInst = llvm::dyn_cast<llvm::Instruction>(U.getUser());
                      if (!UInst)
                        return false;
                      if (auto *S2 = llvm::dyn_cast<llvm::SelectInst>(UInst)) {
                        if (S2->getCondition() != SCond)
                          return false;
                        if (U.getOperandNo() == 1)
                          continue;
                        if (U.getOperandNo() == 2) {
                          if (!only_used_when_cond_true(S2, depth + 1))
                            return false;
                          continue;
                        }
                        return false;
                      }
                      if (llvm::isa<llvm::CastInst>(UInst) ||
                          llvm::isa<llvm::BinaryOperator>(UInst)) {
                        if (!only_used_when_cond_true(UInst, depth + 1))
                          return false;
                        continue;
                      }
                      return false;
                    }
                    return true;
                  };
                  if (only_used_when_cond_true(Sel, 0))
                    continue;
                }
              }
            }
          }
          b_has_live_other = true;
          break;
        }
        if (b_has_live_other)
          std::swap(A, B);
      }
      llvm::Instruction *InsertPt =
          (all_live_are_not && a_inv && b_inv) ? DoubleNots[0] : BO;
      llvm::IRBuilder<> Bld(InsertPt);
      llvm::Value *Inner = (BO->getOpcode() == llvm::Instruction::Or)
                               ? Bld.CreateAnd(A, B)
                               : Bld.CreateOr(A, B);
      llvm::Value *NotInner = all_live_are_not ? nullptr : Bld.CreateNot(Inner);
      for (llvm::Instruction *DU : DeadPureUsers) {
        if (DU == &*It) ++It;
        DU->eraseFromParent();
      }
      for (llvm::Instruction *DN : DoubleNots) {
        if (DN == &*It) ++It;
        DN->replaceAllUsesWith(Inner);
        DN->eraseFromParent();
      }
      if (NotInner)
        BO->replaceAllUsesWith(NotInner);
      if (BO->use_empty())
        BO->eraseFromParent();
      if (L->use_empty()) L->eraseFromParent();
      if (R->use_empty()) R->eraseFromParent();
      changed = true;
    }

    /* Pass 2: foldNot on `xor i1 (or/and i1 CmpOrNotCmp, NotA), true` where
     * BO has multiple uses and `not A` is single-use in BO. */
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *XI = &*It++;
      llvm::Value *InnerV = nullptr;
      if (!XI->getType()->isIntegerTy(1) || !match(XI, m_Not(m_Value(InnerV))))
        continue;
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(InnerV);
      if (!BO || BO->hasOneUse() || !BO->getType()->isIntegerTy(1))
        continue;
      /* Collect dead pure users of BO (e.g. unused `select i1 %bo, -1, 0` /
       * `sext`) and count remaining live users besides XI. */
      unsigned live_other_uses = 0;
      llvm::SmallVector<llvm::Instruction *, 4> DeadBOUsers;
      for (llvm::User *U : BO->users()) {
        if (U == XI)
          continue;
        if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
            UI && UI->use_empty() && !UI->mayHaveSideEffects() && !UI->isTerminator()) {
          DeadBOUsers.push_back(UI);
          continue;
        }
        ++live_other_uses;
      }
      if (live_other_uses == 0) {
        /* LLVM 14 InstCombinerImpl::visitXor / foldNot De Morgan's Law:
         * `not(or(Other, not(A))) -> and(A, not(Other))` (and dual `and`/`or`)
         * when BO has a single live user (XI) and `not(A)` is single-use:
         * replaces 3 instructions (not(A), BO, XI) with 2 (not(Other), dual)
         * at XI even when `Other` is not freely invertible (`f57bf65cc9482d75`). */
        if (BO->getOpcode() == llvm::Instruction::Or ||
            BO->getOpcode() == llvm::Instruction::And) {
          llvm::Value *Ops[2] = {BO->getOperand(0), BO->getOperand(1)};
          llvm::Instruction *NotI = nullptr;
          llvm::Value *A = nullptr;
          llvm::Value *Other = nullptr;
          for (int k = 0; k < 2; ++k) {
            auto *CandNot = llvm::dyn_cast<llvm::Instruction>(Ops[k]);
            llvm::Value *CandA = nullptr;
            if (!CandNot || !CandNot->hasOneUse() || !match(CandNot, m_Not(m_Value(CandA))))
              continue;
            if (is_single_use_inv_cmp(CandA))
              continue;
            llvm::Value *CandOther = Ops[1 - k];
            llvm::Value *Dummy = nullptr;
            if (match(CandOther, m_Not(m_Value(Dummy))))
              continue;
            NotI = CandNot;
            A = CandA;
            Other = CandOther;
            break;
          }
          if (NotI && A && Other) {
            llvm::IRBuilder<> Bld(XI);
            llvm::Value *NotOther = Bld.CreateNot(Other);
            llvm::Value *NewV = (BO->getOpcode() == llvm::Instruction::Or)
                                    ? Bld.CreateAnd(A, NotOther)
                                    : Bld.CreateOr(A, NotOther);
            XI->replaceAllUsesWith(NewV);
            XI->eraseFromParent();
            for (llvm::Instruction *DU : DeadBOUsers) {
              if (DU == &*It) ++It;
              DU->eraseFromParent();
            }
            if (BO->use_empty()) {
              if (BO == &*It) ++It;
              BO->eraseFromParent();
            }
            if (NotI->use_empty()) {
              if (NotI == &*It) ++It;
              NotI->eraseFromParent();
            }
            changed = true;
          }
        }
        continue;
      }
      if (BO->getOpcode() != llvm::Instruction::Or &&
          BO->getOpcode() != llvm::Instruction::And)
        continue;
      llvm::Value *Ops[2] = {BO->getOperand(0), BO->getOperand(1)};
      int not_idx = -1;
      llvm::Value *A = nullptr;
      llvm::CmpInst *OtherCmp = nullptr;
      llvm::Instruction *OtherNotToErase = nullptr;
      for (int k = 0; k < 2; ++k) {
        auto *NotI = llvm::dyn_cast<llvm::Instruction>(Ops[k]);
        llvm::Value *CandA = nullptr;
        if (!NotI || !NotI->hasOneUse() || !match(NotI, m_Not(m_Value(CandA))))
          continue;
        if (is_single_use_inv_cmp(CandA))
          continue;
        llvm::Value *Other = Ops[1 - k];
        llvm::Value *InnerCmpV = nullptr;
        if (auto *OtherNotI = llvm::dyn_cast<llvm::Instruction>(Other);
            OtherNotI && OtherNotI->hasOneUse() &&
            match(OtherNotI, m_Not(m_Value(InnerCmpV)))) {
          if (auto *CI = is_single_use_inv_cmp(InnerCmpV)) {
            not_idx = k;
            A = CandA;
            OtherCmp = CI;
            OtherNotToErase = OtherNotI;
            break;
          }
        } else if (auto *CI = is_single_use_inv_cmp(Other)) {
          not_idx = k;
          A = CandA;
          OtherCmp = CI;
          break;
        }
      }
      if (not_idx < 0 || !A || !OtherCmp)
        continue;
      if (OtherNotToErase) {
        OtherCmp->setPredicate(OtherCmp->getInversePredicate());
        OtherNotToErase->replaceAllUsesWith(OtherCmp);
        OtherNotToErase->eraseFromParent();
      }
      llvm::IRBuilder<> Bld(XI);
      llvm::Value *NotCmp = Bld.CreateNot(OtherCmp);
      llvm::Value *NewV = (BO->getOpcode() == llvm::Instruction::Or)
                              ? Bld.CreateAnd(A, NotCmp)
                              : Bld.CreateOr(A, NotCmp);
      XI->replaceAllUsesWith(NewV);
      XI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Forward-RPO InstCombinerImpl::foldOpIntoPhi(BitCastInst) for `bitcast float (phi float) to i32`:
 * Fold `phi float` whose every user is `bitcast float to i32` and every incoming value is
 * `bitcast i32 to float` or Constant/undef/poison (with >=1 single-use incoming bitcast)
 * into `phi i32` directly in `run_mali_ic_pre` (block-order independent on SSA def-use). */
static bool fold_phi_bitcast_f2i_pre(llvm::Function &F) {
  bool changed = false;
  llvm::SmallVector<llvm::PHINode *, 16> phis;
  for (auto &BB : F) {
    for (auto &PN : BB.phis()) {
      if (PN.getType()->isFloatTy() && PN.getNumIncomingValues() >= 2 && !PN.use_empty())
        phis.push_back(&PN);
    }
  }
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());
  for (llvm::PHINode *PN : phis) {
    if (PN->use_empty())
      continue;
    llvm::SmallVector<llvm::BitCastInst *, 4> rev_bcs;
    bool all_rev_i32 = true;
    for (llvm::User *U : PN->users()) {
      auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
      if (!UBC || !UBC->getDestTy()->isIntegerTy(32)) {
        all_rev_i32 = false;
        break;
      }
      rev_bcs.push_back(UBC);
    }
    if (!all_rev_i32 || rev_bcs.empty())
      continue;

    bool all_ok = true;
    bool any_one_use_bc = false;
    llvm::SmallVector<llvm::Value *, 4> new_incomings;
    llvm::SmallVector<llvm::BitCastInst *, 4> in_bcs;
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(InV);
          BC && BC->getSrcTy()->isIntegerTy(32)) {
        if (BC->hasOneUse())
          any_one_use_bc = true;
        in_bcs.push_back(BC);
        new_incomings.push_back(BC->getOperand(0));
      } else if (auto *C = llvm::dyn_cast<llvm::Constant>(InV);
                 C && llvm::CastInst::isBitCastable(C->getType(), I32Ty)) {
        new_incomings.push_back(llvm::ConstantExpr::getBitCast(C, I32Ty));
      } else {
        all_ok = false;
        break;
      }
    }
    if (!all_ok || !any_one_use_bc)
      continue;

    llvm::IRBuilder<> B(PN);
    llvm::PHINode *NewPN = B.CreatePHI(I32Ty, PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      NewPN->addIncoming(new_incomings[i], PN->getIncomingBlock(i));
    }
    for (llvm::BitCastInst *UBC : rev_bcs) {
      UBC->replaceAllUsesWith(NewPN);
      UBC->eraseFromParent();
    }
    PN->eraseFromParent();
    std::unordered_set<llvm::BitCastInst *> unique_in_bcs(in_bcs.begin(), in_bcs.end());
    for (llvm::BitCastInst *BC : unique_in_bcs) {
      if (BC->use_empty())
        BC->eraseFromParent();
    }
    changed = true;
  }
  return changed;
}

/* Forward-RPO InstCombinerImpl::visitBitCast + foldSelectValueEquivalence:
 * When `Outer = select i1 C, float BO, float Other` (or false arm) consumes a single-use
 * `BO = binop float X, (bitcast i32 (select i1 C, i32 (bitcast float A), i32 (bitcast float B)) to float)`
 * with single-use bitcast and inner select in the same block, substitute A (or B) into BO
 * before an outer `bitcast float Outer to i32` converts Outer to `select i32`. */
static bool fold_select_bitcast_binop_equiv_pre(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || !BO->hasOneUse() || !BO->getType()->isFloatTy())
        continue;
      auto *Outer = llvm::dyn_cast<llvm::SelectInst>(*BO->user_begin());
      if (!Outer || Outer->getParent() != &BB)
        continue;
      int arm = -1;
      if (Outer->getTrueValue() == BO) arm = 0;
      else if (Outer->getFalseValue() == BO) arm = 1;
      else continue;
      llvm::Value *Cond = Outer->getCondition();
      for (unsigned k = 0; k < 2; ++k) {
        auto *BC = llvm::dyn_cast<llvm::BitCastInst>(BO->getOperand(k));
        if (!BC || BC->getParent() != &BB ||
            !BC->getSrcTy()->isIntegerTy(32))
          continue;
        auto *InnerSel = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
        if (!InnerSel || InnerSel->getParent() != &BB ||
            InnerSel->getCondition() != Cond)
          continue;
        /* InnerSel must only be used by BC or by same-condition selects that
         * simplify away (dropping InnerSel to single-use in InstCombine); if
         * InnerSel escapes to a PHI or unrelated user, InstCombine keeps it as
         * i32 and leaves BC intact (09ff37a9f59b, 4855380f8bba). */
        bool inner_only_bc_or_same_cond_sel = true;
        for (llvm::User *IU : InnerSel->users()) {
          if (IU == BC)
            continue;
          if (auto *IUSel = llvm::dyn_cast<llvm::SelectInst>(IU);
              IUSel && IUSel->getCondition() == Cond &&
              (IUSel->getTrueValue() == InnerSel || IUSel->getFalseValue() == InnerSel))
            continue;
          inner_only_bc_or_same_cond_sel = false;
          break;
        }
        if (!inner_only_bc_or_same_cond_sel)
          continue;
        llvm::Value *PickedArm = (arm == 0) ? InnerSel->getTrueValue() : InnerSel->getFalseValue();
        auto *PickedBC = llvm::dyn_cast<llvm::BitCastInst>(PickedArm);
        if (!PickedBC || !PickedBC->getSrcTy()->isFloatTy())
          continue;
        llvm::Value *OtherArm = (arm == 0) ? InnerSel->getFalseValue() : InnerSel->getTrueValue();
        if (llvm::isa<llvm::Constant>(OtherArm))
          continue;
        auto *OtherBC = llvm::dyn_cast<llvm::BitCastInst>(OtherArm);
        if (!BC->hasOneUse() && llvm::isa<llvm::SelectInst>(OtherArm))
          continue;
        if (OtherBC) {
          if (auto *OtherSel = llvm::dyn_cast<llvm::SelectInst>(OtherBC->getOperand(0))) {
            if (auto *CX = llvm::dyn_cast<llvm::BinaryOperator>(Cond);
                CX && CX->getOpcode() == llvm::Instruction::Xor &&
                (CX->getOperand(0) == OtherSel->getCondition() ||
                 CX->getOperand(1) == OtherSel->getCondition()))
              continue;
          }
        }
        if (!PickedBC->hasOneUse() && !(OtherBC && OtherBC->hasOneUse()))
          continue;
        llvm::Value *Picked = PickedBC->getOperand(0);
        if (llvm::isa<llvm::BinaryOperator>(Picked))
          continue;
        BO->setOperand(k, Picked);
        if (BC->use_empty()) {
          BC->eraseFromParent();
          if (InnerSel->use_empty()) {
            InnerSel->eraseFromParent();
            if (PickedBC->use_empty()) PickedBC->eraseFromParent();
            if (OtherBC && OtherBC != PickedBC && OtherBC->use_empty()) OtherBC->eraseFromParent();
          }
        }
        changed = true;
      }
    }
  }
  return changed;
}

static bool fold_icmp_of_const_triangle_phi(llvm::Function &F);
static bool fold_bitcast_select_both_free(llvm::Function &F);
static bool optimize_bitcast_from_phi(llvm::Function &F);

/* Returns true iff SI is a `select Cond, PT, PF` whose arms are 2-incoming PHIs
 * in a triangle-CFG merge M on Cond and SI will fold into a PHI in M (i.e. SI's
 * own block is not a distinct same-condition triangle merge). */
static bool is_foldable_triangle_phi_select(llvm::SelectInst *SI) {
  auto *PT = llvm::dyn_cast<llvm::PHINode>(SI->getTrueValue());
  auto *PF = llvm::dyn_cast<llvm::PHINode>(SI->getFalseValue());
  if (!PT || !PF || PT->getParent() != PF->getParent() ||
      PT->getNumIncomingValues() != 2 || PF->getNumIncomingValues() != 2)
    return false;
  llvm::BasicBlock *M = PT->getParent();
  llvm::BasicBlock *B0 = PT->getIncomingBlock(0);
  llvm::BasicBlock *B1 = PT->getIncomingBlock(1);
  llvm::BasicBlock *PredBB = nullptr, *MidBB = nullptr;
  if (B0->getSinglePredecessor() == B1) { MidBB = B0; PredBB = B1; }
  else if (B1->getSinglePredecessor() == B0) { MidBB = B1; PredBB = B0; }
  else return false;
  auto *BI = llvm::dyn_cast<llvm::BranchInst>(PredBB->getTerminator());
  if (!BI || !BI->isConditional() || BI->getCondition() != SI->getCondition())
    return false;
  if (!((BI->getSuccessor(0) == MidBB && BI->getSuccessor(1) == M) ||
        (BI->getSuccessor(1) == MidBB && BI->getSuccessor(0) == M)))
    return false;
  if (SI->getParent() != M) {
    llvm::BasicBlock *SB = SI->getParent();
    llvm::BasicBlock *SP0 = nullptr, *SP1 = nullptr;
    unsigned np = 0;
    for (llvm::BasicBlock *P : llvm::predecessors(SB)) {
      if (np == 0) SP0 = P;
      else if (np == 1) SP1 = P;
      ++np;
    }
    if (np == 2 && SP0 && SP1) {
      llvm::BasicBlock *SPred = nullptr, *SMid = nullptr;
      if (SP0->getSinglePredecessor() == SP1) { SMid = SP0; SPred = SP1; }
      else if (SP1->getSinglePredecessor() == SP0) { SMid = SP1; SPred = SP0; }
      if (SPred) {
        if (auto *SBI = llvm::dyn_cast<llvm::BranchInst>(SPred->getTerminator());
            SBI && SBI->isConditional() &&
            (SBI->getCondition() == SI->getCondition() ||
             match_not_i1(SBI->getCondition()) == SI->getCondition()) &&
            ((SBI->getSuccessor(0) == SMid && SBI->getSuccessor(1) == SB) ||
             (SBI->getSuccessor(1) == SMid && SBI->getSuccessor(0) == SB))) {
          return false;
        }
      }
    }
  }
  return true;
}

static bool canonicalize_vec_index_i64(llvm::Function &F);
static bool fold_pow2_mul_and_add_and_nsw(llvm::Function &F, const llvm::DataLayout &DL);
static bool fold_lshr_of_shl_nuw(llvm::Function &F);
static bool fold_nested_zext(llvm::Function &F);
static bool combine_load_to_new_type(llvm::Function &F);
static bool fold_fneg_fadd_fsub_and_select_bool(llvm::Function &F);
static bool fold_shuf_and_shift_reassoc(llvm::Function &F, const llvm::DataLayout &DL);
static bool fold_shuf4_and_broadcast_hoist(llvm::Function &F);
static bool fold_gep_bitcast_and_narrow_load(llvm::Function &F);
static bool fold_add_nuw_nsw_and_minmax(llvm::Function &F);
static bool fold_freely_invert_icmp_with_dead_not(llvm::Function &F);
static bool narrow_shl_zext_i32_to_i64(llvm::Function &F);
static bool fold_bifrost_fptoi_and_shl_lshr_tz(llvm::Function &F);
static bool fold_icmp_select_abs_fcmp_and_br(llvm::Function &F, bool do_br_canon, bool pre_only = false);
static bool fold_zext_i1_mul_shl_and_nested_select(llvm::Function &F);
static bool fold_small_int_select_and_or_icmps(llvm::Function &F, bool do_select_of_select = true);
static bool fold_fneg_select_and_hoist_bifrost_extracts(llvm::Function &F, bool do_fneg_select);
static bool simplify_bool_identities(llvm::Function &F);
static bool fold_select_value_equivalence_1hop(llvm::Function &F);
static bool fold_select_multiuse_bitcast_op_op(llvm::Function &F);
static bool fold_dom_branch_selects(llvm::Function &F, bool skip_binop_bc_arms, llvm::SmallPtrSetImpl<llvm::SelectInst *> *requeued_sels = nullptr);
static bool fold_select_to_phi(llvm::Function &F, llvm::DominatorTree &DT, bool defer_bc_phi_blocks, bool skip_single_other_bb_sinkable = false, llvm::SmallPtrSetImpl<llvm::SelectInst *> *requeued_sels = nullptr);
static bool fold_fneg_fmul_and_insertelement_idx(llvm::Function &F);
static bool sink_not_into_other_hand_of_and_br(llvm::Function &F);
static bool fold_xor_not_cmp_and_demorgan(llvm::Function &F, bool allow_cross_bb_sink = true, bool do_demorgan = true, bool fcmp_only = false, llvm::SmallPtrSetImpl<llvm::Instruction *> *cross_bb_une_out = nullptr);
static bool fold_select_icmp_pow2_and_bit(llvm::Function &F);
static bool fold_and_shift_sub_select_abs_mul_c2(llvm::Function &F);
static bool infer_known_bits_shl_add_nsw_nuw(llvm::Function &F);
static bool fold_abs_shl31_ashr31_and_sext_i1(llvm::Function &F);
static bool fold_select_br_and_bit_tests_h2(llvm::Function &F, bool do_br_sel_not = true);
static bool canonicalize_icmp_predicate_const(llvm::Function &F);
static bool fold_icmp_shr_constant(llvm::Function &F);
static bool fold_demorgans_laws_h3(llvm::Function &F);
static bool fold_select_binop_op_op(llvm::Function &F);
static bool fold_icmp_and_pow2_eq_to_ne_h(llvm::Function &F);
static bool canonicalize_comm_and_complexity_h(llvm::Function &F, bool allow_bc_commute);
static bool fold_bitcast_zext_fcmp_fp_identities_h(llvm::Function &F);
static bool fold_select_and_fmul_into_select_h(llvm::Function &F, bool dom_only = false);
static bool fold_known_bits_shl_add_and_h(llvm::Function &F);

bool run_mali_ic_pre(llvm::Function &F) {
  /* Snapshot BitCastInsts that start multi-use before pre-passes eliminate
   * later selects (e.g. %35 used by both %190 and %339 in forward RPO), along
   * with each instruction's original IR position so we can distinguish an
   * earlier user that already folded before SelectInst (single-use at visit)
   * from a later user that was still live when SelectInst was visited. */
  llvm::SmallPtrSet<const llvm::BitCastInst *, 32> multi_use_bc_before_pre;
  llvm::SmallPtrSet<const llvm::SelectInst *, 32> multi_use_sel_before_pre;
  llvm::DenseMap<const llvm::Instruction *, uint32_t> orig_inst_order;
  uint32_t orig_ord = 0;
  for (auto &BB : F) {
    for (auto &I : BB) {
      orig_inst_order[&I] = orig_ord++;
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I); BC && !BC->hasOneUse()) {
        llvm::User *FirstU = nullptr;
        for (llvm::User *U : BC->users()) {
          if (!FirstU) {
            FirstU = U;
          } else if (U != FirstU) {
            multi_use_bc_before_pre.insert(BC);
            break;
          }
        }
      }
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I); SI && !SI->hasOneUse())
        multi_use_sel_before_pre.insert(SI);
    }
  }
  llvm::DenseMap<const llvm::BitCastInst *, uint32_t> bc_max_user_order_before_pre;
  for (const llvm::BitCastInst *BC : multi_use_bc_before_pre) {
    uint32_t max_u = 0;
    for (const llvm::User *U : BC->users()) {
      if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U)) {
        auto It = orig_inst_order.find(UI);
        max_u = std::max(max_u, It != orig_inst_order.end() ? It->second : UINT32_MAX);
      } else {
        max_u = UINT32_MAX;
      }
    }
    bc_max_user_order_before_pre[BC] = max_u;
  }
  bool changed = fold_freely_invert_icmp_with_dead_not(F);
  changed |= fold_fmul_select_one_zero(F);
  changed |= fold_icmp_pow2_and_freely_invert_not(F);
  /* Fold `select i1 C, iN -1, iN 0` -> `sext i1 C to iN` before complexity swaps
   * so `mul (bitcast [2]), (sext [2])` is not spuriously swapped by Python MaliIC. */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->getType()->isIntegerTy())
        continue;
      auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
      auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
      if (CT && CF && CT->isMinusOne() && CF->isZero()) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *SE = B.CreateSExt(SI->getCondition(), SI->getType());
        SI->replaceAllUsesWith(SE);
        SI->eraseFromParent();
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::foldICmpSelectConstant (pre-sinking):
   * `icmp eq/ne (single-use xor (single-use select C, T, F), -1), 0` and
   * `icmp eq/ne (single-use select C, T, F), K` when both T and F are ConstantInt
   * or `sext i1 X` (or `select i1 X, -1, 0`). Only fires when the select has one use! */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!K || !K->isZero())
        continue;
      llvm::Value *Op0 = IC->getOperand(0);
      auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(Op0);
      if (!Xor || Xor->getOpcode() != llvm::Instruction::Xor || !Xor->hasOneUse())
        continue;
      auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
      if (!Mask || !Mask->isAllOnesValue())
        continue;
      llvm::APInt TargetK = Mask->getValue();
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(Xor->getOperand(0));
      if (!SI || !SI->hasOneUse())
        continue;
      auto can_simplify = [&](llvm::Value *Arm) -> bool {
        if (llvm::isa<llvm::ConstantInt>(Arm))
          return true;
        if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Arm);
            SE && SE->getSrcTy()->isIntegerTy(1))
          return TargetK.isAllOnes() || TargetK.isZero();
        if (auto *AS = llvm::dyn_cast<llvm::SelectInst>(Arm)) {
          auto *AT = llvm::dyn_cast<llvm::ConstantInt>(AS->getTrueValue());
          auto *AF = llvm::dyn_cast<llvm::ConstantInt>(AS->getFalseValue());
          if (AT && AF && AT->isAllOnesValue() && AF->isZero())
            return TargetK.isAllOnes() || TargetK.isZero();
        }
        return false;
      };
      if (!can_simplify(SI->getTrueValue()) || !can_simplify(SI->getFalseValue()))
        continue;
      bool has_const_arm = llvm::isa<llvm::ConstantInt>(SI->getTrueValue()) ||
                           llvm::isa<llvm::ConstantInt>(SI->getFalseValue());
      if (!has_const_arm) {
        if (!SI->getTrueValue()->hasOneUse() || !SI->getFalseValue()->hasOneUse())
          continue;
        bool nested_same_cond_sel = false;
        for (llvm::User *CU : IC->users()) {
          if (auto *Sel1 = llvm::dyn_cast<llvm::SelectInst>(CU);
              Sel1 && Sel1->getCondition() == IC) {
            for (llvm::User *S1U : Sel1->users()) {
              if (auto *Sel2 = llvm::dyn_cast<llvm::SelectInst>(S1U);
                  Sel2 && Sel2->getCondition() == SI->getCondition()) {
                nested_same_cond_sel = true;
                break;
              }
            }
          }
          if (nested_same_cond_sel) break;
        }
        if (!nested_same_cond_sel)
          continue;
      }
      auto simplify_arm = [&](llvm::Value *Arm, llvm::IRBuilder<> &B) -> llvm::Value * {
        if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(Arm)) {
          bool eq = (CI->getValue() == TargetK);
          return llvm::ConstantInt::getBool(IC->getContext(),
                                            Pred == llvm::ICmpInst::ICMP_EQ ? eq : !eq);
        }
        llvm::Value *BoolX = nullptr;
        if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Arm);
            SE && SE->getSrcTy()->isIntegerTy(1)) {
          BoolX = SE->getOperand(0);
        } else if (auto *AS = llvm::dyn_cast<llvm::SelectInst>(Arm)) {
          auto *AT = llvm::dyn_cast<llvm::ConstantInt>(AS->getTrueValue());
          auto *AF = llvm::dyn_cast<llvm::ConstantInt>(AS->getFalseValue());
          if (AT && AF && AT->isAllOnesValue() && AF->isZero())
            BoolX = AS->getCondition();
        }
        if (TargetK.isAllOnes()) {
          return (Pred == llvm::ICmpInst::ICMP_EQ) ? BoolX : B.CreateNot(BoolX);
        }
        return (Pred == llvm::ICmpInst::ICMP_NE) ? BoolX : B.CreateNot(BoolX);
      };
      llvm::IRBuilder<> B(IC);
      llvm::Value *C = SI->getCondition();
      llvm::Value *TV = simplify_arm(SI->getTrueValue(), B);
      llvm::Value *FV = simplify_arm(SI->getFalseValue(), B);
      llvm::Value *Res = nullptr;
      if (TV == FV) {
        Res = TV;
      } else if (auto *FC = llvm::dyn_cast<llvm::ConstantInt>(FV); FC && FC->isZero()) {
        Res = B.CreateAnd(C, TV);
      } else if (auto *FC = llvm::dyn_cast<llvm::ConstantInt>(FV); FC && FC->isOne()) {
        if (auto *TNot = llvm::dyn_cast<llvm::BinaryOperator>(TV);
            TNot && TNot->getOpcode() == llvm::Instruction::Xor) {
          if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(TNot->getOperand(1));
              One && One->isOne()) {
            llvm::Value *Inner = TNot->getOperand(0);
            TNot->eraseFromParent();
            Res = B.CreateNot(B.CreateAnd(C, Inner));
          }
        }
        if (!Res)
          Res = B.CreateSelect(C, TV, FV);
      } else if (auto *TC = llvm::dyn_cast<llvm::ConstantInt>(TV); TC && TC->isOne()) {
        Res = B.CreateOr(C, FV);
      } else {
        auto *TNot = llvm::dyn_cast<llvm::BinaryOperator>(TV);
        auto *FNot = llvm::dyn_cast<llvm::BinaryOperator>(FV);
        if (TNot && FNot &&
            TNot->getOpcode() == llvm::Instruction::Xor &&
            FNot->getOpcode() == llvm::Instruction::Xor) {
          auto *TOne = llvm::dyn_cast<llvm::ConstantInt>(TNot->getOperand(1));
          auto *FOne = llvm::dyn_cast<llvm::ConstantInt>(FNot->getOperand(1));
          if (TOne && TOne->isOne() && FOne && FOne->isOne()) {
            llvm::Value *TX = TNot->getOperand(0);
            llvm::Value *FX = FNot->getOperand(0);
            TNot->eraseFromParent();
            FNot->eraseFromParent();
            Res = B.CreateNot(B.CreateSelect(C, TX, FX));
          }
        }
        if (!Res)
          Res = B.CreateSelect(C, TV, FV);
      }
      IC->replaceAllUsesWith(Res);
      IC->eraseFromParent();
      if (Xor && Xor->use_empty()) Xor->eraseFromParent();
      if (SI->use_empty()) SI->eraseFromParent();
      changed = true;
    }
  }
  changed |= fold_branch_demorgan_pre(F);
  changed |= fold_forward_demorgan_pre(F);
  changed |= fold_phi_bitcast_f2i_pre(F);
  changed |= fold_icmp_of_const_triangle_phi(F);
  changed |= fold_select_bitcast_binop_equiv_pre(F);
  changed |= fold_select_value_equiv_binop(F);
  changed |= fold_const_phi_icmp_select(F);
  changed |= fold_dominating_cond_const_phi(F);
  changed |= fold_xor_select_into_phi(F);
  changed |= fold_logical_or_not_select(F);
  /* Before fold_select_arm_binop_equivalence rewrites arm operands, check
   * `fmul (bitcast (select L)), (bitcast (select R))` where L does NOT fold
   * on first visit (non-bitcast arm) while R DOES fold (both arms bitcast/const):
   * L stays BitCastInst (complexity 2) while R becomes SelectInst (3), so swap. */
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(BO->getOperand(0));
      auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(BO->getOperand(1));
      if (!LBC || !RBC)
        continue;
      auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0));
      auto *RSel = llvm::dyn_cast<llvm::SelectInst>(RBC->getOperand(0));
      if (!LSel || !RSel || !LSel->hasOneUse() || !RSel->hasOneUse())
        continue;
      if (BO->hasOneUse()) {
        if (auto *UseSel = llvm::dyn_cast<llvm::SelectInst>(*BO->user_begin())) {
          if (UseSel->getCondition() == LSel->getCondition() &&
              UseSel->getCondition() == RSel->getCondition())
            continue;
        }
      }
      llvm::Type *DestTy = LBC->getDestTy();
      bool l_folds = (llvm::isa<llvm::Constant>(LSel->getTrueValue()) ||
                      is_bitcast_or_bitcast_select(LSel->getTrueValue(), DestTy, 0, LBC)) &&
                     (llvm::isa<llvm::Constant>(LSel->getFalseValue()) ||
                      is_bitcast_or_bitcast_select(LSel->getFalseValue(), DestTy, 0, LBC));
      bool r_folds = (llvm::isa<llvm::Constant>(RSel->getTrueValue()) ||
                      is_bitcast_or_bitcast_select(RSel->getTrueValue(), DestTy, 0, RBC)) &&
                     (llvm::isa<llvm::Constant>(RSel->getFalseValue()) ||
                      is_bitcast_or_bitcast_select(RSel->getFalseValue(), DestTy, 0, RBC));
      if (!l_folds && r_folds) {
        BO->swapOperands();
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::visitSelectInst -> foldSelectIntoPhi:
   * In a 2-predecessor triangle merge M (PredBB -> br Cond, MidBB, M; MidBB -> br M),
   * a multi-use select on Cond (or !Cond) whose arms are defined outside M and MidBB
   * folds into a PHINode at the start of M before select-arm binop equivalence runs. */
  for (auto &BB : F) {
    if (BB.empty() || !llvm::isa<llvm::PHINode>(&*BB.begin()))
      continue;
    llvm::BasicBlock *P0 = nullptr, *P1 = nullptr;
    unsigned np = 0;
    for (llvm::BasicBlock *P : llvm::predecessors(&BB)) {
      if (np == 0) P0 = P;
      else if (np == 1) P1 = P;
      ++np;
    }
    if (np != 2 || !P0 || !P1)
      continue;
    llvm::BasicBlock *MidBB = nullptr, *PredBB = nullptr;
    if (P0->getSinglePredecessor() == P1 && &*P0->begin() == P0->getTerminator()) {
      MidBB = P0; PredBB = P1;
    } else if (P1->getSinglePredecessor() == P0 && &*P1->begin() == P1->getTerminator()) {
      MidBB = P1; PredBB = P0;
    } else {
      continue;
    }
    auto *BI = llvm::dyn_cast<llvm::BranchInst>(PredBB->getTerminator());
    if (!BI || !BI->isConditional())
      continue;
    llvm::BasicBlock *TrueEdge = nullptr;
    if (BI->getSuccessor(0) == MidBB && BI->getSuccessor(1) == &BB) {
      TrueEdge = MidBB;
    } else if (BI->getSuccessor(1) == MidBB && BI->getSuccessor(0) == &BB) {
      TrueEdge = PredBB;
    } else {
      continue;
    }
    llvm::Value *BrCond = BI->getCondition();
    /* Preserve incoming edge order of any existing PHI in BB (else PredBB, MidBB). */
    llvm::BasicBlock *FirstEdge = PredBB, *SecondEdge = MidBB;
    if (auto *FirstPN = llvm::dyn_cast<llvm::PHINode>(&*BB.begin());
        FirstPN && FirstPN->getNumIncomingValues() == 2) {
      FirstEdge = FirstPN->getIncomingBlock(0);
      SecondEdge = FirstPN->getIncomingBlock(1);
    }
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->hasOneUse())
        continue;
      llvm::Value *Cond = SI->getCondition();
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      bool matched = false;
      if (Cond == BrCond) {
        matched = true;
      } else if (llvm::Value *NotC = match_not_i1(Cond); NotC == BrCond) {
        std::swap(TV, FV);
        matched = true;
      }
      if (!matched)
        continue;
      auto outside_m = [&](llvm::Value *V) {
        auto *Inst = llvm::dyn_cast<llvm::Instruction>(V);
        return !Inst || (Inst->getParent() != &BB && Inst->getParent() != MidBB);
      };
      if (!outside_m(TV) || !outside_m(FV))
        continue;
      auto *NewPN = llvm::PHINode::Create(SI->getType(), 2, "", &*BB.begin());
      NewPN->addIncoming(FirstEdge == TrueEdge ? TV : FV, FirstEdge);
      NewPN->addIncoming(SecondEdge == TrueEdge ? TV : FV, SecondEdge);
      SI->replaceAllUsesWith(NewPN);
      SI->eraseFromParent();
      changed = true;
    }
  }
  changed |= fold_select_arm_binop_equivalence(F);
  /* Before simplify_complementary_selects drops a second use of LSel, check
   * `fmul (bitcast (multi-use select)), (bitcast (single-use select))`: in
   * LLVM 15 forward order, LBC stays BitCastInst (complexity 2) while RBC folds
   * into SelectInst (complexity 3), so SimplifyAssociativeOrCommutative swaps. */
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(BO->getOperand(0));
      if (!LBC)
        continue;
      auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0));
      if (!LSel)
        continue;
      auto arm_is_same_block_phi = [&](llvm::Value *V) {
        auto *PN = llvm::dyn_cast<llvm::PHINode>(V);
        return PN && PN->getParent() == LSel->getParent();
      };
      bool lsel_defers_fold =
          !LSel->hasOneUse() ||
          (LBC->getParent() != LSel->getParent() &&
           !is_foldable_triangle_phi_select(LSel) &&
           !llvm::isa<llvm::BitCastInst>(LSel->getTrueValue()) &&
           !llvm::isa<llvm::Constant>(LSel->getTrueValue()) &&
           !llvm::isa<llvm::BitCastInst>(LSel->getFalseValue()) &&
           !llvm::isa<llvm::Constant>(LSel->getFalseValue()) &&
           !arm_is_same_block_phi(LSel->getTrueValue()) &&
           !arm_is_same_block_phi(LSel->getFalseValue()));
      if (!lsel_defers_fold)
        continue;
      /* If BO feeds `select C, (bitcast BO), LSel` with the same condition as LSel,
       * simplify_complementary_selects + select-arm equivalence replaces LSel with
       * its true-arm value (fmul, complexity 3) before visitFMul commutes against CallInst. */
      if (BO->hasOneUse() && !llvm::isa<llvm::BitCastInst>(BO->getOperand(1))) {
        if (auto *BOBC = llvm::dyn_cast<llvm::BitCastInst>(*BO->user_begin());
            BOBC && BOBC->hasOneUse()) {
          if (auto *OuterS = llvm::dyn_cast<llvm::SelectInst>(*BOBC->user_begin());
              OuterS && OuterS->getCondition() == LSel->getCondition()) {
            continue;
          }
        }
      }
      if (llvm::isa<llvm::BitCastInst>(LSel->getTrueValue()) &&
          llvm::isa<llvm::BitCastInst>(LSel->getFalseValue()))
        continue;
      /* Complementary-select identity: `select !C, X, (select C, X, Y) -> X`
       * (and symmetric forms) simplifies LSel to X before BO is visited; if X
       * is a BitCastInst from LBC's DestTy, LBC cancels to X's source value. */
      {
        auto is_inv_cond = [](llvm::Value *A, llvm::Value *B) -> bool {
          return match_not_i1(A) == B || match_not_i1(B) == A;
        };
        llvm::Value *SimpVal = nullptr;
        llvm::Value *LC = LSel->getCondition();
        llvm::Value *LT = LSel->getTrueValue();
        llvm::Value *LF = LSel->getFalseValue();
        if (auto *FS = llvm::dyn_cast<llvm::SelectInst>(LF);
            FS && is_inv_cond(LC, FS->getCondition()) && FS->getTrueValue() == LT) {
          SimpVal = LT;
        } else if (auto *TS = llvm::dyn_cast<llvm::SelectInst>(LT);
                   TS && is_inv_cond(LC, TS->getCondition()) && TS->getFalseValue() == LF) {
          SimpVal = LF;
        }
        if (auto *SBC = llvm::dyn_cast_or_null<llvm::BitCastInst>(SimpVal);
            SBC && SBC->getSrcTy() == LBC->getDestTy()) {
          continue;
        }
      }
      llvm::Value *Op1 = BO->getOperand(1);
      if (auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(Op1)) {
        auto *RSel = llvm::dyn_cast<llvm::SelectInst>(RBC->getOperand(0));
        if (RSel && RSel->hasOneUse()) {
          llvm::Type *DestTy = LBC->getDestTy();
          if (is_bitcast_or_bitcast_select(RSel->getTrueValue(), DestTy) ||
              is_bitcast_or_bitcast_select(RSel->getFalseValue(), DestTy)) {
            BO->swapOperands();
            changed = true;
          }
        }
      } else if (llvm::isa<llvm::CallInst>(Op1) ||
                 llvm::isa<llvm::BinaryOperator>(Op1) ||
                 llvm::isa<llvm::SelectInst>(Op1) ||
                 llvm::isa<llvm::PHINode>(Op1) ||
                 llvm::isa<llvm::ExtractElementInst>(Op1)) {
        BO->swapOperands();
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::foldSelectOfSelect (true-arm with pre-existing m_Not cond):
   * select (xor C1, true), (select C2, X, Y), Y -> select (and C2, (xor C1, true)), X, Y
   * Must run before simplify_complementary_selects flips the outer select on m_Not. */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Value *OuterC = SI->getCondition();
      llvm::Value *InnerBase = nullptr;
      if (!llvm::PatternMatch::match(OuterC, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(InnerBase))))
        continue;
      auto *TSI = llvm::dyn_cast<llvm::SelectInst>(SI->getTrueValue());
      if (TSI && TSI->hasOneUse() && TSI->getFalseValue() == SI->getFalseValue() &&
          TSI->getCondition() != OuterC && TSI->getCondition() != InnerBase) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *NewCond = B.CreateAnd(TSI->getCondition(), OuterC);
        SI->setCondition(NewCond);
        SI->setTrueValue(TSI->getTrueValue());
        TSI->eraseFromParent();
        changed = true;
      }
    }
  }
  /* Forward-RPO InstCombinerImpl::visitBitCast -> foldOpIntoSelect (float -> i32):
   * Fold `bitcast float (select i1 C, float 0.0, float X) to i32` (single-use select,
   * C not fcmp) BEFORE multi-use BitCastInst foldSelectOpOp sees the outer select (`04f1c28a`). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&*It++);
      if (!BC || !BC->getSrcTy()->isFloatTy() || !BC->getDestTy()->isIntegerTy(32))
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
      if (!SI || !SI->hasOneUse() || SI->getParent() != &BB)
        continue;
      bool used_by_select = false;
      for (llvm::User *U : BC->users()) {
        if (llvm::isa<llvm::SelectInst>(U)) {
          used_by_select = true;
          break;
        }
      }
      if (!used_by_select)
        continue;
      if (!llvm::isa<llvm::ICmpInst>(SI->getCondition()))
        continue;
      auto *CT = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
      auto *CF = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
      bool t_zero = CT && CT->isZero() && !CT->isNegative();
      bool f_zero = CF && CF->isZero() && !CF->isNegative();
      if (t_zero == f_zero)
        continue;
      llvm::Value *Other = t_zero ? SI->getFalseValue() : SI->getTrueValue();
      if (llvm::isa<llvm::Constant>(Other) || llvm::isa<llvm::BitCastInst>(Other))
        continue;
      llvm::IRBuilder<> B(BC);
      llvm::Value *OtherBC = B.CreateBitCast(Other, BC->getDestTy());
      llvm::Value *ZeroI32 = llvm::ConstantInt::get(BC->getDestTy(), 0);
      llvm::Value *NewSel = B.CreateSelect(
          SI->getCondition(), t_zero ? ZeroI32 : OtherBC, f_zero ? ZeroI32 : OtherBC);
      BC->replaceAllUsesWith(NewSel);
      BC->eraseFromParent();
      SI->eraseFromParent();
      changed = true;
    }
  }
  /* Forward-RPO phase ordering: before simplify_complementary_selects substitutes
   * an inner select's arm into a later same-condition select (which would bump
   * the arm's bitcast use count from 1 to >=2), fold multi-use
   * `select C, (bitcast SrcTy A to DstTy), (bitcast SrcTy B to DstTy)` when
   * BOTH bitcast arms currently have a single use (matching LLVM 15
   * InstCombinerImpl::foldSelectOpOp visiting the earlier select first). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty())
        continue;
      bool is_single_use_same_cond_sel_arm = false;
      bool is_single_use_cross_bb_bc_user = false;
      if (SI->hasOneUse()) {
        llvm::User *OnlyU = *SI->user_begin();
        if (auto *Outer = llvm::dyn_cast<llvm::SelectInst>(OnlyU);
            Outer && Outer->getCondition() == SI->getCondition() &&
            SI->getType()->isIntegerTy(32)) {
          llvm::Value *Other =
              (Outer->getTrueValue() == SI) ? Outer->getFalseValue() : Outer->getTrueValue();
          if (!llvm::isa<llvm::BitCastInst>(Other) && !llvm::isa<llvm::Constant>(Other) &&
              !llvm::isa<llvm::SelectInst>(Other)) {
            is_single_use_same_cond_sel_arm = true;
          }
        } else if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(OnlyU);
                   UBC && UBC->getParent() != &BB &&
                   UBC->getParent()->getUniquePredecessor() != &BB) {
          /* InstCombinerImpl::run (0x2267fa0): TryToSinkInstruction cannot sink
           * SI into UBC's multi-pred block, so visitSelectInst -> foldSelectOpOp
           * runs in BB before UBC is visited (`5eda9d794bccae69`) — provided
           * BOTH bitcast arms are single-use by the time InstCombine reaches SI. */
          is_single_use_cross_bb_bc_user = true;
        }
        if (!is_single_use_same_cond_sel_arm && !is_single_use_cross_bb_bc_user)
          continue;
      }
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (!BC1 || !BC2 || BC1->getSrcTy() != BC2->getSrcTy())
        continue;
      if (is_single_use_same_cond_sel_arm) {
        if (!BC1->hasOneUse() && !BC2->hasOneUse())
          continue;
      } else if (is_single_use_cross_bb_bc_user) {
        /* LLVM 14 foldSelectOpOp requires BOTH bitcast arms to have one use at
         * SI. Check whether any extra user of BC1/BC2 is an earlier same-BB
         * bitcast(select(bc, bc)) that visitBitCast already eliminated before
         * reaching SI's block (e.g. `%519`/`%520` before `%1004` in 5eda9d79). */
        auto is_eff_one_use_at_si = [&](llvm::BitCastInst *BC) -> bool {
          if (BC->hasOneUse())
            return true;
          for (llvm::User *U : BC->users()) {
            if (U == SI)
              continue;
            auto *OSel = llvm::dyn_cast<llvm::SelectInst>(U);
            if (!OSel || !OSel->hasOneUse())
              return false;
            auto *OBC = llvm::dyn_cast<llvm::BitCastInst>(*OSel->user_begin());
            if (!OBC || OBC->getDestTy() != BC->getSrcTy() ||
                OBC->getParent() != OSel->getParent())
              return false;
            if (OSel->getParent() == &BB && !OBC->comesBefore(SI))
              return false;
            if (OSel->getParent() != &BB) {
              /* Verify OSel's block appears before BB in function order. */
              bool seen_osel = false;
              for (auto &B : F) {
                if (&B == OSel->getParent()) { seen_osel = true; break; }
                if (&B == &BB) break;
              }
              if (!seen_osel)
                return false;
            }
          }
          return true;
        };
        if (!is_eff_one_use_at_si(BC1) || !is_eff_one_use_at_si(BC2))
          continue;
      } else if (!BC1->hasOneUse() || !BC2->hasOneUse()) {
        continue;
      }
      /* Skip if SI feeds a PHINode (handled by foldIntegerTypedPHI web closure). */
      bool used_by_phi = false;
      for (llvm::User *U : SI->users()) {
        if (llvm::isa<llvm::PHINode>(U)) {
          used_by_phi = true;
          break;
        }
      }
      if (used_by_phi)
        continue;
      auto hides_earlier_phi_bc = [&](llvm::Value *InnerV, bool is_true_arm) -> bool {
        auto *InSel = llvm::dyn_cast<llvm::SelectInst>(InnerV);
        if (!InSel || !InSel->hasOneUse())
          return false;
        llvm::Value *IC = InSel->getCondition();
        llvm::Value *SC = SI->getCondition();
        llvm::Value *Discarded = nullptr;
        if (IC == SC) {
          Discarded = is_true_arm ? InSel->getFalseValue() : InSel->getTrueValue();
        } else if (match_not_i1(IC) == SC || match_not_i1(SC) == IC) {
          Discarded = is_true_arm ? InSel->getTrueValue() : InSel->getFalseValue();
        } else {
          return false;
        }
        auto *DBC = llvm::dyn_cast<llvm::BitCastInst>(Discarded);
        return DBC && llvm::isa<llvm::PHINode>(DBC->getOperand(0));
      };
      if (hides_earlier_phi_bc(BC1->getOperand(0), true) ||
          hides_earlier_phi_bc(BC2->getOperand(0), false))
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(
          SI->getCondition(), BC1->getOperand(0), BC2->getOperand(0), "", SI);
      auto *NewBC = new llvm::BitCastInst(NewSel, SI->getType(), "", SI);
      SI->replaceAllUsesWith(NewBC);
      SI->eraseFromParent();
      if (BC1->use_empty()) BC1->eraseFromParent();
      if (BC2->use_empty()) BC2->eraseFromParent();
      changed = true;
    }
  }
  /* InstCombinerImpl::foldSelectOfSelect (before simplify_complementary_selects):
   * select C, (select C2, B, A), B -> select (and C, !C2), A, B
   * when Inner has one use and C2 is freely invertible (e.g. single-use icmp ne (xor X, -1), 0). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Outer = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!Outer)
        continue;
      llvm::Value *C = Outer->getCondition();
      llvm::Value *B = Outer->getFalseValue();
      auto *Inner = llvm::dyn_cast<llvm::SelectInst>(Outer->getTrueValue());
      if (!Inner || !Inner->hasOneUse() || Inner->getCondition() == C || Inner->getTrueValue() != B)
        continue;
      llvm::Value *C2 = Inner->getCondition();
      /* First fold `icmp eq/ne (xor X, -1), 0` -> `icmp eq/ne X, -1` if single-use */
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(C2);
          IC && IC->hasOneUse() && IC->isEquality()) {
        if (auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
            Zero && Zero->isZero()) {
          if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
              Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->hasOneUse()) {
            if (auto *M1 = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
                M1 && M1->isMinusOne()) {
              IC->setOperand(0, Xor->getOperand(0));
              IC->setOperand(1, M1);
              Xor->eraseFromParent();
            }
          }
        }
      }
      if (can_freely_invert(C2)) {
        llvm::Value *NotC2 = do_freely_invert(C2);
        llvm::IRBuilder<> Bld(Outer);
        llvm::Value *NewCond = Bld.CreateAnd(C, NotC2);
        Outer->setCondition(NewCond);
        Outer->setTrueValue(Inner->getFalseValue());
        Outer->setFalseValue(B);
        Outer->copyFastMathFlags(llvm::FastMathFlags());
        Inner->eraseFromParent();
        changed = true;
      }
    }
  }
  /* LLVM 15 InstCombinerImpl::foldNot on `xor i1 (multi-use and/or Cmp1, Cmp2), true`
   * where both Cmp1 and Cmp2 are single-use CmpInsts and all users of the xor are
   * freely invertible (SelectInst/BranchInst condition): emit a cloned and/or at the
   * xor and invert its users (e2254540652b). */
  {
    llvm::SmallVector<llvm::BinaryOperator *, 8> not_work;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (!Xor || Xor->getOpcode() != llvm::Instruction::Xor ||
            !Xor->getType()->isIntegerTy(1) || Xor->use_empty())
          continue;
        auto *CTrue = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
        if (!CTrue || !CTrue->isOne())
          continue;
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Xor->getOperand(0));
        if (!BO || (BO->getOpcode() != llvm::Instruction::And &&
                    BO->getOpcode() != llvm::Instruction::Or) ||
            BO->hasOneUse())
          continue;
        unsigned live_bo_uses = 0;
        for (llvm::User *BU : BO->users()) {
          if (auto *BUI = llvm::dyn_cast<llvm::Instruction>(BU);
              !BUI || !BUI->use_empty() || BUI->isTerminator() ||
              BUI->mayHaveSideEffects())
            ++live_bo_uses;
        }
        if (live_bo_uses <= 1)
          continue;
        auto unwrap_cmp_or_not = [](llvm::Value *V) -> llvm::Instruction * {
          if (auto *C = llvm::dyn_cast<llvm::CmpInst>(V))
            return C;
          if (llvm::Value *Inner = match_not_i1(V);
              Inner && llvm::isa<llvm::CmpInst>(Inner))
            return llvm::cast<llvm::Instruction>(V);
          return nullptr;
        };
        auto *C1 = unwrap_cmp_or_not(BO->getOperand(0));
        auto *C2 = unwrap_cmp_or_not(BO->getOperand(1));
        if (!C1 || !C2 || !C1->hasOneUse() || !C2->hasOneUse())
          continue;
        bool all_inv = true;
        for (llvm::User *U : Xor->users()) {
          if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U)) {
            if (SI->getCondition() != Xor || SI->getTrueValue() == Xor ||
                SI->getFalseValue() == Xor) {
              all_inv = false;
              break;
            }
          } else if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(U)) {
            if (!BI->isConditional() || BI->getCondition() != Xor) {
              all_inv = false;
              break;
            }
          } else {
            all_inv = false;
            break;
          }
        }
        if (all_inv)
          not_work.push_back(Xor);
      }
    }
    for (auto *Xor : not_work) {
      auto *BO = llvm::cast<llvm::BinaryOperator>(Xor->getOperand(0));
      llvm::IRBuilder<> Bld(Xor);
      llvm::Value *Clone = Bld.CreateBinOp(BO->getOpcode(), BO->getOperand(0),
                                           BO->getOperand(1));
      llvm::SmallVector<llvm::User *, 8> users(Xor->user_begin(), Xor->user_end());
      for (llvm::User *U : users) {
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U)) {
          SI->setCondition(Clone);
          SI->swapValues();
        } else if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(U)) {
          BI->setCondition(Clone);
          BI->swapSuccessors();
        }
      }
      Xor->eraseFromParent();
      changed = true;
    }
  }
  /* Record SelectInsts that had >1 use before simplify_complementary_selects so
   * later worklist-order checks know their BitCast user was visited while multi-use. */
  llvm::SmallPtrSet<llvm::SelectInst *, 16> multi_use_before_comp_sel;
  llvm::SmallPtrSet<llvm::LoadInst *, 16> multi_use_load_before_comp_sel;
  for (auto &BB : F)
    for (auto &I : BB) {
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
          SI && !SI->hasOneUse() && !SI->use_empty())
        multi_use_before_comp_sel.insert(SI);
      if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I);
          LI && !LI->hasOneUse() && !LI->use_empty())
        multi_use_load_before_comp_sel.insert(LI);
    }
  /* Run fold_fneg_of_fmul_native + fma(fneg(A), fneg(B), C) -> fma(A, B, C)
   * BEFORE simplify_complementary_selects so multi-use fmuls whose other use
   * is a bitcast killed by simplify_complementary_selects are not prematurely
   * folded as single-use (matching forward-RPO visitFNeg before visitSelect). */
  if (fold_fneg_of_fmul_native(F))
    changed = true;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
      if (!II || II->getIntrinsicID() != llvm::Intrinsic::fma)
        continue;
      auto *NA = llvm::dyn_cast<llvm::UnaryOperator>(II->getArgOperand(0));
      auto *NB = llvm::dyn_cast<llvm::UnaryOperator>(II->getArgOperand(1));
      if (NA && NA->getOpcode() == llvm::Instruction::FNeg &&
          NB && NB->getOpcode() == llvm::Instruction::FNeg) {
        II->setArgOperand(0, NA->getOperand(0));
        II->setArgOperand(1, NB->getOperand(0));
        changed = true;
      }
    }
  }
    /* Forward-RPO select-value-equivalence for `select C, (1-use BO), ConstFP`:
   * If an operand of BO is `bitcast(1-use select C, bitcast(InnerBO), Other)`
   * where InnerBO uses `bitcast(InnerSel)` with InnerSel in multi_use_before_comp_sel,
   * in LLVM forward RPO InnerSel is still multi-use when the middle select is visited,
   * so the middle select is eliminated by the outer select without folding InnerBO. */
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *OuterSel = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!OuterSel || !OuterSel->getType()->isFloatingPointTy())
        continue;
      llvm::Value *C = OuterSel->getCondition();
      for (int arm = 0; arm < 2; ++arm) {
        llvm::Value *OtherArm = arm == 0 ? OuterSel->getFalseValue() : OuterSel->getTrueValue();
        if (!llvm::isa<llvm::ConstantFP>(OtherArm))
          continue;
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(
            arm == 0 ? OuterSel->getTrueValue() : OuterSel->getFalseValue());
        if (!BO || !BO->hasOneUse() || BO->getParent() != &BB)
          continue;
        for (unsigned oi = 0; oi < 2; ++oi) {
          auto *OpBC = llvm::dyn_cast<llvm::BitCastInst>(BO->getOperand(oi));
          if (!OpBC || !OpBC->hasOneUse())
            continue;
          auto *MidSel = llvm::dyn_cast<llvm::SelectInst>(OpBC->getOperand(0));
          if (!MidSel || !MidSel->hasOneUse() || MidSel->getCondition() != C)
            continue;
          auto *ArmBC = llvm::dyn_cast<llvm::BitCastInst>(
              arm == 0 ? MidSel->getTrueValue() : MidSel->getFalseValue());
          if (!ArmBC || !ArmBC->hasOneUse() || ArmBC->getSrcTy() != OpBC->getDestTy())
            continue;
          auto *InnerBO = llvm::dyn_cast<llvm::BinaryOperator>(ArmBC->getOperand(0));
          if (!InnerBO || !InnerBO->hasOneUse())
            continue;
          bool uses_multiuse_sel = false;
          for (unsigned ioi = 0; ioi < 2; ++ioi) {
            if (auto *IBC = llvm::dyn_cast<llvm::BitCastInst>(InnerBO->getOperand(ioi))) {
              auto is_bc_or_all_bc_phi = [&](auto &self, llvm::Value *Arm, unsigned depth) -> bool {
                if (auto *ABC = llvm::dyn_cast<llvm::BitCastInst>(Arm))
                  return depth == 0 || !multi_use_bc_before_pre.count(ABC);
                if (depth < 2) {
                  if (auto *PN = llvm::dyn_cast<llvm::PHINode>(Arm);
                      PN && PN->hasOneUse() && PN->getNumIncomingValues() > 0) {
                    for (unsigned pi = 0, pe = PN->getNumIncomingValues(); pi != pe; ++pi) {
                      if (!self(self, PN->getIncomingValue(pi), depth + 1))
                        return false;
                    }
                    return true;
                  }
                }
                return false;
              };
              if (auto *ISel = llvm::dyn_cast<llvm::SelectInst>(IBC->getOperand(0));
                  ISel && ISel->getCondition() == C &&
                      !(is_bc_or_all_bc_phi(is_bc_or_all_bc_phi, ISel->getTrueValue(), 0) &&
                        is_bc_or_all_bc_phi(is_bc_or_all_bc_phi, ISel->getFalseValue(), 0)) &&
                      (multi_use_before_comp_sel.count(ISel) ||
                       multi_use_sel_before_pre.count(ISel))) {
                uses_multiuse_sel = true;
                break;
              }
            }
          }
          if (!uses_multiuse_sel)
            continue;
          BO->setOperand(oi, InnerBO);
          OpBC->eraseFromParent();
          MidSel->eraseFromParent();
          ArmBC->eraseFromParent();
          changed = true;
        }
      }
    }
  }
  /* Snapshot instructions that already had a single user in a unique-pred
   * successor BEFORE simplify_complementary_selects drops any extra uses. */
  llvm::SmallPtrSet<llvm::Instruction *, 32> pre_single_use_to_succ;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (I.hasOneUse()) {
        if (auto *UI = llvm::dyn_cast<llvm::Instruction>(*I.user_begin())) {
          if (UI->getParent() != &BB &&
              UI->getParent()->getUniquePredecessor() == &BB) {
            pre_single_use_to_succ.insert(&I);
          }
        }
      }
    }
  }
  llvm::SmallPtrSet<const llvm::SelectInst *, 32> comp_rewritten_selects;
  changed |= simplify_complementary_selects(F, &comp_rewritten_selects);
  /* Mirror InstCombinerImpl::run (0x2267fa0) TryToSinkInstruction when
   * simplify_complementary_selects drops an extra use of a BitCastInst `BC` in
   * `SrcBB`, leaving its sole user as an inverse BitCastInst `UBC` in a
   * unique-predecessor successor `DestBB` (`c14e66d3aed81860`). Sinking `BC`
   * and its single-use operand chain into `DestBB` before `bitcast(bitcast)`
   * cancels `UBC` matches LLVM 14's LIFO worklist order. */
  if (!comp_rewritten_selects.empty()) {
    auto is_legal_to_sink = [](llvm::Instruction *I, llvm::BasicBlock *DestBB) -> bool {
      if (!I || llvm::isa<llvm::PHINode>(I) || llvm::isa<llvm::AllocaInst>(I) ||
          I->isTerminator() || I->mayThrow() || !I->willReturn() ||
          I->mayWriteToMemory())
        return false;
      if (auto *CB = llvm::dyn_cast<llvm::CallBase>(I)) {
        if (CB->isConvergent())
          return false;
      }
      llvm::BasicBlock *SrcBB = I->getParent();
      if (DestBB->getUniquePredecessor() != SrcBB)
        return false;
      if (I->mayReadFromMemory()) {
        for (auto It = std::next(I->getIterator()); It != SrcBB->end(); ++It) {
          if (It->mayWriteToMemory())
            return false;
        }
      }
      return true;
    };
    auto sink_lifo_chain = [&](llvm::Instruction *Root, llvm::BasicBlock *DestBB) -> bool {
      bool did_sink = false;
      llvm::SmallVector<llvm::Instruction *, 16> WL;
      WL.push_back(Root);
      while (!WL.empty()) {
        llvm::Instruction *Cur = WL.pop_back_val();
        if (!Cur || Cur->getParent() == DestBB || !Cur->hasOneUse())
          continue;
        auto *UI = llvm::dyn_cast<llvm::Instruction>(*Cur->user_begin());
        if (!UI || UI->getParent() != DestBB)
          continue;
        if (!is_legal_to_sink(Cur, DestBB))
          continue;
        Cur->moveBefore(&*DestBB->getFirstInsertionPt());
        did_sink = true;
        for (llvm::Use &Op : Cur->operands()) {
          if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(Op.get())) {
            if (OpI->getParent() != DestBB)
              WL.push_back(OpI);
          }
        }
      }
      return did_sink;
    };
    llvm::SmallVector<std::pair<llvm::BitCastInst *, llvm::BasicBlock *>, 8> NewlySingleBCs;
    llvm::SmallPtrSet<llvm::BasicBlock *, 8> AffectedDestBBs;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
        if (!BC || !BC->hasOneUse() || pre_single_use_to_succ.count(BC))
          continue;
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(*BC->user_begin());
        if (!UBC || UBC->getParent() == &BB ||
            UBC->getParent()->getUniquePredecessor() != &BB ||
            UBC->getDestTy() != BC->getSrcTy())
          continue;
        NewlySingleBCs.push_back({BC, UBC->getParent()});
        AffectedDestBBs.insert(UBC->getParent());
      }
    }
    if (!NewlySingleBCs.empty()) {
      /* First sink any pre-existing single-use chains into AffectedDestBBs in
       * forward order (they were sunk during SrcBB's initial visit before the
       * later block dropped the extra use of NewlySingleBCs). */
      for (auto &BB : F) {
        llvm::SmallVector<std::pair<llvm::Instruction *, llvm::BasicBlock *>, 8> PreRoots;
        for (auto &I : BB) {
          if (!pre_single_use_to_succ.count(&I) || !I.hasOneUse())
            continue;
          if (auto *UI = llvm::dyn_cast<llvm::Instruction>(*I.user_begin())) {
            if (AffectedDestBBs.count(UI->getParent()) &&
                UI->getParent()->getUniquePredecessor() == &BB) {
              PreRoots.push_back({&I, UI->getParent()});
            }
          }
        }
        for (auto &P : PreRoots)
          changed |= sink_lifo_chain(P.first, P.second);
      }
      /* Now sink all newly single-use chains into AffectedDestBBs in forward
       * order (matching InstCombinerImpl::run's LIFO getFirstInsertionPt()
       * ordering when multiple earlier values become single-use). */
      for (auto &BB : F) {
        llvm::SmallVector<std::pair<llvm::Instruction *, llvm::BasicBlock *>, 8> NewRoots;
        for (auto &I : BB) {
          if (pre_single_use_to_succ.count(&I) || !I.hasOneUse())
            continue;
          if (auto *UI = llvm::dyn_cast<llvm::Instruction>(*I.user_begin())) {
            if (AffectedDestBBs.count(UI->getParent()) &&
                UI->getParent()->getUniquePredecessor() == &BB) {
              NewRoots.push_back({&I, UI->getParent()});
            }
          }
        }
        for (auto &P : NewRoots)
          changed |= sink_lifo_chain(P.first, P.second);
      }
    }
  }
  changed |= fold_bitcast_select_both_free(F);
  changed |= fold_multiuse_pow2_sext_abs(F);

  while (fold_fptrunc_fpext_into_select(F, /*do_trunc=*/true, /*do_ext=*/false))
    changed = true;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI)
        continue;
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
      if (!IC || !IC->hasOneUse())
        continue;
      auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!Zero || !Zero->isZero())
        continue;
      if (IC->getPredicate() == llvm::ICmpInst::ICMP_UGT ||
          IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
        /* Only canonicalize when TrueValue is a constant (matching LLVM 15
         * InstCombinerImpl::visitSelectInst canonicalize-ne-to-eq). */
        if (llvm::isa<llvm::Constant>(SI->getTrueValue()) &&
            !llvm::isa<llvm::Constant>(SI->getFalseValue())) {
          IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
          SI->swapValues();
          changed = true;
        }
      }
    }
  }
  if (fold_select_of_select_native(F))
    changed = true;
  std::unordered_map<const llvm::BasicBlock *, unsigned> bb_order;
  {
    unsigned idx = 0;
    for (const auto &BB : F)
      bb_order[&BB] = idx++;
  }
  auto precedes_in_func = [&](const llvm::Instruction *A,
                              const llvm::Instruction *B) -> bool {
    unsigned ia = bb_order[A->getParent()];
    unsigned ib = bb_order[B->getParent()];
    if (ia != ib)
      return ia < ib;
    return A->comesBefore(B);
  };
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || (BO->getOpcode() != llvm::Instruction::FMul &&
                  BO->getOpcode() != llvm::Instruction::FAdd))
        continue;
      llvm::Value *L = BO->getOperand(0);
      llvm::Value *R = BO->getOperand(1);
      auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(L);
      if (!LBC)
        continue;
      if (auto *LPhi = llvm::dyn_cast<llvm::PHINode>(LBC->getOperand(0))) {
        /* Mirror LLVM 15 InstCombinerImpl::foldOpIntoPhi for BitCastInst(PHI):
         * foldOpIntoPhi promotes a single-use PHI on first visit whenever at
         * least one incoming arm simplifies (Constant or reverse BitCast) and
         * at most one incoming arm is non-simplifying (or all non-simplifying
         * incoming predecessors have a single successor). Only when promotion
         * fails does LBC remain a BitCastInst (complexity 2) and commute past
         * a SelectInst or CallInst RHS (complexity 3). */
        llvm::Type *DestTy = LBC->getDestTy();
        unsigned num_simplifies = 0;
        unsigned num_bc_arms = 0;
        unsigned num_hard_non_simple = 0;
        unsigned num_non_simple = 0;
        bool has_hard_select_of_phi = false;
        bool has_multiuse_bc_select_arm = false;
        for (unsigned i = 0, e = LPhi->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *V = LPhi->getIncomingValue(i);
          llvm::BasicBlock *Pred = LPhi->getIncomingBlock(i);
          bool is_crit_edge = !(Pred && Pred->getTerminator() &&
                                Pred->getTerminator()->getNumSuccessors() == 1);
          if (is_crit_edge) {
            if (auto *SelV = llvm::dyn_cast<llvm::SelectInst>(V)) {
              auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(SelV->getTrueValue());
              auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(SelV->getFalseValue());
              auto used_by_sibling_phi = [&](llvm::Value *ArmV) {
                for (llvm::User *U : ArmV->users())
                  if (auto *PN = llvm::dyn_cast<llvm::PHINode>(U);
                      PN && PN != LPhi && PN->getParent() == LPhi->getParent())
                    return true;
                return false;
              };
              if (TBC && FBC &&
                  (used_by_sibling_phi(TBC) || used_by_sibling_phi(FBC))) {
                has_multiuse_bc_select_arm = true;
                ++num_non_simple;
                ++num_hard_non_simple;
                continue;
              }
            }
          }
          if (auto *VBC = llvm::dyn_cast<llvm::BitCastInst>(V);
              VBC && VBC->getParent() != LPhi->getParent()) {
            if (auto *VBS = llvm::dyn_cast<llvm::SelectInst>(VBC->getOperand(0));
                VBS && (llvm::isa<llvm::ConstantFP>(VBS->getTrueValue()) ||
                        llvm::isa<llvm::ConstantFP>(VBS->getFalseValue()))) {
              ++num_non_simple;
              if (is_crit_edge)
                ++num_hard_non_simple;
              continue;
            }
          }
          if (is_bitcast_or_bitcast_select(V, DestTy, 0, LBC)) {
            ++num_simplifies;
            ++num_bc_arms;
            continue;
          }
          if (llvm::isa<llvm::Constant>(V)) {
            ++num_simplifies;
            continue;
          }
          if (auto *VLI = llvm::dyn_cast<llvm::LoadInst>(V);
              VLI && VLI->hasOneUse() && !VLI->isAtomic() && !VLI->isVolatile()) {
            ++num_simplifies;
            continue;
          }
          ++num_non_simple;
          if (is_crit_edge) {
            ++num_hard_non_simple;
            if (auto *SelV = llvm::dyn_cast<llvm::SelectInst>(V)) {
              auto is_hard_phi = [&](llvm::Value *Arm) -> bool {
                auto *PN = llvm::dyn_cast<llvm::PHINode>(Arm);
                if (!PN) return false;
                if (!PN->hasOneUse()) return true;
                for (unsigned pi = 0, pe = PN->getNumIncomingValues(); pi != pe; ++pi) {
                  llvm::Value *PV = PN->getIncomingValue(pi);
                  if (llvm::isa<llvm::Constant>(PV)) continue;
                  if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(PV);
                      PBC && PBC->getSrcTy() == DestTy) continue;
                  return true;
                }
                return false;
              };
              if (is_hard_phi(SelV->getTrueValue()) ||
                  is_hard_phi(SelV->getFalseValue())) {
                has_hard_select_of_phi = true;
              }
            }
          }
        }
        /* Cross-block multi-use LPhi with a poison/const arm + 1 unconditional
         * non-const arm whose users are all BitCast(DestTy) or Select(bitcast, LPhi)
         * is already promoted by foldIntegerTypedPHI before LBC is visited. */
        bool promoted_by_earlier_select = false;
        if (num_simplifies > 0 && num_non_simple <= 1 && num_hard_non_simple == 0) {
          bool all_bc_or_bcsel = true;
          bool has_bcsel = false;
          for (llvm::User *U : LPhi->users()) {
            if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U)) {
              if (UBC->getDestTy() == DestTy)
                continue;
            } else if (auto *USel = llvm::dyn_cast<llvm::SelectInst>(U);
                       USel && USel->hasOneUse() &&
                       !(USel->getParent() == BO->getParent() &&
                         BO->comesBefore(USel)) &&
                       !multi_use_before_comp_sel.count(USel)) {
              auto *USelBC = llvm::dyn_cast<llvm::BitCastInst>(*USel->user_begin());
              if (USelBC && USelBC->getDestTy() == DestTy) {
                llvm::Value *Other = (USel->getTrueValue() == LPhi)
                                         ? USel->getFalseValue()
                                         : USel->getTrueValue();
                if (llvm::isa<llvm::Constant>(Other)) {
                  has_bcsel = true;
                  continue;
                }
                if (auto *OBC = llvm::dyn_cast<llvm::BitCastInst>(Other);
                    OBC && OBC->getSrcTy() == DestTy) {
                  has_bcsel = true;
                  continue;
                }
              }
            }
            all_bc_or_bcsel = false;
            break;
          }
          promoted_by_earlier_select = all_bc_or_bcsel && (LPhi->hasOneUse() || has_bcsel);
        }
        /* foldOpIntoPhi(LBC) handles single-use LPhi with any simplifying arm;
         * foldIntegerTypedPHI(LPhi) handles multi-use LPhi only when at least
         * one incoming arm is an actual BitCastInst (or promoted earlier).
         * A critical-edge select arm whose operand is an i32 PHINode or a
         * multi-use BitCastInst cannot simplify on first visit, so defer. */
        /* RE: optimizeBitCastFromPhi (0x022b8340 lines 996-1045) requires ALL users
         * of a multi-use LPhi to be BitCast(DestTy) (or web PHIs); if LPhi has any
         * other user (e.g. a SelectInst), LBC stays BitCastInst (complexity 2) on
         * first visit and swaps past complexity-3 RHS (Select/Call/Load). */
        /* RE: InstCombinerImpl::optimizeBitCastFromPhi (0x022b8340) collects
         * OldPhiNodes by walking BACKWARD through incoming values of LPhi, then
         * requires every user of every PHI in OldPhiNodes to be either a
         * BitCastInst(DestTy) or a PHINode ALREADY in OldPhiNodes. Any downstream
         * PHINode user not in OldPhiNodes causes optimizeBitCastFromPhi to fail. */
        auto bc_still_multi_use_at = [&](const llvm::BitCastInst *BC,
                                         const llvm::Instruction *At) -> bool {
          if (!multi_use_bc_before_pre.count(BC))
            return false;
          auto ItMax = bc_max_user_order_before_pre.find(BC);
          auto ItAt = orig_inst_order.find(At);
          if (ItMax == bc_max_user_order_before_pre.end() ||
              ItAt == orig_inst_order.end() ||
              ItMax->second > ItAt->second)
            return true;
          /* All original users of BC were at or before At. Check whether every
           * remaining user U != At is an earlier foldable select(bc, bc) that
           * InstCombine eliminates before reaching At in IR order. */
          for (const llvm::User *U : BC->users()) {
            if (U == At)
              continue;
            auto *OtherSel = llvm::dyn_cast<llvm::SelectInst>(U);
            if (!OtherSel)
              return true;
            auto ItOther = orig_inst_order.find(OtherSel);
            if (ItOther == orig_inst_order.end() || ItOther->second >= ItAt->second)
              return true;
            auto *OT = llvm::dyn_cast<llvm::BitCastInst>(OtherSel->getTrueValue());
            auto *OF = llvm::dyn_cast<llvm::BitCastInst>(OtherSel->getFalseValue());
            if (!OT || !OF || OT->getSrcTy() != DestTy || OF->getSrcTy() != DestTy)
              return true;
            bool other_folds =
                (OT != BC && OT->hasOneUse()) || (OF != BC && OF->hasOneUse());
            if (!other_folds)
              return true;
          }
          return false;
        };
                auto can_opt_bc_from_phi = [&](const llvm::PHINode *RootPhi) -> bool {
          std::unordered_set<const llvm::PHINode *> old_phis;
          std::vector<const llvm::PHINode *> phi_wl = {RootPhi};
          old_phis.insert(RootPhi);
          while (!phi_wl.empty()) {
            const llvm::PHINode *CurP = phi_wl.back();
            phi_wl.pop_back();
            for (unsigned pi = 0, pe = CurP->getNumIncomingValues(); pi != pe; ++pi) {
              if (auto *InP = llvm::dyn_cast<llvm::PHINode>(CurP->getIncomingValue(pi))) {
                if (old_phis.insert(InP).second)
                  phi_wl.push_back(InP);
              }
            }
          }
          for (const llvm::PHINode *CurP : old_phis) {
            for (unsigned pi = 0, pe = CurP->getNumIncomingValues(); pi != pe; ++pi) {
              llvm::Value *InV = CurP->getIncomingValue(pi);
              if (llvm::isa<llvm::PHINode>(InV) || llvm::isa<llvm::Constant>(InV))
                continue;
              if (auto *InBC = llvm::dyn_cast<llvm::BitCastInst>(InV);
                  InBC && InBC->getSrcTy() == DestTy) {
                if (auto *SrcPhi = llvm::dyn_cast<llvm::PHINode>(InBC->getOperand(0));
                    SrcPhi && SrcPhi->getParent() == InBC->getParent()) {
                  bool has_const_arm = false;
                  for (unsigned si = 0, se = SrcPhi->getNumIncomingValues(); si != se; ++si) {
                    if (llvm::isa<llvm::Constant>(SrcPhi->getIncomingValue(si))) {
                      has_const_arm = true;
                      break;
                    }
                  }
                  if (has_const_arm) {
                    for (const llvm::User *IU : InBC->users()) {
                      if (auto *IUPN = llvm::dyn_cast<llvm::PHINode>(IU)) {
                        if (!old_phis.count(IUPN))
                          return false;
                      } else if (auto *IUBC = llvm::dyn_cast<llvm::BitCastInst>(IU)) {
                        if (IUBC->getDestTy() != DestTy)
                          return false;
                      } else {
                        return false;
                      }
                    }
                  }
                }
                continue;
              }
              if (auto *InSel = llvm::dyn_cast<llvm::SelectInst>(InV)) {
                auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(InSel->getTrueValue());
                auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(InSel->getFalseValue());
                if (TBC && FBC && TBC->getSrcTy() == DestTy && FBC->getSrcTy() == DestTy &&
                    !bc_still_multi_use_at(TBC, InSel) &&
                    !bc_still_multi_use_at(FBC, InSel))
                  continue;
              }
              return false;
            }
            for (const llvm::User *U : CurP->users()) {
              if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U)) {
                if (UBC->getDestTy() != DestTy)
                  return false;
              } else if (auto *UPN = llvm::dyn_cast<llvm::PHINode>(U)) {
                if (!old_phis.count(UPN))
                  return false;
              } else {
                return false;
              }
            }
          }
          return true;
        };
        bool all_users_bc = true;
        if (!LPhi->hasOneUse()) {
          all_users_bc = can_opt_bc_from_phi(LPhi);
          /* Even if optimizeBitCastFromPhi(LBC) fails due to a downstream PHI
           * user, a downstream BitCast(DPhi) visited BEFORE BO will fold the
           * whole backward-reachable PHI web (including LPhi) before BO runs. */
          if (!all_users_bc) {
            std::unordered_set<const llvm::PHINode *> fwd_visited;
            std::vector<const llvm::PHINode *> fwd_wl = {LPhi};
            fwd_visited.insert(LPhi);
            while (!fwd_wl.empty() && !all_users_bc) {
              const llvm::PHINode *CurP = fwd_wl.back();
              fwd_wl.pop_back();
              for (const llvm::User *U : CurP->users()) {
                if (auto *DPhi = llvm::dyn_cast<llvm::PHINode>(U)) {
                  if (!fwd_visited.insert(DPhi).second)
                    continue;
                  fwd_wl.push_back(DPhi);
                  for (const llvm::User *DU : DPhi->users()) {
                    if (auto *DBC = llvm::dyn_cast<llvm::BitCastInst>(DU);
                        DBC && DBC->getDestTy() == DestTy &&
                        precedes_in_func(DBC, BO) &&
                        can_opt_bc_from_phi(DPhi)) {
                      all_users_bc = true;
                      break;
                    }
                  }
                  if (all_users_bc)
                    break;
                }
              }
            }
          }
        }
        bool r_is_call_or_load = llvm::isa<llvm::CallInst>(R) || llvm::isa<llvm::LoadInst>(R);
        if (!r_is_call_or_load) {
          if (auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(R)) {
            if (auto *RLI = llvm::dyn_cast<llvm::LoadInst>(RBC->getOperand(0));
                RLI && RLI->hasOneUse() && !RLI->isAtomic() && !RLI->isVolatile()) {
              r_is_call_or_load = true;
            }
          }
        }
        /* RE: InstCombinerImpl::visitPHINode (0x0231b7f0) -> foldPHIArgOpIntoPHI
         * runs before visitBitCast/visitFMul. When every incoming value of LPhi is
         * a BitCastInst(DestTy -> IntTy) used exclusively by LPhi, foldPHIArgOpIntoPHI
         * sinks the bitcast out of LPhi, so LBC cancels to `phi DestTy` on first visit
         * regardless of LPhi's other users. */
        std::function<bool(llvm::Value *, llvm::User *, int)> is_pred_single_use_bc =
            [&](llvm::Value *V, llvm::User *OnlyUser, int depth) -> bool {
          if (depth > 3)
            return false;
          if (auto *IBC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
            if (IBC->getSrcTy() != DestTy || multi_use_bc_before_pre.count(IBC))
              return false;
            for (llvm::User *IU : IBC->users()) {
              if (IU != OnlyUser)
                return false;
            }
            return true;
          }
          if (auto *ISI = llvm::dyn_cast<llvm::SelectInst>(V)) {
            if (OnlyUser == LPhi) {
              for (llvm::User *IU : ISI->users()) {
                if (IU == OnlyUser)
                  continue;
                if (auto *IUBC = llvm::dyn_cast<llvm::BitCastInst>(IU);
                    IUBC && IUBC->getDestTy() == DestTy)
                  continue;
                return false;
              }
            }
            auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(ISI->getTrueValue());
            auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(ISI->getFalseValue());
            if (TBC && FBC && TBC->getSrcTy() == DestTy && FBC->getSrcTy() == DestTy &&
                TBC->hasOneUse() && FBC->hasOneUse() &&
                !bc_still_multi_use_at(TBC, ISI) &&
                !bc_still_multi_use_at(FBC, ISI))
              return true;
            if (TBC && TBC->getSrcTy() == DestTy && TBC->hasOneUse() &&
                !bc_still_multi_use_at(TBC, ISI) &&
                is_pred_single_use_bc(ISI->getFalseValue(), ISI, depth + 1))
              return true;
            if (FBC && FBC->getSrcTy() == DestTy && FBC->hasOneUse() &&
                !bc_still_multi_use_at(FBC, ISI) &&
                is_pred_single_use_bc(ISI->getTrueValue(), ISI, depth + 1))
              return true;
          }
          return false;
        };
        bool all_incoming_single_use_bc = (LPhi->getNumIncomingValues() > 0);
        for (unsigned bi = 0, be = LPhi->getNumIncomingValues(); bi != be; ++bi) {
          if (!is_pred_single_use_bc(LPhi->getIncomingValue(bi), LPhi, 0)) {
            all_incoming_single_use_bc = false;
            break;
          }
        }
        bool multi_use_folds = (num_bc_arms > 0) &&
                               (!r_is_call_or_load || all_users_bc || all_incoming_single_use_bc);
        /* RE: optimizeBitCastFromPhi (0x022b8340) fails on first visit for a
         * self-loop PHI [ %upstream_phi, %preheader ], [ %backedge_bc, %loop ]
         * when the upstream PHI web has a multi-use BitCastInst incoming arm
         * (e.g. shared with an outer loop exit PHI). Neither foldPHIArgOpIntoPHI
         * (mixed PHI + BitCast arms) nor foldOpIntoPhi fires on first visit. */
        bool self_loop_multiuse_phi_web = false;
        {
          bool has_self_bc = false;
          llvm::PHINode *UpstreamPhi = nullptr;
          for (unsigned i = 0, e = LPhi->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *IV = LPhi->getIncomingValue(i);
            if (LPhi->getIncomingBlock(i) == LPhi->getParent() &&
                llvm::isa<llvm::BitCastInst>(IV)) {
              has_self_bc = true;
            } else if (auto *UP = llvm::dyn_cast<llvm::PHINode>(IV);
                       UP && UP->getParent() != LPhi->getParent()) {
              UpstreamPhi = UP;
            }
          }
          if (has_self_bc && UpstreamPhi) {
            std::unordered_set<const llvm::Value *> visited_p = {LPhi};
            std::vector<const llvm::PHINode *> wl = {UpstreamPhi};
            std::vector<const llvm::BitCastInst *> web_bcs;
            while (!wl.empty()) {
              const llvm::PHINode *Cur = wl.back();
              wl.pop_back();
              if (!visited_p.insert(Cur).second)
                continue;
              for (unsigned i = 0, e = Cur->getNumIncomingValues(); i != e; ++i) {
                const llvm::Value *IV = Cur->getIncomingValue(i);
                if (auto *IBC = llvm::dyn_cast<llvm::BitCastInst>(IV)) {
                  web_bcs.push_back(IBC);
                } else if (auto *NextP = llvm::dyn_cast<llvm::PHINode>(IV)) {
                  if (!visited_p.count(NextP))
                    wl.push_back(NextP);
                }
              }
            }
            for (const llvm::BitCastInst *IBC : web_bcs) {
              for (const llvm::User *U : IBC->users()) {
                if (!visited_p.count(U)) {
                  self_loop_multiuse_phi_web = true;
                  break;
                }
              }
              if (self_loop_multiuse_phi_web)
                break;
            }
          }
        }
        bool folds_on_first_visit =
            !self_loop_multiuse_phi_web &&
            (promoted_by_earlier_select ||
             (LPhi->getParent() == LBC->getParent() &&
              (all_incoming_single_use_bc ||
               ((LPhi->hasOneUse() ? (num_simplifies > 0) : multi_use_folds) &&
                (num_hard_non_simple == 0 ||
                 (num_non_simple == 1 && !has_hard_select_of_phi &&
                  !has_multiuse_bc_select_arm))))));
        bool r_is_load = llvm::isa<llvm::LoadInst>(R);
        if (!r_is_load) {
          if (auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(R)) {
            if (auto *RLI = llvm::dyn_cast<llvm::LoadInst>(RBC->getOperand(0));
                RLI && RLI->hasOneUse() && !RLI->isAtomic() && !RLI->isVolatile()) {
              r_is_load = true;
            }
          }
        }
        if (!folds_on_first_visit &&
            (llvm::isa<llvm::SelectInst>(R) || llvm::isa<llvm::CallInst>(R) || r_is_load)) {
          BO->swapOperands();
          changed = true;
        }
        continue;
      }
      if (auto *LLoad = llvm::dyn_cast<llvm::LoadInst>(LBC->getOperand(0))) {
        /* When L is a bitcast of a load that is multi-use when its block is
         * visited (before downstream simplify_complementary_selects erases a
         * later PHI use), combineLoadToNewType cannot replace it yet, so L
         * stays a BitCastInst (LLVM complexity 2). If R is a PHINode (or a
         * bitcast of a PHINode in a different earlier block that folds to a
         * float PHI via foldOpIntoPhi / optimizeBitCastFromPhi), R has
         * complexity 3, so SimplifyAssociativeOrCommutative swaps L and R. */
        if (!LLoad->hasOneUse() || multi_use_load_before_comp_sel.count(LLoad)) {
          bool r_is_phi = llvm::isa<llvm::PHINode>(R);
          if (!r_is_phi) {
            if (auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(R)) {
              if (auto *RPhi = llvm::dyn_cast<llvm::PHINode>(RBC->getOperand(0));
                  RPhi && RPhi->getParent() == RBC->getParent()) {
                llvm::Type *RDst = RBC->getDestTy();
                for (unsigned ri = 0, re = RPhi->getNumIncomingValues(); ri != re; ++ri) {
                  llvm::Value *RV = RPhi->getIncomingValue(ri);
                  if (llvm::isa<llvm::Constant>(RV)) {
                    r_is_phi = true;
                    break;
                  }
                  if (auto *InLI = llvm::dyn_cast<llvm::LoadInst>(RV);
                      InLI && InLI->hasOneUse() && !InLI->isAtomic() && !InLI->isVolatile()) {
                    r_is_phi = true;
                    break;
                  }
                  if (auto *InBC = llvm::dyn_cast<llvm::BitCastInst>(RV);
                      InBC && InBC->getSrcTy() == RDst &&
                      !llvm::isa<llvm::SelectInst>(InBC->getOperand(0))) {
                    r_is_phi = true;
                    break;
                  }
                }
              }
            }
          }
          if (r_is_phi) {
            BO->swapOperands();
            changed = true;
          }
        }
        continue;
      }
      auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0));
      if (!LSel || is_foldable_triangle_phi_select(LSel))
        continue;
      llvm::Type *DestTy = LBC->getDestTy();
      /* Complementary-select identity: `select !C, X, (select C, X, Y) -> X`
       * (and symmetric forms) simplifies LSel to X before BO is visited; if X
       * is a BitCastInst from DestTy, LBC cancels to X's source value. */
      {
        auto is_inv_cond = [](llvm::Value *A, llvm::Value *B) -> bool {
          return match_not_i1(A) == B || match_not_i1(B) == A;
        };
        llvm::Value *SimpVal = nullptr;
        llvm::Value *LC = LSel->getCondition();
        llvm::Value *LT = LSel->getTrueValue();
        llvm::Value *LF = LSel->getFalseValue();
        if (auto *FS = llvm::dyn_cast<llvm::SelectInst>(LF);
            FS && is_inv_cond(LC, FS->getCondition()) && FS->getTrueValue() == LT) {
          SimpVal = LT;
        } else if (auto *TS = llvm::dyn_cast<llvm::SelectInst>(LT);
                   TS && is_inv_cond(LC, TS->getCondition()) && TS->getFalseValue() == LF) {
          SimpVal = LF;
        }
        if (auto *SBC = llvm::dyn_cast_or_null<llvm::BitCastInst>(SimpVal);
            SBC && SBC->getSrcTy() == DestTy) {
          continue;
        }
      }
      std::unordered_set<const llvm::Value *> seen_phi;
      auto arm_is_bc_or_const = [&](auto &self, llvm::Value *V, unsigned d) -> bool {
        if (d > 4)
          return false;
        if (is_bitcast_or_bitcast_select(V, DestTy, 0, LBC))
          return true;
        if (llvm::isa<llvm::Constant>(V))
          return true;
        if (auto *PN = llvm::dyn_cast<llvm::PHINode>(V);
            PN && PN->getNumIncomingValues() > 0) {
          if (!seen_phi.insert(PN).second)
            return true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            if (!self(self, PN->getIncomingValue(i), d + 1))
              return false;
          }
          return true;
        }
        return false;
      };
      /* Check if BO feeds `select C, (bitcast BO), other` with same cond as LSel. */
      bool feeds_same_cond_sel = false;
      bool outer_had_lsel_const_simplified = false;
      if (BO->hasOneUse()) {
        if (auto *BOBC = llvm::dyn_cast<llvm::BitCastInst>(*BO->user_begin());
            BOBC && BOBC->hasOneUse()) {
          if (auto *OuterS = llvm::dyn_cast<llvm::SelectInst>(*BOBC->user_begin());
              OuterS && OuterS->getCondition() == LSel->getCondition()) {
            bool same_nonbc_t = (OuterS->getTrueValue() == LSel->getTrueValue() &&
                                 (llvm::isa<llvm::Constant>(LSel->getTrueValue()) ||
                                  llvm::isa<llvm::BinaryOperator>(LSel->getTrueValue())));
            bool same_nonbc_f = (OuterS->getFalseValue() == LSel->getFalseValue() &&
                                 (llvm::isa<llvm::Constant>(LSel->getFalseValue()) ||
                                  llvm::isa<llvm::BinaryOperator>(LSel->getFalseValue())));
            if (same_nonbc_t || same_nonbc_f) {
              outer_had_lsel_const_simplified = true;
            } else if (OuterS->getTrueValue() == LSel->getTrueValue() ||
                       OuterS->getFalseValue() == LSel->getFalseValue() ||
                       OuterS->getTrueValue() == LSel ||
                       OuterS->getFalseValue() == LSel) {
              feeds_same_cond_sel = true;
            }
          }
        }
      }
      if (is_bitcast_or_bitcast_select(LSel->getTrueValue(), DestTy) &&
          is_bitcast_or_bitcast_select(LSel->getFalseValue(), DestTy)) {
        auto arm_has_extra_non_phi_use = [&](llvm::Value *Arm) -> bool {
          for (llvm::User *U : Arm->users()) {
            if (U == LSel || llvm::isa<llvm::PHINode>(U) ||
                llvm::isa<llvm::BitCastInst>(U))
              continue;
            if (auto *OS = llvm::dyn_cast<llvm::SelectInst>(U)) {
              if (OS->getCondition() == LSel->getCondition()) {
                if (comp_rewritten_selects.count(OS))
                  continue;
                if (BO->hasOneUse()) {
                  if (auto *BOBC = llvm::dyn_cast<llvm::BitCastInst>(*BO->user_begin());
                      BOBC && (OS->getTrueValue() == BOBC || OS->getFalseValue() == BOBC))
                    continue;
                }
              }
            }
            return true;
          }
          return false;
        };
        if (feeds_same_cond_sel && llvm::isa<llvm::CallInst>(R) &&
            llvm::isa<llvm::BitCastInst>(LSel->getTrueValue()) &&
            llvm::isa<llvm::BitCastInst>(LSel->getFalseValue()) &&
            (arm_has_extra_non_phi_use(LSel->getTrueValue()) ||
             arm_has_extra_non_phi_use(LSel->getFalseValue()))) {
          BO->swapOperands();
          changed = true;
        } else if (!LSel->hasOneUse()) {
          if (auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(R)) {
            if (auto *RSel = llvm::dyn_cast<llvm::SelectInst>(RBC->getOperand(0));
                RSel && RSel->hasOneUse() &&
                is_bitcast_or_bitcast_select(RSel->getTrueValue(), DestTy) &&
                is_bitcast_or_bitcast_select(RSel->getFalseValue(), DestTy)) {
              /* LSel is multi-use so L stays BitCastInst (complexity 2) while
               * RSel is single-use and folds to SelectInst (complexity 3). */
              BO->swapOperands();
              changed = true;
            }
          }
        }
        continue;
      }
      if (llvm::isa<llvm::CallInst>(R)) {
        if (outer_had_lsel_const_simplified) {
          BO->swapOperands();
          changed = true;
          continue;
        }
        if (feeds_same_cond_sel && LSel->hasOneUse())
          continue;
        if (!(LSel->hasOneUse() &&
              arm_is_bc_or_const(arm_is_bc_or_const, LSel->getTrueValue(), 0) &&
              arm_is_bc_or_const(arm_is_bc_or_const, LSel->getFalseValue(), 0))) {
          BO->swapOperands();
          changed = true;
        }
      } else if (llvm::isa<llvm::ExtractElementInst>(R) ||
                 llvm::isa<llvm::PHINode>(R)) {
        if (feeds_same_cond_sel && LSel->hasOneUse())
          continue;
        if (!(arm_is_bc_or_const(arm_is_bc_or_const, LSel->getTrueValue(), 0) &&
              arm_is_bc_or_const(arm_is_bc_or_const, LSel->getFalseValue(), 0))) {
          BO->swapOperands();
          changed = true;
        }
      }
    }
  }
  /* InstCombinerImpl::foldOpIntoPhi for single-use i1 PHINodes:
   * 1) `xor i1 %phi, true` when <=1 incoming value is non-constant (single-succ pred).
   * 2) `select i1 %phi, Const1, Const2` when <=1 incoming value is non-constant (single-succ pred). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      /* Case 1: xor i1 %phi, true */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          BO && BO->getOpcode() == llvm::Instruction::Xor &&
          BO->getType()->isIntegerTy(1)) {
        llvm::Value *NotArg = match_not_i1(BO);
        auto *PN = llvm::dyn_cast_or_null<llvm::PHINode>(NotArg);
        if (PN && BO->hasOneUse()) {
          if (auto *OnlySI = llvm::dyn_cast<llvm::SelectInst>(*BO->user_begin());
              OnlySI && OnlySI->getCondition() == BO &&
              !(llvm::isa<llvm::Constant>(OnlySI->getTrueValue()) &&
                llvm::isa<llvm::Constant>(OnlySI->getFalseValue()))) {
            bool is_loop_latch = false;
            if (llvm::Instruction *Term = BB.getTerminator()) {
              for (unsigned s = 0, se = Term->getNumSuccessors(); s != se; ++s) {
                llvm::BasicBlock *Succ = Term->getSuccessor(s);
                for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
                  if (PN->getIncomingBlock(i) == Succ) {
                    is_loop_latch = true;
                    break;
                  }
                }
                if (is_loop_latch) break;
              }
            }
            if (is_loop_latch)
              continue;
          }
        }
        if (PN && PN->hasOneUse() && PN->getParent() == &BB &&
            PN->getNumIncomingValues() >= 2) {
          unsigned non_const = 0;
          bool ok = true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *IV = PN->getIncomingValue(i);
            if (llvm::isa<llvm::ConstantInt>(IV))
              continue;
            ++non_const;
            llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
            if (non_const > 1 || !Pred || !Pred->getTerminator() ||
                Pred->getTerminator()->getNumSuccessors() != 1) {
              ok = false;
              break;
            }
          }
          if (ok && non_const <= 1) {
            auto *NewPN = llvm::PHINode::Create(
                PN->getType(), PN->getNumIncomingValues(), "", PN);
            for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
              llvm::Value *IV = PN->getIncomingValue(i);
              llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
              if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(IV)) {
                NewPN->addIncoming(llvm::ConstantInt::get(
                    CI->getType(), CI->isZero() ? 1 : 0), Pred);
              } else {
                llvm::Value *InvV = nullptr;
                if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(IV);
                    FC && FC->hasOneUse()) {
                  FC->setPredicate(FC->getInversePredicate());
                  InvV = FC;
                } else if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(IV);
                           IC && IC->hasOneUse()) {
                  IC->setPredicate(IC->getInversePredicate());
                  InvV = IC;
                } else {
                  llvm::IRBuilder<> PB(Pred->getTerminator());
                  InvV = PB.CreateXor(IV, llvm::ConstantInt::getTrue(IV->getContext()));
                }
                NewPN->addIncoming(InvV, Pred);
              }
            }
            BO->replaceAllUsesWith(NewPN);
            BO->eraseFromParent();
            PN->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
      /* Case 2: select i1 %phi, Const1, Const2 */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inst);
          SI && llvm::isa<llvm::Constant>(SI->getTrueValue()) &&
          llvm::isa<llvm::Constant>(SI->getFalseValue())) {
        auto *PN = llvm::dyn_cast<llvm::PHINode>(SI->getCondition());
        if (PN && PN->hasOneUse() && PN->getParent() == &BB &&
            PN->getNumIncomingValues() >= 2) {
          unsigned non_const = 0;
          bool ok = true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *IV = PN->getIncomingValue(i);
            if (llvm::isa<llvm::ConstantInt>(IV))
              continue;
            ++non_const;
            llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
            if (non_const > 1 || !Pred || !Pred->getTerminator() ||
                Pred->getTerminator()->getNumSuccessors() != 1) {
              ok = false;
              break;
            }
          }
          if (ok && non_const <= 1) {
            auto *NewPN = llvm::PHINode::Create(
                SI->getType(), PN->getNumIncomingValues(), "", PN);
            for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
              llvm::Value *IV = PN->getIncomingValue(i);
              llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
              if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(IV)) {
                NewPN->addIncoming(
                    CI->isZero() ? SI->getFalseValue() : SI->getTrueValue(), Pred);
              } else {
                llvm::IRBuilder<> PB(Pred->getTerminator());
                auto *NewSel = llvm::cast<llvm::SelectInst>(
                    PB.CreateSelect(IV, SI->getTrueValue(), SI->getFalseValue()));
                NewSel->copyFastMathFlags(SI);
                NewPN->addIncoming(NewSel, Pred);
              }
            }
            SI->replaceAllUsesWith(NewPN);
            SI->eraseFromParent();
            PN->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  /* InstCombinerImpl::foldSelectOpOp (0x227d910) for multi-use BitCast selects:
   * Fold `select i1 C, (bitcast SrcTy A to DstTy), (bitcast SrcTy B to DstTy)`
   * -> `bitcast SrcTy (select i1 C, A, B) to DstTy` at the select's position
   * whenever at least one bitcast arm has a single use. */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty() || SI->hasOneUse())
        continue;
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (!BC1 || !BC2 || BC1->getSrcTy() != BC2->getSrcTy())
        continue;
      /* BitCastInst is a free cast: when SI has a reverse BitCastInst user
       * (verified below via rev_bcs), folding select(C, bitcast A, bitcast B)
       * -> bitcast(select(C, A, B)) eliminates the reverse bitcast and never
       * increases instruction count even if both BC1 and BC2 have >1 use. */
      llvm::Value *A = BC1->getOperand(0);
      llvm::Value *B = BC2->getOperand(0);
      if (auto *SA = llvm::dyn_cast<llvm::SelectInst>(A); SA && SA->getCondition() == SI->getCondition())
        continue;
      if (auto *SB = llvm::dyn_cast<llvm::SelectInst>(B); SB && SB->getCondition() == SI->getCondition())
        continue;
      std::unordered_set<llvm::BitCastInst *> rev_bcs;
      bool has_other = false;
      bool has_phi = false;
      for (llvm::User *U : SI->users()) {
        if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
            UBC && UBC->getDestTy() == BC1->getSrcTy()) {
          rev_bcs.insert(UBC);
        } else {
          if (llvm::isa<llvm::PHINode>(U)) has_phi = true;
          if (auto *USel = llvm::dyn_cast<llvm::SelectInst>(U);
              USel && USel->getCondition() == SI->getCondition()) {
            llvm::Value *OtherArm =
                (USel->getTrueValue() == SI) ? USel->getFalseValue() : USel->getTrueValue();
            if (auto *OBC = llvm::dyn_cast<llvm::BitCastInst>(OtherArm);
                OBC && OBC->getSrcTy() == BC1->getSrcTy()) {
              for (llvm::User *UU : USel->users()) {
                if (llvm::isa<llvm::PHINode>(UU)) {
                  has_phi = true;
                  break;
                }
              }
            }
          }
          has_other = true;
        }
      }
      if (rev_bcs.empty() || has_phi)
        continue;
      llvm::Value *Cond = SI->getCondition();
      llvm::Value *NotCond = match_not_i1(Cond);
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(NotCond ? NotCond : Cond);
      bool is_spf_fminmax = false;
      if (FC && A->getType()->isFloatingPointTy()) {
        auto unwrap_same_cond = [&](llvm::Value *V, bool on_true_arm) -> llvm::Value * {
          if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(V)) {
            if (Inner->getCondition() == Cond)
              return on_true_arm ? Inner->getTrueValue() : Inner->getFalseValue();
            if (NotCond && Inner->getCondition() == NotCond)
              return on_true_arm ? Inner->getFalseValue() : Inner->getTrueValue();
          }
          return V;
        };
        llvm::Value *EffA = unwrap_same_cond(A, true);
        llvm::Value *EffB = unwrap_same_cond(B, false);
        auto same_fp = [](llvm::Value *V1, llvm::Value *V2) -> bool {
          if (V1 == V2) return true;
          if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V1); BC && BC->getOperand(0) == V2) return true;
          if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V2); BC && BC->getOperand(0) == V1) return true;
          return false;
        };
        llvm::Value *FL = FC->getOperand(0), *FR = FC->getOperand(1);
        is_spf_fminmax = (same_fp(EffA, FL) && same_fp(EffB, FR)) ||
                         (same_fp(EffA, FR) && same_fp(EffB, FL));
      }
      /* RE: MaliInstCombiner::foldSelectOpOp (0x0227d910) requires BOTH arms single-use;
       * when SI has non-bitcast users (has_other), visitBitCast(one-use select) cannot fire
       * unless matchSelectPattern recognizes an fmin/fmax select pattern. */
      if (has_other && !is_spf_fminmax && (!BC1->hasOneUse() || !BC2->hasOneUse()))
        continue;
      if (!BC1->hasOneUse() && !BC2->hasOneUse()) {
        bool same_blk_rev = false;
        if (is_spf_fminmax) {
          for (llvm::BitCastInst *UBC : rev_bcs) {
            if (UBC->getParent() == SI->getParent()) {
              same_blk_rev = true;
              break;
            }
          }
        }
        if (!same_blk_rev)
          continue;
      }
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(SI->getCondition(), A, B, "", SI);
      for (llvm::BitCastInst *UBC : rev_bcs) {
        if (&*It == UBC) ++It;
        UBC->replaceAllUsesWith(NewSel);
        UBC->eraseFromParent();
      }
      if (has_other) {
        llvm::Instruction *InsertPt = SI;
        if (SI->hasOneUse()) {
          if (auto *OnlyU = llvm::dyn_cast<llvm::Instruction>(*SI->user_begin());
              OnlyU && OnlyU->getParent() == SI->getParent() && !llvm::isa<llvm::PHINode>(OnlyU)) {
            InsertPt = OnlyU;
          }
        }
        llvm::IRBuilder<> Builder(InsertPt);
        llvm::Value *CastBack = Builder.CreateBitCast(NewSel, SI->getType());
        SI->replaceAllUsesWith(CastBack);
      }
      SI->eraseFromParent();
      if (BC1->use_empty()) {
        if (&*It == BC1) ++It;
        BC1->eraseFromParent();
      }
      if (BC2 != BC1 && BC2->use_empty()) {
        if (&*It == BC2) ++It;
        BC2->eraseFromParent();
      }
      changed = true;
    }
  }
  /* Batch 5b: Standard LLVM 15 InstCombine integer sub/icmp-and-select pre-folds:
   *  (a) sub X, (and X, C) -> and X, ~C
   *  (b) sub (single-use sub A, B), C -> sub A, (add B, C)
   *  (c) xor (single-use icmp ne X, 0), true -> icmp eq X, 0 (when feeding `and i1`)
   *  (d) and (single-use icmp eq X, 0), (single-use icmp eq Y, 0) -> icmp eq (or X, Y), 0
   *  (e) select i1 (xor (icmp ...), true), A, B -> select i1 icmp, B, A (when xor only feeds selects) */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Sub && Sub->getOpcode() == llvm::Instruction::Sub) {
        llvm::Value *LHS = Sub->getOperand(0);
        llvm::Value *RHS = Sub->getOperand(1);
        if (auto *And = llvm::dyn_cast<llvm::BinaryOperator>(RHS);
            And && And->getOpcode() == llvm::Instruction::And) {
          llvm::ConstantInt *Mask = llvm::dyn_cast<llvm::ConstantInt>(And->getOperand(1));
          llvm::Value *AndX = And->getOperand(0);
          if (!Mask) {
            Mask = llvm::dyn_cast<llvm::ConstantInt>(And->getOperand(0));
            AndX = And->getOperand(1);
          }
          if (Mask && AndX == LHS) {
            llvm::IRBuilder<> B(Sub);
            llvm::Value *NewAnd = B.CreateAnd(
                LHS, llvm::ConstantInt::get(Sub->getType(), ~Mask->getValue()));
            Sub->replaceAllUsesWith(NewAnd);
            Sub->eraseFromParent();
            if (And->use_empty())
              And->eraseFromParent();
            changed = true;
            continue;
          }
        }
        if (auto *InnerSub = llvm::dyn_cast<llvm::BinaryOperator>(LHS);
            InnerSub && InnerSub->hasOneUse() &&
            InnerSub->getOpcode() == llvm::Instruction::Sub &&
            !llvm::isa<llvm::Constant>(InnerSub->getOperand(0)) &&
            !llvm::isa<llvm::Constant>(InnerSub->getOperand(1)) &&
            !llvm::isa<llvm::Constant>(RHS)) {
          llvm::IRBuilder<> B(Sub);
          llvm::Value *NewAdd = B.CreateAdd(InnerSub->getOperand(1), RHS);
          llvm::Value *NewSub = B.CreateSub(InnerSub->getOperand(0), NewAdd);
          Sub->replaceAllUsesWith(NewSub);
          Sub->eraseFromParent();
          if (InnerSub->use_empty())
            InnerSub->eraseFromParent();
          changed = true;
          continue;
        }
      }
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Xor && Xor->getOpcode() == llvm::Instruction::Xor &&
          Xor->getType()->isIntegerTy(1)) {
        auto *TrueC = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
        if (TrueC && TrueC->isOne() && Xor->hasOneUse()) {
          if (auto *UseAnd = llvm::dyn_cast<llvm::BinaryOperator>(*Xor->user_begin());
              UseAnd && UseAnd->getOpcode() == llvm::Instruction::And) {
            if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Xor->getOperand(0));
                IC && IC->hasOneUse() &&
                IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
              if (auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
                  Zero && Zero->isZero()) {
                IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
                Xor->replaceAllUsesWith(IC);
                Xor->eraseFromParent();
                changed = true;
                continue;
              }
            }
          }
        }
      }
      if (auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          AndI && AndI->getOpcode() == llvm::Instruction::And &&
          AndI->getType()->isIntegerTy(1)) {
        auto *IC1 = llvm::dyn_cast<llvm::ICmpInst>(AndI->getOperand(0));
        auto *IC2 = llvm::dyn_cast<llvm::ICmpInst>(AndI->getOperand(1));
        if (IC1 && IC2 && IC1->hasOneUse() && IC2->hasOneUse() &&
            IC1->getPredicate() == llvm::ICmpInst::ICMP_EQ &&
            IC2->getPredicate() == llvm::ICmpInst::ICMP_EQ) {
          auto *Z1 = llvm::dyn_cast<llvm::ConstantInt>(IC1->getOperand(1));
          auto *Z2 = llvm::dyn_cast<llvm::ConstantInt>(IC2->getOperand(1));
          if (Z1 && Z1->isZero() && Z2 && Z2->isZero() &&
              IC1->getOperand(0)->getType() == IC2->getOperand(0)->getType() &&
              IC1->getOperand(0)->getType()->isIntegerTy()) {
            llvm::IRBuilder<> B(AndI);
            llvm::Value *NewOr = B.CreateOr(IC1->getOperand(0), IC2->getOperand(0));
            llvm::Value *NewIC = B.CreateICmpEQ(
                NewOr, llvm::ConstantInt::get(NewOr->getType(), 0));
            AndI->replaceAllUsesWith(NewIC);
            AndI->eraseFromParent();
            if (IC1->use_empty()) IC1->eraseFromParent();
            if (IC2->use_empty()) IC2->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Xor && Xor->getOpcode() == llvm::Instruction::Xor &&
          Xor->getType()->isIntegerTy(1) && !Xor->use_empty()) {
        auto *TrueC = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
        auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Xor->getOperand(0));
        if (TrueC && TrueC->isOne() && IC &&
            IC->getPredicate() == llvm::ICmpInst::ICMP_EQ) {
          bool all_select_cond = true;
          llvm::SmallVector<llvm::SelectInst *, 4> Sels;
          for (llvm::Use &U : Xor->uses()) {
            auto *SI = llvm::dyn_cast<llvm::SelectInst>(U.getUser());
            if (!SI || U.getOperandNo() != 0) {
              all_select_cond = false;
              break;
            }
            Sels.push_back(SI);
          }
          if (all_select_cond && !Sels.empty()) {
            for (llvm::SelectInst *SI : Sels) {
              SI->setCondition(IC);
              SI->swapValues();
            }
            Xor->eraseFromParent();
            changed = true;
          }
        }
      }
    }
  }
  /* Simplify `fcmp olt X, 0.0 -> false` when `cannot_be_ordered_lt_zero(X)`
   * (LLVM 15 InstructionSimplify, before foldOrOfFCmps can collapse to `one`). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&*It++);
      if (!FC || FC->getPredicate() != llvm::CmpInst::FCMP_OLT)
        continue;
      auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FC->getOperand(1));
      if (!CFP || !CFP->isZero())
        continue;
      if (cannot_be_ordered_lt_zero(FC->getOperand(0))) {
        FC->replaceAllUsesWith(llvm::ConstantInt::getFalse(F.getContext()));
        FC->eraseFromParent();
        changed = true;
      }
    }
  }
  changed |= fold_fneg_select_of_fneg(F);
  changed |= optimize_bitcast_from_phi(F);
  {
    const llvm::DataLayout &DL = F.getParent()->getDataLayout();
    changed |= canonicalize_vec_index_i64(F);
    changed |= fold_pow2_mul_and_add_and_nsw(F, DL);
    changed |= fold_lshr_of_shl_nuw(F);
    changed |= fold_nested_zext(F);
    changed |= combine_load_to_new_type(F);
    changed |= fold_fneg_fadd_fsub_and_select_bool(F);
    changed |= fold_shuf_and_shift_reassoc(F, DL);
    changed |= fold_shuf4_and_broadcast_hoist(F);
    changed |= fold_gep_bitcast_and_narrow_load(F);
    changed |= fold_nested_zext(F);
    changed |= fold_add_nuw_nsw_and_minmax(F);
    changed |= narrow_shl_zext_i32_to_i64(F);
    changed |= fold_bifrost_fptoi_and_shl_lshr_tz(F);
    changed |= fold_icmp_select_abs_fcmp_and_br(F, /*do_br_canon=*/false, /*pre_only=*/false);
    changed |= fold_small_int_select_and_or_icmps(F, /*do_select_of_select=*/true);
    changed |= fold_fneg_select_and_hoist_bifrost_extracts(F, /*do_fneg_select=*/true);
    changed |= fold_fneg_fmul_and_insertelement_idx(F);
    changed |= fold_xor_not_cmp_and_demorgan(F, /*allow_cross_bb_sink=*/false, /*do_demorgan=*/false, /*fcmp_only=*/true);
    changed |= fold_select_icmp_pow2_and_bit(F);
    changed |= fold_and_shift_sub_select_abs_mul_c2(F);
    changed |= infer_known_bits_shl_add_nsw_nuw(F);
    changed |= fold_abs_shl31_ashr31_and_sext_i1(F);
    /* (h) folds run in run_mali_ic_native so they follow (g) and single-BB sinking. */
    changed |= fold_select_br_and_bit_tests_h2(F, /*do_br_sel_not=*/false);
    if (F.size() >= 2) {
      llvm::DominatorTree PreDT(F);
      if (fold_select_to_phi(F, PreDT, /*defer_bc_phi_blocks=*/true, /*skip_single_other_bb_sinkable=*/true)) {
        changed = true;
        if (optimize_bitcast_from_phi(F)) {
          if (fold_select_bitcast_op_op(F))
            fold_select_to_phi(F, PreDT, /*defer_bc_phi_blocks=*/true, /*skip_single_other_bb_sinkable=*/true);
        }
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::foldSelectOfSelect + foldOrOfICmps:
 * `select C2, X, (select C1, X, Y)` -> `select (or C2, C1), X, Y`
 * and `or (icmp eq V, K1), (icmp eq V, K2)` when K1^K2 is a power of 2. */
static bool fold_select_of_select_native(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Value *C2 = SI->getCondition();
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto *TSI = llvm::dyn_cast<llvm::SelectInst>(TV);
      if (TSI && TSI->hasOneUse() && TSI->getFalseValue() == FV &&
          TSI->getCondition() != C2) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *NewCond = B.CreateAnd(TSI->getCondition(), C2);
        SI->setCondition(NewCond);
        SI->setTrueValue(TSI->getTrueValue());
        TSI->eraseFromParent();
        changed = true;
        continue;
      }
      auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FV);
      if (FSI && FSI->hasOneUse() && FSI->getTrueValue() == TV &&
          FSI->getCondition() != C2) {
        llvm::Value *C1 = FSI->getCondition();
        llvm::Value *NewCond = nullptr;
        auto *IC1 = llvm::dyn_cast<llvm::ICmpInst>(C1);
        auto *IC2 = llvm::dyn_cast<llvm::ICmpInst>(C2);
        if (IC1 && IC2 &&
            IC1->getPredicate() == llvm::ICmpInst::ICMP_EQ &&
            IC2->getPredicate() == llvm::ICmpInst::ICMP_EQ &&
            IC1->getOperand(0) == IC2->getOperand(0)) {
          auto *K1 = llvm::dyn_cast<llvm::ConstantInt>(IC1->getOperand(1));
          auto *K2 = llvm::dyn_cast<llvm::ConstantInt>(IC2->getOperand(1));
          if (K1 && K2 && K1->getBitWidth() <= 64) {
            uint64_t v1 = K1->getZExtValue();
            uint64_t v2 = K2->getZExtValue();
            uint64_t diff = v1 ^ v2;
            if (diff > 0 && (diff & (diff - 1)) == 0) {
              llvm::IRBuilder<> B(SI);
              if (std::min(v1, v2) == 0 && diff == 1) {
                NewCond = B.CreateICmpULT(
                    IC1->getOperand(0),
                    llvm::ConstantInt::get(IC1->getOperand(0)->getType(), 2));
              } else {
                uint64_t mask = ~diff;
                uint64_t base = v1 & mask;
                llvm::Value *Masked = B.CreateAnd(
                    IC1->getOperand(0),
                    llvm::ConstantInt::get(IC1->getOperand(0)->getType(), mask));
                NewCond = B.CreateICmpEQ(
                    Masked,
                    llvm::ConstantInt::get(IC1->getOperand(0)->getType(), base));
              }
            }
          }
        }
        if (!NewCond) {
          llvm::IRBuilder<> B(SI);
          NewCond = B.CreateOr(C2, C1);
        }
        SI->setCondition(NewCond);
        SI->setFalseValue(FSI->getFalseValue());
        FSI->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::foldICmpSelectConstant for `icmp eq/ne (select C, T, K1), K2`
 * where T is `xor (sext i1 X to iN), -1` or `sext/zext i1 X to iN` and K2 == 0.
 * Simplifies e.g. `icmp eq (select %c, (xor (sext %x), -1), -1), 0` -> `and i1 %c, %x`. */

/* Standard InstSimplify + InstCombine boolean/sext/icmp/select folds:
 * 1. Idempotent `and(and(A, B), A) -> and(A, B)` and `or(or(A, B), A) -> or(A, B)`.
 * 2. `icmp eq/ne (xor X, -1), 0` -> `icmp eq/ne X, -1`.
 * 3. `icmp eq/ne (sext i1 X to iN), -1` -> `X` / `xor i1 X, true`
 *    and `icmp eq/ne (sext i1 X to iN), 0` -> `xor i1 X, true` / `X`.
 * 4. `select i1 C, (sext i1 A to iN), (sext i1 B to iN)` -> `sext i1 (select C, A, B) to iN`
 *    when at least one sext is single-use or the select feeds an icmp.
 * 5. `select i1 C, (select i1 C2, A, S), B` where `S = select i1 C, _, B`
 *    -> `select i1 (and C, C2), A, S` (since when C is false, S == B). */
static bool fold_bool_and_sext_select_chains(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->getType()->isIntegerTy())
        continue;
      auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
      auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
      if (CT && CF && CT->isMinusOne() && CF->isZero()) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *SE = B.CreateSExt(SI->getCondition(), SI->getType());
        SI->replaceAllUsesWith(SE);
        SI->eraseFromParent();
        changed = true;
      }
    }
  }
  for (auto &BB : F) {
    /* 1. Idempotent and/or */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || (BO->getOpcode() != llvm::Instruction::And &&
                  BO->getOpcode() != llvm::Instruction::Or))
        continue;
      auto Op = BO->getOpcode();
      llvm::Value *L = BO->getOperand(0), *R = BO->getOperand(1);
      if (auto *LBO = llvm::dyn_cast<llvm::BinaryOperator>(L);
          LBO && LBO->getOpcode() == Op &&
          (LBO->getOperand(0) == R || LBO->getOperand(1) == R)) {
        BO->replaceAllUsesWith(LBO);
        BO->eraseFromParent();
        changed = true;
        continue;
      }
      if (auto *RBO = llvm::dyn_cast<llvm::BinaryOperator>(R);
          RBO && RBO->getOpcode() == Op &&
          (RBO->getOperand(0) == L || RBO->getOperand(1) == L)) {
        BO->replaceAllUsesWith(RBO);
        BO->eraseFromParent();
        changed = true;
        continue;
      }
    }
    /* 2. icmp eq/ne (xor X, -1), 0 -> icmp eq/ne X, -1 */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!K || !K->isZero())
        continue;
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
          Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->hasOneUse()) {
        if (auto *AllOnes = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
            AllOnes && AllOnes->isAllOnesValue()) {
          IC->setOperand(0, Xor->getOperand(0));
          IC->setOperand(1, AllOnes);
          Xor->eraseFromParent();
          changed = true;
        }
      }
    }
    /* 2b. SimplifyAndInst: and i1 C, (select i1 C, T, F) -> and i1 C, T (and commuted) */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::And || !BO->getType()->isIntegerTy(1))
        continue;
      llvm::Value *L = BO->getOperand(0);
      llvm::Value *R = BO->getOperand(1);
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(R); SI && SI->getCondition() == L) {
        BO->setOperand(1, SI->getTrueValue());
        if (SI->use_empty()) SI->eraseFromParent();
        changed = true;
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(L); SI && SI->getCondition() == R) {
        BO->setOperand(0, SI->getTrueValue());
        if (SI->use_empty()) SI->eraseFromParent();
        changed = true;
      }
    }
    /* 3. foldSelectOpOp for SExtInst from i1 */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      auto *SE1 = llvm::dyn_cast<llvm::SExtInst>(SI->getTrueValue());
      auto *SE2 = llvm::dyn_cast<llvm::SExtInst>(SI->getFalseValue());
      if (!SE1 || !SE2 || !SE1->getSrcTy()->isIntegerTy(1) || !SE2->getSrcTy()->isIntegerTy(1))
        continue;
      bool feeds_icmp = SI->hasOneUse() && llvm::isa<llvm::ICmpInst>(*SI->user_begin());
      if (feeds_icmp)
        continue;
      /* RE: MaliInstCombiner::foldSelectOpOp (0x0227d910) requires BOTH arms
       * to be single-use (hasOneUse). */
      if (!SE1->hasOneUse() || !SE2->hasOneUse())
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(
          SI->getCondition(), SE1->getOperand(0), SE2->getOperand(0), "", SI);
      auto *NewExt = new llvm::SExtInst(NewSel, SI->getType(), "", SI);
      SI->replaceAllUsesWith(NewExt);
      SI->eraseFromParent();
      if (SE1->use_empty()) SE1->eraseFromParent();
      if (SE2->use_empty()) SE2->eraseFromParent();
      changed = true;
    }
    /* 3b. foldCastedBitwiseLogic for SExtInst from i1:
     *     and/or/xor (sext i1 A to iN), (sext i1 B to iN) -> sext (and/or/xor A, B) to iN */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO)
        continue;
      auto Opc = BO->getOpcode();
      if (Opc != llvm::Instruction::And && Opc != llvm::Instruction::Or &&
          Opc != llvm::Instruction::Xor)
        continue;
      auto *SE1 = llvm::dyn_cast<llvm::SExtInst>(BO->getOperand(0));
      auto *SE2 = llvm::dyn_cast<llvm::SExtInst>(BO->getOperand(1));
      if (!SE1 || !SE2 || !SE1->getSrcTy()->isIntegerTy(1) || !SE2->getSrcTy()->isIntegerTy(1))
        continue;
      if (!SE1->hasOneUse() && !SE2->hasOneUse())
        continue;
      llvm::Value *A = SE1->getOperand(0);
      llvm::Value *B = SE2->getOperand(0);
      if (llvm::isa<llvm::CmpInst>(A) && llvm::isa<llvm::BinaryOperator>(B))
        std::swap(A, B);
      if (auto *AI = llvm::dyn_cast<llvm::BinaryOperator>(A);
          AI && AI->hasOneUse() && AI->getParent() == &BB) {
        AI->moveBefore(BO);
      }
      llvm::IRBuilder<> Builder(BO);
      llvm::Value *NewBO = Builder.CreateBinOp(Opc, A, B);
      llvm::Value *NewExt = Builder.CreateSExt(NewBO, BO->getType());
      BO->replaceAllUsesWith(NewExt);
      BO->eraseFromParent();
      if (SE1->use_empty()) SE1->eraseFromParent();
      if (SE2->use_empty()) SE2->eraseFromParent();
      changed = true;
    }
    /* 3c. icmp eq/ne (sext i1 X to iN), 0 -> xor i1 X, true / X */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!K || (!K->isZero() && !K->isMinusOne()))
        continue;
      auto *SE = llvm::dyn_cast<llvm::SExtInst>(IC->getOperand(0));
      if (!SE || !SE->getSrcTy()->isIntegerTy(1))
        continue;
      llvm::Value *X = SE->getOperand(0);
      bool is_pos = (K->isZero() && Pred == llvm::ICmpInst::ICMP_NE) ||
                    (K->isMinusOne() && Pred == llvm::ICmpInst::ICMP_EQ);
      if (is_pos) {
        IC->replaceAllUsesWith(X);
      } else {
        bool all_inv = !IC->use_empty();
        llvm::SmallVector<llvm::User *, 4> Users;
        for (llvm::Use &U : IC->uses()) {
          if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U.getUser());
              SI && U.getOperandNo() == 0) {
            Users.push_back(SI);
          } else if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(U.getUser());
                     BI && BI->isConditional() && U.getOperandNo() == 0) {
            Users.push_back(BI);
          } else {
            all_inv = false;
            break;
          }
        }
        if (all_inv) {
          for (llvm::User *U : Users) {
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U)) {
              SI->setCondition(X);
              SI->swapValues();
            } else if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(U)) {
              BI->setCondition(X);
              BI->swapSuccessors();
            }
          }
        } else {
          llvm::IRBuilder<> Builder(IC);
          IC->replaceAllUsesWith(Builder.CreateNot(X));
        }
      }
      IC->eraseFromParent();
      if (SE->use_empty()) SE->eraseFromParent();
      changed = true;
    }
    /* 3b. icmp eq/ne (and X, Pow2), Pow2 -> icmp ne/eq (and X, Pow2), 0 */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC || !IC->isEquality())
        continue;
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!K || !K->getValue().isPowerOf2())
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And)
        continue;
      auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!Mask || Mask->getValue() != K->getValue())
        continue;
      IC->setPredicate(IC->getInversePredicate());
      IC->setOperand(1, llvm::ConstantInt::get(K->getType(), 0));
      changed = true;
    }
    /* 3d. MaliInstCombiner::visitFMul:
     * fmul [fmf] (select i1 C, float +/-1.0, float -/+1.0), X (1-use select)
     *   -> bitcast i32 (xor i32 (select i1 C, i32 INT_MIN/0, i32 0/INT_MIN), bitcast(X)) to float */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul || !BO->getType()->isFloatTy())
        continue;
      llvm::SelectInst *SI = nullptr;
      llvm::Value *X = nullptr;
      for (unsigned oi = 0; oi < 2; ++oi) {
        if (auto *Cand = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(oi))) {
          auto *CA0 = llvm::dyn_cast<llvm::ConstantFP>(Cand->getTrueValue());
          auto *CB0 = llvm::dyn_cast<llvm::ConstantFP>(Cand->getFalseValue());
          if (CA0 && CB0 &&
              ((CA0->isExactlyValue(-1.0) && CB0->isExactlyValue(1.0)) ||
               (CA0->isExactlyValue(1.0) && CB0->isExactlyValue(-1.0)))) {
            SI = Cand;
            X = BO->getOperand(1 - oi);
            break;
          }
        }
      }
      if (!SI)
        continue;
      auto *CA = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
      auto *CB = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
      bool a_neg1 = CA->isExactlyValue(-1.0);
      bool b_neg1 = CB->isExactlyValue(-1.0);
      llvm::Type *I32Ty = llvm::Type::getInt32Ty(BO->getContext());
      llvm::Value *SignBit = llvm::ConstantInt::get(I32Ty, 0x80000000u);
      llvm::Value *Zero = llvm::ConstantInt::get(I32Ty, 0u);
      llvm::IRBuilder<> BBld(BO);
      llvm::Value *MaskSel = nullptr;
      if (SI->hasOneUse()) {
        llvm::IRBuilder<> SB(SI);
        MaskSel = SB.CreateSelect(
            SI->getCondition(), a_neg1 ? SignBit : Zero, b_neg1 ? SignBit : Zero);
      } else {
        MaskSel = BBld.CreateSelect(
            SI->getCondition(), a_neg1 ? SignBit : Zero, b_neg1 ? SignBit : Zero);
      }
      /* LLVM 15 getComplexity: CastInst (2) < SelectInst (3). When X is a
       * BitCastInst(i32 -> float), bitcast(X) cancels to its i32 source (e.g.
       * SelectInst/LoadInst, complexity 3 == MaskSel), keeping `xor XBits, MaskSel`;
       * when a new BitCastInst is created (complexity 2 < 3), SimplifyCommutative
       * swaps to `xor MaskSel, XBits`. */
      llvm::Value *XBits = nullptr;
      llvm::Value *Xored = nullptr;
      if (auto *XBC = llvm::dyn_cast<llvm::BitCastInst>(X);
          XBC && XBC->getSrcTy() == I32Ty) {
        XBits = XBC->getOperand(0);
        Xored = BBld.CreateXor(XBits, MaskSel);
      } else {
        XBits = BBld.CreateBitCast(X, I32Ty);
        Xored = BBld.CreateXor(MaskSel, XBits);
      }
      llvm::Value *ResF = BBld.CreateBitCast(Xored, BO->getType());
      if (!BO->hasNoSignedZeros()) {
        llvm::Value *IsZero =
            BBld.CreateFCmpOEQ(X, llvm::ConstantFP::get(BO->getType(), 0.0));
        ResF = BBld.CreateSelect(IsZero, X, ResF);
      }
      BO->replaceAllUsesWith(ResF);
      BO->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      changed = true;
    }
    /* 4. icmp eq/ne (sext i1 X to iN), -1 / 0 -> X / !X */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *SE = llvm::dyn_cast<llvm::SExtInst>(IC->getOperand(0));
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!SE || !SE->getSrcTy()->isIntegerTy(1) || !K)
        continue;
      if (!K->isAllOnesValue() && !K->isZero())
        continue;
      bool want_x = (Pred == llvm::ICmpInst::ICMP_EQ) ? K->isAllOnesValue() : K->isZero();
      llvm::Value *X = SE->getOperand(0);
      if (want_x) {
        IC->replaceAllUsesWith(X);
      } else {
        llvm::IRBuilder<> B(IC);
        IC->replaceAllUsesWith(B.CreateNot(X));
      }
      IC->eraseFromParent();
      if (SE->use_empty()) SE->eraseFromParent();
      changed = true;
    }
    /* 4b. llvm.maxnum(fneg X, X) or llvm.maxnum(X, fneg X) -> llvm.fabs(X) */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(&*It++);
      if (!II || II->getIntrinsicID() != llvm::Intrinsic::maxnum)
        continue;
      llvm::Value *A = II->getArgOperand(0), *B = II->getArgOperand(1);
      llvm::Value *X = nullptr;
      llvm::Instruction *FNegI = nullptr;
      if (auto *U = llvm::dyn_cast<llvm::UnaryOperator>(A);
          U && U->getOpcode() == llvm::Instruction::FNeg && U->getOperand(0) == B) {
        X = B;
        FNegI = U;
      } else if (auto *U = llvm::dyn_cast<llvm::UnaryOperator>(B);
                 U && U->getOpcode() == llvm::Instruction::FNeg && U->getOperand(0) == A) {
        X = A;
        FNegI = U;
      }
      if (X) {
        llvm::IRBuilder<> Bld(II);
        llvm::Function *FabsFn = llvm::Intrinsic::getDeclaration(
            F.getParent(), llvm::Intrinsic::fabs, {II->getType()});
        llvm::CallInst *Fabs = Bld.CreateCall(FabsFn, {X});
        Fabs->setFastMathFlags(II->getFastMathFlags());
        II->replaceAllUsesWith(Fabs);
        II->eraseFromParent();
        if (FNegI->use_empty()) FNegI->eraseFromParent();
        changed = true;
      }
    }
    /* 4c. Dominating single-predecessor branch condition equivalence (including
     * commuted `and`/`or`): if BB is the sole false/true target of `br i1 Cond`,
     * simplify `select i1 C, i1 T, i1 F` when T or F is equivalent to Cond. */
    if (llvm::BasicBlock *Pred = BB.getSinglePredecessor()) {
      if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(Pred->getTerminator());
          BI && BI->isConditional() && BI->getSuccessor(0) != BI->getSuccessor(1)) {
        llvm::Value *BrCond = BI->getCondition();
        bool cond_is_true = (BI->getSuccessor(0) == &BB);
        auto is_same_cond = [&](llvm::Value *V) -> bool {
          if (V == BrCond) return true;
          auto *BO1 = llvm::dyn_cast<llvm::BinaryOperator>(BrCond);
          auto *BO2 = llvm::dyn_cast<llvm::BinaryOperator>(V);
          if (BO1 && BO2 && BO1->getOpcode() == BO2->getOpcode() &&
              (BO1->getOpcode() == llvm::Instruction::And ||
               BO1->getOpcode() == llvm::Instruction::Or)) {
            return (BO1->getOperand(0) == BO2->getOperand(0) &&
                    BO1->getOperand(1) == BO2->getOperand(1)) ||
                   (BO1->getOperand(0) == BO2->getOperand(1) &&
                    BO1->getOperand(1) == BO2->getOperand(0));
          }
          return false;
        };
        llvm::Constant *KnownVal = llvm::ConstantInt::getBool(F.getContext(), cond_is_true);
        for (auto It = BB.begin(); It != BB.end();) {
          auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
          if (!SI || !SI->getType()->isIntegerTy(1))
            continue;
          if (is_same_cond(SI->getTrueValue())) {
            SI->setTrueValue(KnownVal);
            changed = true;
          }
          if (is_same_cond(SI->getFalseValue())) {
            SI->setFalseValue(KnownVal);
            changed = true;
          }
        }
      }
    }
    /* 4d. select [fmf] i1 (xor C, true), A, B:
     * - If C is `fcmp nsz nnan olt X, Y` and (A, B) matches (Y, X) or (X, Y)
     *   (fmin/fmax select pattern), invert to `fcmp <fmf> oge X, Y` and copy
     *   FC's FMF onto SI (matching InstCombine visitXor + matchSelectPattern).
     * - Otherwise swap arms and preserve SI's existing FMF (`067f9182`). */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(SI->getCondition());
          Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->hasOneUse()) {
        if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
            One && One->isOne()) {
          llvm::Value *OrigC = Xor->getOperand(0);
          auto *FC = llvm::dyn_cast<llvm::FCmpInst>(OrigC);
          if (FC && FC->getPredicate() == llvm::CmpInst::FCMP_OLT &&
              FC->hasNoSignedZeros() && FC->hasNoNaNs() &&
              SI->getType()->isFloatingPointTy()) {
            llvm::Value *FL = FC->getOperand(0);
            llvm::Value *FR = FC->getOperand(1);
            llvm::Value *ST = SI->getTrueValue();
            llvm::Value *SF = SI->getFalseValue();
            if ((ST == FR && SF == FL) || (ST == FL && SF == FR)) {
              llvm::IRBuilder<> B(SI);
              auto *NewFC = llvm::cast<llvm::FCmpInst>(
                  B.CreateFCmpOGE(FL, FR));
              NewFC->copyFastMathFlags(FC->getFastMathFlags());
              SI->setCondition(NewFC);
              SI->copyFastMathFlags(FC->getFastMathFlags());
              Xor->eraseFromParent();
              changed = true;
              continue;
            }
          }
          SI->setCondition(OrigC);
          SI->swapValues();
          Xor->eraseFromParent();
          changed = true;
        }
      }
    }
    /* 4e. Redundant outer select:
     * select i1 C, (select i1 (and C, X), A, S), B where S = select i1 C, _, B
     * -> inner select (when C is false, `and C, X` is false so inner == S == B). */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Outer = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!Outer)
        continue;
      llvm::Value *C = Outer->getCondition();
      if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(Outer->getTrueValue())) {
        if (auto *And = llvm::dyn_cast<llvm::BinaryOperator>(Inner->getCondition());
            And && And->getOpcode() == llvm::Instruction::And &&
            (And->getOperand(0) == C || And->getOperand(1) == C)) {
          if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Inner->getFalseValue());
              S && S->getCondition() == C && S->getFalseValue() == Outer->getFalseValue()) {
            if (And->hasOneUse() && And->getParent() == Inner->getParent())
              And->moveBefore(Inner);
            Inner->copyFastMathFlags(Outer->getFastMathFlags());
            Outer->replaceAllUsesWith(Inner);
            Outer->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
    /* 5. select C, (select C2, A, S), B where S = select C, _, B -> select (and C, C2), A, S */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Outer = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!Outer)
        continue;
      llvm::Value *C = Outer->getCondition();
      if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(Outer->getTrueValue());
          Inner && Inner->hasOneUse() && Inner->getCondition() != C) {
        llvm::Value *B = Outer->getFalseValue();
        if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Inner->getFalseValue());
            S && S->getCondition() == C && S->getFalseValue() == B) {
          llvm::IRBuilder<> Bld(Outer);
          llvm::Value *NewCond = Bld.CreateAnd(C, Inner->getCondition());
          Outer->setCondition(NewCond);
          Outer->setTrueValue(Inner->getTrueValue());
          Outer->setFalseValue(S);
          Outer->copyFastMathFlags(llvm::FastMathFlags());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Inner->getTrueValue());
            S && S->getCondition() == C && S->getFalseValue() == B) {
          llvm::IRBuilder<> Bld(Outer);
          llvm::Value *NotC2 = Bld.CreateNot(Inner->getCondition());
          llvm::Value *NewCond = Bld.CreateAnd(C, NotC2);
          Outer->setCondition(NewCond);
          Outer->setTrueValue(Inner->getFalseValue());
          Outer->setFalseValue(S);
          Outer->copyFastMathFlags(llvm::FastMathFlags());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
        if (Inner->getTrueValue() == B && can_freely_invert(Inner->getCondition())) {
          llvm::Value *NotC2 = do_freely_invert(Inner->getCondition());
          llvm::IRBuilder<> Bld(Outer);
          llvm::Value *NewCond = Bld.CreateAnd(C, NotC2);
          Outer->setCondition(NewCond);
          Outer->setTrueValue(Inner->getFalseValue());
          Outer->setFalseValue(B);
          Outer->copyFastMathFlags(llvm::FastMathFlags());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

static bool fold_icmp_select_const_and_not_sext(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(IC->getOperand(0));
      auto *K2 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!SI || !K2 || !K2->isZero())
        continue;
      bool const_on_false = llvm::isa<llvm::ConstantInt>(SI->getFalseValue());
      bool const_on_true = llvm::isa<llvm::ConstantInt>(SI->getTrueValue());
      if (const_on_false == const_on_true)
        continue;
      auto *K1 = llvm::cast<llvm::ConstantInt>(
          const_on_false ? SI->getFalseValue() : SI->getTrueValue());
      llvm::Value *VarArm = const_on_false ? SI->getTrueValue() : SI->getFalseValue();
      llvm::Value *BaseBool = nullptr;
      bool var_is_zero_when_true = false;
      llvm::Instruction *XorI = nullptr;
      llvm::Instruction *ExtI = nullptr;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(VarArm);
          BO && BO->getOpcode() == llvm::Instruction::Xor) {
        auto *AllOnes = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        auto *SE = llvm::dyn_cast<llvm::SExtInst>(BO->getOperand(0));
        if (AllOnes && AllOnes->isAllOnesValue() && SE &&
            SE->getSrcTy()->isIntegerTy(1)) {
          BaseBool = SE->getOperand(0);
          var_is_zero_when_true = true;
          XorI = BO;
          ExtI = SE;
        }
      } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(VarArm);
                 SE && SE->getSrcTy()->isIntegerTy(1)) {
        BaseBool = SE->getOperand(0);
        var_is_zero_when_true = false;
        ExtI = SE;
      } else if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(VarArm);
                 ZE && ZE->getSrcTy()->isIntegerTy(1)) {
        BaseBool = ZE->getOperand(0);
        var_is_zero_when_true = false;
        ExtI = ZE;
      }
      if (!BaseBool)
        continue;
      bool is_eq = (Pred == llvm::ICmpInst::ICMP_EQ);
      bool const_res = is_eq ? K1->isZero() : !K1->isZero();
      bool want_base = is_eq ? var_is_zero_when_true : !var_is_zero_when_true;
      llvm::IRBuilder<> B(IC);
      llvm::Value *ArmBool = want_base ? BaseBool : B.CreateNot(BaseBool);
      llvm::Value *C = SI->getCondition();
      llvm::Value *Res = nullptr;
      if (const_on_false) {
        if (!const_res) {
          Res = B.CreateAnd(C, ArmBool);
        } else {
          Res = B.CreateOr(B.CreateNot(C), ArmBool);
        }
      } else {
        if (const_res) {
          Res = B.CreateOr(C, ArmBool);
        } else {
          Res = B.CreateAnd(B.CreateNot(C), ArmBool);
        }
      }
      IC->replaceAllUsesWith(Res);
      IC->eraseFromParent();
      if (SI->use_empty()) SI->eraseFromParent();
      if (XorI && XorI->use_empty()) XorI->eraseFromParent();
      if (ExtI && ExtI->use_empty()) ExtI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::visitSelectInst (foldSelectCastOfConstant) for chained FPExt:
 *   select i1 C, float ConstFP, (fpext half X to float)
 *   -> fpext half (select i1 C, half ConstFP_h, half X) to float
 * when ConstFP converts losslessly to half, FPExt is single-use, and the select
 * is part of a chained select sequence. Also applies complexity swap on fmul/fadd
 * users of the resulting FPExt (complexity 2 < complexity 3). */
static bool can_losslessly_narrow_fp(const llvm::ConstantFP *CFP,
                                     llvm::Type *SrcTy,
                                     llvm::Constant *&OutConst) {
  if (!CFP || !SrcTy || !SrcTy->isFloatingPointTy())
    return false;
  llvm::APFloat Val = CFP->getValueAPF();
  bool LosesInfo = false;
  auto Status = Val.convert(SrcTy->getFltSemantics(),
                            llvm::APFloat::rmNearestTiesToEven, &LosesInfo);
  if (Status != llvm::APFloat::opOK || LosesInfo)
    return false;
  OutConst = llvm::ConstantFP::get(SrcTy, Val);
  return true;
}

static bool fold_select_fpext_const(llvm::Function &F) {
  bool any_changed = false;
  bool iter_changed = true;
  while (iter_changed) {
    iter_changed = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
        if (!SI || !SI->getType()->isFloatingPointTy())
          continue;
        llvm::FPExtInst *Ext = nullptr;
        llvm::ConstantFP *CFP = nullptr;
        bool ext_on_false = false;
        if (auto *E = llvm::dyn_cast<llvm::FPExtInst>(SI->getFalseValue());
            E && E->hasOneUse()) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue())) {
            Ext = E;
            CFP = C;
            ext_on_false = true;
          }
        } else if (auto *E = llvm::dyn_cast<llvm::FPExtInst>(SI->getTrueValue());
                   E && E->hasOneUse()) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue())) {
            Ext = E;
            CFP = C;
            ext_on_false = false;
          }
        }
        if (!Ext || !CFP)
          continue;
        llvm::Type *SrcTy = Ext->getSrcTy();
        llvm::Constant *NarrowC = nullptr;
        if (!can_losslessly_narrow_fp(CFP, SrcTy, NarrowC))
          continue;
        /* Only narrow chained selects (either inner operand is a SelectInst,
         * or sole user is another SelectInst with a losslessly narrowable ConstantFP). */
        bool is_chained = llvm::isa<llvm::SelectInst>(Ext->getOperand(0));
        if (!is_chained && SI->hasOneUse()) {
          if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(*SI->user_begin())) {
            llvm::Value *Other =
                (USI->getTrueValue() == SI) ? USI->getFalseValue() : USI->getTrueValue();
            llvm::Constant *Dummy = nullptr;
            if (auto *UCFP = llvm::dyn_cast<llvm::ConstantFP>(Other);
                UCFP && can_losslessly_narrow_fp(UCFP, SrcTy, Dummy)) {
              is_chained = true;
            }
          }
        }
        if (!is_chained)
          continue;
        llvm::Value *SrcV = Ext->getOperand(0);
        llvm::Value *NewT = ext_on_false ? NarrowC : SrcV;
        llvm::Value *NewF = ext_on_false ? SrcV : NarrowC;
        llvm::SelectInst *NewSel =
            llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", SI);
        auto *NewExt = new llvm::FPExtInst(NewSel, SI->getType(), "", SI);
        SI->replaceAllUsesWith(NewExt);
        SI->eraseFromParent();
        if (Ext->use_empty())
          Ext->eraseFromParent();
        /* Complexity canonicalization: FPExt (2) on LHS vs complexity-3 RHS. */
        for (llvm::User *U : NewExt->users()) {
          auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(U);
          if (!BO || (BO->getOpcode() != llvm::Instruction::FMul &&
                      BO->getOpcode() != llvm::Instruction::FAdd))
            continue;
          if (BO->getOperand(0) == NewExt) {
            llvm::Value *RHS = BO->getOperand(1);
            if (llvm::isa<llvm::CallInst>(RHS) ||
                llvm::isa<llvm::BinaryOperator>(RHS) ||
                llvm::isa<llvm::SelectInst>(RHS) ||
                llvm::isa<llvm::PHINode>(RHS) ||
                llvm::isa<llvm::ExtractElementInst>(RHS)) {
              BO->swapOperands();
            }
          }
        }
        iter_changed = true;
        any_changed = true;
      }
    }
  }
  return any_changed;
}

/* SimplifyDemandedVectorElts / visitTrunc:
 *   %bc_f = bitcast float %x to <2 x half>
 *   %ie0  = insertelement <2 x half> undef, half %h, i32/i64 0
 *   %ie1  = insertelement <2 x half> %ie0, half undef, i32/i64 1   (optional)
 *   %shuf = shufflevector <2 x half> %ie1, <2 x half> %bc_f, <2 x i32> <i32 0, i32 3>
 *   %bc_i = bitcast <2 x half> %shuf to i32
 *   %tr   = trunc i32 %bc_i to i16
 * Only lane 0 is demanded -> replace %tr with:
 *   %ie0' = insertelement <2 x half> undef, half %h, i64 0
 *   %bc_v = bitcast <2 x half> %ie0' to <2 x i16>
 *   %tr'  = extractelement <2 x i16> %bc_v, i64 0
 * and erase dead %bc_i, %shuf, %ie1, %bc_f. */
static bool fold_trunc_bitcast_v2f16_shuffle(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *TI = llvm::dyn_cast<llvm::TruncInst>(&*It++);
      if (!TI || !TI->getDestTy()->isIntegerTy(16) ||
          !TI->getSrcTy()->isIntegerTy(32))
        continue;
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(TI->getOperand(0));
      if (!BC || !BC->hasOneUse())
        continue;
      auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(BC->getSrcTy());
      if (!VTy || VTy->getNumElements() != 2 ||
          !VTy->getElementType()->isHalfTy())
        continue;
      auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(BC->getOperand(0));
      if (!SV || !SV->hasOneUse())
        continue;
      auto Mask = SV->getShuffleMask();
      if (Mask.size() != 2 || Mask[0] != 0)
        continue;
      llvm::Value *Op0 = SV->getOperand(0);
      llvm::Value *Op1 = SV->getOperand(1);
      llvm::InsertElementInst *IE1 = nullptr;
      llvm::InsertElementInst *IE0 = nullptr;
      if (auto *I1 = llvm::dyn_cast<llvm::InsertElementInst>(Op0)) {
        auto *Idx1 = llvm::dyn_cast<llvm::ConstantInt>(I1->getOperand(2));
        if (Idx1 && Idx1->getZExtValue() == 1 &&
            llvm::isa<llvm::UndefValue>(I1->getOperand(1))) {
          IE1 = I1;
          IE0 = llvm::dyn_cast<llvm::InsertElementInst>(I1->getOperand(0));
        } else if (Idx1 && Idx1->getZExtValue() == 0) {
          IE0 = I1;
        }
      }
      if (!IE0 || !llvm::isa<llvm::UndefValue>(IE0->getOperand(0)))
        continue;
      auto *Idx0 = llvm::dyn_cast<llvm::ConstantInt>(IE0->getOperand(2));
      if (!Idx0 || Idx0->getZExtValue() != 0)
        continue;
      llvm::LLVMContext &Ctx = F.getContext();
      llvm::Type *I64Ty = llvm::Type::getInt64Ty(Ctx);
      llvm::Type *V2I16Ty = llvm::FixedVectorType::get(llvm::Type::getInt16Ty(Ctx), 2);
      IE0->setOperand(2, llvm::ConstantInt::get(I64Ty, 0));
      llvm::IRBuilder<> B(TI);
      llvm::Value *BCVec = B.CreateBitCast(IE0, V2I16Ty);
      llvm::Value *Ext = B.CreateExtractElement(BCVec, llvm::ConstantInt::get(I64Ty, 0));
      TI->replaceAllUsesWith(Ext);
      TI->eraseFromParent();
      if (BC->use_empty()) BC->eraseFromParent();
      if (SV->use_empty()) SV->eraseFromParent();
      if (IE1 && IE1->use_empty()) IE1->eraseFromParent();
      if (auto *Op1I = llvm::dyn_cast<llvm::Instruction>(Op1);
          Op1I && Op1I->use_empty() && !Op1I->mayHaveSideEffects())
        Op1I->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* SimplifyDemandedBits for ashr/lshr (and X, C), ShiftAmt -> ashr/lshr X, ShiftAmt
 * when C has all bits >= ShiftAmt set (the masked-off low bits are shifted out). */
static bool fold_shr_of_redundant_and(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || (BO->getOpcode() != llvm::Instruction::AShr &&
                  BO->getOpcode() != llvm::Instruction::LShr))
        continue;
      auto *ShiftCI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      auto *BitBO = llvm::dyn_cast<llvm::BinaryOperator>(BO->getOperand(0));
      if (!ShiftCI || !BitBO ||
          (BitBO->getOpcode() != llvm::Instruction::And &&
           BitBO->getOpcode() != llvm::Instruction::Or &&
           BitBO->getOpcode() != llvm::Instruction::Xor))
        continue;
      auto *MaskCI = llvm::dyn_cast<llvm::ConstantInt>(BitBO->getOperand(1));
      if (!MaskCI)
        continue;
      unsigned BW = BO->getType()->getScalarSizeInBits();
      uint64_t Sh = ShiftCI->getZExtValue();
      if (Sh == 0 || Sh >= BW)
        continue;
      llvm::APInt Demanded = llvm::APInt::getHighBitsSet(BW, BW - Sh);
      bool redundant = (BitBO->getOpcode() == llvm::Instruction::And)
                           ? Demanded.isSubsetOf(MaskCI->getValue())
                           : !Demanded.intersects(MaskCI->getValue());
      if (redundant) {
        BO->setOperand(0, BitBO->getOperand(0));
        if (BitBO->use_empty())
          BitBO->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}

/* Fold `lshr (shl nuw X, k), k` -> `X`, `trunc (zext X to i32) to i16` -> `X`,
 * `icmp sgt i32 (zext i16 X to i32), 32767` -> `icmp slt i16 X, 0` (and canonicalize
 * `select (icmp slt X, 0), A, B` -> `select (icmp sgt X, -1), B, A`), and infer `nsw`
 * on i32 add/sub with i16-zext bounded operands. */
/* Upstream LLVM 15 InstCombinerImpl::visitAShr (exact flag) + visitShl:
 * 1) Set `exact` on `ashr X, C` when KnownBits proves C trailing zero bits in X.
 * 2) Fold `shl (zext (lshr X, C)), C` -> `zext (and X, ~((1<<C)-1))` (or `zext X`
 *    when X already has >= C trailing zero bits). */
static bool fold_ashr_exact_and_shl_zext_lshr(llvm::Function &F, const llvm::DataLayout &DL) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *I = &*It++;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I);
          BO && BO->getOpcode() == llvm::Instruction::AShr && !BO->isExact() &&
          BO->getType()->isIntegerTy()) {
        if (auto *ShiftCI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
          unsigned BW = BO->getType()->getIntegerBitWidth();
          uint64_t Sh = ShiftCI->getZExtValue();
          if (Sh > 0 && Sh < BW) {
            llvm::KnownBits KB = llvm::computeKnownBits(BO->getOperand(0), DL);
            if (KB.countMinTrailingZeros() >= Sh) {
              BO->setIsExact(true);
              changed = true;
            }
          }
        }
      } else if (auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(I);
                 Shl && Shl->getOpcode() == llvm::Instruction::Shl &&
                 Shl->getType()->isIntegerTy()) {
        auto *ShlCI = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
        auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(Shl->getOperand(0));
        if (!ShlCI || !ZE || !ZE->hasOneUse() || !ZE->getSrcTy()->isIntegerTy())
          continue;
        auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(ZE->getOperand(0));
        if (!LShr || LShr->getOpcode() != llvm::Instruction::LShr || !LShr->hasOneUse())
          continue;
        auto *LShrCI = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
        if (!LShrCI || LShrCI->getZExtValue() != ShlCI->getZExtValue())
          continue;
        unsigned SrcBW = LShr->getType()->getIntegerBitWidth();
        uint64_t Sh = ShlCI->getZExtValue();
        if (Sh == 0 || Sh >= SrcBW)
          continue;
        llvm::Value *X = LShr->getOperand(0);
        llvm::KnownBits KB = llvm::computeKnownBits(X, DL);
        llvm::IRBuilder<> B(Shl);
        llvm::Value *Masked = X;
        if (KB.countMinTrailingZeros() < Sh) {
          llvm::APInt Mask = llvm::APInt::getHighBitsSet(SrcBW, SrcBW - Sh);
          Masked = B.CreateAnd(X, llvm::ConstantInt::get(LShr->getType(), Mask));
        }
        llvm::Value *NewZE = B.CreateZExt(Masked, Shl->getType());
        Shl->replaceAllUsesWith(NewZE);
        Shl->eraseFromParent();
        if (ZE->use_empty()) ZE->eraseFromParent();
        if (LShr->use_empty()) LShr->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}

/* Upstream LLVM 15 InstCombinerImpl::visitLShr:
 *   lshr (shl X, (select C, C1, C2)), K  (with C1 < K, C2 < K)
 *   -> and (lshr X, (select C, K-C1, K-C2)), ((1 << (BW-K)) - 1) */
static bool fold_lshr_of_shl_select_consts(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!LShr || LShr->getOpcode() != llvm::Instruction::LShr ||
          !LShr->getType()->isIntegerTy())
        continue;
      auto *KCI = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
      auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(LShr->getOperand(0));
      if (!KCI || !Shl || Shl->getOpcode() != llvm::Instruction::Shl || !Shl->hasOneUse())
        continue;
      auto *Sel = llvm::dyn_cast<llvm::SelectInst>(Shl->getOperand(1));
      if (!Sel || !Sel->hasOneUse())
        continue;
      auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Sel->getTrueValue());
      auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(Sel->getFalseValue());
      if (!C1 || !C2)
        continue;
      unsigned BW = LShr->getType()->getIntegerBitWidth();
      uint64_t K = KCI->getZExtValue();
      uint64_t V1 = C1->getZExtValue();
      uint64_t V2 = C2->getZExtValue();
      if (K == 0 || K >= BW || V1 >= K || V2 >= K)
        continue;
      llvm::IRBuilder<> B(LShr);
      llvm::Type *Ty = LShr->getType();
      llvm::Value *NewSel = B.CreateSelect(
          Sel->getCondition(),
          llvm::ConstantInt::get(Ty, K - V1),
          llvm::ConstantInt::get(Ty, K - V2));
      llvm::Value *NewLShr = B.CreateLShr(Shl->getOperand(0), NewSel);
      llvm::APInt Mask = llvm::APInt::getLowBitsSet(BW, BW - K);
      llvm::Value *NewAnd = B.CreateAnd(NewLShr, llvm::ConstantInt::get(Ty, Mask));
      LShr->replaceAllUsesWith(NewAnd);
      LShr->eraseFromParent();
      if (Shl->use_empty()) Shl->eraseFromParent();
      if (Sel->use_empty()) Sel->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Upstream LLVM 15 InstCombinerImpl::visitTrunc -> canEvaluateTruncated:
 * Narrow single-use add/sub/mul/and/or/xor trees into DstTy when either
 * (a) a leaf is zext/sext from DstTy, or (b) DstTy is legal (i16) with >=2 binops
 * and at most 1 non-constant leaf (same op count, narrower arithmetic). */
static bool can_eval_truncated(llvm::Value *V, llvm::Type *DstTy, int depth,
                               bool &has_ext_leaf, int &num_binops, int &num_trunc_leaves) {
  if (depth > 4) return false;
  if (llvm::isa<llvm::ConstantInt>(V)) return true;
  if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(V)) {
    if (ZE->getSrcTy() == DstTy) { has_ext_leaf = true; return true; }
    num_trunc_leaves++;
    return true;
  }
  if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(V)) {
    if (SE->getSrcTy() == DstTy) { has_ext_leaf = true; return true; }
    num_trunc_leaves++;
    return true;
  }
  auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (BO && BO->hasOneUse()) {
    switch (BO->getOpcode()) {
      case llvm::Instruction::Add:
      case llvm::Instruction::Sub:
      case llvm::Instruction::Mul:
      case llvm::Instruction::And:
      case llvm::Instruction::Or:
      case llvm::Instruction::Xor:
        num_binops++;
        return can_eval_truncated(BO->getOperand(0), DstTy, depth + 1, has_ext_leaf, num_binops, num_trunc_leaves) &&
               can_eval_truncated(BO->getOperand(1), DstTy, depth + 1, has_ext_leaf, num_binops, num_trunc_leaves);
      default:
        break;
    }
  }
  num_trunc_leaves++;
  return true;
}

static llvm::Value *eval_truncated(llvm::Value *V, llvm::Type *DstTy, llvm::IRBuilder<> &B,
                                   std::vector<llvm::Instruction *> &dead) {
  if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V))
    return llvm::ConstantInt::get(DstTy, CI->getValue().trunc(DstTy->getIntegerBitWidth()));
  if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(V)) {
    if (ZE->getSrcTy() == DstTy) {
      dead.push_back(ZE);
      return ZE->getOperand(0);
    }
  }
  if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(V)) {
    if (SE->getSrcTy() == DstTy) {
      dead.push_back(SE);
      return SE->getOperand(0);
    }
  }
  auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (BO && BO->hasOneUse()) {
    switch (BO->getOpcode()) {
      case llvm::Instruction::Add:
      case llvm::Instruction::Sub:
      case llvm::Instruction::Mul:
      case llvm::Instruction::And:
      case llvm::Instruction::Or:
      case llvm::Instruction::Xor: {
        llvm::Value *L = eval_truncated(BO->getOperand(0), DstTy, B, dead);
        llvm::Value *R = eval_truncated(BO->getOperand(1), DstTy, B, dead);
        dead.push_back(BO);
        return B.CreateBinOp(BO->getOpcode(), L, R);
      }
      default:
        break;
    }
  }
  return B.CreateTrunc(V, DstTy);
}

static bool fold_trunc_narrow_binop(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *TI = llvm::dyn_cast<llvm::TruncInst>(&*It++);
      if (!TI || !TI->getType()->isIntegerTy() || !TI->getSrcTy()->isIntegerTy())
        continue;
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(TI->getOperand(0));
      if (!BO || !BO->hasOneUse())
        continue;
      bool has_ext_leaf = false;
      int num_binops = 0, num_trunc_leaves = 0;
      if (!can_eval_truncated(BO, TI->getType(), 0, has_ext_leaf, num_binops, num_trunc_leaves))
        continue;
      bool profitable = (has_ext_leaf && num_trunc_leaves == 0) ||
                        (TI->getType()->getIntegerBitWidth() == 16 && num_binops >= 2 && num_trunc_leaves == 1);
      if (!profitable)
        continue;
      llvm::IRBuilder<> B(TI);
      std::vector<llvm::Instruction *> dead;
      llvm::Value *NewV = eval_truncated(BO, TI->getType(), B, dead);
      TI->replaceAllUsesWith(NewV);
      TI->eraseFromParent();
      for (auto RIt = dead.rbegin(); RIt != dead.rend(); ++RIt) {
        if ((*RIt)->use_empty())
          (*RIt)->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

/* Upstream LLVM 15 InstCombinerImpl::visitAnd:
 *   and (xor (ashr X, BW-1), -1), Y -> select (icmp slt X, 0), 0, Y  (when xor has one use)
 *   and (ashr X, BW-1), Y           -> select (icmp slt X, 0), Y, 0  (when ashr has one use) */
static bool fold_and_signmask_ashr_to_select(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And ||
          !AndI->getType()->isIntegerTy())
        continue;
      unsigned BW = AndI->getType()->getIntegerBitWidth();
      if (BW < 2) continue;
      bool matched = false;
      for (unsigned oi = 0; oi < 2 && !matched; ++oi) {
        llvm::Value *Op = AndI->getOperand(oi);
        llvm::Value *Other = AndI->getOperand(1 - oi);
        if (auto *XorI = llvm::dyn_cast<llvm::BinaryOperator>(Op);
            XorI && XorI->getOpcode() == llvm::Instruction::Xor && XorI->hasOneUse()) {
          llvm::BinaryOperator *AShr = nullptr;
          if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(XorI->getOperand(1));
              CI && CI->isAllOnesValue())
            AShr = llvm::dyn_cast<llvm::BinaryOperator>(XorI->getOperand(0));
          else if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(XorI->getOperand(0));
                   CI && CI->isAllOnesValue())
            AShr = llvm::dyn_cast<llvm::BinaryOperator>(XorI->getOperand(1));
          if (AShr && AShr->getOpcode() == llvm::Instruction::AShr) {
            if (auto *ShCI = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
                ShCI && ShCI->getZExtValue() == BW - 1) {
              llvm::IRBuilder<> B(AndI);
              llvm::Value *Zero = llvm::ConstantInt::get(AndI->getType(), 0);
              llvm::Value *Cmp = B.CreateICmpSLT(AShr->getOperand(0), Zero);
              llvm::Value *Sel = B.CreateSelect(Cmp, Zero, Other);
              AndI->replaceAllUsesWith(Sel);
              AndI->eraseFromParent();
              if (XorI->use_empty()) XorI->eraseFromParent();
              if (AShr->use_empty()) AShr->eraseFromParent();
              changed = true;
              matched = true;
            }
          }
        } else if (auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(Op);
                   AShr && AShr->getOpcode() == llvm::Instruction::AShr && AShr->hasOneUse()) {
          if (auto *ShCI = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
              ShCI && ShCI->getZExtValue() == BW - 1) {
            llvm::IRBuilder<> B(AndI);
            llvm::Value *Zero = llvm::ConstantInt::get(AndI->getType(), 0);
            llvm::Value *Cmp = B.CreateICmpSLT(AShr->getOperand(0), Zero);
            llvm::Value *Sel = B.CreateSelect(Cmp, Other, Zero);
            AndI->replaceAllUsesWith(Sel);
            AndI->eraseFromParent();
            if (AShr->use_empty()) AShr->eraseFromParent();
            changed = true;
            matched = true;
          }
        }
      }
    }
  }
  return changed;
}

static bool fold_zext16_and_shift_identities(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *I = &*It++;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I);
          BO && BO->getOpcode() == llvm::Instruction::LShr) {
        auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(BO->getOperand(0));
        auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        if (Shl && Shl->getOpcode() == llvm::Instruction::Shl && Shl->hasNoUnsignedWrap() && C1) {
          auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
          if (C0 && C0->getValue() == C1->getValue()) {
            BO->replaceAllUsesWith(Shl->getOperand(0));
            BO->eraseFromParent();
            if (Shl->use_empty()) Shl->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
      if (auto *TI = llvm::dyn_cast<llvm::TruncInst>(I)) {
        if (auto *ZI = llvm::dyn_cast<llvm::ZExtInst>(TI->getOperand(0));
            ZI && ZI->getSrcTy() == TI->getDestTy()) {
          TI->replaceAllUsesWith(ZI->getOperand(0));
          TI->eraseFromParent();
          if (ZI->use_empty()) ZI->eraseFromParent();
          changed = true;
          continue;
        }
      }
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(I);
          IC && IC->getPredicate() == llvm::ICmpInst::ICMP_SGT) {
        auto *ZI = llvm::dyn_cast<llvm::ZExtInst>(IC->getOperand(0));
        auto *CI = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
        if (ZI && ZI->getSrcTy()->isIntegerTy(16) && ZI->getDestTy()->isIntegerTy(32) &&
            CI && CI->getSExtValue() == 32767) {
          llvm::IRBuilder<> B(IC);
          llvm::Value *X = ZI->getOperand(0);
          llvm::Type *I16 = X->getType();
          if (IC->hasOneUse()) {
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(*IC->user_begin());
                SI && SI->getCondition() == IC) {
              llvm::Value *NewIC = B.CreateICmpSGT(X, llvm::ConstantInt::getSigned(I16, -1));
              SI->setCondition(NewIC);
              SI->swapValues();
              IC->eraseFromParent();
              changed = true;
              continue;
            }
          }
          llvm::Value *NewIC = B.CreateICmpSLT(X, llvm::ConstantInt::get(I16, 0));
          IC->replaceAllUsesWith(NewIC);
          IC->eraseFromParent();
          changed = true;
          continue;
        }
      }
      /* Infer nsw on i32 add/sub with zext-i16 (range [0, 65535]) operands. */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I);
          BO && BO->getType()->isIntegerTy(32) && !BO->hasNoSignedWrap() &&
          (BO->getOpcode() == llvm::Instruction::Add || BO->getOpcode() == llvm::Instruction::Sub)) {
        auto is_bounded_i32 = [](llvm::Value *V, int64_t &lo, int64_t &hi) -> bool {
          if (auto *ZI = llvm::dyn_cast<llvm::ZExtInst>(V);
              ZI && ZI->getSrcTy()->isIntegerTy(16)) {
            lo = 0; hi = 65535; return true;
          }
          if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(V)) {
            auto get_arm = [](llvm::Value *A, int64_t &alo, int64_t &ahi) -> bool {
              if (auto *ABO = llvm::dyn_cast<llvm::BinaryOperator>(A)) {
                if (ABO->getOpcode() == llvm::Instruction::Sub) {
                  auto *C = llvm::dyn_cast<llvm::ConstantInt>(ABO->getOperand(0));
                  auto *Z = llvm::dyn_cast<llvm::ZExtInst>(ABO->getOperand(1));
                  if (C && Z && Z->getSrcTy()->isIntegerTy(16)) {
                    int64_t cv = C->getSExtValue();
                    alo = cv - 65535; ahi = cv; return true;
                  }
                } else if (ABO->getOpcode() == llvm::Instruction::Add) {
                  auto *Z = llvm::dyn_cast<llvm::ZExtInst>(ABO->getOperand(0));
                  auto *C = llvm::dyn_cast<llvm::ConstantInt>(ABO->getOperand(1));
                  if (C && Z && Z->getSrcTy()->isIntegerTy(16)) {
                    int64_t cv = C->getSExtValue();
                    alo = cv; ahi = cv + 65535; return true;
                  }
                }
              }
              return false;
            };
            int64_t tlo, thi, flo, fhi;
            if (get_arm(SI->getTrueValue(), tlo, thi) && get_arm(SI->getFalseValue(), flo, fhi)) {
              lo = std::min(tlo, flo); hi = std::max(thi, fhi); return true;
            }
          }
          return false;
        };
        int64_t lo = 0, hi = 0;
        constexpr int64_t I32_MIN = -2147483648LL;
        constexpr int64_t I32_MAX = 2147483647LL;
        if (BO->getOpcode() == llvm::Instruction::Add) {
          auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          if (C && is_bounded_i32(BO->getOperand(0), lo, hi)) {
            int64_t cv = C->getSExtValue();
            if (lo + cv >= I32_MIN && hi + cv <= I32_MAX) {
              BO->setHasNoSignedWrap(true);
              changed = true;
            }
          }
        } else if (BO->getOpcode() == llvm::Instruction::Sub) {
          auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
          if (C && is_bounded_i32(BO->getOperand(1), lo, hi)) {
            int64_t cv = C->getSExtValue();
            if (cv - hi >= I32_MIN && cv - lo <= I32_MAX) {
              BO->setHasNoSignedWrap(true);
              changed = true;
            }
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::foldOpIntoSelect(FMul) post-pass:
 * fmul nsz nnan/malinnan X, (single-use select C, 1.0, 0.0) -> select [FMF] C, X, 0.0 */
/* InstCombinerImpl::visitExtractElementInst / visitInsertElementInst:
 * Canonicalize constant integer lane indices (`i32 K` -> `i64 K`) to match
 * DataLayout pointer/index bitwidth (64-bit) directly in native C++ MaliIC. */
static bool canonicalize_vec_index_i64(llvm::Function &F) {
  bool changed = false;
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(&I)) {
        if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(EE->getIndexOperand());
            CI && CI->getBitWidth() != 64 && !CI->isNegative()) {
          EE->setOperand(1, llvm::ConstantInt::get(I64Ty, CI->getZExtValue()));
          changed = true;
        }
      } else if (auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(&I)) {
        if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(IE->getOperand(2));
            CI && CI->getBitWidth() != 64 && !CI->isNegative()) {
          IE->setOperand(2, llvm::ConstantInt::get(I64Ty, CI->getZExtValue()));
          changed = true;
        }
      }
    }
  }
  return changed;
}

static bool fold_fmul_select_one_zero_post(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      if (!BO->hasNoSignedZeros() || !BO->hasNoNaNs())
        continue;
      llvm::SelectInst *SI = nullptr;
      llvm::Value *Other = nullptr;
      if (auto *S = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(1))) {
        SI = S;
        Other = BO->getOperand(0);
      } else if (auto *S = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(0))) {
        SI = S;
        Other = BO->getOperand(1);
      }
      if (!SI || !SI->hasOneUse())
        continue;
      if (llvm::isa<llvm::SelectInst>(Other))
        continue;
      if (!Other->hasOneUse() && !llvm::isa<llvm::ExtractElementInst>(Other))
        continue;
      auto *CT = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
      auto *CF = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
      if (!CT || !CF)
        continue;
      llvm::Value *NewT = nullptr;
      llvm::Value *NewF = nullptr;
      if (CT->isExactlyValue(1.0) && CF->isZero()) {
        NewT = Other;
        NewF = CF;
      } else if (CT->isZero() && CF->isExactlyValue(1.0)) {
        NewT = CT;
        NewF = Other;
      } else {
        continue;
      }
      auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", BO);
      NewSel->copyFastMathFlags(BO);
      BO->replaceAllUsesWith(NewSel);
      BO->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::visitZExt + visitOr:
 * 1) zext i1 (icmp eq (and iN X, 1), 0) to iN -> xor iN (and iN X, 1), 1
 * 2) or i1 (icmp ne (and iN X, C1), 0), (icmp ne (and iN X, C2), 0)
 *    -> icmp ne (and iN X, C1 | C2), 0 */
static bool fold_zext_and1_and_or_icmps(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(&I)) {
        if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(ZE->getOperand(0));
            IC && IC->getPredicate() == llvm::ICmpInst::ICMP_EQ) {
          auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
          auto *And = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
          if (Zero && Zero->isZero() && And &&
              And->getOpcode() == llvm::Instruction::And &&
              And->getType() == ZE->getType()) {
            if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(And->getOperand(1));
                One && One->isOne()) {
              llvm::IRBuilder<> B(ZE);
              llvm::Value *Xor = B.CreateXor(And, One);
              ZE->replaceAllUsesWith(Xor);
              ZE->eraseFromParent();
              if (IC->use_empty())
                IC->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }
      if (auto *Or = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Or && Or->getOpcode() == llvm::Instruction::Or &&
          Or->getType()->isIntegerTy(1)) {
        auto match_and_ne_zero = [](llvm::Value *V, llvm::Value *&X,
                                    llvm::ConstantInt *&C,
                                    llvm::BinaryOperator *&AndI,
                                    llvm::ICmpInst *&IC) -> bool {
          IC = llvm::dyn_cast<llvm::ICmpInst>(V);
          if (!IC || !IC->hasOneUse() ||
              IC->getPredicate() != llvm::ICmpInst::ICMP_NE)
            return false;
          auto *Z = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
          if (!Z || !Z->isZero())
            return false;
          AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
          if (!AndI || !AndI->hasOneUse() ||
              AndI->getOpcode() != llvm::Instruction::And)
            return false;
          C = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
          if (!C)
            return false;
          X = AndI->getOperand(0);
          return true;
        };
        llvm::Value *X1 = nullptr, *X2 = nullptr;
        llvm::ConstantInt *C1 = nullptr, *C2 = nullptr;
        llvm::BinaryOperator *And1 = nullptr, *And2 = nullptr;
        llvm::ICmpInst *IC1 = nullptr, *IC2 = nullptr;
        if (match_and_ne_zero(Or->getOperand(0), X1, C1, And1, IC1) &&
            match_and_ne_zero(Or->getOperand(1), X2, C2, And2, IC2) &&
            X1 == X2) {
          llvm::APInt Mask = C1->getValue() | C2->getValue();
          llvm::IRBuilder<> B(Or);
          llvm::Value *NewAnd = B.CreateAnd(X1, llvm::ConstantInt::get(X1->getType(), Mask));
          llvm::BranchInst *OnlyBr = nullptr;
          if (Or->hasOneUse()) {
            if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(*Or->user_begin());
                BI && BI->isConditional() && BI->getCondition() == Or) {
              OnlyBr = BI;
            }
          }
          llvm::Value *NewIC = OnlyBr
              ? B.CreateICmpEQ(NewAnd, llvm::ConstantInt::get(X1->getType(), 0))
              : B.CreateICmpNE(NewAnd, llvm::ConstantInt::get(X1->getType(), 0));
          if (OnlyBr)
            OnlyBr->swapSuccessors();
          Or->replaceAllUsesWith(NewIC);
          Or->eraseFromParent();
          if (IC1->use_empty()) IC1->eraseFromParent();
          if (IC2->use_empty()) IC2->eraseFromParent();
          if (And1->use_empty()) And1->eraseFromParent();
          if (And2->use_empty()) And2->eraseFromParent();
          changed = true;
          continue;
        }
      }
      /* 3a) InstCombinerImpl::visitLShr:
       *     lshr (single-use shl X, C1), C2 (C2 > C1)
       *     -> and (lshr X, C2 - C1), ((1 << (BW - C2)) - 1) */
      if (auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          LShr && LShr->getOpcode() == llvm::Instruction::LShr) {
        auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
        auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(LShr->getOperand(0));
        if (C2 && Shl && Shl->hasOneUse() &&
            Shl->getOpcode() == llvm::Instruction::Shl) {
          if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1))) {
            unsigned bw = LShr->getType()->getIntegerBitWidth();
            uint64_t v1 = C1->getZExtValue();
            uint64_t v2 = C2->getZExtValue();
            if (v1 > 0 && v2 > v1 && v2 < bw) {
              llvm::IRBuilder<> B(LShr);
              llvm::Value *NewShr = B.CreateLShr(
                  Shl->getOperand(0),
                  llvm::ConstantInt::get(LShr->getType(), v2 - v1));
              llvm::APInt Mask = llvm::APInt::getLowBitsSet(bw, bw - v2);
              llvm::Value *NewAnd = B.CreateAnd(
                  NewShr, llvm::ConstantInt::get(LShr->getType(), Mask));
              LShr->replaceAllUsesWith(NewAnd);
              LShr->eraseFromParent();
              if (Shl->use_empty())
                Shl->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }
      /* 3a2) InstCombinerImpl::visitShl:
       *      shl (add (shl X, C1), C2), C3 (C1 + C3 < BW)
       *      -> add (shl X, C1 + C3), (C2 << C3). */
      if (auto *ShlOut = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          ShlOut && ShlOut->getOpcode() == llvm::Instruction::Shl) {
        auto *C3 = llvm::dyn_cast<llvm::ConstantInt>(ShlOut->getOperand(1));
        auto *AddI = llvm::dyn_cast<llvm::BinaryOperator>(ShlOut->getOperand(0));
        if (C3 && AddI && AddI->getOpcode() == llvm::Instruction::Add) {
          auto *ShlIn = llvm::dyn_cast<llvm::BinaryOperator>(AddI->getOperand(0));
          auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(AddI->getOperand(1));
          if (ShlIn && C2 && ShlIn->getOpcode() == llvm::Instruction::Shl) {
            if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(ShlIn->getOperand(1))) {
              unsigned bw = ShlOut->getType()->getIntegerBitWidth();
              uint64_t v1 = C1->getZExtValue();
              uint64_t v3 = C3->getZExtValue();
              if (v1 > 0 && v3 > 0 && v1 + v3 < bw) {
                llvm::IRBuilder<> B(ShlOut);
                llvm::IRBuilder<> BShl(
                    (AddI->hasOneUse() && ShlIn->hasOneUse()) ? ShlIn : ShlOut);
                llvm::Value *NewShl = BShl.CreateShl(
                    ShlIn->getOperand(0),
                    llvm::ConstantInt::get(ShlOut->getType(), v1 + v3));
                llvm::APInt ShiftedC2 = C2->getValue().shl(v3);
                llvm::Value *NewAdd = B.CreateAdd(
                    NewShl, llvm::ConstantInt::get(ShlOut->getType(), ShiftedC2));
                ShlOut->replaceAllUsesWith(NewAdd);
                ShlOut->eraseFromParent();
                if (AddI->use_empty()) {
                  AddI->eraseFromParent();
                  if (ShlIn->use_empty())
                    ShlIn->eraseFromParent();
                }
                changed = true;
                continue;
              }
            }
          }
        }
      }
      /* 3a3) InstCombinerImpl::visitAdd:
       *      add (single-use add X, C1), C2 -> add X, (C1 + C2). */
      if (auto *AddOut = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          AddOut && AddOut->getOpcode() == llvm::Instruction::Add) {
        auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(AddOut->getOperand(1));
        auto *AddIn = llvm::dyn_cast<llvm::BinaryOperator>(AddOut->getOperand(0));
        if (C2 && AddIn && AddIn->hasOneUse() &&
            AddIn->getOpcode() == llvm::Instruction::Add) {
          if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(AddIn->getOperand(1))) {
            if (auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(AddIn->getOperand(0));
                Shl && Shl->getOpcode() == llvm::Instruction::Shl &&
                Shl->hasOneUse() && Shl->getNextNode() == AddIn &&
                AddIn->getParent() == AddOut->getParent()) {
              Shl->moveBefore(AddOut);
            }
            llvm::IRBuilder<> B(AddOut);
            llvm::Value *NewAdd = B.CreateAdd(
                AddIn->getOperand(0),
                llvm::ConstantInt::get(AddOut->getType(), C1->getValue() + C2->getValue()));
            AddOut->replaceAllUsesWith(NewAdd);
            AddOut->eraseFromParent();
            if (AddIn->use_empty())
              AddIn->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
      /* 3b) InstCombinerImpl::visitXor:
       *     xor (single-use and A, B), B -> and (xor A, -1), B */
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Xor && Xor->getOpcode() == llvm::Instruction::Xor &&
          Xor->getType()->isIntegerTy() && !Xor->getType()->isIntegerTy(1)) {
        llvm::BinaryOperator *AndI = nullptr;
        llvm::Value *Other = nullptr;
        if (auto *A = llvm::dyn_cast<llvm::BinaryOperator>(Xor->getOperand(0));
            A && A->hasOneUse() && A->getOpcode() == llvm::Instruction::And) {
          AndI = A;
          Other = Xor->getOperand(1);
        } else if (auto *A = llvm::dyn_cast<llvm::BinaryOperator>(Xor->getOperand(1));
                   A && A->hasOneUse() && A->getOpcode() == llvm::Instruction::And) {
          AndI = A;
          Other = Xor->getOperand(0);
        }
        if (AndI && (AndI->getOperand(0) == Other || AndI->getOperand(1) == Other)) {
          llvm::Value *NonOther = (AndI->getOperand(0) == Other) ? AndI->getOperand(1) : AndI->getOperand(0);
          llvm::IRBuilder<> B(Xor);
          llvm::Value *NotA = B.CreateNot(NonOther);
          llvm::Value *NewAnd = B.CreateAnd(NotA, Other);
          Xor->replaceAllUsesWith(NewAnd);
          Xor->eraseFromParent();
          if (AndI->use_empty())
            AndI->eraseFromParent();
          changed = true;
          continue;
        }
      }
      /* 3c) InstCombinerImpl::foldAndOfICmps / foldOrOfICmps:
       *     and i1 (icmp eq X, 0), (icmp eq Y, 0) -> icmp eq (or X, Y), 0
       *     or  i1 (icmp ne X, 0), (icmp ne Y, 0) -> icmp ne (or X, Y), 0 */
      if (auto *Logic = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Logic && Logic->getType()->isIntegerTy(1) &&
          (Logic->getOpcode() == llvm::Instruction::And ||
           Logic->getOpcode() == llvm::Instruction::Or)) {
        auto want_pred = (Logic->getOpcode() == llvm::Instruction::And)
                             ? llvm::ICmpInst::ICMP_EQ
                             : llvm::ICmpInst::ICMP_NE;
        auto *IC1 = llvm::dyn_cast<llvm::ICmpInst>(Logic->getOperand(0));
        auto *IC2 = llvm::dyn_cast<llvm::ICmpInst>(Logic->getOperand(1));
        if (IC1 && IC2 && IC1->hasOneUse() && IC2->hasOneUse() &&
            IC1->getPredicate() == want_pred && IC2->getPredicate() == want_pred &&
            IC1->getOperand(0)->getType() == IC2->getOperand(0)->getType() &&
            IC1->getOperand(0)->getType()->isIntegerTy()) {
          auto *Z1 = llvm::dyn_cast<llvm::ConstantInt>(IC1->getOperand(1));
          auto *Z2 = llvm::dyn_cast<llvm::ConstantInt>(IC2->getOperand(1));
          if (Z1 && Z2 && Z1->isZero() && Z2->isZero()) {
            llvm::IRBuilder<> B(Logic);
            llvm::Value *OrV = B.CreateOr(IC1->getOperand(0), IC2->getOperand(0));
            llvm::Value *NewIC = B.CreateICmp(want_pred, OrV, Z1);
            Logic->replaceAllUsesWith(NewIC);
            Logic->eraseFromParent();
            if (IC1->use_empty()) IC1->eraseFromParent();
            if (IC2->use_empty()) IC2->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
      /* 3d) InstCombinerImpl::visitShl:
       *     shl (single-use add X, C1), C2 -> add (shl X, C2), (C1 << C2)
       *     shl (single-use shl X, C1), C2 -> shl X, C1 + C2 */
      if (auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Shl && Shl->getOpcode() == llvm::Instruction::Shl) {
        if (auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1))) {
          unsigned bw = Shl->getType()->getIntegerBitWidth();
          uint64_t v2 = C2->getZExtValue();
          if (!Shl->hasNoSignedWrap() && v2 > 0 && v2 < bw) {
            if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Shl->getOperand(0))) {
              unsigned src_bw = SE->getSrcTy()->getIntegerBitWidth();
              if (bw - src_bw + 1 > v2) {
                Shl->setHasNoSignedWrap(true);
                changed = true;
              }
            }
          }
          if (auto *Inner = llvm::dyn_cast<llvm::BinaryOperator>(Shl->getOperand(0));
              Inner && Inner->hasOneUse() && v2 > 0 && v2 < bw) {
            if (Inner->getOpcode() == llvm::Instruction::Shl) {
              if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Inner->getOperand(1))) {
                uint64_t sum = C1->getZExtValue() + v2;
                if (sum < bw) {
                  Shl->setOperand(0, Inner->getOperand(0));
                  Shl->setOperand(1, llvm::ConstantInt::get(Shl->getType(), sum));
                  Shl->setHasNoUnsignedWrap(false);
                  Shl->setHasNoSignedWrap(false);
                  if (Inner->use_empty()) Inner->eraseFromParent();
                  changed = true;
                  continue;
                }
              }
            } else if (Inner->getOpcode() == llvm::Instruction::Add) {
              if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Inner->getOperand(1))) {
                llvm::IRBuilder<> B(Shl);
                llvm::Value *NewShl = B.CreateShl(Inner->getOperand(0), C2);
                llvm::APInt ShiftedC = C1->getValue().shl(v2);
                llvm::Value *NewAdd = B.CreateAdd(
                    NewShl, llvm::ConstantInt::get(Shl->getType(), ShiftedC));
                Shl->replaceAllUsesWith(NewAdd);
                Shl->eraseFromParent();
                if (Inner->use_empty()) Inner->eraseFromParent();
                changed = true;
                continue;
              }
            }
          }
        }
      }
      /* 3) InstCombinerImpl::visitLShr:
       *    lshr (single-use and X, C), Sh -> and (lshr X, Sh), (C >>u Sh) */
      if (auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          LShr && LShr->getOpcode() == llvm::Instruction::LShr) {
        auto *Sh = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
        auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(LShr->getOperand(0));
        if (Sh && AndI && AndI->hasOneUse() &&
            AndI->getOpcode() == llvm::Instruction::And) {
          if (auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1))) {
            unsigned bw = LShr->getType()->getIntegerBitWidth();
            uint64_t shv = Sh->getZExtValue();
            if (shv > 0 && shv < bw) {
              llvm::APInt NewMask = Mask->getValue().lshr(shv);
              llvm::IRBuilder<> B(LShr);
              llvm::Value *NewShr = B.CreateLShr(AndI->getOperand(0), Sh);
              llvm::Value *NewAnd = B.CreateAnd(
                  NewShr, llvm::ConstantInt::get(LShr->getType(), NewMask));
              LShr->replaceAllUsesWith(NewAnd);
              LShr->eraseFromParent();
              if (AndI->use_empty())
                AndI->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::foldICmpWithZextOrSext / SimplifyICmpInst:
 * Fold `icmp pred (zext/sext i1 %X to iN), C` to `%X` or `xor i1 %X, true`
 * (or constant i1) when C is 0, 1, or -1. */

/* SimplifyICmpInst / foldOpIntoPhi on 2-incoming constant PHI in a triangle CFG:
 *   B_pred: br i1 %cond, label %B_mid, label %M   (or swapped)
 *   B_mid:  (single pred B_pred) ... br label %M
 *   M:      %p = phi iN [ C_mid, %B_mid ], [ C_pred, %B_pred ]
 *   ...     %c = icmp pred iN %p, K
 * When pred(C_mid, K) != pred(C_pred, K), %c simplifies directly to %cond (or !%cond). */
static bool fold_icmp_of_const_triangle_phi(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto *PN = llvm::dyn_cast<llvm::PHINode>(IC->getOperand(0));
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!PN || !K || PN->getNumIncomingValues() != 2)
        continue;
      auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(PN->getIncomingValue(0));
      auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(PN->getIncomingValue(1));
      if (!C0 || !C1)
        continue;
      llvm::BasicBlock *B0 = PN->getIncomingBlock(0);
      llvm::BasicBlock *B1 = PN->getIncomingBlock(1);
      llvm::BasicBlock *M = PN->getParent();
      bool r0 = llvm::ICmpInst::compare(C0->getValue(), K->getValue(), IC->getPredicate());
      bool r1 = llvm::ICmpInst::compare(C1->getValue(), K->getValue(), IC->getPredicate());
      if (r0 == r1) {
        IC->replaceAllUsesWith(llvm::ConstantInt::getBool(IC->getContext(), r0));
        IC->eraseFromParent();
        if (PN->use_empty())
          PN->eraseFromParent();
        changed = true;
        continue;
      }
      llvm::BasicBlock *MidBB = nullptr;
      llvm::BasicBlock *PredBB = nullptr;
      bool rMid = false, rPred = false;
      if (B0->getSinglePredecessor() == B1) {
        MidBB = B0; PredBB = B1; rMid = r0; rPred = r1;
      } else if (B1->getSinglePredecessor() == B0) {
        MidBB = B1; PredBB = B0; rMid = r1; rPred = r0;
      } else {
        continue;
      }
      auto *BI = llvm::dyn_cast<llvm::BranchInst>(PredBB->getTerminator());
      if (!BI || !BI->isConditional())
        continue;
      bool condTrueIsMid = false;
      if (BI->getSuccessor(0) == MidBB && BI->getSuccessor(1) == M) {
        condTrueIsMid = true;
      } else if (BI->getSuccessor(1) == MidBB && BI->getSuccessor(0) == M) {
        condTrueIsMid = false;
      } else {
        continue;
      }
      bool resWhenCondTrue = condTrueIsMid ? rMid : rPred;
      llvm::Value *Cond = BI->getCondition();
      if (resWhenCondTrue) {
        IC->replaceAllUsesWith(Cond);
        IC->eraseFromParent();
        if (PN->use_empty())
          PN->eraseFromParent();
        changed = true;
      } else if (PN->hasOneUse()) {
        llvm::IRBuilder<> B(IC);
        llvm::Value *NotC = B.CreateXor(Cond, llvm::ConstantInt::getTrue(IC->getContext()));
        IC->replaceAllUsesWith(NotC);
        IC->eraseFromParent();
        if (PN->use_empty())
          PN->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::foldOpIntoPhi for SelectInst on a triangle-CFG merge block M:
 * When M has 2 predecessors {PredBB, MidBB} with PredBB ending in `br i1 Cond, MidBB, M`
 * (or swapped), and `select i1 Cond, TV, FV` (in M or dominated by M) selects between
 * two PHINodes in M, resolve each incoming edge directly to an existing matching PHINode
 * in M or a new PHINode in M (when at least one arm PHI is single-use or matches). */
static bool fold_select_of_triangle_phis(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      auto *PT = llvm::dyn_cast<llvm::PHINode>(SI->getTrueValue());
      auto *PF = llvm::dyn_cast<llvm::PHINode>(SI->getFalseValue());
      if (!PT || !PF || PT->getParent() != PF->getParent())
        continue;
      llvm::BasicBlock *M = PT->getParent();
      if (PT->getNumIncomingValues() != 2 || PF->getNumIncomingValues() != 2)
        continue;
      llvm::BasicBlock *B0 = PT->getIncomingBlock(0);
      llvm::BasicBlock *B1 = PT->getIncomingBlock(1);
      llvm::BasicBlock *MidBB = nullptr;
      llvm::BasicBlock *PredBB = nullptr;
      if (B0->getSinglePredecessor() == B1) {
        MidBB = B0; PredBB = B1;
      } else if (B1->getSinglePredecessor() == B0) {
        MidBB = B1; PredBB = B0;
      } else {
        continue;
      }
      auto *BI = llvm::dyn_cast<llvm::BranchInst>(PredBB->getTerminator());
      if (!BI || !BI->isConditional() || BI->getCondition() != SI->getCondition())
        continue;
      llvm::BasicBlock *TrueEdge = nullptr;
      llvm::BasicBlock *FalseEdge = nullptr;
      if (BI->getSuccessor(0) == MidBB && BI->getSuccessor(1) == M) {
        TrueEdge = MidBB; FalseEdge = PredBB;
      } else if (BI->getSuccessor(1) == MidBB && BI->getSuccessor(0) == M) {
        TrueEdge = PredBB; FalseEdge = MidBB;
      } else {
        continue;
      }
      llvm::Value *VT = PT->getIncomingValueForBlock(TrueEdge);
      llvm::Value *VF = PF->getIncomingValueForBlock(FalseEdge);
      if (VT == VF) {
        SI->replaceAllUsesWith(VT);
        SI->eraseFromParent();
        changed = true;
        continue;
      }
      /* Check if an existing PHINode in M already has (VT, TrueEdge) and (VF, FalseEdge). */
      llvm::PHINode *Existing = nullptr;
      for (auto &PI : M->phis()) {
        if (PI.getType() == SI->getType() && PI.getNumIncomingValues() == 2 &&
            PI.getIncomingValueForBlock(TrueEdge) == VT &&
            PI.getIncomingValueForBlock(FalseEdge) == VF) {
          Existing = &PI;
          break;
        }
      }
      if (Existing) {
        SI->replaceAllUsesWith(Existing);
        SI->eraseFromParent();
        changed = true;
        continue;
      }
      /* Do not hoist a new PHI into an outer triangle merge M when SI's own block
       * is itself a distinct triangle merge on the same condition (LLVM 15 keeps
       * the select local to SI's merge rather than hoisting a new PHI into M). */
      bool si_in_other_same_cond_triangle = false;
      if (SI->getParent() != M) {
        llvm::BasicBlock *SB = SI->getParent();
        llvm::BasicBlock *SP0 = nullptr, *SP1 = nullptr;
        unsigned np = 0;
        for (llvm::BasicBlock *P : llvm::predecessors(SB)) {
          if (np == 0) SP0 = P;
          else if (np == 1) SP1 = P;
          ++np;
        }
        if (np == 2 && SP0 && SP1) {
          llvm::BasicBlock *SPred = nullptr, *SMid = nullptr;
          if (SP0->getSinglePredecessor() == SP1) { SMid = SP0; SPred = SP1; }
          else if (SP1->getSinglePredecessor() == SP0) { SMid = SP1; SPred = SP0; }
          if (SPred) {
            if (auto *SBI = llvm::dyn_cast<llvm::BranchInst>(SPred->getTerminator());
                SBI && SBI->isConditional() &&
            (SBI->getCondition() == SI->getCondition() ||
             match_not_i1(SBI->getCondition()) == SI->getCondition()) &&
                ((SBI->getSuccessor(0) == SMid && SBI->getSuccessor(1) == SB) ||
                 (SBI->getSuccessor(1) == SMid && SBI->getSuccessor(0) == SB))) {
              si_in_other_same_cond_triangle = true;
            }
          }
        }
      }
      if (!si_in_other_same_cond_triangle) {
        auto *NewPN = llvm::PHINode::Create(SI->getType(), 2, "", &*M->begin());
        NewPN->addIncoming(PT->getIncomingBlock(0) == TrueEdge ? VT : VF, PT->getIncomingBlock(0));
        NewPN->addIncoming(PT->getIncomingBlock(1) == TrueEdge ? VT : VF, PT->getIncomingBlock(1));
        SI->replaceAllUsesWith(NewPN);
        SI->eraseFromParent();
        if (PT->use_empty()) PT->eraseFromParent();
        if (PF->use_empty()) PF->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}

static bool fold_icmp_zext_sext_bool(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!C)
        continue;
      auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(IC->getOperand(0));
      auto *SE = llvm::dyn_cast<llvm::SExtInst>(IC->getOperand(0));
      llvm::Value *X = nullptr;
      llvm::Instruction *CastI = nullptr;
      int result_mode = 0; /* 1 = X, -1 = !X */
      auto Pred = IC->getPredicate();
      if (ZE && ZE->getSrcTy()->isIntegerTy(1)) {
        X = ZE->getOperand(0);
        CastI = ZE;
        if ((Pred == llvm::ICmpInst::ICMP_EQ && C->isOne()) ||
            (Pred == llvm::ICmpInst::ICMP_NE && C->isZero()) ||
            ((Pred == llvm::ICmpInst::ICMP_UGT || Pred == llvm::ICmpInst::ICMP_SGT) && C->isZero()) ||
            ((Pred == llvm::ICmpInst::ICMP_UGE || Pred == llvm::ICmpInst::ICMP_SGE) && C->isOne())) {
          result_mode = 1;
        } else if ((Pred == llvm::ICmpInst::ICMP_EQ && C->isZero()) ||
                   (Pred == llvm::ICmpInst::ICMP_NE && C->isOne()) ||
                   ((Pred == llvm::ICmpInst::ICMP_ULT || Pred == llvm::ICmpInst::ICMP_SLT) && C->isOne()) ||
                   ((Pred == llvm::ICmpInst::ICMP_ULE || Pred == llvm::ICmpInst::ICMP_SLE) && C->isZero())) {
          result_mode = -1;
        }
      } else if (SE && SE->getSrcTy()->isIntegerTy(1)) {
        X = SE->getOperand(0);
        CastI = SE;
        if ((Pred == llvm::ICmpInst::ICMP_EQ && C->isMinusOne()) ||
            (Pred == llvm::ICmpInst::ICMP_NE && C->isZero()) ||
            (Pred == llvm::ICmpInst::ICMP_SLT && C->isZero()) ||
            (Pred == llvm::ICmpInst::ICMP_UGT && C->isZero())) {
          result_mode = 1;
        } else if ((Pred == llvm::ICmpInst::ICMP_EQ && C->isZero()) ||
                   (Pred == llvm::ICmpInst::ICMP_NE && C->isMinusOne()) ||
                   (Pred == llvm::ICmpInst::ICMP_SGE && C->isZero()) ||
                   (Pred == llvm::ICmpInst::ICMP_ULE && C->isZero())) {
          result_mode = -1;
        }
      }
      if (result_mode == 0 || !X)
        continue;
      llvm::Value *Rep = X;
      if (result_mode < 0) {
        llvm::IRBuilder<> B(IC);
        Rep = B.CreateNot(X);
      }
      IC->replaceAllUsesWith(Rep);
      IC->eraseFromParent();
      if (CastI && CastI->use_empty())
        CastI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}


/* InstCombinerImpl::foldICmpBinOp (unsigned add overflow check):
 *   icmp ult (one-use add X, Y), X -> icmp ult (xor X, -1), Y
 *   icmp uge (one-use add X, Y), X -> icmp uge (xor X, -1), Y
 * (and symmetric operand orders). */
static bool fold_icmp_add_overflow(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      llvm::Value *Op0 = IC->getOperand(0);
      llvm::Value *Op1 = IC->getOperand(1);
      auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(Op0);
      llvm::Value *Other = Op1;
      bool swapped = false;
      if (!Add || Add->getOpcode() != llvm::Instruction::Add || !Add->hasOneUse()) {
        Add = llvm::dyn_cast<llvm::BinaryOperator>(Op1);
        Other = Op0;
        swapped = true;
      }
      if (!Add || Add->getOpcode() != llvm::Instruction::Add || !Add->hasOneUse())
        continue;
      if (swapped)
        Pred = llvm::ICmpInst::getSwappedPredicate(Pred);
      if (Pred != llvm::ICmpInst::ICMP_ULT && Pred != llvm::ICmpInst::ICMP_UGE)
        continue;
      llvm::Value *X = nullptr;
      llvm::Value *Y = nullptr;
      if (Add->getOperand(0) == Other) {
        X = Add->getOperand(0);
        Y = Add->getOperand(1);
      } else if (Add->getOperand(1) == Other) {
        X = Add->getOperand(1);
        Y = Add->getOperand(0);
      } else {
        continue;
      }
      if (llvm::isa<llvm::Constant>(X) || llvm::isa<llvm::Constant>(Y))
        continue;
      llvm::IRBuilder<> B(IC);
      llvm::Value *NotX = B.CreateNot(X);
      llvm::Value *NewIC = B.CreateICmp(Pred, NotX, Y);
      IC->replaceAllUsesWith(NewIC);
      IC->eraseFromParent();
      if (Add->use_empty())
        Add->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}


/* InstCombinerImpl::foldOpIntoPhi for `icmp eq/ne (one-use phi iN [sext i1]), 0`:
 * Rewrites to `phi i1` (for `ne`) or `xor (phi i1), true` / freely-inverted users (for `eq`). */
static bool fold_icmp_phi_sext_i1(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!Zero || !Zero->isZero())
        continue;
      auto *PN = llvm::dyn_cast<llvm::PHINode>(IC->getOperand(0));
      if (!PN || PN->getParent() != &BB || !PN->hasOneUse() ||
          PN->getNumIncomingValues() < 2)
        continue;
      llvm::SmallVector<llvm::Value *, 4> BoolVals;
      llvm::SmallVector<llvm::SExtInst *, 4> OldSExts;
      bool ok = true;
      bool has_sext = false;
      llvm::Type *I1Ty = llvm::Type::getInt1Ty(F.getContext());
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
        llvm::Value *V = PN->getIncomingValue(i);
        if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(V);
            SE && SE->getSrcTy()->isIntegerTy(1)) {
          BoolVals.push_back(SE->getOperand(0));
          OldSExts.push_back(SE);
          has_sext = true;
        } else if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V);
                   CI && (CI->isZero() || CI->isAllOnesValue())) {
          BoolVals.push_back(llvm::ConstantInt::get(I1Ty, CI->isAllOnesValue() ? 1 : 0));
        } else {
          ok = false;
          break;
        }
      }
      if (!ok || !has_sext)
        continue;
      auto *NewPN = llvm::PHINode::Create(I1Ty, PN->getNumIncomingValues(), "", PN);
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i)
        NewPN->addIncoming(BoolVals[i], PN->getIncomingBlock(i));
      if (Pred == llvm::ICmpInst::ICMP_NE) {
        IC->replaceAllUsesWith(NewPN);
      } else {
        /* Check if all users of IC are freely invertible (BranchInst / SelectInst cond). */
        bool all_inv = !IC->use_empty();
        for (llvm::User *U : IC->users()) {
          if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(U)) {
            if (!Br->isConditional() || Br->getCondition() != IC) {
              all_inv = false;
              break;
            }
          } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U)) {
            if (SI->getCondition() != IC || SI->getTrueValue() == IC ||
                SI->getFalseValue() == IC) {
              all_inv = false;
              break;
            }
          } else {
            all_inv = false;
            break;
          }
        }
        if (all_inv) {
          llvm::SmallVector<llvm::User *, 8> Users(IC->user_begin(), IC->user_end());
          for (llvm::User *U : Users) {
            if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(U)) {
              Br->setCondition(NewPN);
              Br->swapSuccessors();
            } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U)) {
              SI->setCondition(NewPN);
              SI->swapValues();
            }
          }
        } else {
          llvm::IRBuilder<> B(IC);
          llvm::Value *NotPN = B.CreateNot(NewPN);
          IC->replaceAllUsesWith(NotPN);
        }
      }
      IC->eraseFromParent();
      if (PN->use_empty())
        PN->eraseFromParent();
      for (llvm::SExtInst *SE : OldSExts) {
        if (SE->use_empty())
          SE->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::visitBitCast -> FoldOpIntoSelect (0x02260d50):
 *   bitcast fpTy (one-use select i1 C, A, B) to intTy
 *     -> select i1 C, intTy bitcast(A), intTy bitcast(B)
 * when C is NOT an FCmpInst comparing fpTy (or its negation) AND both A and B
 * are free to bitcast (ConstantFP or reverse BitCastInst intTy->fpTy, with at
 * least one ConstantFP). Runs in run_mali_ic_pre BEFORE optimizeBitCastFromPhi
 * (matching forward RPO where visitBitCast(predecessor) precedes visitPHINode). */

/* KnownBits helper extending llvm::computeKnownBits with umin-select upper
 * bounds (`select (icmp ult/ule X, K), X, K` -> KnownZero above activeBits(K))
 * and propagating through add/shl/lshr/and/or. */
static llvm::KnownBits compute_known_bits_ext(llvm::Value *V,
                                              const llvm::DataLayout &DL,
                                              unsigned Depth = 0) {
  unsigned BW = V->getType()->getScalarSizeInBits();
  llvm::KnownBits KB = llvm::computeKnownBits(V, DL, Depth);
  if (Depth >= 4 || !V->getType()->isIntegerTy())
    return KB;
  if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(V)) {
    if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition())) {
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      llvm::Value *X = IC->getOperand(0);
      auto P = IC->getPredicate();
      bool is_umin = false;
      if (K && (((P == llvm::ICmpInst::ICMP_ULT || P == llvm::ICmpInst::ICMP_ULE) &&
                 SI->getTrueValue() == X && SI->getFalseValue() == K) ||
                ((P == llvm::ICmpInst::ICMP_UGT || P == llvm::ICmpInst::ICMP_UGE) &&
                 SI->getTrueValue() == K && SI->getFalseValue() == X))) {
        is_umin = true;
      }
      if (is_umin) {
        unsigned Active = K->getValue().getActiveBits();
        llvm::APInt LowMask = llvm::APInt::getLowBitsSet(BW, Active);
        KB.Zero |= ~LowMask;
      }
    }
    return KB;
  }
  if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V)) {
    switch (BO->getOpcode()) {
      case llvm::Instruction::And: {
        llvm::KnownBits L = compute_known_bits_ext(BO->getOperand(0), DL, Depth + 1);
        llvm::KnownBits R = compute_known_bits_ext(BO->getOperand(1), DL, Depth + 1);
        llvm::KnownBits Res = L & R;
        KB.Zero |= Res.Zero; KB.One |= Res.One;
        break;
      }
      case llvm::Instruction::Or: {
        llvm::KnownBits L = compute_known_bits_ext(BO->getOperand(0), DL, Depth + 1);
        llvm::KnownBits R = compute_known_bits_ext(BO->getOperand(1), DL, Depth + 1);
        llvm::KnownBits Res = L | R;
        KB.Zero |= Res.Zero; KB.One |= Res.One;
        break;
      }
      case llvm::Instruction::Shl: {
        if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
          llvm::KnownBits L = compute_known_bits_ext(BO->getOperand(0), DL, Depth + 1);
          llvm::KnownBits Res = llvm::KnownBits::shl(L, llvm::KnownBits::makeConstant(C->getValue()));
          KB.Zero |= Res.Zero; KB.One |= Res.One;
        }
        break;
      }
      case llvm::Instruction::LShr: {
        if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
          llvm::KnownBits L = compute_known_bits_ext(BO->getOperand(0), DL, Depth + 1);
          llvm::KnownBits Res = llvm::KnownBits::lshr(L, llvm::KnownBits::makeConstant(C->getValue()));
          KB.Zero |= Res.Zero; KB.One |= Res.One;
        }
        break;
      }
      case llvm::Instruction::Add: {
        llvm::KnownBits L = compute_known_bits_ext(BO->getOperand(0), DL, Depth + 1);
        llvm::KnownBits R = compute_known_bits_ext(BO->getOperand(1), DL, Depth + 1);
        llvm::KnownBits Res = llvm::KnownBits::computeForAddSub(
            /*Add=*/true, /*NSW=*/false, L, R);
        KB.Zero |= Res.Zero; KB.One |= Res.One;
        break;
      }
      default:
        break;
    }
  }
  return KB;
}

/* Upstream LLVM 15 ValueTracking / InstCombine KnownBits transforms:
 * 1. Redundant umin clamp: select (icmp ult/ule X, K), X, K -> X when max(X) <= K
 * 2. shl (1-use and X, M), C -> and (shl X, C), (M << C) + nuw/nsw inference
 * 3. visitAnd SimplifyDemandedBits: narrow mask by ~KB.Zero, eliminate identity/zero
 *    and fold `and (add A, ConstK), MaskC` when HaveNoCommonBitsSet(A, ConstK). */
static bool fold_known_bits_umin_shl_and(llvm::Function &F,
                                         const llvm::DataLayout &DL) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *I = &*It++;
      if (!I->getType()->isIntegerTy())
        continue;
      unsigned BW = I->getType()->getIntegerBitWidth();
      if (BW == 1 || BW > 64)
        continue;

      /* 1. Redundant umin clamp */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
        if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition())) {
          auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
          llvm::Value *X = IC->getOperand(0);
          auto P = IC->getPredicate();
          bool is_umin =
              K && (((P == llvm::ICmpInst::ICMP_ULT || P == llvm::ICmpInst::ICMP_ULE) &&
                     SI->getTrueValue() == X && SI->getFalseValue() == K) ||
                    ((P == llvm::ICmpInst::ICMP_UGT || P == llvm::ICmpInst::ICMP_UGE) &&
                     SI->getTrueValue() == K && SI->getFalseValue() == X));
          if (is_umin) {
            llvm::KnownBits KBX = compute_known_bits_ext(X, DL);
            if (KBX.getMaxValue().ule(K->getValue())) {
              SI->replaceAllUsesWith(X);
              SI->eraseFromParent();
              if (IC->use_empty())
                IC->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
        continue;
      }

      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I);
      if (!BO)
        continue;

      /* 2. shl transforms */
      if (BO->getOpcode() == llvm::Instruction::Shl) {
        auto *ShiftCI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        if (!ShiftCI)
          continue;
        uint64_t Sh = ShiftCI->getZExtValue();
        if (Sh == 0 || Sh >= BW)
          continue;
        /* shl (1-use and Y, M), C -> and (shl Y, C), (M << C) */
        if (auto *AndOp = llvm::dyn_cast<llvm::BinaryOperator>(BO->getOperand(0));
            AndOp && AndOp->getOpcode() == llvm::Instruction::And &&
            AndOp->hasOneUse()) {
          if (auto *MaskCI = llvm::dyn_cast<llvm::ConstantInt>(AndOp->getOperand(1))) {
            llvm::APInt NewMask = MaskCI->getValue().shl(Sh);
            llvm::IRBuilder<> B(BO);
            llvm::Value *Y = AndOp->getOperand(0);
            llvm::KnownBits KBY = compute_known_bits_ext(Y, DL);
            unsigned LZ = KBY.countMinLeadingZeros();
            auto *NewShl = llvm::cast<llvm::BinaryOperator>(
                B.CreateShl(Y, ShiftCI, "", /*HasNUW=*/Sh <= LZ, /*HasNSW=*/Sh < LZ));
            llvm::Value *NewAnd = B.CreateAnd(NewShl, llvm::ConstantInt::get(BO->getType(), NewMask));
            BO->replaceAllUsesWith(NewAnd);
            BO->eraseFromParent();
            AndOp->eraseFromParent();
            changed = true;
            continue;
          }
        }
        /* Infer nuw / nsw from KnownBits */
        llvm::KnownBits KBX = compute_known_bits_ext(BO->getOperand(0), DL);
        unsigned LZ = KBX.countMinLeadingZeros();
        if (!BO->hasNoUnsignedWrap() && Sh <= LZ) {
          BO->setHasNoUnsignedWrap(true);
          changed = true;
        }
        if (!BO->hasNoSignedWrap() && Sh < LZ) {
          BO->setHasNoSignedWrap(true);
          changed = true;
        }
        continue;
      }

      /* 2b. lshr X, C -> 0 when KnownBits(X).countMinLeadingZeros() + C >= BW */
      if (BO->getOpcode() == llvm::Instruction::LShr) {
        if (auto *ShiftCI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
          uint64_t Sh = ShiftCI->getZExtValue();
          if (Sh > 0 && Sh < BW) {
            llvm::KnownBits KBX = compute_known_bits_ext(BO->getOperand(0), DL);
            if (KBX.countMinLeadingZeros() + Sh >= BW) {
              llvm::Value *X = BO->getOperand(0);
              BO->replaceAllUsesWith(llvm::ConstantInt::get(BO->getType(), 0));
              BO->eraseFromParent();
              if (auto *XI = llvm::dyn_cast<llvm::Instruction>(X); XI && XI->use_empty())
                XI->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
        continue;
      }

      /* 3. add cleanup (add X, 0 -> X; canonicalize const to RHS) */
      if (BO->getOpcode() == llvm::Instruction::Add) {
        if (llvm::isa<llvm::ConstantInt>(BO->getOperand(0))) {
          if (!llvm::isa<llvm::ConstantInt>(BO->getOperand(1))) {
            BO->swapOperands();
            changed = true;
          }
        }
        if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
            C1 && C1->isZero()) {
          BO->replaceAllUsesWith(BO->getOperand(0));
          BO->eraseFromParent();
          changed = true;
        }
        continue;
      }

      /* 4. visitAnd SimplifyDemandedBits */
      if (BO->getOpcode() == llvm::Instruction::And) {
        auto *MaskCI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        if (!MaskCI)
          continue;
        llvm::APInt Mask = MaskCI->getValue();
        llvm::Value *X = BO->getOperand(0);
        /* SimplifyDemandedUseBits(Add): if ConstK has all zeros in bits
         * [0, Mask.getActiveBits()), adding ConstK cannot affect any bit in Mask. */
        if (auto *AddOp = llvm::dyn_cast<llvm::BinaryOperator>(X);
            AddOp && AddOp->getOpcode() == llvm::Instruction::Add) {
          if (auto *ConstK = llvm::dyn_cast<llvm::ConstantInt>(AddOp->getOperand(1))) {
            unsigned HighBit = Mask.getActiveBits();
            llvm::APInt LowMask = llvm::APInt::getLowBitsSet(BW, HighBit);
            if ((ConstK->getValue() & LowMask).isZero()) {
              BO->setOperand(0, AddOp->getOperand(0));
              if (AddOp->use_empty())
                AddOp->eraseFromParent();
              X = BO->getOperand(0);
              changed = true;
            }
          }
        }
        /* Upstream InstCombinerImpl::visitAnd -> SimplifyDemandedUseBits
         * computes KnownBits starting at Depth = 1 (MaxAnalysisRecursionDepth=6). */
        llvm::KnownBits KBX = compute_known_bits_ext(X, DL, /*Depth=*/1);
        llvm::KnownBits Res = KBX & llvm::KnownBits::makeConstant(Mask);
        if (Res.isConstant()) {
          BO->replaceAllUsesWith(llvm::ConstantInt::get(BO->getType(), Res.getConstant()));
          BO->eraseFromParent();
          if (auto *XI = llvm::dyn_cast<llvm::Instruction>(X); XI && XI->use_empty())
            XI->eraseFromParent();
          changed = true;
          continue;
        }
        if ((KBX.Zero | Mask).isAllOnes()) {
          BO->replaceAllUsesWith(X);
          BO->eraseFromParent();
          changed = true;
          continue;
        }
        llvm::APInt Demanded = Mask & ~KBX.Zero;
        if (Demanded != Mask) {
          BO->setOperand(1, llvm::ConstantInt::get(BO->getType(), Demanded));
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

static bool fold_bitcast_select_both_free(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&*It++);
      if (!BC || !BC->getSrcTy()->isFloatingPointTy() || !BC->getDestTy()->isIntegerTy())
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
      if (!SI || !SI->hasOneUse() || SI->getParent() != &BB)
        continue;
      llvm::Value *CondBase = SI->getCondition();
      if (llvm::Value *Inner = match_not_i1(CondBase))
        CondBase = Inner;
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(CondBase);
          FC && FC->getOperand(0)->getType() == SI->getType())
        continue;
      llvm::Type *DstTy = BC->getDestTy();
      auto free_arm = [&](llvm::Value *V) -> llvm::Value * {
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V))
          return llvm::ConstantExpr::getBitCast(CFP, DstTy);
        if (auto *RevBC = llvm::dyn_cast<llvm::BitCastInst>(V);
            RevBC && RevBC->getSrcTy() == DstTy) {
          if (RevBC->getParent() != &BB &&
              llvm::isa<llvm::SelectInst>(RevBC->getOperand(0)))
            return nullptr;
          /* Forward-RPO combineLoadToNewType folds `bitcast (1-use load i32) to float`
           * into `load float` before visitBitCast reaches this select. */
          if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(RevBC->getOperand(0));
              LI && LI->hasOneUse() && !LI->isAtomic() && !LI->isVolatile())
            return nullptr;
          return RevBC->getOperand(0);
        }
        return nullptr;
      };
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      if (!llvm::isa<llvm::ConstantFP>(TV) && !llvm::isa<llvm::ConstantFP>(FV))
        continue;
      llvm::Value *NewT = free_arm(TV);
      llvm::Value *NewF = free_arm(FV);
      if (!NewT || !NewF)
        continue;
      llvm::IRBuilder<> B(BC);
      llvm::Value *NewSel = B.CreateSelect(SI->getCondition(), NewT, NewF);
      BC->replaceAllUsesWith(NewSel);
      BC->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      if (auto *TBC = llvm::dyn_cast<llvm::BitCastInst>(TV); TBC && TBC->use_empty())
        TBC->eraseFromParent();
      if (auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(FV); FBC && FBC->use_empty())
        FBC->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::visitAdd -> WillNotOverflowSignedAdd:
 * `add iN (ashr iN X, C), K` where C >= 1 and K fits within the headroom
 * guaranteed by the C extra sign bits -> set `nsw`. */
static bool infer_add_nsw_ashr(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->getOpcode() != llvm::Instruction::Add || BO->hasNoSignedWrap())
        continue;
      auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(BO->getOperand(0));
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      if (!AShr || AShr->getOpcode() != llvm::Instruction::AShr || !K)
        continue;
      auto *ShC = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
      if (!ShC)
        continue;
      unsigned BW = BO->getType()->getIntegerBitWidth();
      if (BW < 2 || BW > 64)
        continue;
      uint64_t Sh = ShC->getZExtValue();
      if (Sh == 0 || Sh >= BW)
        continue;
      // ashr by Sh guarantees value in [-2^(BW-1-Sh), 2^(BW-1-Sh) - 1].
      // Headroom to signed min/max is at least 2^(BW-1) - 2^(BW-1-Sh) >= 2^(BW-2).
      llvm::APInt MinV = llvm::APInt::getSignedMinValue(BW).ashr(Sh);
      llvm::APInt MaxV = llvm::APInt::getSignedMaxValue(BW).ashr(Sh);
      bool ov1 = false, ov2 = false;
      (void)MinV.sadd_ov(K->getValue(), ov1);
      (void)MaxV.sadd_ov(K->getValue(), ov2);
      if (!ov1 && !ov2) {
        BO->setHasNoSignedWrap(true);
        changed = true;
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::visitSub: canonicalize `sub [nuw] [nsw] %x, C` (non-zero
 * ConstantInt RHS) to `add [nsw] %x, -C`, preserving `nsw` only when `-C` does
 * not signed-overflow (`!C->isMinSignedValue()`) and stripping `nuw`. */
static bool canonicalize_sub_const_to_add(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::Sub)
        continue;
      auto *CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      if (!CI || CI->isZero())
        continue;
      llvm::APInt NegVal = -CI->getValue();
      llvm::Constant *NegC = llvm::ConstantInt::get(CI->getType(), NegVal);
      bool keep_nsw = BO->hasNoSignedWrap() && !CI->getValue().isMinSignedValue();
      llvm::IRBuilder<> B(BO);
      auto *Add = llvm::cast<llvm::BinaryOperator>(
          B.CreateAdd(BO->getOperand(0), NegC, "", /*HasNUW=*/false, /*HasNSW=*/keep_nsw));
      BO->replaceAllUsesWith(Add);
      BO->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::foldSelectOpOp (for SExtInst from i1) and
 * InstCombinerImpl::visitSelectInst (for `select %c, (sext i1 %c to T), 0`):
 * 1) `select i1 %c, (sext i1 %a to T), (sext i1 %b to T)` -> `sext i1 (select i1 %c, %a, %b) to T`
 * 2) `select i1 %c, (sext i1 %c to T), 0` -> `sext i1 %c to T` (at select position)
 *    `select i1 %c, 0, (sext i1 %c to T)` -> `0`. */
static bool fold_select_of_sext_i1(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->getType()->isIntegerTy() || !SI->getCondition()->getType()->isIntegerTy(1))
        continue;
      llvm::Value *Cond = SI->getCondition();
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();

      auto *ST = llvm::dyn_cast<llvm::SExtInst>(TV);
      auto *SF = llvm::dyn_cast<llvm::SExtInst>(FV);
      if (ST && SF && ST->getSrcTy()->isIntegerTy(1) && SF->getSrcTy()->isIntegerTy(1) &&
          (ST->hasOneUse() && SF->hasOneUse())) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *NewSel = B.CreateSelect(Cond, ST->getOperand(0), SF->getOperand(0));
        llvm::Value *NewExt = B.CreateSExt(NewSel, SI->getType());
        SI->replaceAllUsesWith(NewExt);
        SI->eraseFromParent();
        if (ST->use_empty()) ST->eraseFromParent();
        if (SF != ST && SF->use_empty()) SF->eraseFromParent();
        changed = true;
        continue;
      }

      if (ST && ST->getSrcTy()->isIntegerTy(1) && ST->getOperand(0) == Cond) {
        if (auto *FC = llvm::dyn_cast<llvm::ConstantInt>(FV); FC && FC->isZero()) {
          llvm::IRBuilder<> B(SI);
          llvm::Value *NewExt = B.CreateSExt(Cond, SI->getType());
          SI->replaceAllUsesWith(NewExt);
          SI->eraseFromParent();
          if (ST->use_empty()) ST->eraseFromParent();
          changed = true;
          continue;
        }
      }
      if (SF && SF->getSrcTy()->isIntegerTy(1) && SF->getOperand(0) == Cond) {
        if (auto *TC = llvm::dyn_cast<llvm::ConstantInt>(TV); TC && TC->isZero()) {
          SI->replaceAllUsesWith(TC);
          SI->eraseFromParent();
          if (SF->use_empty()) SF->eraseFromParent();
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::foldBinOpOfSelectWithSameCondition:
 * `or T (select i1 %c, X, 0), (select i1 %c, 0, Y)` (either order) -> `select i1 %c, X, Y`. */

/* InstCombinerImpl::foldOpIntoSelect (ICmp):
 * `icmp eq/ne (select i1 C, (sext i1 A to T), K2), K1` (single-use select,
 * K1 in {0, -1}) -> `select i1 C, A_or_notA, (K2 ==/!= K1)` (and symmetric).
 * Also folds `and i1 C, (select i1 C, A, false)` -> `and i1 C, A`. */
static bool fold_icmp_select_sext_const(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC || !IC->isEquality())
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(IC->getOperand(0));
      auto *K1 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!SI || !K1 || !SI->hasOneUse())
        continue;
      if (!K1->isZero() && !K1->isAllOnesValue())
        continue;
      bool is_eq = (IC->getPredicate() == llvm::ICmpInst::ICMP_EQ);
      auto eval_arm = [&](llvm::Value *Arm, llvm::IRBuilder<> &B) -> llvm::Value * {
        if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Arm)) {
          bool eq = (C->getValue() == K1->getValue());
          return llvm::ConstantInt::get(IC->getType(), is_eq ? eq : !eq);
        }
        if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Arm);
            SE && SE->getSrcTy()->isIntegerTy(1)) {
          llvm::Value *A = SE->getOperand(0);
          bool want_a = (is_eq && K1->isAllOnesValue()) || (!is_eq && K1->isZero());
          return want_a ? A : B.CreateNot(A);
        }
        return nullptr;
      };
      bool tv_is_sext = llvm::isa<llvm::SExtInst>(SI->getTrueValue());
      bool fv_is_sext = llvm::isa<llvm::SExtInst>(SI->getFalseValue());
      bool tv_is_const = llvm::isa<llvm::ConstantInt>(SI->getTrueValue());
      bool fv_is_const = llvm::isa<llvm::ConstantInt>(SI->getFalseValue());
      if (!((tv_is_sext && fv_is_const) || (fv_is_sext && tv_is_const)))
        continue;
      llvm::IRBuilder<> B(IC);
      llvm::Value *NT = eval_arm(SI->getTrueValue(), B);
      llvm::Value *NF = eval_arm(SI->getFalseValue(), B);
      if (!NT || !NF)
        continue;
      llvm::Value *NewV = nullptr;
      if (auto *NFC = llvm::dyn_cast<llvm::ConstantInt>(NF); NFC && NFC->isZero()) {
        NewV = B.CreateAnd(SI->getCondition(), NT);
      } else if (auto *NTC = llvm::dyn_cast<llvm::ConstantInt>(NT); NTC && NTC->isOne()) {
        NewV = B.CreateOr(SI->getCondition(), NF);
      } else {
        NewV = B.CreateSelect(SI->getCondition(), NT, NF);
      }
      IC->replaceAllUsesWith(NewV);
      IC->eraseFromParent();
      if (SI->use_empty()) SI->eraseFromParent();
      changed = true;
    }
  }
  /* Fold `and i1 C, (select i1 C, A, false)` (either order) -> `and i1 C, A`. */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::And || !BO->getType()->isIntegerTy(1))
        continue;
      for (int side = 0; side < 2; ++side) {
        llvm::Value *C = BO->getOperand(side);
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(1 - side));
        if (!SI || SI->getCondition() != C)
          continue;
        auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        if (!FC || !FC->isZero())
          continue;
        BO->setOperand(1 - side, SI->getTrueValue());
        if (SI->use_empty()) SI->eraseFromParent();
        changed = true;
        break;
      }
    }
  }
  return changed;
}

static bool fold_or_of_disjoint_selects(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::Or)
        continue;
      auto *S0 = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(0));
      auto *S1 = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(1));
      if (!S0 || !S1 || S0->getCondition() != S1->getCondition())
        continue;
      auto is_zero = [](llvm::Value *V) {
        auto *C = llvm::dyn_cast<llvm::Constant>(V);
        return C && C->isNullValue();
      };
      llvm::Value *NewT = nullptr;
      llvm::Value *NewF = nullptr;
      if (is_zero(S0->getFalseValue()) && is_zero(S1->getTrueValue())) {
        NewT = S0->getTrueValue();
        NewF = S1->getFalseValue();
      } else if (is_zero(S0->getTrueValue()) && is_zero(S1->getFalseValue())) {
        NewT = S1->getTrueValue();
        NewF = S0->getFalseValue();
      } else {
        continue;
      }
      llvm::IRBuilder<> B(BO);
      llvm::Value *NewSel = B.CreateSelect(S0->getCondition(), NewT, NewF);
      BO->replaceAllUsesWith(NewSel);
      BO->eraseFromParent();
      if (S0->use_empty()) S0->eraseFromParent();
      if (S1 != S0 && S1->use_empty()) S1->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::FoldOpIntoPhi for a binary op of two single-use PHINodes in
 * the same BasicBlock where all-but-one incoming edge constant-folds. */
static bool fold_binop_of_two_phis(llvm::Function &F, const llvm::DataLayout &DL) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO)
        continue;
      auto Op = BO->getOpcode();
      if (Op != llvm::Instruction::FAdd && Op != llvm::Instruction::FSub &&
          Op != llvm::Instruction::FMul && Op != llvm::Instruction::Add &&
          Op != llvm::Instruction::Sub)
        continue;
      auto *PN0 = llvm::dyn_cast<llvm::PHINode>(BO->getOperand(0));
      auto *PN1 = llvm::dyn_cast<llvm::PHINode>(BO->getOperand(1));
      if (!PN0 || !PN1 || PN0 == PN1)
        continue;
      if (PN0->getParent() != &BB || PN1->getParent() != &BB)
        continue;
      if (!PN0->hasOneUse() || !PN1->hasOneUse())
        continue;
      unsigned N = PN0->getNumIncomingValues();
      if (N < 2 || PN1->getNumIncomingValues() != N)
        continue;
      int non_const_idx = -1;
      bool ok = true;
      llvm::SmallVector<std::pair<llvm::BasicBlock *, llvm::Constant *>, 8> const_edges;
      llvm::BasicBlock *non_const_bb = nullptr;
      llvm::Value *non_const_v0 = nullptr;
      llvm::Value *non_const_v1 = nullptr;
      for (unsigned i = 0; i < N; ++i) {
        llvm::BasicBlock *Pred = PN0->getIncomingBlock(i);
        int j = PN1->getBasicBlockIndex(Pred);
        if (j < 0) {
          ok = false;
          break;
        }
        llvm::Value *V0 = PN0->getIncomingValue(i);
        llvm::Value *V1 = PN1->getIncomingValue(static_cast<unsigned>(j));
        auto *C0 = llvm::dyn_cast<llvm::Constant>(V0);
        auto *C1 = llvm::dyn_cast<llvm::Constant>(V1);
        if (C0 && C1) {
          llvm::Constant *Folded = llvm::ConstantFoldBinaryOpOperands(Op, C0, C1, DL);
          if (!Folded) {
            ok = false;
            break;
          }
          const_edges.push_back({Pred, Folded});
        } else {
          if (non_const_idx != -1 || Pred == &BB) {
            ok = false;
            break;
          }
          non_const_idx = static_cast<int>(i);
          non_const_bb = Pred;
          non_const_v0 = V0;
          non_const_v1 = V1;
        }
      }
      if (!ok || const_edges.empty() || !non_const_bb)
        continue;
      /* Only push into Pred if Pred has a single successor (no critical edge). */
      if (!non_const_bb->getSingleSuccessor())
        continue;
      llvm::IRBuilder<> PredB(non_const_bb->getTerminator());
      llvm::Value *PredOp = PredB.CreateBinOp(Op, non_const_v0, non_const_v1);
      if (auto *PredBO = llvm::dyn_cast<llvm::Instruction>(PredOp)) {
        if (llvm::isa<llvm::FPMathOperator>(BO))
          PredBO->setFastMathFlags(BO->getFastMathFlags());
      }
      llvm::IRBuilder<> PhiB(PN0);
      llvm::PHINode *NewPN = PhiB.CreatePHI(BO->getType(), N);
      NewPN->addIncoming(PredOp, non_const_bb);
      for (auto &E : const_edges) {
        NewPN->addIncoming(E.second, E.first);
      }
      BO->replaceAllUsesWith(NewPN);
      BO->eraseFromParent();
      if (PN0->use_empty()) PN0->eraseFromParent();
      if (PN1->use_empty()) PN1->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}


/* InstCombinerImpl::visitSub / visitMul / visitAdd negation & sub-of-sub folds
 * (ported from mali_ic.py::_fold_sub_and_neg_mul):
 *   1. `mul iN X, (sub iN 0, Y)` (single-use neg) -> `sub iN 0, (mul iN X, Y)`
 *   2. `add iN (sub iN 0, A), (sub iN C, B)` (single-use subs, C != 0) -> `sub iN C, (add iN B, A)`
 *   3. `sub iN (sub iN C, X), Y` (single-use inner sub) -> `sub iN C, (add iN X, Y)`
 */
static bool fold_sub_and_neg_mul(llvm::Function &F) {
  bool changed = false;
  auto match_sub_const = [](llvm::Value *V, llvm::ConstantInt *&C,
                            llvm::Value *&X) -> llvm::BinaryOperator * {
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!BO || BO->getOpcode() != llvm::Instruction::Sub || !BO->hasOneUse())
      return nullptr;
    C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
    if (!C) return nullptr;
    X = BO->getOperand(1);
    return BO;
  };
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || !BO->getType()->isIntegerTy())
        continue;
      unsigned Opc = BO->getOpcode();
      if (Opc == llvm::Instruction::Mul) {
        llvm::ConstantInt *C = nullptr;
        llvm::Value *Inner = nullptr;
        llvm::BinaryOperator *Neg = match_sub_const(BO->getOperand(1), C, Inner);
        if (Neg && C->isZero() && !llvm::isa<llvm::Constant>(BO->getOperand(0))) {
          llvm::IRBuilder<> B(BO);
          llvm::Value *NewMul = B.CreateMul(BO->getOperand(0), Inner);
          llvm::Value *NewNeg = B.CreateSub(C, NewMul);
          BO->replaceAllUsesWith(NewNeg);
          BO->eraseFromParent();
          if (Neg->use_empty()) Neg->eraseFromParent();
          changed = true;
          continue;
        }
        Neg = match_sub_const(BO->getOperand(0), C, Inner);
        if (Neg && C->isZero() && !llvm::isa<llvm::Constant>(BO->getOperand(1))) {
          llvm::IRBuilder<> B(BO);
          llvm::Value *NewMul = B.CreateMul(Inner, BO->getOperand(1));
          llvm::Value *NewNeg = B.CreateSub(C, NewMul);
          BO->replaceAllUsesWith(NewNeg);
          BO->eraseFromParent();
          if (Neg->use_empty()) Neg->eraseFromParent();
          changed = true;
          continue;
        }
      } else if (Opc == llvm::Instruction::Add) {
        llvm::ConstantInt *CA = nullptr, *CB = nullptr;
        llvm::Value *XA = nullptr, *XB = nullptr;
        auto *SubA = match_sub_const(BO->getOperand(0), CA, XA);
        auto *SubB = match_sub_const(BO->getOperand(1), CB, XB);
        if (SubA && SubB && SubA != SubB && (CA->isZero() != CB->isZero())) {
          llvm::ConstantInt *CVal = CA->isZero() ? CB : CA;
          llvm::Value *First = CA->isZero() ? XB : XA;
          llvm::Value *Second = CA->isZero() ? XA : XB;
          llvm::IRBuilder<> B(BO);
          llvm::Value *NewAdd = B.CreateAdd(First, Second);
          llvm::Value *NewSub = B.CreateSub(CVal, NewAdd);
          BO->replaceAllUsesWith(NewSub);
          BO->eraseFromParent();
          if (SubA->use_empty()) SubA->eraseFromParent();
          if (SubB->use_empty()) SubB->eraseFromParent();
          changed = true;
          continue;
        }
      } else if (Opc == llvm::Instruction::Sub) {
        if (llvm::isa<llvm::Constant>(BO->getOperand(1)))
          continue;
        llvm::ConstantInt *CA = nullptr;
        llvm::Value *XA = nullptr;
        auto *SubA = match_sub_const(BO->getOperand(0), CA, XA);
        if (SubA) {
          llvm::IRBuilder<> B(BO);
          llvm::Value *NewAdd = B.CreateAdd(XA, BO->getOperand(1));
          llvm::Value *NewSub = B.CreateSub(CA, NewAdd);
          BO->replaceAllUsesWith(NewSub);
          BO->eraseFromParent();
          if (SubA->use_empty()) SubA->eraseFromParent();
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::foldPHIArgBinOpIntoPHI (ported from mali_ic.py):
 * When every incoming value of a PHINode is a single-use BinaryOperator with
 * identical opcode, flags, type, and constant RHS, sink the common binop after
 * the PHIs in the block.
 */
static bool fold_phi_arg_const_binop(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    llvm::SmallVector<llvm::PHINode *, 8> PHIs;
    for (auto &PN : BB.phis())
      PHIs.push_back(&PN);
    for (llvm::PHINode *PN : PHIs) {
      unsigned N = PN->getNumIncomingValues();
      if (N < 2) continue;
      llvm::BinaryOperator *FirstBO = nullptr;
      llvm::Constant *ConstRHS = nullptr;
      bool all_match = true;
      llvm::SmallVector<llvm::BinaryOperator *, 8> IncBOs;
      for (unsigned i = 0; i < N; ++i) {
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(PN->getIncomingValue(i));
        if (!BO || !BO->hasOneUse() || BO->getType() != PN->getType()) {
          all_match = false;
          break;
        }
        auto *CRHS = llvm::dyn_cast<llvm::Constant>(BO->getOperand(1));
        if (!CRHS || llvm::isa<llvm::Constant>(BO->getOperand(0))) {
          all_match = false;
          break;
        }
        if (!FirstBO) {
          FirstBO = BO;
          ConstRHS = CRHS;
        } else {
          if (BO->getOpcode() != FirstBO->getOpcode() ||
              CRHS != ConstRHS ||
              !BO->isSameOperationAs(FirstBO) ||
              (llvm::isa<llvm::FPMathOperator>(BO) &&
               BO->getFastMathFlags() != FirstBO->getFastMathFlags()) ||
              (llvm::isa<llvm::OverflowingBinaryOperator>(BO) &&
               (BO->hasNoUnsignedWrap() != FirstBO->hasNoUnsignedWrap() ||
                BO->hasNoSignedWrap() != FirstBO->hasNoSignedWrap())) ||
              (llvm::isa<llvm::PossiblyExactOperator>(BO) &&
               BO->isExact() != FirstBO->isExact())) {
            all_match = false;
            break;
          }
        }
        IncBOs.push_back(BO);
      }
      if (!all_match || !FirstBO)
        continue;
      // Avoid duplicate pointers in IncBOs (same BO used on multiple edges)
      llvm::SmallPtrSet<llvm::BinaryOperator *, 8> SeenBOs;
      bool has_dup = false;
      for (auto *BO : IncBOs) {
        if (!SeenBOs.insert(BO).second) {
          has_dup = true;
          break;
        }
      }
      if (has_dup) continue;

      llvm::IRBuilder<> PhiB(PN);
      auto *NewPN = PhiB.CreatePHI(PN->getType(), N);
      for (unsigned i = 0; i < N; ++i)
        NewPN->addIncoming(IncBOs[i]->getOperand(0), PN->getIncomingBlock(i));

      llvm::IRBuilder<> PostB(BB.getFirstNonPHI());
      llvm::Value *NewBO = PostB.CreateBinOp(FirstBO->getOpcode(), NewPN, ConstRHS);
      if (auto *NewBOI = llvm::dyn_cast<llvm::BinaryOperator>(NewBO)) {
        NewBOI->copyIRFlags(FirstBO);
      }
      PN->replaceAllUsesWith(NewBO);
      PN->eraseFromParent();
      for (auto *BO : IncBOs) {
        if (BO->use_empty())
          BO->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::visitPHINode (0x231b7f0, ported from mali_ic.py):
 * Canonicalize incoming block order of every PHINode in a BasicBlock to match
 * the first PHINode in that block.
 */
static bool canonicalize_phi_incoming_order(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    llvm::SmallVector<llvm::BasicBlock *, 8> FirstOrder;
    llvm::SmallPtrSet<llvm::BasicBlock *, 8> FirstSet;
    for (auto &PN : BB.phis()) {
      unsigned N = PN.getNumIncomingValues();
      if (N < 2) continue;
      if (FirstOrder.empty()) {
        bool unique = true;
        for (unsigned i = 0; i < N; ++i) {
          llvm::BasicBlock *IncBB = PN.getIncomingBlock(i);
          if (!FirstSet.insert(IncBB).second) {
            unique = false;
            break;
          }
          FirstOrder.push_back(IncBB);
        }
        if (!unique) {
          FirstOrder.clear();
          FirstSet.clear();
        }
        continue;
      }
      if (N != FirstOrder.size()) continue;
      bool differs = false;
      llvm::SmallDenseMap<llvm::BasicBlock *, llvm::Value *, 8> B2V;
      bool matches_set = true;
      for (unsigned i = 0; i < N; ++i) {
        llvm::BasicBlock *IncBB = PN.getIncomingBlock(i);
        if (!FirstSet.count(IncBB) || !B2V.try_emplace(IncBB, PN.getIncomingValue(i)).second) {
          matches_set = false;
          break;
        }
        if (IncBB != FirstOrder[i])
          differs = true;
      }
      if (!matches_set || !differs) continue;
      for (unsigned i = 0; i < N; ++i) {
        PN.setIncomingBlock(i, FirstOrder[i]);
        PN.setIncomingValue(i, B2V[FirstOrder[i]]);
      }
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::ShrinkDemandedConstant (0x22931d0, ported from mali_ic.py):
 * Post-fixed-point narrowing of negative i32 `and` masks using LLVM 15's
 * depth-6 computeKnownBits.
 */
static bool shrink_demanded_and_masks(llvm::Function &F,
                                      const llvm::DataLayout &DL) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->getOpcode() != llvm::Instruction::And ||
          !BO->getType()->isIntegerTy(32))
        continue;
      auto *CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      if (!CI || !CI->getValue().isNegative())
        continue;
      llvm::KnownBits KB = llvm::computeKnownBits(BO->getOperand(0), DL, 1);
      if (KB.Zero.isZero())
        continue;
      llvm::APInt NewMask = CI->getValue() & ~KB.Zero;
      if (NewMask != CI->getValue()) {
        BO->setOperand(1, llvm::ConstantInt::get(BO->getType(), NewMask));
        changed = true;
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::visitMul / visitAdd (Phase 4B Batch 2, ported from mali_ic.py):
 * - mul iN X, 2^k (k > 0) -> shl [nuw] [nsw] iN X, k using KnownBits leading zeros.
 * - add i32 (and i32 X, M), C (0 <= M, C <= 0xFFFF, (M & C) != 0) -> add nuw nsw.
 */
static bool fold_pow2_mul_and_add_and_nsw(llvm::Function &F,
                                          const llvm::DataLayout &DL) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || !BO->getType()->isIntegerTy())
        continue;
      if (BO->getOpcode() == llvm::Instruction::Mul) {
        llvm::Value *LHS = BO->getOperand(0);
        llvm::Value *RHS = BO->getOperand(1);
        auto *CI = llvm::dyn_cast<llvm::ConstantInt>(RHS);
        if (!CI) {
          CI = llvm::dyn_cast<llvm::ConstantInt>(LHS);
          if (CI) std::swap(LHS, RHS);
        }
        if (!CI) continue;
        const llvm::APInt &Val = CI->getValue();
        if (!Val.isPowerOf2()) continue;
        unsigned ShAmt = Val.exactLogBase2();
        if (ShAmt == 0 || ShAmt >= BO->getType()->getIntegerBitWidth())
          continue;
        llvm::KnownBits KB = llvm::computeKnownBits(LHS, DL, 0);
        unsigned LZ = KB.countMinLeadingZeros();
        bool NUW = (LZ >= ShAmt) || BO->hasNoUnsignedWrap();
        bool NSW = (LZ > ShAmt) || BO->hasNoSignedWrap();
        llvm::IRBuilder<> B(BO);
        llvm::Value *Shl = B.CreateShl(
            LHS, llvm::ConstantInt::get(BO->getType(), ShAmt), "", NUW, NSW);
        BO->replaceAllUsesWith(Shl);
        BO->eraseFromParent();
        changed = true;
      } else if (BO->getOpcode() == llvm::Instruction::Add &&
                 BO->getType()->isIntegerTy(32)) {
        llvm::Value *LHS = BO->getOperand(0);
        llvm::Value *RHS = BO->getOperand(1);
        auto *CI = llvm::dyn_cast<llvm::ConstantInt>(RHS);
        bool swapped = false;
        if (!CI) {
          CI = llvm::dyn_cast<llvm::ConstantInt>(LHS);
          if (CI) {
            std::swap(LHS, RHS);
            swapped = true;
          }
        }
        if (!CI) continue;
        if (swapped) {
          BO->setOperand(0, LHS);
          BO->setOperand(1, RHS);
          changed = true;
        }
        if (BO->hasNoUnsignedWrap() && BO->hasNoSignedWrap()) continue;
        int64_t Imm = CI->getSExtValue();
        if (Imm < 0 || Imm > 0xFFFF) continue;
        auto *AndOp = llvm::dyn_cast<llvm::BinaryOperator>(LHS);
        if (!AndOp || AndOp->getOpcode() != llvm::Instruction::And) continue;
        auto *MaskC = llvm::dyn_cast<llvm::ConstantInt>(AndOp->getOperand(1));
        if (!MaskC) continue;
        uint64_t Mask = MaskC->getZExtValue();
        if (Mask <= 0xFFFF && (Mask & static_cast<uint64_t>(Imm)) != 0) {
          BO->setHasNoUnsignedWrap(true);
          BO->setHasNoSignedWrap(true);
          changed = true;
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::visitLShr / SimplifyDemandedBits (Phase 4B Batch 2):
 * - lshr (shl nuw [nsw] X, C1), C2 (C1 > C2 > 0) -> shl nuw [nsw] X, (C1 - C2)
 * - lshr (add (shl nuw [nsw] X, S), K), S (0 <= K < (1 << S)) -> X
 */
static bool fold_lshr_of_shl_nuw(llvm::Function &F) {
  bool changed = false;
  llvm::SmallPtrSet<llvm::Value *, 8> shl_from_lshr;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!LShr || LShr->getOpcode() != llvm::Instruction::LShr ||
          !LShr->getType()->isIntegerTy())
        continue;
      auto *Sh2C = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
      if (!Sh2C || Sh2C->isZero()) continue;
      unsigned BW = LShr->getType()->getIntegerBitWidth();
      uint64_t C2 = Sh2C->getZExtValue();
      if (C2 == 0 || C2 >= BW) continue;

      llvm::Value *Src = LShr->getOperand(0);
      if (auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(Src);
          Shl && Shl->getOpcode() == llvm::Instruction::Shl &&
          Shl->hasNoUnsignedWrap()) {
        auto *Sh1C = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
        if (Sh1C) {
          uint64_t C1 = Sh1C->getZExtValue();
          if (C1 > C2 && C1 < BW) {
            llvm::IRBuilder<> B(LShr);
            llvm::Value *NewShl = B.CreateShl(
                Shl->getOperand(0),
                llvm::ConstantInt::get(LShr->getType(), C1 - C2), "",
                /*HasNUW=*/true, /*HasNSW=*/Shl->hasNoSignedWrap());
            shl_from_lshr.insert(NewShl);
            LShr->replaceAllUsesWith(NewShl);
            LShr->eraseFromParent();
            if (Shl->use_empty()) Shl->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
      if (auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(Src);
          Add && Add->getOpcode() == llvm::Instruction::Add) {
        auto *KC = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(1));
        auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(Add->getOperand(0));
        if (KC && Shl && Shl->getOpcode() == llvm::Instruction::Shl &&
            Shl->hasNoUnsignedWrap() &&
            (Add->hasNoUnsignedWrap() || shl_from_lshr.count(Shl))) {
          auto *Sh1C = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
          if (Sh1C && Sh1C->getZExtValue() == C2 && C2 < 64) {
            const llvm::APInt &KVal = KC->getValue();
            if (!KVal.isNegative() && KVal.ult(llvm::APInt(BW, 1ULL << C2))) {
              LShr->replaceAllUsesWith(Shl->getOperand(0));
              LShr->eraseFromParent();
              if (Add->use_empty()) Add->eraseFromParent();
              if (Shl->use_empty()) Shl->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::visitZExt (Phase 4B Batch 2):
 * zext (zext X to MidTy) to DstTy -> zext X to DstTy
 */
static bool fold_nested_zext(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(&*It++);
      if (!ZE || !ZE->getType()->isIntegerTy()) continue;
      auto *Inner = llvm::dyn_cast<llvm::ZExtInst>(ZE->getOperand(0));
      if (!Inner || !Inner->getSrcTy()->isIntegerTy()) continue;
      llvm::IRBuilder<> B(ZE);
      llvm::Value *NewZE = B.CreateZExt(Inner->getOperand(0), ZE->getType());
      ZE->replaceAllUsesWith(NewZE);
      ZE->eraseFromParent();
      if (Inner->use_empty()) Inner->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

static bool is_32bit_load_bitcast_ty(llvm::Type *Ty) {
  if (Ty->isIntegerTy(32) || Ty->isFloatTy())
    return true;
  if (auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(Ty)) {
    unsigned N = VTy->getNumElements();
    llvm::Type *ETy = VTy->getElementType();
    if (N == 4 && ETy->isIntegerTy(8)) return true;
    if (N == 2 && (ETy->isIntegerTy(16) || ETy->isHalfTy())) return true;
  }
  return false;
}

/* InstCombinerImpl::visitBitCast / combineLoadToNewType (Phase 4B Batch 2):
 * - Fold bitcast (single-use load T1, (bitcast ptr to T1*)) to T2
 *   for equal-width 32-bit scalar/packed-vector types.
 * - Canonicalize ConstantExpr GEP first index `i32 0` -> `i64 0` on addrspace(3) globals.
 */
static bool combine_load_to_new_type(llvm::Function &F) {
  bool changed = false;
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Inst)) {
        llvm::Type *SrcTy = BC->getSrcTy();
        llvm::Type *DstTy = BC->getDestTy();
        if (SrcTy == DstTy || !is_32bit_load_bitcast_ty(SrcTy) ||
            !is_32bit_load_bitcast_ty(DstTy))
          continue;
        auto *LI = llvm::dyn_cast<llvm::LoadInst>(BC->getOperand(0));
        if (!LI || !LI->hasOneUse() || !LI->isSimple() || LI->getType() != SrcTy)
          continue;
        unsigned AS = LI->getPointerAddressSpace();
        llvm::PointerType *NewPtrTy = llvm::PointerType::get(DstTy, AS);
        llvm::Value *Ptr = LI->getPointerOperand();
        if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(Ptr)) {
          if (PBC->getSrcTy()->getPointerAddressSpace() != AS) continue;
          llvm::IRBuilder<> B(static_cast<llvm::Instruction *>(LI));
          llvm::Value *NewPtr = B.CreateBitCast(PBC->getOperand(0), NewPtrTy);
          llvm::IRBuilder<> BL(LI);
          llvm::LoadInst *NewLI = BL.CreateAlignedLoad(DstTy, NewPtr, LI->getAlign());
          NewLI->copyMetadata(*LI);
          BC->replaceAllUsesWith(NewLI);
          BC->eraseFromParent();
          LI->eraseFromParent();
          if (PBC->use_empty()) PBC->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *PCE = llvm::dyn_cast<llvm::ConstantExpr>(Ptr);
            PCE && PCE->getOpcode() == llvm::Instruction::BitCast) {
          if (PCE->getOperand(0)->getType()->getPointerAddressSpace() != AS) continue;
          llvm::Constant *NewPtr =
              llvm::ConstantExpr::getBitCast(PCE->getOperand(0), NewPtrTy);
          llvm::IRBuilder<> BL(LI);
          llvm::LoadInst *NewLI = BL.CreateAlignedLoad(DstTy, NewPtr, LI->getAlign());
          NewLI->copyMetadata(*LI);
          BC->replaceAllUsesWith(NewLI);
          BC->eraseFromParent();
          LI->eraseFromParent();
          changed = true;
          continue;
        }
      }
      /* Canonicalize constant GEP first index `i32 0` -> `i64 0` on addrspace(3) globals,
       * including GEPs nested inside ConstantExpr::BitCast. */
      auto canon_ce = [&](auto &self, llvm::Constant *C) -> llvm::Constant * {
        auto *CE = llvm::dyn_cast<llvm::ConstantExpr>(C);
        if (!CE) return C;
        if (CE->getOpcode() == llvm::Instruction::BitCast) {
          llvm::Constant *Inner = self(self, CE->getOperand(0));
          if (Inner != CE->getOperand(0))
            return llvm::ConstantExpr::getBitCast(Inner, CE->getType());
          return C;
        }
        if (CE->getOpcode() == llvm::Instruction::GetElementPtr && CE->getNumOperands() >= 3) {
          auto *BaseGV = llvm::dyn_cast<llvm::GlobalValue>(CE->getOperand(0));
          if (BaseGV && BaseGV->getAddressSpace() == 3) {
            auto *Idx0 = llvm::dyn_cast<llvm::ConstantInt>(CE->getOperand(1));
            auto *Idx1 = llvm::dyn_cast<llvm::ConstantInt>(CE->getOperand(2));
            if (Idx0 && Idx1 && Idx0->getType()->isIntegerTy(32) && Idx0->isZero() &&
                Idx1->getType()->isIntegerTy(64)) {
              auto *GEPOp = llvm::cast<llvm::GEPOperator>(CE);
              llvm::SmallVector<llvm::Constant *, 4> Idxs;
              Idxs.push_back(llvm::ConstantInt::get(I64Ty, 0));
              for (unsigned k = 2; k < CE->getNumOperands(); ++k)
                Idxs.push_back(llvm::cast<llvm::Constant>(CE->getOperand(k)));
              return llvm::ConstantExpr::getGetElementPtr(
                  GEPOp->getSourceElementType(), CE->getOperand(0), Idxs,
                  GEPOp->isInBounds());
            }
          }
        }
        return C;
      };
      for (unsigned oi = 0, oe = Inst->getNumOperands(); oi < oe; ++oi) {
        if (auto *C = llvm::dyn_cast<llvm::Constant>(Inst->getOperand(oi))) {
          llvm::Constant *NewC = canon_ce(canon_ce, C);
          if (NewC != C) {
            Inst->setOperand(oi, NewC);
            changed = true;
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::visitSelectInst / visitFNeg / visitFAdd / visitFSub /
 * visitSub / visitExtractElementInst / visitShuffleVectorInst / visitOr
 * (Phase 4B Batch 2, ported from mali_ic.py Pass 6).
 */
static bool fold_fneg_fadd_fsub_and_select_bool(llvm::Function &F) {
  bool changed = false;
  bool single_bb = (F.size() == 1);
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());
  llvm::StringMap<llvm::CallInst *> seen_pure_calls;

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;

      /* Pure zero-arg Bifrost intrinsic CSE in single-BB functions */
      if (single_bb) {
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(Inst);
            CI && CI->arg_size() == 0 && CI->getCalledFunction()) {
          llvm::StringRef Name = CI->getCalledFunction()->getName();
          if (Name == "llvm.bifrost.get.sample.centroid.id" ||
              Name == "llvm.bifrost.get.cumulative.coverage" ||
              Name == "llvm.bifrost.get.vertex.index" ||
              Name == "llvm.bifrost.get.instance.index") {
            auto [EntryIt, Inserted] = seen_pure_calls.try_emplace(Name, CI);
            if (!Inserted) {
              CI->replaceAllUsesWith(EntryIt->second);
              CI->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      /* visitSub: sub C, ctlz/cttz/ctpop -> sub nsw C, ... */
      if (auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          Sub && Sub->getOpcode() == llvm::Instruction::Sub &&
          !Sub->hasNoSignedWrap() && Sub->getType()->isIntegerTy()) {
        auto *LC = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
        auto *CI = llvm::dyn_cast<llvm::CallInst>(Sub->getOperand(1));
        if (LC && CI) {
          auto IID = CI->getIntrinsicID();
          if (IID == llvm::Intrinsic::ctlz || IID == llvm::Intrinsic::cttz ||
              IID == llvm::Intrinsic::ctpop) {
            unsigned W = Sub->getType()->getIntegerBitWidth();
            if (W <= 64) {
              int64_t C = LC->getSExtValue();
              int64_t Lo = -(int64_t(1) << (W - 1));
              int64_t Hi = (int64_t(1) << (W - 1)) - 1;
              if (C <= Hi && (C - static_cast<int64_t>(W)) >= Lo) {
                Sub->setHasNoSignedWrap(true);
                changed = true;
                continue;
              }
            }
          }
        }
      }

      /* visitSelectInst: select i1 C, iN 1, iN 0 -> zext;
       * select i1 (single-use fcmp), iN 0, iN 1 -> invert fcmp + zext */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inst);
          SI && SI->getType()->isIntegerTy() &&
          SI->getCondition()->getType()->isIntegerTy(1)) {
        auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        if (CT && CF && CT->isOne() && CF->isZero()) {
          llvm::IRBuilder<> B(SI);
          llvm::Value *ZE = B.CreateZExt(SI->getCondition(), SI->getType());
          SI->replaceAllUsesWith(ZE);
          SI->eraseFromParent();
          changed = true;
          continue;
        }
        if (CT && CF && CT->isZero() && CF->isOne()) {
          if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(SI->getCondition());
              FC && FC->hasOneUse()) {
            auto InvP = llvm::FCmpInst::getInversePredicate(FC->getPredicate());
            if (InvP != llvm::CmpInst::BAD_FCMP_PREDICATE) {
              FC->setPredicate(InvP);
              llvm::IRBuilder<> B(SI);
              llvm::Value *ZE = B.CreateZExt(FC, SI->getType());
              SI->replaceAllUsesWith(ZE);
              SI->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      /* visitFNeg: fneg(fneg X), fneg nsz (fsub nsz A, B), fneg(fadd X, C) */
      if (auto *FN = llvm::dyn_cast<llvm::UnaryOperator>(Inst);
          FN && FN->getOpcode() == llvm::Instruction::FNeg) {
        llvm::Value *Op = FN->getOperand(0);
        if (auto *InnerFN = llvm::dyn_cast<llvm::UnaryOperator>(Op);
            InnerFN && InnerFN->getOpcode() == llvm::Instruction::FNeg) {
          FN->replaceAllUsesWith(InnerFN->getOperand(0));
          FN->eraseFromParent();
          if (InnerFN->use_empty()) InnerFN->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *FS = llvm::dyn_cast<llvm::BinaryOperator>(Op);
            FS && FS->getOpcode() == llvm::Instruction::FSub &&
            FS->hasOneUse() && FS->hasNoSignedZeros() && FN->hasNoSignedZeros()) {
          llvm::IRBuilder<> B(FN);
          B.setFastMathFlags(FN->getFastMathFlags());
          llvm::Value *NewFS = B.CreateFSub(FS->getOperand(1), FS->getOperand(0));
          FN->replaceAllUsesWith(NewFS);
          FN->eraseFromParent();
          FS->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *FA = llvm::dyn_cast<llvm::BinaryOperator>(Op);
            FA && FA->getOpcode() == llvm::Instruction::FAdd &&
            FA->hasOneUse() && (FA->hasNoSignedZeros() || FN->hasNoSignedZeros())) {
          if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FA->getOperand(1))) {
            llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
            llvm::IRBuilder<> B(FN);
            B.setFastMathFlags(FN->getFastMathFlags());
            llvm::Value *NewFS = B.CreateFSub(NegC, FA->getOperand(0));
            FN->replaceAllUsesWith(NewFS);
            FN->eraseFromParent();
            FA->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* visitFAdd: fadd (fneg A), (fneg B) / fadd (fneg A), B / fadd A, (fneg B) */
      if (auto *FA = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          FA && FA->getOpcode() == llvm::Instruction::FAdd) {
        auto *FNA = llvm::dyn_cast<llvm::UnaryOperator>(FA->getOperand(0));
        auto *FNB = llvm::dyn_cast<llvm::UnaryOperator>(FA->getOperand(1));
        bool isFNA = FNA && FNA->getOpcode() == llvm::Instruction::FNeg;
        bool isFNB = FNB && FNB->getOpcode() == llvm::Instruction::FNeg;
        if (isFNA && isFNB && (FNA->hasOneUse() || FNB->hasOneUse())) {
          llvm::IRBuilder<> B(FA);
          B.setFastMathFlags(FA->getFastMathFlags());
          llvm::Value *Sum = B.CreateFAdd(FNB->getOperand(0), FNA->getOperand(0));
          llvm::Value *Neg = B.CreateFNeg(Sum);
          FA->replaceAllUsesWith(Neg);
          FA->eraseFromParent();
          if (FNA->use_empty()) FNA->eraseFromParent();
          if (FNB->use_empty()) FNB->eraseFromParent();
          changed = true;
          continue;
        }
        if (isFNA) {
          llvm::IRBuilder<> B(FA);
          B.setFastMathFlags(FA->getFastMathFlags());
          llvm::Value *Sub = B.CreateFSub(FA->getOperand(1), FNA->getOperand(0));
          FA->replaceAllUsesWith(Sub);
          FA->eraseFromParent();
          if (FNA->use_empty()) FNA->eraseFromParent();
          changed = true;
          continue;
        }
        if (isFNB) {
          llvm::IRBuilder<> B(FA);
          B.setFastMathFlags(FA->getFastMathFlags());
          llvm::Value *Sub = B.CreateFSub(FA->getOperand(0), FNB->getOperand(0));
          FA->replaceAllUsesWith(Sub);
          FA->eraseFromParent();
          if (FNB->use_empty()) FNB->eraseFromParent();
          changed = true;
          continue;
        }
      }

      /* visitFSub: fsub A, (fneg B) / fsub (single-use fneg A), B /
       * fsub nsz A, (single-use fsub nsz X, Y) */
      if (auto *FS = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          FS && FS->getOpcode() == llvm::Instruction::FSub) {
        auto *FNA = llvm::dyn_cast<llvm::UnaryOperator>(FS->getOperand(0));
        auto *FNB = llvm::dyn_cast<llvm::UnaryOperator>(FS->getOperand(1));
        bool isFNA = FNA && FNA->getOpcode() == llvm::Instruction::FNeg;
        bool isFNB = FNB && FNB->getOpcode() == llvm::Instruction::FNeg;
        if (isFNB) {
          llvm::IRBuilder<> B(FS);
          B.setFastMathFlags(FS->getFastMathFlags());
          llvm::Value *Add = B.CreateFAdd(FS->getOperand(0), FNB->getOperand(0));
          FS->replaceAllUsesWith(Add);
          FS->eraseFromParent();
          if (FNB->use_empty()) FNB->eraseFromParent();
          changed = true;
          continue;
        }
        if (isFNA && FNA->hasOneUse()) {
          llvm::IRBuilder<> B(FS);
          B.setFastMathFlags(FS->getFastMathFlags());
          llvm::Value *Add = B.CreateFAdd(FNA->getOperand(0), FS->getOperand(1));
          llvm::Value *Neg = B.CreateFNeg(Add);
          FS->replaceAllUsesWith(Neg);
          FS->eraseFromParent();
          if (FNA->use_empty()) FNA->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *InnerFS = llvm::dyn_cast<llvm::BinaryOperator>(FS->getOperand(1));
            InnerFS && InnerFS->getOpcode() == llvm::Instruction::FSub &&
            InnerFS->hasOneUse() && FS->hasNoSignedZeros() &&
            InnerFS->hasNoSignedZeros()) {
          llvm::Value *X = InnerFS->getOperand(0);
          llvm::Value *Y = InnerFS->getOperand(1);
          InnerFS->setOperand(0, Y);
          InnerFS->setOperand(1, X);
          llvm::IRBuilder<> B(FS);
          B.setFastMathFlags(FS->getFastMathFlags());
          llvm::Value *Add = B.CreateFAdd(FS->getOperand(0), InnerFS);
          FS->replaceAllUsesWith(Add);
          FS->eraseFromParent();
          changed = true;
          continue;
        }
      }

      /* visitExtractElementInst: extract-of-insert forwarding */
      if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(Inst)) {
        auto *IdxC = llvm::dyn_cast<llvm::ConstantInt>(EE->getIndexOperand());
        if (IdxC) {
          uint64_t Lane = IdxC->getZExtValue();
          llvm::Value *Cur = EE->getVectorOperand();
          llvm::Value *Forwarded = nullptr;
          while (auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(Cur)) {
            auto *InsIdx = llvm::dyn_cast<llvm::ConstantInt>(IE->getOperand(2));
            if (!InsIdx) break;
            if (InsIdx->getZExtValue() == Lane) {
              Forwarded = IE->getOperand(1);
              break;
            }
            Cur = IE->getOperand(0);
          }
          if (Forwarded) {
            EE->replaceAllUsesWith(Forwarded);
            EE->eraseFromParent();
            changed = true;
            continue;
          }
          if (Cur != EE->getVectorOperand() && !llvm::isa<llvm::UndefValue>(Cur)) {
            EE->setOperand(0, Cur);
            changed = true;
            continue;
          }
        }
      }

      /* visitShuffleVectorInst: unary 2-lane shufflevector <N x T> %v, undef, <k0, k1>
       * -> extractelement + insertelement pair (canonical i64 indices) */
      if (auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(Inst)) {
        auto *RetVTy = llvm::dyn_cast<llvm::FixedVectorType>(SV->getType());
        if (RetVTy && RetVTy->getNumElements() == 2 &&
            llvm::isa<llvm::UndefValue>(SV->getOperand(1)) &&
            !llvm::isa<llvm::Constant>(SV->getOperand(0))) {
          auto Mask = SV->getShuffleMask();
          if (Mask.size() == 2 && Mask[0] >= 0 && Mask[1] >= 0) {
            auto *InVTy = llvm::cast<llvm::FixedVectorType>(SV->getOperand(0)->getType());
            int InN = static_cast<int>(InVTy->getNumElements());
            if (Mask[0] < InN && Mask[1] < InN) {
              llvm::IRBuilder<> B(SV);
              llvm::Value *E0 = B.CreateExtractElement(
                  SV->getOperand(0), llvm::ConstantInt::get(I64Ty, Mask[0]));
              llvm::Value *I0 = B.CreateInsertElement(
                  llvm::UndefValue::get(RetVTy), E0, llvm::ConstantInt::get(I64Ty, 0));
              llvm::Value *E1 = B.CreateExtractElement(
                  SV->getOperand(0), llvm::ConstantInt::get(I64Ty, Mask[1]));
              llvm::Value *I1 = B.CreateInsertElement(
                  I0, E1, llvm::ConstantInt::get(I64Ty, 1));
              SV->replaceAllUsesWith(I1);
              SV->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      /* Funnel-shift left (rotate): or i32 (shl X, k), (lshr X, 32-k) -> @llvm.fshl.i32 */
      if (auto *Or = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          Or && Or->getOpcode() == llvm::Instruction::Or &&
          Or->getType()->isIntegerTy(32)) {
        auto *Op0 = llvm::dyn_cast<llvm::BinaryOperator>(Or->getOperand(0));
        auto *Op1 = llvm::dyn_cast<llvm::BinaryOperator>(Or->getOperand(1));
        if (Op0 && Op1) {
          llvm::BinaryOperator *Shl = nullptr, *LShr = nullptr;
          if (Op0->getOpcode() == llvm::Instruction::Shl &&
              Op1->getOpcode() == llvm::Instruction::LShr) {
            Shl = Op0; LShr = Op1;
          } else if (Op1->getOpcode() == llvm::Instruction::Shl &&
                     Op0->getOpcode() == llvm::Instruction::LShr) {
            Shl = Op1; LShr = Op0;
          }
          if (Shl && LShr && Shl->getOperand(0) == LShr->getOperand(0)) {
            auto *K1 = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
            auto *K2 = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
            if (K1 && K2 && K1->getZExtValue() > 0 && K2->getZExtValue() > 0 &&
                K1->getZExtValue() + K2->getZExtValue() == 32) {
              llvm::Value *X = Shl->getOperand(0);
              llvm::Function *FshlFn = llvm::Intrinsic::getDeclaration(
                  F.getParent(), llvm::Intrinsic::fshl, {Or->getType()});
              llvm::IRBuilder<> B(Or);
              llvm::Value *Call = B.CreateCall(FshlFn, {X, X, K1});
              Or->replaceAllUsesWith(Call);
              Or->eraseFromParent();
              if (Shl->use_empty()) Shl->eraseFromParent();
              if (LShr->use_empty()) LShr->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl Pass 7(a), (b), (b1), (b2), (b3) (Phase 4B Batch 2):
 * - (a) <1 x T> insertelement + <2 x i32> shufflevector pair -> 2x insertelement <2 x T>,
 *       and shufflevector <2 x T> <C0, undef>, %v, <0, 3> -> extract + insert.
 * - (b) and (xor X, -1), C -> xor (and X, C), C (scalar or splat vector).
 * - (b1) add C, X -> add X, C; single-use shl (add i32 X, C1), k -> add (shl X, k), C1<<k.
 * - (b2) single-use shl (and i32 X, C1), k -> and (shl [nuw] [nsw] X, k), C1<<k.
 * - (b3) single-use add (add i32 X, C1), C2 -> add [nuw] [nsw] X, C1+C2.
 */
static bool fold_shuf_and_shift_reassoc(llvm::Function &F,
                                        const llvm::DataLayout &DL) {
  bool changed = false;
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;

      /* (a) <1 x T> insert + shufflevector pair -> 2x insertelement <2 x T>;
       *     and shufflevector <2 x T> <C0, undef>, %v, <0, 3> -> extract + insert */
      if (auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(Inst)) {
        auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(SV->getType());
        auto Mask = SV->getShuffleMask();
        if (VTy && VTy->getNumElements() == 2 && Mask.size() == 2 &&
            Mask[0] == 0 && Mask[1] == 3) {
          /* Subcase 1: both operands are shufflevector <1 x T> (insertelement undef, x, 0) */
          auto extract_s12 = [](llvm::Value *V, int want_lane) -> llvm::Value * {
            auto *S = llvm::dyn_cast<llvm::ShuffleVectorInst>(V);
            if (!S || !llvm::isa<llvm::UndefValue>(S->getOperand(1))) return nullptr;
            auto *InTy = llvm::dyn_cast<llvm::FixedVectorType>(S->getOperand(0)->getType());
            if (!InTy || InTy->getNumElements() != 1) return nullptr;
            auto M = S->getShuffleMask();
            if (M.size() != 2) return nullptr;
            if (want_lane == 0 && !(M[0] == 0 && M[1] < 0)) return nullptr;
            if (want_lane == 1 && !(M[0] < 0 && M[1] == 0)) return nullptr;
            auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(S->getOperand(0));
            if (!IE || !llvm::isa<llvm::UndefValue>(IE->getOperand(0))) return nullptr;
            auto *IC = llvm::dyn_cast<llvm::ConstantInt>(IE->getOperand(2));
            if (!IC || !IC->isZero()) return nullptr;
            return IE->getOperand(1);
          };
          llvm::Value *V0 = extract_s12(SV->getOperand(0), 0);
          llvm::Value *V1 = extract_s12(SV->getOperand(1), 1);
          if (V0 && V1) {
            llvm::IRBuilder<> B(SV);
            llvm::Value *I0 = B.CreateInsertElement(
                llvm::UndefValue::get(VTy), V0, llvm::ConstantInt::get(I64Ty, 0));
            llvm::Value *I1 = B.CreateInsertElement(
                I0, V1, llvm::ConstantInt::get(I64Ty, 1));
            SV->replaceAllUsesWith(I1);
            SV->eraseFromParent();
            changed = true;
            continue;
          }
          /* Subcase 2: shufflevector <2 x T> <C0, ?>, %v, <0, 3> */
          if (auto *CV = llvm::dyn_cast<llvm::Constant>(SV->getOperand(0));
              CV && !llvm::isa<llvm::UndefValue>(CV) &&
              !llvm::isa<llvm::Constant>(SV->getOperand(1))) {
            llvm::Constant *C0 = CV->getAggregateElement(0U);
            if (C0) {
              llvm::Constant *BaseVec = llvm::ConstantVector::get(
                  {C0, llvm::UndefValue::get(VTy->getElementType())});
              llvm::IRBuilder<> B(SV);
              llvm::Value *E1 = B.CreateExtractElement(
                  SV->getOperand(1), llvm::ConstantInt::get(I64Ty, 1));
              llvm::Value *I1 = B.CreateInsertElement(
                  BaseVec, E1, llvm::ConstantInt::get(I64Ty, 1));
              SV->replaceAllUsesWith(I1);
              SV->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      /* (b) and (xor X, -1), Y -> xor (and X, Y), Y (scalar or <4 x i8> splat) */
      if (auto *And = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          And && And->getOpcode() == llvm::Instruction::And &&
          !And->getType()->isIntegerTy(1)) {
        llvm::Value *Y = And->getOperand(1);
        auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(And->getOperand(0));
        if (Xor && Xor->getOpcode() == llvm::Instruction::Xor) {
          auto *AllOnes = llvm::dyn_cast<llvm::Constant>(Xor->getOperand(1));
          bool is_signmask_ashr = false;
          if (auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(Xor->getOperand(0));
              AShr && AShr->getOpcode() == llvm::Instruction::AShr &&
              AShr->getType()->isIntegerTy()) {
            if (auto *ShC = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
                ShC && ShC->getZExtValue() == AShr->getType()->getIntegerBitWidth() - 1)
              is_signmask_ashr = true;
          }
          if (AllOnes && AllOnes->isAllOnesValue() && !is_signmask_ashr) {
            llvm::IRBuilder<> B(And);
            llvm::Value *NewAnd = B.CreateAnd(Xor->getOperand(0), Y);
            llvm::Value *NewXor = B.CreateXor(NewAnd, Y);
            And->replaceAllUsesWith(NewXor);
            And->eraseFromParent();
            if (Xor->use_empty()) Xor->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* (b1) / (b2) shl (single-use add/and i32 X, C1), k */
      if (auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          Shl && Shl->getOpcode() == llvm::Instruction::Shl &&
          Shl->getType()->isIntegerTy(32)) {
        auto *KC = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
        auto *Inner = llvm::dyn_cast<llvm::BinaryOperator>(Shl->getOperand(0));
        if (KC && Inner && Inner->hasOneUse()) {
          uint64_t K = KC->getZExtValue();
          if (K > 0 && K < 32) {
            if (Inner->getOpcode() == llvm::Instruction::Add) {
              if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Inner->getOperand(1))) {
                llvm::IRBuilder<> B(Shl);
                llvm::Value *NewShl = B.CreateShl(Inner->getOperand(0), KC);
                uint32_t ShiftedC = static_cast<uint32_t>(C1->getZExtValue() << K);
                llvm::Value *NewAdd = B.CreateAdd(
                    NewShl, llvm::ConstantInt::get(Shl->getType(), ShiftedC));
                Shl->replaceAllUsesWith(NewAdd);
                Shl->eraseFromParent();
                Inner->eraseFromParent();
                changed = true;
                continue;
              }
            } else if (Inner->getOpcode() == llvm::Instruction::And) {
              if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Inner->getOperand(1))) {
                llvm::Value *BaseX = Inner->getOperand(0);
                llvm::KnownBits KB = llvm::computeKnownBits(BaseX, DL, 0);
                unsigned LZ = KB.countMinLeadingZeros();
                bool NUW = LZ >= K;
                bool NSW = LZ > K;
                llvm::IRBuilder<> B(Shl);
                llvm::Value *NewShl = B.CreateShl(BaseX, KC, "", NUW, NSW);
                uint32_t ShiftedM = static_cast<uint32_t>(C1->getZExtValue() << K);
                llvm::Value *NewAnd = B.CreateAnd(
                    NewShl, llvm::ConstantInt::get(Shl->getType(), ShiftedM));
                Shl->replaceAllUsesWith(NewAnd);
                Shl->eraseFromParent();
                Inner->eraseFromParent();
                changed = true;
                continue;
              }
            }
          }
        }
      }

      /* (b3) single-use add (add i32 X, C1), C2 -> add [nuw] [nsw] i32 X, C1+C2 */
      if (auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          Add && Add->getOpcode() == llvm::Instruction::Add &&
          Add->getType()->isIntegerTy(32)) {
        auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(1));
        auto *Inner = llvm::dyn_cast<llvm::BinaryOperator>(Add->getOperand(0));
        if (C2 && Inner && Inner->getOpcode() == llvm::Instruction::Add &&
            Inner->hasOneUse()) {
          auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Inner->getOperand(1));
          if (C1 && !C2->isZero()) {
            llvm::Value *OrigX = Inner->getOperand(0);
            uint32_t Tot = static_cast<uint32_t>(C1->getZExtValue() + C2->getZExtValue());
            llvm::KnownBits KB = llvm::computeKnownBits(OrigX, DL, 0);
            unsigned XLZ = KB.countMinLeadingZeros();
            uint64_t MaxX = (XLZ > 0 && XLZ <= 32)
                ? ((XLZ == 32) ? 0ULL : ((1ULL << (32 - XLZ)) - 1ULL))
                : 0xFFFFFFFFULL;
            bool NUW = (MaxX + static_cast<uint64_t>(Tot)) <= 0xFFFFFFFFULL;
            bool NSW = (XLZ > 0 && (MaxX + static_cast<uint64_t>(Tot)) <= 0x7FFFFFFFULL);
            llvm::IRBuilder<> B(Add);
            llvm::Value *NewAdd = B.CreateAdd(
                OrigX, llvm::ConstantInt::get(Add->getType(), Tot), "", NUW, NSW);
            Add->replaceAllUsesWith(NewAdd);
            Add->eraseFromParent();
            Inner->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}


/* MaliInstCombiner::visitShuffleVectorInst & broadcast hoist (Phase 4B Batch 3):
 * - (b4) Scalarize 4-lane combine of two unary <4 x T> shuffles (extract placed after
 *        source def, deduplicated) and direct 2-source <4 x T> shufflevector.
 * - (c)  Hoist constant addition out of @llvm.bifrost.subgroup.broadcast.any.i32.
 */
static bool fold_shuf4_and_broadcast_hoist(llvm::Function &F) {
  bool changed = false;
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());

  auto is_unary_shuf4 = [](llvm::Value *V) -> llvm::ShuffleVectorInst * {
    auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(V);
    if (!SV || !llvm::isa<llvm::UndefValue>(SV->getOperand(1)) ||
        llvm::isa<llvm::Constant>(SV->getOperand(0)))
      return nullptr;
    auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(SV->getType());
    auto *InTy = llvm::dyn_cast<llvm::FixedVectorType>(SV->getOperand(0)->getType());
    if (!VTy || !InTy || VTy->getNumElements() != 4 || InTy->getNumElements() != 4)
      return nullptr;
    return SV;
  };

  llvm::DenseMap<std::pair<llvm::Value *, int>, llvm::Value *> ext_cache;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;

      if (auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(Inst)) {
        auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(SV->getType());
        if (!VTy || VTy->getNumElements() != 4 ||
            llvm::isa<llvm::Constant>(SV->getOperand(0)) ||
            llvm::isa<llvm::Constant>(SV->getOperand(1)))
          continue;
        auto *Op0Ty = llvm::dyn_cast<llvm::FixedVectorType>(SV->getOperand(0)->getType());
        auto *Op1Ty = llvm::dyn_cast<llvm::FixedVectorType>(SV->getOperand(1)->getType());
        if (!Op0Ty || !Op1Ty || Op0Ty->getNumElements() != 4 || Op1Ty->getNumElements() != 4)
          continue;
        auto Mask = SV->getShuffleMask();
        if (Mask.size() != 4) continue;
        bool all_valid = true;
        for (int mv : Mask) {
          if (mv < 0 || mv >= 8) { all_valid = false; break; }
        }
        if (!all_valid) continue;

        auto *U0 = is_unary_shuf4(SV->getOperand(0));
        auto *U1 = is_unary_shuf4(SV->getOperand(1));
        if (U0 && U1) {
          auto M0 = U0->getShuffleMask();
          auto M1 = U1->getShuffleMask();
          if (M0.size() != 4 || M1.size() != 4) continue;
          llvm::SmallVector<std::pair<llvm::Value *, int>, 4> Resolved;
          bool ok = true;
          for (int mv : Mask) {
            if (mv < 4 && M0[mv] >= 0 && M0[mv] < 4) {
              Resolved.push_back({U0->getOperand(0), M0[mv]});
            } else if (mv >= 4 && M1[mv - 4] >= 0 && M1[mv - 4] < 4) {
              Resolved.push_back({U1->getOperand(0), M1[mv - 4]});
            } else {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
          llvm::SmallVector<llvm::Value *, 4> LaneVals;
          for (auto [SrcV, SrcLane] : Resolved) {
            auto Key = std::make_pair(SrcV, SrcLane);
            auto Found = ext_cache.find(Key);
            if (Found != ext_cache.end()) {
              LaneVals.push_back(Found->second);
            } else {
              llvm::Instruction *InsPt = SV;
              if (auto *SrcI = llvm::dyn_cast<llvm::Instruction>(SrcV)) {
                if (SrcI->getNextNode())
                  InsPt = SrcI->getNextNode();
              }
              llvm::IRBuilder<> BE(InsPt);
              llvm::Value *EV = BE.CreateExtractElement(
                  SrcV, llvm::ConstantInt::get(I64Ty, SrcLane));
              ext_cache[Key] = EV;
              LaneVals.push_back(EV);
            }
          }
          llvm::IRBuilder<> BI(SV);
          llvm::Value *Cur = llvm::UndefValue::get(VTy);
          for (unsigned li = 0; li < 4; ++li) {
            Cur = BI.CreateInsertElement(Cur, LaneVals[li], llvm::ConstantInt::get(I64Ty, li));
          }
          SV->replaceAllUsesWith(Cur);
          SV->eraseFromParent();
          if (U0->use_empty()) U0->eraseFromParent();
          if (U1->use_empty()) U1->eraseFromParent();
          changed = true;
          continue;
        } else if (!U0 && !U1) {
          llvm::IRBuilder<> B(SV);
          llvm::Value *Cur = llvm::UndefValue::get(VTy);
          for (unsigned li = 0; li < 4; ++li) {
            int mv = Mask[li];
            llvm::Value *SrcV = (mv < 4) ? SV->getOperand(0) : SV->getOperand(1);
            int SrcLane = (mv < 4) ? mv : (mv - 4);
            llvm::Value *EV = B.CreateExtractElement(
                SrcV, llvm::ConstantInt::get(I64Ty, SrcLane));
            Cur = B.CreateInsertElement(Cur, EV, llvm::ConstantInt::get(I64Ty, li));
          }
          SV->replaceAllUsesWith(Cur);
          SV->eraseFromParent();
          changed = true;
          continue;
        }
      }

      /* (c) Hoist constant addition out of @llvm.bifrost.subgroup.broadcast.any.i32 */
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(Inst);
          CI && CI->arg_size() == 1 && CI->getCalledFunction() &&
          CI->getCalledFunction()->getName() == "llvm.bifrost.subgroup.broadcast.any.i32") {
        auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(CI->getArgOperand(0));
        if (Add && Add->getOpcode() == llvm::Instruction::Add &&
            Add->getType()->isIntegerTy(32)) {
          llvm::Value *BaseX = nullptr;
          llvm::ConstantInt *CVal = nullptr;
          if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(1))) {
            BaseX = Add->getOperand(0);
            CVal = C1;
          } else if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(0))) {
            BaseX = Add->getOperand(1);
            CVal = C0;
          }
          if (BaseX && CVal && !CVal->isNegative()) {
            llvm::IRBuilder<> B(CI);
            llvm::Value *NewCall = B.CreateCall(CI->getCalledFunction(), {BaseX});
            llvm::Value *NewAdd = B.CreateAdd(NewCall, CVal);
            CI->replaceAllUsesWith(NewAdd);
            CI->eraseFromParent();
            if (Add->use_empty()) Add->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl / MaliInstCombiner Pass 7(d), (e), (f) (Phase 4B Batch 3):
 * - (d) Fold bitcast/GEP through `bitcast [N x i8]* %a to i8*`, fold GEP-of-const-array-GEP,
 *       and widen single-index i32 GEP indices to i64.
 * - (e) Narrow load i32 -> load i16 + zext when used only by `and i32 %ld, C` (0 < C <= 0xffff).
 * - (f) Canonicalize `fcmp (olt|ogt|ole|oge) %bitcast, %load` and `fadd %uitofp, %fmul`.
 */
static bool fold_gep_bitcast_and_narrow_load(llvm::Function &F) {
  bool changed = false;
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());
  llvm::Type *I16Ty = llvm::Type::getInt16Ty(F.getContext());
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;

      /* (d1) bitcast i8* (bitcast [N x i8]* %a to i8*) to T* */
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Inst)) {
        if (auto *SrcBC = llvm::dyn_cast<llvm::BitCastInst>(BC->getOperand(0))) {
          auto *SrcPTy = llvm::dyn_cast<llvm::PointerType>(SrcBC->getSrcTy());
          auto *MidPTy = llvm::dyn_cast<llvm::PointerType>(SrcBC->getDestTy());
          auto *DstPTy = llvm::dyn_cast<llvm::PointerType>(BC->getDestTy());
          if (SrcPTy && MidPTy && DstPTy &&
              SrcPTy->getAddressSpace() == 0 && MidPTy->getAddressSpace() == 0 &&
              DstPTy->getAddressSpace() == 0 &&
              MidPTy->getNonOpaquePointerElementType()->isIntegerTy(8)) {
            if (auto *ATy = llvm::dyn_cast<llvm::ArrayType>(SrcPTy->getNonOpaquePointerElementType());
                ATy && ATy->getElementType()->isIntegerTy(8)) {
              if (SrcPTy == DstPTy) {
                BC->replaceAllUsesWith(SrcBC->getOperand(0));
                BC->eraseFromParent();
              } else {
                BC->setOperand(0, SrcBC->getOperand(0));
              }
              if (SrcBC->use_empty()) SrcBC->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      /* (d2)/(d3)/(d4) GetElementPtrInst canonicalizations */
      if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(Inst)) {
        /* (d2) gep [inbounds] i8, (bitcast [N x i8]* %a to i8*), i64 idx */
        if (GEP->getNumIndices() == 1 && GEP->getSourceElementType()->isIntegerTy(8) &&
            GEP->getPointerAddressSpace() == 0 &&
            GEP->getOperand(1)->getType()->isIntegerTy(64)) {
          if (auto *SrcBC = llvm::dyn_cast<llvm::BitCastInst>(GEP->getPointerOperand())) {
            auto *SrcPTy = llvm::dyn_cast<llvm::PointerType>(SrcBC->getSrcTy());
            if (SrcPTy && SrcPTy->getAddressSpace() == 0) {
              if (auto *ATy = llvm::dyn_cast<llvm::ArrayType>(SrcPTy->getNonOpaquePointerElementType());
                  ATy && ATy->getElementType()->isIntegerTy(8)) {
                bool InB = GEP->isInBounds();
                if (!InB) {
                  if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(GEP->getOperand(1))) {
                    int64_t IdxV = CI->getSExtValue();
                    if (IdxV >= 0 && static_cast<uint64_t>(IdxV) <= ATy->getNumElements())
                      InB = true;
                  }
                }
                llvm::IRBuilder<> B(GEP);
                llvm::Value *Idxs[2] = {llvm::ConstantInt::get(I64Ty, 0), GEP->getOperand(1)};
                llvm::Value *NewGEP = InB
                    ? B.CreateInBoundsGEP(ATy, SrcBC->getOperand(0), Idxs)
                    : B.CreateGEP(ATy, SrcBC->getOperand(0), Idxs);
                GEP->replaceAllUsesWith(NewGEP);
                GEP->eraseFromParent();
                if (SrcBC->use_empty()) SrcBC->eraseFromParent();
                changed = true;
                continue;
              }
            }
          }
        }
        /* (d3) gep inbounds i8, (CE gep inbounds [N x i8], @g, 0, 0), i64 idx */
        if (GEP->isInBounds() && GEP->getNumIndices() == 1 &&
            GEP->getSourceElementType()->isIntegerTy(8) &&
            GEP->getOperand(1)->getType()->isIntegerTy(64)) {
          if (auto *CE = llvm::dyn_cast<llvm::ConstantExpr>(GEP->getPointerOperand());
              CE && CE->getOpcode() == llvm::Instruction::GetElementPtr &&
              CE->getNumOperands() == 3) {
            auto *GEPOp = llvm::cast<llvm::GEPOperator>(CE);
            auto *ATy = llvm::dyn_cast<llvm::ArrayType>(GEPOp->getSourceElementType());
            auto *I0 = llvm::dyn_cast<llvm::ConstantInt>(CE->getOperand(1));
            auto *I1 = llvm::dyn_cast<llvm::ConstantInt>(CE->getOperand(2));
            if (GEPOp->isInBounds() && ATy && ATy->getElementType()->isIntegerTy(8) &&
                I0 && I0->isZero() && I1 && I1->isZero()) {
              llvm::IRBuilder<> B(GEP);
              llvm::Value *Idxs[2] = {llvm::ConstantInt::get(I64Ty, 0), GEP->getOperand(1)};
              llvm::Value *NewGEP = B.CreateInBoundsGEP(ATy, CE->getOperand(0), Idxs);
              GEP->replaceAllUsesWith(NewGEP);
              GEP->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
        /* (d4) gep inbounds ..., i32 %idx -> zext i32 %idx to i64 + gep */
        if (GEP->isInBounds() && GEP->getNumIndices() == 1 &&
            GEP->getOperand(1)->getType()->isIntegerTy(32) &&
            !llvm::isa<llvm::Constant>(GEP->getOperand(1))) {
          llvm::IRBuilder<> B(GEP);
          llvm::Value *Ext = B.CreateZExt(GEP->getOperand(1), I64Ty);
          GEP->setOperand(1, Ext);
          changed = true;
          continue;
        }
      }

      /* (e) Narrow load i32 -> load i16 when all users are `and i32 %ld, C` (0 < C <= 0xffff) */
      if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(Inst);
          LI && LI->isSimple() && LI->getType()->isIntegerTy(32) &&
          LI->getAlign() == llvm::Align(4) && LI->getPointerAddressSpace() != 0 &&
          !LI->use_empty()) {
        auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(LI->getPointerOperand());
        if (PBC && PBC->hasOneUse()) {
          auto *SrcPTy = llvm::dyn_cast<llvm::PointerType>(PBC->getSrcTy());
          if (SrcPTy && SrcPTy->getNonOpaquePointerElementType()->isIntegerTy(8) &&
              SrcPTy->getAddressSpace() == LI->getPointerAddressSpace()) {
            bool all_and16 = true;
            unsigned user_cnt = 0;
            llvm::BinaryOperator *SingleAnd = nullptr;
            uint16_t SingleMask = 0;
            for (llvm::User *U : LI->users()) {
              auto *And = llvm::dyn_cast<llvm::BinaryOperator>(U);
              if (!And || And->getOpcode() != llvm::Instruction::And ||
                  And->getOperand(0) != LI) {
                all_and16 = false;
                break;
              }
              auto *MC = llvm::dyn_cast<llvm::ConstantInt>(And->getOperand(1));
              if (!MC || MC->isZero() || MC->getZExtValue() > 0xFFFF) {
                all_and16 = false;
                break;
              }
              SingleAnd = And;
              SingleMask = static_cast<uint16_t>(MC->getZExtValue());
              user_cnt++;
            }
            if (all_and16 && user_cnt >= 1) {
              unsigned AS = LI->getPointerAddressSpace();
              llvm::PointerType *I16PtrTy = llvm::PointerType::get(I16Ty, AS);
              llvm::IRBuilder<> BP(PBC);
              llvm::Value *NewPtr = BP.CreateBitCast(PBC->getOperand(0), I16PtrTy);
              llvm::IRBuilder<> BL(LI);
              llvm::LoadInst *NewLI = BL.CreateAlignedLoad(I16Ty, NewPtr, llvm::Align(2));
              NewLI->copyMetadata(*LI);
              if (user_cnt == 1) {
                llvm::IRBuilder<> BA(SingleAnd);
                llvm::Value *And16 = BA.CreateAnd(NewLI, llvm::ConstantInt::get(I16Ty, SingleMask));
                llvm::Value *ZE = BA.CreateZExt(And16, I32Ty);
                SingleAnd->replaceAllUsesWith(ZE);
                if (It != BB.end() && &*It == SingleAnd) ++It;
                SingleAnd->eraseFromParent();
                LI->eraseFromParent();
                PBC->eraseFromParent();
              } else {
                llvm::Value *ZE = BL.CreateZExt(NewLI, I32Ty);
                LI->replaceAllUsesWith(ZE);
                LI->eraseFromParent();
                PBC->eraseFromParent();
              }
              changed = true;
              continue;
            }
          }
        }
      }

      /* (f) Operand complexity canonicalization */
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(Inst)) {
        auto P = FC->getPredicate();
        if (P == llvm::CmpInst::FCMP_OLT || P == llvm::CmpInst::FCMP_OGT ||
            P == llvm::CmpInst::FCMP_OLE || P == llvm::CmpInst::FCMP_OGE) {
          if (llvm::isa<llvm::BitCastInst>(FC->getOperand(0)) &&
              llvm::isa<llvm::LoadInst>(FC->getOperand(1))) {
            FC->swapOperands();
            changed = true;
            continue;
          }
        }
      }
      if (auto *FA = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          FA && FA->getOpcode() == llvm::Instruction::FAdd) {
        if (llvm::isa<llvm::UIToFPInst>(FA->getOperand(0))) {
          if (auto *FM = llvm::dyn_cast<llvm::BinaryOperator>(FA->getOperand(1));
              FM && FM->getOpcode() == llvm::Instruction::FMul) {
            FA->swapOperands();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}

/* InstCombinerImpl: add nuw/nsw on smax(X, >=0), moveAddAfterMinMax (0x22c5c80),
 * foldSPFofSPF (0x22c12d0), and FoldOpIntoSelect(add) (Phase 4B Batch 3).
 */
static bool fold_add_nuw_nsw_and_minmax(llvm::Function &F) {
  enum class SPFKind { None, SMax, SMin, UMax, UMin };
  struct SPFInfo {
    SPFKind kind = SPFKind::None;
    llvm::Value *x = nullptr;
    int64_t c = 0;
    llvm::ICmpInst *cmp = nullptr;
  };
  auto classify_spf = [](llvm::SelectInst *SI) -> SPFInfo {
    SPFInfo res;
    if (!SI || !SI->getType()->isIntegerTy(32)) return res;
    auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
    if (!IC || !IC->getOperand(0)->getType()->isIntegerTy(32)) return res;
    auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
    if (!C) return res;
    llvm::Value *X = IC->getOperand(0);
    int64_t CV = C->getSExtValue();
    auto P = IC->getPredicate();
    llvm::Value *TV = SI->getTrueValue();
    llvm::Value *FV = SI->getFalseValue();
    auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
    auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
    if (TV == X && CF && CF->getSExtValue() == CV) {
      if (P == llvm::CmpInst::ICMP_SGT || P == llvm::CmpInst::ICMP_SGE) res.kind = SPFKind::SMax;
      else if (P == llvm::CmpInst::ICMP_SLT || P == llvm::CmpInst::ICMP_SLE) res.kind = SPFKind::SMin;
      else if (P == llvm::CmpInst::ICMP_UGT || P == llvm::CmpInst::ICMP_UGE) res.kind = SPFKind::UMax;
      else if (P == llvm::CmpInst::ICMP_ULT || P == llvm::CmpInst::ICMP_ULE) res.kind = SPFKind::UMin;
    } else if (FV == X && CT && CT->getSExtValue() == CV) {
      if (P == llvm::CmpInst::ICMP_SLT || P == llvm::CmpInst::ICMP_SLE) res.kind = SPFKind::SMax;
      else if (P == llvm::CmpInst::ICMP_SGT || P == llvm::CmpInst::ICMP_SGE) res.kind = SPFKind::SMin;
      else if (P == llvm::CmpInst::ICMP_ULT || P == llvm::CmpInst::ICMP_ULE) res.kind = SPFKind::UMax;
      else if (P == llvm::CmpInst::ICMP_UGT || P == llvm::CmpInst::ICMP_UGE) res.kind = SPFKind::UMin;
    }
    if (res.kind != SPFKind::None) {
      res.x = X;
      res.c = CV;
      res.cmp = IC;
    }
    return res;
  };

  bool changed = false;
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());

  /* Step 1: Infer nuw/nsw on add i32 smax(X, >=0), C */
  for (auto &BB : F) {
    for (auto &Inst : BB) {
      auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(&Inst);
      if (!Add || Add->getOpcode() != llvm::Instruction::Add ||
          !Add->getType()->isIntegerTy(32))
        continue;
      auto *CI = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(1));
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(Add->getOperand(0));
      if (!CI || !SI) continue;
      SPFInfo info = classify_spf(SI);
      if (info.kind == SPFKind::SMax && info.c >= 0) {
        int64_t AC = CI->getSExtValue();
        if (!Add->hasNoUnsignedWrap() && AC > 0 && AC <= 0x7FFFFFFFLL) {
          Add->setHasNoUnsignedWrap(true);
          changed = true;
        }
        if (!Add->hasNoSignedWrap() && AC < 0 && AC >= -0x80000000LL) {
          Add->setHasNoSignedWrap(true);
          changed = true;
        }
      }
    }
  }

  /* Step 2: moveAddAfterMinMax (0x22c5c80) */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      SPFInfo info = classify_spf(SI);
      if (info.kind == SPFKind::None || !info.cmp->hasOneUse()) continue;
      auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(info.x);
      if (!Add || Add->getOpcode() != llvm::Instruction::Add ||
          !Add->getType()->isIntegerTy(32))
        continue;
      if (Add->getNumUses() != 2) continue;
      auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(1));
      if (!C1) continue;
      int64_t c1 = C1->getSExtValue();
      int64_t c2 = info.c;
      int64_t diff = 0;
      bool is_signed = (info.kind == SPFKind::SMax || info.kind == SPFKind::SMin);
      if (is_signed) {
        if (!Add->hasNoSignedWrap()) continue;
        diff = c2 - c1;
        if (diff < -0x80000000LL || diff > 0x7FFFFFFFLL) continue;
      } else {
        if (!Add->hasNoUnsignedWrap()) continue;
        uint32_t u1 = static_cast<uint32_t>(c1), u2 = static_cast<uint32_t>(c2);
        if (u2 < u1) continue;
        diff = static_cast<int32_t>(u2 - u1);
      }
      llvm::CmpInst::Predicate NewP =
          (info.kind == SPFKind::SMax) ? llvm::CmpInst::ICMP_SGT :
          (info.kind == SPFKind::SMin) ? llvm::CmpInst::ICMP_SLT :
          (info.kind == SPFKind::UMax) ? llvm::CmpInst::ICMP_UGT :
                                         llvm::CmpInst::ICMP_ULT;
      llvm::IRBuilder<> B(SI);
      llvm::Value *DiffC = llvm::ConstantInt::get(I32Ty, static_cast<uint32_t>(diff));
      llvm::Value *NewCmp = B.CreateICmp(NewP, Add->getOperand(0), DiffC);
      llvm::Value *NewSel = B.CreateSelect(NewCmp, Add->getOperand(0), DiffC);
      llvm::Value *NewAdd = B.CreateAdd(
          NewSel, C1, "", /*HasNUW=*/!is_signed, /*HasNSW=*/is_signed);
      SI->replaceAllUsesWith(NewAdd);
      SI->eraseFromParent();
      if (info.cmp->use_empty()) info.cmp->eraseFromParent();
      if (Add->use_empty()) Add->eraseFromParent();
      changed = true;
    }
  }
  if (changed) return true;

  /* Step 3: foldSPFofSPF (0x22c12d0) */
  for (auto &BB : F) {
    for (auto &Inst : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&Inst);
      SPFInfo out_spf = classify_spf(SI);
      if (out_spf.kind == SPFKind::None) continue;
      auto *InnerSI = llvm::dyn_cast<llvm::SelectInst>(out_spf.x);
      SPFInfo in_spf = classify_spf(InnerSI);
      if (in_spf.kind != out_spf.kind) continue;
      bool can_fold = false;
      if (out_spf.kind == SPFKind::SMax && out_spf.c > in_spf.c) can_fold = true;
      else if (out_spf.kind == SPFKind::SMin && out_spf.c < in_spf.c) can_fold = true;
      else if (out_spf.kind == SPFKind::UMax &&
               static_cast<uint32_t>(out_spf.c) > static_cast<uint32_t>(in_spf.c)) can_fold = true;
      else if (out_spf.kind == SPFKind::UMin &&
               static_cast<uint32_t>(out_spf.c) < static_cast<uint32_t>(in_spf.c)) can_fold = true;
      if (can_fold) {
        if (SI->getTrueValue() == InnerSI) SI->setTrueValue(in_spf.x);
        if (SI->getFalseValue() == InnerSI) SI->setFalseValue(in_spf.x);
        changed = true;
      }
    }
  }
  if (changed) return true;

  /* Step 4: FoldOpIntoSelect(add) */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!Add || Add->getOpcode() != llvm::Instruction::Add ||
          !Add->getType()->isIntegerTy(32))
        continue;
      auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Add->getOperand(1));
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(Add->getOperand(0));
      if (!C1 || !SI || !SI->hasOneUse()) continue;
      int64_t c1 = C1->getSExtValue();
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
      auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
      if (!CT && CF) {
        int64_t c_new = CF->getSExtValue() + c1;
        if (c_new >= -0x80000000LL && c_new <= 0x7FFFFFFFLL) {
          llvm::IRBuilder<> B(Add);
          llvm::Value *NewAdd = B.CreateAdd(
              TV, C1, "", Add->hasNoUnsignedWrap(), Add->hasNoSignedWrap());
          llvm::Value *NewSel = B.CreateSelect(
              SI->getCondition(), NewAdd,
              llvm::ConstantInt::get(I32Ty, static_cast<uint32_t>(c_new)));
          Add->replaceAllUsesWith(NewSel);
          Add->eraseFromParent();
          SI->eraseFromParent();
          changed = true;
        }
      } else if (CT && !CF) {
        int64_t c_new = CT->getSExtValue() + c1;
        if (c_new >= -0x80000000LL && c_new <= 0x7FFFFFFFLL) {
          llvm::IRBuilder<> B(Add);
          llvm::Value *NewAdd = B.CreateAdd(
              FV, C1, "", Add->hasNoUnsignedWrap(), Add->hasNoSignedWrap());
          llvm::Value *NewSel = B.CreateSelect(
              SI->getCondition(),
              llvm::ConstantInt::get(I32Ty, static_cast<uint32_t>(c_new)),
              NewAdd);
          Add->replaceAllUsesWith(NewSel);
          Add->eraseFromParent();
          SI->eraseFromParent();
          changed = true;
        }
      }
    }
  }
  return changed;
}


/* ============================================================================
 * Phase 4B Batch 4 (v290):
 *  1. fold_freely_invert_icmp_with_dead_not (InstCombinerImpl::freelyInvertAllUsersOf 0x22608a0)
 *  2. narrow_shl_zext_i32_to_i64 (InstCombinerImpl::visitShl / canEvaluateShifted)
 *  3. fold_bifrost_fptoi_and_shl_lshr_tz (Mali::MaliInstCombiner::visitCallInst 0x2279360 +
 *     shl(lshr(x, k), k) -> and + trailing-zero and/add + ConstantFoldCastInstruction)
 *  4. fold_icmp_select_abs_fcmp_and_br (foldICmpWithSelect, visitCallInst(@llvm.abs),
 *     foldICmpShlConstant, foldICmpWithZextOrSext, foldICmpAndConstConst,
 *     foldICmpIntrinsicWithConstant, double-not, foldOrOfFCmps/foldAndOfFCmps,
 *     visitBranchInst predicate canonicalization)
 *  5. fold_zext_i1_mul_shl_and_nested_select (visitMul/visitShl on zext i1,
 *     zero-identity folds, and same-condition nested select collapse)
 * ============================================================================ */

static bool fold_freely_invert_icmp_with_dead_not(llvm::Function &F) {
  bool changed = false;
  llvm::SmallVector<llvm::BinaryOperator *, 8> DeadNots;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!Xor || Xor->getOpcode() != llvm::Instruction::Xor ||
          !Xor->getType()->isIntegerTy(1) || !Xor->use_empty())
        continue;
      auto *TrueC = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
      if (!TrueC || !TrueC->isOne())
        continue;
      if (llvm::isa<llvm::ICmpInst>(Xor->getOperand(0)))
        DeadNots.push_back(Xor);
    }
  }
  for (llvm::BinaryOperator *Xor : DeadNots) {
    if (!Xor->getParent() || !Xor->use_empty())
      continue;
    auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Xor->getOperand(0));
    if (!IC)
      continue;
    llvm::SmallVector<llvm::BranchInst *, 4> BrUsers;
    bool all_ok = true;
    for (llvm::User *U : IC->users()) {
      if (U == Xor)
        continue;
      auto *BI = llvm::dyn_cast<llvm::BranchInst>(U);
      if (BI && BI->isConditional() && BI->getCondition() == IC) {
        BrUsers.push_back(BI);
      } else {
        all_ok = false;
        break;
      }
    }
    if (all_ok && !BrUsers.empty()) {
      IC->setPredicate(IC->getInversePredicate());
      for (llvm::BranchInst *BI : BrUsers)
        BI->swapSuccessors();
      Xor->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

static unsigned bit_len_u64(uint64_t v) {
  unsigned bits = 0;
  while (v != 0) {
    ++bits;
    v >>= 1;
  }
  return bits;
}

static llvm::DenseMap<const llvm::Value *, unsigned>
compute_leading_zeros_map(llvm::Function &F) {
  llvm::DenseMap<const llvm::Value *, unsigned> lz;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        auto *ITy = llvm::dyn_cast<llvm::IntegerType>(SI->getType());
        auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
        if (ITy && IC) {
          auto Pred = IC->getPredicate();
          auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
          if (K && K->getBitWidth() == ITy->getBitWidth() &&
              K->getBitWidth() <= 64) {
            uint64_t kv = K->getZExtValue();
            llvm::Value *X = IC->getOperand(0);
            bool is_umin =
                ((Pred == llvm::ICmpInst::ICMP_ULT ||
                  Pred == llvm::ICmpInst::ICMP_ULE) &&
                 SI->getTrueValue() == X && SI->getFalseValue() == K) ||
                ((Pred == llvm::ICmpInst::ICMP_UGT ||
                  Pred == llvm::ICmpInst::ICMP_UGE) &&
                 SI->getTrueValue() == K && SI->getFalseValue() == X);
            if (is_umin) {
              unsigned w = ITy->getBitWidth();
              unsigned bl = bit_len_u64(kv);
              lz[SI] = (w > bl) ? (w - bl) : 0;
              continue;
            }
          }
        }
      }
      if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(&I)) {
        if (auto *SrcTy = llvm::dyn_cast<llvm::IntegerType>(ZE->getSrcTy())) {
          if (auto *DstTy = llvm::dyn_cast<llvm::IntegerType>(ZE->getDestTy())) {
            unsigned src_lz = lz.lookup(ZE->getOperand(0));
            lz[ZE] = (DstTy->getBitWidth() - SrcTy->getBitWidth()) + src_lz;
            continue;
          }
        }
      }
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        auto *ITy = llvm::dyn_cast<llvm::IntegerType>(BO->getType());
        if (!ITy || ITy->getBitWidth() > 64)
          continue;
        unsigned w = ITy->getBitWidth();
        auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        unsigned opc = BO->getOpcode();
        if (opc == llvm::Instruction::Shl && C1 && !C1->isNegative()) {
          unsigned imm = static_cast<unsigned>(C1->getZExtValue());
          unsigned lhs_lz = lz.lookup(BO->getOperand(0));
          lz[BO] = (lhs_lz > imm) ? (lhs_lz - imm) : 0;
        } else if (opc == llvm::Instruction::Add && C1 && !C1->isNegative()) {
          auto It = lz.find(BO->getOperand(0));
          if (It != lz.end()) {
            unsigned imm_bits = bit_len_u64(C1->getZExtValue());
            unsigned lhs_bits = w - It->second;
            unsigned res_bits = std::max(lhs_bits, imm_bits) + 1;
            lz[BO] = (w > res_bits) ? (w - res_bits) : 0;
          }
        } else if (opc == llvm::Instruction::Add && !C1) {
          auto ItA = lz.find(BO->getOperand(0));
          auto ItB = lz.find(BO->getOperand(1));
          if (ItA != lz.end() && ItB != lz.end()) {
            unsigned res_bits = std::max(w - ItA->second, w - ItB->second) + 1;
            lz[BO] = (w > res_bits) ? (w - res_bits) : 0;
          }
        } else if (opc == llvm::Instruction::Xor && C1 && !C1->isNegative()) {
          auto It = lz.find(BO->getOperand(0));
          if (It != lz.end()) {
            unsigned imm_bits = bit_len_u64(C1->getZExtValue());
            unsigned c_lz = (w > imm_bits) ? (w - imm_bits) : 0;
            lz[BO] = std::min(It->second, c_lz);
          }
        } else if (opc == llvm::Instruction::And && C1 && !C1->isNegative()) {
          unsigned imm_bits = bit_len_u64(C1->getZExtValue());
          lz[BO] = (w > imm_bits) ? (w - imm_bits) : 0;
        } else if (opc == llvm::Instruction::LShr && C1 && !C1->isNegative()) {
          unsigned imm = static_cast<unsigned>(C1->getZExtValue());
          lz[BO] = std::min(w, lz.lookup(BO->getOperand(0)) + imm);
        }
      }
    }
  }
  return lz;
}

static bool narrow_shl_zext_i32_to_i64(llvm::Function &F) {
  auto lz = compute_leading_zeros_map(F);
  struct BinConstInfo {
    llvm::BinaryOperator *Inst;
    llvm::Value *Lhs;
    int64_t Imm;
  };
  llvm::DenseMap<llvm::Value *, BinConstInfo> orig_shl_i32;
  llvm::DenseMap<llvm::Value *, BinConstInfo> orig_add_i32;
  llvm::DenseMap<llvm::Value *, BinConstInfo> orig_xor_i32;
  llvm::DenseMap<llvm::Value *, BinConstInfo> orig_and_i32;
  llvm::DenseMap<llvm::Value *, unsigned> rem_uses;
  for (auto &BB : F) {
    for (auto &I : BB) {
      rem_uses[&I] = I.getNumUses();
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || !BO->getType()->isIntegerTy(32))
        continue;
      auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      if (!C1)
        continue;
      unsigned opc = BO->getOpcode();
      if (opc == llvm::Instruction::Shl)
        orig_shl_i32[BO] = {BO, BO->getOperand(0), C1->getSExtValue()};
      else if (opc == llvm::Instruction::Add)
        orig_add_i32[BO] = {BO, BO->getOperand(0), C1->getSExtValue()};
      else if (opc == llvm::Instruction::Xor)
        orig_xor_i32[BO] = {BO, BO->getOperand(0), C1->getSExtValue()};
      else if (opc == llvm::Instruction::And && !C1->isNegative())
        orig_and_i32[BO] = {BO, BO->getOperand(0), C1->getSExtValue()};
    }
  }

  bool changed = false;
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      auto *Shl64 = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
      if (!Shl64 || Shl64->getOpcode() != llvm::Instruction::Shl ||
          !Shl64->getType()->isIntegerTy(64))
        continue;
      auto *K2C = llvm::dyn_cast<llvm::ConstantInt>(Shl64->getOperand(1));
      if (!K2C || K2C->isNegative() || K2C->getZExtValue() >= 32)
        continue;
      unsigned k2 = static_cast<unsigned>(K2C->getZExtValue());
      auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(Shl64->getOperand(0));
      if (!ZE || !ZE->hasOneUse() || !ZE->getSrcTy()->isIntegerTy(32))
        continue;
      llvm::Value *Inner = ZE->getOperand(0);
      if (lz.lookup(Inner) < k2)
        continue;

      llvm::IRBuilder<> B(Shl64);
      auto erase_dead_safe = [&](llvm::Instruction *Dead) {
        if (Dead && Dead->use_empty() && Dead->getParent()) {
          if (It != BB.end() && &*It == Dead)
            ++It;
          Dead->eraseFromParent();
        }
      };

      if (auto ShIt = orig_shl_i32.find(Inner); ShIt != orig_shl_i32.end()) {
        llvm::Value *Base = ShIt->second.Lhs;
        unsigned k1 = static_cast<unsigned>(ShIt->second.Imm);
        unsigned tot_k = k1 + k2;
        unsigned base_lz = lz.lookup(Base);
        if (base_lz >= tot_k && tot_k < 32) {
          bool nuw = (base_lz >= tot_k);
          bool nsw = (base_lz > tot_k);
          llvm::Value *Res32 = nullptr;
          if (rem_uses.lookup(Inner) <= 1) {
            ShIt->second.Inst->setOperand(1, llvm::ConstantInt::get(I32Ty, tot_k));
            ShIt->second.Inst->setHasNoUnsignedWrap(nuw);
            ShIt->second.Inst->setHasNoSignedWrap(nsw);
            Res32 = Inner;
          } else {
            rem_uses[Inner] -= 1;
            Res32 = B.CreateShl(Base, llvm::ConstantInt::get(I32Ty, tot_k), "", nuw, nsw);
          }
          llvm::Value *NewZ = B.CreateZExt(Res32, I64Ty);
          Shl64->replaceAllUsesWith(NewZ);
          Shl64->eraseFromParent();
          erase_dead_safe(ZE);
          changed = true;
          continue;
        }
      } else if (auto AddIt = orig_add_i32.find(Inner); AddIt != orig_add_i32.end()) {
        llvm::Value *AddLhs = AddIt->second.Lhs;
        int64_t AddC = AddIt->second.Imm;
        if (auto ShIt2 = orig_shl_i32.find(AddLhs); ShIt2 != orig_shl_i32.end()) {
          llvm::Value *Base = ShIt2->second.Lhs;
          unsigned k1 = static_cast<unsigned>(ShIt2->second.Imm);
          unsigned tot_k = k1 + k2;
          unsigned base_lz = lz.lookup(Base);
          if (base_lz >= tot_k && tot_k < 32) {
            bool nuw = (base_lz >= tot_k);
            bool nsw = (base_lz > tot_k);
            bool same_bb_add = (ShIt2->second.Inst->getParent() == &BB);
            llvm::Value *SReg = nullptr;
            if (rem_uses.lookup(AddLhs) <= 1 && same_bb_add) {
              ShIt2->second.Inst->setOperand(1, llvm::ConstantInt::get(I32Ty, tot_k));
              ShIt2->second.Inst->setHasNoUnsignedWrap(nuw);
              ShIt2->second.Inst->setHasNoSignedWrap(nsw);
              SReg = AddLhs;
            } else {
              rem_uses[AddLhs] -= 1;
              SReg = B.CreateShl(Base, llvm::ConstantInt::get(I32Ty, tot_k), "", nuw, nsw);
            }
            uint32_t scaled_c = static_cast<uint32_t>(AddC) << k2;
            llvm::Value *AddReg = B.CreateAdd(SReg, llvm::ConstantInt::get(I32Ty, scaled_c));
            llvm::Value *NewZ = B.CreateZExt(AddReg, I64Ty);
            Shl64->replaceAllUsesWith(NewZ);
            Shl64->eraseFromParent();
            erase_dead_safe(ZE);
            erase_dead_safe(AddIt->second.Inst);
            changed = true;
            continue;
          }
        }
      } else if (auto AndIt = orig_and_i32.find(Inner); AndIt != orig_and_i32.end()) {
        llvm::Value *AndSrc = AndIt->second.Lhs;
        int64_t AndMask = AndIt->second.Imm;
        bool src_is_load = false;
        if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(AndSrc))
          src_is_load = LI->getType()->isIntegerTy(32);
        unsigned in_lz = lz.lookup(Inner);
        if (in_lz >= k2 && !(src_is_load && AndMask > 0 && AndMask <= 0xFFFF)) {
          bool nuw = (in_lz >= k2);
          bool nsw = (in_lz > k2);
          llvm::Value *SReg = B.CreateShl(Inner, llvm::ConstantInt::get(I32Ty, k2), "", nuw, nsw);
          llvm::Value *NewZ = B.CreateZExt(SReg, I64Ty);
          Shl64->replaceAllUsesWith(NewZ);
          Shl64->eraseFromParent();
          erase_dead_safe(ZE);
          changed = true;
          continue;
        }
      } else if (auto XorIt = orig_xor_i32.find(Inner); XorIt != orig_xor_i32.end()) {
        llvm::Value *XorLhs = XorIt->second.Lhs;
        int64_t XorC = XorIt->second.Imm;
        unsigned lhs_lz = lz.lookup(XorLhs);
        if (lhs_lz >= k2) {
          bool nuw = (lhs_lz >= k2);
          bool nsw = (lhs_lz > k2);
          llvm::Value *SReg = B.CreateShl(XorLhs, llvm::ConstantInt::get(I32Ty, k2), "", nuw, nsw);
          uint32_t scaled_c = static_cast<uint32_t>(XorC) << k2;
          llvm::Value *XReg = B.CreateXor(SReg, llvm::ConstantInt::get(I32Ty, scaled_c));
          llvm::Value *NewZ = B.CreateZExt(XReg, I64Ty);
          Shl64->replaceAllUsesWith(NewZ);
          Shl64->eraseFromParent();
          erase_dead_safe(ZE);
          erase_dead_safe(XorIt->second.Inst);
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

static bool fold_bifrost_fptoi_and_shl_lshr_tz(llvm::Function &F) {
  bool changed = false;
  llvm::Module *M = F.getParent();
  llvm::DenseMap<const llvm::Value *, unsigned> tz_bits;

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      auto erase_dead_safe = [&](llvm::Instruction *Dead) {
        if (Dead && Dead->use_empty() && Dead->getParent()) {
          if (It != BB.end() && &*It == Dead)
            ++It;
          Dead->eraseFromParent();
        }
      };

      /* 1. Mali::MaliInstCombiner::visitCallInst (0x2279360):
       * fptoui/fptosi.tz(fround.even(%x)) -> fptoui/fptosi.te(%x)
       * fptoui/fptosi.tz(llvm.trunc(%x))  -> fptoui/fptosi.tz(%x) */
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(Inst)) {
        if (llvm::Function *Callee = CI->getCalledFunction()) {
          llvm::StringRef Name = Callee->getName();
          bool is_u = Name.startswith("llvm.bifrost.fptoui.tz.");
          bool is_s = Name.startswith("llvm.bifrost.fptosi.tz.");
          if ((is_u || is_s) && Name.endswith(".f32") && CI->arg_size() == 1) {
            if (auto *ArgCI = llvm::dyn_cast<llvm::CallInst>(CI->getArgOperand(0))) {
              if (llvm::Function *ArgFn = ArgCI->getCalledFunction();
                  ArgFn && ArgCI->arg_size() == 1) {
                llvm::StringRef ArgName = ArgFn->getName();
                if (ArgName == "llvm.bifrost.fround.even.f32") {
                  std::string NewName = Name.str();
                  size_t pos = NewName.find(".tz.");
                  if (pos != std::string::npos) {
                    NewName.replace(pos, 4, ".te.");
                    llvm::FunctionCallee NewFn =
                        M->getOrInsertFunction(NewName, Callee->getFunctionType());
                    if (auto *NF = llvm::dyn_cast<llvm::Function>(NewFn.getCallee())) {
                      NF->setAttributes(Callee->getAttributes());
                    }
                    CI->setCalledFunction(NewFn);
                    CI->setArgOperand(0, ArgCI->getArgOperand(0));
                    erase_dead_safe(ArgCI);
                    changed = true;
                    continue;
                  }
                } else if (ArgName == "llvm.trunc.f32") {
                  CI->setArgOperand(0, ArgCI->getArgOperand(0));
                  erase_dead_safe(ArgCI);
                  changed = true;
                  continue;
                }
              }
            }
          }
        }
      }

      /* 2. Track trailing zeros + shl(lshr(x, k), k) -> and x, -(1 << k) */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inst)) {
        if (BO->getType()->isIntegerTy(32)) {
          unsigned opc = BO->getOpcode();
          if (opc == llvm::Instruction::Mul) {
            if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
              uint64_t cv = C->getZExtValue();
              if (cv > 0) {
                unsigned tz = llvm::countTrailingZeros(cv);
                tz_bits[BO] = std::min(32u, tz + tz_bits.lookup(BO->getOperand(0)));
              }
            }
            continue;
          }
          if (opc == llvm::Instruction::Shl) {
            auto *KC = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
            auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(BO->getOperand(0));
            if (KC && !KC->isNegative() && KC->getZExtValue() < 32 && LShr &&
                LShr->getOpcode() == llvm::Instruction::LShr) {
              auto *LKC = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
              unsigned sk = static_cast<unsigned>(KC->getZExtValue());
              if (LKC && !LKC->isNegative() && LKC->getZExtValue() == sk) {
                llvm::Value *OrigX = LShr->getOperand(0);
                if (tz_bits.lookup(OrigX) >= sk) {
                  BO->replaceAllUsesWith(OrigX);
                  BO->eraseFromParent();
                  erase_dead_safe(LShr);
                  changed = true;
                  continue;
                }
                uint32_t mask = (~0u) << sk;
                bool same_blk_lshr =
                    (LShr->hasOneUse() && LShr->getParent() == &BB);
                llvm::IRBuilder<> B(same_blk_lshr ? static_cast<llvm::Instruction *>(LShr)
                                                  : static_cast<llvm::Instruction *>(BO));
                llvm::Value *NewAnd = B.CreateAnd(
                    OrigX, llvm::ConstantInt::get(BO->getType(), mask));
                tz_bits[NewAnd] = std::max(sk, tz_bits.lookup(OrigX));
                BO->replaceAllUsesWith(NewAnd);
                BO->eraseFromParent();
                erase_dead_safe(LShr);
                changed = true;
                continue;
              }
            }
          }
          if (opc == llvm::Instruction::And) {
            auto *MC = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
            if (MC && !MC->isNegative()) {
              unsigned tz = tz_bits.lookup(BO->getOperand(0));
              uint64_t amask = MC->getZExtValue();
              if (tz > 0 && tz < 32 && (amask & ~((1ULL << tz) - 1)) == 0) {
                BO->replaceAllUsesWith(llvm::ConstantInt::get(BO->getType(), 0));
                BO->eraseFromParent();
                changed = true;
                continue;
              }
            }
          }
          if (opc == llvm::Instruction::Add) {
            auto *ZC = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
            if (ZC && ZC->isZero()) {
              BO->replaceAllUsesWith(BO->getOperand(0));
              BO->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      /* 3. ConstantFoldCastInstruction: bitcast float <const> to i32 and i32 <const> to float */
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Inst)) {
        llvm::Value *Op = BC->getOperand(0);
        if (BC->getSrcTy()->isFloatTy() && BC->getDestTy()->isIntegerTy(32)) {
          if (llvm::isa<llvm::PoisonValue>(Op)) {
            BC->replaceAllUsesWith(llvm::PoisonValue::get(BC->getDestTy()));
            BC->eraseFromParent();
            changed = true;
            continue;
          }
          if (llvm::isa<llvm::UndefValue>(Op)) {
            BC->replaceAllUsesWith(llvm::UndefValue::get(BC->getDestTy()));
            BC->eraseFromParent();
            changed = true;
            continue;
          }
          if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(Op)) {
            uint32_t bits = static_cast<uint32_t>(
                CFP->getValueAPF().bitcastToAPInt().getZExtValue());
            BC->replaceAllUsesWith(llvm::ConstantInt::get(BC->getDestTy(), bits));
            BC->eraseFromParent();
            changed = true;
            continue;
          }
        } else if (BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) {
          if (llvm::isa<llvm::PoisonValue>(Op)) {
            BC->replaceAllUsesWith(llvm::PoisonValue::get(BC->getDestTy()));
            BC->eraseFromParent();
            changed = true;
            continue;
          }
          if (llvm::isa<llvm::UndefValue>(Op)) {
            BC->replaceAllUsesWith(llvm::UndefValue::get(BC->getDestTy()));
            BC->eraseFromParent();
            changed = true;
            continue;
          }
          if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(Op)) {
            uint32_t iv = static_cast<uint32_t>(CI->getZExtValue());
            uint32_t abs_bits = iv & 0x7FFFFFFFu;
            bool is_denorm = (abs_bits != 0 && abs_bits < 0x00800000u);
            bool is_nan = (abs_bits > 0x7F800000u);
            if (!is_denorm && !is_nan) {
              llvm::APFloat APF(llvm::APFloat::IEEEsingle(), llvm::APInt(32, iv));
              BC->replaceAllUsesWith(llvm::ConstantFP::get(F.getContext(), APF));
              BC->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }
    }
  }
  return changed;
}

static unsigned fcmp_pred_to_mask(llvm::CmpInst::Predicate P) {
  switch (P) {
  case llvm::CmpInst::FCMP_OLT: return 1;
  case llvm::CmpInst::FCMP_OGT: return 2;
  case llvm::CmpInst::FCMP_ONE: return 3;
  case llvm::CmpInst::FCMP_OEQ: return 4;
  case llvm::CmpInst::FCMP_OLE: return 5;
  case llvm::CmpInst::FCMP_OGE: return 6;
  case llvm::CmpInst::FCMP_ORD: return 7;
  case llvm::CmpInst::FCMP_UNO: return 8;
  case llvm::CmpInst::FCMP_ULT: return 9;
  case llvm::CmpInst::FCMP_UGT: return 10;
  case llvm::CmpInst::FCMP_UNE: return 11;
  case llvm::CmpInst::FCMP_UEQ: return 12;
  case llvm::CmpInst::FCMP_ULE: return 13;
  case llvm::CmpInst::FCMP_UGE: return 14;
  default: return 0;
  }
}

static llvm::CmpInst::Predicate mask_to_fcmp_pred(unsigned M) {
  switch (M) {
  case 1: return llvm::CmpInst::FCMP_OLT;
  case 2: return llvm::CmpInst::FCMP_OGT;
  case 3: return llvm::CmpInst::FCMP_ONE;
  case 4: return llvm::CmpInst::FCMP_OEQ;
  case 5: return llvm::CmpInst::FCMP_OLE;
  case 6: return llvm::CmpInst::FCMP_OGE;
  case 7: return llvm::CmpInst::FCMP_ORD;
  case 8: return llvm::CmpInst::FCMP_UNO;
  case 9: return llvm::CmpInst::FCMP_ULT;
  case 10: return llvm::CmpInst::FCMP_UGT;
  case 11: return llvm::CmpInst::FCMP_UNE;
  case 12: return llvm::CmpInst::FCMP_UEQ;
  case 13: return llvm::CmpInst::FCMP_ULE;
  case 14: return llvm::CmpInst::FCMP_UGE;
  default: return llvm::CmpInst::BAD_FCMP_PREDICATE;
  }
}

static bool fold_icmp_select_abs_fcmp_and_br(llvm::Function &F, bool do_br_canon, bool pre_only) {
  bool changed = false;

  /* (h0b) foldICmpWithSelect: icmp eq/ne iN (select i1 C, iN C1, iN C2), K */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      if (pre_only)
        continue;
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Inst);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *KC = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!KC)
        continue;
      llvm::Value *Cond = nullptr;
      llvm::APInt V1, V2;
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(IC->getOperand(0));
          SI && SI->getType()->isIntegerTy()) {
        auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        if (!C1 || !C2)
          continue;
        Cond = SI->getCondition();
        V1 = C1->getValue();
        V2 = C2->getValue();
      } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(IC->getOperand(0));
                 SE && SE->getSrcTy()->isIntegerTy(1)) {
        Cond = SE->getOperand(0);
        unsigned bw = SE->getType()->getIntegerBitWidth();
        V1 = llvm::APInt::getAllOnes(bw);
        V2 = llvm::APInt::getZero(bw);
      } else {
        continue;
      }
      bool t_true = (Pred == llvm::ICmpInst::ICMP_EQ)
                        ? (V1 == KC->getValue())
                        : (V1 != KC->getValue());
      bool f_true = (Pred == llvm::ICmpInst::ICMP_EQ)
                        ? (V2 == KC->getValue())
                        : (V2 != KC->getValue());
      if (t_true && !f_true) {
        IC->replaceAllUsesWith(Cond);
        IC->eraseFromParent();
        changed = true;
      } else if (f_true && !t_true) {
        llvm::IRBuilder<> B(IC);
        llvm::Value *NotC = B.CreateNot(Cond);
        IC->replaceAllUsesWith(NotC);
        IC->eraseFromParent();
        changed = true;
      } else if (t_true && f_true) {
        IC->replaceAllUsesWith(llvm::ConstantInt::getTrue(F.getContext()));
        IC->eraseFromParent();
        changed = true;
      } else {
        IC->replaceAllUsesWith(llvm::ConstantInt::getFalse(F.getContext()));
        IC->eraseFromParent();
        changed = true;
      }
    }
  }

  /* (h1a) visitCallInst(@llvm.abs): abs(sub 0, %x) -> abs(%x)
   * Skip when %x is sext i1 or select(i1, -1, 0) (deferred to bit-extract ashr). */
  if (!pre_only)
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      auto *CI = llvm::dyn_cast<llvm::CallInst>(Inst);
      if (!CI || CI->getIntrinsicID() != llvm::Intrinsic::abs)
        continue;
      auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(CI->getArgOperand(0));
      if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub)
        continue;
      auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
      if (!Zero || !Zero->isZero())
        continue;
      llvm::Value *Inner = Sub->getOperand(1);
      if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Inner);
          SE && SE->getSrcTy()->isIntegerTy(1))
        continue;
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inner)) {
        auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        if (TC && FC && TC->isAllOnesValue() && FC->isZero())
          continue;
      }
      CI->setArgOperand(0, Inner);
      if (Sub->use_empty()) {
        if (It != BB.end() && &*It == Sub)
          ++It;
        Sub->eraseFromParent();
      }
      changed = true;
    }
  }

  /* (h1a2) foldICmpShlConstant + foldICmpWithZextOrSext + foldICmpAndConstConst (pow2)
   *        + foldICmpIntrinsicWithConstant (abs == 0) + select(ne (and x, pow2), 0, C, %v)
   *        + double-not */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      auto erase_dead_safe = [&](llvm::Instruction *Dead) {
        if (Dead && Dead->use_empty() && Dead->getParent()) {
          if (It != BB.end() && &*It == Dead)
            ++It;
          Dead->eraseFromParent();
        }
      };

      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(Inst)) {
        if (Xor->getOpcode() == llvm::Instruction::Xor &&
            Xor->getType()->isIntegerTy(1)) {
          auto *TC = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
          auto *InnerXor = llvm::dyn_cast<llvm::BinaryOperator>(Xor->getOperand(0));
          if (TC && TC->isOne() && InnerXor &&
              InnerXor->getOpcode() == llvm::Instruction::Xor) {
            auto *TC2 = llvm::dyn_cast<llvm::ConstantInt>(InnerXor->getOperand(1));
            if (TC2 && TC2->isOne()) {
              Xor->replaceAllUsesWith(InnerXor->getOperand(0));
              Xor->eraseFromParent();
              erase_dead_safe(InnerXor);
              changed = true;
              continue;
            }
          }
        }
        continue;
      }

      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Inst);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      auto *KC = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!KC)
        continue;

      /* icmp ugt/ule i32 (one-use shl i32 x, k), 2147483647 -> and + icmp ne/eq 0 */
      if ((Pred == llvm::ICmpInst::ICMP_UGT || Pred == llvm::ICmpInst::ICMP_ULE) &&
          KC->getBitWidth() == 32 && KC->getZExtValue() == 2147483647ULL) {
        auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
        if (Shl && Shl->getOpcode() == llvm::Instruction::Shl && Shl->hasOneUse()) {
          auto *ShK = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
          if (ShK && ShK->getZExtValue() >= 1 && ShK->getZExtValue() <= 31) {
            uint32_t bitmask = 1u << (31u - static_cast<unsigned>(ShK->getZExtValue()));
            llvm::IRBuilder<> BShl(Shl);
            llvm::Value *NewAnd = BShl.CreateAnd(
                Shl->getOperand(0), llvm::ConstantInt::get(Shl->getType(), bitmask));
            IC->setPredicate(Pred == llvm::ICmpInst::ICMP_UGT
                                 ? llvm::ICmpInst::ICMP_NE
                                 : llvm::ICmpInst::ICMP_EQ);
            IC->setOperand(0, NewAnd);
            IC->setOperand(1, llvm::ConstantInt::get(Shl->getType(), 0));
            erase_dead_safe(Shl);
            changed = true;
            continue;
          }
        }
      }

      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      if (KC->isNegative())
        continue;

      /* icmp eq/ne iM (zext iN x to iM), K -> icmp eq/ne iN x, K */
      if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(IC->getOperand(0))) {
        auto *SrcTy = llvm::dyn_cast<llvm::IntegerType>(ZE->getSrcTy());
        if (SrcTy && SrcTy->getBitWidth() >= 8 && SrcTy->getBitWidth() <= 64) {
          unsigned zw = SrcTy->getBitWidth();
          if (KC->getValue().isIntN(zw)) {
            llvm::IRBuilder<> B(IC);
            llvm::Value *NewIC = B.CreateICmp(
                Pred, ZE->getOperand(0),
                llvm::ConstantInt::get(SrcTy, KC->getZExtValue()));
            IC->replaceAllUsesWith(NewIC);
            IC->eraseFromParent();
            erase_dead_safe(ZE);
            IC = llvm::dyn_cast<llvm::ICmpInst>(NewIC);
            changed = true;
            if (!IC)
              continue;
            KC = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
            if (!KC)
              continue;
          }
        }
      }

      /* Check if Op0 is `and X, pow2` */
      auto *AndBO = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      const llvm::ConstantInt *AndPow2 = nullptr;
      if (AndBO && AndBO->getOpcode() == llvm::Instruction::And) {
        if (auto *MC = llvm::dyn_cast<llvm::ConstantInt>(AndBO->getOperand(1))) {
          if (!MC->isNegative() && MC->getValue().isPowerOf2())
            AndPow2 = MC;
        }
      }

      /* icmp eq/ne (and X, pow2), pow2 -> icmp ne/eq (and X, pow2), 0 */
      if (AndPow2 && AndPow2->getValue() == KC->getValue()) {
        IC->setPredicate(Pred == llvm::ICmpInst::ICMP_EQ
                             ? llvm::ICmpInst::ICMP_NE
                             : llvm::ICmpInst::ICMP_EQ);
        IC->setOperand(1, llvm::ConstantInt::get(IC->getOperand(0)->getType(), 0));
        changed = true;
        continue;
      }

      /* icmp eq/ne (@llvm.abs(x, _)), 0 -> icmp eq/ne x, 0 */
      if (KC->isZero()) {
        if (auto *AbsCI = llvm::dyn_cast<llvm::CallInst>(IC->getOperand(0));
            AbsCI && AbsCI->getIntrinsicID() == llvm::Intrinsic::abs) {
          IC->setOperand(0, AbsCI->getArgOperand(0));
          erase_dead_safe(AbsCI);
          changed = true;
          continue;
        }
      }

      /* select (one-use icmp ne (and X, pow2), 0), Const, NonConst -> icmp eq 0 + swap */
      if (Pred == llvm::ICmpInst::ICMP_NE && KC->isZero() && AndPow2 && IC->hasOneUse()) {
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(*IC->user_begin());
            SI && SI->getCondition() == IC &&
            llvm::isa<llvm::Constant>(SI->getTrueValue()) &&
            !llvm::isa<llvm::Constant>(SI->getFalseValue())) {
          IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
          SI->swapValues();
          changed = true;
          continue;
        }
      }
    }
  }

  /* (h1a2b) fcmp olt float X, 0.0 -> false when cannot_be_ordered_lt_zero(X) + or i1 false, Y */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(Inst);
          FC && FC->getPredicate() == llvm::CmpInst::FCMP_OLT) {
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FC->getOperand(1));
            CFP && CFP->isZero() && cannot_be_ordered_lt_zero(FC->getOperand(0))) {
          FC->replaceAllUsesWith(llvm::ConstantInt::getFalse(F.getContext()));
          FC->eraseFromParent();
          changed = true;
          continue;
        }
      }
      if (auto *Or = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
          Or && Or->getOpcode() == llvm::Instruction::Or &&
          Or->getType()->isIntegerTy(1)) {
        if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(Or->getOperand(0));
            C0 && C0->isZero()) {
          Or->replaceAllUsesWith(Or->getOperand(1));
          Or->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Or->getOperand(1));
            C1 && C1->isZero()) {
          Or->replaceAllUsesWith(Or->getOperand(0));
          Or->eraseFromParent();
          changed = true;
          continue;
        }
      }
    }
  }

  /* (h1a3) foldOrOfFCmps / foldAndOfFCmps */
  if (!pre_only)
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inst);
      if (!BO || !BO->getType()->isIntegerTy(1))
        continue;
      unsigned opc = BO->getOpcode();
      if (opc != llvm::Instruction::Or && opc != llvm::Instruction::And)
        continue;
      auto *F1 = llvm::dyn_cast<llvm::FCmpInst>(BO->getOperand(0));
      auto *F2 = llvm::dyn_cast<llvm::FCmpInst>(BO->getOperand(1));
      if (!F1 || !F2)
        continue;
      if (F1->getOperand(0) != F2->getOperand(0) ||
          F1->getOperand(1) != F2->getOperand(1))
        continue;
      unsigned m1 = fcmp_pred_to_mask(F1->getPredicate());
      unsigned m2 = fcmp_pred_to_mask(F2->getPredicate());
      if (!m1 || !m2)
        continue;
      unsigned cm = (opc == llvm::Instruction::Or) ? (m1 | m2) : (m1 & m2);
      if (cm == m1) {
        BO->replaceAllUsesWith(F1);
        BO->eraseFromParent();
        changed = true;
      } else if (cm == m2) {
        BO->replaceAllUsesWith(F2);
        BO->eraseFromParent();
        changed = true;
      } else {
        auto NewP = mask_to_fcmp_pred(cm);
        if (NewP != llvm::CmpInst::BAD_FCMP_PREDICATE) {
          llvm::IRBuilder<> B(BO);
          llvm::Value *NewFC = B.CreateFCmp(NewP, F1->getOperand(0), F1->getOperand(1));
          BO->replaceAllUsesWith(NewFC);
          BO->eraseFromParent();
          changed = true;
        }
      }
    }
  }

  /* (h1b00) visitBranchInst: single-use fcmp oge -> ult, icmp ne -> eq feeding br i1 */
  if (do_br_canon)
  for (auto &BB : F) {
    auto *BI = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!BI || !BI->isConditional())
      continue;
    llvm::Value *Cond = BI->getCondition();
    if (!Cond->hasOneUse())
      continue;
    if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(Cond);
        FC && FC->getPredicate() == llvm::CmpInst::FCMP_OGE) {
      FC->setPredicate(llvm::CmpInst::FCMP_ULT);
      BI->swapSuccessors();
      changed = true;
    } else if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Cond);
               IC && IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
      IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
      BI->swapSuccessors();
      changed = true;
    }
  }

  return changed;
}

static bool fold_zext_i1_mul_shl_and_nested_select(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      auto erase_dead_safe = [&](llvm::Instruction *Dead) {
        if (Dead && Dead->use_empty() && Dead->getParent()) {
          if (It != BB.end() && &*It == Dead)
            ++It;
          Dead->eraseFromParent();
        }
      };

      /* zext/sext/trunc of constant 0 -> 0 */
      if (auto *CI = llvm::dyn_cast<llvm::CastInst>(Inst)) {
        if (llvm::isa<llvm::ZExtInst>(CI) || llvm::isa<llvm::SExtInst>(CI) ||
            llvm::isa<llvm::TruncInst>(CI)) {
          if (CI->getSrcTy()->isIntegerTy() && CI->getDestTy()->isIntegerTy()) {
            if (auto *ZC = llvm::dyn_cast<llvm::ConstantInt>(CI->getOperand(0));
                ZC && ZC->isZero()) {
              CI->replaceAllUsesWith(llvm::ConstantInt::get(CI->getDestTy(), 0));
              CI->eraseFromParent();
              changed = true;
              continue;
            }
          }
        }
      }

      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inst)) {
        auto *ITy = llvm::dyn_cast<llvm::IntegerType>(BO->getType());
        if (!ITy)
          continue;
        unsigned opc = BO->getOpcode();
        if (opc == llvm::Instruction::Mul) {
          auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
          auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          if ((C0 && C0->isZero()) || (C1 && C1->isZero())) {
            BO->replaceAllUsesWith(llvm::ConstantInt::get(ITy, 0));
            BO->eraseFromParent();
            changed = true;
            continue;
          }
          if (auto *ZE0 = llvm::dyn_cast<llvm::ZExtInst>(BO->getOperand(0));
              ZE0 && ZE0->getSrcTy()->isIntegerTy(1)) {
            llvm::IRBuilder<> B(BO);
            llvm::Value *Sel = B.CreateSelect(
                ZE0->getOperand(0), BO->getOperand(1), llvm::ConstantInt::get(ITy, 0));
            BO->replaceAllUsesWith(Sel);
            BO->eraseFromParent();
            erase_dead_safe(ZE0);
            changed = true;
            continue;
          }
          if (auto *ZE1 = llvm::dyn_cast<llvm::ZExtInst>(BO->getOperand(1));
              ZE1 && ZE1->getSrcTy()->isIntegerTy(1)) {
            llvm::IRBuilder<> B(BO);
            llvm::Value *Sel = B.CreateSelect(
                ZE1->getOperand(0), BO->getOperand(0), llvm::ConstantInt::get(ITy, 0));
            BO->replaceAllUsesWith(Sel);
            BO->eraseFromParent();
            erase_dead_safe(ZE1);
            changed = true;
            continue;
          }
        } else if (opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
          auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(BO->getOperand(0));
          auto *KC = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          if (ZE && ZE->getSrcTy()->isIntegerTy(1) && KC && !KC->isZero()) {
            BO->replaceAllUsesWith(llvm::ConstantInt::get(ITy, 0));
            BO->eraseFromParent();
            erase_dead_safe(ZE);
            changed = true;
            continue;
          }
        } else if (opc == llvm::Instruction::Or) {
          if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
              C0 && C0->isZero()) {
            BO->replaceAllUsesWith(BO->getOperand(1));
            BO->eraseFromParent();
            changed = true;
            continue;
          }
          if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
              C1 && C1->isZero()) {
            BO->replaceAllUsesWith(BO->getOperand(0));
            BO->eraseFromParent();
            changed = true;
            continue;
          }
        } else if (opc == llvm::Instruction::Shl) {
          auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(BO->getOperand(0));
          auto *KC = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          unsigned bw = ITy->getBitWidth();
          if (ZE && ZE->getSrcTy()->isIntegerTy(1) && KC && !KC->isNegative() &&
              KC->getZExtValue() < bw) {
            llvm::APInt Val = llvm::APInt::getOneBitSet(
                bw, static_cast<unsigned>(KC->getZExtValue()));
            llvm::IRBuilder<> B(BO);
            llvm::Value *Sel = B.CreateSelect(
                ZE->getOperand(0), llvm::ConstantInt::get(ITy, Val),
                llvm::ConstantInt::get(ITy, 0));
            BO->replaceAllUsesWith(Sel);
            BO->eraseFromParent();
            erase_dead_safe(ZE);
            changed = true;
            continue;
          }
        }
        continue;
      }

      /* Same-condition nested select collapse:
       * select C, (select C, A, B), D -> select C, A, D
       * select C, A, (select C, B, D) -> select C, A, D */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inst)) {
        llvm::Value *Cond = SI->getCondition();
        llvm::Instruction *DeadInnerT = nullptr;
        llvm::Instruction *DeadInnerF = nullptr;
        if (auto *ST = llvm::dyn_cast<llvm::SelectInst>(SI->getTrueValue());
            ST && ST->getCondition() == Cond && ST->getType() == SI->getType()) {
          SI->setTrueValue(ST->getTrueValue());
          DeadInnerT = ST;
          changed = true;
        }
        if (auto *SF = llvm::dyn_cast<llvm::SelectInst>(SI->getFalseValue());
            SF && SF->getCondition() == Cond && SF->getType() == SI->getType()) {
          SI->setFalseValue(SF->getFalseValue());
          DeadInnerF = SF;
          changed = true;
        }
        erase_dead_safe(DeadInnerT);
        erase_dead_safe(DeadInnerF);
      }
    }
  }
  return changed;
}

/* ============================================================================
 * Phase 4B Batch 5 (v290):
 *  1. fold_small_int_select_and_or_icmps:
 *     - (h1e)  small/nonneg i32 wrap flags, ashr->lshr, sub nsw, foldSelectOfSelect,
 *              foldOrOfICmps (ne|slt/sgt/ugt -> ne; eq C1|eq C2 pow2 diff)
 *     - (h1e2) visitCallInst(@llvm.fma): fma(x, 1.0, y) / fma(1.0, x, y) -> fadd
 *     - (h1e4) SimplifyDemandedBits trunc(ashr 16)->lshr 16 & mul nuw (zext i16)
 *     - (h1g)  add(mul(zext i1 C, A), mul(sub 1, zext i1 C, B)) -> select C, A, B
 *     - (h1z)  icmp eq/ne i32 (xor(and A, sext C), sext C), 0 -> !C || A==-1 / C && A!=-1
 *  2. fold_fneg_select_and_hoist_bifrost_extracts:
 *     - (h1f)  visitFNeg/visitFSub on fsub X, (select C, fneg Y, Y) (iter 0 / pre-pass)
 *     - (h1h)  Mali::MaliInstCombiner::visitCallInst / shouldBeHoisted (0x227d0d0):
 *              hoist duplicate extractelements of @llvm.bifrost.ld.{var,uniform}.*
 * ============================================================================ */

static bool fold_small_int_select_and_or_icmps(llvm::Function &F, bool do_select_of_select) {
  bool changed = false;

  llvm::SmallPtrSet<llvm::Value *, 32> lshr31;
  llvm::SmallPtrSet<llvm::Value *, 32> nonneg_small;
  llvm::SmallPtrSet<llvm::Value *, 32> small_i32;

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;

      if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Inst);
          SE && SE->getSrcTy()->isIntegerTy(1) && SE->getType()->isIntegerTy(32)) {
        small_i32.insert(SE);
        continue;
      }

      if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(Inst);
          ZE && ZE->getType()->isIntegerTy(32)) {
        unsigned src_bw = ZE->getSrcTy()->getIntegerBitWidth();
        if (src_bw == 1 || src_bw == 8 || src_bw == 16) {
          small_i32.insert(ZE);
          nonneg_small.insert(ZE);
          continue;
        }
      }

      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(Inst)) {
        if (CI->getIntrinsicID() == llvm::Intrinsic::abs &&
            CI->getType()->isIntegerTy(32) &&
            small_i32.count(CI->getArgOperand(0))) {
          nonneg_small.insert(CI);
          small_i32.insert(CI);
          continue;
        }
        /* (h1e2) visitCallInst(@llvm.fma): fma(x, 1.0, y) / fma(1.0, x, y) -> fadd */
        if (CI->getIntrinsicID() == llvm::Intrinsic::fma &&
            (CI->getType()->isFloatTy() || CI->getType()->isHalfTy())) {
          llvm::Value *A = CI->getArgOperand(0);
          llvm::Value *B = CI->getArgOperand(1);
          llvm::Value *C = CI->getArgOperand(2);
          auto is_fp_one = [](llvm::Value *V) {
            auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
            return CFP && CFP->isExactlyValue(1.0);
          };
          llvm::Value *Other = nullptr;
          if (is_fp_one(B)) Other = A;
          else if (is_fp_one(A)) Other = B;
          if (Other) {
            llvm::IRBuilder<> IRB(CI);
            auto *FAdd = llvm::cast<llvm::Instruction>(IRB.CreateFAdd(Other, C));
            FAdd->copyFastMathFlags(CI);
            CI->replaceAllUsesWith(FAdd);
            CI->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* (h1e4) SimplifyDemandedBits: trunc i32 (one-use ashr i32 X, 16) to i16 -> lshr 16 */
      if (auto *TI = llvm::dyn_cast<llvm::TruncInst>(Inst);
          TI && TI->getSrcTy()->isIntegerTy(32) && TI->getDestTy()->isIntegerTy(16)) {
        if (auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(TI->getOperand(0));
            AShr && AShr->getOpcode() == llvm::Instruction::AShr && AShr->hasOneUse()) {
          if (auto *ShC = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
              ShC && ShC->getZExtValue() == 16) {
            llvm::IRBuilder<> IRB(AShr);
            llvm::Value *LShr = IRB.CreateLShr(AShr->getOperand(0), ShC);
            AShr->replaceAllUsesWith(LShr);
            AShr->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inst)) {
        unsigned opc = BO->getOpcode();
        if ((opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) &&
            BO->getType()->isIntegerTy(32)) {
          if (auto *ShC = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
              ShC && ShC->getZExtValue() == 31) {
            lshr31.insert(BO);
            small_i32.insert(BO);
            continue;
          }
          if (opc == llvm::Instruction::AShr && nonneg_small.count(BO->getOperand(0))) {
            llvm::IRBuilder<> IRB(BO);
            llvm::Value *LShr = IRB.CreateLShr(BO->getOperand(0), BO->getOperand(1));
            nonneg_small.insert(LShr);
            BO->replaceAllUsesWith(LShr);
            BO->eraseFromParent();
            changed = true;
            continue;
          }
        } else if (opc == llvm::Instruction::Add && BO->getType()->isIntegerTy(32)) {
          llvm::Value *Op0 = BO->getOperand(0);
          llvm::Value *Op1 = BO->getOperand(1);
          if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Op1)) {
            int64_t cv = C1->getSExtValue();
            if (nonneg_small.count(Op0) && cv >= 0 && cv <= 0x7FFF0000LL) {
              if (!BO->hasNoUnsignedWrap() || !BO->hasNoSignedWrap()) {
                BO->setHasNoUnsignedWrap(true);
                BO->setHasNoSignedWrap(true);
                changed = true;
              }
              nonneg_small.insert(BO);
              continue;
            }
          } else if (nonneg_small.count(Op0) && nonneg_small.count(Op1)) {
            if (!BO->hasNoUnsignedWrap() || !BO->hasNoSignedWrap()) {
              BO->setHasNoUnsignedWrap(true);
              BO->setHasNoSignedWrap(true);
              changed = true;
            }
            nonneg_small.insert(BO);
            small_i32.insert(BO);
            continue;
          } else if (small_i32.count(Op0) && small_i32.count(Op1)) {
            if (!BO->hasNoSignedWrap()) {
              BO->setHasNoSignedWrap(true);
              changed = true;
            }
            small_i32.insert(BO);
            continue;
          }
        } else if (opc == llvm::Instruction::Xor && BO->getType()->isIntegerTy(32)) {
          if (small_i32.count(BO->getOperand(0)) && small_i32.count(BO->getOperand(1))) {
            small_i32.insert(BO);
            continue;
          }
        } else if (opc == llvm::Instruction::Sub) {
          llvm::Value *Op0 = BO->getOperand(0);
          llvm::Value *Op1 = BO->getOperand(1);
          if (BO->getType()->isIntegerTy(32) &&
              small_i32.count(Op0) && small_i32.count(Op1)) {
            small_i32.insert(BO);
          }
          if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(Op0)) {
            if (BO->getType()->isIntegerTy(32) && C0->isOne() && nonneg_small.count(Op1)) {
              if (!BO->hasNoSignedWrap()) {
                BO->setHasNoSignedWrap(true);
                changed = true;
              }
              continue;
            }
            if (C0->isZero()) {
              if (BO->getType()->isIntegerTy(32) && small_i32.count(Op1)) {
                small_i32.insert(BO);
              }
              auto *SE1 = llvm::dyn_cast<llvm::SExtInst>(Op1);
              bool is_sext_i1 = (SE1 && SE1->getSrcTy()->isIntegerTy(1));
              bool is_lshr31 = (BO->getType()->isIntegerTy(32) && lshr31.count(Op1));
              if ((is_sext_i1 || is_lshr31) && !BO->hasNoSignedWrap()) {
                BO->setHasNoSignedWrap(true);
                changed = true;
              }
              continue;
            }
          }
        } else if (opc == llvm::Instruction::Mul && BO->getType()->isIntegerTy(32)) {
          /* (h1e4) visitMul: mul i32 (zext i16 A), (zext i16 B) -> mul nuw */
          auto *Z0 = llvm::dyn_cast<llvm::ZExtInst>(BO->getOperand(0));
          auto *Z1 = llvm::dyn_cast<llvm::ZExtInst>(BO->getOperand(1));
          if (Z0 && Z1 && Z0->getSrcTy()->isIntegerTy(16) && Z1->getSrcTy()->isIntegerTy(16)) {
            if (!BO->hasNoUnsignedWrap()) {
              BO->setHasNoUnsignedWrap(true);
              changed = true;
            }
            continue;
          }
        } else if (opc == llvm::Instruction::Or && BO->getType()->isIntegerTy(1)) {
          /* (h1e) foldOrOfICmps */
          auto *IC1 = llvm::dyn_cast<llvm::ICmpInst>(BO->getOperand(0));
          auto *IC2 = llvm::dyn_cast<llvm::ICmpInst>(BO->getOperand(1));
          if (IC1 && IC2 &&
              IC1->getOperand(0)->getType() == IC2->getOperand(0)->getType() &&
              IC1->getOperand(0) == IC2->getOperand(0)) {
            auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(IC1->getOperand(1));
            auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(IC2->getOperand(1));
            if (C1 && C2) {
              auto P1 = IC1->getPredicate();
              auto P2 = IC2->getPredicate();
              if (C1->isZero() && C2->isZero()) {
                auto is_strict_nz = [](llvm::ICmpInst::Predicate P) {
                  return P == llvm::ICmpInst::ICMP_SLT ||
                         P == llvm::ICmpInst::ICMP_SGT ||
                         P == llvm::ICmpInst::ICMP_UGT;
                };
                if (P1 == llvm::ICmpInst::ICMP_NE && is_strict_nz(P2)) {
                  BO->replaceAllUsesWith(IC1);
                  BO->eraseFromParent();
                  changed = true;
                  continue;
                }
                if (P2 == llvm::ICmpInst::ICMP_NE && is_strict_nz(P1)) {
                  BO->replaceAllUsesWith(IC2);
                  BO->eraseFromParent();
                  changed = true;
                  continue;
                }
              }
              if (P1 == llvm::ICmpInst::ICMP_EQ && P2 == llvm::ICmpInst::ICMP_EQ &&
                  C1->getValue() != C2->getValue()) {
                llvm::APInt V1 = C1->getValue();
                llvm::APInt V2 = C2->getValue();
                llvm::APInt Diff = V1 ^ V2;
                if (Diff.isPowerOf2()) {
                  llvm::IRBuilder<> IRB(BO);
                  llvm::Value *X = IC1->getOperand(0);
                  llvm::Value *NewIC = nullptr;
                  if ((V1.isZero() || V2.isZero()) && Diff.isOne()) {
                    NewIC = IRB.CreateICmpULT(X, llvm::ConstantInt::get(X->getType(), 2));
                  } else {
                    llvm::APInt Mask = ~Diff;
                    llvm::APInt Base = V1 & Mask;
                    llvm::Value *Masked = IRB.CreateAnd(X, llvm::ConstantInt::get(X->getType(), Mask));
                    NewIC = IRB.CreateICmpEQ(Masked, llvm::ConstantInt::get(X->getType(), Base));
                  }
                  BO->replaceAllUsesWith(NewIC);
                  BO->eraseFromParent();
                  changed = true;
                  continue;
                }
              }
            }
          }
        }
      }

      /* (h1e) foldSelectOfSelect */
      if (do_select_of_select)
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inst);
          SI && SI->getCondition()->getType()->isIntegerTy(1)) {
        llvm::Value *SC = SI->getCondition();
        llvm::Value *SV1 = SI->getTrueValue();
        llvm::Value *SV2 = SI->getFalseValue();
        auto is_one_use_ne_ugt = [](llvm::Value *V) {
          auto *IC = llvm::dyn_cast<llvm::ICmpInst>(V);
          if (!IC || !IC->hasOneUse()) return false;
          if (!llvm::isa<llvm::ConstantInt>(IC->getOperand(1))) return false;
          auto P = IC->getPredicate();
          return P == llvm::ICmpInst::ICMP_NE || P == llvm::ICmpInst::ICMP_UGT;
        };
        if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(SV2);
            Inner && Inner->hasOneUse() && Inner->getTrueValue() == SV1 &&
            Inner->getCondition() != SC && !is_one_use_ne_ugt(Inner->getCondition())) {
          llvm::IRBuilder<> IRB(SI);
          llvm::Value *OrCond = nullptr;
          auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(SV1);
          auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(Inner->getFalseValue());
          auto *OrBO = llvm::dyn_cast<llvm::BinaryOperator>(SC);
          if (SI->getType()->isIntegerTy() && C0 && C0->isZero() && C1 && C1->isOne() &&
              OrBO && OrBO->getOpcode() == llvm::Instruction::Or && !SC->hasOneUse()) {
            llvm::Value *DupOr = IRB.CreateOr(OrBO->getOperand(0), OrBO->getOperand(1));
            OrCond = IRB.CreateOr(DupOr, Inner->getCondition());
          } else {
            OrCond = IRB.CreateOr(SC, Inner->getCondition());
          }
          SI->setCondition(OrCond);
          SI->setFalseValue(Inner->getFalseValue());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(SV1);
            Inner && Inner->hasOneUse() && Inner->getFalseValue() == SV2 &&
            Inner->getCondition() != SC && !is_one_use_ne_ugt(Inner->getCondition())) {
          llvm::IRBuilder<> IRB(SI);
          llvm::Value *AndCond = IRB.CreateAnd(SC, Inner->getCondition());
          SI->setCondition(AndCond);
          SI->setTrueValue(Inner->getTrueValue());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
      }
    }
  }

  /* (h1g) add (mul (zext i1 C), A), (mul (sub 1, zext i1 C), B) -> select C, A, B */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!Add || Add->getOpcode() != llvm::Instruction::Add ||
          !Add->getType()->isIntegerTy(32))
        continue;
      auto match_mul_zext = [](llvm::Value *V, llvm::ZExtInst *&ZE, llvm::Value *&Other, bool &IsInv) -> bool {
        auto *Mul = llvm::dyn_cast<llvm::BinaryOperator>(V);
        if (!Mul || Mul->getOpcode() != llvm::Instruction::Mul) return false;
        for (int i = 0; i < 2; ++i) {
          llvm::Value *Op = Mul->getOperand(i);
          llvm::Value *Oth = Mul->getOperand(1 - i);
          if (auto *Z = llvm::dyn_cast<llvm::ZExtInst>(Op);
              Z && Z->getSrcTy()->isIntegerTy(1) && Z->getType()->isIntegerTy(32)) {
            ZE = Z; Other = Oth; IsInv = false; return true;
          }
          if (auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(Op);
              Sub && Sub->getOpcode() == llvm::Instruction::Sub) {
            if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
                One && One->isOne()) {
              if (auto *Z = llvm::dyn_cast<llvm::ZExtInst>(Sub->getOperand(1));
                  Z && Z->getSrcTy()->isIntegerTy(1) && Z->getType()->isIntegerTy(32)) {
                ZE = Z; Other = Oth; IsInv = true; return true;
              }
            }
          }
        }
        return false;
      };
      llvm::ZExtInst *Z0 = nullptr, *Z1 = nullptr;
      llvm::Value *V0 = nullptr, *V1 = nullptr;
      bool Inv0 = false, Inv1 = false;
      if (match_mul_zext(Add->getOperand(0), Z0, V0, Inv0) &&
          match_mul_zext(Add->getOperand(1), Z1, V1, Inv1) &&
          Z0 == Z1 && Inv0 != Inv1) {
        llvm::IRBuilder<> IRB(Add);
        llvm::Value *TV = Inv0 ? V1 : V0;
        llvm::Value *FV = Inv0 ? V0 : V1;
        llvm::Value *Sel = IRB.CreateSelect(Z0->getOperand(0), TV, FV);
        Add->replaceAllUsesWith(Sel);
        Add->eraseFromParent();
        changed = true;
      }
    }
  }

  /* (h1z) icmp eq/ne i32 (xor (and A, S), S), 0 where S = sext i1 C to i32 */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC) continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE) continue;
      if (!IC->getOperand(0)->getType()->isIntegerTy(32)) continue;
      auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!Zero || !Zero->isZero()) continue;
      auto *XorBO = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!XorBO || XorBO->getOpcode() != llvm::Instruction::Xor || !XorBO->hasOneUse()) continue;
      llvm::SExtInst *SE = nullptr;
      llvm::BinaryOperator *AndBO = nullptr;
      for (int i = 0; i < 2; ++i) {
        auto *S = llvm::dyn_cast<llvm::SExtInst>(XorBO->getOperand(i));
        auto *A = llvm::dyn_cast<llvm::BinaryOperator>(XorBO->getOperand(1 - i));
        if (S && S->getSrcTy()->isIntegerTy(1) && S->getType()->isIntegerTy(32) &&
            A && A->getOpcode() == llvm::Instruction::And) {
          SE = S; AndBO = A; break;
        }
      }
      if (!SE || !AndBO || !AndBO->hasOneUse() || SE->getNumUses() != 2) continue;
      llvm::Value *Other = nullptr;
      if (AndBO->getOperand(0) == SE) Other = AndBO->getOperand(1);
      else if (AndBO->getOperand(1) == SE) Other = AndBO->getOperand(0);
      else continue;
      auto *CondIC = llvm::dyn_cast<llvm::ICmpInst>(SE->getOperand(0));
      if (!CondIC || !CondIC->hasOneUse()) continue;
      llvm::IRBuilder<> IRB(IC);
      llvm::Value *MinusOne = llvm::ConstantInt::getSigned(Other->getType(), -1);
      llvm::Value *Repl = nullptr;
      if (Pred == llvm::ICmpInst::ICMP_EQ) {
        CondIC->setPredicate(CondIC->getInversePredicate());
        llvm::Value *EqM1 = IRB.CreateICmpEQ(Other, MinusOne);
        Repl = IRB.CreateOr(CondIC, EqM1);
      } else {
        llvm::Value *NeM1 = IRB.CreateICmpNE(Other, MinusOne);
        Repl = IRB.CreateAnd(CondIC, NeM1);
      }
      IC->replaceAllUsesWith(Repl);
      IC->eraseFromParent();
      XorBO->eraseFromParent();
      AndBO->eraseFromParent();
      SE->eraseFromParent();
      changed = true;
    }
  }

  return changed;
}

static bool fold_fneg_select_and_hoist_bifrost_extracts(llvm::Function &F, bool do_fneg_select) {
  bool changed = false;

  /* (h1f) InstCombinerImpl::visitFNeg on fsub LHS, (one-use select C, fneg Y, Y) */
  if (do_fneg_select) {
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *FSub = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
        if (!FSub || FSub->getOpcode() != llvm::Instruction::FSub) continue;
        if (!FSub->getType()->isFloatTy() && !FSub->getType()->isHalfTy()) continue;
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(FSub->getOperand(1));
        if (!SI || !SI->hasOneUse() || SI->getType() != FSub->getType()) continue;
        llvm::Value *TV = SI->getTrueValue();
        llvm::Value *FV = SI->getFalseValue();
        llvm::UnaryOperator *FNeg = nullptr;
        if (auto *U = llvm::dyn_cast<llvm::UnaryOperator>(TV);
            U && U->getOpcode() == llvm::Instruction::FNeg && U->getOperand(0) == FV) {
          FNeg = U;
        } else if (auto *U = llvm::dyn_cast<llvm::UnaryOperator>(FV);
                   U && U->getOpcode() == llvm::Instruction::FNeg && U->getOperand(0) == TV) {
          FNeg = U;
        }
        if (!FNeg || !FNeg->hasAllowContract()) continue;
        if (FNeg->hasOneUse()) {
          FNeg->moveBefore(FSub);
        }
        llvm::IRBuilder<> IRB(FSub);
        auto *NewSel = llvm::cast<llvm::SelectInst>(
            IRB.CreateSelect(SI->getCondition(), FV, TV));
        llvm::FastMathFlags SelFMF = FNeg->getFastMathFlags();
        SelFMF.setNoSignedZeros(false);
        NewSel->setFastMathFlags(SelFMF);
        auto *NewFAdd = llvm::cast<llvm::Instruction>(
            IRB.CreateFAdd(NewSel, FSub->getOperand(0)));
        NewFAdd->copyFastMathFlags(FSub);
        FSub->replaceAllUsesWith(NewFAdd);
        FSub->eraseFromParent();
        SI->eraseFromParent();
        changed = true;
      }
    }
  }

  /* (h1h) Mali::MaliInstCombiner::visitCallInst / shouldBeHoisted (0x227d0d0):
   * Hoist duplicate extractelements of @llvm.bifrost.ld.{var,uniform}.* immediately
   * after the call. Single O(N) pre-scan of extracts preserves program order. */
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());
  llvm::DenseMap<llvm::CallInst *, llvm::SmallVector<llvm::ExtractElementInst *, 16>> extracts_by_call;
  llvm::SmallVector<std::pair<llvm::CallInst *, bool>, 32> candidate_calls;
  for (auto &BB : F) {
    for (auto &Inst : BB) {
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&Inst);
          CI && CI->getType()->isVectorTy()) {
        if (llvm::Function *Callee = CI->getCalledFunction()) {
          llvm::StringRef Name = Callee->getName();
          bool is_ldvar = Name.startswith("llvm.bifrost.ld.var.");
          bool is_lduni = Name.startswith("llvm.bifrost.ld.uniform.");
          if (is_ldvar || is_lduni) {
            candidate_calls.push_back({CI, is_ldvar});
            extracts_by_call.try_emplace(CI);
          }
        }
      } else if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(&Inst);
                 EE && llvm::isa<llvm::ConstantInt>(EE->getIndexOperand())) {
        if (auto *SrcCI = llvm::dyn_cast<llvm::CallInst>(EE->getVectorOperand())) {
          auto EIt = extracts_by_call.find(SrcCI);
          if (EIt != extracts_by_call.end())
            EIt->second.push_back(EE);
        }
      }
    }
  }
  for (auto &[CI, is_ldvar] : candidate_calls) {
    {
      auto &extracts = extracts_by_call[CI];
      if (extracts.size() < 2) continue;

      llvm::DenseMap<uint64_t, unsigned> lane_counts;
      for (auto *EE : extracts) {
        uint64_t lane = llvm::cast<llvm::ConstantInt>(EE->getIndexOperand())->getZExtValue();
        lane_counts[lane]++;
      }
      bool has_dup = false;
      for (auto &KV : lane_counts) {
        if (KV.second > 1) { has_dup = true; break; }
      }
      if (!has_dup) continue;

      llvm::SmallVector<uint64_t, 8> lane_order;
      if (is_ldvar) {
        llvm::SmallVector<uint64_t, 8> first_lanes;
        for (auto *EE : extracts) {
          uint64_t lane = llvm::cast<llvm::ConstantInt>(EE->getIndexOperand())->getZExtValue();
          if (std::find(first_lanes.begin(), first_lanes.end(), lane) == first_lanes.end())
            first_lanes.push_back(lane);
        }
        for (auto RIt = first_lanes.rbegin(); RIt != first_lanes.rend(); ++RIt)
          lane_order.push_back(*RIt);
      } else {
        for (auto RIt = extracts.rbegin(); RIt != extracts.rend(); ++RIt) {
          uint64_t lane = llvm::cast<llvm::ConstantInt>((*RIt)->getIndexOperand())->getZExtValue();
          if (lane_counts[lane] > 1 &&
              std::find(lane_order.begin(), lane_order.end(), lane) == lane_order.end())
            lane_order.push_back(lane);
        }
      }

      llvm::Instruction *InsPt = CI->getNextNode();
      llvm::IRBuilder<> IRB(InsPt);
      llvm::DenseMap<uint64_t, llvm::Value *> hoisted;
      for (uint64_t lane : lane_order) {
        hoisted[lane] = IRB.CreateExtractElement(CI, llvm::ConstantInt::get(I64Ty, lane));
      }
      for (auto *EE : extracts) {
        uint64_t lane = llvm::cast<llvm::ConstantInt>(EE->getIndexOperand())->getZExtValue();
        auto HIt = hoisted.find(lane);
        if (HIt != hoisted.end()) {
          EE->replaceAllUsesWith(HIt->second);
          EE->eraseFromParent();
        }
      }
      changed = true;
    }
  }

  return changed;
}


/* ============================================================================
 * Phase 4B Batch 6 (v291):
 *  1. simplify_bool_identities: InstructionSimplify i1 boolean identities
 *  2. fold_select_value_equivalence_1hop: 1-hop bitcast/binop select equivalence
 *  3. fold_select_multiuse_bitcast_op_op: MaliInstCombiner::foldSelectOpOp (0x227d910)
 *  4. fold_dom_branch_selects: dominating-branch select elimination + 1-hop SVE
 *  5. fold_select_to_phi: InstCombinerImpl::foldSelectToPhi (0x22c7500) /
 *     Mali::MaliInstCombiner::shouldFoldSelectToPhi (0x227cf30)
 * ============================================================================ */

static llvm::Value *b6_match_not_i1(llvm::Value *V) {
  auto *XO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (!XO || XO->getOpcode() != llvm::Instruction::Xor || !XO->getType()->isIntegerTy(1))
    return nullptr;
  if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(XO->getOperand(1)); C && C->isOne())
    return XO->getOperand(0);
  if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(XO->getOperand(0)); C && C->isOne())
    return XO->getOperand(1);
  return nullptr;
}

static int b6_match_cond_arm(llvm::Value *OpCond, llvm::Value *OuterCond, int PickIdx) {
  if (OpCond == OuterCond)
    return PickIdx;
  if (b6_match_not_i1(OuterCond) == OpCond || b6_match_not_i1(OpCond) == OuterCond)
    return (PickIdx == 1) ? 2 : 1;
  return 0;
}

static bool simplify_bool_identities(llvm::Function &F) {
  bool any_changed = false;
  llvm::Type *I1Ty = llvm::Type::getInt1Ty(F.getContext());
  llvm::ConstantInt *TrueC = llvm::ConstantInt::getTrue(F.getContext());
  llvm::ConstantInt *FalseC = llvm::ConstantInt::getFalse(F.getContext());

  for (int iter = 0; iter < 8; ++iter) {
    bool step = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I);
            BO && BO->getType() == I1Ty) {
          llvm::Value *A = BO->getOperand(0);
          llvm::Value *B = BO->getOperand(1);
          auto *CA = llvm::dyn_cast<llvm::ConstantInt>(A);
          auto *CB = llvm::dyn_cast<llvm::ConstantInt>(B);
          llvm::Value *Rep = nullptr;
          if (BO->getOpcode() == llvm::Instruction::Xor) {
            if (CB && CB->isOne()) {
              if (CA && CA->isOne()) Rep = FalseC;
              else if (CA && CA->isZero()) Rep = TrueC;
            } else if (CA && CA->isOne()) {
              if (CB && CB->isZero()) Rep = TrueC;
            }
          } else if (BO->getOpcode() == llvm::Instruction::Or) {
            if ((CA && CA->isOne()) || (CB && CB->isOne())) Rep = TrueC;
            else if (CA && CA->isZero()) Rep = B;
            else if ((CB && CB->isZero()) || A == B) Rep = A;
            else if (b6_match_not_i1(A) == B || b6_match_not_i1(B) == A) Rep = TrueC;
          } else if (BO->getOpcode() == llvm::Instruction::And) {
            if ((CA && CA->isZero()) || (CB && CB->isZero())) Rep = FalseC;
            else if (CA && CA->isOne()) Rep = B;
            else if ((CB && CB->isOne()) || A == B) Rep = A;
            else if (b6_match_not_i1(A) == B || b6_match_not_i1(B) == A) Rep = FalseC;
          }
          if (Rep) {
            BO->replaceAllUsesWith(Rep);
            BO->eraseFromParent();
            step = true;
            continue;
          }
        } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
          llvm::Value *Cond = SI->getCondition();
          llvm::Value *TV = SI->getTrueValue();
          llvm::Value *FV = SI->getFalseValue();
          auto *CC = llvm::dyn_cast<llvm::ConstantInt>(Cond);
          llvm::Value *Rep = nullptr;
          if (CC && CC->isOne()) {
            Rep = TV;
          } else if (CC && CC->isZero()) {
            Rep = FV;
          } else if (TV == FV) {
            Rep = TV;
          } else if (SI->getType() == I1Ty) {
            auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
            auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
            if (CT && CF && CT->isOne() && CF->isZero()) {
              Rep = Cond;
            } else if (CT && CF && CT->isZero() && CF->isOne()) {
              llvm::IRBuilder<> IRB(SI);
              Rep = IRB.CreateXor(Cond, TrueC);
            }
          }
          if (Rep) {
            SI->replaceAllUsesWith(Rep);
            SI->eraseFromParent();
            step = true;
            continue;
          }
        }
      }
    }
    if (!step)
      break;
    /* Sweep dead pure instructions produced by boolean simplifications. */
    bool swept = true;
    while (swept) {
      swept = false;
      for (auto &BB : F) {
        for (auto It = BB.begin(); It != BB.end();) {
          llvm::Instruction *I = &*It++;
          if (I->use_empty() && !I->mayHaveSideEffects() && !I->isTerminator() &&
              !llvm::isa<llvm::PHINode>(I)) {
            I->eraseFromParent();
            swept = true;
          }
        }
      }
    }
    any_changed = true;
  }
  return any_changed;
}

static bool fold_select_value_equivalence_1hop(llvm::Function &F) {
  bool changed = false;
  auto is_sve_binop = [](const llvm::BinaryOperator *BO) -> bool {
    switch (BO->getOpcode()) {
      case llvm::Instruction::FMul:
      case llvm::Instruction::FAdd:
      case llvm::Instruction::FSub:
      case llvm::Instruction::Add:
      case llvm::Instruction::Sub:
      case llvm::Instruction::Mul:
      case llvm::Instruction::Shl:
      case llvm::Instruction::LShr:
      case llvm::Instruction::AShr:
      case llvm::Instruction::And:
      case llvm::Instruction::Or:
      case llvm::Instruction::Xor:
        return true;
      default:
        return false;
    }
  };
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI || SI->use_empty())
        continue;
      llvm::Value *SC = SI->getCondition();
      for (int pick_idx = 1; pick_idx <= 2; ++pick_idx) {
        llvm::Value *Arm = (pick_idx == 1) ? SI->getTrueValue() : SI->getFalseValue();
        /* Case A: Arm = bitcast (single-use InnerSel) to DstTy, where picked arm is reverse bitcast */
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Arm)) {
          if (auto *InSel = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
              InSel && InSel->hasOneUse()) {
            int eff = b6_match_cond_arm(InSel->getCondition(), SC, pick_idx);
            if (eff) {
              llvm::Value *Picked = (eff == 1) ? InSel->getTrueValue() : InSel->getFalseValue();
              if (auto *PickedBC = llvm::dyn_cast<llvm::BitCastInst>(Picked);
                  PickedBC && PickedBC->getSrcTy() == BC->getDestTy()) {
                SI->setOperand(pick_idx, PickedBC->getOperand(0));
                changed = true;
                continue;
              }
            }
          }
        }
        /* Case B: Arm = single-use BinaryOperator whose operand is SelectInst on SC or !SC */
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Arm);
            BO && BO->hasOneUse() && is_sve_binop(BO)) {
          for (unsigned k = 0; k < 2; ++k) {
            if (auto *InSel = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(k))) {
              int eff = b6_match_cond_arm(InSel->getCondition(), SC, pick_idx);
              if (eff) {
                llvm::Value *Rep = (eff == 1) ? InSel->getTrueValue() : InSel->getFalseValue();
                if (Rep != BO->getOperand(k)) {
                  BO->setOperand(k, Rep);
                  changed = true;
                }
              }
            }
          }
        }
      }
    }
  }
  return changed;
}

static bool fold_select_multiuse_bitcast_op_op(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty() || SI->hasOneUse())
        continue;
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (!BC1 || !BC2 || BC1->getSrcTy() != BC2->getSrcTy())
        continue;
      /* MaliInstCombiner::foldSelectOpOp (0x0227d910) requires BOTH arms single-use. */
      if (!BC1->hasOneUse() || !BC2->hasOneUse())
        continue;
      llvm::Value *A = BC1->getOperand(0);
      llvm::Value *B = BC2->getOperand(0);
      llvm::Value *Cond = SI->getCondition();
      if (auto *SA = llvm::dyn_cast<llvm::SelectInst>(A); SA && SA->getCondition() == Cond)
        continue;
      if (auto *SB = llvm::dyn_cast<llvm::SelectInst>(B); SB && SB->getCondition() == Cond)
        continue;
      bool used_by_phi = false;
      for (llvm::User *U : SI->users()) {
        if (llvm::isa<llvm::PHINode>(U)) {
          used_by_phi = true;
          break;
        }
      }
      if (used_by_phi)
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(Cond, A, B, "", SI);
      auto *NewBC = new llvm::BitCastInst(NewSel, SI->getType(), "", SI);
      SI->replaceAllUsesWith(NewBC);
      SI->eraseFromParent();
      if (BC1->use_empty()) BC1->eraseFromParent();
      if (BC2->use_empty()) BC2->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

static bool fold_dom_branch_selects(llvm::Function &F, bool skip_binop_bc_arms, llvm::SmallPtrSetImpl<llvm::SelectInst *> *requeued_sels) {
  if (F.size() < 2)
    return false;

  llvm::DenseMap<llvm::BasicBlock *, llvm::BasicBlock *> next_blk;
  for (auto It = F.begin(); It != F.end(); ++It) {
    auto NextIt = std::next(It);
    if (NextIt != F.end())
      next_blk[&*It] = &*NextIt;
  }

  auto is_zero_one_pair = [](llvm::Value *TV, llvm::Value *FV) -> bool {
    auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
    auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
    if (!CT || !CF)
      return false;
    return (CT->isZero() && CF->isOne()) || (CT->isOne() && CF->isZero());
  };

  llvm::SmallVector<std::pair<llvm::SelectInst *, llvm::Value *>, 8> repl_list;
  llvm::DenseMap<llvm::SelectInst *, llvm::Value *> repl_map;

  for (auto &BB : F) {
    auto *Br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!Br || !Br->isConditional())
      continue;
    llvm::BasicBlock *TB = Br->getSuccessor(0);
    llvm::BasicBlock *FB = Br->getSuccessor(1);
    if (TB == FB)
      continue;
    llvm::Value *BrCond = Br->getCondition();

    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI || SI->getCondition() != BrCond || SI->use_empty())
        continue;
      if (is_zero_one_pair(SI->getTrueValue(), SI->getFalseValue()))
        continue;

      bool used_by_phi = false;
      llvm::SmallPtrSet<llvm::Instruction *, 4> user_insts;
      llvm::SmallPtrSet<llvm::BasicBlock *, 4> use_blks;
      for (llvm::User *U : SI->users()) {
        auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
        if (!UI || llvm::isa<llvm::PHINode>(UI)) {
          used_by_phi = true;
          break;
        }
        user_insts.insert(UI);
        use_blks.insert(UI->getParent());
      }
      if (used_by_phi || use_blks.size() != 1)
        continue;
      llvm::BasicBlock *OnlyUseBB = *use_blks.begin();

      if (user_insts.size() != 1 && !(requeued_sels && requeued_sels->count(SI))) {
        /* Allow adjacent-to-br select when another same-cond select in BB shares an arm
         * and users are in the immediate fallthrough successor. */
        bool adj_ok = false;
        auto *CondI = llvm::dyn_cast<llvm::Instruction>(BrCond);
        llvm::BasicBlock *Nxt = next_blk.lookup(&BB);
        if (CondI && CondI->getParent() == &BB && SI->getNextNode() == Br &&
            (Nxt == TB || Nxt == FB) && OnlyUseBB == Nxt) {
          for (auto &OI : BB) {
            auto *OSI = llvm::dyn_cast<llvm::SelectInst>(&OI);
            if (OSI && OSI != SI && OSI->getCondition() == BrCond &&
                (OSI->getTrueValue() == SI->getTrueValue() ||
                 OSI->getFalseValue() == SI->getFalseValue())) {
              adj_ok = true;
              break;
            }
          }
        }
        if (!adj_ok)
          continue;
      }

      llvm::Value *Chosen = nullptr;
      if (OnlyUseBB == TB && TB->getSinglePredecessor() == &BB) {
        Chosen = SI->getTrueValue();
      } else if (OnlyUseBB == FB && FB->getSinglePredecessor() == &BB) {
        Chosen = SI->getFalseValue();
      }
      if (!Chosen)
        continue;
      if (skip_binop_bc_arms) {
        if (auto *CBO = llvm::dyn_cast<llvm::BinaryOperator>(Chosen)) {
          if (llvm::isa<llvm::BitCastInst>(CBO->getOperand(0)) ||
              llvm::isa<llvm::BitCastInst>(CBO->getOperand(1)))
            continue;
        }
      }
      repl_list.push_back({SI, Chosen});
      repl_map[SI] = Chosen;
    }
  }

  if (repl_list.empty())
    return false;

  /* Before eliminating SI, apply 1-hop (and transitive single-use BinOp chain)
   * foldSelectValueEquivalence to Chosen (BinOp or llvm.fma), mirroring LLVM
   * visitSelectInst running before TryToSinkInstruction. */
  llvm::DenseMap<llvm::Value *, int> removed_use_insts;
  llvm::SmallPtrSet<llvm::Instruction *, 16> repl_key_locs;
  llvm::SmallPtrSet<llvm::Value *, 16> repl_values;
  for (auto &[SI, Chosen] : repl_list) {
    repl_key_locs.insert(SI);
    repl_values.insert(Chosen);
    llvm::Value *Unchosen = (Chosen == SI->getTrueValue()) ? SI->getFalseValue() : SI->getTrueValue();
    removed_use_insts[Unchosen] += 1;
  }
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I)) {
        bool all_in_repl = true;
        for (llvm::User *U : BC->users()) {
          auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
          if (!UI || !repl_key_locs.count(UI)) {
            all_in_repl = false;
            break;
          }
        }
        if (all_in_repl && !repl_values.count(BC)) {
          removed_use_insts[BC->getOperand(0)] += 1;
          repl_key_locs.insert(BC);
        }
      }
    }
  }

  auto count_live_user_insts = [](llvm::Instruction *V) -> unsigned {
    llvm::SmallPtrSet<llvm::Instruction *, 8> uniq;
    for (llvm::User *U : V->users()) {
      auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
      if (!UI)
        continue;
      if (llvm::isa<llvm::BitCastInst>(UI) && UI->use_empty())
        continue;
      uniq.insert(UI);
    }
    return uniq.size();
  };
  auto unique_user_inst_count = [](llvm::Value *V) -> int {
    llvm::SmallPtrSet<llvm::Instruction *, 8> uniq;
    for (llvm::User *U : V->users()) {
      if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U))
        uniq.insert(UI);
    }
    return static_cast<int>(uniq.size());
  };

  llvm::SmallVector<std::tuple<llvm::SelectInst *, llvm::CallInst *, llvm::Value *, int>, 4> fma_cands;
  for (auto &[SI, Chosen] : repl_list) {
    auto *CBO = llvm::dyn_cast<llvm::BinaryOperator>(Chosen);
    auto *CFMA = llvm::dyn_cast<llvm::CallInst>(Chosen);
    if (CFMA && CFMA->getIntrinsicID() != llvm::Intrinsic::fma)
      CFMA = nullptr;
    if (!CBO && !CFMA)
      continue;
    llvm::Instruction *ChosenI = llvm::cast<llvm::Instruction>(Chosen);
    if (count_live_user_insts(ChosenI) != 1)
      continue;
    llvm::Value *Cond = SI->getCondition();
    int pick = (Chosen == SI->getTrueValue()) ? 1 : 2;
    if (CBO) {
      llvm::SmallPtrSet<llvm::Instruction *, 16> repl_def_locs = repl_key_locs;
      for (auto &[SR2, Ch2] : repl_list) {
        repl_def_locs.insert(SR2);
        if (auto *Ch2I = llvm::dyn_cast<llvm::Instruction>(Ch2))
          repl_def_locs.insert(Ch2I);
      }
      auto pick_b = [&](llvm::Value *OpV) -> llvm::Value * {
        auto *OpSel = llvm::dyn_cast<llvm::SelectInst>(OpV);
        if (!OpSel)
          return OpV;
        int rem = unique_user_inst_count(OpSel) - removed_use_insts.lookup(OpSel);
        bool all_in = !OpSel->use_empty();
        for (llvm::User *U : OpSel->users()) {
          auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
          if (!UI || !repl_def_locs.count(UI)) {
            all_in = false;
            break;
          }
        }
        if (rem <= 1 || all_in) {
          int eff = b6_match_cond_arm(OpSel->getCondition(), Cond, pick);
          if (eff)
            return (eff == 1) ? OpSel->getTrueValue() : OpSel->getFalseValue();
        }
        return OpV;
      };
      llvm::SmallVector<llvm::BinaryOperator *, 8> bwork = {CBO};
      llvm::SmallPtrSet<llvm::BinaryOperator *, 8> bseen = {CBO};
      while (!bwork.empty()) {
        llvm::BinaryOperator *CurB = bwork.pop_back_val();
        llvm::Value *OA = CurB->getOperand(0);
        llvm::Value *OB = CurB->getOperand(1);
        llvm::Value *NOA = pick_b(OA);
        llvm::Value *NOB = pick_b(OB);
        if (NOA != OA || NOB != OB) {
          CurB->setOperand(0, NOA);
          CurB->setOperand(1, NOB);
          if (NOA != OA && OA != NOB)
            removed_use_insts[OA] += 1;
          if (NOB != OB && OB != OA && OB != NOA)
            removed_use_insts[OB] += 1;
        }
        for (llvm::Value *Nxt : {NOA, NOB}) {
          if (auto *NxtBO = llvm::dyn_cast<llvm::BinaryOperator>(Nxt);
              NxtBO && !bseen.count(NxtBO) && count_live_user_insts(NxtBO) <= 1) {
            bseen.insert(NxtBO);
            bwork.push_back(NxtBO);
          }
        }
      }
    } else if (CFMA) {
      fma_cands.push_back({SI, CFMA, Cond, pick});
    }
  }

  for (auto &[SI, CFMA, Cond, pick] : fma_cands) {
    (void)SI;
    for (unsigned k = 0; k < 3; ++k) {
      llvm::Value *OpV = CFMA->getArgOperand(k);
      auto *OpSel = llvm::dyn_cast<llvm::SelectInst>(OpV);
      if (!OpSel)
        continue;
      int rem = unique_user_inst_count(OpSel) - removed_use_insts.lookup(OpSel);
      if (rem <= 1) {
        int eff = b6_match_cond_arm(OpSel->getCondition(), Cond, pick);
        if (eff) {
          llvm::Value *Rep = (eff == 1) ? OpSel->getTrueValue() : OpSel->getFalseValue();
          if (Rep != OpV)
            CFMA->setArgOperand(k, Rep);
        }
      }
    }
  }

  for (auto &[SI, Chosen] : repl_list) {
    if (requeued_sels) {
      for (llvm::User *U : SI->users()) {
        if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(U))
          requeued_sels->insert(USI);
        else if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U)) {
          for (llvm::User *UU : UBC->users())
            if (auto *UUSI = llvm::dyn_cast<llvm::SelectInst>(UU))
              requeued_sels->insert(UUSI);
        }
      }
    }
    SI->replaceAllUsesWith(Chosen);
    SI->eraseFromParent();
  }

  /* Sweep newly dead pure instructions. */
  bool swept = true;
  while (swept) {
    swept = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (I->use_empty() && !I->mayHaveSideEffects() && !I->isTerminator() &&
            !llvm::isa<llvm::PHINode>(I)) {
          I->eraseFromParent();
          swept = true;
        }
      }
    }
  }
  return true;
}

static bool fold_select_to_phi(llvm::Function &F, llvm::DominatorTree &DT, bool defer_bc_phi_blocks, bool skip_single_other_bb_sinkable, llvm::SmallPtrSetImpl<llvm::SelectInst *> *requeued_sels) {
  if (F.size() < 2)
    return false;

  /* Map each condition value -> list of (BrBB, TrueSucc, FalseSucc). */
  struct CondBrInfo {
    llvm::BasicBlock *BrBB;
    llvm::BasicBlock *TB;
    llvm::BasicBlock *FB;
  };
  llvm::DenseMap<llvm::Value *, llvm::SmallVector<CondBrInfo, 2>> cond_branches;
  for (auto &BB : F) {
    auto *Br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!Br || !Br->isConditional())
      continue;
    llvm::BasicBlock *TB = Br->getSuccessor(0);
    llvm::BasicBlock *FB = Br->getSuccessor(1);
    if (TB == FB)
      continue;
    llvm::Value *C = Br->getCondition();
    cond_branches[C].push_back({&BB, TB, FB});
    if (llvm::Value *NotC = b6_match_not_i1(C))
      cond_branches[NotC].push_back({&BB, FB, TB});
  }
  if (cond_branches.empty())
    return false;

  auto edge_cond_truth = [&](llvm::BasicBlock *Pred, llvm::BasicBlock *Succ,
                             llvm::Value *Cond) -> int {
    /* Returns 1 (true), 0 (false), or -1 (unknown). */
    bool invert = false;
    if (!cond_branches.count(Cond)) {
      if (llvm::Value *NC = b6_match_not_i1(Cond); NC && cond_branches.count(NC)) {
        Cond = NC;
        invert = true;
      }
    }
    if (auto *PBr = llvm::dyn_cast<llvm::BranchInst>(Pred->getTerminator());
        PBr && PBr->isConditional() && PBr->getSuccessor(0) != PBr->getSuccessor(1)) {
      llvm::Value *PC = PBr->getCondition();
      if (PC == Cond) {
        if (PBr->getSuccessor(0) == Succ) return invert ? 0 : 1;
        if (PBr->getSuccessor(1) == Succ) return invert ? 1 : 0;
      } else if (b6_match_not_i1(PC) == Cond) {
        if (PBr->getSuccessor(0) == Succ) return invert ? 1 : 0;
        if (PBr->getSuccessor(1) == Succ) return invert ? 0 : 1;
      }
    }
    auto It = cond_branches.find(Cond);
    if (It != cond_branches.end()) {
      for (const auto &CB : It->second) {
        if (CB.TB->getSinglePredecessor() == CB.BrBB && DT.dominates(CB.TB, Pred))
          return invert ? 0 : 1;
        if (CB.FB->getSinglePredecessor() == CB.BrBB && DT.dominates(CB.FB, Pred))
          return invert ? 1 : 0;
      }
    }
    return -1;
  };

  bool changed = false;
  for (auto &BB : F) {
    if (BB.empty() || !llvm::isa<llvm::PHINode>(BB.front()))
      continue;
    auto *FirstPhi = llvm::cast<llvm::PHINode>(&BB.front());
    llvm::SmallVector<llvm::BasicBlock *, 4> Preds;
    bool has_self = false;
    for (llvm::BasicBlock *P : FirstPhi->blocks()) {
      if (P == &BB) {
        has_self = true;
        break;
      }
      if (std::find(Preds.begin(), Preds.end(), P) == Preds.end())
        Preds.push_back(P);
    }
    if (has_self || Preds.size() < 2)
      continue;

    if (defer_bc_phi_blocks) {
      llvm::SmallPtrSet<llvm::BitCastInst *, 4> local_i32_bc;
      bool has_pending = false;
      for (auto &I : BB) {
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
            BC && BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) {
          if (auto *PN = llvm::dyn_cast<llvm::PHINode>(BC->getOperand(0));
              PN && PN->getParent() == &BB) {
            local_i32_bc.insert(BC);
          }
        } else if (!local_i32_bc.empty()) {
          if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
            if (local_i32_bc.count(llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue())) ||
                local_i32_bc.count(llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue()))) {
              has_pending = true;
              break;
            }
          }
        }
      }
      if (has_pending)
        continue;
    }

    if (skip_single_other_bb_sinkable) {
      bool bb_has_local_cand = false;
      for (llvm::Instruction &I : BB) {
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
        if (!SI)
          continue;
        llvm::Value *C = SI->getCondition();
        if (!cond_branches.count(C) &&
            !(b6_match_not_i1(C) && cond_branches.count(b6_match_not_i1(C))))
          continue;
        for (llvm::User *U : SI->users()) {
          if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U); UI && UI->getParent() == &BB) {
            bb_has_local_cand = true;
            break;
          }
        }
        if (bb_has_local_cand)
          break;
      }
      if (!bb_has_local_cand)
        continue;
    }

    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      if (skip_single_other_bb_sinkable && !SI->use_empty()) {
        llvm::BasicBlock *OnlyOtherBB = nullptr;
        bool single_other = true;
        for (llvm::User *U : SI->users()) {
          auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
          if (!UI || UI->getParent() == &BB || llvm::isa<llvm::PHINode>(UI)) {
            single_other = false;
            break;
          }
          if (!OnlyOtherBB)
            OnlyOtherBB = UI->getParent();
          else if (OnlyOtherBB != UI->getParent()) {
            single_other = false;
            break;
          }
        }
        if (single_other && OnlyOtherBB && OnlyOtherBB->getSinglePredecessor() == &BB)
          continue;
      }
      llvm::Value *Cond = SI->getCondition();
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      if (llvm::isa<llvm::Constant>(TV) && llvm::isa<llvm::Constant>(FV))
        continue;
      if (!cond_branches.count(Cond) &&
          !(b6_match_not_i1(Cond) && cond_branches.count(b6_match_not_i1(Cond))))
        continue;

      llvm::SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>, 4> edge_vals;
      bool seen_t = false, seen_f = false, ok = true;
      for (llvm::BasicBlock *P : Preds) {
        int truth = edge_cond_truth(P, &BB, Cond);
        if (truth < 0) {
          ok = false;
          break;
        }
        llvm::Value *Arm = truth ? TV : FV;
        if (truth) seen_t = true;
        else seen_f = true;
        if (auto *PN = llvm::dyn_cast<llvm::PHINode>(Arm); PN && PN->getParent() == &BB) {
          int Idx = PN->getBasicBlockIndex(P);
          if (Idx < 0) {
            ok = false;
            break;
          }
          edge_vals.push_back({PN->getIncomingValue(Idx), P});
        } else if (auto *AI = llvm::dyn_cast<llvm::Instruction>(Arm)) {
          if (AI->getParent() == &BB || !DT.dominates(AI->getParent(), P)) {
            ok = false;
            break;
          }
          edge_vals.push_back({Arm, P});
        } else {
          edge_vals.push_back({Arm, P});
        }
      }
      if (!ok || !seen_t || !seen_f)
        continue;

      /* Check for an existing identical PHINode in BB. */
      llvm::PHINode *DupPhi = nullptr;
      for (auto &PN : BB.phis()) {
        if (PN.getType() != SI->getType() || PN.getNumIncomingValues() != edge_vals.size())
          continue;
        bool match = true;
        for (auto &[EV, EP] : edge_vals) {
          int Idx = PN.getBasicBlockIndex(EP);
          if (Idx < 0 || PN.getIncomingValue(Idx) != EV) {
            match = false;
            break;
          }
        }
        if (match) {
          DupPhi = &PN;
          break;
        }
      }
      if (DupPhi) {
        SI->replaceAllUsesWith(DupPhi);
        SI->eraseFromParent();
        changed = true;
        continue;
      }
      llvm::PHINode *NewPhi = llvm::PHINode::Create(SI->getType(), edge_vals.size(), "", &BB.front());
      for (auto &[EV, EP] : edge_vals)
        NewPhi->addIncoming(EV, EP);
      if (requeued_sels) {
        for (llvm::User *U : SI->users()) {
          if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(U))
            requeued_sels->insert(USI);
        }
      }
      SI->replaceAllUsesWith(NewPhi);
      SI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}


/* ============================================================================
 * Phase 4B Batch 7A: (h0a), (h0a2), (h1b0), (h1b), (h1c), (h1c2), (h1c3), (h1d)
 * ============================================================================ */

static inline void erase_inst_safe(llvm::Instruction *E,
                                   llvm::BasicBlock::iterator &It,
                                   llvm::BasicBlock &BB) {
  if (It != BB.end() && &*It == E)
    ++It;
  E->eraseFromParent();
}

/* (h0a) InstCombinerImpl::visitFNeg / hoistFNegAboveFMulFDiv (0x22fbe20)
 * + (h0a2) visitInsertElementInst (widen i32 const idx -> i64) + visitFCmpInst (fcmp (fneg X), (fneg Y)). */
static bool fold_fneg_fmul_and_insertelement_idx(llvm::Function &F) {
  bool any_changed = false;
  for (int iter = 0; iter < 8; ++iter) {
    bool c = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction &I = *It++;
        if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&I);
            UO && UO->getOpcode() == llvm::Instruction::FNeg) {
          llvm::Value *Src = UO->getOperand(0);
          if (auto *InnerNeg = llvm::dyn_cast<llvm::UnaryOperator>(Src);
              InnerNeg && InnerNeg->getOpcode() == llvm::Instruction::FNeg) {
            UO->replaceAllUsesWith(InnerNeg->getOperand(0));
            erase_inst_safe(UO, It, BB);
            c = true;
            continue;
          }
          if (auto *FMul = llvm::dyn_cast<llvm::BinaryOperator>(Src);
              FMul && FMul->getOpcode() == llvm::Instruction::FMul && FMul->hasOneUse()) {
            llvm::Value *MA = FMul->getOperand(0);
            llvm::Value *MB = FMul->getOperand(1);
            llvm::FastMathFlags CombFMF = FMul->getFastMathFlags();
            CombFMF |= UO->getFastMathFlags();
            llvm::IRBuilder<> B(UO);
            if (auto *NegB = llvm::dyn_cast<llvm::UnaryOperator>(MB);
                NegB && NegB->getOpcode() == llvm::Instruction::FNeg) {
              B.setFastMathFlags(CombFMF);
              llvm::Value *NewMul = B.CreateFMul(MA, NegB->getOperand(0));
              UO->replaceAllUsesWith(NewMul);
              erase_inst_safe(UO, It, BB);
              erase_inst_safe(FMul, It, BB);
              c = true;
              continue;
            }
            if (auto *NegA = llvm::dyn_cast<llvm::UnaryOperator>(MA);
                NegA && NegA->getOpcode() == llvm::Instruction::FNeg) {
              B.setFastMathFlags(CombFMF);
              llvm::Value *NewMul = B.CreateFMul(NegA->getOperand(0), MB);
              UO->replaceAllUsesWith(NewMul);
              erase_inst_safe(UO, It, BB);
              erase_inst_safe(FMul, It, BB);
              c = true;
              continue;
            }
            if (!llvm::isa<llvm::Constant>(MA) && !llvm::isa<llvm::Constant>(MB)) {
              B.setFastMathFlags(UO->getFastMathFlags());
              llvm::Value *NewNegA = B.CreateFNeg(MA);
              B.setFastMathFlags(CombFMF);
              llvm::Value *NewMul = B.CreateFMul(NewNegA, MB);
              UO->replaceAllUsesWith(NewMul);
              erase_inst_safe(UO, It, BB);
              erase_inst_safe(FMul, It, BB);
              c = true;
              continue;
            }
          }
          continue;
        }
        if (auto *FMul = llvm::dyn_cast<llvm::BinaryOperator>(&I);
            FMul && FMul->getOpcode() == llvm::Instruction::FMul) {
          auto *NegA = llvm::dyn_cast<llvm::UnaryOperator>(FMul->getOperand(0));
          auto *NegB = llvm::dyn_cast<llvm::UnaryOperator>(FMul->getOperand(1));
          if (NegA && NegA->getOpcode() == llvm::Instruction::FNeg &&
              NegB && NegB->getOpcode() == llvm::Instruction::FNeg) {
            FMul->setOperand(0, NegA->getOperand(0));
            FMul->setOperand(1, NegB->getOperand(0));
            c = true;
            continue;
          }
        }
      }
    }
    if (!c)
      break;
    any_changed = true;
  }

  /* (h0a2) visitInsertElementInst (i32 const idx -> i64) + visitFCmpInst (fcmp (fneg X), (fneg Y)) */
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(&I)) {
        if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(IE->getOperand(2));
            CI && CI->getType()->isIntegerTy(32)) {
          uint64_t V = CI->getZExtValue();
          if (V < 16) {
            IE->setOperand(2, llvm::ConstantInt::get(I64Ty, V));
            any_changed = true;
          }
        }
        continue;
      }
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
        llvm::Type *OpTy = FC->getOperand(0)->getType();
        if (!OpTy->isFloatTy() && !OpTy->isHalfTy() && !OpTy->isDoubleTy())
          continue;
        auto Pred = FC->getPredicate();
        switch (Pred) {
          case llvm::CmpInst::FCMP_OGT:
          case llvm::CmpInst::FCMP_OLT:
          case llvm::CmpInst::FCMP_OGE:
          case llvm::CmpInst::FCMP_OLE:
          case llvm::CmpInst::FCMP_UGT:
          case llvm::CmpInst::FCMP_ULT:
          case llvm::CmpInst::FCMP_UGE:
          case llvm::CmpInst::FCMP_ULE:
          case llvm::CmpInst::FCMP_OEQ:
          case llvm::CmpInst::FCMP_ONE:
          case llvm::CmpInst::FCMP_UEQ:
          case llvm::CmpInst::FCMP_UNE:
            break;
          default:
            continue;
        }
        auto *NegA = llvm::dyn_cast<llvm::UnaryOperator>(FC->getOperand(0));
        auto *NegB = llvm::dyn_cast<llvm::UnaryOperator>(FC->getOperand(1));
        if (NegA && NegA->getOpcode() == llvm::Instruction::FNeg &&
            NegB && NegB->getOpcode() == llvm::Instruction::FNeg) {
          FC->setPredicate(llvm::FCmpInst::getSwappedPredicate(Pred));
          FC->setOperand(0, NegA->getOperand(0));
          FC->setOperand(1, NegB->getOperand(0));
          any_changed = true;
        }
      }
    }
  }
  return any_changed;
}

static bool is_invertible_fcmp_pred_b7(llvm::CmpInst::Predicate P) {
  switch (P) {
    case llvm::CmpInst::FCMP_OEQ:
    case llvm::CmpInst::FCMP_UNE:
    case llvm::CmpInst::FCMP_ONE:
    case llvm::CmpInst::FCMP_UEQ:
    case llvm::CmpInst::FCMP_OGT:
    case llvm::CmpInst::FCMP_ULE:
    case llvm::CmpInst::FCMP_OGE:
    case llvm::CmpInst::FCMP_ULT:
    case llvm::CmpInst::FCMP_OLT:
    case llvm::CmpInst::FCMP_UGE:
    case llvm::CmpInst::FCMP_OLE:
    case llvm::CmpInst::FCMP_UGT:
      return true;
    default:
      return false;
  }
}

/* (h1b0) InstCombinerImpl::sinkNotIntoOtherHandOfAndOrOr (0x22a37c0) + visitBranchInst */
static bool sink_not_into_other_hand_of_and_br(llvm::Function &F) {
  bool changed = false;
  auto match_not_i1 = [](llvm::Value *V, llvm::Value *&X) -> llvm::BinaryOperator * {
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!BO || BO->getOpcode() != llvm::Instruction::Xor || !BO->hasOneUse() ||
        !BO->getType()->isIntegerTy(1))
      return nullptr;
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        C && C->isOne() && !llvm::isa<llvm::Constant>(BO->getOperand(0))) {
      X = BO->getOperand(0);
      return BO;
    }
    return nullptr;
  };
  auto is_inv_single_cmp = [](llvm::Value *V) -> llvm::CmpInst * {
    if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(V);
        FC && FC->hasOneUse() && is_invertible_fcmp_pred_b7(FC->getPredicate()))
      return FC;
    if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(V); IC && IC->hasOneUse())
      return IC;
    return nullptr;
  };
  for (auto &BB : F) {
    auto *BI = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!BI || !BI->isConditional())
      continue;
    auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(BI->getCondition());
    if (!AndI || AndI->getOpcode() != llvm::Instruction::And || !AndI->hasOneUse() ||
        !AndI->getType()->isIntegerTy(1))
      continue;
    llvm::Value *A = AndI->getOperand(0);
    llvm::Value *B = AndI->getOperand(1);
    llvm::Value *X = nullptr;
    if (auto *XorI = match_not_i1(A, X)) {
      if (auto *CmpI = is_inv_single_cmp(B)) {
        CmpI->setPredicate(CmpI->getInversePredicate());
        llvm::IRBuilder<> Builder(AndI);
        llvm::Value *NewOr = Builder.CreateOr(X, CmpI);
        BI->setCondition(NewOr);
        BI->swapSuccessors();
        AndI->eraseFromParent();
        XorI->eraseFromParent();
        changed = true;
        continue;
      }
    }
    if (auto *XorI = match_not_i1(B, X)) {
      if (auto *CmpI = is_inv_single_cmp(A)) {
        CmpI->setPredicate(CmpI->getInversePredicate());
        llvm::IRBuilder<> Builder(AndI);
        llvm::Value *NewOr = Builder.CreateOr(CmpI, X);
        BI->setCondition(NewOr);
        BI->swapSuccessors();
        AndI->eraseFromParent();
        XorI->eraseFromParent();
        changed = true;
        continue;
      }
    }
  }
  return changed;
}

/* (h1b) InstCombinerImpl::visitXor:
 * - xor i1 (fcmp/icmp pred A, B), true -> inverted cmp (or select/br operand swap)
 * - De Morgan: xor i1 (or/and i1 A, B), true -> and/or i1 (inv A), (inv B) */
static bool fold_xor_not_cmp_and_demorgan(llvm::Function &F, bool allow_cross_bb_sink, bool do_demorgan, bool fcmp_only, llvm::SmallPtrSetImpl<llvm::Instruction *> *cross_bb_une_out) {
  bool changed = false;
  auto match_not = [](llvm::Value *V) -> llvm::Value * {
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!BO || BO->getOpcode() != llvm::Instruction::Xor || !BO->getType()->isIntegerTy(1))
      return nullptr;
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        C && C->isOne() && !llvm::isa<llvm::Constant>(BO->getOperand(0)))
      return BO->getOperand(0);
    return nullptr;
  };
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *XorI = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!XorI || XorI->getOpcode() != llvm::Instruction::Xor ||
          !XorI->getType()->isIntegerTy(1))
        continue;
      auto *TrueC = llvm::dyn_cast<llvm::ConstantInt>(XorI->getOperand(1));
      if (!TrueC || !TrueC->isOne())
        continue;
      llvm::Value *Src = XorI->getOperand(0);

      /* 1. xor i1 (fcmp ...), true */
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(Src);
          FC && is_invertible_fcmp_pred_b7(FC->getPredicate()) &&
          (FC->getOperand(0)->getType()->isFloatTy() ||
           FC->getOperand(0)->getType()->isHalfTy() ||
           FC->getOperand(0)->getType()->isDoubleTy()) &&
          FC->hasOneUse()) {
        auto InvP = FC->getInversePredicate();
        if (fcmp_only && !allow_cross_bb_sink && !cross_bb_une_out && InvP == llvm::CmpInst::FCMP_UNE && FC->getParent() != XorI->getParent()) {
          continue;
        }
        FC->setPredicate(InvP);
        if (InvP == llvm::CmpInst::FCMP_UNE && FC->getParent() != XorI->getParent()) {
          if (cross_bb_une_out) {
            cross_bb_une_out->insert(FC);
          } else if (allow_cross_bb_sink) {
            bool all_in_xor_bb = true;
            for (llvm::User *U : XorI->users()) {
              auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
              if (!UI || UI->getParent() != XorI->getParent()) {
                all_in_xor_bb = false;
                break;
              }
            }
            if (all_in_xor_bb && XorI->getParent()->getSinglePredecessor() == FC->getParent()) {
              FC->moveBefore(&*XorI->getParent()->getFirstInsertionPt());
            }
          }
        }
        XorI->replaceAllUsesWith(FC);
        erase_inst_safe(XorI, It, BB);
        changed = true;
        continue;
      }

      /* 2. xor i1 (icmp ...), true */
      if (!fcmp_only)
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Src)) {
        auto Pred = IC->getPredicate();
        bool is_pref_pred = (Pred == llvm::CmpInst::ICMP_EQ ||
                             Pred == llvm::CmpInst::ICMP_SLT ||
                             Pred == llvm::CmpInst::ICMP_SGT ||
                             Pred == llvm::CmpInst::ICMP_ULT ||
                             Pred == llvm::CmpInst::ICMP_UGT);
        bool rhs_is_reg = !llvm::isa<llvm::Constant>(IC->getOperand(1));
        if (IC->hasOneUse()) {
          if (is_pref_pred && rhs_is_reg && !XorI->use_empty()) {
            bool all_br = true;
            llvm::SmallVector<llvm::BranchInst *, 4> Brs;
            for (llvm::User *U : XorI->users()) {
              auto *BI = llvm::dyn_cast<llvm::BranchInst>(U);
              if (BI && BI->isConditional() && BI->getCondition() == XorI) {
                Brs.push_back(BI);
              } else {
                all_br = false;
                break;
              }
            }
            if (all_br && !Brs.empty()) {
              for (auto *BI : Brs) {
                BI->setCondition(IC);
                BI->swapSuccessors();
              }
              erase_inst_safe(XorI, It, BB);
              changed = true;
              continue;
            }
          }
          IC->setPredicate(IC->getInversePredicate());
          XorI->replaceAllUsesWith(IC);
          erase_inst_safe(XorI, It, BB);
          changed = true;
          continue;
        } else {
          /* Multi-use ICmp: check if all users of XorI are SelectInst/BranchInst */
          bool all_sel_br = !XorI->use_empty();
          bool has_sel = false;
          llvm::SmallVector<llvm::SelectInst *, 4> Sels;
          llvm::SmallVector<llvm::BranchInst *, 4> Brs;
          for (llvm::User *U : XorI->users()) {
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U);
                SI && SI->getCondition() == XorI &&
                SI->getTrueValue() != XorI && SI->getFalseValue() != XorI) {
              Sels.push_back(SI);
              has_sel = true;
            } else if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(U);
                       BI && BI->isConditional() && BI->getCondition() == XorI) {
              Brs.push_back(BI);
            } else {
              all_sel_br = false;
              break;
            }
          }
          if (all_sel_br && (has_sel || (is_pref_pred && rhs_is_reg))) {
            for (auto *SI : Sels) {
              SI->setCondition(IC);
              SI->swapValues();
            }
            for (auto *BI : Brs) {
              BI->setCondition(IC);
              BI->swapSuccessors();
            }
            erase_inst_safe(XorI, It, BB);
            changed = true;
            continue;
          }
          bool is_inv_pref = (Pred == llvm::CmpInst::ICMP_NE ||
                              Pred == llvm::CmpInst::ICMP_SLE ||
                              Pred == llvm::CmpInst::ICMP_SGE ||
                              Pred == llvm::CmpInst::ICMP_ULE ||
                              Pred == llvm::CmpInst::ICMP_UGE);
          if (is_inv_pref) {
            bool all_free = true;
            llvm::SmallVector<llvm::SelectInst *, 4> OtherSels;
            for (llvm::User *U : IC->users()) {
              if (U == XorI)
                continue;
              auto *SI = llvm::dyn_cast<llvm::SelectInst>(U);
              if (SI && SI->getCondition() == IC &&
                  SI->getTrueValue() != IC && SI->getFalseValue() != IC) {
                OtherSels.push_back(SI);
              } else {
                all_free = false;
                break;
              }
            }
            if (all_free && !OtherSels.empty()) {
              IC->setPredicate(IC->getInversePredicate());
              for (auto *SI : OtherSels)
                SI->swapValues();
              XorI->replaceAllUsesWith(IC);
              erase_inst_safe(XorI, It, BB);
              changed = true;
              continue;
            }
          }
        }
      }

      /* 3. De Morgan: xor i1 (or/and i1 A, B), true -> and/or i1 (inv A), (inv B) */
      if (do_demorgan)
      if (auto *Bin = llvm::dyn_cast<llvm::BinaryOperator>(Src);
          Bin && (Bin->getOpcode() == llvm::Instruction::Or ||
                  Bin->getOpcode() == llvm::Instruction::And) &&
          Bin->getType()->isIntegerTy(1) && Bin->hasOneUse()) {
        llvm::Value *BA = Bin->getOperand(0);
        llvm::Value *BB_op = Bin->getOperand(1);
        auto can_inv = [&](llvm::Value *V) -> bool {
          if (match_not(V))
            return true;
          if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(V);
              FC && FC->hasOneUse() && is_invertible_fcmp_pred_b7(FC->getPredicate()))
            return true;
          if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(V); IC && IC->hasOneUse())
            return true;
          return false;
        };
        if (can_inv(BA) && can_inv(BB_op)) {
          auto do_inv = [&](llvm::Value *V) -> llvm::Value * {
            if (llvm::Value *Inner = match_not(V))
              return Inner;
            if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(V)) {
              FC->setPredicate(FC->getInversePredicate());
              return FC;
            }
            auto *IC = llvm::cast<llvm::ICmpInst>(V);
            IC->setPredicate(IC->getInversePredicate());
            return IC;
          };
          bool ba_is_not = (match_not(BA) != nullptr);
          bool bb_is_not = (match_not(BB_op) != nullptr);
          llvm::Value *NBA = do_inv(BA);
          llvm::Value *NBB = do_inv(BB_op);
          if (bb_is_not && !ba_is_not)
            std::swap(NBA, NBB);
          if (ba_is_not && bb_is_not &&
              llvm::isa<llvm::ICmpInst>(NBA) && llvm::isa<llvm::FCmpInst>(NBB))
            std::swap(NBA, NBB);
          llvm::Instruction *InsertPt = (ba_is_not || bb_is_not)
                                            ? static_cast<llvm::Instruction *>(Bin)
                                            : static_cast<llvm::Instruction *>(XorI);
          llvm::IRBuilder<> B(InsertPt);
          llvm::Value *NewBin = (Bin->getOpcode() == llvm::Instruction::Or)
                                    ? B.CreateAnd(NBA, NBB)
                                    : B.CreateOr(NBA, NBB);
          XorI->replaceAllUsesWith(NewBin);
          erase_inst_safe(XorI, It, BB);
          erase_inst_safe(Bin, It, BB);
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* (h1c) InstCombinerImpl::foldSelectInstWithICmp:
 * select i1 (icmp sgt/ne (and i32 X, 1<<k), 0), i32 -1, i32 0 (or sext i1)
 * -> ashr(shl(X, 31-k), 31)  or  sub nsw 0, (and X, 1)  or  and X, 1 under abs/sub0. */
static bool fold_select_icmp_pow2_and_bit(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      llvm::Value *Cond = nullptr;
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
          SI && SI->getType()->isIntegerTy(32)) {
        auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        if (CT && CF && CT->isMinusOne() && CF->isZero())
          Cond = SI->getCondition();
      } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(&I);
                 SE && SE->getSrcTy()->isIntegerTy(1) && SE->getDestTy()->isIntegerTy(32)) {
        Cond = SE->getOperand(0);
      }
      if (!Cond)
        continue;
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Cond);
      if (!IC || !IC->hasOneUse())
        continue;
      if (IC->getPredicate() != llvm::CmpInst::ICMP_SGT &&
          IC->getPredicate() != llvm::CmpInst::ICMP_NE)
        continue;
      auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!Zero || !Zero->isZero())
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And ||
          !AndI->getType()->isIntegerTy(32) || !AndI->hasOneUse())
        continue;
      auto *MaskC = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!MaskC)
        continue;
      uint64_t MV = MaskC->getZExtValue();
      if (MV == 0 || (MV & (MV - 1)) != 0)
        continue;
      unsigned KBit = llvm::countTrailingZeros(MV);
      if (KBit >= 31)
        continue;
      llvm::Value *BX = AndI->getOperand(0);
      llvm::Type *I32Ty = I.getType();
      if (KBit == 0) {
        /* Check if all users of I are @llvm.abs.i32(I, _) or sub 0, I */
        bool all_abs_or_sub0 = !I.use_empty();
        llvm::SmallVector<std::pair<llvm::Instruction *, bool>, 4> Users;
        for (llvm::User *U : I.users()) {
          if (auto *CI = llvm::dyn_cast<llvm::CallInst>(U);
              CI && CI->getIntrinsicID() == llvm::Intrinsic::abs &&
              CI->getType()->isIntegerTy(32) && CI->getArgOperand(0) == &I) {
            Users.push_back({CI, true});
          } else if (auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(U);
                     Sub && Sub->getOpcode() == llvm::Instruction::Sub &&
                     Sub->getType()->isIntegerTy(32) && Sub->getOperand(1) == &I) {
            auto *Z0 = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
            if (Z0 && Z0->isZero()) {
              Users.push_back({Sub, false});
            } else {
              all_abs_or_sub0 = false;
              break;
            }
          } else {
            all_abs_or_sub0 = false;
            break;
          }
        }
        if (all_abs_or_sub0) {
          llvm::Value *EmittedAtSel = nullptr;
          for (auto &[UI, is_abs] : Users) {
            if (is_abs) {
              llvm::IRBuilder<> B(UI);
              llvm::Value *NewAnd = B.CreateAnd(BX, llvm::ConstantInt::get(I32Ty, 1));
              UI->replaceAllUsesWith(NewAnd);
              erase_inst_safe(UI, It, BB);
            } else {
              bool same_blk_abs = false;
              if (UI->hasOneUse()) {
                if (auto *AbsU = llvm::dyn_cast<llvm::CallInst>(*UI->user_begin());
                    AbsU && AbsU->getIntrinsicID() == llvm::Intrinsic::abs &&
                    AbsU->getParent() == UI->getParent())
                  same_blk_abs = true;
              }
              if (!EmittedAtSel) {
                llvm::IRBuilder<> B(&I);
                EmittedAtSel = B.CreateAnd(BX, llvm::ConstantInt::get(I32Ty, 1));
                UI->replaceAllUsesWith(EmittedAtSel);
                erase_inst_safe(UI, It, BB);
              } else if (same_blk_abs) {
                llvm::IRBuilder<> B(UI);
                llvm::Value *NewAnd = B.CreateAnd(BX, llvm::ConstantInt::get(I32Ty, 1));
                UI->replaceAllUsesWith(NewAnd);
                erase_inst_safe(UI, It, BB);
              } else {
                UI->replaceAllUsesWith(AndI);
                erase_inst_safe(UI, It, BB);
              }
            }
          }
          erase_inst_safe(&I, It, BB);
          changed = true;
          continue;
        }
        llvm::IRBuilder<> B(&I);
        llvm::Value *Neg = B.CreateNSWSub(llvm::ConstantInt::get(I32Ty, 0), AndI);
        I.replaceAllUsesWith(Neg);
        erase_inst_safe(&I, It, BB);
        changed = true;
        continue;
      }
      llvm::IRBuilder<> B(&I);
      llvm::Value *Shl = B.CreateShl(BX, llvm::ConstantInt::get(I32Ty, 31 - KBit));
      llvm::Value *AShr = B.CreateAShr(Shl, llvm::ConstantInt::get(I32Ty, 31));
      I.replaceAllUsesWith(AShr);
      erase_inst_safe(&I, It, BB);
      changed = true;
    }
  }
  return changed;
}

/* (h1c2) InstCombinerImpl::visitAnd / FoldShiftByConstant / visitSub / visitMul / visitSelectInst */
static bool fold_and_shift_sub_select_abs_mul_c2(llvm::Function &F) {
  bool changed = false;
  llvm::SmallPtrSet<llvm::Value *, 16> and_nonneg;
  llvm::SmallPtrSet<llvm::Value *, 16> small_signed;
  llvm::DenseMap<llvm::Value *, llvm::Value *> add_m1_nonneg;

  auto is_and_nonneg = [&](llvm::Value *V) -> bool {
    if (and_nonneg.count(V))
      return true;
    if (auto *And = llvm::dyn_cast<llvm::BinaryOperator>(V);
        And && And->getOpcode() == llvm::Instruction::And && And->getType()->isIntegerTy(32)) {
      if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(And->getOperand(1))) {
        int64_t SV = C->getSExtValue();
        if (SV >= 0 && SV <= 0x7FFF0000LL)
          return true;
      }
    }
    return false;
  };
  auto is_small_signed = [&](llvm::Value *V) -> bool {
    if (small_signed.count(V))
      return true;
    if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(V);
        SE && SE->getSrcTy()->isIntegerTy(1) && SE->getDestTy()->isIntegerTy(32))
      return true;
    if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(V);
        ZE && ZE->getSrcTy()->isIntegerTy(1) && ZE->getDestTy()->isIntegerTy(32))
      return true;
    if (auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(V);
        LShr && LShr->getOpcode() == llvm::Instruction::LShr && LShr->getType()->isIntegerTy(32)) {
      if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
          C && C->getZExtValue() == 31)
        return true;
    }
    return false;
  };

  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      /* Track and_nonneg */
      if (auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          AndI && AndI->getOpcode() == llvm::Instruction::And && AndI->getType()->isIntegerTy(32)) {
        if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1))) {
          int64_t SV = C->getSExtValue();
          if (SV >= 0 && SV <= 0x7FFF0000LL)
            and_nonneg.insert(AndI);
          /* and i32 (ashr i32 X, 31), C (1-use ashr) */
          if (auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(AndI->getOperand(0));
              AShr && AShr->getOpcode() == llvm::Instruction::AShr && AShr->hasOneUse()) {
            if (auto *ShC = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
                ShC && ShC->getZExtValue() == 31) {
              llvm::Value *AX = AShr->getOperand(0);
              if (SV == 1) {
                llvm::IRBuilder<> B(AShr);
                llvm::Value *LShr = B.CreateLShr(AX, llvm::ConstantInt::get(I32Ty, 31));
                AndI->replaceAllUsesWith(LShr);
                erase_inst_safe(AndI, It, BB);
                erase_inst_safe(AShr, It, BB);
                changed = true;
                continue;
              } else if (SV != 0 && SV != -1) {
                llvm::IRBuilder<> B(AndI);
                llvm::Value *Cmp = B.CreateICmpSLT(AX, llvm::ConstantInt::get(I32Ty, 0));
                llvm::Value *Sel = B.CreateSelect(Cmp, C, llvm::ConstantInt::get(I32Ty, 0));
                AndI->replaceAllUsesWith(Sel);
                erase_inst_safe(AndI, It, BB);
                erase_inst_safe(AShr, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
        continue;
      }

      /* shl i32 (ashr/lshr i32 X, C1), C2 (1-use inner shift, 0 < C1 < C2 < 32) */
      if (auto *ShlI = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          ShlI && ShlI->getOpcode() == llvm::Instruction::Shl && ShlI->getType()->isIntegerTy(32)) {
        if (auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(ShlI->getOperand(1))) {
          uint64_t C2V = C2->getZExtValue();
          if (auto *RSh = llvm::dyn_cast<llvm::BinaryOperator>(ShlI->getOperand(0));
              RSh && (RSh->getOpcode() == llvm::Instruction::AShr ||
                      RSh->getOpcode() == llvm::Instruction::LShr) &&
              RSh->hasOneUse()) {
            if (auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(RSh->getOperand(1))) {
              uint64_t C1V = C1->getZExtValue();
              if (0 < C1V && C1V < C2V && C2V < 32) {
                uint32_t MaskV = static_cast<uint32_t>(-(1U << C2V));
                llvm::IRBuilder<> B(ShlI);
                llvm::Value *NewShl = B.CreateShl(RSh->getOperand(0), llvm::ConstantInt::get(I32Ty, C2V - C1V));
                llvm::Value *NewAnd = B.CreateAnd(NewShl, llvm::ConstantInt::get(I32Ty, MaskV));
                ShlI->replaceAllUsesWith(NewAnd);
                erase_inst_safe(ShlI, It, BB);
                erase_inst_safe(RSh, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
        continue;
      }

      /* add i32 (and_nonneg), negC -> add nsw */
      if (auto *AddI = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          AddI && AddI->getOpcode() == llvm::Instruction::Add && AddI->getType()->isIntegerTy(32)) {
        if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(AddI->getOperand(1))) {
          int64_t SV = C->getSExtValue();
          if (SV < 0 && SV >= -0x7FFF0000LL && is_and_nonneg(AddI->getOperand(0))) {
            if (!AddI->hasNoSignedWrap()) {
              AddI->setHasNoSignedWrap(true);
              changed = true;
            }
            if (SV == -1)
              add_m1_nonneg[AddI] = AddI->getOperand(0);
          }
        }
        continue;
      }

      /* icmp sgt/sge (and_nonneg or add_m1_nonneg), 0 */
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I);
          IC && IC->getOperand(0)->getType()->isIntegerTy(32)) {
        if (auto *Z = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); Z && Z->isZero()) {
          auto P = IC->getPredicate();
          llvm::Value *Op0 = IC->getOperand(0);
          if (P == llvm::CmpInst::ICMP_SGT && is_and_nonneg(Op0)) {
            IC->setPredicate(llvm::CmpInst::ICMP_NE);
            changed = true;
            continue;
          }
          auto ItM1 = add_m1_nonneg.find(Op0);
          if (ItM1 != add_m1_nonneg.end()) {
            if (P == llvm::CmpInst::ICMP_SGT) {
              IC->setPredicate(llvm::CmpInst::ICMP_UGT);
              IC->setOperand(0, ItM1->second);
              IC->setOperand(1, llvm::ConstantInt::get(I32Ty, 1));
              changed = true;
              continue;
            } else if (P == llvm::CmpInst::ICMP_SGE) {
              IC->setPredicate(llvm::CmpInst::ICMP_NE);
              IC->setOperand(0, ItM1->second);
              changed = true;
              continue;
            }
          }
        }
        continue;
      }

      /* select i1 (icmp sge/slt/ne i32 X, 0), i32 0/1, i32 1/0 */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
          SI && SI->getType()->isIntegerTy(32)) {
        auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
        if (CT && CF && IC && IC->hasOneUse() && IC->getOperand(0)->getType()->isIntegerTy(32)) {
          if (auto *Z = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); Z && Z->isZero()) {
            llvm::Value *IX = IC->getOperand(0);
            if (CT->isZero() && CF->isOne()) {
              if (IC->getPredicate() == llvm::CmpInst::ICMP_SGE) {
                llvm::IRBuilder<> B(SI);
                llvm::Value *LShr = B.CreateLShr(IX, llvm::ConstantInt::get(I32Ty, 31));
                small_signed.insert(LShr);
                SI->replaceAllUsesWith(LShr);
                erase_inst_safe(SI, It, BB);
                erase_inst_safe(IC, It, BB);
                changed = true;
                continue;
              }
              if (IC->getPredicate() == llvm::CmpInst::ICMP_NE) {
                llvm::IRBuilder<> B(SI);
                llvm::Value *Eq = B.CreateICmpEQ(IX, llvm::ConstantInt::get(I32Ty, 0));
                llvm::Value *ZE = B.CreateZExt(Eq, I32Ty);
                small_signed.insert(ZE);
                SI->replaceAllUsesWith(ZE);
                erase_inst_safe(SI, It, BB);
                erase_inst_safe(IC, It, BB);
                changed = true;
                continue;
              }
            } else if (CT->isOne() && CF->isZero()) {
              if (IC->getPredicate() == llvm::CmpInst::ICMP_SLT) {
                llvm::IRBuilder<> B(SI);
                llvm::Value *LShr = B.CreateLShr(IX, llvm::ConstantInt::get(I32Ty, 31));
                small_signed.insert(LShr);
                SI->replaceAllUsesWith(LShr);
                erase_inst_safe(SI, It, BB);
                erase_inst_safe(IC, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
        continue;
      }

      /* @llvm.abs.i32(...) */
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I);
          CI && CI->getIntrinsicID() == llvm::Intrinsic::abs && CI->getType()->isIntegerTy(32)) {
        llvm::Value *Arg = CI->getArgOperand(0);
        if (is_and_nonneg(Arg)) {
          CI->replaceAllUsesWith(Arg);
          erase_inst_safe(CI, It, BB);
          changed = true;
          continue;
        }
        if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(Arg);
            ZE && ZE->getSrcTy()->isIntegerTy(1)) {
          CI->replaceAllUsesWith(Arg);
          erase_inst_safe(CI, It, BB);
          changed = true;
          continue;
        }
        if (auto *Sub0 = llvm::dyn_cast<llvm::BinaryOperator>(Arg);
            Sub0 && Sub0->getOpcode() == llvm::Instruction::Sub) {
          if (auto *Z0 = llvm::dyn_cast<llvm::ConstantInt>(Sub0->getOperand(0)); Z0 && Z0->isZero()) {
            if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Sub0->getOperand(1));
                SE && SE->getSrcTy()->isIntegerTy(1)) {
              CI->replaceAllUsesWith(Arg);
              erase_inst_safe(CI, It, BB);
              changed = true;
              continue;
            }
          }
          /* abs(sub(sub(0, A), B)) -> abs(add [nsw] A, B) */
          if (Sub0->hasOneUse()) {
            if (auto *InnerSub = llvm::dyn_cast<llvm::BinaryOperator>(Sub0->getOperand(0));
                InnerSub && InnerSub->getOpcode() == llvm::Instruction::Sub && InnerSub->hasOneUse()) {
              if (auto *Z0 = llvm::dyn_cast<llvm::ConstantInt>(InnerSub->getOperand(0)); Z0 && Z0->isZero()) {
                llvm::Value *A = InnerSub->getOperand(1);
                llvm::Value *B_op = Sub0->getOperand(1);
                llvm::IRBuilder<> B(Sub0);
                llvm::Value *NewAdd = (is_small_signed(A) && is_small_signed(B_op))
                                          ? B.CreateNSWAdd(A, B_op)
                                          : B.CreateAdd(A, B_op);
                CI->setArgOperand(0, NewAdd);
                erase_inst_safe(Sub0, It, BB);
                erase_inst_safe(InnerSub, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
        continue;
      }

      /* sub i32 1, (sub 0, (sext i1 (icmp ne X, 0))) or sub i32 1, (zext i1 (icmp ne X, 0)) */
      if (auto *Sub1 = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Sub1 && Sub1->getOpcode() == llvm::Instruction::Sub && Sub1->getType()->isIntegerTy(32)) {
        if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(Sub1->getOperand(0)); One && One->isOne()) {
          if (auto *Sub0 = llvm::dyn_cast<llvm::BinaryOperator>(Sub1->getOperand(1));
              Sub0 && Sub0->getOpcode() == llvm::Instruction::Sub && Sub0->hasOneUse()) {
            if (auto *Z0 = llvm::dyn_cast<llvm::ConstantInt>(Sub0->getOperand(0)); Z0 && Z0->isZero()) {
              if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Sub0->getOperand(1));
                  SE && SE->getSrcTy()->isIntegerTy(1) && SE->hasOneUse()) {
                if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SE->getOperand(0));
                    IC && IC->hasOneUse() && IC->getPredicate() == llvm::CmpInst::ICMP_NE &&
                    IC->getOperand(0)->getType()->isIntegerTy(32)) {
                  if (auto *IZ = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); IZ && IZ->isZero()) {
                    IC->setPredicate(llvm::CmpInst::ICMP_EQ);
                    llvm::IRBuilder<> B(Sub1);
                    llvm::Value *ZE = B.CreateZExt(IC, I32Ty);
                    Sub1->replaceAllUsesWith(ZE);
                    erase_inst_safe(Sub1, It, BB);
                    erase_inst_safe(Sub0, It, BB);
                    erase_inst_safe(SE, It, BB);
                    changed = true;
                    continue;
                  }
                }
              }
            }
          }
          if (auto *ZE0 = llvm::dyn_cast<llvm::ZExtInst>(Sub1->getOperand(1));
              ZE0 && ZE0->getSrcTy()->isIntegerTy(1) && ZE0->hasOneUse()) {
            if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(ZE0->getOperand(0));
                IC && IC->hasOneUse() && IC->getPredicate() == llvm::CmpInst::ICMP_NE &&
                IC->getOperand(0)->getType()->isIntegerTy(32)) {
              if (auto *IZ = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); IZ && IZ->isZero()) {
                IC->setPredicate(llvm::CmpInst::ICMP_EQ);
                llvm::IRBuilder<> B(Sub1);
                llvm::Value *ZE = B.CreateZExt(IC, I32Ty);
                Sub1->replaceAllUsesWith(ZE);
                erase_inst_safe(Sub1, It, BB);
                erase_inst_safe(ZE0, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
        continue;
      }

      /* mul i32 (zext i1 C), B -> select i1 C, i32 B, i32 0 (commutative) */
      if (auto *MulI = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          MulI && MulI->getOpcode() == llvm::Instruction::Mul && MulI->getType()->isIntegerTy(32)) {
        llvm::Value *MA = MulI->getOperand(0);
        llvm::Value *MB = MulI->getOperand(1);
        if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(MA);
            ZE && ZE->getSrcTy()->isIntegerTy(1) && ZE->hasOneUse() && !llvm::isa<llvm::Constant>(MB)) {
          llvm::IRBuilder<> B(MulI);
          llvm::Value *Sel = B.CreateSelect(ZE->getOperand(0), MB, llvm::ConstantInt::get(I32Ty, 0));
          MulI->replaceAllUsesWith(Sel);
          erase_inst_safe(MulI, It, BB);
          erase_inst_safe(ZE, It, BB);
          changed = true;
          continue;
        }
        if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(MB);
            ZE && ZE->getSrcTy()->isIntegerTy(1) && ZE->hasOneUse() && !llvm::isa<llvm::Constant>(MA)) {
          llvm::IRBuilder<> B(MulI);
          llvm::Value *Sel = B.CreateSelect(ZE->getOperand(0), MA, llvm::ConstantInt::get(I32Ty, 0));
          MulI->replaceAllUsesWith(Sel);
          erase_inst_safe(MulI, It, BB);
          erase_inst_safe(ZE, It, BB);
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* (h1c3) computeKnownBits (exact LLVM MaxAnalysisRecursionDepth=6, KnownBits::computeForAddCarry)
 * -> shl/add nuw nsw inference */
static std::pair<uint32_t, uint32_t> kb_add_c3(uint32_t kza, uint32_t koa,
                                                uint32_t kzb, uint32_t kob) {
  uint32_t max_a = ~kza;
  uint32_t max_b = ~kzb;
  uint32_t min_a = koa;
  uint32_t min_b = kob;
  uint32_t carry_max = (max_a + max_b) ^ max_a ^ max_b;
  uint32_t carry_min = (min_a + min_b) ^ min_a ^ min_b;
  uint32_t ckz = ~carry_max;
  uint32_t cko = carry_min;
  uint32_t kz = (kza & kzb & ckz) | (koa & kob & ckz) | (kza & kob & cko) | (koa & kzb & cko);
  uint32_t ko = (koa & kzb & ckz) | (kza & kob & ckz) | (kza & kzb & cko) | (koa & kob & cko);
  return {kz, ko};
}

static std::pair<uint32_t, uint32_t> compute_kb_c3(llvm::Value *V, int depth) {
  if (depth >= 6 || !V || !V->getType()->isIntegerTy(32))
    return {0U, 0U};
  if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(V)) {
    unsigned W = ZE->getSrcTy()->getIntegerBitWidth();
    if (W == 1 || W == 8 || W == 16)
      return {~((1U << W) - 1U), 0U};
    return {0U, 0U};
  }
  auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (!BO)
    return {0U, 0U};
  if (BO->getOpcode() == llvm::Instruction::Shl) {
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
      uint64_t SK = C->getZExtValue();
      if (SK < 32) {
        auto [kzx, kox] = compute_kb_c3(BO->getOperand(0), depth + 1);
        if (SK == 0)
          return {kzx, kox};
        return {(kzx << SK) | ((1U << SK) - 1U), (kox << SK)};
      }
    }
    return {0U, 0U};
  }
  if (BO->getOpcode() == llvm::Instruction::LShr) {
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
      uint64_t SK = C->getZExtValue();
      if (SK < 32) {
        auto [kzx, kox] = compute_kb_c3(BO->getOperand(0), depth + 1);
        if (SK == 0)
          return {kzx, kox};
        uint32_t top = ~((1U << (32 - SK)) - 1U);
        return {(kzx >> SK) | top, (kox >> SK)};
      }
    }
    return {0U, 0U};
  }
  if (BO->getOpcode() == llvm::Instruction::Add) {
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
      uint32_t CV = static_cast<uint32_t>(C->getZExtValue());
      auto [kzx, kox] = compute_kb_c3(BO->getOperand(0), depth + 1);
      return kb_add_c3(kzx, kox, ~CV, CV);
    }
    if (!llvm::isa<llvm::Constant>(BO->getOperand(0)) &&
        !llvm::isa<llvm::Constant>(BO->getOperand(1))) {
      auto [kza, koa] = compute_kb_c3(BO->getOperand(0), depth + 1);
      auto [kzb, kob] = compute_kb_c3(BO->getOperand(1), depth + 1);
      return kb_add_c3(kza, koa, kzb, kob);
    }
    return {0U, 0U};
  }
  if (BO->getOpcode() == llvm::Instruction::And) {
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
      uint32_t M = static_cast<uint32_t>(C->getZExtValue());
      auto [kzx, kox] = compute_kb_c3(BO->getOperand(0), depth + 1);
      return {kzx | ~M, kox & M};
    }
    return {0U, 0U};
  }
  return {0U, 0U};
}

static bool infer_known_bits_shl_add_nsw_nuw(llvm::Function &F) {
  bool changed = false;
  llvm::SmallPtrSet<llvm::Value *, 16> shl_nuw;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || !BO->getType()->isIntegerTy(32))
        continue;
      if (BO->getOpcode() == llvm::Instruction::Shl) {
        auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        if (!C)
          continue;
        uint64_t SK = C->getZExtValue();
        if (SK == 0 || SK >= 32)
          continue;
        if (!BO->hasNoUnsignedWrap() && !BO->hasNoSignedWrap()) {
          auto [kzx, _] = compute_kb_c3(BO->getOperand(0), 1);
          if (kzx != 0) {
            uint32_t max_x = ~kzx;
            unsigned xlz = (max_x == 0) ? 32U : llvm::countLeadingZeros(max_x);
            if (xlz >= SK + 1) {
              BO->setHasNoUnsignedWrap(true);
              BO->setHasNoSignedWrap(true);
              shl_nuw.insert(BO);
              changed = true;
            } else if (xlz >= SK) {
              BO->setHasNoUnsignedWrap(true);
              shl_nuw.insert(BO);
              changed = true;
            }
          }
        } else if (BO->hasNoUnsignedWrap() && BO->hasNoSignedWrap()) {
          shl_nuw.insert(BO);
        }
        continue;
      }
      if (BO->getOpcode() == llvm::Instruction::Add) {
        auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        if (!C || C->isNegative())
          continue;
        if (shl_nuw.count(BO->getOperand(0)) &&
            !BO->hasNoUnsignedWrap() && !BO->hasNoSignedWrap()) {
          auto [kzx, _] = compute_kb_c3(BO->getOperand(0), 1);
          uint64_t max_x = static_cast<uint32_t>(~kzx);
          uint64_t ac = static_cast<uint32_t>(C->getZExtValue());
          if ((max_x & ac) != 0) {
            bool nuw = (max_x + ac) <= 0xFFFFFFFFULL;
            bool nsw = (max_x <= 0x7FFFFFFFULL && (max_x + ac) <= 0x7FFFFFFFULL);
            if (nuw) {
              BO->setHasNoUnsignedWrap(true);
              changed = true;
            }
            if (nsw) {
              BO->setHasNoSignedWrap(true);
              changed = true;
            }
          }
        }
      }
    }
  }
  return changed;
}

/* (h1d) InstCombinerImpl::visitCallInst (Intrinsic::abs):
 * - sub 0, (ashr(shl(X, 31), 31)) -> and i32 X, 1
 * - abs(ashr(shl(X, 31), 31)) -> and i32 X, 1
 * - sub 1, abs(sext i1 C to iN, false) -> zext i1 (xor C, true) to iN
 * - abs(sext i1 C to iN, false) -> zext i1 (@llvm.abs.i1(C, false)) to iN */
static bool fold_abs_shl31_ashr31_and_sext_i1(llvm::Function &F) {
  bool changed = false;
  auto match_ashr31_shl31 = [](llvm::Value *V) -> llvm::Value * {
    auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!AShr || AShr->getOpcode() != llvm::Instruction::AShr || !AShr->getType()->isIntegerTy(32))
      return nullptr;
    auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
    if (!C1 || C1->getZExtValue() != 31)
      return nullptr;
    auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(AShr->getOperand(0));
    if (!Shl || Shl->getOpcode() != llvm::Instruction::Shl)
      return nullptr;
    auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
    if (!C2 || C2->getZExtValue() != 31)
      return nullptr;
    return Shl->getOperand(0);
  };
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Sub && Sub->getOpcode() == llvm::Instruction::Sub) {
        if (auto *Z0 = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
            Z0 && Z0->isZero() && Sub->getType()->isIntegerTy(32)) {
          if (llvm::Value *X = match_ashr31_shl31(Sub->getOperand(1))) {
            llvm::IRBuilder<> B(Sub);
            llvm::Value *And1 = B.CreateAnd(X, llvm::ConstantInt::get(I32Ty, 1));
            Sub->replaceAllUsesWith(And1);
            erase_inst_safe(Sub, It, BB);
            changed = true;
            continue;
          }
        }
        continue;
      }
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I);
          CI && CI->getIntrinsicID() == llvm::Intrinsic::abs) {
        llvm::Type *Ty = CI->getType();
        if (!Ty->isIntegerTy())
          continue;
        if (Ty->isIntegerTy(32)) {
          if (llvm::Value *X = match_ashr31_shl31(CI->getArgOperand(0))) {
            llvm::IRBuilder<> B(CI);
            llvm::Value *And1 = B.CreateAnd(X, llvm::ConstantInt::get(I32Ty, 1));
            CI->replaceAllUsesWith(And1);
            erase_inst_safe(CI, It, BB);
            changed = true;
            continue;
          }
        }
        auto *PoisonC = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(1));
        if (PoisonC && PoisonC->isZero()) {
          if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(CI->getArgOperand(0));
              SE && SE->getSrcTy()->isIntegerTy(1) && SE->hasOneUse()) {
            llvm::Value *Cond = SE->getOperand(0);
            /* Check if single user is `sub [nuw/nsw] iN 1, CI` */
            if (CI->hasOneUse()) {
              if (auto *Sub1 = llvm::dyn_cast<llvm::BinaryOperator>(*CI->user_begin());
                  Sub1 && Sub1->getOpcode() == llvm::Instruction::Sub &&
                  Sub1->getType() == Ty && Sub1->getOperand(1) == CI) {
                if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(Sub1->getOperand(0));
                    One && One->isOne()) {
                  llvm::IRBuilder<> B(Sub1);
                  llvm::Value *NotC = B.CreateXor(Cond, llvm::ConstantInt::getTrue(F.getContext()));
                  llvm::Value *ZE = B.CreateZExt(NotC, Ty);
                  Sub1->replaceAllUsesWith(ZE);
                  erase_inst_safe(Sub1, It, BB);
                  erase_inst_safe(CI, It, BB);
                  erase_inst_safe(SE, It, BB);
                  changed = true;
                  continue;
                }
              }
            }
            llvm::IRBuilder<> B(CI);
            llvm::Function *AbsI1 = llvm::Intrinsic::getDeclaration(
                F.getParent(), llvm::Intrinsic::abs, {llvm::Type::getInt1Ty(F.getContext())});
            llvm::Value *AbsCall = B.CreateCall(AbsI1, {Cond, llvm::ConstantInt::getFalse(F.getContext())});
            llvm::Value *ZE = B.CreateZExt(AbsCall, Ty);
            CI->replaceAllUsesWith(ZE);
            erase_inst_safe(CI, It, BB);
            erase_inst_safe(SE, It, BB);
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}


/* (h2) InstCombinerImpl::visitSelectInst / visitBranchInst / foldAndOfICmps / canonicalizeSPF:
 * - and i1 (bit_test X, M1, V1), (bit_test X, M2, V2) -> icmp eq (and X, M1|M2), V1|V2
 * - br i1 (xor C, true), T, F -> br i1 C, F, T (or duplicate `or` when multi-use)
 * - select (xor C, true), TV, FV -> select C, FV, TV (with fcmp olt -> oge minnum split)
 * - select (icmp ne X, C), TV, FV -> invert icmp ne -> eq when all users are select/br/xor/sext
 * - canonicalizeSPF (SPF_FMAXNUM): multi-use fcmp olt + reversed select feeding fcmp -> fcmp ogt */
static bool fold_select_br_and_bit_tests_h2(llvm::Function &F, bool do_br_sel_not) {
  bool changed = false;
  struct BitTestInfo {
    llvm::Value *X;
    llvm::Type *Ty;
    uint64_t Mask;
    uint64_t Val;
  };
  llvm::DenseMap<llvm::Value *, BitTestInfo> bit_test;
  auto is_pow2 = [](uint64_t m) -> bool { return m > 0 && (m & (m - 1)) == 0; };
  auto match_not_i1_val = [](llvm::Value *V) -> llvm::BinaryOperator * {
    auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!Xor || Xor->getOpcode() != llvm::Instruction::Xor || !Xor->getType()->isIntegerTy(1))
      return nullptr;
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1)); C && C->isOne())
      return Xor;
    return nullptr;
  };
  auto is_freely_inv_h2 = [&](llvm::Value *V) -> bool {
    return llvm::isa<llvm::CmpInst>(V) || match_not_i1_val(V) != nullptr;
  };

  /* Phase A: combine `and i1` of two disjoint bit tests on the same value */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *Xor = match_not_i1_val(&I)) {
        auto BIt = bit_test.find(Xor->getOperand(0));
        if (BIt != bit_test.end() && is_pow2(BIt->second.Mask)) {
          auto Info = BIt->second;
          Info.Val = (Info.Val == 0) ? Info.Mask : 0;
          bit_test[Xor] = Info;
        }
        continue;
      }
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
        auto Pred = IC->getPredicate();
        if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
          continue;
        auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
        if (!C || C->getBitWidth() > 64 || C->isNegative())
          continue;
        auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
        if (!AndI || AndI->getOpcode() != llvm::Instruction::And)
          continue;
        auto *MC = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
        if (!MC || MC->getBitWidth() > 64 || MC->isNegative())
          continue;
        uint64_t M = MC->getZExtValue();
        uint64_t CV = C->getZExtValue();
        if (Pred == llvm::ICmpInst::ICMP_EQ) {
          bit_test[IC] = {AndI->getOperand(0), AndI->getType(), M, CV};
        } else if (CV == 0 && is_pow2(M)) {
          bit_test[IC] = {AndI->getOperand(0), AndI->getType(), M, M};
        }
        continue;
      }
      if (auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          AndI && AndI->getOpcode() == llvm::Instruction::And &&
          AndI->getType()->isIntegerTy(1)) {
        auto It1 = bit_test.find(AndI->getOperand(0));
        auto It2 = bit_test.find(AndI->getOperand(1));
        if (It1 != bit_test.end() && It2 != bit_test.end()) {
          const auto &B1 = It1->second;
          const auto &B2 = It2->second;
          if (B1.X == B2.X && B1.Ty == B2.Ty && (B1.Mask & B2.Mask) == 0) {
            uint64_t CombM = B1.Mask | B2.Mask;
            uint64_t CombV = B1.Val | B2.Val;
            llvm::IRBuilder<> B(AndI);
            llvm::Value *NewAnd = B.CreateAnd(B1.X, llvm::ConstantInt::get(B1.Ty, CombM));
            llvm::Value *NewIC = B.CreateICmpEQ(NewAnd, llvm::ConstantInt::get(B1.Ty, CombV));
            AndI->replaceAllUsesWith(NewIC);
            erase_inst_safe(AndI, It, BB);
            bit_test[NewIC] = {B1.X, B1.Ty, CombM, CombV};
            changed = true;
          }
        }
      }
    }
  }

  if (!do_br_sel_not)
    return changed;

  /* Phase B: br/select of (xor C, true) and select of (icmp ne X, C) */
  llvm::SmallPtrSet<llvm::Value *, 8> created_oge_fcmps;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(&I); Br && Br->isConditional()) {
        if (auto *Xor = match_not_i1_val(Br->getCondition())) {
          llvm::Value *XSrc = Xor->getOperand(0);
          auto *OrI = llvm::dyn_cast<llvm::BinaryOperator>(XSrc);
          if (OrI && OrI->getOpcode() == llvm::Instruction::Or &&
              OrI->getType()->isIntegerTy(1) &&
              is_freely_inv_h2(OrI->getOperand(0)) &&
              is_freely_inv_h2(OrI->getOperand(1)) &&
              !OrI->hasOneUse() && Xor->hasOneUse()) {
            llvm::IRBuilder<> B(Xor);
            llvm::Value *DupOr = B.CreateOr(OrI->getOperand(0), OrI->getOperand(1));
            Br->setCondition(DupOr);
            Br->swapSuccessors();
            erase_inst_safe(Xor, It, BB);
            changed = true;
            continue;
          }
          Br->setCondition(XSrc);
          Br->swapSuccessors();
          if (Xor->use_empty())
            erase_inst_safe(Xor, It, BB);
          changed = true;
          continue;
        }
        continue;
      }
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        llvm::Value *Cond = SI->getCondition();
        if (auto *Xor = match_not_i1_val(Cond)) {
          llvm::Value *XSrc = Xor->getOperand(0);
          bool did_oge = false;
          if (SI->getType()->isFloatTy()) {
            if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(XSrc);
                FC && FC->getPredicate() == llvm::FCmpInst::FCMP_OLT &&
                FC->getOperand(0)->getType()->isFloatTy() &&
                FC->hasNoSignedZeros() && FC->hasNoNaNs() &&
                SI->getTrueValue() == FC->getOperand(1) &&
                SI->getFalseValue() == FC->getOperand(0)) {
              /* Walk forward in IR program order (matching Python new_work[idx_xn + 1:]) */
              llvm::SmallPtrSet<llvm::Value *, 8> aliases;
              aliases.insert(SI);
              bool first_is_minnum = false;
              bool hit_blocker = false;
              llvm::CallInst *MinnumCall = nullptr;
              auto scan_inst = [&](llvm::Instruction &UI) -> bool {
                bool uses_alias = false;
                for (llvm::Value *Op : UI.operands()) {
                  if (aliases.count(Op)) {
                    uses_alias = true;
                    break;
                  }
                }
                if (!uses_alias)
                  return false;
                if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&UI);
                    CI && CI->getIntrinsicID() == llvm::Intrinsic::minnum &&
                    CI->getType()->isFloatTy()) {
                  first_is_minnum = true;
                  MinnumCall = CI;
                  return true;
                }
                if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&UI);
                    BO && (BO->getOpcode() == llvm::Instruction::FSub ||
                           BO->getOpcode() == llvm::Instruction::FAdd)) {
                  hit_blocker = true;
                  return true;
                }
                if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&UI);
                    UO && UO->getOpcode() == llvm::Instruction::FNeg) {
                  hit_blocker = true;
                  return true;
                }
                if (llvm::isa<llvm::SelectInst>(&UI) || llvm::isa<llvm::BitCastInst>(&UI)) {
                  aliases.insert(&UI);
                }
                return false;
              };
              bool done_scan = false;
              for (auto SIt = std::next(SI->getIterator()); SIt != BB.end() && !done_scan; ++SIt) {
                done_scan = scan_inst(*SIt);
              }
              if (!done_scan) {
                for (auto BIt = std::next(BB.getIterator()); BIt != F.end() && !done_scan; ++BIt) {
                  for (auto &UI : *BIt) {
                    if (scan_inst(UI)) {
                      done_scan = true;
                      break;
                    }
                  }
                }
              }
              bool has_and_o = false;
              for (llvm::User *U : XSrc->users()) {
                if (auto *AndU = llvm::dyn_cast<llvm::BinaryOperator>(U);
                    AndU && AndU->getOpcode() == llvm::Instruction::And &&
                    AndU->getType()->isIntegerTy(1)) {
                  has_and_o = true;
                  break;
                }
              }
              bool xor_single_use = Xor->hasOneUse();
              bool both_minnum_oge = false;
              if (first_is_minnum && MinnumCall && !(has_and_o && xor_single_use)) {
                llvm::Value *A0 = MinnumCall->getArgOperand(0);
                llvm::Value *A1 = MinnumCall->getArgOperand(1);
                llvm::Value *Other = aliases.count(A0) ? A1 : A0;
                for (int hop = 0; hop < 2 && Other; ++hop) {
                  if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Other)) {
                    Other = BC->getOperand(0);
                  } else if (auto *OSel = llvm::dyn_cast<llvm::SelectInst>(Other)) {
                    llvm::Value *OC = OSel->getCondition();
                    if (match_not_i1_val(OC) != nullptr || created_oge_fcmps.count(OC))
                      both_minnum_oge = true;
                    break;
                  } else {
                    break;
                  }
                }
              }
              if (first_is_minnum && ((has_and_o && xor_single_use) || both_minnum_oge)) {
                llvm::IRBuilder<> B(SI);
                auto *NewFC = llvm::cast<llvm::FCmpInst>(
                    B.CreateFCmpOGE(FC->getOperand(0), FC->getOperand(1)));
                NewFC->copyFastMathFlags(FC);
                created_oge_fcmps.insert(NewFC);
                auto *NewSel = llvm::cast<llvm::SelectInst>(
                    B.CreateSelect(NewFC, SI->getTrueValue(), SI->getFalseValue()));
                NewSel->copyFastMathFlags(FC);
                SI->replaceAllUsesWith(NewSel);
                erase_inst_safe(SI, It, BB);
                if (Xor->use_empty())
                  erase_inst_safe(Xor, It, BB);
                did_oge = true;
                changed = true;
              }
            }
          }
          if (did_oge)
            continue;
          SI->setCondition(XSrc);
          SI->swapValues();
          if (Xor->use_empty())
            erase_inst_safe(Xor, It, BB);
          changed = true;
          continue;
        }
        /* select (icmp ne iN X, C), TV, FV -> invert icmp ne -> eq if all users qualify */
        if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Cond);
            IC && IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
          auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
          if (C && !C->isNegative() && IC->getOperand(0)->getType()->isIntegerTy()) {
            llvm::SmallVector<llvm::SelectInst *, 4> sel_users;
            llvm::SmallVector<llvm::BranchInst *, 2> br_users;
            llvm::SmallVector<llvm::BinaryOperator *, 2> xor_users;
            llvm::SmallVector<llvm::SExtInst *, 2> sext_users;
            bool all_ok = true;
            for (llvm::User *U : IC->users()) {
              if (auto *SU = llvm::dyn_cast<llvm::SelectInst>(U);
                  SU && SU->getCondition() == IC &&
                  SU->getTrueValue() != IC && SU->getFalseValue() != IC) {
                sel_users.push_back(SU);
              } else if (auto *BU = llvm::dyn_cast<llvm::BranchInst>(U);
                         BU && BU->isConditional() && BU->getCondition() == IC) {
                br_users.push_back(BU);
              } else if (auto *XU = match_not_i1_val(U); XU && XU->getOperand(0) == IC) {
                xor_users.push_back(XU);
              } else if (auto *SXU = llvm::dyn_cast<llvm::SExtInst>(U);
                         SXU && SXU->getOperand(0) == IC) {
                sext_users.push_back(SXU);
              } else {
                all_ok = false;
                break;
              }
            }
            if (all_ok && !sel_users.empty()) {
              IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
              for (auto *SU : sel_users)
                SU->swapValues();
              for (auto *BU : br_users)
                BU->swapSuccessors();
              for (auto *XU : xor_users) {
                XU->replaceAllUsesWith(IC);
                erase_inst_safe(XU, It, BB);
              }
              for (auto *SXU : sext_users) {
                llvm::IRBuilder<> SB(SXU);
                llvm::Value *NotIC = SB.CreateXor(IC, llvm::ConstantInt::getTrue(F.getContext()));
                SXU->setOperand(0, NotIC);
              }
              changed = true;
              continue;
            }
          }
        }
      }
    }
  }

  /* Phase C: canonicalizeSPF (SPF_FMAXNUM) for multi-use fcmp olt float */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->getType()->isFloatTy() || SI->getFastMathFlags().any())
        continue;
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(SI->getCondition());
      if (!FC || FC->getPredicate() != llvm::FCmpInst::FCMP_OLT ||
          !FC->getOperand(0)->getType()->isFloatTy() ||
          !FC->hasNoSignedZeros() || !FC->hasNoNaNs() ||
          FC->hasOneUse())
        continue;
      llvm::Value *FL = FC->getOperand(0);
      llvm::Value *FR = FC->getOperand(1);
      if (SI->getTrueValue() != FR || SI->getFalseValue() != FL)
        continue;
      bool has_live_xor = false;
      bool has_and_user = false;
      for (llvm::User *U : FC->users()) {
        if (auto *XU = match_not_i1_val(U); XU && !XU->use_empty())
          has_live_xor = true;
        if (auto *AU = llvm::dyn_cast<llvm::BinaryOperator>(U);
            AU && AU->getOpcode() == llvm::Instruction::And && AU->getType()->isIntegerTy(1))
          has_and_user = true;
      }
      if (has_live_xor)
        continue;
      bool feeds_fcmp = false;
      for (llvm::User *U : SI->users()) {
        if (llvm::isa<llvm::FCmpInst>(U)) {
          feeds_fcmp = true;
          break;
        }
      }
      if (!feeds_fcmp)
        continue;
      bool has_later_oge = false;
      if (!has_and_user) {
        for (llvm::User *U : FL->users()) {
          if (auto *OFC = llvm::dyn_cast<llvm::FCmpInst>(U);
              OFC && OFC->getPredicate() == llvm::FCmpInst::FCMP_OGE &&
              OFC->getOperand(0) == FL && OFC->getOperand(1) == FR) {
            has_later_oge = true;
            break;
          }
        }
      }
      if (has_later_oge)
        continue;
      llvm::IRBuilder<> B(SI);
      auto *NewFC = llvm::cast<llvm::FCmpInst>(B.CreateFCmpOGT(FL, FR));
      NewFC->copyFastMathFlags(FC);
      SI->setCondition(NewFC);
      SI->swapValues();
      changed = true;
    }
  }
  return changed;
}

/* 4b. InstCombinerImpl::canonicalizeICmpPredicate:
 *   ult X, 1 -> eq X, 0
 *   uge X, 1 / ugt X, 0 -> ne X, 0
 *   sle X, C -> slt X, C+1 (C != SMAX, C != -1)
 *   sge X, C -> sgt X, C-1 (C != SMIN, C != 0)
 *   ule X, C -> ult X, C+1 (0 <= C < UMAX)
 *   uge X, C -> ugt X, C-1 (C > 0) */
static bool canonicalize_icmp_predicate_const(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I);
      if (!IC || !IC->getOperand(0)->getType()->isIntegerTy())
        continue;
      auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!C)
        continue;
      const llvm::APInt &Val = C->getValue();
      llvm::Type *Ty = C->getType();
      auto Pred = IC->getPredicate();
      if (Pred == llvm::ICmpInst::ICMP_ULT && Val.isOne()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, 0));
        changed = true;
      } else if ((Pred == llvm::ICmpInst::ICMP_UGE && Val.isOne()) ||
                 (Pred == llvm::ICmpInst::ICMP_UGT && Val.isZero())) {
        IC->setPredicate(llvm::ICmpInst::ICMP_NE);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, 0));
        changed = true;
      } else if (Pred == llvm::ICmpInst::ICMP_SLE &&
                 !Val.isMaxSignedValue() && !Val.isAllOnes()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_SLT);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, Val + 1));
        changed = true;
      } else if (Pred == llvm::ICmpInst::ICMP_SGE &&
                 !Val.isMinSignedValue() && !Val.isZero()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_SGT);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, Val - 1));
        changed = true;
      } else if (Pred == llvm::ICmpInst::ICMP_ULE &&
                 Val.isNonNegative() && !Val.isMaxValue()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_ULT);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, Val + 1));
        changed = true;
      } else if (Pred == llvm::ICmpInst::ICMP_UGE && Val.isStrictlyPositive()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_UGT);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, Val - 1));
        changed = true;
      }
    }
  }
  return changed;
}

/* 5. InstCombinerImpl::foldICmpShrConstant:
 *   icmp eq/ne iN (lshr [exact] iN X, k), 0 -> icmp ult/uge iN X, (1 << k)
 *   icmp eq/ne iN (lshr [exact] iN X, k), C -> (%and = and iN X, -(1 << k)) + icmp eq/ne iN %and, (C << k) */
static bool fold_icmp_shr_constant(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    llvm::DenseMap<std::pair<llvm::Value *, uint64_t>, llvm::Value *> inserted_and;
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!C || C->getBitWidth() > 64 || C->isNegative())
        continue;
      auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!LShr || LShr->getOpcode() != llvm::Instruction::LShr)
        continue;
      auto *KC = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
      if (!KC)
        continue;
      unsigned BW = LShr->getType()->getIntegerBitWidth();
      if (BW == 0 || BW > 64)
        continue;
      uint64_t K = KC->getZExtValue();
      if (K == 0 || K >= BW)
        continue;
      llvm::Value *OrigX = LShr->getOperand(0);
      llvm::Type *Ty = LShr->getType();
      uint64_t CV = C->getZExtValue();
      if (CV == 0) {
        IC->setPredicate(Pred == llvm::ICmpInst::ICMP_EQ ? llvm::ICmpInst::ICMP_ULT
                                                         : llvm::ICmpInst::ICMP_UGE);
        IC->setOperand(0, OrigX);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, 1ULL << K));
        if (LShr->use_empty())
          erase_inst_safe(LShr, It, BB);
        changed = true;
      } else if (C->getValue().countLeadingZeros() >= K) {
        llvm::APInt Mask = llvm::APInt::getHighBitsSet(BW, BW - static_cast<unsigned>(K));
        uint64_t MaskU = Mask.getZExtValue();
        auto Key = std::make_pair(OrigX, MaskU);
        llvm::Value *AndV = nullptr;
        auto AIt = inserted_and.find(Key);
        if (AIt != inserted_and.end()) {
          AndV = AIt->second;
        } else {
          llvm::IRBuilder<> B(IC);
          AndV = B.CreateAnd(OrigX, llvm::ConstantInt::get(Ty, Mask));
          inserted_and[Key] = AndV;
        }
        IC->setOperand(0, AndV);
        IC->setOperand(1, llvm::ConstantInt::get(Ty, C->getValue().shl(static_cast<unsigned>(K))));
        if (LShr->use_empty())
          erase_inst_safe(LShr, It, BB);
        changed = true;
      }
    }
  }
  return changed;
}

/* (h3) InstCombinerImpl::matchDeMorgansLaws (post-visitXor):
 *   and i1 (xor A, true), (xor B, true) -> xor (or A, B), true
 *   or  i1 (xor A, true), (xor B, true) -> xor (and A, B), true
 *   plus 3-way reassociation when u1 && !u2 and single user is `op (BO, xor C, true)`. */
static bool fold_demorgans_laws_h3(llvm::Function &F) {
  bool changed = false;
  auto match_not_i1_val = [](llvm::Value *V) -> llvm::BinaryOperator * {
    auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!Xor || Xor->getOpcode() != llvm::Instruction::Xor || !Xor->getType()->isIntegerTy(1))
      return nullptr;
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1)); C && C->isOne())
      return Xor;
    return nullptr;
  };
  auto is_single_free_inv_user = [&](llvm::Value *V) -> bool {
    if (!V->hasOneUse())
      return false;
    llvm::User *U = *V->user_begin();
    if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U);
        SI && SI->getCondition() == V && SI->getTrueValue() != V && SI->getFalseValue() != V)
      return true;
    if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(U);
        Br && Br->isConditional() && Br->getCondition() == V)
      return true;
    if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(U);
        BO && BO->getType()->isIntegerTy(1) &&
        (BO->getOpcode() == llvm::Instruction::And || BO->getOpcode() == llvm::Instruction::Or)) {
      llvm::Value *Other = (BO->getOperand(0) == V) ? BO->getOperand(1) : BO->getOperand(0);
      if (match_not_i1_val(Other) != nullptr)
        return true;
    }
    return false;
  };
  auto all_users_free_inv = [&](llvm::Value *V) -> bool {
    if (is_single_free_inv_user(V))
      return true;
    if (V->use_empty() || V->hasOneUse())
      return false;
    for (llvm::User *U : V->users()) {
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(U);
          SI && SI->getCondition() == V && SI->getTrueValue() != V && SI->getFalseValue() != V)
        continue;
      if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(U);
          Br && Br->isConditional() && Br->getCondition() == V)
        continue;
      if (auto *XU = match_not_i1_val(U); XU && XU->getOperand(0) == V)
        continue;
      return false;
    }
    return true;
  };

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || !BO->getType()->isIntegerTy(1) ||
          (BO->getOpcode() != llvm::Instruction::And &&
           BO->getOpcode() != llvm::Instruction::Or))
        continue;
      auto *NotA = match_not_i1_val(BO->getOperand(0));
      auto *NotB = match_not_i1_val(BO->getOperand(1));
      if (!NotA || !NotB)
        continue;
      llvm::Value *XA = NotA->getOperand(0);
      llvm::Value *XB = NotB->getOperand(0);
      if ((llvm::isa<llvm::CmpInst>(XA) && XA->hasOneUse()) ||
          (llvm::isa<llvm::CmpInst>(XB) && XB->hasOneUse()))
        continue;
      bool u1 = NotA->hasOneUse();
      bool u2 = NotB->hasOneUse();
      if (!((u1 && u2) || ((u1 || u2) && is_single_free_inv_user(BO))))
        continue;
      auto InvOp = (BO->getOpcode() == llvm::Instruction::And) ? llvm::Instruction::Or
                                                               : llvm::Instruction::And;
      /* 3-way reassociation: op (op (not A, not B), not C) */
      if (u1 && !u2 && BO->hasOneUse()) {
        if (auto *Outer = llvm::dyn_cast<llvm::BinaryOperator>(*BO->user_begin());
            Outer && Outer->getOpcode() == BO->getOpcode() &&
            Outer->getOperand(0) == BO) {
          if (auto *NotC = match_not_i1_val(Outer->getOperand(1));
              NotC && NotC->hasOneUse() && all_users_free_inv(Outer)) {
            llvm::Value *XC = NotC->getOperand(0);
            llvm::IRBuilder<> B(Outer);
            llvm::Value *T1 = B.CreateBinOp(InvOp, XB, XC);
            llvm::Value *T2 = B.CreateBinOp(InvOp, XA, T1);
            llvm::Value *NotT2 = B.CreateXor(T2, llvm::ConstantInt::getTrue(F.getContext()));
            Outer->replaceAllUsesWith(NotT2);
            erase_inst_safe(Outer, It, BB);
            erase_inst_safe(BO, It, BB);
            if (NotA->use_empty()) erase_inst_safe(NotA, It, BB);
            if (NotC->use_empty()) erase_inst_safe(NotC, It, BB);
            changed = true;
            continue;
          }
        }
      }
      /* Direct xor user cancellation: xor (op (not A, not B)), true -> inv_op A, B */
      if (BO->hasOneUse()) {
        if (auto *XorU = match_not_i1_val(*BO->user_begin())) {
          llvm::IRBuilder<> B(XorU);
          llvm::Value *NewBO = B.CreateBinOp(InvOp, XA, XB);
          XorU->replaceAllUsesWith(NewBO);
          erase_inst_safe(XorU, It, BB);
          erase_inst_safe(BO, It, BB);
          if (NotA->use_empty()) erase_inst_safe(NotA, It, BB);
          if (NotB != NotA && NotB->use_empty()) erase_inst_safe(NotB, It, BB);
          changed = true;
          continue;
        }
      }
      /* Standard De Morgan: op (not A, not B) -> xor (inv_op A, B), true */
      llvm::IRBuilder<> B(BO);
      llvm::Value *Tmp = B.CreateBinOp(InvOp, XA, XB);
      llvm::Value *NotTmp = B.CreateXor(Tmp, llvm::ConstantInt::getTrue(F.getContext()));
      BO->replaceAllUsesWith(NotTmp);
      erase_inst_safe(BO, It, BB);
      if (NotA->use_empty()) erase_inst_safe(NotA, It, BB);
      if (NotB != NotA && NotB->use_empty()) erase_inst_safe(NotB, It, BB);
      changed = true;
    }
  }
  return changed;
}

/* Pass 3a4b: InstCombinerImpl::foldSelectOpOp(BinaryOperator):
 *   select [fmf] i1 C, (op flags Ty A, Y), (op flags Ty B, Y) -> op flags Ty (select [fmf] i1 C, A, B), Y
 *   (and symmetric/commutative common operand forms) when both arms have single use. */
static bool fold_select_binop_op_op(llvm::Function &F) {
  bool changed = false;
  auto is_supported_op = [](unsigned Op) -> bool {
    switch (Op) {
      case llvm::Instruction::FMul:
      case llvm::Instruction::FAdd:
      case llvm::Instruction::FSub:
      case llvm::Instruction::Add:
      case llvm::Instruction::Sub:
      case llvm::Instruction::Mul:
      case llvm::Instruction::And:
      case llvm::Instruction::Or:
      case llvm::Instruction::Xor:
      case llvm::Instruction::Shl:
      case llvm::Instruction::LShr:
      case llvm::Instruction::AShr:
        return true;
      default:
        return false;
    }
  };
  auto is_comm_op = [](unsigned Op) -> bool {
    switch (Op) {
      case llvm::Instruction::FMul:
      case llvm::Instruction::FAdd:
      case llvm::Instruction::Add:
      case llvm::Instruction::Mul:
      case llvm::Instruction::And:
      case llvm::Instruction::Or:
      case llvm::Instruction::Xor:
        return true;
      default:
        return false;
    }
  };
  auto flags_match = [](llvm::BinaryOperator *B1, llvm::BinaryOperator *B2) -> bool {
    if (llvm::isa<llvm::FPMathOperator>(B1)) {
      if (B1->getFastMathFlags() != B2->getFastMathFlags())
        return false;
    }
    if (auto *OB1 = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(B1)) {
      auto *OB2 = llvm::cast<llvm::OverflowingBinaryOperator>(B2);
      if (OB1->hasNoUnsignedWrap() != OB2->hasNoUnsignedWrap() ||
          OB1->hasNoSignedWrap() != OB2->hasNoSignedWrap())
        return false;
    }
    if (auto *PE1 = llvm::dyn_cast<llvm::PossiblyExactOperator>(B1)) {
      auto *PE2 = llvm::cast<llvm::PossiblyExactOperator>(B2);
      if (PE1->isExact() != PE2->isExact())
        return false;
    }
    return true;
  };
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Type *Ty = SI->getType();
      if (!(Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy() || Ty->isIntegerTy()))
        continue;
      auto *B1 = llvm::dyn_cast<llvm::BinaryOperator>(SI->getTrueValue());
      auto *B2 = llvm::dyn_cast<llvm::BinaryOperator>(SI->getFalseValue());
      if (!B1 || !B2 || B1 == B2 || !B1->hasOneUse() || !B2->hasOneUse())
        continue;
      unsigned Op = B1->getOpcode();
      if (Op != B2->getOpcode() || !is_supported_op(Op) || !flags_match(B1, B2))
        continue;
      llvm::Value *A1 = B1->getOperand(0), *Y1 = B1->getOperand(1);
      llvm::Value *A2 = B2->getOperand(0), *Y2 = B2->getOperand(1);
      llvm::Value *SelT = nullptr, *SelF = nullptr, *Common = nullptr;
      bool common_on_lhs = false;
      if (A1 == A2) {
        Common = A1; SelT = Y1; SelF = Y2; common_on_lhs = true;
      } else if (Y1 == Y2) {
        Common = Y1; SelT = A1; SelF = A2; common_on_lhs = false;
      } else if (is_comm_op(Op) && A1 == Y2) {
        Common = A1; SelT = Y1; SelF = A2; common_on_lhs = false;
      } else if (is_comm_op(Op) && Y1 == A2) {
        Common = Y1; SelT = A1; SelF = Y2; common_on_lhs = false;
      } else {
        continue;
      }
      llvm::IRBuilder<> B(SI);
      auto *NewSel = llvm::cast<llvm::SelectInst>(B.CreateSelect(SI->getCondition(), SelT, SelF));
      NewSel->copyFastMathFlags(SI);
      llvm::Value *LHS = common_on_lhs ? Common : static_cast<llvm::Value *>(NewSel);
      llvm::Value *RHS = common_on_lhs ? static_cast<llvm::Value *>(NewSel) : Common;
      auto *NewBO = llvm::cast<llvm::BinaryOperator>(
          B.CreateBinOp(static_cast<llvm::Instruction::BinaryOps>(Op), LHS, RHS));
      NewBO->copyIRFlags(B1);
      SI->replaceAllUsesWith(NewBO);
      erase_inst_safe(SI, It, BB);
      if (B1->use_empty()) erase_inst_safe(B1, It, BB);
      if (B2->use_empty()) erase_inst_safe(B2, It, BB);
      changed = true;
    }
  }
  return changed;
}


/* (h) InstCombinerImpl::foldICmpAndConstConst:
 *   icmp eq iN (and iN X, 1<<k), 1<<k -> icmp ne iN (and iN X, 1<<k), 0 */
static bool fold_icmp_and_pow2_eq_to_ne_h(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I);
      if (!IC || IC->getPredicate() != llvm::ICmpInst::ICMP_EQ)
        continue;
      auto *C = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!C || C->getBitWidth() > 64 || C->isNegative())
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And)
        continue;
      auto *MC = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!MC || MC->getBitWidth() > 64 || MC->isNegative())
        continue;
      uint64_t M = MC->getZExtValue();
      if (M > 0 && (M & (M - 1)) == 0 && C->getZExtValue() == M) {
        IC->setPredicate(llvm::ICmpInst::ICMP_NE);
        IC->setOperand(1, llvm::ConstantInt::get(C->getType(), 0));
        changed = true;
      }
    }
  }
  return changed;
}

/* (h) 1. canonicalizeConstantArg0ToArg1 (0x2311d20) +
 *     1b. SimplifyAssociativeOrCommutative (0x225eb30) +
 *     2a1b. visitFCmpInst operand complexity canonicalization. */
static bool canonicalize_comm_and_complexity_h(llvm::Function &F, bool allow_bc_commute) {
  bool changed = false;

  auto is_deferred_fpext_sel = [](const llvm::FPExtInst *FPE) -> bool {
    if (!FPE->getSrcTy()->isHalfTy() || !FPE->getDestTy()->isFloatTy())
      return false;
    auto *SI = llvm::dyn_cast<llvm::SelectInst>(FPE->getOperand(0));
    if (!SI || !SI->hasOneUse())
      return false;
    llvm::Value *SA = SI->getTrueValue();
    llvm::Value *SB = SI->getFalseValue();
    if (auto *SSB = llvm::dyn_cast<llvm::SelectInst>(SB);
        SSB && SSB->hasOneUse() && (SSB->getTrueValue() == SA || SSB->getFalseValue() == SA))
      return true;
    if (auto *SSA = llvm::dyn_cast<llvm::SelectInst>(SA);
        SSA && SSA->hasOneUse() && (SSA->getTrueValue() == SB || SSA->getFalseValue() == SB))
      return true;
    return false;
  };

  auto get_complexity = [&](const llvm::Value *V) -> int {
    if (llvm::isa<llvm::Constant>(V))
      return 0;
    if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(V)) {
      return is_deferred_fpext_sel(FPE) ? 3 : 2;
    }
    if (llvm::isa<llvm::CastInst>(V))
      return 2;
    if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(V);
        UO && UO->getOpcode() == llvm::Instruction::FNeg)
      return 2;
    if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(V);
        Xor && Xor->getOpcode() == llvm::Instruction::Xor) {
      if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
          C && C->isAllOnesValue()) {
        if (Xor->getType()->isIntegerTy(1)) {
          if (auto *Cmp = llvm::dyn_cast<llvm::CmpInst>(Xor->getOperand(0))) {
            if (Cmp->hasOneUse())
              return 3;
            if (llvm::isa<llvm::FCmpInst>(Cmp))
              return 2;
            bool all_sel_cond = true;
            for (const llvm::User *U : Cmp->users()) {
              if (U == Xor)
                continue;
              auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
              if (UI && UI->use_empty() && !UI->mayHaveSideEffects() && !UI->isTerminator())
                continue;
              if (auto *SU = llvm::dyn_cast<llvm::SelectInst>(U);
                  SU && SU->getCondition() == Cmp &&
                  SU->getTrueValue() != Cmp && SU->getFalseValue() != Cmp)
                continue;
              all_sel_cond = false;
              break;
            }
            return all_sel_cond ? 3 : 2;
          }
        }
        return 2;
      }
    }
    if (auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(V);
        AndI && AndI->getOpcode() == llvm::Instruction::And) {
      if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1)); C && C->isOne()) {
        llvm::Value *Src = AndI->getOperand(0);
        if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Src); SE && SE->getSrcTy()->isIntegerTy(1))
          return 2;
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Src)) {
          auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (CT && CF && CT->isMinusOne() && CF->isZero())
            return 2;
        }
      }
    }
    return 3;
  };

  auto is_bc_deferred_lhs = [&](const llvm::Value *V) -> bool {
    auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
    if (!BC)
      return false;
    llvm::Value *Src = BC->getOperand(0);
    if (llvm::isa<llvm::PHINode>(Src)) {
      return !allow_bc_commute;
    }
    if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Src)) {
      bool sel_of_bcs = llvm::isa<llvm::BitCastInst>(SI->getTrueValue()) &&
                        llvm::isa<llvm::BitCastInst>(SI->getFalseValue());
      if (sel_of_bcs && !SI->hasOneUse() && SI->getParent() != BC->getParent())
        return false;
      bool sel_of_phis = llvm::isa<llvm::PHINode>(SI->getTrueValue()) &&
                         llvm::isa<llvm::PHINode>(SI->getFalseValue());
      if (sel_of_phis)
        return true;
      return !allow_bc_commute;
    }
    return false;
  };

  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
        switch (CI->getIntrinsicID()) {
          case llvm::Intrinsic::maximum:
          case llvm::Intrinsic::minimum:
          case llvm::Intrinsic::maxnum:
          case llvm::Intrinsic::minnum:
          case llvm::Intrinsic::smax:
          case llvm::Intrinsic::smin:
          case llvm::Intrinsic::umax:
          case llvm::Intrinsic::umin:
          case llvm::Intrinsic::fma:
          case llvm::Intrinsic::fmuladd: {
            if (CI->arg_size() >= 2 &&
                llvm::isa<llvm::Constant>(CI->getArgOperand(0)) &&
                !llvm::isa<llvm::Constant>(CI->getArgOperand(1))) {
              llvm::Value *A0 = CI->getArgOperand(0);
              llvm::Value *A1 = CI->getArgOperand(1);
              CI->setArgOperand(0, A1);
              CI->setArgOperand(1, A0);
              changed = true;
            }
            break;
          }
          default:
            break;
        }
        continue;
      }
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        switch (BO->getOpcode()) {
          case llvm::Instruction::FMul:
          case llvm::Instruction::FAdd:
          case llvm::Instruction::Add:
          case llvm::Instruction::Mul:
          case llvm::Instruction::And:
          case llvm::Instruction::Or:
          case llvm::Instruction::Xor: {
            llvm::Type *Ty = BO->getType();
            if (!(Ty->isIntegerTy() || Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy()))
              break;
            if (get_complexity(BO->getOperand(0)) < get_complexity(BO->getOperand(1))) {
              if (!is_bc_deferred_lhs(BO->getOperand(0))) {
                BO->swapOperands();
                changed = true;
              }
            }
            break;
          }
          default:
            break;
        }
        continue;
      }
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
        llvm::Type *Ty = FC->getOperand(0)->getType();
        if (!(Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy()))
          continue;
        auto P = FC->getPredicate();
        if (P == llvm::FCmpInst::FCMP_FALSE || P == llvm::FCmpInst::FCMP_TRUE ||
            P == llvm::FCmpInst::FCMP_ORD || P == llvm::FCmpInst::FCMP_UNO)
          continue;
        if (get_complexity(FC->getOperand(0)) < get_complexity(FC->getOperand(1))) {
          FC->swapOperands();
          changed = true;
        }
      }
    }
  }
  return changed;
}

/* (h) 2a, 2a0, 2a1a, 2a2, 2a3:
 * - bitcast 0 -> 0.0 / 0.0 -> 0
 * - zext iN (single-use select i1 C, iN C1, iN C2) to iM -> select i1 C, iM C1, iM C2
 * - fcmp (oeq|une|ueq|one) (fabs X), ±0.0 -> fcmp pred X, ±0.0
 * - FP identity folds (fadd/fsub nsz X, +0.0; fmul [nsz nnan] X, ±0.0; fmul X, 1.0)
 * - fma nsz nnan (0, b, c) -> c; fma nsz (a, b, 0) -> fmul; fma (-a, -b, c) -> fma (a, b, c) */
static bool fold_bitcast_zext_fcmp_fp_identities_h(llvm::Function &F) {
  bool changed = false;
  auto is_pos_zero_fp = [](llvm::Value *V) -> bool {
    auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
    return CFP && CFP->isZero() && !CFP->isNegative();
  };
  auto is_any_zero_fp = [](llvm::Value *V) -> bool {
    auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
    return CFP && CFP->isZero();
  };
  auto is_one_fp = [](llvm::Value *V) -> bool {
    auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
    return CFP && CFP->isExactlyValue(1.0);
  };
  auto match_fneg_arg = [](llvm::Value *V) -> llvm::Value * {
    if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(V);
        UO && UO->getOpcode() == llvm::Instruction::FNeg)
      return UO->getOperand(0);
    return nullptr;
  };

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I)) {
        if (BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BC->getOperand(0)); C && C->isZero()) {
            BC->replaceAllUsesWith(llvm::ConstantFP::get(BC->getDestTy(), 0.0));
            erase_inst_safe(BC, It, BB);
            changed = true;
            continue;
          }
        } else if (BC->getSrcTy()->isFloatTy() && BC->getDestTy()->isIntegerTy(32)) {
          if (is_pos_zero_fp(BC->getOperand(0))) {
            BC->replaceAllUsesWith(llvm::ConstantInt::get(BC->getDestTy(), 0));
            erase_inst_safe(BC, It, BB);
            changed = true;
            continue;
          }
        }
        continue;
      }
      if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(&I);
          ZE && ZE->getSrcTy()->isIntegerTy() && ZE->getDestTy()->isIntegerTy()) {
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(ZE->getOperand(0));
            SI && SI->hasOneUse()) {
          auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (CT && CF) {
            llvm::IRBuilder<> B(ZE);
            llvm::Value *NewT = llvm::ConstantInt::get(ZE->getDestTy(), CT->getValue().zext(ZE->getDestTy()->getIntegerBitWidth()));
            llvm::Value *NewF = llvm::ConstantInt::get(ZE->getDestTy(), CF->getValue().zext(ZE->getDestTy()->getIntegerBitWidth()));
            llvm::Value *NewSel = B.CreateSelect(SI->getCondition(), NewT, NewF);
            ZE->replaceAllUsesWith(NewSel);
            erase_inst_safe(ZE, It, BB);
            if (SI->use_empty()) erase_inst_safe(SI, It, BB);
            changed = true;
            continue;
          }
        }
        continue;
      }
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
        auto P = FC->getPredicate();
        if ((P == llvm::FCmpInst::FCMP_OEQ || P == llvm::FCmpInst::FCMP_UNE ||
             P == llvm::FCmpInst::FCMP_UEQ || P == llvm::FCmpInst::FCMP_ONE) &&
            is_any_zero_fp(FC->getOperand(1))) {
          if (auto *CI = llvm::dyn_cast<llvm::CallInst>(FC->getOperand(0));
              CI && CI->getIntrinsicID() == llvm::Intrinsic::fabs) {
            FC->setOperand(0, CI->getArgOperand(0));
            if (CI->use_empty()) erase_inst_safe(CI, It, BB);
            changed = true;
            continue;
          }
        }
        continue;
      }
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        llvm::Type *Ty = BO->getType();
        if (!(Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy()))
          continue;
        unsigned Op = BO->getOpcode();
        llvm::Value *A = BO->getOperand(0), *B = BO->getOperand(1);
        if (Op == llvm::Instruction::FAdd && BO->hasNoSignedZeros()) {
          if (is_pos_zero_fp(B)) {
            BO->replaceAllUsesWith(A);
            erase_inst_safe(BO, It, BB);
            changed = true;
            continue;
          }
          if (is_pos_zero_fp(A)) {
            BO->replaceAllUsesWith(B);
            erase_inst_safe(BO, It, BB);
            changed = true;
            continue;
          }
        } else if (Op == llvm::Instruction::FSub && BO->hasNoSignedZeros() && is_pos_zero_fp(B)) {
          BO->replaceAllUsesWith(A);
          erase_inst_safe(BO, It, BB);
          changed = true;
          continue;
        } else if (Op == llvm::Instruction::FMul) {
          if ((is_any_zero_fp(A) && is_any_zero_fp(B)) ||
              (BO->hasNoSignedZeros() && BO->hasNoNaNs() && (is_any_zero_fp(A) || is_any_zero_fp(B)))) {
            BO->replaceAllUsesWith(llvm::ConstantFP::get(Ty, 0.0));
            erase_inst_safe(BO, It, BB);
            changed = true;
            continue;
          }
          if (is_one_fp(B) && !llvm::isa<llvm::Constant>(A)) {
            BO->replaceAllUsesWith(A);
            erase_inst_safe(BO, It, BB);
            changed = true;
            continue;
          }
          if (is_one_fp(A) && !llvm::isa<llvm::Constant>(B)) {
            BO->replaceAllUsesWith(B);
            erase_inst_safe(BO, It, BB);
            changed = true;
            continue;
          }
        }
        continue;
      }
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I);
          CI && CI->getIntrinsicID() == llvm::Intrinsic::fma) {
        llvm::Type *Ty = CI->getType();
        if (!(Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy()))
          continue;
        llvm::Value *FA = CI->getArgOperand(0);
        llvm::Value *FB = CI->getArgOperand(1);
        llvm::Value *FC = CI->getArgOperand(2);
        if (CI->hasNoSignedZeros() && CI->hasNoNaNs() &&
            (is_any_zero_fp(FA) || is_any_zero_fp(FB))) {
          CI->replaceAllUsesWith(FC);
          erase_inst_safe(CI, It, BB);
          changed = true;
          continue;
        }
        llvm::Value *NA = match_fneg_arg(FA);
        llvm::Value *NB = match_fneg_arg(FB);
        if (CI->hasNoSignedZeros() && is_any_zero_fp(FC)) {
          llvm::IRBuilder<> B(CI);
          auto *FM = llvm::cast<llvm::BinaryOperator>(
              B.CreateFMul(NA && NB ? NA : FA, NA && NB ? NB : FB));
          FM->copyFastMathFlags(CI);
          CI->replaceAllUsesWith(FM);
          erase_inst_safe(CI, It, BB);
          changed = true;
          continue;
        }
        if (NA && NB) {
          CI->setArgOperand(0, NA);
          CI->setArgOperand(1, NB);
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* (h) 2b + 2c: SimplifySelectInst, dominating single-pred branch select folding,
 *     nested same-cond select, 1-hop foldSelectValueEquivalence, and foldBinOpIntoSelect(FMul). */
static bool fold_select_and_fmul_into_select_h(llvm::Function &F, bool dom_only) {
  bool changed = false;
  auto match_not_i1_val = [](llvm::Value *V) -> llvm::BinaryOperator * {
    auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!Xor || Xor->getOpcode() != llvm::Instruction::Xor || !Xor->getType()->isIntegerTy(1))
      return nullptr;
    if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1)); C && C->isOne())
      return Xor;
    return nullptr;
  };
  auto is_freely_inv_icmp_ne = [&](llvm::Value *V) -> bool {
    auto *IC = llvm::dyn_cast<llvm::ICmpInst>(V);
    if (!IC || IC->getPredicate() != llvm::ICmpInst::ICMP_NE)
      return false;
    bool has_xor = false;
    for (llvm::User *U : IC->users()) {
      if (auto *SU = llvm::dyn_cast<llvm::SelectInst>(U);
          SU && SU->getCondition() == IC && SU->getTrueValue() != IC && SU->getFalseValue() != IC)
        continue;
      if (auto *BU = llvm::dyn_cast<llvm::BranchInst>(U);
          BU && BU->isConditional() && BU->getCondition() == IC)
        continue;
      if (auto *XU = match_not_i1_val(U); XU && XU->getOperand(0) == IC) {
        has_xor = true;
        continue;
      }
      return false;
    }
    return has_xor;
  };
  auto is_pos_zero_fp = [](llvm::Value *V) -> bool {
    auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
    return CFP && CFP->isZero() && !CFP->isNegative();
  };
  auto is_one_fp = [](llvm::Value *V) -> bool {
    auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
    return CFP && CFP->isExactlyValue(1.0);
  };
  auto eval_fp_mul = [](llvm::Value *A, llvm::Value *B, llvm::FastMathFlags FMF, llvm::Type *Ty) -> llvm::Value * {
    auto *CA = llvm::dyn_cast<llvm::ConstantFP>(A);
    auto *CB = llvm::dyn_cast<llvm::ConstantFP>(B);
    if (CA && CA->isExactlyValue(1.0)) return B;
    if (CB && CB->isExactlyValue(1.0)) return A;
    if (FMF.noSignedZeros() && ((CA && CA->isZero() && !CA->isNegative()) ||
                                (CB && CB->isZero() && !CB->isNegative())))
      return llvm::ConstantFP::get(Ty, 0.0);
    if (!CA || !CB || !Ty->isFloatTy())
      return nullptr;
    llvm::APFloat Res = CA->getValueAPF();
    Res.multiply(CB->getValueAPF(), llvm::APFloat::rmNearestTiesToEven);
    if (Res.isNaN())
      return nullptr;
    return llvm::ConstantFP::get(Ty->getContext(), Res);
  };

  for (auto &BB : F) {
    /* Single-pred dominating branch condition for BB */
    llvm::Value *DomCond = nullptr;
    bool DomVal = false;
    if (llvm::BasicBlock *Pred = BB.getSinglePredecessor()) {
      if (auto *PBr = llvm::dyn_cast<llvm::BranchInst>(Pred->getTerminator());
          PBr && PBr->isConditional() && PBr->getSuccessor(0) != PBr->getSuccessor(1)) {
        DomCond = PBr->getCondition();
        DomVal = (PBr->getSuccessor(0) == &BB);
      }
    }

    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        llvm::Value *Cond = SI->getCondition();
        llvm::Value *TV = SI->getTrueValue();
        llvm::Value *FV = SI->getFalseValue();
        llvm::Type *Ty = SI->getType();

        /* select i1 C, -1/0/1 -> sext/zext */
        if (!llvm::isa<llvm::Constant>(Cond) && Ty->isIntegerTy() && !SI->getFastMathFlags().any()) {
          auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
          auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
          if (CT && CF) {
            if (CT->isMinusOne() && CF->isZero()) {
              if (!is_freely_inv_icmp_ne(Cond)) {
                llvm::IRBuilder<> B(SI);
                llvm::Value *SE = B.CreateSExt(Cond, Ty);
                SI->replaceAllUsesWith(SE);
                erase_inst_safe(SI, It, BB);
                changed = true;
                continue;
              }
            } else if (CT->isZero() && CF->isMinusOne() && !Cond->hasOneUse()) {
              llvm::IRBuilder<> B(SI);
              llvm::Value *NotC = B.CreateXor(Cond, llvm::ConstantInt::getTrue(F.getContext()));
              llvm::Value *SE = B.CreateSExt(NotC, Ty);
              SI->replaceAllUsesWith(SE);
              erase_inst_safe(SI, It, BB);
              changed = true;
              continue;
            } else if (CT->isOne() && CF->isZero()) {
              llvm::IRBuilder<> B(SI);
              llvm::Value *ZE = B.CreateZExt(Cond, Ty);
              SI->replaceAllUsesWith(ZE);
              erase_inst_safe(SI, It, BB);
              changed = true;
              continue;
            }
          }
        }

        /* select true/false / select C, X, X -> X */
        if (auto *CC = llvm::dyn_cast<llvm::ConstantInt>(Cond)) {
          SI->replaceAllUsesWith(CC->isOne() ? TV : FV);
          erase_inst_safe(SI, It, BB);
          changed = true;
          continue;
        }
        if (TV == FV) {
          SI->replaceAllUsesWith(TV);
          erase_inst_safe(SI, It, BB);
          changed = true;
          continue;
        }

        /* Dominating single-pred branch condition */
        if (DomCond && Cond == DomCond) {
          bool is_i32_01 = false;
          if (Ty->isIntegerTy(32)) {
            auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
            auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
            if (CT && CF && ((CT->isZero() && CF->isOne()) || (CT->isOne() && CF->isZero())))
              is_i32_01 = true;
          }
          if (!is_i32_01) {
            llvm::Value *Chosen = DomVal ? TV : FV;
            if (auto *CBO = llvm::dyn_cast<llvm::BinaryOperator>(Chosen);
                CBO && CBO->hasOneUse()) {
              for (unsigned k = 0; k < CBO->getNumOperands(); ++k) {
                if (auto *InnerS = llvm::dyn_cast<llvm::SelectInst>(CBO->getOperand(k));
                    InnerS && InnerS->getCondition() == Cond) {
                  unsigned non_phi_uses = 0;
                  for (llvm::User *U : InnerS->users()) {
                    if (!llvm::isa<llvm::PHINode>(U))
                      ++non_phi_uses;
                  }
                  if (non_phi_uses <= 1) {
                    CBO->setOperand(k, DomVal ? InnerS->getTrueValue() : InnerS->getFalseValue());
                  }
                }
              }
            }
            /* Collect SelectInst users to requeue if adjacent to matching br i1 (0756c13072c5) */
            llvm::SmallVector<llvm::SelectInst *, 4> rq_sels;
            for (llvm::User *U : SI->users()) {
              if (auto *US = llvm::dyn_cast<llvm::SelectInst>(U); US && US != SI)
                rq_sels.push_back(US);
            }
            SI->replaceAllUsesWith(Chosen);
            erase_inst_safe(SI, It, BB);
            for (auto *RS : rq_sels) {
              if (RS->use_empty())
                continue;
              auto *NBr = llvm::dyn_cast_or_null<llvm::BranchInst>(RS->getNextNode());
              if (!NBr || !NBr->isConditional() || NBr->getCondition() != RS->getCondition() ||
                  NBr->getSuccessor(0) == NBr->getSuccessor(1))
                continue;
              llvm::SmallPtrSet<llvm::BasicBlock *, 4> ublks;
              bool has_phi_u = false;
              for (llvm::User *RU : RS->users()) {
                auto *RUI = llvm::dyn_cast<llvm::Instruction>(RU);
                if (!RUI || llvm::isa<llvm::PHINode>(RUI)) {
                  has_phi_u = true;
                  break;
                }
                ublks.insert(RUI->getParent());
              }
              if (!has_phi_u && ublks.size() == 1) {
                llvm::BasicBlock *OnlyB = *ublks.begin();
                if (OnlyB == NBr->getSuccessor(0) && OnlyB->getSinglePredecessor() == RS->getParent()) {
                  RS->replaceAllUsesWith(RS->getTrueValue());
                  erase_inst_safe(RS, It, BB);
                } else if (OnlyB == NBr->getSuccessor(1) && OnlyB->getSinglePredecessor() == RS->getParent()) {
                  RS->replaceAllUsesWith(RS->getFalseValue());
                  erase_inst_safe(RS, It, BB);
                }
              }
            }
            changed = true;
            continue;
          }
        }

        if (dom_only)
          continue;

        /* Check if SI is a single-use dominating-branch select whose only use lives in a single-pred target */
        bool is_dom_br_sel = false;
        if (SI->hasOneUse()) {
          if (auto *TBr = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
              TBr && TBr->isConditional() && TBr->getCondition() == Cond) {
            if (auto *OnlyUI = llvm::dyn_cast<llvm::Instruction>(*SI->user_begin())) {
              llvm::BasicBlock *UBB = OnlyUI->getParent();
              if ((UBB == TBr->getSuccessor(0) || UBB == TBr->getSuccessor(1)) &&
                  UBB->getSinglePredecessor() == &BB)
                is_dom_br_sel = true;
            }
          }
        }

        /* Nested select with same condition */
        if (!is_dom_br_sel) {
          llvm::Value *NTV = TV, *NFV = FV;
          if (auto *TS = llvm::dyn_cast<llvm::SelectInst>(TV);
              TS && TS->getCondition() == Cond && TS->getType() == Ty)
            NTV = TS->getTrueValue();
          if (auto *FS = llvm::dyn_cast<llvm::SelectInst>(FV);
              FS && FS->getCondition() == Cond && FS->getType() == Ty)
            NFV = FS->getFalseValue();
          if (NTV != TV || NFV != FV) {
            if (NTV == NFV) {
              SI->replaceAllUsesWith(NTV);
              erase_inst_safe(SI, It, BB);
              changed = true;
              continue;
            }
            SI->setTrueValue(NTV);
            SI->setFalseValue(NFV);
            TV = NTV;
            FV = NFV;
            changed = true;
          }
        }

        /* 1-hop foldSelectValueEquivalence on single-use BinaryOperator arm */
        bool both_nonconst = !llvm::isa<llvm::Constant>(TV) && !llvm::isa<llvm::Constant>(FV);
        bool skip_sve = is_dom_br_sel && !both_nonconst;
        if (!skip_sve) {
          for (int arm_i = 0; arm_i < 2; ++arm_i) {
            llvm::Value *Arm = (arm_i == 0) ? TV : FV;
            bool use_true = (arm_i == 0);
            auto *ABO = llvm::dyn_cast<llvm::BinaryOperator>(Arm);
            if (!ABO || !ABO->hasOneUse())
              continue;
            unsigned AOp = ABO->getOpcode();
            if (!(AOp == llvm::Instruction::FMul || AOp == llvm::Instruction::FAdd ||
                  AOp == llvm::Instruction::FSub || AOp == llvm::Instruction::Add ||
                  AOp == llvm::Instruction::Sub || AOp == llvm::Instruction::Mul ||
                  AOp == llvm::Instruction::Shl || AOp == llvm::Instruction::LShr ||
                  AOp == llvm::Instruction::AShr || AOp == llvm::Instruction::And ||
                  AOp == llvm::Instruction::Or))
              continue;
            for (unsigned k = 0; k < 2; ++k) {
              llvm::Value *Op = ABO->getOperand(k);
              llvm::Value *Rep = nullptr;
              if (auto *InnerS = llvm::dyn_cast<llvm::SelectInst>(Op);
                  InnerS && InnerS->getCondition() == Cond) {
                Rep = use_true ? InnerS->getTrueValue() : InnerS->getFalseValue();
              } else if (both_nonconst) {
                if (auto *BCI = llvm::dyn_cast<llvm::BitCastInst>(Op);
                    BCI && BCI->getSrcTy()->isIntegerTy(32) && BCI->getDestTy()->isFloatTy()) {
                  if (auto *InnerS = llvm::dyn_cast<llvm::SelectInst>(BCI->getOperand(0));
                      InnerS && InnerS->getCondition() == Cond &&
                      InnerS->getParent() == &BB && InnerS->hasOneUse()) {
                    llvm::Value *ArmI = use_true ? InnerS->getTrueValue() : InnerS->getFalseValue();
                    llvm::Value *OtherI = use_true ? InnerS->getFalseValue() : InnerS->getTrueValue();
                    if (auto *ArmBC = llvm::dyn_cast<llvm::BitCastInst>(ArmI);
                        ArmBC && ArmBC->getSrcTy()->isFloatTy() && ArmBC->getDestTy()->isIntegerTy(32) &&
                        !llvm::isa<llvm::Constant>(OtherI)) {
                      Rep = ArmBC->getOperand(0);
                    }
                  }
                }
              }
              if (Rep && Rep != Op) {
                ABO->setOperand(k, Rep);
                changed = true;
              }
            }
          }
        }
        continue;
      }

      /* 2c. foldBinOpIntoSelect (FMul) */
      if (!dom_only)
      if (auto *FM = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          FM && FM->getOpcode() == llvm::Instruction::FMul) {
        llvm::Type *Ty = FM->getType();
        if (!(Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy()))
          continue;
        llvm::Value *FA = FM->getOperand(0), *FB = FM->getOperand(1);
        auto *SA = llvm::dyn_cast<llvm::SelectInst>(FA);
        auto *SB = llvm::dyn_cast<llvm::SelectInst>(FB);
        if (SA && SB && SA != SB && SA->hasOneUse() && SB->hasOneUse() &&
            SA->getCondition() == SB->getCondition()) {
          llvm::Value *A1 = SA->getTrueValue(), *A2 = SA->getFalseValue();
          llvm::Value *B1 = SB->getTrueValue(), *B2 = SB->getFalseValue();
          llvm::Value *SimpT = nullptr, *SimpF = nullptr;
          bool need_t = false, need_f = false;
          if (is_one_fp(A1)) SimpT = B1;
          else if (is_one_fp(B1)) SimpT = A1;
          else if (FM->hasNoSignedZeros() && FM->hasNoNaNs() && (is_pos_zero_fp(A1) || is_pos_zero_fp(B1)))
            SimpT = llvm::ConstantFP::get(Ty, 0.0);
          else need_t = true;
          if (is_one_fp(A2)) SimpF = B2;
          else if (is_one_fp(B2)) SimpF = A2;
          else if (FM->hasNoSignedZeros() && FM->hasNoNaNs() && (is_pos_zero_fp(A2) || is_pos_zero_fp(B2)))
            SimpF = llvm::ConstantFP::get(Ty, 0.0);
          else need_f = true;
          if (need_t != need_f) {
            llvm::IRBuilder<> B(FM);
            auto *NewM = llvm::cast<llvm::BinaryOperator>(
                B.CreateFMul(need_t ? A1 : A2, need_t ? B1 : B2));
            NewM->copyFastMathFlags(FM);
            auto *NewS = llvm::cast<llvm::SelectInst>(
                B.CreateSelect(SA->getCondition(), need_t ? static_cast<llvm::Value *>(NewM) : SimpT,
                               need_t ? SimpF : static_cast<llvm::Value *>(NewM)));
            NewS->copyFastMathFlags(FM);
            FM->replaceAllUsesWith(NewS);
            erase_inst_safe(FM, It, BB);
            if (SA->use_empty()) erase_inst_safe(SA, It, BB);
            if (SB->use_empty()) erase_inst_safe(SB, It, BB);
            changed = true;
            continue;
          }
        }
        auto try_fold_sel_const = [&](llvm::SelectInst *Sel, llvm::Value *ConstOp, bool const_on_lhs) -> bool {
          if (!Sel || !Sel->hasOneUse() || !llvm::isa<llvm::Constant>(ConstOp))
            return false;
          llvm::Value *SV1 = Sel->getTrueValue(), *SV2 = Sel->getFalseValue();
          if (llvm::isa<llvm::Constant>(SV1) && llvm::isa<llvm::Constant>(SV2)) {
            llvm::Value *R1 = const_on_lhs ? eval_fp_mul(ConstOp, SV1, FM->getFastMathFlags(), Ty)
                                           : eval_fp_mul(SV1, ConstOp, FM->getFastMathFlags(), Ty);
            llvm::Value *R2 = const_on_lhs ? eval_fp_mul(ConstOp, SV2, FM->getFastMathFlags(), Ty)
                                           : eval_fp_mul(SV2, ConstOp, FM->getFastMathFlags(), Ty);
            if (R1 && R2) {
              llvm::IRBuilder<> B(FM);
              llvm::Value *NewS = B.CreateSelect(Sel->getCondition(), R1, R2);
              FM->replaceAllUsesWith(NewS);
              erase_inst_safe(FM, It, BB);
              if (Sel->use_empty()) erase_inst_safe(Sel, It, BB);
              return true;
            }
          }
          if (FM->hasNoSignedZeros()) {
            if (is_pos_zero_fp(SV2) && !llvm::isa<llvm::Constant>(SV1)) {
              llvm::IRBuilder<> B(FM);
              auto *NewM = llvm::cast<llvm::BinaryOperator>(
                  B.CreateFMul(const_on_lhs ? ConstOp : SV1, const_on_lhs ? SV1 : ConstOp));
              NewM->copyFastMathFlags(FM);
              llvm::Value *NewS = B.CreateSelect(Sel->getCondition(), NewM, llvm::ConstantFP::get(Ty, 0.0));
              FM->replaceAllUsesWith(NewS);
              erase_inst_safe(FM, It, BB);
              if (Sel->use_empty()) erase_inst_safe(Sel, It, BB);
              return true;
            }
            if (is_pos_zero_fp(SV1) && !llvm::isa<llvm::Constant>(SV2)) {
              llvm::IRBuilder<> B(FM);
              auto *NewM = llvm::cast<llvm::BinaryOperator>(
                  B.CreateFMul(const_on_lhs ? ConstOp : SV2, const_on_lhs ? SV2 : ConstOp));
              NewM->copyFastMathFlags(FM);
              llvm::Value *NewS = B.CreateSelect(Sel->getCondition(), llvm::ConstantFP::get(Ty, 0.0), NewM);
              FM->replaceAllUsesWith(NewS);
              erase_inst_safe(FM, It, BB);
              if (Sel->use_empty()) erase_inst_safe(Sel, It, BB);
              return true;
            }
          }
          return false;
        };
        if (try_fold_sel_const(SA, FB, false) || try_fold_sel_const(SB, FA, true)) {
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

/* (h) 4. Known-bits + shl/add/lshr/and folding (i32) */
static bool fold_known_bits_shl_add_and_h(llvm::Function &F) {
  bool changed = false;
  llvm::DenseMap<llvm::Value *, uint32_t> kz, ko;
  llvm::DenseMap<llvm::Value *, std::pair<llvm::Value *, uint32_t>> add_const, lshr_map;

  for (auto &BB : F) {
    llvm::DenseMap<std::pair<llvm::Value *, uint32_t>, llvm::Value *> add_emitted;
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || !BO->getType()->isIntegerTy(32))
        continue;
      auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      if (!C)
        continue;
      llvm::Value *Src = BO->getOperand(0);
      unsigned Op = BO->getOpcode();
      if (Op == llvm::Instruction::Mul && !C->isNegative()) {
        uint32_t cv = static_cast<uint32_t>(C->getZExtValue());
        if (cv > 0) {
          unsigned ctz_c = llvm::countTrailingZeros(cv);
          uint32_t skz = kz.lookup(Src);
          uint32_t unk = ~skz;
          unsigned src_tz = (unk == 0) ? 32U : llvm::countTrailingZeros(unk);
          unsigned tot_tz = std::min(32U, ctz_c + src_tz);
          kz[BO] = (tot_tz < 32U) ? ((1U << tot_tz) - 1U) : 0xFFFFFFFFU;
          ko[BO] = 0U;
        }
        continue;
      }
      if (Op == llvm::Instruction::LShr && !C->isNegative()) {
        uint32_t lk = static_cast<uint32_t>(C->getZExtValue());
        lshr_map[BO] = {Src, lk};
        if (lk < 32U) {
          uint32_t top = (lk == 0) ? 0U : (((1U << lk) - 1U) << (32U - lk));
          kz[BO] = (kz.lookup(Src) >> lk) | top;
          ko[BO] = ko.lookup(Src) >> lk;
        }
        continue;
      }
      if (Op == llvm::Instruction::Add && !C->isNegative()) {
        uint32_t ac = static_cast<uint32_t>(C->getZExtValue());
        add_const[BO] = {Src, ac};
        add_emitted[{Src, ac}] = BO;
        uint32_t skz = kz.lookup(Src), sko = ko.lookup(Src);
        uint32_t inv = ~(skz | sko);
        unsigned known_low = (inv == 0) ? 32U : llvm::countTrailingZeros(inv);
        if (known_low > 0) {
          uint32_t lmask = (known_low < 32U) ? ((1U << known_low) - 1U) : 0xFFFFFFFFU;
          uint32_t low_sum = ((sko & lmask) + (ac & lmask)) & lmask;
          ko[BO] = low_sum;
          kz[BO] = (~low_sum) & lmask;
        }
        continue;
      }
      if (Op == llvm::Instruction::Shl && !C->isNegative()) {
        uint32_t sk = static_cast<uint32_t>(C->getZExtValue());
        /* Pattern A: shl(add(lshr(x, sk), C), sk) -> add(x, C << sk) when tz(x) >= sk */
        auto AIt = add_const.find(Src);
        if (AIt != add_const.end() && sk > 0 && sk < 32U) {
          llvm::Value *AIn = AIt->second.first;
          uint32_t AC = AIt->second.second;
          auto LIt = lshr_map.find(AIn);
          if (LIt != lshr_map.end() && LIt->second.second == sk) {
            llvm::Value *OrigX = LIt->second.first;
            uint32_t ox_kz = kz.lookup(OrigX);
            uint32_t lmask = (1U << sk) - 1U;
            if ((ox_kz & lmask) == lmask) {
              uint32_t shifted_c = AC << sk;
              auto EIt = add_emitted.find({OrigX, shifted_c});
              if (EIt != add_emitted.end()) {
                BO->replaceAllUsesWith(EIt->second);
                erase_inst_safe(BO, It, BB);
              } else {
                llvm::IRBuilder<> B(BO);
                llvm::Value *NewAdd = B.CreateAdd(OrigX, llvm::ConstantInt::get(BO->getType(), shifted_c));
                BO->replaceAllUsesWith(NewAdd);
                erase_inst_safe(BO, It, BB);
                add_const[NewAdd] = {OrigX, shifted_c};
                add_emitted[{OrigX, shifted_c}] = NewAdd;
                uint32_t inv = ~ox_kz;
                unsigned ox_tz = (inv == 0) ? 32U : llvm::countTrailingZeros(inv);
                if (ox_tz > 0 && (ox_tz >= 32U || shifted_c < (1U << ox_tz))) {
                  uint32_t lm = (ox_tz < 32U) ? ((1U << ox_tz) - 1U) : 0xFFFFFFFFU;
                  ko[NewAdd] = shifted_c & lm;
                  kz[NewAdd] = (~shifted_c) & lm;
                }
              }
              changed = true;
              continue;
            }
          }
        }
        /* Pattern B: shl(lshr(add(lshr(x, k2), C), k1), k1+k2) -> and(add(x, C<<k2), -(1<<sk)) */
        auto L1It = lshr_map.find(Src);
        if (L1It != lshr_map.end() && sk < 32U) {
          llvm::Value *LIn = L1It->second.first;
          uint32_t k1 = L1It->second.second;
          if (k1 > 0 && sk > k1) {
            uint32_t k2 = sk - k1;
            auto A2It = add_const.find(LIn);
            if (A2It != add_const.end()) {
              llvm::Value *AIn = A2It->second.first;
              uint32_t AC = A2It->second.second;
              auto L2It = lshr_map.find(AIn);
              if (L2It != lshr_map.end() && L2It->second.second == k2) {
                llvm::Value *OrigX = L2It->second.first;
                uint32_t ox_kz = kz.lookup(OrigX);
                uint32_t lmask = (1U << k2) - 1U;
                if ((ox_kz & lmask) == lmask) {
                  uint32_t shifted_c = AC << k2;
                  llvm::Value *AddV = nullptr;
                  auto EIt = add_emitted.find({OrigX, shifted_c});
                  if (EIt != add_emitted.end()) {
                    AddV = EIt->second;
                  } else {
                    llvm::IRBuilder<> B(BO);
                    AddV = B.CreateAdd(OrigX, llvm::ConstantInt::get(BO->getType(), shifted_c));
                    add_emitted[{OrigX, shifted_c}] = AddV;
                  }
                  uint32_t mask_neg = static_cast<uint32_t>(-(1LL << sk));
                  llvm::IRBuilder<> B(BO);
                  llvm::Value *NewAnd = B.CreateAnd(AddV, llvm::ConstantInt::get(BO->getType(), mask_neg));
                  BO->replaceAllUsesWith(NewAnd);
                  erase_inst_safe(BO, It, BB);
                  kz[NewAnd] = (1U << sk) - 1U;
                  ko[NewAnd] = 0U;
                  changed = true;
                  continue;
                }
              }
            }
          }
        }
        if (sk < 32U) {
          kz[BO] = (kz.lookup(Src) << sk) | ((sk == 0) ? 0U : ((1U << sk) - 1U));
          ko[BO] = ko.lookup(Src) << sk;
        }
        continue;
      }
      if (Op == llvm::Instruction::And) {
        int64_t amask_s = C->getSExtValue();
        uint32_t amask_u = static_cast<uint32_t>(C->getZExtValue());
        uint32_t skz = kz.lookup(Src), sko = ko.lookup(Src);
        if ((amask_u & ~(skz | sko)) == 0U) {
          uint32_t const_val = amask_u & sko;
          BO->replaceAllUsesWith(llvm::ConstantInt::get(BO->getType(), const_val));
          erase_inst_safe(BO, It, BB);
          changed = true;
          continue;
        }
        if (((~amask_u) & ~skz) == 0U) {
          uint32_t low_m = ~amask_u;
          auto AIt = add_const.find(Src);
          if (AIt != add_const.end() && amask_s < 0 && low_m > 0 && (low_m & (low_m + 1U)) == 0U) {
            llvm::Value *ABase = AIt->second.first;
            uint32_t ABC = AIt->second.second;
            bool has_earlier_add = false;
            for (llvm::User *U : Src->users()) {
              if (auto *UAdd = llvm::dyn_cast<llvm::BinaryOperator>(U);
                  UAdd && UAdd->getOpcode() == llvm::Instruction::Add &&
                  UAdd->getOperand(0) == Src && UAdd->getParent() == &BB &&
                  UAdd->comesBefore(BO)) {
                has_earlier_add = true;
                break;
              }
            }
            if (has_earlier_add && (low_m & ~kz.lookup(ABase)) == 0U && (ABC & low_m) == 0U) {
              llvm::IRBuilder<> B(BO);
              llvm::Value *DupAdd = B.CreateAdd(ABase, llvm::ConstantInt::get(BO->getType(), ABC));
              BO->replaceAllUsesWith(DupAdd);
              erase_inst_safe(BO, It, BB);
              add_const[DupAdd] = {ABase, ABC};
              kz[DupAdd] = skz;
              ko[DupAdd] = sko;
              changed = true;
              continue;
            }
          }
          BO->replaceAllUsesWith(Src);
          erase_inst_safe(BO, It, BB);
          changed = true;
          continue;
        }
        kz[BO] = skz | (~amask_u);
        ko[BO] = sko & amask_u;
        continue;
      }
    }
  }
  return changed;
}


/* Pass 3b (Batch 8B): InstCombinerImpl::TryToSinkInstruction for single-pred successor blocks. */
struct SinkUserSnap {
  llvm::BasicBlock *BB;
  int local_idx;
  int global_idx;
  bool is_bitcast;
  llvm::Instruction *orig_ptr;
  llvm::WeakTrackingVH user_vh;
};

struct SinkSnapshot {
  llvm::DenseMap<llvm::Instruction *, int> orig_pos;
  llvm::DenseMap<llvm::BasicBlock *, int> orig_blk_len;
  llvm::DenseMap<llvm::Instruction *, llvm::SmallVector<SinkUserSnap, 4>> orig_users;
  llvm::DenseMap<llvm::Instruction *, llvm::Value *> orig_bc_src;

  void capture(llvm::Function &F) {
    orig_pos.clear();
    orig_blk_len.clear();
    orig_users.clear();
    orig_bc_src.clear();
    int gi = 0;
    for (auto &BB : F) {
      int li = 0;
      for (auto &I : BB) {
        orig_pos[&I] = li;
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I))
          orig_bc_src[&I] = BC->getOperand(0);
        llvm::SmallPtrSet<llvm::Instruction *, 8> seen_ops;
        for (llvm::Value *Op : I.operands()) {
          if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(Op)) {
            if (seen_ops.insert(OpI).second) {
              orig_users[OpI].push_back({&BB, li, gi, llvm::isa<llvm::BitCastInst>(&I), &I, llvm::WeakTrackingVH(&I)});
            }
          }
        }
        ++li;
        ++gi;
      }
      orig_blk_len[&BB] = li;
    }
  }

  void compute_release_pos(llvm::Function &F,
                           llvm::DenseMap<llvm::Instruction *, int> &release_pos,
                           const MaliICLineageMap *lineage = nullptr) const {
    release_pos.clear();
    for (auto &BB : F) {
      for (auto &I : BB) {
        llvm::SmallVector<llvm::Instruction *, 4> keys;
        keys.push_back(&I);
        if (lineage) {
          auto LIt = lineage->find(&I);
          if (LIt != lineage->end()) {
            for (llvm::Instruction *Anc : LIt->second)
              keys.push_back(Anc);
          }
        }
        bool has_multi_orig = false;
        for (llvm::Instruction *K : keys) {
          auto OIt = orig_users.find(K);
          if (OIt != orig_users.end() && OIt->second.size() >= 2) {
            has_multi_orig = true;
            break;
          }
        }
        if (!has_multi_orig)
          continue;
        llvm::SmallPtrSet<llvm::Instruction *, 4> cur_users;
        for (llvm::User *U : I.users()) {
          if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U))
            cur_users.insert(UI);
        }
        if (cur_users.size() != 1)
          continue;
        int max_drop = -1;
        int ob_len = orig_blk_len.lookup(&BB);
        for (llvm::Instruction *K : keys) {
          auto OIt = orig_users.find(K);
          if (OIt == orig_users.end() || OIt->second.size() < 2)
            continue;
          for (const auto &Snap : OIt->second) {
            bool is_self_anc = false;
            for (llvm::Instruction *AK : keys) {
              if (AK == Snap.orig_ptr) {
                is_self_anc = true;
                break;
              }
            }
            if (is_self_anc)
              continue;
            llvm::Instruction *U = llvm::dyn_cast_or_null<llvm::Instruction>(Snap.user_vh);
            bool dropped = false;
            if (!U || U->getParent() == nullptr) {
              dropped = true;
            } else {
              bool still_uses = false;
              for (llvm::Value *Op : U->operands()) {
                if (Op == &I || Op == K) {
                  still_uses = true;
                  break;
                }
              }
              if (!still_uses)
                dropped = true;
            }
            if (!dropped)
              continue;
            llvm::BasicBlock *drop_bb = Snap.BB;
            int drop_li = Snap.local_idx;
            int drop_gi = Snap.global_idx;
            if ((!U || U->getParent() == nullptr) && Snap.is_bitcast) {
              auto BIt = orig_users.find(Snap.orig_ptr);
              if (BIt != orig_users.end() && !BIt->second.empty()) {
                const SinkUserSnap *last_u = &BIt->second[0];
                for (const auto &BU : BIt->second) {
                  if (BU.global_idx > last_u->global_idx)
                    last_u = &BU;
                }
                if (last_u->BB == &BB || Snap.BB != &BB) {
                  drop_bb = last_u->BB;
                  drop_li = last_u->local_idx;
                  drop_gi = last_u->global_idx;
                }
              }
            }
            if (drop_bb == &BB) {
              max_drop = std::max(max_drop, drop_li);
            } else {
              max_drop = std::max(max_drop, ob_len + 10000 + drop_gi);
            }
          }
        }
        int base_pos = orig_pos.lookup(&I);
        if (!orig_pos.count(&I) && lineage) {
          auto LIt = lineage->find(&I);
          if (LIt != lineage->end()) {
            for (llvm::Instruction *Anc : LIt->second) {
              auto PIt = orig_pos.find(Anc);
              if (PIt != orig_pos.end()) {
                base_pos = PIt->second;
                break;
              }
            }
          }
        }
        if (max_drop > base_pos)
          release_pos[&I] = max_drop;
      }
    }
  }
};

static bool is_sinkable_pure_opcode(unsigned Op) {
  switch (Op) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::Mul:
    case llvm::Instruction::Shl:
    case llvm::Instruction::LShr:
    case llvm::Instruction::AShr:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::ZExt:
    case llvm::Instruction::SExt:
    case llvm::Instruction::Trunc:
    case llvm::Instruction::FPExt:
    case llvm::Instruction::FPTrunc:
    case llvm::Instruction::BitCast:
    case llvm::Instruction::GetElementPtr:
    case llvm::Instruction::Select:
    case llvm::Instruction::FMul:
    case llvm::Instruction::FAdd:
    case llvm::Instruction::FSub:
    case llvm::Instruction::FNeg:
    case llvm::Instruction::FCmp:
    case llvm::Instruction::ICmp:
    case llvm::Instruction::ExtractElement:
      return true;
    default:
      return false;
  }
}

static bool is_sinkable_call_name(llvm::StringRef Name) {
  if (Name.startswith("llvm.bifrost.texture.conv."))
    return false;
  static const llvm::StringRef kPrefixes[] = {
    "llvm.bifrost.ld.attr.",
    "llvm.bifrost.ld.var.",
    "llvm.bifrost.get.attribute.index",
    "llvm.bifrost.get.workgroup.id",
    "llvm.bifrost.get.buffer.of",
    "llvm.bifrost.ld.uniform.",
    "llvm.bifrost.get.uniform.buffer.offset.",
    "llvm.bifrost.default.uniform.buffer",
    "llvm.fabs.",
    "llvm.fma.",
    "llvm.maxnum.",
    "llvm.minnum.",
    "llvm.maximum.",
    "llvm.minimum.",
    "llvm.floor.",
    "llvm.trunc.",
    "llvm.bifrost.recip.fast.",
    "llvm.bifrost.sqrt.fast.",
    "llvm.bifrost.rsqrt.fast.",
    "llvm.bifrost.log2.fast.",
    "llvm.bifrost.exp2.fast.",
    "llvm.bifrost.sitofp.te.",
    "llvm.bifrost.uitofp.te.",
    "llvm.bifrost.isnan.",
    "llvm.bifrost.texture.",
    "llvm.abs.",
    "llvm.bifrost.cos.gles.",
    "llvm.bifrost.sin.gles.",
  };
  for (llvm::StringRef P : kPrefixes) {
    if (Name.startswith(P))
      return true;
  }
  return false;
}

static bool sink_single_bb_uses_native(llvm::Function &F,
                                       const SinkSnapshot *Snap,
                                       const llvm::SmallPtrSetImpl<llvm::Instruction *> *cross_bb_une = nullptr,
                                       const MaliICLineageMap *lineage = nullptr) {
  if (F.size() <= 1)
    return false;

  llvm::DenseMap<llvm::Instruction *, int> release_pos;
  if (Snap)
    Snap->compute_release_pos(F, release_pos, lineage);

  auto eff_pos_of = [&](llvm::Instruction *I, int cur_li) -> int {
    int base = cur_li;
    if (Snap) {
      auto OIt = Snap->orig_pos.find(I);
      if (OIt != Snap->orig_pos.end()) {
        base = OIt->second;
      } else {
        bool found_anc = false;
        if (lineage) {
          auto LIt = lineage->find(I);
          if (LIt != lineage->end()) {
            for (llvm::Instruction *Anc : LIt->second) {
              auto AIt = Snap->orig_pos.find(Anc);
              if (AIt != Snap->orig_pos.end()) {
                base = AIt->second;
                found_anc = true;
                break;
              }
            }
          }
        }
        if (!found_anc)
        // Newly created instruction (e.g. from (g) or (h) replacing an erased inst):
        // map it into Snap->orig_pos coordinates using its nearest surviving predecessor.
        for (llvm::Instruction *P = I->getPrevNode(); P; P = P->getPrevNode()) {
          auto PIt = Snap->orig_pos.find(P);
          if (PIt != Snap->orig_pos.end()) {
            base = PIt->second;
            break;
          }
        }
      }
    }
    auto RIt = release_pos.find(I);
    if (RIt != release_pos.end() && RIt->second > base)
      return RIt->second;
    return base;
  };

  auto get_single_sink_target = [&](llvm::Instruction *I, bool &phi_used,
                                    unsigned &distinct_users) -> llvm::BasicBlock * {
    phi_used = false;
    distinct_users = 0;
    if (I->use_empty() || llvm::isa<llvm::PHINode>(I) || I->isTerminator())
      return nullptr;
    llvm::BasicBlock *OnlyBB = nullptr;
    llvm::SmallPtrSet<llvm::Instruction *, 4> seen_users;
    for (llvm::Use &U : I->uses()) {
      auto *UI = llvm::dyn_cast<llvm::Instruction>(U.getUser());
      if (!UI)
        return nullptr;
      seen_users.insert(UI);
      llvm::BasicBlock *UBB = nullptr;
      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(UI)) {
        UBB = PN->getIncomingBlock(U);
        phi_used = true;
      } else {
        UBB = UI->getParent();
      }
      if (!OnlyBB)
        OnlyBB = UBB;
      else if (OnlyBB != UBB)
        return nullptr;
    }
    distinct_users = static_cast<unsigned>(seen_users.size());
    if (!OnlyBB || OnlyBB == I->getParent())
      return nullptr;
    if (OnlyBB->getSinglePredecessor() != I->getParent())
      return nullptr;
    return OnlyBB;
  };

  auto try_sink_inst = [&](llvm::Instruction *I,
                           llvm::SmallVectorImpl<llvm::Instruction *> &ops_out) -> llvm::BasicBlock * {
    bool phi_used = false;
    unsigned distinct_users = 0;
    llvm::BasicBlock *TgtBB = get_single_sink_target(I, phi_used, distinct_users);
    if (!TgtBB)
      return nullptr;

    bool bc_non_sel = false;
    if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(I);
        BC && BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) {
      if (auto *SrcBO = llvm::dyn_cast<llvm::BinaryOperator>(BC->getOperand(0))) {
        unsigned SOp = SrcBO->getOpcode();
        if (SOp == llvm::Instruction::Add || SOp == llvm::Instruction::Mul ||
            SOp == llvm::Instruction::Xor || SOp == llvm::Instruction::Or ||
            SOp == llvm::Instruction::And ||
            (SOp == llvm::Instruction::Sub && !SrcBO->hasNoSignedWrap())) {
          bc_non_sel = true;
        }
      }
    }

    bool is_pure = (is_sinkable_pure_opcode(I->getOpcode()) &&
                   (distinct_users == 1 || bc_non_sel)) ||
                   (cross_bb_une && cross_bb_une->count(I));
    bool is_pure_call = false;
    bool is_tex_call = false;
    if (auto *CI = llvm::dyn_cast<llvm::CallInst>(I)) {
      if (distinct_users == 1) {
        if (llvm::Function *Callee = CI->getCalledFunction()) {
          llvm::StringRef Name = Callee->getName();
          if (is_sinkable_call_name(Name)) {
            is_pure_call = true;
            is_tex_call = Name.startswith("llvm.bifrost.texture.");
          }
        }
      }
    }
    bool is_load = llvm::isa<llvm::LoadInst>(I) && !phi_used && distinct_users == 1;
    if (!(is_pure || is_load || is_pure_call))
      return nullptr;

    if (is_load) {
      for (auto It = std::next(I->getIterator()), End = I->getParent()->end(); It != End; ++It) {
        if (llvm::isa<llvm::StoreInst>(&*It))
          return nullptr;
        if (auto *LCI = llvm::dyn_cast<llvm::CallInst>(&*It); LCI && LCI->getType()->isVoidTy())
          return nullptr;
      }
    } else if (is_tex_call) {
      for (auto It = std::next(I->getIterator()), End = I->getParent()->end(); It != End; ++It) {
        if (llvm::isa<llvm::StoreInst>(&*It))
          return nullptr;
        if (auto *LCI = llvm::dyn_cast<llvm::CallInst>(&*It); LCI && LCI->getType()->isVoidTy()) {
          llvm::Function *LC = LCI->getCalledFunction();
          if (!LC || !LC->getName().startswith("llvm.bifrost.st.cvt."))
            return nullptr;
        }
      }
    }

    ops_out.clear();
    for (llvm::Value *Op : I->operands()) {
      if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(Op))
        ops_out.push_back(OpI);
    }
    I->moveBefore(&*TgtBB->getFirstInsertionPt());
    return TgtBB;
  };

  bool changed = false;
  llvm::SmallVector<std::pair<llvm::Instruction *, int>, 16> pending_stack;
  llvm::SmallPtrSet<llvm::BasicBlock *, 8> sank_bc_tgts;
  llvm::SmallVector<llvm::Instruction *, 8> ops;

  while (true) {
    bool sank_any = false;
    while (!pending_stack.empty()) {
      auto [Cand, cur_ep] = pending_stack.pop_back_val();
      if (!Cand || !Cand->getParent())
        continue;
      int cand_li = 0;
      for (auto &Inst : *Cand->getParent()) {
        if (&Inst == Cand)
          break;
        ++cand_li;
      }
      int cand_ep = eff_pos_of(Cand, cand_li);
      bool cand_is_fneg = (Cand->getOpcode() == llvm::Instruction::FNeg);
      if (!release_pos.empty() && release_pos.count(Cand) && cand_ep > cur_ep && !cand_is_fneg)
        continue;
      if (try_sink_inst(Cand, ops)) {
        for (llvm::Instruction *OpI : ops)
          pending_stack.push_back({OpI, cur_ep});
        sank_any = true;
        changed = true;
        break;
      }
    }
    if (!sank_any) {
      for (int allow_xblk = 0; allow_xblk < 2 && !sank_any; ++allow_xblk) {
        for (auto &BB : F) {
          if (sank_any)
            break;
          llvm::SmallVector<std::pair<llvm::Instruction *, int>, 32> insts;
          int li = 0;
          for (auto &I : BB)
            insts.push_back({&I, li++});
          if (!release_pos.empty()) {
            std::stable_sort(insts.begin(), insts.end(), [&](const auto &A, const auto &B) {
              int epa = eff_pos_of(A.first, A.second);
              int epb = eff_pos_of(B.first, B.second);
              if (epa != epb) return epa < epb;
              int ra = release_pos.count(A.first) ? 1 : 0;
              int rb = release_pos.count(B.first) ? 1 : 0;
              if (ra != rb) return ra < rb;
              return A.second < B.second;
            });
          }
          for (auto &[I, cur_li] : insts) {
            int ep_li = eff_pos_of(I, cur_li);
            auto RIt = release_pos.find(I);
            bool is_xblk_rel = (RIt != release_pos.end() && RIt->second >= 10000);
            if (is_xblk_rel && !allow_xblk)
              continue;
            bool dummy_phi = false;
            unsigned dummy_u = 0;
            llvm::BasicBlock *CandTgt = get_single_sink_target(I, dummy_phi, dummy_u);
            if (is_xblk_rel && CandTgt && sank_bc_tgts.count(CandTgt))
              continue;
            bool is_bc = llvm::isa<llvm::BitCastInst>(I);
            llvm::BasicBlock *TgtBB = try_sink_inst(I, ops);
            if (TgtBB) {
              if (is_bc)
                sank_bc_tgts.insert(TgtBB);
              for (llvm::Instruction *OpI : ops)
                pending_stack.push_back({OpI, ep_li});
              sank_any = true;
              changed = true;
              break;
            }
          }
        }
      }
    }
    if (!sank_any)
      break;
  }
  return changed;
}


static bool fold_pre_sink_xor_br_sel(llvm::Function &F) {
  bool changed = false;
  auto is_blocked_icmp = [](llvm::Value *V) -> bool {
    auto *IC = llvm::dyn_cast<llvm::ICmpInst>(V);
    if (!IC) return false;
    if (IC->hasOneUse()) return true;
    auto P = IC->getPredicate();
    return P == llvm::ICmpInst::ICMP_NE || P == llvm::ICmpInst::ICMP_SLE ||
           P == llvm::ICmpInst::ICMP_SGE || P == llvm::ICmpInst::ICMP_ULE ||
           P == llvm::ICmpInst::ICMP_UGE;
  };
  auto is_blocked_dm = [](llvm::Value *V) -> bool {
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
    return BO && BO->getType()->isIntegerTy(1) && BO->hasOneUse() &&
           (BO->getOpcode() == llvm::Instruction::And || BO->getOpcode() == llvm::Instruction::Or);
  };
  auto is_blocked_fc_olt = [](llvm::Value *V) -> bool {
    auto *FC = llvm::dyn_cast<llvm::FCmpInst>(V);
    return FC && FC->getPredicate() == llvm::FCmpInst::FCMP_OLT &&
           FC->getOperand(0)->getType()->isFloatTy() && FC->getFastMathFlags().noSignedZeros();
  };
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(&I); Br && Br->isConditional()) {
        auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(Br->getCondition());
        if (Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->getType()->isIntegerTy(1)) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1)); C && C->isOne()) {
            llvm::Value *XS = Xor->getOperand(0);
            if (!is_blocked_icmp(XS) && !is_blocked_dm(XS)) {
              Br->setCondition(XS);
              Br->swapSuccessors();
              changed = true;
            }
          }
        }
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(SI->getCondition());
        if (Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->getType()->isIntegerTy(1)) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1)); C && C->isOne()) {
            llvm::Value *XS = Xor->getOperand(0);
            if (!is_blocked_icmp(XS) && !is_blocked_dm(XS) && !is_blocked_fc_olt(XS)) {
              SI->setCondition(XS);
              SI->swapValues();
              changed = true;
            }
          }
        }
      }
    }
  }
  return changed;
}

static bool sweep_trivially_dead_native(llvm::Function &F) {
  bool any = false, dce_ch = true;
  while (dce_ch) {
    dce_ch = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction &DI = *It++;
        if (llvm::isInstructionTriviallyDead(&DI)) {
          DI.eraseFromParent();
          dce_ch = true;
          any = true;
        }
      }
    }
  }
  return any;
}

static bool run_mali_ic_mid_step(llvm::Function &F, bool allow_bc_commute,
                                 const SinkSnapshot *snap,
                                 const MaliICLineageMap *lineage = nullptr) {
  bool any_changed = false;
  any_changed |= fold_icmp_and_pow2_eq_to_ne_h(F);
  any_changed |= canonicalize_comm_and_complexity_h(F, allow_bc_commute);
  any_changed |= fold_bitcast_zext_fcmp_fp_identities_h(F);
  any_changed |= fold_select_and_fmul_into_select_h(F);
  any_changed |= fold_known_bits_shl_add_and_h(F);
  llvm::SmallPtrSet<llvm::Instruction *, 8> cross_bb_une_set;
  any_changed |= fold_xor_not_cmp_and_demorgan(
      F, /*allow_cross_bb_sink=*/false, /*do_demorgan=*/false,
      /*fcmp_only=*/true, &cross_bb_une_set);
  any_changed |= fold_pre_sink_xor_br_sel(F);
  any_changed |= sweep_trivially_dead_native(F);
  if (sink_single_bb_uses_native(F, snap, &cross_bb_une_set, lineage)) {
    any_changed = true;
    any_changed |= fold_select_and_fmul_into_select_h(F, /*dom_only=*/true);
  }
  return any_changed;
}

static bool run_mali_ic_native_body(llvm::Function &F, llvm::DominatorTree &DT, bool after_pilot) {
  const llvm::DataLayout &DL = F.getParent()->getDataLayout();
  llvm::SimplifyQuery SQ(DL, /*TLI=*/nullptr, &DT);
  bool any_changed = false;
  llvm::SmallPtrSet<llvm::SelectInst *, 8> post_requeued_sels;
  llvm::SmallPtrSet<llvm::Instruction *, 8> cross_bb_une_set;

  for (int iter = 0; iter < 6; ++iter) {
    bool c = false;
    c |= fold_phi_arg_bitcast(F, DL);
    c |= canonicalize_sub_const_to_add(F);
    c |= fold_icmp_select_sext_const(F);
    c |= fold_select_of_sext_i1(F);
    c |= fold_or_of_disjoint_selects(F);
    c |= fold_binop_of_two_phis(F, DL);
    c |= fold_sub_and_neg_mul(F);
    c |= fold_phi_arg_const_binop(F);
    c |= fold_pow2_mul_and_add_and_nsw(F, DL);
    c |= fold_lshr_of_shl_nuw(F);
    c |= fold_nested_zext(F);
    c |= combine_load_to_new_type(F);
    c |= fold_fneg_select_and_hoist_bifrost_extracts(F, /*do_fneg_select=*/true);
    c |= fold_fneg_fadd_fsub_and_select_bool(F);
    c |= fold_shuf_and_shift_reassoc(F, DL);
    c |= fold_shuf4_and_broadcast_hoist(F);
    c |= fold_gep_bitcast_and_narrow_load(F);
    c |= fold_add_nuw_nsw_and_minmax(F);
    c |= fold_freely_invert_icmp_with_dead_not(F);
    c |= narrow_shl_zext_i32_to_i64(F);
    c |= fold_bifrost_fptoi_and_shl_lshr_tz(F);
    c |= fold_icmp_and_pow2_eq_to_ne_h(F);
    c |= canonicalize_comm_and_complexity_h(F, /*allow_bc_commute=*/false);
    c |= fold_bitcast_zext_fcmp_fp_identities_h(F);
    c |= fold_select_and_fmul_into_select_h(F);
    c |= fold_known_bits_shl_add_and_h(F);
    c |= fold_fneg_fmul_and_insertelement_idx(F);
    c |= fold_xor_not_cmp_and_demorgan(F, /*allow_cross_bb_sink=*/false, /*do_demorgan=*/true, /*fcmp_only=*/false, &cross_bb_une_set);
    c |= fold_select_icmp_pow2_and_bit(F);
    c |= fold_and_shift_sub_select_abs_mul_c2(F);
    c |= infer_known_bits_shl_add_nsw_nuw(F);
    c |= fold_abs_shl31_ashr31_and_sext_i1(F);
    c |= fold_select_br_and_bit_tests_h2(F, /*do_br_sel_not=*/true);
    c |= canonicalize_icmp_predicate_const(F);
    c |= fold_icmp_shr_constant(F);
    c |= fold_demorgans_laws_h3(F);
    c |= fold_select_binop_op_op(F);
    c |= sweep_trivially_dead_native(F);
    if (sink_single_bb_uses_native(F, nullptr, &cross_bb_une_set)) {
      c = true;
      c |= fold_select_and_fmul_into_select_h(F, /*dom_only=*/true);
    }
    c |= sink_not_into_other_hand_of_and_br(F);
    c |= fold_icmp_select_abs_fcmp_and_br(F, /*do_br_canon=*/true);
    c |= fold_small_int_select_and_or_icmps(F);
    c |= fold_zext_i1_mul_shl_and_nested_select(F);
    /* InstCombinerImpl::visitTrunc: trunc (sext i1 X to iN) to iM -> sext i1 X to iM */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *TI = llvm::dyn_cast<llvm::TruncInst>(&*It++);
        if (!TI)
          continue;
        auto *SI = llvm::dyn_cast<llvm::SExtInst>(TI->getOperand(0));
        if (SI && SI->getSrcTy()->isIntegerTy(1) &&
            TI->getDestTy()->getIntegerBitWidth() > 1) {
          llvm::IRBuilder<> B(TI);
          llvm::Value *NewSExt = B.CreateSExt(SI->getOperand(0), TI->getDestTy());
          TI->replaceAllUsesWith(NewSExt);
          TI->eraseFromParent();
          c = true;
        }
      }
    }
    c |= fold_multiuse_pow2_sext_abs(F);
    /* InstCombinerImpl::visitSub: sub C, (llvm.abs.i32(ashr _, 31, false)) -> sub nsw
     * since ashr(_, 31) is in {-1, 0} and abs is in {0, 1}, so C - abs cannot signed-overflow
     * when C != INT_MIN. */
    for (auto &BB : F) {
      for (auto &Inst : BB) {
        auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(&Inst);
        if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub || Sub->hasNoSignedWrap())
          continue;
        auto *LC = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
        auto *CI = llvm::dyn_cast<llvm::CallInst>(Sub->getOperand(1));
        if (!LC || !CI || CI->getIntrinsicID() != llvm::Intrinsic::abs)
          continue;
        if (LC->isMinValue(/*isSigned=*/true))
          continue;
        bool is_m1_0 = false;
        if (auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(CI->getArgOperand(0));
            AShr && AShr->getOpcode() == llvm::Instruction::AShr) {
          auto *ShAmt = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
          if (ShAmt && ShAmt->getZExtValue() == Sub->getType()->getIntegerBitWidth() - 1)
            is_m1_0 = true;
        } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(CI->getArgOperand(0));
                   SE && SE->getSrcTy()->isIntegerTy(1)) {
          is_m1_0 = true;
        } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(CI->getArgOperand(0))) {
          auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (TC && FC && ((TC->isAllOnesValue() && FC->isZero()) ||
                           (FC->isAllOnesValue() && TC->isZero())))
            is_m1_0 = true;
        }
        if (is_m1_0) {
          Sub->setHasNoSignedWrap(true);
          c = true;
        }
      }
    }
    c |= fold_trunc_bitcast_v2f16_shuffle(F);
    c |= fold_shr_of_redundant_and(F);
    c |= fold_ashr_exact_and_shl_zext_lshr(F, DL);
    c |= fold_lshr_of_shl_select_consts(F);
    c |= fold_trunc_narrow_binop(F);
    c |= fold_and_signmask_ashr_to_select(F);
    c |= fold_zext16_and_shift_identities(F);
    c |= canonicalize_vec_index_i64(F);
    c |= fold_fmul_select_one_zero_post(F);
    c |= fold_zext_and1_and_or_icmps(F);
    c |= simplify_complementary_selects(F);
    while (simplify_constant_phi_cycles(F)) c = true;
    if (fold_select_bitcast_op_op(F, &post_requeued_sels)) {
      c = true;
      c |= fold_zext_i1_mul_shl_and_nested_select(F);
    }
    c |= fold_select_multiuse_bitcast_op_op(F);
    c |= fold_select_value_equivalence_1hop(F);
    c |= simplify_bool_identities(F);
    c |= fold_dom_branch_selects(F, /*skip_binop_bc_arms=*/false, &post_requeued_sels);
    c |= fold_select_under_same_cond(F);
    c |= fold_select_value_equiv_binop(F);
    c |= fold_binop_into_select(F, SQ);
    c |= fold_fptrunc_fpext_into_select(F, /*do_trunc=*/true, /*do_ext=*/false);
    c |= fold_select_of_select_native(F);
    /* Match LLVM 15 bitcast-of-select TrueVal-before-FalseVal materialization:
     * when `select C, ST, SF` has single-use ConstantFP SelectInst arms in the
     * same BB and SF precedes ST, move ST then SF right before SI (`e3dc2b11` + HSV). */
    for (auto &BB : F) {
      for (auto &Inst : BB) {
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(&Inst);
        if (!SI || !SI->getType()->isFloatingPointTy())
          continue;
        auto *ST = llvm::dyn_cast<llvm::SelectInst>(SI->getTrueValue());
        auto *SF = llvm::dyn_cast<llvm::SelectInst>(SI->getFalseValue());
        if (ST && SF && ST != SF && ST->hasOneUse() && SF->hasOneUse() &&
            ST->getParent() == &BB && SF->getParent() == &BB &&
            llvm::isa<llvm::ConstantFP>(ST->getTrueValue()) &&
            llvm::isa<llvm::ConstantFP>(ST->getFalseValue()) &&
            llvm::isa<llvm::ConstantFP>(SF->getTrueValue()) &&
            llvm::isa<llvm::ConstantFP>(SF->getFalseValue()) &&
            SF->comesBefore(ST)) {
          ST->moveBefore(SI);
          SF->moveBefore(SI);
          c = true;
        }
      }
    }
    c |= fold_fptrunc_fpext_into_select(F, /*do_trunc=*/false, /*do_ext=*/true);
    if (after_pilot)
      c |= fold_select_fpext_const(F);
    c |= fold_icmp_select_const_and_not_sext(F);
    c |= fold_arm_guarded_binop_select(F);
    c |= fold_bool_and_sext_select_chains(F);
    c |= reassociate_const_or(F);
    c |= fold_fneg_fmul_fcmp(F);
    c |= fold_bool_select_and_demorgan(F);
    /* InstCombinerImpl::foldICmpShlConstant:
     * icmp ult/uge (shl iN X, C), SignBit  (and slt/sge ..., 0)
     * -> icmp eq/ne (and iN X, (1 << (N - 1 - C))), 0 */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
        if (!IC)
          continue;
        auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
        auto *CmpC = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
        if (!Shl || Shl->getOpcode() != llvm::Instruction::Shl || !Shl->hasOneUse() || !CmpC)
          continue;
        auto *ShAmtC = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
        if (!ShAmtC)
          continue;
        unsigned BW = Shl->getType()->getIntegerBitWidth();
        if (BW < 2 || BW > 64)
          continue;
        uint64_t ShAmt = ShAmtC->getZExtValue();
        if (ShAmt == 0 || ShAmt >= BW)
          continue;
        auto Pred = IC->getPredicate();
        llvm::APInt SignBit = llvm::APInt::getSignMask(BW);
        bool is_eq = false;
        bool matched = false;
        if (Pred == llvm::ICmpInst::ICMP_ULT && CmpC->getValue() == SignBit) {
          matched = true;
          is_eq = true;
        } else if (Pred == llvm::ICmpInst::ICMP_UGE && CmpC->getValue() == SignBit) {
          matched = true;
          is_eq = false;
        } else if (Pred == llvm::ICmpInst::ICMP_SGE && CmpC->isZero()) {
          matched = true;
          is_eq = true;
        } else if (Pred == llvm::ICmpInst::ICMP_SLT && CmpC->isZero()) {
          matched = true;
          is_eq = false;
        }
        if (!matched)
          continue;
        llvm::APInt Mask(BW, 1ULL << (BW - 1 - ShAmt));
        llvm::IRBuilder<> B(IC);
        llvm::Value *Masked = B.CreateAnd(Shl->getOperand(0), llvm::ConstantInt::get(Shl->getType(), Mask));
        llvm::Value *Zero = llvm::ConstantInt::get(Shl->getType(), 0);
        llvm::Value *NewIC = is_eq ? B.CreateICmpEQ(Masked, Zero) : B.CreateICmpNE(Masked, Zero);
        IC->replaceAllUsesWith(NewIC);
        IC->eraseFromParent();
        if (Shl->use_empty())
          Shl->eraseFromParent();
        c = true;
      }
    }
    /* InstCombinerImpl::foldOrOfFCmps / foldAndOfFCmps:
     * or/and (fcmp p1 X, Y), (fcmp p2 X, Y) -> fcmp (p1 |/& p2) X, Y */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
        if (!BO || (BO->getOpcode() != llvm::Instruction::Or &&
                    BO->getOpcode() != llvm::Instruction::And))
          continue;
        auto *FC0 = llvm::dyn_cast<llvm::FCmpInst>(BO->getOperand(0));
        auto *FC1 = llvm::dyn_cast<llvm::FCmpInst>(BO->getOperand(1));
        if (!FC0 || !FC1)
          continue;
        if (!FC0->hasOneUse() && !FC1->hasOneUse())
          continue;
        llvm::Value *X0 = FC0->getOperand(0), *Y0 = FC0->getOperand(1);
        llvm::Value *X1 = FC1->getOperand(0), *Y1 = FC1->getOperand(1);
        auto P0 = FC0->getPredicate();
        auto P1 = FC1->getPredicate();
        if (X0 == Y1 && Y0 == X1) {
          P1 = llvm::FCmpInst::getSwappedPredicate(P1);
        } else if (!(X0 == X1 && Y0 == Y1)) {
          continue;
        }
        auto pred_to_mask = [](llvm::CmpInst::Predicate P) -> unsigned {
          switch (P) {
            case llvm::CmpInst::FCMP_FALSE: return 0;
            case llvm::CmpInst::FCMP_OEQ:   return 1;
            case llvm::CmpInst::FCMP_OGT:   return 2;
            case llvm::CmpInst::FCMP_OGE:   return 3;
            case llvm::CmpInst::FCMP_OLT:   return 4;
            case llvm::CmpInst::FCMP_OLE:   return 5;
            case llvm::CmpInst::FCMP_ONE:   return 6;
            case llvm::CmpInst::FCMP_ORD:   return 7;
            case llvm::CmpInst::FCMP_UNO:   return 8;
            case llvm::CmpInst::FCMP_UEQ:   return 9;
            case llvm::CmpInst::FCMP_UGT:   return 10;
            case llvm::CmpInst::FCMP_UGE:   return 11;
            case llvm::CmpInst::FCMP_ULT:   return 12;
            case llvm::CmpInst::FCMP_ULE:   return 13;
            case llvm::CmpInst::FCMP_UNE:   return 14;
            case llvm::CmpInst::FCMP_TRUE:  return 15;
            default: return 16;
          }
        };
        static const llvm::CmpInst::Predicate kMaskToPred[16] = {
          llvm::CmpInst::FCMP_FALSE, llvm::CmpInst::FCMP_OEQ,
          llvm::CmpInst::FCMP_OGT,   llvm::CmpInst::FCMP_OGE,
          llvm::CmpInst::FCMP_OLT,   llvm::CmpInst::FCMP_OLE,
          llvm::CmpInst::FCMP_ONE,   llvm::CmpInst::FCMP_ORD,
          llvm::CmpInst::FCMP_UNO,   llvm::CmpInst::FCMP_UEQ,
          llvm::CmpInst::FCMP_UGT,   llvm::CmpInst::FCMP_UGE,
          llvm::CmpInst::FCMP_ULT,   llvm::CmpInst::FCMP_ULE,
          llvm::CmpInst::FCMP_UNE,   llvm::CmpInst::FCMP_TRUE,
        };
        unsigned M0 = pred_to_mask(P0), M1 = pred_to_mask(P1);
        if (M0 >= 16 || M1 >= 16)
          continue;
        unsigned M = (BO->getOpcode() == llvm::Instruction::Or) ? (M0 | M1) : (M0 & M1);
        llvm::IRBuilder<> B(BO);
        llvm::Value *NewV = nullptr;
        if (M == 0) {
          NewV = llvm::ConstantInt::getFalse(BO->getType());
        } else if (M == 15) {
          NewV = llvm::ConstantInt::getTrue(BO->getType());
        } else {
          NewV = B.CreateFCmp(kMaskToPred[M], X0, Y0);
        }
        BO->replaceAllUsesWith(NewV);
        BO->eraseFromParent();
        if (FC0->use_empty()) FC0->eraseFromParent();
        if (FC1->use_empty()) FC1->eraseFromParent();
        c = true;
      }
    }
    c |= combine_store_of_bitcast(F);
    /* InstCombinerImpl::visitStoreInst / visitLoadInst: getOrEnforceKnownAlignment for vector accesses */
    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (!SI->isSimple()) continue;
          llvm::Type *ValTy = SI->getValueOperand()->getType();
          bool isVec = ValTy->isVectorTy();
          if (!isVec) {
            const llvm::Value *Base = SI->getPointerOperand();
            while (true) {
              if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(Base))
                Base = GEP->getPointerOperand();
              else if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Base))
                Base = BC->getOperand(0);
              else
                break;
            }
            if (!llvm::isa<llvm::AllocaInst>(Base)) continue;
          }
          llvm::MaybeAlign PrefAlign = isVec
              ? llvm::MaybeAlign(DL.getABITypeAlign(ValTy))
              : llvm::MaybeAlign();
          if (PrefAlign && SI->getAlign() >= *PrefAlign) continue;
          llvm::Align KnownAlign = llvm::getOrEnforceKnownAlignment(
              SI->getPointerOperand(), PrefAlign, DL, SI, nullptr, &DT);
          if (KnownAlign > SI->getAlign()) {
            SI->setAlignment(KnownAlign);
            c = true;
          }
        } else if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (!LI->isSimple()) continue;
          llvm::Type *ValTy = LI->getType();
          bool isVec = ValTy->isVectorTy();
          if (!isVec) {
            const llvm::Value *Base = LI->getPointerOperand();
            while (true) {
              if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(Base))
                Base = GEP->getPointerOperand();
              else if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Base))
                Base = BC->getOperand(0);
              else
                break;
            }
            if (!llvm::isa<llvm::AllocaInst>(Base)) continue;
          }
          llvm::MaybeAlign PrefAlign = isVec
              ? llvm::MaybeAlign(DL.getABITypeAlign(ValTy))
              : llvm::MaybeAlign();
          if (PrefAlign && LI->getAlign() >= *PrefAlign) continue;
          llvm::Align KnownAlign = llvm::getOrEnforceKnownAlignment(
              LI->getPointerOperand(), PrefAlign, DL, LI, nullptr, &DT);
          if (KnownAlign > LI->getAlign()) {
            LI->setAlignment(KnownAlign);
            c = true;
          }
        }
      }
    }
    c |= simplify_lshr_xor_known_zero(F);
    c |= fold_fpext_into_phi_const_select(F);
    c |= optimize_and_boolean_fcmp(F);
    c |= fold_fadd_fmul_fneg(F);
    c |= fold_icmp_add_overflow(F);
    c |= fold_icmp_phi_sext_i1(F);
    c |= infer_add_nsw_ashr(F);
    c |= fold_known_bits_umin_shl_and(F, DL);
    c |= optimize_bitcast_from_phi(F);
    c |= fold_select_to_phi(F, DT, /*defer_bc_phi_blocks=*/true, false, &post_requeued_sels);
    c |= fold_dominating_cond_const_phi(F);
    c |= fold_icmp_neg_sext_i1(F);
    c |= fold_icmp_of_const_triangle_phi(F);
    c |= fold_select_of_triangle_phis(F);
    c |= fold_icmp_zext_sext_bool(F);
    /* InstCombinerImpl::visitTrunc: trunc (zext SrcTy X to MidTy) to DstTy */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *TI = llvm::dyn_cast<llvm::TruncInst>(&*It++);
        if (!TI)
          continue;
        auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(TI->getOperand(0));
        if (!ZE || !ZE->getType()->isIntegerTy() || !TI->getType()->isIntegerTy())
          continue;
        unsigned SrcBits = ZE->getSrcTy()->getIntegerBitWidth();
        unsigned DstBits = TI->getType()->getIntegerBitWidth();
        llvm::Value *X = ZE->getOperand(0);
        llvm::IRBuilder<> B(TI);
        llvm::Value *Repl = nullptr;
        if (DstBits == SrcBits) {
          Repl = X;
        } else if (DstBits > SrcBits) {
          Repl = B.CreateZExt(X, TI->getType());
        } else {
          Repl = B.CreateTrunc(X, TI->getType());
        }
        TI->replaceAllUsesWith(Repl);
        TI->eraseFromParent();
        if (ZE->use_empty())
          ZE->eraseFromParent();
        c = true;
      }
    }
    c |= simplify_and_sweep_dead(F, SQ);
    if (!c) {
      if (fold_select_to_phi(F, DT, /*defer_bc_phi_blocks=*/false, false, &post_requeued_sels)) {
        any_changed = true;
        continue;
      }
      if (canonicalize_comm_and_complexity_h(F, /*allow_bc_commute=*/true)) {
        any_changed = true;
        continue;
      }
      break;
    }
    any_changed = true;
  }
  any_changed |= canonicalize_phi_incoming_order(F);
  any_changed |= shrink_demanded_and_masks(F, DL);
  return any_changed;
}

bool run_mali_ic_native(llvm::Function &F, llvm::DominatorTree &DT, bool after_pilot) {
  bool any_changed = false;
  if (run_mali_ic_pre(F))
    any_changed = true;
  for (int iter_idx = 0; iter_idx < 8; ++iter_idx) {
    SinkSnapshot iter_snap;
    MaliICLineageMap lineage;
    if (F.size() > 1)
      iter_snap.capture(F);
    const SinkSnapshot *snap_ptr = (F.size() > 1) ? &iter_snap : nullptr;
    bool ch = run_mali_ic_g_folds(
        F, /*is_first_iter=*/(iter_idx == 0), /*allow_bc_commute=*/false, after_pilot,
        (F.size() > 1) ? &lineage : nullptr);
    if (ch)
      any_changed = true;
    bool mid_ch = run_mali_ic_mid_step(F, /*allow_bc_commute=*/false,
                                       snap_ptr,
                                       (F.size() > 1) ? &lineage : nullptr);
    if (mid_ch)
      any_changed = true;
    if (!ch && !mid_ch)
      break;
  }
  bool native_changed = run_mali_ic_native_body(F, DT, after_pilot);
  if (native_changed) {
    any_changed = true;
    for (int post_iter = 0; post_iter < 6; ++post_iter) {
      bool ch_p = run_mali_ic_g_folds(
          F, /*is_first_iter=*/false, /*allow_bc_commute=*/true, after_pilot);
      if (!ch_p)
        break;
      any_changed = true;
      if (run_mali_ic_native_body(F, DT, after_pilot))
        any_changed = true;
    }
  } else {
    bool ch_p = run_mali_ic_g_folds(
        F, /*is_first_iter=*/false, /*allow_bc_commute=*/true, after_pilot);
    if (ch_p) {
      any_changed = true;
      for (int post_iter = 0; post_iter < 5; ++post_iter) {
        if (run_mali_ic_native_body(F, DT, after_pilot))
          any_changed = true;
        bool ch_p2 = run_mali_ic_g_folds(
            F, /*is_first_iter=*/false, /*allow_bc_commute=*/true, after_pilot);
        if (!ch_p2)
          break;
        any_changed = true;
      }
    }
  }
  return any_changed;
}

}  // namespace pyllvm::newpm
