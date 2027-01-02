/*
 * mali_ic_g_folds.cpp — Native C++17 port of MaliIC (g) v51 InstCombine folds
 * (Phase 4B Batch 9, Checkpoint v294).
 *
 * Covers:
 *   G1: Chained bitcast, bitcast(select), bitcast(phi i32 -> float)
 *   G2: foldIntegerTypedPHI web closure (2c), FoldOpIntoSelect i32->float (2c2),
 *       select i1 A, B, false -> and (2c3)
 *   G3: foldOpIntoPhi(BitCastInst) i32<->float (2d), foldOpIntoPhi(fmul) (2d2),
 *       foldPHIArgOpIntoPHI(BitCastInst) (2e)
 *   G4: visitICmp(zext/sext, 0) + visitBranch(xor) + phi(zext) (2f),
 *       foldOpIntoPhi(xor i1, true) (2f1b), idempotent and/or i1 (2f2),
 *       visitOr(select i1) + foldSelectExtConst + and(sext, 1) (2g)
 *   G5: Nested same-condition select collapse (Pre-2h),
 *       foldSelectOpOp(BitCastInst) + SimplifyPHINode + replaceInInstruction (2h)
 *   G6: foldBinOpIntoSelect(or/shl) & 16-bit pack demanded bits (2i0),
 *       visitFPExt/visitSExt/visitShl/EvaluateInDifferentType/visitTrunc (2i),
 *       generic foldPHIArgOpIntoPHI(BitCastInst) ((h3))
 */

#include "newpm_internal.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Type.h"
#include "llvm/Transforms/Utils/Local.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace pyllvm::newpm {

namespace {

static void erase_inst_g(llvm::Instruction *E,
                         llvm::BasicBlock::iterator &It,
                         llvm::BasicBlock &BB) {
  if (!E || !E->use_empty())
    return;
  if (It != BB.end() && &*It == E)
    ++It;
  E->eraseFromParent();
}

static void sweep_dead_g(llvm::Function &F, bool keep_select = false) {
  bool progress = true;
  while (progress) {
    progress = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction &I = *It++;
        if (keep_select && llvm::isa<llvm::SelectInst>(&I))
          continue;
        if (I.use_empty() && llvm::isInstructionTriviallyDead(&I)) {
          I.eraseFromParent();
          progress = true;
        }
      }
    }
  }
}

static llvm::Constant *i32_const_to_f32(llvm::Value *V, llvm::Type *F32Ty) {
  if (llvm::isa<llvm::PoisonValue>(V))
    return llvm::PoisonValue::get(F32Ty);
  if (llvm::isa<llvm::UndefValue>(V))
    return llvm::UndefValue::get(F32Ty);
  auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V);
  if (!CI || !CI->getType()->isIntegerTy(32))
    return nullptr;
  uint32_t iv = static_cast<uint32_t>(CI->getZExtValue());
  if (iv == 0)
    return llvm::ConstantFP::get(F32Ty, 0.0);
  if (iv == 0x80000000u)
    return llvm::ConstantFP::getZeroValueForNegation(F32Ty);
  if ((iv & 0x7FFFFFFFu) < 0x00800000u)
    return nullptr;  // subnormal
  llvm::APFloat apf(llvm::APFloat::IEEEsingle(), llvm::APInt(32, iv));
  if (apf.isNaN())
    return nullptr;
  return llvm::ConstantFP::get(F32Ty, apf);
}

static llvm::Constant *f32_const_to_i32(llvm::Value *V, llvm::Type *I32Ty) {
  if (llvm::isa<llvm::PoisonValue>(V))
    return llvm::PoisonValue::get(I32Ty);
  if (llvm::isa<llvm::UndefValue>(V))
    return llvm::UndefValue::get(I32Ty);
  auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
  if (!CFP || !CFP->getType()->isFloatTy())
    return nullptr;
  return llvm::ConstantInt::get(I32Ty, CFP->getValueAPF().bitcastToAPInt());
}

static llvm::Constant *half_const_to_f32(llvm::Value *V, llvm::Type *F32Ty) {
  if (llvm::isa<llvm::PoisonValue>(V))
    return llvm::PoisonValue::get(F32Ty);
  if (llvm::isa<llvm::UndefValue>(V))
    return llvm::UndefValue::get(F32Ty);
  auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
  if (!CFP || !CFP->getType()->isHalfTy())
    return nullptr;
  llvm::APFloat apf = CFP->getValueAPF();
  bool loses_info = false;
  apf.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
              &loses_info);
  return llvm::ConstantFP::get(F32Ty, apf);
}

static bool is_pos_zero_f32(llvm::Value *V) {
  auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
  return CFP && CFP->getType()->isFloatTy() && CFP->isZero() && !CFP->isNegative();
}

static bool is_any_zero_f32(llvm::Value *V) {
  auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V);
  return CFP && CFP->getType()->isFloatTy() && CFP->isZero();
}

static llvm::Value *match_xor_not(llvm::Value *V) {
  auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (!BO || BO->getOpcode() != llvm::Instruction::Xor ||
      !BO->getType()->isIntegerTy(1))
    return nullptr;
  if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      C && C->isOne())
    return BO->getOperand(0);
  if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
      C && C->isOne())
    return BO->getOperand(1);
  return nullptr;
}

static bool is_fcmp_olt_nsz_nan(llvm::Value *V, llvm::Value *&LHS,
                                llvm::Value *&RHS) {
  auto *FC = llvm::dyn_cast<llvm::FCmpInst>(V);
  if (!FC || FC->getPredicate() != llvm::CmpInst::FCMP_OLT)
    return false;
  llvm::FastMathFlags FMF = FC->getFastMathFlags();
  if (!FMF.noSignedZeros())
    return false;
  if (!FMF.noNaNs() && !FC->hasMetadata("mali.fmf.malinnan"))
    return false;
  if (!FC->getOperand(0)->getType()->isFloatTy())
    return false;
  LHS = FC->getOperand(0);
  RHS = FC->getOperand(1);
  return true;
}

static bool is_same_ty_icmp_i32(llvm::Value *Cond) {
  auto check = [](llvm::Value *V) -> bool {
    auto *IC = llvm::dyn_cast<llvm::ICmpInst>(V);
    return IC && IC->getOperand(0)->getType()->isIntegerTy(32);
  };
  if (check(Cond))
    return true;
  if (llvm::Value *Inner = match_xor_not(Cond))
    return check(Inner);
  return false;
}

static bool is_fcmp_f32_cond(llvm::Value *Cond) {
  auto *FC = llvm::dyn_cast<llvm::FCmpInst>(Cond);
  return FC && FC->getOperand(0)->getType()->isFloatTy();
}

static bool has_single_user(llvm::Value *V, llvm::User *Expected) {
  bool seen = false;
  for (llvm::User *U : V->users()) {
    if (U != Expected)
      return false;
    seen = true;
  }
  return seen;
}

static bool is_potentially_reachable_limit32(llvm::BasicBlock *StartBB,
                                             llvm::BasicBlock *TargetBB) {
  llvm::SmallVector<llvm::BasicBlock *, 32> WL;
  llvm::SmallPtrSet<llvm::BasicBlock *, 32> Vis;
  WL.push_back(StartBB);
  unsigned rem = 32;
  while (!WL.empty()) {
    llvm::BasicBlock *BB = WL.pop_back_val();
    if (!Vis.insert(BB).second)
      continue;
    if (BB == TargetBB)
      return true;
    if (--rem == 0)
      return true;
    llvm::Instruction *Term = BB->getTerminator();
    if (Term) {
      for (unsigned i = 0; i < Term->getNumSuccessors(); ++i)
        WL.push_back(Term->getSuccessor(i));
    }
  }
  return false;
}

static bool is_uncond_branch_to(llvm::BasicBlock *PredBB,
                                llvm::BasicBlock *TargetBB) {
  auto *Br = llvm::dyn_cast_or_null<llvm::BranchInst>(PredBB->getTerminator());
  return Br && Br->isUnconditional() && Br->getSuccessor(0) == TargetBB;
}

static uint32_t count_trailing_zeros_u32(uint32_t v) {
  if (v == 0)
    return 32;
  return static_cast<uint32_t>(__builtin_ctz(v));
}

/* --------------------------------------------------------------------------
 * G1: Chained bitcast, bitcast(select), bitcast(phi i32 -> float)
 * -------------------------------------------------------------------------- */
static void record_lineage(MaliICLineageMap *lineage, llvm::Instruction *NewI,
                           llvm::Instruction *Old1, llvm::Instruction *Old2 = nullptr) {
  if (!lineage || !NewI)
    return;
  if (Old1) {
    (*lineage)[NewI].push_back(Old1);
    auto It = lineage->find(Old1);
    if (It != lineage->end()) {
      llvm::SmallVector<llvm::Instruction *, 2> copy = It->second;
      for (llvm::Instruction *Anc : copy)
        (*lineage)[NewI].push_back(Anc);
    }
  }
  if (Old2) {
    (*lineage)[NewI].push_back(Old2);
    auto It = lineage->find(Old2);
    if (It != lineage->end()) {
      llvm::SmallVector<llvm::Instruction *, 2> copy = It->second;
      for (llvm::Instruction *Anc : copy)
        (*lineage)[NewI].push_back(Anc);
    }
  }
}

static bool fold_g1_bitcast_chains_and_select_phi(
    llvm::Function &F,
    bool is_first_iter,
    llvm::DenseMap<const llvm::Value *, uint32_t> &orig_def_idx,
    llvm::DenseMap<const llvm::Value *, uint32_t> &freed_by_phi_bc_idx,
    MaliICLineageMap *lineage) {
  bool changed = false;
  llvm::Type *F32Ty = llvm::Type::getFloatTy(F.getContext());
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());

  llvm::DenseMap<const llvm::Value *, unsigned> orig_uses_g1;
  uint32_t ord = 0;
  for (auto &BB : F) {
    for (auto &I : BB) {
      orig_def_idx[&I] = ord++;
      orig_uses_g1[&I] = I.getNumUses();
    }
  }

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
      if (!BC)
        continue;
      llvm::Type *SrcTy = BC->getSrcTy();
      llvm::Type *DstTy = BC->getDestTy();
      llvm::Value *Src = BC->getOperand(0);

      // 1. Chained bitcast: bitcast T2 (bitcast T1 %x to T2) to T3
      if (auto *InnerBC = llvm::dyn_cast<llvm::BitCastInst>(Src);
          InnerBC && InnerBC->getDestTy() == SrcTy) {
        llvm::Value *Orig = InnerBC->getOperand(0);
        if (Orig->getType() == DstTy) {
          BC->replaceAllUsesWith(Orig);
          erase_inst_g(BC, It, BB);
          if (InnerBC->use_empty())
            erase_inst_g(InnerBC, It, BB);
          changed = true;
          continue;
        }
        auto *NewBC = new llvm::BitCastInst(Orig, DstTy, "", BC);
        BC->replaceAllUsesWith(NewBC);
        erase_inst_g(BC, It, BB);
        if (InnerBC->use_empty())
          erase_inst_g(InnerBC, It, BB);
        changed = true;
        continue;
      }

      // 2. bitcast(select(...)) when select is single-use in same BB
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Src);
          SI && SI->hasOneUse() && SI->getParent() == &BB &&
          SI->getType() == SrcTy) {
        llvm::Value *SCond = SI->getCondition();
        llvm::Value *SV1 = SI->getTrueValue();
        llvm::Value *SV2 = SI->getFalseValue();

        auto unbc = [&](llvm::Value *V) -> llvm::Value * {
          if (auto *VBC = llvm::dyn_cast<llvm::BitCastInst>(V);
              VBC && VBC->getDestTy() == SrcTy && VBC->getSrcTy() == DstTy) {
            llvm::Value *Orig = VBC->getOperand(0);
            if (SrcTy->isFloatTy() && DstTy->isIntegerTy(32)) {
              if (auto *OSI = llvm::dyn_cast<llvm::SelectInst>(Orig);
                  OSI && OSI->getType()->isIntegerTy(32)) {
                auto is_1use_f2i = [](llvm::Value *X) {
                  auto *XBC = llvm::dyn_cast<llvm::BitCastInst>(X);
                  return XBC && XBC->getSrcTy()->isFloatTy() && XBC->hasOneUse();
                };
                if (is_1use_f2i(OSI->getTrueValue()) ||
                    is_1use_f2i(OSI->getFalseValue()))
                  return nullptr;
              }
              if (auto *OPN = llvm::dyn_cast<llvm::PHINode>(Orig);
                  OPN && OPN->getType()->isIntegerTy(32) && OPN->hasOneUse()) {
                bool all_conv = true;
                for (unsigned k = 0; k < OPN->getNumIncomingValues(); ++k) {
                  llvm::Value *OV = OPN->getIncomingValue(k);
                  auto *OBC = llvm::dyn_cast<llvm::BitCastInst>(OV);
                  if (OBC && OBC->getSrcTy()->isFloatTy() &&
                      OBC->getDestTy()->isIntegerTy(32))
                    continue;
                  if (i32_const_to_f32(OV, F32Ty) != nullptr)
                    continue;
                  all_conv = false;
                  break;
                }
                if (all_conv)
                  return nullptr;
              }
            }
            return Orig;
          }
          if (llvm::isa<llvm::PoisonValue>(V))
            return llvm::PoisonValue::get(DstTy);
          if (llvm::isa<llvm::UndefValue>(V))
            return llvm::UndefValue::get(DstTy);
          if (SrcTy->isIntegerTy(32) && DstTy->isFloatTy())
            return i32_const_to_f32(V, F32Ty);
          if (SrcTy->isFloatTy() && DstTy->isIntegerTy(32) && is_pos_zero_f32(V))
            return llvm::ConstantInt::get(I32Ty, 0);
          return nullptr;
        };

        llvm::Value *R1 = unbc(SV1);
        llvm::Value *R2 = unbc(SV2);
        bool arm1_ok = llvm::isa<llvm::Instruction>(SV1) && SV1->hasOneUse();
        bool arm2_ok = llvm::isa<llvm::Instruction>(SV2) && SV2->hasOneUse();
        if (llvm::isa<llvm::Constant>(SV1) && llvm::isa<llvm::Constant>(SV2)) {
          if (!(SrcTy->isIntegerTy(32) && is_same_ty_icmp_i32(SCond)))
            arm1_ok = true;
        }

        bool is_spf_fmin = false;
        if (SrcTy->isIntegerTy(32) && DstTy->isFloatTy() && R1 && R2) {
          llvm::Value *FL = nullptr, *FR = nullptr;
          if (is_fcmp_olt_nsz_nan(SCond, FL, FR) && R1 == FL && R2 == FR)
            is_spf_fmin = true;
          else if (llvm::Value *Inv = match_xor_not(SCond);
                   Inv && is_fcmp_olt_nsz_nan(Inv, FL, FR) && R1 == FR && R2 == FL)
            is_spf_fmin = true;
        }

        if (R1 && R2 && (arm1_ok || arm2_ok || is_spf_fmin)) {
          auto is_same_cond_sel = [&](llvm::Value *V) {
            auto *S = llvm::dyn_cast<llvm::SelectInst>(V);
            return S && S->getCondition() == SCond;
          };
          bool same_cond_nested = is_same_cond_sel(R1) || is_same_cond_sel(R2);
          auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SV1);
          auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SV2);
          unsigned u1_orig = BC1 ? orig_uses_g1.lookup(BC1) : 0;
          unsigned u2_orig = BC2 ? orig_uses_g1.lookup(BC2) : 0;
          bool both_1use_bc =
              BC1 && BC2 &&
              ((u1_orig == 1 && u2_orig == 1) ||
               (same_cond_nested && (u1_orig == 1 || u2_orig == 1)));
          if (is_first_iter && both_1use_bc &&
              ((BC1->getParent() != &BB && orig_uses_g1.lookup(R1) == 2) ||
               (BC2->getParent() != &BB && orig_uses_g1.lookup(R2) == 2))) {
            continue;
          }
          llvm::Instruction *InsPt = both_1use_bc ? static_cast<llvm::Instruction *>(SI)
                                                  : static_cast<llvm::Instruction *>(BC);
          auto *NewSel = llvm::SelectInst::Create(SCond, R1, R2, "", InsPt);
          record_lineage(lineage, NewSel, BC, nullptr);
          BC->replaceAllUsesWith(NewSel);
          erase_inst_g(BC, It, BB);
          if (both_1use_bc) {
            erase_inst_g(SI, It, BB);
            if (BC1 && BC1->use_empty())
              erase_inst_g(BC1, It, BB);
            if (BC2 && BC2->use_empty())
              erase_inst_g(BC2, It, BB);
          }
          changed = true;
          continue;
        } else if (SrcTy->isFloatTy() && DstTy->isIntegerTy(32)) {
          bool r1_phi = R1 && llvm::isa<llvm::PHINode>(R1) && R1->getType()->isIntegerTy(32);
          bool r2_phi = R2 && llvm::isa<llvm::PHINode>(R2) && R2->getType()->isIntegerTy(32);
          auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SV1);
          auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SV2);
          bool one_1use_bc =
              (R1 && BC1 && BC1->hasOneUse()) || (R2 && BC2 && BC2->hasOneUse());
          if (!(is_first_iter && (r1_phi || r2_phi)) && one_1use_bc) {
            llvm::Value *NR1 = R1 ? R1 : new llvm::BitCastInst(SV1, DstTy, "", BC);
            llvm::Value *NR2 = R2 ? R2 : new llvm::BitCastInst(SV2, DstTy, "", BC);
            auto *NewSel = llvm::SelectInst::Create(SCond, NR1, NR2, "", BC);
            record_lineage(lineage, NewSel, BC, nullptr);
            BC->replaceAllUsesWith(NewSel);
            erase_inst_g(BC, It, BB);
            erase_inst_g(SI, It, BB);
            if (BC1 && BC1->use_empty())
              erase_inst_g(BC1, It, BB);
            if (BC2 && BC2->use_empty())
              erase_inst_g(BC2, It, BB);
            changed = true;
            continue;
          }
        }
      }

      // 2b. bitcast i32 (phi i32 ...) to float (single-use PHI)
      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(Src);
          PN && PN->hasOneUse() && SrcTy->isIntegerTy(32) && DstTy->isFloatTy()) {
        uint32_t pn_ord = orig_def_idx.lookup(PN);
        uint32_t bc_ord = orig_def_idx.lookup(BC);
        if (pn_ord < bc_ord) {
          llvm::SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>, 8> new_arms;
          bool can_fold = true;
          for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
            llvm::Value *PV = PN->getIncomingValue(k);
            llvm::BasicBlock *PB = PN->getIncomingBlock(k);
            if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(PV);
                PBC && PBC->getSrcTy()->isFloatTy() && PBC->getDestTy()->isIntegerTy(32)) {
              llvm::Value *FSrc = PBC->getOperand(0);
              if (auto *FPN = llvm::dyn_cast<llvm::PHINode>(FSrc);
                  FPN && FPN->getType()->isFloatTy() && FPN->hasOneUse()) {
                bool demotable = false;
                for (unsigned j = 0; j < FPN->getNumIncomingValues(); ++j) {
                  llvm::Value *FV = FPN->getIncomingValue(j);
                  auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(FV);
                  if ((FBC && FBC->getSrcTy()->isIntegerTy(32) && FBC->getDestTy()->isFloatTy()) ||
                      llvm::isa<llvm::Constant>(FV)) {
                    demotable = true;
                    break;
                  }
                }
                if (demotable) {
                  can_fold = false;
                  break;
                }
              }
              if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FSrc);
                  FSI && FSI->getType()->isFloatTy() && FSI->hasOneUse()) {
                bool a_const = llvm::isa<llvm::Constant>(FSI->getTrueValue());
                bool b_const = llvm::isa<llvm::Constant>(FSI->getFalseValue());
                bool has_var = !a_const || !b_const;
                uint32_t fsi_ord = orig_def_idx.lookup(FSI);
                if ((a_const || b_const) && !is_fcmp_f32_cond(FSI->getCondition()) &&
                    !(has_var && pn_ord < fsi_ord)) {
                  can_fold = false;
                  break;
                }
              }
              new_arms.push_back({FSrc, PB});
            } else if (llvm::Constant *CF = i32_const_to_f32(PV, F32Ty)) {
              new_arms.push_back({CF, PB});
            } else {
              can_fold = false;
              break;
            }
          }
          if (can_fold && !new_arms.empty()) {
            auto *NewPN = llvm::PHINode::Create(F32Ty, new_arms.size(), "", PN);
            for (auto &[nv, nb] : new_arms)
              NewPN->addIncoming(nv, nb);
            for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
              llvm::Value *PV = PN->getIncomingValue(k);
              if (llvm::isa<llvm::Instruction>(PV)) {
                auto &slot = freed_by_phi_bc_idx[PV];
                if (slot == 0 || bc_ord < slot)
                  slot = bc_ord;
              }
            }
            BC->replaceAllUsesWith(NewPN);
            erase_inst_g(BC, It, BB);
            if (PN->use_empty())
              erase_inst_g(PN, It, BB);
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}

/* --------------------------------------------------------------------------
 * G2: 2c (foldIntegerTypedPHI web), 2c2 (FoldOpIntoSelect i32->float),
 *     2c3 (select i1 A, B, false -> and)
 * -------------------------------------------------------------------------- */
static bool fold_g2_integer_typed_phi_web_and_selects(llvm::Function &F, MaliICLineageMap *lineage) {
  bool changed = false;
  llvm::Type *F32Ty = llvm::Type::getFloatTy(F.getContext());

  // 2c. foldIntegerTypedPHI web closure
  llvm::DenseMap<const llvm::Value *, uint32_t> inst_ord;
  uint32_t ord = 0;
  llvm::SmallPtrSet<llvm::PHINode *, 16> demotable_fphis;
  llvm::DenseMap<llvm::SelectInst *, std::pair<uint32_t, bool>> foldable_fsels;
  llvm::SmallVector<std::pair<uint32_t, llvm::PHINode *>, 16> web_roots;
  llvm::SmallPtrSet<llvm::PHINode *, 16> seen_roots;

  for (auto &BB : F) {
    for (auto &I : BB) {
      uint32_t cur_ord = ord++;
      inst_ord[&I] = cur_ord;
      if (auto *FPN = llvm::dyn_cast<llvm::PHINode>(&I);
          FPN && FPN->getType()->isFloatTy() && FPN->hasOneUse()) {
        for (unsigned k = 0; k < FPN->getNumIncomingValues(); ++k) {
          llvm::Value *V = FPN->getIncomingValue(k);
          auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
          if ((BC && BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) ||
              llvm::isa<llvm::Constant>(V)) {
            demotable_fphis.insert(FPN);
            break;
          }
        }
      } else if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(&I);
                 FSI && FSI->getType()->isFloatTy() && FSI->hasOneUse()) {
        bool a_c = llvm::isa<llvm::Constant>(FSI->getTrueValue());
        bool b_c = llvm::isa<llvm::Constant>(FSI->getFalseValue());
        if (!is_fcmp_f32_cond(FSI->getCondition()) && (a_c || b_c))
          foldable_fsels[FSI] = {cur_ord, a_c && b_c};
      } else if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
                 BC && BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) {
        if (auto *PN = llvm::dyn_cast<llvm::PHINode>(BC->getOperand(0));
            PN && PN->getType()->isIntegerTy(32) && seen_roots.insert(PN).second) {
          web_roots.push_back({cur_ord, PN});
        }
      }
    }
  }

  llvm::SmallPtrSet<llvm::PHINode *, 16> converted_web;
  for (auto &[root_bc_ord, seed_phi] : web_roots) {
    if (converted_web.count(seed_phi))
      continue;
    llvm::SmallPtrSet<llvm::PHINode *, 16> comp;
    llvm::SmallVector<llvm::PHINode *, 16> comp_list;
    llvm::SmallVector<llvm::PHINode *, 16> work;
    work.push_back(seed_phi);
    bool valid = true;
    while (!work.empty() && valid) {
      llvm::PHINode *Cur = work.pop_back_val();
      if (comp.count(Cur))
        continue;
      if (converted_web.count(Cur)) {
        valid = false;
        break;
      }
      comp.insert(Cur);
      comp_list.push_back(Cur);
      for (unsigned k = 0; k < Cur->getNumIncomingValues(); ++k) {
        llvm::Value *IV = Cur->getIncomingValue(k);
        if (auto *InPN = llvm::dyn_cast<llvm::PHINode>(IV);
            InPN && InPN->getType()->isIntegerTy(32)) {
          if (!comp.count(InPN))
            work.push_back(InPN);
        } else if (auto *InBC = llvm::dyn_cast<llvm::BitCastInst>(IV);
                   InBC && InBC->getSrcTy()->isFloatTy() &&
                   InBC->getDestTy()->isIntegerTy(32)) {
          llvm::Value *FSrc = InBC->getOperand(0);
          if (auto *FPN = llvm::dyn_cast<llvm::PHINode>(FSrc);
              FPN && demotable_fphis.count(FPN)) {
            valid = false;
            break;
          }
          if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FSrc)) {
            auto f_it = foldable_fsels.find(FSI);
            if (f_it != foldable_fsels.end()) {
              if (f_it->second.second || f_it->second.first < root_bc_ord) {
                valid = false;
                break;
              }
            }
          }
        } else if (i32_const_to_f32(IV, F32Ty) != nullptr) {
          // valid constant/undef/poison
        } else {
          valid = false;
          break;
        }
      }
    }
    if (!valid)
      continue;

    llvm::SmallVector<llvm::BitCastInst *, 8> ext_i2f;
    for (llvm::PHINode *Cur : comp_list) {
      for (llvm::User *U : Cur->users()) {
        if (auto *UPN = llvm::dyn_cast<llvm::PHINode>(U);
            UPN && comp.count(UPN))
          continue;
        if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
            UBC && UBC->getSrcTy()->isIntegerTy(32) &&
            UBC->getDestTy()->isFloatTy() && UBC->getOperand(0) == Cur) {
          ext_i2f.push_back(UBC);
        } else {
          valid = false;
          break;
        }
      }
      if (!valid)
        break;
    }
    if (!valid || ext_i2f.empty())
      continue;

    for (llvm::PHINode *Cur : comp_list)
      converted_web.insert(Cur);

    // Detect cycle in comp
    llvm::DenseMap<llvm::PHINode *, int> state;
    bool has_cycle = false;
    auto dfs = [&](auto &&self, llvm::PHINode *U) -> bool {
      state[U] = 1;
      for (unsigned k = 0; k < U->getNumIncomingValues(); ++k) {
        if (auto *Nxt = llvm::dyn_cast<llvm::PHINode>(U->getIncomingValue(k));
            Nxt && comp.count(Nxt)) {
          int st = state.lookup(Nxt);
          if (st == 1)
            return true;
          if (st == 0 && self(self, Nxt))
            return true;
        }
      }
      state[U] = 2;
      return false;
    };
    for (llvm::PHINode *Cur : comp_list) {
      if (state.lookup(Cur) == 0 && dfs(dfs, Cur)) {
        has_cycle = true;
        break;
      }
    }

    llvm::DenseMap<llvm::PHINode *, llvm::PHINode *> clone_map;
    for (llvm::PHINode *Cur : comp_list) {
      auto *NewPN = llvm::PHINode::Create(F32Ty, Cur->getNumIncomingValues(), "", Cur);
      clone_map[Cur] = NewPN;
    }
    for (llvm::PHINode *Cur : comp_list) {
      llvm::PHINode *NewPN = clone_map[Cur];
      for (unsigned k = 0; k < Cur->getNumIncomingValues(); ++k) {
        llvm::Value *IV = Cur->getIncomingValue(k);
        llvm::BasicBlock *IB = Cur->getIncomingBlock(k);
        llvm::Value *MV = nullptr;
        if (auto *InPN = llvm::dyn_cast<llvm::PHINode>(IV);
            InPN && clone_map.count(InPN)) {
          MV = clone_map[InPN];
        } else if (auto *InBC = llvm::dyn_cast<llvm::BitCastInst>(IV);
                   InBC && InBC->getSrcTy()->isFloatTy() &&
                   InBC->getDestTy()->isIntegerTy(32)) {
          MV = InBC->getOperand(0);
        } else {
          MV = i32_const_to_f32(IV, F32Ty);
        }
        NewPN->addIncoming(MV, IB);
      }
    }
    for (llvm::BitCastInst *UBC : ext_i2f) {
      auto *OldPN = llvm::cast<llvm::PHINode>(UBC->getOperand(0));
      UBC->replaceAllUsesWith(clone_map[OldPN]);
      UBC->eraseFromParent();
    }
    if (!has_cycle) {
      // Acyclic: drop all operands then erase old i32 PHIs
      for (llvm::PHINode *Cur : comp_list)
        Cur->dropAllReferences();
      for (llvm::PHINode *Cur : comp_list)
        Cur->eraseFromParent();
    }
    changed = true;
  }

  // 2c2. FoldOpIntoSelect for bitcast i32 (select i1 C, i32 TV, i32 FV) to float
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
      if (!BC || !BC->getSrcTy()->isIntegerTy(32) || !BC->getDestTy()->isFloatTy())
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
      if (!SI || !SI->hasOneUse() || !SI->getType()->isIntegerTy(32))
        continue;
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto *TCI = llvm::dyn_cast<llvm::ConstantInt>(TV);
      auto *FCI = llvm::dyn_cast<llvm::ConstantInt>(FV);
      if ((TCI != nullptr) == (FCI != nullptr))
        continue;
      llvm::ConstantInt *CI = TCI ? TCI : FCI;
      llvm::Value *VarV = TCI ? FV : TV;
      if (llvm::isa<llvm::Constant>(VarV))
        continue;
      if (!VarV->hasOneUse()) {
        if (auto *VBC = llvm::dyn_cast<llvm::BitCastInst>(VarV);
            VBC && VBC->getSrcTy()->isFloatTy())
          continue;
      }
      llvm::Constant *CF = i32_const_to_f32(CI, F32Ty);
      if (!CF)
        continue;
      auto *TmpBC = new llvm::BitCastInst(VarV, F32Ty, "", BC);
      llvm::Value *FTV = TCI ? static_cast<llvm::Value *>(CF) : static_cast<llvm::Value *>(TmpBC);
      llvm::Value *FFV = TCI ? static_cast<llvm::Value *>(TmpBC) : static_cast<llvm::Value *>(CF);
      auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), FTV, FFV, "", BC);
      record_lineage(lineage, NewSel, BC, nullptr);
      BC->replaceAllUsesWith(NewSel);
      erase_inst_g(BC, It, BB);
      if (SI->use_empty())
        erase_inst_g(SI, It, BB);
      changed = true;
    }
  }

  // 2c3. select i1 A, i1 B, i1 false -> and i1 A, B when B is fcmp without nnan/ninf
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI || !SI->getType()->isIntegerTy(1))
        continue;
      auto *FCFalse = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
      if (!FCFalse || !FCFalse->isZero())
        continue;
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(SI->getTrueValue());
      if (!FC)
        continue;
      llvm::FastMathFlags FMF = FC->getFastMathFlags();
      if (FMF.noNaNs() || FMF.noInfs())
        continue;
      auto *AndI = llvm::BinaryOperator::Create(llvm::Instruction::And,
                                                SI->getCondition(), FC, "", SI);
      SI->replaceAllUsesWith(AndI);
      erase_inst_g(SI, It, BB);
      changed = true;
    }
  }

  return changed;
}

/* --------------------------------------------------------------------------
 * G3: 2d (foldOpIntoPhi BitCastInst i32<->float), 2d2 (foldOpIntoPhi fmul),
 *     2e (foldPHIArgOpIntoPHI BitCastInst)
 * -------------------------------------------------------------------------- */
static bool fold_g3_op_into_phi_and_phi_arg_op(llvm::Function &F,
                                               bool is_first_iter) {
  bool changed = false;
  llvm::Type *F32Ty = llvm::Type::getFloatTy(F.getContext());
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());

  // Identify demotable float PHIs (for 2d)
  llvm::SmallPtrSet<llvm::PHINode *, 16> demotable_fphis;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *FPN = llvm::dyn_cast<llvm::PHINode>(&I);
          FPN && FPN->getType()->isFloatTy() && FPN->hasOneUse()) {
        for (unsigned k = 0; k < FPN->getNumIncomingValues(); ++k) {
          llvm::Value *V = FPN->getIncomingValue(k);
          auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
          if ((BC && BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) ||
              llvm::isa<llvm::Constant>(V)) {
            demotable_fphis.insert(FPN);
            break;
          }
        }
      }
    }
  }

  // 2d. foldOpIntoPhi(BitCastInst) i32 -> float
  {
    llvm::SmallVector<llvm::PHINode *, 16> cand_phis;
    llvm::SmallPtrSet<llvm::PHINode *, 16> seen;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
        if (!BC || !BC->getSrcTy()->isIntegerTy(32) || !BC->getDestTy()->isFloatTy())
          continue;
        auto *PN = llvm::dyn_cast<llvm::PHINode>(BC->getOperand(0));
        if (!PN || !PN->getType()->isIntegerTy(32) || !seen.insert(PN).second)
          continue;
        cand_phis.push_back(PN);
      }
    }
    for (llvm::PHINode *PN : cand_phis) {
      if (PN->use_empty())
        continue;
      llvm::SmallVector<llvm::BitCastInst *, 4> bc_uses;
      bool all_bc = true;
      for (llvm::User *U : PN->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (UBC && UBC->getSrcTy()->isIntegerTy(32) && UBC->getDestTy()->isFloatTy())
          bc_uses.push_back(UBC);
        else {
          all_bc = false;
          break;
        }
      }
      if (!all_bc || bc_uses.empty())
        continue;
      bool has_const_cheap = false;
      llvm::SmallVector<std::tuple<unsigned, llvm::Value *, llvm::BasicBlock *>, 4> need_bc;
      bool ok = true;
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *AV = PN->getIncomingValue(k);
        llvm::BasicBlock *AB = PN->getIncomingBlock(k);
        if (i32_const_to_f32(AV, F32Ty) != nullptr) {
          has_const_cheap = true;
        } else if (auto *ABC = llvm::dyn_cast<llvm::BitCastInst>(AV);
                   ABC && ABC->getSrcTy()->isFloatTy() && ABC->getDestTy()->isIntegerTy(32) &&
                   (!llvm::isa<llvm::PHINode>(ABC->getOperand(0)) ||
                    !demotable_fphis.count(llvm::cast<llvm::PHINode>(ABC->getOperand(0))))) {
          // cheap bitcast arm
        } else {
          if (!is_uncond_branch_to(AB, PN->getParent())) {
            ok = false;
            break;
          }
          need_bc.push_back({k, AV, AB});
        }
      }
      if (!ok || !has_const_cheap || need_bc.empty())
        continue;

      llvm::DenseMap<unsigned, llvm::Value *> arm_map;
      for (auto &[ai, av, ab] : need_bc) {
        llvm::Instruction *Term = ab->getTerminator();
        llvm::Instruction *InsPt = Term;
        if (!is_first_iter && bc_uses.size() >= 2 && Term != &ab->front()) {
          llvm::Instruction *Prev = Term->getPrevNode();
          if (auto *PrevBC = llvm::dyn_cast_or_null<llvm::BitCastInst>(Prev);
              PrevBC && PrevBC->getSrcTy()->isIntegerTy(32) && PrevBC->getDestTy()->isFloatTy()) {
            for (auto &SibI : *PN->getParent()) {
              auto *SibPN = llvm::dyn_cast<llvm::PHINode>(&SibI);
              if (!SibPN)
                break;
              if (SibPN->getType()->isFloatTy()) {
                for (unsigned j = 0; j < SibPN->getNumIncomingValues(); ++j) {
                  if (SibPN->getIncomingValue(j) == PrevBC &&
                      SibPN->getIncomingBlock(j) == ab) {
                    InsPt = PrevBC;
                    break;
                  }
                }
              }
              if (InsPt == PrevBC)
                break;
            }
          }
        }
        auto *NewBC = new llvm::BitCastInst(av, F32Ty, "", InsPt);
        arm_map[ai] = NewBC;
      }
      auto *NewPN = llvm::PHINode::Create(F32Ty, PN->getNumIncomingValues(), "", PN);
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *AV = PN->getIncomingValue(k);
        llvm::BasicBlock *AB = PN->getIncomingBlock(k);
        llvm::Value *MV = nullptr;
        if (arm_map.count(k))
          MV = arm_map[k];
        else if (auto *ABC = llvm::dyn_cast<llvm::BitCastInst>(AV);
                 ABC && ABC->getSrcTy()->isFloatTy() && ABC->getDestTy()->isIntegerTy(32))
          MV = ABC->getOperand(0);
        else
          MV = i32_const_to_f32(AV, F32Ty);
        NewPN->addIncoming(MV, AB);
      }
      for (llvm::BitCastInst *UBC : bc_uses) {
        UBC->replaceAllUsesWith(NewPN);
        UBC->eraseFromParent();
      }
      PN->eraseFromParent();
      changed = true;
    }
  }

  // 2d symmetric: foldOpIntoPhi(BitCastInst) float -> i32 (is_first_iter only)
  if (is_first_iter) {
    llvm::SmallVector<llvm::BitCastInst *, 16> cand_bcs;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
        if (BC && BC->getSrcTy()->isFloatTy() && BC->getDestTy()->isIntegerTy(32))
          cand_bcs.push_back(BC);
      }
    }
    for (llvm::BitCastInst *BC : cand_bcs) {
      auto *PN = llvm::dyn_cast<llvm::PHINode>(BC->getOperand(0));
      if (!PN || !PN->getType()->isFloatTy() || !PN->hasOneUse())
        continue;
      bool skip = false;
      for (llvm::User *U : BC->users()) {
        if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
            UBC && UBC->getSrcTy()->isIntegerTy(32) && UBC->getDestTy()->isFloatTy()) {
          skip = true;
          break;
        }
        if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(U);
            USI && USI->getType()->isIntegerTy(32)) {
          for (llvm::User *SU : USI->users()) {
            if (auto *SUBC = llvm::dyn_cast<llvm::BitCastInst>(SU);
                SUBC && SUBC->getSrcTy()->isIntegerTy(32) && SUBC->getDestTy()->isFloatTy()) {
              skip = true;
              break;
            }
          }
          if (skip)
            break;
        }
      }
      if (skip)
        continue;

      bool has_cheap = false;
      llvm::SmallVector<std::tuple<unsigned, llvm::Value *, llvm::BasicBlock *>, 4> need_bc;
      bool ok = true;
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *AV = PN->getIncomingValue(k);
        llvm::BasicBlock *AB = PN->getIncomingBlock(k);
        auto *ABC = llvm::dyn_cast<llvm::BitCastInst>(AV);
        if ((ABC && ABC->getSrcTy()->isIntegerTy(32) && ABC->getDestTy()->isFloatTy()) ||
            f32_const_to_i32(AV, I32Ty) != nullptr) {
          has_cheap = true;
        } else {
          if (!is_uncond_branch_to(AB, PN->getParent()) ||
              is_potentially_reachable_limit32(PN->getParent(), AB)) {
            ok = false;
            break;
          }
          need_bc.push_back({k, AV, AB});
        }
      }
      if (!ok || !has_cheap)
        continue;

      llvm::DenseMap<unsigned, llvm::Value *> arm_map;
      for (auto &[ai, av, ab] : need_bc) {
        auto *NewBC = new llvm::BitCastInst(av, I32Ty, "", ab->getTerminator());
        arm_map[ai] = NewBC;
      }
      auto *NewPN = llvm::PHINode::Create(I32Ty, PN->getNumIncomingValues(), "", PN);
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *AV = PN->getIncomingValue(k);
        llvm::BasicBlock *AB = PN->getIncomingBlock(k);
        llvm::Value *MV = nullptr;
        if (arm_map.count(k))
          MV = arm_map[k];
        else if (auto *ABC = llvm::dyn_cast<llvm::BitCastInst>(AV);
                 ABC && ABC->getSrcTy()->isIntegerTy(32) && ABC->getDestTy()->isFloatTy())
          MV = ABC->getOperand(0);
        else
          MV = f32_const_to_i32(AV, I32Ty);
        NewPN->addIncoming(MV, AB);
      }
      BC->replaceAllUsesWith(NewPN);
      BC->eraseFromParent();
      PN->eraseFromParent();
      changed = true;
    }
  }

  // 2d2. foldOpIntoPhi(BinaryOperator) for `fmul nsz [flags] float %phi, ConstFP`
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      auto *FMul = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!FMul || FMul->getOpcode() != llvm::Instruction::FMul ||
          !FMul->getType()->isFloatTy() || !FMul->hasNoSignedZeros())
        continue;
      auto *PN = llvm::dyn_cast<llvm::PHINode>(FMul->getOperand(0));
      auto *CRHS = llvm::dyn_cast<llvm::ConstantFP>(FMul->getOperand(1));
      if (!PN || !CRHS || !PN->hasOneUse())
        continue;

      bool has_const = false;
      llvm::DenseMap<unsigned, llvm::Value *> const_folded;
      llvm::SmallVector<std::tuple<unsigned, llvm::Value *, llvm::BasicBlock *>, 4> need_op;
      bool ok = true;
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *AV = PN->getIncomingValue(k);
        llvm::BasicBlock *AB = PN->getIncomingBlock(k);
        if (llvm::isa<llvm::PoisonValue>(AV) || llvm::isa<llvm::UndefValue>(AV)) {
          has_const = true;
          const_folded[k] = AV;
        } else if (is_any_zero_f32(AV)) {
          has_const = true;
          const_folded[k] = llvm::ConstantFP::get(F32Ty, 0.0);
        } else if (auto *CLHS = llvm::dyn_cast<llvm::ConstantFP>(AV)) {
          llvm::APFloat prod = CLHS->getValueAPF();
          prod.multiply(CRHS->getValueAPF(), llvm::APFloat::rmNearestTiesToEven);
          if (prod.isNaN()) {
            ok = false;
            break;
          }
          has_const = true;
          const_folded[k] = llvm::ConstantFP::get(F32Ty, prod);
        } else {
          if (!is_uncond_branch_to(AB, PN->getParent())) {
            ok = false;
            break;
          }
          need_op.push_back({k, AV, AB});
        }
      }
      if (!ok || !has_const || need_op.size() != 1)
        continue;

      auto [ai, av, ab] = need_op[0];
      auto *NewFMul = llvm::BinaryOperator::Create(llvm::Instruction::FMul,
                                                   av, CRHS, "", ab->getTerminator());
      NewFMul->copyFastMathFlags(FMul);
      if (llvm::MDNode *MD = FMul->getMetadata("mali.fmf.malinnan"))
        NewFMul->setMetadata("mali.fmf.malinnan", MD);

      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        if (k == ai)
          PN->setIncomingValue(k, NewFMul);
        else
          PN->setIncomingValue(k, const_folded[k]);
      }
      FMul->replaceAllUsesWith(PN);
      erase_inst_g(FMul, It, BB);
      changed = true;
    }
  }

  // 2e. foldPHIArgOpIntoPHI(BitCastInst) for phi i32
  {
    llvm::SmallPtrSet<llvm::SelectInst *, 16> foldable_fsels;
    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(&I);
            FSI && FSI->getType()->isFloatTy() && FSI->hasOneUse() &&
            !is_fcmp_f32_cond(FSI->getCondition()) &&
            (llvm::isa<llvm::Constant>(FSI->getTrueValue()) ||
             llvm::isa<llvm::Constant>(FSI->getFalseValue()))) {
          foldable_fsels.insert(FSI);
        }
      }
    }

    auto is_valid_f2i_2e = [&](llvm::Value *V) -> llvm::BitCastInst * {
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V);
      if (!BC || !BC->getSrcTy()->isFloatTy() || !BC->getDestTy()->isIntegerTy(32))
        return nullptr;
      if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
          FSI && foldable_fsels.count(FSI))
        return nullptr;
      return BC;
    };

    auto is_convertible_child_phi = [&](llvm::Value *V) -> llvm::PHINode * {
      auto *CPN = llvm::dyn_cast<llvm::PHINode>(V);
      if (!CPN || !CPN->getType()->isIntegerTy(32) || !CPN->hasOneUse())
        return nullptr;
      for (unsigned k = 0; k < CPN->getNumIncomingValues(); ++k) {
        llvm::Value *CAV = CPN->getIncomingValue(k);
        if (i32_const_to_f32(CAV, F32Ty) != nullptr)
          continue;
        if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(CAV);
            LI && LI->getType()->isIntegerTy(32) && LI->hasOneUse())
          continue;
        return nullptr;
      }
      return CPN;
    };

    bool any_2e = false;
    for (auto &BB : F) {
      llvm::SmallVector<llvm::PHINode *, 8> phis_in_bb;
      for (auto &I : BB) {
        if (auto *PN = llvm::dyn_cast<llvm::PHINode>(&I)) {
          if (PN->getType()->isIntegerTy(32))
            phis_in_bb.push_back(PN);
        } else {
          break;
        }
      }
      llvm::Instruction *FirstNonPhi = &*BB.getFirstInsertionPt();
      for (llvm::PHINode *PN : phis_in_bb) {
        if (PN->getNumIncomingValues() == 0)
          continue;
        llvm::Value *FirstNonConst = nullptr;
        for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
          llvm::Value *AV = PN->getIncomingValue(k);
          if (i32_const_to_f32(AV, F32Ty) != nullptr)
            continue;
          FirstNonConst = AV;
          break;
        }
        auto *FirstBC = FirstNonConst ? is_valid_f2i_2e(FirstNonConst) : nullptr;
        if (!FirstBC || !has_single_user(FirstBC, PN))
          continue;

        llvm::SmallVector<llvm::PHINode *, 4> child_phis;
        unsigned num_bc_arms = 0;
        bool ok = true;
        for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
          llvm::Value *AV = PN->getIncomingValue(k);
          if (auto *ABC = is_valid_f2i_2e(AV)) {
            if (!has_single_user(ABC, PN)) {
              ok = false;
              break;
            }
            ++num_bc_arms;
          } else if (i32_const_to_f32(AV, F32Ty) != nullptr) {
            // ok
          } else if (auto *CPN = is_convertible_child_phi(AV)) {
            child_phis.push_back(CPN);
          } else {
            ok = false;
            break;
          }
        }
        if (!ok || num_bc_arms < 2)
          continue;

        llvm::DenseMap<llvm::PHINode *, llvm::PHINode *> child_map;
        for (llvm::PHINode *CPN : child_phis) {
          if (child_map.count(CPN))
            continue;
          auto *NewCPN = llvm::PHINode::Create(F32Ty, CPN->getNumIncomingValues(), "", CPN);
          for (unsigned j = 0; j < CPN->getNumIncomingValues(); ++j) {
            llvm::Value *CAV = CPN->getIncomingValue(j);
            llvm::BasicBlock *CAB = CPN->getIncomingBlock(j);
            if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(CAV)) {
              auto *LBC = new llvm::BitCastInst(LI, F32Ty, "", LI->getNextNode());
              NewCPN->addIncoming(LBC, CAB);
            } else {
              NewCPN->addIncoming(i32_const_to_f32(CAV, F32Ty), CAB);
            }
          }
          child_map[CPN] = NewCPN;
        }

        auto *NewPN = llvm::PHINode::Create(F32Ty, PN->getNumIncomingValues(), "", PN);
        llvm::SmallPtrSet<llvm::BitCastInst *, 4> dead_bcs;
        for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
          llvm::Value *AV = PN->getIncomingValue(k);
          llvm::BasicBlock *AB = PN->getIncomingBlock(k);
          if (auto *ABC = is_valid_f2i_2e(AV)) {
            NewPN->addIncoming(ABC->getOperand(0), AB);
            dead_bcs.insert(ABC);
          } else if (auto *CPN = llvm::dyn_cast<llvm::PHINode>(AV);
                     CPN && child_map.count(CPN)) {
            NewPN->addIncoming(child_map[CPN], AB);
          } else {
            NewPN->addIncoming(i32_const_to_f32(AV, F32Ty), AB);
          }
        }
        // Prepend at FirstNonPhi in LIFO order
        auto *TailBC = new llvm::BitCastInst(NewPN, I32Ty, "", FirstNonPhi);
        FirstNonPhi = TailBC;
        PN->replaceAllUsesWith(TailBC);
        PN->eraseFromParent();
        for (llvm::BitCastInst *DBC : dead_bcs) {
          if (DBC->use_empty())
            DBC->eraseFromParent();
        }
        // OldC PHIs may still be in the outer phis snapshot; sweep_dead_g cleans them safely.
        any_2e = true;
        changed = true;
      }
    }

    if (any_2e) {
      // Immediately cancel bitcast i32 (bitcast float %x to i32) to float -> %x
      for (auto &BB : F) {
        for (auto It = BB.begin(); It != BB.end();) {
          llvm::Instruction &I = *It++;
          auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
          if (!BC || !BC->getSrcTy()->isIntegerTy(32) || !BC->getDestTy()->isFloatTy())
            continue;
          if (auto *InBC = llvm::dyn_cast<llvm::BitCastInst>(BC->getOperand(0));
              InBC && InBC->getSrcTy()->isFloatTy() && InBC->getDestTy()->isIntegerTy(32)) {
            BC->replaceAllUsesWith(InBC->getOperand(0));
            erase_inst_g(BC, It, BB);
          }
        }
      }
    }
  }

  return changed;
}

/* --------------------------------------------------------------------------
 * G4: 2f, 2f1b, 2f2, 2g
 * -------------------------------------------------------------------------- */
static bool fold_g4_zext_icmp_xor_phi_and_select_ext(llvm::Function &F) {
  bool changed = false;
  llvm::Type *I1Ty = llvm::Type::getInt1Ty(F.getContext());
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());

  // 2f. icmp eq/ne i32 (zext/sext/select(-1,0) i1 X), 0 + br(new xor) + phi(zext i1)
  llvm::SmallPtrSet<llvm::Instruction *, 16> created_xors;
  for (auto &BB : F) {
    llvm::Instruction *FirstNonPhi = &*BB.getFirstInsertionPt();
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&I);
          IC && (IC->getPredicate() == llvm::CmpInst::ICMP_EQ ||
                 IC->getPredicate() == llvm::CmpInst::ICMP_NE) &&
          IC->getOperand(0)->getType()->isIntegerTy(32)) {
        auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
        if (C0 && C0->isZero()) {
          llvm::Value *XSrc = nullptr;
          llvm::Value *Op0 = IC->getOperand(0);
          if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(Op0);
              ZE && ZE->getSrcTy()->isIntegerTy(1)) {
            XSrc = ZE->getOperand(0);
          } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Op0);
                     SE && SE->getSrcTy()->isIntegerTy(1)) {
            XSrc = SE->getOperand(0);
          } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Op0);
                     SI && SI->getType()->isIntegerTy(32)) {
            auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
            auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
            if (CT && CF && CT->isMinusOne() && CF->isZero())
              XSrc = SI->getCondition();
          }
          if (XSrc) {
            if (IC->getPredicate() == llvm::CmpInst::ICMP_EQ) {
              auto *XorI = llvm::BinaryOperator::Create(
                  llvm::Instruction::Xor, XSrc, llvm::ConstantInt::getTrue(I1Ty), "", IC);
              created_xors.insert(XorI);
              IC->replaceAllUsesWith(XorI);
            } else {
              IC->replaceAllUsesWith(XSrc);
            }
            erase_inst_g(IC, It, BB);
            changed = true;
            continue;
          }
        }
      }

      if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(&I); Br && Br->isConditional()) {
        if (auto *CondI = llvm::dyn_cast<llvm::Instruction>(Br->getCondition());
            CondI && created_xors.count(CondI) && CondI->hasOneUse()) {
          llvm::Value *XOrig = match_xor_not(CondI);
          if (XOrig) {
            Br->setCondition(XOrig);
            Br->swapSuccessors();
            erase_inst_g(CondI, It, BB);
            changed = true;
            continue;
          }
        }
      }

      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(&I);
          PN && PN->getType()->isIntegerTy(32) && PN->getNumIncomingValues() > 0) {
        auto *FirstZE = llvm::dyn_cast<llvm::ZExtInst>(PN->getIncomingValue(0));
        if (FirstZE && FirstZE->getSrcTy()->isIntegerTy(1) && FirstZE->hasOneUse()) {
          bool ok = true;
          for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
            llvm::Value *AV = PN->getIncomingValue(k);
            if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(AV);
                ZE && ZE->getSrcTy()->isIntegerTy(1)) {
              if (!has_single_user(ZE, PN)) {
                ok = false;
                break;
              }
            } else if (llvm::isa<llvm::PoisonValue>(AV) || llvm::isa<llvm::UndefValue>(AV)) {
              // ok
            } else if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(AV);
                       CI && (CI->isZero() || CI->isOne())) {
              // ok
            } else {
              ok = false;
              break;
            }
          }
          if (ok) {
            auto *NewPN = llvm::PHINode::Create(I1Ty, PN->getNumIncomingValues(), "", PN);
            for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
              llvm::Value *AV = PN->getIncomingValue(k);
              llvm::BasicBlock *AB = PN->getIncomingBlock(k);
              if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(AV))
                NewPN->addIncoming(ZE->getOperand(0), AB);
              else if (llvm::isa<llvm::PoisonValue>(AV))
                NewPN->addIncoming(llvm::PoisonValue::get(I1Ty), AB);
              else if (llvm::isa<llvm::UndefValue>(AV))
                NewPN->addIncoming(llvm::UndefValue::get(I1Ty), AB);
              else {
                auto *CI = llvm::cast<llvm::ConstantInt>(AV);
                NewPN->addIncoming(CI->isZero() ? llvm::ConstantInt::getFalse(I1Ty)
                                                : llvm::ConstantInt::getTrue(I1Ty),
                                   AB);
              }
            }
            auto *TailZE = new llvm::ZExtInst(NewPN, I32Ty, "", FirstNonPhi);
            FirstNonPhi = TailZE;
            PN->replaceAllUsesWith(TailZE);
            erase_inst_g(PN, It, BB);
            changed = true;
            continue;
          }
        }
      }
    }
  }

  // 2f1b. foldOpIntoPhi for `xor i1 %phi, true`
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      llvm::Value *Inner = match_xor_not(&I);
      if (!Inner)
        continue;
      auto *PN = llvm::dyn_cast<llvm::PHINode>(Inner);
      if (!PN || PN->getParent() != &BB || !PN->hasOneUse())
        continue;
      bool ok = true;
      bool has_xor_arm = false;
      llvm::SmallVector<llvm::Value *, 8> new_vals;
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *AV = PN->getIncomingValue(k);
        if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(AV)) {
          new_vals.push_back(CI->isZero() ? llvm::ConstantInt::getTrue(I1Ty)
                                          : llvm::ConstantInt::getFalse(I1Ty));
        } else if (llvm::isa<llvm::PoisonValue>(AV) || llvm::isa<llvm::UndefValue>(AV)) {
          new_vals.push_back(AV);
        } else if (llvm::Value *XArg = match_xor_not(AV); XArg && AV->hasOneUse()) {
          if (llvm::isa<llvm::CmpInst>(XArg) && XArg->hasOneUse()) {
            ok = false;
            break;
          }
          new_vals.push_back(XArg);
          has_xor_arm = true;
        } else {
          ok = false;
          break;
        }
      }
      if (ok && has_xor_arm) {
        for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k)
          PN->setIncomingValue(k, new_vals[k]);
        I.replaceAllUsesWith(PN);
        erase_inst_g(&I, It, BB);
        changed = true;
      }
    }
  }

  // 2f2. Idempotent `or/and i1 %X, %X -> %X`
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (BO && (BO->getOpcode() == llvm::Instruction::Or ||
                 BO->getOpcode() == llvm::Instruction::And) &&
          BO->getType()->isIntegerTy(1) && BO->getOperand(0) == BO->getOperand(1)) {
        BO->replaceAllUsesWith(BO->getOperand(0));
        erase_inst_g(BO, It, BB);
        changed = true;
      }
    }
  }

  // 2g. and(sext i1, 1) -> zext, or(select(c, false, x), c) -> or(c, x), foldSelectExtConst
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        if (BO->getOpcode() == llvm::Instruction::And && BO->getType()->isIntegerTy()) {
          auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          auto *SE = llvm::dyn_cast<llvm::SExtInst>(BO->getOperand(0));
          if (C1 && C1->isOne() && SE && SE->getSrcTy()->isIntegerTy(1) &&
              SE->getDestTy() == BO->getType()) {
            auto *ZE = new llvm::ZExtInst(SE->getOperand(0), BO->getType(), "", BO);
            BO->replaceAllUsesWith(ZE);
            erase_inst_g(BO, It, BB);
            if (SE->use_empty())
              erase_inst_g(SE, It, BB);
            changed = true;
            continue;
          }
        }
        if (BO->getOpcode() == llvm::Instruction::Or && BO->getType()->isIntegerTy(1)) {
          auto try_or_sel = [&](llvm::Value *SelV, llvm::Value *OtherV) -> bool {
            auto *SI = llvm::dyn_cast<llvm::SelectInst>(SelV);
            if (!SI || SI->getCondition() != OtherV)
              return false;
            auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
            if (!CF || !CF->isZero())
              return false;
            auto *NewOr = llvm::BinaryOperator::Create(
                llvm::Instruction::Or, OtherV, SI->getFalseValue(), "", BO);
            BO->replaceAllUsesWith(NewOr);
            erase_inst_g(BO, It, BB);
            if (SI->use_empty())
              erase_inst_g(SI, It, BB);
            return true;
          };
          if (try_or_sel(BO->getOperand(0), BO->getOperand(1)) ||
              try_or_sel(BO->getOperand(1), BO->getOperand(0))) {
            changed = true;
            continue;
          }
        }
      }
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
          SI && SI->getType()->isIntegerTy() && !SI->getType()->isIntegerTy(1)) {
        llvm::Value *SC = SI->getCondition();
        llvm::Value *TV = SI->getTrueValue();
        llvm::Value *FV = SI->getFalseValue();
        auto *CT = llvm::dyn_cast<llvm::ConstantInt>(TV);
        auto *CF = llvm::dyn_cast<llvm::ConstantInt>(FV);
        if (CT && CT->isZero()) {
          if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(FV);
              ZE && ZE->getSrcTy()->isIntegerTy(1) && ZE->hasOneUse() &&
              ZE->getDestTy() == SI->getType()) {
            auto *NotC = llvm::BinaryOperator::Create(
                llvm::Instruction::Xor, SC, llvm::ConstantInt::getTrue(I1Ty), "", SI);
            auto *AndI = llvm::BinaryOperator::Create(
                llvm::Instruction::And, ZE->getOperand(0), NotC, "", SI);
            auto *NewZE = new llvm::ZExtInst(AndI, SI->getType(), "", SI);
            SI->replaceAllUsesWith(NewZE);
            erase_inst_g(SI, It, BB);
            if (ZE->use_empty())
              erase_inst_g(ZE, It, BB);
            changed = true;
            continue;
          }
        } else if (CF && CF->isZero()) {
          if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(TV);
              ZE && ZE->getSrcTy()->isIntegerTy(1) && ZE->hasOneUse() &&
              ZE->getDestTy() == SI->getType()) {
            auto *AndI = llvm::BinaryOperator::Create(
                llvm::Instruction::And, ZE->getOperand(0), SC, "", SI);
            auto *NewZE = new llvm::ZExtInst(AndI, SI->getType(), "", SI);
            SI->replaceAllUsesWith(NewZE);
            erase_inst_g(SI, It, BB);
            if (ZE->use_empty())
              erase_inst_g(ZE, It, BB);
            changed = true;
            continue;
          }
        }
      }
    }
  }

  return changed;
}

/* --------------------------------------------------------------------------
 * G5: Pre-2h (nested same-cond select) + 2h (foldSelectOpOp BitCastInst,
 *     replaceInInstruction, FoldOpIntoSelect, SimplifyPHINode)
 * -------------------------------------------------------------------------- */
static bool fold_g5_nested_select_and_2h(
    llvm::Function &F,
    bool is_first_iter,
    bool allow_bc_commute,
    const llvm::DenseMap<const llvm::Value *, uint32_t> &orig_def_idx,
    const llvm::DenseMap<const llvm::Value *, uint32_t> &freed_by_phi_bc_idx,
    MaliICLineageMap *lineage) {
  bool changed = false;
  llvm::Type *F32Ty = llvm::Type::getFloatTy(F.getContext());
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());

  // Pre-2h: Nested same-condition i32 selects
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI || !SI->getType()->isIntegerTy(32))
        continue;
      llvm::Value *SC = SI->getCondition();
      llvm::Value *NTV = SI->getTrueValue();
      llvm::Value *NFV = SI->getFalseValue();
      bool rw = false;

      auto try_arm = [&](llvm::Value *AV, bool is_true) {
        auto *Inner = llvm::dyn_cast<llvm::SelectInst>(AV);
        if (!Inner || !Inner->getType()->isIntegerTy(32) ||
            Inner->getCondition() != SC)
          return;
        if (is_first_iter && !Inner->hasOneUse()) {
          bool has_bc_user = false;
          for (llvm::User *U : Inner->users()) {
            if (llvm::isa<llvm::BitCastInst>(U)) {
              has_bc_user = true;
              break;
            }
          }
          if (has_bc_user) {
            auto is_mu_bc = [](llvm::Value *X) {
              return llvm::isa<llvm::BitCastInst>(X) && !X->hasOneUse();
            };
            if (is_mu_bc(Inner->getTrueValue()) || is_mu_bc(Inner->getFalseValue()))
              return;
          }
        }
        if (!Inner->hasOneUse()) {
          auto is_1use_f2i = [](llvm::Value *X) {
            auto *BC = llvm::dyn_cast<llvm::BitCastInst>(X);
            return BC && BC->getSrcTy()->isFloatTy() && BC->getDestTy()->isIntegerTy(32) &&
                   BC->hasOneUse();
          };
          if (is_1use_f2i(Inner->getTrueValue()) && is_1use_f2i(Inner->getFalseValue()))
            return;
        }
        llvm::Value *Picked = is_true ? Inner->getTrueValue() : Inner->getFalseValue();
        if (Picked == Inner)
          return;
        if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(Picked);
            PBC && PBC->getSrcTy()->isFloatTy() && PBC->getDestTy()->isIntegerTy(32) &&
            llvm::isa<llvm::SelectInst>(PBC->getOperand(0)))
          return;
        if (is_true)
          NTV = Picked;
        else
          NFV = Picked;
        rw = true;
      };

      try_arm(SI->getTrueValue(), true);
      try_arm(SI->getFalseValue(), false);
      if (rw && NTV != NFV) {
        SI->setTrueValue(NTV);
        SI->setFalseValue(NFV);
        changed = true;
      }
    }
  }

  // 2h. Compute dead nested select uses & bc_i2f_in_fsel_pair
  llvm::DenseMap<llvm::Value *, unsigned> dead_nested_uses;
  auto norm_sel = [](llvm::SelectInst *S) -> std::tuple<llvm::Value *, llvm::Value *, llvm::Value *> {
    if (llvm::Value *Inner = match_xor_not(S->getCondition()))
      return {Inner, S->getFalseValue(), S->getTrueValue()};
    return {S->getCondition(), S->getTrueValue(), S->getFalseValue()};
  };
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI || !SI->getType()->isIntegerTy(32))
        continue;
      auto [nc, na, nb] = norm_sel(SI);
      if (auto *SA = llvm::dyn_cast<llvm::SelectInst>(na);
          SA && SA->getType()->isIntegerTy(32) && SA->hasOneUse()) {
        auto [ac, aa, ab] = norm_sel(SA);
        if (ac == nc && !llvm::isa<llvm::Constant>(ab))
          dead_nested_uses[ab]++;
      }
      if (auto *SB = llvm::dyn_cast<llvm::SelectInst>(nb);
          SB && SB->getType()->isIntegerTy(32) && SB->hasOneUse()) {
        auto [bc, ba, bb] = norm_sel(SB);
        if (bc == nc && !llvm::isa<llvm::Constant>(ba))
          dead_nested_uses[ba]++;
      }
    }
  }

  auto is_f2i_sel_2h = [&](llvm::Value *V) -> bool {
    auto *SI = llvm::dyn_cast<llvm::SelectInst>(V);
    if (!SI || !SI->getType()->isIntegerTy(32))
      return false;
    unsigned eff = SI->getNumUses() - std::min(SI->getNumUses(), dead_nested_uses.lookup(SI));
    if (eff != 1)
      return false;
    auto is_1u_f2i = [](llvm::Value *X) {
      auto *BC = llvm::dyn_cast<llvm::BitCastInst>(X);
      return BC && BC->getSrcTy()->isFloatTy() && BC->getDestTy()->isIntegerTy(32) &&
             BC->hasOneUse();
    };
    return is_1u_f2i(SI->getTrueValue()) || is_1u_f2i(SI->getFalseValue());
  };

  llvm::SmallPtrSet<llvm::BitCastInst *, 16> bc_i2f_in_fsel_pair;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI || !SI->getType()->isFloatTy())
        continue;
      auto *BCA = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BCB = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (BCA && BCB && BCA->getSrcTy()->isIntegerTy(32) && BCB->getSrcTy()->isIntegerTy(32) &&
          BCA->hasOneUse() && BCB->hasOneUse() &&
          !is_f2i_sel_2h(BCA->getOperand(0)) && !is_f2i_sel_2h(BCB->getOperand(0))) {
        bc_i2f_in_fsel_pair.insert(BCA);
        bc_i2f_in_fsel_pair.insert(BCB);
      }
    }
  }

  auto simplify_fbinop_arm = [&](llvm::Value *ArmV, llvm::Value *Cond, bool is_true) {
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(ArmV);
    if (!BO || !BO->hasOneUse() || !BO->getType()->isFloatTy())
      return;
    unsigned opc = BO->getOpcode();
    if (opc != llvm::Instruction::FMul && opc != llvm::Instruction::FAdd &&
        opc != llvm::Instruction::FSub)
      return;
    for (unsigned side = 0; side < 2; ++side) {
      if (auto *ISI = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(side));
          ISI && ISI->getType()->isFloatTy() && ISI->getCondition() == Cond &&
          ISI->hasOneUse()) {
        BO->setOperand(side, is_true ? ISI->getTrueValue() : ISI->getFalseValue());
      }
    }
  };

  llvm::DenseMap<const llvm::Value *, uint32_t> cur_ord;
  llvm::DenseMap<const llvm::Value *, unsigned> orig_uses_2h;
  {
    uint32_t o = 0;
    for (auto &BB : F)
      for (auto &I : BB) {
        cur_ord[&I] = o++;
        orig_uses_2h[&I] = I.getNumUses();
      }
  }

  llvm::DenseMap<llvm::Value *, llvm::SelectInst *> f2i_sel_2h;
  bool any_2h = false;

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      // 2h-A: bitcast float (select i1 C, float A, float B) to i32
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
          BC && BC->getSrcTy()->isFloatTy() && BC->getDestTy()->isIntegerTy(32)) {
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0));
            SI && SI->getType()->isFloatTy() && SI->hasOneUse()) {
          llvm::Value *SC = SI->getCondition();
          llvm::Value *SA = SI->getTrueValue();
          llvm::Value *SB = SI->getFalseValue();

          auto feeds_earlier_phi_i32 = [&](llvm::BitCastInst *BD) -> bool {
            uint32_t bd_o = cur_ord.lookup(BD);
            for (llvm::User *U : BD->users()) {
              if (auto *PN = llvm::dyn_cast<llvm::PHINode>(U);
                  PN && PN->getType()->isIntegerTy(32) && cur_ord.lookup(PN) < bd_o)
                return true;
            }
            return false;
          };

          auto sel_feeds_phi_i32 = [](llvm::SelectInst *S) -> bool {
            for (llvm::User *U : S->users()) {
              if (auto *PN = llvm::dyn_cast<llvm::PHINode>(U);
                  PN && PN->getType()->isIntegerTy(32))
                return true;
            }
            return false;
          };

          if (!is_fcmp_f32_cond(SC) && is_pos_zero_f32(SA) && !llvm::isa<llvm::Constant>(SB)) {
            if (auto *SBBC = llvm::dyn_cast<llvm::BitCastInst>(SB);
                SBBC && SBBC->getSrcTy()->isIntegerTy(32) && SBBC->getDestTy()->isFloatTy()) {
              auto *InnerS = llvm::dyn_cast<llvm::SelectInst>(SBBC->getOperand(0));
              if (is_first_iter ||
                  (InnerS && InnerS->getType()->isIntegerTy(32) &&
                   (!allow_bc_commute || sel_feeds_phi_i32(InnerS))))
                continue;
            }
            if (is_first_iter && feeds_earlier_phi_i32(BC))
              continue;
            simplify_fbinop_arm(SB, SC, false);
            auto *BCR = new llvm::BitCastInst(SB, I32Ty, "", BC);
            auto *NewSel = llvm::SelectInst::Create(SC, llvm::ConstantInt::get(I32Ty, 0), BCR, "", BC);
            record_lineage(lineage, NewSel, BC, nullptr);
            BC->replaceAllUsesWith(NewSel);
            erase_inst_g(BC, It, BB);
            if (SI->use_empty())
              erase_inst_g(SI, It, BB);
            any_2h = true;
            changed = true;
            continue;
          }
          if (!is_fcmp_f32_cond(SC) && is_pos_zero_f32(SB) && !llvm::isa<llvm::Constant>(SA)) {
            if (auto *SABC = llvm::dyn_cast<llvm::BitCastInst>(SA);
                SABC && SABC->getSrcTy()->isIntegerTy(32) && SABC->getDestTy()->isFloatTy()) {
              auto *InnerS = llvm::dyn_cast<llvm::SelectInst>(SABC->getOperand(0));
              if (InnerS && InnerS->getType()->isIntegerTy(32) &&
                  (!allow_bc_commute || sel_feeds_phi_i32(InnerS)))
                continue;
            }
            if (is_first_iter && feeds_earlier_phi_i32(BC))
              continue;
            simplify_fbinop_arm(SA, SC, true);
            auto *BCR = new llvm::BitCastInst(SA, I32Ty, "", BC);
            auto *NewSel = llvm::SelectInst::Create(SC, BCR, llvm::ConstantInt::get(I32Ty, 0), "", BC);
            record_lineage(lineage, NewSel, BC, nullptr);
            BC->replaceAllUsesWith(NewSel);
            erase_inst_g(BC, It, BB);
            if (SI->use_empty())
              erase_inst_g(SI, It, BB);
            any_2h = true;
            changed = true;
            continue;
          }

          auto *BCA = llvm::dyn_cast<llvm::BitCastInst>(SA);
          auto *BCB = llvm::dyn_cast<llvm::BitCastInst>(SB);
          bool fa_is_i2f = BCA && BCA->getSrcTy()->isIntegerTy(32) && BCA->getDestTy()->isFloatTy();
          bool fb_is_i2f = BCB && BCB->getSrcTy()->isIntegerTy(32) && BCB->getDestTy()->isFloatTy();
          bool fa_1bc = fa_is_i2f && BCA->hasOneUse();
          bool fb_1bc = fb_is_i2f && BCB->hasOneUse();
          bool fa_free = fa_is_i2f || f32_const_to_i32(SA, I32Ty) != nullptr;
          bool fb_free = fb_is_i2f || f32_const_to_i32(SB, I32Ty) != nullptr;
          bool no_fmf = !SI->getFastMathFlags().any() && !SI->hasMetadata("mali.fmf.malinnan");
          if (fa_1bc || fb_1bc || (fa_free && fb_free && no_fmf)) {
            llvm::Value *IA = nullptr;
            if (fa_is_i2f)
              IA = BCA->getOperand(0);
            else if (llvm::Constant *C = f32_const_to_i32(SA, I32Ty))
              IA = C;
            else
              IA = new llvm::BitCastInst(SA, I32Ty, "", BC);

            llvm::Value *IB = nullptr;
            if (fb_is_i2f)
              IB = BCB->getOperand(0);
            else if (llvm::Constant *C = f32_const_to_i32(SB, I32Ty))
              IB = C;
            else
              IB = new llvm::BitCastInst(SB, I32Ty, "", BC);

            auto *NewSel = llvm::SelectInst::Create(SC, IA, IB, "", BC);
            record_lineage(lineage, NewSel, BC, nullptr);
            BC->replaceAllUsesWith(NewSel);
            erase_inst_g(BC, It, BB);
            if (SI->use_empty())
              erase_inst_g(SI, It, BB);
            if (fa_1bc && BCA->use_empty())
              erase_inst_g(BCA, It, BB);
            if (fb_1bc && BCB->use_empty())
              erase_inst_g(BCB, It, BB);
            any_2h = true;
            changed = true;
            continue;
          }
        }
      }

      // 2h-B: bitcast i32 (select i1 C, i32 A, i32 B) to float OR immediate cancel
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
          BC && BC->getSrcTy()->isIntegerTy(32) && BC->getDestTy()->isFloatTy()) {
        llvm::Value *Src = BC->getOperand(0);
        if (auto f_it = f2i_sel_2h.find(Src); f_it != f2i_sel_2h.end()) {
          BC->replaceAllUsesWith(f_it->second);
          erase_inst_g(BC, It, BB);
          any_2h = true;
          changed = true;
          continue;
        }
        if (!bc_i2f_in_fsel_pair.count(BC)) {
          if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Src);
              SI && SI->getType()->isIntegerTy(32) && SI->hasOneUse()) {
            llvm::Value *SC = SI->getCondition();
            llvm::Value *SA = SI->getTrueValue();
            llvm::Value *SB = SI->getFalseValue();

            bool a_const = i32_const_to_f32(SA, F32Ty) != nullptr;
            bool b_const = i32_const_to_f32(SB, F32Ty) != nullptr;
            uint32_t bd_orig = orig_def_idx.count(BC) ? orig_def_idx.lookup(BC) : 1000000000u;

            auto *BCA = llvm::dyn_cast<llvm::BitCastInst>(SA);
            auto *BCB = llvm::dyn_cast<llvm::BitCastInst>(SB);
            bool a_is_f2i = BCA && BCA->getSrcTy()->isFloatTy() && BCA->getDestTy()->isIntegerTy(32);
            bool b_is_f2i = BCB && BCB->getSrcTy()->isFloatTy() && BCB->getDestTy()->isIntegerTy(32);
            bool a_1bc = a_is_f2i && orig_uses_2h.lookup(BCA) == 1 &&
                         (!freed_by_phi_bc_idx.count(SA) || bd_orig >= freed_by_phi_bc_idx.lookup(SA));
            bool b_1bc = b_is_f2i && orig_uses_2h.lookup(BCB) == 1 &&
                         (!freed_by_phi_bc_idx.count(SB) || bd_orig >= freed_by_phi_bc_idx.lookup(SB));
            bool a_phi = llvm::isa<llvm::PHINode>(SA) && SA->getType()->isIntegerTy(32) &&
                         orig_uses_2h.lookup(SA) == 1;
            bool b_phi = llvm::isa<llvm::PHINode>(SB) && SB->getType()->isIntegerTy(32) &&
                         orig_uses_2h.lookup(SB) == 1;

            bool cross_blk_defer =
                is_first_iter && a_1bc && b_1bc &&
                ((BCA->getParent() != &BB && orig_uses_2h.lookup(BCA->getOperand(0)) == 2) ||
                 (BCB->getParent() != &BB && orig_uses_2h.lookup(BCB->getOperand(0)) == 2));

            bool is_spf_fmin = false;
            if (a_is_f2i && b_is_f2i) {
              llvm::Value *FA = BCA->getOperand(0);
              llvm::Value *FB = BCB->getOperand(0);
              llvm::Value *FL = nullptr, *FR = nullptr;
              if (is_fcmp_olt_nsz_nan(SC, FL, FR) && FA == FL && FB == FR)
                is_spf_fmin = true;
              else if (llvm::Value *Inv = match_xor_not(SC);
                       Inv && is_fcmp_olt_nsz_nan(Inv, FL, FR) && FA == FR && FB == FL)
                is_spf_fmin = true;
            }

            bool cond_is_i32_cmp = is_same_ty_icmp_i32(SC);
            bool fold_ok =
                (((a_const || a_is_f2i) && (b_const || b_is_f2i) &&
                  (((a_const || b_const) && !cond_is_i32_cmp) || a_1bc || b_1bc || is_spf_fmin)) ||
                 a_1bc || b_1bc ||
                 (a_phi && (b_const || b_is_f2i) && !cond_is_i32_cmp) ||
                 (b_phi && (a_const || a_is_f2i) && !cond_is_i32_cmp));

            auto same_or_inv = [&](llvm::Value *C1, llvm::Value *C2) {
              return C1 == C2 || match_xor_not(C1) == C2 || match_xor_not(C2) == C1;
            };
            bool other_same_cond_sel = false;
            if (a_1bc && !b_1bc) {
              if (auto *OS = llvm::dyn_cast<llvm::SelectInst>(SB);
                  OS && OS->getType()->isIntegerTy(32) && same_or_inv(OS->getCondition(), SC))
                other_same_cond_sel = true;
            } else if (b_1bc && !a_1bc) {
              if (auto *OS = llvm::dyn_cast<llvm::SelectInst>(SA);
                  OS && OS->getType()->isIntegerTy(32) && same_or_inv(OS->getCondition(), SC))
                other_same_cond_sel = true;
            }

            // Triangle-merge select check
            bool is_tri_merge = false;
            if (!(a_1bc && b_1bc) && SI->getParent() == &BB) {
              auto arm_in_bb = [&](llvm::Value *V) {
                auto *VI = llvm::dyn_cast<llvm::Instruction>(V);
                return VI && VI->getParent() == &BB;
              };
              if (!arm_in_bb(SA) && !arm_in_bb(SB)) {
                llvm::SmallVector<llvm::BasicBlock *, 4> preds(llvm::pred_begin(&BB),
                                                               llvm::pred_end(&BB));
                if (preds.size() == 2) {
                  for (int sw = 0; sw < 2; ++sw) {
                    llvm::BasicBlock *PA = preds[sw];
                    llvm::BasicBlock *PB = preds[1 - sw];
                    if (is_uncond_branch_to(PB, &BB)) {
                      if (auto *BrA = llvm::dyn_cast_or_null<llvm::BranchInst>(PA->getTerminator());
                          BrA && BrA->isConditional()) {
                        llvm::BasicBlock *S0 = BrA->getSuccessor(0);
                        llvm::BasicBlock *S1 = BrA->getSuccessor(1);
                        if ((S0 == PB && S1 == &BB) || (S0 == &BB && S1 == PB)) {
                          if (same_or_inv(BrA->getCondition(), SC)) {
                            is_tri_merge = true;
                            break;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }

            if (!cross_blk_defer && !other_same_cond_sel && !is_tri_merge && fold_ok) {
              bool need_pre = false;
              llvm::Value *FA = nullptr;
              if (a_is_f2i)
                FA = BCA->getOperand(0);
              else if (llvm::Constant *C = i32_const_to_f32(SA, F32Ty))
                FA = C;
              else {
                FA = new llvm::BitCastInst(SA, F32Ty, "", BC);
                need_pre = true;
              }

              llvm::Value *FB = nullptr;
              if (b_is_f2i)
                FB = BCB->getOperand(0);
              else if (llvm::Constant *C = i32_const_to_f32(SB, F32Ty))
                FB = C;
              else {
                FB = new llvm::BitCastInst(SB, F32Ty, "", BC);
                need_pre = true;
              }

              simplify_fbinop_arm(FA, SC, true);
              simplify_fbinop_arm(FB, SC, false);

              bool a_1bc_orig = a_is_f2i && orig_uses_2h.lookup(BCA) == 1;
              bool b_1bc_orig = b_is_f2i && orig_uses_2h.lookup(BCB) == 1;
              llvm::Instruction *InsPt =
                  (a_1bc_orig && b_1bc_orig && !need_pre) ? static_cast<llvm::Instruction *>(SI)
                                                          : static_cast<llvm::Instruction *>(BC);
              auto *NewSel = llvm::SelectInst::Create(SC, FA, FB, "", InsPt);
              record_lineage(lineage, NewSel, BC, nullptr);
              BC->replaceAllUsesWith(NewSel);
              erase_inst_g(BC, It, BB);
              if (SI->use_empty())
                erase_inst_g(SI, It, BB);
              if (a_1bc && BCA->use_empty())
                erase_inst_g(BCA, It, BB);
              if (b_1bc && BCB->use_empty())
                erase_inst_g(BCB, It, BB);
              any_2h = true;
              changed = true;
              continue;
            }
          }
        }
      }

      // 2h-C: select i1 C, i32 (bitcast float %a), i32 (bitcast float %b)
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
          SI && SI->getType()->isIntegerTy(32)) {
        auto *BCA = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
        auto *BCB = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
        if (BCA && BCB && BCA->getSrcTy()->isFloatTy() && BCA->getDestTy()->isIntegerTy(32) &&
            BCB->getSrcTy()->isFloatTy() && BCB->getDestTy()->isIntegerTy(32) &&
            (f2i_sel_2h.count(BCA) ? BCA->hasOneUse() : orig_uses_2h.lookup(BCA) == 1) &&
            (f2i_sel_2h.count(BCB) ? BCB->hasOneUse() : orig_uses_2h.lookup(BCB) == 1)) {
          if (!(is_first_iter &&
                ((BCA->getParent() != &BB && orig_uses_2h.lookup(BCA->getOperand(0)) == 2) ||
                 (BCB->getParent() != &BB && orig_uses_2h.lookup(BCB->getOperand(0)) == 2)))) {
            llvm::Value *SC = SI->getCondition();
            llvm::Value *FA = BCA->getOperand(0);
            llvm::Value *FB = BCB->getOperand(0);
            if (auto *FSA = llvm::dyn_cast<llvm::SelectInst>(FA);
                FSA && FSA->getType()->isFloatTy() && FSA->getCondition() == SC)
              FA = FSA->getTrueValue();
            if (auto *FSB = llvm::dyn_cast<llvm::SelectInst>(FB);
                FSB && FSB->getType()->isFloatTy() && FSB->getCondition() == SC)
              FB = FSB->getFalseValue();
            auto *FSel = llvm::SelectInst::Create(SC, FA, FB, "", SI);
            auto *NewBC = new llvm::BitCastInst(FSel, I32Ty, "", SI);
            f2i_sel_2h[NewBC] = FSel;
            SI->replaceAllUsesWith(NewBC);
            erase_inst_g(SI, It, BB);
            if (BCA->use_empty())
              erase_inst_g(BCA, It, BB);
            if (BCB->use_empty())
              erase_inst_g(BCB, It, BB);
            any_2h = true;
            changed = true;
            continue;
          }
        }
      }

      // 2h-D: select i1 C, float (bitcast i32 %a), float (bitcast i32 %b)
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
          SI && SI->getType()->isFloatTy() && !SI->getFastMathFlags().any() &&
          !SI->hasMetadata("mali.fmf.malinnan")) {
        auto *BCA = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
        auto *BCB = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
        if (BCA && BCB && bc_i2f_in_fsel_pair.count(BCA) && bc_i2f_in_fsel_pair.count(BCB) &&
            BCA->hasOneUse() && BCB->hasOneUse()) {
          auto *ISel = llvm::SelectInst::Create(
              SI->getCondition(), BCA->getOperand(0), BCB->getOperand(0), "", SI);
          auto *NewBC = new llvm::BitCastInst(ISel, F32Ty, "", SI);
          SI->replaceAllUsesWith(NewBC);
          erase_inst_g(SI, It, BB);
          if (BCA->use_empty())
            erase_inst_g(BCA, It, BB);
          if (BCB->use_empty())
            erase_inst_g(BCB, It, BB);
          any_2h = true;
          changed = true;
          continue;
        }
      }

      // 2h-E: SimplifyPHINode (all non-self incoming values identical)
      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(&I)) {
        llvm::Value *Common = nullptr;
        bool all_same = true;
        for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
          llvm::Value *V = PN->getIncomingValue(k);
          if (V == PN)
            continue;
          if (!Common)
            Common = V;
          else if (Common != V) {
            all_same = false;
            break;
          }
        }
        if (all_same && Common) {
          PN->replaceAllUsesWith(Common);
          erase_inst_g(PN, It, BB);
          any_2h = true;
          changed = true;
          continue;
        }
      }
    }
  }

  if (any_2h) {
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction &I = *It++;
        auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I);
        if (!BC || !BC->getSrcTy()->isIntegerTy(32) || !BC->getDestTy()->isFloatTy())
          continue;
        if (auto *InBC = llvm::dyn_cast<llvm::BitCastInst>(BC->getOperand(0));
            InBC && InBC->getSrcTy()->isFloatTy() && InBC->getDestTy()->isIntegerTy(32)) {
          BC->replaceAllUsesWith(InBC->getOperand(0));
          erase_inst_g(BC, It, BB);
        }
      }
    }
  }

  return changed;
}

/* --------------------------------------------------------------------------
 * G6: 2i0 (or/shl select + 16-bit pack), 2i (fpext/sext/shl/trunc),
 *     (h3) generic foldPHIArgOpIntoPHI(BitCastInst)
 * -------------------------------------------------------------------------- */
static bool fold_g6_pack_casts_and_h3_phi_bc(llvm::Function &F,
                                             bool after_pilot) {
  bool changed = false;
  llvm::Type *F32Ty = llvm::Type::getFloatTy(F.getContext());
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(F.getContext());
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(F.getContext());

  // 2i0: foldBinOpIntoSelect(or/shl) & 16-bit packed or(shl(hi, 16), zext16(lo))
  llvm::DenseMap<llvm::Value *, std::pair<llvm::Value *, llvm::Value *>> or_pack16;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          BO && BO->getType()->isIntegerTy(32)) {
        unsigned opc = BO->getOpcode();
        if (opc == llvm::Instruction::Shl) {
          auto *K = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          if (K && K->equalsInt(16)) {
            if (auto p_it = or_pack16.find(BO->getOperand(0)); p_it != or_pack16.end()) {
              auto *NewShl = llvm::BinaryOperator::Create(
                  llvm::Instruction::Shl, p_it->second.second, K, "", BO);
              NewShl->setHasNoUnsignedWrap(true);
              BO->replaceAllUsesWith(NewShl);
              erase_inst_g(BO, It, BB);
              changed = true;
              continue;
            }
          }
          if (K) {
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(0));
                SI && SI->getType()->isIntegerTy(32) && SI->hasOneUse()) {
              auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
              auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
              if (CF && CF->isZero() && !llvm::isa<llvm::Constant>(SI->getTrueValue())) {
                auto *NewShl = llvm::BinaryOperator::Create(
                    llvm::Instruction::Shl, SI->getTrueValue(), K, "", BO);
                auto *NewSel = llvm::SelectInst::Create(
                    SI->getCondition(), NewShl, llvm::ConstantInt::get(I32Ty, 0), "", BO);
                BO->replaceAllUsesWith(NewSel);
                erase_inst_g(BO, It, BB);
                if (SI->use_empty())
                  erase_inst_g(SI, It, BB);
                changed = true;
                continue;
              }
              if (CT && CT->isZero() && !llvm::isa<llvm::Constant>(SI->getFalseValue())) {
                auto *NewShl = llvm::BinaryOperator::Create(
                    llvm::Instruction::Shl, SI->getFalseValue(), K, "", BO);
                auto *NewSel = llvm::SelectInst::Create(
                    SI->getCondition(), llvm::ConstantInt::get(I32Ty, 0), NewShl, "", BO);
                BO->replaceAllUsesWith(NewSel);
                erase_inst_g(BO, It, BB);
                if (SI->use_empty())
                  erase_inst_g(SI, It, BB);
                changed = true;
                continue;
              }
            }
          }
        } else if (opc == llvm::Instruction::Or) {
          if (auto *C2 = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(0));
                SI && SI->getType()->isIntegerTy(32) && SI->hasOneUse()) {
              auto *CT = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
              auto *CF = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
              if (CT && !llvm::isa<llvm::Constant>(SI->getFalseValue())) {
                auto *FoldC = llvm::ConstantInt::get(I32Ty, CT->getValue() | C2->getValue());
                auto *NewOr = llvm::BinaryOperator::Create(
                    llvm::Instruction::Or, SI->getFalseValue(), C2, "", BO);
                auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), FoldC, NewOr, "", BO);
                BO->replaceAllUsesWith(NewSel);
                erase_inst_g(BO, It, BB);
                if (SI->use_empty())
                  erase_inst_g(SI, It, BB);
                changed = true;
                continue;
              }
              if (CF && !llvm::isa<llvm::Constant>(SI->getTrueValue())) {
                auto *FoldC = llvm::ConstantInt::get(I32Ty, CF->getValue() | C2->getValue());
                auto *NewOr = llvm::BinaryOperator::Create(
                    llvm::Instruction::Or, SI->getTrueValue(), C2, "", BO);
                auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), NewOr, FoldC, "", BO);
                BO->replaceAllUsesWith(NewSel);
                erase_inst_g(BO, It, BB);
                if (SI->use_empty())
                  erase_inst_g(SI, It, BB);
                changed = true;
                continue;
              }
            }
          }
          auto match_shl16 = [](llvm::Value *V) -> llvm::Value * {
            auto *S = llvm::dyn_cast<llvm::BinaryOperator>(V);
            if (S && S->getOpcode() == llvm::Instruction::Shl) {
              if (auto *K = llvm::dyn_cast<llvm::ConstantInt>(S->getOperand(1));
                  K && K->equalsInt(16))
                return S->getOperand(0);
            }
            return nullptr;
          };
          auto is_zext16 = [](llvm::Value *V) -> bool {
            auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(V);
            return ZE && ZE->getSrcTy()->isIntegerTy(16) && ZE->getDestTy()->isIntegerTy(32);
          };
          if (llvm::Value *Hi = match_shl16(BO->getOperand(0)); Hi && is_zext16(BO->getOperand(1)))
            or_pack16[BO] = {Hi, BO->getOperand(1)};
          else if (llvm::Value *Hi2 = match_shl16(BO->getOperand(1)); Hi2 && is_zext16(BO->getOperand(0)))
            or_pack16[BO] = {Hi2, BO->getOperand(0)};
        } else if (opc == llvm::Instruction::LShr) {
          if (auto *K = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
              K && K->equalsInt(16) && BO->hasOneUse()) {
            if (auto p_it = or_pack16.find(BO->getOperand(0)); p_it != or_pack16.end()) {
              if (auto *Tr = llvm::dyn_cast<llvm::TruncInst>(*BO->user_begin());
                  Tr && Tr->getSrcTy()->isIntegerTy(32) && Tr->getDestTy()->isIntegerTy(16)) {
                Tr->setOperand(0, p_it->second.first);
                erase_inst_g(BO, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
      }
    }
  }

  // 2i: compute trailing zeros map for i32 values
  llvm::DenseMap<llvm::Value *, uint32_t> tz_map;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (!I.getType()->isIntegerTy(32))
        continue;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        unsigned opc = BO->getOpcode();
        if (opc == llvm::Instruction::Shl) {
          if (auto *K = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1)))
            tz_map[BO] = static_cast<uint32_t>(K->getZExtValue());
        } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Or) {
          uint32_t tza = tz_map.lookup(BO->getOperand(0));
          if (tza > 0) {
            uint32_t tzb = 0;
            if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1)))
              tzb = count_trailing_zeros_u32(static_cast<uint32_t>(C->getZExtValue()));
            else
              tzb = tz_map.lookup(BO->getOperand(1));
            if (std::min(tza, tzb) > 0)
              tz_map[BO] = std::min(tza, tzb);
          }
        } else if (opc == llvm::Instruction::And) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
            uint32_t mv = static_cast<uint32_t>(C->getZExtValue());
            if (mv)
              tz_map[BO] = count_trailing_zeros_u32(mv);
          }
        } else if (opc == llvm::Instruction::Mul) {
          uint32_t tza = tz_map.lookup(BO->getOperand(0));
          uint32_t tzb = 0;
          if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1)))
            tzb = count_trailing_zeros_u32(static_cast<uint32_t>(C->getZExtValue()));
          else
            tzb = tz_map.lookup(BO->getOperand(1));
          uint32_t tzm = std::min<uint32_t>(32, tza + tzb);
          if (tzm > 0)
            tz_map[BO] = tzm;
        }
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        auto get_tz = [&](llvm::Value *V) -> uint32_t {
          if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(V); C && C->isZero())
            return 32;
          return tz_map.lookup(V);
        };
        uint32_t t = std::min(get_tz(SI->getTrueValue()), get_tz(SI->getFalseValue()));
        if (t > 0)
          tz_map[SI] = t;
      }
    }
  }

  // 2i: Rule 1 (fpext half->float), Rule 2a (sext->zext), Rule 2b (shl i64), Rule 3 (trunc mul)
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      // Rule 1: fpext half -> float
      if (auto *FPE = llvm::dyn_cast<llvm::FPExtInst>(&I);
          FPE && FPE->getSrcTy()->isHalfTy() && FPE->getDestTy()->isFloatTy()) {
        if (auto *PN = llvm::dyn_cast<llvm::PHINode>(FPE->getOperand(0));
            PN && PN->hasOneUse()) {
          llvm::SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>, 8> conv;
          bool all_c = true;
          for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
            llvm::Constant *CF = half_const_to_f32(PN->getIncomingValue(k), F32Ty);
            if (!CF) {
              all_c = false;
              break;
            }
            conv.push_back({CF, PN->getIncomingBlock(k)});
          }
          if (all_c && !conv.empty()) {
            auto *NewPN = llvm::PHINode::Create(F32Ty, conv.size(), "", PN);
            for (auto &[v, b] : conv)
              NewPN->addIncoming(v, b);
            FPE->replaceAllUsesWith(NewPN);
            erase_inst_g(FPE, It, BB);
            if (PN->use_empty())
              erase_inst_g(PN, It, BB);
            changed = true;
            continue;
          }
        }
        if (!after_pilot) {
          if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(FPE->getOperand(0));
              SI && SI->hasOneUse()) {
            llvm::Value *SA = SI->getTrueValue();
            llvm::Value *SB = SI->getFalseValue();
            auto shares_nested = [](llvm::Value *InnerV, llvm::Value *OtherV) {
              auto *IS = llvm::dyn_cast<llvm::SelectInst>(InnerV);
              return IS && IS->hasOneUse() &&
                     (IS->getTrueValue() == OtherV || IS->getFalseValue() == OtherV);
            };
            if (!shares_nested(SB, SA) && !shares_nested(SA, SB)) {
              llvm::Constant *CA = half_const_to_f32(SA, F32Ty);
              llvm::Constant *CB = half_const_to_f32(SB, F32Ty);
              if ((CA != nullptr) != (CB != nullptr)) {
                llvm::Value *FA = CA ? static_cast<llvm::Value *>(CA)
                                     : static_cast<llvm::Value *>(new llvm::FPExtInst(SA, F32Ty, "", FPE));
                llvm::Value *FB = CB ? static_cast<llvm::Value *>(CB)
                                     : static_cast<llvm::Value *>(new llvm::FPExtInst(SB, F32Ty, "", FPE));
                auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), FA, FB, "", FPE);
                FPE->replaceAllUsesWith(NewSel);
                erase_inst_g(FPE, It, BB);
                if (SI->use_empty())
                  erase_inst_g(SI, It, BB);
                changed = true;
                continue;
              }
            }
          }
        }
      }

      // Rule 2a: sext i32 %v to i64 -> zext i32 %v to i64 when sign bit known 0
      if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(&I);
          SE && SE->getSrcTy()->isIntegerTy(32) && SE->getDestTy()->isIntegerTy(64)) {
        bool sign_zero = false;
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(SE->getOperand(0))) {
          if (BO->getOpcode() == llvm::Instruction::LShr) {
            if (auto *K = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
                K && K->getZExtValue() >= 1)
              sign_zero = true;
          } else if (BO->getOpcode() == llvm::Instruction::And) {
            if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
                C && !C->isNegative() && C->getZExtValue() <= 0x7FFFFFFFull)
              sign_zero = true;
          }
        }
        if (sign_zero) {
          auto *ZE = new llvm::ZExtInst(SE->getOperand(0), I64Ty, "", SE);
          SE->replaceAllUsesWith(ZE);
          erase_inst_g(SE, It, BB);
          changed = true;
          continue;
        }
      }

      // Rule 2b: shl i64 (zext i32 (lshr/and)), K
      if (auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          Shl && Shl->getOpcode() == llvm::Instruction::Shl && Shl->getType()->isIntegerTy(64)) {
        auto *K = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
        auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(Shl->getOperand(0));
        if (K && ZE && ZE->getSrcTy()->isIntegerTy(32) && ZE->hasOneUse()) {
          uint64_t k64 = K->getZExtValue();
          if (auto *LShr = llvm::dyn_cast<llvm::BinaryOperator>(ZE->getOperand(0));
              LShr && LShr->getOpcode() == llvm::Instruction::LShr) {
            if (auto *LK = llvm::dyn_cast<llvm::ConstantInt>(LShr->getOperand(1));
                LK && LK->getZExtValue() == k64 &&
                tz_map.lookup(LShr->getOperand(0)) >= k64) {
              auto *NewZE = new llvm::ZExtInst(LShr->getOperand(0), I64Ty, "", Shl);
              Shl->replaceAllUsesWith(NewZE);
              erase_inst_g(Shl, It, BB);
              if (ZE->use_empty())
                erase_inst_g(ZE, It, BB);
              if (LShr->use_empty())
                erase_inst_g(LShr, It, BB);
              changed = true;
              continue;
            }
          }
          if (auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(ZE->getOperand(0));
              AndI && AndI->getOpcode() == llvm::Instruction::And &&
              AndI->hasOneUse() && k64 >= 1 && k64 <= 31) {
            if (auto *AC = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
                AC && AC->getZExtValue() == ((1ull << (32 - k64)) - 1ull)) {
              auto *Sh32 = llvm::BinaryOperator::Create(
                  llvm::Instruction::Shl, AndI->getOperand(0),
                  llvm::ConstantInt::get(I32Ty, k64), "", Shl);
              auto *NewZE = new llvm::ZExtInst(Sh32, I64Ty, "", Shl);
              Shl->replaceAllUsesWith(NewZE);
              erase_inst_g(Shl, It, BB);
              if (ZE->use_empty())
                erase_inst_g(ZE, It, BB);
              if (AndI->use_empty())
                erase_inst_g(AndI, It, BB);
              changed = true;
              continue;
            }
          }
        }
      }

      // Rule 3: trunc i32 (mul i32 (zext i16 a), (zext i16 b)) to i16 -> mul i16 a, b
      if (auto *Tr = llvm::dyn_cast<llvm::TruncInst>(&I);
          Tr && Tr->getSrcTy()->isIntegerTy(32) && Tr->getDestTy()->isIntegerTy(16)) {
        if (auto *Mul = llvm::dyn_cast<llvm::BinaryOperator>(Tr->getOperand(0));
            Mul && Mul->getOpcode() == llvm::Instruction::Mul && Mul->hasOneUse()) {
          auto *ZA = llvm::dyn_cast<llvm::ZExtInst>(Mul->getOperand(0));
          auto *ZB = llvm::dyn_cast<llvm::ZExtInst>(Mul->getOperand(1));
          if (ZA && ZB && ZA->getSrcTy()->isIntegerTy(16) && ZB->getSrcTy()->isIntegerTy(16)) {
            auto *NewMul = llvm::BinaryOperator::Create(
                llvm::Instruction::Mul, ZA->getOperand(0), ZB->getOperand(0), "", Tr);
            Tr->replaceAllUsesWith(NewMul);
            erase_inst_g(Tr, It, BB);
            if (Mul->use_empty())
              erase_inst_g(Mul, It, BB);
            if (ZA->use_empty())
              erase_inst_g(ZA, It, BB);
            if (ZB->use_empty())
              erase_inst_g(ZB, It, BB);
            changed = true;
            continue;
          }
        }
      }
    }
  }

  // (h3) Generic foldPHIArgOpIntoPHI for bitcast (all incoming bitcast T1->T2, all uses bitcast T2->T1)
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      auto *PN = llvm::dyn_cast<llvm::PHINode>(&I);
      if (!PN)
        break;
      llvm::Type *T2 = PN->getType();
      llvm::Type *T1 = nullptr;
      bool unique_t1 = true;
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(PN->getIncomingValue(k));
            BC && BC->getDestTy() == T2) {
          if (!T1)
            T1 = BC->getSrcTy();
          else if (T1 != BC->getSrcTy()) {
            unique_t1 = false;
            break;
          }
        }
      }
      if (!unique_t1 || !T1 || T1 == T2)
        continue;

      llvm::SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>, 8> new_arms;
      bool ok = true;
      for (unsigned k = 0; k < PN->getNumIncomingValues(); ++k) {
        llvm::Value *PV = PN->getIncomingValue(k);
        llvm::BasicBlock *PB = PN->getIncomingBlock(k);
        if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(PV);
            BC && BC->getDestTy() == T2 && BC->getSrcTy() == T1) {
          new_arms.push_back({BC->getOperand(0), PB});
        } else if (llvm::isa<llvm::PoisonValue>(PV)) {
          new_arms.push_back({llvm::PoisonValue::get(T1), PB});
        } else if (llvm::isa<llvm::UndefValue>(PV)) {
          new_arms.push_back({llvm::UndefValue::get(T1), PB});
        } else if (T2->isIntegerTy(32) && T1->isFloatTy()) {
          if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(PV); CI && CI->isZero())
            new_arms.push_back({llvm::ConstantFP::get(F32Ty, 0.0), PB});
          else {
            ok = false;
            break;
          }
        } else if (T2->isFloatTy() && T1->isIntegerTy(32)) {
          if (is_pos_zero_f32(PV))
            new_arms.push_back({llvm::ConstantInt::get(I32Ty, 0), PB});
          else {
            ok = false;
            break;
          }
        } else {
          ok = false;
          break;
        }
      }
      if (!ok || new_arms.empty())
        continue;

      llvm::SmallVector<llvm::BitCastInst *, 4> bc_uses;
      bool all_bc = true;
      for (llvm::User *U : PN->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (UBC && UBC->getSrcTy() == T2 && UBC->getDestTy() == T1)
          bc_uses.push_back(UBC);
        else {
          all_bc = false;
          break;
        }
      }
      if (!all_bc || bc_uses.empty())
        continue;

      auto *NewPN = llvm::PHINode::Create(T1, new_arms.size(), "", PN);
      for (auto &[v, b] : new_arms)
        NewPN->addIncoming(v, b);
      for (llvm::BitCastInst *UBC : bc_uses) {
        UBC->replaceAllUsesWith(NewPN);
        erase_inst_g(UBC, It, BB);
      }
      erase_inst_g(PN, It, BB);
      changed = true;
    }
  }

  return changed;
}

}  // namespace

bool run_mali_ic_g_folds(llvm::Function &F,
                         bool is_first_iter,
                         bool allow_bc_commute,
                         bool after_pilot,
                         MaliICLineageMap *lineage) {
  bool changed = false;
  llvm::DenseMap<const llvm::Value *, uint32_t> orig_def_idx;
  llvm::DenseMap<const llvm::Value *, uint32_t> freed_by_phi_bc_idx;

  changed |= fold_g1_bitcast_chains_and_select_phi(F, is_first_iter, orig_def_idx,
                                                   freed_by_phi_bc_idx, lineage);
  changed |= fold_g2_integer_typed_phi_web_and_selects(F, lineage);
  changed |= fold_g3_op_into_phi_and_phi_arg_op(F, is_first_iter);
  changed |= fold_g4_zext_icmp_xor_phi_and_select_ext(F);
  changed |= fold_g5_nested_select_and_2h(F, is_first_iter, allow_bc_commute,
                                          orig_def_idx, freed_by_phi_bc_idx, lineage);
  changed |= fold_g6_pack_casts_and_h3_phi_bc(F, after_pilot);
  if (changed)
    sweep_dead_g(F, /*keep_select=*/!allow_bc_commute);
  return changed;
}

}  // namespace pyllvm::newpm
