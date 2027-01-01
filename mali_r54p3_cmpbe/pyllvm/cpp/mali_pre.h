#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace pyllvm_mali {

/* Mali::MaliPRE (libGLES_mali.so 0x01f62700 / GVNPass::performScalarPRE 0x028d4110).
 *
 * Standalone scalar PRE + critical-edge splitting pass executed immediately
 * before GVNPass (which runs with scalar PRE disabled). Hoists pure operations
 * consuming a dominating PHI whose incoming values simplify on all-but-one
 * predecessor into the sole non-simplifying predecessor (splitting critical
 * edges when required) and inserts the resulting PHI right after the source PHI.
 */
struct MaliPREPass : public llvm::PassInfoMixin<MaliPREPass> {

  enum class CandKind {
    FNegFAdd,
    FAddConst,
    FAddInv,
    AddConst,
    SelectCPhi,
    SelectPhiC,
  };

  struct Candidate {
    CandKind Kind;
    llvm::Instruction *OrigInst = nullptr;
    llvm::PHINode *Phi = nullptr;
    llvm::Value *InvOrConst = nullptr;  // inv/const for fadd/add/select
    llvm::Value *Cond = nullptr;        // select condition
    llvm::BasicBlock *NonZeroPred = nullptr;
    llvm::Value *NonZeroVal = nullptr;
    llvm::Instruction *AuxDeadInst = nullptr;  // single-use fneg or xor-not
    llvm::Value *AuxXorSrc = nullptr;
  };

  static bool isZeroFP(const llvm::Value *V) {
    if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V)) {
      return CFP->isZero();
    }
    return false;
  }

  static unsigned getSuccCount(const llvm::BasicBlock *BB) {
    const llvm::Instruction *T = BB->getTerminator();
    if (!T)
      return 0;
    return T->getNumSuccessors();
  }

  static bool isSingleUncondBranch(const llvm::BasicBlock *BB) {
    auto *BI = llvm::dyn_cast_or_null<llvm::BranchInst>(BB->getTerminator());
    return BI && BI->isUnconditional();
  }

  static bool strictlyDominatesDef(const llvm::DominatorTree &DT,
                                   const llvm::Value *V,
                                   const llvm::BasicBlock *TargetBB) {
    auto *I = llvm::dyn_cast<llvm::Instruction>(V);
    if (!I)
      return true;  // Constant or Argument dominates all blocks.
    const llvm::BasicBlock *DefBB = I->getParent();
    return DefBB != TargetBB && DT.dominates(DefBB, TargetBB);
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM) {
    if (F.size() < 2)
      return llvm::PreservedAnalyses::all();

    llvm::DominatorTree &DT = FAM.getResult<llvm::DominatorTreeAnalysis>(F);
    std::vector<Candidate> Cands;

    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        // 1. select i1 %cond, C, %phi  or  select i1 %cond, %phi, C
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          llvm::Type *Ty = SI->getType();
          if (!Ty->isFloatTy() && !Ty->isHalfTy() && !Ty->isIntegerTy(32))
            continue;
          llvm::Value *Cond = SI->getCondition();
          llvm::Value *TV = SI->getTrueValue();
          llvm::Value *FV = SI->getFalseValue();

          for (int Pass = 0; Pass < 2; ++Pass) {
            bool PhiIsFalse = (Pass == 0);
            llvm::Value *ConstOp = PhiIsFalse ? TV : FV;
            llvm::Value *PhiOp = PhiIsFalse ? FV : TV;
            auto *PN = llvm::dyn_cast<llvm::PHINode>(PhiOp);
            auto *ConstVal = llvm::dyn_cast<llvm::Constant>(ConstOp);
            if (!PN || !ConstVal || PN->getType() != Ty ||
                PN->getNumIncomingValues() < 2)
              continue;
            llvm::BasicBlock *PhiBB = PN->getParent();
            if (!DT.dominates(PhiBB, &BB))
              continue;

            // Check cond strictly dominates PhiBB, or is single-use xor(dom_cond, true) in BB.
            llvm::Instruction *HoistXor = nullptr;
            llvm::Value *HoistXorSrc = nullptr;
            if (strictlyDominatesDef(DT, Cond, PhiBB)) {
              // ok
            } else if (auto *XI = llvm::dyn_cast<llvm::BinaryOperator>(Cond)) {
              if (XI->getOpcode() == llvm::Instruction::Xor &&
                  XI->getParent() == &BB && XI->hasOneUse() &&
                  XI->getType()->isIntegerTy(1)) {
                auto *C1 = llvm::dyn_cast<llvm::ConstantInt>(XI->getOperand(1));
                if (C1 && C1->isOne() &&
                    strictlyDominatesDef(DT, XI->getOperand(0), PhiBB)) {
                  HoistXor = XI;
                  HoistXorSrc = XI->getOperand(0);
                } else {
                  continue;
                }
              } else {
                continue;
              }
            } else {
              continue;
            }

            // All-but-one incoming values must equal ConstVal.
            int NonMatchCount = 0;
            int MatchCount = 0;
            llvm::BasicBlock *NZPred = nullptr;
            llvm::Value *NZVal = nullptr;
            for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
              llvm::Value *IV = PN->getIncomingValue(i);
              if (IV == ConstVal) {
                ++MatchCount;
              } else {
                ++NonMatchCount;
                NZPred = PN->getIncomingBlock(i);
                NZVal = IV;
              }
            }
            if (NonMatchCount == 1 && MatchCount >= 1 &&
                !llvm::isa<llvm::Constant>(NZVal) &&
                isSingleUncondBranch(NZPred)) {
              Candidate C;
              C.Kind = PhiIsFalse ? CandKind::SelectCPhi : CandKind::SelectPhiC;
              C.OrigInst = SI;
              C.Phi = PN;
              C.InvOrConst = ConstVal;
              C.Cond = Cond;
              C.NonZeroPred = NZPred;
              C.NonZeroVal = NZVal;
              C.AuxDeadInst = HoistXor;
              C.AuxXorSrc = HoistXorSrc;
              Cands.push_back(C);
              break;
            }
          }
          continue;
        }

        // 2. add [nuw] [nsw] i32 %phi, imm
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          if (BO->getOpcode() == llvm::Instruction::Add &&
              BO->getType()->isIntegerTy(32)) {
            auto *PN = llvm::dyn_cast<llvm::PHINode>(BO->getOperand(0));
            auto *Imm = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
            if (PN && Imm && PN->getType()->isIntegerTy(32) &&
                PN->getNumIncomingValues() >= 2) {
              llvm::BasicBlock *PhiBB = PN->getParent();
              if (&BB != PhiBB && DT.dominates(PhiBB, &BB)) {
                int ConstCnt = 0, NonConstCnt = 0;
                llvm::BasicBlock *NCPred = nullptr;
                llvm::Value *NCVal = nullptr;
                for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
                  llvm::Value *IV = PN->getIncomingValue(i);
                  if (llvm::isa<llvm::ConstantInt>(IV)) {
                    ++ConstCnt;
                  } else {
                    ++NonConstCnt;
                    NCPred = PN->getIncomingBlock(i);
                    NCVal = IV;
                  }
                }
                if (NonConstCnt == 1 && ConstCnt >= 1 &&
                    !llvm::isa<llvm::Constant>(NCVal) &&
                    !DT.dominates(&BB, NCPred) &&
                    !DT.dominates(PhiBB, NCPred)) {
                  Candidate C;
                  C.Kind = CandKind::AddConst;
                  C.OrigInst = BO;
                  C.Phi = PN;
                  C.InvOrConst = Imm;
                  C.NonZeroPred = NCPred;
                  C.NonZeroVal = NCVal;
                  Cands.push_back(C);
                }
              }
            }
            continue;
          }

          // 3. fadd nsz ... (float | half)
          if (BO->getOpcode() == llvm::Instruction::FAdd &&
              (BO->getType()->isFloatTy() || BO->getType()->isHalfTy()) &&
              BO->hasNoSignedZeros()) {
            llvm::Value *L = BO->getOperand(0);
            llvm::Value *R = BO->getOperand(1);

            // Case A: fadd nsz (fneg %phi), C
            if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(L)) {
              if (UO->getOpcode() == llvm::Instruction::FNeg &&
                  UO->getParent() == &BB && UO->hasOneUse() &&
                  llvm::isa<llvm::Constant>(R)) {
                if (auto *PN = llvm::dyn_cast<llvm::PHINode>(UO->getOperand(0))) {
                  llvm::BasicBlock *PhiBB = PN->getParent();
                  if (PN->getType() == BO->getType() &&
                      PN->getNumIncomingValues() >= 2 &&
                      DT.dominates(PhiBB, &BB)) {
                    int ZeroCnt = 0, NZCnt = 0;
                    llvm::BasicBlock *NZPred = nullptr;
                    llvm::Value *NZVal = nullptr;
                    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
                      llvm::Value *IV = PN->getIncomingValue(i);
                      if (isZeroFP(IV)) {
                        ++ZeroCnt;
                      } else {
                        ++NZCnt;
                        NZPred = PN->getIncomingBlock(i);
                        NZVal = IV;
                      }
                    }
                    if (NZCnt == 1 && ZeroCnt >= 1 &&
                        !llvm::isa<llvm::Constant>(NZVal) &&
                        isSingleUncondBranch(NZPred)) {
                      Candidate C;
                      C.Kind = CandKind::FNegFAdd;
                      C.OrigInst = BO;
                      C.Phi = PN;
                      C.InvOrConst = R;
                      C.NonZeroPred = NZPred;
                      C.NonZeroVal = NZVal;
                      C.AuxDeadInst = UO;
                      Cands.push_back(C);
                      continue;
                    }
                  }
                }
              }
            }

            // Case B: fadd nsz %inv, %phi  or  fadd nsz %phi, C
            for (int Pass = 0; Pass < 2; ++Pass) {
              llvm::Value *InvOp = (Pass == 0) ? L : R;
              llvm::Value *PhiOp = (Pass == 0) ? R : L;
              auto *PN = llvm::dyn_cast<llvm::PHINode>(PhiOp);
              if (!PN || PN->getType() != BO->getType() ||
                  PN->getNumIncomingValues() < 2)
                continue;
              llvm::BasicBlock *PhiBB = PN->getParent();
              if (!DT.dominates(PhiBB, &BB))
                continue;
              bool IsConstInv = llvm::isa<llvm::Constant>(InvOp);
              if (!IsConstInv && !strictlyDominatesDef(DT, InvOp, PhiBB))
                continue;
              int ZeroCnt = 0, NZCnt = 0;
              llvm::BasicBlock *NZPred = nullptr;
              llvm::Value *NZVal = nullptr;
              for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
                llvm::Value *IV = PN->getIncomingValue(i);
                if (isZeroFP(IV)) {
                  ++ZeroCnt;
                } else {
                  ++NZCnt;
                  NZPred = PN->getIncomingBlock(i);
                  NZVal = IV;
                }
              }
              if (NZCnt == 1 && ZeroCnt >= 1 &&
                  !llvm::isa<llvm::Constant>(NZVal) &&
                  isSingleUncondBranch(NZPred)) {
                Candidate C;
                C.Kind = IsConstInv ? CandKind::FAddConst : CandKind::FAddInv;
                C.OrigInst = BO;
                C.Phi = PN;
                C.InvOrConst = InvOp;
                C.NonZeroPred = NZPred;
                C.NonZeroVal = NZVal;
                Cands.push_back(C);
                break;
              }
            }
          }
        }
      }
    }

    if (Cands.empty())
      return llvm::PreservedAnalyses::all();

    bool Changed = false;
    std::map<std::pair<llvm::BasicBlock *, llvm::BasicBlock *>, llvm::BasicBlock *>
        SplitEdgeMap;

    // Process candidates LIFO to match upstream worklist insertion order.
    while (!Cands.empty()) {
      Candidate C = Cands.back();
      Cands.pop_back();

      llvm::BasicBlock *PhiBB = C.Phi->getParent();
      llvm::BasicBlock *TargetPred = C.NonZeroPred;

      if (getSuccCount(C.NonZeroPred) > 1) {
        auto EdgeKey = std::make_pair(C.NonZeroPred, PhiBB);
        auto It = SplitEdgeMap.find(EdgeKey);
        if (It != SplitEdgeMap.end()) {
          TargetPred = It->second;
        } else {
          // SplitCriticalEdge(NonZeroPred -> PhiBB) right before PhiBB.
          auto *SplitBB = llvm::BasicBlock::Create(F.getContext(), "", &F, PhiBB);
          llvm::BranchInst::Create(PhiBB, SplitBB);
          llvm::Instruction *Term = C.NonZeroPred->getTerminator();
          for (unsigned s = 0; s < Term->getNumSuccessors(); ++s) {
            if (Term->getSuccessor(s) == PhiBB)
              Term->setSuccessor(s, SplitBB);
          }
          for (llvm::PHINode &ExistingPN : PhiBB->phis()) {
            for (unsigned i = 0; i < ExistingPN.getNumIncomingValues(); ++i) {
              if (ExistingPN.getIncomingBlock(i) == C.NonZeroPred)
                ExistingPN.setIncomingBlock(i, SplitBB);
            }
          }
          SplitEdgeMap[EdgeKey] = SplitBB;
          TargetPred = SplitBB;
        }
      }

      llvm::IRBuilder<> B(TargetPred->getTerminator());
      llvm::Value *HoistedVal = nullptr;

      if (C.Kind == CandKind::FNegFAdd) {
        auto *OrigNeg = llvm::cast<llvm::UnaryOperator>(C.AuxDeadInst);
        auto *OrigAdd = llvm::cast<llvm::BinaryOperator>(C.OrigInst);
        auto *NewNeg = llvm::UnaryOperator::CreateFNeg(
            C.NonZeroVal, "", TargetPred->getTerminator());
        NewNeg->copyFastMathFlags(OrigNeg);
        auto *NewAdd = llvm::BinaryOperator::CreateFAdd(
            NewNeg, C.InvOrConst, "", TargetPred->getTerminator());
        NewAdd->copyFastMathFlags(OrigAdd);
        HoistedVal = NewAdd;
      } else if (C.Kind == CandKind::SelectCPhi || C.Kind == CandKind::SelectPhiC) {
        llvm::Value *UseCond = C.Cond;
        if (C.AuxDeadInst && C.AuxXorSrc) {
          llvm::IRBuilder<> HB(&*TargetPred->getFirstInsertionPt());
          UseCond = HB.CreateXor(C.AuxXorSrc, llvm::ConstantInt::getTrue(F.getContext()));
        }
        if (C.Kind == CandKind::SelectCPhi)
          HoistedVal = B.CreateSelect(UseCond, C.InvOrConst, C.NonZeroVal);
        else
          HoistedVal = B.CreateSelect(UseCond, C.NonZeroVal, C.InvOrConst);
      } else if (C.Kind == CandKind::AddConst) {
        auto *OrigAdd = llvm::cast<llvm::BinaryOperator>(C.OrigInst);
        auto *NewAdd = llvm::BinaryOperator::CreateAdd(
            C.NonZeroVal, C.InvOrConst, "", TargetPred->getTerminator());
        NewAdd->setHasNoUnsignedWrap(OrigAdd->hasNoUnsignedWrap());
        NewAdd->setHasNoSignedWrap(OrigAdd->hasNoSignedWrap());
        HoistedVal = NewAdd;
      } else if (C.Kind == CandKind::FAddConst) {
        auto *OrigAdd = llvm::cast<llvm::BinaryOperator>(C.OrigInst);
        auto *NewAdd = llvm::BinaryOperator::CreateFAdd(
            C.NonZeroVal, C.InvOrConst, "", TargetPred->getTerminator());
        NewAdd->copyFastMathFlags(OrigAdd);
        HoistedVal = NewAdd;
      } else {
        auto *OrigAdd = llvm::cast<llvm::BinaryOperator>(C.OrigInst);
        auto *NewAdd = llvm::BinaryOperator::CreateFAdd(
            C.InvOrConst, C.NonZeroVal, "", TargetPred->getTerminator());
        NewAdd->copyFastMathFlags(OrigAdd);
        HoistedVal = NewAdd;
      }

      // Insert new PHI immediately after C.Phi in PhiBB.
      auto *NewPN = llvm::PHINode::Create(
          C.OrigInst->getType(), C.Phi->getNumIncomingValues(), "");
      NewPN->insertAfter(C.Phi);
      for (unsigned i = 0; i < C.Phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock *IncBB = C.Phi->getIncomingBlock(i);
        llvm::Value *IncV = C.Phi->getIncomingValue(i);
        if (IncBB == TargetPred || IncBB == C.NonZeroPred) {
          NewPN->addIncoming(HoistedVal, TargetPred);
        } else if (C.Kind == CandKind::AddConst) {
          auto *CV = llvm::cast<llvm::ConstantInt>(IncV);
          auto *Imm = llvm::cast<llvm::ConstantInt>(C.InvOrConst);
          llvm::APInt Sum = CV->getValue() + Imm->getValue();
          NewPN->addIncoming(llvm::ConstantInt::get(F.getContext(), Sum), IncBB);
        } else {
          NewPN->addIncoming(C.InvOrConst, IncBB);
        }
      }

      C.OrigInst->replaceAllUsesWith(NewPN);
      C.OrigInst->eraseFromParent();
      if (C.AuxDeadInst && C.AuxDeadInst->use_empty())
        C.AuxDeadInst->eraseFromParent();
      Changed = true;
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
