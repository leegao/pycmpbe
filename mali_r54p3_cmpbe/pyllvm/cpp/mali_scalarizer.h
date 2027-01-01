#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

namespace pyllvm_mali {

/// MaliScalarizerPass (slot_rva=0x02f73190, entry=0x24ae970):
/// Mirrors Mali::MaliScalarizer::run and MaliScalarizer::visit:
///   1. Preserves packed <=32-bit vectors (<1 x T>, <4 x i8>, <2 x i8>,
///      <2 x i16>, <2 x half>) per bitwidth gate at 0x24afafc..0x24afb1c,
///      except when a cast or shuffle crosses the >32-bit boundary.
///   2. Lowers sitofp/uitofp <2 x i8> to <2 x half> to
///      @llvm.bifrost.{si,ui}tofp.te.v2f16.v2i8.
///   3. Scalarizes >32-bit vector binops, fneg, select, casts, fcmp/icmp,
///      shufflevector, insertelement, phi, and elementwise vector intrinsics.
///   4. Forwards extractelement on scattered vectors directly to the scalar
///      lane; unpacks non-scalarized vector operands immediately after def;
///      repacks scattered vectors only when consumed by a non-scalarizable
///      instruction.
class MaliScalarizerPass : public llvm::PassInfoMixin<MaliScalarizerPass> {
  static bool shouldScalarizeVec(llvm::FixedVectorType *VT) {
    if (!VT)
      return false;
    unsigned N = VT->getNumElements();
    if (N < 2)
      return false;
    unsigned ElemBits = VT->getElementType()->getPrimitiveSizeInBits();
    if (ElemBits == 0)
      return false;
    return N * ElemBits > 32;
  }

  static bool isScalarizableBinOp(unsigned Opcode) {
    switch (Opcode) {
    case llvm::Instruction::FAdd:
    case llvm::Instruction::FSub:
    case llvm::Instruction::FMul:
    case llvm::Instruction::FDiv:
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
  }

  static bool isScalarizableCast(unsigned Opcode) {
    switch (Opcode) {
    case llvm::Instruction::Trunc:
    case llvm::Instruction::ZExt:
    case llvm::Instruction::SExt:
    case llvm::Instruction::UIToFP:
    case llvm::Instruction::SIToFP:
    case llvm::Instruction::FPToUI:
    case llvm::Instruction::FPToSI:
    case llvm::Instruction::FPTrunc:
    case llvm::Instruction::FPExt:
      return true;
    default:
      return false;
    }
  }

  static bool isScalarizableIntrinsicPrefix(llvm::StringRef Name) {
    static const char *const Prefixes[] = {
        "llvm.fabs.",
        "llvm.maxnum.",
        "llvm.minnum.",
        "llvm.maximum.",
        "llvm.minimum.",
        "llvm.fma.",
        "llvm.fmuladd.",
        "llvm.floor.",
        "llvm.ceil.",
        "llvm.trunc.",
        "llvm.rint.",
        "llvm.roundeven.",
        "llvm.sqrt.",
        "llvm.sin.",
        "llvm.cos.",
        "llvm.exp2.",
        "llvm.log2.",
        "llvm.smin.",
        "llvm.smax.",
        "llvm.umin.",
        "llvm.umax.",
        "llvm.bifrost.recip.fast.",
        "llvm.bifrost.isnan.",
        "llvm.bifrost.isinf.",
        "llvm.bifrost.isfinite.",
        "llvm.bifrost.delta.x.coarse.",
        "llvm.bifrost.delta.y.coarse.",
        "llvm.bifrost.delta.x.fine.",
        "llvm.bifrost.delta.y.fine.",
    };
    for (const char *P : Prefixes) {
      if (Name.startswith(P))
        return true;
    }
    return false;
  }

  static const char *elemMangle(llvm::Type *Ty) {
    if (Ty->isFloatTy())
      return "f32";
    if (Ty->isHalfTy())
      return "f16";
    if (Ty->isDoubleTy())
      return "f64";
    if (auto *IT = llvm::dyn_cast<llvm::IntegerType>(Ty)) {
      switch (IT->getBitWidth()) {
      case 1:
        return "i1";
      case 8:
        return "i8";
      case 16:
        return "i16";
      case 32:
        return "i32";
      case 64:
        return "i64";
      default:
        return nullptr;
      }
    }
    return nullptr;
  }

  static std::string scalarizeIntrinsicName(llvm::StringRef Name,
                                            unsigned NLanes,
                                            llvm::Type *RetElemTy,
                                            llvm::ArrayRef<llvm::Type *> ArgElemTys) {
    const char *RM = elemMangle(RetElemTy);
    if (!RM)
      return "";
    if (!ArgElemTys.empty()) {
      llvm::SmallVector<const char *, 4> UniqAMs;
      for (llvm::Type *AE : ArgElemTys) {
        const char *AM = elemMangle(AE);
        if (!AM)
          return "";
        if (std::find_if(UniqAMs.begin(), UniqAMs.end(), [AM](const char *X) {
              return std::string(X) == AM;
            }) == UniqAMs.end()) {
          UniqAMs.push_back(AM);
        }
      }
      if (UniqAMs.size() == 1 && std::string(UniqAMs[0]) != RM) {
        std::string TwoSuf = ".v" + std::to_string(NLanes) + RM + ".v" +
                             std::to_string(NLanes) + UniqAMs[0];
        if (Name.endswith(TwoSuf)) {
          return Name.drop_back(TwoSuf.size()).str() + "." + RM + "." +
                 UniqAMs[0];
        }
      }
    }
    std::string Suffix = ".v" + std::to_string(NLanes) + RM;
    if (Name.endswith(Suffix)) {
      return Name.drop_back(Suffix.size()).str() + "." + RM;
    }
    return "";
  }

  static bool isPacked2xI8To2xHalf(llvm::CastInst *CI) {
    if (CI->getOpcode() != llvm::Instruction::SIToFP &&
        CI->getOpcode() != llvm::Instruction::UIToFP)
      return false;
    auto *SrcVT = llvm::dyn_cast<llvm::FixedVectorType>(CI->getSrcTy());
    auto *DstVT = llvm::dyn_cast<llvm::FixedVectorType>(CI->getDestTy());
    return SrcVT && DstVT && SrcVT->getNumElements() == 2 &&
           SrcVT->getElementType()->isIntegerTy(8) &&
           DstVT->getNumElements() == 2 && DstVT->getElementType()->isHalfTy();
  }

public:
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    llvm::Module *M = F.getParent();
    llvm::LLVMContext &Ctx = F.getContext();
    llvm::Type *I32Ty = llvm::Type::getInt32Ty(Ctx);

    llvm::SmallPtrSet<llvm::Instruction *, 32> ScalarizedDefs;
    llvm::DenseMap<llvm::Value *, llvm::Value *> Vec1Lane0;
    llvm::DenseMap<llvm::Value *, llvm::FixedVectorType *> NeedsUnpack;
    llvm::SmallPtrSet<llvm::Instruction *, 32> NeedsRepack;
    llvm::DenseMap<llvm::Instruction *, unsigned> RepackFirstUse;
    llvm::SmallVector<llvm::Instruction *, 64> NonScalarInsts;

    auto markUnpack = [&](llvm::Value *V, llvm::FixedVectorType *VT) {
      if (!V || !VT)
        return;
      if (llvm::isa<llvm::Constant>(V))
        return;
      if (auto *I = llvm::dyn_cast<llvm::Instruction>(V)) {
        if (ScalarizedDefs.count(I))
          return;
      }
      if (Vec1Lane0.count(V))
        return;
      NeedsUnpack[V] = VT;
    };

    // Pass 1: classify instructions.
    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        if (auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(&I)) {
          auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(IE->getType());
          auto *IdxC = llvm::dyn_cast<llvm::ConstantInt>(IE->getOperand(2));
          if (VT && IdxC) {
            if (VT->getNumElements() == 1 && IdxC->isZero()) {
              Vec1Lane0[IE] = IE->getOperand(1);
              continue;
            }
            if (shouldScalarizeVec(VT)) {
              ScalarizedDefs.insert(IE);
              markUnpack(IE->getOperand(0), VT);
              continue;
            }
          }
        } else if (auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(&I)) {
          auto *InVT =
              llvm::dyn_cast<llvm::FixedVectorType>(SV->getOperand(0)->getType());
          auto *OutVT = llvm::dyn_cast<llvm::FixedVectorType>(SV->getType());
          if (InVT && OutVT &&
              (shouldScalarizeVec(InVT) || shouldScalarizeVec(OutVT))) {
            ScalarizedDefs.insert(SV);
            markUnpack(SV->getOperand(0), InVT);
            markUnpack(SV->getOperand(1), InVT);
            continue;
          }
        } else if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(&I)) {
          if (llvm::isa<llvm::ConstantInt>(EE->getIndexOperand()))
            continue;
        } else if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(BO->getType());
          if (isScalarizableBinOp(BO->getOpcode()) && shouldScalarizeVec(VT)) {
            ScalarizedDefs.insert(BO);
            markUnpack(BO->getOperand(0), VT);
            markUnpack(BO->getOperand(1), VT);
            continue;
          }
        } else if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&I)) {
          auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(UO->getType());
          if (UO->getOpcode() == llvm::Instruction::FNeg &&
              shouldScalarizeVec(VT)) {
            ScalarizedDefs.insert(UO);
            markUnpack(UO->getOperand(0), VT);
            continue;
          }
        } else if (auto *CI = llvm::dyn_cast<llvm::CastInst>(&I)) {
          if (isPacked2xI8To2xHalf(CI)) {
            if (auto *SrcI =
                    llvm::dyn_cast<llvm::Instruction>(CI->getOperand(0))) {
              if (ScalarizedDefs.count(SrcI))
                NeedsRepack.insert(SrcI);
            }
            continue;
          }
          auto *SrcVT = llvm::dyn_cast<llvm::FixedVectorType>(CI->getSrcTy());
          auto *DstVT = llvm::dyn_cast<llvm::FixedVectorType>(CI->getDestTy());
          if (isScalarizableCast(CI->getOpcode()) && SrcVT && DstVT &&
              SrcVT->getNumElements() == DstVT->getNumElements() &&
              (shouldScalarizeVec(SrcVT) || shouldScalarizeVec(DstVT))) {
            ScalarizedDefs.insert(CI);
            markUnpack(CI->getOperand(0), SrcVT);
            continue;
          }
        } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(SI->getType());
          if (shouldScalarizeVec(VT)) {
            ScalarizedDefs.insert(SI);
            if (auto *CVT = llvm::dyn_cast<llvm::FixedVectorType>(
                    SI->getCondition()->getType())) {
              markUnpack(SI->getCondition(), CVT);
            }
            markUnpack(SI->getTrueValue(), VT);
            markUnpack(SI->getFalseValue(), VT);
            continue;
          }
        } else if (auto *Cmp = llvm::dyn_cast<llvm::CmpInst>(&I)) {
          auto *OpVT =
              llvm::dyn_cast<llvm::FixedVectorType>(Cmp->getOperand(0)->getType());
          if (shouldScalarizeVec(OpVT)) {
            ScalarizedDefs.insert(Cmp);
            markUnpack(Cmp->getOperand(0), OpVT);
            markUnpack(Cmp->getOperand(1), OpVT);
            continue;
          }
        } else if (auto *Call = llvm::dyn_cast<llvm::CallInst>(&I)) {
          llvm::Function *Callee = Call->getCalledFunction();
          auto *RetVT = llvm::dyn_cast<llvm::FixedVectorType>(Call->getType());
          if (Callee && RetVT &&
              isScalarizableIntrinsicPrefix(Callee->getName()) &&
              Call->arg_size() > 0) {
            bool AllVecMatch = true;
            bool AnyWide = shouldScalarizeVec(RetVT);
            llvm::SmallVector<llvm::Type *, 4> ArgElemTys;
            llvm::SmallVector<llvm::FixedVectorType *, 4> ArgVTs;
            for (llvm::Value *Arg : Call->args()) {
              auto *AVT = llvm::dyn_cast<llvm::FixedVectorType>(Arg->getType());
              if (!AVT || AVT->getNumElements() != RetVT->getNumElements()) {
                AllVecMatch = false;
                break;
              }
              if (shouldScalarizeVec(AVT))
                AnyWide = true;
              ArgElemTys.push_back(AVT->getElementType());
              ArgVTs.push_back(AVT);
            }
            if (AllVecMatch && AnyWide &&
                !scalarizeIntrinsicName(Callee->getName(),
                                        RetVT->getNumElements(),
                                        RetVT->getElementType(), ArgElemTys)
                     .empty()) {
              ScalarizedDefs.insert(Call);
              for (unsigned i = 0; i < Call->arg_size(); ++i)
                markUnpack(Call->getArgOperand(i), ArgVTs[i]);
              continue;
            }
          }
        } else if (auto *PN = llvm::dyn_cast<llvm::PHINode>(&I)) {
          auto *VT = llvm::dyn_cast<llvm::FixedVectorType>(PN->getType());
          if (shouldScalarizeVec(VT) && PN->getNumIncomingValues() > 0) {
            ScalarizedDefs.insert(PN);
            continue;
          }
        }
        NonScalarInsts.push_back(&I);
      }
    }

    // Mark incoming values of scalarized PHIs for unpack if not scalarized.
    for (llvm::Instruction *I : ScalarizedDefs) {
      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(I)) {
        auto *VT = llvm::cast<llvm::FixedVectorType>(PN->getType());
        for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
          markUnpack(PN->getIncomingValue(i), VT);
        }
      }
    }

    // Remove any NeedsUnpack entries that turned out to be scalarized later.
    llvm::SmallVector<llvm::Value *, 16> ToEraseUnpack;
    for (auto &KV : NeedsUnpack) {
      if (auto *I = llvm::dyn_cast<llvm::Instruction>(KV.first)) {
        if (ScalarizedDefs.count(I))
          ToEraseUnpack.push_back(KV.first);
      }
    }
    for (llvm::Value *V : ToEraseUnpack)
      NeedsUnpack.erase(V);

    // Determine which scalarized defs need repacking for non-scalarized users.
    for (unsigned nsIdx = 0; nsIdx < NonScalarInsts.size(); ++nsIdx) {
      llvm::Instruction *NS = NonScalarInsts[nsIdx];
      for (llvm::Value *Op : NS->operands()) {
        if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(Op)) {
          if (ScalarizedDefs.count(OpI)) {
            NeedsRepack.insert(OpI);
            if (!RepackFirstUse.count(OpI))
              RepackFirstUse[OpI] = nsIdx;
          }
        }
      }
    }

    bool Changed = false;
    llvm::DenseMap<llvm::Value *, llvm::SmallVector<llvm::Value *, 4>> VecLanes;
    llvm::DenseMap<llvm::Instruction *, llvm::Value *> ReplaceMap;
    llvm::SmallVector<llvm::Instruction *, 64> DeadInsts;

    struct PhiPatch {
      llvm::PHINode *OrigPhi;
      llvm::SmallVector<llvm::PHINode *, 4> LanePhis;
    };
    llvm::SmallVector<PhiPatch, 16> PhiPatches;

    struct PendingRepack {
      llvm::Instruction *OrigDef;
      llvm::SmallVector<llvm::Value *, 4> Lanes;
      llvm::FixedVectorType *VT;
    };
    llvm::SmallVector<PendingRepack, 8> PendingPhiRepacks;

    auto extractConstLanes = [&](llvm::Constant *C,
                                 llvm::FixedVectorType *VT)
        -> llvm::SmallVector<llvm::Value *, 4> {
      llvm::SmallVector<llvm::Value *, 4> Lanes;
      unsigned N = VT->getNumElements();
      llvm::Type *ElemTy = VT->getElementType();
      for (unsigned k = 0; k < N; ++k) {
        llvm::Constant *E = C->getAggregateElement(k);
        if (!E)
          E = llvm::UndefValue::get(ElemTy);
        Lanes.push_back(E);
      }
      return Lanes;
    };

    auto getLanes = [&](llvm::Value *V, llvm::FixedVectorType *VT,
                        llvm::IRBuilder<> &B)
        -> llvm::SmallVector<llvm::Value *, 4> {
      auto It = VecLanes.find(V);
      if (It != VecLanes.end())
        return It->second;
      if (VT->getNumElements() == 1) {
        auto V1 = Vec1Lane0.find(V);
        if (V1 != Vec1Lane0.end())
          return {V1->second};
      }
      if (auto *C = llvm::dyn_cast<llvm::Constant>(V)) {
        return extractConstLanes(C, VT);
      }
      llvm::SmallVector<llvm::Value *, 4> Lanes;
      unsigned N = VT->getNumElements();
      for (unsigned k = 0; k < N; ++k) {
        Lanes.push_back(
            B.CreateExtractElement(V, llvm::ConstantInt::get(I32Ty, k)));
      }
      VecLanes[V] = Lanes;
      return Lanes;
    };

    auto emitRepack = [&](llvm::Instruction *OrigDef,
                          llvm::ArrayRef<llvm::Value *> Lanes,
                          llvm::FixedVectorType *VT,
                          llvm::IRBuilder<> &B) -> llvm::Value * {
      unsigned N = VT->getNumElements();
      llvm::Type *ElemTy = VT->getElementType();
      unsigned FirstDyn = N;
      llvm::SmallVector<llvm::Constant *, 4> ConstLanes(
          N, llvm::UndefValue::get(ElemTy));
      for (unsigned k = 0; k < N; ++k) {
        if (auto *C = llvm::dyn_cast<llvm::Constant>(Lanes[k])) {
          ConstLanes[k] = C;
        } else {
          FirstDyn = k;
          break;
        }
      }
      if (FirstDyn == N) {
        return llvm::ConstantVector::get(ConstLanes);
      }
      llvm::Value *Cur =
          (FirstDyn == 0) ? static_cast<llvm::Value *>(llvm::UndefValue::get(VT))
                          : static_cast<llvm::Value *>(
                                llvm::ConstantVector::get(ConstLanes));
      for (unsigned k = FirstDyn; k < N; ++k) {
        Cur = B.CreateInsertElement(Cur, Lanes[k],
                                    llvm::ConstantInt::get(I32Ty, k));
      }
      return Cur;
    };

    auto flushPhiRepacks = [&](llvm::Instruction *InsertBefore) {
      if (PendingPhiRepacks.empty())
        return;
      std::stable_sort(
          PendingPhiRepacks.begin(), PendingPhiRepacks.end(),
          [&](const PendingRepack &A, const PendingRepack &B) {
            unsigned UA = RepackFirstUse.count(A.OrigDef)
                              ? RepackFirstUse[A.OrigDef]
                              : 1000000000u;
            unsigned UB = RepackFirstUse.count(B.OrigDef)
                              ? RepackFirstUse[B.OrigDef]
                              : 1000000000u;
            return UA > UB;
          });
      llvm::IRBuilder<> B(InsertBefore);
      for (auto &PR : PendingPhiRepacks) {
        ReplaceMap[PR.OrigDef] = emitRepack(PR.OrigDef, PR.Lanes, PR.VT, B);
      }
      PendingPhiRepacks.clear();
    };

    // Pass 2: transform each basic block.
    for (llvm::BasicBlock &BB : F) {
      llvm::SmallVector<llvm::Instruction *, 64> OrigInsts;
      for (llvm::Instruction &I : BB)
        OrigInsts.push_back(&I);

      for (llvm::Instruction *I : OrigInsts) {
        if (!llvm::isa<llvm::PHINode>(I)) {
          flushPhiRepacks(I);
        }

        if (auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(I)) {
          if (ScalarizedDefs.count(IE)) {
            auto *VT = llvm::cast<llvm::FixedVectorType>(IE->getType());
            unsigned Idx =
                llvm::cast<llvm::ConstantInt>(IE->getOperand(2))->getZExtValue();
            llvm::IRBuilder<> B(IE);
            auto Lanes = getLanes(IE->getOperand(0), VT, B);
            if (Idx < Lanes.size())
              Lanes[Idx] = IE->getOperand(1);
            VecLanes[IE] = Lanes;
            if (NeedsRepack.count(IE)) {
              ReplaceMap[IE] = emitRepack(IE, Lanes, VT, B);
            } else {
              Changed = true;
            }
            DeadInsts.push_back(IE);
            continue;
          }
        } else if (auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst>(I)) {
          if (ScalarizedDefs.count(SV)) {
            auto *InVT = llvm::cast<llvm::FixedVectorType>(
                SV->getOperand(0)->getType());
            auto *OutVT = llvm::cast<llvm::FixedVectorType>(SV->getType());
            llvm::IRBuilder<> B(SV);
            auto L1 = getLanes(SV->getOperand(0), InVT, B);
            llvm::SmallVector<llvm::Value *, 4> L2;
            if (llvm::isa<llvm::UndefValue>(SV->getOperand(1))) {
              L2.assign(InVT->getNumElements(),
                        llvm::UndefValue::get(InVT->getElementType()));
            } else {
              L2 = getLanes(SV->getOperand(1), InVT, B);
            }
            llvm::SmallVector<llvm::Value *, 8> Combined;
            Combined.append(L1.begin(), L1.end());
            Combined.append(L2.begin(), L2.end());
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (int MIdx : SV->getShuffleMask()) {
              if (MIdx >= 0 && static_cast<size_t>(MIdx) < Combined.size())
                RL.push_back(Combined[MIdx]);
              else
                RL.push_back(llvm::UndefValue::get(OutVT->getElementType()));
            }
            VecLanes[SV] = RL;
            if (NeedsRepack.count(SV)) {
              ReplaceMap[SV] = emitRepack(SV, RL, OutVT, B);
            }
            DeadInsts.push_back(SV);
            Changed = true;
            continue;
          }
        } else if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(I)) {
          if (auto *IdxC =
                  llvm::dyn_cast<llvm::ConstantInt>(EE->getIndexOperand())) {
            unsigned Idx = IdxC->getZExtValue();
            if (auto *VecI =
                    llvm::dyn_cast<llvm::Instruction>(EE->getVectorOperand())) {
              if (ScalarizedDefs.count(VecI)) {
                auto It = VecLanes.find(VecI);
                if (It != VecLanes.end() && Idx < It->second.size()) {
                  EE->replaceAllUsesWith(It->second[Idx]);
                  DeadInsts.push_back(EE);
                  Changed = true;
                  continue;
                }
              }
            }
          }
        } else if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
          if (ScalarizedDefs.count(BO)) {
            auto *VT = llvm::cast<llvm::FixedVectorType>(BO->getType());
            unsigned N = VT->getNumElements();
            llvm::IRBuilder<> B(BO);
            auto AL = getLanes(BO->getOperand(0), VT, B);
            auto BL = getLanes(BO->getOperand(1), VT, B);
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              auto *NewBO = llvm::BinaryOperator::Create(
                  BO->getOpcode(), AL[k], BL[k], "", BO);
              NewBO->copyIRFlags(BO);
              RL.push_back(NewBO);
            }
            VecLanes[BO] = RL;
            if (NeedsRepack.count(BO)) {
              ReplaceMap[BO] = emitRepack(BO, RL, VT, B);
            }
            DeadInsts.push_back(BO);
            Changed = true;
            continue;
          }
        } else if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(I)) {
          if (ScalarizedDefs.count(UO)) {
            auto *VT = llvm::cast<llvm::FixedVectorType>(UO->getType());
            unsigned N = VT->getNumElements();
            llvm::IRBuilder<> B(UO);
            auto AL = getLanes(UO->getOperand(0), VT, B);
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              auto *NewUO =
                  llvm::UnaryOperator::Create(UO->getOpcode(), AL[k], "", UO);
              NewUO->copyIRFlags(UO);
              RL.push_back(NewUO);
            }
            VecLanes[UO] = RL;
            if (NeedsRepack.count(UO)) {
              ReplaceMap[UO] = emitRepack(UO, RL, VT, B);
            }
            DeadInsts.push_back(UO);
            Changed = true;
            continue;
          }
        } else if (auto *CI = llvm::dyn_cast<llvm::CastInst>(I)) {
          if (isPacked2xI8To2xHalf(CI)) {
            llvm::IRBuilder<> B(CI);
            std::string FnName =
                (CI->getOpcode() == llvm::Instruction::SIToFP)
                    ? "llvm.bifrost.sitofp.te.v2f16.v2i8"
                    : "llvm.bifrost.uitofp.te.v2f16.v2i8";
            llvm::FunctionType *FTy =
                llvm::FunctionType::get(CI->getDestTy(), {CI->getSrcTy()}, false);
            llvm::FunctionCallee Callee = M->getOrInsertFunction(FnName, FTy);
            if (auto *Fn = llvm::dyn_cast<llvm::Function>(Callee.getCallee())) {
              Fn->addFnAttr(llvm::Attribute::NoUnwind);
              Fn->addFnAttr(llvm::Attribute::ReadNone);
              Fn->addFnAttr(llvm::Attribute::WillReturn);
            }
            llvm::CallInst *NewCall = B.CreateCall(Callee, {CI->getOperand(0)});
            ReplaceMap[CI] = NewCall;
            DeadInsts.push_back(CI);
            Changed = true;
            continue;
          }
          if (ScalarizedDefs.count(CI)) {
            auto *SrcVT = llvm::cast<llvm::FixedVectorType>(CI->getSrcTy());
            auto *DstVT = llvm::cast<llvm::FixedVectorType>(CI->getDestTy());
            unsigned N = SrcVT->getNumElements();
            llvm::IRBuilder<> B(CI);
            auto SL = getLanes(CI->getOperand(0), SrcVT, B);
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              RL.push_back(
                  B.CreateCast(CI->getOpcode(), SL[k], DstVT->getElementType()));
            }
            VecLanes[CI] = RL;
            if (CI->getOpcode() == llvm::Instruction::FPTrunc && N == 4 &&
                SrcVT->getElementType()->isFloatTy() &&
                DstVT->getElementType()->isHalfTy() && !NeedsRepack.count(CI)) {
              // Valhall 32-bit packed <2 x half> sub-vectors (lanes 0..1, 2..3)
              auto *V2H = llvm::FixedVectorType::get(DstVT->getElementType(), 2);
              for (unsigned BaseK : {0u, 2u}) {
                llvm::Value *P0 = B.CreateInsertElement(
                    llvm::UndefValue::get(V2H), RL[BaseK],
                    llvm::ConstantInt::get(I32Ty, 0));
                B.CreateInsertElement(P0, RL[BaseK + 1],
                                      llvm::ConstantInt::get(I32Ty, 1));
              }
            }
            if (NeedsRepack.count(CI)) {
              ReplaceMap[CI] = emitRepack(CI, RL, DstVT, B);
            }
            DeadInsts.push_back(CI);
            Changed = true;
            continue;
          }
        } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
          if (ScalarizedDefs.count(SI)) {
            auto *VT = llvm::cast<llvm::FixedVectorType>(SI->getType());
            unsigned N = VT->getNumElements();
            llvm::IRBuilder<> B(SI);
            llvm::SmallVector<llvm::Value *, 4> CL;
            if (auto *CVT = llvm::dyn_cast<llvm::FixedVectorType>(
                    SI->getCondition()->getType())) {
              CL = getLanes(SI->getCondition(), CVT, B);
            } else {
              CL.assign(N, SI->getCondition());
            }
            auto TL = getLanes(SI->getTrueValue(), VT, B);
            auto FL = getLanes(SI->getFalseValue(), VT, B);
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              RL.push_back(B.CreateSelect(CL[k], TL[k], FL[k]));
            }
            VecLanes[SI] = RL;
            if (NeedsRepack.count(SI)) {
              ReplaceMap[SI] = emitRepack(SI, RL, VT, B);
            }
            DeadInsts.push_back(SI);
            Changed = true;
            continue;
          }
        } else if (auto *Cmp = llvm::dyn_cast<llvm::CmpInst>(I)) {
          if (ScalarizedDefs.count(Cmp)) {
            auto *OpVT =
                llvm::cast<llvm::FixedVectorType>(Cmp->getOperand(0)->getType());
            auto *ResVT = llvm::cast<llvm::FixedVectorType>(Cmp->getType());
            unsigned N = OpVT->getNumElements();
            llvm::IRBuilder<> B(Cmp);
            auto LL = getLanes(Cmp->getOperand(0), OpVT, B);
            auto RLIn = getLanes(Cmp->getOperand(1), OpVT, B);
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              llvm::Instruction *NewCmp = llvm::CmpInst::Create(
                  Cmp->getOpcode(), Cmp->getPredicate(), LL[k], RLIn[k], "",
                  Cmp);
              NewCmp->copyIRFlags(Cmp);
              RL.push_back(NewCmp);
            }
            VecLanes[Cmp] = RL;
            if (NeedsRepack.count(Cmp)) {
              ReplaceMap[Cmp] = emitRepack(Cmp, RL, ResVT, B);
            }
            DeadInsts.push_back(Cmp);
            Changed = true;
            continue;
          }
        } else if (auto *Call = llvm::dyn_cast<llvm::CallInst>(I)) {
          if (ScalarizedDefs.count(Call)) {
            auto *RetVT = llvm::cast<llvm::FixedVectorType>(Call->getType());
            unsigned N = RetVT->getNumElements();
            llvm::Function *Callee = Call->getCalledFunction();
            llvm::IRBuilder<> B(Call);

            llvm::SmallVector<llvm::Type *, 4> ArgElemTys;
            llvm::SmallVector<llvm::SmallVector<llvm::Value *, 4>, 4> ArgLanes;
            for (llvm::Value *Arg : Call->args()) {
              auto *AVT = llvm::cast<llvm::FixedVectorType>(Arg->getType());
              ArgElemTys.push_back(AVT->getElementType());
              ArgLanes.push_back(getLanes(Arg, AVT, B));
            }
            std::string ScName = scalarizeIntrinsicName(
                Callee->getName(), N, RetVT->getElementType(), ArgElemTys);
            llvm::FunctionType *ScFTy =
                llvm::FunctionType::get(RetVT->getElementType(), ArgElemTys, false);
            llvm::FunctionCallee ScCallee = M->getOrInsertFunction(ScName, ScFTy);
            if (auto *ScFn =
                    llvm::dyn_cast<llvm::Function>(ScCallee.getCallee())) {
              ScFn->copyAttributesFrom(Callee);
            }
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              llvm::SmallVector<llvm::Value *, 4> CallArgs;
              for (unsigned a = 0; a < ArgLanes.size(); ++a)
                CallArgs.push_back(ArgLanes[a][k]);
              llvm::CallInst *NewCall = B.CreateCall(ScCallee, CallArgs);
              NewCall->copyIRFlags(Call);
              RL.push_back(NewCall);
            }
            VecLanes[Call] = RL;
            if (NeedsRepack.count(Call)) {
              ReplaceMap[Call] = emitRepack(Call, RL, RetVT, B);
            }
            DeadInsts.push_back(Call);
            Changed = true;
            continue;
          }
        } else if (auto *PN = llvm::dyn_cast<llvm::PHINode>(I)) {
          if (ScalarizedDefs.count(PN)) {
            auto *VT = llvm::cast<llvm::FixedVectorType>(PN->getType());
            unsigned N = VT->getNumElements();
            llvm::IRBuilder<> B(PN);
            PhiPatch PP;
            PP.OrigPhi = PN;
            llvm::SmallVector<llvm::Value *, 4> RL;
            for (unsigned k = 0; k < N; ++k) {
              llvm::PHINode *LanePhi =
                  B.CreatePHI(VT->getElementType(), PN->getNumIncomingValues());
              PP.LanePhis.push_back(LanePhi);
              RL.push_back(LanePhi);
            }
            PhiPatches.push_back(std::move(PP));
            VecLanes[PN] = RL;
            if (NeedsRepack.count(PN)) {
              PendingPhiRepacks.push_back({PN, RL, VT});
            }
            DeadInsts.push_back(PN);
            Changed = true;
            continue;
          }
        }

        // Non-scalarized instruction: if it needs unpacking, unpack immediately
        // after its definition (or at first insertion point for PHIs).
        auto UIt = NeedsUnpack.find(I);
        if (UIt != NeedsUnpack.end() && !VecLanes.count(I)) {
          llvm::FixedVectorType *VT = UIt->second;
          llvm::Instruction *InsPt =
              llvm::isa<llvm::PHINode>(I) ? &*BB.getFirstInsertionPt()
                                          : I->getNextNode();
          if (InsPt) {
            llvm::IRBuilder<> B(InsPt);
            getLanes(I, VT, B);
          }
        }
      }
    }

    // Backpatch scalarized PHIs now that all blocks' VecLanes are populated.
    for (PhiPatch &PP : PhiPatches) {
      llvm::PHINode *Orig = PP.OrigPhi;
      auto *VT = llvm::cast<llvm::FixedVectorType>(Orig->getType());
      unsigned N = VT->getNumElements();
      for (unsigned i = 0; i < Orig->getNumIncomingValues(); ++i) {
        llvm::Value *IncV = Orig->getIncomingValue(i);
        llvm::BasicBlock *IncBB = Orig->getIncomingBlock(i);
        llvm::SmallVector<llvm::Value *, 4> IncLanes;
        auto It = VecLanes.find(IncV);
        if (It != VecLanes.end()) {
          IncLanes = It->second;
        } else if (auto *C = llvm::dyn_cast<llvm::Constant>(IncV)) {
          IncLanes = extractConstLanes(C, VT);
        } else {
          // Unpack at end of incoming block before terminator.
          llvm::IRBuilder<> B(IncBB->getTerminator());
          IncLanes = getLanes(IncV, VT, B);
        }
        for (unsigned k = 0; k < N; ++k) {
          PP.LanePhis[k]->addIncoming(IncLanes[k], IncBB);
        }
      }
    }

    // Apply all pending replacements.
    for (auto &KV : ReplaceMap) {
      KV.first->replaceAllUsesWith(KV.second);
    }

    // Erase dead scalarized instructions safely.
    for (auto It = DeadInsts.rbegin(); It != DeadInsts.rend(); ++It) {
      (*It)->dropAllReferences();
    }
    for (auto It = DeadInsts.rbegin(); It != DeadInsts.rend(); ++It) {
      (*It)->eraseFromParent();
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

} // namespace pyllvm_mali
