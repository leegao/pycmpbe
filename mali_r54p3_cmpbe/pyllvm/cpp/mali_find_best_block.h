#ifndef PYLLVM_MALI_FIND_BEST_BLOCK_H
#define PYLLVM_MALI_FIND_BEST_BLOCK_H

// Native C++ re-implementation of Mali::FindBestBlock (libGLES_mali.so r54p3):
//   - Mali::MaliFindBestBlock::run (0x244fbc0)
//   - Mali::MaliFindBestBlockFragment::run (0x244fe60)
//   - Mali::FindBestBlock::{gatherInstructions (0x244b380), addBlocksBetween (0x244bae0),
//       hoistOperands (0x244bca0), findHoistTargetBB (0x244c120), sinkArith (0x244c4f0),
//       hoistSingleInst (0x244d7c0), trySink (0x244e0a0), run (0x244edb0)}
//   - Mali::MaliMemory::mayAlias (0x2487a40) & isValidAAInst (0x2487980)

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#include <algorithm>
#include <set>

namespace pyllvm_mali {

namespace fbb_detail {

using namespace llvm;

enum class BifrostOp {
  None,
  Atest,                  // 0x9a9 llvm.bifrost.atest
  Discard,                // 0x9cc llvm.bifrost.discard
  GetCumulativeCoverage,  // llvm.bifrost.get.cumulative.coverage
  GetFragmentXY,          // 0xa02 llvm.bifrost.get.fragment.xy
  GetSamplePosArray,      // 0xa14 llvm.bifrost.get.sample.position.array
  LdAttr,                 // 0xa35 llvm.bifrost.ld.attr
  LdChecked,              // 0xa38 llvm.bifrost.ld.checked
  LdItileStencil,         // 0xa3a llvm.bifrost.ld.itile.stencil
  LdTile,                 // 0xa3b llvm.bifrost.ld.tile
  LdTileDepth,            // 0xa3c llvm.bifrost.ld.tile.depth
  LdTileEarlyRead,        // 0xa3d llvm.bifrost.ld.tile.early.read
  LdUniform,              // 0xa41 llvm.bifrost.ld.uniform
  LdUniformFau,           // 0xa42 llvm.bifrost.ld.uniform.fau
  LdVar,                  // 0xa43..0xa49, 0xa4c llvm.bifrost.ld.var* (non-sys, non-buffer)
  LdVarBuffer,            // 0xa45 llvm.bifrost.ld.var.buffer
  LdVarSys,               // 0xa4a llvm.bifrost.ld.var.sys
  LdVarSysCenter,         // 0xa4b llvm.bifrost.ld.var.sys.center
  LeaAttrTex,             // 0xa54..0xa59 llvm.bifrost.lea.attr.tex.*
  SEmit,                  // 0xa84 llvm.bifrost.s.emit
  SldTile,                // 0xa90 llvm.bifrost.sld.tile
  SldTileEarlyRead,       // 0xa91 llvm.bifrost.sld.tile.early.read
  StChecked,              // 0xa96 llvm.bifrost.st.checked
  StCvt,                  // 0xa97 llvm.bifrost.st.cvt
  StUcvt,                 // 0xa9a llvm.bifrost.st.ucvt
  Texture,                // 0xab0..0xab1 llvm.bifrost.texture*
  VarTex,                 // 0xaba..0xabb llvm.bifrost.var.tex*
  ViewportTransform,      // 0xabe..0xabf llvm.bifrost.viewport.transform*
  ZEmit,                  // 0xac2 llvm.bifrost.z.emit
  ZSEmit,                 // 0xac3 llvm.bifrost.zs.emit
};

static inline bool matchPrefix(StringRef Name, StringRef Base) {
  return Name == Base ||
         (Name.startswith(Base) && Name.size() > Base.size() &&
          Name[Base.size()] == '.');
}

static inline BifrostOp classifyBifrostCall(const Instruction *I) {
  auto *CB = dyn_cast<CallBase>(I);
  if (!CB)
    return BifrostOp::None;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return BifrostOp::None;
  StringRef N = Callee->getName();
  if (!N.startswith("llvm.bifrost."))
    return BifrostOp::None;

  // Match longest/most-specific names before shorter prefixes.
  if (matchPrefix(N, "llvm.bifrost.atest"))
    return BifrostOp::Atest;
  if (matchPrefix(N, "llvm.bifrost.discard"))
    return BifrostOp::Discard;
  if (matchPrefix(N, "llvm.bifrost.get.cumulative.coverage"))
    return BifrostOp::GetCumulativeCoverage;
  if (matchPrefix(N, "llvm.bifrost.get.fragment.xy"))
    return BifrostOp::GetFragmentXY;
  if (matchPrefix(N, "llvm.bifrost.get.sample.position.array"))
    return BifrostOp::GetSamplePosArray;
  if (matchPrefix(N, "llvm.bifrost.ld.attr"))
    return BifrostOp::LdAttr;
  if (matchPrefix(N, "llvm.bifrost.ld.checked"))
    return BifrostOp::LdChecked;
  if (matchPrefix(N, "llvm.bifrost.ld.itile.stencil"))
    return BifrostOp::LdItileStencil;
  if (matchPrefix(N, "llvm.bifrost.ld.tile.depth"))
    return BifrostOp::LdTileDepth;
  if (matchPrefix(N, "llvm.bifrost.ld.tile.early.read"))
    return BifrostOp::LdTileEarlyRead;
  if (matchPrefix(N, "llvm.bifrost.ld.tile"))
    return BifrostOp::LdTile;
  if (matchPrefix(N, "llvm.bifrost.ld.uniform.fau"))
    return BifrostOp::LdUniformFau;
  if (matchPrefix(N, "llvm.bifrost.ld.uniform"))
    return BifrostOp::LdUniform;
  if (matchPrefix(N, "llvm.bifrost.ld.var.sys.center"))
    return BifrostOp::LdVarSysCenter;
  if (matchPrefix(N, "llvm.bifrost.ld.var.sys"))
    return BifrostOp::LdVarSys;
  if (matchPrefix(N, "llvm.bifrost.ld.var.buffer"))
    return BifrostOp::LdVarBuffer;
  if (matchPrefix(N, "llvm.bifrost.ld.var.auto") ||
      matchPrefix(N, "llvm.bifrost.ld.var.center.auto") ||
      matchPrefix(N, "llvm.bifrost.ld.var.center") ||
      matchPrefix(N, "llvm.bifrost.ld.var.flat.auto") ||
      matchPrefix(N, "llvm.bifrost.ld.var.flat") ||
      matchPrefix(N, "llvm.bifrost.ld.var.uflat") ||
      matchPrefix(N, "llvm.bifrost.ld.var"))
    return BifrostOp::LdVar;
  if (matchPrefix(N, "llvm.bifrost.lea.attr.tex"))
    return BifrostOp::LeaAttrTex;
  if (matchPrefix(N, "llvm.bifrost.s.emit"))
    return BifrostOp::SEmit;
  if (matchPrefix(N, "llvm.bifrost.sld.tile.early.read"))
    return BifrostOp::SldTileEarlyRead;
  if (matchPrefix(N, "llvm.bifrost.sld.tile"))
    return BifrostOp::SldTile;
  if (matchPrefix(N, "llvm.bifrost.st.checked"))
    return BifrostOp::StChecked;
  if (matchPrefix(N, "llvm.bifrost.st.cvt"))
    return BifrostOp::StCvt;
  if (matchPrefix(N, "llvm.bifrost.st.ucvt"))
    return BifrostOp::StUcvt;
  if (matchPrefix(N, "llvm.bifrost.texture.conv") ||
      matchPrefix(N, "llvm.bifrost.texture"))
    return BifrostOp::Texture;
  if (matchPrefix(N, "llvm.bifrost.var.tex.conv") ||
      matchPrefix(N, "llvm.bifrost.var.tex"))
    return BifrostOp::VarTex;
  if (matchPrefix(N, "llvm.bifrost.viewport.transform.position") ||
      matchPrefix(N, "llvm.bifrost.viewport.transform"))
    return BifrostOp::ViewportTransform;
  if (matchPrefix(N, "llvm.bifrost.zs.emit"))
    return BifrostOp::ZSEmit;
  if (matchPrefix(N, "llvm.bifrost.z.emit"))
    return BifrostOp::ZEmit;
  return BifrostOp::None;
}

static inline bool isNoAliasBifrostIntrinsic(BifrostOp Op) {
  switch (Op) {
  case BifrostOp::ViewportTransform:
  case BifrostOp::GetSamplePosArray:
  case BifrostOp::LdVarSys:
  case BifrostOp::LdVarSysCenter:
  case BifrostOp::GetFragmentXY:
  case BifrostOp::Texture:
  case BifrostOp::VarTex:
    return true;
  default:
    return false;
  }
}

static inline bool maliMayReadFromMemory(const Instruction *I) {
  if (!I->mayReadFromMemory())
    return false;
  BifrostOp Op = classifyBifrostCall(I);
  if (Op == BifrostOp::Texture || Op == BifrostOp::VarTex ||
      Op == BifrostOp::GetCumulativeCoverage)
    return false;
  return true;
}

static inline bool maliMayWriteToMemory(const Instruction *I) {
  if (!I->mayWriteToMemory())
    return false;
  BifrostOp Op = classifyBifrostCall(I);
  if (Op == BifrostOp::GetCumulativeCoverage)
    return false;
  return true;
}

static inline bool isBlockedBehindPhi(const Instruction *I) {
  if (isa<LoadInst>(I))
    return true;
  switch (classifyBifrostCall(I)) {
  case BifrostOp::LdChecked:
  case BifrostOp::LdItileStencil:
  case BifrostOp::LdTile:
  case BifrostOp::LdTileDepth:
  case BifrostOp::LdTileEarlyRead:
  case BifrostOp::LdUniform:
  case BifrostOp::LdUniformFau:
  case BifrostOp::LdVar:
  case BifrostOp::LdVarBuffer:
  case BifrostOp::LdVarSys:
  case BifrostOp::LdVarSysCenter:
  case BifrostOp::LeaAttrTex:
  case BifrostOp::SldTile:
  case BifrostOp::SldTileEarlyRead:
  case BifrostOp::Texture:
  case BifrostOp::VarTex:
    return true;
  default:
    return false;
  }
}

static inline const Value *getBifrostMemPtr(const Instruction *I) {
  BifrostOp Op = classifyBifrostCall(I);
  if (Op == BifrostOp::StCvt || Op == BifrostOp::StUcvt ||
      Op == BifrostOp::StChecked) {
    auto *CB = cast<CallBase>(I);
    if (CB->arg_size() >= 2 && CB->getArgOperand(1)->getType()->isPointerTy())
      return CB->getArgOperand(1);
  }
  return nullptr;
}

static inline const CallBase *traceLeaAttr(const Value *Ptr) {
  const Value *V = Ptr;
  for (int Depth = 0; Depth < 8 && V; ++Depth) {
    if (auto *ITP = dyn_cast<IntToPtrInst>(V)) {
      V = ITP->getOperand(0);
    } else if (auto *BC = dyn_cast<BitCastInst>(V)) {
      V = BC->getOperand(0);
    } else if (auto *IE = dyn_cast<InsertElementInst>(V)) {
      V = IE->getOperand(1);
    } else if (auto *EE = dyn_cast<ExtractElementInst>(V)) {
      V = EE->getVectorOperand();
    } else if (auto *CB = dyn_cast<CallBase>(V)) {
      if (const Function *Callee = CB->getCalledFunction()) {
        if (Callee->getName().startswith("llvm.bifrost.lea.attr."))
          return CB;
      }
      return nullptr;
    } else {
      return nullptr;
    }
  }
  return nullptr;
}

static inline bool bifrostPtrsNoAlias(const Value *P1, const Value *P2) {
  if (!P1 || !P2 || !P1->getType()->isPointerTy() || !P2->getType()->isPointerTy())
    return false;
  unsigned AS1 = P1->getType()->getPointerAddressSpace();
  unsigned AS2 = P2->getType()->getPointerAddressSpace();
  if (AS1 != AS2 && (AS1 >= 9 || AS2 >= 9))
    return true;
  const CallBase *L1 = traceLeaAttr(P1);
  const CallBase *L2 = traceLeaAttr(P2);
  if (L1 && L2 && L1->arg_size() >= 3 && L2->arg_size() >= 3) {
    auto *T1 = dyn_cast<ConstantInt>(L1->getArgOperand(1));
    auto *O1 = dyn_cast<ConstantInt>(L1->getArgOperand(2));
    auto *T2 = dyn_cast<ConstantInt>(L2->getArgOperand(1));
    auto *O2 = dyn_cast<ConstantInt>(L2->getArgOperand(2));
    if (T1 && O1 && T2 && O2) {
      if (T1->getZExtValue() != T2->getZExtValue() ||
          O1->getZExtValue() != O2->getZExtValue())
        return true;
    }
  }
  return false;
}

// Mirror isValidAAInst (0x02487980).
static inline bool isValidAAInst(const Instruction *I) {
  if (isa<MemIntrinsic>(I))
    return true;
  if (getBifrostMemPtr(I) != nullptr)
    return true;
  return MemoryLocation::getOrNone(I).has_value();
}

// Mirror Mali::MaliMemory::mayAlias (0x02487a40).
static inline bool maliMayAlias(const Instruction *I1, const Instruction *I2,
                                AAResults &AA) {
  if (!maliMayReadFromMemory(I1) && !maliMayWriteToMemory(I1))
    return false;
  if (!maliMayReadFromMemory(I2) && !maliMayWriteToMemory(I2))
    return false;
  if (!maliMayWriteToMemory(I1) && !maliMayWriteToMemory(I2))
    return false;

  BifrostOp Op1 = classifyBifrostCall(I1);
  BifrostOp Op2 = classifyBifrostCall(I2);
  if (isNoAliasBifrostIntrinsic(Op1) || isNoAliasBifrostIntrinsic(Op2))
    return false;

  auto isInvariantSamplePosLoad = [](const Instruction *I) -> bool {
    if (I->getMetadata(LLVMContext::MD_invariant_load))
      return true;
    auto *LI = dyn_cast<LoadInst>(I);
    if (!LI)
      return false;
    const Value *P = LI->getPointerOperand()->stripPointerCasts();
    if (auto *GEP = dyn_cast<GEPOperator>(P))
      P = GEP->getPointerOperand()->stripPointerCasts();
    if (auto *Inst = dyn_cast<Instruction>(P))
      return classifyBifrostCall(Inst) == BifrostOp::GetSamplePosArray;
    return false;
  };
  if (isInvariantSamplePosLoad(I1) || isInvariantSamplePosLoad(I2))
    return false;

  // Special case for atest/discard vs calling-conv 200/201 calls.
  if (auto *C1 = dyn_cast<CallInst>(I1)) {
    if (auto *C2 = dyn_cast<CallInst>(I2)) {
      if ((Op1 == BifrostOp::Atest || Op1 == BifrostOp::Discard) &&
          (C2->getCallingConv() & ~1u) == 200u)
        return false;
      if ((Op2 == BifrostOp::Atest || Op2 == BifrostOp::Discard) &&
          (C1->getCallingConv() & ~1u) == 200u)
        return false;
    }
  }

  if (!isValidAAInst(I1) || !isValidAAInst(I2))
    return true;

  MemoryLocation W1, R1, W2, R2;
  bool HasW1 = false, HasR1 = false, HasW2 = false, HasR2 = false;

  if (auto *MT1 = dyn_cast<MemTransferInst>(I1)) {
    W1 = MemoryLocation::getForArgument(MT1, 0, nullptr);
    R1 = MemoryLocation::getForArgument(MT1, 1, nullptr);
    HasW1 = true;
    HasR1 = true;
  } else if (const Value *BP1 = getBifrostMemPtr(I1)) {
    W1 = MemoryLocation::getBeforeOrAfter(BP1);
    HasW1 = true;
  } else if (I1->mayWriteToMemory()) {
    W1 = *MemoryLocation::getOrNone(I1);
    HasW1 = true;
  } else {
    R1 = *MemoryLocation::getOrNone(I1);
    HasR1 = true;
  }

  if (auto *MT2 = dyn_cast<MemTransferInst>(I2)) {
    W2 = MemoryLocation::getForArgument(MT2, 0, nullptr);
    R2 = MemoryLocation::getForArgument(MT2, 1, nullptr);
    HasW2 = true;
    HasR2 = true;
  } else if (const Value *BP2 = getBifrostMemPtr(I2)) {
    W2 = MemoryLocation::getBeforeOrAfter(BP2);
    HasW2 = true;
  } else if (I2->mayWriteToMemory()) {
    W2 = *MemoryLocation::getOrNone(I2);
    HasW2 = true;
  } else {
    R2 = *MemoryLocation::getOrNone(I2);
    HasR2 = true;
  }

  auto locsAlias = [&](const MemoryLocation &A, const MemoryLocation &B) {
    if (bifrostPtrsNoAlias(A.Ptr, B.Ptr))
      return false;
    return AA.alias(A, B) != AliasResult::NoAlias;
  };

  if (HasW1 && HasW2 && locsAlias(W1, W2))
    return true;
  if (HasW1 && HasR2 && locsAlias(W1, R2))
    return true;
  if (HasR1 && HasW2 && locsAlias(R1, W2))
    return true;
  return false;
}

static inline bool isAtestUsedByDiscardZero(const Instruction *I) {
  for (const User *U : I->users()) {
    auto *IC = dyn_cast<ICmpInst>(U);
    if (!IC || IC->getPredicate() != ICmpInst::ICMP_EQ)
      continue;
    const Value *Other = (IC->getOperand(0) == I) ? IC->getOperand(1)
                                                  : IC->getOperand(0);
    auto *CI = dyn_cast<ConstantInt>(Other);
    if (!CI || !CI->isZero())
      continue;
    if (IC->hasOneUse()) {
      if (auto *UI = dyn_cast<Instruction>(*IC->user_begin())) {
        if (classifyBifrostCall(UI) == BifrostOp::Discard)
          return true;
      }
    }
  }
  return false;
}

static inline bool isUsedByAtestDiscard(const Instruction *I,
                                        const BasicBlock *TargetBB,
                                        int Depth) {
  if (Depth > 16)
    return false;
  for (const User *U : I->users()) {
    auto *UI = dyn_cast<Instruction>(U);
    if (!UI)
      continue;
    if (UI->getParent() != TargetBB)
      continue;
    BifrostOp Op = classifyBifrostCall(UI);
    if (Op == BifrostOp::Atest || Op == BifrostOp::Discard)
      return true;
    if (isUsedByAtestDiscard(UI, TargetBB, Depth + 1))
      return true;
  }
  return false;
}

class FindBestBlockImpl {
  Function &F;
  AAResults &AA;
  DominatorTree &DT;
  PostDominatorTree &PDT;
  LoopInfo &LI;
  bool IsFragment;
  static constexpr unsigned MaxMoveInsts = 16;

  MapVector<BasicBlock *, SmallVector<Instruction *, 32>> Gathered;

  struct HoistTarget {
    BasicBlock *TargetBB = nullptr;
    SmallVector<BasicBlock *, 16> Between;
  };
  SmallDenseMap<BasicBlock *, HoistTarget, 4> HoistCache;

public:
  FindBestBlockImpl(Function &F, AAResults &AA, DominatorTree &DT,
                    PostDominatorTree &PDT, LoopInfo &LI, bool IsFragment)
      : F(F), AA(AA), DT(DT), PDT(PDT), LI(LI), IsFragment(IsFragment) {}

  void gatherInstructions() {
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (maliMayReadFromMemory(&I) || maliMayWriteToMemory(&I)) {
          Gathered[&BB].push_back(&I);
        } else {
          BifrostOp Op = classifyBifrostCall(&I);
          switch (Op) {
          case BifrostOp::GetSamplePosArray:
          case BifrostOp::LdVarSys:
          case BifrostOp::LdVarSysCenter:
          case BifrostOp::GetFragmentXY:
          case BifrostOp::LdAttr:
          case BifrostOp::LdChecked:
          case BifrostOp::LdTile:
          case BifrostOp::LdTileEarlyRead:
          case BifrostOp::LdItileStencil:
          case BifrostOp::LdTileDepth:
          case BifrostOp::SldTile:
          case BifrostOp::SldTileEarlyRead:
            Gathered[&BB].push_back(&I);
            break;
          default:
            break;
          }
        }
      }
    }
  }

  static void addBlocksBetween(BasicBlock *Start, BasicBlock *End,
                               SmallVectorImpl<BasicBlock *> &Between) {
    for (BasicBlock *Pred : predecessors(End)) {
      if (Pred == Start)
        continue;
      if (std::find(Between.begin(), Between.end(), Pred) != Between.end())
        continue;
      Between.push_back(Pred);
      addBlocksBetween(Start, Pred, Between);
    }
  }

  BasicBlock *findHoistTargetBB(BasicBlock *BB) {
    BasicBlock *Entry = &F.getEntryBlock();
    if (BB == Entry)
      return nullptr;
    BasicBlock *Cur = BB;
    do {
      if (Cur == Entry)
        return nullptr;
      BasicBlock *Next = Cur;
      bool AnyPred = false;
      for (BasicBlock *Pred : predecessors(Cur)) {
        AnyPred = true;
        Next = DT.findNearestCommonDominator(Next, Pred);
        if (!Next)
          return nullptr;
      }
      if (!AnyPred || Next == Cur)
        return nullptr;
      Cur = Next;
      if (!PDT.dominates(BB, Cur))
        return nullptr;
      Loop *CurL = LI.getLoopFor(Cur);
      Loop *BBL = LI.getLoopFor(BB);
      if (CurL == nullptr && BBL != nullptr)
        return nullptr;
      if (CurL == BBL)
        return Cur;
    } while (true);
  }

  bool hoistOperands(Instruction *I, BasicBlock *TargetBB,
                     SmallVectorImpl<Instruction *> &Worklist, bool AllowPhi,
                     bool BehindPhi, int Depth) {
    for (Use &U : I->operands()) {
      auto *OpI = dyn_cast<Instruction>(U.get());
      if (!OpI)
        continue;
      if (std::find(Worklist.begin(), Worklist.end(), OpI) != Worklist.end())
        continue;
      if (!DT.dominates(OpI->getParent(), TargetBB)) {
        if (static_cast<unsigned>(Depth + 1) + Worklist.size() >= MaxMoveInsts)
          return false;
        if (auto *PN = dyn_cast<PHINode>(OpI)) {
          if (!AllowPhi || PN->getNumIncomingValues() != 2)
            return false;
          auto *BI = dyn_cast<BranchInst>(TargetBB->getTerminator());
          if (!BI || !BI->isConditional())
            return false;
          for (unsigned i = 0; i < 2; ++i) {
            BasicBlock *IncBB = PN->getIncomingBlock(i);
            if (IncBB != TargetBB) {
              if (IncBB->getSinglePredecessor() != TargetBB ||
                  IncBB->getSingleSuccessor() != PN->getParent())
                return false;
            }
          }
        }
        if (BehindPhi && isBlockedBehindPhi(OpI))
          return false;
        if (auto *CB = dyn_cast<CallBase>(OpI)) {
          if (CB->isConvergent() && LI.getLoopFor(OpI->getParent()) != nullptr)
            return false;
        }
        if (maliMayReadFromMemory(OpI) || maliMayWriteToMemory(OpI))
          return false;
        if (!hoistOperands(OpI, TargetBB, Worklist, AllowPhi,
                           BehindPhi || isa<PHINode>(OpI), Depth + 1))
          return false;
      }
    }
    Worklist.push_back(I);
    return true;
  }

  bool hoistSingleInst(Instruction *I) {
    BasicBlock *BB = I->getParent();
    auto It = HoistCache.find(BB);
    if (It == HoistCache.end()) {
      HoistTarget HT;
      HT.TargetBB = findHoistTargetBB(BB);
      if (HT.TargetBB)
        addBlocksBetween(HT.TargetBB, BB, HT.Between);
      It = HoistCache.insert({BB, std::move(HT)}).first;
    }
    BasicBlock *TargetBB = It->second.TargetBB;
    if (!TargetBB)
      return false;

    auto &BBVec = Gathered[BB];
    for (Instruction *Other : BBVec) {
      if (Other == I)
        break;
      if (maliMayAlias(I, Other, AA))
        return false;
    }

    addBlocksBetween(TargetBB, BB, It->second.Between);
    for (BasicBlock *MidBB : It->second.Between) {
      auto &MidVec = Gathered[MidBB];
      for (Instruction *Other : MidVec) {
        if (maliMayAlias(I, Other, AA))
          return false;
      }
    }

    SmallVector<Instruction *, 16> Worklist;
    bool IsAtest = (classifyBifrostCall(I) == BifrostOp::Atest);
    if (!hoistOperands(I, TargetBB, Worklist, IsAtest, false, 0))
      return false;

    for (Instruction *MI : Worklist) {
      Instruction *Term = TargetBB->getTerminator();
      if (auto *PN = dyn_cast<PHINode>(MI)) {
        auto *BI = cast<BranchInst>(Term);
        Value *Cond = BI->getCondition();
        BasicBlock *TrueSucc = BI->getSuccessor(0);
        BasicBlock *FalseSucc = BI->getSuccessor(1);
        BasicBlock *TrueInc = (TrueSucc == PN->getParent()) ? TargetBB : TrueSucc;
        BasicBlock *FalseInc = (FalseSucc == PN->getParent()) ? TargetBB : FalseSucc;
        Value *TrueVal = PN->getIncomingValueForBlock(TrueInc);
        Value *FalseVal = PN->getIncomingValueForBlock(FalseInc);
        auto *SI = SelectInst::Create(Cond, TrueVal, FalseVal, "", Term);
        if (isa<FPMathOperator>(PN) && isa<FPMathOperator>(SI))
          SI->setFastMathFlags(PN->getFastMathFlags());
        SI->takeName(PN);
        PN->replaceAllUsesWith(SI);
        PN->eraseFromParent();
      } else {
        MI->moveBefore(Term);
      }
    }

    Gathered[TargetBB].push_back(I);
    auto &OldVec = Gathered[BB];
    auto Pos = std::find(OldVec.begin(), OldVec.end(), I);
    if (Pos != OldVec.end())
      OldVec.erase(Pos);
    return true;
  }

  bool trySink(Instruction *I) {
    BasicBlock *BB = I->getParent();
    BasicBlock *TargetBB = nullptr;
    unsigned NumInBB = 0;

    SmallVector<Instruction *, 32> Worklist;
    std::set<Instruction *> Visited;
    Worklist.push_back(I);

    while (!Worklist.empty()) {
      Instruction *Cur = Worklist.pop_back_val();
      if (NumInBB >= MaxMoveInsts)
        return false;

      for (User *U : Cur->users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI)
          continue;
        if (UI->getParent() == BB) {
          if (isa<PHINode>(UI) || UI->isTerminator() ||
              maliMayReadFromMemory(UI) || maliMayWriteToMemory(UI))
            return false;
          if (Visited.find(UI) == Visited.end())
            Worklist.push_back(UI);
        } else {
          BasicBlock *Candidate = TargetBB ? TargetBB : UI->getParent();
          if (auto *PN = dyn_cast<PHINode>(UI)) {
            for (unsigned i = 0, e = PN->getNumIncomingValues(); i < e; ++i) {
              BasicBlock *IncBB = PN->getIncomingBlock(i);
              Candidate = DT.findNearestCommonDominator(Candidate, IncBB);
              if (!Candidate)
                return false;
            }
          } else {
            Candidate = DT.findNearestCommonDominator(Candidate, UI->getParent());
            if (!Candidate)
              return false;
          }
          if (TargetBB != Candidate) {
            if (Candidate == BB || !DT.dominates(BB, Candidate))
              return false;
            TargetBB = Candidate;
          }
        }
      }

      Visited.insert(Cur);
      if (Cur->getParent() == BB)
        ++NumInBB;
    }

    if (!TargetBB)
      return false;

    Loop *TargetLoop = LI.getLoopFor(TargetBB);
    Loop *SrcLoop = LI.getLoopFor(BB);
    if ((TargetLoop != nullptr && SrcLoop == nullptr) ||
        (TargetLoop != SrcLoop && SrcLoop != nullptr))
      return false;

    if (auto *CB = dyn_cast<CallBase>(I)) {
      if (CB->isConvergent()) {
        if (TargetLoop != SrcLoop)
          return false;
        while (!PDT.dominates(TargetBB, BB)) {
          bool AnyPred = false;
          for (BasicBlock *Pred : predecessors(TargetBB)) {
            AnyPred = true;
            TargetBB = DT.findNearestCommonDominator(TargetBB, Pred);
            if (!TargetBB || TargetBB == BB)
              return false;
          }
          if (!AnyPred)
            return false;
        }
      }
    }

    SmallVector<Instruction *, 16> ToMove;
    for (Instruction &Inst : *BB) {
      if (Visited.count(&Inst))
        ToMove.push_back(&Inst);
    }

    // Alias check against later gathered instructions in BB.
    auto &BBVec = Gathered[BB];
    for (auto It = BBVec.rbegin(), E = BBVec.rend(); It != E; ++It) {
      if (*It == I)
        break;
      if (maliMayAlias(I, *It, AA))
        return false;
    }

    SmallVector<BasicBlock *, 32> Between;
    addBlocksBetween(BB, TargetBB, Between);
    for (BasicBlock *MidBB : Between) {
      auto &MidVec = Gathered[MidBB];
      for (Instruction *Other : MidVec) {
        if (maliMayAlias(I, Other, AA))
          return false;
      }
    }

    while (!ToMove.empty()) {
      Instruction *MI = ToMove.pop_back_val();
      MI->moveBefore(TargetBB->getFirstNonPHI());
    }

    auto &TargetVec = Gathered[TargetBB];
    TargetVec.insert(TargetVec.begin(), I);
    auto &OldVec = Gathered[BB];
    auto Pos = std::find(OldVec.begin(), OldVec.end(), I);
    if (Pos != OldVec.end())
      OldVec.erase(Pos);
    return true;
  }

  static bool sinkArith(BasicBlock *DstBB, BasicBlock *SrcBB) {
    SmallVector<BasicBlock *, 32> Between;
    Between.push_back(SrcBB);
    addBlocksBetween(SrcBB, DstBB, Between);

    bool Changed = false;
    for (auto It = SrcBB->rbegin(), E = SrcBB->rend(); It != E;) {
      Instruction *I = &*It++;
      if (I->isTerminator() || isa<AllocaInst>(I) || isa<PHINode>(I))
        continue;
      if (maliMayReadFromMemory(I) || maliMayWriteToMemory(I))
        continue;

      bool CanSink = true;
      for (User *U : I->users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI)
          continue;
        BasicBlock *UBB = UI->getParent();
        if (UBB == DstBB) {
          if (isa<PHINode>(UI)) {
            CanSink = false;
            break;
          }
        } else if (std::find(Between.begin(), Between.end(), UBB) !=
                   Between.end()) {
          CanSink = false;
          break;
        }
      }
      if (!CanSink)
        continue;

      BifrostOp Op = classifyBifrostCall(I);
      if ((Op == BifrostOp::Texture || Op == BifrostOp::LdVarBuffer) &&
          isUsedByAtestDiscard(I, DstBB, 0))
        continue;

      I->moveBefore(DstBB->getFirstNonPHI());
      Changed = true;
    }
    return Changed;
  }

  bool rewriteControlFlow(Instruction *Inst, BasicBlock *BB0, BasicBlock *BB1,
                          BasicBlock *BB2, bool *Continue) {
    SmallVector<BasicBlock *, 16> RegA, RegB;
    addBlocksBetween(BB1, BB0, RegA);
    RegA.push_back(BB0);
    addBlocksBetween(BB2, BB1, RegB);
    RegB.push_back(BB1);

    for (BasicBlock *BA : RegA) {
      auto &VecA = Gathered[BA];
      for (Instruction *IA : VecA) {
        for (BasicBlock *BB : RegB) {
          auto &VecB = Gathered[BB];
          for (Instruction *IB : VecB) {
            if (maliMayAlias(IA, IB, AA))
              return false;
          }
        }
        if (IA == Inst)
          break;
      }
    }

    BasicBlock *Split0 = SplitBlock(BB0, Inst->getNextNode());
    BasicBlock *Split1 = SplitBlock(BB1, BB1->getTerminator());
    BasicBlock *Split2 = SplitBlock(BB2, BB2->getTerminator());

    // Sink pure instructions in BB0 (reverse order) not used in BB0 into Split0.
    for (auto It = BB0->rbegin(), E = BB0->rend(); It != E;) {
      Instruction *I = &*It++;
      if (isa<PHINode>(I) || I->isTerminator())
        continue;
      if (maliMayReadFromMemory(I) || maliMayWriteToMemory(I))
        continue;
      bool UsedInBB0 = false;
      for (User *U : I->users()) {
        if (auto *UI = dyn_cast<Instruction>(U)) {
          if (UI->getParent() == BB0) {
            UsedInBB0 = true;
            break;
          }
        }
      }
      if (!UsedInBB0)
        I->moveBefore(Split0->getFirstNonPHI());
    }

    // Sink pure instructions feeding Split1's terminator from BB1 (reverse order) into Split1.
    SmallVector<Instruction *, 16> TermWorklist;
    Instruction *Term1 = Split1->getTerminator();
    for (Use &U : Term1->operands()) {
      if (auto *OpI = dyn_cast<Instruction>(U.get()))
        TermWorklist.push_back(OpI);
    }
    for (auto It = BB1->rbegin(), E = BB1->rend(); It != E;) {
      Instruction *I = &*It++;
      if (isa<PHINode>(I) || I->isTerminator())
        continue;
      if (maliMayReadFromMemory(I) || maliMayWriteToMemory(I))
        continue;
      auto Pos = std::find(TermWorklist.begin(), TermWorklist.end(), I);
      if (Pos == TermWorklist.end())
        continue;
      TermWorklist.erase(Pos);
      bool UsedInBB1 = false;
      for (User *U : I->users()) {
        if (auto *UI = dyn_cast<Instruction>(U)) {
          if (UI->getParent() == BB1) {
            UsedInBB1 = true;
            break;
          }
        }
      }
      if (UsedInBB1)
        continue;
      for (Use &U : I->operands()) {
        if (auto *OpI = dyn_cast<Instruction>(U.get())) {
          if (OpI->getParent() == BB1)
            TermWorklist.push_back(OpI);
        }
      }
      I->moveBefore(Split1->getFirstNonPHI());
    }

    // Recompute regions and check if any instruction in RegA depends on RegB.
    SmallVector<BasicBlock *, 16> RegA2, RegB2;
    addBlocksBetween(BB1, BB0, RegA2);
    RegA2.push_back(BB0);
    addBlocksBetween(BB2, BB1, RegB2);
    RegB2.push_back(BB1);

    bool CanSwap = true;
    for (BasicBlock *BA : RegA2) {
      for (Instruction &IA : *BA) {
        for (Use &U : IA.operands()) {
          if (auto *OpI = dyn_cast<Instruction>(U.get())) {
            if (std::find(RegB2.begin(), RegB2.end(), OpI->getParent()) !=
                RegB2.end()) {
              CanSwap = false;
              break;
            }
          }
        }
        if (!CanSwap)
          break;
      }
      if (!CanSwap)
        break;
    }

    if (CanSwap) {
      ReplaceInstWithInst(BB0->getTerminator(), BranchInst::Create(Split2));
      ReplaceInstWithInst(BB1->getTerminator(), BranchInst::Create(Split0));
      ReplaceInstWithInst(BB2->getTerminator(), BranchInst::Create(Split1));
      *Continue = true;

      auto &Vec0 = Gathered[BB0];
      auto &Vec1 = Gathered[BB1];
      auto Pos = std::find(Vec0.begin(), Vec0.end(), Inst);
      if (Pos != Vec0.end() && (Pos + 1) != Vec0.end()) {
        Vec1.append(Pos + 1, Vec0.end());
        Vec0.erase(Pos + 1, Vec0.end());
      }
    }

    MergeBlockIntoPredecessor(Split0);
    MergeBlockIntoPredecessor(Split1);
    MergeBlockIntoPredecessor(Split2);
    return true;
  }

  bool run() {
    bool Changed = false;
    const DataLayout &DL = F.getParent()->getDataLayout();

    // Phase 1: Hoist in forward BB order.
    for (BasicBlock &BB : F) {
      SmallVector<Instruction *, 16> Candidates;
      auto &BBVec = Gathered[&BB];
      for (Instruction *I : BBVec) {
        BifrostOp Op = classifyBifrostCall(I);
        if (IsFragment &&
            (Op == BifrostOp::LdItileStencil || Op == BifrostOp::LdTileDepth)) {
          Candidates.push_back(I);
          continue;
        }
        if (maliMayWriteToMemory(I) && Op != BifrostOp::None) {
          if (Op == BifrostOp::SEmit || Op == BifrostOp::StCvt ||
              Op == BifrostOp::ZEmit || Op == BifrostOp::ZSEmit ||
              Op == BifrostOp::Discard) {
            Candidates.push_back(I);
          } else if (Op == BifrostOp::Atest) {
            // On Valhall (Subtarget+9 == 0 unless early-z discard-only), hoist all atest.
            Candidates.push_back(I);
          }
        }
      }
      for (Instruction *I : Candidates) {
        if (hoistSingleInst(I)) {
          while (hoistSingleInst(I)) {
          }
          Changed = true;
        }
      }
    }

    // Phase 2: Sink in reverse BB order and reverse intra-block order.
    for (auto BIt = F.getBasicBlockList().rbegin(), BE = F.getBasicBlockList().rend(); BIt != BE; ++BIt) {
      BasicBlock *BB = &*BIt;
      SmallVector<Instruction *, 16> Candidates;
      auto &BBVec = Gathered[BB];
      for (Instruction *I : BBVec) {
        if (maliMayWriteToMemory(I))
          continue;
        if (isa<CallInst>(I)) {
          BifrostOp Op = classifyBifrostCall(I);
          if (IsFragment &&
              (Op == BifrostOp::LdItileStencil || Op == BifrostOp::LdTileDepth))
            continue;
          switch (Op) {
          case BifrostOp::GetFragmentXY:
          case BifrostOp::GetSamplePosArray:
          case BifrostOp::LdAttr:
          case BifrostOp::LdChecked:
          case BifrostOp::LdTile:
          case BifrostOp::LdTileEarlyRead:
          case BifrostOp::LdVarSys:
          case BifrostOp::LdVarSysCenter:
          case BifrostOp::SldTile:
          case BifrostOp::SldTileEarlyRead:
            Candidates.push_back(I);
            break;
          default:
            break;
          }
        } else if (auto *LI = dyn_cast<LoadInst>(I)) {
          bool ShouldSink = false;
          Value *Ptr = LI->getPointerOperand();
          if (auto *GEP = dyn_cast<GetElementPtrInst>(Ptr)) {
            if (auto *BaseI = dyn_cast<Instruction>(GEP->getPointerOperand())) {
              if (classifyBifrostCall(BaseI) == BifrostOp::GetSamplePosArray)
                ShouldSink = true;
            }
          }
          if (!ShouldSink) {
            uint64_t ValSize = DL.getTypeAllocSize(LI->getType()).getFixedSize();
            uint64_t PtrSize =
                DL.getTypeAllocSize(Ptr->getType()).getFixedSize();
            if (ValSize > PtrSize)
              ShouldSink = true;
          }
          if (ShouldSink)
            Candidates.push_back(I);
        }
      }

      for (auto CIt = Candidates.rbegin(), CE = Candidates.rend(); CIt != CE;
           ++CIt) {
        Instruction *I = *CIt;
        if (trySink(I)) {
          while (trySink(I)) {
          }
          Changed = true;
        }
      }
    }

    // Phase 3: sinkArith for atest (and if unchanged, zs.emit / z.emit / s.emit).
    auto runPhase3For = [&](ArrayRef<BifrostOp> Ops) -> bool {
      bool P3Changed = false;
      SmallVector<Instruction *, 8> Targets;
      for (BasicBlock &BB : F) {
        for (Instruction &I : BB) {
          BifrostOp Op = classifyBifrostCall(&I);
          if (std::find(Ops.begin(), Ops.end(), Op) != Ops.end())
            Targets.push_back(&I);
        }
      }
      for (Instruction *TI : Targets) {
        Instruction &I = *TI;
        {
          SmallVector<BasicBlock *, 16> Chain;
          BasicBlock *Cur = I.getParent();
          while (Cur) {
            Chain.push_back(Cur);
            Cur = findHoistTargetBB(Cur);
          }
          unsigned Idx = 0;
          if (Chain.size() >= 3) {
            for (unsigned K = 2; K < Chain.size(); ++K) {
              bool Cont = false;
              if (rewriteControlFlow(&I, Chain[Idx], Chain[Idx + 1], Chain[K],
                                     &Cont))
                P3Changed = true;
              if (!Cont)
                break;
              std::swap(Chain[Idx], Chain[Idx + 1]);
              ++Idx;
            }
          }
          if (Idx + 1 < Chain.size()) {
            if (sinkArith(Chain[Idx], Chain[Idx + 1]))
              P3Changed = true;
          }
        }
      }
      return P3Changed;
    };

    if (runPhase3For({BifrostOp::Atest})) {
      Changed = true;
      return Changed;
    }
    if (runPhase3For({BifrostOp::ZSEmit, BifrostOp::ZEmit, BifrostOp::SEmit}))
      Changed = true;

    return Changed;
  }
};

} // namespace fbb_detail

class MaliFindBestBlockPass : public llvm::PassInfoMixin<MaliFindBestBlockPass> {
  bool IsFragment;

public:
  explicit MaliFindBestBlockPass(bool IsFragment = false)
      : IsFragment(IsFragment) {}

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM) {
    if (F.isDeclaration())
      return llvm::PreservedAnalyses::all();
    auto &AA = FAM.getResult<llvm::AAManager>(F);
    auto &DT = FAM.getResult<llvm::DominatorTreeAnalysis>(F);
    auto &PDT = FAM.getResult<llvm::PostDominatorTreeAnalysis>(F);
    auto &LI = FAM.getResult<llvm::LoopAnalysis>(F);

    fbb_detail::FindBestBlockImpl Impl(F, AA, DT, PDT, LI, IsFragment);
    Impl.gatherInstructions();
    if (!Impl.run())
      return llvm::PreservedAnalyses::all();
    if (IsFragment)
      return llvm::PreservedAnalyses::none();
    llvm::PreservedAnalyses PA;
    PA.preserveSet<llvm::CFGAnalyses>();
    return PA;
  }
};

} // namespace pyllvm_mali

#endif // PYLLVM_MALI_FIND_BEST_BLOCK_H
