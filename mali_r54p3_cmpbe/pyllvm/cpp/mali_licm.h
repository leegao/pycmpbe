#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"

namespace pyllvm_mali {

/**
 * ARM Mali DDK r54p3 LICM wrapper (libGLES_mali.so 0x0295b444..0x02960c78).
 *
 * Enforces DDK's three cl::opt limits (from _GLOBAL__sub_I_LICM.cpp 0x029627bc):
 *   - licm-loop-inst-limit   = 350 (0x15e)
 *   - licm-loop-bb-limit     = 11  (0x0b)
 *   - licm-max-pressure-diff = 94  (0x5e) bits
 *
 * After upstream LLVM 15 LICMPass::run hoists loop-invariant instructions into
 * the preheader, HoistTrace::reducePressureAndFinishHoisting un-hoists leaf
 * instructions back to OrigBB->getFirstNonPHI() while accumulated live-in
 * register pressure exceeds 94 bits, plus un-hoists single-use fmul feeding
 * fadd/fsub (FMA fusion) and free fpext instructions.
 */
class MaliLICMPass : public llvm::PassInfoMixin<MaliLICMPass> {
  static constexpr unsigned kLoopInstLimit = 350;
  static constexpr unsigned kLoopBBLimit = 11;
  static constexpr int kMaxPressureDiffBits = 94;

  struct HoistInfo {
    llvm::Instruction *Inst = nullptr;
    llvm::BasicBlock *OrigBB = nullptr;
    int PressureDiff = 0;
    int NumHoistedUsers = 0;
    bool KeepHoisted = true;
  };

  static unsigned getSizeInBits(const llvm::Instruction *I) {
    if (!I)
      return 0;
    llvm::Type *Ty = I->getType();
    if (!Ty || Ty->isVoidTy())
      return 0;
    if (Ty->isPointerTy())
      return 8;  // DDK 0x02960a3c: (ptr_bits + 7) >> 3 -> 8 for 64-bit ptr
    unsigned Bits = Ty->getPrimitiveSizeInBits().getFixedSize();
    return (Bits == 1) ? 16 : Bits;
  }

  static bool isFreeFPExtUser(const llvm::User *U) {
    const auto *I = llvm::dyn_cast<llvm::Instruction>(U);
    if (!I)
      return false;
    unsigned Op = I->getOpcode();
    if (Op == llvm::Instruction::FAdd || Op == llvm::Instruction::FSub ||
        Op == llvm::Instruction::FMul || Op == llvm::Instruction::FCmp)
      return true;
    if (const auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(I)) {
      auto ID = II->getIntrinsicID();
      return ID == llvm::Intrinsic::fma || ID == llvm::Intrinsic::fmuladd ||
             ID == llvm::Intrinsic::maxnum || ID == llvm::Intrinsic::minnum;
    }
    return false;
  }

  static bool isUniformLoadLike(const llvm::Instruction *I) {
    if (const auto *CI = llvm::dyn_cast<llvm::CallInst>(I)) {
      if (const llvm::Function *F = CI->getCalledFunction()) {
        llvm::StringRef Name = F->getName();
        return Name.startswith("llvm.bifrost.ld.uniform.") ||
               Name.startswith("llvm.bifrost.get.buffer.of");
      }
    }
    return false;
  }

  static bool isPilotableSimple(const llvm::Instruction *I,
                                const llvm::Loop &L,
                                const llvm::DenseSet<const llvm::Instruction *> &HoistedSet) {
    // Mirror MaliIsPilotableAnalysisSimple::canPilotInstruction (0x02470d70):
    // uniform loads and pure arithmetic fed exclusively by uniform/constant
    // operands can be offloaded to the pilot shader (0 thread-reg pressure).
    if (isUniformLoadLike(I))
      return true;
    if (I->mayReadOrWriteMemory() || I->isTerminator() || llvm::isa<llvm::PHINode>(I))
      return false;
    // Check if all instruction operands are either uniform loads or already
    // defined outside the loop as pilotable.
    bool HasNonConstOp = false;
    for (const llvm::Use &U : I->operands()) {
      const llvm::Value *V = U.get();
      if (llvm::isa<llvm::Constant>(V))
        continue;
      HasNonConstOp = true;
      const auto *OpI = llvm::dyn_cast<llvm::Instruction>(V);
      if (!OpI)
        return false;
      if (isUniformLoadLike(OpI))
        continue;
      if (L.contains(OpI) || HoistedSet.count(OpI)) {
        if (!isPilotableSimple(OpI, L, HoistedSet))
          return false;
      } else {
        return false;
      }
    }
    return HasNonConstOp;
  }

public:
  llvm::PreservedAnalyses run(llvm::Loop &L, llvm::LoopAnalysisManager &AM,
                              llvm::LoopStandardAnalysisResults &AR,
                              llvm::LPMUpdater &U) {
    // 1. Check DDK loop block & instruction limits (0x0295bd50).
    if (L.getNumBlocks() >= kLoopBBLimit)
      return llvm::PreservedAnalyses::all();
    unsigned TotalInsts = 0;
    llvm::DenseMap<llvm::Instruction *, llvm::BasicBlock *> OrigBBMap;
    for (llvm::BasicBlock *BB : L.blocks()) {
      for (llvm::Instruction &I : *BB) {
        ++TotalInsts;
        OrigBBMap[&I] = BB;
      }
      if (TotalInsts >= kLoopInstLimit)
        return llvm::PreservedAnalyses::all();
    }

    llvm::BasicBlock *Preheader = L.getLoopPreheader();
    llvm::DenseSet<const llvm::Instruction *> PreheaderBefore;
    if (Preheader) {
      for (const llvm::Instruction &I : *Preheader)
        PreheaderBefore.insert(&I);
    }

    // 2. Run upstream LLVM 15 LICMPass.
    llvm::LICMPass UpstreamLICM(llvm::LICMOptions{});
    llvm::PreservedAnalyses PA = UpstreamLICM.run(L, AM, AR, U);

    if (!Preheader)
      return PA;

    // 3. Collect newly hoisted instructions in Preheader order.
    llvm::SmallVector<llvm::Instruction *, 32> HoistedInsts;
    llvm::DenseSet<const llvm::Instruction *> HoistedSet;
    for (llvm::Instruction &I : *Preheader) {
      if (!PreheaderBefore.count(&I) && OrigBBMap.count(&I)) {
        HoistedInsts.push_back(&I);
        HoistedSet.insert(&I);
      }
    }
    if (HoistedInsts.empty())
      return PA;

    // 4. Build HoistTrace entries and compute PressureDiff (0x0295bd80..0x0295beb8).
    std::vector<HoistInfo> Infos;
    Infos.reserve(HoistedInsts.size());
    llvm::DenseMap<const llvm::Instruction *, size_t> InfoIdx;
    int TotalPressure = 0;

    // Simulate DDK's incremental hoisting order (0x0295bd80..0x0295beb8):
    // When I is hoisted, an operand OpI (non-PHI Instruction) has its
    // live-in register freed iff I is OpI's ONLY remaining in-loop user
    // (counting both instructions still in L and instructions later in HoistedInsts).
    llvm::DenseSet<const llvm::Instruction *> AlreadyHoisted;
    for (llvm::Instruction *I : HoistedInsts) {
      HoistInfo Info;
      Info.Inst = I;
      Info.OrigBB = OrigBBMap[I];
      if (false && isPilotableSimple(I, L, HoistedSet)) {
        Info.PressureDiff = 0;
      } else {
        int Diff = static_cast<int>(getSizeInBits(I));
        for (const llvm::Use &OpU : I->operands()) {
          const auto *OpI = llvm::dyn_cast<llvm::Instruction>(OpU.get());
          if (!OpI || llvm::isa<llvm::PHINode>(OpI))
            continue;
          llvm::DenseSet<const llvm::Instruction *> InLoopUsers;
          for (const llvm::User *Usr : OpI->users()) {
            const auto *UsrI = llvm::dyn_cast<llvm::Instruction>(Usr);
            if (!UsrI)
              continue;
            if (L.contains(UsrI) ||
                (HoistedSet.count(UsrI) && !AlreadyHoisted.count(UsrI))) {
              InLoopUsers.insert(UsrI);
            }
          }
          if (InLoopUsers.size() == 1)
            Diff -= static_cast<int>(getSizeInBits(OpI));
        }
        Info.PressureDiff = Diff;
      }
      AlreadyHoisted.insert(I);
      TotalPressure += Info.PressureDiff;
      InfoIdx[I] = Infos.size();
      Infos.push_back(Info);
    }

    // Count hoisted users for DAG leaf tracking.
    for (const HoistInfo &Info : Infos) {
      for (const llvm::Use &OpU : Info.Inst->operands()) {
        if (const auto *OpI = llvm::dyn_cast<llvm::Instruction>(OpU.get())) {
          auto It = InfoIdx.find(OpI);
          if (It != InfoIdx.end())
            Infos[It->second].NumHoistedUsers++;
        }
      }
    }

    auto Cmp = [](const HoistInfo *A, const HoistInfo *B) {
      if (A->PressureDiff == B->PressureDiff)
        return getSizeInBits(A->Inst) < getSizeInBits(B->Inst);
      return A->PressureDiff < B->PressureDiff;
    };

    llvm::SmallVector<HoistInfo *, 32> Worklist;
    for (HoistInfo &Info : Infos) {
      if (Info.NumHoistedUsers == 0)
        Worklist.push_back(&Info);
    }
    std::stable_sort(Worklist.begin(), Worklist.end(), Cmp);

    llvm::SmallVector<std::pair<llvm::Instruction *, llvm::BasicBlock *>, 32> ToUnHoist;

    // 5a. Pressure-reduction loop (0x0295c3a0..0x0295c4c4).
    while (!Worklist.empty() && TotalPressure > kMaxPressureDiffBits) {
      HoistInfo *Cur = Worklist.pop_back_val();
      Cur->KeepHoisted = false;
      ToUnHoist.push_back({Cur->Inst, Cur->OrigBB});
      bool AddedNew = false;
      for (const llvm::Use &OpU : Cur->Inst->operands()) {
        if (const auto *OpI = llvm::dyn_cast<llvm::Instruction>(OpU.get())) {
          auto It = InfoIdx.find(OpI);
          if (It != InfoIdx.end()) {
            HoistInfo &OpInfo = Infos[It->second];
            OpInfo.NumHoistedUsers--;
            if (OpInfo.NumHoistedUsers == 0 && OpInfo.KeepHoisted) {
              Worklist.push_back(&OpInfo);
              AddedNew = true;
            }
          }
        }
      }
      if (AddedNew)
        std::stable_sort(Worklist.begin(), Worklist.end(), Cmp);
      TotalPressure -= Cur->PressureDiff;
    }

    // 5b. Post-pressure un-hoist of FMA-fusable fmul & free fpext (0x0295c4cc..0x0295c5bc).
    while (!Worklist.empty()) {
      HoistInfo *Cur = Worklist.pop_back_val();
      llvm::Instruction *I = Cur->Inst;
      bool UnHoist = false;
      if (I->hasOneUse() && I->getOpcode() == llvm::Instruction::FMul) {
        if (const auto *UsrI = llvm::dyn_cast<llvm::Instruction>(*I->user_begin())) {
          if (UsrI->getOpcode() == llvm::Instruction::FAdd ||
              UsrI->getOpcode() == llvm::Instruction::FSub) {
            UnHoist = true;
          }
        }
      } else if (I->getOpcode() == llvm::Instruction::FPExt) {
        bool AllFree = !I->use_empty();
        for (const llvm::User *Usr : I->users()) {
          if (!isFreeFPExtUser(Usr)) {
            AllFree = false;
            break;
          }
        }
        if (AllFree)
          UnHoist = true;
      }
      if (UnHoist) {
        Cur->KeepHoisted = false;
        ToUnHoist.push_back({I, Cur->OrigBB});
      }
    }

    // 6. Move un-hoisted instructions back to OrigBB->getFirstNonPHI() (0x0295c5c0..0x0295c638).
    for (auto &Pair : ToUnHoist) {
      llvm::Instruction *I = Pair.first;
      llvm::BasicBlock *OrigBB = Pair.second;
      I->moveBefore(&*OrigBB->getFirstNonPHI());
    }

    return PA;
  }
};

}  // namespace pyllvm_mali
