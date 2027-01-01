#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <tuple>
#include <vector>

namespace pyllvm_mali {

/* Mali::MaliLoadStoreVectorizer (libGLES_mali.so 0x02472b90 / mergeLS 0x02478fb0).
 *
 * ARM r54p3's MaliLoadStoreVectorizer extends LLVM's LoadStoreVectorizer with:
 *   1. Non-power-of-2 `<3 x float>` / `<3 x i32>` (96-bit) chains on Valhall.
 *   2. `@llvm.bifrost.ld.uniform.f32` contiguous vectorization (`v2`/`v3`/`v4`)
 *      and same-offset deduplication.
 *   3. Overlapping `@llvm.bifrost.ld.uniform.v2i16(buf, off)` + `(buf, off+2)`
 *      -> `@llvm.bifrost.ld.uniform.v3i16(buf, off)`.
 *   4. Contiguous `addrspace(1)` `load float`/`i32` chains.
 *   5. Contiguous `addrspace(0)` alloca and `addrspace(3)` global constant-expr
 *      `store float`/`i32` chains (including offset-0 `bitcast ([N x i8]* @G to T*)`).
 */
struct MaliLoadStoreVectorizerPass
    : public llvm::PassInfoMixin<MaliLoadStoreVectorizerPass> {

  static llvm::FunctionCallee getOrCreateLdUniform(llvm::Module &M,
                                                   llvm::Type *RetTy,
                                                   const std::string &Name) {
    llvm::LLVMContext &Ctx = M.getContext();
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);
    auto *FTy = llvm::FunctionType::get(RetTy, {I32, I32, I32}, false);
    auto Callee = M.getOrInsertFunction(Name, FTy);
    if (auto *Fn = llvm::dyn_cast<llvm::Function>(Callee.getCallee())) {
      Fn->setDoesNotAccessMemory();
      Fn->setDoesNotThrow();
      Fn->setWillReturn();
    }
    return Callee;
  }

  static void propagateLoadMetadata(llvm::LoadInst *VecLoad,
                                    const std::vector<llvm::LoadInst *> &Srcs) {
    if (Srcs.empty())
      return;
    llvm::LoadInst *First = Srcs[0];
    static const unsigned kMDKinds[] = {
        llvm::LLVMContext::MD_invariant_load,
        llvm::LLVMContext::MD_alias_scope,
        llvm::LLVMContext::MD_noalias,
        llvm::LLVMContext::MD_tbaa,
    };
    for (unsigned Kind : kMDKinds) {
      llvm::MDNode *MD = First->getMetadata(Kind);
      if (!MD)
        continue;
      bool AllMatch = true;
      for (size_t i = 1; i < Srcs.size(); ++i) {
        if (Srcs[i]->getMetadata(Kind) != MD) {
          AllMatch = false;
          break;
        }
      }
      if (AllMatch)
        VecLoad->setMetadata(Kind, MD);
    }
  }

  static bool isBarrierOrAliasMem(const llvm::Instruction &I, unsigned AS,
                                  bool IsLoadChain) {
    if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
      if (auto *Callee = CI->getCalledFunction()) {
        if (Callee->getName().startswith("llvm.bifrost.barrier"))
          return true;
      }
      if (!CI->onlyReadsMemory() && !CI->doesNotAccessMemory())
        return true;
    }
    if (IsLoadChain) {
      if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (SI->getPointerAddressSpace() == AS)
          return true;
      }
    } else {
      if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (LI->getPointerAddressSpace() == AS)
          return true;
      }
    }
    return false;
  }

  static bool vectorizeUniformLoads(llvm::BasicBlock &BB, llvm::Module &M) {
    // Key: (buf Value*, flags int64_t) -> offset -> list of (pos, CallInst*)
    using Key = std::pair<llvm::Value *, int64_t>;
    std::map<Key, std::map<int64_t, std::vector<std::pair<int, llvm::CallInst *>>>>
        Groups;
    int Pos = 0;
    for (auto &I : BB) {
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
        if (auto *Callee = CI->getCalledFunction()) {
          if (Callee->getName() == "llvm.bifrost.ld.uniform.f32" &&
              CI->arg_size() == 3) {
            auto *OffC = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(1));
            auto *FlgC = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(2));
            if (OffC && FlgC) {
              Groups[{CI->getArgOperand(0), FlgC->getSExtValue()}]
                    [OffC->getSExtValue()]
                        .push_back({Pos, CI});
            }
          }
        }
      }
      ++Pos;
    }
    if (Groups.empty())
      return false;

    bool Changed = false;
    llvm::LLVMContext &Ctx = M.getContext();
    llvm::Type *F32 = llvm::Type::getFloatTy(Ctx);
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);
    llvm::Type *I64 = llvm::Type::getInt64Ty(Ctx);

    for (auto &[K, OffMap] : Groups) {
      std::vector<int64_t> SortedOffs;
      for (auto &[Off, _] : OffMap)
        SortedOffs.push_back(Off);

      std::vector<std::vector<int64_t>> Runs;
      for (int64_t Off : SortedOffs) {
        if (!Runs.empty() && Off == Runs.back().back() + 4)
          Runs.back().push_back(Off);
        else
          Runs.push_back({Off});
      }

      for (const auto &Run : Runs) {
        size_t Idx = 0;
        while (Idx < Run.size()) {
          size_t Rem = Run.size() - Idx;
          size_t ChunkLen = (Rem >= 4) ? 4 : Rem;
          if (ChunkLen < 2) {
            auto &Occs = OffMap[Run[Idx]];
            if (Occs.size() >= 2) {
              llvm::CallInst *Keep = Occs[0].second;
              for (size_t j = 1; j < Occs.size(); ++j) {
                Occs[j].second->replaceAllUsesWith(Keep);
                Occs[j].second->eraseFromParent();
              }
              Changed = true;
            }
            Idx += ChunkLen;
            continue;
          }

          int64_t BaseOff = Run[Idx];
          llvm::CallInst *Earliest = nullptr;
          int EarliestPos = 1 << 30;
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            for (auto &[P, CI] : OffMap[Run[Idx + lane]]) {
              if (P < EarliestPos) {
                EarliestPos = P;
                Earliest = CI;
              }
            }
          }

          auto *VecTy = llvm::FixedVectorType::get(F32, ChunkLen);
          std::string FnName =
              "llvm.bifrost.ld.uniform.v" + std::to_string(ChunkLen) + "f32";
          auto Callee = getOrCreateLdUniform(M, VecTy, FnName);
          llvm::IRBuilder<> B(Earliest);
          auto *VecCall = B.CreateCall(
              Callee, {K.first, llvm::ConstantInt::get(I32, BaseOff),
                       llvm::ConstantInt::get(I32, K.second)});

          // Descending lane order, reverse occurrence order per lane.
          std::vector<llvm::CallInst *> ToErase;
          for (int lane = static_cast<int>(ChunkLen) - 1; lane >= 0; --lane) {
            auto &Occs = OffMap[BaseOff + lane * 4];
            for (auto it = Occs.rbegin(); it != Occs.rend(); ++it) {
              auto *Ext = B.CreateExtractElement(
                  VecCall, llvm::ConstantInt::get(I64, lane));
              it->second->replaceAllUsesWith(Ext);
              ToErase.push_back(it->second);
            }
          }
          for (auto *CI : ToErase)
            CI->eraseFromParent();
          Changed = true;
          Idx += ChunkLen;
        }
      }
    }
    return Changed;
  }

  static bool vectorizeOverlappingV2I16(llvm::BasicBlock &BB, llvm::Module &M) {
    using Key = std::pair<llvm::Value *, int64_t>;
    std::map<Key, std::map<int64_t, std::vector<std::pair<int, llvm::CallInst *>>>>
        Groups;
    int Pos = 0;
    for (auto &I : BB) {
      if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
        if (auto *Callee = CI->getCalledFunction()) {
          if (Callee->getName() == "llvm.bifrost.ld.uniform.v2i16" &&
              CI->arg_size() == 3) {
            auto *OffC = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(1));
            auto *FlgC = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(2));
            if (OffC && FlgC) {
              Groups[{CI->getArgOperand(0), FlgC->getSExtValue()}]
                    [OffC->getSExtValue()]
                        .push_back({Pos, CI});
            }
          }
        }
      }
      ++Pos;
    }
    if (Groups.empty())
      return false;

    bool Changed = false;
    llvm::LLVMContext &Ctx = M.getContext();
    llvm::Type *I16 = llvm::Type::getInt16Ty(Ctx);
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);
    llvm::Type *I64 = llvm::Type::getInt64Ty(Ctx);
    auto *V2I16 = llvm::FixedVectorType::get(I16, 2);
    auto *V3I16 = llvm::FixedVectorType::get(I16, 3);

    for (auto &[K, OffMap] : Groups) {
      std::set<int64_t> Used;
      for (auto &[Off, Occs0] : OffMap) {
        if (Used.count(Off) || Used.count(Off + 2))
          continue;
        auto It1 = OffMap.find(Off + 2);
        if (It1 == OffMap.end() || Occs0.size() != 1 || It1->second.size() != 1)
          continue;
        auto [P0, C0] = Occs0[0];
        auto [P1, C1] = It1->second[0];
        llvm::CallInst *Earliest = (P0 < P1) ? C0 : C1;
        auto Callee =
            getOrCreateLdUniform(M, V3I16, "llvm.bifrost.ld.uniform.v3i16");
        llvm::IRBuilder<> B(Earliest);
        auto *Vec = B.CreateCall(
            Callee, {K.first, llvm::ConstantInt::get(I32, Off),
                     llvm::ConstantInt::get(I32, K.second)});
        llvm::Value *Undef2 = llvm::UndefValue::get(V2I16);
        auto *E1 = B.CreateExtractElement(Vec, llvm::ConstantInt::get(I64, 1));
        auto *E2 = B.CreateExtractElement(Vec, llvm::ConstantInt::get(I64, 2));
        auto *I1_0 = B.CreateInsertElement(Undef2, E1, llvm::ConstantInt::get(I32, 0));
        auto *I1_1 = B.CreateInsertElement(I1_0, E2, llvm::ConstantInt::get(I32, 1));
        auto *E0 = B.CreateExtractElement(Vec, llvm::ConstantInt::get(I64, 0));
        auto *E1b = B.CreateExtractElement(Vec, llvm::ConstantInt::get(I64, 1));
        auto *I0_0 = B.CreateInsertElement(Undef2, E0, llvm::ConstantInt::get(I32, 0));
        auto *I0_1 = B.CreateInsertElement(I0_0, E1b, llvm::ConstantInt::get(I32, 1));
        C1->replaceAllUsesWith(I1_1);
        C0->replaceAllUsesWith(I0_1);
        C1->eraseFromParent();
        C0->eraseFromParent();
        Used.insert(Off);
        Used.insert(Off + 2);
        Changed = true;
      }
    }
    return Changed;
  }

  // Extract (BasePtr, ByteOffset, GEP*, BitCast*) for a pointer operand.
  struct PtrInfo {
    llvm::Value *Base = nullptr;
    int64_t Offset = 0;
    llvm::Instruction *GEP = nullptr;
    llvm::Instruction *BC = nullptr;
    bool IsConstGlobal = false;
  };

  static bool decomposePtr(llvm::Value *Ptr, const llvm::DataLayout &DL,
                           PtrInfo &Out) {
    llvm::Value *Cur = Ptr;
    if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(Cur)) {
      Out.BC = BC;
      Cur = BC->getOperand(0);
    }
    if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(Cur)) {
      llvm::APInt Off(64, 0);
      if (GEP->accumulateConstantOffset(DL, Off)) {
        Out.GEP = GEP;
        Out.Offset = Off.getSExtValue();
        Out.Base = GEP->getPointerOperand();
        return true;
      }
    }
    // Constant expression (e.g. addrspace(3) global bitcast/GEP or offset-0 bitcast).
    if (auto *CE = llvm::dyn_cast<llvm::ConstantExpr>(Ptr)) {
      llvm::APInt Off(64, 0);
      llvm::Value *Base =
          CE->stripAndAccumulateConstantOffsets(DL, Off, /*AllowNonInbounds=*/true);
      if (llvm::isa<llvm::GlobalVariable>(Base)) {
        Out.Base = Base;
        Out.Offset = Off.getSExtValue();
        Out.IsConstGlobal = true;
        return true;
      }
    }
    // Plain bitcast of base pointer (offset 0).
    if (Out.BC) {
      Out.Base = Cur;
      Out.Offset = 0;
      return true;
    }
    return false;
  }

  static bool vectorizeAS1Loads(llvm::BasicBlock &BB, const llvm::DataLayout &DL) {
    // Group 32-bit float and i32 loads together on (Base, AlignVal) so mixed
    // float/i32 chains vectorize as <N x i32> + bitcast (matching MaliVectorizer).
    using Key = std::pair<llvm::Value *, uint64_t>;
    struct LoadRec {
      int Pos;
      int GEPPos;
      llvm::LoadInst *LI;
      PtrInfo PI;
    };
    std::map<Key, std::map<int64_t, std::vector<LoadRec>>> Groups;
    std::vector<int> Barriers;
    std::map<llvm::Instruction *, int> InstPos;
    int Pos = 0;
    for (auto &I : BB) {
      InstPos[&I] = Pos;
      if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (LI->isSimple() && LI->getPointerAddressSpace() == 1 &&
            (LI->getType()->isFloatTy() || LI->getType()->isIntegerTy(32))) {
          PtrInfo PI;
          if (decomposePtr(LI->getPointerOperand(), DL, PI) && !PI.IsConstGlobal) {
            int GP = (PI.GEP && PI.GEP->getParent() == &BB && InstPos.count(PI.GEP))
                         ? InstPos[PI.GEP]
                         : -1;
            Groups[{PI.Base, LI->getAlign().value()}][PI.Offset]
                .push_back({Pos, GP, LI, PI});
          }
        }
      } else if (isBarrierOrAliasMem(I, 1, /*IsLoadChain=*/true)) {
        Barriers.push_back(Pos);
      }
      ++Pos;
    }
    if (Groups.empty())
      return false;

    bool Changed = false;
    llvm::LLVMContext &Ctx = BB.getContext();
    llvm::Type *I8 = llvm::Type::getInt8Ty(Ctx);
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);
    llvm::Type *F32 = llvm::Type::getFloatTy(Ctx);
    llvm::Type *I64 = llvm::Type::getInt64Ty(Ctx);

    for (auto &[K, OffMap] : Groups) {
      auto [Base, AlignVal] = K;
      std::vector<int64_t> SortedOffs;
      for (auto &[Off, _] : OffMap)
        SortedOffs.push_back(Off);

      std::vector<std::vector<int64_t>> Runs;
      for (int64_t Off : SortedOffs) {
        if (!Runs.empty() && Off == Runs.back().back() + 4)
          Runs.back().push_back(Off);
        else
          Runs.push_back({Off});
      }

      for (const auto &Run : Runs) {
        size_t Idx = 0;
        while (Idx < Run.size()) {
          size_t Rem = Run.size() - Idx;
          size_t ChunkLen = (Rem >= 4) ? 4 : Rem;
          if (ChunkLen < 2) {
            Idx += ChunkLen;
            continue;
          }
          int EarliestPos = 1 << 30, LatestPos = -1;
          llvm::LoadInst *EarliestLI = nullptr;
          llvm::Instruction *BaseGEP = nullptr;
          int BaseGEPPos = 1 << 30;
          bool HasI32 = false;
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            for (auto &R : OffMap[Run[Idx + lane]]) {
              if (R.Pos < EarliestPos) {
                EarliestPos = R.Pos;
                EarliestLI = R.LI;
              }
              if (R.Pos > LatestPos)
                LatestPos = R.Pos;
              if (R.LI->getType()->isIntegerTy(32))
                HasI32 = true;
              if (lane == 0 && R.PI.GEP && R.GEPPos >= 0 && R.GEPPos < BaseGEPPos) {
                BaseGEP = R.PI.GEP;
                BaseGEPPos = R.GEPPos;
              }
            }
          }
          bool Blocked = false;
          for (int B : Barriers) {
            if (EarliestPos < B && B < LatestPos) {
              Blocked = true;
              break;
            }
          }
          if (Blocked) {
            Idx += ChunkLen;
            continue;
          }

          int64_t BaseOff = Run[Idx];
          llvm::Type *ElemTy = HasI32 ? I32 : F32;
          auto *VecTy = llvm::FixedVectorType::get(ElemTy, ChunkLen);
          auto *VecPtrTy = llvm::PointerType::get(VecTy, 1);

          llvm::IRBuilder<> B(EarliestLI);
          llvm::Value *BaseI8Ptr = nullptr;
          if (BaseOff == 0) {
            BaseI8Ptr = Base;
          } else if (BaseGEP && BaseGEPPos < EarliestPos) {
            BaseI8Ptr = BaseGEP;
          } else {
            BaseI8Ptr = B.CreateGEP(I8, Base, llvm::ConstantInt::get(I64, BaseOff));
          }
          auto *VecBC = B.CreateBitCast(BaseI8Ptr, VecPtrTy);
          auto *VecLoad = B.CreateAlignedLoad(VecTy, VecBC, llvm::Align(AlignVal));

          std::vector<llvm::LoadInst *> ToErase;
          std::vector<llvm::Instruction *> MaybeDead;
          for (int lane = static_cast<int>(ChunkLen) - 1; lane >= 0; --lane) {
            auto &Recs = OffMap[BaseOff + lane * 4];
            for (auto it = Recs.rbegin(); it != Recs.rend(); ++it) {
              llvm::Value *Val = B.CreateExtractElement(
                  VecLoad, llvm::ConstantInt::get(I64, lane));
              if (Val->getType() != it->LI->getType())
                Val = B.CreateBitCast(Val, it->LI->getType());
              it->LI->replaceAllUsesWith(Val);
              ToErase.push_back(it->LI);
              if (it->PI.BC)
                MaybeDead.push_back(it->PI.BC);
              if (it->PI.GEP && it->PI.GEP != BaseI8Ptr)
                MaybeDead.push_back(it->PI.GEP);
            }
          }
          propagateLoadMetadata(VecLoad, ToErase);
          for (auto *LI : ToErase)
            LI->eraseFromParent();
          for (auto *I : MaybeDead) {
            if (I->use_empty())
              I->eraseFromParent();
          }
          Changed = true;
          Idx += ChunkLen;
        }
      }

      // Second pass for isolated scalar loads separated by a 4-byte gap
      // (Off and Off+8 -> 96-bit <3 x ElemTy> load, extracting lanes 2 and 0).
      std::vector<int64_t> Isolated;
      for (const auto &Run : Runs) {
        if (Run.size() == 1)
          Isolated.push_back(Run[0]);
      }
      std::set<int64_t> UsedIso;
      for (size_t i = 0; i + 1 < Isolated.size(); ++i) {
        int64_t Off0 = Isolated[i];
        int64_t Off1 = Isolated[i + 1];
        if (UsedIso.count(Off0) || Off1 != Off0 + 8 || (Off0 % 16) != 0 ||
            OffMap.count(Off0 - 8) || OffMap.count(Off1 + 8))
          continue;
        int EarliestPos = 1 << 30, LatestPos = -1;
        llvm::LoadInst *EarliestLI = nullptr;
        llvm::Instruction *BaseGEP = nullptr;
        int BaseGEPPos = 1 << 30;
        bool HasI32 = false;
        for (int64_t Off : {Off0, Off1}) {
          for (auto &R : OffMap[Off]) {
            if (R.Pos < EarliestPos) {
              EarliestPos = R.Pos;
              EarliestLI = R.LI;
            }
            if (R.Pos > LatestPos)
              LatestPos = R.Pos;
            if (R.LI->getType()->isIntegerTy(32))
              HasI32 = true;
            if (Off == Off0 && R.PI.GEP && R.GEPPos >= 0 && R.GEPPos < BaseGEPPos) {
              BaseGEP = R.PI.GEP;
              BaseGEPPos = R.GEPPos;
            }
          }
        }
        bool Blocked = false;
        for (int B : Barriers) {
          if (EarliestPos < B && B < LatestPos) {
            Blocked = true;
            break;
          }
        }
        if (Blocked)
          continue;

        llvm::Type *ElemTy = HasI32 ? I32 : F32;
        auto *VecTy = llvm::FixedVectorType::get(ElemTy, 3);
        auto *VecPtrTy = llvm::PointerType::get(VecTy, 1);

        llvm::IRBuilder<> B(EarliestLI);
        llvm::Value *BaseI8Ptr = nullptr;
        if (Off0 == 0) {
          BaseI8Ptr = Base;
        } else if (BaseGEP && BaseGEPPos < EarliestPos) {
          BaseI8Ptr = BaseGEP;
        } else {
          BaseI8Ptr = B.CreateGEP(I8, Base, llvm::ConstantInt::get(I64, Off0));
        }
        auto *VecBC = B.CreateBitCast(BaseI8Ptr, VecPtrTy);
        auto *VecLoad = B.CreateAlignedLoad(VecTy, VecBC, llvm::Align(AlignVal));

        std::vector<llvm::LoadInst *> ToErase;
        std::vector<llvm::Instruction *> MaybeDead;
        for (auto [Off, Lane] : {std::pair<int64_t, int64_t>{Off1, 2},
                                 std::pair<int64_t, int64_t>{Off0, 0}}) {
          auto &Recs = OffMap[Off];
          for (auto it = Recs.rbegin(); it != Recs.rend(); ++it) {
            llvm::Value *Val = B.CreateExtractElement(
                VecLoad, llvm::ConstantInt::get(I64, Lane));
            if (Val->getType() != it->LI->getType())
              Val = B.CreateBitCast(Val, it->LI->getType());
            it->LI->replaceAllUsesWith(Val);
            ToErase.push_back(it->LI);
            if (it->PI.BC)
              MaybeDead.push_back(it->PI.BC);
            if (it->PI.GEP && it->PI.GEP != BaseI8Ptr)
              MaybeDead.push_back(it->PI.GEP);
          }
        }
        propagateLoadMetadata(VecLoad, ToErase);
        for (auto *LI : ToErase)
          LI->eraseFromParent();
        for (auto *I : MaybeDead) {
          if (I->use_empty())
            I->eraseFromParent();
        }
        UsedIso.insert(Off0);
        UsedIso.insert(Off1);
        Changed = true;
      }
    }
    return Changed;
  }

  static bool vectorizeStores(llvm::BasicBlock &BB, const llvm::DataLayout &DL,
                              unsigned TargetAS) {
    // Group 32-bit float and i32 stores together on (Base, IsConstGlobal) so
    // mixed float/i32 chains vectorize as <N x i32> + bitcast (matching
    // MaliLoadStoreVectorizer / LLVM LoadStoreVectorizer::vectorizeStoreChain).
    using Key = std::pair<llvm::Value *, bool>;
    struct StoreRec {
      int Pos;
      llvm::StoreInst *SI;
      PtrInfo PI;
    };
    std::map<Key, std::map<int64_t, std::vector<StoreRec>>> Groups;
    std::vector<int> Barriers;
    int Pos = 0;
    for (auto &I : BB) {
      if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        llvm::Type *VTy = SI->getValueOperand()->getType();
        if (SI->isSimple() && SI->getPointerAddressSpace() == TargetAS &&
            (VTy->isFloatTy() || VTy->isIntegerTy(32))) {
          PtrInfo PI;
          if (decomposePtr(SI->getPointerOperand(), DL, PI)) {
            if (TargetAS == 3 && !PI.IsConstGlobal)
              goto next_inst;
            if (TargetAS == 0 && !llvm::isa<llvm::AllocaInst>(PI.Base))
              goto next_inst;
            Groups[{PI.Base, PI.IsConstGlobal}]
                  [PI.Offset]
                      .push_back({Pos, SI, PI});
          }
        }
      } else if (isBarrierOrAliasMem(I, TargetAS, /*IsLoadChain=*/false)) {
        Barriers.push_back(Pos);
      }
    next_inst:
      ++Pos;
    }
    if (Groups.empty())
      return false;

    bool Changed = false;
    llvm::LLVMContext &Ctx = BB.getContext();
    llvm::Type *I8 = llvm::Type::getInt8Ty(Ctx);
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);
    llvm::Type *F32 = llvm::Type::getFloatTy(Ctx);
    llvm::Type *I64 = llvm::Type::getInt64Ty(Ctx);

    for (auto &[K, OffMap] : Groups) {
      auto [Base, IsConstGlobal] = K;
      std::vector<int64_t> SortedOffs;
      for (auto &[Off, Recs] : OffMap) {
        if (Recs.size() == 1)
          SortedOffs.push_back(Off);
      }

      std::vector<std::vector<int64_t>> Runs;
      for (int64_t Off : SortedOffs) {
        if (!Runs.empty() && Off == Runs.back().back() + 4)
          Runs.back().push_back(Off);
        else
          Runs.push_back({Off});
      }

      llvm::Value *SharedBaseI8 = nullptr;
      llvm::Instruction *EarliestGroupInst = nullptr;
      if (!IsConstGlobal) {
        int MinP = 1 << 30;
        for (auto &[Off, Recs] : OffMap) {
          for (auto &R : Recs) {
            llvm::Instruction *Cand = R.PI.GEP ? R.PI.GEP : (R.PI.BC ? R.PI.BC : static_cast<llvm::Instruction *>(R.SI));
            if (R.Pos < MinP) {
              MinP = R.Pos;
              EarliestGroupInst = Cand;
            }
          }
        }
      }

      for (const auto &Run : Runs) {
        size_t Idx = 0;
        while (Idx < Run.size()) {
          size_t Rem = Run.size() - Idx;
          size_t ChunkLen = (Rem >= 4) ? 4 : Rem;
          if (ChunkLen < 2) {
            Idx += ChunkLen;
            continue;
          }
          int EarliestPos = 1 << 30, LatestPos = -1;
          llvm::StoreInst *LatestSI = nullptr;
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            auto &R = OffMap[Run[Idx + lane]][0];
            if (R.Pos < EarliestPos)
              EarliestPos = R.Pos;
            if (R.Pos > LatestPos) {
              LatestPos = R.Pos;
              LatestSI = R.SI;
            }
          }
          bool Blocked = false;
          for (int B : Barriers) {
            if (EarliestPos < B && B < LatestPos) {
              Blocked = true;
              break;
            }
          }
          if (Blocked) {
            Idx += ChunkLen;
            continue;
          }

          int64_t BaseOff = Run[Idx];
          bool HasI32 = false;
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            if (OffMap[BaseOff + lane * 4][0].SI->getValueOperand()->getType()->isIntegerTy(32))
              HasI32 = true;
          }
          llvm::Type *ElemTy = HasI32 ? I32 : F32;
          auto *VecTy = llvm::FixedVectorType::get(ElemTy, ChunkLen);
          auto *VecPtrTy = llvm::PointerType::get(VecTy, TargetAS);

          llvm::IRBuilder<> B(LatestSI);
          std::vector<llvm::Value *> LaneVals(ChunkLen, nullptr);
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            llvm::Value *V = OffMap[BaseOff + lane * 4][0].SI->getValueOperand();
            if (V->getType() != ElemTy)
              V = B.CreateBitCast(V, ElemTy);
            LaneVals[lane] = V;
          }
          llvm::Value *CurVec = llvm::UndefValue::get(VecTy);
          std::vector<llvm::StoreInst *> ToErase;
          std::vector<llvm::Instruction *> MaybeDead;
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            auto &R = OffMap[BaseOff + lane * 4][0];
            CurVec = B.CreateInsertElement(
                CurVec, LaneVals[lane],
                llvm::ConstantInt::get(I32, lane));
            ToErase.push_back(R.SI);
            if (R.PI.BC)
              MaybeDead.push_back(R.PI.BC);
            if (R.PI.GEP)
              MaybeDead.push_back(R.PI.GEP);
          }

          llvm::Value *DestPtr = nullptr;
          if (IsConstGlobal) {
            auto *GV = llvm::cast<llvm::GlobalVariable>(Base);
            if (BaseOff == 0) {
              DestPtr = llvm::ConstantExpr::getBitCast(GV, VecPtrTy);
            } else {
              llvm::Constant *Indices[] = {
                  llvm::ConstantInt::get(I32, 0),
                  llvm::ConstantInt::get(I64, BaseOff)};
              auto *GEP = llvm::ConstantExpr::getInBoundsGetElementPtr(
                  GV->getValueType(), GV, Indices);
              DestPtr = llvm::ConstantExpr::getBitCast(GEP, VecPtrTy);
            }
          } else {
            if (!SharedBaseI8) {
              llvm::Instruction *InsertBefore = EarliestGroupInst ? EarliestGroupInst : LatestSI;
              llvm::IRBuilder<> HB(InsertBefore);
              SharedBaseI8 = HB.CreateBitCast(Base, llvm::PointerType::get(I8, TargetAS));
            }
            llvm::Value *PtrI8 = SharedBaseI8;
            if (BaseOff != 0)
              PtrI8 = B.CreateGEP(I8, SharedBaseI8, llvm::ConstantInt::get(I64, BaseOff));
            DestPtr = B.CreateBitCast(PtrI8, VecPtrTy);
          }

          llvm::Align StoreAlign = OffMap[BaseOff][0].SI->getAlign();
          B.CreateAlignedStore(CurVec, DestPtr, StoreAlign);
          for (auto *SI : ToErase)
            SI->eraseFromParent();
          for (auto *I : MaybeDead) {
            if (I->use_empty())
              I->eraseFromParent();
          }
          Changed = true;
          Idx += ChunkLen;
        }
      }
    }
    return Changed;
  }

  static bool vectorizeConstGlobalLoads(llvm::BasicBlock &BB,
                                        const llvm::DataLayout &DL,
                                        unsigned TargetAS) {
    // Contiguous addrspace(3) constant-global load float/i32 chains
    // (mirrors vectorizeAS1Loads + vectorizeStores constant-expr GEP/bitcast).
    using Key = std::pair<llvm::Value *, uint64_t>;
    struct LoadRec {
      int Pos;
      llvm::LoadInst *LI;
      PtrInfo PI;
    };
    std::map<Key, std::map<int64_t, std::vector<LoadRec>>> Groups;
    std::vector<int> Barriers;
    int Pos = 0;
    for (auto &I : BB) {
      if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (LI->isSimple() && LI->getPointerAddressSpace() == TargetAS &&
            (LI->getType()->isFloatTy() || LI->getType()->isIntegerTy(32))) {
          PtrInfo PI;
          if (decomposePtr(LI->getPointerOperand(), DL, PI) && PI.IsConstGlobal) {
            Groups[{PI.Base, LI->getAlign().value()}][PI.Offset]
                .push_back({Pos, LI, PI});
          }
        }
      } else if (isBarrierOrAliasMem(I, TargetAS, /*IsLoadChain=*/true)) {
        Barriers.push_back(Pos);
      }
      ++Pos;
    }
    if (Groups.empty())
      return false;

    bool Changed = false;
    llvm::LLVMContext &Ctx = BB.getContext();
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);
    llvm::Type *F32 = llvm::Type::getFloatTy(Ctx);
    llvm::Type *I64 = llvm::Type::getInt64Ty(Ctx);

    for (auto &[K, OffMap] : Groups) {
      auto [Base, AlignVal] = K;
      auto *GV = llvm::cast<llvm::GlobalVariable>(Base);
      std::vector<int64_t> SortedOffs;
      for (auto &[Off, _] : OffMap)
        SortedOffs.push_back(Off);

      std::vector<std::vector<int64_t>> Runs;
      for (int64_t Off : SortedOffs) {
        if (!Runs.empty() && Off == Runs.back().back() + 4)
          Runs.back().push_back(Off);
        else
          Runs.push_back({Off});
      }

      for (const auto &Run : Runs) {
        size_t Idx = 0;
        while (Idx < Run.size()) {
          size_t Rem = Run.size() - Idx;
          size_t ChunkLen = (Rem >= 4) ? 4 : Rem;
          if (ChunkLen < 2) {
            Idx += ChunkLen;
            continue;
          }
          int EarliestPos = 1 << 30, LatestPos = -1;
          llvm::LoadInst *EarliestLI = nullptr;
          bool HasI32 = false;
          for (size_t lane = 0; lane < ChunkLen; ++lane) {
            for (auto &R : OffMap[Run[Idx + lane]]) {
              if (R.Pos < EarliestPos) {
                EarliestPos = R.Pos;
                EarliestLI = R.LI;
              }
              if (R.Pos > LatestPos)
                LatestPos = R.Pos;
              if (R.LI->getType()->isIntegerTy(32))
                HasI32 = true;
            }
          }
          bool Blocked = false;
          for (int B : Barriers) {
            if (EarliestPos < B && B < LatestPos) {
              Blocked = true;
              break;
            }
          }
          if (Blocked) {
            Idx += ChunkLen;
            continue;
          }

          int64_t BaseOff = Run[Idx];
          llvm::Type *ElemTy = HasI32 ? I32 : F32;
          auto *VecTy = llvm::FixedVectorType::get(ElemTy, ChunkLen);
          auto *VecPtrTy = llvm::PointerType::get(VecTy, TargetAS);

          llvm::Constant *SrcPtr = nullptr;
          if (BaseOff == 0) {
            SrcPtr = llvm::ConstantExpr::getBitCast(GV, VecPtrTy);
          } else {
            llvm::Constant *Indices[] = {
                llvm::ConstantInt::get(I32, 0),
                llvm::ConstantInt::get(I64, BaseOff)};
            auto *GEP = llvm::ConstantExpr::getInBoundsGetElementPtr(
                GV->getValueType(), GV, Indices);
            SrcPtr = llvm::ConstantExpr::getBitCast(GEP, VecPtrTy);
          }

          llvm::IRBuilder<> B(EarliestLI);
          auto *VecLoad = B.CreateAlignedLoad(VecTy, SrcPtr, llvm::Align(AlignVal));

          std::vector<llvm::LoadInst *> ToErase;
          for (int lane = static_cast<int>(ChunkLen) - 1; lane >= 0; --lane) {
            auto &Recs = OffMap[BaseOff + lane * 4];
            for (auto it = Recs.rbegin(); it != Recs.rend(); ++it) {
              llvm::Value *Val = B.CreateExtractElement(
                  VecLoad, llvm::ConstantInt::get(I64, lane));
              if (Val->getType() != it->LI->getType())
                Val = B.CreateBitCast(Val, it->LI->getType());
              it->LI->replaceAllUsesWith(Val);
              ToErase.push_back(it->LI);
            }
          }
          propagateLoadMetadata(VecLoad, ToErase);
          for (auto *LI : ToErase)
            LI->eraseFromParent();
          Changed = true;
          Idx += ChunkLen;
        }
      }
    }
    return Changed;
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    llvm::Module &M = *F.getParent();
    const llvm::DataLayout &DL = M.getDataLayout();
    bool Changed = false;
    for (auto &BB : F) {
      Changed |= vectorizeUniformLoads(BB, M);
      Changed |= vectorizeAS1Loads(BB, DL);
      Changed |= vectorizeStores(BB, DL, /*TargetAS=*/0);
      Changed |= vectorizeStores(BB, DL, /*TargetAS=*/3);
      Changed |= vectorizeConstGlobalLoads(BB, DL, /*TargetAS=*/3);
      Changed |= vectorizeOverlappingV2I16(BB, M);
    }
    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
