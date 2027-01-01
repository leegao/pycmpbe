#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#include <cstdint>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pyllvm_mali {

/* Mali::MaliRangeOptimize (libGLES_mali.so 0x249c240 / 0x24aca80):
 * Integer unsigned range tracking seeded from ZExt, LShr, and bitcount
 * intrinsics (ctlz/cttz/ctpop) — intentionally NOT And — to infer proven
 * `nuw`/`nsw` flags on add/sub/mul/shl with constant RHS.
 */
struct MaliRangeOptimizePass
    : public llvm::PassInfoMixin<MaliRangeOptimizePass> {
  struct URange {
    uint64_t Lo;
    uint64_t Hi;
    unsigned Width;
  };

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    std::unordered_map<const llvm::Value *, URange> Range;
    bool Changed = false;

    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(&I)) {
          unsigned SW = ZE->getSrcTy()->getScalarSizeInBits();
          unsigned DW = ZE->getDestTy()->getScalarSizeInBits();
          if (ZE->getType()->isIntegerTy() && SW <= 63 && DW <= 64) {
            Range[ZE] = {0, (uint64_t{1} << SW) - 1, DW};
          }
          continue;
        }
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          if (BO->getOpcode() == llvm::Instruction::LShr &&
              BO->getType()->isIntegerTy()) {
            unsigned W = BO->getType()->getIntegerBitWidth();
            if (W <= 64) {
              if (auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1))) {
                uint64_t Sh = C->getZExtValue();
                if (Sh < W) {
                  auto It = Range.find(BO->getOperand(0));
                  if (It != Range.end()) {
                    Range[BO] = {It->second.Lo >> Sh, It->second.Hi >> Sh, W};
                  } else {
                    uint64_t Mask = (W == 64) ? ~uint64_t{0} : ((uint64_t{1} << W) - 1);
                    Range[BO] = {0, Mask >> Sh, W};
                  }
                }
              }
            }
            continue;
          }
        }
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto *Callee = CI->getCalledFunction()) {
            auto ID = Callee->getIntrinsicID();
            if ((ID == llvm::Intrinsic::ctlz || ID == llvm::Intrinsic::cttz ||
                 ID == llvm::Intrinsic::ctpop) &&
                CI->getType()->isIntegerTy()) {
              unsigned W = CI->getType()->getIntegerBitWidth();
              if (W <= 64)
                Range[CI] = {0, W, W};
            }
          }
          continue;
        }
        auto *OBO = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(&I);
        if (!OBO || !I.getType()->isIntegerTy())
          continue;
        unsigned W = I.getType()->getIntegerBitWidth();
        if (W > 63)
          continue;
        auto *CI = llvm::dyn_cast<llvm::ConstantInt>(I.getOperand(1));
        if (!CI)
          continue;
        auto It = Range.find(I.getOperand(0));
        if (It == Range.end() || It->second.Width != W)
          continue;

        int64_t Imm = CI->getSExtValue();
        uint64_t Lo = It->second.Lo;
        uint64_t Hi = It->second.Hi;
        uint64_t UMax = (uint64_t{1} << W) - 1;
        uint64_t SMax = (uint64_t{1} << (W - 1)) - 1;
        bool HasNUW = OBO->hasNoUnsignedWrap();
        bool HasNSW = OBO->hasNoSignedWrap();
        bool NewNUW = HasNUW;
        bool NewNSW = HasNSW;
        unsigned Opc = I.getOpcode();

        if (Opc == llvm::Instruction::Shl && Imm >= 0 && static_cast<unsigned>(Imm) < W) {
          if (Hi <= (UMax >> Imm)) {
            NewNUW = true;
            if ((Hi << Imm) <= SMax)
              NewNSW = true;
            Range[&I] = {Lo << Imm, Hi << Imm, W};
          }
        } else if (Opc == llvm::Instruction::Add && Imm >= 0) {
          uint64_t UImm = static_cast<uint64_t>(Imm);
          bool IsDisjointLDU = false;
          if ((Hi & UImm) == 0) {
            for (const llvm::User *U : I.users()) {
              if (auto *CallU = llvm::dyn_cast<llvm::CallInst>(U)) {
                if (auto *CF = CallU->getCalledFunction();
                    CF && CF->getName().startswith("llvm.bifrost.ld.uniform.")) {
                  IsDisjointLDU = true;
                  break;
                }
              }
            }
          }
          if (!IsDisjointLDU && Hi + UImm <= UMax) {
            NewNUW = true;
            if (Hi + UImm <= SMax)
              NewNSW = true;
            Range[&I] = {Lo + UImm, Hi + UImm, W};
          }
        } else if (Opc == llvm::Instruction::Mul && Imm >= 0) {
          uint64_t UImm = static_cast<uint64_t>(Imm);
          if (UImm == 0 || Hi <= UMax / UImm) {
            NewNUW = true;
            if (Hi * UImm <= SMax)
              NewNSW = true;
            Range[&I] = {Lo * UImm, Hi * UImm, W};
          }
        } else if (Opc == llvm::Instruction::Sub && Imm >= 0) {
          uint64_t UImm = static_cast<uint64_t>(Imm);
          if (Lo >= UImm) {
            NewNUW = true;
            if (Hi <= SMax)
              NewNSW = true;
            Range[&I] = {Lo - UImm, Hi - UImm, W};
          }
        }

        if (NewNUW != HasNUW || NewNSW != HasNSW) {
          if (NewNUW)
            llvm::cast<llvm::Instruction>(&I)->setHasNoUnsignedWrap(true);
          if (NewNSW)
            llvm::cast<llvm::Instruction>(&I)->setHasNoSignedWrap(true);
          Changed = true;
        }
      }
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

/* Mali::MaliPilotShader (libGLES_mali.so 0x2498a90):
 * Promotes eligible extractelement uses of `@llvm.bifrost.ld.uniform.fau.*`
 * into `@llvm.bifrost.allocate.fau.<ty>(i32 4, i32 <fau_off>, i32 4)` calls
 * starting at byte offset 12, then sweeps dead helper instructions.
 */
struct MaliPilotShaderPass : public llvm::PassInfoMixin<MaliPilotShaderPass> {
  static constexpr int64_t kPilotFauBaseOffset = 12;

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    llvm::Module &M = *F.getParent();
    llvm::LLVMContext &Ctx = M.getContext();
    llvm::Type *I32 = llvm::Type::getInt32Ty(Ctx);

    std::unordered_map<const llvm::Value *, const llvm::Metadata *> DefBufMD;
    std::unordered_map<const llvm::Value *, std::pair<const llvm::Metadata *, int64_t>> OffExpr;
    struct LdInfo {
      const llvm::Metadata *MD;
      int64_t BaseOff;
      llvm::Type *ElemTy;
    };
    std::unordered_map<const llvm::Value *, LdInfo> LdMap;
    std::unordered_set<llvm::Instruction *> Removable;

    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          auto *Callee = CI->getCalledFunction();
          if (!Callee)
            continue;
          llvm::StringRef Name = Callee->getName();
          if (Name == "llvm.bifrost.get.uniform.buffer.offset.i32" &&
              CI->arg_size() == 1) {
            if (auto *MDV = llvm::dyn_cast<llvm::MetadataAsValue>(CI->getArgOperand(0))) {
              OffExpr[CI] = {MDV->getMetadata(), 0};
              Removable.insert(CI);
            }
          } else if (Name == "llvm.bifrost.default.uniform.buffer" &&
                     CI->arg_size() == 1) {
            if (auto *MDV = llvm::dyn_cast<llvm::MetadataAsValue>(CI->getArgOperand(0))) {
              DefBufMD[CI] = MDV->getMetadata();
              Removable.insert(CI);
            }
          } else if (Name.startswith("llvm.bifrost.ld.uniform.fau.") &&
                     CI->arg_size() == 4) {
            auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(CI->getType());
            if (!VTy)
              continue;
            llvm::Type *ETy = VTy->getElementType();
            if (!ETy->isFloatTy() && !ETy->isIntegerTy(32))
              continue;
            auto *ImmC = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(2));
            auto *MDV = llvm::dyn_cast<llvm::MetadataAsValue>(CI->getArgOperand(3));
            if (!ImmC || !MDV)
              continue;
            const llvm::Metadata *MD = MDV->getMetadata();
            auto ItBuf = DefBufMD.find(CI->getArgOperand(0));
            auto ItOff = OffExpr.find(CI->getArgOperand(1));
            if (ItBuf != DefBufMD.end() && ItBuf->second == MD &&
                ItOff != OffExpr.end() && ItOff->second.first == MD) {
              LdMap[CI] = {MD, ItOff->second.second + ImmC->getSExtValue(), ETy};
              Removable.insert(CI);
            }
          }
        } else if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          if (BO->getOpcode() == llvm::Instruction::Add &&
              BO->getType()->isIntegerTy(32)) {
            auto It = OffExpr.find(BO->getOperand(0));
            auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
            if (It != OffExpr.end() && C && C->getSExtValue() >= 0) {
              OffExpr[BO] = {It->second.first, It->second.second + C->getSExtValue()};
              Removable.insert(BO);
            }
          }
        }
      }
    }

    if (LdMap.empty())
      return llvm::PreservedAnalyses::all();

    struct Cand {
      llvm::ExtractElementInst *EE;
      llvm::Type *ElemTy;
      int64_t UboOff;
    };
    std::vector<Cand> Cands;
    std::set<int64_t> UniqueOffs;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(&I);
        if (!EE)
          continue;
        auto It = LdMap.find(EE->getVectorOperand());
        if (It == LdMap.end())
          continue;
        auto *LaneC = llvm::dyn_cast<llvm::ConstantInt>(EE->getIndexOperand());
        if (!LaneC || EE->getType() != It->second.ElemTy)
          continue;
        int64_t UboOff = It->second.BaseOff + LaneC->getSExtValue() * 4;
        Cands.push_back({EE, It->second.ElemTy, UboOff});
        UniqueOffs.insert(UboOff);
      }
    }

    if (Cands.empty())
      return llvm::PreservedAnalyses::all();

    std::map<int64_t, int64_t> FauOffMap;
    int64_t CurFau = kPilotFauBaseOffset;
    for (int64_t Off : UniqueOffs) {
      FauOffMap[Off] = CurFau;
      CurFau += 4;
    }

    for (auto &C : Cands) {
      std::string FnName = C.ElemTy->isFloatTy()
                               ? "llvm.bifrost.allocate.fau.f32"
                               : "llvm.bifrost.allocate.fau.i32";
      auto *FTy = llvm::FunctionType::get(C.ElemTy, {I32, I32, I32}, false);
      llvm::FunctionCallee Callee = M.getOrInsertFunction(FnName, FTy);
      if (auto *Fn = llvm::dyn_cast<llvm::Function>(Callee.getCallee()))
        Fn->addFnAttr(llvm::Attribute::ReadNone);
      llvm::IRBuilder<> B(C.EE);
      auto *NewCall = B.CreateCall(
          Callee, {llvm::ConstantInt::get(I32, 4),
                   llvm::ConstantInt::get(I32, FauOffMap[C.UboOff]),
                   llvm::ConstantInt::get(I32, 4)});
      C.EE->replaceAllUsesWith(NewCall);
      C.EE->eraseFromParent();
    }

    bool Dropped = true;
    while (Dropped) {
      Dropped = false;
      for (auto It = Removable.begin(); It != Removable.end();) {
        llvm::Instruction *Inst = *It;
        if (Inst->use_empty()) {
          Inst->eraseFromParent();
          It = Removable.erase(It);
          Dropped = true;
        } else {
          ++It;
        }
      }
    }

    return llvm::PreservedAnalyses::none();
  }
};

}  // namespace pyllvm_mali
