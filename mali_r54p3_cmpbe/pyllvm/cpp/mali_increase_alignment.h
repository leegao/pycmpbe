#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_map>

namespace pyllvm_mali {

/* Mali::MaliIncreaseAlignment (libGLES_mali.so 0x24647a0):
 * Tracks known alignment (clamped to 32 bytes) through alloca, bitcast,
 * inttoptr, shl/mul/add by constant, and GEP, and widens `, align N` on
 * loads and stores with addrspace <= 0xff when KnownAlign > CurAlign.
 */
struct MaliIncreaseAlignmentPass
    : public llvm::PassInfoMixin<MaliIncreaseAlignmentPass> {
  static uint64_t largestPow2Div(int64_t V, uint64_t Cap = 32) {
    if (V == 0)
      return Cap;
    uint64_t U = (V < 0) ? static_cast<uint64_t>(-V) : static_cast<uint64_t>(V);
    uint64_t LowBit = U & (~U + 1);
    return std::min<uint64_t>(LowBit, Cap);
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    const llvm::DataLayout &DL = F.getParent()->getDataLayout();
    std::unordered_map<const llvm::Value *, uint64_t> KnownAlign;

    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *AI = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
          uint64_t Al = AI->getAlign().value();
          KnownAlign[AI] = std::min<uint64_t>(std::max<uint64_t>(Al, 1), 32);
        } else if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(&I)) {
          auto It = KnownAlign.find(BC->getOperand(0));
          if (It != KnownAlign.end())
            KnownAlign[BC] = It->second;
        } else if (auto *ITP = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          auto It = KnownAlign.find(ITP->getOperand(0));
          if (It != KnownAlign.end())
            KnownAlign[ITP] = It->second;
        } else if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          if (!C)
            continue;
          unsigned Opc = BO->getOpcode();
          if (Opc == llvm::Instruction::Shl) {
            uint64_t Sh = std::min<uint64_t>(C->getZExtValue(), 5);
            KnownAlign[BO] = std::min<uint64_t>(uint64_t{1} << Sh, 32);
          } else if (Opc == llvm::Instruction::Mul) {
            uint64_t BaseAl = KnownAlign.count(BO->getOperand(0))
                                  ? KnownAlign[BO->getOperand(0)]
                                  : 1;
            int64_t CV = C->getSExtValue();
            KnownAlign[BO] = largestPow2Div(CV * static_cast<int64_t>(BaseAl), 32);
          } else if (Opc == llvm::Instruction::Add) {
            uint64_t BaseAl = KnownAlign.count(BO->getOperand(0))
                                  ? KnownAlign[BO->getOperand(0)]
                                  : 1;
            uint64_t OffAl = largestPow2Div(C->getSExtValue(), 32);
            KnownAlign[BO] = std::min<uint64_t>(std::gcd(BaseAl, OffAl), 32);
          }
        } else if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
          uint64_t BaseAl = KnownAlign.count(GEP->getPointerOperand())
                                ? KnownAlign[GEP->getPointerOperand()]
                                : 1;
          llvm::Type *CurTy = GEP->getSourceElementType();
          uint64_t StepAl = BaseAl;
          unsigned IdxNo = 0;
          for (auto It = GEP->idx_begin(); It != GEP->idx_end(); ++It, ++IdxNo) {
            uint64_t ElemSz = 1;
            if (IdxNo == 0) {
              ElemSz = DL.getTypeAllocSize(CurTy);
            } else if (auto *ATy = llvm::dyn_cast<llvm::ArrayType>(CurTy)) {
              CurTy = ATy->getElementType();
              ElemSz = DL.getTypeAllocSize(CurTy);
            } else if (auto *VTy = llvm::dyn_cast<llvm::VectorType>(CurTy)) {
              CurTy = VTy->getElementType();
              ElemSz = DL.getTypeAllocSize(CurTy);
            } else if (auto *STy = llvm::dyn_cast<llvm::StructType>(CurTy)) {
              if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(It->get())) {
                unsigned FIdx = CI->getZExtValue();
                uint64_t FOff = DL.getStructLayout(STy)->getElementOffset(FIdx);
                StepAl = std::gcd(StepAl, largestPow2Div(static_cast<int64_t>(FOff), 32));
                CurTy = STy->getElementType(FIdx);
                continue;
              }
            }
            if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(It->get())) {
              int64_t ByteOff = CI->getSExtValue() * static_cast<int64_t>(ElemSz);
              StepAl = std::gcd(StepAl, largestPow2Div(ByteOff, 32));
            } else if (KnownAlign.count(It->get())) {
              StepAl = std::gcd(StepAl, std::min<uint64_t>(KnownAlign[It->get()] * ElemSz, 32));
            } else {
              StepAl = std::gcd(StepAl, largestPow2Div(static_cast<int64_t>(ElemSz), 32));
            }
          }
          KnownAlign[GEP] = std::min<uint64_t>(std::max<uint64_t>(StepAl, 1), 32);
        }
      }
    }

    bool Changed = false;
    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (LI->getPointerAddressSpace() > 0xFF)
            continue;
          auto It = KnownAlign.find(LI->getPointerOperand());
          if (It != KnownAlign.end() && It->second > LI->getAlign().value()) {
            LI->setAlignment(llvm::Align(It->second));
            Changed = true;
          }
        } else if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (SI->getPointerAddressSpace() > 0xFF)
            continue;
          auto It = KnownAlign.find(SI->getPointerOperand());
          if (It != KnownAlign.end() && It->second > SI->getAlign().value()) {
            SI->setAlignment(llvm::Align(It->second));
            Changed = true;
          }
        }
      }
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
