#pragma once

#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#include <set>
#include <vector>

namespace pyllvm_mali {

/* Mali::MaliInvariantContractPass (libGLES_mali.so 0x01f627c0).
 *
 * Mirrors `findEndNodes` + `MaliInvariantContractPassImpl::contractAndPropagate`:
 *   1. Locate stores / `@llvm.bifrost.st.*cvt*` to `addrspace(10)` (invariant
 *      vertex position / output slots).
 *   2. Compute the backward SSA def-use slice feeding those stores.
 *   3. Within that slice, fuse `fmul` + `fadd` pairs carrying `contract` into
 *      explicit `@llvm.fma.<ty>` intrinsics (retaining the original dead fadd
 *      with `contract` stripped to match upstream IR ordering), and strip
 *      `contract` from every instruction in the invariant slice.
 */
struct MaliInvariantContractPass
    : public llvm::PassInfoMixin<MaliInvariantContractPass> {

  static bool isAS10OutputStore(const llvm::Instruction &I) {
    if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
      return SI->getPointerAddressSpace() == 10;
    }
    if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
      if (auto *Callee = CI->getCalledFunction()) {
        llvm::StringRef Name = Callee->getName();
        if (Name.contains("st.cvt.") || Name.contains("st.ucvt.")) {
          for (auto &Arg : CI->args()) {
            if (auto *PTy = llvm::dyn_cast<llvm::PointerType>(Arg->getType())) {
              if (PTy->getAddressSpace() == 10)
                return true;
            }
          }
        }
      }
    }
    return false;
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    // 1. Seed backward BFS from addrspace(10) output stores.
    std::vector<llvm::Instruction *> Work;
    std::set<llvm::Instruction *> InvSlice;

    for (auto &BB : F) {
      for (auto &I : BB) {
        if (!isAS10OutputStore(I))
          continue;
        if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (auto *ValI = llvm::dyn_cast<llvm::Instruction>(SI->getValueOperand()))
            Work.push_back(ValI);
        } else if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (CI->arg_size() >= 1) {
            if (auto *ValI = llvm::dyn_cast<llvm::Instruction>(CI->getArgOperand(0)))
              Work.push_back(ValI);
          }
        }
      }
    }

    if (Work.empty())
      return llvm::PreservedAnalyses::all();

    while (!Work.empty()) {
      llvm::Instruction *Cur = Work.back();
      Work.pop_back();
      if (!InvSlice.insert(Cur).second)
        continue;
      for (llvm::Value *Op : Cur->operands()) {
        if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(Op)) {
          if (!InvSlice.count(OpI))
            Work.push_back(OpI);
        }
      }
    }

    bool Changed = false;
    llvm::Module &M = *F.getParent();

    // 2. Fuse contractable fmul + fadd inside InvSlice into @llvm.fma.<ty>.
    std::vector<llvm::BinaryOperator *> FAdds;
    for (auto &BB : F) {
      for (auto &I : BB) {
        if (!InvSlice.count(&I))
          continue;
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (BO && BO->getOpcode() == llvm::Instruction::FAdd &&
            BO->hasAllowContract()) {
          FAdds.push_back(BO);
        }
      }
    }

    for (auto *Add : FAdds) {
      llvm::Type *Ty = Add->getType();
      if (!Ty->isFloatTy() && !Ty->isHalfTy() && !Ty->isDoubleTy())
        continue;
      llvm::BinaryOperator *Mul = nullptr;
      llvm::Value *Addend = nullptr;
      for (unsigned idx = 0; idx < 2; ++idx) {
        if (auto *OpBO = llvm::dyn_cast<llvm::BinaryOperator>(Add->getOperand(idx))) {
          if (OpBO->getOpcode() == llvm::Instruction::FMul &&
              OpBO->getType() == Ty && InvSlice.count(OpBO) &&
              OpBO->hasAllowContract()) {
            Mul = OpBO;
            Addend = Add->getOperand(1 - idx);
            break;
          }
        }
      }
      if (!Mul)
        continue;

      llvm::IRBuilder<> B(Add);
      llvm::Function *FmaFn =
          llvm::Intrinsic::getDeclaration(&M, llvm::Intrinsic::fma, {Ty});
      auto *FmaCall =
          B.CreateCall(FmaFn, {Mul->getOperand(0), Mul->getOperand(1), Addend});
      llvm::FastMathFlags FMF = Add->getFastMathFlags();
      FMF.setAllowContract(false);
      FmaCall->setFastMathFlags(FMF);
      Add->replaceAllUsesWith(FmaCall);
      InvSlice.insert(FmaCall);
      Changed = true;
    }

    // 3. Strip `contract` from every FPMathOperator in InvSlice.
    for (auto *I : InvSlice) {
      if (llvm::isa<llvm::FPMathOperator>(I) && I->hasAllowContract()) {
        I->setHasAllowContract(false);
        Changed = true;
      }
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

}  // namespace pyllvm_mali
