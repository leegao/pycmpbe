#pragma once

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

namespace pyllvm_mali {

/// MaliUniformAllocationPass (slot_rva=0x02f737d0):
/// Binds resolved uniform buffer handles
/// (`@llvm.bifrost.get.buffer.of(metadata !M, i32 1)`) in
/// `@llvm.bifrost.ld.uniform.*` calls to constant buffer slot `i32 0`
/// (or `i32 2` when the offset is dynamic and flags == 0).
class MaliUniformAllocationPass
    : public llvm::PassInfoMixin<MaliUniformAllocationPass> {
public:
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    llvm::SmallPtrSet<llvm::Value *, 8> BufRegs;

    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        auto *CI = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!CI)
          continue;
        llvm::Function *Callee = CI->getCalledFunction();
        if (!Callee)
          continue;
        if (Callee->getName() == "llvm.bifrost.get.buffer.of" &&
            CI->arg_size() >= 2) {
          if (auto *Kind = llvm::dyn_cast<llvm::ConstantInt>(
                  CI->getArgOperand(1))) {
            if (Kind->getZExtValue() == 1) {
              BufRegs.insert(CI);
            }
          }
        }
      }
    }

    if (BufRegs.empty())
      return llvm::PreservedAnalyses::all();

    bool Changed = false;
    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        auto *CI = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!CI)
          continue;
        llvm::Function *Callee = CI->getCalledFunction();
        if (!Callee)
          continue;
        if (!Callee->getName().startswith("llvm.bifrost.ld.uniform."))
          continue;
        if (CI->arg_size() < 3)
          continue;
        llvm::Value *BufArg = CI->getArgOperand(0);
        if (!BufRegs.count(BufArg))
          continue;
        llvm::Value *OffArg = CI->getArgOperand(1);
        llvm::Value *FlgArg = CI->getArgOperand(2);
        bool IsDynOff = !llvm::isa<llvm::ConstantInt>(OffArg);
        bool IsFlgZero = false;
        if (auto *FlgC = llvm::dyn_cast<llvm::ConstantInt>(FlgArg))
          IsFlgZero = FlgC->isZero();
        uint64_t Slot = (IsDynOff && IsFlgZero) ? 2 : 0;
        CI->setArgOperand(
            0, llvm::ConstantInt::get(BufArg->getType(), Slot));
        Changed = true;
      }
    }

    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

} // namespace pyllvm_mali
