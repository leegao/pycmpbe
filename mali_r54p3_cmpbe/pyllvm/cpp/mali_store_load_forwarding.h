// Native LLVM 15.0.6 C++ re-implementation of Mali::MaliStoreLoadForwarding
// (libGLES_mali.so r54p3: vtable 0x02f73380, run @ 0x024bb7d0).
//
// Runs unhooked right before GVNPass (occ=2) in DummyModulePass::runOnModule.
// Eliminates redundant non-local store-of-load-from-same-address pairs:
//   %v = load T, T* %p
//   ... (no aliasing clobbers along any path to the store) ...
//   store T %v, T* %q   (where AA.alias(%p, %q) == MustAlias)
// When MemoryDependenceResults::getDependency(SI) is non-local and every
// NonLocalDepResult points to %v (LI), removes SI from MemDep and erases SI.

#pragma once

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/MemoryDependenceAnalysis.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"

namespace pyllvm_mali {

class MaliStoreLoadForwardingPass
    : public llvm::PassInfoMixin<MaliStoreLoadForwardingPass> {
public:
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM) {
    auto &MD = FAM.getResult<llvm::MemoryDependenceAnalysis>(F);
    auto &AA = FAM.getResult<llvm::AAManager>(F);
    bool Changed = false;

    for (llvm::BasicBlock &BB : F) {
      for (auto It = BB.begin(), E = BB.end(); It != E;) {
        llvm::Instruction *I = &*It++;
        auto *SI = llvm::dyn_cast<llvm::StoreInst>(I);
        if (!SI || SI->isVolatile())
          continue;
        auto *LI = llvm::dyn_cast<llvm::LoadInst>(SI->getValueOperand());
        if (!LI || LI->isVolatile())
          continue;

        // Upstream 0x024bb7d0 checks AA.alias(Loc(SI.ptr, 1), Loc(LI.ptr, 1)) == MustAlias.
        llvm::MemoryLocation StoreLoc(SI->getPointerOperand(),
                                      llvm::LocationSize::precise(1));
        llvm::MemoryLocation LoadLoc(LI->getPointerOperand(),
                                     llvm::LocationSize::precise(1));
        if (AA.alias(StoreLoc, LoadLoc) != llvm::AliasResult::MustAlias)
          continue;

        llvm::MemDepResult Dep = MD.getDependency(SI);
        if (!Dep.isNonLocal())
          continue;

        llvm::SmallVector<llvm::NonLocalDepResult, 8> Deps;
        MD.getNonLocalPointerDependency(SI, Deps);
        bool AllMatch = true;
        for (const llvm::NonLocalDepResult &NLD : Deps) {
          if (NLD.getResult().getInst() != LI) {
            AllMatch = false;
            break;
          }
        }
        if (!AllMatch)
          continue;

        MD.removeInstruction(SI);
        SI->eraseFromParent();
        Changed = true;
      }
    }

    if (!Changed)
      return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses PA;
    PA.preserveSet<llvm::CFGAnalyses>();
    return PA;
  }
};

} // namespace pyllvm_mali
