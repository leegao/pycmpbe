// ValhallConvergence: native C++17 MachineFunctionPass mirroring
// ValhallConvergence::runOnMachineFunction (libGLES_mali.so RVA 0x1e61490)
// and llvm::Mali::ReversePostOrderBlocks (RVA 0x240fac0).

#include "valhall_convergence.h"
#include "valhall_target.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"

#include <utility>

using namespace llvm;

namespace pyllvm {

namespace {

/// Mirrors BlockOrder::recursivelySetupDummyEdges (0x24106f0):
/// adds temporary edges from each loop latch to each loop exit block so that
/// reversed-CFG post-order keeps loop bodies contiguous before their exits.
static void recursivelySetupDummyEdges(
    MachineLoop *L,
    SmallVectorImpl<std::pair<MachineBasicBlock *, MachineBasicBlock *>>
        &DummyEdges) {
  SmallVector<MachineBasicBlock *, 4> Latches;
  SmallVector<MachineBasicBlock *, 4> Exits;
  L->getLoopLatches(Latches);
  L->getExitBlocks(Exits);

  for (MachineBasicBlock *Latch : Latches) {
    for (MachineBasicBlock *Exit : Exits) {
      if (!Latch->isSuccessor(Exit)) {
        Latch->addSuccessor(Exit);
        DummyEdges.push_back({Latch, Exit});
      }
    }
  }
  for (MachineLoop *SubLoop : L->getSubLoops()) {
    recursivelySetupDummyEdges(SubLoop, DummyEdges);
  }
}

/// Mirrors llvm::Mali::ReversePostOrderBlocks (0x240fac0).
static bool reversePostOrderBlocks(MachineFunction &MF,
                                   const MachineDominatorTree &MDT,
                                   const MachineLoopInfo &MLI) {
  if (MF.size() <= 1) return false;

  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
  MF.RenumberBlocks();

  // 1. Record original fallthrough successors before adding dummy edges.
  DenseMap<MachineBasicBlock *, MachineBasicBlock *> Fallthroughs;
  for (auto It = MF.begin(), End = MF.end(); It != End; ++It) {
    MachineBasicBlock &MBB = *It;
    auto NextIt = std::next(It);
    if (NextIt == End) continue;
    if (!MBB.isSuccessor(&*NextIt)) continue;
    MachineBasicBlock *TBB = nullptr;
    MachineBasicBlock *FBB = nullptr;
    SmallVector<MachineOperand, 4> Cond;
    if (!TII->analyzeBranch(MBB, TBB, FBB, Cond, /*AllowModify=*/false)) {
      if ((!TBB && !FBB) || (TBB && !FBB && !Cond.empty())) {
        Fallthroughs[&MBB] = &*NextIt;
      }
    }
  }

  // 2. Add temporary loop latch -> exit edges.
  SmallVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, 16>
      DummyEdges;
  for (MachineLoop *L : MLI) {
    recursivelySetupDummyEdges(L, DummyEdges);
  }

  // 3. Reversed-CFG post-order DFS seeded from exit blocks in reverse MF order.
  SmallVector<MachineBasicBlock *, 16> Order;
  Order.reserve(MF.size());
  SmallVector<MachineBasicBlock *, 16> Worklist;
  SmallPtrSet<MachineBasicBlock *, 32> Visited;

  for (auto It = MF.rbegin(), End = MF.rend(); It != End; ++It) {
    MachineBasicBlock *MBB = &*It;
    if (MBB->succ_empty()) {
      Worklist.push_back(MBB);
      Visited.insert(MBB);
    }
  }

  while (!Worklist.empty()) {
    MachineBasicBlock *Cur = Worklist.back();
    MachineBasicBlock *BestPred = nullptr;
    for (MachineBasicBlock *Pred : Cur->predecessors()) {
      if (Visited.count(Pred)) continue;
      if (MDT.dominates(Cur, Pred)) continue;  // skip back-edges
      if (!BestPred || Pred->getNumber() < BestPred->getNumber()) {
        BestPred = Pred;
      }
    }
    if (BestPred) {
      Worklist.push_back(BestPred);
      Visited.insert(BestPred);
    } else {
      Order.push_back(Cur);
      Worklist.pop_back();
    }
  }

  // 4. Remove temporary dummy edges.
  for (const auto &Edge : DummyEdges) {
    Edge.first->removeSuccessor(Edge.second, /*NormalizeSuccessors=*/false);
  }

  if (Order.size() < 2) return false;

  // 5. Reorder MachineBasicBlocks to match `Order`, keeping original entry first.
  MachineBasicBlock *OrigEntry = &MF.front();
  bool Changed = false;
  for (size_t i = 1; i < Order.size(); ++i) {
    MachineBasicBlock *Prev = Order[i - 1];
    MachineBasicBlock *Cur = Order[i];
    auto PrevNext = std::next(Prev->getIterator());
    MachineBasicBlock *ActualNext =
        (PrevNext != MF.end()) ? &*PrevNext : nullptr;
    if (ActualNext != Cur) {
      Cur->moveAfter(Prev);
      Changed = true;
    }
  }
  if (!Changed) return false;

  if (&MF.front() != OrigEntry) {
    OrigEntry->moveBefore(&MF.front());
  }

  // 6. Fix up branches and fallthroughs for the new linear layout.
  DebugLoc DL;
  for (auto It = MF.begin(), End = MF.end(); It != End; ++It) {
    MachineBasicBlock &MBB = *It;
    auto NextIt = std::next(It);
    MachineBasicBlock *NextMBB = (NextIt != End) ? &*NextIt : nullptr;

    auto FTIt = Fallthroughs.find(&MBB);
    auto simplifyExistingBranch = [&]() {
      if (!NextMBB) return;
      MachineBasicBlock *TBB = nullptr;
      MachineBasicBlock *FBB = nullptr;
      SmallVector<MachineOperand, 4> Cond;
      if (TII->analyzeBranch(MBB, TBB, FBB, Cond, /*AllowModify=*/false)) {
        return;
      }
      if (!TBB && !FBB) return;
      if (TBB && !FBB && !Cond.empty()) return;

      if (FBB == NextMBB) {
        TII->removeBranch(MBB);
        TII->insertBranch(MBB, TBB, nullptr, Cond, DL);
      } else if (TBB == NextMBB) {
        if (Cond.empty()) {
          TII->removeBranch(MBB);
        } else if (!TII->reverseBranchCondition(Cond)) {
          TII->removeBranch(MBB);
          TII->insertBranch(MBB, FBB, nullptr, Cond, DL);
        }
      }
    };

    if (FTIt == Fallthroughs.end()) {
      simplifyExistingBranch();
    } else {
      MachineBasicBlock *OldFT = FTIt->second;
      if (NextMBB == OldFT) {
        simplifyExistingBranch();
      } else {
        MachineBasicBlock *TBB = nullptr;
        MachineBasicBlock *FBB = nullptr;
        SmallVector<MachineOperand, 4> Cond;
        if (NextMBB &&
            !TII->analyzeBranch(MBB, TBB, FBB, Cond, /*AllowModify=*/false) &&
            TBB == NextMBB && !FBB && !Cond.empty() &&
            !TII->reverseBranchCondition(Cond)) {
          TII->removeBranch(MBB);
          TII->insertBranch(MBB, OldFT, nullptr, Cond, DL);
        } else {
          SmallVector<MachineOperand, 0> EmptyCond;
          TII->insertBranch(MBB, OldFT, nullptr, EmptyCond, DL);
        }
      }
    }
  }

  return true;
}

class ValhallConvergencePass final : public MachineFunctionPass {
public:
  static char ID;
  ValhallConvergencePass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "PyLLVM ValhallConvergence";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<MachineDominatorTree>();
    AU.addRequired<MachineLoopInfo>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto &MDT = getAnalysis<MachineDominatorTree>();
    const auto &MLI = getAnalysis<MachineLoopInfo>();
    return reversePostOrderBlocks(MF, MDT, MLI);
  }
};

char ValhallConvergencePass::ID = 0;

}  // namespace

MachineFunctionPass *createValhallConvergencePass() {
  return new ValhallConvergencePass();
}

}  // namespace pyllvm
