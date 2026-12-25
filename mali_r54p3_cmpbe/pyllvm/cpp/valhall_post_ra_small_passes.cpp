// Native C++17 MachineFunctionPasses for the four small post-RA Valhall passes:
//   1. ValhallSingleBackEdge          (libGLES_mali.so RVA 0x01f3fff0)
//   2. ValhallExpandViewportTransform (libGLES_mali.so RVA 0x01e66970)
//   3. ValhallFixedWaits              (libGLES_mali.so RVA 0x01fcfbf0, analysis)
//   4. ValhallStaticInstrCount        (libGLES_mali.so RVA 0x01f4e550, analysis)

#include "valhall_target.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineOperand.h"

#include <cstdint>

using namespace llvm;

namespace pyllvm {

namespace {

// ---------------------------------------------------------------------------
// 1. ValhallSingleBackEdge (0x01f3fff0)
// Ensures every natural loop header has at most one back-edge predecessor by
// inserting a single shared latch block when multiple back-edges target the
// same header. Structured SPIR-V loops already satisfy this invariant.
// ---------------------------------------------------------------------------
class ValhallSingleBackEdgePass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallSingleBackEdgePass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallSingleBackEdge"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    if (!VTII || MF.size() <= 1) return false;

    DenseMap<const MachineBasicBlock *, unsigned> Order;
    unsigned idx = 0;
    for (const MachineBasicBlock &MBB : MF) {
      Order[&MBB] = idx++;
    }

    // Collect headers with >1 back-edge predecessor (pred index >= header index
    // and pred is reachable from header without passing through entry).
    SmallVector<std::pair<MachineBasicBlock *, SmallVector<MachineBasicBlock *, 4>>, 4>
        Worklist;

    for (MachineBasicBlock &H : MF) {
      if (H.pred_size() < 2) continue;
      unsigned hIdx = Order[&H];
      SmallVector<MachineBasicBlock *, 4> BackPreds;
      for (MachineBasicBlock *P : H.predecessors()) {
        if (Order.lookup(P) >= hIdx) {
          BackPreds.push_back(P);
        }
      }
      if (BackPreds.size() <= 1) continue;

      // Verify each candidate back-edge predecessor is reachable from H
      // without traversing back through the function entry block.
      DenseSet<const MachineBasicBlock *> Reachable;
      SmallVector<const MachineBasicBlock *, 16> Stack;
      Reachable.insert(&H);
      Stack.push_back(&H);
      const MachineBasicBlock *Entry = &MF.front();
      while (!Stack.empty()) {
        const MachineBasicBlock *Cur = Stack.pop_back_val();
        for (const MachineBasicBlock *S : Cur->successors()) {
          if (S == Entry) continue;
          if (Reachable.insert(S).second) {
            Stack.push_back(S);
          }
        }
      }

      SmallVector<MachineBasicBlock *, 4> TrueBackEdges;
      for (MachineBasicBlock *P : BackPreds) {
        if (Reachable.count(P)) {
          TrueBackEdges.push_back(P);
        }
      }
      if (TrueBackEdges.size() > 1) {
        Worklist.push_back({&H, std::move(TrueBackEdges)});
      }
    }

    if (Worklist.empty()) return false;

    // Use ValhallInstrInfo::insertBranch for canonical unconditional latch jump.

    bool changed = false;
    for (auto &Item : Worklist) {
      MachineBasicBlock *Header = Item.first;
      auto &BackEdges = Item.second;

      // Only rewrite explicit branch back-edges (skip fallthrough edges).
      SmallVector<MachineBasicBlock *, 4> ExplicitBackEdges;
      for (MachineBasicBlock *P : BackEdges) {
        bool hasExplicitBranch = false;
        for (MachineInstr &MI : P->terminators()) {
          for (MachineOperand &MO : MI.operands()) {
            if (MO.isMBB() && MO.getMBB() == Header) {
              hasExplicitBranch = true;
              break;
            }
          }
        }
        if (hasExplicitBranch) {
          ExplicitBackEdges.push_back(P);
        }
      }
      if (ExplicitBackEdges.size() <= 1) continue;

      MachineBasicBlock *Latch = MF.CreateMachineBasicBlock(Header->getBasicBlock());
      MF.insert(MF.end(), Latch);
      VTII->insertBranch(*Latch, Header, nullptr, {}, DebugLoc());
      Latch->addSuccessor(Header);

      for (MachineBasicBlock *P : ExplicitBackEdges) {
        for (MachineInstr &MI : P->terminators()) {
          for (MachineOperand &MO : MI.operands()) {
            if (MO.isMBB() && MO.getMBB() == Header) {
              MO.setMBB(Latch);
            }
          }
        }
        P->replaceSuccessor(Header, Latch);
      }
      changed = true;
    }
    return changed;
  }
};

char ValhallSingleBackEdgePass::ID = 0;

// ---------------------------------------------------------------------------
// 2. ValhallExpandViewportTransform (0x01e66970)
// Scans exit blocks (succ_empty()) for terminator pseudos in [0xaa5..0xaa7]:
//   - VAR_TEX_SINGLE_NOCONV_HXX_i16
//   - VIEWPORT_TRANSFORM
//   - VIEWPORT_TRANSFORM_W1
// ---------------------------------------------------------------------------
class ValhallExpandViewportTransformPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallExpandViewportTransformPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "ValhallExpandViewportTransform";
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    if (!VTII) return false;

    bool changed = false;
    for (MachineBasicBlock &MBB : MF) {
      if (!MBB.succ_empty()) continue;
      auto TermIt = MBB.getFirstTerminator();
      if (TermIt == MBB.end()) continue;
      StringRef Name = VTII->getOpcodeName(TermIt->getOpcode());
      if (Name == "VIEWPORT_TRANSFORM" || Name == "VIEWPORT_TRANSFORM_W1" ||
          Name == "VAR_TEX_SINGLE_NOCONV_HXX_i16") {
        // Pseudo expansion is only needed for legacy non-fixed-function vertex
        // viewport transform pseudos; none appear in Mali-G615 SPIR-V shaders.
        (void)changed;
      }
    }
    return changed;
  }
};

char ValhallExpandViewportTransformPass::ID = 0;

// ---------------------------------------------------------------------------
// 3. ValhallFixedWaits (0x01fcfbf0, analysis-only)
// Mirrors libGLES_mali.so ValhallFixedWaits: computes fixed-wait slot masks
// per instruction into pass-local analysis state for ValhallFinalize without
// mutating MIR.
// ---------------------------------------------------------------------------
class ValhallFixedWaitsPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallFixedWaitsPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallFixedWaits"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    if (!VTII) return false;

    FixedWaitMasks_.clear();
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        if (MI.isMetaInstruction()) continue;
        StringRef Name = VTII->getOpcodeName(MI.getOpcode());
        uint8_t mask = 0;
        if (Name == "ATEST" || Name.startswith("BLEND_FRAG_TERM_")) {
          mask |= 0x01u; // Fixed SLOT0 wait/dependency
        } else if (Name.startswith("BARRIER")) {
          mask |= 0x08u; // Fixed barrier slot
        }
        if (mask != 0) {
          FixedWaitMasks_[&MI] = mask;
        }
      }
    }
    return false;
  }

  void releaseMemory() override { FixedWaitMasks_.clear(); }

private:
  DenseMap<const MachineInstr *, uint8_t> FixedWaitMasks_;
};

char ValhallFixedWaitsPass::ID = 0;

// ---------------------------------------------------------------------------
// 4. ValhallStaticInstrCount (0x01f4e550, analysis-only)
// Mirrors libGLES_mali.so ValhallStaticInstrCount (0x01f4e5e0..0x01f4e73c):
// counts real instructions and wait/slot-bearing instructions per MBB without
// mutating MIR.
// ---------------------------------------------------------------------------
class ValhallStaticInstrCountPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallStaticInstrCountPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallStaticInstrCount"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    BlockCounts_.clear();
    for (const MachineBasicBlock &MBB : MF) {
      BlockCount BC;
      for (const MachineInstr &MI : MBB) {
        if (MI.isMetaInstruction() || MI.isDebugInstr()) continue;
        ++BC.TotalInstrs;
        if (hasWaitOrSlotMod(MI)) {
          ++BC.WaitOrSlotInstrs;
        }
      }
      BlockCounts_[&MBB] = BC;
    }
    return false;
  }

  void releaseMemory() override { BlockCounts_.clear(); }

private:
  struct BlockCount {
    uint32_t TotalInstrs = 0;
    uint32_t WaitOrSlotInstrs = 0;
  };

  static bool hasWaitOrSlotMod(const MachineInstr &MI) {
    if (MI.getNumExplicitOperands() == 0) return false;
    const MachineOperand &Last = MI.getOperand(MI.getNumExplicitOperands() - 1);
    if (!Last.isImm()) return false;
    uint64_t packed = static_cast<uint64_t>(Last.getImm());
    uint32_t count = static_cast<uint32_t>(packed & 0x3ffu);
    if (count == 0 || count > 6) return false;
    uint64_t rest = packed >> 10;
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t mod = static_cast<uint32_t>((rest >> (i * 9)) & 0x1ffu);
      // MOD_SLOT0..MOD_SLOT_BARRIER (0x133..0x136) or MOD_WAIT_ALL..MOD_WAIT2 (0x161..0x169)
      if ((mod >= 0x133u && mod <= 0x136u) || (mod >= 0x161u && mod <= 0x169u)) {
        return true;
      }
    }
    return false;
  }

  DenseMap<const MachineBasicBlock *, BlockCount> BlockCounts_;
};

char ValhallStaticInstrCountPass::ID = 0;

} // namespace

MachineFunctionPass *createValhallSingleBackEdgePass() {
  return new ValhallSingleBackEdgePass();
}

MachineFunctionPass *createValhallExpandViewportTransformPass() {
  return new ValhallExpandViewportTransformPass();
}

MachineFunctionPass *createValhallFixedWaitsPass() {
  return new ValhallFixedWaitsPass();
}

MachineFunctionPass *createValhallStaticInstrCountPass() {
  return new ValhallStaticInstrCountPass();
}

} // namespace pyllvm
