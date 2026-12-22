#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/CodeGen/EdgeBundles.h"
#include "llvm_spill_placement_shim.h"
#include "llvm15_codegen_private.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/LiveInterval.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRangeEdit.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"

#include <utility>

namespace pyllvm {

/// Result of ValhallSplitAnalysis::findBestRegionSplitLLVM15 (mirrors LLVM 15
/// RAGreedy::calculateRegionSplitCost using libLLVM-15 EdgeBundles +
/// SpillPlacement Hopfield network).
struct RegionSplitPlan {
  llvm::MCRegister PhysReg;
  llvm::BitVector LiveBundles;
};

/// Result of ValhallSplitAnalysis::findBestRematRegion.
struct RematRegionPlan {
  llvm::MCRegister PhysReg;
  llvm::MachineBasicBlock *AnchorMBB = nullptr;
  bool KeepOrigDef = true;
  llvm::SmallPtrSet<const llvm::MachineBasicBlock *, 16> InRegion;
};

/// Result of ValhallSplitAnalysis::findBestLocalSplitLLVM15 (mirrors LLVM 15
/// RAGreedy::tryLocalSplit @ 0x2802a10).
struct LocalSplitPlan {
  llvm::MCRegister PhysReg;
  unsigned BestBefore = 0;
  unsigned BestAfter = 0;
  bool NeedsBefore = false;
  bool NeedsAfter = false;
  bool MarkInnerSplit2 = false;
};

/// Result of ValhallSplitAnalysis::findBestLocalRematCluster.
struct LocalRematClusterPlan {
  llvm::MCRegister PhysReg;
  unsigned StartUseIdx = 0;
  unsigned EndUseIdx = 0;
  bool KeepOrigDef = false;
  llvm::MachineBasicBlock *TargetMBB = nullptr;
};

/// Lightweight split analyzer for ValhallRAGreedyPass.
///
/// Mirrors the core region and local split analysis of LLVM 15's SplitAnalysis
/// (libGLES_mali.so RAGreedy::trySplit @ 0x2802a10), querying LiveRegMatrix
/// interference per-range to identify profitable physical-register regions and
/// intra-block split points before falling back to InlineSpiller.
class ValhallSplitAnalysis {
public:
  ValhallSplitAnalysis(llvm::MachineFunction &MF,
                       llvm::LiveIntervals &LIS,
                       llvm::VirtRegMap &VRM,
                       llvm::LiveRegMatrix &Matrix,
                       const llvm::MachineBlockFrequencyInfo &MBFI,
                       const llvm::TargetRegisterInfo &TRI,
                       const llvm::TargetInstrInfo &TII);

  /// Analyze a single virtual register interval prior to splitting.
  void analyze(const llvm::LiveInterval &LI);
  void setInterferenceCache(llvm::InterferenceCache *IC) { ICache_ = IC; }

  /// Returns true if PhysReg has no interference (fixed units, regmasks, or
  /// assigned vregs overlapping CurLI) within [Start, End).
  bool isPhysRegFreeInRange(llvm::MCRegister PhysReg,
                            llvm::SlotIndex Start,
                            llvm::SlotIndex End) const;

  /// Returns the earliest SlotIndex in [Start, End) where PhysReg has
  /// interference (fixed units or assigned vregs overlapping CurLI), or an
  /// invalid SlotIndex if PhysReg is free across [Start, End).
  llvm::SlotIndex findFirstInterferenceInRange(llvm::MCRegister PhysReg,
                                               llvm::SlotIndex Start,
                                               llvm::SlotIndex End) const;

  /// Returns the latest SlotIndex in [Start, End] where PhysReg has
  /// interference (fixed units or assigned vregs overlapping CurLI), or an
  /// invalid SlotIndex if PhysReg is free across [Start, End).
  llvm::SlotIndex findLastInterferenceInRange(llvm::MCRegister PhysReg,
                                              llvm::SlotIndex Start,
                                              llvm::SlotIndex End) const;

  /// Find the highest-value rematerializable MBB region (either anchored at
  /// DefMBB keeping the original def, or anchored at any use block where the
  /// value is rematerialized once before the first use in AnchorMBB and covers
  /// an upward-closed region of >=2 uses).
  bool findBestRematRegion(llvm::ArrayRef<llvm::MCPhysReg> Order,
                           RematRegionPlan &Plan) const;

  /// Find the best single-MBB rematerializable use cluster [StartUseIdx..EndUseIdx]
  /// covered by a single free PhysReg (either keeping DefMI or rematerializing
  /// once before StartUseIdx for >=2 uses).
  bool findBestLocalRematCluster(llvm::ArrayRef<llvm::MCPhysReg> Order,
                                 LocalRematClusterPlan &Plan) const;

  /// Fallback for multi-MBB rematerializable intervals when no whole-MBB
  /// region exists: find the highest-value contiguous sub-block use cluster
  /// [StartUseIdx..EndUseIdx] (EndUseIdx > StartUseIdx) inside any high-use MBB.
  bool findBestMultiMBBSubBlockRematCluster(llvm::ArrayRef<llvm::MCPhysReg> Order,
                                            LocalRematClusterPlan &Plan) const;

  /// Find the longest interference-free prefix [DefSlot, UseSlots[SplitAfter]]
  /// for a single-MBB single-VNI interval with >=2 distinct use instructions.
  bool findBestLocalSplit(llvm::ArrayRef<llvm::MCPhysReg> Order,
                          llvm::MCRegister &BestPhys,
                          unsigned &SplitAfterUseIdx) const;

  /// Faithful LLVM 15 RAGreedy::tryLocalSplit (0x2802a10): compute per-gap
  /// interference weights across all uses/defs in the single MBB and select
  /// the highest-margin contiguous subrange [BestBefore..BestAfter].
  bool findBestLocalSplitLLVM15(llvm::ArrayRef<llvm::MCPhysReg> Order,
                                uint8_t Stage,
                                LocalSplitPlan &Plan) const;

  /// Faithful LLVM 15 RAGreedy::calculateRegionSplitCost using libLLVM-15
  /// EdgeBundles + SpillPlacement Hopfield solver.
  bool findBestRegionSplitLLVM15(llvm::ArrayRef<llvm::MCPhysReg> Order,
                                 const llvm::EdgeBundles &Bundles,
                                 llvm::SpillPlacement &SpillPlacer,
                                 bool IsRemat,
                                 RegionSplitPlan &Plan) const;

  /// Find a profitable, upward-closed MBB region starting at DefMBB with
  /// non-critical exit edges for a single-VNI non-rematerializable interval.
  bool findBestNonRematRegion(
      llvm::ArrayRef<llvm::MCPhysReg> Order,
      llvm::MCRegister &BestPhys,
      llvm::SmallPtrSetImpl<const llvm::MachineBasicBlock *> &BestInRegion,
      llvm::SmallVectorImpl<std::pair<llvm::MachineBasicBlock *,
                                      llvm::MachineBasicBlock *>> &ExitEdges) const;

  const llvm::LiveInterval *getCurLI() const { return CurLI_; }
  llvm::MachineBasicBlock *getDefMBB() const { return DefMBB_; }
  llvm::SlotIndex getDefSlot() const { return DefSlot_; }
  llvm::ArrayRef<llvm::MachineInstr *> getLocalUseInstrs() const {
    return LocalUseInstrs_;
  }
  bool isSingleVNI() const { return SingleVNI_; }
  bool isInOneMBB() const { return InOneMBB_; }
  llvm::MachineBasicBlock *getLocalMBB() const { return LocalMBB_; }
  llvm::ArrayRef<llvm::MachineInstr *> getLocalInstrs() const {
    return LocalInstrs_;
  }
  llvm::ArrayRef<llvm::SlotIndex> getLocalUseSlots() const {
    return LocalUseSlots_;
  }
  bool isLocalLiveIn() const { return LocalLiveIn_; }
  bool isLocalLiveOut() const { return LocalLiveOut_; }

private:
  llvm::MachineFunction &MF_;
  llvm::MachineRegisterInfo &MRI_;
  llvm::LiveIntervals &LIS_;
  llvm::VirtRegMap &VRM_;
  llvm::LiveRegMatrix &Matrix_;
  const llvm::MachineBlockFrequencyInfo &MBFI_;
  const llvm::TargetRegisterInfo &TRI_;
  const llvm::TargetInstrInfo &TII_;

  llvm::InterferenceCache *ICache_ = nullptr;
  const llvm::LiveInterval *CurLI_ = nullptr;
  bool SingleVNI_ = false;
  bool InOneMBB_ = false;
  llvm::MachineBasicBlock *DefMBB_ = nullptr;
  llvm::SlotIndex DefSlot_;
  llvm::SmallPtrSet<const llvm::MachineBasicBlock *, 16> LiveMBBs_;
  llvm::SmallPtrSet<const llvm::MachineBasicBlock *, 16> UseMBBs_;
  llvm::SmallVector<llvm::MachineInstr *, 16> LocalUseInstrs_;
  llvm::MachineBasicBlock *LocalMBB_ = nullptr;
  bool LocalLiveIn_ = false;
  bool LocalLiveOut_ = false;
  llvm::SmallVector<llvm::MachineInstr *, 16> LocalInstrs_;
  llvm::SmallVector<llvm::SlotIndex, 16> LocalUseSlots_;
};

/// Lightweight split editor for ValhallRAGreedyPass.
///
/// Materializes rematerialized region splits, intra-block remat clusters,
/// intra-block COPY splits, and non-rematerializable region splits through
/// LLVM 15's LiveRangeEdit and recomputes exact LiveIntervals and register
/// classes/hints for all new vregs.
class ValhallSplitEditor {
public:
  ValhallSplitEditor(const ValhallSplitAnalysis &SA,
                     llvm::MachineFunction &MF,
                     llvm::LiveIntervals &LIS,
                     llvm::VirtRegMap &VRM,
                     llvm::VirtRegAuxInfo &VRAI,
                     const llvm::TargetRegisterInfo &TRI,
                     const llvm::TargetInstrInfo &TII);

  /// Split a rematerializable multi-MBB interval according to Plan.
  /// Out-of-region uses in the same MBB are grouped into a single remat before
  /// the first use in that MBB (and marked multi-use via OutIsSingleUse).
  bool splitRematRegion(llvm::LiveRangeEdit &LRE,
                        const RematRegionPlan &Plan,
                        llvm::SmallVectorImpl<bool> &OutIsSingleUse);

  /// Split a single-MBB rematerializable interval according to Plan.
  bool splitLocalRematCluster(llvm::LiveRangeEdit &LRE,
                              const LocalRematClusterPlan &Plan,
                              llvm::SmallVectorImpl<bool> &OutIsSingleUse);

  /// Split a single contiguous sub-block remat cluster out of a multi-MBB
  /// rematerializable interval, leaving all remaining uses on a shrunken vreg.
  bool splitMultiMBBSubBlockRematCluster(
      llvm::LiveRangeEdit &LRE,
      const LocalRematClusterPlan &Plan,
      llvm::SmallVectorImpl<bool> &OutIsSingleUse);

  /// Split a single-MBB interval right after LocalUseInstrs[SplitAfterUseIdx]
  /// by inserting `IntvB = COPY IntvA` and partitioning uses across IntvA/IntvB.
  bool splitLocal(llvm::LiveRangeEdit &LRE, unsigned SplitAfterUseIdx);

  /// Materialize an LLVM 15 local split [BestBefore..BestAfter] using
  /// SplitEditor::enterIntvBefore / leaveIntvAfter COPY insertion and
  /// LiveIntervals::splitSeparateComponents on the complement interval.
  bool splitLocalRange(llvm::LiveRangeEdit &LRE,
                       const LocalSplitPlan &Plan,
                       llvm::Register &OutInnerReg);

  /// Materialize an LLVM 15 EdgeBundles/SpillPlacement region split with
  /// intra-block entry/exit COPYs and LiveIntervals::splitSeparateComponents.
  bool splitRegionBundles(llvm::LiveRangeEdit &LRE,
                          const RegionSplitPlan &Plan,
                          const llvm::EdgeBundles &Bundles,
                          llvm::DenseSet<llvm::Register> *OutCompRegs = nullptr);

  /// Materialize LLVM 15 RAGreedy::tryBlockSplit (SplitEditor::splitSingleBlocks):
  /// split every multi-instruction UseBlock of a multi-MBB interval into its own
  /// local single-MBB vreg with entry/exit COPYs, leaving CompReg for cross-MBB
  /// traffic (which InlineSpiller rematerializes or spills).
  bool splitSingleBlocks(llvm::LiveRangeEdit &LRE,
                         llvm::DenseSet<llvm::Register> &OutCompRegs,
                         bool OnlyIfSubregNarrows = false);

  /// Split a non-rematerializable multi-MBB interval across non-critical exit
  /// edges by inserting `IntvOut = COPY IntvIn` on each boundary edge.
  bool splitNonRematRegion(
      llvm::LiveRangeEdit &LRE,
      const llvm::SmallPtrSetImpl<const llvm::MachineBasicBlock *> &InRegion,
      llvm::ArrayRef<std::pair<llvm::MachineBasicBlock *,
                               llvm::MachineBasicBlock *>> ExitEdges);

private:
  const ValhallSplitAnalysis &SA_;
  llvm::MachineFunction &MF_;
  llvm::MachineRegisterInfo &MRI_;
  llvm::LiveIntervals &LIS_;
  llvm::VirtRegMap &VRM_;
  llvm::VirtRegAuxInfo &VRAI_;
  const llvm::TargetRegisterInfo &TRI_;
  const llvm::TargetInstrInfo &TII_;
};

}  // namespace pyllvm
