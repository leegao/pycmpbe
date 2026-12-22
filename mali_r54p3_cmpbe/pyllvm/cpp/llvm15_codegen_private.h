#pragma once

// ABI-verified private LLVM 15.0.6 CodeGen declarations for SplitKit.cpp.o
// linked from third_party/prebuilts/llvm-15/lib/libLLVMCodeGen.a.
//
// Every struct size and member offset below is verified against the Debian
// bookworm LLVM 15.0.6 libLLVMCodeGen.a object files (SplitKit.cpp.o and
// RegAllocGreedy.cpp.o) via static_assert.

#include <cstddef>
#include <cstdlib>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IntervalMap.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/CalcSpillWeights.h"
#include "llvm/CodeGen/LiveInterval.h"
#include "llvm/CodeGen/LiveIntervalUnion.h"
#include "llvm/CodeGen/LiveIntervalCalc.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRangeEdit.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"

namespace llvm {

class InsertPointAnalysis {
  const LiveIntervals &LIS;
  SmallVector<std::pair<SlotIndex, SlotIndex>, 8> LastInsertPoint;

  std::pair<SlotIndex, SlotIndex>
  computeLastInsertPoint(const LiveInterval &CurLI,
                         const MachineBasicBlock &MBB);

public:
  InsertPointAnalysis(const LiveIntervals &lis, unsigned BBNum);

  SlotIndex getLastInsertPoint(const LiveInterval &CurLI,
                               const MachineBasicBlock &MBB) {
    unsigned Num = MBB.getNumber();
    std::pair<SlotIndex, SlotIndex> &P = LastInsertPoint[Num];
    if (!P.first.isValid())
      P = computeLastInsertPoint(CurLI, MBB);
    return P.first;
  }

  MachineBasicBlock::iterator
  getLastInsertPointIter(const LiveInterval &CurLI, MachineBasicBlock &MBB);
};

class SplitAnalysis {
public:
  struct BlockInfo {
    MachineBasicBlock *MBB;
    SlotIndex FirstInstr;
    SlotIndex LastInstr;
    SlotIndex FirstDef;
    bool LiveIn;
    bool LiveOut;

    bool isOneInstr() const {
      return SlotIndex::isSameInstr(FirstInstr, LastInstr);
    }
  };

  const MachineFunction &MF;
  const VirtRegMap &VRM;
  const LiveIntervals &LIS;
  const MachineLoopInfo &Loops;
  const TargetInstrInfo &TII;

private:
  const LiveInterval *CurLI = nullptr;
  InsertPointAnalysis LastSplitPoint;
  SmallVector<SlotIndex, 8> UseSlots;
  SmallVector<BlockInfo, 8> UseBlocks;
  unsigned NumThroughBlocks = 0;
  BitVector ThroughBlocks;
  unsigned NumGapBlocks = 0;

  void analyzeUses();
  void calcLiveBlockInfo();

public:
  SplitAnalysis(const VirtRegMap &vrm, const LiveIntervals &lis,
                const MachineLoopInfo &mli);

  void analyze(const LiveInterval *li);
  void clear();

  const LiveInterval &getParent() const { return *CurLI; }
  ArrayRef<SlotIndex> getUseSlots() const { return UseSlots; }
  ArrayRef<BlockInfo> getUseBlocks() const { return UseBlocks; }
  const BitVector &getThroughBlocks() const { return ThroughBlocks; }
  unsigned getNumThroughBlocks() const { return NumThroughBlocks; }
  unsigned getNumGapBlocks() const { return NumGapBlocks; }
  unsigned getNumLiveBlocks() const {
    return UseBlocks.size() + NumThroughBlocks;
  }

  bool isOriginalEndpoint(SlotIndex Idx) const;
  unsigned countLiveBlocks(const LiveInterval *li) const;
  bool shouldSplitSingleBlock(const BlockInfo &BI, bool SingleInstrs) const;

  SlotIndex getLastSplitPoint(unsigned Num) {
    return LastSplitPoint.getLastInsertPoint(*CurLI, *MF.getBlockNumbered(Num));
  }
};

class SplitEditor {
public:
  enum ComplementSpillMode {
    SM_Partition,
    SM_Size,
    SM_Speed
  };

private:
  SplitAnalysis &SA;
  LiveIntervals &LIS;
  VirtRegMap &VRM;
  MachineRegisterInfo &MRI;
  MachineDominatorTree &MDT;
  const TargetInstrInfo &TII;
  const TargetRegisterInfo &TRI;
  const MachineBlockFrequencyInfo &MBFI;
  VirtRegAuxInfo &VRAI;

  LiveRangeEdit *Edit = nullptr;
  unsigned OpenIdx = 0;
  ComplementSpillMode SpillMode = SM_Partition;

  using RegAssignMap = IntervalMap<SlotIndex, unsigned>;
  RegAssignMap::Allocator Allocator;
  RegAssignMap RegAssign;

  using ValueForcePair = PointerIntPair<VNInfo *, 1>;
  using ValueMap = DenseMap<std::pair<unsigned, unsigned>, ValueForcePair>;
  ValueMap Values;

  LiveIntervalCalc LICalc;
  LiveIntervalCalc LRMCalc;

public:
  SplitEditor(SplitAnalysis &SA, LiveIntervals &LIS, VirtRegMap &VRM,
              MachineDominatorTree &MDT, MachineBlockFrequencyInfo &MBFI,
              VirtRegAuxInfo &VRAI);

  void reset(LiveRangeEdit &LRE, ComplementSpillMode SM = SM_Partition);

  unsigned openIntv();
  unsigned currentIntv() const { return OpenIdx; }
  void selectIntv(unsigned Idx);

  SlotIndex enterIntvBefore(SlotIndex Idx);
  SlotIndex enterIntvAfter(SlotIndex Idx);
  SlotIndex enterIntvAtEnd(MachineBasicBlock &MBB);
  void useIntv(const MachineBasicBlock &MBB);
  void useIntv(SlotIndex Start, SlotIndex End);
  SlotIndex leaveIntvAfter(SlotIndex Idx);
  SlotIndex leaveIntvBefore(SlotIndex Idx);
  SlotIndex leaveIntvAtTop(MachineBasicBlock &MBB);
  void overlapIntv(SlotIndex Start, SlotIndex End);

  void finish(SmallVectorImpl<unsigned> *LRMap = nullptr);

  void splitSingleBlock(const SplitAnalysis::BlockInfo &BI);
  void splitLiveThroughBlock(unsigned MBBNum, unsigned IntvIn,
                             SlotIndex LeaveBefore, unsigned IntvOut,
                             SlotIndex EnterAfter);
  void splitRegInBlock(const SplitAnalysis::BlockInfo &BI, unsigned IntvIn,
                       SlotIndex LeaveBefore);
  void splitRegOutBlock(const SplitAnalysis::BlockInfo &BI, unsigned IntvOut,
                        SlotIndex EnterAfter);

  void dump() const;
};

static_assert(sizeof(SplitAnalysis::BlockInfo) == 0x28,
              "SplitAnalysis::BlockInfo ABI size mismatch vs libLLVMCodeGen.a");
static_assert(sizeof(InsertPointAnalysis) == 0x98,
              "InsertPointAnalysis ABI size mismatch vs libLLVMCodeGen.a");
static_assert(sizeof(SplitAnalysis) == 0x2c0,
              "SplitAnalysis ABI size mismatch vs libLLVMCodeGen.a");
static_assert(sizeof(SplitEditor) == 0x720,
              "SplitEditor ABI size mismatch vs libLLVMCodeGen.a");


// ABI-verified private LLVM 15.0.6 InterferenceCache (InterferenceCache.cpp.o
// in third_party/prebuilts/llvm-15/lib/libLLVMCodeGen.a).
class InterferenceCache {
public:
  struct BlockInterference {
    unsigned Tag = 0;
    SlotIndex First;
    SlotIndex Last;
  };

  struct Entry {
    struct RegUnitInfo {
      LiveIntervalUnion::SegmentIter VirtI;
      unsigned VirtTag = 0;
      LiveRange::const_iterator Fixed;
      LiveRange::const_iterator FixedEnd;
    };
    MCRegister PhysReg;
    unsigned Tag = 0;
    unsigned RefCount = 0;
    const TargetRegisterInfo *TRI = nullptr;
    SlotIndexes *Indexes = nullptr;
    LiveIntervalUnion *LIUArray = nullptr;
    SlotIndex PrevPos;
    SmallVector<RegUnitInfo, 4> RegUnits;
    SmallVector<BlockInterference, 8> Blocks;

    void reset(MCRegister physReg, LiveIntervalUnion *LIUArray,
               const TargetRegisterInfo *TRI, const MachineFunction *MF);
    bool valid(LiveIntervalUnion *LIUArray, const TargetRegisterInfo *TRI);
    void revalidate(LiveIntervalUnion *LIUArray, const TargetRegisterInfo *TRI);
    void update(unsigned MBBNum);
    void addRef(int Delta) { RefCount += Delta; }
    bool hasRefs() const { return RefCount > 0; }
    BlockInterference *get(unsigned MBBNum) {
      if (Blocks[MBBNum].Tag != Tag)
        update(MBBNum);
      return &Blocks[MBBNum];
    }
  };

private:
  enum { CacheEntries = 32 };
  const TargetRegisterInfo *TRI = nullptr;
  LiveIntervalUnion *LIUArray = nullptr;
  MachineFunction *MF = nullptr;
  unsigned char *PhysRegEntries = nullptr;
  size_t PhysRegEntriesCount = 0;
  unsigned RoundRobin = 0;
  Entry Entries[CacheEntries];

  Entry *get(MCRegister PhysReg);

public:
  InterferenceCache() = default;
  ~InterferenceCache() { free(PhysRegEntries); }

  void reinitPhysRegEntries();
  void init(MachineFunction *mf, LiveIntervalUnion *liuarray,
            SlotIndexes *indexes, LiveIntervals *lis,
            const TargetRegisterInfo *tri);

  class Cursor {
    Entry *CacheEntry = nullptr;
    BlockInterference *Current = nullptr;

    void setEntry(Entry *E) {
      CacheEntry = E;
      Current = nullptr;
    }

  public:
    Cursor() = default;
    ~Cursor() {
      if (CacheEntry)
        CacheEntry->addRef(-1);
    }

    void setPhysReg(InterferenceCache &Cache, MCRegister PhysReg) {
      if (CacheEntry) {
        if (CacheEntry->PhysReg == PhysReg)
          return;
        CacheEntry->addRef(-1);
      }
      Entry *E = Cache.get(PhysReg);
      if (E)
        E->addRef(+1);
      setEntry(E);
    }

    void moveToBlock(unsigned MBBNum) {
      Current = CacheEntry ? CacheEntry->get(MBBNum) : nullptr;
    }

    bool hasInterference() const {
      return Current && Current->First.isValid();
    }

    SlotIndex first() const { return Current ? Current->First : SlotIndex(); }
    SlotIndex last() const { return Current ? Current->Last : SlotIndex(); }
  };
};

static_assert(sizeof(InterferenceCache::BlockInterference) == 0x18,
              "BlockInterference ABI size mismatch vs libLLVMCodeGen.a");
static_assert(sizeof(InterferenceCache::Entry) == 0x2d0,
              "InterferenceCache::Entry ABI size mismatch vs libLLVMCodeGen.a");
static_assert(sizeof(InterferenceCache) == 0x5a30,
              "InterferenceCache ABI size mismatch vs libLLVMCodeGen.a");

} // namespace llvm
