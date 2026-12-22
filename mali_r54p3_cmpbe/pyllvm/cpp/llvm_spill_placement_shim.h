#pragma once

// Minimal ABI-verified declaration shim for llvm::SpillPlacement (exported by
// libLLVM-15.so, private header in upstream LLVM 15 lib/CodeGen/SpillPlacement.h).
// Layout of BlockConstraint verified against libLLVM-15.so @ 0x14d2b10
// (SpillPlacement::BlockConstraint::print) and string table @ 0x67b5a40:
//   +0x0: unsigned Number
//   +0x4: BorderConstraint Entry (int8_t: 0=DontCare, 1=PrefReg, 2=PrefSpill, 3=PrefBoth, 4=MustSpill)
//   +0x5: BorderConstraint Exit  (int8_t)
//   +0x6: bool ChangesValue
// Layout of RecentPositive (SmallVector<unsigned, ...>) verified against
// libLLVM-15.so SpillPlacement::{prepare,scanActiveBundles,iterate}
// (@ 0x14d28b0, 0x14d22c0, 0x14d2770):
//   +0x158: unsigned *BeginX
//   +0x160: uint32_t Size

#include <cstdint>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/Support/BlockFrequency.h"

namespace llvm {

class SpillPlacement : public MachineFunctionPass {
public:
  static char ID;

  enum BorderConstraint : int8_t {
    DontCare = 0,
    PrefReg = 1,
    PrefSpill = 2,
    PrefBoth = 3,
    MustSpill = 4,
  };

  struct BlockConstraint {
    unsigned Number;
    BorderConstraint Entry;
    BorderConstraint Exit;
    bool ChangesValue;

    void print(raw_ostream &OS) const;
    void dump() const;
  };

  static_assert(sizeof(BlockConstraint) == 8,
                "SpillPlacement::BlockConstraint ABI size mismatch");

  SpillPlacement();
  void getAnalysisUsage(AnalysisUsage &AU) const override;
  bool runOnMachineFunction(MachineFunction &MF) override;
  void releaseMemory() override;

  void prepare(BitVector &RegBundles);
  void setThreshold(const BlockFrequency &Entry);
  void addConstraints(ArrayRef<BlockConstraint> LiveBlocks);
  void addPrefSpill(ArrayRef<unsigned> Blocks, bool Strong);
  void addLinks(ArrayRef<unsigned> Links);
  bool scanActiveBundles();
  void iterate();
  bool finish();

  ArrayRef<unsigned> getRecentPositive() const {
    const auto *Base = reinterpret_cast<const char *>(this);
    const unsigned *Data =
        *reinterpret_cast<const unsigned *const *>(Base + 0x158);
    uint32_t Size = *reinterpret_cast<const uint32_t *>(Base + 0x160);
    return ArrayRef<unsigned>(Data, Size);
  }
};

void initializeSpillPlacementPass(PassRegistry &);

}  // namespace llvm
