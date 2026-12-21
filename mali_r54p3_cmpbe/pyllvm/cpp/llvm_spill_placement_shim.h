#pragma once

// Minimal ABI-verified declaration shim for llvm::SpillPlacement (exported by
// libLLVM-15.so, private header in upstream LLVM 15 lib/CodeGen/SpillPlacement.h).
// Layout of BlockConstraint verified against libLLVM-15.so @ 0x14d2b10
// (SpillPlacement::BlockConstraint::print) and string table @ 0x67b5a40:
//   +0x0: unsigned Number
//   +0x4: BorderConstraint Entry (int8_t: 0=DontCare, 1=PrefReg, 2=PrefSpill, 3=PrefBoth, 4=MustSpill)
//   +0x5: BorderConstraint Exit  (int8_t)
//   +0x6: bool ChangesValue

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
};

void initializeSpillPlacementPass(PassRegistry &);

}  // namespace llvm
