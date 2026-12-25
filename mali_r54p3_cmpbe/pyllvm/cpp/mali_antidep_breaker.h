// Mali Valhall custom AggressiveAntiDepBreaker matching
// llvm::Mali::AggressiveAntiDepBreaker in libGLES_mali.so (0x023ffdf0..0x024035d0).
#pragma once

#include "llvm/CodeGen/AntiDepBreaker.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/ScheduleDAG.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <vector>

namespace pyllvm {

class ValhallRegisterInfo;
class ValhallInstrInfo;

/// Per-block register-unit liveness and operand-group state for
/// MaliAggressiveAntiDepBreaker (mirrors llvm::Mali::AggressiveAntiDepState).
class MaliAggressiveAntiDepState {
public:
  struct RegUnitState {
    unsigned DefIndex = 0;
    unsigned KillIndex = ~0u;
    int Group = -1;
  };

  struct RegisterGroup {
    llvm::SmallVector<llvm::MachineOperand *, 8> Refs;
    llvm::SmallVector<unsigned, 2> Regs;
    bool Renameable = true;
  };

  MaliAggressiveAntiDepState(const llvm::TargetRegisterInfo *TRI,
                             const llvm::TargetInstrInfo *TII,
                             unsigned NumInstrs);

  int getGroup(unsigned Reg) const;
  int getGroupForMask(unsigned Reg, llvm::LaneBitmask Mask) const;
  void keepGroup(unsigned Reg);
  void keepGroupForMask(unsigned Reg, llvm::LaneBitmask Mask);
  bool isGroupLiveAcross(int GroupIdx) const;
  unsigned unionGroups(unsigned G1, unsigned G2);
  void handleUse(unsigned Count, unsigned Reg, llvm::MachineOperand *MO,
                 llvm::LaneBitmask Mask);
  void discardDeadGroups(const llvm::MachineInstr *MI);

  std::vector<RegUnitState> &getUnitStates() { return UnitStates_; }
  const std::vector<RegUnitState> &getUnitStates() const { return UnitStates_; }
  std::vector<RegisterGroup> &getGroups() { return Groups_; }
  const std::vector<RegisterGroup> &getGroups() const { return Groups_; }

private:
  const llvm::TargetRegisterInfo *TRI_;
  const llvm::TargetInstrInfo *TII_;
  std::vector<RegUnitState> UnitStates_;
  std::vector<RegisterGroup> Groups_;
};

/// Custom Mali AggressiveAntiDepBreaker matching libGLES_mali.so:
/// - Tracks per-RegUnit DefIndex/KillIndex/Group with super-register grouping
/// - Breaks all non-COPY anti-dependencies when CriticalPathRCs is empty
/// - Searches RCI.getOrder(RC) BACKWARDS with a per-RC round-robin cursor
///   (with extra -1 step for 96-bit and 128-bit register classes)
class MaliAggressiveAntiDepBreaker : public llvm::AntiDepBreaker {
public:
  MaliAggressiveAntiDepBreaker(
      llvm::MachineFunction &MF, const llvm::RegisterClassInfo &RCI,
      llvm::TargetSubtargetInfo::RegClassVector &CriticalPathRCs);
  ~MaliAggressiveAntiDepBreaker() override;

  void StartBlock(llvm::MachineBasicBlock *BB) override;
  unsigned BreakAntiDependencies(
      const std::vector<llvm::SUnit> &SUnits,
      llvm::MachineBasicBlock::iterator Begin,
      llvm::MachineBasicBlock::iterator End, unsigned InsertPosIndex,
      DbgValueVector &DbgValues) override;
  void Observe(llvm::MachineInstr &MI, unsigned Count,
               unsigned InsertPosIndex) override;
  void FinishBlock() override;

private:
  void prescanInstruction(llvm::MachineInstr &MI, unsigned Count);
  void scanInstruction(llvm::MachineInstr &MI, unsigned Count);
  const llvm::TargetRegisterClass *getOperandRegClass(
      const llvm::MachineInstr &MI, unsigned OpIdx, unsigned Reg) const;

  llvm::MachineFunction &MF_;
  llvm::MachineRegisterInfo &MRI_;
  const llvm::TargetInstrInfo *TII_;
  const llvm::TargetRegisterInfo *TRI_;
  const llvm::RegisterClassInfo &RCI_;
  llvm::BitVector CriticalPathSet_;
  llvm::BitVector AllocatableSet_;
  std::unique_ptr<MaliAggressiveAntiDepState> State_;
  // Blend-fallback live-out renaming state (libGLES_mali.so 0x2400120..0x24015a4):
  // this+0x80 (BlendTermMI_), +0x88/+0x8c (Op1), +0x90/+0x94 (Op2).
  llvm::MachineBasicBlock *CurrentBB_ = nullptr;
  llvm::MachineInstr *BlendTermMI_ = nullptr;
  unsigned BlendOp1Idx_ = 0;
  unsigned BlendOp1OrigReg_ = 0;
  unsigned BlendOp2Idx_ = 0;
  unsigned BlendOp2OrigReg_ = 0;
};

} // namespace pyllvm
