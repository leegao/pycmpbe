#ifndef PYLLVM_VALHALL_TARGET_H
#define PYLLVM_VALHALL_TARGET_H

#include "pyllvm_c_api.h"

#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/PseudoSourceValue.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/MC/MCSchedule.h"
#include "llvm/Target/TargetMachine.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace pyllvm {

// Number of allocatable 16-bit half-register units ($h0..$h127).
constexpr unsigned kNumGP16Units = 128;
constexpr unsigned kNumGP32Regs  = 64;

// Static register class IDs (matches Valhall RegClassInfo @ 0x48b0dc + lo/hi).
enum ValhallRCId : uint16_t {
  RC_gp16regs       = 0,
  RC_gp16loregs     = 1,
  RC_gp16hiregs     = 2,
  RC_gp16even32regs = 3,
  RC_gpregs         = 4,
  RC_gploregs       = 5,
  RC_gphiregs       = 6,
  RC_gp48regs       = 7,
  RC_gp64regs       = 8,
  RC_gp96regs       = 9,
  RC_gp128regs      = 10,
  RC_gp160regs      = 11,
  RC_gp192regs      = 12,
  RC_gp224regs      = 13,
  RC_gp256regs      = 14,
  RC_COUNT          = 15,
};

// Subregister indices (1-based; 0 = NoSubRegister).
enum ValhallSubRegIdx : uint16_t {
  NoSubReg = 0,
  // 16-bit halfreg_0 .. halfreg_15 => 1 .. 16
  SubReg_halfreg_0 = 1,
  SubReg_halfreg_15 = 16,
  // 32-bit subreg_0 .. subreg_7 => 17 .. 24
  SubReg_subreg_0 = 17,
  SubReg_subreg_7 = 24,
  // 64-bit contiguous pairs: subreg_01 .. subreg_67 => 25 .. 31
  SubReg_subreg_01 = 25,
  SubReg_subreg_67 = 31,
  // 96-bit contiguous triples: subreg_012 .. subreg_456 => 32 .. 36
  SubReg_subreg_012 = 32,
  SubReg_subreg_456 = 36,
  // 128-bit contiguous quads: subreg_0123 .. subreg_4567 => 37 .. 41
  SubReg_subreg_0123 = 37,
  SubReg_subreg_4567 = 41,
  // 48-bit 3-halfreg HP subregs: halfreg_012 .. halfreg_121314 => 42 .. 45
  SubReg_hp0 = 42,
  SubReg_hp3 = 45,
  // 160-bit (5-word) subregs: subreg_01234 .. subreg_34567 => 46 .. 49
  SubReg_subreg_01234 = 46,
  SubReg_subreg_34567 = 49,
  // 192-bit (6-word) subregs: subreg_012345 .. subreg_234567 => 50 .. 52
  SubReg_subreg_012345 = 50,
  SubReg_subreg_234567 = 52,
  // 224-bit (7-word) subregs: subreg_0123456 .. subreg_1234567 => 53 .. 54
  SubReg_subreg_0123456 = 53,
  SubReg_subreg_1234567 = 54,
  SubReg_COUNT = 55,
};

class ValhallRegisterInfo final : public llvm::TargetRegisterInfo {
public:
  explicit ValhallRegisterInfo(unsigned rp_limit = 128, bool enable_alloc_prio = false, bool reserve_mid_bank = false);

  const llvm::TargetRegisterClass *lookupRegClass(const char *name) const;
  unsigned lookupSubReg(const char *name) const;
  llvm::MCRegister lookupPhysReg(const char *name) const;
  unsigned getRegClassHalfregWeight(const llvm::TargetRegisterClass *RC) const;

  const char *getRegClassName(const llvm::TargetRegisterClass *RC) const;
  const char *getSubRegName(unsigned Idx) const;
  const llvm::TargetRegisterClass *getRegClassForSubReg(unsigned Idx) const;
  const llvm::TargetRegisterClass *getMinimalRegClassForPhysReg(llvm::MCRegister Reg) const;
  std::string getPhysRegName(llvm::MCRegister PhysReg) const;

  void setRPLimit(unsigned limit) { rp_limit_ = limit ? limit : 128; }
  unsigned getRPLimit() const { return rp_limit_; }
  void setReserveMidBank(bool v) { reserve_mid_bank_ = v; }
  bool getEnableAllocPrio() const { return enable_alloc_prio_; }
  unsigned getNumRegsToCoverRegFile(const llvm::TargetRegisterClass *RC) const;
  bool isMidBankReg(llvm::MCRegister PhysReg) const;
  bool isEvenQuadReg(llvm::MCRegister PhysReg) const;

  // Pure virtuals & key hooks on TargetRegisterInfo
  const llvm::MCPhysReg *getCalleeSavedRegs(const llvm::MachineFunction *MF) const override;
  const uint32_t *getCallPreservedMask(const llvm::MachineFunction &MF,
                                       llvm::CallingConv::ID CC) const override;
  const uint32_t *getNoPreservedMask() const override;
  llvm::ArrayRef<const uint32_t *> getRegMasks() const override;
  llvm::ArrayRef<const char *> getRegMaskNames() const override;

  llvm::BitVector getReservedRegs(const llvm::MachineFunction &MF) const override;
  bool isConstantPhysReg(llvm::MCRegister PhysReg) const override;

  const llvm::RegClassWeight &
  getRegClassWeight(const llvm::TargetRegisterClass *RC) const override;
  unsigned getRegUnitWeight(unsigned RegUnit) const override;
  unsigned getNumRegPressureSets() const override { return 1; }
  const char *getRegPressureSetName(unsigned Idx) const override;
  unsigned getRegPressureSetLimit(const llvm::MachineFunction &MF,
                                  unsigned Idx) const override;
  const int *
  getRegClassPressureSets(const llvm::TargetRegisterClass *RC) const override;
  const int *getRegUnitPressureSets(unsigned RegUnit) const override;

  llvm::Register getFrameRegister(const llvm::MachineFunction &MF) const override;

  void eliminateFrameIndex(llvm::MachineBasicBlock::iterator MI, int SPAdj,
                           unsigned FIOperandNum,
                           llvm::RegScavenger *RS = nullptr) const override;

  llvm::LaneBitmask
  composeSubRegIndexLaneMaskImpl(unsigned IdxA,
                                 llvm::LaneBitmask Mask) const override;
  llvm::LaneBitmask
  reverseComposeSubRegIndexLaneMaskImpl(unsigned IdxA,
                                        llvm::LaneBitmask Mask) const override;
  unsigned composeSubRegIndicesImpl(unsigned IdxA,
                                    unsigned IdxB) const override;
  const llvm::TargetRegisterClass *
  getLargestLegalSuperClass(const llvm::TargetRegisterClass *RC,
                            const llvm::MachineFunction &MF) const override;
  const llvm::TargetRegisterClass *
  getSubClassWithSubReg(const llvm::TargetRegisterClass *RC,
                        unsigned Idx) const override;
  const llvm::TargetRegisterClass *
  getCommonSubClass(const llvm::TargetRegisterClass *A,
                    const llvm::TargetRegisterClass *B) const;

private:
  unsigned rp_limit_;
  bool enable_alloc_prio_;
  bool reserve_mid_bank_;
};

struct ValhallOpcodeMeta {
  std::string name;
  uint32_t flags = 0;
  int32_t latency = 1;
};

class ValhallInstrInfo final : public llvm::TargetInstrInfo {
public:
  ValhallInstrInfo();

  // Populate dynamic target opcodes for a function invocation.
  // Returns mapped LLVM opcode ID for each PyLLVMOpcodeDesc.
  std::vector<unsigned>
  registerOpcodes(const PyLLVMOpcodeDesc *descs, uint32_t count);
  void setOpcodeDef0RegClass(unsigned llvm_op, int16_t rc_id);
  void populatePostRAOperandRegClasses(const llvm::MachineFunction &MF,
                                       const ValhallRegisterInfo *TRI);

  const ValhallOpcodeMeta *getOpcodeMeta(unsigned llvm_opcode) const;
  const char *getOpcodeName(unsigned llvm_opcode) const;
  int32_t getValhallLatency(unsigned llvm_opcode) const;

  bool isSchedulingBoundary(const llvm::MachineInstr &MI,
                            const llvm::MachineBasicBlock *MBB,
                            const llvm::MachineFunction &MF) const override;

  unsigned getInstrLatency(const llvm::InstrItineraryData *ItinData,
                           const llvm::MachineInstr &MI,
                           unsigned *PredCost = nullptr) const override;

  const llvm::PseudoSourceValue *getDependencyPSV(const llvm::TargetMachine &TM) const;

  void clearInstrAddrSpaces() { mi_addrspace_.clear(); }
  void setInstrAddrSpace(const llvm::MachineInstr *MI, unsigned as) {
    mi_addrspace_[MI] = as;
  }

  bool areMemAccessesTriviallyDisjoint(
      const llvm::MachineInstr &MIa,
      const llvm::MachineInstr &MIb) const override;

  unsigned isLoadFromStackSlot(const llvm::MachineInstr &MI,
                               int &FrameIndex) const override;
  unsigned isStoreToStackSlot(const llvm::MachineInstr &MI,
                              int &FrameIndex) const override;
  void copyPhysReg(llvm::MachineBasicBlock &MBB,
                   llvm::MachineBasicBlock::iterator MI,
                   const llvm::DebugLoc &DL,
                   llvm::MCRegister DestReg, llvm::MCRegister SrcReg,
                   bool KillSrc) const override;
  void storeRegToStackSlot(llvm::MachineBasicBlock &MBB,
                           llvm::MachineBasicBlock::iterator MI,
                           llvm::Register SrcReg, bool isKill, int FrameIndex,
                           const llvm::TargetRegisterClass *RC,
                           const llvm::TargetRegisterInfo *TRI) const override;
  void loadRegFromStackSlot(llvm::MachineBasicBlock &MBB,
                            llvm::MachineBasicBlock::iterator MI,
                            llvm::Register DestReg, int FrameIndex,
                            const llvm::TargetRegisterClass *RC,
                            const llvm::TargetRegisterInfo *TRI) const override;

  bool analyzeBranch(llvm::MachineBasicBlock &MBB,
                     llvm::MachineBasicBlock *&TBB,
                     llvm::MachineBasicBlock *&FBB,
                     llvm::SmallVectorImpl<llvm::MachineOperand> &Cond,
                     bool AllowModify = false) const override;
  unsigned removeBranch(llvm::MachineBasicBlock &MBB,
                        int *BytesRemoved = nullptr) const override;
  unsigned insertBranch(llvm::MachineBasicBlock &MBB,
                        llvm::MachineBasicBlock *TBB,
                        llvm::MachineBasicBlock *FBB,
                        llvm::ArrayRef<llvm::MachineOperand> Cond,
                        const llvm::DebugLoc &DL,
                        int *BytesAdded = nullptr) const override;
  bool reverseBranchCondition(
      llvm::SmallVectorImpl<llvm::MachineOperand> &Cond) const override;

  unsigned getMovI32Opcode() const { return mov_i32_op_; }
  unsigned getMkvecXhhV2i16Opcode() const { return mkvec_xhh_v2i16_op_; }
  unsigned getIAddImmI32Opcode() const { return iadd_imm_i32_op_; }
  unsigned getMovImmI32Opcode() const { return mov_imm_i32_op_; }
  unsigned getNopOpcode() const { return nop_op_; }
  unsigned getCallNoStackOpcode() const { return call_nostack_op_; }
  unsigned getCallNoStackNoRetBlendOpcode() const { return call_nostack_noret_blend_op_; }
  unsigned getSpillLoadOpcode(unsigned bytes) const {
    auto it = spill_load_by_bytes_.find(bytes);
    return (it != spill_load_by_bytes_.end()) ? it->second : 0u;
  }
  unsigned getSpillStoreOpcode(unsigned bytes) const {
    auto it = spill_store_by_bytes_.find(bytes);
    return (it != spill_store_by_bytes_.end()) ? it->second : 0u;
  }

private:
  std::vector<llvm::MCInstrDesc> desc_table_;
  std::vector<llvm::MCOperandInfo> op_info_pool_;
  std::unordered_map<unsigned, ValhallOpcodeMeta> meta_;
  // Pre-registered spill load/store opcodes indexed by byte size (2,4,8,12,16,20,24,28,32)
  std::unordered_map<unsigned, unsigned> spill_load_by_bytes_;
  std::unordered_map<unsigned, unsigned> spill_store_by_bytes_;
  std::unordered_map<unsigned, unsigned> spill_load_op_to_bytes_;
  std::unordered_map<unsigned, unsigned> spill_store_op_to_bytes_;
  mutable std::unique_ptr<llvm::PseudoSourceValue> dependency_psv_;
  std::unordered_map<const llvm::MachineInstr *, unsigned> mi_addrspace_;
  // Pre-registered Valhall branch opcodes for analyzeBranch/insertBranch/removeBranch.
  unsigned jump_local_op_ = 0;
  unsigned branch_op_ = 0;
  unsigned branch_hx_op_ = 0;
  // Pre-registered Valhall copy & patcher opcodes (RE 0x1efb420, 0x1f009e0).
  unsigned mov_i32_op_ = 0;
  unsigned swz_hh_v2i16_op_ = 0;
  unsigned mkvec_xhh_v2i16_op_ = 0;
  unsigned iadd_imm_i32_op_ = 0;
  unsigned mov_imm_i32_op_ = 0;
  unsigned nop_op_ = 0;
  unsigned call_nostack_op_ = 0;
  unsigned call_nostack_noret_blend_op_ = 0;
};

class ValhallFrameLowering final : public llvm::TargetFrameLowering {
public:
  ValhallFrameLowering()
      : llvm::TargetFrameLowering(StackGrowsUp, llvm::Align(16), 0) {}
  void emitPrologue(llvm::MachineFunction &, llvm::MachineBasicBlock &) const override {}
  void emitEpilogue(llvm::MachineFunction &, llvm::MachineBasicBlock &) const override {}
  bool hasFP(const llvm::MachineFunction &) const override { return false; }
  void orderFrameObjects(const llvm::MachineFunction &MF,
                         llvm::SmallVectorImpl<int> &ObjectsToAllocate) const override;
  bool needsFrameIndexResolution(const llvm::MachineFunction &) const override {
    return false;
  }
};

class ValhallTargetLowering final : public llvm::TargetLowering {
public:
  ValhallTargetLowering(const llvm::TargetMachine &TM,
                        const ValhallRegisterInfo *TRI);
};

class ValhallSubtarget final : public llvm::TargetSubtargetInfo {
public:
  ValhallSubtarget(const llvm::Triple &TT, const llvm::TargetMachine &TM, unsigned rp_limit = 128, bool enable_alloc_prio = false, bool reserve_mid_bank = false);

  const ValhallRegisterInfo *getRegisterInfo() const override { return &TRI_; }
  ValhallRegisterInfo *getMutableRegisterInfo() { return &TRI_; }
  const ValhallInstrInfo *getInstrInfo() const override { return &TII_; }
  ValhallInstrInfo *getMutableInstrInfo() { return &TII_; }
  const ValhallFrameLowering *getFrameLowering() const override { return &TFL_; }
  const ValhallTargetLowering *getTargetLowering() const override { return &TLI_; }

  bool enableMachineScheduler() const override { return true; }
  bool enablePostRAScheduler() const override { return true; }
  bool enableSubRegLiveness() const override { return true; }
  bool useAA() const override { return true; }

  void overrideSchedPolicy(llvm::MachineSchedPolicy &Policy,
                           unsigned NumRegionInstrs) const override;

private:
  ValhallRegisterInfo TRI_;
  ValhallInstrInfo TII_;
  ValhallFrameLowering TFL_;
  ValhallTargetLowering TLI_;
  llvm::MCSchedModel SchedModel_;
};

class ValhallTargetMachine final : public llvm::LLVMTargetMachine {
public:
  explicit ValhallTargetMachine(unsigned rp_limit = 128, bool enable_alloc_prio = false, bool reserve_mid_bank = false);
  ~ValhallTargetMachine() override;

  const llvm::TargetSubtargetInfo *
  getSubtargetImpl(const llvm::Function &F) const override {
    return &Subtarget_;
  }

  ValhallSubtarget &getValhallSubtarget() { return Subtarget_; }
  const ValhallSubtarget &getValhallSubtarget() const { return Subtarget_; }

private:
  ValhallSubtarget Subtarget_;
};

}  // namespace pyllvm

#endif /* PYLLVM_VALHALL_TARGET_H */
