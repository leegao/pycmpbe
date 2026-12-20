#ifndef PYLLVM_MIR_BRIDGE_H
#define PYLLVM_MIR_BRIDGE_H

#include "pyllvm_c_api.h"
#include "valhall_target.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace pyllvm {

struct BuiltMFMapping {
  // mir_vreg_id -> llvm::Register
  std::unordered_map<uint32_t, llvm::Register> mir_to_llvm_vreg;
  // llvm::Register -> mir_vreg_id
  llvm::DenseMap<llvm::Register, uint32_t> llvm_to_mir_vreg;
  // Next unused MIR vreg ID for newly synthesized virtual registers
  uint32_t next_mir_vreg_id = 0;
  // mbb_id -> MachineBasicBlock*
  std::unordered_map<uint32_t, llvm::MachineBasicBlock *> mbb_map;
  // MachineBasicBlock* -> mbb_id
  llvm::DenseMap<const llvm::MachineBasicBlock *, uint32_t> mbb_to_id;
  // MachineInstr* -> orig_index (from PyLLVMInstr)
  llvm::DenseMap<const llvm::MachineInstr *, uint32_t> mi_to_orig_idx;
  // MachineInstr* -> input PyLLVMInstr index (for operand flag export)
  llvm::DenseMap<const llvm::MachineInstr *, uint32_t> mi_to_input_pos;
  // Mapped LLVM opcodes parallel to fn->opcodes[]
  std::vector<unsigned> opcode_map;
  // Verbatim text pool for PYLLVM_OP_RAW operands (referenced via MO_TargetIndex)
  std::vector<std::string> raw_texts;
  // Original frame_index mapping (llvm fi -> original mir fi)
  std::unordered_map<int, int32_t> llvm_fi_to_mir_fi;
};

// Populates an empty llvm::MachineFunction from PyLLVMFunction.
// Returns PYLLVM_OK on success, or an error status with *err_msg populated.
PyLLVMStatus buildMachineFunction(const PyLLVMFunction &fn,
                                  ValhallTargetMachine &TM,
                                  llvm::MachineFunction &MF,
                                  BuiltMFMapping &mapping,
                                  std::string &err_msg,
                                  bool preserve_ssa = false);

// Exports the (possibly reordered) MachineFunction into PyLLVMSchedResult (ABI v1 path).
PyLLVMStatus exportSchedResult(const PyLLVMFunction &fn,
                               const llvm::MachineFunction &MF,
                               const BuiltMFMapping &mapping,
                               const std::vector<uint32_t> &block_max_rp,
                               PyLLVMSchedResult &out,
                               std::string &err_msg);

// Exports the full (possibly structurally mutated) MachineFunction into PyLLVMMIRResult (ABI v2).
PyLLVMStatus exportMachineFunction(const PyLLVMFunction &fn,
                                   const llvm::MachineFunction &MF,
                                   const ValhallTargetMachine &TM,
                                   const BuiltMFMapping &mapping,
                                   bool changed,
                                   PyLLVMMIRResult &out,
                                   std::string &err_msg,
                                   bool use_llvm_mbb_numbers = false);

}  // namespace pyllvm

#endif /* PYLLVM_MIR_BRIDGE_H */
