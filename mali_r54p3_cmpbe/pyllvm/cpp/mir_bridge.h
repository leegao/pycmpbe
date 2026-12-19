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
  // mbb_id -> MachineBasicBlock*
  std::unordered_map<uint32_t, llvm::MachineBasicBlock *> mbb_map;
  // MachineInstr* -> orig_index (from PyLLVMInstr)
  llvm::DenseMap<const llvm::MachineInstr *, uint32_t> mi_to_orig_idx;
  // MachineInstr* -> input PyLLVMInstr index (for operand flag export)
  llvm::DenseMap<const llvm::MachineInstr *, uint32_t> mi_to_input_pos;
  // Mapped LLVM opcodes parallel to fn->opcodes[]
  std::vector<unsigned> opcode_map;
};

// Populates an empty llvm::MachineFunction from PyLLVMFunction.
// Returns PYLLVM_OK on success, or an error status with *err_msg populated.
PyLLVMStatus buildMachineFunction(const PyLLVMFunction &fn,
                                  ValhallTargetMachine &TM,
                                  llvm::MachineFunction &MF,
                                  BuiltMFMapping &mapping,
                                  std::string &err_msg);

// Exports the (possibly reordered) MachineFunction into PyLLVMSchedResult.
PyLLVMStatus exportSchedResult(const PyLLVMFunction &fn,
                               const llvm::MachineFunction &MF,
                               const BuiltMFMapping &mapping,
                               const std::vector<uint32_t> &block_max_rp,
                               PyLLVMSchedResult &out,
                               std::string &err_msg);

}  // namespace pyllvm

#endif /* PYLLVM_MIR_BRIDGE_H */
