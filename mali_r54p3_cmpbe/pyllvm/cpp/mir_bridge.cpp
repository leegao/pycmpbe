#include "mir_bridge.h"

#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Metadata.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/Alignment.h"

#include <cstdlib>
#include <cstring>
#include <sstream>

using namespace llvm;

namespace pyllvm {

static unsigned toLLVMRegState(uint32_t flags) {
  unsigned s = 0;
  if (flags & PYLLVM_MOF_DEF)           s |= RegState::Define;
  if (flags & PYLLVM_MOF_IMPLICIT)      s |= RegState::Implicit;
  if (flags & PYLLVM_MOF_KILL)          s |= RegState::Kill;
  if (flags & PYLLVM_MOF_DEAD)          s |= RegState::Dead;
  if (flags & PYLLVM_MOF_UNDEF)         s |= RegState::Undef;
  if (flags & PYLLVM_MOF_EARLY_CLOBBER) s |= RegState::EarlyClobber;
  if (flags & PYLLVM_MOF_RENAMABLE)     s |= RegState::Renamable;
  if (flags & PYLLVM_MOF_IMPLICIT_DEF)  s |= RegState::ImplicitDefine;
  return s;
}

static uint32_t fromLLVMOperandFlags(const MachineOperand &MO) {
  uint32_t f = 0;
  if (!MO.isReg()) return 0;
  if (MO.isDef())          f |= PYLLVM_MOF_DEF;
  if (MO.isImplicit())     f |= PYLLVM_MOF_IMPLICIT;
  if (MO.isKill())         f |= PYLLVM_MOF_KILL;
  if (MO.isDead())         f |= PYLLVM_MOF_DEAD;
  if (MO.isUndef())        f |= PYLLVM_MOF_UNDEF;
  if (MO.isEarlyClobber()) f |= PYLLVM_MOF_EARLY_CLOBBER;
  if (MO.isRenamable())    f |= PYLLVM_MOF_RENAMABLE;
  if (MO.isImplicit() && MO.isDef()) f |= PYLLVM_MOF_IMPLICIT_DEF;
  return f;
}

PyLLVMStatus buildMachineFunction(const PyLLVMFunction &fn,
                                  ValhallTargetMachine &TM,
                                  MachineFunction &MF,
                                  BuiltMFMapping &mapping,
                                  std::string &err_msg) {
  if (!fn.blocks && fn.num_blocks > 0) {
    err_msg = "PyLLVMFunction.blocks is null with num_blocks > 0";
    return PYLLVM_ERR_INVALID_INPUT;
  }

  auto &ST = TM.getValhallSubtarget();
  auto *TRI = ST.getMutableRegisterInfo();
  auto *TII = ST.getMutableInstrInfo();
  TRI->setRPLimit(fn.rp_limit ? fn.rp_limit : 128);

  // Register all opcodes for this function
  mapping.opcode_map = TII->registerOpcodes(fn.opcodes, fn.num_opcodes);

  MachineRegisterInfo &MRI = MF.getRegInfo();
  MF.getProperties().set(MachineFunctionProperties::Property::TracksLiveness);

  // 1) Create virtual registers with exact TargetRegisterClass
  for (uint32_t i = 0; i < fn.num_vregs; ++i) {
    const PyLLVMVRegDecl &vd = fn.vregs[i];
    const TargetRegisterClass *RC = TRI->lookupRegClass(vd.reg_class);
    if (!RC) {
      std::ostringstream os;
      os << "Unknown Valhall register class '"
         << (vd.reg_class ? vd.reg_class : "<null>")
         << "' for %" << vd.mir_vreg_id;
      err_msg = os.str();
      return PYLLVM_ERR_UNKNOWN_REGCLASS;
    }
    Register llvm_reg = MRI.createVirtualRegister(RC);
    mapping.mir_to_llvm_vreg[vd.mir_vreg_id] = llvm_reg;
    mapping.llvm_to_mir_vreg[llvm_reg] = vd.mir_vreg_id;
  }

  // 2) Create MachineBasicBlocks
  Function &IRFunc = MF.getFunction();
  LLVMContext &Ctx = IRFunc.getContext();
  std::vector<MachineBasicBlock *> mbb_list;
  mbb_list.reserve(fn.num_blocks);

  for (uint32_t bi = 0; bi < fn.num_blocks; ++bi) {
    const PyLLVMBlock &blk = fn.blocks[bi];
    (void)IRFunc; (void)Ctx;
    MachineBasicBlock *MBB = MF.CreateMachineBasicBlock(nullptr);
    MF.push_back(MBB);
    mapping.mbb_map[blk.mbb_id] = MBB;
    mbb_list.push_back(MBB);
  }

  // 3) Wire CFG successors and live-in physical registers
  for (uint32_t bi = 0; bi < fn.num_blocks; ++bi) {
    const PyLLVMBlock &blk = fn.blocks[bi];
    MachineBasicBlock *MBB = mbb_list[bi];

    if (blk.succ_offset + blk.num_succs > fn.num_succs) {
      err_msg = "Block successor slice out of bounds";
      return PYLLVM_ERR_INVALID_INPUT;
    }
    for (uint32_t si = 0; si < blk.num_succs; ++si) {
      uint32_t succ_id = fn.succs[blk.succ_offset + si];
      auto it = mapping.mbb_map.find(succ_id);
      if (it == mapping.mbb_map.end()) {
        std::ostringstream os;
        os << "Unknown successor mbb_id " << succ_id << " in bb." << blk.mbb_id;
        err_msg = os.str();
        return PYLLVM_ERR_INVALID_INPUT;
      }
      if (!MBB->isSuccessor(it->second)) {
        MBB->addSuccessor(it->second);
      }
    }

    if (blk.livein_offset + blk.num_liveins > fn.num_liveins) {
      err_msg = "Block liveins slice out of bounds";
      return PYLLVM_ERR_INVALID_INPUT;
    }
    for (uint32_t li = 0; li < blk.num_liveins; ++li) {
      const char *lname = fn.liveins[blk.livein_offset + li];
      MCRegister pr = TRI->lookupPhysReg(lname);
      if (!pr.isValid()) {
        std::ostringstream os;
        os << "Unknown live-in physical register '"
           << (lname ? lname : "<null>") << "' in bb." << blk.mbb_id;
        err_msg = os.str();
        return PYLLVM_ERR_UNKNOWN_PHYSREG;
      }
      if (!MBB->isLiveIn(pr)) {
        MBB->addLiveIn(pr);
      }
    }
  }

  // 4) Emit MachineInstrs
  MDNode *tbaa_root = nullptr;
  MDNode *alias_domain = nullptr;
  std::unordered_map<uint32_t, MDNode *> tbaa_tags;
  std::unordered_map<uint32_t, MDNode *> alias_scope_lists;
  bool has_phi = false;
  for (uint32_t bi = 0; bi < fn.num_blocks; ++bi) {
    const PyLLVMBlock &blk = fn.blocks[bi];
    MachineBasicBlock *MBB = mbb_list[bi];

    if (blk.instr_offset + blk.num_instrs > fn.num_instrs) {
      err_msg = "Block instr slice out of bounds";
      return PYLLVM_ERR_INVALID_INPUT;
    }

    for (uint32_t ii = 0; ii < blk.num_instrs; ++ii) {
      uint32_t input_pos = blk.instr_offset + ii;
      const PyLLVMInstr &ins = fn.instrs[input_pos];
      if (ins.opcode_idx >= fn.num_opcodes) {
        std::ostringstream os;
        os << "Out-of-bounds opcode_idx " << ins.opcode_idx;
        err_msg = os.str();
        return PYLLVM_ERR_INVALID_INPUT;
      }
      if (ins.op_offset + ins.num_operands > fn.num_operands) {
        err_msg = "Instruction operand slice out of bounds";
        return PYLLVM_ERR_INVALID_INPUT;
      }

      unsigned llvm_op = mapping.opcode_map[ins.opcode_idx];
      if (llvm_op == TargetOpcode::PHI) has_phi = true;
      const MCInstrDesc &MCID = TII->get(llvm_op);

      MachineInstrBuilder MIB = BuildMI(MBB, DebugLoc(), MCID);
      for (uint32_t oi = 0; oi < ins.num_operands; ++oi) {
        const PyLLVMOperand &op = fn.operands[ins.op_offset + oi];
        switch (op.kind) {
          case PYLLVM_OP_VREG: {
            uint32_t vid = static_cast<uint32_t>(op.val);
            auto vit = mapping.mir_to_llvm_vreg.find(vid);
            if (vit == mapping.mir_to_llvm_vreg.end()) {
              std::ostringstream os;
              os << "Undeclared virtual register %" << vid
                 << " in instr orig_index=" << ins.orig_index;
              err_msg = os.str();
              return PYLLVM_ERR_INVALID_INPUT;
            }
            unsigned sub_idx = TRI->lookupSubReg(op.subreg);
            if (sub_idx == ~0u) {
              std::ostringstream os;
              os << "Unknown Valhall subregister '"
                 << (op.subreg ? op.subreg : "<null>")
                 << "' on %" << vid;
              err_msg = os.str();
              return PYLLVM_ERR_UNKNOWN_SUBREG;
            }
            MIB.addReg(vit->second, toLLVMRegState(op.flags), sub_idx);
            break;
          }
          case PYLLVM_OP_PHYSREG: {
            MCRegister pr = TRI->lookupPhysReg(op.name);
            if (!pr.isValid()) {
              std::ostringstream os;
              os << "Unknown Valhall physical register '"
                 << (op.name ? op.name : "<null>")
                 << "' in instr orig_index=" << ins.orig_index;
              err_msg = os.str();
              return PYLLVM_ERR_UNKNOWN_PHYSREG;
            }
            unsigned sub_idx = TRI->lookupSubReg(op.subreg);
            if (sub_idx == ~0u) {
              std::ostringstream os;
              os << "Unknown Valhall subregister '"
                 << (op.subreg ? op.subreg : "<null>")
                 << "' on physreg " << (op.name ? op.name : "<null>");
              err_msg = os.str();
              return PYLLVM_ERR_UNKNOWN_SUBREG;
            }
            MIB.addReg(pr, toLLVMRegState(op.flags), sub_idx);
            break;
          }
          case PYLLVM_OP_IMM: {
            MIB.addImm(op.val);
            break;
          }
          case PYLLVM_OP_MBB: {
            uint32_t target_id = static_cast<uint32_t>(op.val);
            auto mit = mapping.mbb_map.find(target_id);
            if (mit == mapping.mbb_map.end()) {
              // Fallback to immediate if target block isn't in map
              MIB.addImm(op.val);
            } else {
              MIB.addMBB(mit->second);
            }
            break;
          }
          case PYLLVM_OP_RAW:
          default: {
            MIB.addImm(0);
            break;
          }
        }
      }

      // Attach MachineMemOperand if memory info is present so ScheduleDAGInstrs
      // models memory dependencies properly.
      if (ins.mem_flags != 0) {
        MachineMemOperand::Flags mf = MachineMemOperand::MONone;
        if (ins.mem_flags & 1u) mf |= MachineMemOperand::MOLoad;
        if (ins.mem_flags & 2u) mf |= MachineMemOperand::MOStore;
        if (ins.mem_flags & 4u) mf |= MachineMemOperand::MOVolatile;
        if (ins.mem_flags & 8u) mf |= MachineMemOperand::MOInvariant;
        unsigned as = (ins.mem_addrspace == 0xFFFFFFFFu) ? 0u : ins.mem_addrspace;
        MachinePointerInfo MPI(as);
        AAMDNodes AAInfo;
        if (ins.mem_tbaa_id != 0 || ins.mem_alias_scope_id != 0 || ins.mem_noalias_id != 0) {
          LLVMContext &LLVMCtx = MF.getFunction().getContext();
          MDBuilder MDB(LLVMCtx);
          if (ins.mem_tbaa_id != 0) {
            if (!tbaa_root) tbaa_root = MDB.createTBAARoot("MaliTBAA");
            auto &tag = tbaa_tags[ins.mem_tbaa_id];
            if (!tag) {
              std::string name = "tbaa_" + std::to_string(ins.mem_tbaa_id - 1);
              MDNode *scalar = MDB.createTBAAScalarTypeNode(name, tbaa_root);
              tag = MDB.createTBAAStructTagNode(scalar, scalar, 0);
            }
            AAInfo.TBAA = tag;
          }
          if (ins.mem_alias_scope_id != 0 || ins.mem_noalias_id != 0) {
            if (!alias_domain) alias_domain = MDB.createAnonymousAliasScopeDomain("MaliAliasDomain");
            auto get_scope_list = [&](uint32_t sid) -> MDNode * {
              auto &lst = alias_scope_lists[sid];
              if (!lst) {
                std::string sname = "scope_" + std::to_string(sid - 1);
                MDNode *sc = MDB.createAnonymousAliasScope(alias_domain, sname);
                lst = MDNode::get(LLVMCtx, {sc});
              }
              return lst;
            };
            if (ins.mem_alias_scope_id != 0)
              AAInfo.Scope = get_scope_list(ins.mem_alias_scope_id);
            if (ins.mem_noalias_id != 0)
              AAInfo.NoAlias = get_scope_list(ins.mem_noalias_id);
          }
        }
        MachineMemOperand *MMO =
            MF.getMachineMemOperand(MPI, mf, MemoryLocation::UnknownSize, Align(4), AAInfo);
        MIB.addMemOperand(MMO);
      }

      MachineInstr *MI = MIB.getInstr();
      mapping.mi_to_orig_idx[MI] = ins.orig_index;
      mapping.mi_to_input_pos[MI] = input_pos;
    }
  }

  if (!has_phi) {
    MF.getProperties().set(MachineFunctionProperties::Property::NoPHIs);
  }
  MF.getProperties().set(MachineFunctionProperties::Property::IsSSA);
  // Post-PHIElimination / TwoAddress MIR is no longer SSA; clear IsSSA
  MF.getProperties().reset(MachineFunctionProperties::Property::IsSSA);
  MRI.freezeReservedRegs(MF);

  return PYLLVM_OK;
}

PyLLVMStatus exportSchedResult(const PyLLVMFunction &fn,
                               const MachineFunction &MF,
                               const BuiltMFMapping &mapping,
                               const std::vector<uint32_t> &block_max_rp,
                               PyLLVMSchedResult &out,
                               std::string &err_msg) {
  std::memset(&out, 0, sizeof(out));
  uint32_t num_blocks = static_cast<uint32_t>(MF.size());
  uint32_t total_instrs = 0;
  for (const MachineBasicBlock &MBB : MF) {
    total_instrs += static_cast<uint32_t>(MBB.size());
  }

  out.num_blocks = num_blocks;
  out.total_instrs = total_instrs;
  out.num_operands = fn.num_operands;
  out.blocks = static_cast<PyLLVMBlockResult *>(
      std::calloc(num_blocks ? num_blocks : 1, sizeof(PyLLVMBlockResult)));
  out.ordered_orig_indices = static_cast<uint32_t *>(
      std::calloc(total_instrs ? total_instrs : 1, sizeof(uint32_t)));
  out.updated_op_flags = static_cast<uint32_t *>(
      std::calloc(fn.num_operands ? fn.num_operands : 1, sizeof(uint32_t)));
  if (!out.blocks || !out.ordered_orig_indices || !out.updated_op_flags) {
    pyllvm_free_sched_result(&out);
    err_msg = "Out of memory allocating PyLLVMSchedResult";
    return PYLLVM_ERR_INTERNAL;
  }

  // Initialize updated_op_flags from input operands
  for (uint32_t i = 0; i < fn.num_operands; ++i) {
    out.updated_op_flags[i] = fn.operands[i].flags;
  }

  uint32_t bi = 0;
  uint32_t cursor = 0;
  for (const MachineBasicBlock &MBB : MF) {
    uint32_t mbb_id = (bi < fn.num_blocks) ? fn.blocks[bi].mbb_id : bi;
    out.blocks[bi].mbb_id = mbb_id;
    out.blocks[bi].instr_offset = cursor;
    out.blocks[bi].num_instrs = static_cast<uint32_t>(MBB.size());
    out.blocks[bi].max_gp16_pressure =
        (bi < block_max_rp.size()) ? block_max_rp[bi] : 0u;

    for (const MachineInstr &MI : MBB) {
      auto it = mapping.mi_to_orig_idx.find(&MI);
      if (it == mapping.mi_to_orig_idx.end()) {
        pyllvm_free_sched_result(&out);
        err_msg = "Internal error: exported MachineInstr missing orig_index";
        return PYLLVM_ERR_INTERNAL;
      }
      out.ordered_orig_indices[cursor++] = it->second;

      auto pit = mapping.mi_to_input_pos.find(&MI);
      if (pit != mapping.mi_to_input_pos.end()) {
        const PyLLVMInstr &orig_ins = fn.instrs[pit->second];
        unsigned n = std::min<unsigned>(orig_ins.num_operands, MI.getNumOperands());
        for (unsigned oi = 0; oi < n; ++oi) {
          const MachineOperand &MO = MI.getOperand(oi);
          if (MO.isReg()) {
            out.updated_op_flags[orig_ins.op_offset + oi] = fromLLVMOperandFlags(MO);
          }
        }
      }
    }
    ++bi;
  }

  return PYLLVM_OK;
}

}  // namespace pyllvm
