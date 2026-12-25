#include "mir_bridge.h"

#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/Support/BranchProbability.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Support/Alignment.h"

#include <algorithm>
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
                                  std::string &err_msg,
                                  bool preserve_ssa) {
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
  MachineFrameInfo &MFI = MF.getFrameInfo();
  MF.getProperties().set(MachineFunctionProperties::Property::TracksLiveness);

  // 0) Create MachineFrameInfo stack objects if present
  std::unordered_map<int32_t, int> mir_fi_to_llvm_fi;
  if (fn.frame_objects && fn.num_frame_objects > 0) {
    for (uint32_t i = 0; i < fn.num_frame_objects; ++i) {
      const PyLLVMFrameObject &fo = fn.frame_objects[i];
      uint64_t sz = (fo.size > 0) ? static_cast<uint64_t>(fo.size) : 4u;
      Align al(fo.align ? fo.align : 4u);
      int llvm_fi = MFI.CreateStackObject(sz, al, fo.is_spill_slot != 0);
      if (fo.has_stack_offset) {
        MFI.setObjectOffset(llvm_fi, fo.stack_offset);
      }
      if (fo.is_dead || fo.size < 0) {
        MFI.RemoveStackObject(llvm_fi);
      }
      mir_fi_to_llvm_fi[fo.frame_index] = llvm_fi;
      mapping.llvm_fi_to_mir_fi[llvm_fi] = fo.frame_index;
    }
  }
  if (fn.pei_stack_size > 0) {
    MFI.setStackSize(fn.pei_stack_size);
  }

  // 1) Create virtual registers with exact TargetRegisterClass
  mapping.next_mir_vreg_id = fn.next_vreg_id;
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
    if (vd.mir_vreg_id >= mapping.next_mir_vreg_id) {
      mapping.next_mir_vreg_id = vd.mir_vreg_id + 1;
    }
  }

  // 2) Create MachineBasicBlocks
  std::vector<MachineBasicBlock *> mbb_list;
  mbb_list.reserve(fn.num_blocks);

  Function &IRFunc = MF.getFunction();
  LLVMContext &IRCtx = IRFunc.getContext();
  std::unordered_map<std::string, BasicBlock *> ir_bb_map;
  for (uint32_t bi = 0; bi < fn.num_blocks; ++bi) {
    const PyLLVMBlock &blk = fn.blocks[bi];
    BasicBlock *IRBB = nullptr;
    if (blk.ir_block && blk.ir_block[0] != '\0') {
      auto it = ir_bb_map.find(blk.ir_block);
      if (it != ir_bb_map.end()) {
        IRBB = it->second;
      } else {
        IRBB = BasicBlock::Create(IRCtx, blk.ir_block, &IRFunc);
        new UnreachableInst(IRCtx, IRBB);
        ir_bb_map.emplace(blk.ir_block, IRBB);
      }
    }
    MachineBasicBlock *MBB = MF.CreateMachineBasicBlock(IRBB);
    MF.push_back(MBB);
    mapping.mbb_map[blk.mbb_id] = MBB;
    mapping.mbb_to_id[MBB] = blk.mbb_id;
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
    if (!fn.edge_order) {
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
          uint32_t raw_prob = fn.succ_probs ? fn.succ_probs[blk.succ_offset + si] : 0u;
          if (raw_prob != 0u) {
            MBB->addSuccessor(it->second, BranchProbability::getRaw(raw_prob));
          } else {
            MBB->addSuccessor(it->second);
          }
        }
      }
    }

    if (blk.livein_offset + blk.num_liveins > fn.num_liveins) {
      err_msg = "Block liveins slice out of bounds";
      return PYLLVM_ERR_INVALID_INPUT;
    }
    for (uint32_t li = 0; li < blk.num_liveins; ++li) {
      const char *lname = fn.liveins[blk.livein_offset + li];
      std::string reg_str;
      LaneBitmask mask = LaneBitmask::getAll();
      if (lname) {
        const char *colon = std::strchr(lname, ':');
        if (colon) {
          reg_str.assign(lname, static_cast<size_t>(colon - lname));
          uint64_t mval = std::strtoull(colon + 1, nullptr, 0);
          if (mval != 0) mask = LaneBitmask(mval);
        } else {
          reg_str = lname;
        }
      }
      MCRegister pr = TRI->lookupPhysReg(reg_str.c_str());
      if (!pr.isValid()) {
        std::ostringstream os;
        os << "Unknown live-in physical register '"
           << (lname ? lname : "<null>") << "' in bb." << blk.mbb_id;
        err_msg = os.str();
        return PYLLVM_ERR_UNKNOWN_PHYSREG;
      }
      MBB->addLiveIn(MachineBasicBlock::RegisterMaskPair(pr, mask));
    }
  }

  // 3b) If edge_order is supplied, add CFG edges in topological order so both
  //     each block's Successors AND each target's Predecessors match input MIR.
  if (fn.edge_order && fn.num_succs > 0) {
    for (uint32_t ei = 0; ei < fn.num_succs; ++ei) {
      uint32_t bi = fn.edge_order[2 * ei];
      uint32_t si = fn.edge_order[2 * ei + 1];
      if (bi >= fn.num_blocks) continue;
      const PyLLVMBlock &blk = fn.blocks[bi];
      if (si >= blk.num_succs) continue;
      MachineBasicBlock *MBB = mapping.mbb_map[blk.mbb_id];
      uint32_t succ_id = fn.succs[blk.succ_offset + si];
      auto it = mapping.mbb_map.find(succ_id);
      if (it == mapping.mbb_map.end()) {
        std::ostringstream os;
        os << "Unknown successor mbb_id " << succ_id << " in bb." << blk.mbb_id;
        err_msg = os.str();
        return PYLLVM_ERR_INVALID_INPUT;
      }
      if (!MBB->isSuccessor(it->second)) {
        uint32_t raw_prob = fn.succ_probs ? fn.succ_probs[blk.succ_offset + si] : 0u;
        if (raw_prob != 0u) {
          MBB->addSuccessor(it->second, BranchProbability::getRaw(raw_prob));
        } else {
          MBB->addSuccessor(it->second);
        }
      }
    }
  }

  // 4) Emit MachineInstrs
  MDNode *tbaa_root = nullptr;
  llvm::FunctionCallee opaque_ptr_fn;
  llvm::IRBuilder<> *mem_ir_builder = nullptr;
  std::unique_ptr<llvm::IRBuilder<>> mem_ir_builder_owner;
  TII->clearInstrAddrSpaces();
  MDNode *alias_domain = nullptr;
  std::unordered_map<uint32_t, MDNode *> tbaa_tags;
  std::unordered_map<uint32_t, MDNode *> alias_scope_lists;
  // Historical MRI use-list ordering (reg -> vector of {use_seq, layout_idx, MI, op_idx}).
  struct UseSeqEntry {
    uint32_t use_seq;
    uint32_t layout_idx;
    MachineInstr *MI;
    unsigned op_idx;
  };
  llvm::DenseMap<Register, std::vector<UseSeqEntry>> vreg_use_seqs;
  uint32_t use_layout_counter = 0;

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
      SmallVector<std::pair<unsigned, unsigned>, 2> pending_ties;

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
            if (op.use_seq != 0u && (op.flags & PYLLVM_MOF_DEF) == 0u) {
              MachineInstr *mi_ptr = MIB.getInstr();
              vreg_use_seqs[vit->second].push_back(
                  {op.use_seq, use_layout_counter++, mi_ptr, mi_ptr->getNumOperands() - 1});
            }
            if (op.tied_to >= 0) {
              pending_ties.push_back({static_cast<unsigned>(op.tied_to), oi});
            }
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
            if (op.tied_to >= 0) {
              pending_ties.push_back({static_cast<unsigned>(op.tied_to), oi});
            }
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
              MIB.addImm(op.val);
            } else {
              MIB.addMBB(mit->second);
            }
            break;
          }
          case PYLLVM_OP_FI: {
            int32_t mir_fi = static_cast<int32_t>(op.val);
            auto fit = mir_fi_to_llvm_fi.find(mir_fi);
            int llvm_fi = 0;
            if (fit != mir_fi_to_llvm_fi.end()) {
              llvm_fi = fit->second;
            } else {
              llvm_fi = MFI.CreateStackObject(4, Align(4), true);
              mir_fi_to_llvm_fi[mir_fi] = llvm_fi;
              mapping.llvm_fi_to_mir_fi[llvm_fi] = mir_fi;
            }
            MIB.addFrameIndex(llvm_fi);
            break;
          }
          case PYLLVM_OP_RAW:
          default: {
            const char *raw_name = op.name ? op.name : "";
            if (std::strncmp(raw_name, "i128 ", 5) == 0) {
              const char *sym = MF.createExternalSymbolName(raw_name);
              MIB.addExternalSymbol(sym);
              break;
            }
            bool is_generic_subreg_op =
                (llvm_op == TargetOpcode::REG_SEQUENCE ||
                 llvm_op == TargetOpcode::INSERT_SUBREG ||
                 llvm_op == TargetOpcode::EXTRACT_SUBREG ||
                 llvm_op == TargetOpcode::SUBREG_TO_REG ||
                 llvm::StringRef(TII->getOpcodeName(llvm_op)).startswith("IMM_SEQUENCE_"));
            if (is_generic_subreg_op && std::strncmp(raw_name, "%subreg.", 8) == 0) {
              unsigned sidx = TRI->lookupSubReg(raw_name + 8);
              if (sidx != 0) {
                MIB.addImm(static_cast<int64_t>(sidx));
                break;
              }
            }
            int raw_idx = static_cast<int>(mapping.raw_texts.size());
            mapping.raw_texts.emplace_back(raw_name);
            MIB.addTargetIndex(raw_idx);
            break;
          }
        }
      }

      MachineInstr *MI = MIB.getInstr();
      if (llvm_op != TargetOpcode::INSERT_SUBREG) {
        for (const auto &tie : pending_ties) {
          unsigned def_idx = tie.first;
          unsigned use_idx = tie.second;
          if (def_idx < MI->getNumOperands() && use_idx < MI->getNumOperands() &&
              MI->getOperand(def_idx).isReg() && MI->getOperand(use_idx).isReg() &&
              MI->getOperand(def_idx).isDef() && MI->getOperand(use_idx).isUse()) {
            MI->tieOperands(def_idx, use_idx);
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
        if (!mem_ir_builder) {
          llvm::Function &IRF = MF.getFunction();
          llvm::Module *Mod = IRF.getParent();
          llvm::LLVMContext &Ctx = Mod->getContext();
          if (IRF.empty()) {
            llvm::BasicBlock::Create(Ctx, "entry", &IRF);
          }
          mem_ir_builder_owner = std::make_unique<llvm::IRBuilder<>>(&IRF.getEntryBlock());
          mem_ir_builder = mem_ir_builder_owner.get();
          llvm::Type *i8p = llvm::Type::getInt8PtrTy(Ctx);
          opaque_ptr_fn = Mod->getOrInsertFunction(
              "pyllvm_opaque_ptr", llvm::FunctionType::get(i8p, false));
        }
        int stack_fi = -1;
        for (const MachineOperand &MO : MI->operands()) {
          if (MO.isFI()) {
            stack_fi = MO.getIndex();
            break;
          }
        }
        TII->setInstrAddrSpace(MI, as);
        MachinePointerInfo MPI;
        uint64_t mem_size = (ins.mem_size > 0) ? static_cast<uint64_t>(ins.mem_size)
                                               : MemoryLocation::UnknownSize;
        Align mem_align(4);
        if (stack_fi >= 0) {
          MPI = MachinePointerInfo::getFixedStack(MF, stack_fi, ins.mem_offset);
          const MachineFrameInfo &MFI = MF.getFrameInfo();
          if (ins.mem_size > 0) {
            mem_size = ins.mem_size;
          } else if (static_cast<unsigned>(stack_fi) < MFI.getNumObjects()) {
            int64_t sz = MFI.getObjectSize(stack_fi);
            if (sz > 0) mem_size = static_cast<uint64_t>(sz);
          }
          if (static_cast<unsigned>(stack_fi) < MFI.getNumObjects()) {
            mem_align = MFI.getObjectAlign(stack_fi);
          }
        } else if (as == 999u) {
          MPI = MachinePointerInfo(TII->getDependencyPSV(MF.getTarget()));
        } else {
          llvm::Value *ptr_val = mem_ir_builder->CreateCall(opaque_ptr_fn);
          MPI = MachinePointerInfo(ptr_val);
        }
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
            MF.getMachineMemOperand(MPI, mf, mem_size, mem_align, AAInfo);
        MIB.addMemOperand(MMO);
      }

      if (ins.mi_flags != 0u) {
        MI->setFlags(ins.mi_flags);
      }
      mapping.mi_to_orig_idx[MI] = ins.orig_index;
      // Populate MCInstrDesc::OpInfo[0].RegClass for non-generic opcodes so
      // RegisterCoalescer::joinCopy / reMaterializeTrivialDef get a valid RC
      // from TII->getRegClass(MI.getDesc(), 0, TRI, MF).
      if (llvm_op > TargetOpcode::GENERIC_OP_END && MI->getNumOperands() > 0 &&
          MI->getOperand(0).isReg() && MI->getOperand(0).isDef()) {
        const MachineOperand &d0 = MI->getOperand(0);
        const TargetRegisterClass *d0_rc = nullptr;
        if (d0.getSubReg() != 0) {
          d0_rc = TRI->getRegClassForSubReg(d0.getSubReg());
        } else if (d0.getReg().isVirtual()) {
          d0_rc = MRI.getRegClass(d0.getReg());
        } else if (d0.getReg().isPhysical()) {
          d0_rc = TRI->getMinimalRegClassForPhysReg(d0.getReg().asMCReg());
        }
        if (d0_rc) {
          TII->setOpcodeDef0RegClass(llvm_op, static_cast<int16_t>(d0_rc->getID()));
        }
      }
      mapping.mi_to_input_pos[MI] = input_pos;
    }
  }

  // Restore historical MRI use-list order for virtual registers whose operands
  // carry creation/rewrite sequence numbers from passes 0..34.
  for (auto &KV : vreg_use_seqs) {
    auto &entries = KV.second;
    if (entries.size() < 2)
      continue;
    std::sort(entries.begin(), entries.end(),
              [](const UseSeqEntry &a, const UseSeqEntry &b) {
                if (a.use_seq != b.use_seq)
                  return a.use_seq < b.use_seq;
                return a.layout_idx < b.layout_idx;
              });
    for (const auto &e : entries) {
      MRI.removeRegOperandFromUseList(&e.MI->getOperand(e.op_idx));
    }
    // addRegOperandToUseList prepends (LIFO), so ascending insertion produces
    // [head -> newest use_seq -> ... -> oldest use_seq -> tail], matching LLVM MRI.
    for (const auto &e : entries) {
      MRI.addRegOperandToUseList(&e.MI->getOperand(e.op_idx));
    }
  }

  if (!has_phi) {
    MF.getProperties().set(MachineFunctionProperties::Property::NoPHIs);
  }
  if (preserve_ssa) {
    MF.getProperties().set(MachineFunctionProperties::Property::IsSSA);
  } else {
    MF.getProperties().reset(MachineFunctionProperties::Property::IsSSA);
    if (fn.num_vregs == 0) {
      MF.getProperties().set(MachineFunctionProperties::Property::NoVRegs);
      MF.getProperties().set(MachineFunctionProperties::Property::TiedOpsRewritten);
    }
  }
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

namespace {

// Intern strings into a single flat arena buffer; returns offset into arena.
struct StringArenaBuilder {
  std::string buf;
  std::unordered_map<std::string, size_t> intern;

  StringArenaBuilder() {
    // Reserve offset 0 as empty string ""
    buf.push_back('\0');
    intern[""] = 0;
  }

  size_t add(const std::string &s) {
    auto it = intern.find(s);
    if (it != intern.end()) return it->second;
    size_t off = buf.size();
    buf.append(s);
    buf.push_back('\0');
    intern.emplace(s, off);
    return off;
  }

  size_t add(const char *s) {
    return add(s ? std::string(s) : std::string());
  }
};

}  // namespace

PyLLVMStatus exportMachineFunction(const PyLLVMFunction &fn,
                                   const MachineFunction &MF,
                                   const ValhallTargetMachine &TM,
                                   const BuiltMFMapping &mapping,
                                   bool changed,
                                   PyLLVMMIRResult &out,
                                   std::string &err_msg,
                                   bool use_llvm_mbb_numbers) {
  std::memset(&out, 0, sizeof(out));
  out.changed = changed ? 1u : 0u;

  const auto &ST = TM.getValhallSubtarget();
  const ValhallRegisterInfo *TRI = ST.getRegisterInfo();
  const ValhallInstrInfo *TII = ST.getInstrInfo();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const MachineFrameInfo &MFI = MF.getFrameInfo();

  StringArenaBuilder arena;

  // 1) Assign deterministic MIR vreg IDs to all LLVM virtual registers
  //    (preserve original IDs from mapping; assign sequential IDs to new vregs).
  llvm::DenseMap<Register, uint32_t> llvm_to_mir = mapping.llvm_to_mir_vreg;
  uint32_t next_vid = mapping.next_mir_vreg_id;
  const unsigned num_llvm_vregs = MRI.getNumVirtRegs();

  struct VRegEntry {
    uint32_t mir_id;
    size_t rc_off;
  };
  std::vector<VRegEntry> vreg_entries;
  vreg_entries.reserve(num_llvm_vregs);

  for (unsigned idx = 0; idx < num_llvm_vregs; ++idx) {
    Register reg = Register::index2VirtReg(idx);
    const TargetRegisterClass *RC = MRI.getRegClassOrNull(reg);
    // Advance next_vid for every newly created LLVM vreg (even if subsequently
    // coalesced/erased and reg_empty) to match LLVM MIRPrinter's monotonic
    // Register::virtReg2Index numbering.
    auto it = llvm_to_mir.find(reg);
    if (it == llvm_to_mir.end()) {
      uint32_t nid = next_vid++;
      if (!RC || MRI.reg_empty(reg)) continue;
      llvm_to_mir[reg] = nid;
      vreg_entries.push_back({nid, arena.add(TRI->getRegClassName(RC))});
    } else {
      // Keep original vregs if they still have uses/defs OR if unchanged
      if (RC && (!MRI.reg_empty(reg) || !changed)) {
        vreg_entries.push_back({it->second, arena.add(TRI->getRegClassName(RC))});
      }
    }
  }
  std::sort(vreg_entries.begin(), vreg_entries.end(),
            [](const VRegEntry &a, const VRegEntry &b) {
              return a.mir_id < b.mir_id;
            });

  // 2) Export Frame Objects
  std::vector<PyLLVMFrameObject> frame_objs;
  const int fi_begin = MFI.getObjectIndexBegin();
  const int fi_end = MFI.getObjectIndexEnd();
  for (int fi = fi_begin; fi < fi_end; ++fi) {
    PyLLVMFrameObject fo{};
    auto fit = mapping.llvm_fi_to_mir_fi.find(fi);
    fo.frame_index = (fit != mapping.llvm_fi_to_mir_fi.end()) ? fit->second : fi;
    fo.is_dead = MFI.isDeadObjectIndex(fi) ? 1u : 0u;
    fo.size = fo.is_dead ? -1 : static_cast<int64_t>(MFI.getObjectSize(fi));
    fo.align = static_cast<uint32_t>(MFI.getObjectAlign(fi).value());
    fo.is_spill_slot = MFI.isSpillSlotObjectIndex(fi) ? 1u : 0u;
    fo.stack_offset = MFI.getObjectOffset(fi);
    fo.has_stack_offset = 1u;
    frame_objs.push_back(fo);
  }

  // 3) Assign deterministic MBB IDs (use LLVM MBB.getNumber() after RenumberBlocks,
  //    otherwise preserve original IDs and assign sequential IDs to split blocks)
  llvm::DenseMap<const MachineBasicBlock *, uint32_t> mbb_ids;
  if (use_llvm_mbb_numbers) {
    for (const MachineBasicBlock &MBB : MF) {
      mbb_ids[&MBB] = static_cast<uint32_t>(MBB.getNumber());
    }
  } else {
    mbb_ids = mapping.mbb_to_id;
    uint32_t next_mbb_id = 0;
    for (const auto &kv : mbb_ids) {
      if (kv.second >= next_mbb_id) next_mbb_id = kv.second + 1;
    }
    for (const MachineBasicBlock &MBB : MF) {
      if (mbb_ids.find(&MBB) == mbb_ids.end()) {
        mbb_ids[&MBB] = next_mbb_id++;
      }
    }
  }

  // 4) Export blocks, successors, liveins, instructions, and operands
  struct OpTmp {
    uint32_t kind;
    uint32_t flags;
    int64_t  val;
    int32_t  tied_to;
    size_t   name_off;   // SIZE_MAX for NULL
    size_t   subreg_off; // SIZE_MAX for NULL
  };
  struct InstrTmp {
    int32_t  orig_index;
    size_t   opcode_off;
    uint32_t op_offset;
    uint32_t num_operands;
    uint32_t num_defs;
    uint32_t mem_addrspace;
    uint32_t mem_flags;
    uint32_t mi_flags;
    int32_t  mem_stack_fi;
    uint32_t mem_size;
    uint32_t mem_align;
    int64_t  mem_offset;
  };
  constexpr size_t kNullOff = static_cast<size_t>(-1);

  std::vector<OpTmp> ops_tmp;
  std::vector<InstrTmp> instrs_tmp;
  std::vector<PyLLVMExportBlock> blocks_tmp;
  std::vector<uint32_t> succs_tmp;
  std::vector<uint32_t> succ_probs_tmp;
  std::vector<size_t> liveins_tmp;
  std::vector<uint32_t> preds_tmp;
  std::vector<size_t> block_ir_offs;

  for (const MachineBasicBlock &MBB : MF) {
    PyLLVMExportBlock eb{};
    eb.mbb_id = mbb_ids[&MBB];
    auto orig_mit = mapping.mbb_to_id.find(&MBB);
    eb.orig_mbb_id = (orig_mit != mapping.mbb_to_id.end())
                         ? static_cast<int32_t>(orig_mit->second)
                         : -1;
    eb.instr_offset = static_cast<uint32_t>(instrs_tmp.size());
    eb.succ_offset = static_cast<uint32_t>(succs_tmp.size());
    eb.livein_offset = static_cast<uint32_t>(liveins_tmp.size());
    eb.pred_offset = static_cast<uint32_t>(preds_tmp.size());
    const BasicBlock *IRBB = MBB.getBasicBlock();
    if (IRBB && !IRBB->getName().empty()) {
      block_ir_offs.push_back(arena.add(IRBB->getName().str()));
    } else {
      block_ir_offs.push_back(kNullOff);
    }

    for (auto PI = MBB.pred_begin(), PE = MBB.pred_end(); PI != PE; ++PI) {
      auto pit = mbb_ids.find(*PI);
      if (pit != mbb_ids.end()) {
        preds_tmp.push_back(pit->second);
      }
    }
    eb.num_preds = static_cast<uint32_t>(preds_tmp.size()) - eb.pred_offset;

    for (auto SI = MBB.succ_begin(), SE = MBB.succ_end(); SI != SE; ++SI) {
      auto sit = mbb_ids.find(*SI);
      if (sit != mbb_ids.end()) {
        succs_tmp.push_back(sit->second);
        BranchProbability BP = MBB.getSuccProbability(SI);
        succ_probs_tmp.push_back(BP.isUnknown() ? 0u : BP.getNumerator());
      }
    }
    for (const auto &LI : MBB.liveins()) {
      std::string pname = TRI->getPhysRegName(LI.PhysReg);
      if (!pname.empty()) {
        if (!LI.LaneMask.all()) {
          char lbuf[32];
          std::snprintf(lbuf, sizeof(lbuf), ":0x%016llX",
                        static_cast<unsigned long long>(LI.LaneMask.getAsInteger()));
          pname += lbuf;
        }
        liveins_tmp.push_back(arena.add(pname));
      }
    }

    for (auto IT = MBB.instr_begin(), E = MBB.instr_end(); IT != E; ++IT) {
      const MachineInstr &MI = *IT;
      if (MI.isBundle()) continue;
      InstrTmp itmp{};
      auto oit = mapping.mi_to_orig_idx.find(&MI);
      itmp.orig_index = (oit != mapping.mi_to_orig_idx.end())
                            ? static_cast<int32_t>(oit->second)
                            : -1;
      itmp.opcode_off = arena.add(TII->getOpcodeName(MI.getOpcode()));
      itmp.op_offset = static_cast<uint32_t>(ops_tmp.size());
      itmp.num_defs = MI.getDesc().getNumDefs();
      itmp.mem_addrspace = 0xFFFFFFFFu;
      itmp.mem_flags = 0u;
      itmp.mem_stack_fi = -1;
      itmp.mem_size = 0u;
      itmp.mem_align = 0u;
      itmp.mem_offset = 0;
      uint32_t mf_bits = MI.getFlags();
      if (MI.isBundledWithPred()) mf_bits |= (1u << 30);
      if (MI.isBundledWithSucc()) mf_bits |= (1u << 31);
      itmp.mi_flags = mf_bits;

      if (!MI.memoperands_empty()) {
        const MachineMemOperand *MMO = *MI.memoperands_begin();
        itmp.mem_addrspace = MMO->getAddrSpace();
        if (MMO->isLoad())      itmp.mem_flags |= 1u;
        if (MMO->isStore())     itmp.mem_flags |= 2u;
        if (MMO->isVolatile())  itmp.mem_flags |= 4u;
        if (MMO->isInvariant()) itmp.mem_flags |= 8u;
        if (const auto *FSPSV =
                llvm::dyn_cast_or_null<llvm::FixedStackPseudoSourceValue>(
                    MMO->getPseudoValue())) {
          itmp.mem_stack_fi = FSPSV->getFrameIndex();
        }
        if (MMO->getSize() != llvm::MemoryLocation::UnknownSize) {
          itmp.mem_size = static_cast<uint32_t>(MMO->getSize());
        }
        itmp.mem_align = static_cast<uint32_t>(MMO->getAlign().value());
        itmp.mem_offset = MMO->getOffset();
      }

      const unsigned nops = MI.getNumOperands();
      for (unsigned oi = 0; oi < nops; ++oi) {
        const MachineOperand &MO = MI.getOperand(oi);
        OpTmp ot{};
        ot.tied_to = -1;
        ot.name_off = kNullOff;
        ot.subreg_off = kNullOff;

        if (MO.isReg()) {
          Register r = MO.getReg();
          ot.flags = fromLLVMOperandFlags(MO);
          if (MO.getSubReg() != 0) {
            const char *sname = TRI->getSubRegName(MO.getSubReg());
            if (sname && sname[0] != '\0') {
              ot.subreg_off = arena.add(sname);
            }
          }
          if (MO.isUse() && MO.isTied()) {
            ot.tied_to = static_cast<int32_t>(MI.findTiedOperandIdx(oi));
          } else if (MI.getOpcode() == TargetOpcode::INSERT_SUBREG && oi == 1 && MO.isUse()) {
            ot.tied_to = 0;
          }
          if (r.isVirtual()) {
            ot.kind = PYLLVM_OP_VREG;
            auto vit = llvm_to_mir.find(r);
            if (vit == llvm_to_mir.end()) {
              uint32_t nid = next_vid++;
              llvm_to_mir[r] = nid;
              const TargetRegisterClass *RC = MRI.getRegClassOrNull(r);
              vreg_entries.push_back({nid, arena.add(RC ? TRI->getRegClassName(RC) : "gpregs")});
              ot.val = nid;
            } else {
              ot.val = vit->second;
            }
          } else {
            ot.kind = PYLLVM_OP_PHYSREG;
            ot.val = 0;
            std::string pname = TRI->getPhysRegName(r.asMCReg());
            ot.name_off = arena.add(pname);
          }
        } else if (MO.isImm()) {
          unsigned mi_op = MI.getOpcode();
          bool is_subreg_imm =
              ((mi_op == TargetOpcode::REG_SEQUENCE ||
                llvm::StringRef(TII->getOpcodeName(mi_op)).startswith("IMM_SEQUENCE_")) &&
               oi >= 2 && (oi % 2) == 0) ||
              (mi_op == TargetOpcode::INSERT_SUBREG && oi == 3) ||
              (mi_op == TargetOpcode::EXTRACT_SUBREG && oi == 2) ||
              (mi_op == TargetOpcode::SUBREG_TO_REG && oi == 3);
          if (is_subreg_imm) {
            const char *srname = TRI->getSubRegName(static_cast<unsigned>(MO.getImm()));
            if (srname && srname[0] != '\0') {
              ot.kind = PYLLVM_OP_RAW;
              ot.name_off = arena.add(std::string("%subreg.") + srname);
            } else {
              ot.kind = PYLLVM_OP_IMM;
              ot.val = MO.getImm();
            }
          } else {
            ot.kind = PYLLVM_OP_IMM;
            ot.val = MO.getImm();
          }
        } else if (MO.isMBB()) {
          ot.kind = PYLLVM_OP_MBB;
          auto mit = mbb_ids.find(MO.getMBB());
          ot.val = (mit != mbb_ids.end()) ? static_cast<int64_t>(mit->second) : 0;
        } else if (MO.isFI()) {
          ot.kind = PYLLVM_OP_FI;
          int llvm_fi = MO.getIndex();
          auto fit = mapping.llvm_fi_to_mir_fi.find(llvm_fi);
          ot.val = (fit != mapping.llvm_fi_to_mir_fi.end()) ? fit->second : llvm_fi;
        } else if (MO.isSymbol()) {
          ot.kind = PYLLVM_OP_RAW;
          ot.name_off = arena.add(MO.getSymbolName());
        } else if (MO.isTargetIndex()) {
          ot.kind = PYLLVM_OP_RAW;
          int idx = MO.getIndex();
          if (idx >= 0 && static_cast<size_t>(idx) < mapping.raw_texts.size()) {
            ot.name_off = arena.add(mapping.raw_texts[idx]);
          } else {
            ot.name_off = arena.add("");
          }
        } else {
          ot.kind = PYLLVM_OP_RAW;
          ot.name_off = arena.add("");
        }
        ops_tmp.push_back(ot);
      }

      itmp.num_operands = static_cast<uint32_t>(ops_tmp.size()) - itmp.op_offset;
      instrs_tmp.push_back(itmp);
    }

    eb.num_instrs = static_cast<uint32_t>(instrs_tmp.size()) - eb.instr_offset;
    eb.num_succs = static_cast<uint32_t>(succs_tmp.size()) - eb.succ_offset;
    eb.num_liveins = static_cast<uint32_t>(liveins_tmp.size()) - eb.livein_offset;
    blocks_tmp.push_back(eb);
  }

  // 5) Materialize flat C arrays with single contiguous string_arena
  out.string_arena = static_cast<char *>(std::malloc(arena.buf.size()));
  out.num_frame_objects = static_cast<uint32_t>(frame_objs.size());
  out.num_vregs = static_cast<uint32_t>(vreg_entries.size());
  out.num_operands = static_cast<uint32_t>(ops_tmp.size());
  out.num_instrs = static_cast<uint32_t>(instrs_tmp.size());
  out.num_blocks = static_cast<uint32_t>(blocks_tmp.size());
  out.num_succs = static_cast<uint32_t>(succs_tmp.size());
  out.num_liveins = static_cast<uint32_t>(liveins_tmp.size());
  out.num_preds = static_cast<uint32_t>(preds_tmp.size());

  out.frame_objects = static_cast<PyLLVMFrameObject *>(
      std::calloc(std::max<size_t>(frame_objs.size(), 1), sizeof(PyLLVMFrameObject)));
  out.vregs = static_cast<PyLLVMVRegDecl *>(
      std::calloc(std::max<size_t>(vreg_entries.size(), 1), sizeof(PyLLVMVRegDecl)));
  out.operands = static_cast<PyLLVMExportOperand *>(
      std::calloc(std::max<size_t>(ops_tmp.size(), 1), sizeof(PyLLVMExportOperand)));
  out.instrs = static_cast<PyLLVMExportInstr *>(
      std::calloc(std::max<size_t>(instrs_tmp.size(), 1), sizeof(PyLLVMExportInstr)));
  out.blocks = static_cast<PyLLVMExportBlock *>(
      std::calloc(std::max<size_t>(blocks_tmp.size(), 1), sizeof(PyLLVMExportBlock)));
  out.succs = static_cast<uint32_t *>(
      std::calloc(std::max<size_t>(succs_tmp.size(), 1), sizeof(uint32_t)));
  out.succ_probs = static_cast<uint32_t *>(
      std::calloc(std::max<size_t>(succ_probs_tmp.size(), 1), sizeof(uint32_t)));
  out.liveins = static_cast<const char **>(
      std::calloc(std::max<size_t>(liveins_tmp.size(), 1), sizeof(const char *)));
  out.preds = static_cast<uint32_t *>(
      std::calloc(std::max<size_t>(preds_tmp.size(), 1), sizeof(uint32_t)));

  if (!out.string_arena || !out.frame_objects || !out.vregs || !out.operands ||
      !out.instrs || !out.blocks || !out.succs || !out.succ_probs || !out.liveins || !out.preds) {
    pyllvm_free_mir_result(&out);
    err_msg = "Out of memory allocating PyLLVMMIRResult";
    return PYLLVM_ERR_INTERNAL;
  }

  std::memcpy(out.string_arena, arena.buf.data(), arena.buf.size());
  auto strPtr = [&](size_t off) -> const char * {
    return (off == kNullOff) ? nullptr : (out.string_arena + off);
  };

  for (size_t i = 0; i < frame_objs.size(); ++i) {
    out.frame_objects[i] = frame_objs[i];
  }
  for (size_t i = 0; i < vreg_entries.size(); ++i) {
    out.vregs[i].mir_vreg_id = vreg_entries[i].mir_id;
    out.vregs[i].reg_class = strPtr(vreg_entries[i].rc_off);
  }
  for (size_t i = 0; i < ops_tmp.size(); ++i) {
    out.operands[i].kind = ops_tmp[i].kind;
    out.operands[i].flags = ops_tmp[i].flags;
    out.operands[i].val = ops_tmp[i].val;
    out.operands[i].tied_to = ops_tmp[i].tied_to;
    out.operands[i].name = strPtr(ops_tmp[i].name_off);
    out.operands[i].subreg = strPtr(ops_tmp[i].subreg_off);
  }
  for (size_t i = 0; i < instrs_tmp.size(); ++i) {
    out.instrs[i].orig_index = instrs_tmp[i].orig_index;
    out.instrs[i].opcode = strPtr(instrs_tmp[i].opcode_off);
    out.instrs[i].op_offset = instrs_tmp[i].op_offset;
    out.instrs[i].num_operands = instrs_tmp[i].num_operands;
    out.instrs[i].num_defs = instrs_tmp[i].num_defs;
    out.instrs[i].mem_addrspace = instrs_tmp[i].mem_addrspace;
    out.instrs[i].mem_flags = instrs_tmp[i].mem_flags;
    out.instrs[i].mi_flags = instrs_tmp[i].mi_flags;
    out.instrs[i].mem_stack_fi = instrs_tmp[i].mem_stack_fi;
    out.instrs[i].mem_size = instrs_tmp[i].mem_size;
    out.instrs[i].mem_align = instrs_tmp[i].mem_align;
    out.instrs[i].mem_offset = instrs_tmp[i].mem_offset;
  }
  for (size_t i = 0; i < blocks_tmp.size(); ++i) {
    out.blocks[i] = blocks_tmp[i];
    out.blocks[i].ir_block = (block_ir_offs[i] != kNullOff) ? strPtr(block_ir_offs[i]) : nullptr;
  }
  if (!preds_tmp.empty()) {
    std::memcpy(out.preds, preds_tmp.data(), preds_tmp.size() * sizeof(uint32_t));
  }
  for (size_t i = 0; i < succs_tmp.size(); ++i) {
    out.succs[i] = succs_tmp[i];
    out.succ_probs[i] = succ_probs_tmp[i];
  }
  for (size_t i = 0; i < liveins_tmp.size(); ++i) {
    out.liveins[i] = strPtr(liveins_tmp[i]);
  }

  return PYLLVM_OK;
}

}  // namespace pyllvm
