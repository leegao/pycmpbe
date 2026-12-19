"""Bidirectional adapter between mir_ir.MachineFunction and pyllvm C ABI."""

from __future__ import annotations

import ctypes
import re
from dataclasses import dataclass
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
)
from mali_r54p3_cmpbe.pyllvm.ffi import (
    C_PyLLVMBlock,
    C_PyLLVMFunction,
    C_PyLLVMInstr,
    C_PyLLVMOpcodeDesc,
    C_PyLLVMOperand,
    C_PyLLVMSchedResult,
    C_PyLLVMVRegDecl,
    PYLLVM_MOF_DEAD,
    PYLLVM_MOF_DEF,
    PYLLVM_MOF_EARLY_CLOBBER,
    PYLLVM_MOF_IMPLICIT,
    PYLLVM_MOF_IMPLICIT_DEF,
    PYLLVM_MOF_KILL,
    PYLLVM_MOF_RENAMABLE,
    PYLLVM_MOF_UNDEF,
    PYLLVM_OPF_BARRIER,
    PYLLVM_OPF_BRANCH,
    PYLLVM_OPF_CHECK_EARLY,
    PYLLVM_OPF_CONVERGENT,
    PYLLVM_OPF_DISCARD,
    PYLLVM_OPF_IS_COPY,
    PYLLVM_OPF_IS_IMPLICIT_DEF,
    PYLLVM_OPF_IS_KILL,
    PYLLVM_OPF_IS_MSG_PASS,
    PYLLVM_OPF_IS_PHI,
    PYLLVM_OPF_IS_REG_SEQ,
    PYLLVM_OPF_IS_TEX_OR_LD,
    PYLLVM_OPF_MAY_LOAD,
    PYLLVM_OPF_MAY_STORE,
    PYLLVM_OPF_RETURN,
    PYLLVM_OPF_SIDE_EFFECTS,
    PYLLVM_OPF_TERMINATOR,
    PYLLVM_OPF_TEX_EARLY,
    PYLLVM_OP_IMM,
    PYLLVM_OP_MBB,
    PYLLVM_OP_PHYSREG,
    PYLLVM_OP_RAW,
    PYLLVM_OP_VREG,
)

_RE_ADDRSPACE = re.compile(r"addrspace\s+(\d+)")
_RE_MBB_ID = re.compile(r"%bb\.(\d+)")

_CHECK_EARLY_PREFIXES = ("DISCARD", "FAU_STORE")
_TEX_EARLY_OPCODES = frozenset({
    "ATEST", "ATEST_XXHX", "PSEUDO_ATEST", "PSEUDO_ATEST_XHX", "ZS_EMIT",
})
_TERMINATOR_PREFIXES = ("BRANCH", "JUMP", "C_EOS", "END_SHADER", "RET")
_BARRIER_OPCODES = frozenset({
    "BARRIER", "MEM_BARRIER", "VARYING_MODE_UPDATE", "C_EOS", "END_SHADER",
})


def _classify_opcode(opcode: str, num_defs: int) -> tuple[int, int]:
    """Return (PyLLVMOpcodeFlags, latency_cycles) for a Valhall MIR opcode."""
    flags = 0
    lat = 1

    if opcode == "COPY":
        flags |= PYLLVM_OPF_IS_COPY
        return flags, 1
    if opcode == "PHI":
        flags |= PYLLVM_OPF_IS_PHI
        return flags, 0
    if opcode == "IMPLICIT_DEF":
        flags |= PYLLVM_OPF_IS_IMPLICIT_DEF
        return flags, 0
    if opcode == "KILL":
        flags |= PYLLVM_OPF_IS_KILL
        return flags, 0
    if opcode == "REG_SEQUENCE":
        flags |= PYLLVM_OPF_IS_REG_SEQ
        return flags, 1

    if any(opcode.startswith(p) for p in _TERMINATOR_PREFIXES):
        flags |= PYLLVM_OPF_TERMINATOR
        if opcode.startswith(("BRANCH", "JUMP")):
            flags |= PYLLVM_OPF_BRANCH
        else:
            flags |= PYLLVM_OPF_RETURN
    if opcode in _BARRIER_OPCODES or "BARRIER" in opcode:
        flags |= PYLLVM_OPF_BARRIER | PYLLVM_OPF_SIDE_EFFECTS
    if opcode.startswith("DISCARD"):
        flags |= PYLLVM_OPF_DISCARD | PYLLVM_OPF_CHECK_EARLY | PYLLVM_OPF_SIDE_EFFECTS
    if opcode.startswith(_CHECK_EARLY_PREFIXES):
        flags |= PYLLVM_OPF_CHECK_EARLY | PYLLVM_OPF_SIDE_EFFECTS
    if opcode in _TEX_EARLY_OPCODES:
        flags |= PYLLVM_OPF_TEX_EARLY | PYLLVM_OPF_SIDE_EFFECTS

    if any(k in opcode for k in ("TEX_", "TEXEL", "LOAD", "LD_", "LD_VAR", "LD_TILE", "LD_BUFFER", "LD_ATTR")):
        flags |= PYLLVM_OPF_MAY_LOAD | PYLLVM_OPF_IS_TEX_OR_LD
        lat = 10 if "TEX" in opcode else 4
    if any(k in opcode for k in ("STORE", "ST_", "ST_TILE", "ST_CVT", "ATOMIC", "BLEND", "ZS_EMIT")):
        flags |= PYLLVM_OPF_MAY_STORE | PYLLVM_OPF_SIDE_EFFECTS
        lat = 4
    if opcode.startswith(("LEA_", "VARYING_", "ATEST")):
        flags |= PYLLVM_OPF_IS_MSG_PASS
        if lat < 4:
            lat = 4
    if any(k in opcode for k in ("DIV", "RCP", "RSQ", "SQRT", "SIN", "COS", "EXP", "LOG", "POW")):
        lat = max(lat, 4)

    return flags, lat


def _pack_operand_flags(op: MachineOperand) -> int:
    f = 0
    if op.is_def:
        f |= PYLLVM_MOF_DEF
    if op.is_implicit:
        f |= PYLLVM_MOF_IMPLICIT
    if op.is_kill:
        f |= PYLLVM_MOF_KILL
    if op.is_dead:
        f |= PYLLVM_MOF_DEAD
    if op.is_undef:
        f |= PYLLVM_MOF_UNDEF
    if op.is_early_clobber:
        f |= PYLLVM_MOF_EARLY_CLOBBER
    if op.is_renamable:
        f |= PYLLVM_MOF_RENAMABLE
    if op.is_implicit_def:
        f |= PYLLVM_MOF_IMPLICIT_DEF
    return f


def _extract_mem_info(mi: MachineInstr) -> tuple[int, int]:
    """Return (addrspace_or_0xFFFFFFFF, mem_flags) from mi.mem_operands."""
    if not mi.mem_operands:
        return 0xFFFFFFFF, 0
    as_val = 0xFFFFFFFF
    mf = 0
    for txt in mi.mem_operands:
        if "load" in txt:
            mf |= 1
        if "store" in txt:
            mf |= 2
        if "volatile" in txt:
            mf |= 4
        if "invariant" in txt:
            mf |= 8
        m = _RE_ADDRSPACE.search(txt)
        if m:
            as_val = int(m.group(1))
    return as_val, mf


def _detect_shader_stage(mf: MachineFunction) -> int:
    name = (mf.name or "").lower()
    if "frag" in name or "fs" in name:
        return 2
    if "vert" in name or "vs" in name:
        return 1
    if "comp" in name or "cs" in name:
        return 3
    # Inspect opcodes for fragment-only instructions
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode.startswith(("LD_VAR", "ATEST", "BLEND", "DISCARD", "ZS_EMIT")):
                return 2
    return 0


@dataclass
class EncodedMIR:
    """Holds ctypes arrays alive for the duration of a single C FFI call."""

    c_func: C_PyLLVMFunction
    # Keep backing arrays and bytes alive so ctypes pointers stay valid
    _keepalive: list
    # Map orig_index -> (block_idx, instr_idx_in_block, MachineInstr)
    orig_to_instr: dict[int, MachineInstr]
    # Flat list of (MachineOperand) parallel to c_func.operands[]
    flat_operands: list[MachineOperand]


def encode_machine_function(
    mf: MachineFunction,
    *,
    rp_limit: int = 128,
    enable_tex_sched: bool = False,
    enable_tex_early: bool = False,
) -> EncodedMIR:
    """Serialize a Python mir_ir.MachineFunction into C_PyLLVMFunction."""
    keepalive: list = []

    def cstr(s: Optional[str]) -> Optional[bytes]:
        if s is None:
            return None
        b = s.encode("utf-8")
        keepalive.append(b)
        return b

    # 1) Collect all virtual registers (from vreg_classes + any operand references)
    vreg_rc: dict[int, str] = dict(mf.vreg_classes)
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.defs + mi.uses:
                if op.kind == "vreg" and op.vreg is not None:
                    if op.vreg not in vreg_rc:
                        vreg_rc[op.vreg] = op.reg_class or "gpregs"

    sorted_vregs = sorted(vreg_rc.items())
    vreg_arr = (C_PyLLVMVRegDecl * max(len(sorted_vregs), 1))()
    for i, (vid, rc) in enumerate(sorted_vregs):
        vreg_arr[i] = C_PyLLVMVRegDecl(mir_vreg_id=vid, reg_class=cstr(rc))
    keepalive.append(vreg_arr)

    # 2) Intern unique (opcode, num_explicit_defs) pairs
    opcode_key_to_idx: dict[tuple[str, int], int] = {}
    opcode_specs: list[tuple[str, int, int, int]] = []

    flat_operands_py: list[MachineOperand] = []
    flat_operands_c: list[C_PyLLVMOperand] = []
    flat_instrs_c: list[C_PyLLVMInstr] = []
    flat_blocks_c: list[C_PyLLVMBlock] = []
    flat_succs: list[int] = []
    flat_liveins: list[bytes] = []
    orig_to_instr: dict[int, MachineInstr] = {}

    next_orig_idx = 0
    for bb in mf.blocks:
        instr_off = len(flat_instrs_c)
        succ_off = len(flat_succs)
        livein_off = len(flat_liveins)

        for succ_id in bb.successors:
            if isinstance(succ_id, int):
                flat_succs.append(succ_id)
            else:
                m = _RE_MBB_ID.search(str(succ_id))
                if m:
                    flat_succs.append(int(m.group(1)))

        for li in bb.liveins:
            # liveins entries look like "$r0" or "$r0:gpregs"
            reg_name = li.split(":", 1)[0].strip()
            if reg_name:
                flat_liveins.append(cstr(reg_name))

        for mi in bb.instrs:
            explicit_defs = sum(1 for d in mi.defs if not d.is_implicit and not d.is_implicit_def)
            key = (mi.opcode, explicit_defs)
            op_idx = opcode_key_to_idx.get(key)
            if op_idx is None:
                op_idx = len(opcode_specs)
                opcode_key_to_idx[key] = op_idx
                op_flags, lat = _classify_opcode(mi.opcode, explicit_defs)
                opcode_specs.append((mi.opcode, explicit_defs, op_flags, lat))

            op_off = len(flat_operands_c)
            all_ops = mi.defs + mi.uses
            for op in all_ops:
                flat_operands_py.append(op)
                if op.kind == "vreg" and op.vreg is not None:
                    c_op = C_PyLLVMOperand(
                        kind=PYLLVM_OP_VREG,
                        flags=_pack_operand_flags(op),
                        val=int(op.vreg),
                        name=None,
                        subreg=cstr(op.subreg) if op.subreg else None,
                    )
                elif op.kind == "physreg":
                    c_op = C_PyLLVMOperand(
                        kind=PYLLVM_OP_PHYSREG,
                        flags=_pack_operand_flags(op),
                        val=0,
                        name=cstr(op.text),
                        subreg=cstr(op.subreg) if op.subreg else None,
                    )
                elif op.kind == "imm" and op.imm is not None:
                    c_op = C_PyLLVMOperand(
                        kind=PYLLVM_OP_IMM,
                        flags=0,
                        val=int(op.imm),
                        name=None,
                        subreg=None,
                    )
                elif op.kind == "mbb":
                    m = _RE_MBB_ID.search(op.text)
                    mbb_val = int(m.group(1)) if m else 0
                    c_op = C_PyLLVMOperand(
                        kind=PYLLVM_OP_MBB,
                        flags=0,
                        val=mbb_val,
                        name=None,
                        subreg=None,
                    )
                else:
                    c_op = C_PyLLVMOperand(
                        kind=PYLLVM_OP_RAW,
                        flags=0,
                        val=0,
                        name=cstr(op.text),
                        subreg=None,
                    )
                flat_operands_c.append(c_op)

            as_val, mem_flags = _extract_mem_info(mi)
            orig_id = next_orig_idx
            next_orig_idx += 1
            orig_to_instr[orig_id] = mi
            flat_instrs_c.append(
                C_PyLLVMInstr(
                    orig_index=orig_id,
                    opcode_idx=op_idx,
                    op_offset=op_off,
                    num_operands=len(all_ops),
                    mem_addrspace=as_val,
                    mem_flags=mem_flags,
                )
            )

        flat_blocks_c.append(
            C_PyLLVMBlock(
                mbb_id=bb.mbb_id,
                instr_offset=instr_off,
                num_instrs=len(bb.instrs),
                succ_offset=succ_off,
                num_succs=len(bb.successors),
                livein_offset=livein_off,
                num_liveins=len(flat_liveins) - livein_off,
            )
        )

    opcodes_arr = (C_PyLLVMOpcodeDesc * max(len(opcode_specs), 1))()
    for i, (name, ndefs, flags, lat) in enumerate(opcode_specs):
        opcodes_arr[i] = C_PyLLVMOpcodeDesc(
            name=cstr(name), num_defs=ndefs, flags=flags, latency=lat
        )

    operands_arr = (C_PyLLVMOperand * max(len(flat_operands_c), 1))(*flat_operands_c)
    instrs_arr = (C_PyLLVMInstr * max(len(flat_instrs_c), 1))(*flat_instrs_c)
    blocks_arr = (C_PyLLVMBlock * max(len(flat_blocks_c), 1))(*flat_blocks_c)
    succs_arr = (ctypes.c_uint32 * max(len(flat_succs), 1))(*flat_succs)
    liveins_arr = (ctypes.c_char_p * max(len(flat_liveins), 1))(*flat_liveins)

    keepalive.extend([opcodes_arr, operands_arr, instrs_arr, blocks_arr, succs_arr, liveins_arr])

    c_fn = C_PyLLVMFunction(
        name=cstr(mf.name or "shader"),
        shader_stage=_detect_shader_stage(mf),
        rp_limit=rp_limit,
        enable_tex_sched=1 if enable_tex_sched else 0,
        enable_tex_early=1 if enable_tex_early else 0,
        opcodes=opcodes_arr,
        num_opcodes=len(opcode_specs),
        vregs=vreg_arr,
        num_vregs=len(sorted_vregs),
        operands=operands_arr,
        num_operands=len(flat_operands_c),
        instrs=instrs_arr,
        num_instrs=len(flat_instrs_c),
        blocks=blocks_arr,
        num_blocks=len(flat_blocks_c),
        succs=succs_arr,
        num_succs=len(flat_succs),
        liveins=liveins_arr,
        num_liveins=len(flat_liveins),
    )

    return EncodedMIR(
        c_func=c_fn,
        _keepalive=keepalive,
        orig_to_instr=orig_to_instr,
        flat_operands=flat_operands_py,
    )


def apply_sched_result(
    mf: MachineFunction,
    encoded: EncodedMIR,
    res: C_PyLLVMSchedResult,
    *,
    update_flags: bool = True,
) -> tuple[bool, list[int]]:
    """Apply scheduled instruction order and updated operand flags to ``mf``.

    Returns ``(changed, per_block_max_gp16_pressure)``.
    """
    changed = False
    block_rp: list[int] = []

    if res.num_blocks != len(mf.blocks):
        raise RuntimeError(
            f"Block count mismatch: input={len(mf.blocks)}, output={res.num_blocks}"
        )

    for bi in range(res.num_blocks):
        bres = res.blocks[bi]
        bb: MachineBasicBlock = mf.blocks[bi]
        block_rp.append(int(bres.max_gp16_pressure))

        new_instrs: list[MachineInstr] = []
        for k in range(bres.num_instrs):
            orig_id = int(res.ordered_orig_indices[bres.instr_offset + k])
            new_instrs.append(encoded.orig_to_instr[orig_id])

        if len(new_instrs) != len(bb.instrs):
            raise RuntimeError(
                f"Instruction count mismatch in bb.{bb.mbb_id}: "
                f"input={len(bb.instrs)}, output={len(new_instrs)}"
            )
        if any(a is not b for a, b in zip(bb.instrs, new_instrs)):
            changed = True
            bb.instrs = new_instrs

    if update_flags and res.num_operands == len(encoded.flat_operands):
        for oi, op in enumerate(encoded.flat_operands):
            if op.kind not in ("vreg", "physreg"):
                continue
            new_f = int(res.updated_op_flags[oi])
            new_undef = bool(new_f & PYLLVM_MOF_UNDEF)
            new_dead = bool(new_f & PYLLVM_MOF_DEAD)
            if op.is_def and op.subreg and op.is_undef != new_undef:
                op.is_undef = new_undef
                changed = True
            if op.is_def and op.is_dead != new_dead:
                op.is_dead = new_dead
                changed = True

    return changed, block_rp
