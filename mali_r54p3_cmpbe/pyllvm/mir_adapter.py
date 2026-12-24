"""Bidirectional adapter between mir_ir.MachineFunction and pyllvm C ABI."""

from __future__ import annotations

import ctypes
import re
from dataclasses import dataclass
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    FrameObject,
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
)
from mali_r54p3_cmpbe.pyllvm.ffi import (
    C_PyLLVMBlock,
    C_PyLLVMFrameObject,
    C_PyLLVMFunction,
    C_PyLLVMInstr,
    C_PyLLVMMIRResult,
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
    PYLLVM_OPF_BASE_LOAD,
    PYLLVM_OPF_CHECK_EARLY,
    PYLLVM_OPF_DISCARD,
    PYLLVM_OPF_IS_COPY,
    PYLLVM_OPF_IS_EXTRACT_SUBREG,
    PYLLVM_OPF_TIED_USE1_TO_DEF0,
    PYLLVM_OPF_IS_IMPLICIT_DEF,
    PYLLVM_OPF_IS_INSERT_SUBREG,
    PYLLVM_OPF_IS_KILL,
    PYLLVM_OPF_IS_MSG_PASS,
    PYLLVM_OPF_IS_PHI,
    PYLLVM_OPF_IS_REG_SEQ,
    PYLLVM_OPF_IS_SUBREG_TO_REG,
    PYLLVM_OPF_IS_TEX_OR_LD,
    PYLLVM_OPF_LOAD_I128,
    PYLLVM_OPF_TEX_EARLY,
    PYLLVM_OPF_TEX_SINGLE,
    PYLLVM_OP_FI,
    PYLLVM_OP_IMM,
    PYLLVM_OP_MBB,
    PYLLVM_OP_PHYSREG,
    PYLLVM_OP_RAW,
    PYLLVM_OP_VREG,
)
from mali_r54p3_cmpbe.pyllvm.valhall_mcid import VALHALL_MCID_FLAGS

_RE_ADDRSPACE = re.compile(r"addrspace\s+(\d+)")
_RE_TBAA = re.compile(r"!tbaa\s+!(\d+)")
_RE_ALIAS_SCOPE = re.compile(r"!alias\.scope\s+!(\d+)")
_RE_NOALIAS = re.compile(r"!noalias\s+!(\d+)")
_RE_MEM_SIZE = re.compile(r"\(s(\d+)\)")
_RE_STACK_OFF = re.compile(r"%(?:fixed-)?stack\.\d+\s*([+-])\s*(\d+)")
_RE_MBB_ID = re.compile(r"%bb\.(\d+)")
_RE_SUCC_PROB = re.compile(r"\(0x([0-9a-fA-F]+)\)")
_RE_STACK_FI = re.compile(r"^%stack\.(-?\d+)$")
_RE_TIED_VREG = re.compile(
    r"^(?:(killed|undef|early-clobber|dead|implicit|implicit-def)\s+)*"
    r"%(\d+)(?:\.([A-Za-z0-9_]+))?(?::([A-Za-z0-9_]+))?\(tied-def (\d+)\)$"
)
_RE_TIED_PHYS = re.compile(
    r"^(?:(killed|undef|early-clobber|dead|implicit|implicit-def|renamable)\s+)*"
    r"(\$[A-Za-z0-9_]+)\(tied-def (\d+)\)$"
)

# Exact checkEarly (0x1fa05d0) opcodes decoded from ValhallInsts (0x300fd18) & getBaseOpcode (0x4a4bb8):
# Always early: DISCARD_* (base 0x28), FAU_STORE_* (base 0x3c).
# Early when EnableTexEarly = !TexSchedEnabled: PSEUDO_ATEST/XHX (op 0xfa/0xfb), ATEST/XXHX (base 0x8), ZS_EMIT (base 0x107).
_CHECK_EARLY_ALWAYS_PREFIXES = ("DISCARD_", "FAU_STORE_")
_TEX_EARLY_OPCODES = frozenset({
    "ATEST", "ATEST_XXHX", "PSEUDO_ATEST", "PSEUDO_ATEST_XHX", "ZS_EMIT",
})

# Message-passing opcodes in Valhall (ValhallInstrInfo::getMsgPassInstrInfo < 0x11)
_MSG_PASS_PREFIXES = (
    "LD_ATTR", "LD_VAR", "LD_TILE", "LD_CVT", "ST_CVT",
    "TEX_", "LEA_TEX", "LOAD_", "STORE_", "LD_BUFFER", "ST_BUFFER",
    "LD_G_BUFFER", "ST_G_BUFFER", "LD_G_", "ST_G_", "LD_L_", "ST_L_",
    "LD_S_", "ST_S_", "ATOM_", "BLEND_", "ATEST", "PSEUDO_ATEST",
    "ZS_EMIT", "BARRIER", "IMAGE_", "LEA_IMAGE",
)


def _classify_opcode(opcode: str, num_defs: int) -> tuple[int, int]:
    """Return (PyLLVMOpcodeFlags, base_latency) grounded in libGLES_mali.so ValhallInsts."""
    # Transient LLVM target-independent opcodes (latency 0)
    if opcode == "COPY":
        return PYLLVM_OPF_IS_COPY, 0
    if opcode == "PHI":
        return PYLLVM_OPF_IS_PHI, 0
    if opcode == "IMPLICIT_DEF":
        return PYLLVM_OPF_IS_IMPLICIT_DEF, 0
    if opcode == "KILL":
        return PYLLVM_OPF_IS_KILL, 0
    if opcode == "REG_SEQUENCE":
        return PYLLVM_OPF_IS_REG_SEQ, 0
    if opcode == "SUBREG_TO_REG":
        return PYLLVM_OPF_IS_SUBREG_TO_REG, 0
    if opcode == "INSERT_SUBREG":
        return PYLLVM_OPF_IS_INSERT_SUBREG, 0
    if opcode == "EXTRACT_SUBREG":
        return PYLLVM_OPF_IS_EXTRACT_SUBREG, 0

    # Exact MCInstrDesc::Flags extracted from libGLES_mali.so ValhallInsts @ 0x300fd18.
    # Opcodes absent from VALHALL_MCID_FLAGS have MCID flags == 0 in libGLES_mali.so.
    flags = VALHALL_MCID_FLAGS.get(opcode, 0)

    # Valhall MCSchedModel @ 0x302ff50 has NumSchedClasses == 0 and LoadLatency == 1:
    # all non-transient instructions have base latency 1; ValhallPreRASchedulingStrategy::initialize
    # (0x1f9e1c0) overrides outgoing SDep latencies to 5 for TEX_SINGLE* and non-fragment LOAD_*.
    lat = 1

    if opcode.startswith(("DISCARD", "ATEST", "PSEUDO_ATEST")) or opcode == "ZS_EMIT":
        flags |= PYLLVM_OPF_DISCARD
    if opcode.startswith(_CHECK_EARLY_ALWAYS_PREFIXES):
        flags |= PYLLVM_OPF_CHECK_EARLY
    if opcode in _TEX_EARLY_OPCODES:
        flags |= PYLLVM_OPF_TEX_EARLY

    if opcode.startswith("TEX_SINGLE"):
        flags |= PYLLVM_OPF_TEX_SINGLE
    if opcode.startswith("LOAD_"):
        flags |= PYLLVM_OPF_BASE_LOAD
    if opcode == "LOAD_i128":
        flags |= PYLLVM_OPF_LOAD_I128
    if opcode.startswith(("TEX_", "LD_VAR_", "LOAD_", "LD_ATTR_")):
        flags |= PYLLVM_OPF_IS_TEX_OR_LD
    if not opcode.startswith(("LD_UBO", "LD_FAU", "LD_SHADER")) and opcode.startswith(_MSG_PASS_PREFIXES):
        flags |= PYLLVM_OPF_IS_MSG_PASS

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


def _extract_mem_info(mi: MachineInstr) -> tuple[int, int, int, int, int, int, int]:
    """Return (addrspace_or_0xFFFFFFFF, mem_flags, tbaa_id, alias_scope_id, noalias_id, mem_size, mem_offset)."""
    if not mi.mem_operands:
        return 0xFFFFFFFF, 0, 0, 0, 0, 0, 0
    as_val = 0xFFFFFFFF
    mf = 0
    tbaa_id = 0
    alias_scope_id = 0
    noalias_id = 0
    mem_size = 0
    mem_offset = 0
    items = [mi.mem_operands] if isinstance(mi.mem_operands, str) else mi.mem_operands
    for txt in items:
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
        elif "Dependency" in txt and as_val == 0xFFFFFFFF:
            # Valhall Dependency PseudoSourceValue (ATEST/DISCARD/BLEND/ZS_EMIT).
            as_val = 999
        mt = _RE_TBAA.search(txt)
        if mt:
            tbaa_id = int(mt.group(1)) + 1
        ms = _RE_ALIAS_SCOPE.search(txt)
        if ms:
            alias_scope_id = int(ms.group(1)) + 1
        mn = _RE_NOALIAS.search(txt)
        if mn:
            noalias_id = int(mn.group(1)) + 1
        msz = _RE_MEM_SIZE.search(txt)
        if msz and mem_size == 0:
            bits = int(msz.group(1))
            if bits > 0:
                mem_size = (bits + 7) // 8
        moff = _RE_STACK_OFF.search(txt)
        if moff:
            sign = -1 if moff.group(1) == "-" else 1
            mem_offset = sign * int(moff.group(2))
    return as_val, mf, tbaa_id, alias_scope_id, noalias_id, mem_size, mem_offset


def _detect_shader_stage(mf: MachineFunction) -> int:
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode.startswith((
                "BLEND_FRAG_TERM", "LD_VAR_", "ATEST", "PSEUDO_ATEST",
                "DISCARD_", "ZS_EMIT", "VARYING_MODE_UPDATE",
            )):
                return 2
            for u in mi.uses:
                if u.text in ("$sample", "$blenddescriptor0", "$atestdatumw0", "$hiddenreg"):
                    return 2
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode.startswith(("LD_ATTR_", "LEA_ATTR_", "ST_CVT_CO_")):
                return 1
    name = (mf.name or "").lower()
    if "frag" in name or "fs" in name:
        return 2
    if "vert" in name or "vs" in name:
        return 1
    if "comp" in name or "cs" in name:
        return 3
    return 0


@dataclass
class EncodedMIR:
    """Holds ctypes arrays alive for the duration of a single C FFI call."""

    c_func: C_PyLLVMFunction
    _keepalive: list
    orig_to_instr: dict[int, MachineInstr]
    flat_operands: list[MachineOperand]
    orig_blocks_by_id: dict[int, MachineBasicBlock]
    orig_frame_objects_by_fi: dict[int, FrameObject]


def encode_machine_function(
    mf: MachineFunction,
    *,
    rp_limit: int = 0,
    enable_tex_sched: bool = False,
    enable_tex_early: bool = False,
    verify: bool = False,
    pei_stack_size: int = 0,
) -> EncodedMIR:
    """Serialize a Python mir_ir.MachineFunction into C_PyLLVMFunction (ABI v2)."""
    keepalive: list = []

    def cstr(s: Optional[str]) -> Optional[bytes]:
        if s is None:
            return None
        b = s.encode("utf-8")
        keepalive.append(b)
        return b

    # 0) Frame objects
    orig_fo_by_fi: dict[int, FrameObject] = {}
    fo_list_c: list[C_PyLLVMFrameObject] = []
    for fo in mf.frame_objects:
        orig_fo_by_fi[fo.index] = fo
        loc = (fo.location or "").strip()
        has_off = 0
        stk_off = 0
        if loc == "[SP]":
            has_off = 1
            stk_off = 0
        elif loc.startswith("[SP") and loc.endswith("]"):
            inner = loc[3:-1].strip()
            try:
                stk_off = int(inner)
                has_off = 1
            except ValueError:
                pass
        fo_list_c.append(
            C_PyLLVMFrameObject(
                frame_index=int(fo.index),
                size=int(fo.size),
                align=int(fo.align) if fo.align else 4,
                is_spill_slot=1 if fo.is_spill_slot else 0,
                is_dead=1 if fo.size < 0 else 0,
                stack_offset=stk_off,
                has_stack_offset=has_off,
            )
        )
    fo_arr = (C_PyLLVMFrameObject * max(len(fo_list_c), 1))(*fo_list_c)
    keepalive.append(fo_arr)

    # 1) Collect all virtual registers (from vreg_classes + any operand references)
    vreg_rc: dict[int, str] = dict(mf.vreg_classes)
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.defs + mi.uses:
                if op.kind == "vreg" and op.vreg is not None:
                    if op.vreg not in vreg_rc:
                        vreg_rc[op.vreg] = op.reg_class or "gpregs"
                elif op.kind == "raw" and op.text:
                    mt = _RE_TIED_VREG.match(op.text.strip())
                    if mt:
                        vid = int(mt.group(2))
                        if vid not in vreg_rc:
                            vreg_rc[vid] = mt.group(4) or "gpregs"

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
    flat_succ_probs: list[int] = []
    flat_liveins: list[bytes] = []
    orig_to_instr: dict[int, MachineInstr] = {}
    orig_blocks_by_id: dict[int, MachineBasicBlock] = {bb.mbb_id: bb for bb in mf.blocks}

    valid_mbb_ids = set(orig_blocks_by_id.keys())
    next_orig_idx = 0
    for bb in mf.blocks:
        instr_off = len(flat_instrs_c)
        succ_off = len(flat_succs)
        livein_off = len(flat_liveins)

        seen_succs: set[int] = set()
        for succ_id in bb.successors:
            sid = None
            prob = 0
            hit_comment = False
            if isinstance(succ_id, int):
                sid = succ_id
            else:
                raw_s = str(succ_id)
                if ";" in raw_s:
                    raw_s = raw_s.split(";", 1)[0]
                    hit_comment = True
                m = _RE_MBB_ID.search(raw_s)
                if m:
                    sid = int(m.group(1))
                    mp = _RE_SUCC_PROB.search(raw_s)
                    if mp:
                        prob = int(mp.group(1), 16)
            if sid is not None and sid in valid_mbb_ids and sid not in seen_succs:
                seen_succs.add(sid)
                flat_succs.append(sid)
                flat_succ_probs.append(prob)
            if hit_comment:
                break

        for li in bb.liveins:
            li_clean = li.strip()
            if li_clean:
                flat_liveins.append(cstr(li_clean))

        for mi in bb.instrs:
            explicit_defs = sum(1 for d in mi.defs if not d.is_implicit and not d.is_implicit_def)
            all_ops_peek = mi.defs + mi.uses
            has_tied1_0 = (
                explicit_defs >= 1
                and len(all_ops_peek) >= 2
                and (
                    getattr(all_ops_peek[1], "tied_def", -1) == 0
                    or (
                        bool(all_ops_peek[1].text)
                        and "(tied-def 0)" in all_ops_peek[1].text
                    )
                )
            )
            key = (mi.opcode, explicit_defs, has_tied1_0)
            op_idx = opcode_key_to_idx.get(key)
            if op_idx is None:
                op_idx = len(opcode_specs)
                opcode_key_to_idx[key] = op_idx
                op_flags, lat = _classify_opcode(mi.opcode, explicit_defs)
                if has_tied1_0:
                    op_flags |= PYLLVM_OPF_TIED_USE1_TO_DEF0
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
                        tied_to=-1,
                        use_seq=int(op.use_seq),
                        name=None,
                        subreg=cstr(op.subreg) if op.subreg else None,
                    )
                elif op.kind == "physreg":
                    phys_name = op.text
                    tied_to = -1
                    if phys_name and "(tied-def " in phys_name:
                        mp = _RE_TIED_PHYS.match(phys_name.strip())
                        if mp:
                            phys_name = mp.group(2)
                            tied_to = int(mp.group(3))
                    c_op = C_PyLLVMOperand(
                        kind=PYLLVM_OP_PHYSREG,
                        flags=_pack_operand_flags(op),
                        val=0,
                        tied_to=tied_to,
                        name=cstr(phys_name),
                        subreg=cstr(op.subreg) if op.subreg else None,
                    )
                elif op.kind == "imm" and op.imm is not None:
                    iv = int(op.imm)
                    if (op.text and op.text.startswith("i128 ")) or iv > 0x7FFFFFFFFFFFFFFF or iv < -0x8000000000000000:
                        raw_i128 = op.text if (op.text and op.text.startswith("i128 ")) else f"i128 {iv}"
                        c_op = C_PyLLVMOperand(
                            kind=PYLLVM_OP_RAW,
                            flags=0,
                            val=0,
                            tied_to=-1,
                            name=cstr(raw_i128),
                            subreg=None,
                        )
                    else:
                        c_op = C_PyLLVMOperand(
                            kind=PYLLVM_OP_IMM,
                            flags=0,
                            val=iv,
                            tied_to=-1,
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
                        tied_to=-1,
                        name=None,
                        subreg=None,
                    )
                else:
                    stripped = op.text.strip() if op.text else ""
                    mt_v = _RE_TIED_VREG.match(stripped) if stripped else None
                    mt_p = _RE_TIED_PHYS.match(stripped) if (stripped and not mt_v) else None
                    mt_fi = _RE_STACK_FI.match(stripped) if (stripped and not mt_v and not mt_p) else None
                    if mt_v:
                        flags = _pack_operand_flags(op)
                        if "killed " in stripped:
                            flags |= PYLLVM_MOF_KILL
                        if "undef " in stripped:
                            flags |= PYLLVM_MOF_UNDEF
                        c_op = C_PyLLVMOperand(
                            kind=PYLLVM_OP_VREG,
                            flags=flags,
                            val=int(mt_v.group(2)),
                            tied_to=int(mt_v.group(5)),
                            use_seq=int(op.use_seq),
                            name=None,
                            subreg=cstr(mt_v.group(3)) if mt_v.group(3) else None,
                        )
                    elif mt_p:
                        flags = _pack_operand_flags(op)
                        if "killed " in stripped:
                            flags |= PYLLVM_MOF_KILL
                        if "undef " in stripped:
                            flags |= PYLLVM_MOF_UNDEF
                        if "renamable " in stripped:
                            flags |= PYLLVM_MOF_RENAMABLE
                        c_op = C_PyLLVMOperand(
                            kind=PYLLVM_OP_PHYSREG,
                            flags=flags,
                            val=0,
                            tied_to=int(mt_p.group(3)),
                            name=cstr(mt_p.group(2)),
                            subreg=None,
                        )
                    elif mt_fi:
                        c_op = C_PyLLVMOperand(
                            kind=PYLLVM_OP_FI,
                            flags=0,
                            val=int(mt_fi.group(1)),
                            tied_to=-1,
                            name=None,
                            subreg=None,
                        )
                    else:
                        c_op = C_PyLLVMOperand(
                            kind=PYLLVM_OP_RAW,
                            flags=0,
                            val=0,
                            tied_to=-1,
                            name=cstr(op.text),
                            subreg=None,
                        )
                flat_operands_c.append(c_op)

            as_val, mem_flags, tbaa_id, scope_id, noalias_id, mem_size, mem_offset = _extract_mem_info(mi)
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
                    mem_tbaa_id=tbaa_id,
                    mem_alias_scope_id=scope_id,
                    mem_noalias_id=noalias_id,
                    mi_flags=_pack_mi_flags(mi.flags),
                    mem_size=mem_size,
                    mem_offset=mem_offset,
                )
            )

        flat_blocks_c.append(
            C_PyLLVMBlock(
                mbb_id=bb.mbb_id,
                instr_offset=instr_off,
                num_instrs=len(bb.instrs),
                succ_offset=succ_off,
                num_succs=len(flat_succs) - succ_off,
                livein_offset=livein_off,
                num_liveins=len(flat_liveins) - livein_off,
                ir_block=cstr(bb.ir_block) if bb.ir_block else None,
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
    # Build topological edge_order (2 * num_succs: bi, si pairs) honoring both
    # each block's successor order and each target block's `; predecessors:` order.
    edge_order_flat: list[int] = []
    if flat_succs:
        import heapq as _heapq
        _edge_nodes: list[tuple[int, int, int, int]] = []
        _edge_by_pair: dict[tuple[int, int], int] = {}
        for _bi, _cblk in enumerate(flat_blocks_c):
            _src_id = int(_cblk.mbb_id)
            _off = int(_cblk.succ_offset)
            for _si in range(int(_cblk.num_succs)):
                _dst_id = int(flat_succs[_off + _si])
                _eid = len(_edge_nodes)
                _edge_nodes.append((_bi, _si, _src_id, _dst_id))
                _edge_by_pair[(_src_id, _dst_id)] = _eid
        _n_edges = len(_edge_nodes)
        _adj: list[list[int]] = [[] for _ in range(_n_edges)]
        _indeg = [0] * _n_edges
        for _bi, _cblk in enumerate(flat_blocks_c):
            _off = int(_cblk.succ_offset)
            _ns = int(_cblk.num_succs)
            for _si in range(_ns - 1):
                _u = _off + _si
                _v = _off + _si + 1
                _adj[_u].append(_v)
                _indeg[_v] += 1
        for _bb in mf.blocks:
            _pred_eids: list[int] = []
            for _pstr in _bb.predecessors:
                _pm = _RE_MBB_ID.search(_pstr)
                if _pm:
                    _pid = int(_pm.group(1))
                    _peid = _edge_by_pair.get((_pid, _bb.mbb_id))
                    if _peid is not None and _peid not in _pred_eids:
                        _pred_eids.append(_peid)
            for _k in range(len(_pred_eids) - 1):
                _u = _pred_eids[_k]
                _v = _pred_eids[_k + 1]
                _adj[_u].append(_v)
                _indeg[_v] += 1
        _heap = [_i for _i in range(_n_edges) if _indeg[_i] == 0]
        _heapq.heapify(_heap)
        _ordered: list[int] = []
        while _heap:
            _u = _heapq.heappop(_heap)
            _ordered.append(_u)
            for _v in _adj[_u]:
                _indeg[_v] -= 1
                if _indeg[_v] == 0:
                    _heapq.heappush(_heap, _v)
        if len(_ordered) == _n_edges:
            for _eid in _ordered:
                _bi, _si, _, _ = _edge_nodes[_eid]
                edge_order_flat.extend((_bi, _si))
    edge_order_arr = (
        (ctypes.c_uint32 * len(edge_order_flat))(*edge_order_flat)
        if edge_order_flat
        else ctypes.POINTER(ctypes.c_uint32)()
    )
    keepalive.append(edge_order_arr)
    succ_probs_arr = (ctypes.c_uint32 * max(len(flat_succ_probs), 1))(*flat_succ_probs)
    liveins_arr = (ctypes.c_char_p * max(len(flat_liveins), 1))(*flat_liveins)

    keepalive.extend([opcodes_arr, operands_arr, instrs_arr, blocks_arr, succs_arr, succ_probs_arr, liveins_arr])

    c_fn = C_PyLLVMFunction(
        name=cstr(mf.name or "shader"),
        shader_stage=_detect_shader_stage(mf),
        rp_limit=rp_limit,
        enable_tex_sched=1 if enable_tex_sched else 0,
        enable_tex_early=1 if enable_tex_early else 0,
        verify=1 if verify else 0,
        next_vreg_id=int(mf.next_vreg or 0),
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
        succ_probs=succ_probs_arr,
        liveins=liveins_arr,
        num_liveins=len(flat_liveins),
        frame_objects=fo_arr,
        num_frame_objects=len(fo_list_c),
        pei_stack_size=int(pei_stack_size),
        edge_order=edge_order_arr,
    )

    return EncodedMIR(
        c_func=c_fn,
        _keepalive=keepalive,
        orig_to_instr=orig_to_instr,
        flat_operands=flat_operands_py,
        orig_blocks_by_id=orig_blocks_by_id,
        orig_frame_objects_by_fi=orig_fo_by_fi,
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


def _decode_cstr(ptr: Optional[bytes]) -> str:
    if not ptr:
        return ""
    return ptr.decode("utf-8")



_LLVM_MI_FLAG_BITS = (
    ("nnan", 1 << 4),        # FmNoNans
    ("ninf", 1 << 5),        # FmNoInfs
    ("nsz", 1 << 6),         # FmNsz
    ("arcp", 1 << 7),        # FmArcp
    ("contract", 1 << 8),    # FmContract
    ("afn", 1 << 9),         # FmAfn
    ("reassoc", 1 << 10),    # FmReassoc
    ("nuw", 1 << 11),        # NoUWrap
    ("nsw", 1 << 12),        # NoSWrap
    ("exact", 1 << 13),      # IsExact
    ("nofpexcept", 1 << 14), # NoFPExcept
    ("nomerge", 1 << 15),    # NoMerge
)
_LLVM_MI_FLAG_BY_NAME = dict(_LLVM_MI_FLAG_BITS)


def _pack_mi_flags(flags: list[str]) -> int:
    bits = 0
    for f in flags:
        bits |= _LLVM_MI_FLAG_BY_NAME.get(f, 0)
    return bits


def _unpack_mi_flags(bits: int) -> list[str]:
    if not bits:
        return []
    return [name for name, mask in _LLVM_MI_FLAG_BITS if bits & mask]


_SPILL_OP_BYTES = {
    "LOAD_HXX_i16": 2, "STORE_HXX_i16": 2,
    "LOAD_i16": 2, "STORE_i16": 2,
    "LOAD_i32": 4, "STORE_i32": 4,
    "LOAD_i64": 8, "STORE_i64": 8,
    "LOAD_i96": 12, "STORE_i96": 12,
    "LOAD_i128": 16, "STORE_i128": 16,
    "PSEUDO_LOAD_i160": 20, "PSEUDO_STORE_i160": 20,
    "PSEUDO_LOAD_i192": 24, "PSEUDO_STORE_i192": 24,
    "PSEUDO_LOAD_i224": 28, "PSEUDO_STORE_i224": 28,
    "PSEUDO_LOAD_i256": 32, "PSEUDO_STORE_i256": 32,
}


def _synthesize_stack_mmo(
    opcode: str,
    mem_flags: int,
    stack_fi: int | None,
    fo_by_fi: dict[int, FrameObject],
    stack_offset: int = 0,
    size_bytes_override: int = 0,
    align_bytes_override: int = 0,
) -> str:
    """Reconstruct LLVM MIR MachineMemOperand text for spill/reload ops targeting %stack.K."""
    if stack_fi is None:
        return ""
    is_store = bool(mem_flags & 2) or opcode.startswith(("STORE_i", "PSEUDO_STORE_i"))
    is_load = bool(mem_flags & 1) or opcode.startswith(("LOAD_i", "PSEUDO_LOAD_i"))
    if not (is_store or is_load):
        return ""
    fo = fo_by_fi.get(stack_fi)
    op_bytes = _SPILL_OP_BYTES.get(opcode, 0)
    if size_bytes_override > 0:
        size_bytes = size_bytes_override
        align_bytes = (
            align_bytes_override
            if align_bytes_override > 0
            else (16 if size_bytes >= 12 else size_bytes)
        )
    elif op_bytes > 0:
        # StackSlotColoring may merge a smaller spill (e.g. STORE_i32) into a
        # larger colored slot (%stack.K of size 16) while preserving the
        # original spill MMO size and alignment (16B->2, 32B->4, 64B->8, 96B/128B->16).
        size_bytes = op_bytes
        align_bytes = (
            align_bytes_override
            if align_bytes_override > 0
            else (16 if op_bytes >= 12 else op_bytes)
        )
    else:
        size_bytes = fo.size if (fo is not None and fo.size > 0) else 0
        if size_bytes <= 0:
            return ""
        align_bytes = (
            align_bytes_override
            if align_bytes_override > 0
            else (fo.align if (fo is not None and fo.align > 0) else size_bytes)
        )
    if is_store:
        verb, prep = "store", "into"
    else:
        verb, prep = "load", "from"
    align_suffix = f", align {align_bytes}" if align_bytes != size_bytes else ""
    off_suffix = f" + {stack_offset}" if stack_offset else ""
    return f"({verb} (s{size_bytes * 8}) {prep} %stack.{stack_fi}{off_suffix}{align_suffix})"


def decode_machine_function(
    mf_template: MachineFunction,
    encoded: EncodedMIR,
    res: C_PyLLVMMIRResult,
    *,
    sort_liveins: bool = True,
) -> MachineFunction:
    """Rebuild a full Python ``mir_ir.MachineFunction`` from ABI v2 ``C_PyLLVMMIRResult``.

    Preserves instruction metadata (``flags``, ``mem_operands``) via ``orig_index``
    for instructions that survived unchanged, while cleanly materializing newly
    synthesized instructions, virtual registers, frame objects, and CFG edges.
    """
    vreg_classes: dict[int, str] = {}
    for i in range(res.num_vregs):
        vd = res.vregs[i]
        vreg_classes[int(vd.mir_vreg_id)] = _decode_cstr(vd.reg_class)

    frame_objects: list[FrameObject] = []
    for i in range(res.num_frame_objects):
        cfo = res.frame_objects[i]
        fi = int(cfo.frame_index)
        orig_fo = encoded.orig_frame_objects_by_fi.get(fi)
        if cfo.has_stack_offset and not cfo.is_dead:
            off = int(cfo.stack_offset)
            if off == 0:
                loc = "[SP]"
            elif off > 0:
                loc = f"[SP+{off}]"
            else:
                loc = f"[SP{off}]"
        else:
            loc = orig_fo.location if orig_fo else "[SP]"
        frame_objects.append(
            FrameObject(
                index=fi,
                size=-1 if cfo.is_dead else int(cfo.size),
                align=int(cfo.align) if cfo.align else 4,
                location=loc,
                is_spill_slot=bool(cfo.is_spill_slot),
            )
        )

    fo_by_fi: dict[int, FrameObject] = {fo.index: fo for fo in frame_objects}

    # Build old->new MBB ID map for passes that call MF.RenumberBlocks()
    old_to_new_mbb: dict[int, int] = {}
    for bi in range(res.num_blocks):
        cb = res.blocks[bi]
        if int(cb.orig_mbb_id) >= 0:
            old_to_new_mbb[int(cb.orig_mbb_id)] = int(cb.mbb_id)

    blocks: list[MachineBasicBlock] = []
    for bi in range(res.num_blocks):
        cb = res.blocks[bi]
        mbb_id = int(cb.mbb_id)
        orig_id = int(cb.orig_mbb_id)
        orig_bb = encoded.orig_blocks_by_id.get(orig_id if orig_id >= 0 else mbb_id)

        exported_succ_ids = [
            int(res.succs[cb.succ_offset + si]) for si in range(cb.num_succs)
        ]
        # Preserve original successor probability annotations when CFG edge list is unchanged
        # (mapping through old_to_new_mbb if blocks were renumbered).
        orig_succ_ids: list[int] = []
        if orig_bb is not None:
            seen_os: set[int] = set()
            for raw_s in orig_bb.successors:
                s_str = str(raw_s)
                hit_c = ";" in s_str
                if hit_c:
                    s_str = s_str.split(";", 1)[0]
                m_os = _RE_MBB_ID.search(s_str)
                if m_os:
                    osid = int(m_os.group(1))
                    if osid not in seen_os:
                        seen_os.add(osid)
                        orig_succ_ids.append(osid)
                if hit_c:
                    break
        mapped_orig_succ_ids = [old_to_new_mbb.get(sid, sid) for sid in orig_succ_ids]
        if orig_bb is not None and exported_succ_ids == mapped_orig_succ_ids:
            if old_to_new_mbb and any(old_to_new_mbb.get(sid, sid) != sid for sid in orig_succ_ids):
                def _remap_bb(m):
                    oid = int(m.group(1))
                    return f"%bb.{old_to_new_mbb.get(oid, oid)}"
                succs = [_RE_MBB_ID.sub(_remap_bb, str(raw_s)) for raw_s in orig_bb.successors]
            else:
                succs = list(orig_bb.successors)
        else:
            exported_probs = [
                int(res.succ_probs[cb.succ_offset + si]) if res.succ_probs else 0
                for si in range(cb.num_succs)
            ]
            if exported_succ_ids and any(p != 0 for p in exported_probs):
                entries = [
                    f"%bb.{sid}(0x{prob:08x})"
                    for sid, prob in zip(exported_succ_ids, exported_probs)
                ]
                pcts = [
                    f"%bb.{sid}({prob / 0x80000000 * 100.0:.2f}%)"
                    for sid, prob in zip(exported_succ_ids, exported_probs)
                ]
                entries[-1] = f"{entries[-1]}; {', '.join(pcts)}"
                succs = entries
            else:
                succs = [f"%bb.{sid}" for sid in exported_succ_ids]
        # Preserve original livein lane-mask annotations where register name matches
        orig_livein_map: dict[str, str] = {}
        if orig_bb is not None:
            for li_txt in orig_bb.liveins:
                rname = li_txt.split(":", 1)[0].strip()
                if rname:
                    orig_livein_map[rname] = li_txt
        liveins: list[str] = []
        for li in range(cb.num_liveins):
            rname = _decode_cstr(res.liveins[cb.livein_offset + li])
            if ":" in rname:
                liveins.append(rname)
            else:
                liveins.append(rname)
        if sort_liveins and len(liveins) > 1 and res.num_vregs == 0:
            def _livein_sort_key(tok: str) -> tuple[str, int, str]:
                base = tok.split(":", 1)[0].strip()
                m = re.match(r"^\$([a-zA-Z]+)(\d+)(.*)$", base)
                if m:
                    return (m.group(1), int(m.group(2)), m.group(3))
                return (base, 0, "")
            liveins.sort(key=_livein_sort_key)

        instrs: list[MachineInstr] = []
        for ii in range(cb.num_instrs):
            ci = res.instrs[cb.instr_offset + ii]
            opcode = _decode_cstr(ci.opcode)
            orig_mi = encoded.orig_to_instr.get(int(ci.orig_index)) if ci.orig_index >= 0 else None

            defs: list[MachineOperand] = []
            uses: list[MachineOperand] = []
            stack_fi: int | None = None
            for oi in range(ci.num_operands):
                co = res.operands[ci.op_offset + oi]
                flags = int(co.flags)
                is_def = bool(flags & PYLLVM_MOF_DEF)
                is_implicit = bool(flags & PYLLVM_MOF_IMPLICIT)
                is_kill = bool(flags & PYLLVM_MOF_KILL)
                is_dead = bool(flags & PYLLVM_MOF_DEAD)
                is_undef = bool(flags & PYLLVM_MOF_UNDEF)
                is_ec = bool(flags & PYLLVM_MOF_EARLY_CLOBBER)
                is_renamable = bool(flags & PYLLVM_MOF_RENAMABLE)
                is_imp_def = bool(flags & PYLLVM_MOF_IMPLICIT_DEF) or (is_implicit and is_def)
                subreg = _decode_cstr(co.subreg)
                tied_to = int(co.tied_to)

                if co.kind == PYLLVM_OP_VREG:
                    vid = int(co.val)
                    rc = vreg_classes.get(vid, "gpregs")
                    if tied_to >= 0:
                        # Reconstruct mir_ir tied-def raw operand format verbatim
                        pfx = []
                        if is_kill:
                            pfx.append("killed")
                        if is_undef:
                            pfx.append("undef")
                        reg_s = f"%{vid}"
                        if subreg:
                            reg_s += f".{subreg}"
                        if rc:
                            reg_s += f":{rc}"
                        txt = " ".join(pfx + [f"{reg_s}(tied-def {tied_to})"])
                        mop = MachineOperand(
                            kind="raw",
                            text=txt,
                            vreg=vid,
                            reg_class=rc,
                            subreg=subreg,
                            is_def=False,
                            is_kill=is_kill,
                            is_undef=is_undef,
                        )
                    else:
                        mop = MachineOperand(
                            kind="vreg",
                            vreg=vid,
                            reg_class=rc,
                            subreg=subreg,
                            is_def=is_def,
                            is_kill=is_kill,
                            is_dead=is_dead,
                            is_undef=is_undef,
                            is_early_clobber=is_ec,
                            is_implicit=is_implicit,
                            is_implicit_def=is_imp_def,
                            is_renamable=is_renamable,
                        )
                elif co.kind == PYLLVM_OP_PHYSREG:
                    pname = _decode_cstr(co.name)
                    if tied_to >= 0:
                        pfx = []
                        if is_kill:
                            pfx.append("killed")
                        if is_undef:
                            pfx.append("undef")
                        if is_renamable:
                            pfx.append("renamable")
                        txt = " ".join(pfx + [f"{pname}(tied-def {tied_to})"])
                        mop = MachineOperand(
                            kind="raw",
                            text=txt,
                            is_def=False,
                            is_kill=is_kill,
                            is_undef=is_undef,
                            is_renamable=is_renamable,
                        )
                    else:
                        mop = MachineOperand(
                            kind="physreg",
                            text=pname,
                            subreg=subreg,
                            is_def=is_def,
                            is_kill=is_kill,
                            is_dead=is_dead,
                            is_undef=is_undef,
                            is_early_clobber=is_ec,
                            is_implicit=is_implicit,
                            is_implicit_def=is_imp_def,
                            is_renamable=is_renamable,
                        )
                elif co.kind == PYLLVM_OP_IMM:
                    imm_val = int(co.val)
                    mop = MachineOperand(kind="imm", text=str(imm_val), imm=imm_val)
                elif co.kind == PYLLVM_OP_MBB:
                    mop = MachineOperand(kind="mbb", text=f"%bb.{int(co.val)}")
                elif co.kind == PYLLVM_OP_FI:
                    stack_fi = int(co.val)
                    mop = MachineOperand(kind="raw", text=f"%stack.{stack_fi}")
                else:
                    raw_txt = _decode_cstr(co.name)
                    if raw_txt.startswith("%subreg."):
                        mop = MachineOperand(
                            kind="subreg",
                            text=raw_txt,
                            subreg=raw_txt[len("%subreg."):],
                        )
                    else:
                        mop = MachineOperand(kind="raw", text=raw_txt)

                # Explicit defs go to defs[]; implicit defs and all uses go to uses[]
                # (matching mir_ir.parse_mir convention: defs are LHS of '=', uses are RHS).
                if is_def and not is_implicit and not is_imp_def:
                    defs.append(mop)
                else:
                    uses.append(mop)

            instrs.append(
                MachineInstr(
                    opcode=opcode,
                    defs=defs,
                    uses=uses,
                    flags=(([f for f in orig_mi.flags if f not in _LLVM_MI_FLAG_BY_NAME] if (orig_mi is not None and orig_mi.opcode == opcode) else []) + _unpack_mi_flags(int(ci.mi_flags))),
                    mem_operands=(
                        _synthesize_stack_mmo(
                            opcode,
                            int(ci.mem_flags),
                            stack_fi if stack_fi is not None else (int(ci.mem_stack_fi) if int(ci.mem_stack_fi) >= 0 else None),
                            fo_by_fi,
                            stack_offset=(
                                int(ci.mem_offset)
                                if (stack_fi is None and int(ci.mem_stack_fi) >= 0)
                                else (
                                    int(uses[2].imm)
                                    if (opcode.startswith("LOAD_i") and len(uses) >= 3 and uses[2].kind == "imm" and uses[2].imm is not None)
                                    else (
                                        int(uses[4].imm)
                                        if (opcode.startswith("STORE_i") and len(uses) >= 5 and uses[4].kind == "imm" and uses[4].imm is not None)
                                        else 0
                                    )
                                )
                            ),
                            size_bytes_override=int(ci.mem_size) if (stack_fi is None and int(ci.mem_stack_fi) >= 0) else 0,
                            align_bytes_override=int(ci.mem_align) if (stack_fi is None and int(ci.mem_stack_fi) >= 0) else 0,
                        )
                        if (
                            (stack_fi is not None or int(ci.mem_stack_fi) >= 0)
                            and opcode in _SPILL_OP_BYTES
                            and (
                                orig_mi is None
                                or orig_mi.opcode != opcode
                                or not orig_mi.mem_operands
                                or (stack_fi is not None and "%stack." in orig_mi.mem_operands and f"%stack.{stack_fi}" not in orig_mi.mem_operands)
                                or (stack_fi is not None and opcode.startswith("LOAD_i") and len(uses) >= 3 and uses[2].kind == "imm" and uses[2].imm and f"+ {uses[2].imm}" not in orig_mi.mem_operands)
                                or (stack_fi is not None and opcode.startswith("STORE_i") and len(uses) >= 5 and uses[4].kind == "imm" and uses[4].imm and f"+ {uses[4].imm}" not in orig_mi.mem_operands)
                            )
                        )
                        else (
                            orig_mi.mem_operands
                            if (
                                orig_mi is not None
                                and opcode not in ("IMPLICIT_DEF", "COPY", "KILL", "PHI")
                                and (orig_mi.opcode == opcode or int(ci.mem_flags) != 0)
                            )
                            else ""
                        )
                    ),
                    bundled_with_pred=bool(int(ci.mi_flags) & (1 << 30)),
                    bundled_with_succ=bool(int(ci.mi_flags) & (1 << 31)),
                )
            )

        exported_preds = [
            f"%bb.{int(res.preds[int(cb.pred_offset) + pi])}"
            for pi in range(int(cb.num_preds))
        ]
        exported_ir_block = _decode_cstr(cb.ir_block) if cb.ir_block else ""
        blocks.append(
            MachineBasicBlock(
                mbb_id=mbb_id,
                ir_block=exported_ir_block or (orig_bb.ir_block if orig_bb is not None else ""),
                header_extra=orig_bb.header_extra if orig_bb is not None else "",
                predecessors=exported_preds,
                liveins=liveins,
                instrs=instrs,
                successors=succs,
            )
        )

    # Recompute predecessors from successors cleanly when CFG exists
    pred_map: dict[int, list[str]] = {b.mbb_id: [] for b in blocks}
    for b in blocks:
        for s_txt in b.successors:
            m = _RE_MBB_ID.search(s_txt)
            if m:
                sid = int(m.group(1))
                if sid in pred_map:
                    p_str = f"%bb.{b.mbb_id}"
                    if p_str not in pred_map[sid]:
                        pred_map[sid].append(p_str)
    for b in blocks:
        computed = pred_map[b.mbb_id]
        comp_set = set(computed)
        if comp_set != set(b.predecessors):
            # Preserve surviving predecessor order and append newly added
            # predecessors at the end (matching LLVM's MBB::removePredecessor +
            # MBB::addPredecessor during SplitCriticalEdge).
            orig_set = set(b.predecessors)
            surviving = [p for p in b.predecessors if p in comp_set]
            added = [p for p in computed if p not in orig_set]
            b.predecessors = surviving + added

    next_vreg = max(vreg_classes.keys(), default=-1) + 1
    return MachineFunction(
        name=mf_template.name,
        properties=mf_template.properties,
        live_ins=list(mf_template.live_ins),
        frame_objects=frame_objects,
        extra_header_lines=list(mf_template.extra_header_lines),
        blocks=blocks,
        vreg_classes=vreg_classes,
        next_vreg=max(next_vreg, mf_template.next_vreg),
    )
