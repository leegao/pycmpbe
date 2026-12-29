"""Match LIR input/output SYMBOL nodes to SPIR-V OpVariable declarations.

LibGLES_mali's DummyModulePass emits !symb.sinp and !symb.sout metadata in
SPIR-V OpVariable declaration order (preserved via LIR symbol-table order),
whereas text LIR dumps only print anonymous SYMBOL.ptr32 / SYMBOL.p1.ptr32
nodes in basic-block traversal order.  This module extracts dataflow
signatures from SPIR-V Input/Output OpVariables and matches them against
post-LIR SYMBOLs so !symb.sinp / !symb.sout ordering and fixed Locations match
the oracle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct
from typing import Any, Optional

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRNode


@dataclass
class SpvIOSig:
    """Dataflow signature for one SPIR-V Input or Output OpVariable."""

    vid: int
    decl_idx: int
    storage_class: str  # "Input" or "Output"
    location: Optional[int] = None
    builtin: Optional[str] = None
    is_flat: bool = False
    is_array: bool = False
    is_f16: bool = False
    direct_fneg: bool = False
    direct_mul: bool = False
    lanes: set[int] = field(default_factory=set)
    sig_consts: set[tuple[str, int]] = field(default_factory=set)
    sig_ubo_offs: set[int] = field(default_factory=set)
    direct_ubo_offs: set[int] = field(default_factory=set)
    sig_ops: set[str] = field(default_factory=set)
    first_use_pos: int = 10**9
    feed_inputs: set[int] = field(default_factory=set)


@dataclass
class LirIOSig:
    """Dataflow signature for one LIR input or output SYMBOL node."""

    sym: LIRNode
    order_idx: int
    is_builtin_idx: bool = False
    is_front_facing: bool = False
    is_position: bool = False
    is_flat: bool = False
    is_array: bool = False
    is_f16: bool = False
    direct_fneg: bool = False
    direct_mul: bool = False
    lanes: set[int] = field(default_factory=set)
    sig_consts: set[tuple[str, int]] = field(default_factory=set)
    sig_ubo_offs: set[int] = field(default_factory=set)
    direct_ubo_offs: set[int] = field(default_factory=set)
    sig_ops: set[str] = field(default_factory=set)
    first_use_pos: int = 10**9
    first_use_bb: int = -1
    min_tex_sym_uid: int = 10**9
    feed_inputs: set[int] = field(default_factory=set)


_SPV_ARITH_CAT = {
    "OpFMul": "mul",
    "OpIMul": "mul",
    "OpVectorTimesScalar": "mul",
    "OpMatrixTimesScalar": "mul",
    "OpVectorTimesMatrix": "mul",
    "OpMatrixTimesVector": "mul",
    "OpFAdd": "add",
    "OpFSub": "add",
    "OpIAdd": "add",
    "OpISub": "add",
    "OpDot": "dot",
    "OpFOrdEqual": "cmp",
    "OpFUnordEqual": "cmp",
    "OpFOrdNotEqual": "cmp",
    "OpFUnordNotEqual": "cmp",
    "OpFOrdLessThan": "cmp",
    "OpFUnordLessThan": "cmp",
    "OpFOrdGreaterThan": "cmp",
    "OpFUnordGreaterThan": "cmp",
    "OpFOrdLessThanEqual": "cmp",
    "OpFUnordLessThanEqual": "cmp",
    "OpFOrdGreaterThanEqual": "cmp",
    "OpFUnordGreaterThanEqual": "cmp",
    "OpIEqual": "cmp",
    "OpINotEqual": "cmp",
    "OpSLessThan": "cmp",
    "OpULessThan": "cmp",
    "OpSGreaterThan": "cmp",
    "OpUGreaterThan": "cmp",
    "OpSLessThanEqual": "cmp",
    "OpULessThanEqual": "cmp",
    "OpSGreaterThanEqual": "cmp",
    "OpUGreaterThanEqual": "cmp",
}

_LIR_ARITH_CAT = {
    "FMUL": "mul",
    "op_5": "mul",
    "op_143": "mul",
    "IMUL": "mul",
    "FADD": "add",
    "FSUB": "add",
    "IADD": "add",
    "ISUB": "add",
    "FMA": "mul",
    "FCMP": "cmp",
    "ICMP": "cmp",
}

_SPV_DISTINCT_OPS = {
    "OpConvertFToS": "ftos",
    "OpConvertSToF": "stof",
    "OpConvertUToF": "utof",
    "OpConvertFToU": "ftou",
    "OpDot": "dot",
    "OpImageSampleImplicitLod": "tex",
    "OpImageSampleExplicitLod": "tex",
    "OpImageSampleDrefImplicitLod": "tex",
    "OpImageSampleDrefExplicitLod": "tex",
    "OpImageSampleProjImplicitLod": "tex",
    "OpImageSampleProjExplicitLod": "tex",
    "OpImageFetch": "tex",
    "OpImageGather": "tex",
}

_SPV_GLSL_OPS = {
    "Trunc": "trunc",
    "3": "trunc",
    "Sqrt": "sqrt",
    "31": "sqrt",
    "InverseSqrt": "rsqrt",
    "32": "rsqrt",
    "Sin": "sin",
    "13": "sin",
    "Cos": "cos",
    "14": "cos",
    "Pow": "pow",
    "26": "pow",
    "FClamp": "clamp",
    "43": "clamp",
}


def _const_bits_from_spv(ins: Any) -> Optional[int]:
    if ins.opname != "OpConstant" or len(ins.operands) < 3:
        return None
    v = ins.operands[2].value
    if isinstance(v, float):
        try:
            return struct.unpack("<I", struct.pack("<f", v))[0]
        except OverflowError:
            return None
    if isinstance(v, int):
        return v & 0xFFFFFFFF
    return None


def _const_bits_from_lir(nd: LIRNode) -> Optional[int]:
    if nd.op != "CONST" or not nd.imm_text:
        return None
    txt = nd.imm_text.strip()
    m_hex = re.search(r"0x([0-9a-fA-F]+)", txt)
    if m_hex:
        return int(m_hex.group(1), 16) & 0xFFFFFFFF
    m_int = re.match(r"^(-?\d+)$", txt)
    if m_int:
        return int(m_int.group(1)) & 0xFFFFFFFF
    return None


def extract_spirv_io_signatures(
    spv_mod: object,
    insns: list[Any],
    ubo_load_offsets: dict[int, int],
) -> dict[str, list[SpvIOSig]]:
    """Extract dataflow signatures for SPIR-V Input and Output OpVariables."""
    decs = getattr(spv_mod, "decorations", {}) or {}
    mdecs = getattr(spv_mod, "member_decorations", {}) or {}
    id_to_ins = {ins.result_id: ins for ins in insns if ins.result_id is not None}

    ptr_pointee: dict[int, int] = {}
    vec_elem: dict[int, int] = {}
    arr_elem: dict[int, int] = {}
    f16_types: set[int] = set()
    int_types: set[int] = set()
    array_types: set[int] = set()
    struct_types: dict[int, list[int]] = {}
    const_ints: dict[int, int] = {}

    for ins in insns:
        op, rid = ins.opname, ins.result_id
        if rid is None:
            continue
        if op == "OpTypeFloat" and len(ins.operands) >= 2 and ins.operands[1].value == 16:
            f16_types.add(rid)
        elif op == "OpTypeInt":
            int_types.add(rid)
        elif op == "OpTypeVector" and len(ins.operands) >= 3:
            vec_elem[rid] = ins.operands[1].value
            if ins.operands[1].value in f16_types:
                f16_types.add(rid)
            if ins.operands[1].value in int_types:
                int_types.add(rid)
        elif op in ("OpTypeArray", "OpTypeRuntimeArray") and len(ins.operands) >= 2:
            array_types.add(rid)
            arr_elem[rid] = ins.operands[1].value
        elif op == "OpTypeStruct":
            struct_types[rid] = [o.value for o in ins.operands[1:]]
        elif op == "OpTypePointer" and len(ins.operands) >= 3:
            ptr_pointee[rid] = ins.operands[2].value
        elif op == "OpConstant" and len(ins.operands) >= 3 and isinstance(ins.operands[2].value, int):
            const_ints[rid] = ins.operands[2].value

    uses: dict[int, list[tuple[int, Any]]] = {}
    for idx, ins in enumerate(insns):
        start = 1 if (ins.result_id is not None and ins.opname != "OpStore") else 0
        for opnd in ins.operands[start:]:
            if isinstance(opnd.value, int):
                uses.setdefault(opnd.value, []).append((idx, ins))

    inputs: list[SpvIOSig] = []
    outputs: list[SpvIOSig] = []
    var_to_sig: dict[int, SpvIOSig] = {}

    for ins in insns:
        if ins.opname != "OpVariable" or ins.result_id is None or len(ins.operands) < 3:
            continue
        sc = str(ins.operands[2].value)
        if sc not in ("Input", "1", "Output", "3"):
            continue
        sc_norm = "Input" if sc in ("Input", "1") else "Output"
        vid = ins.result_id
        ptee = ptr_pointee.get(ins.operands[0].value)
        vdecs = decs.get(vid, [])
        loc = None
        builtin = None
        is_flat = ptee in int_types
        for dname, dvals in vdecs:
            if dname in ("Location", 30) and dvals:
                loc = int(dvals[0])
            elif dname in ("BuiltIn", 11) and dvals:
                builtin = str(dvals[0])
            elif dname in ("Flat", 14):
                is_flat = True
        if ptee in struct_types and builtin is None:
            for midx in range(len(struct_types[ptee])):
                for dname, dvals in mdecs.get((ptee, midx), []):
                    if dname in ("BuiltIn", 11) and dvals and str(dvals[0]) in ("Position", "0"):
                        builtin = "Position"
                        break
        is_array = ptee in array_types
        base_ptee = arr_elem.get(ptee, ptee) if is_array else ptee
        is_f16 = base_ptee in f16_types
        sig = SpvIOSig(
            vid=vid,
            decl_idx=len(inputs) if sc_norm == "Input" else len(outputs),
            storage_class=sc_norm,
            location=loc,
            builtin=builtin,
            is_flat=is_flat,
            is_array=is_array,
            is_f16=is_f16,
        )
        var_to_sig[vid] = sig
        if sc_norm == "Input":
            inputs.append(sig)
        else:
            outputs.append(sig)

    # Propagate UBO byte offsets and constants through OpCompositeExtract, OpCopyObject,
    # and single-store Function OpVariables (which mem2reg eliminates in LIR).
    ext_ubo_offsets = dict(ubo_load_offsets)
    ext_const_bits: dict[int, int] = {}
    for ins in insns:
        if ins.result_id is not None:
            cb = _const_bits_from_spv(ins)
            if cb is not None:
                ext_const_bits[ins.result_id] = cb
    func_vars = {
        ins.result_id
        for ins in insns
        if ins.opname == "OpVariable" and ins.result_id is not None and len(ins.operands) >= 3
        and str(ins.operands[2].value) in ("Function", "7")
    }
    var_stores: dict[int, list[int]] = {}
    for ins in insns:
        if ins.opname == "OpStore" and len(ins.operands) >= 2:
            dst, val = ins.operands[0].value, ins.operands[1].value
            if isinstance(dst, int) and dst in func_vars and isinstance(val, int):
                var_stores.setdefault(dst, []).append(val)
    single_store_val = {dst: vals[0] for dst, vals in var_stores.items() if len(vals) == 1}
    for _ in range(3):
        changed_p = False
        for ins in insns:
            rid = ins.result_id
            if rid is None:
                continue
            if ins.opname == "OpCompositeExtract" and len(ins.operands) >= 4:
                src_id = ins.operands[2].value
                if isinstance(src_id, int) and src_id in ext_ubo_offsets and rid not in ext_ubo_offsets:
                    base_off = ext_ubo_offsets[src_id]
                    src_ins = id_to_ins.get(src_id)
                    src_ty = src_ins.operands[0].value if (src_ins and src_ins.operands) else None
                    src_ty_ins = id_to_ins.get(src_ty) if isinstance(src_ty, int) else None
                    idxs = [o.value for o in ins.operands[3:] if isinstance(o.value, int)]
                    if src_ty_ins and src_ty_ins.opname == "OpTypeMatrix" and len(idxs) >= 1:
                        off_add = idxs[0] * 16 + (idxs[1] * 4 if len(idxs) >= 2 else 0)
                        ext_ubo_offsets[rid] = base_off + off_add
                        changed_p = True
                    elif idxs:
                        ext_ubo_offsets[rid] = base_off + idxs[0] * 4
                        changed_p = True
            elif ins.opname == "OpCopyObject" and len(ins.operands) >= 3:
                src_id = ins.operands[2].value
                if isinstance(src_id, int):
                    if src_id in ext_ubo_offsets and rid not in ext_ubo_offsets:
                        ext_ubo_offsets[rid] = ext_ubo_offsets[src_id]
                        changed_p = True
                    if src_id in ext_const_bits and rid not in ext_const_bits:
                        ext_const_bits[rid] = ext_const_bits[src_id]
                        changed_p = True
            elif ins.opname == "OpLoad" and len(ins.operands) >= 3:
                ptr_id = ins.operands[2].value
                if isinstance(ptr_id, int) and ptr_id in single_store_val:
                    sv = single_store_val[ptr_id]
                    if sv in ext_ubo_offsets and rid not in ext_ubo_offsets:
                        ext_ubo_offsets[rid] = ext_ubo_offsets[sv]
                        changed_p = True
                    if sv in ext_const_bits and rid not in ext_const_bits:
                        ext_const_bits[rid] = ext_const_bits[sv]
                        changed_p = True
        if not changed_p:
            break
    ubo_load_offsets = ext_ubo_offsets

    # Map every pointer derived from an Input/Output variable back to (sig, lane_hint)
    ptr_to_io: dict[int, tuple[SpvIOSig, Optional[int]]] = {
        vid: (sig, None) for vid, sig in var_to_sig.items()
    }
    in_fn = False
    for idx, ins in enumerate(insns):
        if ins.opname == "OpFunction":
            in_fn = True
        elif ins.opname == "OpFunctionEnd":
            in_fn = False
        elif not in_fn:
            continue
        op = ins.opname
        if op in ("OpAccessChain", "OpInBoundsAccessChain", "OpBitcast", "OpCopyObject") and ins.result_id is not None:
            if len(ins.operands) >= 3 and isinstance(ins.operands[2].value, int):
                base = ins.operands[2].value
                if base in ptr_to_io:
                    sig, lane = ptr_to_io[base]
                    sig.first_use_pos = min(sig.first_use_pos, idx)
                    if op in ("OpAccessChain", "OpInBoundsAccessChain") and len(ins.operands) >= 4:
                        last_idx = ins.operands[-1].value
                        if isinstance(last_idx, int) and last_idx in const_ints and 0 <= const_ints[last_idx] < 4:
                            lane = const_ints[last_idx]
                    ptr_to_io[ins.result_id] = (sig, lane)

    # Trace forward from each Input OpVariable load
    for sig in inputs:
        load_ids: list[int] = []
        for idx, u in uses.get(sig.vid, []):
            if u.opname == "OpLoad" and u.result_id is not None:
                sig.first_use_pos = min(sig.first_use_pos, idx)
                load_ids.append(u.result_id)
            elif u.opname in ("OpAccessChain", "OpInBoundsAccessChain") and u.result_id is not None:
                _, lane = ptr_to_io.get(u.result_id, (sig, None))
                for idx2, u2 in uses.get(u.result_id, []):
                    if u2.opname == "OpLoad" and u2.result_id is not None:
                        sig.first_use_pos = min(sig.first_use_pos, idx2)
                        if lane is not None:
                            sig.lanes.add(lane)
                        load_ids.append(u2.result_id)

        seen: set[int] = set()
        spv_ubo_depth: dict[int, int] = {}
        queue: list[tuple[int, int]] = [(lid, 0) for lid in load_ids]
        while queue:
            cur, depth = queue.pop(0)
            if cur in seen or depth > 6:
                continue
            seen.add(cur)
            for _, u in uses.get(cur, []):
                uop = u.opname
                if uop == "OpStore" and len(u.operands) >= 2 and u.operands[1].value == cur:
                    dst = u.operands[0].value
                    if dst in ptr_to_io:
                        out_sig, _ = ptr_to_io[dst]
                        if out_sig.storage_class == "Output":
                            out_sig.feed_inputs.add(sig.vid)
                    else:
                        dins = id_to_ins.get(dst)
                        if dins is not None and dins.opname == "OpVariable":
                            for _, u2 in uses.get(dst, []):
                                if u2.opname == "OpLoad" and u2.result_id is not None:
                                    queue.append((u2.result_id, depth))
                elif uop == "OpCompositeExtract" and len(u.operands) >= 4:
                    if depth == 0 and isinstance(u.operands[3].value, int) and 0 <= u.operands[3].value < 4:
                        sig.lanes.add(int(u.operands[3].value))
                    if u.result_id is not None:
                        queue.append((u.result_id, depth + 1))
                elif uop == "OpVectorShuffle" and len(u.operands) >= 5:
                    if depth == 0:
                        for c_op in u.operands[4:]:
                            if isinstance(c_op.value, int) and 0 <= c_op.value < 4:
                                sig.lanes.add(int(c_op.value))
                    if u.result_id is not None:
                        queue.append((u.result_id, depth + 1))
                elif uop in _SPV_ARITH_CAT:
                    if depth <= 1:
                        if uop == "OpFSub" and len(u.operands) >= 4 and u.operands[3].value == cur:
                            sig.direct_fneg = True
                        elif uop in ("OpFMul", "OpVectorTimesScalar", "OpMatrixTimesScalar", "OpVectorTimesMatrix", "OpMatrixTimesVector"):
                            sig.direct_mul = True
                    cat = _SPV_ARITH_CAT[uop]
                    for opnd in u.operands[1:]:
                        ov = opnd.value
                        if isinstance(ov, int) and ov != cur:
                            if ov in ubo_load_offsets:
                                _uo = ubo_load_offsets[ov]
                                sig.sig_ubo_offs.add(_uo)
                                if _uo not in spv_ubo_depth or depth < spv_ubo_depth[_uo]:
                                    spv_ubo_depth[_uo] = depth
                            if depth <= 3:
                                cbits = ext_const_bits.get(ov)
                                if cbits is not None:
                                    sig.sig_consts.add((cat, cbits))
                    if depth <= 3 and uop in _SPV_DISTINCT_OPS:
                        sig.sig_ops.add(_SPV_DISTINCT_OPS[uop])
                    if u.result_id is not None:
                        queue.append((u.result_id, depth + 1))
                elif uop in _SPV_DISTINCT_OPS:
                    if depth <= 3:
                        sig.sig_ops.add(_SPV_DISTINCT_OPS[uop])
                    if u.result_id is not None and uop != "OpImageSampleImplicitLod":
                        queue.append((u.result_id, depth + 1))
                elif uop == "OpExtInst" and len(u.operands) >= 4:
                    gname = str(u.operands[3].value)
                    if depth <= 3 and gname in _SPV_GLSL_OPS:
                        sig.sig_ops.add(_SPV_GLSL_OPS[gname])
                    if gname in ("Fma", "50"):
                        if depth <= 1 and len(u.operands) >= 6 and cur in (u.operands[4].value, u.operands[5].value):
                            sig.direct_mul = True
                        for opnd in u.operands[4:]:
                            ov = opnd.value
                            if isinstance(ov, int) and ov != cur:
                                if ov in ubo_load_offsets:
                                    _uo = ubo_load_offsets[ov]
                                    sig.sig_ubo_offs.add(_uo)
                                    if _uo not in spv_ubo_depth or depth < spv_ubo_depth[_uo]:
                                        spv_ubo_depth[_uo] = depth
                                if depth <= 3:
                                    cbits = ext_const_bits.get(ov)
                                    if cbits is not None:
                                        sig.sig_consts.add(("mul", cbits))
                    if u.result_id is not None:
                        queue.append((u.result_id, depth + 1))
                elif u.result_id is not None and uop in (
                    "OpCompositeConstruct",
                    "OpCompositeInsert",
                    "OpFNegate",
                    "OpFConvert",
                    "OpBitcast",
                    "OpPhi",
                    "OpSelect",
                ):
                    if depth <= 1 and uop == "OpFNegate":
                        sig.direct_fneg = True
                    queue.append((u.result_id, depth + 1))
        if spv_ubo_depth:
            _min_d = min(spv_ubo_depth.values())
            sig.direct_ubo_offs = {o for o, d in spv_ubo_depth.items() if d == _min_d}

    # Filter out dead Input OpVariables and builtins that do not create sinp SYMBOLs
    live_inputs = [
        s for s in inputs
        if s.first_use_pos < 10**9 and s.builtin not in ("FragCoord", "PointCoord")
    ]

    # Trace Output OpVariable first-use positions and backward UBO/const signatures
    for sig in outputs:
        store_vals: list[int] = []
        for idx, ins in enumerate(insns):
            if ins.opname == "OpStore" and len(ins.operands) >= 2:
                dst = ins.operands[0].value
                if isinstance(dst, int) and dst in ptr_to_io and ptr_to_io[dst][0] is sig:
                    sig.first_use_pos = min(sig.first_use_pos, idx)
                    if isinstance(ins.operands[1].value, int):
                        store_vals.append(ins.operands[1].value)
        seen_b: set[int] = set()
        q_b: list[tuple[int, int]] = [(v, 0) for v in store_vals]
        while q_b:
            cur, depth = q_b.pop(0)
            if cur in seen_b or depth > 5:
                continue
            seen_b.add(cur)
            if cur in ubo_load_offsets:
                sig.sig_ubo_offs.add(ubo_load_offsets[cur])
            cins = id_to_ins.get(cur)
            if cins is None:
                continue
            if cins.opname == "OpLoad" and len(cins.operands) >= 3:
                ptr = cins.operands[2].value
                if isinstance(ptr, int) and ptr in ptr_to_io and ptr_to_io[ptr][0].storage_class == "Input":
                    sig.feed_inputs.add(ptr_to_io[ptr][0].decl_idx)
                else:
                    # Trace through Function alloca OpStore -> OpLoad
                    for _, u in uses.get(ptr, []):
                        if u.opname == "OpStore" and len(u.operands) >= 2 and u.operands[0].value == ptr:
                            if isinstance(u.operands[1].value, int):
                                q_b.append((u.operands[1].value, depth + 1))
                continue
            cat = _SPV_ARITH_CAT.get(cins.opname)
            start = 1 if cins.result_id is not None else 0
            for opnd in cins.operands[start:]:
                ov = opnd.value
                if isinstance(ov, int):
                    oins = id_to_ins.get(ov)
                    if oins is not None and cat is not None:
                        cb = _const_bits_from_spv(oins)
                        if cb is not None:
                            sig.sig_consts.add((cat, cb))
                    q_b.append((ov, depth + 1))

    return {"inputs": live_inputs, "outputs": outputs}


def _collect_lir_io_sigs(
    fn: LIRFunction,
    ordered_bbs: list[LIRBlock],
    syms: list[LIRNode],
    op52_offsets: dict[int, int],
    *,
    is_output: bool,
) -> list[LirIOSig]:
    nmap = fn.node_map()
    pos_map: dict[int, int] = {}
    pos_bb: dict[int, int] = {}
    pos_nd: dict[int, LIRNode] = {}
    users: dict[int, list[tuple[int, LIRNode]]] = {}
    stack_loads: dict[int, list[LIRNode]] = {}
    pos = 0
    for bb in ordered_bbs:
        for nd in bb.nodes:
            if nd.st == 2:
                continue
            pos_map[nd.uid] = pos
            pos_bb[pos] = bb.bb_id
            pos_nd[pos] = nd
            for a in nd.args:
                users.setdefault(a, []).append((pos, nd))
            if nd.op == "LD_BUF" and nd.args:
                stack_loads.setdefault(nd.args[0], []).append(nd)
            pos += 1

    # Precompute node -> UBO byte offset from LD_BUF(op_52, off)
    lir_ubo_offs: dict[int, int] = {}
    for bb in ordered_bbs:
        for nd in bb.nodes:
            if nd.st == 2:
                continue
            if nd.op in ("LD_BUF", "LD_BUF_BASE") and nd.args:
                base_uid = nd.args[0]
                off = None
                if base_uid in op52_offsets:
                    off = op52_offsets[base_uid]
                    if len(nd.args) >= 2:
                        c_rec = nmap.get(nd.args[1])
                        if c_rec is not None:
                            cb = _const_bits_from_lir(c_rec[1])
                            if cb is not None and cb < 65536:
                                off += cb
                else:
                    brec = nmap.get(base_uid)
                    if brec is not None and brec[1].op == "IADD" and len(brec[1].args) == 2:
                        a0, a1 = brec[1].args
                        if a0 in op52_offsets or a1 in op52_offsets:
                            c_uid = a1 if a0 in op52_offsets else a0
                            c_rec = nmap.get(c_uid)
                            if c_rec is not None:
                                cb = _const_bits_from_lir(c_rec[1])
                                if cb is not None and cb < 65536:
                                    off = cb
                if off is not None:
                    lir_ubo_offs[nd.uid] = off

    out: list[LirIOSig] = []
    for idx, sym in enumerate(syms):
        s_users = users.get(sym.uid, [])
        uops = {u.op for _, u in s_users}
        if not is_output:
            _alu_positions = [
                p3
                for _, ld in s_users
                for p2, e in users.get(ld.uid, [])
                for p3 in (
                    [p2]
                    if e.op not in ("EXTRACT_0", "EXTRACT", "SHUFFLE")
                    else [p4 for p4, _ in users.get(e.uid, [])]
                )
            ]
            if _alu_positions:
                _alu_sorted = sorted(set(_alu_positions))
                _nd0 = pos_nd.get(_alu_sorted[0])
                if (
                    len(_alu_sorted) >= 3
                    and _nd0 is not None
                    and _nd0.op == "op_5"
                    and len(_nd0.args) == 2
                    and _nd0.args[0] == _nd0.args[1]
                    and pos_bb.get(_alu_sorted[0]) != pos_bb.get(_alu_sorted[1])
                    and pos_bb.get(_alu_sorted[1]) == pos_bb.get(_alu_sorted[2])
                ):
                    first_pos = _alu_sorted[1]
                else:
                    first_pos = _alu_sorted[0]
            else:
                first_pos = min((p for p, _ in s_users), default=pos_map.get(sym.uid, 10**9))
        else:
            first_pos = min((p for p, _ in s_users), default=pos_map.get(sym.uid, 10**9))
        is_builtin_idx = "op_226" in uops
        is_front_facing = bool(s_users) and all(u.op == "op_233" and u.ty == "b32" for _, u in s_users)
        is_position = "op_236" in uops
        is_flat = bool(uops & {"op_233", "op_234"})
        is_array = "op_55" in uops
        is_f16 = any(".f16" in u.ty or "f16" in u.ty for _, u in s_users)

        lsig = LirIOSig(
            sym=sym,
            order_idx=idx,
            is_builtin_idx=is_builtin_idx,
            is_front_facing=is_front_facing,
            is_position=is_position,
            is_flat=is_flat,
            is_array=is_array,
            is_f16=is_f16,
            first_use_pos=first_pos,
            first_use_bb=pos_bb.get(first_pos, -1),
        )

        if not is_output:
            seen: set[int] = set()
            lir_ubo_depth: dict[int, int] = {}
            queue: list[tuple[int, int]] = [(u.uid, 0) for _, u in s_users]
            while queue:
                cur, depth = queue.pop(0)
                if cur in seen or depth > 7:
                    continue
                seen.add(cur)
                for _, u in users.get(cur, []):
                    uop = u.op
                    if uop in ("EXTRACT_0", "EXTRACT"):
                        if depth == 0:
                            if u.swizzle:
                                for sw in u.swizzle:
                                    if 0 <= sw < 4:
                                        lsig.lanes.add(sw)
                            elif uop == "EXTRACT" and len(u.args) >= 2 and u.args[1] in nmap:
                                cb = _const_bits_from_lir(nmap[u.args[1]][1])
                                if cb is not None and 0 <= cb < 4:
                                    lsig.lanes.add(cb)
                            elif len(u.ty) >= 2 and u.ty[0] == "v" and u.ty[1].isdigit():
                                for sw in range(min(4, int(u.ty[1]))):
                                    lsig.lanes.add(sw)
                        queue.append((u.uid, depth + 1))
                    elif uop == "SHUFFLE" and depth == 0:
                        if u.swizzle:
                            for sw in u.swizzle:
                                if 0 <= sw < 4:
                                    lsig.lanes.add(sw)
                        queue.append((u.uid, depth + 1))
                    elif uop in _LIR_ARITH_CAT:
                        if depth <= 1:
                            if uop in ("FMUL", "op_5"):
                                lsig.direct_mul = True
                            elif uop in ("op_143", "FMA") and len(u.args) >= 2 and cur in (u.args[0], u.args[1]):
                                lsig.direct_mul = True
                        cat = _LIR_ARITH_CAT[uop]
                        for a in u.args:
                            if a == cur:
                                continue
                            if a in lir_ubo_offs:
                                _uo = lir_ubo_offs[a]
                                lsig.sig_ubo_offs.add(_uo)
                                if _uo not in lir_ubo_depth or depth < lir_ubo_depth[_uo]:
                                    lir_ubo_depth[_uo] = depth
                            arec = nmap.get(a)
                            if arec is not None:
                                cb = _const_bits_from_lir(arec[1])
                                if cb is not None:
                                    lsig.sig_consts.add((cat, cb))
                        queue.append((u.uid, depth + 1))
                    elif uop in ("FTRUNC", "op_173"):
                        lsig.sig_ops.add("trunc")
                        queue.append((u.uid, depth + 1))
                    elif uop in ("FPTOSI", "op_38"):
                        lsig.sig_ops.add("ftos")
                        queue.append((u.uid, depth + 1))
                    elif uop == "op_39":
                        lsig.sig_ops.add("ftou")
                        queue.append((u.uid, depth + 1))
                    elif uop == "op_48":
                        lsig.sig_ops.add("stof")
                        queue.append((u.uid, depth + 1))
                    elif uop == "op_49":
                        lsig.sig_ops.add("utof")
                        queue.append((u.uid, depth + 1))
                    elif uop in ("op_119", "op_121"):
                        lsig.sig_ops.add("rsqrt")
                        queue.append((u.uid, depth + 1))
                    elif uop == "op_123":
                        lsig.sig_ops.add("sqrt")
                        queue.append((u.uid, depth + 1))
                    elif uop in ("op_189", "op_190", "op_191", "op_192"):
                        lsig.sig_ops.add("tex")
                        if u.args and u.args[0] < lsig.min_tex_sym_uid:
                            lsig.min_tex_sym_uid = u.args[0]
                    elif uop == "op_144":
                        lsig.sig_ops.add("clamp")
                        queue.append((u.uid, depth + 1))
                    elif uop == "ST_BUF" and len(u.args) >= 2 and u.args[1] == cur:
                        for sld in stack_loads.get(u.args[0], ()):
                            queue.append((sld.uid, depth + 1))
                    elif uop == "op_214":
                        queue.append((u.uid, depth))
                    elif uop == "op_66":
                        if depth == 0 and len(u.ty) >= 2 and u.ty[0] == "v" and u.ty[1].isdigit():
                            _nl = min(4, int(u.ty[1]))
                            if u.combine_mask and len(u.combine_mask) == _nl:
                                _cidx = u.args.index(cur) if cur in u.args else -1
                                for _li in range(_nl):
                                    if u.combine_mask[_li] == _cidx:
                                        lsig.lanes.add(_li)
                            else:
                                for _li in range(_nl):
                                    lsig.lanes.add(_li)
                        queue.append((u.uid, depth + 1))
                    elif uop in ("FNEG", "op_8", "op_142", "FPEXT", "FPTRUNC", "BITCAST", "BUILD_VEC", "PHI", "op_166", "MUX"):
                        if depth <= 1 and uop in ("FNEG", "op_8"):
                            lsig.direct_fneg = True
                        queue.append((u.uid, depth + 1))
            if lir_ubo_depth:
                _min_d = min(lir_ubo_depth.values())
                lsig.direct_ubo_offs = {o for o, d in lir_ubo_depth.items() if d == _min_d}
            if lsig.min_tex_sym_uid == 10**9:
                _tq = [(u.uid, 0) for _, u in s_users]
                _ts = set()
                while _tq:
                    _tc, _td = _tq.pop(0)
                    if _tc in _ts or _td > 9:
                        continue
                    _ts.add(_tc)
                    for _, _tu in users.get(_tc, []):
                        if _tu.op in ("op_189", "op_190", "op_191", "op_192") and _tu.args:
                            if _tu.args[0] < lsig.min_tex_sym_uid:
                                lsig.min_tex_sym_uid = _tu.args[0]
                        elif _td < 9:
                            _tq.append((_tu.uid, _td + 1))

        else:
            seen_b: set[int] = set()
            q_b: list[tuple[int, int]] = []
            for _, u in s_users:
                for a in u.args:
                    if a != sym.uid:
                        q_b.append((a, 0))
            while q_b:
                cur, depth = q_b.pop(0)
                if cur in seen_b or depth > 5:
                    continue
                seen_b.add(cur)
                if cur in lir_ubo_offs:
                    lsig.sig_ubo_offs.add(lir_ubo_offs[cur])
                crec = nmap.get(cur)
                if crec is None:
                    continue
                cnd = crec[1]
                cat = _LIR_ARITH_CAT.get(cnd.op)
                for a in cnd.args:
                    arec = nmap.get(a)
                    if arec is not None and cat is not None:
                        cb = _const_bits_from_lir(arec[1])
                        if cb is not None:
                            lsig.sig_consts.add((cat, cb))
                    q_b.append((a, depth + 1))

        out.append(lsig)
    return out


def _score_pair(lsig: LirIOSig, ssig: SpvIOSig, *, is_output: bool) -> int:
    score = 0
    if not is_output:
        spv_bidx = ssig.builtin in ("VertexIndex", "InstanceIndex")
        if lsig.is_builtin_idx != spv_bidx:
            return -100000
        if lsig.is_builtin_idx and spv_bidx:
            score += 10000
        spv_ff = ssig.builtin == "FrontFacing"
        if lsig.is_front_facing != spv_ff:
            return -100000
        if lsig.is_front_facing and spv_ff:
            score += 10000
    else:
        spv_pos = ssig.builtin == "Position"
        if lsig.is_position and spv_pos:
            score += 10000
        elif lsig.is_position and not spv_pos:
            return -100000

    if lsig.is_array == ssig.is_array:
        score += 500
    else:
        score -= 500
    if lsig.is_flat == ssig.is_flat:
        score += 200
    else:
        score -= 200
    if lsig.is_f16 == ssig.is_f16:
        score += 200
    else:
        score -= 200

    score += 300 * len(lsig.direct_ubo_offs & ssig.direct_ubo_offs)
    _ubo_ov = len(lsig.sig_ubo_offs & ssig.sig_ubo_offs)
    score += 100 * min(_ubo_ov, 4) + 10 * max(0, _ubo_ov - 4)
    score += 50 * len(lsig.sig_consts & ssig.sig_consts)
    for _op in (lsig.sig_ops & ssig.sig_ops):
        score += 100 if _op == "clamp" else 500
    if lsig.lanes and ssig.lanes:
        _lane_ov = len(lsig.lanes & ssig.lanes)
        _lane_diff = len(lsig.lanes ^ ssig.lanes)
        if _lane_ov == 0:
            score -= 200
        elif _lane_diff == 0:
            score += 100 + 20 * _lane_ov
        else:
            score += 20 * _lane_ov - 15 * _lane_diff
    if not is_output:
        score += 40 if (lsig.direct_fneg == ssig.direct_fneg) else -40
        score += 40 if (lsig.direct_mul == ssig.direct_mul) else -40
    return score


def _greedy_bipartite_match(
    lir_sigs: list[LirIOSig],
    spv_sigs: list[SpvIOSig],
    *,
    is_output: bool,
) -> dict[int, SpvIOSig]:
    """Match each LirIOSig.sym.uid to a distinct SpvIOSig using max-score assignment."""
    if not lir_sigs or not spv_sigs:
        return {}
    # Exact maximum-weight bipartite matching (Hungarian / Kuhn-Munkres, O(N^3))
    # so greedy local optima cannot trap high-value pairs (e.g. d0e74f88, d5058f27).
    n_l = len(lir_sigs)
    n_s = len(spv_sigs)
    n_dim = max(n_l, n_s)
    # Scale primary score above tie-breaker (-abs(li - si)) while keeping costs integer
    SCALE = 1000
    INF = 10**12
    # Cost matrix (minimization): cost[i][j] = -weight(i, j)
    cost = [[0] * (n_dim + 1) for _ in range(n_dim + 1)]
    raw_scores: dict[tuple[int, int], int] = {}
    for li, lsig in enumerate(lir_sigs):
        for si, ssig in enumerate(spv_sigs):
            sc = _score_pair(lsig, ssig, is_output=is_output)
            raw_scores[(li, si)] = sc
            if sc <= -50000:
                cost[li + 1][si + 1] = INF // 100
            else:
                w = sc * SCALE - abs(li - si)
                cost[li + 1][si + 1] = -w

    u = [0] * (n_dim + 1)
    v = [0] * (n_dim + 1)
    p = [0] * (n_dim + 1)
    way = [0] * (n_dim + 1)
    for i in range(1, n_dim + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n_dim + 1)
        used = [False] * (n_dim + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n_dim + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    matched_lir: dict[int, SpvIOSig] = {}
    for j in range(1, n_dim + 1):
        li = p[j] - 1
        si = j - 1
        if 0 <= li < n_l and 0 <= si < n_s and raw_scores.get((li, si), -100000) > -50000:
            matched_lir[lir_sigs[li].sym.uid] = spv_sigs[si]

    # Uncross order inversions when swapping preserves or improves total _score_pair.
    # For fragment inputs (p2.ptr32), libGLES_mali.so allocates SYMBOL UIDs in SPIR-V
    # declaration order (decl_idx), so tie-break by (sym.uid vs decl_idx).
    def _orig_sym_uid(sym: LIRNode) -> int:
        for _t in sym.tags:
            if _t.startswith("orig_sym_uid:"):
                return int(_t.split(":", 1)[1])
        return sym.uid

    matched_list = [ls for ls in lir_sigs if ls.sym.uid in matched_lir]
    matched_list.sort(key=lambda ls: _orig_sym_uid(ls.sym))
    changed = True
    while changed:
        changed = False
        for i in range(len(matched_list)):
            for j in range(i + 1, len(matched_list)):
                l1, l2 = matched_list[i], matched_list[j]
                s1, s2 = matched_lir[l1.sym.uid], matched_lir[l2.sym.uid]
                u1, u2 = _orig_sym_uid(l1.sym), _orig_sym_uid(l2.sym)
                both_tex = ("tex" in s1.sig_ops) and ("tex" in s2.sig_ops)
                if both_tex:
                    l_tex_ord = (l1.min_tex_sym_uid, u1) < (l2.min_tex_sym_uid, u2)
                    s_tex_ord = s1.decl_idx < s2.decl_idx
                    inverted = (l_tex_ord != s_tex_ord)
                elif (
                    not is_output
                    and l1.sym.ty in ("p1.ptr32", "ptr32")
                    and l2.sym.ty == l1.sym.ty
                    and (
                        any(_t.startswith("orig_sym_uid:") for _t in l1.sym.tags)
                        or any(_t.startswith("orig_sym_uid:") for _t in l2.sym.tags)
                    )
                ):
                    # libGLES_mali.so allocates input SYMBOL UIDs in SPIR-V decl_idx order.
                    # Preserving orig_sym_uid across cse_nodes SYMBOL hoisting recovers the
                    # exact spv_to_lir declaration order.
                    inverted = s1.decl_idx > s2.decl_idx
                elif (
                    not is_output
                    and l1.sym.ty == "p1.ptr32"
                    and l2.sym.ty == "p1.ptr32"
                    and l1.first_use_bb != -1
                    and l1.first_use_bb == l2.first_use_bb
                    and abs(l1.first_use_pos - l2.first_use_pos) <= 10
                ):
                    inverted = s1.decl_idx > s2.decl_idx
                else:
                    l_ord = (l1.first_use_pos, u1) < (l2.first_use_pos, u2)
                    s_ord = (s1.first_use_pos, s1.decl_idx) < (s2.first_use_pos, s2.decl_idx)
                    inverted = (l_ord != s_ord)
                if inverted:
                    cur_sc = _score_pair(l1, s1, is_output=is_output) + _score_pair(l2, s2, is_output=is_output)
                    swp_sc = _score_pair(l1, s2, is_output=is_output) + _score_pair(l2, s1, is_output=is_output)
                    if swp_sc >= cur_sc and _score_pair(l1, s2, is_output=is_output) > -50000 and _score_pair(l2, s1, is_output=is_output) > -50000:
                        matched_lir[l1.sym.uid] = s2
                        matched_lir[l2.sym.uid] = s1
                        changed = True
    return matched_lir


def order_io_symbols_from_spirv(
    fn: LIRFunction,
    ordered_bbs: list[LIRBlock],
    stage: str,
    inp_syms: list[LIRNode],
    out_syms: list[LIRNode],
    io_sigs: dict[str, list[SpvIOSig]],
    op52_offsets: dict[int, int],
) -> tuple[list[LIRNode], dict[int, int], list[LIRNode]]:
    """Return (ordered_inp_syms, attr_in_loc_updates, ordered_out_syms)."""
    spv_inputs = io_sigs.get("inputs", [])
    spv_outputs = io_sigs.get("outputs", [])

    ordered_inp = list(inp_syms)
    loc_updates: dict[int, int] = {}
    if inp_syms and spv_inputs:
        lir_in_sigs = _collect_lir_io_sigs(fn, ordered_bbs, inp_syms, op52_offsets, is_output=False)
        in_match = _greedy_bipartite_match(lir_in_sigs, spv_inputs, is_output=False)
        if in_match:
            ordered_inp.sort(
                key=lambda s: (
                    in_match[s.uid].decl_idx if s.uid in in_match else 10**6,
                    inp_syms.index(s),
                )
            )
            for s in ordered_inp:
                ssig = in_match.get(s.uid)
                if ssig is not None and ssig.location is not None:
                    loc_updates[s.uid] = ssig.location

    ordered_out = list(out_syms)
    if len(out_syms) >= 2 and spv_outputs and stage == "vertex":
        lir_out_sigs = _collect_lir_io_sigs(fn, ordered_bbs, out_syms, op52_offsets, is_output=True)
        out_match = _greedy_bipartite_match(lir_out_sigs, spv_outputs, is_output=True)
        if len(out_match) == len(out_syms):
            ordered_out.sort(
                key=lambda s: (
                    out_match[s.uid].decl_idx,
                    out_syms.index(s),
                )
            )
        else:
            pos_sigs = [ls.sym for ls in lir_out_sigs if ls.is_position]
            spv_pos = next((ss for ss in spv_outputs if ss.builtin == "Position"), None)
            if pos_sigs and spv_pos is not None and spv_pos.decl_idx == len(spv_outputs) - 1:
                pos_set = {s.uid for s in pos_sigs}
                ordered_out = [s for s in ordered_out if s.uid not in pos_set] + [s for s in ordered_out if s.uid in pos_set]

    return ordered_inp, loc_updates, ordered_out
