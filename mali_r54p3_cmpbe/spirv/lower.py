"""Direct SPIR-V -> CMPBE LIR frontend lifter built on mali_r54p3_cmpbe.spirv.parser.

Lifts parsed SPIR-V modules directly into #01 legalize_cfg LIR without oracle seeding.
Supports fragment varyings/outputs, compute SSBO descriptors + GlobalInvocationId +
Workgroup shared memory, OpAccessChain, composites, GLSL.std.450 OpExtInst,
comparisons/casts/atomics/derivatives/discard, and multi-block structured CFG.
"""
from __future__ import annotations

import struct
from typing import Optional

from mali_r54p3_cmpbe.codec import format_f32_const
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.spirv.parser import SpirvInstruction, SpirvModule, parse_spirv_file


def _spirv_type_to_lir(mod: SpirvModule, ty_id: int) -> str:
    """Map a SPIR-V OpType* result ID to its CMPBE LIR type string."""
    inst = mod.types.get(ty_id)
    if inst is None:
        return "i32"
    if inst.opname == "OpTypeFloat":
        w = int(inst.operands[1].value)
        return f"f{w}"
    if inst.opname == "OpTypeInt":
        w = int(inst.operands[1].value)
        return f"i{w}"
    if inst.opname == "OpTypeBool":
        return "b32"
    if inst.opname == "OpTypeVector":
        elem_ty = _spirv_type_to_lir(mod, int(inst.operands[1].value))
        cnt = int(inst.operands[2].value)
        return f"v{cnt}{elem_ty}"
    if inst.opname == "OpTypePointer":
        sc = str(inst.operands[1].value)
        if sc == "Input":
            return "p1.ptr32"
        if sc in ("Output", "Function", "Private"):
            return "p5.ptr64"
        if sc == "Workgroup":
            return "p6.ptr64"
        if sc in ("StorageBuffer", "Uniform"):
            return "p7.ptr64"
        return "p5.ptr64"
    return "i32"


def _spirv_type_byte_size(mod: SpirvModule, ty_id: int) -> int:
    inst = mod.types.get(ty_id)
    if inst is None:
        return 4
    if inst.opname in ("OpTypeInt", "OpTypeFloat"):
        return max(1, int(inst.operands[1].value) // 8)
    if inst.opname == "OpTypeVector":
        return _spirv_type_byte_size(mod, int(inst.operands[1].value)) * int(inst.operands[2].value)
    if inst.opname == "OpTypeRuntimeArray":
        return _spirv_type_byte_size(mod, int(inst.operands[1].value))
    if inst.opname == "OpTypeArray":
        return _spirv_type_byte_size(mod, int(inst.operands[1].value))
    return 4


def _spirv_pointer_pointee_lir_ty(mod: SpirvModule, ptr_ty_id: int) -> str:
    inst = mod.types.get(ptr_ty_id)
    if inst and inst.opname == "OpTypePointer" and len(inst.operands) >= 3:
        return _spirv_type_to_lir(mod, int(inst.operands[2].value))
    return "v4f32"


def _spirv_pointer_storage_class(mod: SpirvModule, ptr_ty_id: int) -> str:
    inst = mod.types.get(ptr_ty_id)
    if inst and inst.opname == "OpTypePointer" and len(inst.operands) >= 2:
        return str(inst.operands[1].value)
    return "Function"


def _decoration_value(mod: SpirvModule, target_id: int, dec_name: str) -> Optional[int]:
    for name, params in mod.decorations.get(target_id, ()):
        if name == dec_name and params:
            return int(params[0])
    return None


def _decoration_str(mod: SpirvModule, target_id: int, dec_name: str) -> Optional[str]:
    for name, params in mod.decorations.get(target_id, ()):
        if name == dec_name and params:
            return str(params[0])
    return None


def _has_decoration(mod: SpirvModule, target_id: int, dec_name: str) -> bool:
    return any(name == dec_name for name, _ in mod.decorations.get(target_id, ()))


def _format_const_imm(mod: SpirvModule, inst: SpirvInstruction, lir_ty: str) -> str:
    if inst.opname == "OpConstant" and len(inst.operands) >= 3:
        val = inst.operands[2].value
        raw_words = inst.operands[2].raw_words
        if lir_ty == "f32" and raw_words:
            fval = struct.unpack("<f", struct.pack("<I", raw_words[0]))[0]
            return format_f32_const(fval)
        iv = int(val) if isinstance(val, int) else (raw_words[0] if raw_words else 0)
        return f"{iv} ({hex(iv & 0xFFFFFFFF)})"
    if inst.opname == "OpConstantTrue":
        return "1 (0x1)"
    if inst.opname == "OpConstantFalse":
        return "0 (0x0)"
    if inst.opname == "OpConstantComposite" and len(inst.operands) >= 3:
        first_id = int(inst.operands[2].value)
        c0 = mod.constants.get(first_id)
        if c0 is not None:
            elem_ty = lir_ty[-3:] if lir_ty.startswith("v") else lir_ty
            return _format_const_imm(mod, c0, elem_ty)
    return "0 (0x0)"


_BINOP_MAP: dict[str, str] = {
    "OpFAdd": "FADD",
    "OpFSub": "FSUB",
    "OpFMul": "op_5",
    "OpFDiv": "op_4",
    "OpIAdd": "IADD",
    "OpISub": "op_15",
    "OpIMul": "IMUL",
    "OpBitwiseAnd": "AND",
    "OpBitwiseOr": "op_127",
    "OpBitwiseXor": "op_128",
    "OpShiftLeftLogical": "SHL",
    "OpShiftRightLogical": "op_164",
    "OpShiftRightArithmetic": "op_150",
    "OpLogicalAnd": "AND",
    "OpLogicalOr": "op_127",
}

_FCMP_OPS = {
    "OpFOrdEqual", "OpFUnordEqual", "OpFOrdNotEqual", "OpFUnordNotEqual",
    "OpFOrdLessThan", "OpFUnordLessThan", "OpFOrdGreaterThan", "OpFUnordGreaterThan",
    "OpFOrdLessThanEqual", "OpFUnordLessThanEqual", "OpFOrdGreaterThanEqual", "OpFUnordGreaterThanEqual",
}

_ICMP_OPS = {
    "OpIEqual", "OpINotEqual", "OpUGreaterThan", "OpSGreaterThan",
    "OpUGreaterThanEqual", "OpSGreaterThanEqual", "OpULessThan", "OpSLessThan",
    "OpULessThanEqual", "OpSLessThanEqual",
}

# GLSL.std.450 instruction numbers -> CMPBE LIR opcodes
_GLSL450_MAP: dict[int, str] = {
    4: "op_142",   # FAbs
    5: "op_129",   # SAbs
    8: "op_158",   # Floor
    13: "op_114",  # Sin
    14: "op_113",  # Cos
    25: "op_112",  # Atan2
    26: "op_120",  # Pow
    29: "op_116",  # Exp2
    30: "op_119",  # Log2
    32: "op_121",  # InverseSqrt
    37: "op_147",  # FMin
    40: "op_146",  # FMax
    43: "op_144",  # FClamp
    50: "op_143",  # Fma
    53: "op_162",  # Ldexp
    74: "op_154",  # FindSMsb
    75: "op_154",  # FindUMsb
}


def lower_spirv_module_to_lir(spv: SpirvModule, entry_name: Optional[str] = None) -> LIRModule:
    """Lift a parsed SpirvModule directly to an initial #01 legalize_cfg LIRModule."""
    stage = spv.detect_stage(entry_name) or "fragment"
    fn = LIRFunction(name="__start", next_uid=100, next_bb_id=5)

    # Identify GLSL.std.450 extended instruction set IDs
    glsl_ext_ids: set[int] = set()
    for inst in spv.instructions:
        if inst.opname == "OpExtInstImport" and inst.result_id is not None:
            if any("GLSL.std.450" in str(op.value) for op in inst.operands):
                glsl_ext_ids.add(inst.result_id)

    # Canonical r54p3 #01 legalize_cfg entry + epilogue skeleton
    bb_epilogue = LIRBlock(bb_id=3, succs=[])
    bb_entry = LIRBlock(bb_id=2, succs=[4])

    # Collect module-scope OpVariable declarations
    var_info: dict[int, tuple[str, str, Optional[int], Optional[str]]] = {}
    input_vars: list[int] = []
    output_vars: list[int] = []
    ssbo_vars: list[int] = []
    workgroup_vars: list[int] = []
    builtin_vars: dict[int, str] = {}

    for inst in spv.instructions:
        if inst.opname == "OpVariable" and inst.result_id is not None and inst.result_type_id is not None:
            sc = str(inst.operands[2].value)
            pointee_ty = _spirv_pointer_pointee_lir_ty(spv, inst.result_type_id)
            loc = _decoration_value(spv, inst.result_id, "Location")
            bi = _decoration_str(spv, inst.result_id, "BuiltIn")
            var_info[inst.result_id] = (sc, pointee_ty, loc, bi)
            if bi is not None:
                builtin_vars[inst.result_id] = bi
            elif sc == "Input":
                input_vars.append(inst.result_id)
            elif sc == "Output":
                output_vars.append(inst.result_id)
            elif sc in ("StorageBuffer", "Uniform"):
                ssbo_vars.append(inst.result_id)
            elif sc == "Workgroup":
                workgroup_vars.append(inst.result_id)

    # Emit entry-block SYMBOL nodes in SPIR-V declaration order (matching r54p3)
    var_sym_uid: dict[int, int] = {}
    ssbo_idx_uid: dict[int, int] = {}
    for vid in input_vars:
        sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p1.ptr32" if stage == "fragment" else "ptr32")
        bb_entry.nodes.append(sym)
        var_sym_uid[vid] = sym.uid
    for vid in output_vars:
        sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p5.ptr64")
        bb_entry.nodes.append(sym)
        var_sym_uid[vid] = sym.uid
    for vid in ssbo_vars:
        sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p11.ptr32")
        bc = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty="i32", args=[sym.uid])
        bb_entry.nodes.extend([sym, bc])
        var_sym_uid[vid] = sym.uid
        ssbo_idx_uid[vid] = bc.uid
    for vid in workgroup_vars:
        sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p6.ptr64")
        bb_entry.nodes.append(sym)
        var_sym_uid[vid] = sym.uid

    cov_uid: Optional[int] = None
    if stage == "fragment":
        cov = LIRNode(uid=fn.alloc_uid(), op="LD_COVERAGE", ty="i16")
        bb_entry.nodes.append(cov)
        cov_uid = cov.uid

    # Slice instructions for target entry function
    ep = spv.detect_entry_point(entry_name)
    target_fn_id = ep.function_id if ep else None
    fn_insts: list[SpirvInstruction] = []
    in_fn = False
    for inst in spv.instructions:
        if inst.opname == "OpFunction":
            in_fn = (target_fn_id is None or inst.result_id == target_fn_id)
            continue
        if inst.opname == "OpFunctionEnd":
            if in_fn:
                break
            continue
        if in_fn:
            fn_insts.append(inst)

    # Pre-allocate LIRBlocks for each SPIR-V OpLabel (first label gets bb_id=4)
    label_to_bb: dict[int, LIRBlock] = {}
    body_blocks: list[LIRBlock] = []
    for inst in fn_insts:
        if inst.opname == "OpLabel" and inst.result_id is not None:
            if not body_blocks:
                bid = 4
            else:
                bid = fn.next_bb_id
                fn.next_bb_id += 1
            blk = LIRBlock(bb_id=bid, succs=[])
            label_to_bb[inst.result_id] = blk
            body_blocks.append(blk)

    if not body_blocks:
        bb_default = LIRBlock(bb_id=4, succs=[3])
        body_blocks.append(bb_default)
    cur_bb = body_blocks[0]

    spv_to_uid: dict[int, int] = {}
    # Track pointer chains: ptr_id -> (kind, base_var_id, byte_offset_uid_or_None, elem_ty)
    ptr_origin: dict[int, tuple[str, int, Optional[int], str]] = {}
    pending_phis: list[tuple[LIRNode, list[int], list[int]]] = []
    global_id_uid: Optional[int] = None

    def emit_ssbo_base(blk: LIRBlock, var_id: int) -> int:
        c4 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="4 (0x4)")
        c32 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="32 (0x20)")
        mul = LIRNode(uid=fn.alloc_uid(), op="IMUL", ty="i32", args=[ssbo_idx_uid[var_id], c32.uid])
        c8 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="8 (0x8)")
        add = LIRNode(uid=fn.alloc_uid(), op="IADD", ty="i32", args=[mul.uid, c8.uid])
        c62 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="62 (0x3e)")
        base = LIRNode(uid=fn.alloc_uid(), op="LD_BUF_BASE", ty="p7.ptr64", args=[c4.uid, add.uid, c62.uid])
        blk.nodes.extend([c4, c32, mul, c8, add, c62, base])
        return base.uid

    def ensure_val(spv_id: int, blk: Optional[LIRBlock] = None) -> int:
        target_blk = blk or cur_bb
        if spv_id in spv_to_uid:
            return spv_to_uid[spv_id]
        c_inst = spv.constants.get(spv_id)
        if c_inst is not None and c_inst.result_type_id is not None:
            cty = _spirv_type_to_lir(spv, c_inst.result_type_id)
            cn = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=cty, imm_text=_format_const_imm(spv, c_inst, cty))
            target_blk.nodes.append(cn)
            spv_to_uid[spv_id] = cn.uid
            return cn.uid
        raise KeyError(f"Unlowered SPIR-V SSA ID %{spv_id}")

    def ensure_global_id(blk: LIRBlock) -> int:
        nonlocal global_id_uid
        if global_id_uid is None:
            gid = LIRNode(uid=fn.alloc_uid(), op="LD_GLOBAL_ID", ty="v3i32")
            blk.nodes.append(gid)
            global_id_uid = gid.uid
        return global_id_uid

    for inst in fn_insts:
        op = inst.opname
        if op == "OpLabel" and inst.result_id is not None:
            cur_bb = label_to_bb[inst.result_id]
            continue

        if op == "OpVariable" and inst.result_id is not None and inst.result_type_id is not None:
            # Function-scope local variable -> SYMBOL.p5.ptr64 in entry
            pointee_ty = _spirv_pointer_pointee_lir_ty(spv, inst.result_type_id)
            var_info[inst.result_id] = ("Function", pointee_ty, None, None)
            sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p5.ptr64")
            bb_entry.nodes.append(sym)
            var_sym_uid[inst.result_id] = sym.uid
            continue

        if op in ("OpSelectionMerge", "OpLoopMerge"):
            continue

        if op == "OpBranch" and inst.operands:
            tgt = label_to_bb.get(int(inst.operands[0].value))
            if tgt is not None:
                cur_bb.succs = [tgt.bb_id]
            continue

        if op == "OpBranchConditional" and len(inst.operands) >= 3:
            cond_u = ensure_val(int(inst.operands[0].value))
            t_bb = label_to_bb.get(int(inst.operands[1].value))
            f_bb = label_to_bb.get(int(inst.operands[2].value))
            if f_bb is not None and t_bb is not None:
                # CMPBE LIR succs order is [false_bb, true_bb]
                cur_bb.succs = [f_bb.bb_id, t_bb.bb_id]
            continue

        if op == "OpReturn":
            cur_bb.succs = [bb_epilogue.bb_id]
            continue

        if op in ("OpKill", "OpDemoteToHelperInvocation"):
            c1 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="b32", imm_text="1 (0x1)")
            disc = LIRNode(uid=fn.alloc_uid(), op="DISCARD", ty="t8", args=[c1.uid])
            cur_bb.nodes.extend([c1, disc])
            continue

        if op == "OpPhi" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            val_ids = [int(inst.operands[k].value) for k in range(2, len(inst.operands), 2)]
            pred_label_ids = [int(inst.operands[k].value) for k in range(3, len(inst.operands), 2)]
            phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=res_ty, args=[], phi_preds=[])
            cur_bb.nodes.append(phi)
            spv_to_uid[inst.result_id] = phi.uid
            pending_phis.append((phi, val_ids, pred_label_ids))
            continue

        if op in ("OpAccessChain", "OpInBoundsAccessChain") and inst.result_id is not None and inst.result_type_id is not None:
            base_id = int(inst.operands[2].value)
            idx_ids = [int(o.value) for o in inst.operands[3:]]
            elem_ty = _spirv_pointer_pointee_lir_ty(spv, inst.result_type_id)
            sc = _spirv_pointer_storage_class(spv, inst.result_type_id)
            if base_id in builtin_vars:
                ptr_origin[inst.result_id] = ("builtin", base_id, idx_ids[0] if idx_ids else None, elem_ty)
                continue
            if base_id in ssbo_idx_uid:
                # Compute byte offset from last dynamic/constant index (stride = element byte size)
                pt_inst = spv.types.get(inst.result_type_id)
                stride = _spirv_type_byte_size(spv, int(pt_inst.operands[2].value)) if (pt_inst and len(pt_inst.operands) >= 3) else 4
                off_uid: Optional[int] = None
                if len(idx_ids) >= 2:
                    idx_u = ensure_val(idx_ids[-1])
                    z64 = LIRNode(uid=fn.alloc_uid(), op="ZEXT", ty="i64", args=[idx_u])
                    cstr = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i64", imm_text=f"{stride} ({hex(stride)})")
                    mul = LIRNode(uid=fn.alloc_uid(), op="IMUL", ty="i64", args=[z64.uid, cstr.uid])
                    cur_bb.nodes.extend([z64, cstr, mul])
                    off_uid = mul.uid
                base_ptr = emit_ssbo_base(cur_bb, base_id)
                if off_uid is not None:
                    addr = LIRNode(uid=fn.alloc_uid(), op="IADD", ty="p7.ptr64", args=[base_ptr, off_uid])
                    cur_bb.nodes.append(addr)
                    spv_to_uid[inst.result_id] = addr.uid
                else:
                    spv_to_uid[inst.result_id] = base_ptr
                ptr_origin[inst.result_id] = ("ssbo", base_id, off_uid, elem_ty)
                continue
            if base_id in var_sym_uid and sc == "Workgroup":
                if idx_ids:
                    idx_u = ensure_val(idx_ids[-1])
                    z64 = LIRNode(uid=fn.alloc_uid(), op="ZEXT", ty="i64", args=[idx_u])
                    c4 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i64", imm_text="4 (0x4)")
                    mul = LIRNode(uid=fn.alloc_uid(), op="IMUL", ty="i64", args=[z64.uid, c4.uid])
                    addr = LIRNode(uid=fn.alloc_uid(), op="IADD", ty="p6.ptr64", args=[var_sym_uid[base_id], mul.uid])
                    cur_bb.nodes.extend([z64, c4, mul, addr])
                    spv_to_uid[inst.result_id] = addr.uid
                else:
                    spv_to_uid[inst.result_id] = var_sym_uid[base_id]
                ptr_origin[inst.result_id] = ("workgroup", base_id, None, elem_ty)
                continue
            if base_id in var_sym_uid:
                spv_to_uid[inst.result_id] = var_sym_uid[base_id]
                ptr_origin[inst.result_id] = ("var", base_id, None, elem_ty)
                continue

        if op == "OpLoad" and inst.result_id is not None and inst.result_type_id is not None:
            ptr_id = int(inst.operands[2].value)
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            if ptr_id in builtin_vars and builtin_vars[ptr_id] == "GlobalInvocationId":
                spv_to_uid[inst.result_id] = ensure_global_id(cur_bb)
                continue
            if ptr_id in ptr_origin and ptr_origin[ptr_id][0] == "builtin":
                _, bvar, lane_id, _ = ptr_origin[ptr_id]
                if builtin_vars.get(bvar) == "GlobalInvocationId":
                    gid = ensure_global_id(cur_bb)
                    ex = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=res_ty, args=[gid], tags={"swizzle:0", "lane:0"})
                    cur_bb.nodes.append(ex)
                    spv_to_uid[inst.result_id] = ex.uid
                    continue
            if ptr_id in spv_to_uid:
                ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=res_ty, args=[spv_to_uid[ptr_id]])
                cur_bb.nodes.append(ld)
                spv_to_uid[inst.result_id] = ld.uid
                continue
            sc, _, _, _ = var_info.get(ptr_id, ("Function", res_ty, None, None))
            if sc == "Input" and stage == "fragment" and ptr_id in var_sym_uid:
                mode = 24 if _has_decoration(spv, ptr_id, "Flat") else 80
                mc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text=f"{mode} ({hex(mode)})")
                ld = LIRNode(uid=fn.alloc_uid(), op="LD_VAR", ty=res_ty, args=[var_sym_uid[ptr_id], mc.uid])
                cur_bb.nodes.extend([mc, ld])
                spv_to_uid[inst.result_id] = ld.uid
            elif ptr_id in var_sym_uid:
                ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=res_ty, args=[var_sym_uid[ptr_id]])
                cur_bb.nodes.append(ld)
                spv_to_uid[inst.result_id] = ld.uid
            continue

        if op == "OpStore" and len(inst.operands) >= 2:
            ptr_id = int(inst.operands[0].value)
            val_id = int(inst.operands[1].value)
            vuid = ensure_val(val_id)
            if ptr_id in spv_to_uid:
                pty = ptr_origin[ptr_id][3] if ptr_id in ptr_origin else "i32"
                st = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty=pty, args=[spv_to_uid[ptr_id], vuid])
                cur_bb.nodes.append(st)
            elif ptr_id in var_sym_uid:
                _, pty, _, _ = var_info[ptr_id]
                st = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty=pty, args=[var_sym_uid[ptr_id], vuid])
                cur_bb.nodes.append(st)
            continue

        if op in _BINOP_MAP and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            lhs = ensure_val(int(inst.operands[2].value))
            rhs = ensure_val(int(inst.operands[3].value))
            node = LIRNode(uid=fn.alloc_uid(), op=_BINOP_MAP[op], ty=res_ty, args=[lhs, rhs])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op in _FCMP_OPS and inst.result_id is not None:
            lhs = ensure_val(int(inst.operands[2].value))
            rhs = ensure_val(int(inst.operands[3].value))
            node = LIRNode(uid=fn.alloc_uid(), op="FCMP", ty="b32", args=[lhs, rhs], tags={f"pred:{op}"})
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op in _ICMP_OPS and inst.result_id is not None:
            lhs = ensure_val(int(inst.operands[2].value))
            rhs = ensure_val(int(inst.operands[3].value))
            node = LIRNode(uid=fn.alloc_uid(), op="ICMP", ty="b32", args=[lhs, rhs], tags={f"pred:{op}"})
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpFNegate" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_8", ty=res_ty, args=[src])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpNot" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_126", ty=res_ty, args=[src])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpBitcast" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty=res_ty, args=[src])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op in ("OpConvertSToF", "OpConvertUToF", "OpConvertFToS", "OpConvertFToU", "OpUConvert", "OpSConvert", "OpFConvert") and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            conv_op = {
                "OpConvertSToF": "op_48",
                "OpConvertUToF": "op_49",
                "OpConvertFToS": "op_38",
                "OpConvertFToU": "op_39",
                "OpUConvert": "ZEXT",
                "OpSConvert": "op_47",
                "OpFConvert": "op_32" if "32" in res_ty else "op_40",
            }[op]
            node = LIRNode(uid=fn.alloc_uid(), op=conv_op, ty=res_ty, args=[src])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpSelect" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            cond = ensure_val(int(inst.operands[2].value))
            tv = ensure_val(int(inst.operands[3].value))
            fv = ensure_val(int(inst.operands[4].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_166", ty=res_ty, args=[tv, fv, cond])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpCompositeExtract" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=res_ty, args=[src])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpCompositeConstruct" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            lane_uids = []
            for o in inst.operands[2:]:
                v = ensure_val(int(o.value))
                ex = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=res_ty, args=[v])
                cur_bb.nodes.append(ex)
                lane_uids.append(ex.uid)
            comb = LIRNode(uid=fn.alloc_uid(), op="op_66", ty=res_ty, args=lane_uids)
            cur_bb.nodes.append(comb)
            spv_to_uid[inst.result_id] = comb.uid
            continue

        if op in ("OpDPdx", "OpDPdxCoarse", "OpDPdy", "OpDPdyCoarse") and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_188", ty=res_ty, args=[src], tags={f"deriv:{'x' if 'DPdx' in op else 'y'}"})
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op in ("OpBitReverse", "OpBitCount") and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_151" if op == "OpBitReverse" else "op_167", ty=res_ty, args=[src])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op in ("OpAtomicIAdd", "OpAtomicExchange") and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            ptr_id = int(inst.operands[2].value)
            val_u = ensure_val(int(inst.operands[5].value))
            ptr_u = spv_to_uid.get(ptr_id, var_sym_uid.get(ptr_id, 0))
            node = LIRNode(uid=fn.alloc_uid(), op="op_197" if op == "OpAtomicIAdd" else "op_208", ty=res_ty, args=[ptr_u, val_u])
            cur_bb.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid
            continue

        if op == "OpControlBarrier":
            bar = LIRNode(uid=fn.alloc_uid(), op="op_194", ty="t8")
            cur_bb.nodes.append(bar)
            continue

        if op == "OpGroupNonUniformIAdd" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            val_u = ensure_val(int(inst.operands[4].value))
            c1 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="1 (0x1)")
            cl = LIRNode(uid=fn.alloc_uid(), op="op_93", ty=res_ty, args=[val_u, c1.uid])
            ad = LIRNode(uid=fn.alloc_uid(), op="IADD", ty=res_ty, args=[val_u, cl.uid])
            cur_bb.nodes.extend([c1, cl, ad])
            spv_to_uid[inst.result_id] = ad.uid
            continue

        if op == "OpExtInst" and inst.result_id is not None and inst.result_type_id is not None and len(inst.operands) >= 4:
            ext_set = int(inst.operands[2].value)
            ext_op = int(inst.operands[3].value)
            if ext_set in glsl_ext_ids and ext_op in _GLSL450_MAP:
                res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
                args_u = [ensure_val(int(o.value)) for o in inst.operands[4:]]
                node = LIRNode(uid=fn.alloc_uid(), op=_GLSL450_MAP[ext_op], ty=res_ty, args=args_u)
                cur_bb.nodes.append(node)
                spv_to_uid[inst.result_id] = node.uid
                continue

    # Resolve OpPhi incoming values now that all blocks/SSA IDs are lowered
    for phi, val_ids, pred_label_ids in pending_phis:
        args_out: list[int] = []
        preds_out: list[int] = []
        for v, pl in zip(val_ids, pred_label_ids):
            if v in spv_to_uid:
                args_out.append(spv_to_uid[v])
                if pl in label_to_bb:
                    preds_out.append(label_to_bb[pl].bb_id)
        phi.args = args_out
        phi.phi_preds = preds_out if len(preds_out) == len(args_out) else None

    # Ensure terminal body block links to epilogue
    if len(body_blocks) == 1 and not body_blocks[0].succs:
        body_blocks[0].succs = [bb_epilogue.bb_id]

    # Emit fragment render-target BLEND epilogue for each Output Location
    if stage == "fragment" and output_vars and cov_uid is not None:
        ld_uids: list[tuple[int, int]] = []
        for idx, vid in enumerate(output_vars):
            _, pty, loc, _ = var_info[vid]
            rt_idx = loc if loc is not None else idx
            ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=pty, args=[var_sym_uid[vid]])
            bb_epilogue.nodes.append(ld)
            ld_uids.append((rt_idx, ld.uid))
        for rt_idx, ldu in ld_uids:
            c_rt = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text=f"{rt_idx} ({hex(rt_idx)})")
            desc = LIRNode(uid=fn.alloc_uid(), op="LD_BLEND_DESC", ty="i64", args=[c_rt.uid])
            blend = LIRNode(uid=fn.alloc_uid(), op="BLEND", ty="t8", args=[ldu, desc.uid, cov_uid])
            bb_epilogue.nodes.extend([c_rt, desc, blend])

    fn.blocks = [*body_blocks, bb_epilogue, bb_entry]
    return LIRModule(functions=[fn])


def lower_spirv_file_to_lir(path: str, entry_name: Optional[str] = None) -> LIRModule:
    """Parse a .spv file with mali_r54p3_cmpbe.spirv.parser and lift it directly to LIR."""
    return lower_spirv_module_to_lir(parse_spirv_file(path), entry_name=entry_name)
