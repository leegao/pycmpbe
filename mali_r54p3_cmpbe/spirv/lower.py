"""Direct SPIR-V -> CMPBE LIR frontend lifter built on mali_r54p3_cmpbe.spirv.parser.

Lifts parsed SPIR-V modules directly into #01 legalize_cfg LIR without oracle seeding.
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


def _spirv_pointer_pointee_lir_ty(mod: SpirvModule, ptr_ty_id: int) -> str:
    inst = mod.types.get(ptr_ty_id)
    if inst and inst.opname == "OpTypePointer" and len(inst.operands) >= 3:
        return _spirv_type_to_lir(mod, int(inst.operands[2].value))
    return "v4f32"


def _decoration_value(mod: SpirvModule, target_id: int, dec_name: str) -> Optional[int]:
    for name, params in mod.decorations.get(target_id, ()):
        if name == dec_name and params:
            return int(params[0])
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
}


def lower_spirv_module_to_lir(spv: SpirvModule, entry_name: Optional[str] = None) -> LIRModule:
    """Lift a parsed SpirvModule directly to an initial #01 legalize_cfg LIRModule."""
    stage = spv.detect_stage(entry_name) or "fragment"
    fn = LIRFunction(name="__start", next_uid=100, next_bb_id=5)

    # Canonical r54p3 #01 legalize_cfg 3-block skeleton:
    # bb.0 (id=4, succs=[bb.1]): shader body
    # bb.1 (id=3): output/blend epilogue
    # bb.2 (id=2, succs=[bb.0]): entry symbols + LD_COVERAGE
    bb_body = LIRBlock(bb_id=4, succs=[3])
    bb_epilogue = LIRBlock(bb_id=3, succs=[])
    bb_entry = LIRBlock(bb_id=2, succs=[4])

    # Collect module-scope OpVariable declarations (Input, Output, etc.)
    var_info: dict[int, tuple[str, str, Optional[int]]] = {}  # var_id -> (storage_class, pointee_lir_ty, location)
    input_vars: list[int] = []
    output_vars: list[int] = []

    for inst in spv.instructions:
        if inst.opname == "OpVariable" and inst.result_id is not None and inst.result_type_id is not None:
            sc = str(inst.operands[2].value)
            pointee_ty = _spirv_pointer_pointee_lir_ty(spv, inst.result_type_id)
            loc = _decoration_value(spv, inst.result_id, "Location")
            var_info[inst.result_id] = (sc, pointee_ty, loc)
            if sc == "Input":
                input_vars.append(inst.result_id)
            elif sc == "Output":
                output_vars.append(inst.result_id)

    # Emit entry-block SYMBOL nodes in SPIR-V declaration order (matching r54p3)
    var_sym_uid: dict[int, int] = {}
    for vid in input_vars:
        sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p1.ptr32")
        bb_entry.nodes.append(sym)
        var_sym_uid[vid] = sym.uid
    for vid in output_vars:
        sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p5.ptr64")
        bb_entry.nodes.append(sym)
        var_sym_uid[vid] = sym.uid

    cov_uid: Optional[int] = None
    if stage == "fragment":
        cov = LIRNode(uid=fn.alloc_uid(), op="LD_COVERAGE", ty="i16")
        bb_entry.nodes.append(cov)
        cov_uid = cov.uid

    # Lower entry function instructions
    ep = spv.detect_entry_point(entry_name)
    target_fn_id = ep.function_id if ep else None
    in_fn = False
    spv_to_uid: dict[int, int] = {}

    def ensure_val(spv_id: int) -> int:
        if spv_id in spv_to_uid:
            return spv_to_uid[spv_id]
        c_inst = spv.constants.get(spv_id)
        if c_inst is not None and c_inst.result_type_id is not None:
            cty = _spirv_type_to_lir(spv, c_inst.result_type_id)
            cn = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=cty, imm_text=_format_const_imm(spv, c_inst, cty))
            bb_body.nodes.append(cn)
            spv_to_uid[spv_id] = cn.uid
            return cn.uid
        raise KeyError(f"Unlowered SPIR-V SSA ID %{spv_id}")

    for inst in spv.instructions:
        if inst.opname == "OpFunction":
            in_fn = (target_fn_id is None or inst.result_id == target_fn_id)
            continue
        if inst.opname == "OpFunctionEnd":
            if in_fn:
                break
            continue
        if not in_fn:
            continue

        op = inst.opname
        if op == "OpLoad" and inst.result_id is not None and inst.result_type_id is not None:
            ptr_id = int(inst.operands[2].value)
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            sc, _, _ = var_info.get(ptr_id, ("Function", res_ty, None))
            if sc == "Input" and stage == "fragment" and ptr_id in var_sym_uid:
                # r54p3 smooth perspective varying interpolation mode = 80 (0x50); Flat = 0x0
                mode = 0 if _has_decoration(spv, ptr_id, "Flat") else 80
                mc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text=f"{mode} ({hex(mode)})")
                ld = LIRNode(uid=fn.alloc_uid(), op="LD_VAR", ty=res_ty, args=[var_sym_uid[ptr_id], mc.uid])
                bb_body.nodes.extend([mc, ld])
                spv_to_uid[inst.result_id] = ld.uid
            elif ptr_id in var_sym_uid:
                ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=res_ty, args=[var_sym_uid[ptr_id]])
                bb_body.nodes.append(ld)
                spv_to_uid[inst.result_id] = ld.uid

        elif op == "OpStore" and len(inst.operands) >= 2:
            ptr_id = int(inst.operands[0].value)
            val_id = int(inst.operands[1].value)
            if ptr_id in var_sym_uid:
                _, pty, _ = var_info[ptr_id]
                vuid = ensure_val(val_id)
                st = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty=pty, args=[var_sym_uid[ptr_id], vuid])
                bb_body.nodes.append(st)

        elif op in _BINOP_MAP and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            lhs = ensure_val(int(inst.operands[2].value))
            rhs = ensure_val(int(inst.operands[3].value))
            node = LIRNode(uid=fn.alloc_uid(), op=_BINOP_MAP[op], ty=res_ty, args=[lhs, rhs])
            bb_body.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid

        elif op == "OpFNegate" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_8", ty=res_ty, args=[src])
            bb_body.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid

        elif op == "OpBitcast" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            src = ensure_val(int(inst.operands[2].value))
            node = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty=res_ty, args=[src])
            bb_body.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid

        elif op == "OpSelect" and inst.result_id is not None and inst.result_type_id is not None:
            res_ty = _spirv_type_to_lir(spv, inst.result_type_id)
            cond = ensure_val(int(inst.operands[2].value))
            tv = ensure_val(int(inst.operands[3].value))
            fv = ensure_val(int(inst.operands[4].value))
            node = LIRNode(uid=fn.alloc_uid(), op="op_166", ty=res_ty, args=[tv, fv, cond])
            bb_body.nodes.append(node)
            spv_to_uid[inst.result_id] = node.uid

    # Emit fragment render-target BLEND epilogue for each Output Location
    if stage == "fragment" and output_vars and cov_uid is not None:
        ld_uids: list[tuple[int, int]] = []
        for idx, vid in enumerate(output_vars):
            _, pty, loc = var_info[vid]
            rt_idx = loc if loc is not None else idx
            ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=pty, args=[var_sym_uid[vid]])
            bb_epilogue.nodes.append(ld)
            ld_uids.append((rt_idx, ld.uid))
        for rt_idx, ldu in ld_uids:
            c_rt = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text=f"{rt_idx} ({hex(rt_idx)})")
            desc = LIRNode(uid=fn.alloc_uid(), op="LD_BLEND_DESC", ty="i64", args=[c_rt.uid])
            blend = LIRNode(uid=fn.alloc_uid(), op="BLEND", ty="t8", args=[ldu, desc.uid, cov_uid])
            bb_epilogue.nodes.extend([c_rt, desc, blend])

    fn.blocks = [bb_body, bb_epilogue, bb_entry]
    return LIRModule(functions=[fn])


def lower_spirv_file_to_lir(path: str, entry_name: Optional[str] = None) -> LIRModule:
    """Parse a .spv file with mali_r54p3_cmpbe.spirv.parser and lift it directly to LIR."""
    return lower_spirv_module_to_lir(parse_spirv_file(path), entry_name=entry_name)
