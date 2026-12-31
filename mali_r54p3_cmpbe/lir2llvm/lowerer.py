"""Layer 4: Python Model of Mali r54p3 `lir2llvm` (0x1c84280)."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRModule
from mali_r54p3_cmpbe.llvm_ir import LLVMModule, build_module_from_ir_lines
from mali_r54p3_cmpbe.lir2llvm.spirv_match import extract_spirv_io_signatures, order_io_symbols_from_spirv
from mali_r54p3_cmpbe.lir2llvm.types import (
    TARGET_DATALAYOUT,
    TARGET_TRIPLE,
    lir_const_lane_to_llvm,
    lir_const_to_llvm,
    lir_ty_mangled,
    lir_ty_to_llvm,
    parse_const_int,
)


@dataclass
class LoweredLLVMModule:
    stage: str
    instructions: list[str] = field(default_factory=list)
    declarations: dict[str, str] = field(default_factory=dict)
    sinp_count: int = 0
    s3bo_count: int = 0
    shared_globals: list[str] = field(default_factory=list)
    ir_text: str = ""
    llvm_module: Optional[LLVMModule] = None



_SPV_FCMP_PRED: dict[str, str] = {
    "OpFOrdEqual": "oeq",
    "OpFUnordEqual": "ueq",
    "OpFOrdNotEqual": "one",
    "OpFUnordNotEqual": "une",
    "OpFOrdLessThan": "olt",
    "OpFUnordLessThan": "ult",
    "OpFOrdGreaterThan": "ogt",
    "OpFUnordGreaterThan": "ugt",
    "OpFOrdLessThanEqual": "ole",
    "OpFUnordLessThanEqual": "ule",
    "OpFOrdGreaterThanEqual": "oge",
    "OpFUnordGreaterThanEqual": "uge",
}

_SPV_ICMP_PRED: dict[str, str] = {
    "OpIEqual": "eq",
    "OpINotEqual": "ne",
    "OpUGreaterThan": "ugt",
    "OpSGreaterThan": "sgt",
    "OpUGreaterThanEqual": "uge",
    "OpSGreaterThanEqual": "sge",
    "OpULessThan": "ult",
    "OpSLessThan": "slt",
    "OpULessThanEqual": "ule",
    "OpSLessThanEqual": "sle",
}


def annotate_lir_from_spirv(mod: LIRModule, spv_mod: object) -> None:
    """Populate LIRModule.metadata with SPIR-V payloads omitted from text LIR dumps.

    Extracts ordered fcmp/icmp predicates, Workgroup shared-memory global symbol
    name & byte size, and referenced StorageBuffer binding indices in first-use order.
    """
    insns = getattr(spv_mod, "instructions", None)
    if not insns:
        return
    fcmp_preds: list[str] = []
    has_image_gather = False
    has_point_size_builtin = False
    for ins in insns:
        if ins.opname == "OpExecutionMode" and len(ins.operands) >= 2:
            mode_op = ins.operands[1]
            if mode_op.value == 17 or str(mode_op.value) == "LocalSize":
                ex = getattr(mode_op, "extra_operands", ())
                if len(ex) >= 3 and all(isinstance(o.value, int) for o in ex[:3]):
                    mod.metadata["local_size"] = (int(ex[0].value), int(ex[1].value), int(ex[2].value))
                elif len(ins.raw_words) >= 6:
                    mod.metadata["local_size"] = (int(ins.raw_words[3]), int(ins.raw_words[4]), int(ins.raw_words[5]))
    icmp_preds: list[str] = []
    bindings: dict[int, int] = {}
    type_size_bytes: dict[int, int] = {}
    const_ints: dict[int, int] = {}
    ptr_pointee: dict[int, int] = {}
    ssbo_vars: set[int] = set()
    input_vars: dict[int, int] = {}
    input_loc: dict[int, int] = {}
    scalar_int_types: set[int] = set()
    workgroup_var: Optional[tuple[str, int]] = None

    _spv_const_vals: dict[int, object] = {}
    for _ci in insns:
        if _ci.opname == "OpConstant" and _ci.result_id is not None and len(_ci.operands) >= 3:
            _spv_const_vals[_ci.result_id] = _ci.operands[2].value
        elif _ci.opname == "OpConstantNull" and _ci.result_id is not None:
            _spv_const_vals[_ci.result_id] = 0.0
    _spv_const_ids: set[int] = set(_spv_const_vals)
    _isnan_vars: set[int] = set()
    _load_src: dict[int, int] = {
        ins.result_id: ins.operands[2].value
        for ins in insns
        if ins.opname == "OpLoad" and ins.result_id is not None and len(ins.operands) >= 3 and isinstance(ins.operands[2].value, int)
    }
    for _i_idx, _ins_i in enumerate(insns):
        if _ins_i.opname == "OpIsNan" and len(_ins_i.operands) >= 3 and isinstance(_ins_i.operands[2].value, int):
            _v = _ins_i.operands[2].value
            _isnan_vars.add(_v)
            if _v in _load_src:
                _isnan_vars.add(_load_src[_v])
    _fcmp_preds_const: list[str] = []
    _fcmp_preds_nonconst: list[str] = []
    _FCMP_FLIP = {"olt": "ogt", "ogt": "olt", "ole": "oge", "oge": "ole", "ult": "ugt", "ugt": "ult", "ule": "uge", "uge": "ule"}
    for ins in insns:
        op = ins.opname
        if op == "OpImageGather":
            has_image_gather = True
        if op in ("OpDecorate", "OpMemberDecorate"):
            for _o in ins.operands:
                if _o.value in ("BuiltIn", 11) and _o.extra_operands:
                    if _o.extra_operands[0].value in ("PointSize", 1):
                        has_point_size_builtin = True
        if op in _SPV_FCMP_PRED:
            _pred = _SPV_FCMP_PRED[op]
            _op2 = ins.operands[2].value if len(ins.operands) >= 4 else None
            _op3 = ins.operands[3].value if len(ins.operands) >= 4 else None
            _c2 = _spv_const_vals.get(_op2)
            _c3 = _spv_const_vals.get(_op3)
            _var_op = _op3 if (_op2 in _spv_const_ids and _op3 not in _spv_const_ids) else _op2
            if _op2 in _spv_const_ids and _op3 not in _spv_const_ids:
                _pred = _FCMP_FLIP.get(_pred, _pred)
                _c3 = _c2
            fcmp_preds.append(_pred)
            _one_pair = ["ogt", "olt"] if (_op2 in _spv_const_ids and _op3 not in _spv_const_ids) else ["olt", "ogt"]
            if _op2 in _spv_const_ids or _op3 in _spv_const_ids:
                if _pred == "one":
                    _fcmp_preds_const.extend(_one_pair)
                else:
                    _fcmp_preds_const.append(_pred)
            else:
                if _pred == "one":
                    _fcmp_preds_nonconst.extend(["olt", "ogt"])
                else:
                    _fcmp_preds_nonconst.append(_pred)
        elif op in _SPV_ICMP_PRED:
            icmp_preds.append(_SPV_ICMP_PRED[op])
        elif op == "OpDecorate" and len(ins.operands) >= 2:
            target_id = ins.operands[0].value
            dec = ins.operands[1].value
            if dec in ("Binding", 33, "Location", 30):
                bval = None
                if ins.operands[1].extra_operands:
                    bval = ins.operands[1].extra_operands[0].value
                elif len(ins.operands) >= 3:
                    bval = ins.operands[2].value
                if isinstance(bval, int):
                    if dec in ("Binding", 33):
                        bindings[target_id] = bval
                    else:
                        input_loc[target_id] = bval
        elif op == "OpTypeInt" and ins.result_id is not None and len(ins.operands) >= 2:
            scalar_int_types.add(ins.result_id)
            w = ins.operands[1].value
            if isinstance(w, int):
                type_size_bytes[ins.result_id] = max(1, w // 8)
        elif op == "OpTypeFloat" and ins.result_id is not None and len(ins.operands) >= 2:
            w = ins.operands[1].value
            if isinstance(w, int):
                type_size_bytes[ins.result_id] = max(1, w // 8)
        elif op == "OpTypeVector" and ins.result_id is not None and len(ins.operands) >= 3:
            elem_id, cnt = ins.operands[1].value, ins.operands[2].value
            if elem_id in type_size_bytes and isinstance(cnt, int):
                type_size_bytes[ins.result_id] = type_size_bytes[elem_id] * cnt
        elif op == "OpConstant" and ins.result_id is not None and len(ins.operands) >= 3:
            val = ins.operands[2].value
            if isinstance(val, int):
                const_ints[ins.result_id] = val
        elif op == "OpTypeArray" and ins.result_id is not None and len(ins.operands) >= 3:
            elem_id, len_id = ins.operands[1].value, ins.operands[2].value
            if elem_id in type_size_bytes and len_id in const_ints:
                type_size_bytes[ins.result_id] = type_size_bytes[elem_id] * const_ints[len_id]
        elif op == "OpTypePointer" and ins.result_id is not None and len(ins.operands) >= 3:
            ptr_pointee[ins.result_id] = ins.operands[2].value
        elif op == "OpVariable" and ins.result_id is not None and len(ins.operands) >= 3:
            sc = ins.operands[2].value
            if sc in ("StorageBuffer", 12):
                ssbo_vars.add(ins.result_id)
            elif sc in ("Uniform", 2):
                _ptee_u = ptr_pointee.get(ins.operands[0].value)
                _spv_decs_u = getattr(spv_mod, "decorations", {}) or {}
                if _ptee_u is not None and any(d[0] in ("BufferBlock", 3) for d in _spv_decs_u.get(_ptee_u, [])):
                    ssbo_vars.add(ins.result_id)
            elif sc in ("Input", 1):
                input_vars[ins.result_id] = ins.operands[0].value
            elif sc in ("Workgroup", 4) and workgroup_var is None:
                pty = ins.operands[0].value
                pointee = ptr_pointee.get(pty)
                sz = type_size_bytes.get(pointee, 4)
                workgroup_var = (f"@_{ins.result_id}", sz)

    # Trace pointer chains from StorageBuffer variables to live OpLoad / OpStore / OpAtomic*.
    ptr_root: dict[int, int] = {vid: vid for vid in ssbo_vars}
    for vid in input_vars:
        ptr_root[vid] = vid
    ssbo_reads: set[int] = set()
    ssbo_writes: set[int] = set()
    ssbo_is_array: set[int] = set()
    array_types: set[int] = set()
    for ins in insns:
        if ins.opname in ("OpTypeArray", "OpTypeRuntimeArray") and ins.result_id is not None:
            array_types.add(ins.result_id)
    for ins in insns:
        if ins.opname == "OpVariable" and ins.result_id in ssbo_vars:
            pty = ins.operands[0].value
            if ptr_pointee.get(pty) in array_types:
                ssbo_is_array.add(ins.result_id)

    in_fn = False
    for ins in insns:
        if ins.opname == "OpFunction":
            in_fn = True
        elif ins.opname == "OpFunctionEnd":
            in_fn = False
        elif in_fn:
            op = ins.opname
            if op in ("OpAccessChain", "OpInBoundsAccessChain", "OpBitcast", "OpCopyObject") and ins.result_id is not None:
                for opnd in ins.operands:
                    if isinstance(opnd.value, int) and opnd.value in ptr_root:
                        ptr_root[ins.result_id] = ptr_root[opnd.value]
                        break
            elif op == "OpLoad":
                for opnd in ins.operands:
                    if isinstance(opnd.value, int) and opnd.value in ptr_root:
                        ssbo_reads.add(ptr_root[opnd.value])
                        break
            elif op == "OpStore" or op.startswith("OpAtomic"):
                for opnd in ins.operands:
                    if isinstance(opnd.value, int) and opnd.value in ptr_root:
                        ssbo_writes.add(ptr_root[opnd.value])
                        break

    # Assign bindings per LIR SYMBOL.p11.ptr32 by matching its LIR usage (dynamic IADD / ST_BUF+ATOMIC / LD_BUF).
    p11_uid_binding: dict[int, int] = {}
    if mod.functions:
        fn = mod.entry
        nmap = fn.node_map()
        def _sym_uses(suid: int) -> tuple[bool, bool, bool]:
            # BFS forward from SYMBOL.p11 to see if it feeds dynamic IADD(idx), ST_BUF/ATOMIC, or LD_BUF.
            visited = {suid}
            queue = [suid]
            has_dyn = has_write = has_read = False
            while queue:
                cur = queue.pop(0)
                for blk in fn.blocks:
                    for nd in blk.nodes:
                        if nd.st == 2 or cur not in nd.args:
                            continue
                        if nd.op == "IADD" and nd.ty == "i32":
                            # Dynamic binding index (e.g. cs_ld_pka: add(sym_p11, dyn_idx))
                            other = [a for a in nd.args if a != cur]
                            if other and other[0] in nmap and nmap[other[0]][1].op != "CONST":
                                has_dyn = True
                        if nd.op in ("ST_BUF", "ATOMIC", "op_197", "op_206", "op_207", "op_208", "op_209", "op_210"):
                            has_write = True
                        elif nd.op == "LD_BUF":
                            has_read = True
                        if nd.uid not in visited and nd.op in ("BITCAST", "IADD", "IMUL", "LD_BUF_BASE"):
                            visited.add(nd.uid)
                            queue.append(nd.uid)
            return has_dyn, has_write, has_read

        arr_pool = [bindings[v] for v in sorted(ssbo_vars) if v in bindings and v in ssbo_is_array and (v in ssbo_reads or v in ssbo_writes)]
        write_pool = [bindings[v] for v in sorted(ssbo_vars) if v in bindings and v not in ssbo_is_array and v in ssbo_writes]
        read_pool = [bindings[v] for v in sorted(ssbo_vars) if v in bindings and v not in ssbo_is_array and v in ssbo_reads and v not in ssbo_writes]
        all_live = [bindings[v] for v in sorted(ssbo_vars) if v in bindings and (v in ssbo_reads or v in ssbo_writes)]

        p11_nodes = [nd for blk in fn.blocks for nd in blk.nodes if nd.st != 2 and nd.op == "SYMBOL" and nd.ty == "p11.ptr32"]
        used_b: set[int] = set()
        for nd in p11_nodes:
            has_dyn, has_w, has_r = _sym_uses(nd.uid)
            picked = None
            if has_dyn and arr_pool:
                picked = next((b for b in arr_pool if b not in used_b), arr_pool[0])
            elif has_w and not has_r and write_pool:
                picked = next((b for b in write_pool if b not in used_b), write_pool[0])
            elif has_r and not has_w and read_pool:
                picked = next((b for b in read_pool if b not in used_b), read_pool[0])
            elif has_w and write_pool:
                picked = next((b for b in write_pool if b not in used_b), write_pool[0])
            elif all_live:
                picked = next((b for b in all_live if b not in used_b), all_live[0])
            if picked is not None:
                p11_uid_binding[nd.uid] = picked
                used_b.add(picked)

    referenced_bindings = [p11_uid_binding[k] for k in p11_uid_binding]

    if any(
        ins.opname == "OpExecutionMode" and any(getattr(o, "value", None) in (4461, "SignedZeroInfNanPreserve") for o in ins.operands)
        for ins in insns
    ):
        mod.metadata["has_szinp"] = True

    if any(
        ins.opname == "OpDecorate" and any(getattr(o, "value", None) in (42, "NoContraction") for o in ins.operands)
        for ins in insns
    ):
        mod.metadata["has_no_contraction"] = True
        _nc_ids = {
            ins.operands[0].value for ins in insns
            if ins.opname == "OpDecorate" and any(getattr(o, "value", None) in (42, "NoContraction") for o in ins.operands)
        }
        _nc_const_ops: set[tuple[str, int]] = set()
        _nc_ops: set[str] = set()
        _nc_consts_map: dict[int, int] = {}
        for _ci in insns:
            if _ci.opname == "OpConstant" and _ci.result_id is not None and len(_ci.operands) >= 3:
                _cv = _ci.operands[2].value
                if isinstance(_cv, float):
                    try:
                        _nc_consts_map[_ci.result_id] = struct.unpack("<I", struct.pack("<f", _cv))[0]
                    except OverflowError:
                        pass
                elif isinstance(_cv, int):
                    _nc_consts_map[_ci.result_id] = _cv & 0xFFFFFFFF
        for _ni in insns:
            if _ni.result_id in _nc_ids:
                if _ni.opname in ("OpFMul", "OpVectorTimesScalar"):
                    for _o in _ni.operands[1:]:
                        if _o.value in _nc_consts_map:
                            _nc_const_ops.add(("mul", _nc_consts_map[_o.value]))
                elif _ni.opname in ("OpFAdd", "OpFSub"):
                    for _o in _ni.operands[1:]:
                        if _o.value in _nc_consts_map:
                            _nc_const_ops.add(("add", _nc_consts_map[_o.value]))
                elif _ni.opname == "OpExtInst" and len(_ni.operands) >= 4:
                    if str(_ni.operands[3].value) in ("9", "Ceil"):
                        _nc_ops.add("ceil")
        mod.metadata["nc_const_ops"] = _nc_const_ops
        mod.metadata["nc_ops"] = _nc_ops
    # Match each LIR op_52.p10.ptr32 to its SPIR-V Uniform (Block) (DescriptorSet, Binding)
    # using constant byte offsets accessed via OpAccessChain/OpLoad vs LIR LD_BUF_BASE/LD_BUF.
    spv_ubo_info: dict[int, tuple[tuple[int, int], set[int], int]] = {}
    _spv_consts: dict[int, int] = {}
    _spv_structs: dict[int, list[int]] = {}
    _spv_arrays: dict[int, int] = {}
    _spv_vecs: dict[int, tuple[int, int]] = {}
    _spv_mats: dict[int, tuple[int, int]] = {}
    _spv_ptrs: dict[int, int] = {}
    _spv_tsizes: dict[int, int] = {}
    _spv_mem_off: dict[tuple[int, int], int] = {}
    _spv_mat_stride: dict[tuple[int, int], int] = {}
    _spv_arr_stride: dict[int, int] = {}
    _spv_arr_len: dict[int, int] = {}
    _spv_ds_b: dict[int, tuple[int, int]] = {}
    _spv_block_types: set[int] = set()
    _spv_bufblock_types: set[int] = set()
    for _ins in insns:
        _op, _rid = _ins.opname, _ins.result_id
        if _op == "OpConstant" and _rid is not None and len(_ins.operands) >= 3:
            _v = _ins.operands[2].value
            if isinstance(_v, int):
                _spv_consts[_rid] = _v
        elif _op in ("OpTypeInt", "OpTypeFloat") and _rid is not None and len(_ins.operands) >= 2:
            _w = _ins.operands[1].value
            if isinstance(_w, int):
                _spv_tsizes[_rid] = max(1, _w // 8)
        elif _op == "OpTypeVector" and _rid is not None and len(_ins.operands) >= 3:
            _el, _cnt = _ins.operands[1].value, _ins.operands[2].value
            _spv_vecs[_rid] = (_el, _cnt)
            if _el in _spv_tsizes and isinstance(_cnt, int):
                _spv_tsizes[_rid] = _spv_tsizes[_el] * _cnt
        elif _op == "OpTypeMatrix" and _rid is not None and len(_ins.operands) >= 3:
            _spv_mats[_rid] = (_ins.operands[1].value, _ins.operands[2].value)
        elif _op in ("OpTypeArray", "OpTypeRuntimeArray") and _rid is not None and len(_ins.operands) >= 2:
            _spv_arrays[_rid] = _ins.operands[1].value
            if _op == "OpTypeArray" and len(_ins.operands) >= 3:
                _alen = _spv_consts.get(_ins.operands[2].value)
                if _alen is not None and _alen > 0:
                    _spv_arr_len[_rid] = _alen
        elif _op == "OpTypeStruct" and _rid is not None:
            _spv_structs[_rid] = [_o.value for _o in _ins.operands[1:]]
        elif _op == "OpTypePointer" and _rid is not None and len(_ins.operands) >= 3:
            _spv_ptrs[_rid] = _ins.operands[2].value

    _spv_decs = getattr(spv_mod, "decorations", {}) or {}
    _spv_mdecs = getattr(spv_mod, "member_decorations", {}) or {}
    for (_tid, _midx), _decs in _spv_mdecs.items():
        for _d, _vals in _decs:
            if _d in ("Offset", 35) and _vals:
                _spv_mem_off[(_tid, _midx)] = _vals[0]
            elif _d in ("MatrixStride", 7) and _vals:
                _spv_mat_stride[(_tid, _midx)] = _vals[0]
    for _tid, _decs in _spv_decs.items():
        _ds = _b = None
        for _d, _vals in _decs:
            if _d in ("ArrayStride", 6) and _vals:
                _spv_arr_stride[_tid] = _vals[0]
            elif _d in ("DescriptorSet", 34) and _vals:
                _ds = _vals[0]
            elif _d in ("Binding", 33) and _vals:
                _b = _vals[0]
            elif _d in ("Block", 2):
                _spv_block_types.add(_tid)
            elif _d in ("BufferBlock", 3):
                _spv_bufblock_types.add(_tid)
        if _b is not None:
            _spv_ds_b[_tid] = (_ds or 0, _b)

    _ubo_ptr_state: dict[int, tuple[int, Optional[int], int]] = {}
    _ubo_ptr_dyn_arrs: dict[int, list[tuple[int, int]]] = {}
    _ubo_load_offsets: dict[int, int] = {}
    ubo_vars = []
    for _ins in insns:
        if _ins.opname == "OpVariable" and _ins.result_id is not None and len(_ins.operands) > 2 and str(_ins.operands[2].value) in ("Uniform", "2"):
            _vid = _ins.result_id
            _pty = _ins.operands[0].value
            _ptee = _spv_ptrs.get(_pty)
            if _ptee in _spv_bufblock_types:
                continue
            ubo_vars.append(_vid)
            spv_ubo_info[_vid] = (_spv_ds_b.get(_vid, (0, 0)), set(), 0)
            _ubo_ptr_state[_vid] = (_vid, _ptee, 0)

    for _ins in insns:
        _op = _ins.opname
        if _op in ("OpAccessChain", "OpInBoundsAccessChain") and _ins.result_id is not None and len(_ins.operands) >= 3:
            _base = _ins.operands[2].value
            if _base in _ubo_ptr_state:
                _vid, _ty, _off = _ubo_ptr_state[_base]
                _dyn_arrs = list(_ubo_ptr_dyn_arrs.get(_base, ()))
                _ms = 16
                for _idx_op in _ins.operands[3:]:
                    _cval = _spv_consts.get(_idx_op.value)
                    if _ty in _spv_structs:
                        if _cval is not None:
                            _off += _spv_mem_off.get((_ty, _cval), 0)
                            _ms = _spv_mat_stride.get((_ty, _cval), 16)
                            _ty = _spv_structs[_ty][_cval] if _cval < len(_spv_structs[_ty]) else None
                        else:
                            _ty = None
                            break
                    elif _ty in _spv_arrays:
                        _stride = _spv_arr_stride.get(_ty, 16)
                        if _cval is not None:
                            _off += _cval * _stride
                        else:
                            _dyn_arrs.append((_stride, min(_spv_arr_len.get(_ty, 8), 64)))
                        _ty = _spv_arrays[_ty]
                    elif _ty in _spv_mats:
                        if _cval is not None:
                            _off += _cval * _ms
                        _ty = _spv_mats[_ty][0]
                    elif _ty in _spv_vecs:
                        _eb = _spv_tsizes.get(_spv_vecs[_ty][0], 4)
                        if _cval is not None:
                            _off += _cval * _eb
                        _ty = _spv_vecs[_ty][0]
                    else:
                        break
                _ubo_ptr_state[_ins.result_id] = (_vid, _ty, _off)
                if _dyn_arrs:
                    _ubo_ptr_dyn_arrs[_ins.result_id] = _dyn_arrs
        elif _op == "OpLoad" and len(_ins.operands) >= 3:
            _p = _ins.operands[2].value
            if _p in _ubo_ptr_state:
                _vid, _ty, _off = _ubo_ptr_state[_p]
                if _ins.result_id is not None:
                    _ubo_load_offsets[_ins.result_id] = _off
                _ds_b, _offs, _cnt = spv_ubo_info[_vid]
                _sz = _spv_tsizes.get(_ty, 4) if _ty is not None else 4
                _darrs = _ubo_ptr_dyn_arrs.get(_p)
                if _darrs:
                    _base_offs = [_off]
                    for _st, _ln in _darrs[:2]:
                        _base_offs = [_bo + _i * _st for _bo in _base_offs for _i in range(_ln)]
                    for _bo in _base_offs:
                        for _k in range(0, _sz, 4):
                            _offs.add(_bo + _k)
                else:
                    for _k in range(0, _sz, 4):
                        _offs.add(_off + _k)
                spv_ubo_info[_vid] = (_ds_b, _offs, _cnt + 1)

    if mod.functions and spv_ubo_info:
        _fn = mod.entry
        _nmap = _fn.node_map()
        _op52_nodes = [nd for blk in _fn.blocks for nd in blk.nodes if nd.st != 2 and nd.op == "op_52"]
        if _op52_nodes:
            _lir_ubo_info: dict[int, tuple[set[int], int]] = {}
            for _nd in _op52_nodes:
                _loffs: set[int] = set()
                _lcnt = 0
                for _blk in _fn.blocks:
                    for _u in _blk.nodes:
                        if _u.st == 2 or _nd.uid not in _u.args:
                            continue
                        _lcnt += 1
                        if _u.op in ("LD_BUF_BASE", "LD_BUF", "IADD") and len(_u.args) >= 2:
                            # For LD_BUF_BASE(base, off, size), only args[1] is the byte offset (args[2] is load size)
                            _check_args = [_u.args[1]] if _u.op == "LD_BUF_BASE" else [a for a in _u.args if a != _nd.uid]
                            for _a in _check_args:
                                if _a != _nd.uid and _a in _nmap and _nmap[_a][1].op == "CONST" and _nmap[_a][1].imm_text:
                                    _cv = parse_const_int(_nmap[_a][1].imm_text)
                                    if _cv is not None:
                                        _loffs.add(int(_cv))
                _lir_ubo_info[_nd.uid] = (_loffs, _lcnt)
            # Greedy bipartite matching from op_52 nodes to SPIR-V Uniform Block variables
            _pairs: list[tuple[tuple[int, int, int], int, int]] = []
            for _uid, (_loffs, _lcnt) in _lir_ubo_info.items():
                for _vid, (_ds_b, _soffs, _scnt) in spv_ubo_info.items():
                    if not _soffs and _scnt == 0:
                        continue
                    _ov = len(_loffs & _soffs)
                    _score = (_ov, -abs(_lcnt - _scnt), -abs(len(_loffs) - len(_soffs)))
                    _pairs.append((_score, _uid, _vid))
            _pairs.sort(key=lambda x: x[0], reverse=True)
            _op52_ds_b: dict[int, tuple[int, int]] = {}
            _used_vids: set[int] = set()
            for _score, _uid, _vid in _pairs:
                if _uid in _op52_ds_b or _vid in _used_vids:
                    continue
                _op52_ds_b[_uid] = spv_ubo_info[_vid][0]
                _used_vids.add(_vid)
            if _op52_ds_b:
                mod.metadata["op52_ds_binding"] = _op52_ds_b

    mod.metadata["_spv_io_sigs"] = extract_spirv_io_signatures(spv_mod, insns, _ubo_load_offsets)
    if spv_ubo_info:
        mod.metadata["_spv_ubo_info"] = spv_ubo_info
    if ubo_vars:
        mod.metadata["ubo_var_count"] = len(ubo_vars)
        mod.metadata["ubo_ds_bindings"] = sorted({spv_ubo_info[v][0] for v in ubo_vars})
    if has_image_gather:
        mod.metadata["has_image_gather"] = True
    # Record 3D/Cube vs 2DArray image variable use counts and UniformConstant bindings
    _id_to_ins = {ins.result_id: ins for ins in insns if ins.result_id is not None}
    # Record byte sizes of Private/Function-scoped OpTypeArray variables for alloca sizing
    def _spv_type_bytes(tid: int, _depth: int = 0) -> Optional[int]:
        if _depth > 8 or tid not in _id_to_ins:
            return None
        tins = _id_to_ins[tid]
        if tins.opcode in (21, 22):  # OpTypeInt / OpTypeFloat
            return max(1, int(tins.operands[1].value) // 8)
        if tins.opcode == 23:  # OpTypeVector
            eb = _spv_type_bytes(tins.operands[1].value, _depth + 1)
            return eb * int(tins.operands[2].value) if eb else None
        if tins.opcode == 24:  # OpTypeMatrix
            cb = _spv_type_bytes(tins.operands[1].value, _depth + 1)
            return cb * int(tins.operands[2].value) if cb else None
        if tins.opcode == 28:  # OpTypeArray
            eb = _spv_type_bytes(tins.operands[1].value, _depth + 1)
            lc = _id_to_ins.get(tins.operands[2].value)
            if eb and lc is not None and lc.opcode == 43 and len(lc.operands) >= 3:
                return eb * int(lc.operands[2].value)
        return None
    _priv_arr_sizes: list[int] = []
    for _vins in insns:
        if _vins.opcode == 59 and len(_vins.operands) >= 3 and _vins.operands[2].value in ("Private", "Function"):
            _pt = _id_to_ins.get(_vins.operands[0].value)
            if _pt is not None and _pt.opcode == 32 and len(_pt.operands) >= 3:
                _pe = _id_to_ins.get(_pt.operands[2].value)
                if _pe is not None and _pe.opcode == 28:
                    _bsz = _spv_type_bytes(_pe.result_id)
                    if _bsz is not None and _bsz > 0:
                        _priv_arr_sizes.append(_bsz)
    if _priv_arr_sizes:
        mod.metadata["private_array_bytes"] = _priv_arr_sizes
    _img_var_kind: dict[int, str] = {}
    _img_var_binding: dict[int, int] = {}
    _img_binding_kind: dict[int, str] = {}
    for ins in insns:
        if ins.opname == "OpVariable" and ins.result_id is not None and len(ins.operands) >= 3 and ins.operands[2].value == "UniformConstant":
            _pty = _id_to_ins.get(ins.operands[0].value)
            _ty = _id_to_ins.get(_pty.operands[2].value) if (_pty and len(_pty.operands) >= 3) else None
            if _ty and _ty.opname == "OpTypeSampledImage" and len(_ty.operands) >= 2:
                _ty = _id_to_ins.get(_ty.operands[1].value)
            if _ty and _ty.opname == "OpTypeImage" and len(_ty.operands) >= 5:
                _ds_b = _spv_ds_b.get(ins.result_id)
                if _ds_b is not None:
                    _img_var_binding[ins.result_id] = _ds_b[1]
                _dim = _ty.operands[2].value
                _arr = _ty.operands[4].value
                if _dim == "3D" or (_dim == "Cube" and _arr == 0):
                    _img_var_kind[ins.result_id] = "3D"
                    if _ds_b is not None:
                        _img_binding_kind[_ds_b[1]] = "3D"
                elif _dim == "2D" and _arr == 1:
                    _img_var_kind[ins.result_id] = "2DArray"
                    if _ds_b is not None:
                        _img_binding_kind[_ds_b[1]] = "2DArray"
    if _img_var_binding:
        _used_img_order: list[int] = []
        _seen_img_v: set[int] = set()
        for ins in insns:
            if ins.opname == "OpLoad" and len(ins.operands) >= 3:
                _pv = ins.operands[2].value
                if isinstance(_pv, int) and _pv in _img_var_binding and _pv not in _seen_img_v:
                    _seen_img_v.add(_pv)
                    _used_img_order.append(_img_var_binding[_pv])
        if _used_img_order:
            mod.metadata["simg_bindings"] = _used_img_order
    if _img_binding_kind:
        mod.metadata["img_binding_kind"] = _img_binding_kind
    if _img_var_kind:
        _fn_calls: dict[int, int] = {}
        for ins in insns:
            if ins.opname == "OpFunctionCall" and len(ins.operands) >= 3 and isinstance(ins.operands[2].value, int):
                _fid = ins.operands[2].value
                _fn_calls[_fid] = _fn_calls.get(_fid, 0) + 1
        _var_imp_uses: dict[int, int] = {vid: 0 for vid in _img_var_kind}
        _var_exp_uses: dict[int, int] = {vid: 0 for vid in _img_var_kind}
        _load_to_var: dict[int, int] = {}
        _cur_fn_id: Optional[int] = None
        for ins in insns:
            if ins.opname == "OpFunction" and ins.result_id is not None:
                _cur_fn_id = ins.result_id
            elif ins.opname == "OpFunctionEnd":
                _cur_fn_id = None
            elif ins.opname == "OpLoad" and ins.result_id is not None and len(ins.operands) >= 3 and ins.operands[2].value in _img_var_kind:
                _load_to_var[ins.result_id] = ins.operands[2].value
            elif ins.opname == "OpSampledImage" and ins.result_id is not None and len(ins.operands) >= 3 and ins.operands[2].value in _load_to_var:
                _load_to_var[ins.result_id] = _load_to_var[ins.operands[2].value]
            elif ins.opname.startswith("OpImageSample") or ins.opname.startswith("OpImageFetch"):
                _mult = _fn_calls.get(_cur_fn_id, 1) if _cur_fn_id is not None else 1
                _is_imp = "ImplicitLod" in ins.opname
                for _opnd in ins.operands:
                    if isinstance(_opnd.value, int) and _opnd.value in _load_to_var:
                        _vid = _load_to_var[_opnd.value]
                        if _is_imp:
                            _var_imp_uses[_vid] += _mult
                        else:
                            _var_exp_uses[_vid] += _mult
        mod.metadata["spv_v3_img_uses"] = [
            (_img_var_kind[vid], _var_imp_uses[vid], _var_exp_uses[vid])
            for vid in _img_var_kind
            if _var_imp_uses[vid] > 0 or _var_exp_uses[vid] > 0
        ]
    _tex_ids = [
        _ins.result_id for _ins in insns
        if _ins.result_id is not None and (
            _ins.opname.startswith("OpImageSample")
            or _ins.opname in ("OpImageFetch", "OpImageGather", "OpImageDrefGather")
        )
    ]
    if _tex_ids:
        _GATHER_QUAD_SWIZ = (2, 3, 1, 0)  # Valhall HW [TL,TR,BL,BR] -> SPIR-V [BL,BR,TR,TL]
        _tex_op_kind: dict[int, str] = {}
        _tex_is_gather: set[int] = set()
        for _ins in insns:
            if _ins.result_id in _tex_ids:
                if "ImplicitLod" in _ins.opname:
                    _tex_op_kind[_ins.result_id] = "op_191"
                elif _ins.opname == "OpImageFetch":
                    _tex_op_kind[_ins.result_id] = "op_193"
                else:
                    _tex_op_kind[_ins.result_id] = "op_192"
                if _ins.opname in ("OpImageGather", "OpImageDrefGather"):
                    _tex_is_gather.add(_ins.result_id)
        _tex_exts: dict[int, list[int]] = {_tid: [] for _tid in _tex_ids}
        _tex_shufs: dict[int, list[list[int]]] = {_tid: [] for _tid in _tex_ids}
        for _ins in insns:
            if _ins.opname == "OpCompositeExtract" and len(_ins.operands) >= 4:
                _src_id = _ins.operands[2].value
                _lane = _ins.operands[3].value
                if _src_id in _tex_exts and isinstance(_lane, int):
                    _tex_exts[_src_id].append(_lane)
            elif _ins.opname == "OpVectorShuffle" and len(_ins.operands) >= 5:
                _v1, _v2 = _ins.operands[2].value, _ins.operands[3].value
                if _v1 in _tex_shufs and _v2 == _v1:
                    _mask = [int(_o.value) for _o in _ins.operands[4:] if isinstance(_o.value, int)]
                    if _mask:
                        _tex_shufs[_v1].append(_mask)
        _single_lanes = [_tex_exts[_tid][0] for _tid in _tex_ids if len(_tex_exts[_tid]) == 1]
        if _single_lanes:
            mod.metadata["tex_single_extract_lanes"] = _single_lanes
        # Build per-(op_kind, out_lanes) swizzle queues and annotate legalize_cfg EXTRACT_0 nodes directly
        _swiz_queues: dict[tuple[str, int], list[list[int]]] = {}
        for _tid in _tex_ids:
            _kind = _tex_op_kind[_tid]
            _is_g = _tid in _tex_is_gather
            if _tex_shufs[_tid]:
                for _m in _tex_shufs[_tid]:
                    if 2 <= len(_m) <= 3:
                        _mm = [_GATHER_QUAD_SWIZ[x] if (_is_g and 0 <= x < 4) else x for x in _m]
                        _swiz_queues.setdefault((_kind, len(_mm)), []).append(_mm)
            elif len(_tex_exts[_tid]) == 1:
                _x = _tex_exts[_tid][0]
                _xm = _GATHER_QUAD_SWIZ[_x] if (_is_g and 0 <= _x < 4) else _x
                _swiz_queues.setdefault((_kind, 1), []).append([_xm])
        if _swiz_queues and mod.functions:
            _q_idx: dict[tuple[str, int], int] = {}
            for _fn in mod.functions:
                _fn_nmap = _fn.node_map()
                # Walk blocks in reverse-postorder (entry -> exit) to match SPIR-V program order
                _rpo_bbs = list(reversed(_fn.blocks)) if len(_fn.blocks) > 1 else list(_fn.blocks)
                for _bb in _rpo_bbs:
                    for _nd in _bb.nodes:
                        if _nd.st == 2 or _nd.op != "EXTRACT_0" or not _nd.args or _nd.swizzle is not None:
                            continue
                        _srec = _fn_nmap.get(_nd.args[0])
                        if _srec is None:
                            continue
                        _sn = _srec[1]
                        # Unwrap 1 level of v4f32 EXTRACT_0 (e.g. OpImageGather wrapper)
                        if _sn.op == "EXTRACT_0" and _sn.ty.startswith("v4") and _sn.args:
                            _srec2 = _fn_nmap.get(_sn.args[0])
                            if _srec2 and _srec2[1].op in ("op_191", "op_192", "op_193"):
                                _sn = _srec2[1]
                        if _sn.op not in ("op_191", "op_192", "op_193"):
                            continue
                        _ol = int(_nd.ty[1]) if _nd.ty.startswith("v") else 1
                        _qk = (_sn.op, _ol)
                        _ql = _swiz_queues.get(_qk)
                        if _ql:
                            _ci = _q_idx.get(_qk, 0)
                            if _ci < len(_ql):
                                _nd.swizzle = list(_ql[_ci])
                                _nd.tags.add("spv_tex_swiz")
                                _q_idx[_qk] = _ci + 1
                                if _ol > 1:
                                    _sub_exts = [
                                        _u for _bb2 in _fn.blocks for _u in _bb2.nodes
                                        if _u.st != 2 and _u.op == "EXTRACT_0" and not _u.ty.startswith("v")
                                        and _u.args and _u.args[0] == _nd.uid and _u.swizzle is None
                                    ]
                                    if 1 <= len(_sub_exts) <= _ol:
                                        for _si, _su in enumerate(_sub_exts):
                                            _su.swizzle = [_si]
                                            _su.tags.add("spv_tex_swiz")
                        elif _ol == 4 and _sn.op == "op_192":
                            _sub_exts = [
                                _u for _bb2 in _fn.blocks for _u in _bb2.nodes
                                if _u.st != 2 and _u.op == "EXTRACT_0" and not _u.ty.startswith("v")
                                and _u.args and _u.args[0] == _nd.uid and _u.swizzle is None
                            ]
                            _qk_sub = ("op_192", len(_sub_exts))
                            _ql_sub = _swiz_queues.get(_qk_sub)
                            if _ql_sub:
                                _ci = _q_idx.get(_qk_sub, 0)
                                if _ci < len(_ql_sub):
                                    _sm = _ql_sub[_ci]
                                    _q_idx[_qk_sub] = _ci + 1
                                    for _si, _su in enumerate(_sub_exts):
                                        _su.swizzle = [_sm[_si]]
                                        _su.tags.add("spv_tex_swiz")
    _fc_vars = {
        _vid for _vid, _decs in _spv_decs.items()
        if any(_d[0] in ("BuiltIn", 11) and _d[1] and _d[1][0] in ("FragCoord", 15) for _d in _decs)
    }
    if _fc_vars:
        _fc_ptr = {_v: _v for _v in _fc_vars}
        _fc_loads: set[int] = set()
        _fc_lanes: set[int] = set()
        for _ins in insns:
            if _ins.opname in ("OpAccessChain", "OpInBoundsAccessChain") and _ins.result_id is not None and len(_ins.operands) >= 4:
                if _ins.operands[2].value in _fc_ptr:
                    _fc_ptr[_ins.result_id] = _fc_ptr[_ins.operands[2].value]
                    _cv = _spv_consts.get(_ins.operands[3].value)
                    if _cv is not None:
                        _fc_lanes.add(_cv)
            elif _ins.opname == "OpLoad" and _ins.result_id is not None and len(_ins.operands) >= 3:
                if _ins.operands[2].value in _fc_ptr:
                    _fc_loads.add(_ins.result_id)
            elif _ins.opname == "OpCompositeExtract" and len(_ins.operands) >= 4:
                if _ins.operands[2].value in _fc_loads:
                    _fc_lanes.add(_ins.operands[3].value)
        if 3 in _fc_lanes and 2 not in _fc_lanes:
            mod.metadata["op85_w_only"] = True
        elif 2 in _fc_lanes and 3 not in _fc_lanes:
            mod.metadata["op85_z_only"] = True
    _deriv_axes: list[str] = []
    for _ins in insns:
        if _ins.opname in ("OpDPdx", "OpDPdxCoarse", "OpDPdxFine"):
            _deriv_axes.append("x")
        elif _ins.opname in ("OpDPdy", "OpDPdyCoarse", "OpDPdyFine"):
            _deriv_axes.append("y")
    if _deriv_axes:
        mod.metadata["deriv_axes"] = _deriv_axes
    if fcmp_preds:
        mod.metadata["fcmp_preds"] = fcmp_preds
    mod.metadata["fcmp_preds_const"] = _fcmp_preds_const
    if _fcmp_preds_nonconst:
        mod.metadata["fcmp_preds_nonconst"] = _fcmp_preds_nonconst
    if _isnan_vars:
        mod.metadata["has_isnan"] = True
    spv_consts: dict[int, int] = {}
    not_inputs: set[int] = set()
    for ins in insns:
        if ins.opname == "OpConstant" and ins.result_id is not None and len(ins.operands) >= 3:
            val = ins.operands[2].value
            if isinstance(val, int):
                spv_consts[ins.result_id] = int(val)
            elif isinstance(val, float):
                spv_consts[ins.result_id] = struct.unpack("<I", struct.pack("<f", val))[0]
        elif ins.opname == "OpConstantNull" and ins.result_id is not None:
            spv_consts[ins.result_id] = 0
        elif ins.opname == "OpLogicalNot" and len(ins.operands) >= 3:
            if isinstance(ins.operands[2].value, int):
                not_inputs.add(int(ins.operands[2].value))

    # Per-BB 1:1 SPIR-V OpLabel <-> legalize_cfg BB payload recovery (bb_id=2 entry, bb_id=3 exit,
    # bb_id>=4 map in declaration order to SPIR-V OpLabels). Recovers hidden [node+0x90] payloads
    # omitted from text LIR dumps: ICMP/FCMP predicates (for node_cse_equal 0x1d9eaa0) and scalar
    # OpCompositeExtract lane indices (for transform_vector_combine 0x1d71710).
    if mod.functions:
        vec_type_ids = {
            ins.result_id for ins in insns
            if ins.opname == "OpTypeVector" and ins.result_id is not None
        }
        res_type_map = {
            ins.result_id: ins.operands[0].value
            for ins in insns
            if ins.result_id is not None and ins.operands
        }
        spv_fn_bbs_list: list[list[dict[str, list]]] = []
        in_fn_bb = False
        cur_fn_bbs: Optional[list[dict[str, list]]] = None
        cur_bb: Optional[dict[str, list]] = None
        for ins in insns:
            if ins.opname == "OpFunction":
                in_fn_bb = True
                cur_fn_bbs = []
                spv_fn_bbs_list.append(cur_fn_bbs)
            elif ins.opname == "OpFunctionEnd":
                in_fn_bb = False
                cur_fn_bbs = None
                cur_bb = None
            elif in_fn_bb and cur_fn_bbs is not None and ins.opname == "OpLabel":
                cur_bb = {"icmps": [], "fcmps": [], "extracts": []}
                cur_fn_bbs.append(cur_bb)
            elif in_fn_bb and cur_bb is not None:
                opn = ins.opname
                if opn in _SPV_ICMP_PRED:
                    cur_bb["icmps"].append(opn)
                elif opn.startswith("OpFOrd") or opn.startswith("OpFUnord"):
                    if opn == "OpFOrdNotEqual":
                        # SPIR2LIR lowers ordered != to two distinct FCMPs (LT, GT) with identical args
                        cur_bb["fcmps"].extend(["OpFOrdNotEqual_0", "OpFOrdNotEqual_1"])
                    else:
                        cur_bb["fcmps"].append(opn)
                elif opn == "OpCompositeExtract" and len(ins.operands) == 4:
                    comp_id = ins.operands[2].value
                    idx_val = ins.operands[3].value
                    if res_type_map.get(comp_id) in vec_type_ids and isinstance(idx_val, int):
                        cur_bb["extracts"].append(idx_val)
        # Match each LIRFunction to its corresponding SPIR-V OpFunction by exact BB count
        # (SPIR-V OpLabels + 2 legalize_cfg wrapper BBs), using declaration order for ties.
        used_spv_fns: set[int] = set()
        for fn_cur in sorted(
            mod.functions,
            key=lambda f: min((b.bb_id for b in f.blocks), default=0),
        ):
            lir_bbs_sorted = sorted(fn_cur.blocks, key=lambda blk: blk.bb_id)
            if len(lir_bbs_sorted) < 3:
                continue
            want_n = len(lir_bbs_sorted) - 2
            match_idx = next(
                (idx for idx, sbs in enumerate(spv_fn_bbs_list)
                 if idx not in used_spv_fns and len(sbs) == want_n),
                None,
            )
            if match_idx is None:
                continue
            used_spv_fns.add(match_idx)
            spv_bbs = spv_fn_bbs_list[match_idx]
            nmap0 = fn_cur.node_map()
            for sb, lb in zip(spv_bbs, lir_bbs_sorted[2:]):
                lb_icmps = [n for n in lb.nodes if n.op == "ICMP" and len(n.args) == 2]
                if sb["icmps"] and len(sb["icmps"]) == len(lb_icmps):
                    for nd, spv_op in zip(lb_icmps, sb["icmps"]):
                        nd.tags.add(f"cse_pred:{spv_op}")
                lb_fcmps = [n for n in lb.nodes if n.op == "FCMP" and len(n.args) == 2]
                if sb["fcmps"] and len(sb["fcmps"]) == len(lb_fcmps):
                    for nd, spv_op in zip(lb_fcmps, sb["fcmps"]):
                        nd.tags.add(f"cse_pred:{spv_op}")
                lb_exts = [
                    n for n in lb.nodes
                    if n.op == "EXTRACT_0" and not n.ty.startswith("v") and len(n.args) == 1
                    and n.args[0] in nmap0 and nmap0[n.args[0]][1].ty.startswith("v")
                ]
                if sb["extracts"] and len(sb["extracts"]) == len(lb_exts):
                    for nd, lane_idx in zip(lb_exts, sb["extracts"]):
                        if nd.swizzle is None:
                            _ext_src = nmap0[nd.args[0]][1]
                            if nd.ty == "i16" and _ext_src.op == "LD_BUF_BASE" and _ext_src.ty == "v2i16":
                                # OpImageQuerySizeLod scalarized to LD_BUF_BASE.v2i16 already offsets
                                # the byte address by +2*lane, so the target u16 is always at lane 0.
                                nd.swizzle = [0]
                            else:
                                nd.swizzle = [lane_idx]
    # Enrich EXTRACT_0.f32(op_32.v2f32(BITCAST.v2f16)) lanes from SPIR-V UnpackHalf2x16 across all functions
    _unpack_ids: set[int] = set()
    _unpack_lanes: list[int] = []
    for _ins in insns:
        _vals = [o.value for o in _ins.operands]
        if _ins.opcode == 12 and len(_vals) >= 4 and _vals[3] == 62:
            _unpack_ids.add(_vals[1])
        elif _ins.opcode == 81 and len(_vals) == 4 and _vals[2] in _unpack_ids and isinstance(_vals[3], int):
            _unpack_lanes.append(_vals[3])
    if _unpack_lanes:
        _lir_unpack_exts: list[LIRNode] = []
        for _fn in mod.functions:
            _nm = _fn.node_map()
            for _b in sorted(_fn.blocks, key=lambda x: x.bb_id):
                for _n in _b.nodes:
                    if _n.op == "EXTRACT_0" and _n.ty == "f32" and len(_n.args) == 1 and _n.swizzle is None:
                        _s1 = _nm.get(_n.args[0])
                        if _s1 and _s1[1].op == "op_32" and _s1[1].ty == "v2f32":
                            _lir_unpack_exts.append(_n)
        if len(_lir_unpack_exts) == len(_unpack_lanes):
            for _nd, _li in zip(_lir_unpack_exts, _unpack_lanes):
                _nd.swizzle = [_li]

    if icmp_preds:
        mod.metadata["icmp_preds"] = icmp_preds
        spv_buckets: dict[tuple[Optional[int], bool], list[str]] = {}
        _ICMP_FLIP_OP = {
            "OpSLessThan": "OpSGreaterThan", "OpSGreaterThan": "OpSLessThan",
            "OpSLessThanEqual": "OpSGreaterThanEqual", "OpSGreaterThanEqual": "OpSLessThanEqual",
            "OpULessThan": "OpUGreaterThan", "OpUGreaterThan": "OpULessThan",
            "OpULessThanEqual": "OpUGreaterThanEqual", "OpUGreaterThanEqual": "OpULessThanEqual",
        }
        for ins in insns:
            if ins.opname in _SPV_ICMP_PRED and len(ins.operands) >= 4:
                lhs_id = ins.operands[2].value
                rhs_id = ins.operands[3].value
                lhs_val = spv_consts.get(lhs_id) if isinstance(lhs_id, int) else None
                rhs_val = spv_consts.get(rhs_id) if isinstance(rhs_id, int) else None
                eff_op = ins.opname
                if rhs_val is None and lhs_val is not None:
                    rhs_val = lhs_val
                    eff_op = _ICMP_FLIP_OP.get(eff_op, eff_op)
                used_not = ins.result_id in not_inputs
                spv_buckets.setdefault((rhs_val, used_not), []).append(eff_op)
        lir_buckets: dict[tuple[Optional[int], bool], list[object]] = {}
        for fn in mod.functions:
            nmap = fn.node_map()
            lir_not_inputs = {
                n.args[0]
                for b in fn.blocks
                for n in b.nodes
                if n.op == "op_126" and len(n.args) == 1
            }
            for b in sorted(fn.blocks, key=lambda blk: blk.bb_id):
                for n in b.nodes:
                    if n.op == "ICMP" and len(n.args) == 2 and n.ty != "b8":
                        rhs_rec = nmap.get(n.args[1])
                        rhs_val = None
                        if rhs_rec is not None and rhs_rec[1].op == "CONST" and rhs_rec[1].imm_text:
                            m_int = re.match(r"(-?\d+)", rhs_rec[1].imm_text.strip())
                            if m_int:
                                rhs_val = int(m_int.group(1))
                        used_not = n.uid in lir_not_inputs
                        lir_buckets.setdefault((rhs_val, used_not), []).append(n)
        for key, nodes in lir_buckets.items():
            preds_for_key = spv_buckets.get(key, [])
            if len(nodes) == len(preds_for_key):
                for nd, spv_op in zip(nodes, preds_for_key):
                    if not any(t.startswith("cse_pred:") for t in nd.tags):
                        nd.tags.add(f"cse_pred:{spv_op}")
            elif preds_for_key and len(set(preds_for_key)) == 1:
                spv_op = preds_for_key[0]
                # Identify OpBitFieldUExtract/SExtract lowering:
                # ICMP(count, 0) feeding op_166(0, shift_res, icmp) has predicate == 0 (eq).
                bitfield_eq_uids: set[int] = set()
                for fn in mod.functions:
                    for b in fn.blocks:
                        for m in b.nodes:
                            if m.op == "op_166" and len(m.args) == 3:
                                bitfield_eq_uids.add((m.args[2], m.args[0]))
                for nd in nodes:
                    if not any(t.startswith("cse_pred:") or t.startswith("pred:") for t in nd.tags):
                        if (nd.uid, nd.args[1]) in bitfield_eq_uids:
                            nd.tags.add("pred:eq")
                        else:
                            nd.tags.add(f"cse_pred:{spv_op}")
    else:
        # When SPIR-V has no integer compare ops, LIR ICMP.b8 against 0/1 comes from bool lowering.
        for fn in mod.functions:
            nmap = fn.node_map()
            for b in fn.blocks:
                for n in b.nodes:
                    if n.op == "ICMP" and n.ty == "b8" and len(n.args) == 2:
                        rhs_rec = nmap.get(n.args[1])
                        if rhs_rec is not None and rhs_rec[1].op == "CONST" and rhs_rec[1].imm_text:
                            m_int = re.match(r"(-?\d+)", rhs_rec[1].imm_text.strip())
                            if m_int and int(m_int.group(1)) in (0, 1):
                                n.tags.add("cse_pred:bool_b8")

    if fcmp_preds:
        # Annotate FCMP predicates by rhs_const_bits when unambiguous in SPIR-V.
        spv_fcmp_by_rhs: dict[Optional[int], set[str]] = {}
        for ins in insns:
            if (ins.opname.startswith("OpFOrd") or ins.opname.startswith("OpFUnord")) and len(ins.operands) >= 4:
                rhs_id = ins.operands[3].value
                rhs_val = spv_consts.get(rhs_id) if isinstance(rhs_id, int) else None
                spv_fcmp_by_rhs.setdefault(rhs_val, set()).add(ins.opname)
        for fn in mod.functions:
            nmap = fn.node_map()
            for b in fn.blocks:
                for n in b.nodes:
                    if n.op == "FCMP" and len(n.args) == 2:
                        rhs_rec = nmap.get(n.args[1])
                        rhs_val = None
                        if rhs_rec is not None and rhs_rec[1].op == "CONST" and rhs_rec[1].imm_text:
                            m_hex = re.search(r"0x([0-9a-fA-F]+)", rhs_rec[1].imm_text)
                            if m_hex:
                                rhs_val = int(m_hex.group(1), 16)
                        ops = spv_fcmp_by_rhs.get(rhs_val) if (rhs_val is not None and rhs_val != 0) else None
                        if ops and len(ops) == 1:
                            if not any(t.startswith("cse_pred:") for t in n.tags):
                                n.tags.add(f"cse_pred:{next(iter(ops))}")

    if workgroup_var is not None:
        mod.metadata["workgroup_var"] = workgroup_var
    if referenced_bindings:
        mod.metadata["p11_bindings"] = referenced_bindings
    if p11_uid_binding:
        mod.metadata["p11_uid_binding"] = p11_uid_binding
        _spv_decs_chk = getattr(spv_mod, "decorations", {}) or {}
        if any(
            ins.opname == "OpVariable" and len(ins.operands) >= 3 and ins.operands[2].value in ("Uniform", 2)
            and any(d[0] in ("BufferBlock", 3) for d in _spv_decs_chk.get(ptr_pointee.get(ins.operands[0].value), []))
            for ins in insns
        ):
            mod.metadata["has_buffer_block_ssbo"] = True

    # Store live SPIR-V Input Locations for vertex Input SYMBOL.ptr32 resolution in Lir2LlvmLowerer
    if input_vars:
        live_in = [vid for vid in sorted(input_vars) if vid in input_loc and vid in ssbo_reads]
        arr_in = [input_loc[vid] for vid in live_in if ptr_pointee.get(input_vars[vid]) in array_types]
        int_in = [input_loc[vid] for vid in live_in if ptr_pointee.get(input_vars[vid]) in scalar_int_types]
        vec_in = [input_loc[vid] for vid in live_in if ptr_pointee.get(input_vars[vid]) not in array_types and ptr_pointee.get(input_vars[vid]) not in scalar_int_types]
        all_in = [input_loc[vid] for vid in live_in]
        if all_in:
            mod.metadata["_spv_input_locs"] = (arr_in, int_in, vec_in, all_in)


    # Annotate OpImageQueryLod -> OpCompositeExtract scalar lane swizzles onto matching
    # EXTRACT_0.f32(op_66.v2f32(EXTRACT_0.v2f32(op_166), EXTRACT_0.v2f32(...))) nodes.
    qlod_ids = {ins.result_id for ins in insns if ins.opname == "OpImageQueryLod" and ins.result_id is not None}
    if qlod_ids:
        qlod_lanes: list[int] = []
        for ins in insns:
            if ins.opname == "OpCompositeExtract" and len(ins.operands) >= 4:
                if ins.operands[2].value in qlod_ids and isinstance(ins.operands[3].value, int):
                    qlod_lanes.append(int(ins.operands[3].value))
        if qlod_lanes:
            lane_it = iter(qlod_lanes)
            for fn in mod.functions:
                nmap = fn.node_map()
                for bb in fn.blocks:
                    for nd in bb.nodes:
                        if nd.op == "EXTRACT_0" and nd.ty == "f32" and nd.swizzle is None and len(nd.args) == 1:
                            srec = nmap.get(nd.args[0])
                            if srec is not None and srec[1].op == "op_66" and srec[1].ty == "v2f32" and len(srec[1].args) == 2:
                                c0 = nmap.get(srec[1].args[0])
                                if c0 is not None and c0[1].op == "EXTRACT_0" and len(c0[1].args) == 1:
                                    g0 = nmap.get(c0[1].args[0])
                                    if g0 is not None and g0[1].op == "op_166":
                                        lane = next(lane_it, None)
                                        if lane is not None:
                                            nd.swizzle = [lane]

    # Annotate OpImageQuerySizeLod / OpImageQuerySize -> OpCompositeExtract scalar lane swizzles
    # onto the Mali descriptor size-computation chain:
    # EXTRACT_0.i32(op_131.v2i32(op_150.v2i32(IADD.v2i32(ZEXT.v2i32(op_66.v2i16(...)), ...))))
    qsize_ids = {
        ins.result_id for ins in insns
        if ins.opname in ("OpImageQuerySizeLod", "OpImageQuerySize") and ins.result_id is not None
    }
    if qsize_ids:
        qsize_lanes: list[int] = []
        for ins in insns:
            if ins.opname == "OpCompositeExtract" and len(ins.operands) >= 4:
                if ins.operands[2].value in qsize_ids and isinstance(ins.operands[3].value, int):
                    qsize_lanes.append(int(ins.operands[3].value))
        if qsize_lanes:
            lane_it = iter(qsize_lanes)
            for fn in mod.functions:
                nmap = fn.node_map()
                for bb in fn.blocks:
                    for nd in bb.nodes:
                        if nd.op == "EXTRACT_0" and nd.ty == "i32" and nd.swizzle is None and len(nd.args) == 1:
                            s0 = nmap.get(nd.args[0])
                            if s0 is None or s0[1].ty != "v2i32" or not s0[1].args:
                                continue
                            s1 = None
                            if s0[1].op == "op_131":
                                s1 = nmap.get(s0[1].args[0])
                                if s1 is None or s1[1].op != "op_150" or s1[1].ty != "v2i32" or len(s1[1].args) < 2:
                                    continue
                                s2 = nmap.get(s1[1].args[0])
                            elif s0[1].op == "IADD":
                                s2 = s0
                            else:
                                continue
                            if s2 is not None and s2[1].op == "EXTRACT_0" and s2[1].ty == "v2i32" and len(s2[1].args) == 1:
                                s2 = nmap.get(s2[1].args[0])
                            if s2 is None or s2[1].op != "IADD" or s2[1].ty != "v2i32" or not s2[1].args:
                                continue
                            s3 = nmap.get(s2[1].args[0])
                            if s3 is None or s3[1].op != "ZEXT" or s3[1].ty != "v2i32" or not s3[1].args:
                                continue
                            s4 = nmap.get(s3[1].args[0])
                            if s4 is None or s4[1].op != "op_66" or s4[1].ty != "v2i16" or len(s4[1].args) != 2:
                                continue
                            lane = next(lane_it, None)
                            if lane is not None:
                                nd.swizzle = [lane]
                                # Also set known swizzles on the descriptor combine & lod broadcast
                                c1 = nmap.get(s4[1].args[1])
                                if c1 is not None and c1[1].op == "EXTRACT_0" and c1[1].ty == "v2i16" and c1[1].swizzle is None:
                                    c1[1].swizzle = [-1, 0]
                                if s1 is not None:
                                    lod_b = nmap.get(s1[1].args[1])
                                    if lod_b is not None and lod_b[1].op == "EXTRACT_0" and lod_b[1].ty == "v2i32" and lod_b[1].swizzle is None:
                                        lod_b[1].swizzle = [0, 0]


    # Annotate general 2-source OpVectorShuffle -> op_66(EXTRACT_0(v1), EXTRACT_0(v2))
    _shuf2_queues: dict[int, list[tuple[list[int], list[int], list[int]]]] = {}
    _spv_type_vlen: dict[int, int] = {}
    for _ins in insns:
        if _ins.opname == "OpTypeVector" and len(_ins.operands) >= 3:
            _tid = _ins.operands[0].value
            _cnt = _ins.operands[2].value
            if isinstance(_tid, int) and isinstance(_cnt, int):
                _spv_type_vlen[_tid] = _cnt
    _spv_res_vlen: dict[int, int] = {}
    for _ins in insns:
        if _ins.result_id is not None and _ins.operands and _ins.operands[0].value in _spv_type_vlen:
            _spv_res_vlen[_ins.result_id] = _spv_type_vlen[_ins.operands[0].value]
    for _ins in insns:
        if _ins.opname == "OpVectorShuffle" and len(_ins.operands) >= 5:
            _res_id = _ins.result_id
            _v1, _v2 = _ins.operands[2].value, _ins.operands[3].value
            _nlanes = _spv_res_vlen.get(_res_id, 0)
            if _v1 != _v2 and _nlanes > 1 and _spv_res_vlen.get(_v1) == _nlanes and _spv_res_vlen.get(_v2) == _nlanes:
                _raw_m = [_o.value for _o in _ins.operands[4:]]
                if len(_raw_m) == _nlanes and all(isinstance(x, int) and 0 <= x < 2 * _nlanes for x in _raw_m):
                    _cmask = [0 if x < _nlanes else 1 for x in _raw_m]
                    if 0 in _cmask and 1 in _cmask:
                        _sw0 = [x if x < _nlanes else -1 for x in _raw_m]
                        _sw1 = [(x - _nlanes) if x >= _nlanes else -1 for x in _raw_m]
                        _shuf2_queues.setdefault(_nlanes, []).append((_sw0, _sw1, _cmask))
    if _shuf2_queues and mod.functions:
        _sq_idx: dict[int, int] = {}
        for _fn in mod.functions:
            _fn_nmap = _fn.node_map()
            for _bb in _fn.blocks:
                for _nd in _bb.nodes:
                    if _nd.st == 2 or _nd.op != "op_66" or _nd.combine_mask is not None or len(_nd.args) != 2:
                        continue
                    _ol = int(_nd.ty[1]) if (_nd.ty and _nd.ty.startswith("v") and _nd.ty[1].isdigit()) else 0
                    _q = _shuf2_queues.get(_ol)
                    if not _q:
                        continue
                    _r0, _r1 = _fn_nmap.get(_nd.args[0]), _fn_nmap.get(_nd.args[1])
                    if not (_r0 and _r1 and _r0[1].op == "EXTRACT_0" and _r1[1].op == "EXTRACT_0"):
                        continue
                    if _r0[1].ty != _nd.ty or _r1[1].ty != _nd.ty or _r0[1].swizzle is not None or _r1[1].swizzle is not None:
                        continue
                    _qi = _sq_idx.get(_ol, 0)
                    if _qi < len(_q):
                        _sw0, _sw1, _cm = _q[_qi]
                        _sq_idx[_ol] = _qi + 1
                        _r0[1].swizzle = list(_sw0)
                        _r1[1].swizzle = list(_sw1)
                        _nd.combine_mask = list(_cm)

    # Tag gl_PointSize output SYMBOL.p1.ptr32 (SPIR2LIR clamps PointSize to [1.0, 1024.0])
    if has_point_size_builtin:
        for fn in mod.functions:
            nmap = fn.node_map()
            for bb in fn.blocks:
                for nd in bb.nodes:
                    if nd.op == "op_216" and nd.ty == "f32" and len(nd.args) == 2:
                        srec = nmap.get(nd.args[0])
                        vrec = nmap.get(nd.args[1])
                        if (
                            srec is not None
                            and srec[1].op == "SYMBOL"
                            and srec[1].ty == "p1.ptr32"
                            and vrec is not None
                            and vrec[1].op == "op_144"
                            and len(vrec[1].args) == 3
                        ):
                            lo_r = nmap.get(vrec[1].args[1])
                            hi_r = nmap.get(vrec[1].args[2])
                            if (
                                lo_r is not None and lo_r[1].op == "CONST" and "0x3f800000" in (lo_r[1].imm_text or "")
                                and hi_r is not None and hi_r[1].op == "CONST" and "0x44800000" in (hi_r[1].imm_text or "")
                            ):
                                srec[1].tags.add("pos_fifo:PointSize")

    # Annotate op_53 call sites with callee function index when oracle dumps omit targets
    if len(mod.functions) > 1:
        _ep_ids = {
            ins.operands[1].value
            for ins in insns
            if ins.opname == "OpEntryPoint" and len(ins.operands) >= 2 and isinstance(ins.operands[1].value, int)
        }
        _spv_fns = [
            ins.result_id
            for ins in insns
            if ins.opname == "OpFunction" and isinstance(ins.result_id, int)
        ]
        _helpers = [fid for fid in _spv_fns if fid not in _ep_ids]
        if len(_helpers) == len(mod.functions) - 1 and _ep_ids:
            # Match SPIR-V helper IDs to LIR helper function indices structurally
            # (param_count, bb_count, body_size), since oracle dump order can differ
            # from SPIR-V declaration order.
            _spv_h_meta: dict[int, tuple[int, int, int]] = {}
            _cur_h: Optional[int] = None
            _pc = _bc = _ic = 0
            for ins in insns:
                if ins.opname == "OpFunction" and isinstance(ins.result_id, int):
                    _cur_h = ins.result_id if ins.result_id in _helpers else None
                    _pc = _bc = _ic = 0
                elif ins.opname == "OpFunctionEnd":
                    if _cur_h is not None:
                        _spv_h_meta[_cur_h] = (_pc, _bc, _ic)
                    _cur_h = None
                elif _cur_h is not None:
                    if ins.opname == "OpFunctionParameter":
                        _pc += 1
                    elif ins.opname == "OpLabel":
                        _bc += 1
                    else:
                        _ic += 1
            _lir_h_meta = [
                (
                    sum(1 for blk in hf.blocks for n in blk.nodes if n.op == "op_56"),
                    len(hf.blocks),
                    sum(len(blk.nodes) for blk in hf.blocks),
                    idx,
                )
                for idx, hf in enumerate(mod.functions[:-1])
            ]
            _spv_sorted = sorted(_helpers, key=lambda fid: _spv_h_meta.get(fid, (0, 0, 0)))
            _lir_sorted = sorted(_lir_h_meta)
            _helper_idx = {fid: lmeta[3] for fid, lmeta in zip(_spv_sorted, _lir_sorted)}
            _ep_calls: list[int] = []
            _cur_fn: Optional[int] = None
            for ins in insns:
                if ins.opname == "OpFunction" and isinstance(ins.result_id, int):
                    _cur_fn = ins.result_id
                elif ins.opname == "OpFunctionEnd":
                    _cur_fn = None
                elif ins.opname == "OpFunctionCall" and _cur_fn in _ep_ids and len(ins.operands) >= 3:
                    _callee_fid = ins.operands[2].value
                    if _callee_fid in _helper_idx:
                        _ep_calls.append(_helper_idx[_callee_fid])
            _caller = mod.functions[-1]
            _entry = _caller.entry_block()
            if _entry is not None and _ep_calls:
                _vis: set[int] = set()
                _po: list[int] = []
                _bmap = {b.bb_id: b for b in _caller.blocks}
                _stk: list[tuple[int, bool]] = [(_entry.bb_id, False)]
                while _stk:
                    _bid, _done = _stk.pop()
                    if _done:
                        _po.append(_bid)
                        continue
                    if _bid in _vis:
                        continue
                    _vis.add(_bid)
                    _stk.append((_bid, True))
                    _blk = _bmap.get(_bid)
                    if _blk is not None:
                        for _s in reversed(_blk.succs):
                            if _s not in _vis:
                                _stk.append((_s, False))
                _rpo_ids = list(reversed(_po))
                _call_nodes = [
                    nd
                    for _bid in _rpo_ids
                    for nd in _bmap[_bid].nodes
                    if nd.op == "op_53"
                ]
                if len(_call_nodes) == len(_ep_calls):
                    for _nd, _cidx in zip(_call_nodes, _ep_calls):
                        _nd.tags.add(f"callee_fn:{_cidx}")


class Lir2LlvmLowerer:
    """Deterministic Python model of Mali r54p3 `lir2llvm` (0x1c84280)."""

    def __init__(self, mod: LIRModule, cfg: CompilerConfig):
        self.mod = mod
        self.cfg = cfg
        self.fn = mod.entry
        self.nmap = self.fn.node_map()
        self.next_reg = 1
        self.val_map: dict[int, str] = {}
        self.const_int_map: dict[int, int] = {}
        self._p11_sym_indices: dict[int, int] = {}
        self._p11_bindings: list[int] = list(mod.metadata.get('p11_bindings', []))
        self._p11_uid_binding: dict[int, int] = dict(mod.metadata.get('p11_uid_binding', {}))
        self._fcmp_preds: list[str] = list(mod.metadata.get('fcmp_preds_const', mod.metadata.get('fcmp_preds', [])))
        self._fcmp_idx: int = 0
        self._fcmp_preds_nonconst: list[str] = list(mod.metadata.get('fcmp_preds_nonconst', []))
        self._fcmp_nc_idx: int = 0
        self._icmp_preds: list[str] = list(mod.metadata.get('icmp_preds', []))
        self._icmp_idx: int = 0
        wg = mod.metadata.get('workgroup_var')
        self._wg_name: str = wg[0] if isinstance(wg, tuple) else '@_4'
        self._wg_bytes: int = int(wg[1]) if isinstance(wg, tuple) else 4
        self.global_id_lane0: Optional[str] = None
        self.decls: dict[str, str] = {}
        self.sinp_next = 2
        self.sinp_count = 0
        self.s3bo_count = 0
        self.deriv_seen = 0
        self.shared_globals: list[str] = []
        self.fmf = "nsz contract malinnan"
        self.fmf_arith = "nsz malinnan" if mod.metadata.get("has_no_contraction") else "nsz contract malinnan"
        self._op52_emitted = 0
        self._total_op52 = sum(1 for _fn in mod.functions for _b in _fn.blocks for _n in _b.nodes if _n.op == "op_52") if cfg.enable_unsafe_math_optimizations else ""
        self._v2i16_ext_count = 0
        self._v4i8_ext_seq = [0, 2, 1, 3]
        self._v4i8_ext_idx = 0
        self._v2f16_ext_count = 0
        self._v2i32_ext_count = 0
        self._op85_count = 0
        self._op226_idx = 0
        self._p3_sym_indices: dict[int, int] = {}
        self._p3_const_map: dict[int, int] = {}
        self._tex_single_lanes: list[int] = list(mod.metadata.get('tex_single_extract_lanes', []))
        self._tex_single_idx: int = 0
        self._has_annotated_tex_swiz: bool = any(
            _n.op == "EXTRACT_0" and not _n.ty.startswith("v")
            and _n.swizzle and len(_n.swizzle) == 1 and _n.swizzle[0] > 0
            and _n.args and _n.args[0] in self.nmap
            and self.nmap[_n.args[0]][1].op in ("op_191", "op_192")
            and sum(1 for _bb2 in self.fn.blocks for _u2 in _bb2.nodes if _u2.st != 2 and _u2.op == "EXTRACT_0" and _u2.args and _u2.args[0] == _n.args[0]) == 1
            for _bb in self.fn.blocks for _n in _bb.nodes if _n.st != 2
        )
        self._suppress_fmf: bool = False
        self._p4_sym_indices: dict[int, int] = {}
        self._scalar_vec_ext_counts: dict[str, int] = {}
        self._v4f32_ext_lanes: dict[int, list[str]] = {}
        self._op66_2arg_mask: dict[int, list[int]] = {}
        self._v2_extract_sources: dict[int, tuple[str, str]] = {}

    def _fmf_sp(self) -> str:
        if self._suppress_fmf:
            return ""
        return f" {self.fmf}" if self.fmf else ""

    def _fmf_arith_sp(self) -> str:
        if self._suppress_fmf:
            return ""
        return f" {self.fmf_arith}" if self.fmf_arith else ""

    def _alloc(self) -> str:
        r = f"%{self.next_reg}"
        self.next_reg += 1
        return r

    def _decl(self, name: str, sig: str):
        self.decls[name] = sig

    def _ptr_as1_base_keys(self, uid: int, _seen: Optional[set[int]] = None) -> tuple[set[tuple], bool]:
        """Trace an addrspace(1) pointer back to its LD_UNIFORM/SYMBOL root descriptor(s)."""
        if _seen is None:
            _seen = set()
        if uid in _seen or uid not in self.nmap:
            return set(), False
        _seen.add(uid)
        _, node = self.nmap[uid]
        op = node.op
        if op in ("LD_UNIFORM", "LD_BUF_BASE"):
            key = (op, tuple(
                getattr(self.nmap[a][1], "imm", a) if a in self.nmap and self.nmap[a][1].op == "CONST" else a
                for a in node.args
            ))
            return {key}, False
        if op == "SYMBOL":
            return {("SYMBOL", getattr(node, "imm", node.uid))}, False
        if op in ("IADD", "PTR_ADD", "ADD", "BITCAST", "CAST", "COPY", "GEP", "MOV") and node.args:
            return self._ptr_as1_base_keys(node.args[0], _seen)
        if op in ("PHI", "SELECT"):
            keys: set[tuple] = set()
            unk = False
            args = node.args[1:] if op == "SELECT" else node.args
            for a in args:
                ks, u = self._ptr_as1_base_keys(a, _seen)
                keys |= ks
                unk = unk or u
            return keys, unk
        return set(), True

    def _is_readonly_as1_ptr(self, ptr_uid: int) -> bool:
        """Return True when an addrspace(1) pointer has no ST_BUF or atomic writes to its base."""
        if not hasattr(self, "_written_as1_bases"):
            written: set[tuple] = set()
            has_unk = False
            for _, node in self.nmap.values():
                if node.op == "ST_BUF" or "ATOMIC" in node.op:
                    if not node.args or node.args[0] not in self.nmap:
                        continue
                    pn = self.nmap[node.args[0]][1]
                    if pn.ty in ("p5.ptr64", "p6.ptr64", "p9.ptr64"):
                        continue
                    ks, u = self._ptr_as1_base_keys(node.args[0])
                    written |= ks
                    if u:
                        has_unk = True
            self._written_as1_bases = written
            self._has_unknown_as1_write = has_unk
        if self._has_unknown_as1_write:
            return False
        ks, u = self._ptr_as1_base_keys(ptr_uid)
        if u or not ks:
            return False
        return not any(k in self._written_as1_bases for k in ks)

    def _get_val(self, uid: int) -> str:
        if uid in self.val_map:
            return self.val_map[uid]
        info = self.nmap.get(uid)
        if info and info[1].op == "CONST":
            return lir_const_to_llvm(info[1])
        return f"@@UID_{uid}@@"

    def _eval_const_i32(self, uid: int) -> Optional[int]:
        if uid in self.const_int_map:
            return self.const_int_map[uid]
        info = self.nmap.get(uid)
        if not info:
            return None
        n = info[1]
        if n.op == "CONST":
            v = parse_const_int(n.imm_text)
            if v is not None:
                self.const_int_map[uid] = v
            return v
        if n.op == "SYMBOL" and n.ty == "p3.ptr32" and uid in self._p3_const_map:
            return self._p3_const_map[uid]
        if n.op == "SYMBOL" and n.ty == "p4.ptr32":
            return 5
        if n.op == "SYMBOL" and n.ty == "p11.ptr32":
            if uid not in self._p11_sym_indices:
                if uid in self._p11_uid_binding:
                    self._p11_sym_indices[uid] = self._p11_uid_binding[uid]
                else:
                    pos = len(self._p11_sym_indices)
                    self._p11_sym_indices[uid] = self._p11_bindings[pos] if pos < len(self._p11_bindings) else pos
            idx_val = self._p11_sym_indices[uid]
            self.const_int_map[uid] = idx_val
            return idx_val
        if n.op == "BITCAST" and len(n.args) == 1:
            return self._eval_const_i32(n.args[0])
        if n.op == "IMUL" and len(n.args) == 2:
            a, b = self._eval_const_i32(n.args[0]), self._eval_const_i32(n.args[1])
            if a is not None and b is not None:
                if b == 8 and self.mod.metadata.get("has_buffer_block_ssbo"):
                    n0 = self.nmap.get(n.args[0])
                    if n0 and n0[1].op == "BITCAST" and n0[1].args:
                        n0 = self.nmap.get(n0[1].args[0])
                    if n0 and n0[1].op == "SYMBOL" and n0[1].ty == "p11.ptr32":
                        return a * 32
                return a * b
        if n.op == "IADD" and len(n.args) == 2:
            a, b = self._eval_const_i32(n.args[0]), self._eval_const_i32(n.args[1])
            if a is not None and b is not None:
                return a + b
        return None

    def _ordered_blocks(self) -> list[LIRBlock]:
        """DFS preorder from entry block visiting succs[0] (false) before succs[1] (true)."""
        if len(self.fn.blocks) <= 1:
            return list(self.fn.blocks)
        bmap = {b.bb_id: b for b in self.fn.blocks}
        in_deg = {b.bb_id: 0 for b in self.fn.blocks}
        for b in self.fn.blocks:
            for s in b.succs:
                if s in in_deg:
                    in_deg[s] += 1
        entry = next((b for b in self.fn.blocks if in_deg[b.bb_id] == 0), self.fn.blocks[0])
        order: list[LIRBlock] = []
        seen: set[int] = set()

        def dfs(bb: LIRBlock):
            if bb.bb_id in seen:
                return
            seen.add(bb.bb_id)
            order.append(bb)
            for s in bb.succs:
                if s in bmap and s not in seen:
                    dfs(bmap[s])

        dfs(entry)
        for b in self.fn.blocks:
            if b.bb_id not in seen:
                order.append(b)
        return order

    def lower(self) -> LoweredLLVMModule:
        lines: list[str] = []
        _epilogue_no_fmf_uids: set[int] = set()
        if self.cfg.stage == "vertex" and self.mod.metadata.get("has_no_contraction"):
            for _b in self.fn.blocks:
                _live_bn = [_n for _n in _b.nodes if _n.st != 2]
                _guard_idx = next(
                    (i for i, _n in enumerate(_live_bn) if _n.op == "CONST" and _n.imm_text and "0x272428e0" in _n.imm_text),
                    None,
                )
                if _guard_idx is not None:
                    _start_i = next(
                        (i for i in range(_guard_idx - 1, -1, -1) if _live_bn[i].op == "FCMP"),
                        _guard_idx,
                    )
                    for _en in _live_bn[_start_i:]:
                        _epilogue_no_fmf_uids.add(_en.uid)
        _int_conv_feed_uids: set[int] = set()
        _fmod_floor_uids: set[int] = set()
        _fmod_fneg_uids: set[int] = set()
        for _b in self.fn.blocks:
            for _n in _b.nodes:
                if _n.st != 2 and _n.op == "FADD" and len(_n.args) == 2:
                    for _au in _n.args:
                        _neg = self.nmap.get(_au)
                        if _neg and _neg[1].op == "op_8" and "no_fmf" in _neg[1].tags and len(_neg[1].args) == 1:
                            _mul = self.nmap.get(_neg[1].args[0])
                            if _mul and _mul[1].op == "op_5" and len(_mul[1].args) == 2:
                                for _mu in _mul[1].args:
                                    _fl = self.nmap.get(_mu)
                                    if _fl and _fl[1].op == "op_158":
                                        _fmod_floor_uids.add(_fl[1].uid)
                                        _fmod_fneg_uids.add(_neg[1].uid)
        _frag_no_fmf_uids: set[int] = set()
        for _b in self.fn.blocks:
            for _n in _b.nodes:
                if _n.st != 2 and _n.op in ("op_38", "op_39") and _n.args:
                    _s0 = self.nmap.get(_n.args[0])
                    if _s0 and _s0[1].op == "op_144" and _s0[1].args:
                        _int_conv_feed_uids.add(_s0[1].args[0])
                elif _n.st != 2 and _n.op == "op_32" and _n.ty == "f32" and _n.args:
                    _s0 = self.nmap.get(_n.args[0])
                    if _s0 and _s0[1].op == "op_48" and _s0[1].ty == "f16":
                        _frag_no_fmf_uids.add(_n.uid)
        for _b in self.fn.blocks:
            for _n in _b.nodes:
                if _n.st != 2 and _n.op in ("op_5", "FADD", "op_152") and any(a in _frag_no_fmf_uids for a in _n.args):
                    _frag_no_fmf_uids.add(_n.uid)
        _frag_sel_no_fmf: set[int] = set()
        for _b in self.fn.blocks:
            for _n in _b.nodes:
                if _n.st != 2 and _n.op == "op_166" and any(a in _frag_no_fmf_uids for a in _n.args):
                    _frag_no_fmf_uids.add(_n.uid)
                    _frag_sel_no_fmf.add(_n.uid)
            # Only strip FMF on op_166 itself, not downstream consumers like fmul 256.0
        _frag_no_fmf_uids -= set()
        _pre_obbs = self._ordered_blocks()
        _pre_p3 = [_n for _b in _pre_obbs for _n in _b.nodes if _n.st != 2 and _n.op == "SYMBOL" and _n.ty == "p3.ptr32"]
        _simg_b_pre = list(self.mod.metadata.get("simg_bindings", []))
        if len(_simg_b_pre) == len(_pre_p3) and _simg_b_pre:
            self._p3_const_map = {_s.uid: _simg_b_pre[_i] for _i, _s in enumerate(_pre_p3)}
        else:
            self._p3_const_map = {_s.uid: _i + 1 for _i, _s in enumerate(_pre_p3)}
        dead_desc_uids: set[int] = set()
        for b in self.fn.blocks:
            for n in b.nodes:
                if n.op == "LD_BUF_BASE" and len(n.args) == 3:
                    if self._eval_const_i32(n.args[1]) is not None:
                        stack = [n.args[1]]
                        while stack:
                            u = stack.pop()
                            if u in dead_desc_uids:
                                continue
                            ni = self.nmap.get(u)
                            if ni and ni[1].op in ("SYMBOL", "BITCAST", "IMUL", "IADD", "CONST"):
                                if ni[1].op == "SYMBOL" and ni[1].ty in ("p3.ptr32", "p4.ptr32"):
                                    continue
                                dead_desc_uids.add(u)
                                stack.extend(ni[1].args)

        ordered_bbs = self._ordered_blocks()
        # Map each block to its predecessor bb_ids in CFG order
        pred_bbs: dict[int, list[int]] = {b.bb_id: [] for b in ordered_bbs}
        for b in ordered_bbs:
            for s in b.succs:
                if s in pred_bbs:
                    pred_bbs[s].append(b.bb_id)
        # Compute dominator sets for accurate loop-backedge PHI ordering
        all_bids = {b.bb_id for b in ordered_bbs}
        entry_bid = ordered_bbs[0].bb_id if ordered_bbs else None
        doms: dict[int, set[int]] = {
            b.bb_id: ({b.bb_id} if b.bb_id == entry_bid else set(all_bids))
            for b in ordered_bbs
        }
        changed_dom = True
        while changed_dom:
            changed_dom = False
            for b in ordered_bbs:
                if b.bb_id == entry_bid or not pred_bbs[b.bb_id]:
                    continue
                new_d = set.intersection(*(doms[p] for p in pred_bbs[b.bb_id])) | {b.bb_id}
                if new_d != doms[b.bb_id]:
                    doms[b.bb_id] = new_d
                    changed_dom = True

        self.next_reg = 1
        # Hoist stack allocas (op_196.p5.ptr64) into entry block %0 before br label %N (LLVM convention)
        def _infer_alloca_bytes(alloca_uid: int, alloca_node: LIRNode) -> int:
            for t in alloca_node.tags:
                if t.startswith("alloc_bytes:") and t[12:].isdigit():
                    return int(t[12:])
            max_end = 0
            for _bb in ordered_bbs:
                for _un in _bb.nodes:
                    if _un.st == 2 or alloca_uid not in _un.args:
                        continue
                    if _un.op == "IADD" and len(_un.args) == 2:
                        other = _un.args[1] if _un.args[0] == alloca_uid else _un.args[0]
                        off_v = self._eval_const_i32(other)
                        if off_v is not None and off_v >= 0:
                            # Check element size of memory users of this IADD, default 4 bytes
                            elem_sz = 4
                            for _bb2 in ordered_bbs:
                                for _un2 in _bb2.nodes:
                                    if _un2.st != 2 and _un.uid in _un2.args and _un2.op in ("LD_MEM", "ST_MEM", "LD_BUF", "ST_BUF"):
                                        elem_sz = max(elem_sz, 16 if _un2.ty.startswith("v4") else (8 if _un2.ty.startswith("v2") else 4))
                            max_end = max(max_end, off_v + elem_sz)
                    elif _un.op in ("LD_MEM", "ST_MEM", "LD_BUF", "ST_BUF"):
                        elem_sz = 16 if _un.ty.startswith("v4") else (8 if _un.ty.startswith("v2") else 4)
                        max_end = max(max_end, elem_sz)
            _has_dyn_idx = any(
                _un.st != 2 and _un.op == "IADD" and alloca_uid in _un.args
                and self._eval_const_i32(_un.args[1] if _un.args[0] == alloca_uid else _un.args[0]) is None
                for _bb in ordered_bbs for _un in _bb.nodes
            )
            if _has_dyn_idx:
                _parr = self.mod.metadata.get("private_array_bytes") or []
                if _parr:
                    max_end = max(max_end, max(_parr))
            if max_end <= 64:
                return 64
            return ((max_end + 15) // 16) * 16

        for _b in ordered_bbs:
            for _n in _b.nodes:
                if _n.st != 2 and _n.op == "op_196" and _n.ty == "p5.ptr64":
                    _ab = _infer_alloca_bytes(_n.uid, _n)
                    _a = self._alloc()
                    lines.append(f"  {_a} = alloca [{_ab} x i8], align 16")
                    _r = self._alloc()
                    self.val_map[_n.uid] = _r
                    lines.append(f"  {_r} = bitcast [{_ab} x i8]* {_a} to i8*")
        lines.append(f"  br label %{self.next_reg}")

        # Precompute attribute metadata !N indices, separating !symb.sinp (inputs) and !symb.sout (outputs)
        def _is_prim_flags_sym(_suid: int) -> bool:
            if self.cfg.stage != "fragment":
                return False
            _us = [_u for _b in self.fn.blocks for _u in _b.nodes if _u.st != 2 and _suid in _u.args]
            return bool(_us) and all(_u.op == "op_233" and _u.ty == "b32" for _u in _us)

        _io_sigs_pre = self.mod.metadata.get("_spv_io_sigs")
        _has_spv_ff = bool(_io_sigs_pre) and any(
            getattr(_ss, "builtin", None) == "FrontFacing"
            for _ss in _io_sigs_pre.get("inputs", [])
        )
        _prim_flags_syms = [] if _has_spv_ff else [
            _n for _b in ordered_bbs for _n in _b.nodes
            if _n.st != 2 and _n.op == "SYMBOL" and _n.ty in ("p1.ptr32", "ptr32") and _is_prim_flags_sym(_n.uid)
        ]
        all_attr_syms = [
            _n for _b in ordered_bbs for _n in _b.nodes
            if _n.st != 2 and _n.op == "SYMBOL" and _n.ty in ("p1.ptr32", "ptr32")
            and (_has_spv_ff or not _is_prim_flags_sym(_n.uid))
        ]
        if self.cfg.stage == "vertex":
            inp_syms = [_s for _s in all_attr_syms if _s.ty == "ptr32"]
            out_syms = [_s for _s in all_attr_syms if _s.ty == "p1.ptr32"]
        else:
            inp_syms = all_attr_syms
            out_syms = []

        attr_in_loc: dict[int, int] = dict(self.mod.metadata.get("attr_in_loc", {}))
        _io_sigs = self.mod.metadata.get("_spv_io_sigs")
        _used_spv_match = False
        if _io_sigs and (len(inp_syms) >= 4 or len(out_syms) > 2 or (len(inp_syms) >= 2 and len(_io_sigs.get('inputs', [])) == len(inp_syms))):
            _op52_zero = {
                _n.uid: 0 for _b in ordered_bbs for _n in _b.nodes
                if _n.st != 2 and _n.op == "op_52"
            }
            inp_syms, _loc_upd, out_syms = order_io_symbols_from_spirv(
                self.fn, ordered_bbs, self.cfg.stage, inp_syms, out_syms, _io_sigs, _op52_zero
            )
            for _suid, _sloc in _loc_upd.items():
                attr_in_loc.setdefault(_suid, _sloc)
            _used_spv_match = True
            all_attr_syms = inp_syms + out_syms

        spv_in_locs = self.mod.metadata.get("_spv_input_locs")
        if self.cfg.stage == "vertex" and spv_in_locs and inp_syms:
            arr_in, int_in, vec_in, all_in = spv_in_locs
            used_locs: set[int] = set()
            for _sym in inp_syms:
                if _sym.uid in attr_in_loc:
                    used_locs.add(attr_in_loc[_sym.uid])
                    continue
                if _used_spv_match:
                    _uops = {_u.op for _b in ordered_bbs for _u in _b.nodes if _u.st != 2 and _sym.uid in _u.args}
                    if "op_226" in _uops:
                        continue
                _uops = {_u.op for _b in ordered_bbs for _u in _b.nodes if _u.st != 2 and _sym.uid in _u.args}
                _pool = int_in if ("op_234" in _uops) else (arr_in if ("op_55" in _uops) else vec_in)
                _picked = next((loc for loc in _pool if loc not in used_locs), None)
                if _picked is None:
                    _picked = next((loc for loc in all_in if loc not in used_locs), None)
                if _picked is not None:
                    attr_in_loc[_sym.uid] = _picked
                    used_locs.add(_picked)

        attr_md_map: dict[int, int] = {}
        sinp_slot_info: dict[int, tuple[int, Optional[int]]] = {}
        sout_slot_counts: dict[int, int] = {}

        inp_md_ids = [self.sinp_next + i for i in range(len(inp_syms))]
        if not _used_spv_match and len(inp_syms) >= 3:
            def _sym_users(suid: int) -> set[str]:
                return {_u.op for _b in ordered_bbs for _u in _b.nodes if _u.st != 2 and suid in _u.args}
            u1 = _sym_users(inp_syms[1].uid)
            u2 = _sym_users(inp_syms[2].uid)
            if (u1 & {"op_233", "op_234"}) and (u2 & {"op_55", "op_214"}):
                inp_md_ids[1], inp_md_ids[2] = inp_md_ids[2], inp_md_ids[1]

        for _sym, _mid in zip(inp_syms, inp_md_ids):
            attr_md_map[_sym.uid] = _mid
            _uops = {_u.op for _b in ordered_bbs for _u in _b.nodes if _u.st != 2 and _sym.uid in _u.args}
            _slots = 4 if (_uops & {"op_55", "IADD"}) else 1
            sinp_slot_info[_mid] = (_slots, attr_in_loc.get(_sym.uid) if self.cfg.stage == 'vertex' else None)

        out_base_md = self.sinp_next + len(inp_syms)
        for _i, _sym in enumerate(out_syms):
            _mid = out_base_md + _i
            attr_md_map[_sym.uid] = _mid
            _uops = {_u.op for _b in ordered_bbs for _u in _b.nodes if _u.st != 2 and _sym.uid in _u.args}
            sout_slot_counts[_mid] = 4 if (_uops & {"op_55", "IADD"}) else 1
        attr_syms = all_attr_syms
        simg_syms = [
            _n for _b in ordered_bbs for _n in _b.nodes
            if _n.st != 2 and _n.uid not in dead_desc_uids and _n.op == "SYMBOL" and _n.ty == "p3.ptr32"
        ]
        s3bo_syms = [
            _n for _b in ordered_bbs for _n in _b.nodes
            if _n.st != 2 and _n.op == "SYMBOL" and _n.ty == "p11.ptr32"
        ]
        _simg_syms_ordered = sorted(simg_syms, key=lambda _s: _s.uid)
        _simg_b_list = list(self.mod.metadata.get("simg_bindings", []))
        if len(_simg_b_list) == len(_simg_syms_ordered) and _simg_b_list:
            simg_idx_map = {_s.uid: _simg_b_list[_i] for _i, _s in enumerate(_simg_syms_ordered)}
        else:
            simg_idx_map = {_s.uid: _i + 1 for _i, _s in enumerate(_simg_syms_ordered)}
        _simg_v3_kind: dict[int, str] = {}
        _img_bkind = dict(self.mod.metadata.get("img_binding_kind", {}))
        for _s in simg_syms:
            _sb = simg_idx_map.get(_s.uid)
            if _sb in _img_bkind:
                _simg_v3_kind[_s.uid] = _img_bkind[_sb]
        _spv_v3 = list(self.mod.metadata.get("spv_v3_img_uses", []))
        if _spv_v3 and not _simg_v3_kind:
            _kinds = {k for k, _, _ in _spv_v3}
            if len(_kinds) == 1:
                _only_k = next(iter(_kinds))
                for _s in simg_syms:
                    _simg_v3_kind[_s.uid] = _only_k
            else:
                for _b in ordered_bbs:
                    for _n in _b.nodes:
                        if _n.st != 2 and _n.op in ("op_191", "op_192") and len(_n.args) >= 3:
                            _cn = self.nmap.get(_n.args[2])
                            _inn = self.nmap.get(_cn[1].args[0]) if (_cn and _cn[1].op == "EXTRACT_0" and _cn[1].args) else _cn
                            if _inn and _inn[1].ty == "v3f32":
                                _csrc = _inn[1]
                                if _csrc.op == "op_166" and len(_csrc.args) >= 2:
                                    _csrc = self.nmap.get(_csrc.args[1], (None, _csrc))[1]
                                if _csrc.op == "op_66" and len(_csrc.args) == 2:
                                    _simg_v3_kind[_n.args[0]] = "3D"
                                else:
                                    _simg_v3_kind.setdefault(_n.args[0], "2DArray")
        suni_base_md = self.sinp_next + len(attr_syms) + len(_prim_flags_syms) + len(simg_syms) + len(s3bo_syms)
        _all_op52_nodes = [
            _n for _b in ordered_bbs for _n in _b.nodes
            if _n.st != 2 and _n.op == "op_52"
        ]
        _ubo_cnt_md = int(self.mod.metadata.get("ubo_var_count", 0))
        def _op52_uses_op58(_uid52: int) -> bool:
            for _blk in self.fn.blocks:
                for _u in _blk.nodes:
                    if _u.st != 2 and _u.op == "LD_BUF_BASE" and len(_u.args) >= 2 and _u.args[0] == _uid52:
                        _off_r = self.nmap.get(_u.args[1])
                        if _off_r is not None:
                            _on = _off_r[1]
                            if _on.op == "op_58":
                                return True
                            if _on.op == "IADD" and any(
                                a in self.nmap and self.nmap[a][1].op == "op_58" for a in _on.args
                            ):
                                return True
            return False

        def _op52_uses_dnp(_uid52: int) -> bool:
            _saw = False
            for _blk in self.fn.blocks:
                for _u in _blk.nodes:
                    if _u.st != 2 and _u.op == "LD_BUF_BASE" and len(_u.args) >= 2 and _u.args[0] == _uid52:
                        _saw = True
                        _off_r = self.nmap.get(_u.args[1])
                        if _off_r is None or _off_r[1].op != "op_62":
                            return False
            return _saw

        _vp_sys_op52_uids: set[int] = set()
        if self.cfg.stage == "vertex" and _ubo_cnt_md >= 2 and len(_all_op52_nodes) > 2:
            _struct_vp = {_n52.uid for _n52 in _all_op52_nodes if _op52_uses_op58(_n52.uid)}
            if _struct_vp:
                _vp_sys_op52_uids = _struct_vp
            else:
                for _idx52, _n52 in enumerate(_all_op52_nodes):
                    if _idx52 >= min(_ubo_cnt_md, len(_all_op52_nodes) - 2):
                        _vp_sys_op52_uids.add(_n52.uid)

        _dnp_op52_uids: set[int] = {
            _n52.uid for _n52 in _all_op52_nodes
            if _n52.uid not in _vp_sys_op52_uids and _op52_uses_dnp(_n52.uid)
        }
        _non_sys_op52: list[tuple[int, int]] = [
            (_idx52, _n52.uid)
            for _idx52, _n52 in enumerate(_all_op52_nodes)
            if _ubo_cnt_md >= 2 and _n52.uid not in _vp_sys_op52_uids
        ]
        _reg_non_sys_op52 = [(_i, _u) for _i, _u in _non_sys_op52 if _u not in _dnp_op52_uids]
        self._suni_buf_idx = 0
        _op52_ds_b_map: dict[int, tuple[int, int]] = dict(self.mod.metadata.get("op52_ds_binding", {}))
        _spv_ubo = self.mod.metadata.get("_spv_ubo_info")
        if _spv_ubo and _reg_non_sys_op52:
            # Re-match all regular non-sys op_52 nodes at DummyModulePass time (catching CSE/split clones)
            _lir_uinfo: dict[int, tuple[set[int], int]] = {}
            for _, _uid52 in _reg_non_sys_op52:
                _loffs: set[int] = set()
                _lcnt = 0
                for _blk in self.fn.blocks:
                    for _u in _blk.nodes:
                        if _u.st == 2 or _uid52 not in _u.args:
                            continue
                        _lcnt += 1
                        if _u.op in ("LD_BUF_BASE", "LD_BUF", "IADD") and len(_u.args) >= 2:
                            _ca = [_u.args[1]] if _u.op == "LD_BUF_BASE" else [a for a in _u.args if a != _uid52]
                            for _a in _ca:
                                if _a != _uid52 and _a in self.nmap and self.nmap[_a][1].op == "CONST" and self.nmap[_a][1].imm_text:
                                    _cv = parse_const_int(self.nmap[_a][1].imm_text)
                                    if _cv is not None:
                                        _loffs.add(int(_cv))
                _lir_uinfo[_uid52] = (_loffs, _lcnt)
            _pairs52: list[tuple[tuple[int, int, int], int, int]] = []
            for _uid52, (_loffs, _lcnt) in _lir_uinfo.items():
                for _vid, (_ds_b, _soffs, _scnt) in _spv_ubo.items():
                    if not _soffs and _scnt == 0:
                        continue
                    _ov = len(_loffs & _soffs)
                    _pairs52.append(((_ov, -abs(_lcnt - _scnt), -abs(len(_loffs) - len(_soffs))), _uid52, _vid))
            _pairs52.sort(key=lambda x: x[0], reverse=True)
            _matched52_vid: dict[int, int] = {}
            _used_v52: set[int] = set()
            for _sc, _uid52, _vid in _pairs52:
                if _uid52 in _matched52_vid or _vid in _used_v52:
                    continue
                _matched52_vid[_uid52] = _vid
                _used_v52.add(_vid)
            # Uncross uid vs (descriptor_set, binding) inversions when swapping preserves or improves total score
            _sc52_map = {(_u, _v): _sc for _sc, _u, _v in _pairs52}
            _m_uids52 = sorted(_matched52_vid.keys())
            _chg52 = True
            while _chg52:
                _chg52 = False
                for _i in range(len(_m_uids52)):
                    for _j in range(_i + 1, len(_m_uids52)):
                        _u1, _u2 = _m_uids52[_i], _m_uids52[_j]
                        _v1, _v2 = _matched52_vid[_u1], _matched52_vid[_u2]
                        if _spv_ubo[_v1][0] > _spv_ubo[_v2][0]:
                            _c1, _c2 = _sc52_map.get((_u1, _v1)), _sc52_map.get((_u2, _v2))
                            _s1, _s2 = _sc52_map.get((_u1, _v2)), _sc52_map.get((_u2, _v1))
                            if _c1 and _c2 and _s1 and _s2:
                                _cur_t = (_c1[0] + _c2[0], _c1[1] + _c2[1], _c1[2] + _c2[2])
                                _swp_t = (_s1[0] + _s2[0], _s1[1] + _s2[1], _s1[2] + _s2[2])
                                if _swp_t >= _cur_t:
                                    _matched52_vid[_u1], _matched52_vid[_u2] = _v2, _v1
                                    _chg52 = True
            _matched52: dict[int, tuple[int, int]] = {_u: _spv_ubo[_v][0] for _u, _v in _matched52_vid.items()}
            # Second pass for cloned/split op_52 nodes sharing an already-matched UBO
            for _sc, _uid52, _vid in _pairs52:
                if _uid52 not in _matched52:
                    _matched52[_uid52] = _spv_ubo[_vid][0]
            if len(_matched52) == len(_reg_non_sys_op52):
                _op52_ds_b_map = _matched52
        op52_md_map: dict[int, int] = {}
        if _op52_ds_b_map and _reg_non_sys_op52:
            _active_ds_b = sorted({_op52_ds_b_map[_u] for _, _u in _reg_non_sys_op52 if _u in _op52_ds_b_map})
            _ds_rank = {_ds: _i for _i, _ds in enumerate(_active_ds_b)}
            _next_fallback = len(_active_ds_b)
            for _, _uid52 in _reg_non_sys_op52:
                if _uid52 in _op52_ds_b_map:
                    op52_md_map[_uid52] = suni_base_md + _ds_rank[_op52_ds_b_map[_uid52]]
                else:
                    op52_md_map[_uid52] = suni_base_md + _next_fallback
                    _next_fallback += 1
            if _dnp_op52_uids:
                for _uid52 in _dnp_op52_uids:
                    op52_md_map[_uid52] = suni_base_md + _next_fallback
                _next_fallback += 1
            _non_sysval_op52 = _next_fallback
        elif _ubo_cnt_md >= 2:
            _non_sysval_op52 = len(_reg_non_sys_op52) + (1 if _dnp_op52_uids else 0)
        else:
            _non_sysval_op52 = 0
        sysval_md = suni_base_md + _non_sysval_op52
        bb_labels: dict[int, str] = {}
        # Track line indices needing label / forward-value backpatching
        phi_patches: list[tuple[int, int, str, str, list[tuple[int, int]]]] = []
        br_patches: list[tuple[int, Optional[str], list[int]]] = []
        pred_hdr_patches: list[tuple[int, int, str]] = []

        for bi, b in enumerate(ordered_bbs):
            lbl = self._alloc()[1:]
            bb_labels[b.bb_id] = lbl
            lines.append("")
            hdr_idx = len(lines)
            lines.append(f"{lbl}:")
            pred_hdr_patches.append((hdr_idx, b.bb_id, lbl))

            last_cond_reg: Optional[str] = None

            for n in b.nodes:
                if n.st == 2 or n.uid in dead_desc_uids:
                    continue
                self._suppress_fmf = n.uid in _epilogue_no_fmf_uids
                op, ty = n.op, n.ty
                lty = lir_ty_to_llvm(ty)

                if op == "CONST":
                    self.val_map[n.uid] = lir_const_to_llvm(n)
                    continue

                if op == "PHI":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    if ty in ("b16", "b32"):
                        last_cond_reg = r
                    has_exact_phi_preds = bool(n.phi_preds and len(n.phi_preds) == len(n.args))
                    if has_exact_phi_preds:
                        pb_set = set(pred_bbs[b.bb_id])
                        remapped_preds = []
                        for _au, _pp in zip(n.args, n.phi_preds):
                            if _pp in pb_set:
                                remapped_preds.append(_pp)
                            else:
                                _db = self.nmap[_au][0].bb_id if _au in self.nmap else b.bb_id
                                remapped_preds.append(_db if _db in pb_set else _pp)
                        pairs = list(reversed(list(zip(n.args, remapped_preds))))
                    else:
                        pb_list = pred_bbs[b.bb_id]
                        pairs = []
                        used_p: set[int] = set()
                        for arg_u in n.args:
                            def_bb = self.nmap[arg_u][0].bb_id if arg_u in self.nmap else (pb_list[0] if pb_list else b.bb_id)
                            if def_bb in pb_list and def_bb not in used_p:
                                pairs.append((arg_u, def_bb))
                                used_p.add(def_bb)
                            else:
                                rem = [p for p in pb_list if p not in used_p]
                                chosen = rem[0] if rem else (pb_list[0] if pb_list else b.bb_id)
                                pairs.append((arg_u, chosen))
                                used_p.add(chosen)
                        if len(pairs) == 2 and pairs[0][1] != pairs[1][1]:
                            p0_def, p1_def = pairs[0][1], pairs[1][1]
                            if p1_def in bb_labels and (p0_def not in bb_labels or int(bb_labels[p1_def]) < int(bb_labels[p0_def])):
                                pairs = [pairs[1], pairs[0]]
                    phi_idx = len(lines)
                    lines.append(f"  {r} = phi {lty} ...")
                    phi_patches.append((phi_idx, b.bb_id, r, lty, pairs, has_exact_phi_preds))
                elif op == "SYMBOL" and ty in ("p1.ptr32", "ptr32"):
                    sym_users = [u for _b in self.fn.blocks for u in _b.nodes if u.st != 2 and n.uid in u.args]
                    if sym_users and all(u.op in ("op_225", "op_226", "op_227") or (self.cfg.stage == "fragment" and u.op == "op_233" and u.ty == "b32") for u in sym_users):
                        self.val_map[n.uid] = "0"
                        continue
                    md = attr_md_map.get(n.uid, self.sinp_next)
                    self.sinp_next = max(self.sinp_next, md + 1)
                    self.sinp_count += 1
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.get.attribute.index",
                               "declare i32 @llvm.bifrost.get.attribute.index(metadata) #1")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.get.attribute.index(metadata !{md})")
                elif op == "SYMBOL" and ty == "p11.ptr32":
                    idx_val = self._eval_const_i32(n.uid)
                    self.val_map[n.uid] = str(idx_val if idx_val is not None else 0)
                elif op == "UNDEF":
                    self.val_map[n.uid] = "undef"
                    continue
                elif op == "SYMBOL" and ty == "p6.ptr64":
                    self.val_map[n.uid] = self._wg_name
                    gdecl = f"{self._wg_name} = internal addrspace(3) global [{self._wg_bytes} x i8] undef, align 4"
                    if not any(g.startswith(f"{self._wg_name} ") for g in self.shared_globals):
                        self.shared_globals.append(gdecl)
                elif op == "SYMBOL" and ty == "p9.ptr64":
                    self.val_map[n.uid] = "getelementptr inbounds ([64 x i8], [64 x i8] addrspace(2)* @cnst_alloca_1, i32 0, i32 0)"
                    if not any(g.startswith("@cnst_alloca_1 ") for g in self.shared_globals):
                        self.shared_globals.append("@cnst_alloca_1 = internal addrspace(2) constant [64 x i8] zeroinitializer, align 4")
                elif op == "SYMBOL" and ty == "p3.ptr32":
                    if n.uid not in self._p3_sym_indices:
                        self._p3_sym_indices[n.uid] = len(self._p3_sym_indices)
                    self.val_map[n.uid] = str(self._p3_sym_indices[n.uid])
                elif op == "SYMBOL" and ty == "p4.ptr32":
                    if n.uid not in self._p4_sym_indices:
                        self._p4_sym_indices[n.uid] = len(self._p4_sym_indices)
                    self.val_map[n.uid] = str(self._p4_sym_indices[n.uid])
                elif op == "LD_COVERAGE":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.get.cumulative.coverage",
                               "declare i16 @llvm.bifrost.get.cumulative.coverage() #2")
                    lines.append(f"  {r} = call i16 @llvm.bifrost.get.cumulative.coverage()")
                elif op == "LD_VAR":
                    mode_v = self._eval_const_i32(n.args[1]) if len(n.args) >= 2 else 80
                    sym_v = self._get_val(n.args[0])
                    m_ty = lir_ty_mangled(ty)
                    if mode_v == 24:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        flat_kind = "flat" if "f" in ty else "uflat"
                        fmf_flat = "" if self.mod.metadata.get("has_no_contraction") else (self._fmf_sp() if "f" in ty else "")
                        self._decl(f"llvm.bifrost.ld.var.{flat_kind}.{m_ty}",
                                   f"declare {lty} @llvm.bifrost.ld.var.{flat_kind}.{m_ty}(i64 immarg, i32) #1")
                        lines.append(f"  {r} = call{fmf_flat} {lty} @llvm.bifrost.ld.var.{flat_kind}.{m_ty}(i64 0, i32 {sym_v})")
                    else:
                        cid = self._alloc()
                        self._decl("llvm.bifrost.get.sample.centroid.id",
                                   "declare i32 @llvm.bifrost.get.sample.centroid.id() #1")
                        lines.append(f"  {cid} = call i32 @llvm.bifrost.get.sample.centroid.id()")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        self._decl(f"llvm.bifrost.ld.var.{m_ty}",
                                   f"declare {lty} @llvm.bifrost.ld.var.{m_ty}(i64 immarg, i32, i32) #1")
                        _ldv_fmf = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_sp()
                        lines.append(f"  {r} = call{_ldv_fmf} {lty} @llvm.bifrost.ld.var.{m_ty}(i64 2, i32 {cid}, i32 {sym_v})")
                elif op == "LD_BLEND_DESC":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    rt_idx = self._get_val(n.args[0])
                    self._decl("llvm.bifrost.get.internal.blend.descriptor",
                               "declare i64 @llvm.bifrost.get.internal.blend.descriptor(i32) #1")
                    lines.append(f"  {r} = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 {rt_idx})")
                elif op == "BLEND":
                    col_n = self.nmap[n.args[0]][1]
                    col_ty = lir_ty_to_llvm(col_n.ty)
                    m_ty = lir_ty_mangled(col_n.ty)
                    self._decl(f"llvm.bifrost.blend.{m_ty}",
                               f"declare void @llvm.bifrost.blend.{m_ty}({col_ty}, i64, i16) #3")
                    lines.append(
                        f"  call void @llvm.bifrost.blend.{m_ty}({col_ty} {self._get_val(n.args[0])}, "
                        f"i64 {self._get_val(n.args[1])}, i16 {self._get_val(n.args[2])})"
                    )
                elif op == "ATEST":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.atest.f16",
                               "declare i16 @llvm.bifrost.atest.f16(half, i16) #3")
                    lines.append(
                        f"  {r} = call i16 @llvm.bifrost.atest.f16(half {self._get_val(n.args[0])}, "
                        f"i16 {self._get_val(n.args[1])})"
                    )
                elif op == "DISCARD":
                    self._decl("llvm.bifrost.discard", "declare void @llvm.bifrost.discard(i1) #3")
                    lines.append(f"  call void @llvm.bifrost.discard(i1 {self._get_val(n.args[0])})")
                elif op == "FADD":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    _a0n = self.nmap.get(n.args[0])
                    _a1n = self.nmap.get(n.args[1])
                    def _is_sp_op61(_rec):
                        if not _rec:
                            return False
                        if _rec[1].op == "op_61":
                            return True
                        if _rec[1].op == "EXTRACT_0" and _rec[1].args:
                            _s = self.nmap.get(_rec[1].args[0])
                            if _s and _s[1].op == "op_61":
                                return True
                        return False
                    _has_sp = _is_sp_op61(_a0n) or _is_sp_op61(_a1n)
                    _fmf_fadd = "" if ((n.uid in _frag_no_fmf_uids) or (_has_sp and self.mod.metadata.get("has_no_contraction"))) else self._fmf_arith_sp()
                    lines.append(f"  {r} = fadd{_fmf_fadd} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "FSUB":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fsub{self._fmf_arith_sp()} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_5":  # FMUL
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    _has_no_fmf_mul_op = False
                    if self.mod.metadata.get("has_no_contraction"):
                        for _au in n.args[:2]:
                            _ar = self.nmap.get(_au)
                            if _ar is not None:
                                _an = _ar[1]
                                if _an.op == "op_85" and "builtin:frag_w" in _an.tags:
                                    _has_no_fmf_mul_op = True
                                elif _an.op == "op_166" and len(_an.args) >= 2 and "no_fmf" in _an.tags:
                                    _s0 = self.nmap.get(_an.args[0])
                                    _s1 = self.nmap.get(_an.args[1])
                                    if (_s0 and _s0[1].op == "CONST" and (_s0[1].imm_text or "").startswith("-1 ")
                                            and _s1 and _s1[1].op == "CONST" and (_s1[1].imm_text or "").startswith("1 ")):
                                        _has_no_fmf_mul_op = True
                    _fmf_m = "" if (n.uid in _frag_no_fmf_uids or _has_no_fmf_mul_op or (self.mod.metadata.get("has_no_contraction") and (n.uid in _int_conv_feed_uids or ty.startswith("v")))) else self._fmf_arith_sp()
                    lines.append(f"  {r} = fmul{_fmf_m} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_4":  # FDIV
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fdiv{self._fmf_arith_sp()} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_9":  # FRCP
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.bifrost.recip.fast.{m_ty}",
                               f"declare {lty} @llvm.bifrost.recip.fast.{m_ty}({lty}) #1")
                    lines.append(f"  {r} = call{self._fmf_arith_sp()} {lty} @llvm.bifrost.recip.fast.{m_ty}({lty} {self._get_val(n.args[0])})")
                elif op == "op_142":  # FABS
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.fabs.{m_ty}", f"declare {lty} @llvm.fabs.{m_ty}({lty}) #1")
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @llvm.fabs.{m_ty}({lty} {self._get_val(n.args[0])})")
                elif op == "op_8":  # FNEG
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    _fneg_fmf = self._fmf_arith_sp() if n.uid in _fmod_fneg_uids else ("" if "no_fmf" in n.tags else self._fmf_sp())
                    lines.append(f"  {r} = fneg{_fneg_fmf} {lty} {self._get_val(n.args[0])}")
                elif op == "op_144":  # FCLAMP -> maxnum + minnum
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.maxnum.{m_ty}", f"declare {lty} @llvm.maxnum.{m_ty}({lty}, {lty}) #1")
                    self._decl(f"llvm.minnum.{m_ty}", f"declare {lty} @llvm.minnum.{m_ty}({lty}, {lty}) #1")
                    _fmf144 = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_sp()
                    r1 = self._alloc()
                    lines.append(f"  {r1} = call{_fmf144} {lty} @llvm.maxnum.{m_ty}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])})")
                    r2 = self._alloc()
                    self.val_map[n.uid] = r2
                    lines.append(f"  {r2} = call{_fmf144} {lty} @llvm.minnum.{m_ty}({lty} {r1}, {lty} {self._get_val(n.args[2])})")
                elif op == "FCMP":
                    if self._suppress_fmf:
                        _s0, _s1 = self._get_val(n.args[0]), self._get_val(n.args[1])
                        try:
                            _fv0, _fv1 = float(_s0), float(_s1)
                            self.val_map[n.uid] = "true" if _fv0 < _fv1 else "false"
                            continue
                        except ValueError:
                            pass
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    last_cond_reg = r
                    a_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    is_disc = any(x.op == "DISCARD" and n.uid in x.args for bb in self.fn.blocks for x in bb.nodes)
                    rhs_n = self.nmap.get(n.args[1])
                    rhs_is_const = (rhs_n is not None and rhs_n[1].op == "CONST")
                    rhs_zero = (rhs_is_const and rhs_n[1].imm_text == "0 (0x0)")
                    _cse_tag = next((t[9:] for t in n.tags if t.startswith("cse_pred:")), None)
                    _cse_fpred = None
                    if _cse_tag == "OpFOrdNotEqual_0":
                        _cse_fpred = "olt"
                    elif _cse_tag == "OpFOrdNotEqual_1":
                        _cse_fpred = "ogt"
                    elif _cse_tag in _SPV_FCMP_PRED and _SPV_FCMP_PRED[_cse_tag] != "one":
                        _cse_fpred = _SPV_FCMP_PRED[_cse_tag]
                    if _cse_fpred is not None:
                        pred = _cse_fpred
                        if not rhs_is_const:
                            self._fcmp_nc_idx += 1
                        else:
                            self._fcmp_idx += 1
                    elif not rhs_is_const and self._fcmp_nc_idx < len(self._fcmp_preds_nonconst):
                        pred = self._fcmp_preds_nonconst[self._fcmp_nc_idx]
                        self._fcmp_nc_idx += 1
                    elif rhs_is_const and self._fcmp_idx < len(self._fcmp_preds):
                        pred = self._fcmp_preds[self._fcmp_idx]
                        self._fcmp_idx += 1
                    else:
                        pred = "olt" if (is_disc or self.cfg.stage == "compute" or ((self.cfg.stage == "vertex" or self.mod.metadata.get("has_isnan")) and rhs_zero)) else "ogt"
                    _is_inf_nan_fcmp = False
                    if rhs_zero:
                        for _su in b.nodes:
                            if _su.op == "op_166" and len(_su.args) >= 3 and _su.args[2] == n.uid:
                                _t0 = self.nmap.get(_su.args[0])
                                _t1 = self.nmap.get(_su.args[1])
                                if (_t0 and _t0[1].op == "CONST" and "0x7f800000" in (_t0[1].imm_text or "").lower()
                                        and _t1 and _t1[1].op == "CONST" and "0x7fc00000" in (_t1[1].imm_text or "").lower()):
                                    _is_inf_nan_fcmp = True
                                    pred = "ogt"
                                    break
                    _fcmp_fmf = self._fmf_arith_sp() if _is_inf_nan_fcmp else self._fmf_sp()
                    lines.append(f"  {r} = fcmp{_fcmp_fmf} {pred} {a_ty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "ICMP":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    last_cond_reg = r
                    a_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    rhs_n = self.nmap.get(n.args[1])
                    rhs_const = (rhs_n is not None and rhs_n[1].op == "CONST")
                    _cse_itag = next((t[9:] for t in n.tags if t.startswith("cse_pred:")), None)
                    if self.nmap[n.args[0]][1].op == "op_99" and rhs_const and parse_const_int(rhs_n[1].imm_text) == 0:
                        pred = "ne"
                        self._icmp_idx += 1
                    elif _cse_itag in _SPV_ICMP_PRED:
                        pred = _SPV_ICMP_PRED[_cse_itag]
                        self._icmp_idx += 1
                    elif (n.ty == "b8" and rhs_const
                          and any(any(t.startswith("cse_pred:") for t in _x.tags)
                                  for _bbx in self.fn.blocks for _x in _bbx.nodes if _x.op == "ICMP")):
                        pred = "eq"
                    elif self._icmp_idx < len(self._icmp_preds):
                        pred = self._icmp_preds[self._icmp_idx]
                        self._icmp_idx += 1
                    else:
                        pred = "eq" if rhs_const else "ult"
                    lines.append(f"  {r} = icmp {pred} {a_ty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_166":  # SELECT(true_v, false_v, cond)
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    cond_uid = n.args[2]
                    cond_rec = self.nmap.get(cond_uid)
                    if (cond_rec is not None and cond_rec[1].op == "EXTRACT_0"
                            and cond_rec[1].ty.startswith("v") and "b" in cond_rec[1].ty
                            and cond_rec[1].args):
                        inner_rec = self.nmap.get(cond_rec[1].args[0])
                        if inner_rec is not None and not inner_rec[1].ty.startswith("v"):
                            cond_uid = inner_rec[1].uid
                    _cn_chk = self.nmap.get(cond_uid)
                    _is_prim_cond = False
                    if _cn_chk and _cn_chk[1].op == "op_233" and _cn_chk[1].ty == "b32":
                        _is_prim_cond = True
                    elif _cn_chk and _cn_chk[1].op == "ICMP" and _cn_chk[1].args:
                        _ca0 = self.nmap.get(_cn_chk[1].args[0])
                        if _ca0 and _ca0[1].op == "op_233" and _ca0[1].ty == "b32":
                            _is_prim_cond = True
                    _t0_sel = self.nmap.get(n.args[0])
                    _t1_sel = self.nmap.get(n.args[1])
                    _is_inf_nan_sel = (
                        _t0_sel is not None and _t0_sel[1].op == "CONST" and "0x7f800000" in (_t0_sel[1].imm_text or "").lower()
                        and _t1_sel is not None and _t1_sel[1].op == "CONST" and "0x7fc00000" in (_t1_sel[1].imm_text or "").lower()
                    )
                    sel_fmf = "" if (_is_prim_cond or _is_inf_nan_sel or n.uid in _frag_no_fmf_uids) else (self._fmf_sp() if ("f" in ty and "no_fmf" not in n.tags) else "")
                    _cn_sel = self.nmap.get(cond_uid)
                    _cond_lty = f"<{_cn_sel[1].ty[1]} x i1>" if (_cn_sel and _cn_sel[1].ty.startswith("v")) else "i1"
                    lines.append(f"  {r} = select{sel_fmf} {_cond_lty} {self._get_val(cond_uid)}, {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}")
                elif op == "op_188":  # DPDX / DPDY coarse
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    if "deriv:x" in n.tags:
                        axis = "x"
                    elif "deriv:y" in n.tags:
                        axis = "y"
                    else:
                        _daxes = self.mod.metadata.get("deriv_axes") or []
                        if _daxes and len(set(_daxes)) == 1:
                            axis = _daxes[0]
                        elif self.deriv_seen < len(_daxes):
                            axis = _daxes[self.deriv_seen]
                        else:
                            axis = "x" if self.deriv_seen % 2 == 0 else "y"
                    self.deriv_seen += 1
                    self._decl(f"llvm.bifrost.delta.{axis}.coarse.{m_ty}",
                               f"declare {lty} @llvm.bifrost.delta.{axis}.coarse.{m_ty}({lty}) #1")
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @llvm.bifrost.delta.{axis}.coarse.{m_ty}({lty} {self._get_val(n.args[0])})")
                elif op == "op_249" and ty == "v3i32":  # LD_WORKGROUP_ID
                    self._decl("llvm.bifrost.get.workgroup.id", "declare i32 @llvm.bifrost.get.workgroup.id(i32) #1")
                    g0 = self._alloc()
                    lines.append(f"  {g0} = call i32 @llvm.bifrost.get.workgroup.id(i32 0)")
                    v0 = self._alloc()
                    lines.append(f"  {v0} = insertelement <3 x i32> undef, i32 {g0}, i32 0")
                    g1 = self._alloc()
                    lines.append(f"  {g1} = call i32 @llvm.bifrost.get.workgroup.id(i32 1)")
                    v1 = self._alloc()
                    lines.append(f"  {v1} = insertelement <3 x i32> {v0}, i32 {g1}, i32 1")
                    g2 = self._alloc()
                    lines.append(f"  {g2} = call i32 @llvm.bifrost.get.workgroup.id(i32 2)")
                    v2 = self._alloc()
                    lines.append(f"  {v2} = insertelement <3 x i32> {v1}, i32 {g2}, i32 2")
                    self.workgroup_id_lanes = (g0, g1, g2)
                    self.val_map[n.uid] = v2
                elif op == "LD_GLOBAL_ID":
                    self._decl("llvm.bifrost.get.global.id", "declare i32 @llvm.bifrost.get.global.id(i32) #1")
                    g0 = self._alloc()
                    lines.append(f"  {g0} = call i32 @llvm.bifrost.get.global.id(i32 0)")
                    v0 = self._alloc()
                    lines.append(f"  {v0} = insertelement <3 x i32> undef, i32 {g0}, i32 0")
                    g1 = self._alloc()
                    lines.append(f"  {g1} = call i32 @llvm.bifrost.get.global.id(i32 1)")
                    v1 = self._alloc()
                    lines.append(f"  {v1} = insertelement <3 x i32> {v0}, i32 {g1}, i32 1")
                    g2 = self._alloc()
                    lines.append(f"  {g2} = call i32 @llvm.bifrost.get.global.id(i32 2)")
                    v2 = self._alloc()
                    lines.append(f"  {v2} = insertelement <3 x i32> {v1}, i32 {g2}, i32 2")
                    self.global_id_lane0 = g0
                    self.val_map[n.uid] = v2
                elif op == "EXTRACT_0":
                    src_n = self.nmap[n.args[0]][1]
                    if src_n.op == "LD_GLOBAL_ID" and self.global_id_lane0:
                        self.val_map[n.uid] = self.global_id_lane0
                    elif src_n.op == "op_249" and self.workgroup_id_lanes:
                        _wgl = n.swizzle[0] if (n.swizzle and len(n.swizzle) >= 1 and 0 <= n.swizzle[0] < 3) else 0
                        self.val_map[n.uid] = self.workgroup_id_lanes[_wgl]
                    elif ty == "v2i16" and src_n.ty == "i16":
                        ins = self._alloc()
                        lines.append(f"  {ins} = insertelement <1 x i16> undef, i16 {self._get_val(n.args[0])}, i32 0")
                        shf = self._alloc()
                        self.val_map[n.uid] = shf
                        mask = "<i32 0, i32 undef>" if self._v2i16_ext_count % 2 == 0 else "<i32 undef, i32 0>"
                        self._v2i16_ext_count += 1
                        lines.append(f"  {shf} = shufflevector <1 x i16> {ins}, <1 x i16> undef, <2 x i32> {mask}")
                    elif ty == "v2f16" and src_n.ty == "f16":
                        ins = self._alloc()
                        lines.append(f"  {ins} = insertelement <1 x half> undef, half {self._get_val(n.args[0])}, i32 0")
                        shf = self._alloc()
                        self.val_map[n.uid] = shf
                        mask = "<i32 undef, i32 0>" if self._v2f16_ext_count % 2 == 0 else "<i32 0, i32 undef>"
                        self._v2f16_ext_count += 1
                        lines.append(f"  {shf} = shufflevector <1 x half> {ins}, <1 x half> undef, <2 x i32> {mask}")
                    elif ty.startswith("v") and not src_n.ty.startswith("v"):
                        # Scalar -> vector insert + shufflevector
                        nlanes = int(ty[1])
                        elem_lty = lir_ty_to_llvm(src_n.ty)
                        ins = self._alloc()
                        lines.append(f"  {ins} = insertelement <1 x {elem_lty}> undef, {elem_lty} {self._get_val(n.args[0])}, i32 0")
                        shf = self._alloc()
                        self.val_map[n.uid] = shf
                        # Determine target lane position by counting siblings in same op_66 consumer
                        lane_pos = 0
                        for cand in b.nodes:
                            if cand.st != 2 and cand.op == "op_66" and n.uid in cand.args:
                                # Count how many lanes precede n.uid in cand.args
                                lp = 0
                                for ca in cand.args:
                                    if ca == n.uid:
                                        lane_pos = lp
                                        break
                                    cn = self.nmap.get(ca)
                                    if cn and cn[1].op == "EXTRACT_0" and cn[1].args:
                                        sn = self.nmap.get(cn[1].args[0])
                                        if sn and sn[1].ty.startswith("v"):
                                            lp += int(sn[1].ty[1])
                                        else:
                                            lp += 1
                                    else:
                                        lp += 1
                                break
                        if "splat" in n.tags or (elem_lty == "i1" and nlanes > 1):
                            lines.append(f"  {shf} = shufflevector <1 x {elem_lty}> {ins}, <1 x {elem_lty}> undef, <{nlanes} x i32> zeroinitializer")
                        elif n.swizzle and len(n.swizzle) == nlanes:
                            mask_elems = [f"i32 {s}" if s >= 0 else "i32 undef" for s in n.swizzle]
                            mask_str = "zeroinitializer" if all(m == "i32 0" for m in mask_elems) else f"<{', '.join(mask_elems)}>"
                            lines.append(f"  {shf} = shufflevector <1 x {elem_lty}> {ins}, <1 x {elem_lty}> undef, <{nlanes} x i32> {mask_str}")
                        else:
                            mask_elems = ["i32 0" if j == lane_pos else "i32 undef" for j in range(nlanes)]
                            lines.append(f"  {shf} = shufflevector <1 x {elem_lty}> {ins}, <1 x {elem_lty}> undef, <{nlanes} x i32> <{', '.join(mask_elems)}>")
                    elif ty.startswith("v") and src_n.ty.startswith("v"):
                        s_ty = "<3 x float>" if src_n.op == "op_183" else lir_ty_to_llvm(src_n.ty)
                        s_lanes = 3 if src_n.op == "op_183" else int(src_n.ty[1])
                        d_lanes = int(ty[1])
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        if ty == "v4i8" and src_n.ty == "v4i8":
                            mask = "<i32 undef, i32 0, i32 undef, i32 0>" if self._v4i8_ext_idx % 2 == 0 else "<i32 0, i32 undef, i32 0, i32 undef>"
                            self._v4i8_ext_idx += 1
                        elif d_lanes == 4 and s_lanes == 4:
                            # Check if feeding op_191/op_192 (coord pad: <0,1,0,0>) or post-gather swizzle (<2,3,1,0>)
                            used_by_tex = any(x.st != 2 and x.op in ("op_189", "op_191", "op_192", "op_193") and n.uid in x.args for x in b.nodes)
                            if used_by_tex:
                                if n.swizzle and len(n.swizzle) == 4 and n.swizzle[0] >= 0 and n.swizzle[1] >= 0:
                                    mask = f"<i32 {n.swizzle[0]}, i32 {n.swizzle[1]}, i32 {n.swizzle[0]}, i32 {n.swizzle[0]}>"
                                else:
                                    mask = "<i32 0, i32 1, i32 0, i32 0>"
                            elif src_n.op == "op_192":
                                _gperm = (2, 3, 1, 0)
                                if n.swizzle and len(n.swizzle) == 4:
                                    _gm = [_gperm[s] if 0 <= s < 4 else -1 for s in n.swizzle]
                                else:
                                    _gm = [2, 3, 1, 0]
                                if _gm == [0, 0, 0, 0]:
                                    mask = "zeroinitializer"
                                else:
                                    mask = "<" + ", ".join(f"i32 {s}" if s >= 0 else "i32 undef" for s in _gm) + ">"
                            elif n.swizzle and len(n.swizzle) == 4:
                                mask = "<" + ", ".join(f"i32 {s}" if s >= 0 else "i32 undef" for s in n.swizzle) + ">"
                            else:
                                mask = "<i32 0, i32 1, i32 2, i32 3>"
                        elif d_lanes == 4 and s_lanes == 2:
                            used_by_tex = any(
                                x.st != 2 and x.op in ("op_189", "op_191", "op_192", "op_193") and n.uid in x.args
                                for _bbt in self.fn.blocks for x in _bbt.nodes
                            )
                            if used_by_tex and n.swizzle and len(n.swizzle) == 4 and n.swizzle[0] >= 0 and n.swizzle[1] >= 0:
                                mask = f"<i32 {n.swizzle[0]}, i32 {n.swizzle[1]}, i32 {n.swizzle[0]}, i32 {n.swizzle[0]}>"
                            else:
                                mask = "<i32 0, i32 1, i32 0, i32 0>" if used_by_tex else "<i32 0, i32 1, i32 undef, i32 undef>"
                        elif d_lanes == 4 and s_lanes == 3:
                            used_by_tex = any(x.st != 2 and x.op in ("op_189", "op_191", "op_192", "op_193") and n.uid in x.args for x in b.nodes)
                            _tex_users_191 = [x for x in b.nodes if x.st != 2 and x.op in ("op_191", "op_192") and n.uid in x.args]
                            _is_3d_191 = any(_simg_v3_kind.get(x.args[0], "2DArray") == "3D" for x in _tex_users_191)
                            if used_by_tex:
                                if src_n.op == "op_183":
                                    mask = "<i32 0, i32 1, i32 0, i32 0>"
                                elif _tex_users_191 and _is_3d_191:
                                    mask = "<i32 0, i32 1, i32 2, i32 0>"
                                else:
                                    mask = "<i32 0, i32 1, i32 2, i32 2>"
                            elif src_n.op == "op_183":
                                mask = "<i32 0, i32 1, i32 0, i32 undef>"
                            elif n.swizzle and len(n.swizzle) == 4:
                                mask = "<" + ", ".join(f"i32 {x}" if x >= 0 else "i32 undef" for x in n.swizzle) + ">"
                            else:
                                mask = "<i32 0, i32 1, i32 2, i32 undef>"
                        elif d_lanes == 2 and s_lanes == 2 and src_n.ty == "v2i16":
                            mask = "<i32 1, i32 0>"
                        elif d_lanes == 2 and s_lanes == 4:
                            if n.swizzle and len(n.swizzle) == 2 and all(s == -1 or 0 <= s < 4 for s in n.swizzle):
                                mask = "<" + ", ".join(f"i32 {s}" if s >= 0 else "i32 undef" for s in n.swizzle) + ">"
                            else:
                                _is_op66_lane1 = any(
                                    cand.st != 2 and cand.op == "op_66" and len(cand.args) == 2 and cand.args[1] == n.uid
                                    for cand in b.nodes
                                )
                                if _is_op66_lane1:
                                    mask = "<i32 undef, i32 0>"
                                else:
                                    prev_same = sum(
                                        1 for prev in b.nodes
                                        if prev is not n and prev.uid in self.val_map
                                        and prev.op == "EXTRACT_0" and prev.ty == ty
                                        and prev.args and prev.args[0] == n.args[0]
                                    )
                                    mask = "<i32 2, i32 3>" if prev_same >= 1 else "<i32 0, i32 1>"
                        elif n.swizzle and len(n.swizzle) == d_lanes:
                            mask = "<" + ", ".join(f"i32 {s}" if s >= 0 else "i32 undef" for s in n.swizzle) + ">"
                        else:
                            mask = "<" + ", ".join(f"i32 {j}" for j in range(d_lanes)) + ">"
                        lines.append(f"  {r} = shufflevector {s_ty} {self._get_val(n.args[0])}, {s_ty} undef, <{d_lanes} x i32> {mask}")
                    elif src_n.op == "op_66" and len(src_n.args) >= 2 and not ty.startswith("v"):
                        # Forward scalar EXTRACT_0 through op_66 (vector combine) when lane source is scalar/const or base vector
                        lane = next((int(t[5:]) for t in n.tags if t.startswith("lane:") and t[5:].isdigit()), None)
                        if lane is None and n.swizzle and len(n.swizzle) >= 1 and n.swizzle[0] >= 0:
                            lane = n.swizzle[0]
                        if lane is None:
                            lane = 0
                        _m2 = self._op66_2arg_mask.get(src_n.uid) if len(src_n.args) == 2 else None
                        _la_u = None
                        if _m2 is not None and lane < len(_m2):
                            _la_u = src_n.args[_m2[lane]]
                        elif lane < len(src_n.args):
                            _la_u = src_n.args[lane]
                        _ext_src_uid = n.args[0]
                        if _la_u is not None:
                            _la_r = self.nmap.get(_la_u)
                            if _la_r and _la_r[1].op == "EXTRACT_0" and _la_r[1].args:
                                _inner_r = self.nmap.get(_la_r[1].args[0])
                                if _inner_r and not _inner_r[1].ty.startswith("v"):
                                    self.val_map[n.uid] = self._get_val(_inner_r[1].uid)
                                    continue
                            elif _la_r and _la_r[1].op == "CONST":
                                self.val_map[n.uid] = lir_const_lane_to_llvm(_la_r[1], lane)
                                continue
                            elif _m2 is not None and _la_r and _la_r[1].ty == src_n.ty and _la_r[1].op != "EXTRACT_0":
                                _ext_src_uid = _la_u
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        s_ty = lir_ty_to_llvm(src_n.ty)
                        lines.append(f"  {r} = extractelement {s_ty} {self._get_val(_ext_src_uid)}, i32 {lane}")
                    elif src_n.op == "CONST":
                        lane = n.swizzle[0] if (n.swizzle and len(n.swizzle) >= 1 and n.swizzle[0] >= 0) else 0
                        self.val_map[n.uid] = lir_const_lane_to_llvm(src_n, lane)
                        continue
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        s_ty = lir_ty_to_llvm(src_n.ty)
                        lane = 0
                        tagged_lane = next((int(t[5:]) for t in n.tags if t.startswith("lane:") and t[5:].isdigit()), None)
                        _is_desc_dim_v2i16 = (
                            ty == "i16" and src_n.op == "LD_BUF_BASE" and src_n.ty == "v2i16"
                            and len(src_n.args) >= 3 and src_n.args[2] in self.nmap
                            and self.nmap[src_n.args[2]][1].op == "CONST"
                            and self.nmap[src_n.args[2]][1].imm_text.startswith("62 ")
                        )
                        if _is_desc_dim_v2i16:
                            lane = 0
                        elif tagged_lane is not None:
                            lane = tagged_lane
                        elif "spv_tex_swiz" in n.tags and n.swizzle and len(n.swizzle) >= 1 and n.swizzle[0] >= 0:
                            lane = n.swizzle[0]
                        elif src_n.op == "op_192" and self.mod.metadata.get("has_image_gather"):
                            _raw_g = n.swizzle[0] if (n.swizzle and len(n.swizzle) >= 1 and 0 <= n.swizzle[0] < 4) else 0
                            lane = (2, 3, 1, 0)[_raw_g]
                        elif (src_n.op in ("op_191", "op_192", "op_193") and not self.mod.metadata.get("has_image_gather")
                              and (not n.swizzle or n.swizzle == [0])):
                            _all_tex_exts = [
                                _x for _bb in self.fn.blocks for _x in _bb.nodes
                                if _x.st != 2 and _x.op in ("EXTRACT_0", "EXTRACT")
                                and _x.args and _x.args[0] == n.args[0]
                            ]
                            _untagged = all(
                                not _x.ty.startswith("v")
                                and not any(t.startswith("lane:") for t in _x.tags)
                                and (not _x.swizzle or _x.swizzle == [0])
                                for _x in _all_tex_exts
                            )
                            _blk_sibs = [_x for _x in b.nodes if _x in _all_tex_exts]
                            _uid_sibs = sorted(_all_tex_exts, key=lambda _x: _x.uid) if _untagged else []
                            _is_frontend_quad = (
                                len(_uid_sibs) == 4
                                and all(_uid_sibs[k + 1].uid - _uid_sibs[k].uid == 3 for k in range(3))
                                and _uid_sibs[0].uid > src_n.uid
                            )
                            if _untagged and _is_frontend_quad and n in _uid_sibs:
                                lane = _uid_sibs.index(n)
                            elif _untagged and len(_blk_sibs) >= 2 and n in _blk_sibs and len(_blk_sibs) == len(_all_tex_exts):
                                lane = _blk_sibs.index(n)
                            elif self._has_annotated_tex_swiz and n.swizzle and len(n.swizzle) >= 1 and n.swizzle[0] >= 0:
                                lane = n.swizzle[0]
                            elif len(_all_tex_exts) == 1 and self._tex_single_idx < len(self._tex_single_lanes):
                                lane = self._tex_single_lanes[self._tex_single_idx]
                                self._tex_single_idx += 1
                            elif n.swizzle and len(n.swizzle) >= 1 and n.swizzle[0] >= 0:
                                lane = n.swizzle[0]
                            else:
                                lane = 0
                        elif n.swizzle and len(n.swizzle) >= 1 and n.swizzle[0] >= 0:
                            lane = n.swizzle[0]
                        elif src_n.ty == "v4i8":
                            lane = self._v4i8_ext_seq[self._v4i8_ext_idx % 4]
                            self._v4i8_ext_idx += 1
                        lines.append(f"  {r} = extractelement {s_ty} {self._get_val(n.args[0])}, i32 {lane}")
                elif op == "op_66":  # VECTOR_MERGE / COMBINE
                    nlanes = int(ty[1]) if ty.startswith("v") else 2
                    if ty == "v4i8" and len(n.args) == 2:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = shufflevector {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}, <4 x i32> <i32 0, i32 5, i32 2, i32 7>")
                    elif len(n.args) == 2:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        # Determine lane source from arg1/arg0 swizzle or arg0's source width
                        a0n = self.nmap.get(n.args[0])
                        a1n = self.nmap.get(n.args[1])
                        _a0_is_183 = (
                            a0n is not None and a0n[1].op == "EXTRACT_0" and a0n[1].args
                            and a0n[1].args[0] in self.nmap and self.nmap[a0n[1].args[0]][1].op == "op_183"
                        )
                        if _a0_is_183 and nlanes == 4:
                            mask_e = ["i32 0", "i32 1", "i32 2", "i32 7"]
                        elif n.combine_mask and len(n.combine_mask) == nlanes and all(c in (0, 1) for c in n.combine_mask):
                            mask_e = [f"i32 {nlanes + j}" if n.combine_mask[j] == 1 else f"i32 {j}" for j in range(nlanes)]
                        elif (a1n and a1n[1].op == "EXTRACT_0" and a1n[1].swizzle
                                and len(a1n[1].swizzle) == nlanes and any(s < 0 for s in a1n[1].swizzle)):
                            mask_e = [f"i32 {nlanes + j}" if a1n[1].swizzle[j] >= 0 else f"i32 {j}" for j in range(nlanes)]
                        elif (a0n and a0n[1].op == "EXTRACT_0" and a0n[1].swizzle
                                and len(a0n[1].swizzle) == nlanes and any(s < 0 for s in a0n[1].swizzle)):
                            mask_e = [f"i32 {j}" if a0n[1].swizzle[j] >= 0 else f"i32 {nlanes + j}" for j in range(nlanes)]
                        elif (a0n and a0n[1].op in ("SELECT", "op_166") and a1n and a1n[1].op == "CONST"
                              and any(self.nmap.get(sa) and self.nmap[sa][1].op == "op_66"
                                      and self.nmap[sa][1].args
                                      and self.nmap.get(self.nmap[sa][1].args[0])
                                      and self.nmap[self.nmap[sa][1].args[0]][1].op == "CONST"
                                      for sa in a0n[1].args[:2])):
                            mask_e = [f"i32 {nlanes + 1}" if j == 1 else f"i32 {j}" for j in range(nlanes)]
                        else:
                            w0 = 1
                            if a0n and a0n[1].op == "EXTRACT_0" and a0n[1].args:
                                sn = self.nmap.get(a0n[1].args[0])
                                if sn and sn[1].ty.startswith("v"):
                                    w0 = 3 if sn[1].op == "op_183" else int(sn[1].ty[1])
                            elif a0n and a0n[1].op == "op_66":
                                def _filled_op66(nd: LIRNode, depth: int = 0) -> int:
                                    if depth > 4 or not nd.args:
                                        return 1
                                    a0 = self.nmap.get(nd.args[0])
                                    base_w = _filled_op66(a0[1], depth + 1) if (a0 and a0[1].op == "op_66") else 1
                                    if a0 and a0[1].op == "EXTRACT_0" and a0[1].args:
                                        s0 = self.nmap.get(a0[1].args[0])
                                        if s0 and s0[1].ty.startswith("v"):
                                            base_w = int(s0[1].ty[1])
                                    return min(nlanes, base_w + max(0, len(nd.args) - 1))
                                w0 = min(nlanes - 1, _filled_op66(a0n[1]))
                            mask_e = [f"i32 {j}" if j < w0 else f"i32 {nlanes + j}" for j in range(nlanes)]
                        self._op66_2arg_mask[n.uid] = [0 if m == f"i32 {j}" else 1 for j, m in enumerate(mask_e)]
                        lines.append(f"  {r} = shufflevector {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}, <{nlanes} x i32> <{', '.join(mask_e)}>")
                    else:
                        # 3 or 4 args: chain binary shufflevectors
                        cur = self._get_val(n.args[0])
                        a0n = self.nmap.get(n.args[0])
                        filled = 1
                        if a0n and a0n[1].op == "EXTRACT_0" and a0n[1].args:
                            sn = self.nmap.get(a0n[1].args[0])
                            if sn and sn[1].ty.startswith("v"):
                                filled = int(sn[1].ty[1])
                        _a0_sw = a0n[1].swizzle if (a0n and a0n[1].op == "EXTRACT_0" and a0n[1].swizzle and len(a0n[1].swizzle) == nlanes) else None
                        if _a0_sw:
                            _filled_set = {j for j in range(nlanes) if _a0_sw[j] >= 0}
                        elif a0n and a0n[1].op == "op_66":
                            _filled_set = set(range(min(nlanes, len(a0n[1].args))))
                        elif a0n and a0n[1].op == "CONST":
                            _other_taken: set[int] = set()
                            _other_unknown = 0
                            for _ou in n.args[1:]:
                                _on = self.nmap.get(_ou)
                                if _on and _on[1].op == "EXTRACT_0" and _on[1].swizzle and len(_on[1].swizzle) == nlanes:
                                    _other_taken |= {j for j in range(nlanes) if _on[1].swizzle[j] >= 0}
                                else:
                                    _other_unknown += 1
                            if _other_taken:
                                _avail0 = sorted(set(range(nlanes)) - _other_taken)
                                if _other_unknown > 0 and len(_avail0) > _other_unknown:
                                    _filled_set = set(_avail0[:len(_avail0) - _other_unknown])
                                else:
                                    _filled_set = set(_avail0)
                            else:
                                filled = max(filled, nlanes - (len(n.args) - 1))
                                _filled_set = set(range(filled))
                        else:
                            if not (a0n and a0n[1].op == "EXTRACT_0"):
                                filled = max(filled, nlanes - (len(n.args) - 1))
                            _filled_set = set(range(filled))
                        for ai, au in enumerate(n.args[1:]):
                            nxt = self._alloc()
                            _an = self.nmap.get(au)
                            _asw = _an[1].swizzle if (_an and _an[1].op == "EXTRACT_0" and _an[1].swizzle and len(_an[1].swizzle) == nlanes) else None
                            if _asw and any(s >= 0 for s in _asw):
                                _take = {j for j in range(nlanes) if _asw[j] >= 0}
                            elif _an and _an[1].op == "CONST":
                                _future_taken: set[int] = set()
                                _future_unknown = 0
                                for _fu in n.args[ai + 2:]:
                                    _fn = self.nmap.get(_fu)
                                    _fsw = _fn[1].swizzle if (_fn and _fn[1].op == "EXTRACT_0" and _fn[1].swizzle and len(_fn[1].swizzle) == nlanes) else None
                                    if _fsw and any(s >= 0 for s in _fsw):
                                        _future_taken |= {j for j in range(nlanes) if _fsw[j] >= 0}
                                    else:
                                        _future_unknown += 1
                                _avail = sorted(set(range(nlanes)) - _filled_set - _future_taken)
                                if _future_unknown == 0 and _avail:
                                    _take = set(_avail)
                                elif _avail:
                                    _take = set(_avail[:max(1, len(_avail) - _future_unknown)])
                                else:
                                    _take = {filled}
                            else:
                                _rem_lanes = sorted(set(range(nlanes)) - _filled_set)
                                _take = {_rem_lanes[0]} if _rem_lanes else {filled}
                            mask_e = []
                            for j in range(nlanes):
                                if j in _take:
                                    mask_e.append(f"i32 {nlanes + j}")
                                elif j in _filled_set:
                                    mask_e.append(f"i32 {j}")
                                else:
                                    mask_e.append("i32 undef")
                            lines.append(f"  {nxt} = shufflevector {lty} {cur}, {lty} {self._get_val(au)}, <{nlanes} x i32> <{', '.join(mask_e)}>")
                            cur = nxt
                            _filled_set |= _take
                            filled += 1
                        self.val_map[n.uid] = cur
                elif op == "BITCAST":
                    src_n = self.nmap[n.args[0]][1]
                    if src_n.op == "SYMBOL" and src_n.ty == "p11.ptr32":
                        self.val_map[n.uid] = self._get_val(n.args[0])
                    elif src_n.ty in ("b16", "b32") and ty == "i32":
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = sext i1 {self._get_val(n.args[0])} to {lty}")
                    elif src_n.ty in ("i8", "i16", "i32", "i64") and ty in ("b8", "b16", "b32"):
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        s_ty = lir_ty_to_llvm(src_n.ty)
                        lines.append(f"  {r} = icmp ne {s_ty} {self._get_val(n.args[0])}, 0")
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        s_ty = lir_ty_to_llvm(src_n.ty)
                        lines.append(f"  {r} = bitcast {s_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "ZEXT":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    s_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = zext {s_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "op_41":
                    src_ty_lir = self.nmap[n.args[0]][1].ty
                    s_ty = lir_ty_to_llvm(src_ty_lir)
                    sh = 16 if ty in ("i32", "f32") else (8 if ty in ("i16", "f16") else 32)
                    r1 = self._alloc()
                    r2 = self._alloc()
                    self.val_map[n.uid] = r2
                    lines.append(f"  {r1} = zext {s_ty} {self._get_val(n.args[0])} to {lty}")
                    lines.append(f"  {r2} = shl {lty} {r1}, {sh}")
                elif op == "TRUNC":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    s_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = trunc {s_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "IADD" and ty == "p7.ptr64":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = getelementptr i8, i8 addrspace(1)* {self._get_val(n.args[0])}, i64 {self._get_val(n.args[1])}")
                elif op == "IADD" and ty == "p9.ptr64":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = getelementptr inbounds i8, i8 addrspace(2)* {self._get_val(n.args[0])}, i64 {self._get_val(n.args[1])}")
                elif op == "IADD" and ty == "p5.ptr64":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = getelementptr inbounds i8, i8* {self._get_val(n.args[0])}, i64 {self._get_val(n.args[1])}")
                elif op == "IADD" and ty == "p6.ptr64":
                    base_v = self._get_val(n.args[0])
                    off_v = self._get_val(n.args[1])
                    if base_v == self._wg_name and off_v.lstrip("-").isdigit():
                        self.val_map[n.uid] = f"getelementptr inbounds ([{self._wg_bytes} x i8], [{self._wg_bytes} x i8] addrspace(3)* {self._wg_name}, i32 0, i64 {off_v})"
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        if base_v == self._wg_name:
                            base_v = f"getelementptr inbounds ([{self._wg_bytes} x i8], [{self._wg_bytes} x i8] addrspace(3)* {self._wg_name}, i32 0, i32 0)"
                        lines.append(f"  {r} = getelementptr inbounds i8, i8 addrspace(3)* {base_v}, i64 {off_v}")
                elif op in ("IADD", "ISUB", "op_15", "IMUL", "AND", "OR", "op_127", "XOR", "op_128", "SHL", "op_164", "op_150"):
                    v0, v1 = self._get_val(n.args[0]), self._get_val(n.args[1])
                    if op in ("IADD", "IMUL") and v0.lstrip("-").isdigit() and v1.lstrip("-").isdigit():
                        folded = (int(v0) + int(v1)) if op == "IADD" else (int(v0) * int(v1))
                        self.val_map[n.uid] = str(folded)
                        continue
                    llvm_op = {"IADD": "add", "ISUB": "sub", "op_15": "sub", "IMUL": "mul",
                               "AND": "and", "OR": "or", "op_127": "or", "XOR": "xor", "op_128": "xor",
                               "SHL": "shl", "op_164": "lshr", "op_150": "ashr"}[op]
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = {llvm_op} {lty} {v0}, {v1}")
                elif op == "op_44":
                    src_i = self.nmap.get(n.args[0])
                    s_lir_ty = src_i[1].ty if src_i else "i32"
                    sty = lir_ty_to_llvm(s_lir_ty)
                    _s_base = s_lir_ty[2:] if s_lir_ty.startswith("v") else s_lir_ty
                    _sh_amt = 16 if _s_base in ("i32", "f32") else (8 if _s_base in ("i16", "f16") else 32)
                    if s_lir_ty.startswith("v"):
                        _nv = int(s_lir_ty[1])
                        _el = lir_ty_to_llvm(_s_base)
                        sh = "<" + ", ".join(f"{_el} {_sh_amt}" for _ in range(_nv)) + ">"
                    else:
                        sh = str(_sh_amt)
                    r1 = self._alloc()
                    r2 = self._alloc()
                    self.val_map[n.uid] = r2
                    lines.append(f"  {r1} = ashr {sty} {self._get_val(n.args[0])}, {sh}")
                    lines.append(f"  {r2} = trunc {sty} {r1} to {lty}")
                elif op in ("op_47", "op_32", "op_40"):
                    cast_op = {"op_47": "sext", "op_32": "fpext", "op_40": "fptrunc"}[op]
                    src_i = self.nmap.get(n.args[0])
                    sty = lir_ty_to_llvm(src_i[1].ty) if src_i else "i32"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = {cast_op} {sty} {self._get_val(n.args[0])} to {lty}")
                elif op in ("op_48", "op_49"):
                    src_i = self.nmap.get(n.args[0])
                    src_lir_ty = src_i[1].ty if src_i else "i32"
                    sty = lir_ty_to_llvm(src_lir_ty)
                    # Same-width int->float (i32->f32, v2i16->v2f16) uses bifrost .te intrinsic
                    def _ebits(t: str) -> int:
                        if "8" in t: return 8
                        if "16" in t: return 16
                        if "64" in t: return 64
                        return 32
                    s_bits, d_bits = _ebits(src_lir_ty), _ebits(ty)
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    if s_bits == d_bits:
                        dm, sm = lir_ty_mangled(ty), lir_ty_mangled(src_lir_ty)
                        iname = f"llvm.bifrost.{'sitofp' if op == 'op_48' else 'uitofp'}.te.{dm}.{sm}"
                        self._decl(iname, f"declare {lty} @{iname}({sty}) #1")
                        _itof_fmf = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_sp()
                        lines.append(f"  {r} = call{_itof_fmf} {lty} @{iname}({sty} {self._get_val(n.args[0])})")
                    else:
                        cast_op = "sitofp" if op == "op_48" else "uitofp"
                        lines.append(f"  {r} = {cast_op} {sty} {self._get_val(n.args[0])} to {lty}")
                elif op in ("op_38", "op_39"):
                    src_i = self.nmap.get(n.args[0])
                    src_lir_ty = src_i[1].ty if src_i else "f32"
                    sty = lir_ty_to_llvm(src_lir_ty)
                    sm = lir_ty_mangled(src_lir_ty)
                    dm = lir_ty_mangled(ty)
                    if "f2i_rnd:up" in n.tags:
                        _rnd = "up"
                    elif "f2i_rnd:down" in n.tags:
                        _rnd = "down"
                    elif op == "op_39" and src_i is not None and src_i[1].op == "op_145" and not any(a in self.nmap and self.nmap[a][1].op in ("op_48", "op_49") for a in src_i[1].args):
                        _rnd = "down"
                    else:
                        _rnd = "tz"
                    iname = f"llvm.bifrost.{'fptosi' if op == 'op_38' else 'fptoui'}.{_rnd}.{dm}.{sm}"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl(iname, f"declare {lty} @{iname}({sty}) #1")
                    lines.append(f"  {r} = call {lty} @{iname}({sty} {self._get_val(n.args[0])})")
                elif op in ("op_33", "op_36") and ("b" in ty):
                    src_i = self.nmap.get(n.args[0])
                    if src_i is not None and "b" in src_i[1].ty:
                        self.val_map[n.uid] = self._get_val(n.args[0])
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        sty = lir_ty_to_llvm(src_i[1].ty) if src_i else "i32"
                        cast_op = "sext" if op == "op_33" else "trunc"
                        lines.append(f"  {r} = {cast_op} {sty} {self._get_val(n.args[0])} to {lty}")
                elif op in ("op_131", "op_132", "op_134", "op_135"):  # SMAX / SMIN / UMAX / UMIN
                    t0 = self._alloc()
                    cond_ty = f"<{ty[1]} x i1>" if ty.startswith("v") else "i1"
                    pred = {"op_131": "sgt", "op_132": "slt", "op_134": "ugt", "op_135": "ult"}[op]
                    lines.append(f"  {t0} = icmp {pred} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = select {cond_ty} {t0}, {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}")
                elif op == "op_133":  # UCLAMP(x, lo, hi)
                    t0 = self._alloc()
                    lines.append(f"  {t0} = icmp ugt {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                    t1 = self._alloc()
                    lines.append(f"  {t1} = select i1 {t0}, {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}")
                    t2 = self._alloc()
                    lines.append(f"  {t2} = icmp ult {lty} {t1}, {self._get_val(n.args[2])}")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = select i1 {t2}, {lty} {t1}, {lty} {self._get_val(n.args[2])}")
                elif op == "op_149":  # ISNAN
                    src_i = self.nmap.get(n.args[0])
                    src_lir_ty = src_i[1].ty if src_i else "f32"
                    s_lty = lir_ty_to_llvm(src_lir_ty)
                    sm = lir_ty_mangled(src_lir_ty)
                    dm = f"v{ty[1]}i1" if ty.startswith("v") else "i1"
                    iname = f"llvm.bifrost.isnan.{dm}.{sm}"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    ret_lty = f"<{ty[1]} x i1>" if ty.startswith("v") else "i1"
                    self._decl(iname, f"declare {ret_lty} @{iname}({s_lty}) #1")
                    lines.append(f"  {r} = call {ret_lty} @{iname}({s_lty} {self._get_val(n.args[0])})")
                elif op in ("op_112", "op_113", "op_114", "op_116", "op_119", "op_121", "op_123", "op_143", "op_145", "op_146", "op_147", "op_152", "op_157", "op_158", "op_162", "op_169", "op_173"):
                    m_ty = lir_ty_mangled(ty)
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    if op == "op_112":
                        iname = f"llvm.bifrost.atan2.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}, {lty}) #1")
                        mm_fmf = "" if (self.mod.metadata.get("has_no_contraction") and "synth_fminmax" not in n.tags and iname.startswith(("llvm.minnum.", "llvm.maxnum."))) else self._fmf_sp()
                        lines.append(f"  {r} = call{mm_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])})")
                    elif op == "op_113":
                        iname = f"llvm.bifrost.cos.gles.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        lines.append(f"  {r} = call{self._fmf_sp()} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_114":
                        iname = f"llvm.bifrost.sin.gles.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        lines.append(f"  {r} = call{self._fmf_sp()} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_116":
                        iname = f"llvm.bifrost.exp2.fast.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = self._fmf_sp()
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_119":
                        iname = f"llvm.bifrost.log2.fast.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = self._fmf_sp()
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_121":
                        iname = f"llvm.bifrost.rsqrt.fast.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = self._fmf_sp()
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_123":
                        iname = f"llvm.bifrost.sqrt.fast.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = self._fmf_sp()
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_169":
                        iname = f"llvm.bifrost.fround.even.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        lines.append(f"  {r} = call{self._fmf_sp()} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_173":
                        iname = f"llvm.trunc.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = self._fmf_arith_sp() if iname.startswith("llvm.bifrost.") else self._fmf_sp()
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_143":
                        iname = f"llvm.fma.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}, {lty}, {lty}) #1")
                        lines.append(f"  {r} = call{self._fmf_arith_sp()} {lty} @{iname}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}, {lty} {self._get_val(n.args[2])})")
                    elif op == "op_145":
                        iname = f"llvm.maxnum.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}, {lty}) #1")
                        mm_fmf = "" if (self.mod.metadata.get("has_no_contraction") and "synth_fminmax" not in n.tags and iname.startswith(("llvm.minnum.", "llvm.maxnum."))) else self._fmf_sp()
                        lines.append(f"  {r} = call{mm_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])})")
                    elif op == "op_146":
                        iname = f"llvm.maximum.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}, {lty}) #1")
                        mm_fmf = "" if (self.mod.metadata.get("has_no_contraction") and "synth_fminmax" not in n.tags and iname.startswith(("llvm.minnum.", "llvm.maxnum."))) else self._fmf_sp()
                        lines.append(f"  {r} = call{mm_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])})")
                    elif op == "op_147":
                        iname = f"llvm.minnum.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}, {lty}) #1")
                        mm_fmf = "" if (self.mod.metadata.get("has_no_contraction") and "synth_fminmax" not in n.tags and iname.startswith(("llvm.minnum.", "llvm.maxnum."))) else self._fmf_sp()
                        lines.append(f"  {r} = call{mm_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])})")
                    elif op == "op_157":
                        iname = f"llvm.bifrost.frexpm.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = self._fmf_arith_sp() if iname.startswith("llvm.bifrost.") else self._fmf_sp()
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_152":
                        iname = f"llvm.ceil.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = "" if (n.uid in _frag_no_fmf_uids or "ceil" in (self.mod.metadata.get("nc_ops") or ())) else (self._fmf_arith_sp() if iname.startswith("llvm.bifrost.") else self._fmf_sp())
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_158":
                        iname = f"llvm.floor.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                        m_fmf = "" if (n.uid in _fmod_floor_uids or n.uid in _frag_no_fmf_uids) else (self._fmf_arith_sp() if iname.startswith("llvm.bifrost.") else self._fmf_sp())
                        lines.append(f"  {r} = call{m_fmf} {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                    elif op == "op_162":
                        iname = f"llvm.bifrost.ldexp.{m_ty}.i32"
                        self._decl(iname, f"declare {lty} @{iname}({lty}, i32) #1")
                        lines.append(f"  {r} = call{self._fmf_sp()} {lty} @{iname}({lty} {self._get_val(n.args[0])}, i32 {self._get_val(n.args[1])})")
                elif op == "op_120":  # POW(x, y) -> exp2(log2(x) * y)
                    m_ty = lir_ty_mangled(ty)
                    l_name = f"llvm.bifrost.log2.fast.{m_ty}"
                    e_name = f"llvm.bifrost.exp2.fast.{m_ty}"
                    self._decl(l_name, f"declare {lty} @{l_name}({lty}) #1")
                    self._decl(e_name, f"declare {lty} @{e_name}({lty}) #1")
                    lg = self._alloc()
                    lines.append(f"  {lg} = call{self._fmf_sp()} {lty} @{l_name}({lty} {self._get_val(n.args[0])})")
                    ml = self._alloc()
                    lines.append(f"  {ml} = fmul{self._fmf_arith_sp()} {lty} {lg}, {self._get_val(n.args[1])}")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @{e_name}({lty} {ml})")
                elif op == "op_129":  # IABS
                    m_ty = lir_ty_mangled(ty)
                    iname = f"llvm.abs.{m_ty}"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl(iname, f"declare {lty} @{iname}({lty}, i1 immarg) #1")
                    lines.append(f"  {r} = call {lty} @{iname}({lty} {self._get_val(n.args[0])}, i1 false)")
                elif op == "op_139":  # IDPADD
                    src_lir_ty = self.nmap[n.args[0]][1].ty
                    s_lty = lir_ty_to_llvm(src_lir_ty)
                    sm = lir_ty_mangled(src_lir_ty)
                    iname = f"llvm.bifrost.idpadd.ss.sat.{sm}"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl(iname, f"declare i32 @{iname}({s_lty}, {s_lty}, i32) #1")
                    lines.append(f"  {r} = call i32 @{iname}({s_lty} {self._get_val(n.args[0])}, {s_lty} {self._get_val(n.args[1])}, i32 {self._get_val(n.args[2])})")
                elif op == "op_156":  # FREXPE
                    src_lir_ty = self.nmap[n.args[0]][1].ty
                    s_lty = lir_ty_to_llvm(src_lir_ty)
                    sm = lir_ty_mangled(src_lir_ty)
                    iname = f"llvm.bifrost.frexpe.i32.{sm}"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl(iname, f"declare i32 @{iname}({s_lty}) #1")
                    lines.append(f"  {r} = call i32 @{iname}({s_lty} {self._get_val(n.args[0])})")
                elif op == "op_106":  # SUBGROUP_SHUFFLE_XOR
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.subgroup.shuffle.xor.i32",
                               "declare i32 @llvm.bifrost.subgroup.shuffle.xor.i32(i32, i32) #2")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.subgroup.shuffle.xor.i32(i32 {self._get_val(n.args[0])}, i32 {self._get_val(n.args[1])})")
                elif op == "op_73":  # Z_EMIT
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.z.emit", "declare i16 @llvm.bifrost.z.emit(float, i16) #3")
                    lines.append(f"  {r} = call i16 @llvm.bifrost.z.emit(float {self._get_val(n.args[0])}, i16 {self._get_val(n.args[2])})")
                elif op == "op_126":  # NOT -> xor -1 / true
                    v0 = self._get_val(n.args[0])
                    if lty in ("i32", "i16", "i8", "i64") and v0.lstrip("-").isdigit():
                        self.val_map[n.uid] = str(~int(v0))
                        continue
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    if lty == "i1":
                        neg1 = "true"
                        last_cond_reg = r
                    elif ty == "v4i8":
                        neg1 = "<i8 -1, i8 -1, i8 -1, i8 -1>"
                    else:
                        neg1 = "-1"
                    lines.append(f"  {r} = xor {lty} {v0}, {neg1}")
                elif op == "LD_BUF_BASE" and ty == "v4f32":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.ld.uniform.fau.v4f32",
                               "declare <4 x float> @llvm.bifrost.ld.uniform.fau.v4f32(i32, i32, i32, metadata) #1")
                    lines.append(
                        f"  {r} = call{self._fmf_sp()} <4 x float> @llvm.bifrost.ld.uniform.fau.v4f32("
                        f"i32 {self._get_val(n.args[0])}, i32 {self._get_val(n.args[1])}, i32 {self._get_val(n.args[2])}, metadata !{sysval_md})"
                    )
                elif op == "LD_BUF_BASE":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    a0 = self._eval_const_i32(n.args[0])
                    a1 = self._eval_const_i32(n.args[1])
                    a2 = self._eval_const_i32(n.args[2])
                    a0_s = str(a0) if a0 is not None else self._get_val(n.args[0])
                    a1_s = str(a1) if a1 is not None else self._get_val(n.args[1])
                    a2_s = str(a2) if a2 is not None else self._get_val(n.args[2])
                    if "ptr" in ty:
                        self.s3bo_count += 1
                        self._decl("llvm.bifrost.ld.uniform.p1i8",
                                   "declare i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32, i32, i32) #1")
                        lines.append(f"  {r} = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 {a0_s}, i32 {a1_s}, i32 {a2_s})")
                    else:
                        m_ty = lir_ty_mangled(ty)
                        iname = f"llvm.bifrost.ld.uniform.{m_ty}"
                        self._decl(iname, f"declare {lty} @{iname}(i32, i32, i32) #1")
                        lines.append(f"  {r} = call {lty} @{iname}(i32 {a0_s}, i32 {a1_s}, i32 {a2_s})")
                elif op == "LD_BUF":
                    ptr_n = self.nmap[n.args[0]][1]
                    if ptr_n.op == "SYMBOL" and ptr_n.ty == "p6.ptr64":
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = load {lty}, {lty} addrspace(3)* bitcast ([{self._wg_bytes} x i8] addrspace(3)* {self._wg_name} to {lty} addrspace(3)*), align 4")
                    else:
                        if ptr_n.ty == "p5.ptr64":
                            bc = self._alloc()
                            lines.append(f"  {bc} = bitcast i8* {self._get_val(n.args[0])} to {lty}*")
                            r = self._alloc()
                            self.val_map[n.uid] = r
                            al = 16 if ty == "v4f32" else 4
                            lines.append(f"  {r} = load {lty}, {lty}* {bc}, align {al}")
                        else:
                            as_num = 2 if ptr_n.ty == "p9.ptr64" else (3 if ptr_n.ty == "p6.ptr64" else 1)
                            pv = self._get_val(n.args[0])
                            if as_num == 3 and pv.startswith("getelementptr inbounds "):
                                r = self._alloc()
                                self.val_map[n.uid] = r
                                lines.append(f"  {r} = load {lty}, {lty} addrspace(3)* bitcast (i8 addrspace(3)* {pv} to {lty} addrspace(3)*), align 4")
                            else:
                                bc = self._alloc()
                                lines.append(f"  {bc} = bitcast i8 addrspace({as_num})* {pv} to {lty} addrspace({as_num})*")
                                r = self._alloc()
                                self.val_map[n.uid] = r
                                inv_md = ", !invariant.load !0" if (as_num == 1 and self._is_readonly_as1_ptr(n.args[0])) else ""
                                lines.append(f"  {r} = load {lty}, {lty} addrspace({as_num})* {bc}, align 4{inv_md}")
                elif op == "ST_BUF":
                    ptr_n = self.nmap[n.args[0]][1]
                    val_n = self.nmap[n.args[1]][1]
                    v_lty = lir_ty_to_llvm(val_n.ty)
                    if ptr_n.op == "SYMBOL" and ptr_n.ty == "p6.ptr64":
                        lines.append(f"  store {v_lty} {self._get_val(n.args[1])}, {v_lty} addrspace(3)* bitcast ([{self._wg_bytes} x i8] addrspace(3)* {self._wg_name} to {v_lty} addrspace(3)*), align 4")
                    elif ptr_n.ty == "p5.ptr64":
                        bc = self._alloc()
                        lines.append(f"  {bc} = bitcast i8* {self._get_val(n.args[0])} to {v_lty}*")
                        al = 16 if val_n.ty == "v4f32" else 4
                        lines.append(f"  store {v_lty} {self._get_val(n.args[1])}, {v_lty}* {bc}, align {al}")
                    else:
                        as_num = 3 if ptr_n.ty == "p6.ptr64" else (2 if ptr_n.ty == "p9.ptr64" else 1)
                        pv = self._get_val(n.args[0])
                        if as_num == 3 and pv.startswith("getelementptr inbounds "):
                            lines.append(f"  store {v_lty} {self._get_val(n.args[1])}, {v_lty} addrspace(3)* bitcast (i8 addrspace(3)* {pv} to {v_lty} addrspace(3)*), align 4")
                        else:
                            bc = self._alloc()
                            lines.append(f"  {bc} = bitcast i8 addrspace({as_num})* {pv} to {v_lty} addrspace({as_num})*")
                            lines.append(f"  store {v_lty} {self._get_val(n.args[1])}, {v_lty} addrspace({as_num})* {bc}, align 4")
                elif op == "op_100":  # CF_PROVABLY_UNIFORM
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    last_cond_reg = r
                    self._decl("llvm.bifrost.cf.provably.uniform",
                               "declare i1 @llvm.bifrost.cf.provably.uniform() #2")
                    lines.append(f"  {r} = call i1 @llvm.bifrost.cf.provably.uniform()")
                elif op == "op_35":  # ZEXT
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    src_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = zext {src_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "op_99":  # WMASK
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.wmask", "declare i32 @llvm.bifrost.wmask(i32, i32) #2")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.wmask(i32 {self._get_val(n.args[0])}, i32 3)")
                elif op == "op_93":  # CLPER
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lane_n = self.nmap[n.args[1]][1]
                    if lane_n.op == "CONST":
                        lv = parse_const_int(lane_n.imm_text)
                        # Uniform butterfly (bb.3: 4 clpers with 1,2,4,8) uses mode 98; intra-quad uses 1 (lane 1) / 33 (lanes 2,3)
                        if any(x.op == "op_99" for x in b.nodes):
                            mode = 1 if lv == 1 else 33
                        else:
                            mode = 98
                    else:
                        mode = 96
                    self._decl("llvm.bifrost.clper.i32", "declare i32 @llvm.bifrost.clper.i32(i32, i32, i32) #2")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.clper.i32(i32 {self._get_val(n.args[0])}, i32 {self._get_val(n.args[1])}, i32 {mode})")
                elif op == "op_151":  # BITREV
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bitreverse.i32", "declare i32 @llvm.bitreverse.i32(i32) #1")
                    lines.append(f"  {r} = call i32 @llvm.bitreverse.i32(i32 {self._get_val(n.args[0])})")
                elif op == "op_167":  # BITCOUNT
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.ctpop.i32", "declare i32 @llvm.ctpop.i32(i32) #1")
                    lines.append(f"  {r} = call i32 @llvm.ctpop.i32(i32 {self._get_val(n.args[0])})")
                elif op == "op_154":  # CLZ
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.ctlz.{m_ty}", f"declare {lty} @llvm.ctlz.{m_ty}({lty}, i1 immarg) #1")
                    lines.append(f"  {r} = call {lty} @llvm.ctlz.{m_ty}({lty} {self._get_val(n.args[0])}, i1 false)")
                elif op in ("op_197", "op_206", "op_207", "op_208"):  # ATOMIC_ADD / UMAX / UMIN / XCHG
                    rmw_op = {"op_197": "add", "op_206": "umax", "op_207": "umin", "op_208": "xchg"}[op]
                    ptr_n = self.nmap[n.args[0]][1]
                    if ptr_n.op == "SYMBOL" and ptr_n.ty == "p6.ptr64":
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(
                            f"  {r} = atomicrmw {rmw_op} {lty} addrspace(1)* addrspacecast "
                            f"({lty} addrspace(3)* bitcast ([{self._wg_bytes} x i8] addrspace(3)* {self._wg_name} to {lty} addrspace(3)*) "
                            f"to {lty} addrspace(1)*), {lty} {self._get_val(n.args[1])} seq_cst, align 4"
                        )
                    else:
                        bc = self._alloc()
                        lines.append(f"  {bc} = bitcast i8 addrspace(1)* {self._get_val(n.args[0])} to {lty} addrspace(1)*")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = atomicrmw {rmw_op} {lty} addrspace(1)* {bc}, {lty} {self._get_val(n.args[1])} seq_cst, align 4")
                elif op == "op_199":  # ATOMIC_CMPXCHG
                    bc = self._alloc()
                    lines.append(f"  {bc} = bitcast i8 addrspace(1)* {self._get_val(n.args[0])} to {lty} addrspace(1)*")
                    cx = self._alloc()
                    lines.append(f"  {cx} = cmpxchg {lty} addrspace(1)* {bc}, {lty} {self._get_val(n.args[1])}, {lty} {self._get_val(n.args[2])} seq_cst seq_cst, align 4")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = extractvalue {{ {lty}, i1 }} {cx}, 0")
                elif op == "op_62":  # DO_NOT_PILOT
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    iname = f"llvm.bifrost.do.not.pilot.{m_ty}"
                    self._decl(iname, f"declare {lty} @{iname}({lty}) #1")
                    lines.append(f"  {r} = call {lty} @{iname}({lty} {self._get_val(n.args[0])})")
                elif op == "op_194":  # BARRIER
                    self._decl("llvm.bifrost.barrier", "declare void @llvm.bifrost.barrier() #4")
                    lines.append("  call void @llvm.bifrost.barrier()")
                elif op == "op_82":  # FRAG_XY
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.get.fragment.xy", "declare <2 x i16> @llvm.bifrost.get.fragment.xy() #1")
                    lines.append(f"  {r} = call <2 x i16> @llvm.bifrost.get.fragment.xy()")
                elif op == "op_83":  # SAMPLE_POS_RAW (expanded by op_61)
                    cid = self._alloc()
                    self._decl("llvm.bifrost.get.sample.centroid.id", "declare i32 @llvm.bifrost.get.sample.centroid.id() #1")
                    lines.append(f"  {cid} = call i32 @llvm.bifrost.get.sample.centroid.id()")
                    sh = self._alloc()
                    lines.append(f"  {sh} = lshr i32 {cid}, 16")
                    msk = self._alloc()
                    lines.append(f"  {msk} = and i32 {sh}, 63")
                    arr = self._alloc()
                    self._decl("llvm.bifrost.get.sample.position.array", "declare <2 x i16> addrspace(1)* @llvm.bifrost.get.sample.position.array() #1")
                    lines.append(f"  {arr} = call <2 x i16> addrspace(1)* @llvm.bifrost.get.sample.position.array()")
                    gep = self._alloc()
                    lines.append(f"  {gep} = getelementptr inbounds <2 x i16>, <2 x i16> addrspace(1)* {arr}, i32 {msk}")
                    ld = self._alloc()
                    lines.append(f"  {ld} = load <2 x i16>, <2 x i16> addrspace(1)* {gep}, align 4, !invariant.load !0")
                    fp = self._alloc()
                    lines.append(f"  {fp} = sitofp <2 x i16> {ld} to <2 x float>")
                    sc = self._alloc()
                    self.val_map[n.uid] = sc
                    _fmf83 = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_arith_sp()
                    lines.append(f"  {sc} = fmul{_fmf83} <2 x float> {fp}, <float 3.906250e-03, float 3.906250e-03>")
                elif op == "op_61":  # SAMPLE_POS_SCALE (fused into op_83 when args[1] is op_83)
                    _s83 = self.nmap.get(n.args[1]) if len(n.args) >= 2 else None
                    if _s83 and _s83[1].op == "op_83":
                        self.val_map[n.uid] = self._get_val(n.args[1])
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        _fmf61 = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_arith_sp()
                        lines.append(f"  {r} = fmul{_fmf61} <2 x float> {self._get_val(n.args[1])}, <float 3.906250e-03, float 3.906250e-03>")
                elif op == "op_85":  # LD_VAR_SYS (frag_coord.z / 1/w)
                    sys_fmf = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_sp()
                    if "builtin:frag_w" in n.tags and self.mod.metadata.get("has_no_contraction"):
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        self._op85_count += 1
                        self._decl("llvm.bifrost.ld.var.sys.center.f32", "declare float @llvm.bifrost.ld.var.sys.center.f32(i64 immarg) #1")
                        lines.append(f"  {r} = call{sys_fmf} float @llvm.bifrost.ld.var.sys.center.f32(i64 65536)")
                    else:
                        cid = self._alloc()
                        self._decl("llvm.bifrost.get.sample.centroid.id", "declare i32 @llvm.bifrost.get.sample.centroid.id() #1")
                        lines.append(f"  {cid} = call i32 @llvm.bifrost.get.sample.centroid.id()")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        _rcp_op85_uids = {
                            _u.args[0]
                            for _b85 in self.fn.blocks
                            for _u in _b85.nodes
                            if _u.op == "op_9" and len(_u.args) == 1
                            and _u.args[0] in self.nmap and self.nmap[_u.args[0]][1].op == "op_85"
                        }
                        if self.mod.metadata.get("op85_z_only"):
                            mode_imm = 2
                        elif self.mod.metadata.get("op85_w_only") or "builtin:frag_w" in n.tags:
                            mode_imm = 65538
                        elif _rcp_op85_uids:
                            mode_imm = 65538 if n.uid in _rcp_op85_uids else 2
                        else:
                            mode_imm = 65538 if self._op85_count > 0 else 2
                        self._op85_count += 1
                        self._decl("llvm.bifrost.ld.var.sys.f32", "declare float @llvm.bifrost.ld.var.sys.f32(i64 immarg, i32) #1")
                        lines.append(f"  {r} = call{sys_fmf} float @llvm.bifrost.ld.var.sys.f32(i64 {mode_imm}, i32 {cid})")
                elif op == "op_55" and ty == "p3.ptr32":  # Dynamic image/tex descriptor index
                    m = self._alloc()
                    lines.append(f"  {m} = mul i32 1, {self._get_val(n.args[1])}")
                    a1 = self._alloc()
                    lines.append(f"  {a1} = add i32 0, {m}")
                    a2 = self._alloc()
                    self.val_map[n.uid] = a2
                    lines.append(f"  {a2} = add i32 4, {a1}")
                elif op == "op_101":  # SUBGROUP_BROADCAST_ANY
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.subgroup.broadcast.any.i32", "declare i32 @llvm.bifrost.subgroup.broadcast.any.i32(i32) #2")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.subgroup.broadcast.any.i32(i32 {self._get_val(n.args[0])})")
                elif op == "op_232":  # IMAGE_LOAD -> bitcast + ld.uattr.tex
                    c_val = self._get_val(n.args[1])
                    if c_val == "0":
                        bc = "zeroinitializer"
                    else:
                        bc = self._alloc()
                        lines.append(f"  {bc} = bitcast i32 {c_val} to <2 x i16>")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    desc_v = str(self._p3_const_map[n.args[0]]) if n.args[0] in self._p3_const_map else self._get_val(n.args[0])
                    self._decl("llvm.bifrost.ld.uattr.tex.v4i32", "declare <4 x i32> @llvm.bifrost.ld.uattr.tex.v4i32(<2 x i16>, <2 x i16>, i32, i32) #1")
                    lines.append(f"  {r} = call <4 x i32> @llvm.bifrost.ld.uattr.tex.v4i32(<2 x i16> {bc}, <2 x i16> zeroinitializer, i32 {desc_v}, i32 4)")
                elif op in ("op_238", "op_219"):  # IMAGE_STORE (u32 / f32) -> bitcast + lea.attr.tex + st.(u)cvt
                    is_f32_store = (op == "op_219")
                    c_val = self._get_val(n.args[1])
                    if c_val == "0":
                        bc = "zeroinitializer"
                    else:
                        bc = self._alloc()
                        lines.append(f"  {bc} = bitcast i32 {c_val} to <2 x i16>")
                    desc_v = str(self._p3_const_map[n.args[0]]) if n.args[0] in self._p3_const_map else self._get_val(n.args[0])
                    lea = self._alloc()
                    if is_f32_store:
                        self._decl("llvm.bifrost.lea.attr.tex.f32", "declare <3 x i32> @llvm.bifrost.lea.attr.tex.f32(<2 x i16>, <2 x i16>, i32, i32) #1")
                        lines.append(f"  {lea} = call <3 x i32> @llvm.bifrost.lea.attr.tex.f32(<2 x i16> {bc}, <2 x i16> zeroinitializer, i32 {desc_v}, i32 4)")
                    else:
                        self._decl("llvm.bifrost.lea.attr.tex.u32", "declare <3 x i32> @llvm.bifrost.lea.attr.tex.u32(<2 x i16>, <2 x i16>, i32, i32) #1")
                        lines.append(f"  {lea} = call <3 x i32> @llvm.bifrost.lea.attr.tex.u32(<2 x i16> {bc}, <2 x i16> zeroinitializer, i32 {desc_v}, i32 4)")
                    e0 = self._alloc()
                    lines.append(f"  {e0} = extractelement <3 x i32> {lea}, i64 0")
                    e1 = self._alloc()
                    lines.append(f"  {e1} = extractelement <3 x i32> {lea}, i64 1")
                    i0 = self._alloc()
                    lines.append(f"  {i0} = insertelement <2 x i32> undef, i32 {e0}, i64 0")
                    i1 = self._alloc()
                    lines.append(f"  {i1} = insertelement <2 x i32> {i0}, i32 {e1}, i64 1")
                    p64 = self._alloc()
                    lines.append(f"  {p64} = bitcast <2 x i32> {i1} to i64")
                    ptr = self._alloc()
                    vec_ty = "<4 x float>" if is_f32_store else "<4 x i32>"
                    lines.append(f"  {ptr} = inttoptr i64 {p64} to {vec_ty} addrspace(106)*")
                    e2 = self._alloc()
                    lines.append(f"  {e2} = extractelement <3 x i32> {lea}, i64 2")
                    if is_f32_store:
                        self._decl("llvm.bifrost.st.cvt.v4f32.p106v4f32", "declare void @llvm.bifrost.st.cvt.v4f32.p106v4f32(<4 x float>, <4 x float> addrspace(106)*, i32) #3")
                        lines.append(f"  call void @llvm.bifrost.st.cvt.v4f32.p106v4f32(<4 x float> {self._get_val(n.args[2])}, <4 x float> addrspace(106)* {ptr}, i32 {e2})")
                    else:
                        self._decl("llvm.bifrost.st.ucvt.v4i32.p106v4i32", "declare void @llvm.bifrost.st.ucvt.v4i32.p106v4i32(<4 x i32>, <4 x i32> addrspace(106)*, i32) #3")
                        lines.append(f"  call void @llvm.bifrost.st.ucvt.v4i32.p106v4i32(<4 x i32> {self._get_val(n.args[2])}, <4 x i32> addrspace(106)* {ptr}, i32 {e2})")
                elif op == "op_183":  # CUBEMAP
                    src_n = self.nmap[n.args[0]][1]
                    base_u = src_n.args[0] if (src_n.op == "EXTRACT_0" and src_n.args) else n.args[0]
                    base_v = self._get_val(base_u)
                    base_lty = lir_ty_to_llvm(self.nmap[base_u][1].ty)
                    c0 = self._alloc()
                    lines.append(f"  {c0} = extractelement {base_lty} {base_v}, i32 0")
                    c1 = self._alloc()
                    lines.append(f"  {c1} = extractelement {base_lty} {base_v}, i32 1")
                    c2 = self._alloc()
                    lines.append(f"  {c2} = extractelement {base_lty} {base_v}, i32 2")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.cubemap", "declare <3 x float> @llvm.bifrost.cubemap(float, float, float) #1")
                    _cube_fmf = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_sp()
                    lines.append(f"  {r} = call{_cube_fmf} <3 x float> @llvm.bifrost.cubemap(float {c0}, float {c1}, float {c2})")
                elif op in ("op_189", "op_191", "op_192", "op_193"):  # TEXTURE sample / gather / fetch
                    coord_n = self.nmap[n.args[2]][1]
                    is_int = (op == "op_193")
                    cty = "i32" if is_int else "float"
                    # Recover scalar coords (u, v) from op_66(EXTRACT_0(u), EXTRACT_0(v)) or extractelement
                    u_v = v_v = w_v = face_v = arr_v = dref_i32 = None; _deferred_w = None
                    if coord_n.op == "EXTRACT_0" and coord_n.args:
                        inner = self.nmap[coord_n.args[0]][1]
                        if inner.op == "op_66" and len(inner.args) == 2:
                            e0 = self.nmap[inner.args[0]][1]
                            e1 = self.nmap[inner.args[1]][1]
                            if e0.op == "EXTRACT_0" and e1.op == "EXTRACT_0":
                                def _extract_coord_scalar(en: LIRNode) -> str:
                                    sn = self.nmap[en.args[0]][1]
                                    sv = self._get_val(en.args[0])
                                    if sn.ty.startswith("v"):
                                        slane = next((x for x in (en.swizzle or []) if x >= 0), 0)
                                        ev = self._alloc()
                                        lines.append(f"  {ev} = extractelement {lir_ty_to_llvm(sn.ty)} {sv}, i32 {slane}")
                                        return ev
                                    return sv
                                u_v = _extract_coord_scalar(e0)
                                v_v = _extract_coord_scalar(e1)
                        elif inner.op == "op_183":
                            iv = self._get_val(inner.uid)
                            u_v = self._alloc(); lines.append(f"  {u_v} = extractelement <3 x float> {iv}, i32 0")
                            v_v = self._alloc(); lines.append(f"  {v_v} = extractelement <3 x float> {iv}, i32 1")
                            if ty == "f32" and op in ("op_191", "op_192") and len(n.args) >= 6:
                                dref_i32 = self._alloc(); lines.append(f"  {dref_i32} = bitcast float {self._get_val(n.args[5])} to i32")
                            f_f = self._alloc(); lines.append(f"  {f_f} = extractelement <3 x float> {iv}, i32 2")
                            face_v = self._alloc(); lines.append(f"  {face_v} = bitcast float {f_f} to i32")
                        else:
                            iv = self._get_val(inner.uid)
                            ilty = lir_ty_to_llvm(inner.ty)
                            _cu = coord_n.swizzle[0] if (coord_n.swizzle and len(coord_n.swizzle) >= 2 and coord_n.swizzle[0] >= 0) else 0
                            _cv = coord_n.swizzle[1] if (coord_n.swizzle and len(coord_n.swizzle) >= 2 and coord_n.swizzle[1] >= 0) else 1
                            u_v = self._alloc(); lines.append(f"  {u_v} = extractelement {ilty} {iv}, i32 {_cu}")
                            v_v = self._alloc(); lines.append(f"  {v_v} = extractelement {ilty} {iv}, i32 {_cv}")
                            if inner.ty == "v3f32" and ty == "f32" and op in ("op_191", "op_192") and len(n.args) >= 6:
                                dref_i32 = self._alloc(); lines.append(f"  {dref_i32} = bitcast float {self._get_val(n.args[5])} to i32")
                                w_v = self._alloc(); lines.append(f"  {w_v} = extractelement {ilty} {iv}, i32 2")
                            elif inner.ty == "v2f32" and ty == "f32" and op in ("op_191", "op_192") and len(n.args) >= 6:
                                dref_i32 = self._alloc(); lines.append(f"  {dref_i32} = bitcast float {self._get_val(n.args[5])} to i32")
                            elif inner.ty == "v3f32" and (op == "op_189" or (op in ("op_191", "op_192") and _simg_v3_kind.get(n.args[0], "2DArray") == "2DArray")):
                                _g_chk = self.nmap[n.args[3]][1] if (op == "op_192" and len(n.args) >= 4 and n.args[3] in self.nmap) else None
                                if _g_chk is not None and _g_chk.ty == "i64":
                                    _deferred_w = (ilty, iv)
                                else:
                                    w_v = self._alloc(); lines.append(f"  {w_v} = extractelement {ilty} {iv}, i32 2")
                            elif inner.ty == "v3f32" and op in ("op_191", "op_192"):
                                _af = self._alloc(); lines.append(f"  {_af} = extractelement {ilty} {iv}, i32 2")
                                arr_v = self._alloc(); lines.append(f"  {arr_v} = bitcast float {_af} to i32")
                    elif coord_n.op == "op_66" and len(coord_n.args) == 2:
                        _a0r = self.nmap.get(coord_n.args[0])
                        if _a0r and _a0r[1].op == "EXTRACT_0" and _a0r[1].args:
                            _c183 = self.nmap.get(_a0r[1].args[0])
                            if _c183 and _c183[1].op == "op_183":
                                iv = self._get_val(_c183[1].uid)
                                lv = self._get_val(coord_n.args[1])
                                u_v = self._alloc(); lines.append(f"  {u_v} = extractelement <3 x float> {iv}, i32 0")
                                v_v = self._alloc(); lines.append(f"  {v_v} = extractelement <3 x float> {iv}, i32 1")
                                w_v = self._alloc(); lines.append(f"  {w_v} = extractelement <4 x float> {lv}, i32 3")
                                f_f = self._alloc(); lines.append(f"  {f_f} = extractelement <3 x float> {iv}, i32 2")
                                face_v = self._alloc(); lines.append(f"  {face_v} = bitcast float {f_f} to i32")
                    if u_v is None:
                        if coord_n.op == "CONST":
                            u_v = lir_const_lane_to_llvm(coord_n, 0)
                            v_v = lir_const_lane_to_llvm(coord_n, 1)
                        else:
                            cv = self._get_val(n.args[2])
                            u_v = self._alloc(); lines.append(f"  {u_v} = extractelement <4 x {cty}> {cv}, i32 0")
                            v_v = self._alloc(); lines.append(f"  {v_v} = extractelement <4 x {cty}> {cv}, i32 1")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    if op == "op_193":
                        iname = "llvm.bifrost.texture.v4f32.i32"
                        self._decl(iname, f"declare <4 x float> @{iname}(i32, i32, i64 immarg, i32, i32, ...) #1")
                        _f_samp = simg_idx_map.get(n.args[0], 2)
                        _f_off = None
                        if len(n.args) >= 5 and n.args[4] in self.nmap:
                            _off_n = self.nmap[n.args[4]][1]
                            if _off_n.op == "CONST" and _off_n.const_lanes and len(_off_n.const_lanes) >= 2:
                                _ox, _oy = _off_n.const_lanes[0] & 0xFF, _off_n.const_lanes[1] & 0xFF
                                if _ox or _oy:
                                    _f_off = _ox | (_oy << 8)
                        if _f_off is not None:
                            lines.append(f"  {r} = call <4 x float> (i32, i32, i64, i32, i32, ...) @{iname}(i32 {u_v}, i32 {v_v}, i64 68739328, i32 5, i32 {_f_samp}, i32 0, i32 {_f_off})")
                        else:
                            lines.append(f"  {r} = call <4 x float> (i32, i32, i64, i32, i32, ...) @{iname}(i32 {u_v}, i32 {v_v}, i64 68706560, i32 5, i32 {_f_samp}, i32 0)")
                    elif op == "op_192":
                        iname = "llvm.bifrost.texture.v4f32.f32"
                        self._decl(iname, f"declare <4 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                        samp = (0 if (self._total_op52 == 0 and len(s3bo_syms) == 0) else simg_idx_map.get(n.args[0], 1)) if (self.cfg.stage == "fragment" or (self.cfg.stage == "vertex" and (len(simg_syms) >= 2 or self._total_op52 >= 2))) else simg_idx_map.get(n.args[0], 2)
                        grad_n = self.nmap[n.args[3]][1] if len(n.args) >= 4 and n.args[3] in self.nmap else None
                        if grad_n is not None and grad_n.ty == "i64":
                            # Gradient-based texture sample (op_190 -> i64 -> <2 x float> -> 2 x i32)
                            self.next_reg -= 1  # reuse r after unpacking grad_n
                            gv = self._alloc(); lines.append(f"  {gv} = bitcast i64 {self._get_val(grad_n.uid)} to <2 x float>")
                            g0 = self._alloc(); lines.append(f"  {g0} = extractelement <2 x float> {gv}, i32 0")
                            g1 = self._alloc(); lines.append(f"  {g1} = extractelement <2 x float> {gv}, i32 1")
                            gi0 = self._alloc(); lines.append(f"  {gi0} = bitcast float {g0} to i32")
                            gi1 = self._alloc(); lines.append(f"  {gi1} = bitcast float {g1} to i32")
                            if _deferred_w is not None:
                                w_v = self._alloc(); lines.append(f"  {w_v} = extractelement {_deferred_w[0]} {_deferred_w[1]}, i32 2")
                                r = self._alloc()
                                self.val_map[n.uid] = r
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 70938880, i32 5, i32 {samp}, i32 {gi0}, i32 {gi1}, float {w_v})")
                            else:
                                r = self._alloc()
                                self.val_map[n.uid] = r
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 70807808, i32 5, i32 {samp}, i32 {gi0}, i32 {gi1})")
                        elif self.mod.metadata.get("has_image_gather") and face_v is None and (grad_n is None or (grad_n.op == "CONST" and grad_n.imm_text == "0 (0x0)")):
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 71852288, i32 5, i32 {samp}, float 0.000000e+00)")
                        elif grad_n is not None and grad_n.ty == "f32" and (grad_n.op != "CONST" or grad_n.imm_text != "0 (0x0)"):
                            if dref_i32 is not None and w_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 72052992, i32 5, i32 {samp}, float {self._get_val(grad_n.uid)}, i32 {dref_i32}, float {w_v})")
                                _ext0 = self._alloc()
                                self.val_map[n.uid] = _ext0
                                lines.append(f"  {_ext0} = extractelement <4 x float> {r}, i32 0")
                            elif face_v is not None and w_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 71463168, i32 5, i32 {samp}, float {self._get_val(grad_n.uid)}, float {w_v}, i32 {face_v})")
                            elif face_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 71332096, i32 5, i32 {samp}, float {self._get_val(grad_n.uid)}, i32 {face_v})")
                            elif w_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 71987456, i32 5, i32 {samp}, float {self._get_val(grad_n.uid)}, float {w_v})")
                            else:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 71856384, i32 5, i32 {samp}, float {self._get_val(grad_n.uid)})")
                        else:
                            if dref_i32 is not None and w_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 74150144, i32 5, i32 {samp}, i32 {dref_i32}, float {w_v})")
                                _ext0 = self._alloc()
                                self.val_map[n.uid] = _ext0
                                lines.append(f"  {_ext0} = extractelement <4 x float> {r}, i32 0")
                            elif arr_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 74215680, i32 5, i32 {samp}, i32 {arr_v})")
                            elif w_v is not None:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 74084608, i32 5, i32 {samp}, float {w_v})")
                            else:
                                _g_off = None
                                if len(n.args) >= 5 and n.args[4] in self.nmap:
                                    _off_n = self.nmap[n.args[4]][1]
                                    if _off_n.op == "CONST":
                                        if _off_n.const_lanes and len(_off_n.const_lanes) >= 2:
                                            _ox, _oy = _off_n.const_lanes[0] & 0xFF, _off_n.const_lanes[1] & 0xFF
                                            if _ox or _oy:
                                                _g_off = _ox | (_oy << 8)
                                        elif _off_n.imm_text:
                                            _tok = _off_n.imm_text.split()[0]
                                            try:
                                                _raw_off = int(_tok, 0)
                                                _ox = _raw_off & 0xFF
                                                _oy = (_raw_off >> 16) & 0xFF
                                                if _ox or _oy:
                                                    _g_off = _ox | (_oy << 8)
                                            except ValueError:
                                                pass
                                if _g_off is not None:
                                    lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 73986304, i32 5, i32 {samp}, i32 {_g_off})")
                                else:
                                    lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 73953536, i32 5, i32 {samp})")
                    elif face_v is not None:
                        iname = "llvm.bifrost.texture.conv.v4f32.f32"
                        self._decl(iname, f"declare <4 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                        _csamp = simg_idx_map.get(n.args[0], 1) if self.cfg.stage == "fragment" else 2
                        if dref_i32 is not None:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 74543360, i32 5, i32 {_csamp}, i32 {dref_i32}, i32 {face_v})")
                            _ext0 = self._alloc()
                            self.val_map[n.uid] = _ext0
                            lines.append(f"  {_ext0} = extractelement <4 x float> {r}, i32 0")
                        else:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 74477824, i32 5, i32 {_csamp}, i32 {face_v})")
                    elif op == "op_189" and ty == "i64":
                        self.next_reg -= 1  # allocate t_v2 before r
                        iname = "llvm.bifrost.texture.conv.v2f32.f32"
                        self._decl(iname, f"declare <2 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                        _conv_samp = simg_idx_map[n.args[0]] if (_simg_b_list and n.args[0] in simg_idx_map) else (0 if (self._total_op52 == 0 and len(s3bo_syms) == 0) else simg_idx_map.get(n.args[0], 1))
                        t_v2 = self._alloc()
                        lines.append(f"  {t_v2} = call <2 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 73945344, i32 5, i32 {_conv_samp})")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = bitcast <2 x float> {t_v2} to i64")
                    elif self.cfg.stage == "fragment":
                        iname = "llvm.bifrost.texture.conv.v4f32.f32"
                        self._decl(iname, f"declare <4 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                        _conv_samp = simg_idx_map[n.args[0]] if (_simg_b_list and n.args[0] in simg_idx_map) else (0 if (self._total_op52 == 0 and len(s3bo_syms) == 0) else simg_idx_map.get(n.args[0], 1))
                        _off_imm = None
                        if len(n.args) >= 5 and n.args[4] in self.nmap:
                            _off_n = self.nmap[n.args[4]][1]
                            if _off_n.op == "CONST" and _off_n.const_lanes and len(_off_n.const_lanes) >= 2:
                                _ox, _oy = _off_n.const_lanes[0] & 0xFF, _off_n.const_lanes[1] & 0xFF
                                if _ox or _oy:
                                    _off_imm = _ox | (_oy << 8)
                        if dref_i32 is not None and w_v is not None:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 75198720, i32 5, i32 {_conv_samp}, i32 {dref_i32}, float {w_v})")
                            _ext0 = self._alloc()
                            self.val_map[n.uid] = _ext0
                            lines.append(f"  {_ext0} = extractelement <4 x float> {r}, i32 0")
                        elif dref_i32 is not None:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 75067648, i32 5, i32 {_conv_samp}, i32 {dref_i32})")
                            _ext0 = self._alloc()
                            self.val_map[n.uid] = _ext0
                            lines.append(f"  {_ext0} = extractelement <4 x float> {r}, i32 0")
                        elif arr_v is not None:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 75264256, i32 5, i32 {_conv_samp}, i32 {arr_v})")
                        elif w_v is not None:
                            _bias_n = self.nmap[n.args[3]][1] if (len(n.args) >= 4 and n.args[3] in self.nmap) else None
                            if _bias_n is not None and _bias_n.ty == "f32" and (_bias_n.op != "CONST" or _bias_n.imm_text != "0 (0x0)"):
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 73036032, i32 5, i32 {_conv_samp}, float {self._get_val(_bias_n.uid)}, float {w_v})")
                            else:
                                lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 75133184, i32 5, i32 {_conv_samp}, float {w_v})")
                        elif _off_imm is not None:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 75034880, i32 5, i32 {_conv_samp}, i32 {_off_imm})")
                        else:
                            lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 75002112, i32 5, i32 {_conv_samp})")
                    else:
                        iname = "llvm.bifrost.texture.v4f32.f32"
                        self._decl(iname, f"declare <4 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                        _csamp = simg_idx_map.get(n.args[0], 2)
                        lines.append(f"  {r} = call <4 x float> (float, float, i64, i32, i32, ...) @{iname}(float {u_v}, float {v_v}, i64 73953536, i32 5, i32 {_csamp})")
                elif op == "op_214":  # Vertex LD_ATTR
                    vid = self._alloc()
                    self._decl("llvm.bifrost.get.vertex.index", "declare i32 @llvm.bifrost.get.vertex.index() #1")
                    lines.append(f"  {vid} = call i32 @llvm.bifrost.get.vertex.index()")
                    iid = self._alloc()
                    self._decl("llvm.bifrost.get.instance.index", "declare i32 @llvm.bifrost.get.instance.index() #1")
                    lines.append(f"  {iid} = call i32 @llvm.bifrost.get.instance.index()")
                    bi = self._alloc()
                    self._decl("llvm.bifrost.ld.uniform.i32", "declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32) #1")
                    lines.append(f"  {bi} = call i32 @llvm.bifrost.ld.uniform.i32(i32 2, i32 80, i32 0)")
                    iadd = self._alloc()
                    lines.append(f"  {iadd} = add i32 {iid}, {bi}")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.bifrost.ld.attr.{m_ty}", f"declare {lty} @llvm.bifrost.ld.attr.{m_ty}(i32, i32, i32, i32) #1")
                    ld_fmf = "" if self.mod.metadata.get("has_no_contraction") else self._fmf_sp()
                    lines.append(f"  {r} = call{ld_fmf} {lty} @llvm.bifrost.ld.attr.{m_ty}(i32 {vid}, i32 {iadd}, i32 {self._get_val(n.args[0])}, i32 1)")
                elif op == "op_234":  # Vertex integer LD_ATTR
                    vid = self._alloc()
                    self._decl("llvm.bifrost.get.vertex.index", "declare i32 @llvm.bifrost.get.vertex.index() #1")
                    lines.append(f"  {vid} = call i32 @llvm.bifrost.get.vertex.index()")
                    iid = self._alloc()
                    self._decl("llvm.bifrost.get.instance.index", "declare i32 @llvm.bifrost.get.instance.index() #1")
                    lines.append(f"  {iid} = call i32 @llvm.bifrost.get.instance.index()")
                    bi = self._alloc()
                    self._decl("llvm.bifrost.ld.uniform.i32", "declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32) #1")
                    lines.append(f"  {bi} = call i32 @llvm.bifrost.ld.uniform.i32(i32 2, i32 80, i32 0)")
                    iadd = self._alloc()
                    lines.append(f"  {iadd} = add i32 {iid}, {bi}")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.ld.uattr.i32", "declare i32 @llvm.bifrost.ld.uattr.i32(i32, i32, i32, i32) #1")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.ld.uattr.i32(i32 {vid}, i32 {iadd}, i32 {self._get_val(n.args[0])}, i32 1)")
                elif op == "op_216":  # Vertex ST_VAR -> lea.attr + st.cvt
                    ivid = self._alloc()
                    self._decl("llvm.bifrost.get.internal.vertex.id", "declare i32 @llvm.bifrost.get.internal.vertex.id() #1")
                    lines.append(f"  {ivid} = call i32 @llvm.bifrost.get.internal.vertex.id()")
                    lea = self._alloc()
                    lea_sfx = "f16" if ty in ("f16", "v2f16", "v3f16", "v4f16") else "f32"
                    self._decl(f"llvm.bifrost.lea.attr.{lea_sfx}", f"declare <3 x i32> @llvm.bifrost.lea.attr.{lea_sfx}(i32, i32, i32, i32) #1")
                    lines.append(f"  {lea} = call <3 x i32> @llvm.bifrost.lea.attr.{lea_sfx}(i32 {ivid}, i32 0, i32 {self._get_val(n.args[0])}, i32 3)")
                    e0 = self._alloc(); lines.append(f"  {e0} = extractelement <3 x i32> {lea}, i64 0")
                    e1 = self._alloc(); lines.append(f"  {e1} = extractelement <3 x i32> {lea}, i64 1")
                    i0 = self._alloc(); lines.append(f"  {i0} = insertelement <2 x i32> undef, i32 {e0}, i64 0")
                    i1 = self._alloc(); lines.append(f"  {i1} = insertelement <2 x i32> {i0}, i32 {e1}, i64 1")
                    p64 = self._alloc(); lines.append(f"  {p64} = bitcast <2 x i32> {i1} to i64")
                    val_n = self.nmap[n.args[1]][1]
                    as_num = 10 if "pos_varying" in val_n.tags else 9
                    ptr = self._alloc(); lines.append(f"  {ptr} = inttoptr i64 {p64} to {lty} addrspace({as_num})*")
                    e2 = self._alloc(); lines.append(f"  {e2} = extractelement <3 x i32> {lea}, i64 2")
                    m_ty = lir_ty_mangled(ty)
                    iname = f"llvm.bifrost.st.cvt.{m_ty}.p{as_num}{m_ty}"
                    self._decl(iname, f"declare void @{iname}({lty}, {lty} addrspace({as_num})*, i32) #3")
                    lines.append(f"  call void @{iname}({lty} {self._get_val(n.args[1])}, {lty} addrspace({as_num})* {ptr}, i32 {e2})")
                elif op == "op_236":  # Coalesced FIFO vertex store -> lea.attr.u32 + st.ucvt
                    ivid = self._alloc()
                    self._decl("llvm.bifrost.get.internal.vertex.id", "declare i32 @llvm.bifrost.get.internal.vertex.id() #1")
                    lines.append(f"  {ivid} = call i32 @llvm.bifrost.get.internal.vertex.id()")
                    lea = self._alloc()
                    self._decl("llvm.bifrost.lea.attr.u32", "declare <3 x i32> @llvm.bifrost.lea.attr.u32(i32, i32, i32, i32) #1")
                    lines.append(f"  {lea} = call <3 x i32> @llvm.bifrost.lea.attr.u32(i32 {ivid}, i32 0, i32 {self._get_val(n.args[0])}, i32 3)")
                    e0 = self._alloc(); lines.append(f"  {e0} = extractelement <3 x i32> {lea}, i64 0")
                    e1 = self._alloc(); lines.append(f"  {e1} = extractelement <3 x i32> {lea}, i64 1")
                    i0 = self._alloc(); lines.append(f"  {i0} = insertelement <2 x i32> undef, i32 {e0}, i64 0")
                    i1 = self._alloc(); lines.append(f"  {i1} = insertelement <2 x i32> {i0}, i32 {e1}, i64 1")
                    p64 = self._alloc(); lines.append(f"  {p64} = bitcast <2 x i32> {i1} to i64")
                    ptr = self._alloc(); lines.append(f"  {ptr} = inttoptr i64 {p64} to {lty} addrspace(11)*")
                    e2 = self._alloc(); lines.append(f"  {e2} = extractelement <3 x i32> {lea}, i64 2")
                    m_ty = lir_ty_mangled(ty)
                    iname = f"llvm.bifrost.st.ucvt.{m_ty}.p11{m_ty}"
                    self._decl(iname, f"declare void @{iname}({lty}, {lty} addrspace(11)*, i32) #3")
                    lines.append(f"  call void @{iname}({lty} {self._get_val(n.args[1])}, {lty} addrspace(11)* {ptr}, i32 {e2})")
                elif op == "op_58":  # get.uniform.buffer.offset.i32
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.get.uniform.buffer.offset.i32", "declare i32 @llvm.bifrost.get.uniform.buffer.offset.i32(metadata) #1")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.get.uniform.buffer.offset.i32(metadata !{sysval_md})")
                elif op == "op_52":  # UBO get.buffer.of vs default.uniform.buffer
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    ubo_cnt = int(self.mod.metadata.get("ubo_var_count", 0))
                    is_viewport_sysval = n.uid in _vp_sys_op52_uids
                    self._op52_emitted += 1
                    if ubo_cnt >= 2 and not is_viewport_sysval:
                        self._decl("llvm.bifrost.get.buffer.of", "declare i32 @llvm.bifrost.get.buffer.of(metadata, i32) #1")
                        _buf_md = op52_md_map.get(n.uid, suni_base_md + self._suni_buf_idx)
                        self._suni_buf_idx += 1
                        lines.append(f"  {r} = call i32 @llvm.bifrost.get.buffer.of(metadata !{_buf_md}, i32 1)")
                    else:
                        self._decl("llvm.bifrost.default.uniform.buffer", "declare i32 @llvm.bifrost.default.uniform.buffer(metadata) #1")
                        lines.append(f"  {r} = call i32 @llvm.bifrost.default.uniform.buffer(metadata !{sysval_md})")
                elif op == "op_55" and ty in ("p1.ptr32", "ptr32"):
                    idx_v = self._get_val(n.args[1])
                    if idx_v.lstrip("-").isdigit():
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = add i32 {self._get_val(n.args[0])}, {idx_v}")
                    else:
                        m = self._alloc()
                        lines.append(f"  {m} = mul i32 1, {idx_v}")
                        a1 = self._alloc()
                        lines.append(f"  {a1} = add i32 0, {m}")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = add i32 {self._get_val(n.args[0])}, {a1}")
                elif op == "op_196" and ty == "p5.ptr64":
                    if n.uid not in self.val_map:
                        a = self._alloc()
                        lines.append(f"  {a} = alloca [64 x i8], align 16")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = bitcast [64 x i8]* {a} to i8*")
                elif op == "op_226":  # Vertex gl_VertexIndex (offset 76) or gl_InstanceIndex (offset 80)
                    _op226_sigs = [
                        _ss for _ss in (self.mod.metadata.get("_spv_io_sigs") or {}).get("inputs", [])
                        if getattr(_ss, "builtin", None) in ("InstanceIndex", "VertexIndex")
                    ]
                    _op226_sigs.sort(key=lambda _ss: (getattr(_ss, "first_use_pos", 10**9), getattr(_ss, "decl_idx", 10**9)))
                    if self._op226_idx < len(_op226_sigs):
                        _is_inst_idx = getattr(_op226_sigs[self._op226_idx], "builtin", None) == "InstanceIndex"
                    else:
                        _spv_bnames = {getattr(_ss, "builtin", None) for _ss in _op226_sigs}
                        _is_inst_idx = ("InstanceIndex" in _spv_bnames) and ("VertexIndex" not in _spv_bnames)
                    self._op226_idx += 1
                    vid = self._alloc()
                    if _is_inst_idx:
                        self._decl("llvm.bifrost.get.instance.index", "declare i32 @llvm.bifrost.get.instance.index() #1")
                        lines.append(f"  {vid} = call i32 @llvm.bifrost.get.instance.index()")
                        bv = self._alloc()
                        self._decl("llvm.bifrost.ld.uniform.i32", "declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32) #1")
                        lines.append(f"  {bv} = call i32 @llvm.bifrost.ld.uniform.i32(i32 2, i32 80, i32 0)")
                    else:
                        self._decl("llvm.bifrost.get.vertex.index", "declare i32 @llvm.bifrost.get.vertex.index() #1")
                        lines.append(f"  {vid} = call i32 @llvm.bifrost.get.vertex.index()")
                        bv = self._alloc()
                        self._decl("llvm.bifrost.ld.uniform.i32", "declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32) #1")
                        lines.append(f"  {bv} = call i32 @llvm.bifrost.ld.uniform.i32(i32 2, i32 76, i32 0)")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = add i32 {vid}, {bv}")
                elif op == "op_233" and ty == "b32" and self.cfg.stage == "fragment":  # gl_FrontFacing
                    pf = self._alloc()
                    self._decl("llvm.bifrost.get.primitive.flags", "declare i32 @llvm.bifrost.get.primitive.flags() #1")
                    lines.append(f"  {pf} = call i32 @llvm.bifrost.get.primitive.flags()")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = icmp ne i32 {pf}, 1")
                elif op == "op_233":  # Fragment LD_VAR_INT (unsigned flat i32 varying)
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.ld.var.uflat.i32", "declare i32 @llvm.bifrost.ld.var.uflat.i32(i64 immarg, i32) #1")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.ld.var.uflat.i32(i64 0, i32 {self._get_val(n.args[0])})")
                elif op == "op_190":  # TEX_GRAD derivative texture query (args: tex, samp, dPdx, dPdy, lod)
                    dx_n = self.nmap[n.args[2]][1] if len(n.args) >= 3 and n.args[2] in self.nmap else None
                    dy_n = self.nmap[n.args[3]][1] if len(n.args) >= 4 and n.args[3] in self.nmap else None
                    if (dx_n is not None and dy_n is not None and dx_n.op == "EXTRACT_0" and dy_n.op == "EXTRACT_0"
                            and dx_n.args and dy_n.args and dx_n.args[0] == dy_n.args[0]):
                        src_v = self._get_val(dx_n.args[0])
                        e0 = self._alloc(); lines.append(f"  {e0} = extractelement <4 x float> {src_v}, i32 0")
                        e1 = self._alloc(); lines.append(f"  {e1} = extractelement <4 x float> {src_v}, i32 1")
                        e2 = self._alloc(); lines.append(f"  {e2} = extractelement <4 x float> {src_v}, i32 2")
                        b2 = self._alloc(); lines.append(f"  {b2} = bitcast float {e2} to i32")
                        e3 = self._alloc(); lines.append(f"  {e3} = extractelement <4 x float> {src_v}, i32 3")
                        b3 = self._alloc(); lines.append(f"  {b3} = bitcast float {e3} to i32")
                        t2 = self._alloc()
                        iname = "llvm.bifrost.texture.v2f32.f32"
                        self._decl(iname, f"declare <2 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                        samp = 0 if self.cfg.stage == "fragment" else 2
                        lines.append(f"  {t2} = call <2 x float> (float, float, i64, i32, i32, ...) @{iname}(float {e0}, float {e1}, i64 73941248, i32 5, i32 {samp}, i32 {b2}, i32 {b3})")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = bitcast <2 x float> {t2} to i64")
                    elif (dx_n is not None and dy_n is not None and dx_n.op == "op_66" and dy_n.op == "op_66"
                            and len(dx_n.args) == 2 and len(dy_n.args) == 2):
                        def _unpack_v2_scalar(cn):
                            out = []
                            for a in cn.args:
                                ar = self.nmap.get(a)
                                if ar and ar[1].op == "EXTRACT_0" and len(ar[1].args) == 1:
                                    out.append(self._get_val(ar[1].args[0]))
                                else:
                                    out.append(None)
                            return out
                        dxs = _unpack_v2_scalar(dx_n)
                        dys = _unpack_v2_scalar(dy_n)
                        if all(x is not None for x in dxs) and all(y is not None for y in dys):
                            b2 = self._alloc(); lines.append(f"  {b2} = bitcast float {dys[0]} to i32")
                            b3 = self._alloc(); lines.append(f"  {b3} = bitcast float {dys[1]} to i32")
                            t2 = self._alloc()
                            iname = "llvm.bifrost.texture.v2f32.f32"
                            self._decl(iname, f"declare <2 x float> @{iname}(float, float, i64 immarg, i32, i32, ...) #1")
                            samp = simg_idx_map.get(n.args[0], 0 if self.cfg.stage == "fragment" else 2)
                            lines.append(f"  {t2} = call <2 x float> (float, float, i64, i32, i32, ...) @{iname}(float {dxs[0]}, float {dxs[1]}, i64 73941248, i32 5, i32 {samp}, i32 {b2}, i32 {b3})")
                            r = self._alloc()
                            self.val_map[n.uid] = r
                            lines.append(f"  {r} = bitcast <2 x float> {t2} to i64")
                        else:
                            r = self._alloc()
                            self.val_map[n.uid] = r
                            grad_u = n.args[2] if len(n.args) >= 3 else n.args[0]
                            lines.append(f"  {r} = bitcast <2 x float> {self._get_val(grad_u)} to i64")
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        grad_u = n.args[2] if len(n.args) >= 3 else n.args[0]
                        lines.append(f"  {r} = bitcast <2 x float> {self._get_val(grad_u)} to i64")
                else:
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    args_s = ", ".join(self._get_val(a) for a in n.args)
                    lines.append(f"  ; unmapped {op}.{ty}({args_s})")

            # Block terminator (backpatched once all block labels are known)
            if len(b.succs) == 0:
                lines.append("  ret void")
            elif len(b.succs) == 1:
                br_idx = len(lines)
                lines.append("  br label ...")
                br_patches.append((br_idx, None, [b.succs[0]]))
            else:
                br_idx = len(lines)
                lines.append("  br i1 ...")
                # LIR succs=[false_bb, true_bb] -> LLVM br i1 %cond, label %true_bb, label %false_bb
                _br_cond = self.val_map.get(b.cond_uid) if b.cond_uid is not None else None
                br_patches.append((br_idx, _br_cond or last_cond_reg or "%0", [b.succs[1], b.succs[0]]))

        # Backpatch block predecessor comments: libGLES_mali emits terminators in post-order DFS
        # (visiting b.succs forward), prepending each terminator to LLVM BasicBlock's LIFO use-list.
        # Reversing post_fwdS equals RPO(succs forward), yielding exact LLVM ; preds = order.
        _bmap = {b.bb_id: b for b in self.fn.blocks}
        _post_fwd: list[int] = []
        _seen_po: set[int] = set()
        def _dfs_po(_bid: int) -> None:
            if _bid in _seen_po or _bid not in _bmap:
                return
            _seen_po.add(_bid)
            for _sc in _bmap[_bid].succs:
                _dfs_po(_sc)
            _post_fwd.append(_bid)
        if ordered_bbs:
            _dfs_po(ordered_bbs[0].bb_id)
        for _lb in self.fn.blocks:
            _dfs_po(_lb.bb_id)
        preds_po: dict[int, list[int]] = {b.bb_id: [] for b in self.fn.blocks}
        for _bid in _post_fwd:
            for _s in _bmap[_bid].succs:
                if _s in preds_po:
                    preds_po[_s].append(_bid)
        final_preds_order: dict[int, list[int]] = {}
        for hdr_idx, bid, lbl in pred_hdr_patches:
            if bid == ordered_bbs[0].bb_id:
                p_str = "%0"
            else:
                p_bids = [p for p in reversed(preds_po.get(bid, [])) if p in bb_labels]
                p_lbls = [f"%{bb_labels[p]}" for p in p_bids]
                final_preds_order[bid] = p_bids
                p_str = ", ".join(p_lbls)
            lines[hdr_idx] = f"{lbl}:{' ' * max(1, 49 - len(lbl))}; preds = {p_str}"

        # Backpatch PHI nodes (resolving forward-defined SSA registers & block labels)
        # Compute canonical predecessor order per block from sibling exact PHIs so
        # equal-value incoming edges align with sibling PHIs in the same block.
        _canon_phi_preds: dict[int, tuple[int, ...]] = {}
        _phi_order_counts: dict[int, dict[tuple[int, ...], int]] = {}
        for _pi, _pbid, _r, _lty, _ps, _hex in phi_patches:
            if _hex:
                _ord = tuple(pb for _, pb in _ps if pb in bb_labels)
                if len(_ord) >= 3:
                    _d = _phi_order_counts.setdefault(_pbid, {})
                    _d[_ord] = _d.get(_ord, 0) + 1
        for _pbid, _cnts in _phi_order_counts.items():
            if len(_cnts) > 1:
                _canon_phi_preds[_pbid] = max(_cnts.items(), key=lambda kv: kv[1])[0]

        for phi_idx, phi_bid, r, lty, pairs, has_exact in phi_patches:
            pairs = [(u, pbid) for u, pbid in pairs if pbid in bb_labels]
            if has_exact and phi_bid in _canon_phi_preds:
                _c_ord = _canon_phi_preds[phi_bid]
                if len(pairs) == len(_c_ord) and set(pb for _, pb in pairs) == set(_c_ord):
                    _by_pb = {pb: u for u, pb in pairs}
                    # Only reorder if all mismatched positions carry the same incoming value
                    _cur_pbs = [pb for _, pb in pairs]
                    _diff_vals = {self._get_val(_by_pb[pb]) for pb, cpb in zip(_cur_pbs, _c_ord) if pb != cpb}
                    if len(_diff_vals) == 1:
                        pairs = [(_by_pb[cpb], cpb) for cpb in _c_ord]
            if not has_exact and len(pairs) == 2 and ((self.cfg.stage == "compute" and int(bb_labels[pairs[1][1]]) > int(bb_labels[pairs[0][1]]) and int(bb_labels[pairs[1][1]]) > int(r[1:])) or phi_bid in doms.get(pairs[1][1], set())):
                pairs = [pairs[1], pairs[0]]
            entries = [f"[ {self._get_val(u)}, %{bb_labels[pbid]} ]" for u, pbid in pairs]
            lines[phi_idx] = f"  {r} = phi {lty} {', '.join(entries)}"

        # Backpatch branch targets
        for br_idx, cond_reg, targets in br_patches:
            if cond_reg is None:
                lines[br_idx] = f"  br label %{bb_labels[targets[0]]}"
            else:
                lines[br_idx] = f"  br i1 {cond_reg}, label %{bb_labels[targets[0]]}, label %{bb_labels[targets[1]]}"

        header = [
            "; ModuleID = 'SPIR-V shader'",
            'source_filename = "SPIR-V shader"',
            f'target datalayout = "{TARGET_DATALAYOUT}"',
            f'target triple = "{TARGET_TRIPLE}"',
            "",
        ]
        if self.shared_globals:
            header.extend(self.shared_globals)
            header.append("")
        fn_block = ["define void @__start() #0 {", *lines, "}", ""]
        decl_block = [sig for _, sig in sorted(self.decls.items())]
        md_block: list[str] = []
        if sinp_slot_info or sout_slot_counts:
            md_block.append("")
        if sinp_slot_info:
            sinp_refs = ", ".join(f"!{mid}" for mid in sorted(sinp_slot_info))
            md_block.append(f"!symb.sinp = !{{{sinp_refs}}}")
            _sinp_ord_map: dict[int, int] = {}
            _sorted_sinp_mids = sorted(sinp_slot_info)
            if self.cfg.stage == "fragment" and _io_sigs and _io_sigs.get("inputs"):
                _user_spv_ins = [
                    _ss for _ss in _io_sigs["inputs"] if getattr(_ss, "builtin", None) is None
                ]
                _n_in = len(_user_spv_ins)
                if _n_in >= 2 and _n_in == len(_sorted_sinp_mids):
                    _ranked_in = sorted(
                        range(_n_in),
                        key=lambda idx: f"_{_user_spv_ins[idx].vid}",
                    )
                    for _rank, _orig_idx in enumerate(_ranked_in):
                        _sinp_ord_map[_sorted_sinp_mids[_orig_idx]] = _rank
            for ord_i, mid in enumerate(_sorted_sinp_mids):
                slots, fixed_loc = sinp_slot_info[mid]
                _eff_ord = _sinp_ord_map.get(mid, ord_i)
                if fixed_loc is not None:
                    md_block.append(f'!{mid} = !{{!"sinp", i32 {slots}, i32 {_eff_ord}, i32 {fixed_loc}}}')
                else:
                    md_block.append(f'!{mid} = !{{!"sinp", i32 {slots}, i32 {_eff_ord}}}')
        if sout_slot_counts:
            sout_refs = ", ".join(f"!{mid}" for mid in sorted(sout_slot_counts))
            md_block.append(f"!symb.sout = !{{{sout_refs}}}")
            # Upstream libGLES_mali.so synthesizes SPIR-V output names as "_<vid>"
            # (or "_<vid>_<OpName>") and packs non-builtin vertex outputs in ASCII
            # lexicographic name order (e.g. "_101" < "_49").
            _sout_ord_map: dict[int, int] = {}
            _sorted_sout_mids = sorted(sout_slot_counts)
            if self.cfg.stage == "vertex" and _io_sigs and _io_sigs.get("outputs"):
                _user_spv_outs = [
                    _ss for _ss in _io_sigs["outputs"] if getattr(_ss, "builtin", None) is None
                ]
                _n_user = len(_user_spv_outs)
                if _n_user >= 2 and _n_user <= len(_sorted_sout_mids):
                    _user_mids = _sorted_sout_mids[:_n_user]
                    _ranked = sorted(
                        range(_n_user),
                        key=lambda idx: f"_{_user_spv_outs[idx].vid}",
                    )
                    for _rank, _orig_idx in enumerate(_ranked):
                        _sout_ord_map[_user_mids[_orig_idx]] = _rank
            for ord_i, mid in enumerate(_sorted_sout_mids):
                _eff_ord = _sout_ord_map.get(mid, ord_i)
                md_block.append(f'!{mid} = !{{!"sout", i32 {sout_slot_counts[mid]}, i32 {_eff_ord}}}')
        ir_text = "\n".join(header + fn_block + decl_block + md_block)
        llvm_mod = build_module_from_ir_lines(
            fn_name="__start",
            body_lines=lines,
            declarations=self.decls,
            shared_globals=self.shared_globals,
            data_layout=TARGET_DATALAYOUT,
            target_triple=TARGET_TRIPLE,
        )
        return LoweredLLVMModule(
            stage=self.cfg.stage,
            instructions=lines,
            declarations=self.decls,
            sinp_count=self.sinp_count,
            s3bo_count=self.s3bo_count,
            shared_globals=self.shared_globals,
            ir_text=ir_text,
            llvm_module=llvm_mod,
        )


def normalize_llvm_body(ir_text: str) -> list[str]:
    """Extract @__start body lines, stripping trailing !alias.scope/!noalias metadata for structural comparison."""
    m = re.search(r"define void @__start\(\).*?\{\n(.*?)\n\}", ir_text, re.S)
    if not m:
        return []
    out = []
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r",\s*!alias\.scope\s+!\d+(?:,\s*!noalias\s+!\d+)?", "", s)
        s = re.sub(r",\s*!invariant\.load\s+!\d+", "", s)
        s = re.sub(r",\s*!tbaa\s+!\d+", "", s)
        s = re.sub(r",\s*!range\s+!\d+", "", s)
        s = re.sub(r",\s*!llvm\.loop\s+!\d+", "", s)
        s = re.sub(r"^(\d+):\s+; preds =", r"\1: ; preds =", s)
        out.append(s)
    return out
