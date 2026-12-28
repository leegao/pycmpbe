"""Upstream-faithful simplify_nodes subpasses (libGLES_mali.so 0x1d86e40, 0x1d6e8d0).

Organizes algebraic simplification, node expansion, constant folding, and vector
rewrites into focused per-opcode helpers matching the reference pass structure
in libGLES_mali.so.
"""
from __future__ import annotations

import math
import re
import struct
from typing import Optional

from mali_r54p3_cmpbe.codec import format_f32_const, parse_f32_const
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.vector_combine_impl import (
    _parse_const_lane_bits,
    _parse_ty,
    cmpbep_constant_fold_vector_combine,
    format_const_for_type,
    optimize_swizzle_of_phi,
    remove_dead_pure_tree,
    seed_vector_payloads,
    simplify_swizzle_node,
    transform_vector_combine_upstream,
)


_INT_CONST_RE = re.compile(r"(-?\d+)\s*\(0x([0-9a-fA-F]+)\)")
_VEC_TY_RE = re.compile(r"^v(\d+)([fib])(\d+)$")
_SCALAR_TY_RE = re.compile(r"^([fib])(\d+)$")

# Rounding opcodes accepted by transform_clamped_fround (0x1d7fa00..0x1d7fa20, mask 0x00220041 from 0x98)
_FROUND_OPS = frozenset({"op_152", "op_158", "op_169", "op_173"})


def _parse_int_const(imm_text: Optional[str]) -> Optional[int]:
    if not imm_text or "," in imm_text:
        return None
    m = _INT_CONST_RE.match(imm_text.strip())
    if m:
        return int(m.group(2), 16)
    return None


def _format_int_const(val: int, bits: int = 32) -> str:
    mask = (1 << bits) - 1
    uval = val & mask
    return f"{uval} ({hex(uval)})"


def _parse_f32_bits(imm_text: Optional[str]) -> Optional[int]:
    if not imm_text or "," in imm_text:
        return None
    m = re.search(r"\(0x([0-9a-fA-F]+)\)", imm_text)
    if m:
        return int(m.group(1), 16) & 0xFFFFFFFF
    val = parse_f32_const(imm_text)
    if val is None:
        return None
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _is_neg_zero_const(n: LIRNode) -> bool:
    """Check if every lane of a float CONST is IEEE-754 -0.0 (0x1d75384..0x1d753d0)."""
    if n.op != "CONST" or not n.imm_text:
        return False
    if n.ty in ("f32", "v2f32", "v3f32", "v4f32"):
        sign_bit = 0x80000000
    elif n.ty in ("f16", "v2f16", "v3f16", "v4f16"):
        sign_bit = 0x8000
    else:
        return False
    parts = [p.strip() for p in n.imm_text.split(",")]
    for p in parts:
        m = re.search(r"\(0x([0-9a-fA-F]+)\)", p)
        if not m or int(m.group(1), 16) != sign_bit:
            return False
    return bool(parts)


def _is_any_zero_float_const(n: LIRNode) -> bool:
    """Check if a scalar f32/f16 CONST equals +0.0 or -0.0 (0x1da6390)."""
    if n.op != "CONST" or not n.imm_text or "," in n.imm_text:
        return False
    if n.ty == "f32":
        bits = _parse_f32_bits(n.imm_text)
        return bits in (0x0, 0x80000000)
    if n.ty == "f16":
        m = re.search(r"\(0x([0-9a-fA-F]+)\)", n.imm_text)
        return bool(m and (int(m.group(1), 16) & 0x7FFF) == 0)
    return False


def _is_f32_const_val(n: LIRNode, target: float) -> bool:
    if n.op != "CONST" or n.ty != "f32" or not n.imm_text or "," in n.imm_text:
        return False
    val = parse_f32_const(n.imm_text)
    return val is not None and val == target


def _is_exact_integer_f32_const(n: LIRNode) -> bool:
    """Check if every lane of an f32 CONST is an exact integer (frintm == val, 0x1d7fa88)."""
    if n.op != "CONST" or n.ty != "f32" or not n.imm_text or "," in n.imm_text:
        return False
    val = parse_f32_const(n.imm_text)
    if val is None or not math.isfinite(val):
        return False
    return math.floor(val) == val


def _vec_len(ty: str) -> int:
    m = _VEC_TY_RE.match(ty)
    return int(m.group(1)) if m else 1


def _scalar_bits(ty: str) -> Optional[int]:
    m = _SCALAR_TY_RE.match(ty)
    if m:
        return int(m.group(2))
    mv = _VEC_TY_RE.match(ty)
    return int(mv.group(3)) if mv else None


def _sink_before_first_use(b: LIRBlock, nodes_to_move: list[LIRNode], target_uid: int) -> None:
    """Place newly built nodes per cmpbep_build_node + cmpbep_node_replace (0x1da58e0).

    In libGLES_mali.so, newly created nodes are appended to the end of the BB;
    cmpbep_node_replace then calls list_move_up_before(earliest_same_bb_non_phi_user, new).
    If there is no same-BB non-PHI user, the new nodes remain at the end of the BB.
    """
    move_set = {m.uid for m in nodes_to_move}
    indices = [b.nodes.index(m) for m in nodes_to_move if m in b.nodes]
    if not indices:
        return
    use_i = next((j for j, x in enumerate(b.nodes) if x.st != 2 and x.op != "PHI" and target_uid in x.args), None)
    if use_i is None:
        kept = [x for x in b.nodes if x.uid not in move_set]
        b.nodes = kept + nodes_to_move
        return
    if max(indices) >= use_i:
        return
    kept = [x for x in b.nodes[:use_i] if x.uid not in move_set]
    b.nodes = kept + nodes_to_move + b.nodes[use_i:]


def _remove_if_dead(fn: LIRFunction, uids: list[int]) -> None:
    remove_dead_pure_tree(fn, uids)


def cmpbep_expand_node(fn: LIRFunction, b: LIRBlock, i: int, cfg: CompilerConfig) -> bool:
    """Expand high-level ops prior to algebraic simplification (cmpbep_expand_node 0x1d87010)."""
    n = b.nodes[i]
    # 1. FDIV (op_4) -> FRCP (op_9) + FMUL (op_5) when unsafe math is enabled
    if n.op == "op_4" and len(n.args) == 2 and cfg.enable_unsafe_math_optimizations:
        a_u, b_u = n.args
        nmap = fn.node_map()
        a_rec = nmap.get(a_u)
        rcp = LIRNode(uid=fn.alloc_uid(), op="op_9", ty=n.ty, args=[b_u])
        if a_rec is not None and a_rec[1].op == "CONST":
            n.op, n.args = "op_5", [rcp.uid, a_u]
        else:
            n.op, n.args = "op_5", [a_u, rcp.uid]
        b.nodes.insert(i, rcp)
        _sink_before_first_use(b, [rcp, n], n.uid)
        return True

    # 2. Unary INEG (printed as FMUL.i*) -> SUB(0, x) (op_15) or direct fold
    if n.op == "FMUL" and len(n.args) == 1 and n.ty.startswith("i"):
        bits = _scalar_bits(n.ty) or 32
        nmap = fn.node_map()
        src_rec = nmap.get(n.args[0])
        if src_rec is not None:
            sn = src_rec[1]
            if sn.op == "CONST":
                v = _parse_int_const(sn.imm_text)
                if v is not None:
                    n.op, n.args, n.imm_text = "CONST", [], _format_int_const(-v, bits)
                    _remove_if_dead(fn, [sn.uid])
                    _sink_before_first_use(b, [n], n.uid)
                    return True
            if sn.op == "op_15" and len(sn.args) == 2:
                z_rec = nmap.get(sn.args[0])
                if z_rec is not None and z_rec[1].op == "CONST":
                    zv = _parse_int_const(z_rec[1].imm_text)
                    if zv == 0:
                        fn.replace_all_uses(n.uid, sn.args[1])
                        fn.remove_node(n.uid)
                        _remove_if_dead(fn, [sn.uid, z_rec[1].uid])
                        return True
                    if zv is not None:
                        neg_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(-zv, bits))
                        n.op = "IADD"
                        n.args = [sn.args[1], neg_c.uid]
                        b.nodes.insert(i, neg_c)
                        _remove_if_dead(fn, [sn.uid, z_rec[1].uid])
                        _sink_before_first_use(b, [neg_c, n], n.uid)
                        return True
        zero = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(0, bits))
        n.op = "op_15"
        n.args = [zero.uid, n.args[0]]
        b.nodes.insert(i, zero)
        _sink_before_first_use(b, [zero, n], n.uid)
        return True

    # 3. FSUB (op_10) -> FADD(a, simplify(FNEG(b))) (0x1d87920)
    if n.op == "op_10" and len(n.args) == 2 and n.ty == "f32":
        a_u, b_u = n.args
        nmap = fn.node_map()
        b_rec = nmap.get(b_u)
        if b_rec is not None:
            bn = b_rec[1]
            if bn.op == "CONST":
                bits = _parse_f32_bits(bn.imm_text)
                if bits is not None:
                    neg_val = struct.unpack("<f", struct.pack("<I", bits ^ 0x80000000))[0]
                    neg_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(neg_val))
                    b.nodes.insert(i, neg_c)
                    n.op, n.args = "FADD", [a_u, neg_c.uid]
                    _remove_if_dead(fn, [b_u])
                    _sink_before_first_use(b, [neg_c, n], n.uid)
                    return True
            elif bn.op == "op_8" and len(bn.args) == 1:
                n.op, n.args = "FADD", [a_u, bn.args[0]]
                _remove_if_dead(fn, [b_u])
                _sink_before_first_use(b, [n], n.uid)
                return True
            else:
                neg_n = LIRNode(uid=fn.alloc_uid(), op="op_8", ty=n.ty, args=[b_u], tags={"no_fmf"})
                b.nodes.insert(i, neg_n)
                n.op, n.args = "FADD", [a_u, neg_n.uid]
                _sink_before_first_use(b, [neg_n, n], n.uid)
                return True

    return False


_SWAP_CMP_PRED = {
    "OpFOrdLessThan": "OpFOrdGreaterThan",
    "OpFOrdGreaterThan": "OpFOrdLessThan",
    "OpFOrdLessThanEqual": "OpFOrdGreaterThanEqual",
    "OpFOrdGreaterThanEqual": "OpFOrdLessThanEqual",
    "OpFUnordLessThan": "OpFUnordGreaterThan",
    "OpFUnordGreaterThan": "OpFUnordLessThan",
    "OpFUnordLessThanEqual": "OpFUnordGreaterThanEqual",
    "OpFUnordGreaterThanEqual": "OpFUnordLessThanEqual",
    "OpSLessThan": "OpSGreaterThan",
    "OpSGreaterThan": "OpSLessThan",
    "OpSLessThanEqual": "OpSGreaterThanEqual",
    "OpSGreaterThanEqual": "OpSLessThanEqual",
    "OpULessThan": "OpUGreaterThan",
    "OpUGreaterThan": "OpULessThan",
    "OpULessThanEqual": "OpUGreaterThanEqual",
    "OpUGreaterThanEqual": "OpULessThanEqual",
    "OpFOrdNotEqual_0": "OpFOrdNotEqual_1",
    "OpFOrdNotEqual_1": "OpFOrdNotEqual_0",
}


def _rewrite_cmp_pred_tags(tags: set[str], mapping: dict[str, str]) -> set[str]:
    """Rewrite both `pred:` and `cse_pred:` comparison tags using `mapping`."""
    out: set[str] = set()
    for t in tags:
        if t.startswith("pred:"):
            p = t[5:]
            out.add(f"pred:{mapping.get(p, p)}")
        elif t.startswith("cse_pred:"):
            p = t[9:]
            out.add(f"cse_pred:{mapping.get(p, p)}")
        else:
            out.add(t)
    return out


def canonicalize_compare_const_lhs(n: LIRNode, nmap: dict) -> bool:
    """Canonicalize FCMP/ICMP(CONST, non_const) -> CMP(non_const, CONST) with swapped pred (0x1d6eb20)."""
    if n.op in ("FCMP", "ICMP") and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if li and ri and li[1].op == "CONST" and ri[1].op != "CONST":
            n.args = [n.args[1], n.args[0]]
            n.tags = _rewrite_cmp_pred_tags(n.tags, _SWAP_CMP_PRED)
            return True
    return False


def move_constant_param_commutative_binop(n: LIRNode, nmap: dict) -> bool:
    """Canonicalize commutative binary ops so CONST sits on RHS (0x1d7d2a0)."""
    if n.op in ("IADD", "IMUL", "FADD", "FMUL", "op_5", "AND", "OR", "XOR", "op_127", "op_128", "op_131", "op_132", "op_134", "op_135", "op_145", "op_147") and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if li and ri and li[1].op == "CONST" and ri[1].op != "CONST":
            n.args = [n.args[1], n.args[0]]
            if n.op in ("op_131", "op_132", "op_134", "op_135"):
                rec = nmap.get(n.uid)
                if rec is not None:
                    _sink_before_first_use(rec[0], [n], n.uid)
            return True
    return False


def distributive_patterns_internal(n: LIRNode, nmap: dict) -> tuple[int, float, float] | None:
    """Match FADD(FMUL(x, c1), FMUL(x, c2)) distributive pattern (0x1d7e4a0)."""
    if n.op == "FADD" and len(n.args) == 2 and n.ty == "f32":
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if li and ri and li[1].op == "op_5" and ri[1].op == "op_5":
            ln, rn = li[1], ri[1]
            if len(ln.args) == 2 and len(rn.args) == 2 and ln.args[0] == rn.args[0]:
                c1, c2 = nmap.get(ln.args[1]), nmap.get(rn.args[1])
                if c1 and c2 and c1[1].op == "CONST" and c2[1].op == "CONST":
                    v1 = parse_f32_const(c1[1].imm_text)
                    v2 = parse_f32_const(c2[1].imm_text)
                    if v1 is not None and v2 is not None:
                        return (ln.args[0], v1, v2)
    return None


def distributive_patterns(fn: LIRFunction, b: LIRBlock, i: int, nmap: dict, cfg: CompilerConfig) -> bool:
    """Apply distributive algebraic folding on FADD/IADD (distributive_patterns 0x1d7da10)."""
    if not cfg.enable_unsafe_math_optimizations:
        return False
    n = b.nodes[i]
    matched = distributive_patterns_internal(n, nmap)
    if matched is None:
        return False
    x_u, v1, v2 = matched
    ln = nmap[n.args[0]][1]
    rn = nmap[n.args[1]][1]
    c1_u, c2_u = ln.args[1], rn.args[1]
    cs = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(v1 + v2))
    ml = LIRNode(uid=fn.alloc_uid(), op="op_5", ty="f32", args=[x_u, cs.uid])
    cidx = next((j for j in range(i + 1, len(b.nodes)) if n.uid in b.nodes[j].args), i)
    fn.replace_all_uses(n.uid, ml.uid)
    b.nodes.insert(cidx, ml)
    b.nodes.insert(cidx, cs)
    _remove_if_dead(fn, [n.uid, ln.uid, rn.uid, c1_u, c2_u])
    return True


def transform_fadd(fn: LIRFunction, b: LIRBlock, i: int, nmap: dict, cfg: CompilerConfig) -> bool:
    """Simplify FADD nodes (transform_fadd 0x1d752f0)."""
    n = b.nodes[i]
    if n.op != "FADD" or len(n.args) != 2:
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if li and ri:
        ln, rn = li[1], ri[1]
        # Constant fold FADD(CONST, CONST)
        if ln.op == "CONST" and rn.op == "CONST" and n.ty == "f32":
            v1, v2 = parse_f32_const(ln.imm_text), parse_f32_const(rn.imm_text)
            if v1 is not None and v2 is not None:
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(v1 + v2)
                _remove_if_dead(fn, [ln.uid, rn.uid])
                return True
        # Identity FADD(x, -0.0) -> x always (0x1d75384..0x1d753d0), or +0.0 under unsafe math (0x1d75360)
        for const_n, other_n in ((ln, rn), (rn, ln)):
            if const_n.op == "CONST":
                if _is_neg_zero_const(const_n) or (
                    cfg.enable_unsafe_math_optimizations and _is_any_zero_float_const(const_n)
                ):
                    fn.replace_all_uses(n.uid, other_n.uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [const_n.uid])
                    return True
    return distributive_patterns(fn, b, i, nmap, cfg)


def transform_fmul(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict, cfg: CompilerConfig) -> bool:
    """Simplify FMUL (op_5) nodes (transform_fmul 0x1d76850)."""
    if n.op != "op_5" or len(n.args) != 2 or n.ty != "f32":
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if not (li and ri):
        return False
    ln, rn = li[1], ri[1]
    if ln.op == "CONST" and rn.op == "CONST":
        v1, v2 = parse_f32_const(ln.imm_text), parse_f32_const(rn.imm_text)
        if v1 is not None and v2 is not None:
            n.op, n.args, n.imm_text = "CONST", [], format_f32_const(v1 * v2)
            _remove_if_dead(fn, [ln.uid, rn.uid])
            return True
    for const_n, other_n in ((rn, ln), (ln, rn)):
        if _is_f32_const_val(const_n, 1.0):
            fn.replace_all_uses(n.uid, other_n.uid)
            fn.remove_node(n.uid)
            _remove_if_dead(fn, [const_n.uid])
            return True
        if _is_f32_const_val(const_n, -1.0):
            n.op, n.args = "op_8", [other_n.uid]
            _remove_if_dead(fn, [const_n.uid])
            return True
        if const_n.op == "CONST" and (const_n.imm_text or "").startswith("inf ") and other_n.op == "op_144" and len(other_n.args) == 3:
            lo_r, hi_r = nmap.get(other_n.args[1]), nmap.get(other_n.args[2])
            if lo_r and hi_r and _is_f32_const_val(lo_r[1], 0.0) and _is_f32_const_val(hi_r[1], 1.0):
                x_uid = other_n.args[0]
                old_uids = [const_n.uid, other_n.uid, lo_r[1].uid, hi_r[1].uid]
                c_zero = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text="0 (0x0)")
                cmp_gt = LIRNode(uid=fn.alloc_uid(), op="FCMP", ty="b32", args=[x_uid, c_zero.uid], tags={"pred:OpFOrdGreaterThan"})
                c_nan = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text="nan (0x7fc00000)")
                c_inf = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text="inf (0x7f800000)")
                pos = b.nodes.index(n)
                b.nodes.insert(pos, c_zero)
                b.nodes.insert(pos + 1, cmp_gt)
                b.nodes.insert(pos + 2, c_nan)
                b.nodes.insert(pos + 3, c_inf)
                n.op = "op_166"
                n.args = [c_inf.uid, c_nan.uid, cmp_gt.uid]
                _remove_if_dead(fn, old_uids)
                _sink_before_first_use(b, [c_zero, cmp_gt, c_nan, c_inf, n], n.uid)
                return True
        if cfg.enable_unsafe_math_optimizations and _is_any_zero_float_const(const_n):
            if _is_neg_zero_const(const_n):
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(0.0)
                _remove_if_dead(fn, [const_n.uid, other_n.uid])
                _sink_before_first_use(b, [n], n.uid)
            else:
                fn.replace_all_uses(n.uid, const_n.uid)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [other_n.uid])
            return True
    # Note: upstream transform_fmul (0x1d76850) does not fold FMUL(FNEG(a), FNEG(b)).
    return False


def transform_imul(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify IMUL nodes: IMUL(x, 0) -> 0, IMUL(x, 1) -> x, IMUL(x, -1) -> SUB(0, x)."""
    if n.op != "IMUL" or len(n.args) != 2 or n.ty not in ("i8", "i16", "i32", "i64"):
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if not (li and ri):
        return False
    ln, rn = li[1], ri[1]
    bits = _scalar_bits(n.ty) or 32
    for const_n, other_n in ((rn, ln), (ln, rn)):
        if const_n.op == "CONST":
            v = _parse_int_const(const_n.imm_text)
            if v == 0:
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(0, bits)
                _remove_if_dead(fn, [const_n.uid, other_n.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
            if v == 1:
                fn.replace_all_uses(n.uid, other_n.uid)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [const_n.uid])
                return True
            # IMUL(IADD(x, c1), c2) -> IADD(IMUL(x, c2), c1 * c2) when IADD has single use
            if (
                v is not None and other_n.op == "IADD" and len(other_n.args) == 2
                and fn.use_counts().get(other_n.uid, 0) == 1
            ):
                add_l, add_r = nmap.get(other_n.args[0]), nmap.get(other_n.args[1])
                if add_l and add_r and add_r[1].op == "CONST":
                    v1 = _parse_int_const(add_r[1].imm_text)
                    if v1 is not None:
                        mask = (1 << bits) - 1
                        prod = (v1 * v) & mask
                        old_add, old_c1 = other_n.uid, add_r[1].uid
                        if prod == 0:
                            n.args = [add_l[1].uid, const_n.uid]
                            _remove_if_dead(fn, [old_add, old_c1])
                            return True
                        new_mul = LIRNode(uid=fn.alloc_uid(), op="IMUL", ty=n.ty, args=[add_l[1].uid, const_n.uid])
                        new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(prod, bits))
                        pos = b.nodes.index(n)
                        b.nodes.insert(pos, new_mul)
                        b.nodes.insert(pos + 1, new_c)
                        n.op = "IADD"
                        n.args = [new_mul.uid, new_c.uid]
                        _remove_if_dead(fn, [old_add, old_c1])
                        _sink_before_first_use(b, [new_mul, new_c, n], n.uid)
                        return True
                elif add_l and add_r and add_l[1].op == "IADD" and len(add_l[1].args) == 2 and add_r[1].op != "CONST":
                    # IMUL(IADD(IADD(x, c1), y), c2) -> IADD(IMUL(IADD(y, x), c2), c1 * c2)
                    il, ir = nmap.get(add_l[1].args[0]), nmap.get(add_l[1].args[1])
                    if il and ir and ir[1].op == "CONST" and il[1].op != "CONST":
                        v1 = _parse_int_const(ir[1].imm_text)
                        if v1 is not None:
                            mask = (1 << bits) - 1
                            prod = (v1 * v) & mask
                            old_outer_add = other_n.uid
                            inner_add = LIRNode(uid=fn.alloc_uid(), op="IADD", ty=n.ty, args=[add_r[1].uid, il[1].uid])
                            new_mul = LIRNode(uid=fn.alloc_uid(), op="IMUL", ty=n.ty, args=[inner_add.uid, const_n.uid])
                            new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(prod, bits))
                            pos = b.nodes.index(n)
                            b.nodes.insert(pos, inner_add)
                            b.nodes.insert(pos + 1, new_mul)
                            b.nodes.insert(pos + 2, new_c)
                            n.op = "IADD"
                            n.args = [new_mul.uid, new_c.uid]
                            _remove_if_dead(fn, [old_outer_add])
                            _sink_before_first_use(b, [inner_add, new_mul, new_c, n], n.uid)
                            return True
            # IMUL.i32(ZEXT.i32(x:i16), 65536) -> op_41.i32(x)
            if n.ty == "i32" and v == 65536 and other_n.op == "ZEXT" and len(other_n.args) == 1:
                inner_i = nmap.get(other_n.args[0])
                if inner_i and inner_i[1].ty == "i16":
                    old_zext = other_n.uid
                    old_c = const_n.uid
                    n.op = "op_41"
                    n.args = [inner_i[1].uid]
                    _remove_if_dead(fn, [old_c, old_zext])
                    _sink_before_first_use(b, [n], n.uid)
                    return True
    return False


def transform_fneg(fn: LIRFunction, n: LIRNode, nmap: dict) -> bool:
    """Simplify FNEG (op_8) nodes (transform_fneg 0x1d77430)."""
    if n.op != "op_8" or len(n.args) != 1:
        return False
    si = nmap.get(n.args[0])
    if not si:
        return False
    sn = si[1]
    if sn.op == "op_8" and len(sn.args) == 1:
        fn.replace_all_uses(n.uid, sn.args[0])
        fn.remove_node(n.uid)
        _remove_if_dead(fn, [sn.uid])
        return True
    if sn.op == "CONST" and n.ty == "f32":
        bits = _parse_f32_bits(sn.imm_text)
        if bits is not None:
            neg_val = struct.unpack("<f", struct.pack("<I", bits ^ 0x80000000))[0]
            n.op, n.args, n.imm_text = "CONST", [], format_f32_const(neg_val)
            _remove_if_dead(fn, [sn.uid])
            return True
    return False


def transform_fabs(fn: LIRFunction, n: LIRNode, nmap: dict) -> bool:
    """Simplify FABS (op_142) nodes (transform_fabs 0x1d77390)."""
    if n.op != "op_142" or len(n.args) != 1:
        return False
    si = nmap.get(n.args[0])
    if not si:
        return False
    sn = si[1]
    if sn.op == "op_142":
        fn.replace_all_uses(n.uid, sn.uid)
        fn.remove_node(n.uid)
        return True
    if sn.op == "op_8" and len(sn.args) == 1:
        n.args = [sn.args[0]]
        _remove_if_dead(fn, [sn.uid])
        return True
    if sn.op == "CONST" and n.ty == "f32":
        bits = _parse_f32_bits(sn.imm_text)
        if bits is not None:
            abs_val = struct.unpack("<f", struct.pack("<I", bits & 0x7FFFFFFF))[0]
            n.op, n.args, n.imm_text = "CONST", [], format_f32_const(abs_val)
            _remove_if_dead(fn, [sn.uid])
            return True
    return False


def transform_frcp(fn: LIRFunction, n: LIRNode, nmap: dict, cfg: CompilerConfig) -> bool:
    """Simplify FRCP (op_9) nodes (transform_frcp 0x1d76540)."""
    if n.op != "op_9" or len(n.args) != 1 or n.ty != "f32":
        return False
    si = nmap.get(n.args[0])
    if not si:
        return False
    sn = si[1]
    if sn.op == "op_123" and len(sn.args) == 1:
        # FRCP(FSQRT(x)) -> FRSQ(x) (0x1d766cc..0x1d766fc)
        old_uid = sn.uid
        n.op = "op_121"
        n.args = [sn.args[0]]
        _remove_if_dead(fn, [old_uid])
        return True
    if sn.op == "op_120" and len(sn.args) == 2:
        # FRCP(FPOW(x, 0.5)) -> FRSQ(x) (0x1d76704..0x1d7674c)
        exp_r = nmap.get(sn.args[1])
        if exp_r and exp_r[1].op == "CONST" and _is_f32_const_val(exp_r[1], 0.5):
            old_uids = [sn.uid, exp_r[1].uid]
            n.op = "op_121"
            n.args = [sn.args[0]]
            _remove_if_dead(fn, old_uids)
            return True
    if sn.op == "op_9" and len(sn.args) == 1 and cfg.enable_unsafe_math_optimizations:
        old_uid = sn.uid
        fn.replace_all_uses(n.uid, sn.args[0])
        fn.remove_node(n.uid)
        _remove_if_dead(fn, [old_uid])
        return True
    return False


def transform_bitwise_not(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify bitwise/logical NOT (op_126) nodes (transform_bitwise_not 0x1d73730)."""
    if n.op != "op_126" or len(n.args) != 1:
        return False
    si = nmap.get(n.args[0])
    if not si:
        return False
    sn = si[1]
    bits = _scalar_bits(n.ty)
    if sn.op == "CONST" and bits in (8, 16, 32) and not n.ty.startswith("v"):
        v = _parse_int_const(sn.imm_text)
        if v is not None:
            mask = (1 << bits) - 1
            vm = v & mask
            if n.ty.startswith("b") or vm == 0 or vm == mask:
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const((~v) & mask, bits)
                _remove_if_dead(fn, [sn.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
    if sn.op == "ICMP" and len(sn.args) == 2 and sn.ty == n.ty:
        pred = next((t[5:] for t in sn.tags if t.startswith("pred:")), None)
        inv = _INVERT_CMP_PRED.get(pred) if pred else None
        if inv is not None and fn.use_counts().get(sn.uid, 0) == 1:
            old_uid = sn.uid
            n.op = "ICMP"
            n.args = list(sn.args)
            n.tags = _rewrite_cmp_pred_tags(sn.tags, _INVERT_CMP_PRED)
            _remove_if_dead(fn, [old_uid])
            _sink_before_first_use(b, [n], n.uid)
            return True
    return False


def transform_bitwise_or(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify bitwise/logical OR (OR, op_127) nodes (0x1d74110, 0x1d7e9b0)."""
    if n.op not in ("OR", "op_127") or len(n.args) != 2 or n.ty.startswith("v"):
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if not (li and ri):
        return False
    ln, rn = li[1], ri[1]
    bits = _scalar_bits(n.ty)
    # simplify_fabs_fcmp_constant_bitwise_or_fcmp_zero (0x1d7e9b0):
    # OR(FCMP(FABS(x), c, <=), FCMP(x, 0.0, >=)) -> FCMP(x, -c, >=)
    if ln.op == "FCMP" and rn.op == "FCMP" and len(ln.args) == 2 and len(rn.args) == 2:
        lpred = next((t[5:] for t in ln.tags if t.startswith("pred:")), None)
        rpred = next((t[5:] for t in rn.tags if t.startswith("pred:")), None)
        pair = None
        if lpred == "OpFOrdLessThanEqual" and rpred == "OpFOrdGreaterThanEqual":
            pair = (ln, rn)
        elif rpred == "OpFOrdLessThanEqual" and lpred == "OpFOrdGreaterThanEqual":
            pair = (rn, ln)
        if pair is not None:
            abs_cmp, zero_cmp = pair
            abs_x_r = nmap.get(abs_cmp.args[0])
            abs_c_r = nmap.get(abs_cmp.args[1])
            zx_r = nmap.get(zero_cmp.args[0])
            zc_r = nmap.get(zero_cmp.args[1])
            if (
                abs_x_r and abs_c_r and zx_r and zc_r
                and abs_x_r[1].op == "op_142" and len(abs_x_r[1].args) == 1
                and abs_x_r[1].args[0] == zx_r[1].uid
                and abs_c_r[1].op == "CONST" and abs_c_r[1].ty == "f32"
                and zc_r[1].op == "CONST" and _is_any_zero_float_const(zc_r[1])
            ):
                cval = parse_f32_const(abs_c_r[1].imm_text)
                if cval is not None and math.isfinite(cval):
                    neg_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(-cval))
                    b.nodes.insert(b.nodes.index(n), neg_c)
                    old_uids = [ln.uid, rn.uid, abs_x_r[1].uid, abs_c_r[1].uid, zc_r[1].uid]
                    n.op = "FCMP"
                    n.args = [zx_r[1].uid, neg_c.uid]
                    n.tags = {"pred:OpFOrdGreaterThanEqual"}
                    _remove_if_dead(fn, old_uids)
                    _sink_before_first_use(b, [neg_c, n], n.uid)
                    return True
    if ln.uid == rn.uid:
        fn.replace_all_uses(n.uid, ln.uid)
        fn.remove_node(n.uid)
        return True
    if bits in (8, 16, 32):
        all_ones = (1 << bits) - 1
        for const_n, other_n in ((rn, ln), (ln, rn)):
            if const_n.op == "CONST":
                cv = _parse_int_const(const_n.imm_text)
                if cv == 0:
                    fn.replace_all_uses(n.uid, other_n.uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [const_n.uid])
                    return True
                if cv == all_ones:
                    fn.replace_all_uses(n.uid, const_n.uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [other_n.uid])
                    return True
    return False


def transform_bitwise_xor(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify bitwise/logical XOR (XOR, op_128) nodes (0x1d747d0)."""
    if n.op not in ("XOR", "op_128") or len(n.args) != 2 or n.ty.startswith("v"):
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if not (li and ri):
        return False
    ln, rn = li[1], ri[1]
    bits = _scalar_bits(n.ty)
    if ln.uid == rn.uid and bits in (8, 16, 32):
        old_uid = ln.uid
        n.op, n.args, n.imm_text = "CONST", [], _format_int_const(0, bits)
        _remove_if_dead(fn, [old_uid])
        _sink_before_first_use(b, [n], n.uid)
        return True
    if bits in (8, 16, 32):
        all_ones = (1 << bits) - 1
        for const_n, other_n in ((rn, ln), (ln, rn)):
            if const_n.op == "CONST":
                cv = _parse_int_const(const_n.imm_text)
                if cv == 0:
                    fn.replace_all_uses(n.uid, other_n.uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [const_n.uid])
                    return True
                if cv == all_ones:
                    n.op = "op_126"
                    n.args = [other_n.uid]
                    _remove_if_dead(fn, [const_n.uid])
                    _sink_before_first_use(b, [n], n.uid)
                    return True
    return False


def transform_add_and_sub(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify IADD and SUB (op_15) nodes (transform_add / transform_sub 0x1d796f0)."""
    if n.op == "IADD" and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if not (li and ri):
            return False
        ln, rn = li[1], ri[1]
        bits = _scalar_bits(n.ty) or 32
        if ln.op == "CONST" and rn.op == "CONST":
            v1, v2 = _parse_int_const(ln.imm_text), _parse_int_const(rn.imm_text)
            if v1 is not None and v2 is not None:
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(v1 + v2, bits)
                _remove_if_dead(fn, [ln.uid, rn.uid])
                return True
        for const_n, other_n in ((rn, ln), (ln, rn)):
            if const_n.op == "CONST" and _parse_int_const(const_n.imm_text) == 0:
                fn.replace_all_uses(n.uid, other_n.uid)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [const_n.uid])
                return True
        # IADD(IADD(x, c1), c2) -> IADD(x, c1 + c2) (transform_add 0x1d74b98..0x1d74e68)
        if ln.op == "IADD" and len(ln.args) == 2 and rn.op == "CONST" and n.ty in ("i8", "i16", "i32", "i64"):
            ln_r = nmap.get(ln.args[1])
            if ln_r and ln_r[1].op == "CONST":
                v1 = _parse_int_const(ln_r[1].imm_text)
                v2 = _parse_int_const(rn.imm_text)
                if v1 is not None and v2 is not None:
                    sum_v = (v1 + v2) & ((1 << bits) - 1)
                    old_ln, old_c1, old_c2 = ln.uid, ln_r[1].uid, rn.uid
                    if sum_v == 0:
                        fn.replace_all_uses(n.uid, ln.args[0])
                        fn.remove_node(n.uid)
                        _remove_if_dead(fn, [old_ln, old_c1, old_c2])
                        return True
                    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(sum_v, bits))
                    pos = b.nodes.index(n)
                    b.nodes.insert(pos, new_c)
                    n.args = [ln.args[0], new_c.uid]
                    _remove_if_dead(fn, [old_ln, old_c1, old_c2])
                    _sink_before_first_use(b, [new_c, n], n.uid)
                    return True
        # IADD(SUB(c1, x), c2) -> SUB(c1 + c2, x) (transform_add 0x1d74f04..0x1d74fd8)
        if ln.op == "op_15" and len(ln.args) == 2 and rn.op == "CONST" and n.ty in ("i8", "i16", "i32", "i64"):
            ln_l = nmap.get(ln.args[0])
            if ln_l and ln_l[1].op == "CONST":
                v1 = _parse_int_const(ln_l[1].imm_text)
                v2 = _parse_int_const(rn.imm_text)
                if v1 is not None and v2 is not None:
                    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(v1 + v2, bits))
                    old_ln, old_c1, old_c2 = ln.uid, ln_l[1].uid, rn.uid
                    pos = b.nodes.index(n)
                    b.nodes.insert(pos, new_c)
                    n.op = "op_15"
                    n.args = [new_c.uid, ln.args[1]]
                    _remove_if_dead(fn, [old_ln, old_c1, old_c2])
                    _sink_before_first_use(b, [new_c, n], n.uid)
                    return True
        # IADD(SUB(0, a), b) -> SUB(b, a) (checks child(0) before child(1), transform_add 0x1d74fdc)
        for sub_n, other_n in ((ln, rn), (rn, ln)):
            if sub_n.op == "op_15" and len(sub_n.args) == 2:
                z_rec = nmap.get(sub_n.args[0])
                if z_rec and z_rec[1].op == "CONST" and _parse_int_const(z_rec[1].imm_text) == 0:
                    n.op = "op_15"
                    n.args = [other_n.uid, sub_n.args[1]]
                    _remove_if_dead(fn, [sub_n.uid, z_rec[1].uid])
                    _sink_before_first_use(b, [n], n.uid)
                    return True
        return False

    if n.op == "op_15" and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if not (li and ri):
            return False
        ln, rn = li[1], ri[1]
        bits = _scalar_bits(n.ty) or 32
        if ln.op == "CONST" and rn.op == "CONST":
            v1, v2 = _parse_int_const(ln.imm_text), _parse_int_const(rn.imm_text)
            if v1 is not None and v2 is not None:
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(v1 - v2, bits)
                _remove_if_dead(fn, [ln.uid, rn.uid])
                return True
        if rn.op == "CONST" and _parse_int_const(rn.imm_text) == 0:
            fn.replace_all_uses(n.uid, ln.uid)
            fn.remove_node(n.uid)
            _remove_if_dead(fn, [rn.uid])
            return True
        if ln.uid == rn.uid:
            n.op, n.args, n.imm_text = "CONST", [], _format_int_const(0, bits)
            return True
        # SUB(0, SUB(0, x)) -> x
        if ln.op == "CONST" and _parse_int_const(ln.imm_text) == 0 and rn.op == "op_15" and len(rn.args) == 2:
            z2 = nmap.get(rn.args[0])
            if z2 and z2[1].op == "CONST" and _parse_int_const(z2[1].imm_text) == 0:
                fn.replace_all_uses(n.uid, rn.args[1])
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [ln.uid, rn.uid, z2[1].uid])
                return True
    return False



_UNSIGNED_OR_EQ_ICMP_PREDS = frozenset({
    "OpIEqual", "OpINotEqual",
    "OpULessThan", "OpULessThanEqual", "OpUGreaterThan", "OpUGreaterThanEqual",
})

_INVERT_CMP_PRED: dict[str, str] = {
    "OpIEqual": "OpINotEqual",
    "OpINotEqual": "OpIEqual",
    "OpSLessThan": "OpSGreaterThanEqual",
    "OpSGreaterThanEqual": "OpSLessThan",
    "OpSLessThanEqual": "OpSGreaterThan",
    "OpSGreaterThan": "OpSLessThanEqual",
    "OpULessThan": "OpUGreaterThanEqual",
    "OpUGreaterThanEqual": "OpULessThan",
    "OpULessThanEqual": "OpUGreaterThan",
    "OpUGreaterThan": "OpULessThanEqual",
}

_ICMP_SELF_TRUE_PREDS = frozenset({
    "OpIEqual", "OpSLessThanEqual", "OpSGreaterThanEqual",
    "OpULessThanEqual", "OpUGreaterThanEqual",
})
_ICMP_SELF_FALSE_PREDS = frozenset({
    "OpINotEqual", "OpSLessThan", "OpSGreaterThan",
    "OpULessThan", "OpUGreaterThan",
})
_SIGNED_OR_EQ_ICMP_PREDS = frozenset({
    "OpIEqual", "OpINotEqual",
    "OpSLessThan", "OpSLessThanEqual", "OpSGreaterThan", "OpSGreaterThanEqual",
})


def transform_icmp(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify ICMP nodes: cmp_to_bool_const (0x1d804e0), remove_negate_before_cmp (0x1d7b490), ZEXT/SEXT narrowing (0x1d7a580)."""
    if n.op != "ICMP" or len(n.args) != 2 or n.ty.startswith("v"):
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if not (li and ri):
        return False
    ln, rn = li[1], ri[1]
    pred = next((t[5:] for t in n.tags if t.startswith("pred:")), None)
    if pred is None:
        pred = next((t[9:] for t in n.tags if t.startswith("cse_pred:")), None)
    bits = _scalar_bits(n.ty) or 32
    # cmp_to_bool_const (0x1d804e0): ICMP(x, x) -> true / false
    if ln.uid == rn.uid and pred is not None and bits in (8, 16, 32):
        if pred in _ICMP_SELF_TRUE_PREDS:
            n.op, n.args, n.imm_text, n.tags = "CONST", [], _format_int_const((1 << bits) - 1, bits), set()
            _remove_if_dead(fn, [ln.uid])
            _sink_before_first_use(b, [n], n.uid)
            return True
        if pred in _ICMP_SELF_FALSE_PREDS:
            n.op, n.args, n.imm_text, n.tags = "CONST", [], _format_int_const(0, bits), set()
            _remove_if_dead(fn, [ln.uid])
            _sink_before_first_use(b, [n], n.uid)
            return True
    # remove_negate_before_cmp (0x1d7b490): ICMP(SUB(0, x), 0) -> ICMP(x, 0, swapped_pred)
    if pred in _SIGNED_OR_EQ_ICMP_PREDS and rn.op == "CONST" and _parse_int_const(rn.imm_text) == 0:
        if ln.op in ("ISUB", "op_15") and len(ln.args) == 2:
            z_r = nmap.get(ln.args[0])
            if z_r and z_r[1].op == "CONST" and _parse_int_const(z_r[1].imm_text) == 0:
                new_pred = _SWAP_CMP_PRED.get(pred, pred)
                old_uids = [ln.uid, z_r[1].uid]
                n.args = [ln.args[1], rn.uid]
                n.tags = _rewrite_cmp_pred_tags(n.tags, _SWAP_CMP_PRED)
                _remove_if_dead(fn, old_uids)
                _sink_before_first_use(b, [n], n.uid)
                return True
    if n.ty != "b32":
        return False
    if rn.op != "CONST" or ln.op not in ("ZEXT", "SEXT") or len(ln.args) != 1:
        return False
    if ln.op == "ZEXT" and pred is not None and pred not in _UNSIGNED_OR_EQ_ICMP_PREDS:
        return False
    if ln.op == "SEXT" and pred is not None and pred not in _SIGNED_OR_EQ_ICMP_PREDS:
        return False
    xrec = nmap.get(ln.args[0])
    if xrec is None:
        return False
    xn = xrec[1]
    xbits = _scalar_bits(xn.ty)
    if xbits not in (8, 16):
        return False
    cval = _parse_int_const(rn.imm_text)
    if cval is None:
        return False
    lbits = _scalar_bits(ln.ty) or 32
    if ln.op == "ZEXT":
        if cval >= (1 << xbits):
            return False
        narrow_c_val = cval
    else:
        sval = cval - (1 << lbits) if (cval & (1 << (lbits - 1))) else cval
        lo, hi = -(1 << (xbits - 1)), (1 << (xbits - 1)) - 1
        if sval < lo or sval > hi:
            return False
        narrow_c_val = sval & ((1 << xbits) - 1)

    old_ext_uid, old_c_uid = ln.uid, rn.uid
    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=xn.ty, imm_text=_format_int_const(narrow_c_val, xbits))
    new_cmp = LIRNode(uid=fn.alloc_uid(), op="ICMP", ty=f"b{xbits}", args=[xn.uid, new_c.uid], tags=set(n.tags))
    pos = b.nodes.index(n)
    b.nodes.insert(pos, new_c)
    b.nodes.insert(pos + 1, new_cmp)
    n.op = "op_33"
    n.args = [new_cmp.uid]
    n.tags = set()
    _remove_if_dead(fn, [old_ext_uid, old_c_uid])
    _sink_before_first_use(b, [new_c, new_cmp, n], n.uid)
    return True


def transform_int_to_float_roundtrip(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify SITOFP(FPTOSI(x)) / UITOFP(FPTOUI(x)) -> FTRUNC(x) (0x1d6ecd0..0x1d6ed64) and FTRUNC(FTRUNC(x)) -> FTRUNC(x)."""
    # cmpbe_optimize_node 0x1d6f5e4..0x1d6f670:
    # FROUND (op_152/158/169/173) of an already-integral value (FROUND, op_171, SITOFP op_48, UITOFP op_49) -> child
    if n.op in _FROUND_OPS and len(n.args) == 1:
        si = nmap.get(n.args[0])
        if si is not None:
            child = si[1]
            inner = child
            if inner.op == "EXTRACT_0" and len(inner.args) == 1:
                sw_src = nmap.get(inner.args[0])
                if sw_src is not None and _vec_len(inner.ty) < _vec_len(sw_src[1].ty):
                    inner = sw_src[1]
            if inner.op in (_FROUND_OPS | {"op_171", "op_48", "op_49"}):
                fn.replace_all_uses(n.uid, child.uid)
                fn.remove_node(n.uid)
                return True
    if n.op in ("op_48", "op_49") and len(n.args) == 1:
        want_inner = "op_38" if n.op == "op_48" else "op_39"
        si = nmap.get(n.args[0])
        if (
            si and si[1].op == want_inner and len(si[1].args) == 1
            and "f2i_rnd:up" not in si[1].tags and "f2i_rnd:down" not in si[1].tags
        ):
            inner_r = nmap.get(si[1].args[0])
            if inner_r is not None:
                in_node = inner_r[1]
                if (_scalar_bits(n.ty) == _scalar_bits(si[1].ty) == _scalar_bits(in_node.ty)
                        and _vec_len(n.ty) == _vec_len(si[1].ty) == _vec_len(in_node.ty)):
                    old_cvt = si[1].uid
                    if in_node.op == "op_173":
                        fn.replace_all_uses(n.uid, in_node.uid)
                        fn.remove_node(n.uid)
                        _remove_if_dead(fn, [old_cvt])
                        return True
                    n.op = "op_173"
                    n.args = [in_node.uid]
                    _remove_if_dead(fn, [old_cvt])
                    _sink_before_first_use(b, [n], n.uid)
                    return True
    return False


def is_free_to_truncate(nmap: dict, uid: int) -> bool:
    """Check whether truncating a node is free (is_free_to_truncate 0x1d7d0c0)."""
    r = nmap.get(uid)
    seen: set[int] = set()
    while r is not None and r[1].uid not in seen:
        seen.add(r[1].uid)
        nd = r[1]
        if nd.op in ("BITCAST", "op_63", "EXTRACT_0") and nd.args:
            r = nmap.get(nd.args[0])
            continue
        return nd.op in ("op_32", "CONST", "UNDEF", "op_60", "op_220")
    return False


def transform_unary_op_of_splat_swizzle(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Hoist unary vector op over splat swizzle (transform_unary_op_of_splat_swizzle 0x1d7f2a0)."""
    if len(n.args) != 1 or not n.ty.startswith("v"):
        return False
    if n.op not in ("op_8", "op_9", "op_142", "FROUND", "op_171", "op_172", "op_173", "op_174", "op_175"):
        return False
    c_r = nmap.get(n.args[0])
    if not c_r or c_r[1].op != "EXTRACT_0" or len(c_r[1].args) != 1:
        return False
    sw = c_r[1]
    lanes = list(sw.swizzle) if sw.swizzle else []
    if not lanes:
        sw_tag = next((t[8:] for t in sw.tags if t.startswith("swizzle:")), None)
        if sw_tag:
            lanes = [int(x) for x in sw_tag.split(",") if x]
    if len(lanes) < 2 or len(set(lanes)) != 1:
        return False
    splat_lane = lanes[0]
    m_v = re.match(r"^v(\d+)([fib]\d+)$", n.ty)
    if not m_v:
        return False
    vlen, elem_ty = int(m_v.group(1)), m_v.group(2)
    src_uid = sw.args[0]
    src_r = nmap.get(src_uid)
    if not src_r:
        return False
    pos = b.nodes.index(n)
    if src_r[1].ty == elem_ty and splat_lane == 0:
        scalar_in_uid = src_uid
        inserted = []
    else:
        ext = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=elem_ty, args=[src_uid], swizzle=[splat_lane])
        b.nodes.insert(pos, ext)
        pos += 1
        scalar_in_uid = ext.uid
        inserted = [ext]
    u_node = LIRNode(uid=fn.alloc_uid(), op=n.op, ty=elem_ty, args=[scalar_in_uid])
    b.nodes.insert(pos, u_node)
    inserted.append(u_node)
    old_sw = sw.uid
    n.op = "EXTRACT_0"
    n.args = [u_node.uid]
    n.swizzle = [0] * vlen
    _remove_if_dead(fn, [old_sw])
    return True


def transform_tex_tex_grd(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify TEX_GRD with zero derivative gradients (transform_tex_tex_grd 0x1d7cc00)."""
    if n.op != "op_192" or len(n.args) < 6:
        return False
    a0, a1, _a2, a3 = n.args[0], n.args[1], n.args[2], n.args[3]
    g_r = nmap.get(a3)
    if not g_r or g_r[1].op != "op_190" or len(g_r[1].args) < 4:
        return False
    g = g_r[1]
    if g.args[0] != a0 or g.args[1] != a1:
        return False
    g2_r, g3_r = nmap.get(g.args[2]), nmap.get(g.args[3])
    if not (g2_r and g3_r and _is_any_zero_float_const(g2_r[1]) and _is_any_zero_float_const(g3_r[1])):
        return False
    c_lod = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(-128.0))
    pos = b.nodes.index(n)
    b.nodes.insert(pos, c_lod)
    n.args[3] = c_lod.uid
    _remove_if_dead(fn, [a3])
    return True


def transform_iminmax(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify scalar unsigned min/max identities: UMAX(x,0)->x, UMAX(x,-1)->-1, UMIN(x,0)->0, UMIN(x,-1)->x."""
    if n.op not in ("op_134", "op_135") or len(n.args) != 2 or n.ty.startswith("v"):
        return False
    ri = nmap.get(n.args[1])
    ubits = _scalar_bits(n.ty)
    if not (ri and ri[1].op == "CONST" and ubits in (8, 16, 32, 64)):
        return False
    rv = _parse_int_const(ri[1].imm_text)
    if rv is None:
        return False
    all_ones = (1 << ubits) - 1
    if rv == 0:
        if n.op == "op_134":
            fn.replace_all_uses(n.uid, n.args[0])
            fn.remove_node(n.uid)
            _remove_if_dead(fn, [ri[1].uid])
            return True
        fn.replace_all_uses(n.uid, ri[1].uid)
        fn.remove_node(n.uid)
        _remove_if_dead(fn, [n.args[0]])
        return True
    if rv == all_ones:
        if n.op == "op_134":
            fn.replace_all_uses(n.uid, ri[1].uid)
            fn.remove_node(n.uid)
            _remove_if_dead(fn, [n.args[0]])
            return True
        fn.replace_all_uses(n.uid, n.args[0])
        fn.remove_node(n.uid)
        _remove_if_dead(fn, [ri[1].uid])
        return True
    return False


def transform_fminmax_and_clamp(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict, cfg: CompilerConfig) -> bool:
    """Simplify FMAX/FMIN/FCLAMP combinations (0x1d78350, 0x1d78620, 0x1d7c380)."""
    # transform_fmin (0x1d78620)
    if n.op == "op_147" and n.ty == "f32" and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if li and ri and ri[1].op == "CONST" and li[1].op == "op_145" and len(li[1].args) == 2:
            # FMIN(FMAX(x, lo_c), hi_c) -> FCLAMP(x, lo_c, hi_c)
            lo_r = nmap.get(li[1].args[1])
            if lo_r and lo_r[1].op == "CONST":
                old_fmax = li[1].uid
                n.op = "op_144"
                n.args = [li[1].args[0], lo_r[1].uid, ri[1].uid]
                _remove_if_dead(fn, [old_fmax])
                if not transform_fminmax_and_clamp(fn, b, n, fn.node_map(), cfg):
                    _sink_before_first_use(b, [n], n.uid)
                return True
        if li and ri and ri[1].op == "CONST" and li[1].op == "op_147" and len(li[1].args) == 2:
            # FMIN(FMIN(x, c1), c2) -> FMIN(x, min(c1, c2))
            c1_r = nmap.get(li[1].args[1])
            if c1_r and c1_r[1].op == "CONST":
                v1, v2 = parse_f32_const(c1_r[1].imm_text), parse_f32_const(ri[1].imm_text)
                if v1 is not None and v2 is not None and math.isfinite(v1) and math.isfinite(v2):
                    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(min(v1, v2)))
                    b.nodes.insert(b.nodes.index(n), new_c)
                    old_uids = [li[1].uid, c1_r[1].uid, ri[1].uid]
                    n.args = [li[1].args[0], new_c.uid]
                    _remove_if_dead(fn, old_uids)
                    _sink_before_first_use(b, [new_c, n], n.uid)
                    return True
        if li and ri and ri[1].op == "CONST" and li[1].op == "op_144" and len(li[1].args) == 3:
            # FMIN(FCLAMP3(x, lo, hi), b) -> FCLAMP3(x, lo, min(b, hi))
            hi_r = nmap.get(li[1].args[2])
            if hi_r and hi_r[1].op == "CONST":
                bv, hv = parse_f32_const(ri[1].imm_text), parse_f32_const(hi_r[1].imm_text)
                if bv is not None and hv is not None and math.isfinite(bv) and math.isfinite(hv):
                    new_hi_v = min(bv, hv)
                    new_hi = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_hi_v))
                    b.nodes.insert(b.nodes.index(n), new_hi)
                    old_uids = [li[1].uid, hi_r[1].uid, ri[1].uid]
                    n.op = "op_144"
                    n.args = [li[1].args[0], li[1].args[1], new_hi.uid]
                    _remove_if_dead(fn, old_uids)
                    _sink_before_first_use(b, [new_hi, n], n.uid)
                    return True

    # transform_fmax (0x1d78350)
    if n.op == "op_145" and n.ty == "f32" and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if li and ri and ri[1].op == "CONST":
            if li[1].op == "op_145" and len(li[1].args) == 2:
                # FMAX(FMAX(x, c1), c2) -> FMAX(x, max(c1, c2))
                c1_r = nmap.get(li[1].args[1])
                if c1_r and c1_r[1].op == "CONST":
                    v1, v2 = parse_f32_const(c1_r[1].imm_text), parse_f32_const(ri[1].imm_text)
                    if v1 is not None and v2 is not None and math.isfinite(v1) and math.isfinite(v2):
                        new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(max(v1, v2)))
                        b.nodes.insert(b.nodes.index(n), new_c)
                        old_uids = [li[1].uid, c1_r[1].uid, ri[1].uid]
                        n.args = [li[1].args[0], new_c.uid]
                        _remove_if_dead(fn, old_uids)
                        _sink_before_first_use(b, [new_c, n], n.uid)
                        return True
            rv = parse_f32_const(ri[1].imm_text)
            if rv is not None and rv == 0.0:
                if ("fmf:nnan_ninf" in n.tags) and li[1].op == "op_147" and len(li[1].args) == 2:
                    hi_r = nmap.get(li[1].args[1])
                    if hi_r and hi_r[1].op == "CONST" and parse_f32_const(hi_r[1].imm_text) == 1.0:
                        old_fmin = li[1].uid
                        n.op = "op_144"
                        n.args = [li[1].args[0], ri[1].uid, hi_r[1].uid]
                        _remove_if_dead(fn, [old_fmin])
                        _sink_before_first_use(b, [n], n.uid)
                        return True
                if li[1].op == "op_144" and len(li[1].args) == 3:
                    lo_r, hi_r = nmap.get(li[1].args[1]), nmap.get(li[1].args[2])
                    if (
                        lo_r and hi_r and lo_r[1].op == "CONST" and hi_r[1].op == "CONST"
                        and parse_f32_const(lo_r[1].imm_text) == 0.0
                        and parse_f32_const(hi_r[1].imm_text) == 1.0
                    ):
                        fn.replace_all_uses(n.uid, li[1].uid)
                        fn.remove_node(n.uid)
                        _remove_if_dead(fn, [ri[1].uid])
                        return True
            else:
                if ("fmf:nnan_ninf" in n.tags) and li[1].op == "op_147" and len(li[1].args) == 2:
                    hi_r = nmap.get(li[1].args[1])
                    if hi_r and hi_r[1].op == "CONST":
                        old_fmin = li[1].uid
                        n.op = "op_144"
                        n.args = [li[1].args[0], ri[1].uid, hi_r[1].uid]
                        _remove_if_dead(fn, [old_fmin])
                        _sink_before_first_use(b, [n], n.uid)
                        return True
                if li[1].op == "op_142" and rv is not None and math.isfinite(rv) and rv <= 0.0:
                    fn.replace_all_uses(n.uid, li[1].uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [ri[1].uid])
                    return True
                if li[1].op == "op_144" and len(li[1].args) == 3:
                    lo_r = nmap.get(li[1].args[1])
                    if lo_r and lo_r[1].op == "CONST" and rv is not None and math.isfinite(rv):
                        lv = parse_f32_const(lo_r[1].imm_text)
                        if lv is not None and math.isfinite(lv):
                            new_lo_v = max(rv, lv)
                            new_lo = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_lo_v))
                            b.nodes.insert(b.nodes.index(n), new_lo)
                            old_uids = [li[1].uid, lo_r[1].uid, ri[1].uid]
                            n.op = "op_144"
                            n.args = [li[1].args[0], new_lo.uid, li[1].args[2]]
                            _remove_if_dead(fn, old_uids)
                            _sink_before_first_use(b, [new_lo, n], n.uid)
                            return True

    # transform_fclamp3 (0x1d7c380)
    if n.op == "op_144" and n.ty == "f32" and len(n.args) == 3:
        x_r = nmap.get(n.args[0])
        lo_r_c, hi_r_c = nmap.get(n.args[1]), nmap.get(n.args[2])
        if lo_r_c and hi_r_c and lo_r_c[1].op == "CONST" and hi_r_c[1].op == "CONST":
            lv = parse_f32_const(lo_r_c[1].imm_text)
            hv = parse_f32_const(hi_r_c[1].imm_text)
            if lv is not None and hv is not None and math.isfinite(lv) and lv == hv:
                old_uids = list(n.args)
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(lv)
                _remove_if_dead(fn, old_uids)
                _sink_before_first_use(b, [n], n.uid)
                return True
        if x_r and lo_r_c and hi_r_c and x_r[1].op == "op_147" and len(x_r[1].args) == 2 and hi_r_c[1].op == "CONST":
            for c_idx, v_idx in ((1, 0), (0, 1)):
                in_hi_r = nmap.get(x_r[1].args[c_idx])
                if in_hi_r and in_hi_r[1].op == "CONST":
                    hv1 = parse_f32_const(in_hi_r[1].imm_text)
                    hv2 = parse_f32_const(hi_r_c[1].imm_text)
                    if hv1 is not None and hv2 is not None and math.isfinite(hv1) and math.isfinite(hv2):
                        old_uids = [x_r[1].uid, in_hi_r[1].uid, hi_r_c[1].uid]
                        new_hi = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(min(hv1, hv2)))
                        b.nodes.insert(b.nodes.index(n), new_hi)
                        n.args = [x_r[1].args[v_idx], n.args[1], new_hi.uid]
                        _remove_if_dead(fn, old_uids)
                        if not transform_fminmax_and_clamp(fn, b, n, fn.node_map(), cfg):
                            _sink_before_first_use(b, [new_hi, n], n.uid)
                        return True
        x_r, lo_r, hi_r = nmap.get(n.args[0]), nmap.get(n.args[1]), nmap.get(n.args[2])
        if not (x_r and lo_r and hi_r):
            return False
        lo_n, hi_n = lo_r[1], hi_r[1]
        if lo_n.op == "CONST" and hi_n.op == "CONST":
            lv, hv = parse_f32_const(lo_n.imm_text), parse_f32_const(hi_n.imm_text)
            if lv is not None and hv is not None and not math.isnan(lv) and not math.isnan(hv) and lv >= hv:
                n.op, n.args, n.imm_text = "CONST", [], hi_n.imm_text
                _remove_if_dead(fn, [x_r[1].uid, lo_n.uid, hi_n.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
        xn = x_r[1]
        # FCLAMP3(FNEG(FCLAMP3(y, a, b)), lo, hi) (0x1d7c424..0x1d7c598)
        if xn.op == "op_8" and len(xn.args) == 1 and lo_n.op == "CONST" and hi_n.op == "CONST":
            inner_r = nmap.get(xn.args[0])
            if inner_r and inner_r[1].op == "op_144" and len(inner_r[1].args) == 3:
                a_r, b_r = nmap.get(inner_r[1].args[1]), nmap.get(inner_r[1].args[2])
                if a_r and b_r and a_r[1].op == "CONST" and b_r[1].op == "CONST":
                    av = parse_f32_const(a_r[1].imm_text)
                    bv = parse_f32_const(b_r[1].imm_text)
                    lv = parse_f32_const(lo_n.imm_text)
                    hv = parse_f32_const(hi_n.imm_text)
                    if (
                        av is not None and bv is not None and lv is not None and hv is not None
                        and not any(math.isnan(v) for v in (av, bv, lv, hv))
                    ):
                        if lv >= -av:
                            fn.replace_all_uses(n.uid, lo_n.uid)
                            fn.remove_node(n.uid)
                            _remove_if_dead(fn, [xn.uid, hi_n.uid])
                            return True
                        if hv <= -bv:
                            fn.replace_all_uses(n.uid, hi_n.uid)
                            fn.remove_node(n.uid)
                            _remove_if_dead(fn, [xn.uid, lo_n.uid])
                            return True
        # FCLAMP3(FABS(y), lo, hi) (0x1d7c688..0x1d7c708)
        if xn.op == "op_142":
            lo_le0 = (lo_n.op == "CONST" and (lv := parse_f32_const(lo_n.imm_text)) is not None and not math.isnan(lv) and lv <= 0.0)
            hi_inf = (hi_n.op == "CONST" and (hv := parse_f32_const(hi_n.imm_text)) is not None and math.isinf(hv) and hv > 0.0)
            if lo_le0 and hi_inf:
                fn.replace_all_uses(n.uid, xn.uid)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [lo_n.uid, hi_n.uid])
                return True
            if lo_le0:
                old_lo = lo_n.uid
                n.op = "op_147"
                n.args = [xn.uid, hi_n.uid]
                _remove_if_dead(fn, [old_lo])
                _sink_before_first_use(b, [n], n.uid)
                return True
            if hi_inf:
                old_hi = hi_n.uid
                n.op = "op_145"
                n.args = [xn.uid, lo_n.uid]
                _remove_if_dead(fn, [old_hi])
                _sink_before_first_use(b, [n], n.uid)
                return True
        if xn.op == "op_147" and len(xn.args) == 2 and hi_n.op == "CONST":
            c_r = nmap.get(xn.args[1])
            if c_r and c_r[1].op == "CONST":
                hv, cv = parse_f32_const(hi_n.imm_text), parse_f32_const(c_r[1].imm_text)
                if hv is not None and cv is not None and math.isfinite(hv) and math.isfinite(cv):
                    new_hi_v = min(hv, cv)
                    if lo_n.op == "CONST":
                        lv = parse_f32_const(lo_n.imm_text)
                        if lv is not None and lv >= new_hi_v:
                            old_uids = [xn.uid, c_r[1].uid, hi_n.uid, lo_n.uid]
                            n.op, n.args, n.imm_text = "CONST", [], format_f32_const(new_hi_v)
                            _remove_if_dead(fn, old_uids)
                            _sink_before_first_use(b, [n], n.uid)
                            return True
                    new_hi = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_hi_v))
                    b.nodes.insert(b.nodes.index(n), new_hi)
                    old_uids = [xn.uid, c_r[1].uid, hi_n.uid]
                    n.args = [xn.args[0], lo_n.uid, new_hi.uid]
                    _remove_if_dead(fn, old_uids)
                    _sink_before_first_use(b, [new_hi, n], n.uid)
                    return True
        if xn.op == "op_145" and len(xn.args) == 2 and lo_n.op == "CONST":
            c_r = nmap.get(xn.args[1])
            if c_r and c_r[1].op == "CONST":
                lv, cv = parse_f32_const(lo_n.imm_text), parse_f32_const(c_r[1].imm_text)
                if lv is not None and cv is not None and math.isfinite(lv) and math.isfinite(cv):
                    new_lo_v = max(lv, cv)
                    if hi_n.op == "CONST":
                        hv = parse_f32_const(hi_n.imm_text)
                        if hv is not None and new_lo_v >= hv:
                            old_uids = [xn.uid, c_r[1].uid, lo_n.uid, hi_n.uid]
                            n.op, n.args, n.imm_text = "CONST", [], hi_n.imm_text
                            _remove_if_dead(fn, old_uids)
                            _sink_before_first_use(b, [n], n.uid)
                            return True
                    new_lo = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_lo_v))
                    b.nodes.insert(b.nodes.index(n), new_lo)
                    old_uids = [xn.uid, c_r[1].uid, lo_n.uid]
                    n.args = [xn.args[0], new_lo.uid, hi_n.uid]
                    _remove_if_dead(fn, old_uids)
                    _sink_before_first_use(b, [new_lo, n], n.uid)
                    return True
        if xn.op == "op_144" and len(xn.args) == 3 and lo_n.op == "CONST" and hi_n.op == "CONST":
            ilo_r, ihi_r = nmap.get(xn.args[1]), nmap.get(xn.args[2])
            if ilo_r and ihi_r and ilo_r[1].op == "CONST" and ihi_r[1].op == "CONST":
                lv2, hv2 = parse_f32_const(lo_n.imm_text), parse_f32_const(hi_n.imm_text)
                lv1, hv1 = parse_f32_const(ilo_r[1].imm_text), parse_f32_const(ihi_r[1].imm_text)
                if (
                    lv1 is not None and hv1 is not None and lv2 is not None and hv2 is not None
                    and math.isfinite(lv1) and math.isfinite(hv1) and math.isfinite(lv2) and math.isfinite(hv2)
                ):
                    new_lo_v = max(lv1, lv2)
                    new_hi_v = min(hv1, hv2)
                    if new_lo_v <= new_hi_v:
                        if new_lo_v == new_hi_v:
                            old_uids = [xn.uid, ilo_r[1].uid, ihi_r[1].uid, lo_n.uid, hi_n.uid]
                            n.op, n.args, n.imm_text = "CONST", [], format_f32_const(new_lo_v)
                            _remove_if_dead(fn, old_uids)
                            _sink_before_first_use(b, [n], n.uid)
                            return True
                        new_hi = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_hi_v))
                        new_lo = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_lo_v))
                        pos = b.nodes.index(n)
                        has_same_bb_user = any(
                            x.st != 2 and x.op != "PHI" and n.uid in x.args for x in b.nodes
                        )
                        pair = [new_hi, new_lo] if has_same_bb_user else [new_lo, new_hi]
                        b.nodes.insert(pos, pair[0])
                        b.nodes.insert(pos + 1, pair[1])
                        old_uids = [xn.uid, ilo_r[1].uid, ihi_r[1].uid, lo_n.uid, hi_n.uid]
                        n.args = [xn.args[0], new_lo.uid, new_hi.uid]
                        _remove_if_dead(fn, old_uids)
                        _sink_before_first_use(b, [*pair, n], n.uid)
                        return True
    return False

def transform_fcmp(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict, cfg: CompilerConfig) -> bool:
    """Simplify FCMP: remove_negate_before_cmp (0x1d7b490) and FCMP(FADD(x, c1), c2) (0x1d7aa70)."""
    if n.op != "FCMP" or len(n.args) != 2:
        return False
    lhs_r, rhs_r = nmap.get(n.args[0]), nmap.get(n.args[1])
    if lhs_r is None or rhs_r is None:
        return False
    lhs, rhs = lhs_r[1], rhs_r[1]
    # remove_negate_before_cmp (0x1d7b490): FCMP(FNEG(x), 0.0) -> FCMP(x, 0.0, swapped_pred)
    if rhs.op == "CONST" and _is_any_zero_float_const(rhs) and lhs.op == "op_8" and len(lhs.args) == 1:
        pred = next((t[5:] for t in n.tags if t.startswith("pred:")), None)
        if pred in _SWAP_CMP_PRED:
            old_uid = lhs.uid
            n.args = [lhs.args[0], rhs.uid]
            n.tags = _rewrite_cmp_pred_tags(n.tags, _SWAP_CMP_PRED)
            _remove_if_dead(fn, [old_uid])
            _sink_before_first_use(b, [n], n.uid)
            return True
    # Narrow FCMP.b32(op_32(x:f16), op_32(y:f16) | exact_f16_const) -> op_33.b32(FCMP.b16(x, y)) (0x1d7b190..0x1d7b2b4)
    if n.ty == "b32" and (lhs.op == "op_32" or rhs.op == "op_32"):
        ext_nd = lhs if lhs.op == "op_32" else rhs
        other_nd = rhs if lhs.op == "op_32" else lhs
        if len(ext_nd.args) == 1:
            ext_in_r = nmap.get(ext_nd.args[0])
            if ext_in_r is not None and ext_in_r[1].ty == "f16":
                narrow_rhs_uid = None
                new_const_f16 = None
                if other_nd.op == "op_32" and len(other_nd.args) == 1:
                    o_in_r = nmap.get(other_nd.args[0])
                    if o_in_r is not None and o_in_r[1].ty == "f16":
                        narrow_rhs_uid = other_nd.args[0]
                elif other_nd.op == "CONST" and other_nd.ty == "f32" and other_nd.imm_text and "," not in other_nd.imm_text:
                    fv = parse_f32_const(other_nd.imm_text)
                    if fv is not None and not math.isnan(fv):
                        try:
                            raw_h = struct.pack("<e", fv)
                            rt = struct.unpack("<e", raw_h)[0]
                        except OverflowError:
                            raw_h = None
                            rt = None
                        if raw_h is not None and rt == fv:
                            h_bits = struct.unpack("<H", raw_h)[0]
                            new_const_f16 = LIRNode(
                                uid=fn.alloc_uid(),
                                op="CONST",
                                ty="f16",
                                imm_text=f"{h_bits} ({hex(h_bits)})",
                                const_lanes=[h_bits],
                            )
                            narrow_rhs_uid = new_const_f16.uid
                if narrow_rhs_uid is not None:
                    new_args = [ext_nd.args[0], narrow_rhs_uid] if lhs.op == "op_32" else [narrow_rhs_uid, ext_nd.args[0]]
                    new_fcmp = LIRNode(
                        uid=fn.alloc_uid(),
                        op="FCMP",
                        ty="b16",
                        args=new_args,
                        tags=set(n.tags),
                    )
                    new_ext = LIRNode(
                        uid=fn.alloc_uid(),
                        op="op_33",
                        ty="b32",
                        args=[new_fcmp.uid],
                    )
                    created = ([new_const_f16] if new_const_f16 is not None else []) + [new_fcmp, new_ext]
                    old_lhs_uid, old_rhs_uid = lhs.uid, rhs.uid
                    first_use = next(
                        (idx for idx, x in enumerate(b.nodes) if x.st != 2 and x.op != "PHI" and n.uid in x.args),
                        None,
                    )
                    ins = first_use if first_use is not None else len(b.nodes)
                    for k, nd_c in enumerate(created):
                        b.nodes.insert(ins + k, nd_c)
                    fn.replace_all_uses(n.uid, new_ext.uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [old_lhs_uid, old_rhs_uid])
                    return True
    if not cfg.enable_unsafe_math_optimizations:
        return False
    if rhs.op != "CONST" or rhs.ty != "f32" or lhs.op != "FADD" or lhs.ty != "f32" or len(lhs.args) != 2:
        return False
    if fn.use_counts().get(lhs.uid, 0) != 1:
        return False
    c2 = parse_f32_const(rhs.imm_text)
    if c2 is None or not math.isfinite(c2):
        return False
    a0_r, a1_r = nmap.get(lhs.args[0]), nmap.get(lhs.args[1])
    if a0_r is None or a1_r is None:
        return False
    if a1_r[1].op == "CONST":
        x_u, c1_n = lhs.args[0], a1_r[1]
    elif a0_r[1].op == "CONST":
        x_u, c1_n = lhs.args[1], a0_r[1]
    else:
        return False
    c1 = parse_f32_const(c1_n.imm_text)
    if c1 is None or not math.isfinite(c1):
        return False
    new_c_val = struct.unpack("<f", struct.pack("<f", c2 - c1))[0]
    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(new_c_val))
    pos = b.nodes.index(n)
    b.nodes.insert(pos, new_c)
    old_lhs_uid, old_c1_uid, old_rhs_uid = lhs.uid, c1_n.uid, rhs.uid
    n.args = [x_u, new_c.uid]
    _remove_if_dead(fn, [old_lhs_uid, old_c1_uid, old_rhs_uid])
    _sink_before_first_use(b, [new_c, n], n.uid)
    return True


def transform_clamped_fround(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict, cfg: CompilerConfig) -> bool:
    """Push FMAX/FMIN/FCLAMP with exact-integer bounds inside rounding ops (0x1d7f970)."""
    if n.op not in ("op_144", "op_145", "op_147") or n.ty != "f32" or len(n.args) < 2:
        return False
    c0_rec = nmap.get(n.args[0])
    if not c0_rec or c0_rec[1].op not in _FROUND_OPS or len(c0_rec[1].args) != 1:
        return False
    rnd = c0_rec[1]
    if n.op in ("op_145", "op_147"):
        c1_rec = nmap.get(n.args[1])
        if not c1_rec or not _is_exact_integer_f32_const(c1_rec[1]):
            return False
        clamp_args = [rnd.args[0], n.args[1]]
    else:
        if len(n.args) != 3:
            return False
        c1_rec, c2_rec = nmap.get(n.args[1]), nmap.get(n.args[2])
        if not (c1_rec and c2_rec and _is_exact_integer_f32_const(c1_rec[1]) and _is_exact_integer_f32_const(c2_rec[1])):
            return False
        clamp_args = [rnd.args[0], n.args[1], n.args[2]]

    inner_clamp = LIRNode(uid=fn.alloc_uid(), op=n.op, ty=n.ty, args=clamp_args)
    idx = b.nodes.index(n)
    b.nodes.insert(idx, inner_clamp)
    n.op = rnd.op
    n.args = [inner_clamp.uid]
    _remove_if_dead(fn, [rnd.uid])
    inner_nmap = fn.node_map()
    if not cmpbep_constant_fold_node(fn, b, inner_clamp, inner_nmap):
        transform_fminmax_and_clamp(fn, b, inner_clamp, inner_nmap, cfg)
    if n in b.nodes:
        to_move = ([inner_clamp] if inner_clamp in b.nodes else []) + [n]
        _sink_before_first_use(b, to_move, n.uid)
    return True


def cmpbep_constant_fold_node(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Fold constant unary/cast/clamp/minmax nodes (cmpbep_constant_fold_node 0x1d3b210)."""
    if n.op == "op_32" and len(n.args) == 1 and n.ty in ("f32", "v2f32", "v3f32", "v4f32"):
        si = nmap.get(n.args[0])
        if si and si[1].op == "CONST" and si[1].ty.endswith("f16"):
            cn = si[1]
            lanes16 = list(cn.const_lanes) if cn.const_lanes else []
            if not lanes16 and cn.imm_text:
                m_h = re.search(r"\(0x([0-9a-fA-F]+)\)", cn.imm_text)
                if m_h:
                    v = int(m_h.group(1), 16)
                    vlen = int(n.ty[1]) if n.ty.startswith("v") else 1
                    lanes16 = [(v >> (16 * i)) & 0xFFFF for i in range(vlen)] if vlen > 1 and v > 0xFFFF else [v & 0xFFFF]
            if lanes16:
                lanes32 = [struct.unpack("<I", struct.pack("<f", struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]))[0] for h in lanes16]
                f0 = struct.unpack("<f", struct.pack("<I", lanes32[0]))[0]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(f0)
                n.const_lanes = lanes32 if n.ty.startswith("v") else None
                _remove_if_dead(fn, [cn.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
    if n.op == "ZEXT" and n.ty == "i32" and len(n.args) == 1:
        si = nmap.get(n.args[0])
        if si and si[1].op == "CONST" and si[1].ty == "i16":
            cn = si[1]
            n.op, n.args, n.imm_text = "CONST", [], cn.imm_text
            _remove_if_dead(fn, [cn.uid])
            return True
    if n.op == "op_144" and n.ty == "f32" and len(n.args) == 3:
        recs = [nmap.get(a) for a in n.args]
        if all(r is not None and r[1].op == "CONST" for r in recs):
            vals = [parse_f32_const(r[1].imm_text) for r in recs]  # type: ignore[union-attr]
            if all(v is not None for v in vals):
                x, lo, hi = vals[0], vals[1], vals[2]
                res = min(max(x, lo), hi)  # type: ignore[type-var]
                old_uids = [r[1].uid for r in recs]  # type: ignore[union-attr]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(res)
                _remove_if_dead(fn, old_uids)
                return True
    if n.op in ("op_145", "op_147", "op_5", "FADD") and n.ty == "f32" and len(n.args) == 2:
        r0, r1 = nmap.get(n.args[0]), nmap.get(n.args[1])
        if r0 and r1 and r0[1].op == "CONST" and r1[1].op == "CONST":
            v0, v1 = parse_f32_const(r0[1].imm_text), parse_f32_const(r1[1].imm_text)
            if v0 is not None and v1 is not None and math.isfinite(v0) and math.isfinite(v1):
                if n.op == "op_145":
                    res = max(v0, v1)
                elif n.op == "op_147":
                    res = min(v0, v1)
                elif n.op == "op_5":
                    res = struct.unpack("<f", struct.pack("<f", v0 * v1))[0]
                else:
                    res = struct.unpack("<f", struct.pack("<f", v0 + v1))[0]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(res)
                _remove_if_dead(fn, [r0[1].uid, r1[1].uid])
                return True
    if n.op == "op_8" and n.ty == "f32" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            bits = _parse_f32_bits(r0[1].imm_text)
            if bits is not None:
                neg_bits = bits ^ 0x80000000
                fv = struct.unpack("<f", struct.pack("<I", neg_bits))[0]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(fv)
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # Push SITOFP (op_48) / UITOFP (op_49) through SELECT (op_166) with constant integer arms (type_convert_node 0x1d7cfe0)
    if n.op in ("op_48", "op_49") and n.ty == "f32" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "op_166" and len(r0[1].args) == 3:
            sel = r0[1]
            a0, a1 = nmap.get(sel.args[0]), nmap.get(sel.args[1])
            if a0 and a1 and a0[1].op == "CONST" and a1[1].op == "CONST" and fn.use_counts().get(sel.uid, 0) == 1:
                v0 = _parse_int_const(a0[1].imm_text)
                v1 = _parse_int_const(a1[1].imm_text)
                sbits = _scalar_bits(sel.ty) or 32
                if v0 is not None and v1 is not None:
                    if n.op == "op_48":
                        if v0 & (1 << (sbits - 1)):
                            v0 -= (1 << sbits)
                        if v1 & (1 << (sbits - 1)):
                            v1 -= (1 << sbits)
                    f0 = struct.unpack("<f", struct.pack("<f", float(v0)))[0]
                    f1 = struct.unpack("<f", struct.pack("<f", float(v1)))[0]
                    c0 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(f0))
                    c1 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text=format_f32_const(f1))
                    old_sel_uids = [sel.uid, sel.args[0], sel.args[1]]
                    n.op = "op_166"
                    n.args = [c0.uid, c1.uid, sel.args[2]]
                    n.tags.add("no_fmf")
                    pos = b.nodes.index(n)
                    b.nodes.insert(pos, c0)
                    b.nodes.insert(pos + 1, c1)
                    _remove_if_dead(fn, old_sel_uids)
                    has_same_bb_use = any(
                        cand.st != 2 and cand.op not in ("PHI", "op_258") and n.uid in cand.args
                        for cand in b.nodes
                    )
                    _sink_before_first_use(b, [c1, c0, n] if has_same_bb_use else [c0, c1, n], n.uid)
                    return True
    # cmpbep_constant_fold_UITOFP (0x1d502a0) / SITOFP (op_48)
    if n.op in ("op_49", "op_48") and n.ty == "f32" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            iv = _parse_int_const(r0[1].imm_text)
            sbits = _scalar_bits(r0[1].ty) or 32
            if iv is not None:
                if n.op == "op_48" and (iv & (1 << (sbits - 1))):
                    iv -= (1 << sbits)
                fv = struct.unpack("<f", struct.pack("<f", float(iv)))[0]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(fv)
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # cmpbep_constant_fold_TRUNC (0x1d5e220) and FROUND ops (op_152, op_158, op_169, op_173)
    if n.op in _FROUND_OPS and n.ty == "f32" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            fv = parse_f32_const(r0[1].imm_text)
            if fv is not None and math.isfinite(fv):
                if n.op == "op_173":
                    rv = float(math.trunc(fv))
                elif n.op == "op_169":
                    rv = float(math.floor(fv))
                elif n.op == "op_158":
                    rv = float(math.ceil(fv))
                else:
                    rv = float(round(fv))
                if rv == 0.0 and math.copysign(1.0, fv) < 0:
                    rv = -0.0
                rv = struct.unpack("<f", struct.pack("<f", rv))[0]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(rv)
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # cmpbep_constant_fold_FPTOUI (0x1d484a0) / FPTOSI (op_38)
    if n.op in ("op_39", "op_38") and n.ty in ("i8", "i16", "i32") and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST" and r0[1].ty == "f32":
            fv = parse_f32_const(r0[1].imm_text)
            bits = _scalar_bits(n.ty) or 32
            if fv is not None:
                if math.isnan(fv):
                    iv = 0
                elif n.op == "op_39":
                    hi = (1 << bits) - 1
                    iv = 0 if fv <= 0.0 else (hi if not math.isfinite(fv) or fv >= float(hi) else int(math.trunc(fv)))
                else:
                    lo = -(1 << (bits - 1))
                    hi = (1 << (bits - 1)) - 1
                    iv = lo if (not math.isfinite(fv) and fv < 0) or fv <= float(lo) else (hi if not math.isfinite(fv) or fv >= float(hi) else int(math.trunc(fv)))
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(iv, bits)
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # Constant fold SEXT (op_47 / SEXT) and ZEXT on scalar integer CONST
    if n.op in ("op_47", "SEXT", "ZEXT") and n.ty in ("i16", "i32", "i64") and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            iv = _parse_int_const(r0[1].imm_text)
            sbits = _scalar_bits(r0[1].ty)
            dbits = _scalar_bits(n.ty)
            if iv is not None and sbits is not None and dbits is not None:
                if n.op in ("op_47", "SEXT") and (iv & (1 << (sbits - 1))):
                    iv -= (1 << sbits)
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(iv, dbits)
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # Constant fold LocalInvocationId (op_248.v3i32) lane extraction when LocalSize[lane] == 1
    if n.op in ("EXTRACT_0", "EXTRACT") and n.ty == "i32" and len(n.args) >= 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "op_248" and r0[1].ty == "v3i32":
            lsize = getattr(fn, "_local_size", None)
            if lsize is not None:
                lane = None
                if n.op == "EXTRACT" and len(n.args) == 2:
                    r1 = nmap.get(n.args[1])
                    if r1 and r1[1].op == "CONST":
                        lane = _parse_int_const(r1[1].imm_text)
                elif n.swizzle and len(n.swizzle) == 1:
                    lane = n.swizzle[0]
                if (lane is not None and 0 <= lane < 3 and lsize[lane] == 1) or lsize == (1, 1, 1):
                    old_args = list(n.args)
                    n.op, n.args, n.swizzle, n.imm_text = "CONST", [], None, "0 (0x0)"
                    _remove_if_dead(fn, old_args)
                    return True
    # ISUB(y, ISUB(c, x)) -> IADD(y, IADD(x, -c)) for scalar integers
    if n.op == "op_15" and n.ty in ("i8", "i16", "i32", "i64") and len(n.args) == 2:
        ri = nmap.get(n.args[1])
        if ri and ri[1].op == "op_15" and ri[1].ty == n.ty and len(ri[1].args) == 2:
            c_rec = nmap.get(ri[1].args[0])
            if c_rec and c_rec[1].op == "CONST":
                cv = _parse_int_const(c_rec[1].imm_text)
                bits = _scalar_bits(n.ty)
                if cv is not None and bits is not None:
                    neg_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(-cv, bits))
                    add_inner = LIRNode(uid=fn.alloc_uid(), op="IADD", ty=n.ty, args=[ri[1].args[1], neg_c.uid])
                    old_sub = ri[1].uid
                    old_c = c_rec[1].uid
                    n.op = "IADD"
                    n.args = [n.args[0], add_inner.uid]
                    pos = b.nodes.index(n)
                    b.nodes.insert(pos, neg_c)
                    b.nodes.insert(pos + 1, add_inner)
                    _remove_if_dead(fn, [old_sub, old_c])
                    return True
    # Reassociate IMUL(IMUL(x, c1), c2) -> IMUL(x, c1 * c2) for scalar integers
    if n.op == "IMUL" and n.ty in ("i8", "i16", "i32", "i64") and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        if li and ri and ri[1].op == "CONST" and li[1].op == "IMUL" and li[1].ty == n.ty and len(li[1].args) == 2:
            c1_rec = nmap.get(li[1].args[1])
            if c1_rec and c1_rec[1].op == "CONST":
                v1 = _parse_int_const(c1_rec[1].imm_text)
                v2 = _parse_int_const(ri[1].imm_text)
                bits = _scalar_bits(n.ty)
                if v1 is not None and v2 is not None and bits is not None:
                    prod = (v1 * v2) & ((1 << bits) - 1)
                    old_imul, old_c2 = li[1].uid, ri[1].uid
                    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(prod, bits))
                    pos = b.nodes.index(n)
                    b.nodes.insert(pos, new_c)
                    n.args = [li[1].args[0], new_c.uid]
                    _remove_if_dead(fn, [old_imul, old_c2])
                    _sink_before_first_use(b, [new_c, n], n.uid)
                    return True
    # Integer binary constant folding (IMUL, AND, OR, XOR, SHL, op_164/LSHR, op_150/ASHR)
    if n.op in ("IADD", "IMUL", "AND", "OR", "XOR", "SHL", "op_164", "op_150") and n.ty in ("i8", "i16", "i32", "i64") and len(n.args) == 2:
        r0, r1 = nmap.get(n.args[0]), nmap.get(n.args[1])
        if r0 and r1 and r0[1].op == "CONST" and r1[1].op == "CONST":
            v0, v1 = _parse_int_const(r0[1].imm_text), _parse_int_const(r1[1].imm_text)
            bits = _scalar_bits(n.ty) or 32
            if v0 is not None and v1 is not None:
                mask = (1 << bits) - 1
                if n.op == "IADD":
                    res = (v0 + v1) & mask
                elif n.op == "IMUL":
                    res = (v0 * v1) & mask
                elif n.op == "AND":
                    res = (v0 & v1) & mask
                elif n.op == "OR":
                    res = (v0 | v1) & mask
                elif n.op == "XOR":
                    res = (v0 ^ v1) & mask
                elif n.op == "SHL":
                    res = (v0 << (v1 % bits)) & mask
                elif n.op == "op_164":
                    res = (v0 & mask) >> (v1 % bits)
                else:
                    sv0 = v0 - (1 << bits) if (v0 & (1 << (bits - 1))) else v0
                    res = (sv0 >> (v1 % bits)) & mask
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(res, bits)
                _remove_if_dead(fn, [r0[1].uid, r1[1].uid])
                return True
    # cmpbep_constant_fold_ICMP (0x1d3fdc0): fold ICMP(CONST, CONST) using pred:* tag
    if n.op == "ICMP" and len(n.args) == 2 and not n.ty.startswith("v"):
        r0, r1 = nmap.get(n.args[0]), nmap.get(n.args[1])
        if r0 and r1 and r0[1].op == "CONST" and r1[1].op == "CONST":
            pred = next((t[5:] for t in n.tags if t.startswith("pred:")), None)
            if pred is None:
                _cse_to_pred = {
                    "OpIEqual": "eq", "OpINotEqual": "ne",
                    "OpULessThan": "ult", "OpULessThanEqual": "ule",
                    "OpUGreaterThan": "ugt", "OpUGreaterThanEqual": "uge",
                    "OpSLessThan": "slt", "OpSLessThanEqual": "sle",
                    "OpSGreaterThan": "sgt", "OpSGreaterThanEqual": "sge",
                }
                cse_p = next((t[9:] for t in n.tags if t.startswith("cse_pred:")), None)
                pred = _cse_to_pred.get(cse_p) if cse_p else None
            in_bits = _scalar_bits(r0[1].ty)
            out_bits = _scalar_bits(n.ty)
            if pred and in_bits in (8, 16, 32, 64) and out_bits in (8, 16, 32):
                v0 = _parse_int_const(r0[1].imm_text)
                v1 = _parse_int_const(r1[1].imm_text)
                if v0 is not None and v1 is not None:
                    mask = (1 << in_bits) - 1
                    u0, u1 = v0 & mask, v1 & mask
                    sign = 1 << (in_bits - 1)
                    s0 = u0 - (1 << in_bits) if (u0 & sign) else u0
                    s1 = u1 - (1 << in_bits) if (u1 & sign) else u1
                    cmp_map = {
                        "eq": u0 == u1, "ne": u0 != u1,
                        "ult": u0 < u1, "ule": u0 <= u1, "ugt": u0 > u1, "uge": u0 >= u1,
                        "slt": s0 < s1, "sle": s0 <= s1, "sgt": s0 > s1, "sge": s0 >= s1,
                    }
                    if pred in cmp_map:
                        res_bits = ((1 << out_bits) - 1) if cmp_map[pred] else 0
                        n.op, n.args, n.imm_text = "CONST", [], _format_int_const(res_bits, out_bits)
                        n.tags = set()
                        _remove_if_dead(fn, [r0[1].uid, r1[1].uid])
                        _sink_before_first_use(b, [n], n.uid)
                        return True
    # Constant-fold unary transcendental op_119 (FLOG2) and op_116 (FEXP2) on f32 CONST
    if n.op in ("op_119", "op_116") and n.ty == "f32" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST" and r0[1].ty == "f32":
            fv = parse_f32_const(r0[1].imm_text)
            if fv is not None:
                if n.op == "op_119":
                    res_f = float("-inf") if fv == 0.0 else (math.log2(fv) if fv > 0.0 else float("nan"))
                else:
                    try:
                        res_f = math.pow(2.0, fv)
                    except OverflowError:
                        res_f = float("inf")
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(res_f)
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # cmpbep_constant_fold_FPTRUNC (0x1d48850): f32 -> f16 round-to-nearest-even
    if n.op == "op_40" and n.ty == "f16" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST" and r0[1].ty == "f32":
            fv = parse_f32_const(r0[1].imm_text)
            if fv is not None:
                try:
                    h_bits = struct.unpack("<H", struct.pack("<e", fv))[0]
                except OverflowError:
                    h_bits = 0xFC00 if math.copysign(1.0, fv) < 0 else 0x7C00
                n.op, n.args = "CONST", []
                n.const_lanes = [h_bits]
                n.imm_text = f"{h_bits} ({hex(h_bits)})"
                _remove_if_dead(fn, [r0[1].uid])
                return True
    # cmpbep_constant_fold_ITRUNC_SSAT (0x1d4d500): signed saturating integer truncation (op_45)
    if n.op == "op_45" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            sn = r0[1]
            sp_ty, dp_ty = _parse_ty(sn.ty), _parse_ty(n.ty)
            if sp_ty and dp_ty and sp_ty[0] == dp_ty[0] and sp_ty[1] == "i" and dp_ty[1] == "i":
                vlen, _, sbits = sp_ty
                _, _, dbits = dp_ty
                src_lanes = list(sn.const_lanes) if sn.const_lanes is not None else None
                if src_lanes is None and vlen * sbits <= 64:
                    raw_u = _parse_int_const(sn.imm_text)
                    if raw_u is not None:
                        smask = (1 << sbits) - 1
                        src_lanes = [(raw_u >> (i * sbits)) & smask for i in range(vlen)]
                if src_lanes is not None and len(src_lanes) == vlen:
                    dmin = -(1 << (dbits - 1))
                    dmax = (1 << (dbits - 1)) - 1
                    dmask = (1 << dbits) - 1
                    s_sign = 1 << (sbits - 1)
                    out_lanes = []
                    for lv in src_lanes:
                        sv = lv - (1 << sbits) if (lv & s_sign) else lv
                        clamped = max(dmin, min(dmax, sv))
                        out_lanes.append(clamped & dmask)
                    n.op, n.args = "CONST", []
                    n.const_lanes = out_lanes if vlen > 1 else None
                    if vlen > 1 and vlen * dbits <= 64:
                        packed = sum((v & dmask) << (i * dbits) for i, v in enumerate(out_lanes))
                        n.imm_text = f"{packed} ({hex(packed)})"
                    else:
                        n.imm_text = format_const_for_type(out_lanes[0], n.ty)
                    remove_dead_pure_tree(fn, [sn.uid])
                    return True
    # cmpbep_constant_fold_SCLAMP (0x1d5e550): signed integer clamp (op_130)
    if n.op == "op_130" and len(n.args) == 3:
        r0, r1, r2 = nmap.get(n.args[0]), nmap.get(n.args[1]), nmap.get(n.args[2])
        if r0 and r1 and r2 and r0[1].op == "CONST" and r1[1].op == "CONST" and r2[1].op == "CONST":
            dp_ty = _parse_ty(n.ty)
            if dp_ty and dp_ty[1] == "i":
                vlen, _, bits = dp_ty
                mask = (1 << bits) - 1
                sign = 1 << (bits - 1)
                def _unpack_int_lanes(cn):
                    if cn.const_lanes is not None and len(cn.const_lanes) == vlen:
                        return list(cn.const_lanes)
                    if vlen * bits <= 64:
                        raw_u = _parse_int_const(cn.imm_text)
                        if raw_u is not None:
                            return [(raw_u >> (i * bits)) & mask for i in range(vlen)]
                    return None
                xl, lol, hil = _unpack_int_lanes(r0[1]), _unpack_int_lanes(r1[1]), _unpack_int_lanes(r2[1])
                if xl is not None and lol is not None and hil is not None:
                    out_lanes = []
                    for xv, lov, hiv in zip(xl, lol, hil):
                        sx = xv - (1 << bits) if (xv & sign) else xv
                        slo = lov - (1 << bits) if (lov & sign) else lov
                        shi = hiv - (1 << bits) if (hiv & sign) else hiv
                        out_lanes.append(max(slo, min(shi, sx)) & mask)
                    n.op, n.args = "CONST", []
                    n.const_lanes = out_lanes if vlen > 1 else None
                    if vlen > 1 and vlen * bits <= 64:
                        packed = sum((v & mask) << (i * bits) for i, v in enumerate(out_lanes))
                        n.imm_text = f"{packed} ({hex(packed)})"
                    else:
                        n.imm_text = format_const_for_type(out_lanes[0], n.ty)
                    remove_dead_pure_tree(fn, [r0[1].uid, r1[1].uid, r2[1].uid])
                    return True
    # cmpbep_constant_fold_SWIZZLE (0x1d517d0): EXTRACT_0(CONST) with explicit swizzle
    if n.op == "EXTRACT_0" and len(n.args) == 1 and n.swizzle is not None:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            sn = r0[1]
            src_lanes = list(sn.const_lanes) if sn.const_lanes is not None else _parse_const_lane_bits(sn.imm_text, sn.ty)
            if src_lanes:
                first_valid = next((src_lanes[idx] for idx in n.swizzle if 0 <= idx < len(src_lanes)), src_lanes[0])
                out_lanes = [src_lanes[idx] if 0 <= idx < len(src_lanes) else first_valid for idx in n.swizzle]
                disp_bits = out_lanes[0]
                n.op, n.args, n.swizzle = "CONST", [], None
                n.const_lanes = out_lanes
                dp_ty = _parse_ty(n.ty)
                if dp_ty and dp_ty[0] > 1 and dp_ty[1] == "i" and dp_ty[0] * dp_ty[2] <= 64:
                    dmask = (1 << dp_ty[2]) - 1
                    packed = sum((v & dmask) << (i * dp_ty[2]) for i, v in enumerate(out_lanes))
                    n.imm_text = f"{packed} ({hex(packed)})"
                else:
                    n.imm_text = format_const_for_type(disp_bits, n.ty)
                remove_dead_pure_tree(fn, [sn.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
    # cmpbep_constant_fold_TRUNC / ZEXT / SEXT: integer width conversions on CONST
    if n.op in ("TRUNC", "ZEXT", "SEXT") and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            sn = r0[1]
            sp, dp = _parse_ty(sn.ty), _parse_ty(n.ty)
            if sp and dp and sp[0] == dp[0] and sp[1] == "i" and dp[1] == "i":
                vlen, _, sbits = sp
                _, _, dbits = dp
                smask = (1 << sbits) - 1
                dmask = (1 << dbits) - 1
                if sn.const_lanes is not None and len(sn.const_lanes) == vlen:
                    src_lanes = list(sn.const_lanes)
                elif vlen == 1 or (vlen * sbits <= 64 and sn.imm_text and "," not in sn.imm_text):
                    raw_u = _parse_int_const(sn.imm_text)
                    src_lanes = [(raw_u >> (i * sbits)) & smask for i in range(vlen)] if raw_u is not None else None
                else:
                    src_lanes = _parse_const_lane_bits(sn.imm_text, sn.ty)
                if src_lanes and len(src_lanes) == vlen:
                    out_lanes = []
                    ssign = 1 << (sbits - 1)
                    for v in src_lanes:
                        v = v & smask
                        if n.op == "TRUNC":
                            out_lanes.append(v & dmask)
                        elif n.op == "ZEXT":
                            out_lanes.append(v & dmask)
                        else:  # SEXT
                            sv = v - (1 << sbits) if (v & ssign) else v
                            out_lanes.append(sv & dmask)
                    n.op, n.args = "CONST", []
                    n.const_lanes = out_lanes if vlen > 1 else None
                    if vlen > 1 and vlen * dbits <= 64:
                        packed = sum((v & dmask) << (i * dbits) for i, v in enumerate(out_lanes))
                        n.imm_text = f"{packed} ({hex(packed)})"
                    else:
                        n.imm_text = format_const_for_type(out_lanes[0], n.ty)
                    remove_dead_pure_tree(fn, [sn.uid])
                    _sink_before_first_use(b, [n], n.uid)
                    return True
    # cmpbep_constant_fold_BITCAST (0x1d42550): raw little-endian byte reinterpretation
    if n.op == "BITCAST" and len(n.args) == 1:
        r0 = nmap.get(n.args[0])
        if r0 and r0[1].op == "CONST":
            sn = r0[1]
            sp, dp = _parse_ty(sn.ty), _parse_ty(n.ty)
            if sp and dp and sp[0] * sp[2] == dp[0] * dp[2] and sp[2] % 8 == 0 and dp[2] % 8 == 0:
                src_vlen, _, src_bits = sp
                dst_vlen, _, dst_bits = dp
                if sn.const_lanes is not None:
                    src_lanes = list(sn.const_lanes)
                elif src_vlen == 1 or (sn.imm_text and "," in sn.imm_text):
                    src_lanes = _parse_const_lane_bits(sn.imm_text, sn.ty)
                else:
                    src_lanes = None
                if src_lanes:
                    if len(src_lanes) == src_vlen:
                        sb = src_bits // 8
                        db = dst_bits // 8
                        raw = b"".join(int(v & ((1 << src_bits) - 1)).to_bytes(sb, "little") for v in src_lanes)
                        dst_lanes = [int.from_bytes(raw[i * db:(i + 1) * db], "little") for i in range(dst_vlen)]
                        n.op, n.args = "CONST", []
                        n.const_lanes = dst_lanes
                        n.imm_text = format_const_for_type(dst_lanes[0], n.ty)
                        remove_dead_pure_tree(fn, [sn.uid])
                        _sink_before_first_use(b, [n], n.uid)
                        return True
    return False


def transform_bitwise_cast(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify BITCAST nodes (transform_bitwise_cast): identity, nested, and CONST folding."""
    if n.op != "BITCAST" or len(n.args) != 1:
        return False
    si = nmap.get(n.args[0])
    if not si:
        return False
    sn = si[1]
    if sn.ty == n.ty:
        fn.replace_all_uses(n.uid, sn.uid)
        fn.remove_node(n.uid)
        return True
    if sn.op == "BITCAST" and len(sn.args) == 1:
        inner = nmap.get(sn.args[0])
        if inner:
            if inner[1].ty == n.ty:
                fn.replace_all_uses(n.uid, inner[1].uid)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [sn.uid])
                return True
            n.args = [inner[1].uid]
            _remove_if_dead(fn, [sn.uid])
            _sink_before_first_use(b, [n], n.uid)
            return True
    if sn.op == "CONST" and sn.imm_text and "," not in sn.imm_text:
        if n.ty == "i32" and sn.ty in ("b32", "v4i8"):
            n.op, n.args, n.imm_text = "CONST", [], sn.imm_text
            _remove_if_dead(fn, [sn.uid])
            if sn.ty == "v4i8":
                use_i = next((j for j, x in enumerate(b.nodes) if n.uid in x.args), None)
                cur_i = next((j for j, x in enumerate(b.nodes) if x.uid == n.uid), None)
                if use_i is not None and cur_i is not None and cur_i < use_i - 1:
                    b.nodes.insert(use_i - 1, b.nodes.pop(cur_i))
            return True
        if n.ty == "f32" and sn.ty in ("i32", "b32"):
            bits = _parse_int_const(sn.imm_text)
            if bits is not None:
                fv = struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]
                n.op, n.args, n.imm_text = "CONST", [], format_f32_const(fv)
                _remove_if_dead(fn, [sn.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
        if n.ty in ("i32", "b32") and sn.ty == "f32":
            bits = _parse_f32_bits(sn.imm_text)
            if bits is not None:
                n.op, n.args, n.imm_text = "CONST", [], _format_int_const(bits, 32)
                _remove_if_dead(fn, [sn.uid])
                _sink_before_first_use(b, [n], n.uid)
                return True
    return False


def transform_mux(fn: LIRFunction, n: LIRNode, nmap: dict) -> bool:
    """Simplify MUX / SELECT (op_166) nodes (transform_mux 0x1d78f30)."""
    if n.op not in ("op_166", "SELECT") or len(n.args) != 3:
        return False
    t_rec = nmap.get(n.args[0])
    f_rec = nmap.get(n.args[1])
    if n.args[0] == n.args[1] or (t_rec and f_rec and are_equivalent_constants(t_rec[1], f_rec[1])):
        cond_uid = n.args[2]
        other_uid = n.args[1]
        fn.replace_all_uses(n.uid, n.args[0])
        fn.remove_node(n.uid)
        _remove_if_dead(fn, [cond_uid, other_uid])
        return True
    # transform_mux (0x1d78f30): op_166.f32(op_8(x), x, cond) -> op_5.f32(x, op_166.f32(-1.0, 1.0, cond))
    # (and symmetric op_166.f32(x, op_8(x), cond) -> op_5.f32(x, op_166.f32(1.0, -1.0, cond)))
    if t_rec and f_rec and n.ty in ("f32", "f16", "v2f32", "v3f32", "v4f32", "v2f16", "v3f16", "v4f16"):
        tn, fn_arm = t_rec[1], f_rec[1]
        fneg_is_t = tn.op == "op_8" and len(tn.args) == 1
        fneg_is_f = (not fneg_is_t) and fn_arm.op == "op_8" and len(fn_arm.args) == 1
        if fneg_is_t or fneg_is_f:
            fneg_node = tn if fneg_is_t else fn_arm
            other_node = fn_arm if fneg_is_t else tn
            inner_rec = nmap.get(fneg_node.args[0])
            if inner_rec is not None:
                inner_nd = inner_rec[1]
                # node_cse_equal(inner_nd, other_node, depth=5)
                def _cse_eq(a: LIRNode, b_nd: LIRNode, depth: int = 5) -> bool:
                    if a.uid == b_nd.uid:
                        return True
                    if depth <= 0 or a.op != b_nd.op or a.ty != b_nd.ty or len(a.args) != len(b_nd.args):
                        return False
                    if a.op == "CONST":
                        return are_equivalent_constants(a, b_nd)
                    if a.op not in ("BITCAST", "EXTRACT_0", "op_32", "op_33", "op_36", "op_40"):
                        return False
                    for ua, ub in zip(a.args, b_nd.args):
                        if ua == ub:
                            continue
                        ra, rb = nmap.get(ua), nmap.get(ub)
                        if ra is None or rb is None or not _cse_eq(ra[1], rb[1], depth - 1):
                            return False
                    return True

                if _cse_eq(inner_nd, other_node) and n.ty == "f32":
                    b_cur = nmap[n.uid][0]
                    c0_imm = "-1 (0xbf800000)" if fneg_is_t else "1 (0x3f800000)"
                    c1_imm = "1 (0x3f800000)" if fneg_is_t else "-1 (0xbf800000)"
                    c0 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", args=[], imm_text=c0_imm)
                    c1 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", args=[], imm_text=c1_imm)
                    new_sel = LIRNode(
                        uid=fn.alloc_uid(),
                        op="op_166",
                        ty="f32",
                        args=[c0.uid, c1.uid, n.args[2]],
                        tags=set(n.tags),
                    )
                    new_mul = LIRNode(
                        uid=fn.alloc_uid(),
                        op="op_5",
                        ty="f32",
                        args=[other_node.uid, new_sel.uid],
                        tags=set(n.tags),
                    )
                    # cmpbep_build_node appends at tail of b_cur; cmpbep_node_replace hoists before earliest same-BB user
                    first_use = next(
                        (idx for idx, x in enumerate(b_cur.nodes) if x.st != 2 and x.op != "PHI" and n.uid in x.args),
                        None,
                    )
                    ins = first_use if first_use is not None else len(b_cur.nodes)
                    for k, nd_new in enumerate((c0, c1, new_sel, new_mul)):
                        b_cur.nodes.insert(ins + k, nd_new)
                    old_fneg_uid = fneg_node.uid
                    old_inner_uid = inner_nd.uid
                    fn.replace_all_uses(n.uid, new_mul.uid)
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [old_fneg_uid, old_inner_uid])
                    return True
    # transform_mux (0x1d79158..0x1d79454): op_166(ADD(f, delta), f, cond) -> ADD(f, op_166(delta, 0, cond))
    if t_rec and f_rec and t_rec[1].op in ("IADD", "FADD") and len(t_rec[1].args) == 2:
        add_nd = t_rec[1]
        if add_nd.args[0] == n.args[1]:
            a0_r = nmap.get(add_nd.args[0])
            a1_r = nmap.get(add_nd.args[1])
            if a0_r is not None and a1_r is not None and a0_r[1].ty == a1_r[1].ty and not n.ty.startswith("v"):
                b_cur = nmap[n.uid][0]
                zero_c = LIRNode(
                    uid=fn.alloc_uid(),
                    op="CONST",
                    ty=n.ty,
                    args=[],
                    imm_text="0 (0x0)",
                )
                new_sel = LIRNode(
                    uid=fn.alloc_uid(),
                    op="op_166",
                    ty=n.ty,
                    args=[add_nd.args[1], zero_c.uid, n.args[2]],
                    tags=set(n.tags),
                )
                new_add = LIRNode(
                    uid=fn.alloc_uid(),
                    op=add_nd.op,
                    ty=n.ty,
                    args=[add_nd.args[0], new_sel.uid],
                    tags=set(n.tags),
                )
                old_add_uid = add_nd.uid
                first_use = next(
                    (idx for idx, x in enumerate(b_cur.nodes) if x.st != 2 and x.op != "PHI" and n.uid in x.args),
                    None,
                )
                ins = first_use if first_use is not None else len(b_cur.nodes)
                for k, nd_new in enumerate((zero_c, new_sel, new_add)):
                    b_cur.nodes.insert(ins + k, nd_new)
                fn.replace_all_uses(n.uid, new_add.uid)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [old_add_uid])
                return True
    ci = nmap.get(n.args[2])
    if ci is not None:
        cn = ci[1]
        if cn.op == "CONST" and not cn.ty.startswith("v"):
            cv = _parse_int_const(cn.imm_text)
            if cv is not None:
                chosen = n.args[0] if cv != 0 else n.args[1]
                other = n.args[1] if cv != 0 else n.args[0]
                fn.replace_all_uses(n.uid, chosen)
                fn.remove_node(n.uid)
                _remove_if_dead(fn, [cn.uid, other])
                return True
        # OpBitFieldUExtract guard: op_166(zero, val, ICMP(CONST c, zero)) where 1 <= c <= 32 -> val
        if cn.op == "ICMP" and len(cn.args) == 2 and cn.args[1] == n.args[0]:
            z_rec = nmap.get(n.args[0])
            c_rec = nmap.get(cn.args[0])
            if (
                z_rec is not None and z_rec[1].op == "CONST" and _parse_int_const(z_rec[1].imm_text) == 0
                and c_rec is not None and c_rec[1].op == "CONST"
            ):
                cv = _parse_int_const(c_rec[1].imm_text)
                if cv is not None and 1 <= cv <= 32:
                    fn.replace_all_uses(n.uid, n.args[1])
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [cn.uid, c_rec[1].uid, z_rec[1].uid])
                    return True
        # OpBitFieldInsert guard: op_166(insert, val, ICMP(CONST c, CONST bits)) where 1 <= c < bits -> val
        if cn.op == "ICMP" and len(cn.args) == 2 and not cn.tags:
            c0_rec = nmap.get(cn.args[0])
            c1_rec = nmap.get(cn.args[1])
            nbits = _scalar_bits(n.ty)
            if (
                nbits in (8, 16, 32, 64)
                and c0_rec is not None and c0_rec[1].op == "CONST"
                and c1_rec is not None and c1_rec[1].op == "CONST"
            ):
                v0 = _parse_int_const(c0_rec[1].imm_text)
                v1 = _parse_int_const(c1_rec[1].imm_text)
                if v0 is not None and v1 == nbits and 1 <= v0 < nbits:
                    fn.replace_all_uses(n.uid, n.args[1])
                    fn.remove_node(n.uid)
                    _remove_if_dead(fn, [cn.uid, c0_rec[1].uid, c1_rec[1].uid])
                    return True
        # transform_mux (0x1d79234..0x1d79520): SELECT(a, b, CMP(a, b)) -> MIN/MAX
        if cn.op in ("FCMP", "ICMP") and len(cn.args) == 2 and t_rec and f_rec:
            ca_rec = nmap.get(cn.args[0])
            cb_rec = nmap.get(cn.args[1])
            if ca_rec and cb_rec:
                def _same(u1: int, n1: LIRNode, u2: int, n2: LIRNode) -> bool:
                    return u1 == u2 or are_equivalent_constants(n1, n2)

                direct = _same(cn.args[0], ca_rec[1], n.args[0], t_rec[1]) and _same(cn.args[1], cb_rec[1], n.args[1], f_rec[1])
                swapped = (not direct) and _same(cn.args[0], ca_rec[1], n.args[1], f_rec[1]) and _same(cn.args[1], cb_rec[1], n.args[0], t_rec[1])
                if direct or swapped:
                    pred = None
                    for tag in cn.tags:
                        if tag.startswith("cse_pred:"):
                            pred = tag.split(":", 1)[1]
                            break
                        if tag.startswith("pred:"):
                            pred = tag.split(":", 1)[1]
                            break
                    new_op = None
                    if cn.op == "FCMP":
                        if pred in ("OpFOrdLessThan", "OpFOrdLessThanEqual", "OpFUnordLessThan", "OpFUnordLessThanEqual", "olt", "ole", "ult", "ule"):
                            new_op = "op_147" if direct else "op_145"
                        elif pred in ("OpFOrdGreaterThan", "OpFOrdGreaterThanEqual", "OpFUnordGreaterThan", "OpFUnordGreaterThanEqual", "ogt", "oge", "ugt", "uge"):
                            new_op = "op_145" if direct else "op_147"
                    else:
                        if pred in ("OpSLessThan", "OpSLessThanEqual", "slt", "sle"):
                            new_op = "op_131" if direct else "op_132"
                        elif pred in ("OpSGreaterThan", "OpSGreaterThanEqual", "sgt", "sge"):
                            new_op = "op_132" if direct else "op_131"
                        elif pred in ("OpULessThan", "OpULessThanEqual", "ult", "ule"):
                            new_op = "op_134" if direct else "op_135"
                        elif pred in ("OpUGreaterThan", "OpUGreaterThanEqual", "ugt", "uge"):
                            new_op = "op_135" if direct else "op_134"
                    if new_op is not None:
                        old_cond = cn.uid
                        old_ca, old_cb = cn.args[0], cn.args[1]
                        n.op = new_op
                        n.args = [n.args[0], n.args[1]]
                        if new_op in ("op_145", "op_147"):
                            n.tags.add("synth_fminmax")
                        _remove_if_dead(fn, [old_cond, old_ca, old_cb])
                        return True
    return False


def transform_shift(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify shifts (cmpbe_optimize_node 0x1d6f728..0x1d70198):
    - LSHR/ASHR by bits//2 -> op_44.<half_ty>(x) + ZEXT/SEXT (0x1d6f728)
    - LSHR(SHL(x, c), c) -> AND(x, (1 << (bits - c)) - 1)
    - Consecutive same-direction shifts: SH(SH(x, c1), c2) -> SH(x, c1+c2) (0x1d70070).
    """
    if n.op not in ("SHL", "op_164", "op_150", "LSHR", "ASHR") or len(n.args) != 2:
        return False
    li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
    if not (li and ri):
        return False
    ln, rn = li[1], ri[1]
    bits = _scalar_bits(n.ty)
    # Shift by zero identity: SHL/LSHR/ASHR(x, 0) -> x
    if rn.op == "CONST" and bits in (8, 16, 32, 64) and not n.ty.startswith("v"):
        rv0 = _parse_int_const(rn.imm_text)
        if rv0 is not None and (rv0 % bits) == 0:
            old_rn_uid = rn.uid
            fn.replace_all_uses(n.uid, ln.uid)
            fn.remove_node(n.uid)
            _remove_if_dead(fn, [old_rn_uid])
            return True
    # 0x1d6f728..0x1d6f7d8: LSHR/ASHR by bits//2 -> op_44.<half_ty> + ZEXT/op_47
    if n.op in ("op_164", "op_150") and rn.op == "CONST" and bits in (16, 32) and not n.ty.startswith("v"):
        rv = _parse_int_const(rn.imm_text)
        if rv is not None and (rv % bits) == (bits // 2):
            half_ty = f"{n.ty[0]}{bits // 2}"
            old_rn_uid = rn.uid
            hi = LIRNode(uid=fn.alloc_uid(), op="op_44", ty=half_ty, args=[ln.uid])
            pos = b.nodes.index(n)
            b.nodes.insert(pos, hi)
            n.op = "ZEXT" if n.op == "op_164" else "op_47"
            n.args = [hi.uid]
            _remove_if_dead(fn, [old_rn_uid])
            _sink_before_first_use(b, [hi, n], n.uid)
            return True
    # LSHR(SHL(x, c), c) or LSHR(IMUL(x, 1<<c), c) -> AND(x, (1 << (bits - c)) - 1)
    if n.op == "op_164" and rn.op == "CONST" and ln.op in ("SHL", "IMUL") and len(ln.args) == 2 and bits in (16, 32) and not n.ty.startswith("v"):
        c1_rec = nmap.get(ln.args[1])
        if c1_rec and c1_rec[1].op == "CONST":
            v1 = _parse_int_const(c1_rec[1].imm_text)
            v2 = _parse_int_const(rn.imm_text)
            matched_c = (
                v1 is not None and v2 is not None and 0 < v2 < bits
                and ((ln.op == "SHL" and v1 == v2) or (ln.op == "IMUL" and v1 == (1 << v2)))
            )
            if matched_c:
                mask_val = (1 << (bits - v2)) - 1
                old_uids = [rn.uid, ln.uid, c1_rec[1].uid]
                mc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(mask_val, bits))
                pos = b.nodes.index(n)
                b.nodes.insert(pos, mc)
                n.op = "AND"
                n.args = [ln.args[0], mc.uid]
                _remove_if_dead(fn, old_uids)
                _sink_before_first_use(b, [mc, n], n.uid)
                return True
    # SHL(LSHR/ASHR(x, c), c) -> AND(x, ~((1 << c) - 1))
    if n.op == "SHL" and rn.op == "CONST" and ln.op in ("op_164", "op_150", "LSHR", "ASHR") and len(ln.args) == 2 and bits in (16, 32) and not n.ty.startswith("v"):
        c1_rec = nmap.get(ln.args[1])
        if c1_rec and c1_rec[1].op == "CONST":
            v1 = _parse_int_const(c1_rec[1].imm_text)
            v2 = _parse_int_const(rn.imm_text)
            if v1 is not None and v2 is not None and 0 < v2 < bits and v1 == v2:
                mask_val = ((1 << bits) - 1) ^ ((1 << v2) - 1)
                old_uids = [rn.uid, ln.uid, c1_rec[1].uid]
                mc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(mask_val, bits))
                pos = b.nodes.index(n)
                b.nodes.insert(pos, mc)
                n.op = "AND"
                n.args = [ln.args[0], mc.uid]
                _remove_if_dead(fn, old_uids)
                _sink_before_first_use(b, [mc, n], n.uid)
                return True
    if ln.op != n.op or rn.op != "CONST" or len(ln.args) != 2:
        return False
    c1_rec = nmap.get(ln.args[1])
    if not (c1_rec and c1_rec[1].op == "CONST"):
        return False
    bits = _scalar_bits(ln.ty)
    if not bits:
        return False
    v1 = _parse_int_const(c1_rec[1].imm_text)
    v2 = _parse_int_const(rn.imm_text)
    if v1 is None or v2 is None:
        return False
    s = (v1 % bits) + (v2 % bits)
    if s >= bits:
        return False
    old_c1_uid, old_c2_uid, old_ln_uid = c1_rec[1].uid, rn.uid, ln.uid
    new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=rn.ty, imm_text=_format_int_const(s, bits))
    pos = b.nodes.index(n)
    b.nodes.insert(pos, new_c)
    n.args = [ln.args[0], new_c.uid]
    _remove_if_dead(fn, [old_c2_uid, old_ln_uid, old_c1_uid])
    _sink_before_first_use(b, [new_c, n], n.uid)
    nmap[new_c.uid] = (b, new_c)
    transform_shift(fn, b, n, nmap)
    return True


def transform_phi(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Simplify trivial and all-equal CONST/SWIZZLE PHIs (transform_phi 0x1d7cdc0)."""
    if n.op != "PHI" or not n.args:
        return False
    unique = [a for a in dict.fromkeys(n.args) if a != n.uid]
    # 0x1d7ce08: transform_phi only folds PHIs whose incoming args are CONST (0x36) or EXTRACT_0 (0x41)
    # (or 1-arg trivial PHIs); general multi-edge PHI(x, x) is left for shrink_phis.
    if len(unique) == 1:
        u_rec = nmap.get(unique[0])
        if len(n.args) == 1 or (u_rec is not None and u_rec[1].op in ("CONST", "EXTRACT_0", "UNDEF")):
            fn.replace_all_uses(n.uid, unique[0])
            fn.remove_node(n.uid)
            return True
    if len(unique) > 1:
        recs = [nmap.get(a) for a in unique]
        if all(r is not None for r in recs):
            nodes = [r[1] for r in recs]  # type: ignore[index]
            first = nodes[0]
            # All incoming values are bitwise-identical CONSTs (cmpbep_constants_eq @ 0x1d7ce74)
            if first.op == "CONST" and all(
                x.op == "CONST" and x.ty == first.ty and x.imm_text == first.imm_text
                and (first.const_lanes is None or x.const_lanes is None or first.const_lanes == x.const_lanes)
                for x in nodes[1:]
            ):
                n.op = "CONST"
                n.args = []
                n.imm_text = first.imm_text
                n.const_lanes = list(first.const_lanes) if first.const_lanes is not None else None
                _remove_if_dead(fn, unique)
                _sink_before_first_use(b, [n], n.uid)
                return True
            # All incoming values are identical EXTRACT_0s with matching child & swizzle (0x1d7ce24..0x1d7ce5c)
            if (
                first.op == "EXTRACT_0"
                and first.swizzle is not None
                and len(first.args) == 1
                and all(
                    x.op == "EXTRACT_0" and x.ty == first.ty and x.args == first.args and x.swizzle == first.swizzle
                    for x in nodes[1:]
                )
            ):
                n.op = "EXTRACT_0"
                n.args = list(first.args)
                n.swizzle = list(first.swizzle)
                _remove_if_dead(fn, unique)
                _sink_before_first_use(b, [n], n.uid)
                return True
    return False


def transform_vector_combine(fn: LIRFunction, n: LIRNode, nmap: dict) -> bool:
    """Flatten chained 2-arg op_66 combines and deduplicate same-source EXTRACT_0s (0x1d71710)."""
    if n.op != "op_66" or len(n.args) != 2:
        return False
    max_lanes = _vec_len(n.ty)
    cur_prev = nmap.get(n.args[1])
    uc = fn.use_counts()
    if not (cur_prev and cur_prev[1].op == "op_66" and uc.get(cur_prev[1].uid, 0) == 1):
        return False
    pn = cur_prev[1]
    lanes_rev: list[int] = [n.args[0]]
    undef_node: Optional[LIRNode] = None
    if len(pn.args) == 2 and nmap.get(pn.args[1]) and nmap[pn.args[1]][1].op == "UNDEF":
        undef_node = nmap[pn.args[1]][1]
        lanes_rev.append(pn.args[0])
    else:
        if len(pn.args) + 1 > max_lanes:
            return False
        lanes_rev.extend(reversed(pn.args))
    if len(lanes_rev) > max_lanes:
        return False

    # Deduplicate same-source EXTRACT_0.<vTy> %src children (0x1d71710 aggregate_child_and_swizzle)
    ordered = list(reversed(lanes_rev))
    deduped: list[int] = []
    seen_extract_src: dict[int, int] = {}
    dropped_extracts: list[int] = []
    for arg_uid in ordered:
        arec = nmap.get(arg_uid)
        if arec and arec[1].op == "EXTRACT_0" and len(arec[1].args) == 1 and arec[1].ty == n.ty:
            src_uid = arec[1].args[0]
            if src_uid in seen_extract_src:
                dropped_extracts.append(arg_uid)
                continue
            seen_extract_src[src_uid] = arg_uid
        deduped.append(arg_uid)

    n.args = deduped
    fn.remove_node(pn.uid)
    if undef_node is not None:
        _remove_if_dead(fn, [undef_node.uid])
    if dropped_extracts:
        _remove_if_dead(fn, dropped_extracts)
    return True


def _sweep_dead_consts_and_symbols(fn: LIRFunction) -> bool:
    """Unconditionally sweep dead CONST/SYMBOL nodes at block boundaries (0x1da7700)."""
    changed = False
    while True:
        uc = fn.use_counts()
        dead = [
            dn.uid
            for db in fn.blocks
            for di, dn in enumerate(db.nodes)
            if dn.op in ("CONST", "SYMBOL", "BITCAST", "op_32", "op_40", "op_66", "EXTRACT_0", "op_214", "op_149", "op_248")
            and uc.get(dn.uid, 0) == 0
            and not (len(db.succs) == 2 and di == len(db.nodes) - 1 and dn.ty in ("b8", "b16", "b32"))
        ]
        if not dead:
            break
        dead_set = set(dead)
        for _b in fn.blocks:
            _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
        changed = True
    return changed


def p_simplify_nodes_upstream(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Upstream-structured simplify_nodes pass driver (0x1d86e40)."""
    changed = False
    lsize = mod.metadata.get("local_size")
    for fn in mod.functions:
        if lsize is not None:
            fn._local_size = lsize  # type: ignore[attr-defined]
        st2_args = [a for _b in fn.blocks for _n in _b.nodes if _n.st == 2 for a in _n.args]
        if fn.sweep_st2():
            changed = True
            if st2_args and remove_dead_pure_tree(fn, st2_args):
                changed = True
        if _sweep_dead_consts_and_symbols(fn):
            changed = True
        for _b in fn.blocks:
            for _n in _b.nodes:
                _n.tags.discard("from_shl")
        seed_vector_payloads(fn)

        # Single-pass per-BB RPO loop matching simplify_nodes (0x1d86e40 + 0x1d97f00):
        # First unwrap SEXT/ZEXT (op_33 / op_36) on conditional branch source (0x1d86e9c..0x1d86efc),
        # then snapshot initial nodes: expand -> constant_fold -> optimize_node -> node_replace
        dom = compute_dominance_information(fn)
        rpo_blocks = [fn.block_by_id(bid) for bid in dom.rpo_order] if dom.rpo_order else list(reversed(fn.blocks))
        seen_bids = {blk.bb_id for blk in rpo_blocks if blk is not None}
        ordered_blocks = [blk for blk in rpo_blocks if blk is not None] + [
            blk for blk in reversed(fn.blocks) if blk.bb_id not in seen_bids
        ]
        for b in ordered_blocks:
            if len(b.succs) == 2:
                nmap_bc = fn.node_map()
                bsrc: Optional[LIRNode] = None
                if b.cond_uid is not None and b.cond_uid in nmap_bc:
                    cand = nmap_bc[b.cond_uid][1]
                    if cand.st != 2:
                        bsrc = cand
                elif b.nodes and b.nodes[-1].op in ("op_33", "op_36") and b.nodes[-1].args:
                    bsrc = b.nodes[-1]
                if bsrc is not None and bsrc.op in ("op_33", "op_36") and bsrc.args:
                    cur = bsrc
                    dropped: list[int] = []
                    while cur.op in ("op_33", "op_36") and cur.args:
                        dropped.append(cur.uid)
                        nxt = nmap_bc.get(cur.args[0])
                        if nxt is None:
                            break
                        cur = nxt[1]
                    if cur.uid != bsrc.uid:
                        b.cond_uid = cur.uid
                        # Unlink the old branch source(s) if no remaining data or branch-cond uses
                        # (cmpbep_bb_set_source 0x1da7940 -> 0x1da7700)
                        other_cond_uids = {
                            ob.cond_uid
                            for ob in fn.blocks
                            if ob.bb_id != b.bb_id and ob.cond_uid is not None
                        }
                        uc = fn.use_counts()
                        for du in dropped:
                            if uc.get(du, 0) == 0 and du not in other_cond_uids:
                                fn.remove_node(du)
                                changed = True
            nmap = fn.node_map()
            for n in list(b.nodes):
                if n not in b.nodes:
                    continue
                i = b.nodes.index(n)
                if cmpbep_expand_node(fn, b, i, cfg):
                    changed = True
                    nmap = fn.node_map()
                    if n not in b.nodes:
                        continue
                if cmpbep_constant_fold_node(fn, b, n, nmap):
                    if n in b.nodes and n.op == "CONST" and not n.ty.startswith("v"):
                        _sink_before_first_use(b, [n], n.uid)
                    changed = True
                    nmap = fn.node_map()
                elif canonicalize_compare_const_lhs(n, nmap):
                    _sink_before_first_use(b, [n], n.uid)
                    changed = True
                    nmap = fn.node_map()
                    if n in b.nodes and transform_fcmp(fn, b, n, nmap, cfg):
                        nmap = fn.node_map()
                elif move_constant_param_commutative_binop(n, nmap):
                    _sink_before_first_use(b, [n], n.uid)
                    changed = True
                    nmap = fn.node_map()
                    # Re-run per-opcode optimization on the canonicalized node (matches 0x1d6eb04 loop)
                    if n in b.nodes:
                        if transform_fadd(fn, b, b.nodes.index(n), nmap, cfg):
                            nmap = fn.node_map()
                        elif transform_fmul(fn, b, n, nmap, cfg):
                            nmap = fn.node_map()
                        elif transform_imul(fn, b, n, nmap):
                            nmap = fn.node_map()
                        elif transform_add_and_sub(fn, b, n, nmap):
                            nmap = fn.node_map()
                        elif transform_bitwise_or(fn, b, n, nmap):
                            nmap = fn.node_map()
                        elif transform_bitwise_xor(fn, b, n, nmap):
                            nmap = fn.node_map()
                        elif transform_fminmax_and_clamp(fn, b, n, nmap, cfg):
                            nmap = fn.node_map()
                        elif transform_iminmax(fn, b, n, nmap):
                            nmap = fn.node_map()
                elif transform_fadd(fn, b, b.nodes.index(n), nmap, cfg):
                    changed = True
                    nmap = fn.node_map()
                elif transform_bitwise_cast(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_imul(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_fmul(fn, b, n, nmap, cfg):
                    changed = True
                    nmap = fn.node_map()
                elif transform_fneg(fn, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_fabs(fn, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_frcp(fn, n, nmap, cfg):
                    changed = True
                    nmap = fn.node_map()
                elif transform_bitwise_not(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_bitwise_or(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_bitwise_xor(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_add_and_sub(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_clamped_fround(fn, b, n, nmap, cfg):
                    changed = True
                    nmap = fn.node_map()
                elif transform_int_to_float_roundtrip(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_fminmax_and_clamp(fn, b, n, nmap, cfg):
                    changed = True
                    nmap = fn.node_map()
                elif transform_icmp(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_fcmp(fn, b, n, nmap, cfg):
                    changed = True
                    nmap = fn.node_map()
                elif transform_mux(fn, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_phi(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_unary_op_of_splat_swizzle(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_tex_tex_grd(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif transform_shift(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif n.op == "SHL" and n.ty in ("i16", "i32") and len(n.args) == 2:
                    si = nmap.get(n.args[1])
                    if si and si[1].op == "CONST" and si[1].imm_text:
                        m_sh = re.match(r"(\d+)\s*\(0x([0-9a-fA-F]+)\)", si[1].imm_text)
                        if m_sh:
                            k = int(m_sh.group(1))
                            max_k = 30 if n.ty == "i32" else 14
                            if 1 <= k <= max_k:
                                mul_val = 1 << k
                                mul_imm = f"{mul_val} ({hex(mul_val)})"
                                if fn.use_counts().get(si[1].uid, 0) == 1 and si[1] in b.nodes:
                                    si[1].imm_text = mul_imm
                                    n.op = "IMUL"
                                    n.tags.add("from_shl")
                                    _sink_before_first_use(b, [si[1], n], n.uid)
                                else:
                                    old_sh_uid = si[1].uid
                                    mc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=mul_imm)
                                    idx = b.nodes.index(n)
                                    b.nodes.insert(idx, mc)
                                    n.op = "IMUL"
                                    n.tags.add("from_shl")
                                    n.args = [n.args[0], mc.uid]
                                    _remove_if_dead(fn, [old_sh_uid])
                                    _sink_before_first_use(b, [mc, n], n.uid)
                                changed = True
                                nmap = fn.node_map()
                elif n.op == "EXTRACT" and len(n.args) == 2:
                    ci = nmap.get(n.args[1])
                    if ci and ci[1].op == "CONST":
                        cn = ci[1]
                        lane_idx = _parse_int_const(cn.imm_text)
                        n.op = "EXTRACT_0"
                        n.args = [n.args[0]]
                        if lane_idx is not None:
                            n.swizzle = [lane_idx]
                        _remove_if_dead(fn, [cn.uid])
                        nmap = fn.node_map()
                        if not simplify_swizzle_node(fn, b, n, nmap):
                            _sink_before_first_use(b, [n], n.uid)
                        elif n in b.nodes and n.op == "EXTRACT_0":
                            _sink_before_first_use(b, [n], n.uid)
                        changed = True
                        nmap = fn.node_map()
                elif n.op == "AND" and n.ty in ("i32", "i16") and len(n.args) == 2:
                    # Upstream transform_bitwise_and (0x1d73d90..0x1d73dc8):
                    # 1) AND(AND(x, c1), c2) -> AND(x, c1 & c2)
                    li_a, ci = nmap.get(n.args[0]), nmap.get(n.args[1])
                    if (
                        li_a and ci and li_a[1].op == "AND" and len(li_a[1].args) == 2
                        and ci[1].op == "CONST"
                    ):
                        c1_r = nmap.get(li_a[1].args[1])
                        if c1_r and c1_r[1].op == "CONST":
                            v1 = _parse_int_const(c1_r[1].imm_text)
                            v2 = _parse_int_const(ci[1].imm_text)
                            abits = _scalar_bits(n.ty) or 32
                            if v1 is not None and v2 is not None:
                                comb = (v1 & v2) & ((1 << abits) - 1)
                                old_uids = [li_a[1].uid, c1_r[1].uid, ci[1].uid]
                                new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=_format_int_const(comb, abits))
                                b.nodes.insert(b.nodes.index(n), new_c)
                                n.args = [li_a[1].args[0], new_c.uid]
                                _remove_if_dead(fn, old_uids)
                                _sink_before_first_use(b, [new_c, n], n.uid)
                                changed = True
                                nmap = fn.node_map()
                                continue
                    # 2) half-width mask -> TRUNC + ZEXT (i32 & 0xffff -> i16; i16 & 0xff -> i8).
                    if (
                        ci and ci[1].op == "CONST"
                        and (
                            (n.ty == "i32" and ci[1].imm_text == "65535 (0xffff)")
                            or (n.ty == "i16" and ci[1].imm_text == "255 (0xff)")
                        )
                    ):
                        cn = ci[1]
                        narrow_ty = "i16" if n.ty == "i32" else "i8"
                        idx = b.nodes.index(n)
                        tr = LIRNode(uid=fn.alloc_uid(), op="TRUNC", ty=narrow_ty, args=[n.args[0]])
                        n.op = "ZEXT"
                        n.args = [tr.uid]
                        b.nodes.insert(idx, tr)
                        _remove_if_dead(fn, [cn.uid])
                        _sink_before_first_use(b, [tr, n], n.uid)
                        changed = True
                        nmap = fn.node_map()
                elif n.op == "EXTRACT_0" and len(n.args) == 1:
                    if simplify_swizzle_node(fn, b, n, nmap):
                        if n in b.nodes and n.op in ("EXTRACT_0", "CONST"):
                            _sink_before_first_use(b, [n], n.uid)
                        changed = True
                        nmap = fn.node_map()
                elif (
                    n.op in ("op_38", "op_39")
                    and len(n.args) == 1
                    and "f2i_rnd:up" not in n.tags
                    and "f2i_rnd:down" not in n.tags
                ):
                    # cmpbe_optimize_node 0x1d70418..0x1d70504:
                    # FPTOSI/FPTOUI (rnd==2, RTZ) of FCEIL (op_152) -> rnd=0 (up),
                    # or FFLOOR (op_158) -> rnd=1 (down).
                    rnd_rec = nmap.get(n.args[0])
                    if rnd_rec and rnd_rec[1].op in ("op_152", "op_158") and len(rnd_rec[1].args) == 1:
                        old_rnd = rnd_rec[1].uid
                        n.tags.add("f2i_rnd:up" if rnd_rec[1].op == "op_152" else "f2i_rnd:down")
                        n.args = [rnd_rec[1].args[0]]
                        _remove_if_dead(fn, [old_rnd])
                        _sink_before_first_use(b, [n], n.uid)
                        changed = True
                        nmap = fn.node_map()
                elif transform_iminmax(fn, b, n, nmap):
                    changed = True
                    nmap = fn.node_map()
                elif n.op == "TRUNC" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op in ("ZEXT", "SEXT") and len(si[1].args) == 1:
                        inner = nmap.get(si[1].args[0])
                        if inner and inner[1].ty == n.ty:
                            old_w = si[1].uid
                            fn.replace_all_uses(n.uid, inner[1].uid)
                            fn.remove_node(n.uid)
                            _remove_if_dead(fn, [old_w])
                            changed = True
                            nmap = fn.node_map()
                elif n.op == "op_40" and (n.ty == "f16" or n.ty.endswith("f16")) and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op == "op_32" and len(si[1].args) == 1:
                        inner = nmap.get(si[1].args[0])
                        if inner and inner[1].ty == n.ty:
                            old_w = si[1].uid
                            fn.replace_all_uses(n.uid, inner[1].uid)
                            fn.remove_node(n.uid)
                            _remove_if_dead(fn, [old_w])
                            changed = True
                            nmap = fn.node_map()
                    elif n.ty == "v2f16" and si and si[1].op == "op_66" and si[1].ty == "v2f32" and len(si[1].args) == 2:
                        vc = si[1]
                        e0, e1 = nmap.get(vc.args[0]), nmap.get(vc.args[1])
                        def _is_f16_push_arg(rec):
                            if not rec:
                                return False
                            nd = rec[1]
                            if nd.op == "EXTRACT_0" and len(nd.args) == 1:
                                return True
                            if nd.op == "op_32" and len(nd.args) == 1 and nmap.get(nd.args[0]) and nmap[nd.args[0]][1].ty == "v2f16":
                                return True
                            if nd.op == "CONST" and nd.ty == "v2f32":
                                return True
                            return False
                        if _is_f16_push_arg(e0) and _is_f16_push_arg(e1):
                            idx = b.nodes.index(n)
                            inserted: list[LIRNode] = []
                            dead: list[int] = [vc.uid]
                            def _lower_push_arg(rec):
                                nd = rec[1]
                                if nd.op == "op_32":
                                    dead.append(nd.uid)
                                    return nd.args[0]
                                if nd.op == "CONST" and nd.ty == "v2f32":
                                    dead.append(nd.uid)
                                    lanes_u32 = list(nd.const_lanes) if (nd.const_lanes is not None and len(nd.const_lanes) == 2) else _parse_const_lane_bits(nd.imm_text, "v2f32")
                                    if lanes_u32 and len(lanes_u32) == 1:
                                        lanes_u32 = [lanes_u32[0], lanes_u32[0]]
                                    elif not lanes_u32:
                                        fv = parse_f32_const(nd.imm_text)
                                        u32 = struct.unpack("<I", struct.pack("<f", fv if fv is not None else 0.0))[0]
                                        lanes_u32 = [u32, u32]
                                    f16_lanes = []
                                    for u32 in lanes_u32[:2]:
                                        fv = struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]
                                        try:
                                            h16 = struct.unpack("<H", struct.pack("<e", fv))[0]
                                        except OverflowError:
                                            h16 = 0xFC00 if fv < 0 else 0x7C00
                                        f16_lanes.append(h16)
                                    packed = (f16_lanes[0] & 0xFFFF) | ((f16_lanes[1] & 0xFFFF) << 16)
                                    cn = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="v2f16", imm_text=f"{packed} ({hex(packed)})", const_lanes=f16_lanes)
                                    inserted.append(cn)
                                    return cn.uid
                                dead.append(nd.uid)
                                u = nd.args[0]
                                u_rec = nmap.get(u)
                                u_len = _vec_len(u_rec[1].ty) if u_rec else 1
                                u_f16_ty = "f16" if u_len == 1 else f"v{u_len}f16"
                                if u_rec and u_rec[1].op == "op_32" and len(u_rec[1].args) == 1 and nmap.get(u_rec[1].args[0]) and nmap[u_rec[1].args[0]][1].ty == u_f16_ty:
                                    dead.append(u_rec[1].uid)
                                    src_u = u_rec[1].args[0]
                                    if u_f16_ty == "v2f16" and (nd.swizzle is None or all(sv == -1 or sv == li for li, sv in enumerate(nd.swizzle))):
                                        return src_u
                                    ex = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v2f16", args=[src_u], swizzle=list(nd.swizzle) if nd.swizzle else None)
                                    inserted.append(ex)
                                    return ex.uid
                                cv = LIRNode(uid=fn.alloc_uid(), op="op_40", ty=u_f16_ty, args=[u])
                                ex = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v2f16", args=[cv.uid], swizzle=list(nd.swizzle) if nd.swizzle else None)
                                inserted.extend((cv, ex))
                                return ex.uid
                            rhs_u = _lower_push_arg(e1)
                            lhs_u = _lower_push_arg(e0)
                            n.op = "op_66"
                            n.args = [lhs_u, rhs_u]
                            if vc.combine_mask is not None:
                                n.combine_mask = list(vc.combine_mask)
                            for offset, node in enumerate(inserted):
                                b.nodes.insert(idx + offset, node)
                            _remove_if_dead(fn, dead)
                            changed = True
                            nmap = fn.node_map()
                elif n.op == "op_66" and len(n.args) >= 1:
                    vc_changed = False
                    if n.combine_mask is not None:
                        vc_changed = transform_vector_combine_upstream(fn, b, n, nmap)
                    elif len(n.args) == 2:
                        vc_changed = transform_vector_combine(fn, n, nmap)
                    if vc_changed:
                        changed = True
                        nmap = fn.node_map()
                elif n.op == "ST_BUF" and len(n.args) == 2:
                    vi = nmap.get(n.args[1])
                    if vi and vi[1].op == "BITCAST" and len(vi[1].args) == 1:
                        src_i = nmap.get(vi[1].args[0])
                        if src_i is not None:
                            bc = vi[1]
                            n.ty = src_i[1].ty
                            n.args[1] = src_i[1].uid
                            _remove_if_dead(fn, [bc.uid])
                            # Mirror cmpbe_create_store + cmpbep_node_replace cdep chain:
                            # new ST_BUF is appended to BB tail, then hoisted before the next
                            # same-BB memory/side-effecting cdep consumer (if any).
                            cur_pos = b.nodes.index(n)
                            _CDEP_MEM_OPS = {
                                "ST_BUF", "LD_BUF", "ST_ATTR", "ST_VAR", "ST_TILE",
                                "op_188", "op_189", "op_191", "op_192", "op_193", "op_194", "op_195", "op_196",
                                "op_197", "op_207", "op_208", "op_209", "op_210",
                                "op_216", "op_223", "op_231", "op_232",
                            }
                            next_cdep = next(
                                (x for x in b.nodes[cur_pos + 1:] if x.st != 2 and x.op in _CDEP_MEM_OPS),
                                None,
                            )
                            b.nodes.pop(cur_pos)
                            if next_cdep is not None:
                                b.nodes.insert(b.nodes.index(next_cdep), n)
                            else:
                                b.nodes.append(n)
                            if src_i[1].op == "op_66" and len(src_i[1].args) == 2:
                                e0i, e1i = nmap.get(src_i[1].args[0]), nmap.get(src_i[1].args[1])
                                if (
                                    e0i
                                    and e1i
                                    and e0i[0] is b
                                    and e1i[0] is b
                                    and e0i[1].op == "EXTRACT_0"
                                    and e1i[1].op == "EXTRACT_0"
                                ):
                                    i0, i1 = b.nodes.index(e0i[1]), b.nodes.index(e1i[1])
                                    if i1 == i0 + 1:
                                        b.nodes[i0], b.nodes[i1] = b.nodes[i1], b.nodes[i0]
                            changed = True
                            nmap = fn.node_map()

        if _sweep_dead_consts_and_symbols(fn):
            changed = True

    return changed


def are_equivalent_constants(
    a: LIRNode, b: LIRNode, reject_zero_fp: bool = False
) -> bool:
    """Compare two CONST LIR nodes lane-by-lane (are_equivalent_constants 0x1d7e860).

    For FP32 constants (base_type == 4): compares IEEE-754 float32 lanes where
    +0.0 == -0.0 and NaN == NaN; when reject_zero_fp is True, equal zero lanes
    return False. For all other types, compares raw integer lane payloads.
    """
    if a.op != "CONST" or b.op != "CONST" or a.ty != b.ty:
        return False
    a_vals = list(a.const_lanes) if a.const_lanes is not None else _parse_const_lane_bits(a.imm_text, a.ty)
    b_vals = list(b.const_lanes) if b.const_lanes is not None else _parse_const_lane_bits(b.imm_text, b.ty)
    if a_vals is None or b_vals is None:
        return False
    vlen = _vec_len(a.ty)
    if len(a_vals) == 1 and vlen > 1:
        a_vals = a_vals * vlen
    if len(b_vals) == 1 and vlen > 1:
        b_vals = b_vals * vlen
    if len(a_vals) != len(b_vals):
        return False
    is_f32 = a.ty == "f32" or a.ty.endswith("f32")
    if is_f32:
        for va, vb in zip(a_vals, b_vals):
            fa = struct.unpack("<f", struct.pack("<I", va & 0xFFFFFFFF))[0]
            fb = struct.unpack("<f", struct.pack("<I", vb & 0xFFFFFFFF))[0]
            if fa == fb:
                if reject_zero_fp and fa == 0.0:
                    return False
                continue
            if math.isnan(fa) and math.isnan(fb):
                continue
            return False
        return True
    return all(va == vb for va, vb in zip(a_vals, b_vals))
