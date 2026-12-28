"""Upstream-faithful vector swizzle & combine simplification (libGLES_mali.so).

Implements the exact `[node+0x90]` lane-tracked vector optimization subsystem:
  - `cmpbep_get_concrete_node_at_index` (0x1d9e030)
  - `optimize_swizzle_of_combine` (0x1d6e290)
  - `aggregate_child_and_swizzle` (0x1d7d500)
  - `transform_vector_combine` (0x1d71710)
"""
from __future__ import annotations

import re
import struct
from typing import Optional

from mali_r54p3_cmpbe.codec import format_f32_const, parse_f32_const
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRNode, PURE_OPS

_VEC_TY_RE = re.compile(r"^v(\d+)([fib])(\d+)$")
_SCALAR_TY_RE = re.compile(r"^([fib])(\d+)$")
_HEX_IMM_RE = re.compile(r"\(0x([0-9a-fA-F]+)\)")

_REMOVABLE_PURE_OPS = PURE_OPS | {"EXTRACT_0", "op_66", "UNDEF", "op_8", "op_15", "op_189", "op_48", "op_49", "op_32", "op_40", "op_33", "op_36", "op_38", "op_39", "op_44", "op_47", "op_126", "ICMP", "FCMP", "op_143", "op_144", "op_145", "op_147", "op_149", "op_150", "op_152", "op_158", "op_164", "op_166", "op_169", "op_173", "LD_BUF_BASE", "op_248"}


def _vec_len(ty: str) -> int:
    m = _VEC_TY_RE.match(ty)
    return int(m.group(1)) if m else 1


def _parse_ty(ty: str) -> Optional[tuple[int, str, int]]:
    mv = _VEC_TY_RE.match(ty)
    if mv:
        return int(mv.group(1)), mv.group(2), int(mv.group(3))
    ms = _SCALAR_TY_RE.match(ty)
    if ms:
        return 1, ms.group(1), int(ms.group(2))
    return None


def _parse_single_const_bits(imm_text: Optional[str], ty: str) -> Optional[int]:
    if not imm_text or "," in imm_text:
        return None
    m = _HEX_IMM_RE.search(imm_text)
    if m:
        p = _parse_ty(ty)
        bits = p[2] if p else 32
        return int(m.group(1), 16) & ((1 << bits) - 1)
    p = _parse_ty(ty)
    if p and p[1] == "f" and p[2] == 32:
        fv = parse_f32_const(imm_text)
        if fv is not None:
            return struct.unpack("<I", struct.pack("<f", fv))[0]
    return None


def get_const_lane_bits(node: LIRNode, lane: int) -> Optional[int]:
    """Return the raw unsigned bit pattern of `lane` in a CONST node."""
    if node.op != "CONST":
        return None
    if node.const_lanes is not None:
        if 0 <= lane < len(node.const_lanes):
            return node.const_lanes[lane]
        return 0
    return _parse_single_const_bits(node.imm_text, node.ty)


def format_const_for_type(bits: int, ty: str) -> str:
    """Format a lane-0 unsigned bit pattern matching libGLES_mali.so's CONST dumper."""
    p = _parse_ty(ty)
    if p is None:
        return f"{bits} ({hex(bits)})"
    _, kind, width = p
    mask = (1 << width) - 1
    u = bits & mask
    if kind == "f" and width == 32:
        fv = struct.unpack("<f", struct.pack("<I", u))[0]
        return format_f32_const(fv)
    return f"{u} ({hex(u)})"


def remove_dead_pure_tree(fn: LIRFunction, uids: list[int]) -> bool:
    """Recursively delete dead pure/swizzle/combine/undef nodes (0x1da5b40 + 0x1da6c60)."""
    removed = False
    work = list(uids)
    while work:
        uid = work.pop()
        nmap = fn.node_map()
        rec = nmap.get(uid)
        if rec is None:
            continue
        bb, node = rec
        if any(ob.cond_uid == uid for ob in fn.blocks):
            continue
        if bb.cond_uid is None and len(bb.succs) == 2 and bb.nodes and bb.nodes[-1].uid == uid and node.ty in ("b8", "b16", "b32"):
            continue
        if node.op not in _REMOVABLE_PURE_OPS:
            continue
        if fn.use_counts().get(uid, 0) == 0:
            children = list(node.args)
            fn.remove_node(uid)
            removed = True
            work.extend(children)
    return removed


_TEX_SAMPLE_OPS = frozenset({"op_191", "op_192", "op_193", "op_194", "op_195", "op_196"})


def seed_vector_payloads(fn: LIRFunction) -> None:
    """Idempotently infer `[node+0x90]` combine_mask/swizzle for unannotated SPIR2LIR nodes.

    Never overwrites payloads already attached by `mem2reg` or earlier passes.
    """
    nmap = fn.node_map()
    for b in fn.blocks:
        for n in b.nodes:
            # Texture sample ops (op_191..op_196) return v4* and SPIRV->LIR immediately wraps
            # them in an ordered prefix EXTRACT_0 ([0..out_lanes-1]) matching the SPIR-V result type.
            if n.op == "EXTRACT_0" and n.swizzle is None and len(n.args) == 1:
                srec = nmap.get(n.args[0])
                if srec is not None:
                    out_l, in_l = _vec_len(n.ty), _vec_len(srec[1].ty)
                    if srec[1].op in _TEX_SAMPLE_OPS:
                        if 1 <= out_l < in_l:
                            n.swizzle = list(range(out_l))
                        elif out_l == in_l and out_l > 1:
                            users = [u for blk in fn.blocks for u in blk.nodes if u.st != 2 and n.uid in u.args]
                            if users and all(
                                (u.op == "EXTRACT_0" and _vec_len(u.ty) == 1) or u.op == "op_66"
                                for u in users
                            ):
                                if len(users) == 1 and users[0].op == "EXTRACT_0" and _vec_len(users[0].ty) == 1:
                                    # Single scalar lane extracted from texture sample: unused lanes are undef (-1),
                                    # not an identity swizzle, so outer EXTRACT_0.f32 composes and sinks.
                                    u_lane = users[0].swizzle[0] if users[0].swizzle else 0
                                    sw = [-1] * out_l
                                    if 0 <= u_lane < out_l:
                                        sw[u_lane] = u_lane
                                    n.swizzle = sw
                                else:
                                    n.swizzle = list(range(out_l))
                    elif n.ty == "v3i16" and srec[1].ty == "v2i16":
                        # 2D texture ConstOffset (v2i16) padded to Valhall 3D offset (v3i16) reuses lane 0 in Z
                        n.swizzle = [0, 1, 0]
                    elif out_l == in_l and out_l > 1 and srec[1].ty == n.ty and srec[1].op in ("LD_BUF_BASE", "IADD"):
                        users = [u for blk in fn.blocks for u in blk.nodes if u.st != 2 and n.uid in u.args]
                        if not any(u.op == "op_66" and n.uid in u.args[1:] for u in users):
                            n.swizzle = list(range(out_l))
            if n.op != "op_66" or n.combine_mask is not None or not n.args:
                continue
            n_lanes = _vec_len(n.ty)
            if n_lanes <= 1:
                continue
            # Check if children partition [0..n_lanes-1] sequentially by source vector width
            widths: list[int] = []
            valid = True
            for arg_u in n.args:
                rec = nmap.get(arg_u)
                if rec is None:
                    valid = False
                    break
                cn = rec[1]
                if cn.op == "EXTRACT_0" and len(cn.args) == 1:
                    srec = nmap.get(cn.args[0])
                    if srec is None:
                        valid = False
                        break
                    sw = _vec_len(srec[1].ty)
                    if cn.swizzle is not None:
                        # Count active lanes if already annotated
                        active = sum(1 for x in cn.swizzle if x >= 0)
                        sw = active if active > 0 else sw
                    widths.append(sw)
                elif cn.op == "CONST" and len(n.args) == n_lanes:
                    widths.append(1)
                else:
                    valid = False
                    break
            if valid and sum(widths) == n_lanes:
                mask: list[int] = []
                off = 0
                for child_idx, (arg_u, w) in enumerate(zip(n.args, widths)):
                    cn = nmap[arg_u][1]
                    if cn.op == "EXTRACT_0" and cn.swizzle is None:
                        swz = [-1] * n_lanes
                        for k in range(w):
                            swz[off + k] = k
                        cn.swizzle = swz
                    mask.extend([child_idx] * w)
                    off += w
                n.combine_mask = mask
            elif len(n.args) == 2 and n.ty == "v3i16":
                r0, r1 = nmap.get(n.args[0]), nmap.get(n.args[1])
                if r0 and r1:
                    c0, c1 = r0[1], r1[1]
                    if (
                        c0.op == "EXTRACT_0" and len(c0.args) == 1 and c0.swizzle == [0, 1, 0]
                        and c1.op == "CONST" and c1.ty == "v3i16"
                    ):
                        n.combine_mask = [0, 0, 1]
            elif len(n.args) == 2 and n.ty == "v4f32":
                r0, r1 = nmap.get(n.args[0]), nmap.get(n.args[1])
                if r0 and r1:
                    c0, c1 = r0[1], r1[1]
                    if c0.op == "EXTRACT_0" and len(c0.args) == 1 and c1.ty == "v4f32":
                        s0 = nmap.get(c0.args[0])
                        if s0 is not None and s0[1].op == "op_183" and s0[1].ty == "v2f32":
                            # Cube-map coord combine: op_183.v2f32 -> EXTRACT_0.v4f32 -> op_66.v4f32
                            # Upstream has swizzle=[0,1,0,0] initially, so transform_vector_combine
                            # canonicalizes to [0,1,-1,-1] and sinks [EXTRACT_0, op_66] before op_192.
                            if c0.swizzle is None:
                                c0.swizzle = [0, 1, 0, 0]
                            n.combine_mask = [0, 0, 1, 1]
            if n.combine_mask is None and len(n.args) == 2:
                r0, r1 = nmap.get(n.args[0]), nmap.get(n.args[1])
                if r0 and r1:
                    c0, c1 = r0[1], r1[1]
                    if (
                        c0.op == "EXTRACT_0" and c0.swizzle is not None
                        and len(c0.swizzle) == n_lanes
                        and any(x >= 0 for x in c0.swizzle) and any(x < 0 for x in c0.swizzle)
                        and c1.ty == n.ty
                    ):
                        n.combine_mask = [0 if x >= 0 else 1 for x in c0.swizzle]
                    elif (
                        c1.op == "EXTRACT_0" and c1.swizzle is not None
                        and len(c1.swizzle) == n_lanes
                        and any(x >= 0 for x in c1.swizzle) and any(x < 0 for x in c1.swizzle)
                        and c0.ty == n.ty
                    ):
                        n.combine_mask = [1 if x >= 0 else 0 for x in c1.swizzle]


def cmpbep_get_concrete_node_at_index(
    node: LIRNode,
    lane_idx: int,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    *,
    stop_at_non_combine: bool = False,
) -> tuple[Optional[LIRNode], int, bool]:
    """Mirror `cmpbep_get_concrete_node_at_index` (0x1d9e030).

    Returns `(concrete_node, concrete_lane, exact)` where `exact=False` indicates
    an unannotated `op_66` or `EXTRACT_0` was encountered so callers must bail
    rather than guess. `concrete_node=None` with `exact=True` means `UNDEF`.
    """
    cur = node
    lane = lane_idx
    seen: set[int] = set()
    while True:
        if cur.uid in seen:
            return cur, lane, False
        seen.add(cur.uid)
        if cur.op == "op_66":
            if cur.combine_mask is None or not (0 <= lane < len(cur.combine_mask)):
                return cur, lane, False
            cidx = cur.combine_mask[lane]
            if cidx == 0x7F:
                return None, 0, True
            if not (0 <= cidx < len(cur.args)):
                return cur, lane, False
            crec = nmap.get(cur.args[cidx])
            if crec is None:
                return cur, lane, False
            cur = crec[1]
            continue
        if stop_at_non_combine:
            return cur, lane, True
        if cur.op == "EXTRACT_0":
            if cur.swizzle is None or not (0 <= lane < len(cur.swizzle)):
                return cur, lane, False
            in_lane = cur.swizzle[lane]
            if in_lane < 0:
                return None, 0, True
            if not cur.args:
                return cur, lane, False
            srec = nmap.get(cur.args[0])
            if srec is None:
                return cur, lane, False
            lane = in_lane
            cur = srec[1]
            continue
        return cur, lane, True


def _fold_swizzle_of_const(fn: LIRFunction, n: LIRNode, cn: LIRNode) -> bool:
    """Fold `EXTRACT_0(CONST)` using exact lane bits when `swizzle` is known."""
    out_lanes = _vec_len(n.ty)
    if n.swizzle is not None and len(n.swizzle) == out_lanes:
        lanes: list[int] = []
        first_valid_bits: Optional[int] = None
        for in_l in n.swizzle:
            if in_l < 0:
                lanes.append(0)
            else:
                b = get_const_lane_bits(cn, in_l)
                if b is None:
                    return False
                lanes.append(b)
                if first_valid_bits is None:
                    first_valid_bits = b
        if first_valid_bits is not None:
            lanes = [first_valid_bits if in_l < 0 else b for in_l, b in zip(n.swizzle, lanes)]
        disp_bits = lanes[0]
        n.op = "CONST"
        n.args = []
        n.swizzle = None
        n.combine_mask = None
        n.const_lanes = lanes if out_lanes > 1 else None
        n.imm_text = format_const_for_type(disp_bits, n.ty)
        remove_dead_pure_tree(fn, [cn.uid])
        return True
    # Legacy fallback for unannotated vector splat `EXTRACT_0.vN(CONST)`
    if n.ty.startswith("v") and cn.imm_text:
        n.op, n.args, n.imm_text = "CONST", [], cn.imm_text
        n.swizzle = None
        remove_dead_pure_tree(fn, [cn.uid])
        return True
    return False


def _is_identity_swizzle(n: LIRNode, src: LIRNode) -> bool:
    if src.ty != n.ty:
        return False
    out_lanes = _vec_len(n.ty)
    if out_lanes == 1:
        return n.swizzle is None or n.swizzle == [0]
    if n.swizzle is None or len(n.swizzle) != out_lanes:
        return False
    return all(n.swizzle[i] == i for i in range(out_lanes))


def optimize_swizzle_of_combine(
    fn: LIRFunction,
    b: LIRBlock,
    n: LIRNode,
    vc: LIRNode,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
) -> bool:
    """Mirror `optimize_swizzle_of_combine` (0x1d6e290)."""
    if n.swizzle is None or vc.combine_mask is None:
        return False
    valid_in = [l for l in n.swizzle if l >= 0]
    if not valid_in:
        return False
    if any(l >= len(vc.combine_mask) for l in valid_in):
        return False
    first_cidx = vc.combine_mask[valid_in[0]]
    if any(vc.combine_mask[l] != first_cidx for l in valid_in):
        return False
    if first_cidx == 0x7F:
        old_vc_uid = vc.uid
        n.op, n.args, n.swizzle, n.imm_text = "UNDEF", [], None, None
        remove_dead_pure_tree(fn, [old_vc_uid])
        return True
    if not (0 <= first_cidx < len(vc.args)):
        return False
    target_uid = vc.args[first_cidx]
    old_vc_uid = vc.uid
    n.args = [target_uid]
    # Recursively simplify the redirected swizzle (mirrors cmpbe_simplify_node at 0x1d6e498)
    nmap2 = fn.node_map()
    simplify_swizzle_node(fn, b, n, nmap2)
    remove_dead_pure_tree(fn, [old_vc_uid])
    return True


def simplify_swizzle_node(
    fn: LIRFunction,
    b: LIRBlock,
    n: LIRNode,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
) -> bool:
    """Simplify an `EXTRACT_0` node: CONST fold, identity elision, swizzle composition, combine bypass."""
    if n.op != "EXTRACT_0" or len(n.args) != 1 or n not in b.nodes:
        return False
    changed = False
    while n.op == "EXTRACT_0" and len(n.args) == 1 and n in b.nodes:
        si = nmap.get(n.args[0])
        if si is None:
            break
        src = si[1]
        if src.op == "CONST":
            if _fold_swizzle_of_const(fn, n, src):
                changed = True
            break
        if _is_identity_swizzle(n, src):
            fn.replace_all_uses(n.uid, src.uid)
            fn.remove_node(n.uid)
            changed = True
            break
        if src.op == "EXTRACT_0" and len(src.args) == 1:
            inner = src
            src_uid = inner.args[0]
            if (
                n.swizzle is None
                and _vec_len(n.ty) == 1
                and inner.swizzle is not None
                and len(inner.swizzle) > 1
                and "spv_tex_swiz" in inner.tags
            ):
                _sib_exts = sorted(
                    [
                        _u for _blk in fn.blocks for _u in _blk.nodes
                        if _u.st != 2 and _u.op == "EXTRACT_0" and _vec_len(_u.ty) == 1
                        and _u.args and _u.args[0] == inner.uid and _u.swizzle is None
                    ],
                    key=lambda _x: _x.uid,
                )
                if 1 <= len(_sib_exts) <= len(inner.swizzle):
                    for _si, _su in enumerate(_sib_exts):
                        _su.swizzle = [_si]
            if n.swizzle is not None and inner.swizzle is not None:
                composed = [
                    inner.swizzle[l] if 0 <= l < len(inner.swizzle) else -1
                    for l in n.swizzle
                ]
                n.swizzle = composed
                if "spv_tex_swiz" in inner.tags:
                    n.tags.add("spv_tex_swiz")
            elif n.swizzle is None:
                # Preserve inner swizzle only if output width matches
                if inner.swizzle is not None and len(inner.swizzle) == _vec_len(n.ty):
                    n.swizzle = list(inner.swizzle)
            n.args = [src_uid]
            remove_dead_pure_tree(fn, [inner.uid])
            changed = True
            nmap = fn.node_map()
            continue
        if src.op == "op_66" and len(src.args) >= 1:
            if n.swizzle is not None and src.combine_mask is not None:
                if optimize_swizzle_of_combine(fn, b, n, src, nmap):
                    changed = True
                    nmap = fn.node_map()
                    continue
            elif len(src.args) == 1 or (
                len(src.args) == 2 and nmap.get(src.args[1]) is not None and nmap[src.args[1]][1].op == "UNDEF"
            ):
                # Legacy fallback when unannotated: only safe for single-arg or (val, UNDEF) op_66
                first_lane = nmap.get(src.args[0])
                if first_lane and first_lane[1].op == "EXTRACT_0" and len(first_lane[1].args) == 1:
                    src_info = nmap.get(first_lane[1].args[0])
                    if src_info and src_info[1].ty == n.ty:
                        fn.replace_all_uses(n.uid, src_info[1].uid)
                        fn.remove_node(n.uid)
                        remove_dead_pure_tree(fn, [src.uid, first_lane[1].uid, *src.args[1:]])
                        changed = True
            break
        break
    return changed


def _swizzle_matches_combine_lanes(
    cnode: LIRNode,
    cswz: list[int],
    new_mask: list[int],
    entry_idx: int,
    n_lanes: int,
) -> bool:
    """Mirror `cmpbep_create_swizzle_from_combiner` + `cmpbep_swizzles_are_equal` (0x1d7d648)."""
    if _vec_len(cnode.ty) != n_lanes:
        return False
    for i in range(n_lanes):
        if new_mask[i] == entry_idx and cswz[i] != i:
            return False
    return True


def transform_vector_combine_upstream(
    fn: LIRFunction,
    b: LIRBlock,
    n: LIRNode,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
) -> bool:
    """Mirror `transform_vector_combine` (0x1d71710) + `aggregate_child_and_swizzle` (0x1d7d500)."""
    if n.op != "op_66" or n.combine_mask is None:
        return False
    n_lanes = _vec_len(n.ty)
    if n_lanes <= 1 or len(n.combine_mask) != n_lanes:
        return False

    # Step 1 (0x1d71744..0x1d71848): if all active lanes come from a single identical child, return it
    active_children = [n.args[cidx] for cidx in n.combine_mask if cidx != 0x7F and 0 <= cidx < len(n.args)]
    if active_children and all(u == active_children[0] for u in active_children) and len(active_children) == n_lanes:
        single_uid = active_children[0]
        old_args = [u for u in n.args if u != single_uid]
        fn.replace_all_uses(n.uid, single_uid)
        fn.remove_node(n.uid)
        remove_dead_pure_tree(fn, old_args)
        return True

    # Step 2 (0x1d7184c..0x1d71b1c): resolve concrete node & source lane for each output lane
    entries: list[list] = []  # [concrete_node (or None for UNDEF), swizzle_list]
    new_mask: list[int] = [0x7F] * n_lanes
    const_entry_indices: list[int] = []
    undef_node: Optional[LIRNode] = None

    # Track narrowing conversion (0x1d9e084 + 0x1d7d534) peeled through EXTRACT_0 per entry
    entry_convs: dict[int, LIRNode] = {}
    _NARROW_CONV_OPS = frozenset({"op_40", "TRUNC", "op_43"})
    for lane in range(n_lanes):
        cnode, clane, exact = cmpbep_get_concrete_node_at_index(n, lane, nmap)
        if not exact:
            return False
        peeled_conv: Optional[LIRNode] = None
        if (
            cnode is not None
            and cnode.op in _NARROW_CONV_OPS
            and len(cnode.args) == 1
        ):
            inner_rec = nmap.get(cnode.args[0])
            if inner_rec is not None and inner_rec[1].op == "EXTRACT_0" and inner_rec[1].swizzle is not None:
                in_swz = inner_rec[1].swizzle
                if 0 <= clane < len(in_swz) and in_swz[clane] >= 0 and inner_rec[1].args:
                    root_rec = nmap.get(inner_rec[1].args[0])
                    if root_rec is not None:
                        c_ty = _parse_ty(cnode.ty)
                        r_ty = _parse_ty(root_rec[1].ty)
                        if c_ty and r_ty and c_ty[2] < r_ty[2]:
                            peeled_conv = cnode
                            cnode = root_rec[1]
                            clane = in_swz[clane]
        if cnode is None:
            # Find or create a single UNDEF entry
            found = next((idx for idx, e in enumerate(entries) if e[0] is None), None)
            if found is None:
                found = len(entries)
                entries.append([None, [-1] * n_lanes])
            new_mask[lane] = found
            entries[found][1][lane] = 0
            continue
        def _same_conv(idx: int, pc: Optional[LIRNode]) -> bool:
            ec = entry_convs.get(idx)
            if ec is None and pc is None:
                return True
            if ec is None or pc is None:
                return False
            return ec.op == pc.op and _parse_ty(ec.ty)[1:] == _parse_ty(pc.ty)[1:]
        found = next(
            (
                idx for idx, e in enumerate(entries)
                if e[0] is not None and _same_conv(idx, peeled_conv) and (
                    e[0].uid == cnode.uid
                    or (e[0].op == "BITCAST" and cnode.op == "BITCAST" and e[0].ty == cnode.ty and e[0].args == cnode.args)
                )
            ),
            None,
        )
        if found is None:
            found = len(entries)
            entries.append([cnode, [-1] * n_lanes])
            if peeled_conv is not None:
                entry_convs[found] = peeled_conv
            if cnode.op == "CONST":
                const_entry_indices.append(found)
        new_mask[lane] = found
        entries[found][1][lane] = clane

    # Step 3 (0x1d71b1c..0x1d7215c): merge CONST entries when >= 2 CONSTs or all lanes are CONST
    all_const = bool(entries) and all(e[0] is not None and e[0].op == "CONST" for e in entries)
    if len(const_entry_indices) >= 2 or (all_const and len(const_entry_indices) == 1):
        merged_bits = [0] * n_lanes
        first_c_lane_val: Optional[int] = None
        ok_merge = True
        for lane in range(n_lanes):
            eidx = new_mask[lane]
            if eidx != 0x7F and entries[eidx][0] is not None and entries[eidx][0].op == "CONST":
                src_l = entries[eidx][1][lane]
                bits = get_const_lane_bits(entries[eidx][0], src_l)
                if bits is None:
                    ok_merge = False
                    break
                merged_bits[lane] = bits
                if first_c_lane_val is None:
                    first_c_lane_val = bits
        if ok_merge:
            if not all_const and first_c_lane_val is not None:
                _used_c = {
                    lane for lane in range(n_lanes)
                    if new_mask[lane] != 0x7F and entries[new_mask[lane]][0] is not None and entries[new_mask[lane]][0].op == "CONST"
                }
                for _li in range(len(merged_bits)):
                    if _li not in _used_c:
                        merged_bits[_li] = first_c_lane_val
            disp_bits = merged_bits[0]
            if all_const:
                old_args = list(n.args)
                n.op = "CONST"
                n.args = []
                n.combine_mask = None
                n.swizzle = None
                n.const_lanes = merged_bits
                dp_ty = _parse_ty(n.ty)
                if dp_ty and dp_ty[0] > 1 and dp_ty[1] == "i" and dp_ty[0] * dp_ty[2] <= 64:
                    dmask = (1 << dp_ty[2]) - 1
                    packed = sum((v & dmask) << (i * dp_ty[2]) for i, v in enumerate(merged_bits))
                    n.imm_text = f"{packed} ({hex(packed)})"
                else:
                    n.imm_text = format_const_for_type(disp_bits, n.ty)
                remove_dead_pure_tree(fn, old_args)
                # Mirror cmpbe_create_const + cmpbep_node_replace: new CONST sits at BB tail
                # unless hoisted immediately before its first same-BB non-PHI consumer.
                if n in b.nodes:
                    b.nodes.remove(n)
                    use_i = next(
                        (idx for idx, x in enumerate(b.nodes) if x.st != 2 and x.op not in ("PHI", "op_258") and n.uid in x.args),
                        None,
                    )
                    if use_i is not None:
                        b.nodes.insert(use_i, n)
                    else:
                        b.nodes.append(n)
                return True
            # Collapse all CONST entries into the first CONST entry index
            keep_idx = const_entry_indices[0]
            merged_const = LIRNode(
                uid=fn.alloc_uid(),
                op="CONST",
                ty=n.ty,
                imm_text=format_const_for_type(disp_bits, n.ty),
                const_lanes=merged_bits,
            )
            drop_set = set(const_entry_indices[1:])
            new_entries: list[list] = []
            idx_remap: dict[int, int] = {}
            for old_idx, ent in enumerate(entries):
                if old_idx in drop_set:
                    idx_remap[old_idx] = idx_remap[keep_idx]
                    continue
                new_i = len(new_entries)
                idx_remap[old_idx] = new_i
                if old_idx == keep_idx:
                    new_entries.append([merged_const, [-1] * n_lanes])
                else:
                    new_entries.append(ent)
            for lane in range(n_lanes):
                old_e = new_mask[lane]
                if old_e != 0x7F:
                    mapped = idx_remap[old_e]
                    new_mask[lane] = mapped
                    if mapped == idx_remap[keep_idx]:
                        new_entries[mapped][1][lane] = lane
            entries = new_entries

    # Check if the combine is already minimal and unchanged
    old_args = list(n.args)
    old_mask = list(n.combine_mask)



    # Skip rebuilding if `n` already has exact 1:1 canonical children (avoids infinite re-emission)
    already_canonical = (
        not entry_convs
        and len(entries) == len(old_args)
        and new_mask == old_mask
        and all(
            (e[0] is not None and e[0].uid in nmap)
            for e in entries
        )
    )
    if already_canonical:
        for eidx, (cnode, cswz) in enumerate(entries):
            cur_u = old_args[eidx]
            cur_n = nmap[cur_u][1] if cur_u in nmap else None
            if cur_n is None:
                already_canonical = False
                break
            if _swizzle_matches_combine_lanes(cnode, cswz, new_mask, eidx, n_lanes):
                if cur_u != cnode.uid:
                    already_canonical = False
                    break
            else:
                if not (
                    cur_n.op == "EXTRACT_0"
                    and len(cur_n.args) == 1
                    and cur_n.args[0] == cnode.uid
                    and cur_n.swizzle == cswz
                ):
                    already_canonical = False
                    break
    if already_canonical:
        return False

    # Build aggregated children via `aggregate_child_and_swizzle` (0x1d7d500)
    new_children: list[int] = []
    created_nodes: list[LIRNode] = []
    for eidx, (cnode, cswz) in enumerate(entries):
        if cnode is None:
            # Reuse existing UNDEF child if present, else create one
            existing_undef = next(
                (nmap[u][1] for u in old_args if u in nmap and nmap[u][1].op == "UNDEF"),
                None,
            )
            if existing_undef is not None:
                new_children.append(existing_undef.uid)
            else:
                if undef_node is None:
                    undef_node = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty=n.ty)
                    created_nodes.append(undef_node)
                new_children.append(undef_node.uid)
            continue

        # If an existing old_arg is already an exact matching EXTRACT_0 of cnode (with
        # identical swizzle and no convert sinking needed), reuse it in place rather than
        # recreating it after newly merged swizzles.
        existing_swz = next(
            (
                nmap[u][1]
                for u in old_args
                if u in nmap
                and nmap[u][1].op == "EXTRACT_0"
                and nmap[u][1].ty == n.ty
                and len(nmap[u][1].args) == 1
                and nmap[u][1].args[0] == cnode.uid
                and nmap[u][1].swizzle == cswz
            ),
            None,
        )
        # Note: aggregate_child_and_swizzle (0x1d7d500) always rebuilds peeled scalar converts
        # (op_48/op_49/BITCAST) + EXTRACT_0 at the BB tail; cmpbep_node_replace -> list_move_up_before
        # (0x1d9dae0) then hoists newly created children in reverse-arg order before the earliest
        # same-BB non-PHI consumer of `n`.

        # If cnode was freshly created (merged CONST), insert it into block
        if cnode.uid not in nmap:
            created_nodes.append(cnode)

        # Mirror aggregate_child_and_swizzle (0x1d7d534..0x1d7d710):
        # transform_vector_combine peels scalar converts (BITCAST 0x1f and type-convert
        # bitmask 0x3ffc000000000 = op_38..op_49, notably op_48 SITOFP / op_49 UITOFP)
        # and aggregate_child_and_swizzle rebuilds them immediately before EXTRACT_0.
        emit_src = cnode
        peeled_c = entry_convs.get(eidx)
        if peeled_c is not None:
            # Mirror aggregate_child_and_swizzle (0x1d7d548..0x1d7d5ec):
            # narrowing conv(EXTRACT_0(root_src)) -> conv.<vSrcLen><conv_elem>(root_src) + EXTRACT_0.<n.ty>
            r_ty = _parse_ty(cnode.ty)
            c_ty = _parse_ty(peeled_c.ty)
            if r_ty and c_ty:
                vec_conv_ty = f"{c_ty[1]}{c_ty[2]}" if r_ty[0] == 1 else f"v{r_ty[0]}{c_ty[1]}{c_ty[2]}"
                vec_conv = LIRNode(
                    uid=fn.alloc_uid(),
                    op=peeled_c.op,
                    ty=vec_conv_ty,
                    args=[cnode.uid],
                    tags=set(peeled_c.tags),
                )
                created_nodes.append(vec_conv)
                emit_src = vec_conv
                old_args.append(peeled_c.uid)
        elif (
            cnode.op in ("BITCAST", "op_38", "op_39", "op_40", "op_48", "op_49")
            and len(cnode.args) == 1
            and not cnode.ty.startswith("v")
            and cnode.uid in nmap
            and (cnode.op == "BITCAST" or nmap[cnode.uid][0] is b or fn.use_counts().get(cnode.uid, 0) == 1)
        ):
            rebuilt_conv = LIRNode(
                uid=fn.alloc_uid(),
                op=cnode.op,
                ty=cnode.ty,
                args=[cnode.args[0]],
                tags=set(cnode.tags),
            )
            created_nodes.append(rebuilt_conv)
            emit_src = rebuilt_conv
            old_args.append(cnode.uid)

        if _swizzle_matches_combine_lanes(emit_src, cswz, new_mask, eidx, n_lanes):
            new_children.append(emit_src.uid)
            continue

        swz_node = LIRNode(
            uid=fn.alloc_uid(),
            op="EXTRACT_0",
            ty=n.ty,
            args=[emit_src.uid],
            swizzle=list(cswz),
        )
        created_nodes.append(swz_node)
        new_children.append(swz_node.uid)

    if new_children == old_args and new_mask == old_mask and not created_nodes:
        return False

    # Mirror transform_vector_combine (0x1d7295c..0x1d72a4c) + cmpbep_node_replace (0x1da58e0)
    # -> list_move_up_before (0x1d9dae0): new children are built at BB tail in forward order,
    # then when `n` has a same-BB non-PHI consumer, list_move_up_before hoists `n`'s newly
    # created children in reversed(new_children) order before `n` (hoisting each child's own
    # newly created operands, e.g. rebuilt op_48/op_49/BITCAST, immediately before that child).
    ordered_created: list[LIRNode] = []
    if created_nodes:
        has_same_bb_consumer = any(
            cand.st != 2 and cand.op not in ("PHI", "op_258") and n.uid in cand.args
            for cand in b.nodes
        )
        if has_same_bb_consumer and len(new_children) > 1:
            created_by_uid = {cn.uid: cn for cn in created_nodes}
            placed: set[int] = set()
            def _emit_hoisted(u: int) -> None:
                cn = created_by_uid.get(u)
                if cn is None or u in placed:
                    return
                placed.add(u)
                for a in reversed(cn.args):
                    _emit_hoisted(a)
                ordered_created.append(cn)
            for cu in reversed(new_children):
                _emit_hoisted(cu)
            for cn in created_nodes:
                if cn.uid not in placed:
                    ordered_created.append(cn)
        else:
            ordered_created = list(created_nodes)
        pos = b.nodes.index(n)
        for off, cn in enumerate(ordered_created):
            b.nodes.insert(pos + off, cn)

    if len(new_children) == 1:
        single_uid = new_children[0]
        fn.replace_all_uses(n.uid, single_uid)
        fn.remove_node(n.uid)
        remove_dead_pure_tree(fn, [u for u in old_args if u != single_uid])
        if ordered_created:
            group = [cn for cn in ordered_created if cn in b.nodes]
            if group:
                gset = {g.uid for g in group}
                rest = [x for x in b.nodes if x.uid not in gset]
                first_use_idx = next(
                    (idx for idx, x in enumerate(rest) if x.st != 2 and x.op != "PHI" and single_uid in x.args),
                    None,
                )
                if first_use_idx is None:
                    b.nodes = rest + group
                else:
                    b.nodes = rest[:first_use_idx] + group + rest[first_use_idx:]
        return True

    n.args = new_children
    n.combine_mask = new_mask
    removed_old = [u for u in old_args if u not in new_children]
    if removed_old:
        remove_dead_pure_tree(fn, removed_old)
    # Place [created_nodes..., n] per cmpbep_node_replace (0x1da58e0):
    # sink newly built combine + its extracts immediately before `n`'s first same-BB non-PHI user
    # (or to BB tail if `n` has no same-BB non-PHI user).
    group = [cn for cn in ordered_created if cn in b.nodes] + ([n] if n in b.nodes else [])
    gset = {g.uid for g in group}
    rest = [x for x in b.nodes if x.uid not in gset]
    first_use_idx = next(
        (idx for idx, x in enumerate(rest) if x.st != 2 and x.op != "PHI" and n.uid in x.args),
        None,
    )
    if first_use_idx is None:
        b.nodes = rest + group
    else:
        b.nodes = rest[:first_use_idx] + group + rest[first_use_idx:]
    return True


def _parse_const_lane_bits(imm_text: Optional[str], ty: str) -> Optional[list[int]]:
    if not imm_text:
        return None
    parts = [s.strip() for s in imm_text.split(",")]
    out: list[int] = []
    for part in parts:
        v = _parse_single_const_bits(part, ty)
        if v is None:
            return None
        out.append(v)
    return out


def _format_const_lanes(kind: str, bits: int, vals: list[int], *, multi_lane: bool = False) -> str:
    if not multi_lane or (len(set(vals)) == 1 and kind == "f" and bits == 32):
        v0 = vals[0] if vals else 0
        if kind == "f" and bits == 32:
            fv = struct.unpack("<f", struct.pack("<I", v0 & 0xFFFFFFFF))[0]
            return format_f32_const(fv)
        return f"{v0} ({hex(v0)})"
    parts: list[str] = []
    for v in vals:
        if kind == "f" and bits == 32:
            fv = struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]
            parts.append(format_f32_const(fv))
        else:
            parts.append(f"{v} ({hex(v)})")
    return ", ".join(parts)


def cmpbep_constant_fold_vector_combine(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Fold VECTOR_COMBINE (op_66) when all inputs are CONST (0x1d52340)."""
    if n.op != "op_66" or not n.args or not n.combine_mask:
        return False
    p = _parse_ty(n.ty)
    if not p or p[0] <= 1:
        return False
    vlen, kind, bits = p
    if len(n.combine_mask) < vlen:
        return False
    lane_vals: list[int] = []
    any_multi = False
    for lane in range(vlen):
        cidx = n.combine_mask[lane]
        if cidx < 0 or cidx >= len(n.args):
            return False
        rec = nmap.get(n.args[cidx])
        if rec is None or rec[1].op != "CONST":
            return False
        if rec[1].imm_text and "," in rec[1].imm_text:
            any_multi = True
        words = list(rec[1].const_lanes) if rec[1].const_lanes is not None else _parse_const_lane_bits(rec[1].imm_text, rec[1].ty)
        if not words:
            return False
        lane_vals.append(words[lane] if lane < len(words) else words[0])
    old_args = list(n.args)
    n.op = "CONST"
    n.args = []
    n.combine_mask = None
    n.const_lanes = lane_vals
    n.imm_text = _format_const_lanes(kind, bits, lane_vals, multi_lane=any_multi)
    remove_dead_pure_tree(fn, old_args)
    if n in b.nodes:
        b.nodes.remove(n)
        use_i = next(
            (idx for idx, x in enumerate(b.nodes) if x.st != 2 and x.op not in ("PHI", "op_258") and n.uid in x.args),
            None,
        )
        if use_i is not None:
            b.nodes.insert(use_i, n)
        else:
            b.nodes.append(n)
    return True


def optimize_swizzle_of_phi(fn: LIRFunction, b: LIRBlock, n: LIRNode, nmap: dict) -> bool:
    """Push 8/16-bit non-splat, non-identity swizzle into a single-use PHI (0x1d6e600)."""
    if n.op != "EXTRACT_0" or len(n.args) != 1 or not n.swizzle:
        return False
    p = _parse_ty(n.ty)
    if not p or p[0] <= 1 or p[2] == 32:
        return False
    if len(set(n.swizzle)) == 1:
        return False
    if n.swizzle == list(range(len(n.swizzle))):
        return False
    phi_r = nmap.get(n.args[0])
    if not phi_r or phi_r[1].op != "PHI" or phi_r[1].ty != n.ty:
        return False
    phi_bb, phi_n = phi_r
    uc = fn.use_counts()
    if uc.get(phi_n.uid, 0) != 1:
        return False
    for a in phi_n.args:
        ar = nmap.get(a)
        if not ar or ar[1].op not in ("CONST", "EXTRACT_0", "op_66") or uc.get(a, 0) != 1:
            return False
    new_phi_args: list[int] = []
    for a in phi_n.args:
        abb, an = nmap[a]
        sw = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=n.ty, args=[an.uid], swizzle=list(n.swizzle))
        abb.nodes.append(sw)
        new_phi_args.append(sw.uid)
    new_phi_preds = list(phi_n.phi_preds) if phi_n.phi_preds is not None else None
    new_phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=n.ty, args=new_phi_args, phi_preds=new_phi_preds)
    phi_bb.nodes.insert(phi_bb.nodes.index(phi_n), new_phi)
    fn.replace_all_uses(n.uid, new_phi.uid)
    fn.remove_node(n.uid)
    fn.remove_node(phi_n.uid)
    return True
