"""Stage 6-8 Precision, Metadata, Robustness & Variant policy passes."""
from __future__ import annotations

from typing import Callable

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule, LIRNode


def _f32_const_to_exact_f16_bits(imm_text: str | None) -> int | None:
    """Return IEEE-754 f16 bit pattern if f32 constant round-trips identically through f16."""
    import math
    import struct
    from mali_r54p3_cmpbe.codec import parse_f32_const

    fv = parse_f32_const(imm_text)
    if fv is None or not math.isfinite(fv):
        return None
    try:
        raw_h = struct.pack("<e", fv)
    except OverflowError:
        return None
    rt = struct.unpack("<e", raw_h)[0]
    if struct.pack("<f", rt) != struct.pack("<f", fv):
        return None
    return struct.unpack("<H", raw_h)[0]


def remove_truncation_extension(fn, node: LIRNode, nmap: dict) -> LIRNode | None:
    """Strip widening casts or narrow f16-exact f32 constants (remove_truncation_extension 0x1d6d5e0)."""
    # Strip FPEXT (op_32) or round-to-nearest FPTRUNC (op_40) chains (0x1d6db78..0x1d6dbc4)
    if node.op == "op_32" and len(node.args) == 1:
        cur = node
        while cur.op == "op_32" and len(cur.args) == 1:
            rec = nmap.get(cur.args[0])
            if rec is None:
                break
            cur = rec[1]
        return cur if cur is not node else None
    # Narrow f32 CONST if f32 -> f16 -> f32 round-trip is exact (0x1d6dab4..0x1d6db74)
    if node.op == "CONST" and node.ty == "f32" and node.imm_text and "," not in node.imm_text:
        h_bits = _f32_const_to_exact_f16_bits(node.imm_text)
        if h_bits is not None:
            rec = nmap.get(node.uid)
            if rec is not None:
                prod_bb = rec[0]
                narrow = LIRNode(
                    uid=fn.alloc_uid(),
                    op="CONST",
                    ty="f16",
                    imm_text=f"{h_bits} ({hex(h_bits)})",
                    const_lanes=[h_bits],
                )
                prod_bb.nodes.append(narrow)
                return narrow
    return None



def _f32_imm_to_f16_imm(imm_text: str) -> Optional[str]:
    """Convert a CONST.f32 immediate string to CONST.f16 immediate string."""
    import re
    import struct
    m = re.search(r"\(0x([0-9a-fA-F]+)\)", imm_text)
    if not m:
        return None
    bits32 = int(m.group(1), 16)
    fval = struct.unpack("<f", struct.pack("<I", bits32))[0]
    try:
        bits16 = struct.unpack("<H", struct.pack("<e", fval))[0]
    except OverflowError:
        bits16 = 0xFC00 if (bits32 & 0x80000000) else 0x7C00
    return f"{bits16} (0x{bits16:x})"


def _is_free_to_truncate_f32(nd: LIRNode) -> bool:
    """Mirrors sym.is_free_to_truncate (0x1d70278): CONST.f32 or FPEXT (op_32) from f16."""
    return (nd.op == "CONST" and nd.ty == "f32") or (nd.op == "op_32" and nd.ty == "f32" and len(nd.args) == 1)


def _simplify_fptrunc_select(
    fn: LIRFunction,
    b: LIRBlock,
    n: LIRNode,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
) -> bool:
    """Push op_40.f16 through op_166.f32(a, b, cond) when arms are free to truncate (0x1d70278)."""
    if n.ty != "f16" or len(n.args) != 1:
        return False
    srec = nmap.get(n.args[0])
    if srec is None:
        return False
    sel = srec[1]
    if sel.op != "op_166" or sel.ty != "f32" or len(sel.args) != 3:
        return False
    r0 = nmap.get(sel.args[0])
    r1 = nmap.get(sel.args[1])
    rc = nmap.get(sel.args[2])
    if r0 is None or r1 is None or rc is None:
        return False
    n0, n1, nc = r0[1], r1[1], rc[1]
    if not (_is_free_to_truncate_f32(n0) and _is_free_to_truncate_f32(n1)):
        return False
    if not nc.ty.startswith("b"):
        return False

    created_in_b: list[LIRNode] = []

    def _trunc_f32_to_f16(arm: LIRNode) -> Optional[LIRNode]:
        if arm.op == "op_32" and len(arm.args) == 1:
            inner = nmap.get(arm.args[0])
            if inner is not None and inner[1].ty == "f16":
                return inner[1]
        if arm.op == "CONST" and arm.imm_text:
            h_imm = _f32_imm_to_f16_imm(arm.imm_text)
            if h_imm is not None:
                c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f16", args=[], imm_text=h_imm)
                created_in_b.append(c)
                return c
        return None

    # Truncate cond to b16 (cmpbep_get_truncated_node 0x24 = op_36):
    # built in nc's defining BB; if same BB as `b`, hoisted before new_sel.
    cond_b16: LIRNode
    if nc.ty == "b16":
        cond_b16 = nc
    elif nc.op in ("op_33", "op_36") and len(nc.args) == 1 and nc.args[0] in nmap and nmap[nc.args[0]][1].ty == "b16":
        cond_b16 = nmap[nc.args[0]][1]
    else:
        cond_b16 = LIRNode(uid=fn.alloc_uid(), op="op_36", ty="b16", args=[nc.uid])
        if rc[0].bb_id == b.bb_id:
            created_in_b.append(cond_b16)
        else:
            rc[0].nodes.append(cond_b16)

    # Order matches upstream 0x1d70278 + cmpbep_node_replace hoist:
    # cond_b16 (if in b), arm1 (false), arm0 (true), new_sel placed right before earliest same-BB user of `n`
    t1 = _trunc_f32_to_f16(n1)
    t0 = _trunc_f32_to_f16(n0)
    if t0 is None or t1 is None:
        return False

    new_sel = LIRNode(
        uid=fn.alloc_uid(),
        op="op_166",
        ty="f16",
        args=[t0.uid, t1.uid, cond_b16.uid],
        tags=set(sel.tags),
    )
    first_use_idx = next(
        (idx for idx, x in enumerate(b.nodes) if x.st != 2 and x.op != "PHI" and n.uid in x.args),
        b.nodes.index(n),
    )
    for k, cnd in enumerate(created_in_b):
        b.nodes.insert(first_use_idx + k, cnd)
    b.nodes.insert(first_use_idx + len(created_in_b), new_sel)
    fn.replace_all_uses(n.uid, new_sel.uid)
    fn.remove_node(n.uid)
    # Remove dead sel and its dead arm constants
    uc = fn.use_counts()
    if uc.get(sel.uid, 0) == 0:
        dead_arms = [sel.args[0], sel.args[1]]
        fn.remove_node(sel.uid)
        uc2 = fn.use_counts()
        for du in dead_arms:
            if uc2.get(du, 0) == 0 and du in nmap and nmap[du][1].op == "CONST":
                fn.remove_node(du)
    return True


def p_optimize_precision(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Narrow eligible output stores and simplify precision-adjacent ops (optimize_precision 0x1d6c374)."""
    if not cfg.allow_fp16():
        mod.metadata["precision_narrowing"] = "disabled_by_config"
        return False
    mod.metadata["precision_narrowing"] = "enabled"
    from mali_r54p3_cmpbe.passes.simplify_nodes_impl import cmpbep_constant_fold_node
    from mali_r54p3_cmpbe.passes.vector_combine_impl import (
        remove_dead_pure_tree,
        seed_vector_payloads,
        simplify_swizzle_node,
        transform_vector_combine_upstream,
    )

    changed = False
    for fn in mod.functions:
        seed_vector_payloads(fn)
        for b in fn.blocks:
            for n in list(b.nodes):
                if n not in b.nodes or n.st == 2:
                    continue
                nmap = fn.node_map()
                # 0x1d6c4a0 -> 0x1d6c600: simplify FPTRUNC (op_40), SWIZZLE (EXTRACT_0), VECTOR_COMBINE (op_66)
                if n.op == "op_40":
                    if cmpbep_constant_fold_node(fn, b, n, nmap):
                        changed = True
                    elif _simplify_fptrunc_select(fn, b, n, nmap):
                        changed = True
                elif n.op == "EXTRACT_0" and len(n.args) == 1:
                    if simplify_swizzle_node(fn, b, n, nmap):
                        changed = True
                elif n.op == "op_66":
                    if transform_vector_combine_upstream(fn, b, n, nmap):
                        changed = True
                # 0x1d6c57c..0x1d6c5fc: narrow op_216/op_217/op_219 output store value via remove_truncation_extension
                elif n.op in ("op_216", "op_217", "op_219") and len(n.args) >= 2:
                    val_idx = 1 if n.op == "op_216" else 2
                    if val_idx < len(n.args):
                        vrec = nmap.get(n.args[val_idx])
                        if vrec is not None:
                            narrowed = remove_truncation_extension(fn, vrec[1], nmap)
                            if narrowed is not None and narrowed.ty != n.ty:
                                old_val_uid = n.args[val_idx]
                                new_args = list(n.args)
                                new_args[val_idx] = narrowed.uid
                                new_store = LIRNode(
                                    uid=fn.alloc_uid(),
                                    op=n.op,
                                    ty=narrowed.ty,
                                    args=new_args,
                                    tags=set(n.tags),
                                )
                                b.nodes.append(new_store)
                                from mali_r54p3_cmpbe.passes.cfg_legalize import clone_control_dependent_op
                                clone_control_dependent_op(fn, b, n, new_store)
                                fn.remove_node(n.uid)
                                remove_dead_pure_tree(fn, [old_val_uid])
                                changed = True
        if fn.sweep_st2():
            changed = True
    return changed


_UPCONVERT_ALU_OPS = frozenset({
    "FADD", "FMUL", "FSUB", "op_5", "op_8", "op_9",
    "EXTRACT_0", "op_66", "op_142", "op_143", "op_144", "op_145", "op_147",
    "op_160", "op_166", "op_169", "PHI",
})


def upconvert_precision(
    node_uid: int,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    memo: dict[int, int],
) -> int:
    """Recursively trace/memoize fp16->fp32 upconversion eligibility (upconvert_precision 0x1d8c3f0)."""
    if node_uid in memo:
        return memo[node_uid]
    rec = nmap.get(node_uid)
    if not rec:
        memo[node_uid] = node_uid
        return node_uid
    node = rec[1]
    memo[node_uid] = node_uid
    if node.op == "op_40" and len(node.args) == 1:
        res = upconvert_precision(node.args[0], nmap, memo)
        memo[node_uid] = res
        return res
    if node.op in _UPCONVERT_ALU_OPS and node.args:
        for a in node.args:
            upconvert_precision(a, nmap, memo)
    return memo[node_uid]


def p_varying_precision(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Analyze varying load precision upconversion eligibility (varying_precision 0x1d8c100, 0x1d8c3f0)."""
    if not cfg.allow_fp16():
        return False
    for fn in mod.functions:
        nmap = fn.node_map()
        memo: dict[int, int] = {}
        for b in fn.blocks:
            for n in b.nodes:
                if n.op == "LD_VAR" and "f16" in n.ty:
                    upconvert_precision(n.uid, nmap, memo)
    return False


def p_mix_fast_path(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


# ---- Stage 7 & 8: Lowering, AddrAlloc, Vectorizer, Graphics/RT/Variants ----
def find_ssbo_stores_recurse(
    uid: int,
    users_map: dict[int, list[LIRNode]],
    visited: set[int],
) -> bool:
    """Recursively check whether an SSBO symbol flows to any store (find_ssbo_stores_recurse 0x1d81760)."""
    if uid in visited:
        return False
    visited.add(uid)
    for user in users_map.get(uid, []):
        if user.op in ("ST_BUF", "ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX", "ATOMIC_AND",
                       "ATOMIC_OR", "ATOMIC_XOR", "ATOMIC_XCHG", "ATOMIC_CMPXCHG",
                       "op_197", "op_208", "op_209", "op_210", "op_216", "op_231", "op_232"):
            return True
        if user.op in ("LD_BUF", "LD_BUF_BASE"):
            continue
        if find_ssbo_stores_recurse(user.uid, users_map, visited):
            return True
    return False


def p_program_metadata_pass(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Collect shader-wide metadata including SSBO store analysis (0x1d81440, 0x1d81760)."""
    for fn in mod.functions:
        fn.sweep_st2()
    ops = {n.op for fn in mod.functions for b in fn.blocks for n in b.nodes}
    has_ssbo_store = False
    for fn in mod.functions:
        users_map: dict[int, list[LIRNode]] = {}
        symbols: list[LIRNode] = []
        for b in fn.blocks:
            for n in b.nodes:
                if n.op == "SYMBOL" and ".p11." in n.ty:
                    symbols.append(n)
                for a in n.args:
                    users_map.setdefault(a, []).append(n)
        for sym in symbols:
            if find_ssbo_stores_recurse(sym.uid, users_map, set()):
                has_ssbo_store = True
    mod.metadata.update({
        "has_discard": "DISCARD" in ops,
        "has_atest": "ATEST" in ops,
        "has_blend": "BLEND" in ops,
        "has_ssbo_store": has_ssbo_store,
        "robustness": cfg.has_robustness(),
        "unsafe_math": cfg.enable_unsafe_math_optimizations,
        "allow_fp16": cfg.allow_fp16(),
    })
    return False


def init_addr_alloc_context(mod: LIRModule) -> dict:
    """Initialize resource address-allocation context (cmpbep_init_addr_alloc_context 0x1d95650)."""
    return {"symbols": [], "sets": {}, "fixed_uniforms": []}


def find_symbols_for_address_allocation(mod: LIRModule, ctx: dict) -> None:
    """Collect resource symbols across functions (cmpbep_find_symbols_for_address_allocation 0x1d94990)."""
    for fn in mod.functions:
        for b in fn.blocks:
            for n in b.nodes:
                if n.op == "SYMBOL":
                    ctx["symbols"].append((n.uid, n.ty))


def allocate_address_from_resource_layout(sym: tuple[int, str], slot: int) -> dict:
    """Assign descriptor slot from resource layout (allocate_address_from_resource_layout 0x1d94080)."""
    return {"uid": sym[0], "ty": sym[1], "slot": slot}


def allocate_addresses_from_locations_for_set(ctx: dict, set_id: int) -> list[dict]:
    """Allocate descriptor addresses for a descriptor set (0x1d95180)."""
    return [allocate_address_from_resource_layout(sym, idx) for idx, sym in enumerate(ctx["symbols"])]


def allocate_addresses_for_fixed_uniforms(ctx: dict) -> None:
    """Allocate fixed uniform buffer offsets (cmpbep_allocate_addresses_for_fixed_uniforms 0x1d94d20)."""
    ctx["fixed_uniforms"] = [s for s in ctx["symbols"] if ".p10." in s[1]]


def p_spirv_addr_alloc(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """SPIR-V descriptor/uniform address allocation (0x1d93790)."""
    ctx = init_addr_alloc_context(mod)
    find_symbols_for_address_allocation(mod, ctx)
    ctx["sets"][0] = allocate_addresses_from_locations_for_set(ctx, 0)
    allocate_addresses_for_fixed_uniforms(ctx)
    mod.metadata["addr_alloc"] = ctx
    return False


def p_coalesce_fifo_attributes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Coalesce position-FIFO attribute stores into gl_mali_PositionFifoAttributes (0x1dccd10)."""
    if cfg.stage == "fragment":
        return False
    changed = False
    for fn in mod.functions:
        entry = fn.entry_block()
        if entry is None:
            continue
        nmap = fn.node_map()
        fifo_stores: list[tuple[LIRBlock, LIRNode, LIRNode, str]] = []
        for b in fn.blocks:
            for n in b.nodes:
                if n.op == "op_216" and len(n.args) == 2:
                    srec = nmap.get(n.args[0])
                    if srec is not None and srec[1].op == "SYMBOL":
                        tag = next((t for t in srec[1].tags if t.startswith("pos_fifo:")), None)
                        if tag is not None:
                            fifo_stores.append((b, n, srec[1], tag[9:]))
        if not fifo_stores:
            continue
        fifo_sym: LIRNode | None = None
        for b, st_node, old_sym, kind in fifo_stores:
            val_uid = st_node.args[1]
            # Mark old SYMBOL as [st=2] if this store was its only use
            if fn.use_counts().get(old_sym.uid, 0) <= 1:
                old_sym.st = 2
            pos = b.nodes.index(st_node)
            # Anchor at the original successor node (None if st_node was last in block),
            # mirroring doubly-linked list insert_before(next_orig) in rewrite_fifo_attributes (0x1dccd10).
            next_orig = b.nodes[pos + 1] if (pos + 1) < len(b.nodes) else None
            # Replace store with UNDEF [st=2] tombstone + 16-byte FIFO pack + op_236.v4i32 store
            st_node.op = "UNDEF"
            st_node.args = []
            st_node.st = 2
            zero_buf = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="v16i8", imm_text="0 (0x0)")
            pre_nodes: list[LIRNode] = [zero_buf]
            post_nodes: list[LIRNode] = []
            if kind == "PointSize":
                f16_val = LIRNode(uid=fn.alloc_uid(), op="op_40", ty="f16", args=[val_uid])
                bc_v2i8 = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty="v2i8", args=[f16_val.uid])
                ext_v16 = LIRNode(
                    uid=fn.alloc_uid(),
                    op="EXTRACT_0",
                    ty="v16i8",
                    args=[bc_v2i8.uid],
                    swizzle=[0, 1] + [-1] * 14,
                )
                pre_nodes.extend([f16_val, bc_v2i8, ext_v16])
                if fifo_sym is None:
                    fifo_sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p1.ptr32", tags={"pos_fifo:coalesced"})
                comb = LIRNode(
                    uid=fn.alloc_uid(),
                    op="op_66",
                    ty="v16i8",
                    args=[zero_buf.uid, ext_v16.uid],
                    combine_mask=[1, 1] + [0] * 14,
                )
                bc_v4i32 = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty="v4i32", args=[comb.uid])
                st_fifo = LIRNode(uid=fn.alloc_uid(), op="op_236", ty="v4i32", args=[fifo_sym.uid, bc_v4i32.uid])
                post_nodes.extend([comb, bc_v4i32, st_fifo])
            for nd in pre_nodes:
                if next_orig is not None:
                    b.nodes.insert(b.nodes.index(next_orig), nd)
                else:
                    b.nodes.append(nd)
            if fifo_sym is not None and fifo_sym not in entry.nodes:
                entry.nodes.append(fifo_sym)
            for nd in post_nodes:
                if next_orig is not None:
                    b.nodes.insert(b.nodes.index(next_orig), nd)
                else:
                    b.nodes.append(nd)
            changed = True
    return changed


def cmpbep_look_through_broadcast(nmap: dict[int, tuple], uid: int) -> int:
    """Unwrap subgroup broadcast ops (op_101 / op_102) on an expression (0x1da6ef0)."""
    rec = nmap.get(uid)
    if rec is not None and rec[1].op in ("op_101", "op_102") and rec[1].args:
        return rec[1].args[0]
    return uid


def cmpbe_get_tpge_from_address_expr(nmap: dict[int, tuple], uid: int) -> Optional[LIRNode]:
    """Walk an address expression through broadcasts and child(0) to its base SYMBOL (0x1d9d620)."""
    cur = cmpbep_look_through_broadcast(nmap, uid)
    seen: set[int] = set()
    while cur not in seen:
        seen.add(cur)
        rec = nmap.get(cur)
        if rec is None:
            return None
        node = rec[1]
        if node.op == "SYMBOL":
            return node
        if not node.args:
            return None
        cur = node.args[0]
    return None


def can_reduce_load_or_tex_precision(node: LIRNode) -> bool:
    """Return True if a load/tex node is eligible for fp16 narrowing (0x1d6bf50)."""
    return node.op in ("LD_VAR", "op_214", "op_191", "op_192", "op_193") and "f32" in node.ty


def p_noperspective_interpolation(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Apply noperspective interpolation fixups (cmpbep_apply_noperspective_interpolation 0x1d93010)."""
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        nmap = fn.node_map()
        for b in fn.blocks:
            for n in b.nodes:
                if n.op in ("LD_VAR", "op_214") and n.args:
                    _ = cmpbe_get_tpge_from_address_expr(nmap, n.args[0])
    return changed


_VECTORIZER_32BIT_WIDEN_OPS = frozenset({"op_32", "op_33", "op_47", "op_50"})


def p_vectorizer(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Late LIR vectorization pass (vectorizer 0x1d8c780).

    Mirrors 0x1d8cbf0..0x1d8daa8: for 32-bit element outputs (elem_type == 0x200),
    vectorizes `op_66.v2T(EXTRACT_0(a), EXTRACT_0(b))` seeds when both `a` and `b`
    are identical same-BB scalar widening ops in `{op_32, op_33, op_47, op_50}`
    (bitmask `0x0004_8003_0000_0000` at 0x1d8ce64..0x1d8ce74) consuming 16-bit inputs.
    Also applies `simplify_swizzle_node` (0x1d8d854 -> 0x1d86dc0) when a packed
    operand is `op_44.i16(EXTRACT_0.i32(vec4))`.
    """
    changed = False
    for fn in mod.functions:
        nmap = fn.node_map()
        for b in fn.blocks:
            for comb in list(b.nodes):
                if comb.st == 2 or comb.op != "op_66" or len(comb.args) != 2:
                    continue
                if not comb.ty.startswith("v2") or not comb.ty.endswith("32"):
                    continue
                elem_ty = comb.ty[2:]
                ex0_rec = nmap.get(comb.args[0])
                ex1_rec = nmap.get(comb.args[1])
                if ex0_rec is None or ex1_rec is None:
                    continue
                ex0, ex1 = ex0_rec[1], ex1_rec[1]
                if ex0.op != "EXTRACT_0" or ex1.op != "EXTRACT_0" or len(ex0.args) != 1 or len(ex1.args) != 1:
                    continue
                s0_rec = nmap.get(ex0.args[0])
                s1_rec = nmap.get(ex1.args[0])
                if s0_rec is None or s1_rec is None:
                    continue
                s0_bb, s0 = s0_rec
                s1_bb, s1 = s1_rec
                if s0_bb.bb_id != s1_bb.bb_id or s0.uid == s1.uid:
                    continue
                if s0.op != s1.op or s0.op not in _VECTORIZER_32BIT_WIDEN_OPS:
                    continue
                if s0.ty != elem_ty or s1.ty != elem_ty or len(s0.args) != 1 or len(s1.args) != 1:
                    continue
                in0_rec = nmap.get(s0.args[0])
                in1_rec = nmap.get(s1.args[0])
                if in0_rec is None or in1_rec is None:
                    continue
                in0, in1 = in0_rec[1], in1_rec[1]
                if in0.ty != in1.ty or not in0.ty.endswith("16") or in0.ty.startswith("v"):
                    continue
                in_vec_ty = f"v2{in0.ty}"

                # Build packed 16-bit inputs in s0_bb right before s0
                def _prepare_lane(inp: LIRNode, lane_idx: int) -> tuple[list[LIRNode], LIRNode]:
                    created: list[LIRNode] = []
                    # Mirror simplify_swizzle_node (0x1d8d854): op_44.i16(EXTRACT_0.i32(v4i32))
                    # -> op_44.v4i16(v4i32) + EXTRACT_0.v2i16(op_44.v4i16)
                    if inp.op == "op_44" and len(inp.args) == 1:
                        src_rec = nmap.get(inp.args[0])
                        if src_rec is not None and src_rec[1].op == "EXTRACT_0" and len(src_rec[1].args) == 1:
                            vec_rec = nmap.get(src_rec[1].args[0])
                            if vec_rec is not None and vec_rec[1].ty.startswith("v") and vec_rec[1].ty[1].isdigit():
                                vlen = int(vec_rec[1].ty[1])
                                vec_op = LIRNode(
                                    uid=fn.alloc_uid(),
                                    op=inp.op,
                                    ty=f"v{vlen}{inp.ty}",
                                    args=[vec_rec[1].uid],
                                )
                                ext_v2 = LIRNode(
                                    uid=fn.alloc_uid(),
                                    op="EXTRACT_0",
                                    ty=in_vec_ty,
                                    args=[vec_op.uid],
                                )
                                created.extend([vec_op, ext_v2])
                                return created, ext_v2
                    ext_v2 = LIRNode(
                        uid=fn.alloc_uid(),
                        op="EXTRACT_0",
                        ty=in_vec_ty,
                        args=[inp.uid],
                    )
                    created.append(ext_v2)
                    return created, ext_v2

                # Check if in1 simplifies through EXTRACT_0(vec) and hoist it before in0 (mirrors 0x1d8d854 order)
                pre_nodes: list[LIRNode] = []
                in1_extra, in1_v2 = _prepare_lane(in1, 1)
                in0_extra, in0_v2 = _prepare_lane(in0, 0)
                hoist_in1_before_in0 = len(in1_extra) == 2 and in0 in s0_bb.nodes

                if hoist_in1_before_in0:
                    in0_pos = s0_bb.nodes.index(in0)
                    s0_bb.nodes[in0_pos:in0_pos] = in1_extra
                    # Remove original scalar in1 if it has no other users
                    uc = fn.use_counts()
                    if uc.get(in1.uid, 0) <= 1 and in1 in s0_bb.nodes:
                        s0_bb.nodes.remove(in1)
                    in0_pos = s0_bb.nodes.index(in0)
                    s0_bb.nodes[in0_pos + 1:in0_pos + 1] = in0_extra
                    ins_after = in0_pos + 1 + len(in0_extra)
                else:
                    ins_after = s0_bb.nodes.index(s0)
                    pre_nodes = in0_extra + in1_extra
                    s0_bb.nodes[ins_after:ins_after] = pre_nodes
                    ins_after += len(pre_nodes)

                pack16 = LIRNode(uid=fn.alloc_uid(), op="op_66", ty=in_vec_ty, args=[in0_v2.uid, in1_v2.uid])
                vec_op = LIRNode(uid=fn.alloc_uid(), op=s0.op, ty=comb.ty, args=[pack16.uid])
                s0_bb.nodes[ins_after:ins_after] = [pack16, vec_op]

                # Replace comb with vec_op and remove comb + its dead EXTRACT_0 args
                fn.replace_all_uses(comb.uid, vec_op.uid)
                if comb in b.nodes:
                    b.nodes.remove(comb)
                uc = fn.use_counts()
                for ex in (ex0, ex1):
                    if uc.get(ex.uid, 0) == 0 and ex in b.nodes:
                        b.nodes.remove(ex)

                # Replace remaining scalar users of s0 and s1 with EXTRACT_0.elem_ty(vec_op)
                for lane_idx, sc in ((0, s0), (1, s1)):
                    sc_pos = s0_bb.nodes.index(sc) if sc in s0_bb.nodes else len(s0_bb.nodes)
                    sc_ext = LIRNode(
                        uid=fn.alloc_uid(),
                        op="EXTRACT_0",
                        ty=elem_ty,
                        args=[vec_op.uid],
                        tags={f"lane:{lane_idx}"},
                    )
                    fn.replace_all_uses(sc.uid, sc_ext.uid)
                    if sc in s0_bb.nodes:
                        s0_bb.nodes[sc_pos] = sc_ext
                    else:
                        s0_bb.nodes.insert(sc_pos, sc_ext)

                nmap = fn.node_map()
                changed = True
    return changed


def p_texture_index_masking(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if cfg.has_robustness():
        mod.metadata["texture_index_masked"] = True
    return False


def p_variant_stub(flag: int) -> Callable[[LIRModule, CompilerConfig], bool]:
    def _fn(mod: LIRModule, cfg: CompilerConfig) -> bool:
        mod.variant_flags |= flag
        return False
    return _fn


def p_noop(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False



def cmpbep_combine_swizzles(outer_swz: list[int], inner_swz: list[int]) -> list[int]:
    """Compose two 16-lane signed-byte swizzles: out[i] = inner[outer[i]] (0x1da4350)."""
    out = [-1] * 16
    for i in range(min(len(outer_swz), 16)):
        idx = outer_swz[i]
        if idx == -1:
            out[i] = -1
        elif 0 <= idx < len(inner_swz):
            out[i] = inner_swz[idx]
    return out


_DIRECT_INT_USE_OPS = frozenset({"op_37", "op_152", "op_158", "op_173"})
_PASSTHROUGH_INT_USE_OPS = frozenset({"PHI", "op_40", "op_166"})


def all_uses_are_integer_values(
    node_uid: int,
    swizzle: list[int],
    users_map: dict[int, list[LIRNode]],
    visited: set[int] | None = None,
) -> bool:
    """Return True iff every use of `node_uid` consumes only integer-valued results (0x1c9da50)."""
    if visited is None:
        visited = set()
    if node_uid in visited:
        return True
    visited.add(node_uid)
    users = users_map.get(node_uid, [])
    if not users:
        return True
    for user in users:
        if user.op in _DIRECT_INT_USE_OPS:
            continue
        if user.op in ("op_38", "op_39"):
            # F2I/F2U with rounding mode <= 2 (0x1c9db04..0x1c9db0c)
            continue
        if user.op == "EXTRACT_0":
            lane_tag = next((int(t[5:]) for t in user.tags if t.startswith("lane:") and t[5:].isdigit()), None)
            u_swz = [lane_tag if lane_tag is not None else i for i in range(16)]
            combined = cmpbep_combine_swizzles(u_swz, swizzle)
            if not all_uses_are_integer_values(user.uid, combined, users_map, visited):
                return False
            continue
        if user.op == "op_66":
            u_swz = [i if (i < len(user.args) and user.args[i] == node_uid) else -1 for i in range(16)]
            combined = cmpbep_combine_swizzles(u_swz, swizzle)
            if not all_uses_are_integer_values(user.uid, combined, users_map, visited):
                return False
            continue
        if user.op in _PASSTHROUGH_INT_USE_OPS:
            if not all_uses_are_integer_values(user.uid, swizzle, users_map, visited):
                return False
            continue
        return False
    return True


def p_normalize_before_llvm(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """r54p3 normalize_before_llvm (0x1c9c940):
    Expands op_252.v4f32 (gl_mali_ViewportTransform) into the exact 67-node
    perspective-divide + guard-band clamp + viewport scale/offset sequence.
    """
    from mali_r54p3_cmpbe.passes.vector_combine_impl import (
        cmpbep_constant_fold_vector_combine,
        seed_vector_payloads,
    )

    changed = False
    for fn in mod.functions:
        seed_vector_payloads(fn)
        # Replace remaining UNDEF nodes with zero CONSTs (normalize_before_llvm)
        for b in fn.blocks:
            undefs = [n for n in b.nodes if n.op == "UNDEF" and n.st != 2 and not n.ty.startswith("t") and "ptr" not in n.ty]
            for un in undefs:
                zero = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=un.ty, imm_text="0 (0x0)")
                b.nodes.append(zero)
                fn.replace_all_uses(un.uid, zero.uid)
                fn.remove_node(un.uid)
                # Mirror list_move_up_before when the zero CONST is consumed within the same block
                first_use = next((idx for idx, nd in enumerate(b.nodes) if zero.uid in nd.args), None)
                if first_use is not None:
                    b.nodes.remove(zero)
                    b.nodes.insert(first_use, zero)
                changed = True
        # Constant-fold VECTOR_COMBINE (op_66) nodes whose inputs are now all CONST (0x1d52340)
        for b in fn.blocks:
            for n in list(b.nodes):
                if n in b.nodes and n.op == "op_66" and n.st != 2:
                    if cmpbep_constant_fold_vector_combine(fn, b, n, fn.node_map()):
                        # cmpbe_build_constant_generic appends new CONST to b.nodes and hoists before first same-BB user
                        b.nodes.remove(n)
                        first_use = next((idx for idx, nd in enumerate(b.nodes) if n.uid in nd.args), None)
                        if first_use is not None:
                            b.nodes.insert(first_use, n)
                        else:
                            b.nodes.append(n)
                        changed = True
        for b in fn.blocks:
            i = 0
            while i < len(b.nodes):
                n = b.nodes[i]
                if n.op == "op_252" and n.ty == "v4f32" and len(n.args) == 2 and n.st != 2:
                    pos_u, vp_u = n.args[0], n.args[1]
                    seq: list[LIRNode] = []

                    def emit(
                        op: str,
                        ty: str,
                        args: list[int] | None = None,
                        imm: str | None = None,
                        tags: set[str] | None = None,
                    ) -> int:
                        nd = LIRNode(
                            uid=fn.alloc_uid(),
                            op=op,
                            ty=ty,
                            args=list(args or []),
                            imm_text=imm,
                            tags=set(tags or ()),
                        )
                        seq.append(nd)
                        return nd.uid

                    c0 = emit("CONST", "f32", imm="0 (0x0)")
                    w = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:3"})
                    w_lt0 = emit("FCMP", "b32", [w, c0], tags={"cse_pred:OpFOrdLessThan"})
                    ceps = emit("CONST", "f32", imm="2.27817e-15 (0x272428e0)")
                    z = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:2"})
                    az = emit("op_142", "f32", [z])
                    t1 = emit("op_5", "f32", [az, ceps])
                    y = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:1"})
                    ay = emit("op_142", "f32", [y])
                    t2 = emit("op_143", "f32", [ay, ceps, t1])
                    x = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:0"})
                    ax = emit("op_142", "f32", [x])
                    t3 = emit("op_143", "f32", [ax, ceps, t2])
                    cmin = emit("CONST", "f32", imm="3.05176e-05 (0x38000000)")
                    aw = emit("op_142", "f32", [w])
                    m1 = emit("op_146", "f32", [aw, cmin])
                    m2 = emit("op_146", "f32", [m1, t3])
                    rcp = emit("op_9", "f32", [m2])
                    nrcp = emit("op_8", "f32", [rcp])
                    inv_w = emit("op_166", "f32", [nrcp, rcp, w_lt0])
                    inv_w_v4 = emit("EXTRACT_0", "v4f32", [inv_w])

                    ci0 = emit("CONST", "i32", imm="0 (0x0)")
                    ci16 = emit("CONST", "i32", imm="16 (0x10)")
                    ci32 = emit("CONST", "i32", imm="32 (0x20)")
                    vp_off = emit("IMUL", "i32", [vp_u, ci32])
                    off_p16 = emit("IADD", "i32", [vp_off, ci16])
                    sys_base1 = emit("op_58", "i32")
                    addr_off = emit("IADD", "i32", [sys_base1, off_p16])
                    p10_1 = emit("op_52", "p10.ptr32")
                    vp_offset = emit("LD_BUF_BASE", "v4f32", [p10_1, addr_off, ci0])
                    oz = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:2"})

                    ci0_2 = emit("CONST", "i32", imm="0 (0x0)")
                    sys_base2 = emit("op_58", "i32")
                    addr_scale = emit("IADD", "i32", [sys_base2, vp_off])
                    p10_2 = emit("op_52", "p10.ptr32")
                    vp_scale = emit("LD_BUF_BASE", "v4f32", [p10_2, addr_scale, ci0_2])
                    sz = emit("EXTRACT_0", "f32", [vp_scale], tags={"lane:2"})

                    z_gt_w = emit("FCMP", "b32", [az, aw], tags={"cse_pred:OpFOrdGreaterThan"})
                    c16 = emit("CONST", "f32", imm="1 (0x3f800000)")
                    cm16 = emit("CONST", "f32", imm="-1 (0xbf800000)")
                    z_div_w = emit("op_5", "f32", [z, inv_w])
                    z_clamped = emit("op_144", "f32", [z_div_w, cm16, c16])
                    z_sel = emit("op_166", "f32", [z_div_w, z_clamped, z_gt_w])
                    z_scaled = emit("op_5", "f32", [z_sel, sz])
                    z_out = emit("FADD", "f32", [z_scaled, oz])
                    z_v3 = emit("EXTRACT_0", "v3f32", [z_out], tags={"splat"})

                    oy1 = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:1"})
                    ox1 = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:3"})
                    x_ox = emit("op_5", "f32", [x, ox1])
                    x_ox_v2 = emit("EXTRACT_0", "v2f32", [x_ox], tags={"splat"})
                    sy1 = emit("EXTRACT_0", "f32", [vp_scale], tags={"lane:3"})
                    y_sy = emit("op_5", "f32", [y, sy1])
                    y_sy_v2 = emit("EXTRACT_0", "v2f32", [y_sy], tags={"splat"})
                    xy_bias = emit("op_66", "v2f32", [y_sy_v2, x_ox_v2])
                    s_xy = emit("EXTRACT_0", "v2f32", [vp_scale])
                    p_xy = emit("EXTRACT_0", "v2f32", [pos_u])
                    xy_fma = emit("op_143", "v2f32", [p_xy, s_xy, xy_bias])
                    xy_y = emit("EXTRACT_0", "f32", [xy_fma], tags={"lane:1"})
                    y_out = emit("op_143", "f32", [xy_y, inv_w, oy1])
                    y_v3 = emit("EXTRACT_0", "v3f32", [y_out], tags={"splat"})
                    ox2 = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:0"})
                    xy_x = emit("EXTRACT_0", "f32", [xy_fma], tags={"lane:0"})
                    x_out = emit("op_143", "f32", [xy_x, inv_w, ox2])
                    x_v3 = emit("EXTRACT_0", "v3f32", [x_out], tags={"splat"})
                    xyz_v3 = emit("op_66", "v3f32", [x_v3, y_v3, z_v3])
                    xyz_v4 = emit("EXTRACT_0", "v4f32", [xyz_v3])
                    out_v4 = emit("op_66", "v4f32", [xyz_v4, inv_w_v4], tags={"pos_varying"})

                    fn.replace_all_uses(n.uid, out_v4)
                    b.nodes[i:i + 1] = seq
                    changed = True
                    i += len(seq)
                else:
                    i += 1
    return changed
