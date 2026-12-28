"""Upstream-faithful conditional_select (if-conversion) pass (0x1d38e30).

Implements:
  - Conditional DISCARD triangle hoisting (`try_rewrite_discard`)
  - Postorder diamond & triangle if-conversion (`cmpbep_do_optimize_conditional_selects` 0x1d38e30)
  - Op-weight cost model (`cmpbep_calc_op_weight` 0x1da8630)
  - Selector bit-width/vector adaptation (`cmpbe_transform_selector` 0x1da9410)
  - Consumer-hoisting block merge (`cmpbep_move_node_to_bb` 0x1da7480 + `list_move_up_before` 0x1d9dae0)
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode

# Texture / derivative / barrier ops forbidden from speculative if-conversion (0xbc..0xc1)
_FORBIDDEN_IFCONV_OPS = frozenset({
    "op_188", "op_189", "op_190", "op_191", "op_192", "op_193",
    "op_99", "op_100", "op_196", "op_214", "op_216", "op_217", "op_226", "op_236",
    "op_252", "LD_BUF", "ST_BUF", "DISCARD", "CALL", "BARRIER",
})


_PILOT_REJECT_OPS = frozenset({
    "op_188", "op_189", "op_190", "op_191", "op_192", "op_193", "op_59",
})


def can_pilot_ld_uniform(
    node: LIRNode,
    node_map: dict[int, LIRNode],
    depth: int = 8,
    visited: Optional[set[int]] = None,
    rejected: Optional[set[int]] = None,
) -> bool:
    """Memoized DFS checking whether a uniform load address can be piloted (0x1d3aad0).

    Mirrors libGLES_mali.so can_pilot_ld_uniform: returns True at depth 0,
    rejects opcodes 0xbc..0xc1 (op_188..op_193) and 0x3b (op_59), and recurses
    through node arguments up to `depth`.
    """
    if depth <= 0:
        return True
    if visited is None:
        visited = set()
    if rejected is None:
        rejected = set()
    if node.uid in visited:
        return node.uid not in rejected
    visited.add(node.uid)
    if node.op in _PILOT_REJECT_OPS:
        rejected.add(node.uid)
        return False
    for arg_uid in node.args:
        child = node_map.get(arg_uid)
        if child is not None and not can_pilot_ld_uniform(
            child, node_map, depth - 1, visited, rejected
        ):
            rejected.add(node.uid)
            return False
    return True


_TY_RE = re.compile(r"^(?:v(\d+))?([fib])(\d+)$")
_MAX_NODES_IN_BB = 1024


def _parse_ty(ty: str) -> Optional[tuple[int, str, int]]:
    m = _TY_RE.match(ty)
    if not m:
        return None
    vlen = int(m.group(1)) if m.group(1) else 1
    return vlen, m.group(2), int(m.group(3))


# Free (weight-0) ops from cmpbep_calc_op_weight jump table at 0x40e4d7
_FREE_WEIGHT_OPS = frozenset({
    "op_0", "op_8", "EXTRACT_0", "op_13",
    "op_19", "op_20", "op_21", "op_22", "op_23", "op_24", "FCMP", "ICMP", "op_27",
    "OR", "op_125", "AND", "op_128", "op_131", "op_132", "op_134", "op_135",
    "op_142", "op_145", "op_147", "op_166",
})
_UNWRAP_WEIGHT_OPS = frozenset({
    "op_32", "op_33", "op_34", "op_35", "op_36", "op_37", "op_38", "op_39",
    "op_40", "op_41", "op_42", "BITCAST", "op_44", "op_45", "op_46", "op_47",
    "op_48", "op_49", "op_50",
})


def _calc_op_weight(
    uid: int,
    bb: LIRBlock,
    bb_nodes: dict[int, LIRNode],
    visited: set[int],
) -> int:
    """Compute speculative execution weight inside `bb` (cmpbep_calc_op_weight 0x1da8630)."""
    if uid in visited or uid not in bb_nodes:
        return 0
    visited.add(uid)
    n = bb_nodes[uid]
    if n.op == "PHI":
        return 1
    n_args = len(n.args)
    if n_args == 1:
        w = 3
    elif n_args == 2:
        w = 2
    else:
        w = 1
    if n.op in _UNWRAP_WEIGHT_OPS and n_args >= 1 and n.args[0] in bb_nodes:
        if bb_nodes[n.args[0]].op in _FREE_WEIGHT_OPS:
            w = 0
    for a in n.args:
        w += _calc_op_weight(a, bb, bb_nodes, visited)
    return w


def _list_move_up_before(b: LIRBlock, target_idx: int, node: LIRNode) -> None:
    """Move `node` and its transitive same-BB dependencies above `target_idx` (0x1d9dae0)."""
    idx_map = {x.uid: idx for idx, x in enumerate(b.nodes)}
    cur_idx = idx_map.get(node.uid)
    if cur_idx is None or cur_idx < target_idx:
        return
    # Collect `node` and any same-BB operand sitting at or after `target_idx`
    to_move: list[LIRNode] = []
    seen: set[int] = set()

    def collect(nd: LIRNode) -> None:
        if nd.uid in seen:
            return
        pos = idx_map.get(nd.uid)
        if pos is None or pos < target_idx:
            return
        seen.add(nd.uid)
        for a in reversed(nd.args):
            apos = idx_map.get(a)
            if apos is not None and apos >= target_idx:
                collect(b.nodes[apos])
        to_move.append(nd)

    collect(node)
    move_ids = {x.uid for x in to_move}
    # Preserve relative order of remaining nodes; insert `to_move` right before `target_idx`
    target_uid = b.nodes[target_idx].uid
    rest = [x for x in b.nodes if x.uid not in move_ids]
    ins_at = next((i for i, x in enumerate(rest) if x.uid == target_uid), len(rest))
    b.nodes = rest[:ins_at] + to_move + rest[ins_at:]


def _move_node_to_bb(node: LIRNode, src_bb: LIRBlock, dst_bb: LIRBlock) -> None:
    """Move `node` from `src_bb` to `dst_bb`, hoisting before earliest same-BB data/cdep user (0x1da7480)."""
    from mali_r54p3_cmpbe.passes.cfg_legalize import move_before_with_deps

    src_bb.nodes = [x for x in src_bb.nodes if x.uid != node.uid]
    dst_bb.nodes.append(node)
    cdep_use_set = set(node.cdep_uses)
    first_use = None
    first_is_cdep = False
    for idx, x in enumerate(dst_bb.nodes[:-1]):
        if x.st == 2:
            continue
        is_data = x.op not in ("PHI", "op_258") and node.uid in x.args
        is_cdep = x.uid in cdep_use_set
        if is_data or is_cdep:
            first_use = (idx, x)
            first_is_cdep = is_cdep and not is_data
            break
    if first_use is not None:
        if first_is_cdep:
            move_before_with_deps(dst_bb, first_use[1], node)
        else:
            _list_move_up_before(dst_bb, first_use[0], node)


def _transform_selector(fn: LIRFunction, head: LIRBlock, cond: LIRNode, phi_ty: str) -> LIRNode:
    """Adapt branch selector to match PHI width and vector length (cmpbe_transform_selector 0x1da9410)."""
    cp = _parse_ty(cond.ty)
    pp = _parse_ty(phi_ty)
    if cp is None or pp is None:
        return cond
    c_vlen, _c_kind, c_bits = cp
    p_vlen, _p_kind, p_bits = pp
    sel = cond
    if c_bits != p_bits:
        op = "op_33" if c_bits < p_bits else "op_36"
        new_ty = f"v{c_vlen}b{p_bits}" if c_vlen > 1 else f"b{p_bits}"
        sel_new = LIRNode(uid=fn.alloc_uid(), op=op, ty=new_ty, args=[sel.uid])
        head.nodes.append(sel_new)
        # Mirror cmpbe_simplify_node inside cmpbe_transform_selector (0x1da9410):
        # op_36(op_33(x)) -> x when x.ty == new_ty, tombstoning the redundant op_36.
        if op == "op_36" and sel.op == "op_33" and len(sel.args) == 1:
            inner_rec = fn.node_map().get(sel.args[0])
            if inner_rec is not None and inner_rec[1].ty == new_ty:
                sel_new.st = 2
                sel = inner_rec[1]
            else:
                sel = sel_new
        else:
            sel = sel_new
    if p_vlen != c_vlen:
        vec_ty = f"v{p_vlen}b{p_bits}" if p_vlen > 1 else f"b{p_bits}"
        sel = LIRNode(
            uid=fn.alloc_uid(),
            op="EXTRACT_0",
            ty=vec_ty,
            args=[sel.uid],
            swizzle=[0] * p_vlen,
        )
        head.nodes.append(sel)
    return sel


def _compute_idom(fn: LIRFunction) -> dict[int, Optional[int]]:
    dom = fn.compute_dominators()
    entry = fn.entry_block()
    entry_id = entry.bb_id if entry else -1
    idom: dict[int, Optional[int]] = {}
    for bid, dset in dom.items():
        if bid == entry_id:
            idom[bid] = None
            continue
        strict = dset - {bid}
        best = None
        best_sz = -1
        for c in strict:
            sz = len(dom.get(c, set()))
            if sz > best_sz:
                best_sz = sz
                best = c
        idom[bid] = best
    return idom


def _branch_source(
    b: LIRBlock,
    fn: LIRFunction,
    idom: dict[int, Optional[int]],
    cached_src: dict[int, Optional[LIRNode]],
) -> Optional[LIRNode]:
    """Return the branch condition node for a 2-successor conditional block."""
    if b.bb_id in cached_src:
        return cached_src[b.bb_id]
    if len(b.succs) != 2:
        return None
    nmap = fn.node_map()

    def _find_local_cond(blk: LIRBlock) -> Optional[LIRNode]:
        if blk.cond_uid is not None and blk.cond_uid in nmap:
            cur = nmap[blk.cond_uid][1]
            if cur.st != 2:
                return cur
        used_in_blk = {a for x in blk.nodes if x.st != 2 for a in x.args}
        # Prefer a bool node with no same-BB consumer (true branch source, not MUX selector)
        other_bb_nots = {
            x.args[0]
            for ob in fn.blocks
            if ob.bb_id != blk.bb_id
            for x in ob.nodes
            if x.op == "op_126" and len(x.args) == 1
        }
        for n in reversed(blk.nodes):
            if n.st != 2 and n.ty in ("b8", "b16", "b32") and n.uid not in used_in_blk:
                cur = n
                if cur.op == "op_126" and len(cur.args) == 1 and cur.uid in other_bb_nots and cur.args[0] in nmap:
                    cur = nmap[cur.args[0]][1]
                while cur.op in ("op_33", "op_36") and cur.args and cur.args[0] in nmap:
                    cur = nmap[cur.args[0]][1]
                return cur
        # Fallback: last bool node not directly feeding a same-BB op_166
        mux_sels = {x.args[2] for x in blk.nodes if x.op == "op_166" and len(x.args) == 3}
        for n in reversed(blk.nodes):
            if n.st != 2 and n.ty in ("b8", "b16", "b32") and n.uid not in mux_sels:
                cur = n
                while cur.op in ("op_33", "op_36") and cur.args and cur.args[0] in nmap:
                    cur = nmap[cur.args[0]][1]
                return cur
        return None

    loc = _find_local_cond(b)
    if loc is not None:
        cached_src[b.bb_id] = loc
        return loc
    # Walk up immediate dominator chain for shared-condition consecutive if-chains
    cur = idom.get(b.bb_id)
    seen = {b.bb_id}
    while cur is not None and cur not in seen:
        seen.add(cur)
        if cur in cached_src and cached_src[cur] is not None:
            cached_src[b.bb_id] = cached_src[cur]
            return cached_src[cur]
        cb = fn.block_by_id(cur)
        if cb is not None:
            loc = _find_local_cond(cb)
            if loc is not None:
                cached_src[b.bb_id] = loc
                return loc
        cur = idom.get(cur)
    return None


def _can_speculate_arm(arm: LIRBlock, head_id: int, preds_map: dict[int, list[int]]) -> bool:
    """Check whether a triangle/diamond arm can be speculatively if-converted (0x1d39ec4..0x1d3a0c8)."""
    if len(arm.succs) != 1:
        return False
    if any(p != head_id for p in preds_map.get(arm.bb_id, [])):
        return False
    for n in arm.nodes:
        if n.op == "PHI":
            return False
        if n.op in _FORBIDDEN_IFCONV_OPS:
            return False
        if n.op.startswith("op_"):
            try:
                if int(n.op[3:]) >= 195:
                    return False
            except ValueError:
                pass
    return True


def _bb_direct_source(b: LIRBlock) -> Optional[LIRNode]:
    """Return the direct branch source node of `b` (cmpbep_bb_get_source 0x1da7910)."""
    if b.cond_uid is not None:
        for n in b.nodes:
            if n.uid == b.cond_uid and n.st != 2:
                return n
    used_in_blk = {a for x in b.nodes if x.st != 2 for a in x.args}
    for n in reversed(b.nodes):
        if n.st != 2 and n.ty in ("b8", "b16", "b32") and n.uid not in used_in_blk:
            return n
    return None


def _try_ifconv_discard(
    fn: LIRFunction,
    idom: dict[int, Optional[int]],
    cached_src: dict[int, Optional[LIRNode]],
) -> set[int]:
    """If-convert conditional DISCARD triangle (try_rewrite_discard 0x1d3a8b0, probe_07)."""
    rewritten: set[int] = set()
    preds_map = fn.preds_map()
    for b in fn.blocks:
        if len(b.succs) != 2:
            continue
        cond_node = _branch_source(b, fn, idom, cached_src)
        if cond_node is None:
            cond_node = next((n for n in reversed(b.nodes) if n.op in ("FCMP", "ICMP")), None)
        if cond_node is None:
            continue
        nmap = fn.node_map()
        for idx, invert in ((1, False), (0, True)):
            arm = fn.block_by_id(b.succs[idx])
            if arm is None or any(p != b.bb_id for p in preds_map.get(arm.bb_id, [])):
                continue
            other_nodes = [n for n in arm.nodes if n.op not in ("CONST", "UNDEF")]
            if len(other_nodes) != 1 or other_nodes[0].op != "DISCARD":
                continue
            disc_node = other_nodes[0]
            if not disc_node.args or disc_node.args[0] not in nmap:
                continue
            c_node = nmap[disc_node.args[0]][1]
            if c_node.op != "CONST" or ("65535" not in c_node.imm_text and "-1" not in c_node.imm_text):
                continue
            if invert:
                if cond_node.op == "op_126" and len(cond_node.args) == 1 and cond_node.args[0] in nmap:
                    disc_arg = nmap[cond_node.args[0]][1]
                else:
                    disc_arg = LIRNode(uid=fn.alloc_uid(), op="op_126", ty=cond_node.ty, args=[cond_node.uid])
                    b.nodes.append(disc_arg)
                c_imm = "65535 (0xffff)"
            else:
                disc_arg = cond_node
                c_imm = "0 (0x0)"
            disc = LIRNode(uid=fn.alloc_uid(), op="DISCARD", ty=disc_node.ty, args=[disc_arg.uid])
            c_repl = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="b16", imm_text=c_imm)
            b.nodes.extend([disc, c_repl])
            c_node.st = 2
            arm.nodes = [n for n in arm.nodes if n is not disc_node]
            b.cond_uid = c_repl.uid
            cached_src[b.bb_id] = c_repl
            rewritten.add(b.bb_id)
            break
    return rewritten


def _postorder_blocks(fn: LIRFunction) -> list[LIRBlock]:
    """Return reachable blocks in DFS postorder (matching cmpbep_bb_iter_postorder 0x1d97fc0)."""
    entry = fn.entry_block()
    if entry is None:
        return list(fn.blocks)
    by_id = {b.bb_id: b for b in fn.blocks}
    visited: set[int] = set()
    order: list[LIRBlock] = []

    def dfs(bid: int) -> None:
        if bid in visited or bid not in by_id:
            return
        visited.add(bid)
        bb = by_id[bid]
        for s in bb.succs:
            dfs(s)
        order.append(bb)

    dfs(entry.bb_id)
    return order



def _rpo_blocks(fn: LIRFunction) -> list[LIRBlock]:
    """Return reachable blocks in reverse postorder (matching cmpbep_bb_iter_rpo_init 0x1d97f00)."""
    return list(reversed(_postorder_blocks(fn)))


def _is_pure_for_shortcircuit(n: LIRNode) -> bool:
    """Purity check matching cmpbep_node_is_pure + LD_VAR/LD_BUF_BASE guard (0x1d39204..0x1d39264)."""
    if n.st == 2 or n.op == "PHI":
        return False
    if n.op in _FORBIDDEN_IFCONV_OPS:
        return False
    if n.op.startswith("op_"):
        try:
            if int(n.op[3:]) >= 195 and n.op not in ("op_220", "op_222"):
                return False
        except ValueError:
            pass
    return True


def _fold_shortcircuit_branches(fn: LIRFunction, cached_src: dict[int, Optional[LIRNode]]) -> bool:
    """Phase 1 of conditional_select (0x1d38ee0..0x1d396e4): fold short-circuit && / || branches."""
    changed = False
    entry = fn.entry_block()
    entry_id = entry.bb_id if entry is not None else -1
    exit_ids = {b.bb_id for b in fn.blocks if not b.succs}
    idom = _compute_idom(fn)
    deleted: set[int] = set()

    for bb in _rpo_blocks(fn):
        if bb.bb_id in deleted or bb.bb_id == entry_id or bb.bb_id in exit_ids:
            continue
        if len(bb.nodes) >= 9 or len(bb.succs) != 2:
            continue
        preds_map = fn.preds_map()
        preds = preds_map.get(bb.bb_id, [])
        if len(preds) != 1:
            continue
        pred = fn.block_by_id(preds[0])
        if pred is None or pred.bb_id in deleted or len(pred.succs) != 2:
            continue

        s0_p, s1_p = pred.succs[0], pred.succs[1]
        if s0_p == s1_p:
            continue
        other_id = s1_p if s0_p == bb.bb_id else s0_p
        if s0_p == bb.bb_id:
            # pred goes to bb when false (succs[0]) -> requires bb.succs[1] == other -> OR (0x7c)
            if bb.succs[1] != other_id:
                continue
            target_id = bb.succs[0]
            comb_op = "OR"
        else:
            # pred goes to bb when true (succs[1]) -> requires bb.succs[0] == other -> AND (0x7f)
            if bb.succs[0] != other_id:
                continue
            target_id = bb.succs[1]
            comb_op = "AND"

        other_bb = fn.block_by_id(other_id)
        target_bb = fn.block_by_id(target_id)
        if other_bb is None or target_bb is None:
            continue
        if any(not _is_pure_for_shortcircuit(n) for n in bb.nodes):
            continue

        # Check node budget: pred + bb + other + target <= _MAX_NODES_IN_BB (0x1d39378..0x1d393a8)
        if len(pred.nodes) + len(bb.nodes) + len(other_bb.nodes) + len(target_bb.nodes) > _MAX_NODES_IN_BB:
            continue

        # Verify PHIs in `other_bb` have identical (or bit-equal CONST) incoming values from `pred` and `bb` (0x1d392a0..0x1d39374)
        other_preds = preds_map.get(other_id, [])
        if pred.bb_id not in other_preds or bb.bb_id not in other_preds:
            continue
        p_idx = other_preds.index(pred.bb_id)
        b_idx = other_preds.index(bb.bb_id)
        nmap_sc = fn.node_map()
        phi_ok = True
        for pn in other_bb.nodes:
            if pn.op != "PHI":
                continue
            if pn.phi_preds is not None and len(pn.phi_preds) == len(pn.args) and pred.bb_id in pn.phi_preds and bb.bb_id in pn.phi_preds:
                pi = pn.phi_preds.index(pred.bb_id)
                bi = pn.phi_preds.index(bb.bb_id)
            else:
                pi, bi = p_idx, b_idx
            if pi >= len(pn.args) or bi >= len(pn.args):
                phi_ok = False
                break
            # 0x1d39300..0x1d39368: libGLES_mali.so requires BOTH incoming PHI
            # values (from pred and bb) to be CONST (0x36) with identical lane bits;
            # identical non-CONST SSA values are rejected (b.ne 0x1d38f30).
            rp = nmap_sc.get(pn.args[pi])
            rb = nmap_sc.get(pn.args[bi])
            if not (
                rp is not None and rb is not None
                and rp[1].op == "CONST" and rb[1].op == "CONST"
                and rp[1].ty == rb[1].ty
                and rp[1].imm_text == rb[1].imm_text
                and rp[1].const_lanes == rb[1].const_lanes
            ):
                phi_ok = False
                break
        if not phi_ok:
            continue

        cond_pred = _branch_source(pred, fn, idom, cached_src)
        cond_bb = _branch_source(bb, fn, idom, cached_src)
        if cond_pred is None or cond_bb is None:
            continue

        # Move non-PHI nodes from bb -> pred (0x1d393cc..0x1d39454)
        for nd in list(bb.nodes):
            if nd.op != "PHI":
                _move_node_to_bb(nd, bb, pred)

        # Match selector bitwidths via op_33 if needed (0x1d39488..0x1d394dc)
        cp = _parse_ty(cond_pred.ty)
        cb = _parse_ty(cond_bb.ty)
        if cp and cb and cp[2] != cb[2]:
            if cp[2] < cb[2]:
                w_ty = f"v{cp[0]}b{cb[2]}" if cp[0] > 1 else f"b{cb[2]}"
                cond_pred = LIRNode(uid=fn.alloc_uid(), op="op_33", ty=w_ty, args=[cond_pred.uid])
                pred.nodes.append(cond_pred)
            else:
                w_ty = f"v{cb[0]}b{cp[2]}" if cb[0] > 1 else f"b{cp[2]}"
                cond_bb = LIRNode(uid=fn.alloc_uid(), op="op_33", ty=w_ty, args=[cond_bb.uid])
                pred.nodes.append(cond_bb)

        comb = LIRNode(uid=fn.alloc_uid(), op=comb_op, ty=cond_pred.ty, args=[cond_pred.uid, cond_bb.uid])
        pred.nodes.append(comb)
        pred.cond_uid = comb.uid
        cached_src[pred.bb_id] = comb

        # Fix PHIs in `other_bb` (drop edge from `bb`) and `target_bb` (replace `bb` -> `pred`)
        dropped_uids: list[int] = []
        for pn in other_bb.nodes:
            if pn.op == "PHI" and b_idx < len(pn.args):
                pop_i = pn.phi_preds.index(bb.bb_id) if (pn.phi_preds is not None and len(pn.phi_preds) == len(pn.args) and bb.bb_id in pn.phi_preds) else b_idx
                dropped_uids.append(pn.args.pop(pop_i))
                if pn.phi_preds is not None and pop_i < len(pn.phi_preds):
                    pn.phi_preds.pop(pop_i)
        if dropped_uids:
            uc_after = fn.use_counts()
            nmap_after = fn.node_map()
            for du in dropped_uids:
                if uc_after.get(du, 0) == 0 and du in nmap_after and nmap_after[du][1].op == "CONST":
                    nmap_after[du][1].st = 2
        for pn in target_bb.nodes:
            if pn.op == "PHI" and pn.phi_preds is not None:
                pn.phi_preds = [pred.bb_id if pb == bb.bb_id else pb for pb in pn.phi_preds]
        pred.succs = [target_id if s == bb.bb_id else s for s in pred.succs]

        deleted.add(bb.bb_id)
        fn.blocks = [blk for blk in fn.blocks if blk.bb_id != bb.bb_id]
        changed = True
    return changed



_LT_LE_PREDS = frozenset({
    "OpFOrdLessThan", "OpFOrdLessThanEqual", "OpFUnordLessThan", "OpFUnordLessThanEqual",
    "OpSLessThan", "OpSLessThanEqual", "OpULessThan", "OpULessThanEqual",
})
_GT_GE_PREDS = frozenset({
    "OpFOrdGreaterThan", "OpFOrdGreaterThanEqual", "OpFUnordGreaterThan", "OpFUnordGreaterThanEqual",
    "OpSGreaterThan", "OpSGreaterThanEqual", "OpUGreaterThan", "OpUGreaterThanEqual",
})


def _const_scalar_val(nd: LIRNode) -> Optional[float]:
    if nd.op != "CONST" or not nd.imm_text or nd.ty.startswith("v"):
        return None
    try:
        return float(nd.imm_text.split()[0])
    except ValueError:
        return None


def _cmp_pred_tag(nd: LIRNode) -> Optional[str]:
    for t in nd.tags:
        if t.startswith("cse_pred:"):
            return t[9:]
    return None


def _try_rotate_range_branches(fn: LIRFunction, idom: dict[int, Optional[int]], cached_src: dict[int, Optional[LIRNode]]) -> bool:
    """Nested monotonic range-branch rotation (conditional_select 0x1d38ee0..0x1d39dd0).

    When head branches on `x < c1` (or `<=, >, >=`) to `(inner, outer_arm)` and `inner`
    (single pred `head`, pure nodes, combined size <= _MAX_NODES_IN_BB) branches on the
    same `x` and same predicate against `c2` to `(inner_s0, inner_s1)` with monotonic
    thresholds (e.g. `c1 < c2` for `x < c` on the false branch `succs[0]`), hoist
    `inner`'s nodes into `head`, combine `c_head OR NOT(c_inner)` (op_126 + op_127),
    redirect `head -> [inner_s1, inner]`, `inner -> [inner_s0, outer_arm]` using `c_head`,
    and if `inner_s0` and `outer_arm` share a common join block with PHIs, create a new
    pre-merge block at `fn.blocks[0]` splitting those two incoming PHI edges.
    """
    changed = False
    preds_map = fn.preds_map()
    nmap = fn.node_map()
    for head in list(fn.blocks):
        if len(head.succs) != 2:
            continue
        c_head = _branch_source(head, fn, idom, cached_src)
        if c_head is None or c_head.op not in ("FCMP", "ICMP") or len(c_head.args) != 2:
            continue
        p_head = _cmp_pred_tag(c_head)
        if p_head not in _LT_LE_PREDS and p_head not in _GT_GE_PREDS:
            continue
        rhs_h_rec = nmap.get(c_head.args[1])
        if rhs_h_rec is None:
            continue
        val_h = _const_scalar_val(rhs_h_rec[1])
        if val_h is None:
            continue

        for branch_idx in (0, 1):
            inner_id = head.succs[branch_idx]
            outer_id = head.succs[1 - branch_idx]
            inner = fn.block_by_id(inner_id)
            outer = fn.block_by_id(outer_id)
            if inner is None or outer is None or inner.bb_id == head.bb_id or outer.bb_id == head.bb_id:
                continue
            if len(inner.succs) != 2 or preds_map.get(inner.bb_id, []) != [head.bb_id]:
                continue
            if len(head.nodes) + len(inner.nodes) > _MAX_NODES_IN_BB:
                continue
            if any(n.op in _FORBIDDEN_IFCONV_OPS or n.op == "PHI" for n in inner.nodes if n.st != 2):
                continue
            c_inner = _branch_source(inner, fn, idom, cached_src)
            if c_inner is None or c_inner.op != c_head.op or len(c_inner.args) != 2:
                continue
            if c_inner.args[0] != c_head.args[0] or _cmp_pred_tag(c_inner) != p_head:
                continue
            rhs_i_rec = nmap.get(c_inner.args[1])
            if rhs_i_rec is None:
                continue
            val_i = _const_scalar_val(rhs_i_rec[1])
            if val_i is None or val_h == val_i:
                continue
            # 0x1d39118..0x1d39148: (val_h > val_i) == ((head.succs[0] != inner) ^ is_lt_le)
            # Wait: in 658a81eb84a8, head.succs[0]==inner (branch_idx==0), p_head=OpFOrdLessThan,
            # val_h=50 < val_i=500 -> val_h > val_i is False. So is_gt_ge == (branch_idx==1) when val_h < val_i.
            is_gt = val_h > val_i
            is_lt_pred = p_head in _LT_LE_PREDS
            expected = (branch_idx == 1) ^ (not is_lt_pred)
            if is_gt != expected:
                continue

            # Only handle the verified branch_idx == 0 (else-if on false branch) case
            if branch_idx != 0:
                continue
            inner_s0 = fn.block_by_id(inner.succs[0])
            inner_s1 = fn.block_by_id(inner.succs[1])
            if inner_s0 is None or inner_s1 is None:
                continue

            # Move all nodes from inner to head
            for nd in list(inner.nodes):
                _move_node_to_bb(nd, inner, head)
            # Build NOT(c_inner) and OR(c_head, NOT(c_inner)) in head
            not_ci = LIRNode(uid=fn.alloc_uid(), op="op_126", ty=c_inner.ty, args=[c_inner.uid])
            comb = LIRNode(uid=fn.alloc_uid(), op="op_127", ty=c_head.ty, args=[c_head.uid, not_ci.uid])
            head.nodes.append(not_ci)
            head.nodes.append(comb)
            head.cond_uid = comb.uid
            cached_src[head.bb_id] = comb

            # Rewire head -> [inner_s1, inner], inner -> [inner_s0, outer]
            head.succs = [inner_s1.bb_id, inner.bb_id]
            inner.succs = [inner_s0.bb_id, outer.bb_id]
            inner.cond_uid = c_head.uid
            cached_src[inner.bb_id] = c_head

            # If inner_s0 and outer share a common single successor join with PHIs, create pre-merge block
            if (
                len(inner_s0.succs) == 1
                and len(outer.succs) == 1
                and inner_s0.succs[0] == outer.succs[0]
            ):
                join = fn.block_by_id(inner_s0.succs[0])
                if join is not None:
                    new_bb_id = max(fn.next_bb_id, max((b.bb_id for b in fn.blocks), default=0) + 1)
                    fn.next_bb_id = new_bb_id + 1
                    new_bb = LIRBlock(bb_id=new_bb_id, succs=[join.bb_id])
                    fn.blocks.insert(0, new_bb)
                    inner_s0.succs = [new_bb.bb_id]
                    outer.succs = [new_bb.bb_id]
                    # Split PHIs in join
                    join_phis = [n for n in join.nodes if n.op == "PHI" and n.st != 2]
                    for phi in join_phis:
                        if phi.phi_preds is not None and inner_s0.bb_id in phi.phi_preds and outer.bb_id in phi.phi_preds:
                            idx_s0 = phi.phi_preds.index(inner_s0.bb_id)
                            idx_ou = phi.phi_preds.index(outer.bb_id)
                            v_s0 = phi.args[idx_s0]
                            v_ou = phi.args[idx_ou]
                            new_phi = LIRNode(
                                uid=fn.alloc_uid(),
                                op="PHI",
                                ty=phi.ty,
                                args=[v_s0, v_ou],
                                phi_preds=[inner_s0.bb_id, outer.bb_id],
                            )
                            new_bb.nodes.insert(0, new_phi)
                            # Update join's PHI: remove inner_s0 & outer, append new_bb
                            rem_args = []
                            rem_preds = []
                            for a, p in zip(phi.args, phi.phi_preds):
                                if p not in (inner_s0.bb_id, outer.bb_id):
                                    rem_args.append(a)
                                    rem_preds.append(p)
                            rem_args.append(new_phi.uid)
                            rem_preds.append(new_bb.bb_id)
                            phi.args = rem_args
                            phi.phi_preds = rem_preds
            changed = True
            preds_map = fn.preds_map()
            nmap = fn.node_map()
            break
    return changed


def run_conditional_select(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Upstream-structured conditional_select pass (0x1d38e30)."""
    changed = False
    # 0x1d38e8c..0x1d38e9c: stage == 4 (compute) uses max_weight = 8, else 20 (0x14)
    max_weight = 8 if cfg.stage == "compute" else 20
    for fn in mod.functions:
        cached_src: dict[int, Optional[LIRNode]] = {}
        if _fold_shortcircuit_branches(fn, cached_src):
            changed = True
        # Phase 2: Postorder diamond / triangle if-conversion (0x1d39d68..0x1d3a87c)
        idom = _compute_idom(fn)
        # Pre-seed branch sources BEFORE try_rewrite_discard appends CONST.b16 0 (0x0),
        # since upstream runs try_rewrite_discard in postorder after inner blocks read head's cond.
        for _b in fn.blocks:
            if len(_b.succs) == 2 and _b.bb_id not in cached_src:
                _branch_source(_b, fn, idom, cached_src)
        discard_heads = _try_ifconv_discard(fn, idom, cached_src)
        if discard_heads:
            changed = True
        nmap_all = fn.node_map()
        global_uses = fn.use_counts()

        # Pre-seed local branch sources for 2-succ blocks with a single unambiguous local bool node
        local_unused_bools: dict[int, list[LIRNode]] = {}
        for _b in fn.blocks:
            used_in_b = {a for x in _b.nodes if x.st != 2 for a in x.args}
            unused_b = [
                n for n in _b.nodes
                if n.st != 2 and n.ty in ("b8", "b16", "b32") and n.uid not in used_in_b
            ]
            local_unused_bools[_b.bb_id] = unused_b

        # Resolve paired op_126(c) chains: if a 2-succ block `h` has join PHI flowing into a
        # downstream 2-succ block whose local condition is op_126(c), then `h` branches on `c`.
        # First collect blocks whose sole local unused bool is op_126(c)
        not_cond_by_phi: dict[int, LIRNode] = {}
        for _b in fn.blocks:
            if len(_b.succs) != 2:
                continue
            ub = local_unused_bools.get(_b.bb_id, [])
            if len(ub) == 1 and ub[0].op == "op_126" and len(ub[0].args) == 1:
                inner_r = nmap_all.get(ub[0].args[0])
                if inner_r is not None:
                    # Find PHIs in _b's immediate join (succs[0] or succs[1])
                    for sid in _b.succs:
                        sb = fn.block_by_id(sid)
                        if sb:
                            for pn in sb.nodes:
                                if pn.op == "PHI":
                                    for pa in pn.args:
                                        not_cond_by_phi[pa] = inner_r[1]
        for _b in fn.blocks:
            if len(_b.succs) != 2 or _b.bb_id in cached_src or len(local_unused_bools.get(_b.bb_id, [])) == 1:
                continue
            for sid in _b.succs:
                sb = fn.block_by_id(sid)
                if sb:
                    for pn in sb.nodes:
                        if pn.op == "PHI" and pn.uid in not_cond_by_phi:
                            cand = not_cond_by_phi[pn.uid]
                            if cand.uid in nmap_all:
                                # Only bind if cand is in _b or dominates _b
                                cbb = nmap_all[cand.uid][0].bb_id
                                if cand.op not in ("op_33", "op_36") and len(local_unused_bools.get(cbb, [])) >= 2:
                                    cur = _b.bb_id
                                    while cur is not None:
                                        if cur == cbb:
                                            cached_src[_b.bb_id] = cand
                                            break
                                        cur = idom.get(cur)

        # Resolve ordered multi-ICMP dispatch chains (e.g. switch/if-else ladder on same value):
        # if a dominating block has k >= 2 unused ICMPs [c0..ck-1] comparing the same LHS against
        # distinct constants, assign c0..ck-1 in order to consecutive 2-succ triangle heads.
        for dom_b in fn.blocks:
            icmps = [
                n for n in local_unused_bools.get(dom_b.bb_id, [])
                if n.op == "ICMP" and len(n.args) == 2 and global_uses.get(n.uid, 0) == 0
            ]
            if len(icmps) < 2:
                continue
            # Group by shared LHS arg[0]
            by_lhs: dict[int, list[LIRNode]] = {}
            for ic in icmps:
                by_lhs.setdefault(ic.args[0], []).append(ic)
            for lhs_u, group in by_lhs.items():
                if len(group) < 2:
                    continue
                k = len(group)
                # Find chains of length k starting at any 2-succ block dominated by dom_b
                # where each step goes head -> join (succs[0]) and succs[1] -> join
                dom_map = fn.compute_dominators()
                visited_starts: set[int] = set()
                for cand_b in reversed(fn.blocks):
                    if cand_b.bb_id in visited_starts or dom_b.bb_id not in dom_map.get(cand_b.bb_id, set()):
                        continue
                    chain: list[LIRBlock] = []
                    cur_b: Optional[LIRBlock] = cand_b
                    while cur_b is not None and len(chain) < k:
                        if len(cur_b.succs) != 2 or cur_b.bb_id in cached_src:
                            break
                        if local_unused_bools.get(cur_b.bb_id):
                            break
                        s0 = fn.block_by_id(cur_b.succs[0])
                        s1 = fn.block_by_id(cur_b.succs[1])
                        if s0 is None or s1 is None:
                            break
                        if len(s1.succs) == 1 and s1.succs[0] == s0.bb_id:
                            chain.append(cur_b)
                            cur_b = s0
                        else:
                            break
                    if len(chain) == k:
                        for cb, ic_node in zip(chain, group):
                            cached_src[cb.bb_id] = ic_node
                            visited_starts.add(cb.bb_id)

        if _try_rotate_range_branches(fn, idom, cached_src):
            changed = True
            idom = _compute_idom(fn)

        # Pre-seed remaining 2-succ blocks
        for _b in fn.blocks:
            if len(_b.succs) == 2 and _b.bb_id not in cached_src:
                _branch_source(_b, fn, idom, cached_src)
        deleted_ids: set[int] = set()
        for head in _postorder_blocks(fn):
            if head.bb_id in deleted_ids or head.bb_id in discard_heads or len(head.succs) != 2:
                continue
            cond = _branch_source(head, fn, idom, cached_src)
            if cond is None:
                continue
            s0_id, s1_id = head.succs[0], head.succs[1]
            if s0_id == head.bb_id or s1_id == head.bb_id:
                continue
            if s0_id in deleted_ids or s1_id in deleted_ids:
                continue
            s0 = fn.block_by_id(s0_id)
            s1 = fn.block_by_id(s1_id)
            if s0 is None or s1 is None:
                continue

            preds_map = fn.preds_map()
            true_bb: Optional[LIRBlock] = None
            false_bb: Optional[LIRBlock] = None
            join: Optional[LIRBlock] = None

            if s0_id == s1_id:
                join = s0
            elif len(s1.succs) == 1 and s1.succs[0] == s0_id:
                join = s0
                true_bb = s1
            elif len(s0.succs) == 1 and s0.succs[0] == s1_id:
                join = s1
                false_bb = s0
            elif len(s0.succs) == 1 and len(s1.succs) == 1 and s0.succs[0] == s1.succs[0]:
                join = fn.block_by_id(s0.succs[0])
                true_bb = s1
                false_bb = s0
            else:
                continue

            if join is None or join.bb_id in deleted_ids:
                continue
            join_preds = preds_map.get(join.bb_id, [])
            if len(join_preds) != 2:
                continue
            if true_bb is not None and not _can_speculate_arm(true_bb, head.bb_id, preds_map):
                continue
            if false_bb is not None and not _can_speculate_arm(false_bb, head.bb_id, preds_map):
                continue

            # Upstream bb->num_nodes (bb + 0xc4) counts all nodes in bb's list (including [st=2] tombstones)
            total_nodes = (
                len(head.nodes)
                + len(join.nodes)
                + (len(true_bb.nodes) if true_bb else 0)
                + (len(false_bb.nodes) if false_bb else 0)
            )
            if total_nodes > _MAX_NODES_IN_BB:
                continue

            # Compute speculative weights for join PHIs (0x1d3a0dc..0x1d3a2c8)
            phis = [n for n in join.nodes if n.op == "PHI"]
            true_nodes = {n.uid: n for n in true_bb.nodes} if true_bb else {}
            false_nodes = {n.uid: n for n in false_bb.nodes} if false_bb else {}
            true_pred_id = true_bb.bb_id if true_bb is not None else head.bb_id
            false_pred_id = false_bb.bb_id if false_bb is not None else head.bb_id

            # Upstream (0x1d3a0dc..0x1d3a2c8) accumulates by PHI operand slot (w20 for arg[0],
            # w19 for arg[1]) using a single shared visited marker, and aborts as soon as either
            # reaches max_weight (b.hs).
            w0 = 0
            w1 = 0
            vis_w: set[int] = set()
            for phi in phis:
                if len(phi.args) != 2:
                    continue
                a0, a1 = phi.args[0], phi.args[1]
                if true_bb is not None and a0 in true_nodes:
                    w0 += _calc_op_weight(a0, true_bb, true_nodes, vis_w)
                elif false_bb is not None and a0 in false_nodes:
                    w0 += _calc_op_weight(a0, false_bb, false_nodes, vis_w)
                if true_bb is not None and a1 in true_nodes:
                    w1 += _calc_op_weight(a1, true_bb, true_nodes, vis_w)
                elif false_bb is not None and a1 in false_nodes:
                    w1 += _calc_op_weight(a1, false_bb, false_nodes, vis_w)
                if w0 >= max_weight or w1 >= max_weight:
                    break
            if w0 >= max_weight or w1 >= max_weight:
                continue

            # Replace each PHI in join with op_166 (MUX) (0x1d3a320..0x1d3a470)
            for phi in phis:
                if len(phi.args) != 2:
                    continue
                a0, a1 = phi.args[0], phi.args[1]
                if (
                    phi.phi_preds is not None
                    and len(phi.phi_preds) == 2
                    and set(phi.phi_preds) == {true_pred_id, false_pred_id}
                    and true_pred_id != false_pred_id
                ):
                    if phi.phi_preds[0] == true_pred_id:
                        v_true, v_false = a0, a1
                    else:
                        v_true, v_false = a1, a0
                elif true_bb is not None and a0 in true_nodes:
                    v_true, v_false = a0, a1
                elif true_bb is not None and a1 in true_nodes:
                    v_true, v_false = a1, a0
                elif false_bb is not None and a0 in false_nodes:
                    v_true, v_false = a1, a0
                elif false_bb is not None and a1 in false_nodes:
                    v_true, v_false = a0, a1
                else:
                    v_true = a0 if join_preds[0] == true_pred_id else a1
                    v_false = a1 if join_preds[0] == true_pred_id else a0
                sel = _transform_selector(fn, head, cond, phi.ty)
                mux = LIRNode(uid=fn.alloc_uid(), op="op_166", ty=phi.ty, args=[v_true, v_false, sel.uid], tags={"no_fmf"})
                # cmpbep_build_node3 appends mux to tail of join; cmpbep_node_replace hoists before earliest same-BB user
                join.nodes.append(mux)
                first_use = next(
                    (idx for idx, x in enumerate(join.nodes[:-1]) if x.st != 2 and x.op != "PHI" and phi.uid in x.args),
                    None,
                )
                fn.replace_all_uses(phi.uid, mux.uid)
                if first_use is not None:
                    _list_move_up_before(join, first_use, mux)
                # cmpbep_node_remove turns dead phi into UNDEF [st=2] at tail of join
                join.nodes.remove(phi)
                phi.op = "UNDEF"
                phi.args = []
                phi.st = 2
                join.nodes.append(phi)

            # Redirect predecessors of head -> join
            for b in fn.blocks:
                if b.bb_id in deleted_ids or b.bb_id in (head.bb_id, true_bb.bb_id if true_bb else -1, false_bb.bb_id if false_bb else -1):
                    continue
                if head.bb_id in b.succs:
                    b.succs = [join.bb_id if s == head.bb_id else s for s in b.succs]

            # Track cdep edges across head and join before moving nodes (0x1d3a4dc..0x1d3a5bc)
            from mali_r54p3_cmpbe.passes.cfg_legalize import CdepTracker as _CfgCdepTracker, cdep_tracker_add as _cfg_cdep_add
            _cdep_tr = _CfgCdepTracker()
            _uid_map_all = {x.uid: x for b in fn.blocks for x in b.nodes if x.st != 2}
            for _nd in head.nodes:
                if _nd.st != 2:
                    _cfg_cdep_add(_cdep_tr, _nd, _uid_map_all)
            for _nd in join.nodes:
                if _nd.st != 2:
                    _cfg_cdep_add(_cdep_tr, _nd, _uid_map_all)

            # Move nodes from head, true_bb, false_bb into join (0x1d3a5ac..0x1d3a778)
            head_phis = [n for n in head.nodes if n.op == "PHI"]
            head_rest = [n for n in head.nodes if n.op != "PHI"]
            for p in head_phis:
                head.nodes.remove(p)
                p.args.reverse()
                if p.phi_preds is not None:
                    p.phi_preds.reverse()
                join.nodes.insert(0, p)
            uc_after_mux = fn.use_counts()
            all_arg_refs = {a for b in fn.blocks for x in b.nodes for a in x.args}
            other_cond_uids = {
                ob.cond_uid
                for ob in fn.blocks
                if ob.bb_id != head.bb_id and ob.bb_id not in deleted_ids and ob.cond_uid is not None
            }
            for nd in list(head_rest):
                if (
                    nd.uid == head.cond_uid
                    and nd.op in ("op_33", "op_36")
                    and uc_after_mux.get(nd.uid, 0) == 0
                    and nd.uid not in all_arg_refs
                    and nd.uid not in other_cond_uids
                ):
                    head.nodes = [x for x in head.nodes if x.uid != nd.uid]
                    continue
                _move_node_to_bb(nd, head, join)
            if true_bb is not None:
                for nd in list(true_bb.nodes):
                    _move_node_to_bb(nd, true_bb, join)
            if false_bb is not None:
                for nd in list(false_bb.nodes):
                    _move_node_to_bb(nd, false_bb, join)

            step_del = {head.bb_id}
            if true_bb is not None:
                step_del.add(true_bb.bb_id)
            if false_bb is not None:
                step_del.add(false_bb.bb_id)
            deleted_ids.update(step_del)
            fn.blocks = [b for b in fn.blocks if b.bb_id not in step_del]
            changed = True
    return changed


class CdepTracker:
    """Control- and memory-dependency tracker for speculative if-conversion (0x1d5f320..0x1d5ff70)."""

    def __init__(self) -> None:
        self.tracked: list[LIRNode] = []

    def add(self, node: LIRNode) -> None:
        """Register a node in the dependency tracker (cmpbep_cdep_tracker_add 0x1d5f340)."""
        self.tracked.append(node)

    @staticmethod
    def do_memory_operations_depend_on_each_other(a: LIRNode, b: LIRNode) -> bool:
        """Conservative memory hazard check between two memory ops (0x1d5ff70)."""
        mem_writes = {"ST_BUF", "ATOMIC", "op_216", "op_236", "op_223", "BLEND"}
        return a.op in mem_writes or b.op in mem_writes

    def do_nodes_depend_on_each_other(self, a: LIRNode, b: LIRNode) -> bool:
        """Check data or memory dependency between two nodes (0x1d5f5d0)."""
        if a.uid in b.args or b.uid in a.args:
            return True
        return self.do_memory_operations_depend_on_each_other(a, b)

    def check_cdep_preds_for_dependencies(self, node: LIRNode) -> bool:
        """Check whether node depends on any previously tracked control-dependent op (0x1d5f920)."""
        return any(self.do_nodes_depend_on_each_other(prev, node) for prev in self.tracked)


def swizzle_scalar_to_vec(fn: LIRFunction, scalar_uid: int, vec_ty: str) -> LIRNode:
    """Broadcast a scalar selector to vector type via splat EXTRACT_0 (0x1da3cd0)."""
    width = int(vec_ty[1]) if vec_ty.startswith("v") and len(vec_ty) > 1 and vec_ty[1].isdigit() else 1
    return LIRNode(
        uid=fn.alloc_uid(),
        op="EXTRACT_0",
        ty=vec_ty,
        args=[scalar_uid],
        swizzle=[0] * width,
        tags={"splat"},
    )
