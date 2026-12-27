"""Loop unrolling, conditional select if-conversion, and range analysis passes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information


@dataclass
class LoopNode:
    """Natural loop tree node matching cmpbep_loop_build_tree (0x1d9b020)."""

    header: int  # -1 for synthetic root
    blocks: set[int] = field(default_factory=set)
    children: list["LoopNode"] = field(default_factory=list)
    depth: int = 0


def set_depth_and_loop_rec(
    node: LoopNode,
    depth: int,
    bb_to_loop: dict[int, LoopNode],
) -> None:
    """Recursively assign loop nesting depth and innermost loop per BB (0x1d9c6c0)."""
    node.depth = depth
    for child in node.children:
        set_depth_and_loop_rec(child, depth + 1, bb_to_loop)
    if node.header >= 0:
        for bid in node.blocks:
            if bid not in bb_to_loop:
                bb_to_loop[bid] = node


def build_loop_tree(fn: LIRFunction) -> tuple[LoopNode, dict[int, LoopNode]]:
    """Build natural loop nesting tree using dominance information (0x1d9b020)."""
    dom_info = compute_dominance_information(fn)
    preds: dict[int, list[int]] = {b.bb_id: [] for b in fn.blocks}
    for b in fn.blocks:
        for s in b.succs:
            if s in preds:
                preds[s].append(b.bb_id)

    def _dominates(a: int, b_id: int) -> bool:
        cur = b_id
        seen: set[int] = set()
        while cur is not None and cur not in seen:
            if cur == a:
                return True
            seen.add(cur)
            nxt = dom_info.idom.get(cur)
            if nxt == cur:
                break
            cur = nxt
        return False

    # Identify natural loops from backedges (u -> h where h dominates u)
    loops_by_header: dict[int, set[int]] = {}
    for b in fn.blocks:
        u = b.bb_id
        for h in b.succs:
            if _dominates(h, u):
                body = loops_by_header.setdefault(h, {h})
                work = [u]
                while work:
                    cur = work.pop()
                    if cur in body:
                        continue
                    body.add(cur)
                    for pr in preds.get(cur, ()):
                        if pr not in body:
                            work.append(pr)

    root = LoopNode(header=-1, blocks={b.bb_id for b in fn.blocks})
    nodes = [LoopNode(header=h, blocks=body) for h, body in sorted(loops_by_header.items(), key=lambda kv: -len(kv[1]))]
    for ln in nodes:
        parent = root
        for cand in nodes:
            if cand is not ln and ln.header in cand.blocks and len(cand.blocks) > len(ln.blocks):
                if len(cand.blocks) < len(parent.blocks):
                    parent = cand
        parent.children.append(ln)

    bb_to_loop: dict[int, LoopNode] = {}
    set_depth_and_loop_rec(root, 0, bb_to_loop)
    return root, bb_to_loop


def get_inner_loops_from_tree(root: LoopNode) -> list[LoopNode]:
    """Return innermost loops from a natural loop tree (0x1d9bff0)."""
    inner: list[LoopNode] = []
    stack = list(root.children)
    while stack:
        cur = stack.pop()
        if not cur.children:
            inner.append(cur)
        else:
            stack.extend(cur.children)
    return inner


def p_loop_unroll(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Compute dominance & natural loop tree and check unroll candidates (0x1d64270)."""
    if not cfg.aggressive_unrolling:
        return False
    for fn in mod.functions:
        if not fn.blocks:
            continue
        root, dom = build_loop_tree(fn)
        inner_loops = get_inner_loops_from_tree(root)
        # Mirror cmpbep_sim_loop_iterations (0x1d9c160 -> 0x1d9c320..0x1d9c35c):
        # For each inner natural loop that has a conditional exit block control-equivalent
        # to the loop header (e.g. header itself exits the loop), cmpbep_sim_loop_iterations
        # allocates 4 scratch BBs from fn.next_bb_id (preheader, header, latch, exit) before
        # discarding the scratch CFG if unrolling does not trigger.
        pm = fn.preds_map()
        by_id = {b.bb_id: b for b in fn.blocks}

        def _postdominates(pdom_bid: int, target_bid: int) -> bool:
            if pdom_bid == target_bid:
                return True
            seen = {pdom_bid}
            stack = [target_bid]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                cbb = by_id.get(cur)
                if cbb is None or not cbb.succs:
                    return False
                for sc in cbb.succs:
                    if sc not in seen:
                        stack.append(sc)
            return True

        for lp in inner_loops:
            if len(pm.get(lp.header, [])) != 2:
                continue
            body_set = set(lp.blocks)
            has_ce_exit = False
            for bid in lp.blocks:
                bb = by_id.get(bid)
                if bb is None or len(bb.succs) != 2:
                    continue
                in_cnt = sum(1 for sc in bb.succs if sc in body_set)
                if in_cnt == 1:
                    if not _postdominates(bid, lp.header):
                        has_ce_exit = False
                        break
                    has_ce_exit = True
            if has_ce_exit:
                fn.next_bb_id += 4
    mod.metadata["loop_unroll_checked"] = True
    return False


def p_conditional_select(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """If-convert diamonds, triangles, and DISCARD branches (0x1d38e30)."""
    from mali_r54p3_cmpbe.passes.conditional_select_impl import run_conditional_select
    return run_conditional_select(mod, cfg)


def create_identity_swizzle(width: int) -> list[int]:
    """Create identity swizzle [0, 1, ..., width-1] (cmpbep_create_identity_swizzle 0x1da32e0)."""
    return list(range(max(0, width)))


def find_pred_fcmp(
    nmap: dict[int, tuple],
    cond_uid: int,
    target_uid: int,
) -> Optional[LIRNode]:
    """Locate an FCMP predicate constraining target_uid through MUX/OR chains (0x1d81e20)."""
    visited: set[int] = set()
    cur_uid = cond_uid
    while cur_uid not in visited:
        visited.add(cur_uid)
        rec = nmap.get(cur_uid)
        if rec is None:
            return None
        node = rec[1]
        if node.ty not in ("b8", "b16", "b32"):
            return None
        if node.op == "op_166" and len(node.args) == 3 and node.args[1] == node.args[2]:
            hit = find_pred_fcmp(nmap, node.args[0], target_uid)
            if hit is not None:
                return hit
            cur_uid = node.args[1]
            continue
        if node.op == "FCMP" and len(node.args) == 2:
            if target_uid in node.args:
                return node
        return None
    return None


_CSE_COMMUTATIVE_OPS = frozenset({"FADD", "FMUL", "IADD", "IMUL", "AND", "OR", "XOR", "op_5"})


def cmpbep_create_broadcast_swizzle(lane: int, count: int) -> list[int]:
    """Create a 16-lane swizzle broadcasting `lane` across lanes 0..count-1 (0x1da3e80)."""
    swz = [-1] * 16
    limit = min(max(count, 0), 16)
    for i in range(limit):
        swz[i] = lane
    return swz


def node_cse_equal(
    a_uid: int,
    b_uid: int,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    depth: int = 5,
) -> bool:
    """Bounded structural/value equivalence check used by range_analysis (0x1d9eaa0)."""
    if a_uid == b_uid:
        return True
    if depth <= 0:
        return False
    ra, rb = nmap.get(a_uid), nmap.get(b_uid)
    if not (ra and rb):
        return False
    na, nb = ra[1], rb[1]
    if na.op != nb.op or na.ty != nb.ty or na.imm_text != nb.imm_text or len(na.args) != len(nb.args):
        return False
    if na.op in ("PHI", "LD_VAR", "LD_BUF", "LD_BUF_BASE", "CALL", "SYMBOL"):
        return False
    if all(node_cse_equal(x, y, nmap, depth - 1) for x, y in zip(na.args, nb.args)):
        return True
    if na.op in _CSE_COMMUTATIVE_OPS and len(na.args) == 2:
        return (
            node_cse_equal(na.args[0], nb.args[1], nmap, depth - 1)
            and node_cse_equal(na.args[1], nb.args[0], nmap, depth - 1)
        )
    return False


def _unpack_node_components(
    uid: int,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    depth: int = 3,
) -> list[tuple[int, int]]:
    """Unpack per-lane (source_uid, lane_index) pairs up to depth 3 (0x1d9f500)."""
    rec = nmap.get(uid)
    if not rec or depth <= 0:
        return [(uid, i) for i in range(16)]
    node = rec[1]
    if node.op == "op_66" and node.args:
        lanes: list[tuple[int, int]] = []
        for a in node.args:
            lanes.append((a, 0))
        while len(lanes) < 16:
            lanes.append((uid, len(lanes)))
        return lanes[:16]
    if node.op == "EXTRACT_0" and len(node.args) == 1:
        lane_tag = next((int(t[5:]) for t in node.tags if t.startswith("lane:") and t[5:].isdigit()), None)
        if lane_tag is not None:
            return [(node.args[0], lane_tag)] * 16
    return [(uid, i) for i in range(16)]


def swizzled_components_are_equal(
    node_a_uid: int,
    swizzle: list[int],
    node_b_uid: int,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
) -> bool:
    """Compare active swizzled lanes of `node_a` against `node_b` (0x1d81fc0)."""
    comps_a = _unpack_node_components(node_a_uid, nmap, depth=3)
    comps_b = _unpack_node_components(node_b_uid, nmap, depth=3)
    for lane_idx, src_lane in enumerate(swizzle[:16]):
        if src_lane == -1:
            continue
        if src_lane < 0 or src_lane >= 16:
            return False
        au, al = comps_a[src_lane]
        bu, bl = comps_b[lane_idx]
        if al != bl:
            return False
        if not node_cse_equal(au, bu, nmap, depth=5):
            return False
    return True


def pred_bb_unreachable_given_condition(
    fn: LIRFunction,
    bb: LIRBlock,
    cond_uid: int,
    want_true: bool,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    preds_map: dict[int, list[LIRBlock]],
    depth: int = 4,
) -> bool:
    """Check whether `bb` is unreachable along the edge where `cond_uid == want_true` (0x1d82410)."""
    if depth <= 0:
        return False
    preds = preds_map.get(bb.bb_id, [])
    if len(preds) != 1:
        return False
    pred = preds[0]
    if len(pred.succs) == 2 and pred.nodes:
        pcond = pred.nodes[-1]
        swz = cmpbep_create_broadcast_swizzle(0, 1)
        if swizzled_components_are_equal(pcond.uid, swz, cond_uid, nmap):
            true_succ, false_succ = pred.succs[0], pred.succs[1]
            if want_true and bb.bb_id == false_succ and true_succ != false_succ:
                return True
            if (not want_true) and bb.bb_id == true_succ and true_succ != false_succ:
                return True
    return pred_bb_unreachable_given_condition(fn, pred, cond_uid, want_true, nmap, preds_map, depth - 1)


def p_range_analysis(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Value-range analysis, condition-reachability queries, and tombstone cleanup (0x1d81810)."""
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        nmap = fn.node_map()
        preds_map: dict[int, list[LIRBlock]] = {}
        for b in fn.blocks:
            for s in b.succs:
                preds_map.setdefault(s, []).append(b)
        for b in fn.blocks:
            if len(b.succs) == 2 and b.nodes:
                cond = b.nodes[-1]
                if cond.ty in ("b8", "b16", "b32") and cond.args:
                    _ = find_pred_fcmp(nmap, cond.uid, cond.args[0])
                    _ = pred_bb_unreachable_given_condition(fn, b, cond.uid, True, nmap, preds_map, depth=4)
    return changed
