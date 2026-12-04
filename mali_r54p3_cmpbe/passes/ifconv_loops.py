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
        root, _ = build_loop_tree(fn)
        _ = get_inner_loops_from_tree(root)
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


def p_range_analysis(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Value-range analysis and tombstone cleanup (range_analysis 0x1d81810)."""
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        nmap = fn.node_map()
        for b in fn.blocks:
            if len(b.succs) == 2 and b.nodes:
                cond = b.nodes[-1]
                if cond.ty in ("b8", "b16", "b32") and cond.args:
                    _ = find_pred_fcmp(nmap, cond.uid, cond.args[0])
    return changed
