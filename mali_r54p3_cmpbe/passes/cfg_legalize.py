"""Stage 1 & Stage 4 CFG passes: legalize_cfg, split_blocks, bb_sequences, bb_joins."""
from __future__ import annotations

import re
import copy

from dataclasses import dataclass, field
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import (
    DCE_PURE_OPS,
    LIRBlock,
    LIRFunction,
    LIRModule,
    LIRNode,
    PURE_OPS,
    SIDE_EFFECT_OPS,
)

# Default max_nodes_in_bb attribute from cmpbep_attr_get_default_value_uint64 (0x1c9549c).
DEFAULT_MAX_NODES_IN_BB = 1024

_MEMORY_LOAD_OPS: frozenset[str] = frozenset({
    "LD_BUF", "LD_ATTR", "LD_UNIFORM", "LD_TILE",
    "op_214", "op_215", "op_220", "op_222", "op_225", "op_226", "op_227",
})
_MEMORY_STORE_OPS: frozenset[str] = frozenset({
    "ST_BUF", "ST_TILE", "ST_ATTR", "ST_VAR", "ST_IMAGE", "MEMCPY", "op_216", "op_217", "op_219", "op_223",
})
# Implicit-derivative texture ops (0xbc, 0xbd, 0xbf -> op_188, op_189, op_191).
# Mirrors do_nodes_depend_on_each_other (0x1d5f5d0..0x1d5f630): an earlier implicit-deriv
# tex op depends ONLY on a later DISCARD (0x1c); nothing depends on a later implicit-deriv tex op.
_IMPLICIT_DERIV_TEX_OPS: frozenset[str] = frozenset({"op_188", "op_189", "op_191"})

_VOLATILE_OR_BARRIER_OPS: frozenset[str] = frozenset({
    "BARRIER", "DISCARD", "ATEST", "BLEND", "ATOMIC_ADD", "ATOMIC_MIN",
    "ATOMIC_MAX", "ATOMIC_AND", "ATOMIC_OR", "ATOMIC_XOR", "ATOMIC_XCHG",
    "ATOMIC_CMPXCHG", "op_197", "op_205", "op_206", "op_207", "op_208", "op_209", "op_210",
    "op_211", "op_212", "op_213", "op_231", "op_232", "op_236",
})


@dataclass
class DominanceInfo:
    """Dominance analysis results matching cmpbep_dominfo_compute (0x1d98870)."""

    rpo_order: list[int]
    dom: dict[int, set[int]]
    idom: dict[int, int]
    dom_children: dict[int, list[int]]
    df: dict[int, set[int]]


def compute_dominance_information(fn: LIRFunction) -> DominanceInfo:
    """Compute RPO, dominators, immediate dominators, and dominance frontiers.

    Mirrors cmpbep_compute_dominance_information (0x1d98570) and
    cmpbep_dominfo_compute / dominfo_compute (0x1d98870 / 0x1d98930).
    """
    entry = fn.entry_block()
    if entry is None:
        return DominanceInfo([], {}, {}, {}, {})

    vis: set[int] = set()
    post: list[int] = []

    def _dfs(bid: int) -> None:
        if bid in vis:
            return
        vis.add(bid)
        blk = fn.block_by_id(bid)
        if blk is not None:
            for s in blk.succs:
                _dfs(s)
        post.append(bid)

    _dfs(entry.bb_id)
    rpo_order = list(reversed(post))
    for i, bid in enumerate(rpo_order):
        blk = fn.block_by_id(bid)
        if blk is not None:
            blk.rpo_idx = i

    dom = fn.compute_dominators()
    pm = fn.preds_map()
    idom: dict[int, int] = {}
    dom_children: dict[int, list[int]] = {b.bb_id: [] for b in fn.blocks}
    for b in fn.blocks:
        bid = b.bb_id
        if bid == entry.bb_id:
            continue
        strict = dom.get(bid, set()) - {bid}
        if not strict:
            continue
        cand = max(strict, key=lambda d: len(dom.get(d, set())))
        idom[bid] = cand
        dom_children.setdefault(cand, []).append(bid)

    df: dict[int, set[int]] = {b.bb_id: set() for b in fn.blocks}
    for b in fn.blocks:
        preds = pm.get(b.bb_id, [])
        if len(preds) >= 2:
            for p in preds:
                runner: Optional[int] = p
                seen: set[int] = set()
                while runner is not None and runner != idom.get(b.bb_id) and runner not in seen:
                    seen.add(runner)
                    df[runner].add(b.bb_id)
                    runner = idom.get(runner)

    return DominanceInfo(
        rpo_order=rpo_order,
        dom=dom,
        idom=idom,
        dom_children=dom_children,
        df=df,
    )


def common_dominator(dinfo: DominanceInfo, b1: int, b2: int) -> Optional[int]:
    """Find the lowest common dominator of two basic blocks (cmpbep_common_dominator 0x1d97090)."""
    dom1 = dinfo.dom.get(b1)
    dom2 = dinfo.dom.get(b2)
    if not dom1 or not dom2:
        return None
    shared = dom1 & dom2
    if not shared:
        return None
    return max(shared, key=lambda bid: len(dinfo.dom.get(bid, set())))


def cfg_fixup_backedge(fn: LIRFunction) -> bool:
    """Validate and normalize CFG backedges (cmpbep_cfg_fixup_backedge 0x1d979b0).

    Removes unreachable blocks and ensures successor lists reference only
    reachable blocks before dominance calculation.
    """
    entry = fn.entry_block()
    if entry is None:
        return False
    vis: set[int] = set()

    def _walk(bid: int) -> None:
        if bid in vis:
            return
        vis.add(bid)
        blk = fn.block_by_id(bid)
        if blk is not None:
            for s in blk.succs:
                _walk(s)

    _walk(entry.bb_id)
    if len(vis) < len(fn.blocks):
        fn.blocks = [b for b in fn.blocks if b.bb_id in vis]
        for b in fn.blocks:
            b.succs = [s for s in b.succs if s in vis]
        return True
    return False


def p_legalize_cfg(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Legalize CFG (legalize_cfg_1 0x1d63900): backedge fixup + dominance info."""
    changed = False
    for fn in mod.functions:
        if cfg_fixup_backedge(fn):
            changed = True
        compute_dominance_information(fn)
    return changed


def split_large_block(
    fn: LIRFunction,
    bb: LIRBlock,
    max_nodes_in_bb: int = DEFAULT_MAX_NODES_IN_BB,
) -> bool:
    """Split a basic block whose node count exceeds max_nodes_in_bb (0x1d88cb0).

    Mirrors libGLES_mali.so split_blocks (0x1d88cb0..0x1d88f80):
      1. chunk_size = len(bb.nodes); while chunk_size > max_nodes_in_bb: chunk_size >>= 1
      2. If chunk_size >= len(bb.nodes), no split is needed.
      3. PHI nodes stay in bb; non-PHI nodes move into newly created blocks.
      4. Countdown starts at rem = chunk_size; before moving each non-PHI node,
         rem -= 1; when rem == 0, allocate a new block, link prev -> new, reset
         rem = chunk_size, and move the current node into the new block.
      5. New blocks are prepended to fn.blocks (cmpbe_build_bb list-head order).
      6. The final split block inherits bb's original successors; bb links to first_bb.
    """
    num_nodes = len(bb.nodes)
    chunk_size = num_nodes
    while chunk_size > max_nodes_in_bb:
        chunk_size >>= 1
    if chunk_size >= num_nodes:
        return False

    orig_succs = list(bb.succs)
    phi_nodes: list[LIRNode] = []
    new_blocks: list[LIRBlock] = []

    first_bb = LIRBlock(bb_id=fn.next_bb_id)
    fn.next_bb_id += 1
    new_blocks.append(first_bb)
    cur_bb = first_bb
    rem = chunk_size

    for n in bb.nodes:
        if n.op == "PHI":
            phi_nodes.append(n)
            continue
        rem -= 1
        if rem == 0:
            nxt_bb = LIRBlock(bb_id=fn.next_bb_id)
            fn.next_bb_id += 1
            cur_bb.succs = [nxt_bb.bb_id]
            new_blocks.append(nxt_bb)
            cur_bb = nxt_bb
            rem = chunk_size
        cur_bb.nodes.append(n)

    cur_bb.succs = orig_succs
    cur_bb.cond_uid = bb.cond_uid
    fixup_phi_nodes_on_block_split(fn, bb, cur_bb)
    bb.nodes = phi_nodes
    bb.succs = [first_bb.bb_id]
    bb.cond_uid = None
    # cmpbe_build_bb prepends each newly allocated block to the function's BB list.
    fn.blocks = list(reversed(new_blocks)) + fn.blocks
    return True


def fixup_phi_nodes_on_block_split(
    fn: LIRFunction,
    old_bb: LIRBlock,
    new_tail_bb: LIRBlock,
) -> int:
    """Update successor PHI incoming-edge references from old_bb to new_tail_bb.

    Mirrors cmpbep_cfg_fixup_phi_nodes_on_block_split (0x1d971a0..0x1d97228):
    walks every outgoing edge of new_tail_bb, visits each PHI node in the
    successor block, and rebinds any incoming edge sourced at old_bb to the
    corresponding outgoing edge from new_tail_bb.
    """
    updated = 0
    for succ_id in new_tail_bb.succs:
        succ_bb = fn.block_by_id(succ_id)
        if succ_bb is None:
            continue
        for node in succ_bb.nodes:
            if node.op != "PHI":
                continue
            pred_bbs = node.tags.get("phi_pred_bbs")
            if isinstance(pred_bbs, list):
                for idx, pbid in enumerate(pred_bbs):
                    if pbid == old_bb.bb_id:
                        pred_bbs[idx] = new_tail_bb.bb_id
                        updated += 1
            if isinstance(node.phi_preds, list):
                for idx, pbid in enumerate(node.phi_preds):
                    if pbid == old_bb.bb_id:
                        node.phi_preds[idx] = new_tail_bb.bb_id
                        updated += 1
    return updated


def p_split_blocks(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Split oversized basic blocks (0x1d88cb0) after sweeping pre-pass dead nodes."""
    changed = False
    max_nodes = DEFAULT_MAX_NODES_IN_BB
    mod_next_bb_id = max(
        (b.bb_id for f in mod.functions for b in f.blocks),
        default=-1,
    ) + 1
    for fn in mod.functions:
        if fn.next_bb_id < mod_next_bb_id:
            fn.next_bb_id = mod_next_bb_id
        if fn.sweep_st2():
            changed = True
        while True:
            uc = fn.use_counts()
            dead = [
                n.uid
                for b in fn.blocks
                for idx, n in enumerate(b.nodes)
                if (n.op in DCE_PURE_OPS or n.op in ("LD_BUF", "LD_VAR", "op_214"))
                and uc.get(n.uid, 0) == 0
                and not (len(b.succs) == 2 and idx == len(b.nodes) - 1)
            ]
            if not dead:
                break
            dead_set = set(dead)
            for _b in fn.blocks:
                _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
            changed = True
        # Mirrors cmpbep_bb_iter_init_rpo (0x1d97f00) + cmpbep_bb_iter_next mode 0 (0x1d980c0).
        for b in fn.rpo_blocks():
            if split_large_block(fn, b, max_nodes_in_bb=max_nodes):
                changed = True
        if fn.next_bb_id > mod_next_bb_id:
            mod_next_bb_id = fn.next_bb_id
    return changed


# ---- Control-dependency tracker (0x1d5f320..0x1d60230) for bb_sequences ----


@dataclass
class CdepTracker:
    """Tracks control/memory-dependent nodes moved into a merged basic block.

    Mirrors cmpbep_cdep_tracker_init (0x1d5f320), cmpbep_cdep_tracker_add
    (0x1d5f340), do_nodes_depend_on_each_other (0x1d5f5d0),
    do_memory_operations_depend_on_each_other (0x1d5ff70),
    extract_components_from_addr_expr (0x1d5fb40), do_addresses_interfer
    (0x1d60230), and check_cdep_preds_for_dependencies (0x1d5f920).
    """

    tracked: list[LIRNode] = field(default_factory=list)
    edges: list[tuple[int, int]] = field(default_factory=list)


def extract_components_from_addr_expr(
    addr_uid: int,
    uid_to_node: dict[int, LIRNode],
) -> tuple[int, int]:
    """Decompose an address expression into (base_uid, const_byte_offset) (0x1d5fb40)."""
    cur = addr_uid
    offset = 0
    seen: set[int] = set()
    while cur in uid_to_node and cur not in seen:
        seen.add(cur)
        n = uid_to_node[cur]
        if n.op == "IADD" and len(n.args) == 2:
            rhs = uid_to_node.get(n.args[1])
            if rhs is not None and rhs.op == "CONST" and rhs.imm_text:
                try:
                    offset += int(rhs.imm_text.split()[0])
                    cur = n.args[0]
                    continue
                except ValueError:
                    pass
        break
    return cur, offset


def do_addresses_interfere(
    a_uid: int,
    b_uid: int,
    uid_to_node: dict[int, LIRNode],
) -> bool:
    """Return True if two address expressions may alias (do_addresses_interfer 0x1d60230)."""
    base_a, off_a = extract_components_from_addr_expr(a_uid, uid_to_node)
    base_b, off_b = extract_components_from_addr_expr(b_uid, uid_to_node)
    if base_a == base_b:
        return off_a == off_b
    na, nb = uid_to_node.get(base_a), uid_to_node.get(base_b)
    if na is not None and nb is not None:
        # Different pointer address spaces (e.g., p1 varying vs p7/p10 buffer) cannot alias (0x1da6d00)
        ma = re.match(r"^(p\d+)\.", na.ty)
        mb = re.match(r"^(p\d+)\.", nb.ty)
        if ma and mb and ma.group(1) != mb.group(1):
            return False
        if na.op == "SYMBOL" and nb.op == "SYMBOL":
            return na.uid == nb.uid
    return True


def do_memory_operations_depend_on_each_other(
    a: LIRNode,
    b: LIRNode,
    uid_to_node: dict[int, LIRNode],
) -> bool:
    """Check whether two memory ops have a RAW/WAR/WAW hazard (0x1d5ff70)."""
    if a.op in _VOLATILE_OR_BARRIER_OPS or b.op in _VOLATILE_OR_BARRIER_OPS:
        return True
    a_is_load = a.op in _MEMORY_LOAD_OPS
    b_is_load = b.op in _MEMORY_LOAD_OPS
    if a_is_load and b_is_load:
        return False
    if a.args and b.args:
        return do_addresses_interfere(a.args[0], b.args[0], uid_to_node)
    return True


def do_nodes_depend_on_each_other(
    a: LIRNode,
    b: LIRNode,
    uid_to_node: dict[int, LIRNode],
) -> bool:
    """Check control/memory dependency between two cdep nodes (0x1d5f5d0)."""
    if a.op in _IMPLICIT_DERIV_TEX_OPS:
        return b.op == "DISCARD"
    if b.op in _IMPLICIT_DERIV_TEX_OPS:
        return False
    a_mem = a.op in _MEMORY_LOAD_OPS or a.op in _MEMORY_STORE_OPS
    b_mem = b.op in _MEMORY_LOAD_OPS or b.op in _MEMORY_STORE_OPS
    if a_mem and b_mem:
        return do_memory_operations_depend_on_each_other(a, b, uid_to_node)
    if a.op in _VOLATILE_OR_BARRIER_OPS or b.op in _VOLATILE_OR_BARRIER_OPS:
        return True
    return False


def cdep_tracker_add(
    tracker: CdepTracker,
    node: LIRNode,
    uid_to_node: dict[int, LIRNode],
) -> None:
    """Register a control-dependent node with transitive-reduction frontier (0x1d5f340 / 0x1d5f920)."""
    # Clear stale cdep edges on `node` (_essl_graph_delete_edges_in_space 0x1d5f35c..0x1d5f380)
    for su in list(node.cdep_srcs):
        sn = uid_to_node.get(su)
        if sn is not None and node.uid in sn.cdep_uses:
            sn.cdep_uses.remove(node.uid)
    for uu in list(node.cdep_uses):
        un = uid_to_node.get(uu)
        if un is not None and node.uid in un.cdep_srcs:
            un.cdep_srcs.remove(node.uid)
    node.cdep_srcs.clear()
    node.cdep_uses.clear()

    if (
        node.op not in _MEMORY_LOAD_OPS
        and node.op not in _MEMORY_STORE_OPS
        and node.op not in _VOLATILE_OR_BARRIER_OPS
        and node.op not in _IMPLICIT_DERIV_TEX_OPS
        and node.op not in SIDE_EFFECT_OPS
    ):
        return

    frontier: list[LIRNode] = getattr(tracker, "frontier", None)
    if frontier is None:
        frontier = []
        tracker.frontier = frontier  # type: ignore[attr-defined]

    visited: set[int] = set()
    covered: set[int] = set()
    extra_deps: list[LIRNode] = []

    def _mark_covered(cur: LIRNode) -> None:
        if cur.uid in covered:
            return
        covered.add(cur.uid)
        visited.add(cur.uid)
        for su in cur.cdep_srcs:
            sn = uid_to_node.get(su)
            if sn is not None:
                _mark_covered(sn)

    def _walk_preds(cur: LIRNode) -> None:
        for su in cur.cdep_srcs:
            if su in visited:
                continue
            visited.add(su)
            sn = uid_to_node.get(su)
            if sn is None:
                continue
            if do_nodes_depend_on_each_other(sn, node, uid_to_node):
                extra_deps.append(sn)
                _mark_covered(sn)
            else:
                _walk_preds(sn)

    new_frontier: list[LIRNode] = []
    for prev in frontier:
        if do_nodes_depend_on_each_other(prev, node, uid_to_node):
            tracker.edges.append((prev.uid, node.uid))
            if node.uid not in prev.cdep_uses:
                prev.cdep_uses.append(node.uid)
            if prev.uid not in node.cdep_srcs:
                node.cdep_srcs.append(prev.uid)
            _mark_covered(prev)
        else:
            new_frontier.append(prev)
            if prev.uid not in visited:
                visited.add(prev.uid)
                _walk_preds(prev)

    for sn in extra_deps:
        if sn.uid not in covered or sn.uid in extra_deps:
            if node.uid not in sn.cdep_uses:
                sn.cdep_uses.append(node.uid)
            if sn.uid not in node.cdep_srcs:
                node.cdep_srcs.append(sn.uid)
                tracker.edges.append((sn.uid, node.uid))

    tracker.frontier = [node] + new_frontier  # type: ignore[attr-defined]
    tracker.tracked.append(node)



def move_before_with_deps(
    bb: LIRBlock,
    target: LIRNode,
    node: LIRNode,
    _seen: Optional[set[int]] = None,
) -> None:
    """Move `node` before `target` in `bb`, hoisting same-BB srcs/cdep_srcs (0x1d9dae0)."""
    if _seen is None:
        _seen = set()
    if node.uid in _seen or node.uid == target.uid:
        return
    _seen.add(node.uid)
    if node not in bb.nodes or target not in bb.nodes:
        return
    n_idx = bb.nodes.index(node)
    t_idx = bb.nodes.index(target)
    if n_idx > t_idx:
        bb.nodes.pop(n_idx)
        t_idx = bb.nodes.index(target)
        bb.nodes.insert(t_idx, node)
    bb_node_map = {x.uid: x for x in bb.nodes}
    for du in list(reversed(node.args)) + list(node.cdep_srcs):
        dep = bb_node_map.get(du)
        if dep is not None and dep.op != "PHI":
            if bb.nodes.index(dep) > bb.nodes.index(node):
                move_before_with_deps(bb, node, dep, _seen)


def hoist_before_users(bb: LIRBlock, node: LIRNode) -> None:
    """Hoist `node` before its earliest same-BB data or cdep user (0x1da00f0)."""
    if node not in bb.nodes:
        return
    cdep_use_set = set(node.cdep_uses)
    earliest: Optional[LIRNode] = None
    for x in bb.nodes:
        if x.uid == node.uid or x.st == 2:
            continue
        is_data_use = x.op not in ("PHI", "op_258") and node.uid in x.args
        is_cdep_use = x.uid in cdep_use_set
        if is_data_use or is_cdep_use:
            earliest = x
            break
    if earliest is not None and bb.nodes.index(node) > bb.nodes.index(earliest):
        move_before_with_deps(bb, earliest, node)


def sink_after_deps(bb: LIRBlock, node: LIRNode) -> None:
    """Sink `node` after its latest same-BB data or cdep src (0x1da0000)."""
    if node not in bb.nodes:
        return
    src_set = set(node.args)
    cdep_src_set = set(node.cdep_srcs)
    latest: Optional[LIRNode] = None
    for x in reversed(bb.nodes):
        if x.uid == node.uid or x.st == 2:
            continue
        is_data_src = x.op != "PHI" and x.uid in src_set
        is_cdep_src = x.uid in cdep_src_set
        if is_data_src or is_cdep_src:
            latest = x
            break
    if latest is not None and bb.nodes.index(node) < bb.nodes.index(latest):
        n_idx = bb.nodes.index(node)
        bb.nodes.pop(n_idx)
        l_idx = bb.nodes.index(latest)
        bb.nodes.insert(l_idx + 1, node)


def clone_control_dependent_op(fn: LIRFunction, bb: LIRBlock, old_node: LIRNode, new_node: LIRNode) -> None:
    """Clone cdep edges from `old_node` to `new_node` and place via hoist/sink (0x1da7220)."""
    nmap = fn.node_map()
    for su in old_node.cdep_srcs:
        if su not in new_node.cdep_srcs:
            new_node.cdep_srcs.append(su)
        rec = nmap.get(su)
        if rec is not None and new_node.uid not in rec[1].cdep_uses:
            rec[1].cdep_uses.append(new_node.uid)
    for uu in old_node.cdep_uses:
        if uu not in new_node.cdep_uses:
            new_node.cdep_uses.append(uu)
        rec = nmap.get(uu)
        if rec is not None and new_node.uid not in rec[1].cdep_srcs:
            rec[1].cdep_srcs.append(new_node.uid)
    hoist_before_users(bb, new_node)
    sink_after_deps(bb, new_node)

# ---- Stage 2 ----


def p_optimize_basic_block_sequences(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Merge maximal linear single-predecessor BB chains (0x1d6a530)."""
    changed = False
    max_nodes = int(mod.metadata.get("max_nodes_in_bb", DEFAULT_MAX_NODES_IN_BB))
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        if len(fn.blocks) <= 1:
            continue
        skipped_heads: set[int] = set()
        while True:
            pm = fn.preds_map()
            dom = compute_dominance_information(fn)
            order = [fn.block_by_id(bid) for bid in dom.rpo_order] if dom.rpo_order else []
            order = [blk for blk in order if blk is not None]
            seen_ids = {blk.bb_id for blk in order}
            order.extend(b for b in fn.blocks if b.bb_id not in seen_ids)
            # Find a maximal linear chain a -> b1 -> b2 ... starting at chain head a
            chain_head = None
            for a in order:
                if a.bb_id in skipped_heads:
                    continue
                if len(a.succs) == 1 and a.succs[0] != a.bb_id and len(pm.get(a.succs[0], [])) == 1:
                    preds_a = pm.get(a.bb_id, [])
                    if len(preds_a) == 1 and len(fn.block_by_id(preds_a[0]).succs) == 1 and preds_a[0] not in skipped_heads:
                        continue
                    chain_head = a
                    break
            if chain_head is None:
                break
            chain = [chain_head]
            total_nodes = len(chain_head.nodes)
            cur = chain_head
            while len(cur.succs) == 1 and cur.succs[0] != cur.bb_id and len(pm.get(cur.succs[0], [])) == 1:
                nxt = fn.block_by_id(cur.succs[0])
                if nxt is None or nxt in chain:
                    break
                if total_nodes + len(nxt.nodes) > max_nodes:
                    break
                total_nodes += len(nxt.nodes)
                chain.append(nxt)
                cur = nxt
            if len(chain) < 2:
                skipped_heads.add(chain_head.bb_id)
                continue
            new_id = fn.next_bb_id
            fn.next_bb_id += 1
            tracker = CdepTracker()
            uid_to_node = {n.uid: n for blk in fn.blocks for n in blk.nodes}
            merged_nodes: list[LIRNode] = []
            phi_nodes: list[LIRNode] = []
            for blk in chain:
                for n in blk.nodes:
                    cdep_tracker_add(tracker, n, uid_to_node)
                    if n.op == "PHI":
                        phi_nodes.insert(0, n)
                    else:
                        merged_nodes.append(n)
            merged_nodes = phi_nodes + merged_nodes
            # Mirror 0x1d6a530: relinking multiple predecessors onto merged_bb reverses PHI arg order
            if len(pm.get(chain_head.bb_id, [])) >= 2:
                for n in chain_head.nodes:
                    if n.op == "PHI" and len(n.args) >= 2:
                        n.args = list(reversed(n.args))
                        if n.phi_preds is not None and len(n.phi_preds) == len(n.args):
                            n.phi_preds = list(reversed(n.phi_preds))
            merged_succs = [new_id if s == chain_head.bb_id else s for s in chain[-1].succs]
            merged_bb = LIRBlock(bb_id=new_id, nodes=merged_nodes, succs=merged_succs, cond_uid=chain[-1].cond_uid)
            old_ids = {blk.bb_id for blk in chain}
            # Redirect predecessors of chain_head to new_id
            for blk in fn.blocks:
                if blk.bb_id not in old_ids:
                    blk.succs = [new_id if s == chain_head.bb_id else s for s in blk.succs]
            tail_id = chain[-1].bb_id
            for sid in merged_succs:
                sblk = fn.block_by_id(sid)
                if sblk is not None:
                    for n in sblk.nodes:
                        if n.op == "PHI" and n.phi_preds is not None:
                            n.phi_preds = [new_id if pb in (tail_id, chain_head.bb_id) else pb for pb in n.phi_preds]
            fn.blocks = [merged_bb] + [blk for blk in fn.blocks if blk.bb_id not in old_ids]
            changed = True
        if changed:
            compute_dominance_information(fn)
    return changed


_JOIN_CONV_OPS = {
    "BITCAST", "ZEXT", "SEXT", "TRUNC",
    "op_32", "op_33", "op_34", "op_35", "op_36", "op_37", "op_38", "op_39",
    "op_40", "op_41", "op_42", "op_43", "op_44", "op_45", "op_46", "op_47",
    "op_48", "op_49", "op_50",
}

_JOIN_CDEP_OPS = SIDE_EFFECT_OPS | {
    "LD_BUF", "op_9", "op_223", "ALLOCA", "op_200", "op_201", "op_202",
    "op_203", "op_204", "op_205", "op_206", "op_207", "op_208",
}


def _calc_op_weight(
    node: LIRNode,
    bb_id: int,
    node_map: dict[int, LIRNode],
    def_bb: dict[int, int],
    visited: set[int],
) -> int:
    """Compute cmpbep_calc_op_weight (0x1da8630) for a node rooted in bb_id."""
    if node.uid in visited or def_bb.get(node.uid) != bb_id:
        return 0
    visited.add(node.uid)
    if node.op == "PHI":
        return 1
    n_args = len(node.args)
    if n_args == 1:
        w = 3
    elif n_args == 2:
        w = 2
    else:
        w = 1
    if node.op in _JOIN_CONV_OPS and n_args >= 1:
        c0 = node_map.get(node.args[0])
        if c0 is not None and c0.op in (
            "CONST", "op_8", "op_12", "op_13", "op_19", "op_20", "op_21",
            "op_22", "op_23", "op_24", "op_25", "op_26", "op_27",
            "op_124", "op_125", "op_127", "op_128", "op_131", "op_132",
            "op_134", "op_135", "op_142", "op_145", "op_147", "op_166",
            "LD_BUF_BASE", "LD_BUF", "LD_GLOBAL_ID",
        ):
            w = 0
    for a in node.args:
        child = node_map.get(a)
        if child is not None:
            w += _calc_op_weight(child, bb_id, node_map, def_bb, visited)
    return w


def _mark_dead_branch_cond(fn: LIRFunction, p_blk: LIRBlock) -> None:
    """Mark a collapsed 2-succ -> 1-succ block's unused branch condition [st=2] (0x1da7940).

    Since LIR dumps do not print branch-condition operand UIDs explicitly, a
    condition defined in ``p_blk`` may still be live as the branch condition of
    a downstream 2-succ block that defines no boolean of its own. Count how
    many such blocks ``p_blk`` dominates (or directly reaches via its collapsed
    successor) and avoid marking conditions that must feed those branches.
    """
    if not p_blk.nodes:
        return
    used_uids: set[int] = set()
    for blk in fn.blocks:
        for nd in blk.nodes:
            if nd.st != 2:
                used_uids.update(nd.args)

    cands = [
        nd for nd in p_blk.nodes
        if nd.st != 2
        and (nd.ty in ("b32", "b16", "b8", "i1") or nd.op in ("FCMP", "ICMP", "op_126"))
        and nd.uid not in used_uids
    ]
    if not cands:
        return

    # Check if any dominated downstream 2-succ block lacks its own b32/i1 condition
    dom = compute_dominance_information(fn)
    dom_empty_2succ = 0
    for blk in fn.blocks:
        if blk.bb_id == p_blk.bb_id or len(blk.succs) != 2:
            continue
        if p_blk.bb_id not in dom.dom.get(blk.bb_id, set()):
            continue
        has_cond = any(
            nd.st != 2 and (nd.ty in ("b32", "b16", "b8", "i1") or nd.op in ("FCMP", "ICMP", "op_126"))
            for nd in blk.nodes
        )
        if not has_cond:
            dom_empty_2succ += 1

    if dom_empty_2succ == 0:
        cands[-1].st = 2
    elif len(cands) > 1:
        # When p_blk has multiple unused booleans and a dominated downstream 2-succ
        # block borrows one, the trailing condition was hoisted for the downstream
        # branch while the earlier boolean (typically op_126) was p_blk's own cond.
        cands[-2].st = 2
    else:
        # Single unused boolean: keep live only if p_blk's immediate successor is a
        # 2-succ block lacking its own condition (shared FCMP/ICMP branch cond).
        succ_blk = fn.block_by_id(p_blk.succs[0]) if p_blk.succs else None
        succ_borrows = (
            succ_blk is not None
            and len(succ_blk.succs) == 2
            and cands[0].op != "op_126"
            and not any(
                nd.st != 2 and (nd.ty in ("b32", "b16", "b8", "i1") or nd.op in ("FCMP", "ICMP", "op_126"))
                for nd in succ_blk.nodes
            )
        )
        if not succ_borrows:
            cands[0].st = 2


def p_optimize_basic_block_joins(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Join single-successor pure blocks into multi-pred successors (0x1d6a960)."""
    changed = False
    for fn in mod.functions:
        if len(fn.blocks) <= 1:
            continue
        dom = compute_dominance_information(fn)
        rpo_ids = list(dom.rpo_order) if dom.rpo_order else [blk.bb_id for blk in reversed(fn.blocks)]
        rpo_pos = {bid: idx for idx, bid in enumerate(rpo_ids)}
        entry_id = rpo_ids[0] if rpo_ids else None
        fn_changed = False

        for bid in rpo_ids:
            b = fn.block_by_id(bid)
            if b is None or b.bb_id == entry_id or len(b.succs) != 1:
                continue
            succ = fn.block_by_id(b.succs[0])
            if succ is None or succ.bb_id == b.bb_id:
                continue
            pm = fn.preds_map()
            preds_b = pm.get(b.bb_id, [])
            preds_succ = pm.get(succ.bb_id, [])
            if len(preds_b) == 0 or len(preds_succ) < 2:
                continue
            if any(n.op in _JOIN_CDEP_OPS for n in b.nodes if n.st != 2):
                continue

            b_phi_map = {n.uid: n for n in b.nodes if n.op == "PHI"}
            node_map = {nd.uid: nd for blk in fn.blocks for nd in blk.nodes}
            def_bb = {nd.uid: blk.bb_id for blk in fn.blocks for nd in blk.nodes}

            # Every use of a PHI in b must be a PHI in succ (0x1d6aacc..0x1d6ab04)
            if b_phi_map:
                ok = True
                for blk in fn.blocks:
                    for u in blk.nodes:
                        if u.st == 2:
                            continue
                        if any(a in b_phi_map for a in u.args):
                            if not (blk.bb_id == succ.bb_id and u.op == "PHI"):
                                ok = False
                                break
                    if not ok:
                        break
                if not ok:
                    continue

            shared_pred = bool(set(preds_b) & set(preds_succ))
            succ_phis = [n for n in succ.nodes if n.op == "PHI" and n.args]

            # Identify which PHI input index in succ corresponds to b
            b_reach = set(preds_b)
            stack = list(preds_b)
            while stack:
                cur = stack.pop()
                for pr in pm.get(cur, []):
                    if pr != succ.bb_id and pr not in b_reach:
                        b_reach.add(pr)
                        stack.append(pr)
            other_preds = [pr for pr in preds_succ if pr != b.bb_id]
            other_reach = set(other_preds)
            stack = list(other_preds)
            while stack:
                cur = stack.pop()
                for pr in pm.get(cur, []):
                    if pr != succ.bb_id and pr not in other_reach:
                        other_reach.add(pr)
                        stack.append(pr)
            b_only = (b_reach - other_reach) | {b.bb_id}
            other_only = other_reach - b_reach
            default_b_idx = preds_succ.index(b.bb_id)

            # Determine consensus PHI slot for `b` across all PHIs in `succ` (they share
            # the same predecessor-edge list in C), falling back to `default_b_idx`.
            consensus_b_idx: int | None = None
            for phi_s in succ_phis:
                cand = next((idx for idx, a in enumerate(phi_s.args) if a in b_phi_map), None)
                if cand is None:
                    cand = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) == b.bb_id), None)
                if cand is None:
                    cand = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) in b_only), None)
                if cand is None and len(phi_s.args) == 2:
                    o_idx = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) in other_only), None)
                    if o_idx is not None:
                        cand = 1 - o_idx
                if cand is not None:
                    consensus_b_idx = cand
                    break

            phi_b_indices: dict[int, int] = {}
            succ_phi_vals_in_b: set[int] = set()
            hoist_bb: LIRBlock | None = None
            legal = True

            for phi_s in succ_phis:
                if shared_pred:
                    legal = False
                    break
                # Reject loop headers where another pred has RPO >= succ (0x1d6ab60)
                succ_rpo = rpo_pos.get(succ.bb_id, -1)
                if any(rpo_pos.get(pr, -1) >= succ_rpo for pr in other_preds):
                    legal = False
                    break
                b_idx = (
                    phi_s.phi_preds.index(b.bb_id)
                    if (phi_s.phi_preds is not None and len(phi_s.phi_preds) == len(phi_s.args) and b.bb_id in phi_s.phi_preds)
                    else None
                )
                if b_idx is None:
                    b_idx = next((idx for idx, a in enumerate(phi_s.args) if a in b_phi_map), None)
                if b_idx is None:
                    b_idx = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) == b.bb_id), None)
                if b_idx is None:
                    b_idx = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) in b_only), None)
                if b_idx is None and len(phi_s.args) == 2:
                    o_idx = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) in other_only), None)
                    if o_idx is not None:
                        b_idx = 1 - o_idx
                if b_idx is None:
                    b_idx = consensus_b_idx if consensus_b_idx is not None else default_b_idx
                if b_idx >= len(phi_s.args):
                    continue
                phi_b_indices[phi_s.uid] = b_idx
                val_uid = phi_s.args[b_idx]
                if def_bb.get(val_uid) == b.bb_id:
                    succ_phi_vals_in_b.add(val_uid)
                    val_node = node_map.get(val_uid)
                    if val_node is not None and any(def_bb.get(a) == b.bb_id for a in val_node.args):
                        if len(preds_b) != 1:
                            legal = False
                            break
                        hoist_bb = fn.block_by_id(preds_b[0])
                        if hoist_bb is None:
                            legal = False
                            break
            if not legal:
                continue

            # Dominance & conflict check on non-PHI nodes in b (0x1d6ac8c..0x1d6ad40)
            dom_succ = dom.dom.get(succ.bb_id, set())
            for n in b.nodes:
                if n.op == "PHI" or n.st == 2:
                    continue
                for a in n.args:
                    if a in succ_phi_vals_in_b:
                        legal = False
                        break
                    a_bb = def_bb.get(a)
                    if a_bb is not None and a_bb != b.bb_id and a_bb not in dom_succ:
                        legal = False
                        break
                if not legal:
                    break
            if not legal:
                continue

            # Also ensure non-PHI nodes in b that stay in succ are not used outside succ
            # unless hoisted to preds_b[0] (which dominates b).
            if hoist_bb is None and b.nodes:
                b_non_phi_uids = {n.uid for n in b.nodes if n.op != "PHI" and n.st != 2 and n.uid not in succ_phi_vals_in_b}
                if b_non_phi_uids:
                    for blk in fn.blocks:
                        if blk.bb_id in (b.bb_id, succ.bb_id):
                            continue
                        for u in blk.nodes:
                            if u.st != 2 and any(a in b_non_phi_uids for a in u.args):
                                if succ.bb_id not in dom.dom.get(blk.bb_id, set()):
                                    legal = False
                                    break
                        if not legal:
                            break
                    if not legal:
                        continue

            # Weight budget < 4 (0x1d6ad60..0x1d6adfc)
            visited_w: set[int] = set()
            total_weight = 0
            for phi_s in succ_phis:
                b_idx = phi_b_indices.get(phi_s.uid)
                if b_idx is None:
                    continue
                val_node = node_map.get(phi_s.args[b_idx])
                if val_node is not None:
                    total_weight += _calc_op_weight(val_node, b.bb_id, node_map, def_bb, visited_w)
            if total_weight >= 4:
                continue
            if len(b.nodes) + len(succ.nodes) > DEFAULT_MAX_NODES_IN_BB:
                continue

            # Step A: Speculative hoist to preds_b[0] when hoist_bb is set (0x1d6ae58)
            if hoist_bb is not None:
                moved = [n for n in b.nodes if n.op != "PHI"]
                b.nodes = [n for n in b.nodes if n.op == "PHI"]
                for n in moved:
                    hoist_bb.nodes.append(n)
                    def_bb[n.uid] = hoist_bb.bb_id

            # Step B: Rewrite PHIs in succ (0x1d6aea0..0x1d6b06c)
            move_to_p0: list[LIRNode] = []
            move_to_p0_uids: set[int] = set()
            p0_blk = fn.block_by_id(preds_b[0])

            removed_b_phis: list[LIRNode] = []
            for phi_s in succ_phis:
                b_idx = phi_b_indices.get(phi_s.uid)
                if b_idx is None:
                    continue
                in_uid = phi_s.args[b_idx]
                in_node = node_map.get(in_uid)
                has_preds = phi_s.phi_preds is not None and len(phi_s.phi_preds) == len(phi_s.args)
                if in_uid in b_phi_map:
                    phi_b = b_phi_map[in_uid]
                    new_args = phi_s.args[:b_idx] + phi_s.args[b_idx + 1:]
                    new_args.extend(reversed(phi_b.args))
                    phi_s.args = new_args
                    if has_preds and phi_b.phi_preds is not None and len(phi_b.phi_preds) == len(phi_b.args):
                        new_preds = phi_s.phi_preds[:b_idx] + phi_s.phi_preds[b_idx + 1:]
                        new_preds.extend(reversed(phi_b.phi_preds))
                        phi_s.phi_preds = new_preds
                    else:
                        phi_s.phi_preds = None
                    # 0x1d6b058..0x1d6b064: if phi_b now has zero uses, immediately call
                    # cmpbep_node_remove(phi_b), which turns it into UNDEF [st=2] and
                    # unlinks + appends it to the tail of b.nodes (0x1da5e80).
                    still_used = any(
                        nd.st != 2 and phi_b.uid in nd.args
                        for blk in fn.blocks for nd in blk.nodes
                    )
                    if not still_used and phi_b.st != 2:
                        phi_b.op = "UNDEF"
                        phi_b.args = []
                        phi_b.st = 2
                        removed_b_phis.append(phi_b)
                elif in_node is not None and def_bb.get(in_uid) == b.bb_id:
                    if in_uid not in move_to_p0_uids:
                        move_to_p0_uids.add(in_uid)
                        move_to_p0.append(in_node)
                    extra_uids: list[int] = []
                    extra_preds: list[int] = []
                    for p_id in preds_b[1:]:
                        p_blk = fn.block_by_id(p_id)
                        if p_blk is None:
                            continue
                        cloned = copy.deepcopy(in_node)
                        cloned.uid = fn.alloc_uid()
                        p_blk.nodes.append(cloned)
                        node_map[cloned.uid] = cloned
                        def_bb[cloned.uid] = p_blk.bb_id
                        extra_uids.append(cloned.uid)
                        extra_preds.append(p_id)
                    if has_preds:
                        phi_s.phi_preds[b_idx] = preds_b[0]
                    if extra_uids:
                        phi_s.args = phi_s.args[:b_idx + 1] + extra_uids + phi_s.args[b_idx + 1:]
                        if has_preds:
                            phi_s.phi_preds = phi_s.phi_preds[:b_idx + 1] + extra_preds + phi_s.phi_preds[b_idx + 1:]
                else:
                    if has_preds:
                        phi_s.phi_preds[b_idx] = preds_b[0]
                    if len(preds_b) > 1:
                        phi_s.args = list(phi_s.args) + [in_uid] * (len(preds_b) - 1)
                        if has_preds:
                            phi_s.phi_preds = list(phi_s.phi_preds) + list(preds_b[1:])

            if move_to_p0 and p0_blk is not None:
                b.nodes = [n for n in b.nodes if n.uid not in move_to_p0_uids]
                for n in move_to_p0:
                    p0_blk.nodes.append(n)
                    def_bb[n.uid] = p0_blk.bb_id

            # Re-link removed PHIs to the tail of b.nodes in exact cmpbep_node_remove order
            # (0x1da5e80), then handle any remaining dead PHIs in b.
            if removed_b_phis:
                rem_ids = {n.uid for n in removed_b_phis}
                b.nodes = [n for n in b.nodes if n.uid not in rem_ids] + removed_b_phis
            live_uses: set[int] = set()
            for blk in fn.blocks:
                for nd in blk.nodes:
                    if nd.st != 2:
                        live_uses.update(nd.args)
            extra_dead_phis: list[LIRNode] = []
            for n in b.nodes:
                if n.op == "PHI" and n.uid not in live_uses:
                    n.op = "UNDEF"
                    n.args = []
                    n.st = 2
                    extra_dead_phis.append(n)
            if extra_dead_phis:
                extra_ids = {n.uid for n in extra_dead_phis}
                b.nodes = [n for n in b.nodes if n.uid not in extra_ids] + extra_dead_phis

            # Step C: Append remaining non-PHI nodes in b to succ (0x1d6b06c / sub_01d6b1c0)
            for n in b.nodes:
                if n.op != "PHI":
                    succ.nodes.append(n)
                    def_bb[n.uid] = succ.bb_id
            b.nodes = []

            # Step D: Rewire CFG edges and collapse duplicate 2-succ -> 1-succ (0x1d6b08c..0x1d6b16c)
            collapsed_preds: list[LIRBlock] = []
            for p_id in preds_b:
                p_blk = fn.block_by_id(p_id)
                if p_blk is not None:
                    new_succs = [succ.bb_id if s == b.bb_id else s for s in p_blk.succs]
                    if len(new_succs) == 2 and new_succs[0] == new_succs[1]:
                        p_blk.succs = [new_succs[0]]
                        p_blk.cond_uid = None
                        collapsed_preds.append(p_blk)
                    else:
                        p_blk.succs = new_succs
            fn.blocks = [blk for blk in fn.blocks if blk.bb_id != b.bb_id]
            for p_blk in collapsed_preds:
                _mark_dead_branch_cond(fn, p_blk)
            fn_changed = True
            changed = True

        if fn_changed:
            compute_dominance_information(fn)
    return changed
