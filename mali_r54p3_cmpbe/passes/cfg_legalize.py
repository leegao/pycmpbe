"""Stage 1 & Stage 4 CFG passes: legalize_cfg, split_blocks, bb_sequences, bb_joins."""
from __future__ import annotations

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
    "LD_BUF", "LD_BUF_BASE", "LD_VAR", "LD_ATTR", "LD_UNIFORM", "LD_TILE",
    "op_214", "op_215", "op_220", "op_222", "op_225", "op_226", "op_227",
})
_MEMORY_STORE_OPS: frozenset[str] = frozenset({
    "ST_BUF", "ST_TILE", "ST_ATTR", "ST_VAR", "ST_IMAGE", "MEMCPY", "op_223",
})
_VOLATILE_OR_BARRIER_OPS: frozenset[str] = frozenset({
    "BARRIER", "DISCARD", "ATEST", "BLEND", "ATOMIC_ADD", "ATOMIC_MIN",
    "ATOMIC_MAX", "ATOMIC_AND", "ATOMIC_OR", "ATOMIC_XOR", "ATOMIC_XCHG",
    "ATOMIC_CMPXCHG", "op_197", "op_208", "op_209", "op_210", "op_216",
    "op_231", "op_232",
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
    fixup_phi_nodes_on_block_split(fn, bb, cur_bb)
    bb.nodes = phi_nodes
    bb.succs = [first_bb.bb_id]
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
    if na is not None and nb is not None and na.op == "SYMBOL" and nb.op == "SYMBOL":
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
    """Register a control-dependent node and record ordering edges (0x1d5f340 / 0x1d5f920)."""
    if (
        node.op not in _MEMORY_LOAD_OPS
        and node.op not in _MEMORY_STORE_OPS
        and node.op not in _VOLATILE_OR_BARRIER_OPS
        and node.op not in SIDE_EFFECT_OPS
    ):
        return
    for prev in reversed(tracker.tracked):
        if do_nodes_depend_on_each_other(prev, node, uid_to_node):
            tracker.edges.append((prev.uid, node.uid))
    tracker.tracked.append(node)


# ---- Stage 2 ----


def p_optimize_basic_block_sequences(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Merge maximal linear single-predecessor BB chains (0x1d6a530)."""
    changed = False
    max_nodes = int(mod.metadata.get("max_nodes_in_bb", DEFAULT_MAX_NODES_IN_BB))
    for fn in mod.functions:
        if len(fn.blocks) <= 1:
            continue
        skipped_heads: set[int] = set()
        while True:
            pm = fn.preds_map()
            entry = fn.entry_block()
            order = []
            if entry:
                seen, q = set(), [entry.bb_id]
                while q:
                    bid = q.pop(0)
                    if bid in seen:
                        continue
                    seen.add(bid)
                    blk = fn.block_by_id(bid)
                    if blk:
                        order.append(blk)
                        q.extend(s for s in blk.succs if s not in seen)
            order.extend(b for b in fn.blocks if b not in order)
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
            merged_bb = LIRBlock(bb_id=new_id, nodes=merged_nodes, succs=list(chain[-1].succs))
            old_ids = {blk.bb_id for blk in chain}
            # Redirect predecessors of chain_head to new_id
            for blk in fn.blocks:
                if blk.bb_id not in old_ids:
                    blk.succs = [new_id if s == chain_head.bb_id else s for s in blk.succs]
            fn.blocks = [merged_bb] + [blk for blk in fn.blocks if blk.bb_id not in old_ids]
            changed = True
        if changed:
            compute_dominance_information(fn)
    return changed


def p_optimize_basic_block_joins(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Eliminate empty trampoline blocks (A -> Empty -> C) as seen on probe_07."""
    changed = False
    for fn in mod.functions:
        if len(fn.blocks) <= 1:
            continue
        for b in list(fn.blocks):
            if len(b.nodes) == 0 and len(b.succs) == 1:
                pm = fn.preds_map()
                preds = pm.get(b.bb_id, [])
                if len(preds) == 1:
                    p = fn.block_by_id(preds[0])
                    if p and b.succs[0] != b.bb_id:
                        target_id = b.succs[0]
                        target_bb = fn.block_by_id(target_id)
                        has_phi = target_bb is not None and any(nd.op == "PHI" for nd in target_bb.nodes)
                        if target_id in p.succs and has_phi:
                            continue
                        new_succs = [target_id if s == b.bb_id else s for s in p.succs]
                        if len(new_succs) == 2 and new_succs[0] == new_succs[1]:
                            new_succs = [new_succs[0]]
                        p.succs = new_succs
                        fn.blocks = [blk for blk in fn.blocks if blk.bb_id != b.bb_id]
                        changed = True
        # Join pure single-successor block into its multi-pred successor (0x1d6a960)
        dom = compute_dominance_information(fn)
        rpo_ids = list(dom.rpo_order) if dom.rpo_order else [blk.bb_id for blk in reversed(fn.blocks)]
        entry_id = rpo_ids[0] if rpo_ids else None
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
            if len(preds_b) < 2 or len(preds_succ) < 2:
                continue
            if set(preds_b) & set(preds_succ):
                continue
            if not all((n.op in ("PHI", "UNDEF") or n.st == 2 or n.op in PURE_OPS) and n.op != "op_9" for n in b.nodes):
                continue
            if len(b.nodes) + len(succ.nodes) > DEFAULT_MAX_NODES_IN_BB:
                continue
            b_uids = {n.uid for n in b.nodes}
            succ_phi_uids = {n.uid for n in succ.nodes if n.op == "PHI"}
            # Every external user of nodes in b must be a PHI in succ (0x1d6aacc..0x1d6ab00)
            ok = True
            for blk in fn.blocks:
                if blk.bb_id == b.bb_id:
                    continue
                for u in blk.nodes:
                    if u.st == 2:
                        continue
                    if any(a in b_uids for a in u.args):
                        if not (blk.bb_id == succ.bb_id and u.op == "PHI"):
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                continue
            b_phi_map = {n.uid: n for n in b.nodes if n.op == "PHI"}
            def_bb = {nd.uid: blk.bb_id for blk in fn.blocks for nd in blk.nodes}
            # Compute blocks that can reach b without passing through succ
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

            default_b_idx = preds_succ.index(b.bb_id)
            for phi_s in succ.nodes:
                if phi_s.op != "PHI" or not phi_s.args:
                    continue
                b_idx = next((idx for idx, a in enumerate(phi_s.args) if a in b_phi_map), None)
                if b_idx is None:
                    b_idx = next((idx for idx, a in enumerate(phi_s.args) if def_bb.get(a) in b_only), default_b_idx)
                if b_idx >= len(phi_s.args):
                    continue
                in_uid = phi_s.args[b_idx]
                if in_uid in b_phi_map:
                    phi_b = b_phi_map[in_uid]
                    new_args = phi_s.args[:b_idx] + phi_s.args[b_idx + 1:]
                    new_args.extend(reversed(phi_b.args))
                    phi_s.args = new_args
                else:
                    new_args = phi_s.args[:b_idx] + phi_s.args[b_idx + 1:]
                    new_args.extend([in_uid] * len(preds_b))
                    phi_s.args = new_args
            # Move b's nodes into succ (PHIs turned into UNDEF [st=2] at tail, pure ops prepended after PHIs)
            non_phis = [n for n in b.nodes if n.op != "PHI"]
            dead_phis = []
            for n in b.nodes:
                if n.op == "PHI":
                    n.op = "UNDEF"
                    n.args = []
                    n.st = 2
                    dead_phis.append(n)
            first_non_phi = next((idx for idx, nd in enumerate(succ.nodes) if nd.op != "PHI"), len(succ.nodes))
            succ.nodes = succ.nodes[:first_non_phi] + non_phis + succ.nodes[first_non_phi:] + dead_phis
            for p_id in preds_b:
                p_blk = fn.block_by_id(p_id)
                if p_blk is not None:
                    new_succs = [succ.bb_id if s == b.bb_id else s for s in p_blk.succs]
                    if len(new_succs) == 2 and new_succs[0] == new_succs[1]:
                        new_succs = [new_succs[0]]
                    p_blk.succs = new_succs
            fn.blocks = [blk for blk in fn.blocks if blk.bb_id != b.bb_id]
            changed = True

        # Speculate pure single-predecessor diamond arm into branch block (0x1d6a960)
        pm = fn.preds_map()
        for b in list(fn.blocks):
            if len(b.succs) != 2:
                continue
            s0, s1 = b.succs[0], b.succs[1]
            b0, b1 = fn.block_by_id(s0), fn.block_by_id(s1)
            if not b0 or not b1:
                continue
            if (len(pm.get(s0, [])) == 1 and len(b0.succs) == 1 and len(b1.succs) == 1
                    and b0.succs[0] == b1.succs[0] and b0.nodes
                    and all(n.op in PURE_OPS and n.op != "op_9" for n in b0.nodes)):
                join_id = b0.succs[0]
                b.nodes.extend(b0.nodes)
                b.succs = [join_id, s1]
                fn.blocks = [blk for blk in fn.blocks if blk.bb_id != s0]
                changed = True
    return changed
