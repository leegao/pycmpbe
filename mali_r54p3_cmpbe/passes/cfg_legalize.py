"""Stage 1 & Stage 4 CFG passes: legalize_cfg, split_blocks, bb_sequences, bb_joins."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRBlock, LIRModule, LIRNode, PURE_OPS


def p_legalize_cfg(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        entry = fn.entry_block()
        if not entry:
            continue
        vis, post = set(), []
        def dfs(bid: int):
            if bid in vis:
                return
            vis.add(bid)
            b = fn.block_by_id(bid)
            if b:
                for s in b.succs:
                    dfs(s)
            post.append(bid)
        dfs(entry.bb_id)
        if len(vis) < len(fn.blocks):
            fn.blocks = [b for b in fn.blocks if b.bb_id in vis]
            for b in fn.blocks:
                b.succs = [s for s in b.succs if s in vis]
            changed = True
        for i, bid in enumerate(reversed(post)):
            b = fn.block_by_id(bid)
            if b:
                b.rpo_idx = i
    return changed


def p_split_blocks(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        # Mirror r54p3 split_blocks (0x1d88cb0): sweep [st=2] tombstones and dead pure/LD_BUF nodes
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
        i = 0
        while i < len(fn.blocks):
            b = fn.blocks[i]
            split_at = next((k + 1 for k, n in enumerate(b.nodes)
                             if n.op in ("CALL", "op_53") and k + 1 < len(b.nodes)), None)
            if split_at is not None:
                nb = LIRBlock(bb_id=fn.next_bb_id, nodes=b.nodes[split_at:], succs=list(b.succs))
                fn.next_bb_id += 1
                b.nodes, b.succs = b.nodes[:split_at], [nb.bb_id]
                fn.blocks.insert(i + 1, nb)
                changed = True
            i += 1
    return changed


# ---- Stage 2 ----


def p_optimize_basic_block_sequences(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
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
                if len(a.succs) == 1 and a.succs[0] != a.bb_id and len(pm.get(a.succs[0], [])) == 1:
                    # Prefer starting at the earliest node of this chain
                    preds_a = pm.get(a.bb_id, [])
                    if len(preds_a) == 1 and len(fn.block_by_id(preds_a[0]).succs) == 1:
                        continue
                    chain_head = a
                    break
            if chain_head is None:
                break
            chain = [chain_head]
            cur = chain_head
            while len(cur.succs) == 1 and cur.succs[0] != cur.bb_id and len(pm.get(cur.succs[0], [])) == 1:
                nxt = fn.block_by_id(cur.succs[0])
                if nxt is None or nxt in chain:
                    break
                chain.append(nxt)
                cur = nxt
            new_id = fn.next_bb_id
            fn.next_bb_id += 1
            merged_nodes = [n for blk in chain for n in blk.nodes]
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
    return changed


def p_optimize_basic_block_joins(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Eliminate empty trampoline blocks (A -> Empty -> C) as seen on probe_07."""
    changed = False
    for fn in mod.functions:
        for b in list(fn.blocks):
            if len(b.nodes) == 0 and len(b.succs) == 1:
                pm = fn.preds_map()
                preds = pm.get(b.bb_id, [])
                if len(preds) == 1:
                    p = fn.block_by_id(preds[0])
                    if p and b.succs[0] != b.bb_id:
                        p.succs = [b.succs[0] if s == b.bb_id else s for s in p.succs]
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
                    and all(n.op in PURE_OPS for n in b0.nodes)):
                join_id = b0.succs[0]
                b.nodes.extend(b0.nodes)
                b.succs = [join_id, s1]
                fn.blocks = [blk for blk in fn.blocks if blk.bb_id != s0]
                changed = True
    return changed


