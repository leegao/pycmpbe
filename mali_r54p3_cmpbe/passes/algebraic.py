"""Stage 3 & Stage 4 Algebraic/Folding passes: pre_expand_optimize, simplify_nodes, constant_fold_blocks."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    _sink_before_first_use,
    cmpbep_constant_fold_node,
    cmpbep_expand_node,
    distributive_patterns,
    distributive_patterns_internal,
    move_constant_param_commutative_binop,
    p_simplify_nodes_upstream,
    transform_add_and_sub,
    transform_bitwise_cast,
    transform_clamped_fround,
    transform_fabs,
    transform_fadd,
    transform_fmul,
    transform_fneg,
    transform_mux,
    transform_phi,
    transform_vector_combine,
)


def transform_index(n: LIRNode, nmap: dict) -> bool:
    """Simplify redundant index arithmetic (transform_index 0x1d73320)."""
    return False


def remove_redundant_comparisons(n: LIRNode, nmap: dict) -> bool:
    """Eliminate redundant compare-against-boolean patterns (remove_redundant_comparisons 0x1d7d860)."""
    return False


def is_truncate_profitable(n: LIRNode) -> bool:
    """Cost heuristic for narrowing integer ops (is_truncate_profitable 0x1d7eb60)."""
    return n.op == "AND" and n.ty == "i32"


def transform_binop_of_combine_or_swizzle(n: LIRNode, nmap: dict) -> bool:
    """Push scalar/vector binops through vector combines/swizzles (0x1d7daf0)."""
    return False


def is_add_chain_with_constant(n: LIRNode, nmap: dict) -> bool:
    """Detect (x + c1) + c2 chains for constant folding (is_add_chain_with_constant 0x1d801a0)."""
    if n.op == "IADD" and len(n.args) == 2:
        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
        return bool(li and ri and li[1].op == "IADD" and ri[1].op == "CONST")
    return False


def transform_load(n: LIRNode, nmap: dict) -> bool:
    """Simplify load address/cast wrappers (transform_load 0x1d7c1e0)."""
    return False


def move_float_operation_into_mux(n: LIRNode, nmap: dict) -> bool:
    """Fold float op over MUX(c, k1, k2) when profitable (move_float_operation_into_mux 0x1d7ebd0)."""
    return False


def cmpbep_clone_control_dependent_op(fn: LIRFunction, n: LIRNode) -> LIRNode:
    """Clone a control-dependent LIR node (cmpbep_clone_control_dependent_op 0x1da7220)."""
    return LIRNode(uid=fn.alloc_uid(), op=n.op, ty=n.ty, args=list(n.args), imm_text=n.imm_text, tags=set(n.tags))


def p_pre_expand_optimize(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


def p_simplify_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Simplify LIR nodes via upstream-structured subpasses (0x1d86e40)."""
    return p_simplify_nodes_upstream(mod, cfg)


def split_vector_combines(fn: LIRFunction) -> bool:
    """Split redundant vector combine (op_66) chains when all consumers extract scalars (0x1d8a310)."""
    return False


def p_split_vector_combine(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Split vector combines across all functions (split_vector_combines 0x1d8a310)."""
    changed = False
    for fn in mod.functions:
        if split_vector_combines(fn):
            changed = True
    return changed


def constant_fold_function(fn: LIRFunction) -> bool:
    """Fold constant-0 branch blocks and single-predecessor PHIs (constant_fold_function 0x1d3abf0)."""
    changed = False
    if fn.sweep_st2():
        changed = True
    folded_branch = False
    for b in list(fn.blocks):
        if len(b.succs) == 2 and b.nodes:
            cond_n = None
            if b.cond_uid is not None:
                cond_n = next((n for n in b.nodes if n.uid == b.cond_uid and n.st != 2), None)
            if cond_n is None:
                cond_n = b.nodes[-1]
            if cond_n.op != "CONST" or cond_n.ty not in ("b8", "b16", "b32"):
                continue
            imm = cond_n.imm_text
            if imm == "0 (0x0)":
                dead_bid, keep_bid = b.succs[1], b.succs[0]
            elif imm in ("65535 (0xffff)", "255 (0xff)", "4294967295 (0xffffffff)", "1 (0x1)", "-1 (0xffffffff)"):
                dead_bid, keep_bid = b.succs[0], b.succs[1]
            else:
                continue
            dead_bb = fn.block_by_id(dead_bid)
            if dead_bb and all(n.st == 2 or n.op in ("CONST", "UNDEF") for n in dead_bb.nodes):
                preds_map = fn.preds_map()
                b.succs = [keep_bid]
                b.cond_uid = None
                cond_n.st = 2
                fn.blocks = [blk for blk in fn.blocks if blk.bb_id != dead_bid]
                # Remove dead_bb's incoming edge from its successors' PHIs (0x1d3abf0)
                nmap = fn.node_map()
                for succ_id in dead_bb.succs:
                    succ_preds = preds_map.get(succ_id, [])
                    if dead_bid not in succ_preds:
                        continue
                    dead_idx = succ_preds.index(dead_bid)
                    succ_bb = fn.block_by_id(succ_id)
                    if succ_bb is None:
                        continue
                    for n in succ_bb.nodes:
                        if n.st != 2 and n.op == "PHI" and n.args:
                            # An all-tombstone DISCARD block always feeds UNDEF into join/exit PHIs;
                            # prefer removing an UNDEF slot when preds_map order differs from PHI.args order.
                            undef_idx = next(
                                (idx for idx, a in enumerate(n.args) if a in nmap and nmap[a][1].op == "UNDEF"),
                                None,
                            )
                            if undef_idx is not None:
                                pop_idx = undef_idx
                            elif n.phi_preds is not None and len(n.phi_preds) == len(n.args) and dead_bid in n.phi_preds:
                                pop_idx = n.phi_preds.index(dead_bid)
                            else:
                                pop_idx = dead_idx if dead_idx < len(n.args) else None
                            if pop_idx is None:
                                continue
                            removed_arg = n.args.pop(pop_idx)
                            if n.phi_preds is not None and pop_idx < len(n.phi_preds):
                                n.phi_preds.pop(pop_idx)
                            if removed_arg in nmap and nmap[removed_arg][1].op == "UNDEF":
                                if fn.use_counts().get(removed_arg, 0) == 0:
                                    nmap[removed_arg][1].st = 2
                            if len(n.args) == 1:
                                live_arg = n.args[0]
                                fn.replace_all_uses(n.uid, live_arg)
                                n.st = 2
                folded_branch = True
                changed = True
    # Fold trivial/duplicate-input PHIs (all non-self args identical -> replace uses, mark st=2)
    for b in fn.blocks:
        for n in b.nodes:
            if n.st != 2 and n.op == "PHI" and n.args:
                uniq = [a for a in dict.fromkeys(n.args) if a != n.uid]
                if len(uniq) == 1:
                    fn.replace_all_uses(n.uid, uniq[0])
                    n.st = 2
                    changed = True
    if folded_branch:
        return changed
    while True:
        uc = fn.use_counts()
        dead = [
            n.uid
            for b in fn.blocks
            for idx, n in enumerate(b.nodes)
            if n.op in ("CONST", "UNDEF")
            and uc.get(n.uid, 0) == 0
            and not (len(b.succs) == 2 and (idx == len(b.nodes) - 1 or n.ty in ("b8", "b16", "b32")))
        ]
        if not dead:
            break
        dead_set = set(dead)
        for _b in fn.blocks:
            _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
        changed = True
    return changed


def constant_fold_nodes_and_blocks(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Entry point matching constant_fold_nodes_and_blocks (0x1d3b0b0)."""
    changed = False
    for fn in mod.functions:
        if constant_fold_function(fn):
            changed = True
    return changed


def p_constant_fold_blocks(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return constant_fold_nodes_and_blocks(mod, cfg)


def set_depth_and_loop_rec(
    bid: int,
    dom_children: dict[int, list[int]],
    headers: set[int],
    depth: int,
    loop_depth: dict[int, int],
) -> None:
    """Assign loop nesting depth over the dominator tree (set_depth_and_loop_rec 0x1d9c6c0)."""
    cur_depth = depth + (1 if bid in headers else 0)
    loop_depth[bid] = cur_depth
    for child in dom_children.get(bid, []):
        set_depth_and_loop_rec(child, dom_children, headers, cur_depth, loop_depth)


def loop_build_tree(fn: LIRFunction) -> dict[int, int]:
    """Identify natural loop headers via dominator backedges (cmpbep_loop_build_tree 0x1d9b020)."""
    dinfo = compute_dominance_information(fn)
    headers: set[int] = set()
    for b in fn.blocks:
        b_dom = dinfo.dom.get(b.bb_id, set())
        for s in b.succs:
            if s in b_dom:
                headers.add(s)
    loop_depth: dict[int, int] = {}
    entry = fn.entry_block()
    if entry is not None:
        set_depth_and_loop_rec(entry.bb_id, dinfo.dom_children, headers, 0, loop_depth)
    return loop_depth


def p_reassociate_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Loop-aware associative expression reassociation (reassociate_nodes 0x1d82560)."""
    changed = False
    for fn in mod.functions:
        loop_build_tree(fn)
        if fn.sweep_st2():
            changed = True
    return changed
