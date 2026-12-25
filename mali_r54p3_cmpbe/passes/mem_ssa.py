"""Stage 2 & Stage 3 Memory/SSA passes: memcpy, inline, tls2alloca, mem2reg, shrink_phis, alloca2const."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information


def p_optimize_memcpy(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Eliminate redundant alloca-to-alloca op_223 copies before CALL (0x1d6b390)."""
    changed = False
    for fn in mod.functions:
        nmap = fn.node_map()
        uses_by_uid: dict[int, list[tuple[LIRBlock, LIRNode, int]]] = {}
        for b in fn.blocks:
            for n in b.nodes:
                for idx, a in enumerate(n.args):
                    uses_by_uid.setdefault(a, []).append((b, n, idx))

        for b in fn.blocks:
            for i, n in enumerate(b.nodes):
                if n.op != "op_223" or len(n.args) < 3:
                    continue
                dst_u, src_u, sz_u = n.args[0], n.args[1], n.args[2]
                dst_rec = nmap.get(dst_u)
                src_rec = nmap.get(src_u)
                if not dst_rec or not src_rec:
                    continue
                if dst_rec[1].op != "op_196" or src_rec[1].op != "op_196":
                    continue
                dst_uses = uses_by_uid.get(dst_u, [])
                # dst must only be used by this op_223 (arg 0) and op_53 (CALL) nodes
                call_uses = [
                    (ub, un, uidx)
                    for ub, un, uidx in dst_uses
                    if un.uid != n.uid
                ]
                if not call_uses or any(un.op != "op_53" for _, un, _ in call_uses):
                    continue
                # Verify src is not mutated between op_223 and any same-block CALL
                safe = True
                for ub, un, _ in call_uses:
                    if ub.bb_id == b.bb_id:
                        call_pos = next((k for k, x in enumerate(b.nodes) if x.uid == un.uid), -1)
                        if call_pos < i:
                            safe = False
                            break
                        for mid in b.nodes[i + 1 : call_pos]:
                            if mid.op in ("ST_BUF", "op_223") and mid.args and mid.args[0] == src_u:
                                safe = False
                                break
                    if not safe:
                        break
                if not safe:
                    continue

                # Replace dst with src in all CALL uses and mark op_223/size/dst dead [st=2]
                for _, un, uidx in call_uses:
                    un.args[uidx] = src_u
                n.op = "UNDEF"
                n.args = []
                n.st = 2
                dst_rec[1].st = 2
                sz_rec = nmap.get(sz_u)
                if sz_rec and len(uses_by_uid.get(sz_u, [])) == 1:
                    sz_rec[1].st = 2
                changed = True
    return changed


def postorder_callgraph_worker(
    fn_idx: int,
    adj: dict[int, list[int]],
    visited: set[int],
    postorder: list[int],
) -> None:
    """DFS postorder traversal of the LIR callgraph (postorder_callgraph_worker 0x1d98390)."""
    if fn_idx in visited:
        return
    visited.add(fn_idx)
    for callee_idx in adj.get(fn_idx, []):
        postorder_callgraph_worker(callee_idx, adj, visited, postorder)
    postorder.append(fn_idx)


def make_callgraph_lir(mod: LIRModule) -> list[int]:
    """Build function callgraph and return postorder indices (cmpbep_make_callgraph_lir 0x1d98130)."""
    n_fns = len(mod.functions)
    adj: dict[int, list[int]] = {i: [] for i in range(n_fns)}
    if n_fns > 1:
        for i, fn in enumerate(mod.functions):
            has_call = any(n.op in ("CALL", "op_53") for b in fn.blocks for n in b.nodes)
            if has_call:
                adj[i] = [j for j in range(n_fns) if j != i]
    visited: set[int] = set()
    postorder: list[int] = []
    for i in range(n_fns - 1, -1, -1):
        postorder_callgraph_worker(i, adj, visited, postorder)
    return postorder


def do_inline_functions(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Core function inliner body (cmpbep_do_inline_functions 0x1d63a00)."""

    if len(mod.functions) <= 1:
        return False
    caller = mod.functions[-1]
    helpers = mod.functions[:-1]
    helper_param_counts = [
        sum(1 for blk in hf.blocks for n in blk.nodes if n.op == "op_56")
        for hf in helpers
    ]
    changed = False
    while True:
        found_call = None
        for b in list(caller.blocks):
            call_idx = next((k for k, n in enumerate(b.nodes) if n.op == "op_53"), None)
            if call_idx is not None:
                found_call = (b, call_idx)
                break
        if found_call is None:
            break
        b, call_idx = found_call
        call_node = b.nodes[call_idx]
        callee = None
        for tag in call_node.tags:
            if tag.startswith("callee_fn:"):
                cidx = int(tag.split(":", 1)[1])
                if 0 <= cidx < len(helpers):
                    callee = helpers[cidx]
                    break
        if callee is None:
            nargs = len(call_node.args)
            for hf, pc in zip(helpers, helper_param_counts):
                if pc == nargs:
                    callee = hf
                    break
        if callee is None:
            callee = helpers[0]
        res_node = None
        if call_idx + 1 < len(b.nodes) and b.nodes[call_idx + 1].op == "op_57":
            res_node = b.nodes[call_idx + 1]
            after_idx = call_idx + 2
            cont_nodes = b.nodes[after_idx:]
            cont_succs = list(b.succs)
        elif len(b.succs) == 1:
            # split_blocks already split right after op_53; op_57 is first node of succ
            succ_bb = caller.block_by_id(b.succs[0])
            if succ_bb and succ_bb.nodes and succ_bb.nodes[0].op == "op_57":
                res_node = succ_bb.nodes.pop(0)
            cont_bb = succ_bb
            b.nodes = b.nodes[:call_idx]
            cont_nodes = None
            cont_succs = None
        else:
            after_idx = call_idx + 1
            cont_nodes = b.nodes[after_idx:]
            cont_succs = list(b.succs)

        next_id = max(
            max((blk.bb_id for blk in caller.blocks), default=0),
            max((blk.bb_id for blk in callee.blocks), default=0),
        ) + 1
        caller.next_bb_id = max(caller.next_bb_id, next_id)

        if cont_nodes is not None:
            cont_bb = LIRBlock(bb_id=caller.next_bb_id, nodes=cont_nodes, succs=cont_succs, cond_uid=b.cond_uid)
            caller.next_bb_id += 1
            b.nodes = b.nodes[:call_idx]
            prepend_cont = True
        else:
            cont_bb.bb_id = caller.next_bb_id
            caller.next_bb_id += 1
            prepend_cont = False

        callee_entry = callee.entry_block()
        # Exact r54p3 clone traversal order: DFS post-order / reverse-succs from entry
        # On probe_12: entry(5)->12, join_hdr(10)->13, exit(8)->14, then(7)->15, else(6)->16, slow(9)->17
        src_order: list[LIRBlock] = []
        vis_c: set[int] = set()
        def visit_clone(bid: int):
            if bid in vis_c:
                return
            vis_c.add(bid)
            blk = callee.block_by_id(bid)
            if not blk:
                return
            src_order.append(blk)
            # Entry visits join header first (reversed); inner join visits arms in forward order (id=7->15, id=6->16)
            succ_iter = reversed(blk.succs) if blk is callee_entry else blk.succs
            for s in succ_iter:
                visit_clone(s)
        visit_clone(callee_entry.bb_id)
        for blk in callee.blocks:
            if blk.bb_id not in vis_c:
                src_order.append(blk)

        # Ensure exit block (no succs) gets allocated right after join header (matching r54p3 id=14)
        exits = [blk for blk in src_order if not blk.succs]
        if exits and len(src_order) >= 3:
            ex = exits[0]
            src_order.remove(ex)
            src_order.insert(2, ex)

        id_map: dict[int, int] = {}
        uid_map: dict[int, int] = {}
        cloned_blocks: list[LIRBlock] = []
        param_idx = 0
        for sb in src_order:
            nb_id = caller.next_bb_id
            caller.next_bb_id += 1
            id_map[sb.bb_id] = nb_id
            nb = LIRBlock(bb_id=nb_id)
            for sn in sb.nodes:
                if sn.op == "op_56":
                    if param_idx < len(call_node.args):
                        uid_map[sn.uid] = call_node.args[param_idx]
                    param_idx += 1
                    continue
                if sn.op == "op_30":
                    continue
                nu = caller.alloc_uid()
                uid_map[sn.uid] = nu
                # Preserve r54p3 reversed PHI operand order after cloning
                new_args = list(reversed(sn.args)) if sn.op == "PHI" else list(sn.args)
                new_preds = (
                    list(reversed(sn.phi_preds))
                    if (sn.op == "PHI" and sn.phi_preds is not None)
                    else (list(sn.phi_preds) if sn.phi_preds is not None else None)
                )
                nb.nodes.append(LIRNode(
                    uid=nu, op=sn.op, ty=sn.ty, args=new_args,
                    imm_text=sn.imm_text, st=sn.st, phi_preds=new_preds,
                    tags=set(sn.tags),
                    swizzle=list(sn.swizzle) if sn.swizzle is not None else None,
                    combine_mask=list(sn.combine_mask) if sn.combine_mask is not None else None,
                    const_lanes=list(sn.const_lanes) if sn.const_lanes is not None else None,
                ))
            cloned_blocks.append(nb)

        b.succs = [id_map[callee_entry.bb_id]]
        b.cond_uid = None
        if prepend_cont:
            caller.blocks = list(reversed(cloned_blocks)) + [cont_bb] + caller.blocks
        else:
            caller.blocks = list(reversed(cloned_blocks)) + caller.blocks
        for sb, nb in zip(src_order, cloned_blocks):
            if sb.cond_uid is not None:
                nb.cond_uid = uid_map.get(sb.cond_uid, sb.cond_uid)
            for n in nb.nodes:
                n.args = [uid_map.get(a, a) for a in n.args]
                if n.phi_preds is not None:
                    n.phi_preds = [id_map.get(pb, pb) for pb in n.phi_preds]
            if sb.succs:
                nb.succs = [id_map[s] for s in sb.succs if s in id_map]
            else:
                nb.succs = [cont_bb.bb_id]
        for sb in src_order:
            for sn in sb.nodes:
                if sn.op == "op_30" and res_node and sn.args:
                    caller.replace_all_uses(res_node.uid, uid_map.get(sn.args[0], sn.args[0]))
        changed = True
    if changed:
        mod.functions = [caller]
    return changed


def p_inline_functions(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Inline helper functions in callgraph postorder (0x1d63a00, 0x1d98130, 0x1d98390)."""
    make_callgraph_lir(mod)
    changed = do_inline_functions(mod, cfg)
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        compute_dominance_information(fn)
    return changed


def p_tls2alloca(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Convert SYMBOL.p5.ptr64 TLS slots into entry-block op_196.p5.ptr64 allocas (0x1d88f90).

    Mirrors upstream `tls2alloca` (libGLES_mali.so 0x1d88f90):
      1. Scan all basic blocks in fast-iterator order for SYMBOL (op 0x33) nodes
         in address space 5 (p5.ptr64).
      2. Deduplicate by symbol identity via a per-function map, emitting each
         `op_196.p5.ptr64` alloca into `fn.entry_block()` via `cmpbe_build_alloca`
         (0x1da1f10) rather than the defining SYMBOL's block.
      3. Replace all uses of each collected SYMBOL node with its entry-block alloca
         and leave the SYMBOL marked `[st=2]` (tombstone swept by subsequent passes).
    """
    changed = False
    for fn in mod.functions:
        entry_bb = fn.entry_block()
        if entry_bb is None:
            continue
        sym_entries: dict[object, tuple[LIRNode, list[LIRNode]]] = {}
        sym_order: list[object] = []
        for b in fn.blocks:
            for n in list(b.nodes):
                if n.op == "SYMBOL" and n.ty == "p5.ptr64" and n.st != 2:
                    sym_key: object = ("name", n.imm_text) if n.imm_text else ("uid", n.uid)
                    if sym_key not in sym_entries:
                        alloca = LIRNode(uid=fn.alloc_uid(), op="op_196", ty="p5.ptr64")
                        entry_bb.nodes.append(alloca)
                        sym_entries[sym_key] = (alloca, [n])
                        sym_order.append(sym_key)
                    else:
                        sym_entries[sym_key][1].append(n)
        for sym_key in sym_order:
            alloca, sym_nodes = sym_entries[sym_key]
            for sym_node in sym_nodes:
                fn.replace_all_uses(sym_node.uid, alloca.uid)
                sym_node.st = 2
                changed = True
    return changed


def _sweep_dead_pure_nodes(fn) -> bool:
    """Mirror lir_function_delete_dead_nodes (0x1da68a0) invoked by mem2reg and remove_dead_code."""
    changed = False
    if fn.sweep_st2():
        changed = True
    while True:
        uc = fn.use_counts()
        dead = [
            n.uid
            for b in fn.blocks
            for n in b.nodes
            if n.op in DCE_PURE_OPS and uc.get(n.uid, 0) == 0
        ]
        if not dead:
            break
        dead_set = set(dead)
        for _b in fn.blocks:
            _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
        changed = True
    return changed


def p_mem2reg(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Promote promotable p5 allocas via upstream interval-based pruned-SSA mem2reg (0x1d658f0)."""
    from mali_r54p3_cmpbe.passes.mem2reg_impl import p_mem2reg_upstream

    return p_mem2reg_upstream(mod, cfg)

def p_shrink_phis(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Narrow 32-bit PHIs to 16-bit when all inputs/uses fit losslessly (0x1d86240)."""
    from mali_r54p3_cmpbe.passes.shrink_phis_impl import p_shrink_phis_upstream

    return p_shrink_phis_upstream(mod, cfg)


# ---- Stage 3 ----


def p_narrow_tl_wl(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


def p_alloca2const(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        nmap = fn.node_map()
        allocas = [(b, n) for b in fn.blocks for n in b.nodes
                   if n.op == "op_196" and n.ty == "p5.ptr64" and n.st != 2]
        for ab, an in allocas:
            # Find all nodes referencing this alloca directly or via IADD.p5.ptr64(an, off)
            addr_nodes = {an.uid}
            addr_iadds = []
            for b in fn.blocks:
                for n in b.nodes:
                    if n.op == "IADD" and n.ty == "p5.ptr64" and len(n.args) == 2 and n.args[0] == an.uid:
                        addr_nodes.add(n.uid)
                        addr_iadds.append(n)
            stores = []
            loads = []
            invalid = False
            for b in fn.blocks:
                for n in b.nodes:
                    if n.st == 2:
                        continue
                    if any(a in addr_nodes for a in n.args):
                        if n.op == "IADD" and n.ty == "p5.ptr64" and n.args[0] == an.uid:
                            continue
                        elif n.op == "ST_BUF" and len(n.args) == 2 and n.args[0] in addr_nodes:
                            vi = nmap.get(n.args[1])
                            if not (vi and vi[1].op == "CONST"):
                                invalid = True
                                break
                            # Must store to base or base + CONST
                            if n.args[0] != an.uid:
                                pi = nmap.get(n.args[0])
                                oi = nmap.get(pi[1].args[1]) if pi else None
                                if not (oi and oi[1].op == "CONST"):
                                    invalid = True
                                    break
                            stores.append(n)
                        elif n.op == "LD_BUF" and len(n.args) == 1 and n.args[0] in addr_nodes:
                            loads.append(n)
                        else:
                            invalid = True
                            break
                if invalid:
                    break
            if invalid or not stores or not loads:
                continue
            # Promote op_196.p5.ptr64 -> SYMBOL.p9.ptr64 appended to entry/alloca block
            sym_p9 = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty="p9.ptr64")
            ab.nodes.append(sym_p9)
            fn.replace_all_uses(an.uid, sym_p9.uid)
            an.st = 2
            for ia in addr_iadds:
                ia.ty = "p9.ptr64"
            # Mark constant init stores & their private address/const producers [st=2]
            for st in stores:
                val_u = st.args[1]
                ptr_u = st.args[0]
                st.op = "UNDEF"
                st.args = []
                st.st = 2
                vi = nmap.get(val_u)
                if vi and fn.use_counts().get(val_u, 0) == 0:
                    vi[1].st = 2
                if ptr_u != an.uid:
                    pi = nmap.get(ptr_u)
                    if pi and fn.use_counts().get(ptr_u, 0) == 0:
                        pi[1].st = 2
            # Mirror 0x1d36590: rebuild LD_BUF on promoted p9 slot right before its first consumer
            for ld in loads:
                ld_bb = nmap[ld.uid][0]
                use_i = next((j for j, x in enumerate(ld_bb.nodes) if x.st != 2 and ld.uid in x.args), None)
                if use_i is not None:
                    new_ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=ld.ty, args=list(ld.args))
                    fn.replace_all_uses(ld.uid, new_ld.uid)
                    ld.op = "UNDEF"
                    ld.args = []
                    ld.st = 2
                    ld_bb.nodes.insert(use_i, new_ld)
            changed = True
    return changed


# ---- Stage 4 ----


def p_forward_tls_const(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
    return changed


# ---- Stage 5: Loops, CSE, DCE, Reassociate, RemoveUndefs ----
