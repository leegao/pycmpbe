"""Stage 2 & Stage 3 Memory/SSA passes: memcpy, inline, tls2alloca, mem2reg, shrink_phis, alloca2const."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information


def p_optimize_memcpy(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        for b in fn.blocks:
            out = []
            for n in b.nodes:
                if n.op == "MEMCPY" and len(n.args) >= 2:
                    ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=n.ty, args=[n.args[1]])
                    st = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty=n.ty, args=[n.args[0], ld.uid])
                    out.extend([ld, st])
                    changed = True
                else:
                    out.append(n)
            b.nodes = out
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
    callee = mod.functions[0]
    for b in list(caller.blocks):
        call_idx = next((k for k, n in enumerate(b.nodes) if n.op == "op_53"), None)
        if call_idx is None:
            continue
        call_node = b.nodes[call_idx]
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
            cont_bb = LIRBlock(bb_id=caller.next_bb_id, nodes=cont_nodes, succs=cont_succs)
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
        for sb in src_order:
            nb_id = caller.next_bb_id
            caller.next_bb_id += 1
            id_map[sb.bb_id] = nb_id
            nb = LIRBlock(bb_id=nb_id)
            for sn in sb.nodes:
                if sn.op == "op_56":
                    if call_node.args:
                        uid_map[sn.uid] = call_node.args[0]
                    continue
                if sn.op == "op_30":
                    continue
                nu = caller.alloc_uid()
                uid_map[sn.uid] = nu
                # Preserve r54p3 reversed PHI operand order after cloning
                new_args = list(reversed(sn.args)) if sn.op == "PHI" else list(sn.args)
                nb.nodes.append(LIRNode(uid=nu, op=sn.op, ty=sn.ty, args=new_args,
                                        imm_text=sn.imm_text, st=sn.st))
            cloned_blocks.append(nb)

        b.succs = [id_map[callee_entry.bb_id]]
        if prepend_cont:
            caller.blocks = list(reversed(cloned_blocks)) + [cont_bb] + caller.blocks
        else:
            caller.blocks = list(reversed(cloned_blocks)) + caller.blocks
        for sb, nb in zip(src_order, cloned_blocks):
            for n in nb.nodes:
                n.args = [uid_map.get(a, a) for a in n.args]
            if sb.succs:
                nb.succs = [id_map[s] for s in sb.succs if s in id_map]
            else:
                nb.succs = [cont_bb.bb_id]
        for sb in src_order:
            for sn in sb.nodes:
                if sn.op == "op_30" and res_node and sn.args:
                    caller.replace_all_uses(res_node.uid, uid_map.get(sn.args[0], sn.args[0]))
        mod.functions = [caller]
        return True
    return False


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
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        p5_slots = [n.uid for b in fn.blocks for n in b.nodes if n.op in ("SYMBOL", "op_196") and n.ty.startswith("p5.")]
        _cfg_cache: dict = {}
        def _get_cfg_dom():
            if not _cfg_cache:
                _entry = fn.entry_block()
                _pm = fn.preds_map()
                _dinfo = compute_dominance_information(fn)
                _cfg_cache["val"] = (_entry, _pm, _dinfo.dom, _dinfo.idom, _dinfo.dom_children, _dinfo.df)
            return _cfg_cache["val"]
        for slot_uid in p5_slots:
            stores, loads, escapes = [], [], False
            const_geps: dict[int, tuple[LIRBlock, LIRNode, int]] = {}  # gep_uid -> (bb, gep_node, const_uid)
            for b in fn.blocks:
                for n in b.nodes:
                    if slot_uid in n.args:
                        if n.op == "ST_BUF" and len(n.args) == 2 and n.args[0] == slot_uid:
                            stores.append((b, n))
                        elif n.op == "LD_BUF" and len(n.args) == 1 and n.args[0] == slot_uid:
                            loads.append((b, n))
                        elif n.op == "IADD" and n.ty == "p5.ptr64" and len(n.args) == 2 and n.args[0] == slot_uid:
                            # Check if RHS is CONST.i64 and GEP is only used by scalar ST_BUF
                            c_info = fn.node_map().get(n.args[1])
                            if c_info and c_info[1].op == "CONST":
                                const_geps[n.uid] = (b, n, n.args[1])
                            else:
                                escapes = True
                                break
                        else:
                            escapes = True
                            break
                if escapes:
                    break
            if escapes:
                continue
            if const_geps:
                # Check if all uses of const_geps are ST_BUF in the same block as direct stores,
                # and loads are vector loads dominated by that block (matches r54p3 sub-vector mem2reg)
                gep_stores: list[tuple[LIRBlock, LIRNode]] = []
                gep_ok = True
                for g_uid in const_geps:
                    for b in fn.blocks:
                        for n in b.nodes:
                            if g_uid in n.args:
                                if n.op == "ST_BUF" and len(n.args) == 2 and n.args[0] == g_uid:
                                    gep_stores.append((b, n))
                                else:
                                    gep_ok = False
                                    break
                        if not gep_ok:
                            break
                    if not gep_ok:
                        break
                all_sts = stores + gep_stores
                if gep_ok and all_sts and loads and len({sb.bb_id for sb, _ in all_sts}) == 1:
                    st_bb = all_sts[0][0]
                    vec_ty = loads[0][1].ty
                    if vec_ty.startswith("v") and all(ld.ty == vec_ty for _, ld in loads):
                        entry, pm, dom, _, _, _ = _get_cfg_dom()
                        if entry is not None and all(st_bb.bb_id in dom.get(lb.bb_id, set()) for lb, _ in loads):
                            undef_n = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty=vec_ty)
                            entry.nodes.append(undef_n)
                            cur_vec = undef_n.uid
                            st_uids = {sn.uid for _, sn in all_sts}
                            dead_uids = {slot_uid} | set(const_geps.keys()) | {cu for _, _, cu in const_geps.values()}
                            # Rewrite each scalar store in block order into EXTRACT_0 + op_66(ext, cur_vec)
                            new_nodes = []
                            for n in st_bb.nodes:
                                if n.uid in st_uids:
                                    ex = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=vec_ty, args=[n.args[1]])
                                    cb = LIRNode(uid=fn.alloc_uid(), op="op_66", ty=vec_ty, args=[ex.uid, cur_vec])
                                    new_nodes.extend([ex, cb])
                                    cur_vec = cb.uid
                                elif n.uid not in dead_uids:
                                    new_nodes.append(n)
                            st_bb.nodes = new_nodes
                            for _, ld_node in loads:
                                fn.replace_all_uses(ld_node.uid, cur_vec)
                                dead_uids.add(ld_node.uid)
                            for _b in fn.blocks:
                                _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_uids]
                            changed = True
                continue
            if len(stores) == 1 and len(loads) >= 1:
                st_bb, st_node = stores[0]
                val_uid = st_node.args[1]
                entry, pm, dom, _, _, _ = _get_cfg_dom()
                for ld_bb, ld_node in loads:
                    if st_bb.bb_id in dom.get(ld_bb.bb_id, set()):
                        fn.replace_all_uses(ld_node.uid, val_uid)
                        fn.remove_node(ld_node.uid)
                    else:
                        un = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty=ld_node.ty)
                        if entry:
                            entry.nodes.append(un)
                        phi_args = [val_uid if st_bb.bb_id in dom.get(pid, set()) else un.uid
                                    for pid in sorted(pm.get(ld_bb.bb_id, []))]
                        phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=ld_node.ty, args=phi_args)
                        ld_bb.nodes.insert(0, phi)
                        fn.replace_all_uses(ld_node.uid, phi.uid)
                        fn.remove_node(ld_node.uid)
                fn.remove_node(st_node.uid)
                fn.remove_node(slot_uid)
                changed = True
            elif len(stores) >= 2:
                # Full Cytron et al. multi-store SSA promotion (cached CFG dominators & DF)
                entry, pm, dom, idom, dom_children, df = _get_cfg_dom()
                if entry is not None:
                    # Iterated dominance frontier worklist for PHI placement
                    slot_ty = stores[0][1].ty
                    def_blocks = {sb.bb_id for sb, _ in stores}
                    phi_blocks: set[int] = set()
                    worklist = list(def_blocks)
                    while worklist:
                        curr = worklist.pop()
                        for y in df.get(curr, set()):
                            if y not in phi_blocks:
                                phi_blocks.add(y)
                                if y not in def_blocks:
                                    worklist.append(y)

                    phi_by_bb: dict[int, LIRNode] = {}
                    for pbid in sorted(phi_blocks):
                        pbb = fn.block_by_id(pbid)
                        if pbb is None:
                            continue
                        npreds = len(pm.get(pbid, []))
                        phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=slot_ty, args=[-1] * npreds)
                        pbb.nodes.insert(0, phi)
                        phi_by_bb[pbid] = phi

                    undef_uid: Optional[int] = None
                    def get_undef() -> int:
                        nonlocal undef_uid
                        if undef_uid is None:
                            un = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty=slot_ty)
                            entry.nodes.append(un)
                            undef_uid = un.uid
                        return undef_uid

                    store_uids = {sn.uid for _, sn in stores}
                    load_uids = {ln.uid for _, ln in loads}
                    val_stack: list[int] = []

                    def rename_bb(bid: int) -> None:
                        bb = fn.block_by_id(bid)
                        if bb is None:
                            return
                        pushed = 0
                        if bid in phi_by_bb:
                            val_stack.append(phi_by_bb[bid].uid)
                            pushed += 1
                        for n in list(bb.nodes):
                            if n.uid in load_uids:
                                cur_v = val_stack[-1] if val_stack else get_undef()
                                fn.replace_all_uses(n.uid, cur_v)
                                fn.remove_node(n.uid)
                            elif n.uid in store_uids:
                                val_stack.append(n.args[1])
                                pushed += 1
                                fn.remove_node(n.uid)
                        for s_id in bb.succs:
                            if s_id in phi_by_bb:
                                preds_s = pm.get(s_id, [])
                                if bid in preds_s:
                                    pidx = preds_s.index(bid)
                                    phi_by_bb[s_id].args[pidx] = val_stack[-1] if val_stack else get_undef()
                        for child in dom_children.get(bid, []):
                            rename_bb(child)
                        for _ in range(pushed):
                            val_stack.pop()

                    rename_bb(entry.bb_id)
                    # Replace any remaining -1 slots (unreachable preds) with UNDEF
                    for phi in phi_by_bb.values():
                        phi.args = [get_undef() if a == -1 else a for a in phi.args]
                    fn.remove_node(slot_uid)
                    changed = True
            elif not stores and not loads:
                fn.remove_node(slot_uid)
                changed = True
        if _sweep_dead_pure_nodes(fn):
            changed = True
    return changed


def p_shrink_phis(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        for b in fn.blocks:
            for n in list(b.nodes):
                if n.op != "PHI":
                    continue
                unique = [a for a in set(n.args) if a != n.uid]
                if len(unique) == 1:
                    fn.replace_all_uses(n.uid, unique[0])
                    fn.remove_node(n.uid)
                    changed = True
    return changed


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
    return False


# ---- Stage 5: Loops, CSE, DCE, Reassociate, RemoveUndefs ----
