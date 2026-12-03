"""Stage 5 CSE, DCE & Undef passes: cse_nodes, remove_dead_code, remove_undefs."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRModule, LIRNode, PURE_OPS


def _collect_buf_addr_ancestors(b_nodes: list[LIRNode]) -> set[int]:
    """Match r54p3 cse_nodes helper 0x1d61950: recursively collect all same-block
    ancestor nodes of LD_BUF (op_222) and ST_BUF (op_231) address operands (arg 0).
    Only CONST nodes reachable from LD_BUF/ST_BUF addresses enter bucket 0 for CSE.
    """
    by_uid = {n.uid: n for n in b_nodes if n.st != 2}
    visited: set[int] = set()

    def walk(uid: int) -> None:
        if uid in visited:
            return
        node = by_uid.get(uid)
        if node is None:
            return
        visited.add(uid)
        for a in node.args:
            walk(a)

    for n in b_nodes:
        if n.st != 2 and n.op in ("LD_BUF", "ST_BUF") and n.args:
            walk(n.args[0])
    return visited


def p_cse_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """r54p3 cse_nodes (0x1d604d0):
    1. Bucketed intra-block CSE matching 0x1d60f20..0x1d614e4:
       - CONST nodes (0-operand) are ONLY CSE-eligible when reachable from a
         LD_BUF/ST_BUF address operand (0x1d61100 -> 0x1d61950), never for
         atomics (op_197/op_208), data arithmetic, or image ops.
       - Non-CONST pure ops compare CONST operands structurally by value
         (matching 1d9eaa0), preferring the instance whose CONSTs are already
         in LD_BUF/ST_BUF address trees when merging.
       - General 0-operand nodes (e.g. op_85) are excluded (0x1d61398..0x1d613b4).
       - Sinks deduplicated CONSTs right before their first live consumer.
    2. Phase 1 load-symbol sinking (0x1d60670..0x1d60cd0):
       - For 2nd+ LD_VAR (op_211) or LD_ATTR (op_214) in a block, sinks its
         single-use SYMBOL (and mode CONST for LD_VAR) right before its first
         consumer.
    """
    changed = False
    for fn in mod.functions:
        for b in fn.blocks:
            addr_ancestors = _collect_buf_addr_ancestors(b.nodes)
            const_cse_ops = {"IMUL", "IADD", "LD_BUF_BASE", "SHL", "AND", "OR", "XOR", "ZEXT", "SEXT", "TRUNC"}
            skip_consts: set[int] = set()
            for x in b.nodes:
                if x.st == 2:
                    continue
                if x.op not in const_cse_ops:
                    for a in x.args:
                        skip_consts.add(a)
            for other_b in fn.blocks:
                if other_b is b:
                    continue
                for x in other_b.nodes:
                    if x.op == "PHI":
                        for a in x.args:
                            skip_consts.add(a)

            # Pass 1: Deduplicate LD_BUF/ST_BUF address-tree CONSTs (bucket 0)
            seen_const: dict[tuple, int] = {}
            sunk_consts: set[int] = set()
            for n in list(b.nodes):
                if n.op != "CONST" or n.st == 2:
                    continue
                if n.uid in skip_consts or n.uid not in addr_ancestors:
                    continue
                ckey = (n.ty, n.imm_text)
                if ckey in seen_const:
                    orig_uid = seen_const[ckey]
                    fn.replace_all_uses(n.uid, orig_uid)
                    n.st = 2
                    sunk_consts.add(orig_uid)
                    changed = True
                else:
                    seen_const[ckey] = n.uid

            # Pass 2: Deduplicate non-CONST pure ops (matching 1d9eaa0 structural CONST equality)
            by_uid = {x.uid: x for x in b.nodes}
            seen_ops: dict[tuple, int] = {}
            sunk_imuls: list[int] = []
            sunk_reordered: list[int] = []

            def struct_arg(auid: int):
                an = by_uid.get(auid)
                if an is not None and an.op == "CONST":
                    return ("CONST", an.ty, an.imm_text)
                return auid

            for n in list(b.nodes):
                if n.op not in PURE_OPS or n.op in ("SYMBOL", "CONST") or n.st == 2:
                    continue
                if len(n.args) == 0:
                    continue
                key = (n.op, n.ty, n.imm_text, tuple(struct_arg(a) for a in n.args))
                if key in seen_ops:
                    orig_uid = seen_ops[key]
                    orig_node = by_uid[orig_uid]
                    # If the later copy is in addr_ancestors (so its CONST args were deduplicated
                    # into canonical bucket-0 CONSTs) and the earlier copy was not, rewrite earlier's
                    # CONST args to match the canonical bucket-0 CONSTs.
                    if orig_uid not in addr_ancestors and n.uid in addr_ancestors:
                        pos_map = {x.uid: idx for idx, x in enumerate(b.nodes)}
                        orig_pos = pos_map.get(orig_uid, -1)
                        new_args = []
                        for oa, na in zip(orig_node.args, n.args):
                            if pos_map.get(na, 10**9) < orig_pos:
                                new_args.append(na)
                            else:
                                new_args.append(oa)
                        orig_node.args = new_args
                    fn.replace_all_uses(n.uid, orig_uid)
                    n.st = 2
                    if n.op == "IMUL" and n.ty == "i64" and orig_uid not in sunk_imuls:
                        sunk_imuls.append(orig_uid)
                    elif n.op in ("ZEXT", "IMUL") and orig_uid not in sunk_reordered:
                        sunk_reordered.append(orig_uid)
                    changed = True
                else:
                    seen_ops[key] = n.uid

            for cuid in sunk_consts:
                cidx = next((i for i, x in enumerate(b.nodes) if x.uid == cuid), None)
                if cidx is None:
                    continue
                use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and cuid in x.args), None)
                if use_idx is not None and use_idx > cidx + 1:
                    ins = use_idx
                    while ins > cidx + 1 and b.nodes[ins - 1].op == "CONST" and b.nodes[ins - 1].uid in b.nodes[use_idx].args:
                        ins -= 1
                    cnode = b.nodes.pop(cidx)
                    b.nodes.insert(ins - 1, cnode)

            # Match r54p3 tombstone-replacement placement for CSE'd ZEXT/IMUL.i32:
            # when the surviving node immediately precedes a CONST that is used by its first consumer,
            # the replacement sits right before that consumer (after the CONST).
            for ruid in sunk_reordered:
                ridx = next((i for i, x in enumerate(b.nodes) if x.uid == ruid), None)
                if ridx is None:
                    continue
                use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and ruid in x.args), None)
                if use_idx is not None and use_idx > ridx + 1:
                    if all(b.nodes[k].op == "CONST" or b.nodes[k].st == 2 for k in range(ridx + 1, use_idx)):
                        rnode = b.nodes[ridx]
                        if rnode.op == "IMUL":
                            if len(rnode.args) == 2 and ridx > 0 and b.nodes[ridx - 1].uid == rnode.args[1] and b.nodes[ridx - 1].op == "CONST":
                                rhs_c = b.nodes[ridx - 1]
                                if fn.use_counts().get(rhs_c.uid, 0) == 1 and rhs_c.uid not in sunk_consts:
                                    b.nodes.pop(ridx)
                                    b.nodes.pop(ridx - 1)
                                    b.nodes.insert(use_idx - 2, rhs_c)
                                    b.nodes.insert(use_idx - 1, rnode)
                        else:
                            b.nodes.pop(ridx)
                            b.nodes.insert(use_idx - 1, rnode)

            # Sink deduplicated IMUL.i64 right before its first consumer when its CONST was shared
            for muid in sunk_imuls:
                midx = next((i for i, x in enumerate(b.nodes) if x.uid == muid), None)
                if midx is None:
                    continue
                use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and muid in x.args), None)
                if use_idx is not None and use_idx > midx + 1:
                    mnode = b.nodes[midx]
                    if len(mnode.args) == 2 and midx > 0 and b.nodes[midx - 1].op == "ZEXT" and b.nodes[midx - 1].uid == mnode.args[0]:
                        # ZEXT was already moved after CONST.i64; keep IMUL.i64 right after ZEXT
                        if midx >= 2 and b.nodes[midx - 2].uid == mnode.args[1]:
                            continue
                    mnode = b.nodes.pop(midx)
                    ins = use_idx - 1
                    if len(mnode.args) == 2:
                        rhs_node = next((x for x in b.nodes if x.uid == mnode.args[1] and x.op == "CONST"), None)
                        if rhs_node is not None:
                            cclone = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=rhs_node.ty, imm_text=rhs_node.imm_text)
                            mnode.args = [mnode.args[0], cclone.uid]
                            b.nodes.insert(ins, cclone)
                            ins += 1
                    b.nodes.insert(ins, mnode)

            # Phase-1 LD_VAR (0x1d60a54..0x1d60c00) & LD_ATTR (0x1d60670) hoisting/tombstone cloning:
            # For each LD_VAR in a single-block/entry function, r54p3 emits a hoisted
            # (SYMBOL, CONST, LD_VAR) and leaves the original (CONST, SYMBOL, LD_VAR [st=2])
            # tombstone right before the first consumer (swept later by #22 simplify_nodes).
            ld_var_count = 0
            ld_attr_count = 0
            for n in list(b.nodes):
                if n.st == 2:
                    continue
                if n.op == "LD_VAR" and len(n.args) >= 2:
                    ld_var_count += 1
                    sym_uid, mode_uid = n.args[0], n.args[1]
                    use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and n.uid in x.args), None)
                    snode = next((x for x in b.nodes if x.uid == sym_uid and x.op == "SYMBOL"), None)
                    mnode = next((x for x in b.nodes if x.uid == mode_uid and x.op == "CONST"), None)
                    if ld_var_count >= 2 and use_idx is not None and snode and mnode:
                        # Leave original SYMBOL/CONST/LD_VAR[st=2] in place and insert live clone before first consumer
                        n.st = 2
                        new_m = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=mnode.ty, imm_text=mnode.imm_text)
                        new_s = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty=snode.ty)
                        new_ld = LIRNode(uid=fn.alloc_uid(), op="LD_VAR", ty=n.ty, args=[new_s.uid, new_m.uid])
                        fn.replace_all_uses(n.uid, new_ld.uid)
                        new_use = next(i for i, x in enumerate(b.nodes) if x.st != 2 and new_ld.uid in x.args)
                        b.nodes.insert(new_use, new_m)
                        b.nodes.insert(new_use + 1, new_s)
                        b.nodes.insert(new_use + 2, new_ld)
                        changed = True
                    elif ld_var_count == 1 and use_idx is not None and snode and mnode:
                        dead_m = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=mnode.ty, imm_text=mnode.imm_text)
                        dead_s = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty=snode.ty)
                        dead_ld = LIRNode(uid=fn.alloc_uid(), op="LD_VAR", ty=n.ty, args=[dead_s.uid, dead_m.uid], st=2)
                        b.nodes.insert(use_idx, dead_m)
                        b.nodes.insert(use_idx + 1, dead_s)
                        b.nodes.insert(use_idx + 2, dead_ld)
                        changed = True
                elif n.op == "op_214" and len(n.args) == 1:
                    ld_attr_count += 1
                    if ld_attr_count >= 2:
                        sym_uid = n.args[0]
                        use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and n.uid in x.args), None)
                        if use_idx is not None:
                            snode = next((x for x in b.nodes if x.uid == sym_uid and x.op == "SYMBOL"), None)
                            if snode is not None and fn.use_counts().get(sym_uid, 0) == 1:
                                b.nodes = [x for x in b.nodes if x.uid not in (sym_uid, n.uid)]
                                new_use = next(i for i, x in enumerate(b.nodes) if x.st != 2 and n.uid in x.args)
                                b.nodes.insert(new_use, n)
                                b.nodes.insert(new_use, snode)
                                changed = True
    return changed


def p_remove_dead_code(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        uc = fn.use_counts()
        nmap = fn.node_map()
        for b in fn.blocks:
            for idx, n in enumerate(list(b.nodes)):
                if n.op == "EXTRACT_0" and n.ty == "f32" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op == "op_32" and si[1].ty == "v2f32" and uc.get(si[1].uid, 0) == 1:
                        vec_op = si[1]
                        src_u = vec_op.args[0]
                        src_i = nmap.get(src_u)
                        if src_i and src_i[1].ty == "v2f16":
                            ex_f16 = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="f16", args=[src_u])
                            sc_ext = LIRNode(uid=fn.alloc_uid(), op="op_32", ty="f32", args=[ex_f16.uid])
                            re_v2 = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v2f32", args=[sc_ext.uid])
                            pos = b.nodes.index(n)
                            b.nodes.insert(pos, ex_f16)
                            b.nodes.insert(pos + 1, sc_ext)
                            b.nodes.insert(pos + 2, re_v2)
                            n.args = [re_v2.uid]
                            vec_op.st = 2
                            changed = True
        while True:
            uc = fn.use_counts()
            dead = [n.uid for b in fn.blocks for n in b.nodes
                    if n.op in DCE_PURE_OPS and uc.get(n.uid, 0) == 0]
            if not dead:
                break
            dead_set = set(dead)
            for _b in fn.blocks:
                _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
            changed = True
    return changed


def p_remove_undefs(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False
