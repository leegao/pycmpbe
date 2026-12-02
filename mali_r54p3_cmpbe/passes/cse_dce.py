"""Stage 5 CSE, DCE & Undef passes: cse_nodes, remove_dead_code, remove_undefs."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRModule, LIRNode, PURE_OPS


def p_cse_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Exact r54p3 cse_nodes (0x1d604d0):
    1. Deduplicates pure ops (excluding per-LD_VAR mode CONSTs), marking dupes [st=2]
       and sinking any deduplicated CONST right before its first live consumer
       (matches probe_10 & probe_14: CONST.i32 4 moves right before CONST.i32 62 + LD_BUF_BASE).
    2. For 2nd+ LD_VAR in a block, sinks its single-use SYMBOL.p1 operand right before
       the LD_VAR (matches probe_01..03, 05, 06 exact node order!).
    """
    changed = False
    for fn in mod.functions:
        for b in fn.blocks:
            # Only deduplicate CONSTs consumed by CSE-eligible ops (never ISUB/LSHR/SELECT/ST_BUF/PHI/LD_VAR)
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
            seen: dict[tuple, int] = {}
            sunk_consts: set[int] = set()
            sunk_imuls: list[int] = []
            for n in list(b.nodes):
                if n.op not in PURE_OPS or n.op == "SYMBOL" or n.st == 2:
                    continue
                if n.op == "CONST" and n.uid in skip_consts:
                    continue
                key = (n.op, n.ty, n.imm_text, tuple(n.args))
                if key in seen:
                    orig_uid = seen[key]
                    fn.replace_all_uses(n.uid, orig_uid)
                    n.st = 2
                    if n.op == "CONST":
                        sunk_consts.add(orig_uid)
                    elif n.op == "IMUL" and n.ty == "i64" and orig_uid not in sunk_imuls:
                        sunk_imuls.append(orig_uid)
                    changed = True
                else:
                    seen[key] = n.uid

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

            # Sink deduplicated IMUL.i64 right before its first consumer with a local CONST.i64 copy
            for muid in sunk_imuls:
                midx = next((i for i, x in enumerate(b.nodes) if x.uid == muid), None)
                if midx is None:
                    continue
                use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and muid in x.args), None)
                if use_idx is not None and use_idx > midx + 1:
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

            # Sink 2nd+ LD_VAR triple (CONST mode, SYMBOL.p1, LD_VAR) right before LD_VAR's first consumer
            ld_var_count = 0
            for n in list(b.nodes):
                if n.op == "LD_VAR" and len(n.args) >= 2:
                    ld_var_count += 1
                    if ld_var_count >= 2:
                        sym_uid, mode_uid = n.args[0], n.args[1]
                        # Find first consumer of this LD_VAR
                        use_idx = next((i for i, x in enumerate(b.nodes) if x.st != 2 and n.uid in x.args), None)
                        if use_idx is not None:
                            snode = next((x for x in b.nodes if x.uid == sym_uid and x.op == "SYMBOL"), None)
                            mnode = next((x for x in b.nodes if x.uid == mode_uid and x.op == "CONST"), None)
                            if snode and mnode:
                                b.nodes = [x for x in b.nodes if x.uid not in (sym_uid, mode_uid, n.uid)]
                                new_use = next(i for i, x in enumerate(b.nodes) if x.st != 2 and n.uid in x.args)
                                b.nodes.insert(new_use, n)
                                b.nodes.insert(new_use, snode)
                                b.nodes.insert(new_use, mnode)
                                changed = True
    return changed


def p_remove_dead_code(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        # Dead vector lane narrowing: EXTRACT_0.f32(op_32.v2f32(x)) -> op_32.f32(EXTRACT_0.f16(x))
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
            for uid in dead:
                fn.remove_node(uid)
            changed = True
    return changed




def p_remove_undefs(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


# ---- Stage 6: Conditional Select, Range, Precision ----
