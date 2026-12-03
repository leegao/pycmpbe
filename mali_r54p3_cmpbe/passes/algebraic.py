"""Stage 3 & Stage 4 Algebraic/Folding passes: pre_expand_optimize, simplify_nodes, constant_fold_blocks."""
from __future__ import annotations

import re

from mali_r54p3_cmpbe.codec import format_f32_const, parse_f32_const
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRModule, LIRNode


def p_pre_expand_optimize(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


def p_simplify_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
            while True:
                uc = fn.use_counts()
                dead = [
                    dn.uid
                    for db in fn.blocks
                    for di, dn in enumerate(db.nodes)
                    if dn.op in ("CONST", "SYMBOL")
                    and uc.get(dn.uid, 0) == 0
                    and not (len(db.succs) == 2 and di == len(db.nodes) - 1)
                ]
                if not dead:
                    break
                dead_set = set(dead)
                for _b in fn.blocks:
                    _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
        for b in fn.blocks:
            # Rule 1: FDIV (op_4) -> FRCP (op_9) + FMUL (op_5) [gated by unsafe math]
            if cfg.enable_unsafe_math_optimizations:
                i = 0
                while i < len(b.nodes):
                    n = b.nodes[i]
                    if n.op == "op_4" and len(n.args) == 2:
                        a_u, b_u = n.args
                        rcp = LIRNode(uid=fn.alloc_uid(), op="op_9", ty=n.ty, args=[b_u])
                        # Canonicalize commutative FMUL: keep CONST on RHS (matches 0x1d86e40)
                        a_node = next((x for blk in fn.blocks for x in blk.nodes if x.uid == a_u), None)
                        if a_node is not None and a_node.op == "CONST":
                            n.op, n.args = "op_5", [rcp.uid, a_u]
                        else:
                            n.op, n.args = "op_5", [a_u, rcp.uid]
                        b.nodes.insert(i, rcp)
                        changed = True
                        i += 2
                    else:
                        i += 1
            # Rule 2: FADD(FMUL(x, c1), FMUL(x, c2)) -> CONST(c1+c2) + FMUL(x, sum) [gated by unsafe math]
            if cfg.enable_unsafe_math_optimizations:
                nmap = fn.node_map()
                i = 0
                while i < len(b.nodes):
                    n = b.nodes[i]
                    if n.op == "FADD" and len(n.args) == 2 and n.ty == "f32":
                        li, ri = nmap.get(n.args[0]), nmap.get(n.args[1])
                        if li and ri and li[1].op == "op_5" and ri[1].op == "op_5":
                            ln, rn = li[1], ri[1]
                            if len(ln.args) == 2 and len(rn.args) == 2 and ln.args[0] == rn.args[0]:
                                c1, c2 = nmap.get(ln.args[1]), nmap.get(rn.args[1])
                                if c1 and c2 and c1[1].op == "CONST" and c2[1].op == "CONST":
                                    v1 = parse_f32_const(c1[1].imm_text)
                                    v2 = parse_f32_const(c2[1].imm_text)
                                    if v1 is not None and v2 is not None:
                                        cs = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32",
                                                     imm_text=format_f32_const(v1 + v2))
                                        ml = LIRNode(uid=fn.alloc_uid(), op="op_5", ty="f32",
                                                     args=[ln.args[0], cs.uid])
                                        cidx = next((j for j in range(i + 1, len(b.nodes))
                                                     if n.uid in b.nodes[j].args), i)
                                        fn.replace_all_uses(n.uid, ml.uid)
                                        b.nodes.insert(cidx, ml)
                                        b.nodes.insert(cidx, cs)
                                        for du in (n.uid, ln.uid, rn.uid, c1[1].uid, c2[1].uid):
                                            if fn.use_counts().get(du, 0) == 0:
                                                fn.remove_node(du)
                                        changed = True
                                        nmap = fn.node_map()
                                        continue
                    i += 1
        # Rule 3: ZEXT.i32(CONST.i16 k) -> CONST.i32 k & BITCAST(CONST) -> CONST
        for b in fn.blocks:
            nmap = fn.node_map()
            for n in list(b.nodes):
                if n.op == "ZEXT" and n.ty == "i32" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op == "CONST" and si[1].ty == "i16":
                        cn = si[1]
                        n.op, n.args, n.imm_text = "CONST", [], cn.imm_text
                        if fn.use_counts().get(cn.uid, 0) == 0:
                            fn.remove_node(cn.uid)
                        changed = True
                elif n.op == "BITCAST" and n.ty == "i32" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op == "CONST" and si[1].ty in ("b32", "v4i8"):
                        cn = si[1]
                        n.op, n.args, n.imm_text = "CONST", [], cn.imm_text
                        if fn.use_counts().get(cn.uid, 0) == 0:
                            fn.remove_node(cn.uid)
                        # If folded from v4i8, sink right before its consumer (matches probe_12 bb.4)
                        if cn.ty == "v4i8":
                            use_i = next((i for i, x in enumerate(b.nodes) if n.uid in x.args), None)
                            cur_i = next((i for i, x in enumerate(b.nodes) if x.uid == n.uid), None)
                            if use_i is not None and cur_i is not None and cur_i < use_i - 1:
                                b.nodes.insert(use_i - 1, b.nodes.pop(cur_i))
                        changed = True
                elif n.op == "SHL" and n.ty in ("i16", "i32") and len(n.args) == 2:
                    si = nmap.get(n.args[1])
                    if si and si[1].op == "CONST" and si[1].imm_text:
                        m_sh = re.match(r"(\d+)\s*\(0x([0-9a-fA-F]+)\)", si[1].imm_text)
                        if m_sh:
                            k = int(m_sh.group(1))
                            if 1 <= k <= 15:
                                mul_val = 1 << k
                                mul_imm = f"{mul_val} ({hex(mul_val)})"
                                if fn.use_counts().get(si[1].uid, 0) == 1:
                                    si[1].imm_text = mul_imm
                                    n.op = "IMUL"
                                    # Match r54p3 cmpbep_node_replace -> list_move_up_before:
                                    # place CONST+IMUL immediately before first consumer if only pure/CONST nodes intervene.
                                    cur_i = b.nodes.index(n)
                                    c_i = b.nodes.index(si[1]) if si[1] in b.nodes else -1
                                    use_i = next((j for j in range(cur_i + 1, len(b.nodes)) if n.uid in b.nodes[j].args), None)
                                    if use_i is not None and c_i >= 0 and c_i < cur_i:
                                        if use_i > cur_i + 1 and all(b.nodes[k].op in ("CONST", "op_164", "LSHR", "ASHR", "SHL") for k in range(cur_i + 1, use_i)):
                                            b.nodes.pop(cur_i)
                                            b.nodes.pop(c_i)
                                            ins = use_i - 2
                                            b.nodes.insert(ins, si[1])
                                            b.nodes.insert(ins + 1, n)
                                        elif c_i < cur_i - 1:
                                            b.nodes.pop(c_i)
                                            b.nodes.insert(cur_i - 1, si[1])
                                else:
                                    mc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=n.ty, imm_text=mul_imm)
                                    idx = b.nodes.index(n)
                                    b.nodes.insert(idx, mc)
                                    n.op = "IMUL"
                                    n.args = [n.args[0], mc.uid]
                                changed = True
                                nmap = fn.node_map()
                elif n.op == "EXTRACT" and len(n.args) == 2:
                    ci = nmap.get(n.args[1])
                    if ci and ci[1].op == "CONST":
                        cn = ci[1]
                        n.op = "EXTRACT_0"
                        n.args = [n.args[0]]
                        if fn.use_counts().get(cn.uid, 0) == 0:
                            fn.remove_node(cn.uid)
                        cur_i = b.nodes.index(n)
                        use_i = next((j for j in range(cur_i + 1, len(b.nodes)) if n.uid in b.nodes[j].args), None)
                        if use_i is not None and use_i > cur_i + 1:
                            if all(b.nodes[k].op == "CONST" for k in range(cur_i + 1, use_i)):
                                b.nodes.pop(cur_i)
                                b.nodes.insert(use_i - 1, n)
                        changed = True
                        nmap = fn.node_map()
                elif n.op == "AND" and n.ty == "i32" and len(n.args) == 2:
                    ci = nmap.get(n.args[1])
                    if ci and ci[1].op == "CONST" and ci[1].imm_text in ("65535 (0xffff)", "255 (0xff)"):
                        cn = ci[1]
                        narrow_ty = "i16" if cn.imm_text == "65535 (0xffff)" else "i8"
                        idx = b.nodes.index(n)
                        tr = LIRNode(uid=fn.alloc_uid(), op="TRUNC", ty=narrow_ty, args=[n.args[0]])
                        n.op = "ZEXT"
                        n.args = [tr.uid]
                        b.nodes.insert(idx, tr)
                        if fn.use_counts().get(cn.uid, 0) == 0:
                            fn.remove_node(cn.uid)
                        # Match transform_bitwise_and (0x1d73c40) -> cmpbep_node_replace -> list_move_up_before:
                        # newly-created TRUNC+ZEXT sit right before their earliest same-BB consumer past intervening CONSTs.
                        cur_i = b.nodes.index(n)
                        tr_i = b.nodes.index(tr)
                        use_i = next((j for j in range(cur_i + 1, len(b.nodes)) if n.uid in b.nodes[j].args), None)
                        if use_i is not None and tr_i == cur_i - 1 and use_i > cur_i + 1:
                            if all(b.nodes[k].op == "CONST" for k in range(cur_i + 1, use_i)):
                                b.nodes.pop(cur_i)
                                b.nodes.pop(tr_i)
                                ins = use_i - 2
                                b.nodes.insert(ins, tr)
                                b.nodes.insert(ins + 1, n)
                        changed = True
                        nmap = fn.node_map()
                elif n.op == "EXTRACT_0" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].ty == n.ty and not n.ty.startswith("v"):
                        fn.replace_all_uses(n.uid, si[1].uid)
                        fn.remove_node(n.uid)
                        changed = True
                        nmap = fn.node_map()
                    elif si and si[1].op == "EXTRACT_0" and len(si[1].args) == 1:
                        inner = si[1]
                        src_uid = inner.args[0]
                        n.args = [src_uid]
                        if fn.use_counts().get(inner.uid, 0) == 0:
                            fn.remove_node(inner.uid)
                        # Match cmpbep_optimize_swizzle (0x1d6dca0): if nested swizzle collapses
                        # to an identity scalar swizzle (src.ty == n.ty), replace with src directly.
                        src_info = nmap.get(src_uid)
                        if src_info and src_info[1].ty == n.ty and not n.ty.startswith("v"):
                            fn.replace_all_uses(n.uid, src_uid)
                            fn.remove_node(n.uid)
                            changed = True
                            nmap = fn.node_map()
                            continue
                        # Match r54p3: sink newly-rewritten EXTRACT_0 past intervening CONSTs to first consumer
                        cur_i = b.nodes.index(n)
                        use_i = next((j for j in range(cur_i + 1, len(b.nodes)) if n.uid in b.nodes[j].args), None)
                        if use_i is not None and use_i > cur_i + 1:
                            if all(b.nodes[k].op == "CONST" for k in range(cur_i + 1, use_i)):
                                b.nodes.pop(cur_i)
                                b.nodes.insert(use_i - 1, n)
                        changed = True
                        nmap = fn.node_map()
                    elif si and si[1].op == "op_66" and len(si[1].args) >= 1:
                        vc = si[1]
                        first_lane = nmap.get(vc.args[0])
                        if first_lane and first_lane[1].op == "EXTRACT_0" and len(first_lane[1].args) == 1:
                            src_info = nmap.get(first_lane[1].args[0])
                            if src_info and src_info[1].ty == n.ty:
                                fn.replace_all_uses(n.uid, src_info[1].uid)
                                fn.remove_node(n.uid)
                                for du in (vc.uid, first_lane[1].uid, *vc.args[1:]):
                                    if fn.use_counts().get(du, 0) == 0:
                                        fn.remove_node(du)
                                changed = True
                                nmap = fn.node_map()
                elif n.op == "op_40" and n.ty == "v2f16" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op == "op_66" and si[1].ty == "v2f32" and len(si[1].args) == 2:
                        vc = si[1]
                        e0, e1 = nmap.get(vc.args[0]), nmap.get(vc.args[1])
                        if (e0 and e1 and e0[1].op == "EXTRACT_0" and e1[1].op == "EXTRACT_0"
                                and len(e0[1].args) == 1 and len(e1[1].args) == 1):
                            a_u, b_u = e0[1].args[0], e1[1].args[0]
                            idx = b.nodes.index(n)
                            cv_b = LIRNode(uid=fn.alloc_uid(), op="op_40", ty="f16", args=[b_u])
                            ex_b = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v2f16", args=[cv_b.uid])
                            cv_a = LIRNode(uid=fn.alloc_uid(), op="op_40", ty="f16", args=[a_u])
                            ex_a = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v2f16", args=[cv_a.uid])
                            n.op = "op_66"
                            n.args = [ex_a.uid, ex_b.uid]
                            for offset, node in enumerate((cv_b, ex_b, cv_a, ex_a)):
                                b.nodes.insert(idx + offset, node)
                            for du in (vc.uid, e0[1].uid, e1[1].uid):
                                if fn.use_counts().get(du, 0) == 0:
                                    fn.remove_node(du)
                            changed = True
                            nmap = fn.node_map()
                elif n.op == "ST_BUF" and len(n.args) == 2:
                    vi = nmap.get(n.args[1])
                    if vi and vi[1].op == "BITCAST" and len(vi[1].args) == 1:
                        src_i = nmap.get(vi[1].args[0])
                        if src_i is not None:
                            bc = vi[1]
                            n.ty = src_i[1].ty
                            n.args[1] = src_i[1].uid
                            if fn.use_counts().get(bc.uid, 0) == 0:
                                fn.remove_node(bc.uid)
                            # Match r54p3 simplify_nodes: when ST_BUF strips BITCAST over op_66(EXTRACT_0, EXTRACT_0),
                            # op_66 operands are rebuilt in reverse evaluation order
                            if src_i[1].op == "op_66" and len(src_i[1].args) == 2:
                                e0i, e1i = nmap.get(src_i[1].args[0]), nmap.get(src_i[1].args[1])
                                if (e0i and e1i and e0i[0] is b and e1i[0] is b
                                        and e0i[1].op == "EXTRACT_0" and e1i[1].op == "EXTRACT_0"):
                                    i0, i1 = b.nodes.index(e0i[1]), b.nodes.index(e1i[1])
                                    if i1 == i0 + 1:
                                        b.nodes[i0], b.nodes[i1] = b.nodes[i1], b.nodes[i0]
                            changed = True
                            nmap = fn.node_map()

    return changed


def p_split_vector_combine(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False




def p_constant_fold_blocks(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        # Match CompilerDriver: cmpbep_node_free_unused sweeps prior [st=2] tombstones
        # BEFORE constant_fold_blocks runs, so newly-tombstoned PHI/UNDEF/CONST from
        # branch folding remain [st=2] until the next pass.
        if fn.sweep_st2():
            changed = True
        folded_branch = False
        for b in list(fn.blocks):
            if len(b.succs) == 2 and b.nodes and b.nodes[-1].op == "CONST" and b.nodes[-1].imm_text == "0 (0x0)":
                dead_bid = b.succs[1]
                dead_bb = fn.block_by_id(dead_bid)
                if dead_bb and all(n.st == 2 for n in dead_bb.nodes):
                    keep_bid = b.succs[0]
                    b.succs = [keep_bid]
                    b.nodes[-1].st = 2
                    fn.blocks = [blk for blk in fn.blocks if blk.bb_id != dead_bid]
                    join_bb = fn.block_by_id(keep_bid)
                    if join_bb:
                        for n in join_bb.nodes:
                            if n.op == "PHI" and len(n.args) == 2:
                                nmap = fn.node_map()
                                live_arg = next((a for a in n.args if a in nmap and nmap[a][1].op != "UNDEF"), n.args[-1])
                                for a in n.args:
                                    if a != live_arg and a in nmap and nmap[a][1].op == "UNDEF":
                                        nmap[a][1].st = 2
                                fn.replace_all_uses(n.uid, live_arg)
                                n.args = [live_arg]
                                n.st = 2
                    folded_branch = True
                    changed = True
        if folded_branch:
            continue
        while True:
            uc = fn.use_counts()
            dead = [
                n.uid
                for b in fn.blocks
                for idx, n in enumerate(b.nodes)
                if n.op in DCE_PURE_OPS
                and uc.get(n.uid, 0) == 0
                and not (len(b.succs) == 2 and idx == len(b.nodes) - 1)
            ]
            if not dead:
                break
            dead_set = set(dead)
            for _b in fn.blocks:
                _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
            changed = True
    return changed




def p_reassociate_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


