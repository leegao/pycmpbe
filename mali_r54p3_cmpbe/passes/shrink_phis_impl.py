"""Upstream-faithful shrink_phis pass (libGLES_mali.so 0x1d86240, 0x1d86640)."""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode


_TY_RE = re.compile(r"^(?:v(\d+))?([fib])(\d+)$")

# Decoded from libGLES_mali.so 0x1da70a0 (can_use_16bit) jump table 0x40e2fd
_CAN_USE_16BIT_OPS = {
    "FADD", "FSUB", "FMUL", "FCMP", "BLEND",
    "op_1", "op_3", "op_5", "op_8", "op_9", "op_10", "op_22",
    "op_69", "op_70", "op_121", "op_142", "op_143", "op_145", "op_147",
    "op_165", "op_174", "op_176", "op_179", "op_180", "op_183",
}


def _parse_scalar_or_vec_ty(ty: str) -> Optional[tuple[int, str, int]]:
    m = _TY_RE.match(ty)
    if not m:
        return None
    vec_len = int(m.group(1)) if m.group(1) else 1
    base = m.group(2)
    bits = int(m.group(3))
    return vec_len, base, bits


def _make_ty(vec_len: int, base: str, bits: int) -> str:
    prefix = f"v{vec_len}" if vec_len > 1 else ""
    return f"{prefix}{base}{bits}"


def _parse_const_words(imm_text: Optional[str]) -> Optional[list[int]]:
    if not imm_text:
        return None
    words: list[int] = []
    for tok in imm_text.split(","):
        tok = tok.strip()
        m = re.search(r"\((0x[0-9a-fA-F]+)\)", tok)
        if m:
            words.append(int(m.group(1), 16) & 0xFFFFFFFF)
        else:
            try:
                if tok.startswith("0x") or tok.startswith("-0x"):
                    words.append(int(tok, 16) & 0xFFFFFFFF)
                elif "." in tok or "e" in tok.lower() or tok in ("nan", "inf", "-inf"):
                    f = float(tok)
                    words.append(struct.unpack("<I", struct.pack("<f", f))[0])
                else:
                    words.append(int(tok, 10) & 0xFFFFFFFF)
            except ValueError:
                return None
    return words


def _f32_bits_to_f16_exact(u32: int) -> Optional[int]:
    f = struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]
    try:
        h_bytes = struct.pack("<e", f)
    except OverflowError:
        return None
    h_u16 = struct.unpack("<H", h_bytes)[0]
    f_rt = struct.unpack("<e", h_bytes)[0]
    u32_rt = struct.unpack("<I", struct.pack("<f", f_rt))[0]
    if math.isnan(f) and math.isnan(f_rt):
        return h_u16
    if u32_rt == (u32 & 0xFFFFFFFF):
        return h_u16
    return None


def _i32_bits_to_i16_exact(u32: int) -> Optional[int]:
    s32 = struct.unpack("<i", struct.pack("<I", u32 & 0xFFFFFFFF))[0]
    if -32768 <= s32 <= 32767:
        return s32 & 0xFFFF
    return None


def _format_const_16(base: str, vals16: list[int]) -> str:
    parts = []
    for v in vals16:
        v16 = v & 0xFFFF
        if base == "f":
            parts.append(f"{v16} (0x{v16:x})")
        else:
            s16 = v16 - 0x10000 if (v16 & 0x8000) else v16
            parts.append(f"{s16} (0x{v16:x})")
    return ", ".join(parts)


@dataclass
class _ShrinkState:
    has_non_16bit_input: bool = False
    has_16bit_consumer: bool = False
    has_combine_or_select_use: bool = False
    seen_zext: bool = False
    seen_sext: bool = False

    @property
    def mixed_zext_sext(self) -> bool:
        return self.seen_zext and self.seen_sext


def _can_shrink_phi(
    fn: LIRFunction,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    uses: dict[int, list[tuple[LIRBlock, LIRNode, int]]],
    phi: LIRNode,
    depth: int,
    visited: set[int],
    state: _ShrinkState,
) -> Optional[str]:
    if depth > 3:
        return None
    if phi.uid in visited:
        parsed = _parse_scalar_or_vec_ty(phi.ty)
        return parsed[1] if parsed else None
    visited.add(phi.uid)

    parsed = _parse_scalar_or_vec_ty(phi.ty)
    if not parsed:
        return None
    vec_len, phi_base, bits = parsed
    if bits != 32 or phi_base not in ("f", "i"):
        return None

    # Phase 1: Incoming values validation (max 32 // (depth + 1) steps, 0x1d8671c..0x1d86a10)
    in_base: Optional[str] = None
    in_work = list(phi.args)
    in_seen: set[int] = set()
    in_steps = 0
    max_in_steps = 32 // (depth + 1)

    while in_work:
        if in_steps >= max_in_steps:
            return None
        in_steps += 1
        uid = in_work.pop()
        if uid in in_seen or uid == phi.uid:
            continue
        in_seen.add(uid)
        rec = nmap.get(uid)
        if not rec:
            state.has_non_16bit_input = True
            continue
        n = rec[1]
        if n.op in ("UNDEF", "op_220", "op_60"):
            state.has_non_16bit_input = True
            continue
        if n.op in ("BITCAST", "EXTRACT", "EXTRACT_0") and n.args:
            in_work.append(n.args[0])
            continue
        if n.op in ("COMBINE", "op_66"):
            in_work.extend(n.args)
            continue
        if n.op in ("SELECT", "op_166") and len(n.args) >= 2:
            in_work.append(n.args[0])
            in_work.append(n.args[1])
            continue
        if n.op == "CONST":
            words = list(n.const_lanes) if n.const_lanes else _parse_const_words(n.imm_text)
            np = _parse_scalar_or_vec_ty(n.ty)
            if not words or not np or np[2] != 32:
                state.has_non_16bit_input = True
                continue
            c_base = np[1]
            if c_base == "f":
                if any(_f32_bits_to_f16_exact(w) is None for w in words):
                    state.has_non_16bit_input = True
                continue
            if c_base == "i":
                all_u16 = all((w & 0xFFFF0000) == 0 for w in words)
                all_s16 = all(-32768 <= struct.unpack("<i", struct.pack("<I", w & 0xFFFFFFFF))[0] <= 32767 for w in words)
                if not all_u16 and not all_s16:
                    state.has_non_16bit_input = True
                elif not all_u16 and all_s16:
                    state.seen_sext = True
                elif all_u16 and not all_s16:
                    state.seen_zext = True
                if state.mixed_zext_sext:
                    return None
                continue
            state.has_non_16bit_input = True
            continue
        if n.op in ("op_32", "op_47", "op_50", "ZEXT", "SEXT") and n.args:
            arg_rec = nmap.get(n.args[0])
            if not arg_rec:
                return None
            ap = _parse_scalar_or_vec_ty(arg_rec[1].ty)
            if not ap or ap[2] != 16:
                return None
            if n.op in ("op_47", "ZEXT"):
                state.seen_zext = True
            elif n.op in ("op_50", "SEXT"):
                state.seen_sext = True
            if state.mixed_zext_sext:
                return None
            src_base = "f" if n.op == "op_32" else "i"
            if in_base is None:
                in_base = src_base
            elif in_base != src_base:
                return None
            continue
        if n.op == "PHI":
            sub_base = _can_shrink_phi(fn, nmap, uses, n, depth + 1, visited, state)
            if sub_base is None:
                return None
            if in_base is None:
                in_base = sub_base
            elif in_base != sub_base:
                return None
            continue
        # Arbitrary 32-bit producer (0x1d86770 -> 0x1d86790): allowed if consumer side doesn't forbid it
        state.has_non_16bit_input = True
        continue

    # Phase 2: Transitive uses validation (max 64 // (depth + 1) steps, 0x1d86a10..0x1d86d98)
    use_base: Optional[str] = None
    use_work = [(u_n, u_idx) for _, u_n, u_idx in uses.get(phi.uid, [])]
    use_seen: set[int] = set()
    use_steps = 0
    max_use_steps = 64 // (depth + 1)

    while use_work:
        if use_steps >= max_use_steps:
            return None
        use_steps += 1
        un, uidx = use_work.pop()
        if un.uid in use_seen:
            continue
        use_seen.add(un.uid)
        if un.uid == phi.uid:
            continue
        if un.op in ("BITCAST", "EXTRACT_0"):
            for _, nu, nidx in uses.get(un.uid, []):
                use_work.append((nu, nidx))
            continue
        if un.op == "EXTRACT":
            if uidx == 1:
                return None
            for _, nu, nidx in uses.get(un.uid, []):
                use_work.append((nu, nidx))
            continue
        if un.op in ("COMBINE", "op_66"):
            state.has_combine_or_select_use = True
            for _, nu, nidx in uses.get(un.uid, []):
                use_work.append((nu, nidx))
            continue
        if un.op in ("SELECT", "op_166"):
            if uidx == 2:
                return None
            state.has_combine_or_select_use = True
            for _, nu, nidx in uses.get(un.uid, []):
                use_work.append((nu, nidx))
            continue
        if un.op in ("op_40", "op_43", "TRUNC"):
            up = _parse_scalar_or_vec_ty(un.ty)
            if not up or up[2] != 16:
                return None
            t_base = up[1]
            if t_base in ("f", "i"):
                if use_base is None:
                    use_base = t_base
                elif use_base != t_base:
                    return None
            continue
        if un.op == "PHI":
            sub_base = _can_shrink_phi(fn, nmap, uses, un, depth + 1, visited, state)
            if sub_base is None:
                return None
            if use_base is None:
                use_base = sub_base
            elif use_base != sub_base:
                return None
            continue
        if un.op in ("op_47", "op_50", "ZEXT", "SEXT"):
            up = _parse_scalar_or_vec_ty(un.ty)
            if up and up[2] == 64:
                if un.op in ("op_47", "ZEXT"):
                    state.seen_zext = True
                else:
                    state.seen_sext = True
                if state.mixed_zext_sext:
                    return None
                continue
        if un.op in _CAN_USE_16BIT_OPS:
            state.has_16bit_consumer = True
            if use_base is None:
                use_base = "f"
            elif use_base != "f":
                return None
            continue
        if un.op in ("ICMP", "op_0", "op_12", "op_25"):
            state.has_16bit_consumer = True
            if use_base is None:
                use_base = "i"
            elif use_base != "i":
                return None
            continue
        return None

    if in_base is not None and use_base is not None and in_base != use_base:
        return None
    if state.has_16bit_consumer and (state.has_non_16bit_input or state.has_combine_or_select_use):
        return None
    return in_base or use_base or phi_base


def _insert_widen_in_block(b: LIRBlock, phi_uid: int, node: LIRNode) -> None:
    for idx, x in enumerate(b.nodes):
        if x.st != 2 and x.op != "PHI" and phi_uid in x.args:
            b.nodes.insert(idx, node)
            return
    b.nodes.append(node)


def _get_truncated_node(
    fn: LIRFunction,
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    arg_uid: int,
    out_base: str,
    ty16: str,
    ty32: str,
    folded_old_consts: list[LIRNode],
) -> int:
    rec = nmap.get(arg_uid)
    if not rec:
        return arg_uid
    def_bb, def_n = rec

    cur_n = def_n
    if cur_n.op == "BITCAST" and cur_n.args:
        inner_rec = nmap.get(cur_n.args[0])
        if inner_rec and inner_rec[1].op in ("op_32", "op_47", "op_50", "ZEXT", "SEXT") and inner_rec[1].args:
            src_rec = nmap.get(inner_rec[1].args[0])
            if src_rec:
                sp = _parse_scalar_or_vec_ty(src_rec[1].ty)
                if sp and sp[2] == 16 and sp[1] == out_base:
                    folded_old_consts.append(cur_n)
                    folded_old_consts.append(inner_rec[1])
                    return src_rec[1].uid

    if cur_n.op in ("op_32", "op_47", "op_50", "ZEXT", "SEXT") and cur_n.args:
        src_rec = nmap.get(cur_n.args[0])
        if src_rec:
            sp = _parse_scalar_or_vec_ty(src_rec[1].ty)
            if sp and sp[2] == 16 and sp[1] == out_base:
                folded_old_consts.append(cur_n)
                return src_rec[1].uid

    if cur_n.op in ("UNDEF", "op_220", "op_60"):
        undef = LIRNode(uid=fn.alloc_uid(), op=cur_n.op, ty=ty16)
        def_bb.nodes.append(undef)
        nmap[undef.uid] = (def_bb, undef)
        return undef.uid

    if cur_n.op == "CONST":
        words = list(cur_n.const_lanes) if cur_n.const_lanes else _parse_const_words(cur_n.imm_text)
        if words is not None:
            vals16 = [
                (_f32_bits_to_f16_exact(w) if out_base == "f" else _i32_bits_to_i16_exact(w))
                for w in words
            ]
            if all(v is not None for v in vals16):
                v16_list = [v for v in vals16 if v is not None]
                if cur_n.const_lanes and len(v16_list) > 1:
                    packed = 0
                    for idx_l, lv in enumerate(v16_list):
                        packed |= (lv & 0xFFFF) << (16 * idx_l)
                    imm_s = f"{packed} ({hex(packed)})"
                    c_lanes = v16_list
                else:
                    imm_s = _format_const_16(out_base, v16_list)
                    c_lanes = None
                c16 = LIRNode(
                    uid=fn.alloc_uid(),
                    op="CONST",
                    ty=ty16,
                    imm_text=imm_s,
                    const_lanes=c_lanes,
                )
                def_bb.nodes.append(c16)
                nmap[c16.uid] = (def_bb, c16)
                folded_old_consts.append(cur_n)
                return c16.uid

    # Push FPTRUNC (op_40) into MUX (op_166) when both data arms satisfy is_free_to_truncate (0x1d7d0c0).
    # Integer TRUNC (op 0x2b) does NOT push into op_166 in cmpbe_optimize_node.
    if out_base == "f" and cur_n.op == "op_166" and len(cur_n.args) == 3:
        def _is_free_to_trunc(uid: int) -> bool:
            r = nmap.get(uid)
            seen: set[int] = set()
            while r is not None and r[1].uid not in seen:
                seen.add(r[1].uid)
                nd = r[1]
                if nd.op in ("BITCAST", "op_63", "EXTRACT_0") and nd.args:
                    r = nmap.get(nd.args[0])
                    continue
                return nd.op in ("op_32", "CONST", "UNDEF", "op_60", "op_220")
            return False

        if _is_free_to_trunc(cur_n.args[0]) and _is_free_to_trunc(cur_n.args[1]):
            t0 = _get_truncated_node(fn, nmap, cur_n.args[0], out_base, ty16, ty32, folded_old_consts)
            t1 = _get_truncated_node(fn, nmap, cur_n.args[1], out_base, ty16, ty32, folded_old_consts)
            cond_uid = cur_n.args[2]
            cond_rec = nmap.get(cond_uid)
            if cond_rec is not None:
                cp = _parse_scalar_or_vec_ty(cond_rec[1].ty)
                if cp is not None and cp[2] == 32:
                    cond_ty16 = f"v{cp[0]}b16" if cp[0] > 1 else "b16"
                    cond_trunc = LIRNode(uid=fn.alloc_uid(), op="op_36", ty=cond_ty16, args=[cond_uid])
                    def_bb.nodes.append(cond_trunc)
                    nmap[cond_trunc.uid] = (def_bb, cond_trunc)
                    cond_uid = cond_trunc.uid
            mux16 = LIRNode(uid=fn.alloc_uid(), op="op_166", ty=ty16, args=[t0, t1, cond_uid], tags=set(cur_n.tags) | {"no_fmf"})
            def_bb.nodes.append(mux16)
            nmap[mux16.uid] = (def_bb, mux16)
            folded_old_consts.append(cur_n)
            return mux16.uid

    val_uid = arg_uid
    if cur_n.ty != ty32:
        bc = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty=ty32, args=[arg_uid])
        def_bb.nodes.append(bc)
        nmap[bc.uid] = (def_bb, bc)
        val_uid = bc.uid

    trunc_op = "op_40" if out_base == "f" else "TRUNC"
    trunc = LIRNode(uid=fn.alloc_uid(), op=trunc_op, ty=ty16, args=[val_uid])
    def_bb.nodes.append(trunc)
    nmap[trunc.uid] = (def_bb, trunc)
    return trunc.uid


def p_shrink_phis_upstream(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Narrow 32-bit PHIs to 16-bit when all inputs/uses are 16-bit representable (0x1d86240)."""
    changed = False
    for fn in mod.functions:
        st2_args = [a for _b in fn.blocks for _n in _b.nodes if _n.st == 2 for a in _n.args]
        if fn.sweep_st2():
            changed = True
            if st2_args:
                from mali_r54p3_cmpbe.passes.simplify_nodes_impl import remove_dead_pure_tree
                if remove_dead_pure_tree(fn, st2_args):
                    changed = True

        # 1. Trivial single-operand PHI elimination
        for b in fn.blocks:
            for n in list(b.nodes):
                if n.op != "PHI":
                    continue
                unique = [a for a in set(n.args) if a != n.uid]
                if len(unique) == 1:
                    fn.replace_all_uses(n.uid, unique[0])
                    fn.remove_node(n.uid)
                    changed = True

        # 2. Upstream 32-bit -> 16-bit PHI narrowing (RPO walk, max 50 consecutive failures)
        fail_streak = 0
        rpo = fn.rpo_blocks()
        for b in rpo:
            if fail_streak >= 50:
                break
            for n in list(b.nodes):
                if fail_streak >= 50:
                    break
                if n.op != "PHI" or n.st == 2:
                    continue
                nmap = fn.node_map()
                uses: dict[int, list[tuple[LIRBlock, LIRNode, int]]] = {}
                for ub in fn.blocks:
                    for un in ub.nodes:
                        if un.st == 2:
                            continue
                        for idx, a in enumerate(un.args):
                            uses.setdefault(a, []).append((ub, un, idx))

                state = _ShrinkState()
                out_base = _can_shrink_phi(fn, nmap, uses, n, 0, set(), state)
                if out_base is None:
                    fail_streak += 1
                    continue
                fail_streak = 0
                parsed = _parse_scalar_or_vec_ty(n.ty)
                if not parsed:
                    continue
                vec_len, phi_base, _ = parsed
                ty32 = _make_ty(vec_len, out_base, 32)
                ty16 = _make_ty(vec_len, out_base, 16)

                new_phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=ty16, args=[])
                b.nodes.insert(0, new_phi)
                nmap[new_phi.uid] = (b, new_phi)

                folded_old_consts: list[LIRNode] = []
                new_args: list[int] = []
                for a in n.args:
                    if a == n.uid:
                        new_args.append(new_phi.uid)
                    else:
                        new_args.append(_get_truncated_node(fn, nmap, a, out_base, ty16, ty32, folded_old_consts))
                new_phi.args = list(reversed(new_args))
                if n.phi_preds is not None and len(n.phi_preds) == len(n.args):
                    new_phi.phi_preds = list(reversed(n.phi_preds))

                if out_base == "f":
                    widen_op = "op_32"
                elif state.seen_sext and not state.seen_zext:
                    widen_op = "SEXT"
                else:
                    widen_op = "ZEXT"

                widen = LIRNode(uid=fn.alloc_uid(), op=widen_op, ty=ty32, args=[new_phi.uid])
                _insert_widen_in_block(b, n.uid, widen)
                res_uid = widen.uid
                if out_base != phi_base:
                    bc_back = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty=n.ty, args=[widen.uid])
                    w_idx = b.nodes.index(widen)
                    b.nodes.insert(w_idx + 1, bc_back)
                    res_uid = bc_back.uid

                fn.replace_all_uses(n.uid, res_uid)
                n.st = 2
                for _ in range(2):
                    uc_after = fn.use_counts()
                    for oc in folded_old_consts:
                        if oc.st != 2 and uc_after.get(oc.uid, 0) == 0:
                            oc.st = 2
                fn.sweep_st2()
                changed = True


    return changed
