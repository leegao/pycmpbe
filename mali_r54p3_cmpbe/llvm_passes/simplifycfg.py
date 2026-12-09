"""mali-simplifycfg (slot_rva=0x02f73110, entry=0x1f62380) on Python LLVM-IR.

Implements the upstream LLVM SimplifyCFGOpt transformations exercised by
libGLES_mali.so's mali-simplifycfg pass:
  1. Single-predecessor unconditional block merging (MergeBlockIntoPredecessor)
  2. Speculative execution of cheap 1-predecessor diamond blocks into select
     (SpeculativelyExecuteBB / FoldTwoEntryPHINode)
  3. Merging empty PHI-only blocks into their successor
     (TryToSimplifyUncondBranchFromEmptyBlock)
  4. Threading PHI-only conditional-branch trampolines (FoldBranchToCommonDest)

Preserves LLVM BasicBlock Value::use_list LIFO predecessor ordering and
renumbers SSA registers cleanly.
"""
from __future__ import annotations

from collections import Counter
import re

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_HDR_RE = re.compile(r"^(\d+):\s*(?:;\s*preds\s*=\s*(.*))?$")
_UNCOND_BR_RE = re.compile(r"^br\s+label\s+%(\d+)$")
_COND_BR_RE = re.compile(r"^br\s+i1\s+([^,\s]+),\s*label\s+%(\d+),\s*label\s+%(\d+)$")
_PHI_RE = re.compile(r"^(%\d+)\s*=\s*phi\s+(.+?)\s+(\[.+\])$")
_PHI_PAIR_RE = re.compile(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]")
_DEF_RE = re.compile(r"^(%\d+)\s*=\s*(\S+)\s+(.*)$")

# Pure, side-effect-free, cheap LLVM ops eligible for SpeculativelyExecuteBB
_SPEC_SAFE_OPS = frozenset({
    "bitcast", "zext", "sext", "trunc", "fptrunc", "fpext",
    "sitofp", "uitofp", "fptosi", "fptoui",
    "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr",
    "fneg", "fadd", "fsub", "fmul",
    "icmp", "fcmp", "select",
    "extractelement", "insertelement", "shufflevector",
})


def _parse_blocks(raw_lines: list[str]) -> tuple[list[tuple[str, list[str]]], dict[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    orig_preds: dict[str, list[str]] = {}
    cur_lbl = "0"
    cur_insns: list[str] = []
    for l in raw_lines:
        s = l.strip()
        mh = _HDR_RE.match(s)
        if mh:
            if cur_insns or blocks:
                blocks.append((cur_lbl, cur_insns))
            cur_lbl = mh.group(1)
            if mh.group(2):
                orig_preds[cur_lbl] = [p.strip() for p in mh.group(2).split(",") if p.strip()]
            cur_insns = []
        else:
            cur_insns.append(s)
    blocks.append((cur_lbl, cur_insns))
    return blocks, orig_preds


def _compute_preds(blocks: list[tuple[str, list[str]]]) -> dict[str, list[str]]:
    preds: dict[str, list[str]] = {lbl: [] for lbl, _ in blocks}
    for lbl, insns in blocks:
        if not insns:
            continue
        term = insns[-1]
        mu = _UNCOND_BR_RE.match(term)
        if mu and mu.group(1) in preds:
            preds[mu.group(1)].append(lbl)
            continue
        mc = _COND_BR_RE.match(term)
        if mc:
            for tgt in (mc.group(2), mc.group(3)):
                if tgt in preds:
                    preds[tgt].append(lbl)
    return preds


def _max_ssa_id(blocks: list[tuple[str, list[str]]]) -> int:
    mx = 0
    for lbl, insns in blocks:
        if lbl.isdigit():
            mx = max(mx, int(lbl))
        for ins in insns:
            for m in re.finditer(r"%(\d+)", ins):
                v = int(m.group(1))
                if v > mx:
                    mx = v
    return mx


def _prepend_pred(orig_preds: dict[str, list[str]], tgt: str, pred_tok: str) -> None:
    """Mirror LLVM BasicBlock use-list LIFO insertion when a new branch targets tgt."""
    cur = orig_preds.get(tgt, [])
    cur = [p for p in cur if p != pred_tok]
    orig_preds[tgt] = [pred_tok] + cur


def _try_merge_single_pred(
    blocks: list[tuple[str, list[str]]],
    orig_preds: dict[str, list[str]],
    pred_counts: Counter[str],
    by_lbl: dict[str, int],
) -> bool:
    """Merge A -> B when A ends in `br label %B` and B has pred_count == 1 and no PHIs."""
    for idx, (lbl, insns) in enumerate(blocks):
        if not insns:
            continue
        mu = _UNCOND_BR_RE.match(insns[-1])
        if not mu:
            continue
        tgt = mu.group(1)
        if tgt == lbl or pred_counts[tgt] != 1 or tgt not in by_lbl:
            continue
        t_idx = by_lbl[tgt]
        _, t_insns = blocks[t_idx]
        if any("= phi " in x for x in t_insns):
            continue
        blocks[idx] = (lbl, insns[:-1] + t_insns)
        blocks.pop(t_idx)
        orig_preds.pop(tgt, None)
        phi_pat = re.compile(rf"(,\s*)%{re.escape(tgt)}(\s*\])")
        for b_i, (b_lbl, b_insns) in enumerate(blocks):
            blocks[b_i] = (
                b_lbl,
                [phi_pat.sub(rf"\g<1>%{lbl}\g<2>", ins) if "= phi " in ins else ins for ins in b_insns],
            )
        old_tok, new_tok = f"%{tgt}", f"%{lbl}"
        for k, plist in orig_preds.items():
            updated: list[str] = []
            for p in plist:
                rp = new_tok if p == old_tok else p
                if rp not in updated:
                    updated.append(rp)
            orig_preds[k] = updated
        return True
    return False


def _try_speculatively_execute_bb(
    blocks: list[tuple[str, list[str]]],
    orig_preds: dict[str, list[str]],
    pred_counts: Counter[str],
    by_lbl: dict[str, int],
    next_id: list[int],
) -> bool:
    """SpeculativelyExecuteBB: hoist cheap 1-pred diamond block into head and fold PHIs to select."""
    for h_idx, (h_lbl, h_insns) in enumerate(blocks):
        if not h_insns:
            continue
        mc = _COND_BR_RE.match(h_insns[-1])
        if not mc:
            continue
        cond, t_lbl, f_lbl = mc.group(1), mc.group(2), mc.group(3)
        if t_lbl == f_lbl:
            continue

        cond_is_fcmp = False
        cond_is_not_fcmp = False
        for _, bins in blocks:
            for ins in bins:
                if ins.startswith(f"{cond} = fcmp "):
                    cond_is_fcmp = True
                    break
                m_x = re.match(rf"^{re.escape(cond)} = xor i1 (%\d+), true$", ins)
                if m_x:
                    inner_c = m_x.group(1)
                    if any(i2.startswith(f"{inner_c} = fcmp ") for _, b2 in blocks for i2 in b2):
                        cond_is_not_fcmp = True
                    break
            if cond_is_fcmp or cond_is_not_fcmp:
                break

        # Check either (ThenBB = t_lbl, EndBB = f_lbl) or (ElseBB = f_lbl, EndBB = t_lbl)
        candidates = [(t_lbl, f_lbl, True), (f_lbl, t_lbl, False)]
        for side_lbl, end_lbl, is_true_side in candidates:
            if side_lbl == h_lbl or side_lbl == end_lbl:
                continue
            if pred_counts[side_lbl] != 1 or side_lbl not in by_lbl or end_lbl not in by_lbl:
                continue
            s_idx = by_lbl[side_lbl]
            _, s_insns = blocks[s_idx]
            if not s_insns:
                continue
            mu_s = _UNCOND_BR_RE.match(s_insns[-1])
            if not mu_s or mu_s.group(1) != end_lbl:
                continue
            body = s_insns[:-1]
            # Non-uniform branch condition required (Mali hardware keeps provably.uniform branches)
            if any(ins.startswith(f"{cond} = call") and "provably.uniform" in ins for _, bins in blocks for ins in bins):
                continue
            is_two_pred = pred_counts[end_lbl] == 2
            # Valhall input modifiers (@llvm.fabs, bitcast) and the minnum half of clamp(0,1) have TTI cost 0
            has_clamp_pair = (
                len(body) == 2
                and "@llvm.maxnum." in body[0]
                and "@llvm.minnum." in body[1]
            )
            non_free = sum(
                1
                for ins in body
                if " = bitcast " not in ins and not (len(body) <= 2 and "@llvm.fabs." in ins)
            )
            if has_clamp_pair:
                non_free = min(non_free, 1)
            # Mali SpeculativelyExecuteBB (0x2a64ed0..0x2a64ee8) rejects FCmpInst conditions
            # (ValueID 0x51 = FCmp). FoldTwoEntryPHINode (2-pred EndBB with <= 1 non-free op)
            # does not have this guard.
            if (cond_is_fcmp and (not is_two_pred or non_free > 1)) or (cond_is_not_fcmp and not is_two_pred):
                continue
            if is_two_pred:
                if len(body) > 3:
                    # Allow up to 6 cheap uniform-compare/logic/select ops (no transcendentals/ALU)
                    cheap_ops = all(
                        any(k in ins for k in (" = fcmp ", " = icmp ", " = or ", " = and ", " = xor ", " = select ", " = bitcast ", "@llvm.bifrost.ld.uniform."))
                        for ins in body
                    )
                    if not (len(body) <= 6 and cheap_ops):
                        continue
            else:
                if len(body) > 2:
                    continue
            safe = True
            side_defs: set[str] = set()
            for ins in body:
                if "= phi " in ins:
                    safe = False
                    break
                md = _DEF_RE.match(ins)
                if not md:
                    safe = False
                    break
                op = md.group(2)
                if op == "bitcast" or (op == "call" and "@llvm.bifrost.ld.uniform." in ins and len(body) == 1):
                    side_defs.add(md.group(1))
                elif is_two_pred and op in _SPEC_SAFE_OPS:
                    side_defs.add(md.group(1))
                elif is_two_pred and op == "call" and any(
                    k in ins for k in (
                        "@llvm.bifrost.ld.uniform.",
                        "@llvm.fabs.",
                        "@llvm.maxnum.",
                        "@llvm.minnum.",
                        "@llvm.maximum.",
                        "@llvm.minimum.",
                        "@llvm.bifrost.log2.fast.",
                        "@llvm.bifrost.exp2.fast.",
                        "@llvm.bifrost.recip.fast.",
                        "@llvm.bifrost.rsqrt.fast.",
                        "@llvm.sqrt.",
                        "@llvm.maxnum.",
                        "@llvm.minnum.",
                        "@llvm.fma.",
                        "@llvm.floor.",
                        "@llvm.ceil.",
                        "@llvm.trunc.",
                        "@llvm.rint.",
                        "@llvm.roundeven.",
                    )
                ):
                    side_defs.add(md.group(1))
                else:
                    safe = False
                    break
            if not safe:
                continue

            # Ensure any def in side_lbl is only used in side_lbl or in end_lbl's PHIs
            e_idx = by_lbl[end_lbl]
            _, e_insns = blocks[e_idx]
            if side_defs:
                escapes = False
                for bi, (bl, bins) in enumerate(blocks):
                    if bi == s_idx:
                        continue
                    for ins in bins:
                        if bi == e_idx and "= phi " in ins:
                            continue
                        for d in side_defs:
                            if re.search(rf"{re.escape(d)}\b", ins):
                                escapes = True
                                break
                        if escapes:
                            break
                    if escapes:
                        break
                if escapes:
                    continue

            # Verify every PHI in end_lbl has entries for both side_lbl and h_lbl
            new_e_insns: list[str] = []
            select_insns: list[str] = []
            trivial_phi_repls: list[tuple[str, str]] = []
            ok_phis = True
            for ins in e_insns:
                mp = _PHI_RE.match(ins)
                if not mp:
                    new_e_insns.append(ins)
                    continue
                dst, pty, pairs_str = mp.group(1), mp.group(2), mp.group(3)
                pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(pairs_str)]
                v_side = next((v for v, pl in pairs if pl == side_lbl), None)
                v_h = next((v for v, pl in pairs if pl == h_lbl), None)
                if v_side is None or v_h is None:
                    ok_phis = False
                    break
                tv, fv = (v_side, v_h) if is_true_side else (v_h, v_side)
                if v_side == v_h:
                    new_val = v_h
                elif cond == "true" or fv in ("undef", "poison"):
                    new_val = tv
                elif cond == "false" or tv in ("undef", "poison"):
                    new_val = fv
                else:
                    sel_reg = f"%{next_id[0]}"
                    next_id[0] += 1
                    select_insns.append(f"{sel_reg} = select i1 {cond}, {pty} {tv}, {pty} {fv}")
                    new_val = sel_reg
                new_pairs = [(v, pl) for v, pl in pairs if pl not in (side_lbl, h_lbl)]
                new_pairs.append((new_val, h_lbl))
                if len(new_pairs) == 1:
                    trivial_phi_repls.append((dst, new_val))
                else:
                    p_txt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in new_pairs)
                    new_e_insns.append(f"{dst} = phi {pty} {p_txt}")

            if not ok_phis:
                continue

            # Commit speculative execution: hoist body + selects into h_lbl, branch unconditionally to end_lbl
            blocks[h_idx] = (h_lbl, h_insns[:-1] + body + select_insns + [f"br label %{end_lbl}"])
            blocks[e_idx] = (end_lbl, new_e_insns)
            if trivial_phi_repls:
                for old_r, new_r in trivial_phi_repls:
                    rpat = re.compile(rf"{re.escape(old_r)}\b")
                    for bi, (bl, bins) in enumerate(blocks):
                        blocks[bi] = (bl, [rpat.sub(new_r, x) for x in bins])
            blocks.pop(s_idx)
            orig_preds.pop(side_lbl, None)
            if end_lbl in orig_preds:
                orig_preds[end_lbl] = [p for p in orig_preds[end_lbl] if p != f"%{side_lbl}"]
            _prepend_pred(orig_preds, end_lbl, f"%{h_lbl}")
            return True
    return False


def _try_simplify_empty_phi_block(
    blocks: list[tuple[str, list[str]]],
    orig_preds: dict[str, list[str]],
    by_lbl: dict[str, int],
) -> bool:
    """TryToSimplifyUncondBranchFromEmptyBlock: merge PHI-only block into its successor."""
    preds_map = _compute_preds(blocks)
    for b_idx, (b_lbl, b_insns) in enumerate(blocks):
        if b_idx == 0 or not b_insns:
            continue
        mu = _UNCOND_BR_RE.match(b_insns[-1])
        if not mu:
            continue
        succ_lbl = mu.group(1)
        if succ_lbl == b_lbl or succ_lbl not in by_lbl:
            continue
        # Every instruction before the unconditional branch must be a PHI (or 0-PHI empty block
        # when its sole predecessor is not a provably.uniform branch and not a double-empty diamond)
        phis = b_insns[:-1]
        if not all("= phi " in x for x in phis):
            continue
        if not phis:
            bp_act = preds_map.get(b_lbl, [])
            if len(bp_act) != 1 or bp_act[0] not in by_lbl:
                continue
            p_insns = blocks[by_lbl[bp_act[0]]][1]
            if not p_insns:
                continue
            mc_p = _COND_BR_RE.match(p_insns[-1])
            if not mc_p:
                continue
            p_cond, p_t, p_f = mc_p.group(1), mc_p.group(2), mc_p.group(3)
            if any(ins.startswith(f"{p_cond} = call") and "provably.uniform" in ins for _, bins in blocks for ins in bins):
                continue
            other_arm = p_f if p_t == b_lbl else p_t
            if other_arm in by_lbl:
                oa_insns = blocks[by_lbl[other_arm]][1]
                if len(oa_insns) == 1 and oa_insns[0] == f"br label %{succ_lbl}":
                    continue

        b_preds_actual = preds_map.get(b_lbl, [])
        if not b_preds_actual:
            continue
        # Preserve LLVM use-list order of BB's predecessors when redirecting
        b_preds_ordered = [
            p[1:] for p in orig_preds.get(b_lbl, []) if p.startswith("%") and p[1:] in b_preds_actual
        ]
        for p in b_preds_actual:
            if p not in b_preds_ordered:
                b_preds_ordered.append(p)

        s_idx = by_lbl[succ_lbl]
        _, s_insns = blocks[s_idx]
        s_preds_other = {p for p in preds_map.get(succ_lbl, []) if p != b_lbl}
        # Disjoint predecessor check (CanPropagatePredecessorsForPHIs)
        if s_preds_other & set(b_preds_ordered):
            continue

        # Parse PHIs defined in b_lbl
        b_phi_map: dict[str, list[tuple[str, str]]] = {}
        ok = True
        for p_ins in phis:
            mp = _PHI_RE.match(p_ins)
            if not mp:
                ok = False
                break
            b_phi_map[mp.group(1)] = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
        if not ok:
            continue

        # All PHIs in b_lbl must only be used by PHIs in succ_lbl
        if b_phi_map:
            escapes = False
            for oi, (_, o_insns) in enumerate(blocks):
                if oi == b_idx:
                    continue
                for ins in o_insns:
                    if oi == s_idx and "= phi " in ins:
                        continue
                    for reg in b_phi_map:
                        if re.search(rf"{re.escape(reg)}\b", ins):
                            escapes = True
                            break
                    if escapes:
                        break
                if escapes:
                    break
            if escapes:
                continue

        # Expand PHIs in succ_lbl by splicing b_lbl's PHI entries
        new_s_insns: list[str] = []
        for ins in s_insns:
            mp = _PHI_RE.match(ins)
            if not mp:
                new_s_insns.append(ins)
                continue
            dst, pty, pairs_str = mp.group(1), mp.group(2), mp.group(3)
            pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(pairs_str)]
            # Remove b_lbl's incoming entry preserving order of remaining entries, then append b_lbl's predecessors
            new_pairs = list(pairs)
            to_append: list[tuple[str, str]] = []
            rm_idx = next((i for i, (_, pl) in enumerate(new_pairs) if pl == b_lbl), None)
            if rm_idx is not None:
                v_rm, _ = new_pairs.pop(rm_idx)
                if v_rm in b_phi_map:
                    to_append.extend(b_phi_map[v_rm])
                else:
                    for bp in b_preds_ordered:
                        to_append.append((v_rm, bp))
            new_pairs.extend(to_append)
            p_txt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in new_pairs)
            new_s_insns.append(f"{dst} = phi {pty} {p_txt}")

        # Redirect terminators of all predecessors of b_lbl -> succ_lbl
        br_pat = re.compile(rf"(label\s+)%{re.escape(b_lbl)}\b")
        for bp in b_preds_ordered:
            bp_idx = by_lbl[bp]
            bp_lbl, bp_insns = blocks[bp_idx]
            if bp_insns:
                blocks[bp_idx] = (bp_lbl, bp_insns[:-1] + [br_pat.sub(rf"\g<1>%{succ_lbl}", bp_insns[-1])])

        blocks[s_idx] = (succ_lbl, new_s_insns)
        blocks.pop(b_idx)
        orig_preds.pop(b_lbl, None)
        if succ_lbl in orig_preds:
            orig_preds[succ_lbl] = [p for p in orig_preds[succ_lbl] if p != f"%{b_lbl}"]
        # Mirror LLVM use-list redirection: iterate b_preds_ordered, prepending each onto succ_lbl
        for bp in b_preds_ordered:
            _prepend_pred(orig_preds, succ_lbl, f"%{bp}")
        return True
    return False


def _try_thread_phi_cond_br(
    blocks: list[tuple[str, list[str]]],
    orig_preds: dict[str, list[str]],
) -> bool:
    """Fold PHI-only conditional-branch trampoline blocks (SimplifyCFG::FoldBranchToCommonDest)."""
    for t_idx in range(len(blocks) - 1, 0, -1):
        t_lbl, t_insns = blocks[t_idx]
        if len(t_insns) != 2:
            continue
        m_phi = re.match(r"^(%\d+)\s*=\s*phi\s+i1\s+(.+)$", t_insns[0])
        m_cbr = re.match(r"^br\s+i1\s+(%\d+),\s*label\s+%(\d+),\s*label\s+%(\d+)$", t_insns[1])
        if not (m_phi and m_cbr and m_phi.group(1) == m_cbr.group(1)):
            continue
        true_tgt, false_tgt = m_cbr.group(2), m_cbr.group(3)
        incoming = _PHI_PAIR_RE.findall(m_phi.group(2))
        if not incoming:
            continue
        inc_map = {p_lbl: val.strip() for val, p_lbl in incoming}
        if not any(v in ("true", "false") for v in inc_map.values()):
            continue
        phi_reg = m_phi.group(1)
        phi_pat = re.compile(rf"{re.escape(phi_reg)}\b")
        if any(
            phi_pat.search(ins)
            for b_i, (_, b_insns) in enumerate(blocks)
            if b_i != t_idx
            for ins in b_insns
        ):
            continue
        can_thread = True
        for b_i, (b_lbl, b_insns) in enumerate(blocks):
            if b_i == t_idx or not b_insns:
                continue
            term = b_insns[-1]
            if f"label %{t_lbl}" in term and b_lbl not in inc_map:
                can_thread = False
                break
        if not can_thread:
            continue
        # Redirect predecessors in reverse block order (matching LLVM use-list prepend order).
        # Track which predecessors now branch to true_tgt / false_tgt and whether a single
        # non-constant unconditional predecessor inherits t_lbl's terminator in-place
        # (MergeBlockIntoPredecessor preserves the terminator's position in successor use-lists).
        tgt_new_preds: dict[str, list[str]] = {true_tgt: [], false_tgt: []}
        inplace_pred: Optional[str] = None
        for b_i in range(len(blocks) - 1, -1, -1):
            b_lbl, b_insns = blocks[b_i]
            if b_i == t_idx or not b_insns:
                continue
            term = b_insns[-1]
            if f"label %{t_lbl}" not in term:
                continue
            val = inc_map[b_lbl]
            mu_p = _UNCOND_BR_RE.match(term)
            mc_p = _COND_BR_RE.match(term)
            if mu_p and mu_p.group(1) == t_lbl:
                if val == "true":
                    new_term = f"br label %{true_tgt}"
                    _prepend_pred(orig_preds, true_tgt, f"%{b_lbl}")
                    tgt_new_preds[true_tgt].append(b_lbl)
                elif val == "false":
                    new_term = f"br label %{false_tgt}"
                    _prepend_pred(orig_preds, false_tgt, f"%{b_lbl}")
                    tgt_new_preds[false_tgt].append(b_lbl)
                else:
                    new_term = f"br i1 {val}, label %{true_tgt}, label %{false_tgt}"
                    if inplace_pred is None:
                        inplace_pred = b_lbl
                    else:
                        _prepend_pred(orig_preds, true_tgt, f"%{b_lbl}")
                        _prepend_pred(orig_preds, false_tgt, f"%{b_lbl}")
                    tgt_new_preds[true_tgt].append(b_lbl)
                    tgt_new_preds[false_tgt].append(b_lbl)
                blocks[b_i] = (b_lbl, b_insns[:-1] + [new_term])
            elif mc_p and val in ("true", "false"):
                repl_tgt = true_tgt if val == "true" else false_tgt
                new_term = re.sub(rf"label\s+%{re.escape(t_lbl)}\b", f"label %{repl_tgt}", term)
                blocks[b_i] = (b_lbl, b_insns[:-1] + [new_term])
                _prepend_pred(orig_preds, repl_tgt, f"%{b_lbl}")
                tgt_new_preds[repl_tgt].append(b_lbl)
        # Update PHIs in true_tgt and false_tgt that reference t_lbl.
        for b_i, (b_lbl, b_insns) in enumerate(blocks):
            if b_lbl not in tgt_new_preds:
                continue
            new_ps = tgt_new_preds[b_lbl]
            updated_insns: list[str] = []
            changed_phi = False
            for ins in b_insns:
                if " = phi " in ins and f"%{t_lbl} ]" in ins:
                    m_ph = re.match(r"^(%\d+\s*=\s*phi\s+\S+\s+)(.+)$", ins)
                    if m_ph:
                        pairs = _PHI_PAIR_RE.findall(m_ph.group(2))
                        new_pairs: list[tuple[str, str]] = []
                        for pv, pl in pairs:
                            if pl == t_lbl:
                                for np in new_ps:
                                    new_pairs.append((pv.strip(), np))
                            else:
                                new_pairs.append((pv.strip(), pl))
                        if new_pairs:
                            ins = m_ph.group(1) + ", ".join(
                                f"[ {pv}, %{pl} ]" for pv, pl in new_pairs
                            )
                        changed_phi = True
                updated_insns.append(ins)
            if changed_phi:
                blocks[b_i] = (b_lbl, updated_insns)
        blocks.pop(t_idx)
        orig_preds.pop(t_lbl, None)
        for k in list(orig_preds.keys()):
            if inplace_pred is not None and k in (true_tgt, false_tgt):
                orig_preds[k] = [
                    f"%{inplace_pred}" if x == f"%{t_lbl}" else x
                    for x in orig_preds[k]
                ]
            else:
                orig_preds[k] = [x for x in orig_preds[k] if x != f"%{t_lbl}"]
        return True
    return False



def _try_hoist_then_else_code_to_if(
    blocks: list[tuple[str, list[str]]],
    pred_counts: Counter[str],
    by_lbl: dict[str, int],
) -> bool:
    """SimplifyCFGOpt::HoistThenElseCodeToIf (0x2a63af0): hoist identical leading
    pure instructions from single-predecessor ThenBB and ElseBB into HeadBB.
    """
    for h_idx, (h_lbl, h_insns) in enumerate(blocks):
        if not h_insns:
            continue
        mc = _COND_BR_RE.match(h_insns[-1])
        if not mc:
            continue
        t_lbl, f_lbl = mc.group(2), mc.group(3)
        if t_lbl == f_lbl or t_lbl == h_lbl or f_lbl == h_lbl:
            continue
        if pred_counts[t_lbl] != 1 or pred_counts[f_lbl] != 1:
            continue
        if t_lbl not in by_lbl or f_lbl not in by_lbl:
            continue
        t_idx, f_idx = by_lbl[t_lbl], by_lbl[f_lbl]
        _, t_insns = blocks[t_idx]
        _, f_insns = blocks[f_idx]
        if len(t_insns) < 2 or len(f_insns) < 2:
            continue

        hoisted: list[str] = []
        repls: list[tuple[str, str]] = []
        k = 0
        while k < len(t_insns) - 1 and k < len(f_insns) - 1:
            t_cur = t_insns[k]
            f_cur = f_insns[k]
            for old_r, new_r in repls:
                f_cur = re.sub(rf"(?<!\w){re.escape(old_r)}(?!\w)", new_r, f_cur)
            mt = _DEF_RE.match(t_cur)
            mf = _DEF_RE.match(f_cur)
            if not (mt and mf):
                break
            op_t, rhs_t = mt.group(2), mt.group(3).strip()
            op_f, rhs_f = mf.group(2), mf.group(3).strip()
            if op_t != op_f or rhs_t != rhs_f:
                break
            if op_t in ("phi", "alloca"):
                break
            if op_t == "call":
                if any(bad in rhs_t for bad in (
                    "discard", "barrier", "atomic", "store", ".st.", "image.write",
                    "subgroup", "ballot", "shuffle", "quad", "ddx", "ddy", "dsx", "dsy",
                )):
                    break
            elif op_t not in _SPEC_SAFE_OPS and op_t not in ("load", "getelementptr", "bitcast", "extractelement", "insertelement", "shufflevector"):
                break
            hoisted.append(t_cur)
            repls.append((mf.group(1), mt.group(1)))
            k += 1

        if not hoisted:
            continue

        blocks[h_idx] = (h_lbl, h_insns[:-1] + hoisted + [h_insns[-1]])
        blocks[t_idx] = (t_lbl, t_insns[k:])
        new_f_insns = f_insns[k:]
        for old_r, new_r in repls:
            pat = re.compile(rf"(?<!\w){re.escape(old_r)}(?!\w)")
            for bi, (bl, bins) in enumerate(blocks):
                if bi == f_idx:
                    new_f_insns = [pat.sub(new_r, x) for x in new_f_insns]
                else:
                    blocks[bi] = (bl, [pat.sub(new_r, x) for x in bins])
        blocks[f_idx] = (f_lbl, new_f_insns)
        return True
    return False


def _try_fold_value_cmp_to_switch(
    blocks: list[tuple[str, list[str]]],
    orig_preds: dict[str, list[str]],
    pred_counts: Counter[str],
    by_lbl: dict[str, int],
) -> bool:
    """Fold chained `icmp eq V, C` branches into a `switch` (SimplifyCFGOpt::isValueEqualityComparison)."""
    _ICMP_EQ_RE = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+eq\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$"
    )
    for h_idx, (h_lbl, h_insns) in enumerate(blocks):
        if not h_insns:
            continue
        mc = _COND_BR_RE.match(h_insns[-1])
        if not mc:
            continue
        cond1, t1, f1 = mc.group(1), mc.group(2), mc.group(3)
        if t1 == f1 or f1 not in by_lbl or pred_counts[f1] != 1:
            continue
        # Find cond1 = icmp eq ty val, c1 in h_insns
        cmp1_idx = None
        ty1 = val1 = c1 = None
        for idx in range(len(h_insns) - 2, -1, -1):
            mi = _ICMP_EQ_RE.match(h_insns[idx])
            if mi and mi.group(1) == cond1:
                cmp1_idx, ty1, val1, c1 = idx, mi.group(2), mi.group(3), mi.group(4)
                break
        if cmp1_idx is None:
            continue
        # Ensure cond1 is only used by h_insns[-1]
        if any(re.search(rf"{re.escape(cond1)}\b", ins) for bi, (_, bins) in enumerate(blocks) for ii, ins in enumerate(bins) if not (bi == h_idx and ii in (cmp1_idx, len(h_insns) - 1))):
            continue
        f_idx = by_lbl[f1]
        _, f_insns = blocks[f_idx]
        if len(f_insns) != 2:
            continue
        mi2 = _ICMP_EQ_RE.match(f_insns[0])
        mc2 = _COND_BR_RE.match(f_insns[1])
        if not (mi2 and mc2 and mc2.group(1) == mi2.group(1)):
            continue
        if mi2.group(2) != ty1 or mi2.group(3) != val1 or mi2.group(4) == c1:
            continue
        cond2, c2, t2, default_lbl = mi2.group(1), mi2.group(4), mc2.group(2), mc2.group(3)
        if any(re.search(rf"{re.escape(cond2)}\b", ins) for bi, (_, bins) in enumerate(blocks) for ii, ins in enumerate(bins) if not (bi == f_idx)):
            continue
        # Replace h_insns[-1] with switch, remove dead cond1 and block f1
        new_h = [ins for idx, ins in enumerate(h_insns[:-1]) if idx != cmp1_idx]
        new_h.append(f"switch {ty1} {val1}, label %{default_lbl} [")
        new_h.append(f"  {ty1} {c1}, label %{t1}")
        new_h.append(f"  {ty1} {c2}, label %{t2}")
        new_h.append("]")
        blocks[h_idx] = (h_lbl, new_h)
        f1_tok, h_tok = f"%{f1}", f"%{h_lbl}"
        for bi, (bl, bins) in enumerate(blocks):
            if bl in (t2, default_lbl):
                new_bins = []
                for ins in bins:
                    mp = _PHI_RE.match(ins)
                    if mp:
                        pairs = _PHI_PAIR_RE.findall(mp.group(3))
                        kept = [(v, p) for v, p in pairs if p != f1]
                        moved = [(v, h_lbl) for v, p in pairs if p == f1]
                        pairs_str = ", ".join(f"[ {v}, %{p} ]" for v, p in kept + moved)
                        new_bins.append(f"{mp.group(1)} = phi {mp.group(2)} {pairs_str}")
                    else:
                        new_bins.append(ins)
                blocks[bi] = (bl, new_bins)
        for tgt_l in (t2, default_lbl):
            if f1_tok in orig_preds.get(tgt_l, []):
                orig_preds[tgt_l] = [p for p in orig_preds[tgt_l] if p != f1_tok]
                _prepend_pred(orig_preds, tgt_l, h_tok)
        del blocks[f_idx]
        orig_preds.pop(f1, None)
        return True
    return False


def run_mali_simplifycfg(ir_text: str, *, allow_speculate: bool = True) -> tuple[str, bool]:
    """Run upstream-equivalent SimplifyCFGOpt transformations on @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    blocks, orig_preds = _parse_blocks(raw_lines)
    if len(blocks) <= 1:
        return ir_text, False

    next_id = [_max_ssa_id(blocks) + 1000]
    changed = False
    while True:
        pred_counts: Counter[str] = Counter()
        for _, insns in blocks:
            if not insns:
                continue
            term = insns[-1]
            mu = _UNCOND_BR_RE.match(term)
            if mu:
                pred_counts[mu.group(1)] += 1
                continue
            mc = _COND_BR_RE.match(term)
            if mc:
                pred_counts[mc.group(2)] += 1
                pred_counts[mc.group(3)] += 1
                continue
            if term == "]":
                for sl in insns:
                    if sl.startswith("switch ") or ", label %" in sl:
                        for lm in re.finditer(r"label\s+%([a-zA-Z0-9_.]+)", sl):
                            pred_counts[lm.group(1)] += 1

        by_lbl = {lbl: idx for idx, (lbl, _) in enumerate(blocks)}

        if _try_merge_single_pred(blocks, orig_preds, pred_counts, by_lbl):
            changed = True
            continue
        if _try_simplify_empty_phi_block(blocks, orig_preds, by_lbl):
            changed = True
            continue
        if allow_speculate and _try_speculatively_execute_bb(blocks, orig_preds, pred_counts, by_lbl, next_id):
            changed = True
            continue
        if _try_fold_value_cmp_to_switch(blocks, orig_preds, pred_counts, by_lbl):
            changed = True
            continue
        if _try_hoist_then_else_code_to_if(blocks, pred_counts, by_lbl):
            changed = True
            continue
        if _try_thread_phi_cond_br(blocks, orig_preds):
            changed = True
            continue
        break

    if not changed:
        return ir_text, False

    actual_preds: dict[str, list[str]] = {lbl: [] for lbl, _ in blocks}
    for b_lbl, b_insns in blocks:
        if not b_insns:
            continue
        term = b_insns[-1]
        mu = _UNCOND_BR_RE.match(term)
        if mu and mu.group(1) in actual_preds:
            if f"%{b_lbl}" not in actual_preds[mu.group(1)]:
                actual_preds[mu.group(1)].append(f"%{b_lbl}")
            continue
        mc = _COND_BR_RE.match(term)
        if mc:
            for tgt in (mc.group(2), mc.group(3)):
                if tgt in actual_preds and f"%{b_lbl}" not in actual_preds[tgt]:
                    actual_preds[tgt].append(f"%{b_lbl}")
            continue
        if term == "]":
            for sl in b_insns:
                if sl.startswith("switch ") or ", label %" in sl:
                    for lm in re.finditer(r"label\s+%([a-zA-Z0-9_.]+)", sl):
                        tgt = lm.group(1)
                        if tgt in actual_preds and f"%{b_lbl}" not in actual_preds[tgt]:
                            actual_preds[tgt].append(f"%{b_lbl}")

    preds_map: dict[str, list[str]] = {}
    for lbl, _ in blocks:
        actual = actual_preds[lbl]
        if lbl in orig_preds:
            actual_set = set(actual)
            ordered = [p for p in orig_preds[lbl] if p in actual_set]
            for p in actual:
                if p not in ordered:
                    ordered.append(p)
            preds_map[lbl] = ordered
        else:
            preds_map[lbl] = actual

    flat: list[str] = []
    for idx, (lbl, insns) in enumerate(blocks):
        if idx > 0:
            ps = preds_map.get(lbl, [])
            if ps:
                flat.append(f"{lbl}: ; preds = {', '.join(ps)}")
            else:
                flat.append(f"{lbl}:")
        flat.extend(f"  {x}" for x in insns)
    flat = _renumber_function_lines(flat)

    new_ir = ir_text[: m.start()] + prefix + "\n".join(flat) + suffix + ir_text[m.end() :]
    return new_ir, True
