"""mali-simplifycfg (slot_rva=0x02f73110, entry=0x1f62380) on Python LLVM-IR.

Merges unconditional single-predecessor basic block chains (e.g. `br label %1`
entry trampolines and post-discard sequential blocks) into flat basic blocks,
preserving LLVM BasicBlock predecessor use-list ordering, and renumbers SSA
registers cleanly.
"""
from __future__ import annotations

from collections import Counter
import re

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_HDR_RE = re.compile(r"^(\d+):\s*(?:;\s*preds\s*=\s*(.*))?$")
_UNCOND_BR_RE = re.compile(r"^br\s+label\s+%(\d+)$")
_COND_BR_RE = re.compile(r"^br\s+i1\s+[^,\s]+,\s*label\s+%(\d+),\s*label\s+%(\d+)$")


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


def run_mali_simplifycfg(ir_text: str) -> tuple[str, bool]:
    """Simplify single-predecessor unconditional branch chains inside @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    blocks, orig_preds = _parse_blocks(raw_lines)
    if len(blocks) <= 1:
        return ir_text, False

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
                pred_counts[mc.group(1)] += 1
                pred_counts[mc.group(2)] += 1

        by_lbl = {lbl: idx for idx, (lbl, _) in enumerate(blocks)}
        merged = False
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
            # Rewrite PHI incoming block references and tracked predecessor lists from %tgt -> %lbl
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
            changed = True
            merged = True
            break
        if merged:
            continue
        # Fold PHI-only conditional-branch trampoline blocks (SimplifyCFG::FoldBranchToCommonDest):
        # A block containing only `%p = phi i1 [ v0, %P0 ], [ v1, %P1 ]` + `br i1 %p, label %T, label %F`
        # threads each predecessor directly to %T / %F when its incoming value is a constant or SSA i1.
        threaded = False
        for t_idx, (t_lbl, t_insns) in enumerate(blocks):
            if t_idx == 0 or len(t_insns) != 2:
                continue
            m_phi = re.match(r"^(%\d+)\s*=\s*phi\s+i1\s+(.+)$", t_insns[0])
            m_cbr = re.match(r"^br\s+i1\s+(%\d+),\s*label\s+%(\d+),\s*label\s+%(\d+)$", t_insns[1])
            if not (m_phi and m_cbr and m_phi.group(1) == m_cbr.group(1)):
                continue
            true_tgt, false_tgt = m_cbr.group(2), m_cbr.group(3)
            # Parse incoming [ val, %pred ] pairs
            incoming = re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", m_phi.group(2))
            if not incoming:
                continue
            inc_map = {p_lbl: val.strip() for val, p_lbl in incoming}
            if not any(v in ("true", "false") for v in inc_map.values()):
                continue
            # Rewrite every predecessor branching to t_lbl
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
            for b_i, (b_lbl, b_insns) in enumerate(blocks):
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
                    elif val == "false":
                        new_term = f"br label %{false_tgt}"
                    else:
                        new_term = f"br i1 {val}, label %{true_tgt}, label %{false_tgt}"
                    blocks[b_i] = (b_lbl, b_insns[:-1] + [new_term])
                elif mc_p and val in ("true", "false"):
                    repl_tgt = true_tgt if val == "true" else false_tgt
                    new_term = re.sub(rf"label\s+%{re.escape(t_lbl)}\b", f"label %{repl_tgt}", term)
                    blocks[b_i] = (b_lbl, b_insns[:-1] + [new_term])
            blocks.pop(t_idx)
            orig_preds.pop(t_lbl, None)
            # Remove t_lbl from any remaining orig_preds
            for k in list(orig_preds.keys()):
                orig_preds[k] = [x for x in orig_preds[k] if x != f"%{t_lbl}"]
            changed = True
            threaded = True
            break
        if not threaded:
            break

    if not changed:
        return ir_text, False

    # Compute actual predecessors and preserve original LLVM use-list order when available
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
            for tgt in (mc.group(1), mc.group(2)):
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
