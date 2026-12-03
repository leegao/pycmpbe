"""mali-simplifycfg (slot_rva=0x02f73110, entry=0x1f62380) on Python LLVM-IR.

Merges unconditional single-predecessor basic block chains (e.g. `br label %1`
entry trampolines and post-discard sequential blocks) into flat basic blocks
and renumbers SSA registers cleanly.
"""
from __future__ import annotations

from collections import Counter
import re

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_HDR_RE = re.compile(r"^(\d+):\s*(?:;.*)?$")
_UNCOND_BR_RE = re.compile(r"^br\s+label\s+%(\d+)$")
_COND_BR_RE = re.compile(r"^br\s+i1\s+\S+,\s*label\s+%(\d+),\s*label\s+%(\d+)$")


def _parse_blocks(raw_lines: list[str]) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    cur_lbl = "0"
    cur_insns: list[str] = []
    for l in raw_lines:
        s = l.strip()
        mh = _HDR_RE.match(s)
        if mh:
            if cur_insns or blocks:
                blocks.append((cur_lbl, cur_insns))
            cur_lbl = mh.group(1)
            cur_insns = []
        else:
            cur_insns.append(s)
    blocks.append((cur_lbl, cur_insns))
    return blocks


def run_mali_simplifycfg(ir_text: str) -> tuple[str, bool]:
    """Simplify single-predecessor unconditional branch chains inside @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    blocks = _parse_blocks(raw_lines)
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
            # Do not merge across a block that still contains PHI nodes.
            if any("= phi " in x for x in t_insns):
                continue
            blocks[idx] = (lbl, insns[:-1] + t_insns)
            blocks.pop(t_idx)
            # Rewrite PHI incoming block references from %tgt -> %lbl across all remaining blocks
            phi_pat = re.compile(rf"(,\s*)%{re.escape(tgt)}(\s*\])")
            for b_i, (b_lbl, b_insns) in enumerate(blocks):
                blocks[b_i] = (
                    b_lbl,
                    [phi_pat.sub(rf"\g<1>%{lbl}\g<2>", ins) if "= phi " in ins else ins for ins in b_insns],
                )
            changed = True
            merged = True
            break
        if not merged:
            break

    if not changed:
        return ir_text, False

    # Compute predecessor lists for block header comments (matching LLVM IR printer)
    preds_map: dict[str, list[str]] = {lbl: [] for lbl, _ in blocks}
    for b_lbl, b_insns in blocks:
        if not b_insns:
            continue
        term = b_insns[-1]
        mu = _UNCOND_BR_RE.match(term)
        if mu and mu.group(1) in preds_map:
            preds_map[mu.group(1)].append(f"%{b_lbl}")
            continue
        mc = _COND_BR_RE.match(term)
        if mc:
            for tgt in (mc.group(1), mc.group(2)):
                if tgt in preds_map and f"%{b_lbl}" not in preds_map[tgt]:
                    preds_map[tgt].append(f"%{b_lbl}")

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
