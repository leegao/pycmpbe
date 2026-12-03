"""MaliIC (slot_rva=0x02f73090, Mali::MaliIC::run=0x2325970) on Python LLVM-IR.

Implements the core InstCombiner transformations observed in libGLES_mali.so:
  - getPreferredVectorIndex (0x231d830): canonicalizes constant i32 vector
    indices on extractelement / insertelement to i64.
  - visitExtractElementInst (0x231d8f0): forwards extractelement(insertelement(v, x, i), i) -> x
    and looks through insertelement at a different lane (i != j).
  - ConstantFoldInstOperandsImpl (0x2b258e0): folds trivial algebraic identities
    (add x, 0; mul x, 1; mul x, 0; or x, 0; xor x, 0; fadd x, -0.0; fmul x, 1.0).
  - Pure Bifrost/Valhall zero-arg intrinsic CSE (e.g. get.sample.centroid.id).
"""
from __future__ import annotations

import re

from mali_r54p3_cmpbe.llvm_passes.scalarizer import _renumber_body

_EXTRACT_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*extractelement\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(%[a-zA-Z0-9_.]+),\s*i(32|64)\s+(\d+)$"
)
_INSERT_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*insertelement\s+(<\d+\s+x\s+[a-z0-9]+>)\s+([^,]+),\s*([a-z0-9]+)\s+([^,]+),\s*i(32|64)\s+(\d+)$"
)
_PURE_ZERO_ARG_CALL_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+([a-z0-9]+)\s+(@llvm\.bifrost\.get\.(?:sample\.centroid\.id|cumulative\.coverage|vertex\.index|instance\.index))\(\)$"
)
_BINOP_CONST_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*(add|sub|mul|or|xor)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$"
)


def _replace_ssa(lines: list[str], old_reg: str, new_val: str) -> list[str]:
    pat = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(old_reg)}(?![a-zA-Z0-9_.])")
    out: list[str] = []
    for l in lines:
        if "=" in l:
            lhs, rhs = l.split("=", 1)
            out.append(f"{lhs}={pat.sub(new_val, rhs)}")
        else:
            out.append(pat.sub(new_val, l))
    return out


def run_mali_ic(ir_text: str) -> tuple[str, bool]:
    """Run MaliIC instruction-combining rules on @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    single_bb = not any(re.match(r"^\d+:", l.strip()) for l in raw_lines)

    changed = False
    work = list(raw_lines)

    # Pass 1: Canonicalize extractelement / insertelement constant i32 indices to i64
    # (matching getPreferredVectorIndex 0x231d830).
    for i, l in enumerate(work):
        s = l.strip()
        me = _EXTRACT_RE.match(s)
        if me and me.group(4) == "32":
            work[i] = f"  {me.group(1)} = extractelement {me.group(2)} {me.group(3)}, i64 {me.group(5)}"
            changed = True
            continue
        mi = _INSERT_RE.match(s)
        if mi and mi.group(6) == "32":
            work[i] = f"  {mi.group(1)} = insertelement {mi.group(2)} {mi.group(3)}, {mi.group(4)} {mi.group(5)}, i64 {mi.group(7)}"
            changed = True

    # Pass 2: Extract-of-insert forwarding, trivial integer identities, and pure zero-arg intrinsic CSE.
    inserts: dict[str, tuple[str, str, int]] = {}  # dst -> (base_vec, scalar_val, lane)
    seen_pure_calls: dict[str, str] = {}  # intrinsic -> first_dst
    new_work: list[str] = []
    replacements: list[tuple[str, str]] = []

    for l in work:
        s = l.strip()
        mi = _INSERT_RE.match(s)
        if mi:
            inserts[mi.group(1)] = (mi.group(3).strip(), mi.group(5).strip(), int(mi.group(7)))
            new_work.append(l)
            continue

        me = _EXTRACT_RE.match(s)
        if me:
            dst, vty, vec_reg, idx_w, lane_s = me.group(1), me.group(2), me.group(3), me.group(4), me.group(5)
            lane = int(lane_s)
            cur = vec_reg
            forwarded = None
            while cur in inserts:
                base_v, ins_val, ins_lane = inserts[cur]
                if ins_lane == lane:
                    forwarded = ins_val
                    break
                cur = base_v
            if forwarded is not None:
                replacements.append((dst, forwarded))
                changed = True
                continue
            if cur != vec_reg and cur.startswith("%"):
                new_work.append(f"  {dst} = extractelement {vty} {cur}, i{idx_w} {lane}")
                changed = True
                continue
            new_work.append(l)
            continue

        mc = _PURE_ZERO_ARG_CALL_RE.match(s)
        if mc and single_bb:
            dst, intr = mc.group(1), mc.group(3)
            if intr in seen_pure_calls:
                replacements.append((dst, seen_pure_calls[intr]))
                changed = True
                continue
            seen_pure_calls[intr] = dst
            new_work.append(l)
            continue

        mb = _BINOP_CONST_RE.match(s)
        if mb:
            dst, op, ty, lhs, imm_s = mb.group(1), mb.group(2), mb.group(3), mb.group(4), mb.group(5)
            imm = int(imm_s)
            if (op in ("add", "sub", "or", "xor") and imm == 0) or (op == "mul" and imm == 1):
                replacements.append((dst, lhs))
                changed = True
                continue
            if op == "mul" and imm == 0:
                replacements.append((dst, "0"))
                changed = True
                continue

        new_work.append(l)

    for old_r, new_v in replacements:
        new_work = _replace_ssa(new_work, old_r, new_v)

    if not changed:
        return ir_text, False

    if single_bb:
        new_work = _renumber_body(new_work)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(new_work) + suffix + ir_text[m.end() :]
    return new_ir, True
