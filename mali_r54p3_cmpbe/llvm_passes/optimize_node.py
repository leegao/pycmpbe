"""MaliOptimizeNode (slot_rva=0x02f732d0, entry=0x1f62aa0) on Python LLVM-IR."""
from __future__ import annotations

import re


def run_mali_optimize_node(ir_text: str) -> tuple[str, bool]:
    """Perform MaliOptimizeNode algebraic peepholes on LLVM-IR function @__start:
    1. fneg(fneg(%x)) -> %x
    2. fadd/fsub %x, 0.0 -> %x; fmul %x, 1.0 -> %x
    3. fadd [contract] (fmul [contract] %a, %b), %c -> call @llvm.fma.f32(%a, %b, %c)
    4. extractelement(insertelement(%v, %x, i32 K), i32 K) -> %x
    5. Dead pure instruction sweep.

    Returns (updated_ir_text, changed).
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    changed = False

    defs: dict[str, str] = {}
    fneg_of: dict[str, str] = {}
    fmul_of: dict[str, tuple[str, str, str, str]] = {}  # reg -> (fmf, ty, a, b)
    ins_of: dict[str, tuple[str, str]] = {}  # reg -> (lane_idx, val)
    replacements: dict[str, str] = {}

    def resolve(tok: str) -> str:
        seen = set()
        while tok in replacements and tok not in seen:
            seen.add(tok)
            tok = replacements[tok]
        return tok

    def sub_all(s: str) -> str:
        return re.sub(r"%\d+", lambda mm: resolve(mm.group(0)), s)

    new_lines: list[str] = []
    need_fma_decls: set[tuple[str, str]] = set()

    for line in lines:
        s = line.strip()
        ma = re.match(r"^(%\d+)\s*=\s*(.+)$", s)
        if not ma:
            new_lines.append(f"  {sub_all(s)}")
            continue
        dst, rhs = ma.group(1), sub_all(ma.group(2))
        defs[dst] = rhs

        # Rule 1: fneg(fneg(x)) -> x
        m_fn = re.match(r"^fneg(?:\s+[a-z ]+)?\s+[a-z0-9<> ]+\s+(%\d+)$", rhs)
        if m_fn:
            src = m_fn.group(1)
            if src in fneg_of:
                replacements[dst] = fneg_of[src]
                changed = True
                continue
            fneg_of[dst] = src

        # Rule 2: fadd %x, 0.0 -> %x ; fmul %x, 1.0 -> %x
        m_id = re.match(r"^(fadd|fsub|fmul)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+([a-z0-9]+)\s+([^,]+),\s*(.+)$", rhs)
        if m_id:
            op, fmf, ty, a, b = m_id.groups()
            a, b = a.strip(), b.strip()
            if op in ("fadd", "fsub") and b in ("0.000000e+00", "0.0"):
                replacements[dst] = a
                changed = True
                continue
            if op == "fmul" and b in ("1.000000e+00", "1.0"):
                replacements[dst] = a
                changed = True
                continue
            if op == "fmul":
                fmul_of[dst] = (fmf, ty, a, b)
            elif op == "fadd" and "contract" in fmf:
                if a in fmul_of and fmul_of[a][1] == ty:
                    _, _, ma_a, ma_b = fmul_of[a]
                    m_ty = {"float": "f32", "half": "f16", "double": "f64"}.get(ty, ty)
                    need_fma_decls.add((m_ty, ty))
                    new_lines.append(f"  {dst} = call{fmf} {ty} @llvm.fma.{m_ty}({ty} {ma_a}, {ty} {ma_b}, {ty} {b})")
                    changed = True
                    continue
                if b in fmul_of and fmul_of[b][1] == ty:
                    _, _, ma_a, ma_b = fmul_of[b]
                    m_ty = {"float": "f32", "half": "f16", "double": "f64"}.get(ty, ty)
                    need_fma_decls.add((m_ty, ty))
                    new_lines.append(f"  {dst} = call{fmf} {ty} @llvm.fma.{m_ty}({ty} {ma_a}, {ty} {ma_b}, {ty} {a})")
                    changed = True
                    continue

        # Rule 4: extractelement(insertelement(%v, %x, i32 K), i32 K) -> %x
        m_ins = re.match(r"^insertelement\s+<[^>]+>\s+[^,]+,\s*[a-z0-9]+\s+([^,]+),\s*i32\s+(\d+)$", rhs)
        if m_ins:
            ins_of[dst] = (m_ins.group(2), m_ins.group(1).strip())
        m_ext = re.match(r"^extractelement\s+<[^>]+>\s+(%\d+),\s*i32\s+(\d+)$", rhs)
        if m_ext and m_ext.group(1) in ins_of and ins_of[m_ext.group(1)][0] == m_ext.group(2):
            replacements[dst] = ins_of[m_ext.group(1)][1]
            changed = True
            continue

        new_lines.append(f"  {dst} = {rhs}")

    # Sweep dead pure instructions created by FMA fusion or folding
    if changed:
        while True:
            all_rhs = "\n".join(l.split("=", 1)[1] if "=" in l else l for l in new_lines)
            kept = []
            dropped = False
            for l in new_lines:
                ma = re.match(r"^\s*(%\d+)\s*=\s*(fadd|fsub|fmul|fneg|extractelement|insertelement)\b", l)
                if ma and not re.search(rf"{re.escape(ma.group(1))}\b", all_rhs):
                    dropped = True
                    continue
                kept.append(l)
            new_lines = kept
            if not dropped:
                break

    tail = ir_text[m.end():]
    for m_ty, ty in sorted(need_fma_decls):
        decl = f"declare {ty} @llvm.fma.{m_ty}({ty}, {ty}, {ty}) #1"
        if f"@llvm.fma.{m_ty}(" not in tail:
            tail = tail.rstrip() + "\n" + decl + "\n"

    new_ir = ir_text[:m.start()] + prefix + "\n".join(new_lines) + suffix + tail
    return new_ir, changed
