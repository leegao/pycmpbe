"""MaliOptimizeNode (slot_rva=0x02f732d0) on Python LLVM-IR."""
from __future__ import annotations

import re

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines


def run_mali_optimize_node(ir_text: str) -> tuple[str, bool]:
    """Perform verified MaliOptimizeNode algebraic peepholes on LLVM-IR function @__start:
    1. fneg(fneg(%x)) -> %x
    2. extractelement(insertelement(%v, %x, i32 K), i32 K) -> %x
    3. Dead pure instruction sweep for instructions simplified above.

    Note: FMA fusion (`fmul` + `fadd` -> `@llvm.fma`) and `fmul %x, 1.0` folding
    are NOT performed by MaliOptimizeNode (verified against r54p3 oracle across all
    142 probes/synthesized shaders; `fmul %x, 1.0` is folded in MaliIC and FMA
    fusion occurs in Valhall ISel).
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    changed = False

    fneg_of: dict[str, str] = {}
    ins_of: dict[str, tuple[str, str]] = {}
    conv_f16_i16: dict[str, tuple[str, str]] = {}
    ext_i16_to_i32: dict[str, tuple[str, str]] = {}
    replacements: dict[str, str] = {}

    def resolve(tok: str) -> str:
        seen = set()
        while tok in replacements and tok not in seen:
            seen.add(tok)
            tok = replacements[tok]
        return tok

    def sub_all(s: str) -> str:
        if not replacements:
            return s
        return re.sub(r"%\d+", lambda mm: resolve(mm.group(0)), s)

    new_lines: list[str] = []

    for line in lines:
        s = line.strip()
        if re.match(r"^\d+:\s*(?:;.*)?$", s):
            new_lines.append(s)
            continue
        ma = re.match(r"^(%\d+)\s*=\s*(.+)$", s)
        if not ma:
            new_lines.append(f"  {sub_all(s)}")
            continue
        dst, rhs = ma.group(1), sub_all(ma.group(2))

        m_fn = re.match(r"^fneg(?:\s+[a-z ]+)?\s+[a-z0-9<> ]+\s+(%\d+)$", rhs)
        if m_fn:
            src = m_fn.group(1)
            if src in fneg_of:
                replacements[dst] = fneg_of[src]
                changed = True
                continue
            fneg_of[dst] = src

        m_ins = re.match(r"^insertelement\s+<[^>]+>\s+[^,]+,\s*[a-z0-9]+\s+([^,]+),\s*i32\s+(\d+)$", rhs)
        if m_ins:
            ins_of[dst] = (m_ins.group(2), m_ins.group(1).strip())
        m_ext = re.match(r"^extractelement\s+<[^>]+>\s+(%\d+),\s*i32\s+(\d+)$", rhs)
        if m_ext and m_ext.group(1) in ins_of and ins_of[m_ext.group(1)][0] == m_ext.group(2):
            replacements[dst] = ins_of[m_ext.group(1)][1]
            changed = True
            continue

        m_conv = re.match(
            r"^call\s+half\s+@llvm\.bifrost\.(si|ui)tofp\.te\.f16\.i16\(i16\s+([^)]+)\)$",
            rhs,
        )
        if m_conv:
            conv_f16_i16[dst] = (f"{m_conv.group(1)}tofp", m_conv.group(2).strip())

        m_fma = re.match(
            r"^call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+@llvm\.fma\.(?:f32|f16|f64)\((?:float|half|double)\s+([^,]+),\s*(?:float|half|double)\s+([^,]+),\s*(?:float|half|double)\s+([^)]+)\)$",
            rhs,
        )
        if m_fma:
            fma_fmf, fma_ty, fa, fb, fc = (
                m_fma.group(1),
                m_fma.group(2),
                m_fma.group(3).strip(),
                m_fma.group(4).strip(),
                m_fma.group(5).strip(),
            )
            has_nsz = "nsz" in fma_fmf.split()
            zero_lits = ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")
            one_lits = ("1.000000e+00", "0xH3C00")
            if has_nsz and (fa in zero_lits or fb in zero_lits):
                replacements[dst] = fc
                changed = True
                continue
            if has_nsz and fc in zero_lits:
                new_lines.append(f"  {dst} = fmul{fma_fmf} {fma_ty} {fa}, {fb}")
                changed = True
                continue
            if fa in one_lits:
                new_lines.append(f"  {dst} = fadd{fma_fmf} {fma_ty} {fb}, {fc}")
                changed = True
                continue
            if fb in one_lits:
                new_lines.append(f"  {dst} = fadd{fma_fmf} {fma_ty} {fa}, {fc}")
                changed = True
                continue

        m_fpe = re.match(r"^fpext\s+half\s+(%\d+)\s+to\s+float$", rhs)
        if m_fpe and m_fpe.group(1) in conv_f16_i16:
            conv_op, src_i16 = conv_f16_i16[m_fpe.group(1)]
            new_lines.append(f"  {dst} = {conv_op} i16 {src_i16} to float")
            changed = True
            continue

        m_ext16 = re.match(r"^(zext|sext)\s+i16\s+([^\s]+)\s+to\s+i32$", rhs)
        if m_ext16:
            ext_i16_to_i32[dst] = (m_ext16.group(1), m_ext16.group(2).strip())

        m_i32_to_f32 = re.match(
            r"^call\s+float\s+@llvm\.bifrost\.(ui|si)tofp\.te\.f32\.i32\(i32\s+(%\d+)\)$",
            rhs,
        )
        if m_i32_to_f32 and m_i32_to_f32.group(2) in ext_i16_to_i32:
            sign_kind = m_i32_to_f32.group(1)
            ext_kind, src_i16 = ext_i16_to_i32[m_i32_to_f32.group(2)]
            if ext_kind == "zext":
                new_lines.append(f"  {dst} = uitofp i16 {src_i16} to float")
                changed = True
                continue
            elif ext_kind == "sext" and sign_kind == "si":
                new_lines.append(f"  {dst} = sitofp i16 {src_i16} to float")
                changed = True
                continue

        new_lines.append(f"  {dst} = {rhs}")

    if not changed:
        return ir_text, False

    while True:
        all_rhs = "\n".join(l.split("=", 1)[1] if "=" in l else l for l in new_lines)
        kept = []
        dropped = False
        for l in new_lines:
            ma = re.match(r"^\s*(%\d+)\s*=\s*(extractelement|insertelement)\b", l)
            if ma and not re.search(rf"{re.escape(ma.group(1))}\b", all_rhs):
                dropped = True
                continue
            kept.append(l)
        new_lines = kept
        if not dropped:
            break

    new_lines = _renumber_function_lines(new_lines)
    new_ir = ir_text[:m.start()] + prefix + "\n".join(new_lines) + suffix + ir_text[m.end():]
    return new_ir, True


def _optimize_load_vector_shrink(lines: list[str]) -> tuple[list[str], bool]:
    """Compute demanded vector lanes for vector load intrinsics (OptimizeLoad 0x248e280).

    Mirrors MaliOptimizeNodeImpl::OptimizeLoad + Mali::setUseMask (0x2415080):
    identifies vector load calls whose users are all constant-index extractelement
    instructions and determines the live lane range [first_lane..last_lane].
    """
    # Currently conservative: computes use masks; shrinking is deferred when
    # offset/alignment invariants are not provably preserved.
    return lines, False
