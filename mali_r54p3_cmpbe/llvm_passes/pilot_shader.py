"""MaliPilotShader (slot_rva=0x02f73590, entry=0x2491e60, impl=0x2492190) on Python LLVM-IR.

Implements two upstream stages recovered from `libGLES_mali.so`:
  1. Integer value-range refinement to infer proven `nuw` / `nsw` no-wrap flags
     on integer `add`, `sub`, `mul`, and `shl` instructions.
  2. Uniform-load FAU pilot promotion (`createMPVarCandidates` 0x2497f20 ->
     `weightLarger` 0x2498bb0 -> `UniformAllocator::Allocate` 0x24a53c0 ->
     `Mali::generateAllocateFAUAndReplaceInstruction` 0x24c5d20): promotes
     thread-invariant `extractelement` uses of `@llvm.bifrost.ld.uniform.fau.*`
     into `@llvm.bifrost.allocate.fau.<ty>(i32 4, i32 <byte_offset>, i32 <size>)`
     calls, sweeping dead uniform-load and offset-computation chains.
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_ZEXT_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i(\d+)\s+\S+\s+to\s+i(\d+)$"
)
_AND_CONST_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i(\d+)\s+\S+,\s*(\d+)$"
)
_LSHR_CONST_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$"
)
_BINOP_CONST_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*(add|sub|mul|shl)((?:\s+(?:nuw|nsw))*)\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$"
)
_BITCOUNT_CALL_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i(\d+)\s+@llvm\.(?:ctlz|cttz|ctpop)\.i\d+\("
)

_UBO_OFF_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i32\s+@llvm\.bifrost\.get\.uniform\.buffer\.offset\.i32\(metadata\s+(!\d+)\)$"
)
_UBO_DEF_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i32\s+@llvm\.bifrost\.default\.uniform\.buffer\(metadata\s+(!\d+)\)$"
)
_ADD_I32_IMM_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$"
)
_LD_UNIFORM_FAU_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+"
    r"<(\d+)\s+x\s+(float|i32)>\s+@llvm\.bifrost\.ld\.uniform\.fau\.v\d+(?:f32|i32)\("
    r"i32\s+(%[a-zA-Z0-9_.]+),\s*i32\s+(%[a-zA-Z0-9_.]+),\s*i32\s+(\d+),\s*metadata\s+(!\d+)\)$"
)
_EXTRACT_LANE_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*extractelement\s+<\d+\s+x\s+(float|i32)>\s+(%[a-zA-Z0-9_.]+),\s*i(?:32|64)\s+(\d+)$"
)
_REG_RE = re.compile(r"%[a-zA-Z0-9_.]+")

# Initial FAU byte watermark reserved by UniformAllocator (3 x 32-bit words).
_PILOT_FAU_BASE_OFFSET = 12


def _format_flags(has_nuw: bool, has_nsw: bool) -> str:
    out = ""
    if has_nuw:
        out += " nuw"
    if has_nsw:
        out += " nsw"
    return out


def _promote_uniform_fau_candidates(lines: list[str]) -> tuple[list[str], bool, set[str]]:
    """Mirror `MaliPilotShaderImpl::createMPVarCandidates` + `UniformAllocator::Allocate`.

    Promotes `extractelement` values fed by `@llvm.bifrost.ld.uniform.fau.*` into
    scalar `@llvm.bifrost.allocate.fau.<ty>(i32 4, i32 <off>, i32 <size>)` calls.
    Returns `(updated_lines, changed, needed_intrinsic_decls)`.
    """
    base_off_md: dict[str, str] = {}   # reg -> metadata !N
    def_buf_md: dict[str, str] = {}    # reg -> metadata !N
    off_expr: dict[str, tuple[str, int]] = {}  # reg -> (metadata !N, byte_offset)
    ld_info: dict[str, tuple[str, int, str, int]] = {}  # reg -> (md, base_byte_off, elem_ty, elem_bytes)

    for l in lines:
        s = l.strip()
        mo = _UBO_OFF_RE.match(s)
        if mo:
            base_off_md[mo.group(1)] = mo.group(2)
            off_expr[mo.group(1)] = (mo.group(2), 0)
            continue
        md = _UBO_DEF_RE.match(s)
        if md:
            def_buf_md[md.group(1)] = md.group(2)
            continue
        ma = _ADD_I32_IMM_RE.match(s)
        if ma and ma.group(2) in off_expr:
            md_id, prev_off = off_expr[ma.group(2)]
            off_expr[ma.group(1)] = (md_id, prev_off + int(ma.group(3)))
            continue
        mld = _LD_UNIFORM_FAU_RE.match(s)
        if mld:
            dst, _nlanes, elem_ty, buf_r, off_r, imm_off_s, md_id = mld.groups()
            if def_buf_md.get(buf_r) == md_id and off_r in off_expr and off_expr[off_r][0] == md_id:
                elem_bytes = 4
                ld_info[dst] = (md_id, off_expr[off_r][1] + int(imm_off_s), elem_ty, elem_bytes)

    if not ld_info:
        return lines, False, set()

    # Collect extractelement candidates fed by eligible ld.uniform.fau loads
    candidates: list[tuple[int, str, str, int, int]] = []  # (line_idx, dst, elem_ty, ubo_byte_off, elem_bytes)
    for idx, l in enumerate(lines):
        me = _EXTRACT_LANE_RE.match(l.strip())
        if me and me.group(3) in ld_info:
            dst, elem_ty, ld_r, lane_s = me.groups()
            _, base_off, ld_elem_ty, elem_bytes = ld_info[ld_r]
            if elem_ty == ld_elem_ty:
                candidates.append((idx, dst, elem_ty, base_off + int(lane_s) * elem_bytes, elem_bytes))

    if not candidates:
        return lines, False, set()

    # Allocate FAU slots in ascending uniform byte-offset order starting at _PILOT_FAU_BASE_OFFSET
    fau_offset_by_ubo_off: dict[int, int] = {}
    cur_fau = _PILOT_FAU_BASE_OFFSET
    for ubo_off in sorted({c[3] for c in candidates}):
        fau_offset_by_ubo_off[ubo_off] = cur_fau
        cur_fau += 4

    repl_by_idx: dict[int, str] = {}
    needed_decls: set[str] = set()
    for idx, dst, elem_ty, ubo_off, elem_bytes in candidates:
        fau_off = fau_offset_by_ubo_off[ubo_off]
        suffix = "f32" if elem_ty == "float" else "i32"
        repl_by_idx[idx] = f"  {dst} = call {elem_ty} @llvm.bifrost.allocate.fau.{suffix}(i32 4, i32 {fau_off}, i32 {elem_bytes})"
        needed_decls.add(f"declare {elem_ty} @llvm.bifrost.allocate.fau.{suffix}(i32, i32, i32) #1")

    work = [repl_by_idx.get(i, l) for i, l in enumerate(lines)]

    # Sweep dead uniform-load helper chain left behind by FAU promotion
    removable_regs = set(base_off_md.keys()) | set(def_buf_md.keys()) | set(off_expr.keys()) | set(ld_info.keys())
    while True:
        uses: dict[str, int] = {}
        for l in work:
            s = l.strip()
            rhs = s.split("=", 1)[1] if "=" in s else s
            for tok in _REG_RE.findall(rhs):
                uses[tok] = uses.get(tok, 0) + 1
        kept: list[str] = []
        dropped = False
        for l in work:
            md_lhs = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=", l)
            if md_lhs and md_lhs.group(1) in removable_regs and uses.get(md_lhs.group(1), 0) == 0:
                dropped = True
                continue
            kept.append(l)
        work = kept
        if not dropped:
            break

    return _renumber_function_lines(work), True, needed_decls


def run_mali_range_optimize(ir_text: str) -> tuple[str, bool]:
    """Run MaliRangeOptimize (`0x249c240`): integer range nuw/nsw refinement."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    # Stage 1: Track proven unsigned range [lo, hi] for SSA integer values (0 <= lo <= hi < 2^w)
    urange: dict[str, tuple[int, int, int]] = {}  # reg -> (lo, hi, bitwidth)
    changed = False
    out_lines: list[str] = []

    for l in lines:
        s = l.strip()

        mz = _ZEXT_RE.match(s)
        if mz:
            dst, sw, dw = mz.group(1), int(mz.group(2)), int(mz.group(3))
            urange[dst] = (0, (1 << sw) - 1, dw)
            out_lines.append(l)
            continue

        ma = _AND_CONST_RE.match(s)
        if ma:
            dst, w, imm = ma.group(1), int(ma.group(2)), int(ma.group(3))
            urange[dst] = (0, imm & ((1 << w) - 1), w)
            out_lines.append(l)
            continue

        ml = _LSHR_CONST_RE.match(s)
        if ml:
            dst, w, src, sh = ml.group(1), int(ml.group(2)), ml.group(3), int(ml.group(4))
            if 0 <= sh < w:
                if src in urange:
                    lo, hi, _ = urange[src]
                    urange[dst] = (lo >> sh, hi >> sh, w)
                else:
                    urange[dst] = (0, ((1 << w) - 1) >> sh, w)
            out_lines.append(l)
            continue

        mbc = _BITCOUNT_CALL_RE.match(s)
        if mbc:
            dst, w = mbc.group(1), int(mbc.group(2))
            urange[dst] = (0, w, w)
            out_lines.append(l)
            continue

        mb = _BINOP_CONST_RE.match(s)
        if mb:
            dst, op, flags, w_s, lhs, imm_s = mb.groups()
            w = int(w_s)
            imm = int(imm_s)
            has_nuw = "nuw" in flags
            has_nsw = "nsw" in flags
            u_max = (1 << w) - 1
            s_max = (1 << (w - 1)) - 1

            new_nuw, new_nsw = has_nuw, has_nsw
            if lhs in urange and urange[lhs][2] == w:
                lo, hi, _ = urange[lhs]
                if op == "shl" and 0 <= imm < w:
                    if (hi << imm) <= u_max:
                        new_nuw = True
                        if (hi << imm) <= s_max:
                            new_nsw = True
                        urange[dst] = (lo << imm, hi << imm, w)
                elif op == "add" and imm >= 0:
                    _is_disjoint_ldu = (hi & imm) == 0 and any(
                        "@llvm.bifrost.ld.uniform." in ln and re.search(rf"(?<![A-Za-z0-9_]){re.escape(dst)}(?![A-Za-z0-9_])", ln)
                        for ln in lines
                    )
                    if not _is_disjoint_ldu and hi + imm <= u_max:
                        new_nuw = True
                        if hi + imm <= s_max:
                            new_nsw = True
                        urange[dst] = (lo + imm, hi + imm, w)
                elif op == "mul" and imm >= 0:
                    if hi * imm <= u_max:
                        new_nuw = True
                        if hi * imm <= s_max:
                            new_nsw = True
                        urange[dst] = (lo * imm, hi * imm, w)
                elif op == "sub" and imm >= 0:
                    if lo >= imm:
                        new_nuw = True
                        if hi <= s_max:
                            new_nsw = True
                        urange[dst] = (lo - imm, hi - imm, w)

            if (new_nuw != has_nuw) or (new_nsw != has_nsw):
                flag_s = _format_flags(new_nuw, new_nsw)
                out_lines.append(f"  {dst} = {op}{flag_s} i{w} {lhs}, {imm}")
                changed = True
                continue

        out_lines.append(l)

    if not changed:
        return ir_text, False
    return ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :], True


def run_mali_pilot_shader(ir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    """Run MaliPilotShader (`0x2498a90`): uniform FAU promotion.

    When `bundled=True` (default for standalone callers), runs `run_mali_range_optimize`
    first; `run_newpm_pipeline` passes `bundled=False` when `MaliRangeOptimize` is
    already scheduled as its own hooked pass.
    """
    changed = False
    if bundled:
        ir_text, ch_ro = run_mali_range_optimize(ir_text)
        changed = changed or ch_ro
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, changed
    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    out_lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    # Stage 2: Promote eligible ld.uniform.fau extracts to allocate.fau calls
    out_lines, fau_changed, needed_decls = _promote_uniform_fau_candidates(out_lines)
    if fau_changed:
        changed = True

    if not changed:
        return ir_text, False

    new_ir = ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :]
    for decl in sorted(needed_decls):
        if decl.split("(")[0] not in new_ir:
            new_ir = new_ir.rstrip() + "\n\n" + decl + "\n"
    return new_ir, True
