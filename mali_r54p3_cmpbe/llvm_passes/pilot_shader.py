"""MaliPilotShader (slot_rva=0x02f73590, entry=0x2491e60) on Python LLVM-IR.

Performs integer value-range analysis over `@__start` to infer `nuw` / `nsw`
no-wrap flags on integer `add`, `sub`, `mul`, and `shl` instructions (mirroring
the range-refinement stage of MaliPilotShader before ADCE / MaliIndexAllocation).
"""
from __future__ import annotations

import re
from typing import Optional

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


def _format_flags(has_nuw: bool, has_nsw: bool) -> str:
    out = ""
    if has_nuw:
        out += " nuw"
    if has_nsw:
        out += " nsw"
    return out


def run_mali_pilot_shader(ir_text: str) -> tuple[str, bool]:
    """Infer proven `nuw` / `nsw` integer arithmetic flags via value-range tracking."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    # Track proven unsigned range [lo, hi] for SSA integer values (0 <= lo <= hi < 2^w)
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
                    if hi + imm <= u_max:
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

    new_ir = ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :]
    return new_ir, True
