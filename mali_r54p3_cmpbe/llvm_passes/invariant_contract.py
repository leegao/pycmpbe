"""MaliInvariantContract pass on Python LLVM-IR.

In upstream r54p3 (`libGLES_mali.so`), `MaliInvariantContract` runs in the
NewPM pipeline between `GVNPass` and `MaliTexGatherOptimize` (without a
separate dump hook in `ddk_google_r54p3_compiler`, so its IR changes first
appear in the `MaliTexGatherOptimize` snapshot).

On vertex shaders with `contract` fast-math flags on invariant position
arithmetic, it:
  1. Fuses `fmul` + `fadd` pairs carrying `contract` into explicit
     `@llvm.fma.<ty>` intrinsics (preserving all non-`contract` FMF flags and
     leaving the dead `fadd` instruction for subsequent `MaliIC`/`DCEPass`
     cleanup, matching upstream IR).
  2. Strips the `contract` fast-math flag from all floating-point instructions
     in `@__start` so downstream passes cannot perform further implicit
     contraction.
"""
from __future__ import annotations

import re

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_FMF_PAT = r"(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)"
_FMUL_RE = re.compile(
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*fmul((?:\s+{_FMF_PAT})+)\s+(float|half|double)\s+([^,]+),\s*(.+)$"
)
_FADD_RE = re.compile(
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*fadd((?:\s+{_FMF_PAT})+)\s+(float|half|double)\s+([^,]+),\s*(.+)$"
)


def _strip_contract(fmf: str) -> str:
    tokens = [t for t in fmf.split() if t != "contract"]
    return (" " + " ".join(tokens)) if tokens else ""


def _replace_uses(lines: list[str], old_reg: str, new_reg: str) -> list[str]:
    pat = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(old_reg)}(?![a-zA-Z0-9_.])")
    out: list[str] = []
    for l in lines:
        if "=" in l:
            lhs, rhs = l.split("=", 1)
            out.append(f"{lhs}={pat.sub(new_reg, rhs)}")
        else:
            out.append(pat.sub(new_reg, l))
    return out


def run_mali_invariant_contract(ir_text: str) -> tuple[str, bool]:
    """Run MaliInvariantContract FMA fusion + `contract` flag stripping on @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    if " contract" not in body:
        return ir_text, False
    # Only runs on vertex-stage shaders with invariant position / attribute stores
    if "addrspace(10)" not in body:
        return ir_text, False

    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    changed = False

    # Collect contractable fmul definitions: reg -> (ty, lhs, rhs)
    fmul_defs: dict[str, tuple[str, str, str]] = {}
    for l in lines:
        mm = _FMUL_RE.match(l.strip())
        if mm and "contract" in mm.group(2).split():
            fmul_defs[mm.group(1)] = (mm.group(3), mm.group(4).strip(), mm.group(5).strip())

    out_lines: list[str] = []
    replacements: list[tuple[str, str]] = []
    fma_idx = 0

    for l in lines:
        s = l.strip()
        ma = _FADD_RE.match(s)
        if ma and "contract" in ma.group(2).split():
            dst, fmf, ty, a_s, b_s = ma.groups()
            a_s, b_s = a_s.strip(), b_s.strip()
            mul_info = None
            addend = None
            if a_s in fmul_defs and fmul_defs[a_s][0] == ty:
                mul_info = fmul_defs[a_s]
                addend = b_s
            elif b_s in fmul_defs and fmul_defs[b_s][0] == ty:
                mul_info = fmul_defs[b_s]
                addend = a_s
            if mul_info is not None and addend is not None:
                fma_idx += 1
                fma_reg = f"%_icfma{fma_idx}"
                fmf_clean = _strip_contract(fmf)
                intr_ty = {"float": "f32", "half": "f16", "double": "f64"}[ty]
                out_lines.append(
                    f"  {fma_reg} = call{fmf_clean} {ty} @llvm.fma.{intr_ty}({ty} {mul_info[1]}, {ty} {mul_info[2]}, {ty} {addend})"
                )
                # Keep original fadd (now dead, contract stripped) to match upstream IR
                out_lines.append(f"  {dst} = fadd{fmf_clean} {ty} {a_s}, {b_s}")
                replacements.append((dst, fma_reg))
                changed = True
                continue
        out_lines.append(l)

    for old_r, new_r in replacements:
        out_lines = _replace_uses(out_lines, old_r, new_r)

    # Strip `contract` from all remaining instructions in @__start
    stripped: list[str] = []
    for l in out_lines:
        if " contract" in l:
            l = l.replace(" contract", "")
            changed = True
        stripped.append(l)

    if not changed:
        return ir_text, False

    renumbered = _renumber_function_lines(stripped)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
