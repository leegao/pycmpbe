"""MaliInvariantContract pass on Python LLVM-IR.

In upstream r54p3 (`libGLES_mali.so`), `MaliInvariantContract` runs in the
NewPM pipeline between `GVNPass` and `MaliTexGatherOptimize` (without a
separate dump hook in `ddk_google_r54p3_compiler`, so its IR changes first
appear in the `MaliTexGatherOptimize` snapshot).

Mirrors `findEndNodes` + `MaliInvariantContractPassImpl::contractAndPropagate`:
  1. `findEndNodes`: locates stores to invariant position output (`addrspace(10)`).
  2. Backward BFS (`contractAndPropagate`): computes the SSA def-use slice feeding
     those invariant outputs.
  3. Within that slice, fuses `fmul` + `fadd` pairs carrying `contract` into
     explicit `@llvm.fma.<ty>` intrinsics and strips `contract` from instructions
     in the slice (leaving non-invariant instructions untouched).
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
_REG_RE = re.compile(r"%[a-zA-Z0-9_.]+")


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


def _find_invariant_slice(lines: list[str]) -> set[str]:
    """Mirror findEndNodes + backward SSA BFS from addrspace(10) stores."""
    defs: dict[str, str] = {}
    seeds: list[str] = []
    for l in lines:
        s = l.strip()
        if "=" in s:
            lhs, rhs = s.split("=", 1)
            lhs = lhs.strip()
            if lhs.startswith("%"):
                defs[lhs] = rhs.strip()
        if "addrspace(10)" in s and ("st.cvt." in s or "st.ucvt." in s or s.startswith("store ")):
            # Value operand is the first SSA register in the store / st.cvt call
            m_val = re.search(r"\((?:<[^>]+>|[a-z0-9]+)\s+(%[a-zA-Z0-9_.]+),", s)
            if m_val:
                seeds.append(m_val.group(1))
            else:
                seeds.extend(_REG_RE.findall(s))

    visited: set[str] = set()
    work = list(seeds)
    while work:
        r = work.pop()
        if r in visited:
            continue
        visited.add(r)
        rhs = defs.get(r)
        if not rhs:
            continue
        # Do not walk into label/block operands of PHIs (only value operands)
        if rhs.startswith("phi "):
            for val in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%\d+\s*\]", rhs):
                for tok in _REG_RE.findall(val):
                    if tok not in visited:
                        work.append(tok)
        else:
            for tok in _REG_RE.findall(rhs):
                if tok not in visited:
                    work.append(tok)
    return visited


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
    inv_slice = _find_invariant_slice(lines)
    if not inv_slice:
        return ir_text, False

    changed = False

    # Collect contractable fmul definitions in the invariant slice: reg -> (ty, lhs, rhs)
    fmul_defs: dict[str, tuple[str, str, str]] = {}
    for l in lines:
        mm = _FMUL_RE.match(l.strip())
        if mm and mm.group(1) in inv_slice and "contract" in mm.group(2).split():
            fmul_defs[mm.group(1)] = (mm.group(3), mm.group(4).strip(), mm.group(5).strip())

    out_lines: list[str] = []
    replacements: list[tuple[str, str]] = []
    fma_idx = 0

    for l in lines:
        s = l.strip()
        ma = _FADD_RE.match(s)
        if ma and ma.group(1) in inv_slice and "contract" in ma.group(2).split():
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
                inv_slice.add(fma_reg)
                changed = True
                continue
        out_lines.append(l)

    for old_r, new_r in replacements:
        out_lines = _replace_uses(out_lines, old_r, new_r)

    # Strip `contract` ONLY from instructions in the invariant slice
    stripped: list[str] = []
    for l in out_lines:
        s = l.strip()
        lhs = s.split("=", 1)[0].strip() if "=" in s else ""
        if " contract" in l and lhs in inv_slice:
            l = l.replace(" contract", "")
            changed = True
        stripped.append(l)

    if not changed:
        return ir_text, False

    renumbered = _renumber_function_lines(stripped)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
