"""MaliScalarizer (slot_rva=0x02f73190, entry=0x1f62500) on Python LLVM-IR."""
from __future__ import annotations

import re
from typing import Optional

_SCALARIZABLE_BINOPS = {
    "fadd", "fsub", "fmul", "fdiv",
    "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr",
}

_VEC_TY_RE = re.compile(r"^<(\d+)\s+x\s+([a-z0-9]+)>$")


def _parse_vec_ty(ty: str) -> Optional[tuple[int, str]]:
    m = _VEC_TY_RE.match(ty.strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def _split_vec_const(val: str, nlanes: int, elem_ty: str) -> Optional[list[str]]:
    val = val.strip()
    if val == "zeroinitializer":
        return ["0.000000e+00" if elem_ty in ("float", "double", "half") else "0"] * nlanes
    if val == "undef":
        return ["undef"] * nlanes
    if val.startswith("<") and val.endswith(">"):
        parts = [p.strip() for p in val[1:-1].split(",")]
        if len(parts) == nlanes:
            out = []
            for p in parts:
                toks = p.split(None, 1)
                out.append(toks[1] if len(toks) == 2 else p)
            return out
    return None


def _renumber_body(lines: list[str]) -> list[str]:
    """Renumber all SSA registers sequentially starting at %1 (matching LLVM IR printing)."""
    remap: dict[str, str] = {}
    next_id = 1

    def sub_uses(rhs: str) -> str:
        return re.sub(r"%[a-zA-Z0-9_.]+", lambda mm: remap.get(mm.group(0), mm.group(0)), rhs)

    out: list[str] = []
    for l in lines:
        s = l.strip()
        ma = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s)
        if ma:
            old_dst, rhs = ma.group(1), ma.group(2)
            rhs_new = sub_uses(rhs)
            new_dst = f"%{next_id}"
            next_id += 1
            remap[old_dst] = new_dst
            out.append(f"  {new_dst} = {rhs_new}")
        else:
            out.append(f"  {sub_uses(s)}")
    return out


def run_mali_scalarizer(ir_text: str) -> tuple[str, bool]:
    """Scalarize elementwise vector operations inside @__start, matching MaliScalarizer (0x1f62500):
    - Places extractelement unpacks immediately after the defining vector instruction.
    - Emits N scalar instructions in place of the vector instruction.
    - Places insertelement repacks immediately after the scalarized instructions when needed
      by a non-scalarizable vector consumer (e.g. @llvm.bifrost.blend.v4f32).
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    block_hdrs = [l for l in raw_lines if re.match(r"^\d+:", l.strip())]
    single_bb = (len(block_hdrs) == 1)

    changed = False
    tmp_id = 0

    def alloc_tmp() -> str:
        nonlocal tmp_id
        tmp_id += 1
        return f"%_sc{tmp_id}"

    # Pre-scan which vector SSA defs are consumed by scalarizable ops vs non-scalarizable ops
    needs_unpack: dict[str, tuple[int, str]] = {}
    scalarized_defs: set[str] = set()
    needs_repack: set[str] = set()

    binop_re = re.compile(
        r"^(%\d+)\s*=\s*([a-z]+)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+([^,]+),\s*(.+)$"
    )
    unop_re = re.compile(
        r"^(%\d+)\s*=\s*fneg((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(.+)$"
    )

    for l in raw_lines:
        s = l.strip()
        mb = binop_re.match(s)
        if mb and mb.group(2) in _SCALARIZABLE_BINOPS:
            vt = _parse_vec_ty(mb.group(4))
            if vt is not None:
                scalarized_defs.add(mb.group(1))
                for arg in (mb.group(5).strip(), mb.group(6).strip()):
                    if arg.startswith("%") and arg not in scalarized_defs:
                        needs_unpack[arg] = vt
                continue
        mu = unop_re.match(s)
        if mu:
            vt = _parse_vec_ty(mu.group(3))
            if vt is not None:
                scalarized_defs.add(mu.group(1))
                arg = mu.group(4).strip()
                if arg.startswith("%") and arg not in scalarized_defs:
                    needs_unpack[arg] = vt
                continue
        rhs = s.split("=", 1)[1] if "=" in s else s
        for rf in re.findall(r"%\d+", rhs):
            if rf in scalarized_defs:
                needs_repack.add(rf)

    vec_lanes: dict[str, list[str]] = {}
    out_lines: list[str] = []

    def get_lanes(arg: str, nlanes: int, elem_ty: str) -> list[str]:
        if arg in vec_lanes:
            return vec_lanes[arg]
        cl = _split_vec_const(arg, nlanes, elem_ty)
        if cl is not None:
            return cl
        lanes = []
        for k in range(nlanes):
            t = alloc_tmp()
            out_lines.append(f"  {t} = extractelement <{nlanes} x {elem_ty}> {arg}, i32 {k}")
            lanes.append(t)
        vec_lanes[arg] = lanes
        return lanes

    for l in raw_lines:
        s = l.strip()
        if single_bb and (s == "br label %1" or re.match(r"^1:\s*(;.*)?$", s)):
            changed = True
            continue

        mb = binop_re.match(s)
        if mb and mb.group(2) in _SCALARIZABLE_BINOPS:
            dst, op, fmf, vty, a_s, b_s = mb.groups()
            vt = _parse_vec_ty(vty)
            if vt is not None:
                nlanes, elem_ty = vt
                al = get_lanes(a_s.strip(), nlanes, elem_ty)
                bl = get_lanes(b_s.strip(), nlanes, elem_ty)
                rl = []
                for k in range(nlanes):
                    t = alloc_tmp()
                    out_lines.append(f"  {t} = {op}{fmf} {elem_ty} {al[k]}, {bl[k]}")
                    rl.append(t)
                vec_lanes[dst] = rl
                if dst in needs_repack:
                    cur = "undef"
                    for k, lr in enumerate(rl):
                        ins_t = dst if k == nlanes - 1 else alloc_tmp()
                        out_lines.append(f"  {ins_t} = insertelement <{nlanes} x {elem_ty}> {cur}, {elem_ty} {lr}, i32 {k}")
                        cur = ins_t
                changed = True
                continue

        mu = unop_re.match(s)
        if mu:
            dst, fmf, vty, a_s = mu.groups()
            vt = _parse_vec_ty(vty)
            if vt is not None:
                nlanes, elem_ty = vt
                al = get_lanes(a_s.strip(), nlanes, elem_ty)
                rl = []
                for k in range(nlanes):
                    t = alloc_tmp()
                    out_lines.append(f"  {t} = fneg{fmf} {elem_ty} {al[k]}")
                    rl.append(t)
                vec_lanes[dst] = rl
                if dst in needs_repack:
                    cur = "undef"
                    for k, lr in enumerate(rl):
                        ins_t = dst if k == nlanes - 1 else alloc_tmp()
                        out_lines.append(f"  {ins_t} = insertelement <{nlanes} x {elem_ty}> {cur}, {elem_ty} {lr}, i32 {k}")
                        cur = ins_t
                changed = True
                continue

        out_lines.append(f"  {s}")
        ma = re.match(r"^(%\d+)\s*=", s)
        if ma and ma.group(1) in needs_unpack:
            # Immediately unpack vector right after its producer (matches 0x1f62500!)
            nlanes, elem_ty = needs_unpack[ma.group(1)]
            get_lanes(ma.group(1), nlanes, elem_ty)

    if changed and single_bb:
        out_lines = _renumber_body(out_lines)

    new_ir = ir_text[:m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end():]
    return new_ir, changed
