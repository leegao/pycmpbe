"""MaliScalarizer (slot_rva=0x02f73190, entry=0x24ae970) on Python LLVM-IR.

Mirrors Mali::MaliScalarizer::run (0x24ae970):
  1. Tracks scattered vector lanes for insertelement chains and scalarizable
     vector binary/unary operations.
  2. Forwards extractelement on scattered vectors directly to the scalar lane.
  3. Unpacks non-scalarized vector operands via extractelement immediately
     after the defining vector instruction.
  4. Repacks scattered vectors via insertelement only when consumed by a
     non-scalarizable vector consumer (dropping dead insertelement chains).
  5. Renumbers SSA registers cleanly across single- and multi-block functions.
"""
from __future__ import annotations

import re
from typing import Optional

_SCALARIZABLE_BINOPS = {
    "fadd", "fsub", "fmul", "fdiv",
    "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr",
}

_VEC_TY_RE = re.compile(r"^<(\d+)\s+x\s+([a-z0-9]+)>$")
_BLOCK_HDR_RE = re.compile(r"^\d+:\s*(?:;.*)?$")
_INS_RE = re.compile(
    r"^(%\d+)\s*=\s*insertelement\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(\S+),\s*([a-z0-9]+)\s+(\S+),\s*i(?:32|64)\s+(\d+)$"
)
_SHUF_RE = re.compile(
    r"^(%\d+)\s*=\s*shufflevector\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(\S+),\s*<\d+\s+x\s+[a-z0-9]+>\s+(\S+),\s*<(\d+)\s+x\s+i32>\s+(.+)$"
)
_EXT_RE = re.compile(
    r"^(%\d+)\s*=\s*extractelement\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(%\d+),\s*i(?:32|64)\s+(\d+)$"
)
_BINOP_RE = re.compile(
    r"^(%\d+)\s*=\s*([a-z]+)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+([^,]+),\s*(.+)$"
)
_UNOP_RE = re.compile(
    r"^(%\d+)\s*=\s*fneg((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(.+)$"
)
_REG_RE = re.compile(r"%[a-zA-Z0-9_.]+")


def _parse_vec_ty(ty: str) -> Optional[tuple[int, str]]:
    m = _VEC_TY_RE.match(ty.strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2)



def _parse_shuffle_mask(mask_str: str, out_lanes: int) -> Optional[list[Optional[int]]]:
    s = mask_str.strip()
    if s == "zeroinitializer":
        return [0] * out_lanes
    if s == "undef":
        return [None] * out_lanes
    if s.startswith("<") and s.endswith(">"):
        parts = [p.strip() for p in s[1:-1].split(",")]
        if len(parts) == out_lanes:
            out: list[Optional[int]] = []
            for p in parts:
                toks = p.split()
                val = toks[-1] if toks else p
                if val == "undef":
                    out.append(None)
                else:
                    try:
                        out.append(int(val))
                    except ValueError:
                        return None
            return out
    return None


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
        return _REG_RE.sub(lambda mm: remap.get(mm.group(0), mm.group(0)), rhs)

    out: list[str] = []
    for l in lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            old_lbl = "%" + s.split(":", 1)[0].strip()
            new_lbl = f"%{next_id}"
            next_id += 1
            remap[old_lbl] = new_lbl
            num = new_lbl.lstrip("%")
            if ";" in s:
                _, comment = s.split(";", 1)
                out.append(f"{num}: ;{sub_uses(comment)}")
            else:
                out.append(f"{num}:")
            continue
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
    """Scalarize elementwise vector operations and prune dead insertelement chains."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    block_hdrs = [l for l in raw_lines if _BLOCK_HDR_RE.match(l.strip())]
    single_bb = len(block_hdrs) <= 1

    changed = False
    tmp_id = 0

    def alloc_tmp() -> str:
        nonlocal tmp_id
        tmp_id += 1
        return f"%_sc{tmp_id}"

    # Pass 1: identify scalarizable vector ops and insertelement chains,
    # plus which scattered defs are consumed by non-scalarizable instructions.
    needs_unpack: dict[str, tuple[int, str]] = {}
    scalarized_defs: set[str] = set()
    ins_defs: dict[str, tuple[tuple[int, str], str, str, int]] = {}
    needs_repack: set[str] = set()

    for l in raw_lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            continue
        mi = _INS_RE.match(s)
        if mi:
            dst, vty, base_v, elem_ty, elem_val, idx_s = mi.groups()
            vt = _parse_vec_ty(vty)
            if vt is not None:
                ins_defs[dst] = (vt, base_v, elem_val, int(idx_s))
                scalarized_defs.add(dst)
                if base_v.startswith("%") and base_v not in scalarized_defs:
                    needs_unpack[base_v] = vt
                continue
        ms = _SHUF_RE.match(s)
        if ms:
            dst, in_vty, v1, v2, out_n_s, mask_s = ms.groups()
            ivt = _parse_vec_ty(in_vty)
            if ivt is not None and _parse_shuffle_mask(mask_s, int(out_n_s)) is not None:
                scalarized_defs.add(dst)
                if v1.startswith("%") and v1 not in scalarized_defs:
                    needs_unpack[v1] = ivt
                if v2.startswith("%") and v2 not in scalarized_defs:
                    needs_unpack[v2] = ivt
                continue
        me = _EXT_RE.match(s)
        if me:
            # extractelement from a scattered vector does NOT require repacking it
            continue
        mb = _BINOP_RE.match(s)
        if mb and mb.group(2) in _SCALARIZABLE_BINOPS:
            vt = _parse_vec_ty(mb.group(4))
            if vt is not None:
                scalarized_defs.add(mb.group(1))
                for arg in (mb.group(5).strip(), mb.group(6).strip()):
                    if arg.startswith("%") and arg not in scalarized_defs:
                        needs_unpack[arg] = vt
                continue
        mu = _UNOP_RE.match(s)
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
    scalar_fwd: dict[str, str] = {}
    out_lines: list[str] = []

    def resolve(val: str) -> str:
        cur = val
        while cur in scalar_fwd:
            cur = scalar_fwd[cur]
        return cur

    def sub_fwd(text: str) -> str:
        if not scalar_fwd:
            return text
        return _REG_RE.sub(lambda mm: resolve(mm.group(0)), text)

    def get_lanes(arg: str, nlanes: int, elem_ty: str) -> list[str]:
        arg = resolve(arg)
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

    def emit_repack(dst: str, lanes: list[str], nlanes: int, elem_ty: str) -> None:
        cur = "undef"
        for k, lr in enumerate(lanes):
            ins_t = dst if k == nlanes - 1 else alloc_tmp()
            out_lines.append(
                f"  {ins_t} = insertelement <{nlanes} x {elem_ty}> {cur}, {elem_ty} {lr}, i32 {k}"
            )
            cur = ins_t

    for l in raw_lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            if single_bb and re.match(r"^1:\s*(;.*)?$", s):
                changed = True
                continue
            out_lines.append(s)
            continue
        if single_bb and s == "br label %1":
            changed = True
            continue

        mi = _INS_RE.match(s)
        if mi:
            dst, vty, base_v, elem_ty, elem_val, idx_s = mi.groups()
            vt = _parse_vec_ty(vty)
            if vt is not None:
                nlanes, ety = vt
                idx = int(idx_s)
                base_lanes = list(get_lanes(base_v, nlanes, ety))
                if 0 <= idx < nlanes:
                    base_lanes[idx] = resolve(elem_val)
                vec_lanes[dst] = base_lanes
                if dst in needs_repack:
                    emit_repack(dst, base_lanes, nlanes, ety)
                else:
                    changed = True
                continue

        ms = _SHUF_RE.match(s)
        if ms:
            dst, in_vty, v1, v2, out_n_s, mask_s = ms.groups()
            ivt = _parse_vec_ty(in_vty)
            out_n = int(out_n_s)
            mask = _parse_shuffle_mask(mask_s, out_n) if ivt is not None else None
            if ivt is not None and mask is not None:
                in_n, ety = ivt
                l1 = get_lanes(v1, in_n, ety)
                l2 = get_lanes(v2, in_n, ety) if v2 != "undef" else ["undef"] * in_n
                combined = l1 + l2
                rl = [combined[m_i] if (m_i is not None and 0 <= m_i < len(combined)) else "undef" for m_i in mask]
                vec_lanes[dst] = rl
                if dst in needs_repack:
                    emit_repack(dst, rl, out_n, ety)
                changed = True
                continue

        me = _EXT_RE.match(s)
        if me:
            dst, vty, vec_reg, idx_s = me.groups()
            idx = int(idx_s)
            if vec_reg in scalarized_defs and vec_reg in vec_lanes and 0 <= idx < len(vec_lanes[vec_reg]):
                scalar_fwd[dst] = vec_lanes[vec_reg][idx]
                changed = True
                continue

        mb = _BINOP_RE.match(s)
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
                    emit_repack(dst, rl, nlanes, elem_ty)
                changed = True
                continue

        mu = _UNOP_RE.match(s)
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
                    emit_repack(dst, rl, nlanes, elem_ty)
                changed = True
                continue

        out_lines.append(f"  {sub_fwd(s)}")
        ma = re.match(r"^(%\d+)\s*=", s)
        if ma and ma.group(1) in needs_unpack:
            nlanes, elem_ty = needs_unpack[ma.group(1)]
            get_lanes(ma.group(1), nlanes, elem_ty)

    if changed:
        out_lines = _renumber_body(out_lines)

    new_ir = ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :]
    return new_ir, changed
