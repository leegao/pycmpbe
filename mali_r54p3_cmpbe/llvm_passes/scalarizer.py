"""MaliScalarizer (slot_rva=0x02f73190, entry=0x24ae970) on Python LLVM-IR.

Mirrors Mali::MaliScalarizer::run (0x24ae970) and MaliScalarizer::visit (0x24af9e0):
  1. Preserves packed <=32-bit vectors (`<1 x T>`, `<4 x i8>`, `<2 x i8>`, `<2 x i16>`,
     `<2 x half>`) per the bitwidth gate at 0x24afafc..0x24afb1c, except when a cast or
     shuffle crosses the >32-bit boundary.
  2. Lowers `sitofp`/`uitofp <2 x i8> to <2 x half>` to
     `@llvm.bifrost.{si,ui}tofp.te.v2f16.v2i8`.
  3. Scalarizes >32-bit vector binary ops, `fneg`, `select`, vector casts (`trunc`,
     `zext`, `sext`, `uitofp`, `sitofp`, `fptoui`, `fptosi`, `fptrunc`, `fpext`),
     `shufflevector`, `insertelement`, and elementwise vector intrinsics (`fabs`,
     `maxnum`, `minnum`, `maximum`, `minimum`, `fma`, `bifrost.recip.fast`,
     `bifrost.delta.{x,y}.{coarse,fine}`, etc.).
  4. Forwards `extractelement` on scattered vectors directly to the scalar lane;
     unpacks non-scalarized vector operands immediately after their definition;
     repacks scattered vectors only when consumed by a non-scalarizable instruction.
  5. Uses two-pass SSA renumbering across single- and multi-block functions.
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_SCALARIZABLE_BINOPS = {
    "fadd", "fsub", "fmul", "fdiv",
    "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr",
}

_SCALARIZABLE_CASTS = {
    "trunc", "zext", "sext", "uitofp", "sitofp",
    "fptoui", "fptosi", "fptrunc", "fpext",
}

_SCALARIZABLE_INTRINSICS = (
    "@llvm.fabs.",
    "@llvm.maxnum.",
    "@llvm.minnum.",
    "@llvm.maximum.",
    "@llvm.minimum.",
    "@llvm.fma.",
    "@llvm.fmuladd.",
    "@llvm.floor.",
    "@llvm.ceil.",
    "@llvm.trunc.",
    "@llvm.rint.",
    "@llvm.sqrt.",
    "@llvm.sin.",
    "@llvm.cos.",
    "@llvm.exp2.",
    "@llvm.log2.",
    "@llvm.smin.",
    "@llvm.smax.",
    "@llvm.umin.",
    "@llvm.umax.",
    "@llvm.bifrost.recip.fast.",
    "@llvm.bifrost.delta.x.coarse.",
    "@llvm.bifrost.delta.y.coarse.",
    "@llvm.bifrost.delta.x.fine.",
    "@llvm.bifrost.delta.y.fine.",
)

_ELEM_BITS = {
    "i1": 1,
    "i8": 8,
    "i16": 16,
    "half": 16,
    "i32": 32,
    "float": 32,
    "i64": 64,
    "double": 64,
}

_ELEM_MANGLE = {
    "float": "f32",
    "half": "f16",
    "double": "f64",
    "i8": "i8",
    "i16": "i16",
    "i32": "i32",
    "i64": "i64",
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
_CAST_RE = re.compile(
    r"^(%\d+)\s*=\s*(trunc|zext|sext|uitofp|sitofp|fptoui|fptosi|fptrunc|fpext)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(\S+)\s+to\s+(<\d+\s+x\s+[a-z0-9]+>)$"
)
_SELECT_RE = re.compile(
    r"^(%\d+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+(i1|<\d+\s+x\s+i1>)\s+(\S+),\s*(<\d+\s+x\s+[a-z0-9]+>)\s+([^,]+),\s*<\d+\s+x\s+[a-z0-9]+>\s+(.+)$"
)
_VEC_CALL_RE = re.compile(
    r"^(%\d+)\s*=\s*call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(@llvm\.[a-zA-Z0-9_.]+)\((.*)\)$"
)
_REG_RE = re.compile(r"%[a-zA-Z0-9_.]+")


def _parse_vec_ty(ty: str) -> Optional[tuple[int, str]]:
    m = _VEC_TY_RE.match(ty.strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def _vec_bits(nlanes: int, elem_ty: str) -> int:
    return nlanes * _ELEM_BITS.get(elem_ty, 32)


def _should_scalarize_vec(nlanes: int, elem_ty: str) -> bool:
    """Return True if MaliScalarizer splits this vector type (>32 total bits, N>=2)."""
    return nlanes >= 2 and _vec_bits(nlanes, elem_ty) > 32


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


def _split_call_args(args_str: str) -> list[tuple[str, str]]:
    """Split LLVM call argument list into [(type_str, val_str), ...], respecting <...> vectors."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in args_str:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())

    out: list[tuple[str, str]] = []
    for p in parts:
        if not p:
            continue
        if p.startswith("<"):
            end_ty = p.find(">")
            if end_ty != -1:
                out.append((p[: end_ty + 1].strip(), p[end_ty + 1 :].strip()))
                continue
        toks = p.split(None, 1)
        if len(toks) == 2:
            out.append((toks[0].strip(), toks[1].strip()))
        else:
            out.append(("", p))
    return out


def _scalarize_intrinsic_name(fn_name: str, nlanes: int, elem_ty: str) -> Optional[str]:
    mangle = _ELEM_MANGLE.get(elem_ty)
    if not mangle:
        return None
    suffix = f".v{nlanes}{mangle}"
    if fn_name.endswith(suffix):
        return fn_name[: -len(suffix)] + f".{mangle}"
    return None


def _renumber_body(lines: list[str]) -> list[str]:
    """Renumber all SSA registers sequentially starting at %1 (two-pass)."""
    return _renumber_function_lines(lines)


def run_mali_scalarizer(ir_text: str) -> tuple[str, bool]:
    """Scalarize elementwise >32-bit vector operations and prune dead insertelement chains."""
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

    # Pass 1: identify scalarizable vector ops, <1 x T> insertelements,
    # vector operands requiring unpack, and scattered defs requiring repack.
    needs_unpack: dict[str, tuple[int, str]] = {}
    scalarized_defs: set[str] = set()
    vec1_lane0: dict[str, str] = {}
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
                nlanes, ety = vt
                if nlanes == 1 and int(idx_s) == 0:
                    # <1 x T> insertelements are preserved intact by MaliScalarizer
                    vec1_lane0[dst] = elem_val
                    continue
                if _should_scalarize_vec(nlanes, ety):
                    scalarized_defs.add(dst)
                    if base_v.startswith("%") and base_v not in scalarized_defs:
                        needs_unpack[base_v] = vt
                    continue

        ms = _SHUF_RE.match(s)
        if ms:
            dst, in_vty, v1, v2, out_n_s, mask_s = ms.groups()
            ivt = _parse_vec_ty(in_vty)
            out_n = int(out_n_s)
            if ivt is not None and _parse_shuffle_mask(mask_s, out_n) is not None:
                in_n, ety = ivt
                if _should_scalarize_vec(in_n, ety) or _should_scalarize_vec(out_n, ety):
                    scalarized_defs.add(dst)
                    if v1.startswith("%") and v1 not in scalarized_defs and v1 not in vec1_lane0:
                        needs_unpack[v1] = ivt
                    if v2.startswith("%") and v2 not in scalarized_defs and v2 not in vec1_lane0:
                        needs_unpack[v2] = ivt
                    continue

        me = _EXT_RE.match(s)
        if me:
            continue

        mb = _BINOP_RE.match(s)
        if mb and mb.group(2) in _SCALARIZABLE_BINOPS:
            vt = _parse_vec_ty(mb.group(4))
            if vt is not None and _should_scalarize_vec(*vt):
                scalarized_defs.add(mb.group(1))
                for arg in (mb.group(5).strip(), mb.group(6).strip()):
                    if arg.startswith("%") and arg not in scalarized_defs:
                        needs_unpack[arg] = vt
                continue

        mu = _UNOP_RE.match(s)
        if mu:
            vt = _parse_vec_ty(mu.group(3))
            if vt is not None and _should_scalarize_vec(*vt):
                scalarized_defs.add(mu.group(1))
                arg = mu.group(4).strip()
                if arg.startswith("%") and arg not in scalarized_defs:
                    needs_unpack[arg] = vt
                continue

        mc = _CAST_RE.match(s)
        if mc:
            dst, op, src_vty, src_val, dst_vty = mc.groups()
            svt = _parse_vec_ty(src_vty)
            dvt = _parse_vec_ty(dst_vty)
            if svt is not None and dvt is not None and svt[0] == dvt[0]:
                if op in ("sitofp", "uitofp") and svt == (2, "i8") and dvt == (2, "half"):
                    # Handled in Pass 2 as @llvm.bifrost.{si,ui}tofp.te.v2f16.v2i8
                    if src_val in scalarized_defs:
                        needs_repack.add(src_val)
                    continue
                if _should_scalarize_vec(*svt) or _should_scalarize_vec(*dvt):
                    scalarized_defs.add(dst)
                    if src_val.startswith("%") and src_val not in scalarized_defs:
                        needs_unpack[src_val] = svt
                    continue

        msel = _SELECT_RE.match(s)
        if msel:
            dst, cond_ty, cond_val, vty, t_val, f_val = msel.groups()
            vt = _parse_vec_ty(vty)
            if vt is not None and _should_scalarize_vec(*vt):
                scalarized_defs.add(dst)
                cvt = _parse_vec_ty(cond_ty)
                if cvt is not None and cond_val.startswith("%") and cond_val not in scalarized_defs:
                    needs_unpack[cond_val] = cvt
                for arg in (t_val.strip(), f_val.strip()):
                    if arg.startswith("%") and arg not in scalarized_defs:
                        needs_unpack[arg] = vt
                continue

        mcall = _VEC_CALL_RE.match(s)
        if mcall:
            dst, fmf, ret_vty, fn_name, args_s = mcall.groups()
            vt = _parse_vec_ty(ret_vty)
            if (
                vt is not None
                and _should_scalarize_vec(*vt)
                and any(fn_name.startswith(p) for p in _SCALARIZABLE_INTRINSICS)
                and _scalarize_intrinsic_name(fn_name, *vt) is not None
            ):
                parsed_args = _split_call_args(args_s)
                if all(aty == ret_vty for aty, _ in parsed_args):
                    scalarized_defs.add(dst)
                    for _, aval in parsed_args:
                        if aval.startswith("%") and aval not in scalarized_defs:
                            needs_unpack[aval] = vt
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
        if nlanes == 1 and arg in vec1_lane0:
            return [resolve(vec1_lane0[arg])]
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
            if vt is not None and dst in scalarized_defs:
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
            if dst in scalarized_defs:
                ivt = _parse_vec_ty(in_vty)
                out_n = int(out_n_s)
                mask = _parse_shuffle_mask(mask_s, out_n)
                assert ivt is not None and mask is not None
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
        if mb and mb.group(2) in _SCALARIZABLE_BINOPS and mb.group(1) in scalarized_defs:
            dst, op, fmf, vty, a_s, b_s = mb.groups()
            vt = _parse_vec_ty(vty)
            assert vt is not None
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
        if mu and mu.group(1) in scalarized_defs:
            dst, fmf, vty, a_s = mu.groups()
            vt = _parse_vec_ty(vty)
            assert vt is not None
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

        mc = _CAST_RE.match(s)
        if mc:
            dst, op, src_vty, src_val, dst_vty = mc.groups()
            svt = _parse_vec_ty(src_vty)
            dvt = _parse_vec_ty(dst_vty)
            if svt == (2, "i8") and dvt == (2, "half") and op in ("sitofp", "uitofp"):
                out_lines.append(
                    f"  {dst} = call <2 x half> @llvm.bifrost.{op}.te.v2f16.v2i8(<2 x i8> {resolve(src_val)})"
                )
                changed = True
                continue
            if dst in scalarized_defs and svt is not None and dvt is not None:
                nlanes, src_ety = svt
                _, dst_ety = dvt
                sl = get_lanes(src_val, nlanes, src_ety)
                rl = []
                for k in range(nlanes):
                    t = alloc_tmp()
                    out_lines.append(f"  {t} = {op} {src_ety} {sl[k]} to {dst_ety}")
                    rl.append(t)
                vec_lanes[dst] = rl
                if dst in needs_repack:
                    emit_repack(dst, rl, nlanes, dst_ety)
                changed = True
                continue

        msel = _SELECT_RE.match(s)
        if msel and msel.group(1) in scalarized_defs:
            dst, cond_ty, cond_val, vty, t_val, f_val = msel.groups()
            vt = _parse_vec_ty(vty)
            assert vt is not None
            nlanes, elem_ty = vt
            cvt = _parse_vec_ty(cond_ty)
            clanes = get_lanes(cond_val, nlanes, "i1") if cvt is not None else [resolve(cond_val)] * nlanes
            tl = get_lanes(t_val.strip(), nlanes, elem_ty)
            fl = get_lanes(f_val.strip(), nlanes, elem_ty)
            rl = []
            for k in range(nlanes):
                t = alloc_tmp()
                out_lines.append(f"  {t} = select i1 {clanes[k]}, {elem_ty} {tl[k]}, {elem_ty} {fl[k]}")
                rl.append(t)
            vec_lanes[dst] = rl
            if dst in needs_repack:
                emit_repack(dst, rl, nlanes, elem_ty)
            changed = True
            continue

        mcall = _VEC_CALL_RE.match(s)
        if mcall and mcall.group(1) in scalarized_defs:
            dst, fmf, ret_vty, fn_name, args_s = mcall.groups()
            vt = _parse_vec_ty(ret_vty)
            assert vt is not None
            nlanes, elem_ty = vt
            sc_fn = _scalarize_intrinsic_name(fn_name, nlanes, elem_ty)
            assert sc_fn is not None
            parsed_args = _split_call_args(args_s)
            arg_lanes = [get_lanes(aval, nlanes, elem_ty) for _, aval in parsed_args]
            rl = []
            for k in range(nlanes):
                t = alloc_tmp()
                call_args = ", ".join(f"{elem_ty} {al[k]}" for al in arg_lanes)
                out_lines.append(f"  {t} = call{fmf} {elem_ty} {sc_fn}({call_args})")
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
        out_lines = _renumber_function_lines(out_lines)

    new_ir = ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :]
    return new_ir, changed
