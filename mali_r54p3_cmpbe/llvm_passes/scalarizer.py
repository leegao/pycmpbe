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
    "@llvm.roundeven.",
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
    "@llvm.bifrost.isnan.",
    "@llvm.bifrost.isinf.",
    "@llvm.bifrost.isfinite.",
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
    "i1": "i1",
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
    r"^(%\d+)\s*=\s*shufflevector\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(<[^>]+>|\S+),\s*<\d+\s+x\s+[a-z0-9]+>\s+(<[^>]+>|\S+),\s*<(\d+)\s+x\s+i32>\s+(.+)$"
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
_CMP_RE = re.compile(
    r"^(%\d+)\s*=\s*(fcmp|icmp)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+([a-z]+)\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(<[^>]+>|[^,]+),\s*(.+)$"
)
_PHI_VEC_RE = re.compile(
    r"^(%\d+)\s*=\s*phi\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(\[.+\])$"
)
_PHI_PAIR_RE = re.compile(r"\[\s*(<[^>]+>|[^,\]]+?)\s*,\s*(%\d+)\s*\]")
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


def _scalarize_intrinsic_name(
    fn_name: str,
    nlanes: int,
    ret_elem_ty: str,
    arg_elem_tys: Optional[list[str]] = None,
) -> Optional[str]:
    rm = _ELEM_MANGLE.get(ret_elem_ty)
    if not rm:
        return None
    if arg_elem_tys:
        uniq_ams = []
        for ae in arg_elem_tys:
            am = _ELEM_MANGLE.get(ae)
            if not am:
                return None
            if am not in uniq_ams:
                uniq_ams.append(am)
        if len(uniq_ams) == 1 and uniq_ams[0] != rm:
            two_suf = f".v{nlanes}{rm}.v{nlanes}{uniq_ams[0]}"
            if fn_name.endswith(two_suf):
                return fn_name[: -len(two_suf)] + f".{rm}.{uniq_ams[0]}"
    suffix = f".v{nlanes}{rm}"
    if fn_name.endswith(suffix):
        return fn_name[: -len(suffix)] + f".{rm}"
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
    phi_vec_defs: dict[str, tuple[tuple[int, str], list[tuple[str, str]]]] = {}
    non_scalar_lines: list[str] = []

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

        mcmp = _CMP_RE.match(s)
        if mcmp:
            dst, cmp_op, fmf, pred, op_vty, lhs, rhs = mcmp.groups()
            ovt = _parse_vec_ty(op_vty)
            if ovt is not None and _should_scalarize_vec(*ovt):
                scalarized_defs.add(dst)
                for arg in (lhs.strip(), rhs.strip()):
                    if arg.startswith("%") and arg not in scalarized_defs:
                        needs_unpack[arg] = ovt
                continue

        mcall = _VEC_CALL_RE.match(s)
        if mcall:
            dst, fmf, ret_vty, fn_name, args_s = mcall.groups()
            rvt = _parse_vec_ty(ret_vty)
            if rvt is not None and any(fn_name.startswith(p) for p in _SCALARIZABLE_INTRINSICS):
                parsed_args = _split_call_args(args_s)
                arg_vts = [_parse_vec_ty(aty) for aty, _ in parsed_args]
                if (
                    parsed_args
                    and all(avt is not None and avt[0] == rvt[0] for avt in arg_vts)
                    and (_should_scalarize_vec(*rvt) or any(_should_scalarize_vec(*avt) for avt in arg_vts if avt))
                    and _scalarize_intrinsic_name(fn_name, rvt[0], rvt[1], [avt[1] for avt in arg_vts if avt]) is not None
                ):
                    scalarized_defs.add(dst)
                    for (aty, aval), avt in zip(parsed_args, arg_vts):
                        if avt is not None and aval.startswith("%") and aval not in scalarized_defs:
                            needs_unpack[aval] = avt
                    continue

        mphi = _PHI_VEC_RE.match(s)
        if mphi:
            dst, p_vty, pairs_s = mphi.groups()
            pvt = _parse_vec_ty(p_vty)
            if pvt is not None and _should_scalarize_vec(*pvt):
                pairs = [(v.strip(), bl) for v, bl in _PHI_PAIR_RE.findall(pairs_s)]
                if pairs:
                    scalarized_defs.add(dst)
                    phi_vec_defs[dst] = (pvt, pairs)
                    continue

        non_scalar_lines.append(s)

    for _, (pvt, pairs) in phi_vec_defs.items():
        for pv, _ in pairs:
            if pv.startswith("%") and pv not in scalarized_defs and pv not in vec1_lane0:
                needs_unpack[pv] = pvt
    # Remove any needs_unpack entries that turned out to be scalarized later (e.g. loop/forward defs)
    for k in list(needs_unpack.keys()):
        if k in scalarized_defs:
            del needs_unpack[k]
    repack_first_use: dict[str, int] = {}
    for ns_i, ns in enumerate(non_scalar_lines):
        rhs = ns.split("=", 1)[1] if "=" in ns else ns
        for rf in re.findall(r"%\d+", rhs):
            if rf in scalarized_defs:
                needs_repack.add(rf)
                repack_first_use.setdefault(rf, ns_i)

    vec_lanes: dict[str, list[str]] = {}
    scalar_fwd: dict[str, str] = {}
    out_lines: list[str] = []
    phi_patches: list[tuple[int, str, int, str, list[tuple[str, str]]]] = []
    pending_phi_repacks: list[tuple[str, list[str], int, str]] = []

    def flush_phi_repacks() -> None:
        if pending_phi_repacks:
            pending_phi_repacks.sort(key=lambda item: repack_first_use.get(item[0], 10**9), reverse=True)
            for r_dst, r_lanes, r_n, r_ety in pending_phi_repacks:
                emit_repack(r_dst, r_lanes, r_n, r_ety)
            pending_phi_repacks.clear()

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
        const_lanes = ["undef"] * nlanes
        first_dyn = nlanes
        for k, lr in enumerate(lanes):
            if lr.startswith("%"):
                first_dyn = k
                break
            const_lanes[k] = lr
        if first_dyn == nlanes:
            if all(c == "undef" for c in const_lanes):
                scalar_fwd[dst] = "undef"
            elif all(c in ("0", "0.000000e+00", "false", "0xH0000") for c in const_lanes):
                scalar_fwd[dst] = "zeroinitializer"
            else:
                scalar_fwd[dst] = "<" + ", ".join(f"{elem_ty} {c}" for c in const_lanes) + ">"
            return
        if all(c == "undef" for c in const_lanes):
            cur = "undef"
        else:
            cur = "<" + ", ".join(f"{elem_ty} {c}" for c in const_lanes) + ">"
        for k in range(first_dyn, nlanes):
            lr = lanes[k]
            ins_t = dst if k == nlanes - 1 else alloc_tmp()
            out_lines.append(
                f"  {ins_t} = insertelement <{nlanes} x {elem_ty}> {cur}, {elem_ty} {lr}, i32 {k}"
            )
            cur = ins_t

    for l in raw_lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            flush_phi_repacks()
            if single_bb and re.match(r"^1:\s*(;.*)?$", s):
                changed = True
                continue
            out_lines.append(s)
            continue
        if " = phi " not in s:
            flush_phi_repacks()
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
                if op == "fptrunc" and svt == (4, "float") and dvt == (4, "half") and dst not in needs_repack:
                    # MaliScalarizer splits <4 x half> fptrunc outputs into two Valhall 32-bit
                    # packed <2 x half> sub-vectors (lanes 0..1 and lanes 2..3).
                    for base_k in (0, 2):
                        p0 = alloc_tmp()
                        p1 = alloc_tmp()
                        out_lines.append(f"  {p0} = insertelement <2 x half> undef, half {rl[base_k]}, i32 0")
                        out_lines.append(f"  {p1} = insertelement <2 x half> {p0}, half {rl[base_k + 1]}, i32 1")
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

        mcmp = _CMP_RE.match(s)
        if mcmp and mcmp.group(1) in scalarized_defs:
            dst, cmp_op, fmf, pred, op_vty, lhs, rhs = mcmp.groups()
            ovt = _parse_vec_ty(op_vty)
            assert ovt is not None
            nlanes, op_ety = ovt
            ll = get_lanes(lhs.strip(), nlanes, op_ety)
            rl_in = get_lanes(rhs.strip(), nlanes, op_ety)
            rl = []
            for k in range(nlanes):
                t = alloc_tmp()
                out_lines.append(f"  {t} = {cmp_op}{fmf} {pred} {op_ety} {ll[k]}, {rl_in[k]}")
                rl.append(t)
            vec_lanes[dst] = rl
            if dst in needs_repack:
                emit_repack(dst, rl, nlanes, "i1")
            changed = True
            continue

        mcall = _VEC_CALL_RE.match(s)
        if mcall and mcall.group(1) in scalarized_defs:
            dst, fmf, ret_vty, fn_name, args_s = mcall.groups()
            rvt = _parse_vec_ty(ret_vty)
            assert rvt is not None
            nlanes, ret_ety = rvt
            parsed_args = _split_call_args(args_s)
            arg_vts = [_parse_vec_ty(aty) for aty, _ in parsed_args]
            arg_etys = [avt[1] for avt in arg_vts if avt is not None]
            sc_fn = _scalarize_intrinsic_name(fn_name, nlanes, ret_ety, arg_etys)
            assert sc_fn is not None
            arg_lanes = [
                (aety, get_lanes(aval, nlanes, aety))
                for (_, aval), aety in zip(parsed_args, arg_etys)
            ]
            rl = []
            for k in range(nlanes):
                t = alloc_tmp()
                call_args = ", ".join(f"{aety} {al[k]}" for aety, al in arg_lanes)
                out_lines.append(f"  {t} = call{fmf} {ret_ety} {sc_fn}({call_args})")
                rl.append(t)
            vec_lanes[dst] = rl
            if dst in needs_repack:
                emit_repack(dst, rl, nlanes, ret_ety)
            changed = True
            continue

        mphi = _PHI_VEC_RE.match(s)
        if mphi and mphi.group(1) in phi_vec_defs:
            dst = mphi.group(1)
            (nlanes, ety), pairs = phi_vec_defs[dst]
            rl = []
            for k in range(nlanes):
                t = alloc_tmp()
                phi_patches.append((len(out_lines), t, k, ety, pairs))
                out_lines.append("")
                rl.append(t)
            vec_lanes[dst] = rl
            if dst in needs_repack:
                pending_phi_repacks.append((dst, rl, nlanes, ety))
            changed = True
            continue

        out_lines.append(f"  {sub_fwd(s)}")
        ma = re.match(r"^(%\d+)\s*=", s)
        if ma and ma.group(1) in needs_unpack:
            nlanes, elem_ty = needs_unpack[ma.group(1)]
            get_lanes(ma.group(1), nlanes, elem_ty)

    # Backpatch scalarized PHI nodes now that all blocks' vec_lanes are populated
    for line_idx, t_reg, k, ety, pairs in phi_patches:
        inc_parts: list[str] = []
        for pv, pblk in pairs:
            rpv = resolve(pv)
            if rpv in vec_lanes:
                lv = resolve(vec_lanes[rpv][k])
            else:
                cl = _split_vec_const(rpv, len(vec_lanes.get(rpv, [])) or (k + 1), ety)
                if cl is not None and k < len(cl):
                    lv = cl[k]
                else:
                    # Fallback: try matching exact nlanes from any vec_const
                    m_c = _split_vec_const(rpv, max(k + 1, 2), ety)
                    if m_c is None:
                        m_c = _split_vec_const(rpv, 4, ety) or _split_vec_const(rpv, 3, ety)
                    lv = m_c[k] if (m_c is not None and k < len(m_c)) else rpv
            inc_parts.append(f"[ {lv}, {pblk} ]")
        out_lines[line_idx] = f"  {t_reg} = phi {ety} {', '.join(inc_parts)}"

    if changed:
        out_lines = _renumber_function_lines(out_lines)

    new_ir = ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :]
    return new_ir, changed
