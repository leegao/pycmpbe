"""Standard LLVM-IR DCEPass (0x28bdd60), ADCEPass (0x28b1ba0), GVNPass (0x28ce120),
and EarlyCSEPass operating on @__start in Python LLVM-IR text.
"""
from __future__ import annotations

import re
import struct

_DEF_RE = re.compile(r"^\s*(%\d+)\s*=\s*(.+)$")
_REG_USE_RE = re.compile(r"%\d+")
_BLOCK_HDR_RE = re.compile(r"^\d+:\s*(?:;.*)?$")
_BITCAST_RE = re.compile(r"^bitcast\s+(.+?)\s+(%\d+)\s+to\s+(.+)$")
_BITCAST_CONST_RE = re.compile(r"^bitcast\s+(float|i32)\s+([^%\s]+)\s+to\s+(float|i32)$")
_UNCOND_BR_RE = re.compile(r"^br\s+label\s+%(\d+)$")
_COND_BR_RE = re.compile(r"^br\s+i1\s+(%\d+|true|false),\s*label\s+%(\d+),\s*label\s+%(\d+)$")

_PURE_OPCODES = (
    "add ", "sub ", "mul ", "udiv ", "sdiv ", "urem ", "srem ",
    "shl ", "lshr ", "ashr ", "and ", "or ", "xor ",
    "fadd ", "fsub ", "fmul ", "fdiv ", "frem ", "fneg ",
    "trunc ", "zext ", "sext ", "fptrunc ", "fpext ",
    "fptoui ", "fptosi ", "uitofp ", "sitofp ",
    "ptrtoint ", "inttoptr ", "bitcast ", "addrspacecast ",
    "icmp ", "fcmp ", "select ", "getelementptr ",
    "extractelement ", "insertelement ", "shufflevector ",
    "extractvalue ", "insertvalue ", "phi ",
)

_PURE_CALL_PREFIXES = (
    "@llvm.bifrost.get.",
    "@llvm.bifrost.default.uniform.buffer",
    "@llvm.bifrost.ld.uniform.",
    "@llvm.bifrost.ld.var.",
    "@llvm.bifrost.ld.attr.",
    "@llvm.bifrost.ld.sysval.",
    "@llvm.bifrost.ld.push.const.",
    "@llvm.bifrost.ld.shader.arg.",
    "@llvm.bifrost.isnan.",
    "@llvm.bifrost.recip.fast.",
    "@llvm.bifrost.rsqrt.fast.",
    "@llvm.bifrost.log2.fast.",
    "@llvm.bifrost.exp2.fast.",
    "@llvm.bifrost.sitofp.",
    "@llvm.bifrost.uitofp.",
    "@llvm.bifrost.fptosi.",
    "@llvm.bifrost.fptoui.",
    "@llvm.bifrost.fround.",
    "@llvm.bifrost.do.not.pilot.",
    "@llvm.abs.",
    "@llvm.fabs.",
    "@llvm.fma.",
    "@llvm.fmuladd.",
    "@llvm.minnum.",
    "@llvm.maxnum.",
    "@llvm.floor.",
    "@llvm.ceil.",
    "@llvm.trunc.",
    "@llvm.rint.",
    "@llvm.sqrt.",
    "@llvm.sin.",
    "@llvm.cos.",
    "@llvm.exp2.",
    "@llvm.log2.",
    "@llvm.bitreverse.",
    "@llvm.ctpop.",
    "@llvm.ctlz.",
    "@llvm.cttz.",
    "@llvm.fshl.",
    "@llvm.fshr.",
    "@llvm.smin.",
    "@llvm.smax.",
    "@llvm.umin.",
    "@llvm.umax.",
)


def _is_trivially_dead_rhs(rhs: str) -> bool:
    if rhs.startswith(_PURE_OPCODES):
        return True
    # Loads (even !invariant.load) are handled via MemDep (BlockScanLimit=100), not ValueTable.
    if rhs.startswith("call ") or rhs.startswith("tail call "):
        return any(pfx in rhs for pfx in _PURE_CALL_PREFIXES)
    return False


def _replace_ssa_in_lines(lines: list[str], old_reg: str, new_val: str) -> list[str]:
    pat = re.compile(rf"(?<!\w){re.escape(old_reg)}(?!\w)")
    out: list[str] = []
    for line in lines:
        if "=" in line and line.lstrip().startswith(old_reg + " ="):
            out.append(line)
        else:
            out.append(pat.sub(new_val, line))
    return out


def _renumber_function_lines(raw_lines: list[str]) -> list[str]:
    """Two-pass SSA renumbering for single-block or multi-block @__start.

    Supports both `%123` and temporary `%_sc1` names, properly handling
    forward branch targets and PHI incoming block references.
    """
    any_reg_re = re.compile(r"%[a-zA-Z0-9_.]+")
    any_def_re = re.compile(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$")

    mapping: dict[str, str] = {}
    nxt = 1
    for l in raw_lines:
        s = l.strip()
        mh = _BLOCK_HDR_RE.match(s)
        if mh:
            old_lbl = "%" + s.split(":", 1)[0].strip()
            mapping[old_lbl] = f"%{nxt}"
            nxt += 1
            continue
        md = any_def_re.match(s)
        if md:
            mapping[md.group(1)] = f"%{nxt}"
            nxt += 1

    def _sub(m: re.Match[str]) -> str:
        tok = m.group(0)
        return mapping.get(tok, tok)

    out: list[str] = []
    for l in raw_lines:
        s = l.strip()
        mh = _BLOCK_HDR_RE.match(s)
        if mh:
            old_lbl = "%" + s.split(":", 1)[0].strip()
            new_num = mapping.get(old_lbl, old_lbl).lstrip("%")
            if ";" in s:
                _, comment = s.split(";", 1)
                comment = any_reg_re.sub(_sub, comment)
                out.append(f"{new_num}: ;{comment}")
            else:
                out.append(f"{new_num}:")
            continue
        md = any_def_re.match(s)
        if md:
            new_lhs = mapping.get(md.group(1), md.group(1))
            new_rhs = any_reg_re.sub(_sub, md.group(2))
            out.append(f"  {new_lhs} = {new_rhs}")
        else:
            out.append("  " + any_reg_re.sub(_sub, s))
    return out


def run_dce_pass(ir_text: str) -> tuple[str, bool]:
    """Iteratively remove trivially dead side-effect-free instructions (DCEPass 0x28bdd60)."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    changed = False

    while True:
        uses: dict[str, int] = {}
        for l in lines:
            s = l.strip()
            if _BLOCK_HDR_RE.match(s):
                continue
            md = _DEF_RE.match(s)
            rhs = md.group(2) if md else s
            for tok in _REG_USE_RE.findall(rhs):
                uses[tok] = uses.get(tok, 0) + 1

        new_lines: list[str] = []
        removed = False
        for l in lines:
            s = l.strip()
            md = _DEF_RE.match(s)
            if md and uses.get(md.group(1), 0) == 0 and _is_trivially_dead_rhs(md.group(2)):
                removed = True
                changed = True
                continue
            new_lines.append(l)
        lines = new_lines
        if not removed:
            break

    if not changed:
        return ir_text, False

    renumbered = _renumber_function_lines(lines)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True


def run_adce_pass(ir_text: str) -> tuple[str, bool]:
    """Aggressive Dead Code Elimination (ADCEPass 0x28b1ba0) via mark-and-sweep from roots.

    Unlike use-count DCE, mark-and-sweep eliminates dead PHI cycles (e.g. dead bitcasted
    loop-carried accumulators) whose only uses are inside the dead cycle itself.
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    def_rhs: dict[str, str] = {}
    removable: list[bool] = []
    live_regs: set[str] = set()
    worklist: list[str] = []

    for l in lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            removable.append(False)
            continue
        md = _DEF_RE.match(s)
        if md and _is_trivially_dead_rhs(md.group(2)):
            def_rhs[md.group(1)] = md.group(2)
            removable.append(True)
        else:
            removable.append(False)
            rhs = md.group(2) if md else s
            for tok in _REG_USE_RE.findall(rhs):
                if tok not in live_regs:
                    live_regs.add(tok)
                    worklist.append(tok)

    while worklist:
        reg = worklist.pop()
        rhs = def_rhs.get(reg)
        if rhs is None:
            continue
        for tok in _REG_USE_RE.findall(rhs):
            if tok not in live_regs:
                live_regs.add(tok)
                worklist.append(tok)

    new_lines: list[str] = []
    changed = False
    for l, is_rem in zip(lines, removable):
        if is_rem:
            md = _DEF_RE.match(l.strip())
            if md and md.group(1) not in live_regs:
                changed = True
                continue
        new_lines.append(l)

    if not changed:
        return ir_text, False

    renumbered = _renumber_function_lines(new_lines)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True

_BINOP_SIMP_RE = re.compile(
    r"^(add|sub|mul|and|or|xor|shl|lshr|ashr)(?:\s+(?:nuw|nsw|exact))*\s+(i\d+)\s+([^,]+),\s*(.+)$"
)
_SELECT_SIMP_RE = re.compile(
    r"^select\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*i1\s+([^,]+),\s*(\S+)\s+([^,]+),\s*(\S+)\s+(.+)$"
)
_ICMP_SIMP_RE = re.compile(
    r"^icmp\s+(eq|ne|ugt|uge|ult|ule|sgt|sge|slt|sle)\s+(i\d+)\s+([^,]+),\s*(.+)$"
)
_FCMP_SIMP_RE = re.compile(
    r"^fcmp\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*(olt|ole|ogt|oge|oeq|one|ult|ule|ugt|uge|ueq|une)\s+(?:float|half|double)\s+([^,]+),\s*(.+)$"
)
_FP_BINOP_CONST_RE = re.compile(
    r"^(fadd|fsub|fmul)\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*(float)\s+([^%,\s]+),\s*([^%,\s]+)$"
)
_FP_MINMAX_CONST_RE = re.compile(
    r"^call\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*float\s+@llvm\.(maximum|minimum|maxnum|minnum)\.f32\(float\s+([^%,\s]+),\s*float\s+([^%,\s]+)\)$"
)
_FP_FABS_CONST_RE = re.compile(
    r"^call\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*float\s+@llvm\.fabs\.f32\(float\s+([^%,\s]+)\)$"
)
_FP_FMA_CONST_RE = re.compile(
    r"^call\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*float\s+@llvm\.fma\.f32\(float\s+([^%,\s]+),\s*float\s+([^%,\s]+),\s*float\s+([^%,\s]+)\)$"
)
_FP_FNEG_CONST_RE = re.compile(
    r"^fneg\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*(float)\s+([^%,\s]+)$"
)
_INSELT_CONST_RE = re.compile(
    r"^insertelement\s+<(\d+)\s+x\s+([a-z0-9]+)>\s+(undef|zeroinitializer|<[^>]+>),\s*([a-z0-9]+)\s+([^%,\s]+),\s*i(?:32|64)\s+(\d+)$"
)
_ISNAN_CONST_RE = re.compile(
    r"^call\s+i1\s+@llvm\.bifrost\.isnan\.i1\.(?:f32|f16|f64)\((?:float|half|double)\s+([^%][^)]*)\)$"
)


def _simplify_instruction(
    rhs: str,
    bitcast_map: dict[str, tuple[str, str, str]] | None = None,
    xor_not_map: dict[str, tuple[str, str]] | None = None,
    icmp_map: dict[str, tuple[str, str, str, str]] | None = None,
    non_neg: set[str] | None = None,
    fp_non_neg: set[str] | None = None,
    select_const_map: dict[str, tuple[str, str, int, int]] | None = None,
) -> str | None:
    """Fold InstructionSimplify algebraic identities (called inside GVNPass 0x28ce120)."""
    mbc = _BITCAST_RE.match(rhs)
    if mbc:
        src_ty, src_reg, dst_ty = mbc.group(1).strip(), mbc.group(2).strip(), mbc.group(3).strip()
        if src_ty == dst_ty:
            return src_reg
        if bitcast_map is not None and src_reg in bitcast_map:
            orig_ty, orig_reg, mid_ty = bitcast_map[src_reg]
            if orig_ty == dst_ty and mid_ty == src_ty:
                return orig_reg
        return None

    mbcc = _BITCAST_CONST_RE.match(rhs)
    if mbcc:
        src_ty, val_s, dst_ty = mbcc.group(1), mbcc.group(2).strip(), mbcc.group(3)
        if src_ty == dst_ty:
            return val_s
        if src_ty == "float" and dst_ty == "i32":
            if val_s == "0.000000e+00":
                return "0"
            if val_s == "-0.000000e+00":
                return "-2147483648"
            try:
                if val_s.startswith("0x"):
                    bits_f64 = int(val_s, 16)
                    fval = struct.unpack(">d", struct.pack(">Q", bits_f64))[0]
                else:
                    fval = float(val_s)
                u32 = struct.unpack("<I", struct.pack("<f", fval))[0]
                s32 = u32 - 0x100000000 if u32 >= 0x80000000 else u32
                return str(s32)
            except Exception:
                pass
        elif src_ty == "i32" and dst_ty == "float" and val_s == "0":
            return "0.000000e+00"
        return None

    msel = _SELECT_SIMP_RE.match(rhs)
    if msel:
        cond, ty1, v1, ty2, v2 = (
            msel.group(1).strip(),
            msel.group(2).strip(),
            msel.group(3).strip(),
            msel.group(4).strip(),
            msel.group(5).strip(),
        )
        if cond == "true":
            return v1
        if cond == "false":
            return v2
        if ty1 == ty2 and v1 == v2:
            return v1
        if ty1 == "i1" and ty2 == "i1":
            if v1 == "true" and v2 == "false":
                return cond
        if icmp_map is not None and cond in icmp_map:
            pred, ity, ilhs, irhs = icmp_map[cond]
            if ity == ty1 and ty1 == ty2:
                # select (icmp ugt x, 0), x, 0 -> x
                if pred in ("ugt", "ne") and irhs == "0" and v1 == ilhs and v2 == "0":
                    return ilhs
                # select (icmp eq x, 0), 0, x -> x
                if pred == "eq" and irhs == "0" and v1 == "0" and v2 == ilhs:
                    return ilhs
                # select (icmp eq x, C), C, x -> x
                if pred == "eq" and v1 == irhs and v2 == ilhs:
                    return ilhs
                # select (icmp ne x, C), x, C -> x
                if pred == "ne" and v1 == ilhs and v2 == irhs:
                    return ilhs
        return None

    def _parse_f32_lit(tok: str) -> float | None:
        try:
            if tok.startswith("0x"):
                bits_f64 = int(tok, 16)
                return struct.unpack(">d", struct.pack(">Q", bits_f64))[0]
            return float(tok)
        except Exception:
            return None

    def _fmt_f32_lit(val: float) -> str:
        f32 = struct.unpack("<f", struct.pack("<f", val))[0]
        if f32 == 0.0:
            return "-0.000000e+00" if struct.pack("<f", f32) == b"\x00\x00\x00\x80" else "0.000000e+00"
        s = f"{f32:.6e}"
        if struct.unpack("<f", struct.pack("<f", float(s)))[0] == f32:
            return s
        bits_f64 = struct.unpack(">Q", struct.pack(">d", f32))[0]
        return f"0x{bits_f64:016X}"

    mmm_c = _FP_MINMAX_CONST_RE.match(rhs)
    if mmm_c:
        mm_op = mmm_c.group(1)
        av = _parse_f32_lit(mmm_c.group(2).strip())
        bv = _parse_f32_lit(mmm_c.group(3).strip())
        if av is not None and bv is not None:
            return _fmt_f32_lit(max(av, bv) if mm_op in ("maximum", "maxnum") else min(av, bv))

    mfabs_c = _FP_FABS_CONST_RE.match(rhs)
    if mfabs_c:
        av = _parse_f32_lit(mfabs_c.group(1).strip())
        if av is not None:
            return _fmt_f32_lit(abs(av))

    mfma_c = _FP_FMA_CONST_RE.match(rhs)
    if mfma_c:
        av = _parse_f32_lit(mfma_c.group(1).strip())
        bv = _parse_f32_lit(mfma_c.group(2).strip())
        cv = _parse_f32_lit(mfma_c.group(3).strip())
        if av is not None and bv is not None and cv is not None:
            return _fmt_f32_lit(av * bv + cv)

    mfneg = _FP_FNEG_CONST_RE.match(rhs)
    if mfneg:
        v = _parse_f32_lit(mfneg.group(2).strip())
        if v is not None:
            return _fmt_f32_lit(-v)

    mfpb = _FP_BINOP_CONST_RE.match(rhs)
    if mfpb:
        fop, _, a_s, b_s = mfpb.group(1), mfpb.group(2), mfpb.group(3).strip(), mfpb.group(4).strip()
        av, bv = _parse_f32_lit(a_s), _parse_f32_lit(b_s)
        if av is not None and bv is not None:
            if fop == "fadd":
                return _fmt_f32_lit(av + bv)
            if fop == "fsub":
                return _fmt_f32_lit(av - bv)
            if fop == "fmul":
                return _fmt_f32_lit(av * bv)

    mins = _INSELT_CONST_RE.match(rhs)
    if mins:
        n_lanes = int(mins.group(1))
        elem_ty = mins.group(2)
        base_vec = mins.group(3).strip()
        val_ty = mins.group(4)
        val_s = mins.group(5).strip()
        idx = int(mins.group(6))
        if elem_ty == val_ty and 0 <= idx < n_lanes:
            zero_tok = "0.000000e+00" if elem_ty in ("float", "double") else ("0xH0000" if elem_ty == "half" else "0")
            if base_vec == "undef":
                lanes = ["undef"] * n_lanes
            elif base_vec == "zeroinitializer":
                lanes = [zero_tok] * n_lanes
            else:
                inner = base_vec[1:-1].strip()
                lanes = []
                for part in inner.split(","):
                    toks = part.strip().split()
                    lanes.append(toks[-1] if toks else "undef")
            if len(lanes) == n_lanes:
                lanes[idx] = val_s
                if all(v == zero_tok for v in lanes):
                    return "zeroinitializer"
                if all(v == "undef" for v in lanes):
                    return "undef"
                return "<" + ", ".join(f"{elem_ty} {v}" for v in lanes) + ">"

    misnan = _ISNAN_CONST_RE.match(rhs)
    if misnan:
        val_s = misnan.group(1).strip()
        if "nan" not in val_s.lower():
            return "false"

    mic = _ICMP_SIMP_RE.match(rhs)
    if mic:
        pred, ity, ilhs, irhs = mic.group(1), mic.group(2), mic.group(3).strip(), mic.group(4).strip()
        if select_const_map is not None and ilhs in select_const_map and re.match(r"^-?\d+$", irhs):
            scond, sty, sc1, sc2 = select_const_map[ilhs]
            if sty == ity:
                c3 = int(irhs)
                w = int(ity[1:])
                mask = (1 << w) - 1
                def _eval_ic(a: int, b: int) -> bool:
                    ua, ub = a & mask, b & mask
                    return {
                        "eq": ua == ub, "ne": ua != ub,
                        "ugt": ua > ub, "uge": ua >= ub, "ult": ua < ub, "ule": ua <= ub,
                        "sgt": a > b, "sge": a >= b, "slt": a < b, "sle": a <= b,
                    }[pred]
                r1, r2 = _eval_ic(sc1, c3), _eval_ic(sc2, c3)
                if r1 and r2:
                    return "true"
                if (not r1) and (not r2):
                    return "false"
                if r1 and (not r2):
                    return scond
        if non_neg is not None and ilhs in non_neg and re.match(r"^-?\d+$", irhs):
            c = int(irhs)
            if pred == "sge" and c <= 0:
                return "true"
            if pred == "slt" and c <= 0:
                return "false"
        if re.match(r"^-?\d+$", ilhs) and re.match(r"^-?\d+$", irhs):
            a, b = int(ilhs), int(irhs)
            w = int(ity[1:])
            mask = (1 << w) - 1
            ua, ub = a & mask, b & mask
            res_map = {
                "eq": ua == ub, "ne": ua != ub,
                "ugt": ua > ub, "uge": ua >= ub, "ult": ua < ub, "ule": ua <= ub,
                "sgt": a > b, "sge": a >= b, "slt": a < b, "sle": a <= b,
            }
            return "true" if res_map[pred] else "false"
        return None

    mfc = _FCMP_SIMP_RE.match(rhs)
    if mfc:
        fpred, flhs, frhs = mfc.group(1), mfc.group(2).strip(), mfc.group(3).strip()
        av = _parse_f32_lit(flhs) if not flhs.startswith("%") else None
        bv = _parse_f32_lit(frhs) if not frhs.startswith("%") else None
        if av is not None and bv is not None:
            fmap = {
                "olt": av < bv, "ole": av <= bv, "ogt": av > bv, "oge": av >= bv,
                "oeq": av == bv, "one": av != bv,
                "ult": av < bv, "ule": av <= bv, "ugt": av > bv, "uge": av >= bv,
                "ueq": av == bv, "une": av != bv,
            }
            return "true" if fmap[fpred] else "false"
        if fp_non_neg is not None and flhs in fp_non_neg and frhs in ("0.000000e+00", "-0.000000e+00"):
            if fpred == "olt":
                return "false"
        return None

    mb = _BINOP_SIMP_RE.match(rhs)
    if not mb:
        return None
    op, ty, lhs, r = mb.group(1), mb.group(2), mb.group(3).strip(), mb.group(4).strip()
    if op == "mul":
        if lhs == "1":
            return r
        if r == "1":
            return lhs
        if lhs == "0" or r == "0":
            return "0"
    elif op == "add":
        if lhs == "0":
            return r
        if r == "0":
            return lhs
    elif op == "sub":
        if r == "0":
            return lhs
        if lhs == r:
            return "0"
    elif op == "or":
        if lhs in ("0", "false"):
            return r
        if r in ("0", "false"):
            return lhs
        if ty == "i1" and (lhs == "true" or r == "true"):
            return "true"
        if lhs == r:
            return lhs
    elif op == "xor":
        if lhs in ("0", "false"):
            return r
        if r in ("0", "false"):
            return lhs
        if lhs == r:
            return "false" if ty == "i1" else "0"
        if xor_not_map is not None:
            if ty == "i1":
                if r == "true" and lhs in xor_not_map and xor_not_map[lhs][0] == "i1":
                    return xor_not_map[lhs][1]
                if lhs == "true" and r in xor_not_map and xor_not_map[r][0] == "i1":
                    return xor_not_map[r][1]
            else:
                if r == "-1" and lhs in xor_not_map and xor_not_map[lhs][0] == ty:
                    return xor_not_map[lhs][1]
                if lhs == "-1" and r in xor_not_map and xor_not_map[r][0] == ty:
                    return xor_not_map[r][1]
    elif op == "and":
        if lhs in ("0", "false") or r in ("0", "false"):
            return "false" if ty == "i1" else "0"
        if lhs in ("-1", "true"):
            return r
        if r in ("-1", "true"):
            return lhs
        if lhs == r:
            return lhs
    elif op in ("shl", "lshr", "ashr"):
        if r == "0":
            return lhs
    return None


def _compute_dominators(
    block_order: list[str],
    preds: dict[str, list[str]],
) -> dict[str, set[str]]:
    """Compute exact dominator sets for each basic block."""
    if not block_order:
        return {}
    entry = block_order[0]
    all_b = set(block_order)
    dom: dict[str, set[str]] = {entry: {entry}}
    for b in block_order[1:]:
        dom[b] = set(all_b)
    changed = True
    while changed:
        changed = False
        for b in block_order[1:]:
            ps = [p for p in preds.get(b, []) if p in dom]
            if not ps:
                new_d = {b}
            else:
                new_d = set.intersection(*(dom[p] for p in ps)) | {b}
            if new_d != dom[b]:
                dom[b] = new_d
                changed = True
    return dom


def run_gvn_pass(ir_text: str, *, block_scan_limit: Optional[int] = 100, run_pre: bool = True) -> tuple[str, bool]:
    """Dominator-scoped value numbering / CSE, InstructionSimplify, and edge-condition
    propagation into PHI nodes (GVNPass 0x28ce120).
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    # Split into basic blocks preserving original block headers
    blocks: list[tuple[str, str | None, list[str]]] = []
    cur_lbl = "0"
    cur_hdr: str | None = None
    cur_insns: list[str] = []
    for l in raw_lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            if cur_insns or blocks or cur_hdr is not None:
                blocks.append((cur_lbl, cur_hdr, cur_insns))
            cur_lbl = s.split(":", 1)[0].strip()
            cur_hdr = s
            cur_insns = []
        else:
            cur_insns.append(s)
    blocks.append((cur_lbl, cur_hdr, cur_insns))

    block_order = [lbl for lbl, _, _ in blocks]
    preds: dict[str, list[str]] = {lbl: [] for lbl in block_order}
    # (pred_lbl, succ_lbl) -> (cond_reg, "true"|"false")
    edge_conds: dict[tuple[str, str], tuple[str, str]] = {}
    def _build_cfg_and_dom() -> tuple[dict[str, list[str]], dict[tuple[str, str], tuple[str, str]], dict[str, set[str]]]:
        b_order = [lbl for lbl, _, _ in blocks]
        p_map: dict[str, list[str]] = {lbl: [] for lbl in b_order}
        e_conds: dict[tuple[str, str], tuple[str, str]] = {}
        for lbl, _, insns in blocks:
            if not insns:
                continue
            term = insns[-1]
            mu = _UNCOND_BR_RE.match(term)
            if mu:
                t = mu.group(1)
                if t in p_map and lbl not in p_map[t]:
                    p_map[t].append(lbl)
                continue
            mc = _COND_BR_RE.match(term)
            if mc:
                cond_reg, t_lbl, f_lbl = mc.group(1), mc.group(2), mc.group(3)
                if t_lbl in p_map and lbl not in p_map[t_lbl]:
                    p_map[t_lbl].append(lbl)
                if f_lbl in p_map and lbl not in p_map[f_lbl]:
                    p_map[f_lbl].append(lbl)
                if t_lbl != f_lbl and cond_reg.startswith("%"):
                    e_conds[(lbl, t_lbl)] = (cond_reg, "true")
                    e_conds[(lbl, f_lbl)] = (cond_reg, "false")
                continue
            if term == "]" or any(ins.startswith("switch ") for ins in insns):
                in_sw = False
                for ins in insns:
                    if ins.startswith("switch "):
                        in_sw = True
                    if in_sw:
                        for tm in re.finditer(r"label\s+%(\d+)", ins):
                            t = tm.group(1)
                            if t in p_map and lbl not in p_map[t]:
                                p_map[t].append(lbl)
        return p_map, e_conds, _compute_dominators(b_order, p_map)

    preds, edge_conds, dom = _build_cfg_and_dom()

    changed = False

    def _propagate_equalities() -> bool:
        nonlocal preds, edge_conds, dom
        preds, edge_conds, dom = _build_cfg_and_dom()
        b_order = [lbl for lbl, _, _ in blocks]
        icmp_eq_defs: dict[str, tuple[str, str, str]] = {}
        bool_op_defs: dict[str, tuple[str, str, str]] = {}
        for _, _, insns in blocks:
            for ins in insns:
                md = _DEF_RE.match(ins)
                if not md:
                    continue
                d_reg, d_rhs = md.group(1), md.group(2).strip()
                mic = _ICMP_SIMP_RE.match(d_rhs)
                if mic and mic.group(1) in ("eq", "ne") and mic.group(3).strip().startswith("%") and re.match(r"^-?\d+$", mic.group(4).strip()):
                    icmp_eq_defs[d_reg] = (mic.group(1), mic.group(3).strip(), mic.group(4).strip())
                    continue
                mb = re.match(r"^(or|and|xor)\s+i1\s+([^,]+),\s*(.+)$", d_rhs)
                if mb:
                    bool_op_defs[d_reg] = (mb.group(1), mb.group(2).strip(), mb.group(3).strip())

        def _expand_bool_facts(root_reg: str, root_val: str) -> list[tuple[str, str]]:
            out: list[tuple[str, str]] = []
            wl = [(root_reg, root_val)]
            seen = set()
            while wl:
                r, v = wl.pop()
                if (r, v) in seen or not r.startswith("%"):
                    continue
                seen.add((r, v))
                out.append((r, v))
                if r in icmp_eq_defs:
                    ipred, x_reg, c_str = icmp_eq_defs[r]
                    if (ipred == "eq" and v == "true") or (ipred == "ne" and v == "false"):
                        out.append((x_reg, c_str))
                if r in bool_op_defs:
                    bop, ba, bb = bool_op_defs[r]
                    if bop == "or" and v == "false":
                        wl.append((ba, "false"))
                        wl.append((bb, "false"))
                    elif bop == "and" and v == "true":
                        wl.append((ba, "true"))
                        wl.append((bb, "true"))

            return out

        block_eq_facts: dict[str, list[tuple[str, str]]] = {lbl: [] for lbl in b_order}
        for (p_lbl, s_lbl), (cond_reg, const_val) in edge_conds.items():
            if len(preds.get(s_lbl, [])) == 1:
                facts = _expand_bool_facts(cond_reg, const_val)
                if facts:
                    for b_lbl in b_order:
                        if s_lbl in dom.get(b_lbl, set()):
                            block_eq_facts[b_lbl].extend(facts)

        local_changed = False
        bool_repls: dict[str, str] = {}
        for b_idx, (lbl, hdr, insns) in enumerate(blocks):
            new_insns: list[str] = []
            for ins in insns:
                if "= phi " in ins:
                    updated = ins
                    for (p_lbl, s_lbl), (cond_reg, const_val) in edge_conds.items():
                        if s_lbl != lbl:
                            continue
                        for x_reg, c_str in _expand_bool_facts(cond_reg, const_val):
                            pat = re.compile(rf"\[\s*{re.escape(x_reg)}\s*,\s*%{re.escape(p_lbl)}\s*\]")
                            if pat.search(updated):
                                updated = pat.sub(f"[ {c_str}, %{p_lbl} ]", updated)
                                local_changed = True
                    for p_lbl in preds.get(lbl, []):
                        for x_reg, c_str in block_eq_facts.get(p_lbl, ()):
                            pat = re.compile(rf"\[\s*{re.escape(x_reg)}\s*,\s*%{re.escape(p_lbl)}\s*\]")
                            if pat.search(updated):
                                updated = pat.sub(f"[ {c_str}, %{p_lbl} ]", updated)
                                local_changed = True
                    new_insns.append(updated)
                else:
                    updated = ins
                    eq_facts_here = [f for f in block_eq_facts.get(lbl, ()) if f[1] not in ("true", "false")]
                    bool_facts_here = [f for f in block_eq_facts.get(lbl, ()) if f[1] in ("true", "false")]
                    if eq_facts_here or bool_facts_here:
                        md_i = _DEF_RE.match(updated)
                        if md_i:
                            lhs_i, rhs_i = md_i.group(1), md_i.group(2)
                            for x_reg, c_str in eq_facts_here:
                                if x_reg in rhs_i:
                                    nr = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(x_reg)}(?![A-Za-z0-9_])", c_str, rhs_i)
                                    if nr != rhs_i:
                                        rhs_i = nr
                                        local_changed = True
                            if bool_facts_here and rhs_i.lstrip().startswith(("or i1 ", "and i1 ", "xor i1 ", "select i1 ")):
                                for x_reg, c_str in bool_facts_here:
                                    if x_reg in rhs_i:
                                        nr = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(x_reg)}(?![A-Za-z0-9_])", c_str, rhs_i)
                                        if nr != rhs_i:
                                            rhs_i = nr
                                            local_changed = True
                            # Fold simplified boolean & select identities immediately
                            _mbf = re.match(r"^(or|and)\s+i1\s+([^,]+),\s*(.+)$", rhs_i.strip())
                            _rep_bool: Optional[str] = None
                            if _mbf:
                                _bo, _ba, _bb = _mbf.group(1), _mbf.group(2).strip(), _mbf.group(3).strip()
                                if _bo == "or":
                                    if _ba == "false": _rep_bool = _bb
                                    elif _bb == "false": _rep_bool = _ba
                                    elif _ba == "true" or _bb == "true": _rep_bool = "true"
                                elif _bo == "and":
                                    if _ba == "true": _rep_bool = _bb
                                    elif _bb == "true": _rep_bool = _ba
                                    elif _ba == "false" or _bb == "false": _rep_bool = "false"
                            else:
                                _msel_b = re.match(r"^select\s+i1\s+(true|false),\s*\S+\s+([^,]+),\s*\S+\s+(.+)$", rhs_i.strip())
                                if _msel_b:
                                    _rep_bool = _msel_b.group(2).strip() if _msel_b.group(1) == "true" else _msel_b.group(3).strip()
                            if _rep_bool is not None:
                                bool_repls[lhs_i] = _rep_bool
                                local_changed = True
                                continue
                            updated = f"{lhs_i} = {rhs_i}"
                    new_insns.append(updated)
            blocks[b_idx] = (lbl, hdr, new_insns)
        if bool_repls:
            for bi_r, (bl_r, bh_r, bins_r) in enumerate(blocks):
                nins_r = []
                for ln_r in bins_r:
                    for old_r, new_r in bool_repls.items():
                        if old_r in ln_r:
                            ln_r = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old_r)}(?![A-Za-z0-9_])", new_r, ln_r)
                    nins_r.append(ln_r)
                blocks[bi_r] = (bl_r, bh_r, nins_r)
        return local_changed

    # Upstream GVN::processBlock simplifies instructions before terminator propagateEquality.

    # Step 2: Dominator-scoped InstructionSimplify + GVN/CSE
    # Track per-block defined pure expressions so any dominated block can reuse them.
    block_exprs: dict[str, dict[str, str]] = {lbl: {} for lbl in block_order}
    bitcast_map: dict[str, tuple[str, str, str]] = {}
    xor_not_map: dict[str, tuple[str, str]] = {}
    icmp_map: dict[str, tuple[str, str, str, str]] = {}
    non_neg: set[str] = set()
    fp_non_neg: set[str] = set()
    select_const_map: dict[str, tuple[str, str, int, int]] = {}

    def lookup_dom_expr(cur_b: str, rhs: str) -> str | None:
        # Check current block first, then dominators in block order
        if rhs in block_exprs[cur_b]:
            return block_exprs[cur_b][rhs]
        for db in block_order:
            if db != cur_b and db in dom[cur_b] and rhs in block_exprs[db]:
                return block_exprs[db][rhs]
        return None

    def replace_all(old_reg: str, new_val: str) -> None:
        pat = re.compile(rf"(?<!\w){re.escape(old_reg)}(?!\w)")
        for idx, (bl, bh, bi) in enumerate(blocks):
            blocks[idx] = (
                bl,
                bh,
                [
                    x if ("=" in x and x.lstrip().startswith(old_reg + " =")) else pat.sub(new_val, x)
                    for x in bi
                ],
            )

    _MEM_LOAD_RE = re.compile(
        r"^load\s+(i32|float|i16|half|i64|<[^>]+>),\s*(?:i32|float|i16|half|i64|<[^>]+>)\s+addrspace\((\d+)\)\*\s+(.+?),\s*align\s+\d+(?:,\s*!.*)?$"
    )
    _MEM_STORE_RE = re.compile(
        r"^store\s+(i32|float|i16|half|i64|<[^>]+>)\s+([^,]+),\s*(?:i32|float|i16|half|i64|<[^>]+>)\s+addrspace\((\d+)\)\*\s+(.+?),\s*align\s+\d+(?:,\s*!.*)?$"
    )
    _AS3_CONST_PTR_RE = re.compile(
        r"^bitcast\s*\((?:i8\s+addrspace\(3\)\*\s+getelementptr\s+inbounds\s*\([^,]+,\s*[^,]+\s+(@[\w.]+),\s*i32\s+0,\s*i64\s+(\d+)\)|\[\d+\s+x\s+i8\]\s+addrspace\(3\)\*\s+(@[\w.]+))\s+to\s+(?:i32|float)\s+addrspace\(3\)\*\)$"
    )

    def _canonical_mem_key(aspace: str, ptr_s: str) -> tuple[str, str]:
        p = ptr_s.strip()
        if aspace == "3":
            mc = _AS3_CONST_PTR_RE.match(p)
            if mc:
                if mc.group(1):
                    return ("3_const", f"{mc.group(1)}:{mc.group(2)}")
                return ("3_const", f"{mc.group(3)}:0")
        return (aspace, p)

    _ALIAS_SCOPE_RE = re.compile(r"!alias\.scope\s+(!\d+)")
    _PTR_ORIGIN_BC_RE = re.compile(r"^bitcast\s+[^\s]+\s+addrspace\(1\)\*\s+(%\d+)\s+to\s+")
    _PTR_ORIGIN_GEP_RE = re.compile(r"^getelementptr\s+(?:inbounds\s+)?i8,\s*i8\s+addrspace\(1\)\*\s+(%\d+),\s*i64\s+(-?\d+)$")

    def _build_as1_ptr_origins() -> dict[str, tuple[str, Optional[int]]]:
        """Resolve addrspace(1) pointer SSA regs to (root_base_reg, const_byte_offset_or_None)."""
        raw_def: dict[str, str] = {}
        for _, _, _bins in blocks:
            for _ins in _bins:
                _md = _DEF_RE.match(_ins)
                if _md:
                    raw_def[_md.group(1)] = _md.group(2).strip()
        memo: dict[str, tuple[str, Optional[int]]] = {}
        def _resolve(r: str, depth: int = 0) -> tuple[str, Optional[int]]:
            if r in memo:
                return memo[r]
            if depth > 12 or r not in raw_def:
                return (r, 0)
            rhs_r = raw_def[r]
            mbc = _PTR_ORIGIN_BC_RE.match(rhs_r)
            if mbc:
                res = _resolve(mbc.group(1), depth + 1)
                memo[r] = res
                return res
            mg = _PTR_ORIGIN_GEP_RE.match(rhs_r)
            if mg:
                base_r, base_off = _resolve(mg.group(1), depth + 1)
                off_val = None if base_off is None else base_off + int(mg.group(2))
                res = (base_r, off_val)
                memo[r] = res
                return res
            if rhs_r.startswith("getelementptr "):
                m_any = re.search(r"addrspace\(1\)\*\s+(%\d+)", rhs_r)
                if m_any:
                    base_r, _ = _resolve(m_any.group(1), depth + 1)
                    res = (base_r, None)
                    memo[r] = res
                    return res
            memo[r] = (r, 0)
            return (r, 0)
        for r in raw_def:
            if "addrspace(1)*" in raw_def[r]:
                _resolve(r)
        return memo

    as1_ptr_origins: dict[str, tuple[str, Optional[int]]] = {}

    def _is_clobber_for(ins: str, aspace: str, ptr_key: tuple[str, str], load_scope: Optional[str] = None) -> bool:
        s_in = ins.strip()
        if any(k in s_in for k in ("@llvm.bifrost.barrier", "@llvm.bifrost.mem.barrier", "atomicrmw", "cmpxchg")):
            return True
        ms = _MEM_STORE_RE.match(s_in)
        if ms:
            s_as = ms.group(3)
            if s_as != aspace:
                return False
            if ptr_key[0] == "3_const":
                sk = _canonical_mem_key(s_as, ms.group(4))
                if sk[0] == "3_const":
                    return sk == ptr_key
            if load_scope is not None:
                ms_sc = _ALIAS_SCOPE_RE.search(s_in)
                if ms_sc and ms_sc.group(1) != load_scope and "!noalias " in s_in:
                    return False
            if aspace == "1":
                l_orig = as1_ptr_origins.get(ptr_key[1])
                s_orig = as1_ptr_origins.get(ms.group(4).strip())
                if l_orig is not None and s_orig is not None:
                    # Distinct ld.uniform.p1i8 buffer descriptors or distinct 4-byte offsets do not alias
                    if l_orig[0] != s_orig[0]:
                        return False
                    if l_orig[1] is not None and s_orig[1] is not None and abs(l_orig[1] - s_orig[1]) >= 4:
                        return False
            return True
        if s_in.startswith("store "):
            return f"addrspace({aspace})*" in s_in
        if "@llvm.bifrost.st." in s_in and aspace == "1":
            return True
        return False

    def _path_has_clobber(src_lbl: str, src_idx: int, dst_lbl: str, dst_idx: int, aspace: str, ptr_key: tuple[str, str], load_scope: Optional[str] = None) -> bool:
        by_l = {blocks[k][0]: k for k in range(len(blocks))}
        si = by_l[src_lbl]
        di = by_l[dst_lbl]
        if src_lbl == dst_lbl:
            return any(_is_clobber_for(blocks[si][2][k], aspace, ptr_key, load_scope) for k in range(src_idx + 1, dst_idx))
        if any(_is_clobber_for(ins, aspace, ptr_key, load_scope) for ins in blocks[si][2][src_idx + 1 :]):
            return True
        if any(_is_clobber_for(ins, aspace, ptr_key, load_scope) for ins in blocks[di][2][:dst_idx]):
            return True
        visited: set[str] = {src_lbl}
        stack = [p for p in preds.get(dst_lbl, []) if p not in visited]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            ci = by_l.get(cur)
            if ci is not None and any(_is_clobber_for(ins, aspace, ptr_key, load_scope) for ins in blocks[ci][2]):
                return True
            for pr in preds.get(cur, []):
                if pr not in visited:
                    stack.append(pr)
        return False

    gvn_bc_counter = [950000]

    # Fixed-point loop (mirrors GVNPass::runImpl `while (ShouldContinue)`)
    for _gvn_iter in range(6):
        iter_changed = False
        block_exprs = {lbl: {} for lbl in block_order}
        as1_ptr_origins.clear()
        as1_ptr_origins.update(_build_as1_ptr_origins())
        block_stores: dict[str, dict[tuple[str, str], tuple[int, str, str]]] = {lbl: {} for lbl in block_order}
        block_loads: dict[str, dict[tuple[tuple[str, str], str], tuple[int, str]]] = {lbl: {} for lbl in block_order}
        bitcast_map.clear()
        xor_not_map.clear()
        icmp_map.clear()
        non_neg.clear()
        fp_non_neg.clear()
        select_const_map.clear()
        ext_i1_map: dict[str, str] = {}
        phi_in_map: dict[str, list[str]] = {}
        for _, _, _bins in blocks:
            for _ins in _bins:
                _md = _DEF_RE.match(_ins)
                if _md:
                    _me1 = re.match(r"^(?:s|z)ext\s+i1\s+(%\d+)\s+to\s+i\d+$", _md.group(2).strip())
                    if _me1:
                        ext_i1_map[_md.group(1)] = _me1.group(1)
        for b_idx in range(len(blocks)):
            lbl = blocks[b_idx][0]
            i = 0
            while i < len(blocks[b_idx][2]):
                s = blocks[b_idx][2][i]
                md = _DEF_RE.match(s)
                if md:
                    reg, rhs = md.group(1), md.group(2).strip()
                    if rhs.startswith("phi "):
                        phi_vals = [v.strip() for v in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%\d+\s*\]", rhs)]
                        non_self = [v for v in phi_vals if v != reg and v != "undef"]
                        if non_self and all(v == non_self[0] for v in non_self):
                            replace_all(reg, non_self[0])
                            blocks[b_idx][2].pop(i)
                            changed = True
                            iter_changed = True
                            continue
                        prev_phi = block_exprs[lbl].get(rhs)
                        if prev_phi is not None:
                            replace_all(reg, prev_phi)
                            blocks[b_idx][2].pop(i)
                            changed = True
                            iter_changed = True
                            continue
                        phi_in_map[reg] = phi_vals
                        block_exprs[lbl][rhs] = reg
                        i += 1
                        continue

                    simp = _simplify_instruction(rhs, bitcast_map, xor_not_map, icmp_map, non_neg, fp_non_neg, select_const_map)
                    if simp is None and rhs.startswith("icmp ne "):
                        m_ic0 = re.match(r"^icmp\s+ne\s+i\d+\s+(%\d+),\s*0$", rhs)
                        if m_ic0:
                            op0 = m_ic0.group(1)
                            if op0 in ext_i1_map:
                                simp = ext_i1_map[op0]
                            elif op0 in phi_in_map:
                                pvs = phi_in_map[op0]
                                mapped = [ext_i1_map.get(v) for v in pvs]
                                if mapped and all(x is not None and x == mapped[0] for x in mapped):
                                    simp = mapped[0]
                    if simp is not None:
                        replace_all(reg, simp)
                        blocks[b_idx][2].pop(i)
                        changed = True
                        iter_changed = True
                        continue
                    ml = _MEM_LOAD_RE.match(rhs)
                    if ml:
                        l_ty, l_as, l_ptr = ml.group(1), ml.group(2), ml.group(3).strip()
                        is_inv = "!invariant.load" in rhs
                        if l_as in ("1", "3"):
                            l_key = _canonical_mem_key(l_as, l_ptr)
                            fwd_val: Optional[str] = None
                            if not is_inv:
                                best_store: Optional[tuple[str, int, str, str]] = None
                                for d_lbl in sorted(dom[lbl], key=lambda b: len(dom[b]), reverse=True):
                                    st_rec = block_stores.get(d_lbl, {}).get(l_key)
                                    if st_rec is not None:
                                        s_idx, s_ty, s_val = st_rec
                                        if not _path_has_clobber(d_lbl, s_idx, lbl, i, l_as, l_key):
                                            best_store = (d_lbl, s_idx, s_ty, s_val)
                                            break
                                if best_store is not None:
                                    s_lbl, s_idx, s_ty, s_val = best_store
                                    if s_ty == l_ty:
                                        fwd_val = s_val
                                    elif (s_ty, l_ty) in (("float", "i32"), ("i32", "float")) and l_key[0] == "3_const":
                                        bc_reg = f"%{gvn_bc_counter[0]}"
                                        gvn_bc_counter[0] += 1
                                        s_bi = next(k for k in range(len(blocks)) if blocks[k][0] == s_lbl)
                                        blocks[s_bi][2].insert(len(blocks[s_bi][2]) - 1, f"{bc_reg} = bitcast {s_ty} {s_val} to {l_ty}")
                                        bitcast_map[bc_reg] = (s_ty, s_val, l_ty)
                                        fwd_val = bc_reg
                            if fwd_val is None:
                                _lsc_m = _ALIAS_SCOPE_RE.search(rhs)
                                _lsc = _lsc_m.group(1) if _lsc_m else None
                                by_l_cur = {blocks[k][0]: k for k in range(len(blocks))}
                                for d_lbl in sorted(dom[lbl], key=lambda b: len(dom[b]), reverse=True):
                                    ld_rec = block_loads.get(d_lbl, {}).get((l_key, l_ty))
                                    if ld_rec is not None:
                                        d_idx, d_reg = ld_rec
                                        # Mirror LLVM MemoryDependenceAnalysis BlockScanLimit = 100
                                        # (EarlyCSE uses a dominator-scoped hash table with no scan limit)
                                        if block_scan_limit is not None:
                                            if d_lbl == lbl:
                                                if i - d_idx > block_scan_limit:
                                                    continue
                                            else:
                                                if len(blocks[by_l_cur[d_lbl]][2]) - d_idx > block_scan_limit:
                                                    continue
                                        if is_inv or not _path_has_clobber(d_lbl, d_idx, lbl, i, l_as, l_key, _lsc):
                                            fwd_val = d_reg
                                            break
                            if fwd_val is not None:
                                replace_all(reg, fwd_val)
                                blocks[b_idx][2].pop(i)
                                changed = True
                                iter_changed = True
                                continue
                            block_loads[lbl][(l_key, l_ty)] = (i, reg)
                    mbc = _BITCAST_RE.match(rhs)
                    if mbc:
                        bitcast_map[reg] = (mbc.group(1).strip(), mbc.group(2).strip(), mbc.group(3).strip())
                    else:
                        mb_x = _BINOP_SIMP_RE.match(rhs)
                        if mb_x and mb_x.group(1) == "xor":
                            xty, xlhs, xrhs = mb_x.group(2), mb_x.group(3).strip(), mb_x.group(4).strip()
                            if xty == "i1":
                                if xrhs == "true" and xlhs.startswith("%"):
                                    xor_not_map[reg] = ("i1", xlhs)
                                elif xlhs == "true" and xrhs.startswith("%"):
                                    xor_not_map[reg] = ("i1", xrhs)
                            else:
                                if xrhs == "-1" and xlhs.startswith("%"):
                                    xor_not_map[reg] = (xty, xlhs)
                                elif xlhs == "-1" and xrhs.startswith("%"):
                                    xor_not_map[reg] = (xty, xrhs)
                        if mb_x:
                            xop, xty, xlhs, xrhs = mb_x.group(1), mb_x.group(2), mb_x.group(3).strip(), mb_x.group(4).strip()
                            w = int(xty[1:])
                            sign_bit = 1 << (w - 1)
                            if xop == "and":
                                if re.match(r"^-?\d+$", xrhs) and (int(xrhs) & sign_bit) == 0:
                                    non_neg.add(reg)
                                elif re.match(r"^-?\d+$", xlhs) and (int(xlhs) & sign_bit) == 0:
                                    non_neg.add(reg)
                            elif xop == "lshr" and re.match(r"^\d+$", xrhs) and int(xrhs) >= 1:
                                non_neg.add(reg)
                        m_e1 = re.match(r"^(?:s|z)ext\s+i1\s+(%\d+)\s+to\s+i\d+$", rhs)
                        if m_e1:
                            ext_i1_map[reg] = m_e1.group(1)
                        if re.match(r"^zext\s+i(\d+)\s+\S+\s+to\s+i(\d+)$", rhs):
                            mz = re.match(r"^zext\s+i(\d+)\s+\S+\s+to\s+i(\d+)$", rhs)
                            if int(mz.group(1)) < int(mz.group(2)):
                                non_neg.add(reg)
                        if any(k in rhs for k in ("@llvm.abs.", "@llvm.ctlz.", "@llvm.cttz.", "@llvm.ctpop.")):
                            non_neg.add(reg)
                        if "@llvm.fabs." in rhs:
                            fp_non_neg.add(reg)
                        elif "@llvm.maxnum." in rhs:
                            mmx = re.search(r"@llvm\.maxnum\.[^(]+\((?:float|half|double)\s+([^,]+),\s*(?:float|half|double)\s+([^)]+)\)", rhs)
                            if mmx:
                                a_s, b_s = mmx.group(1).strip(), mmx.group(2).strip()
                                def _is_f_nonneg(tok: str) -> bool:
                                    if tok in fp_non_neg:
                                        return True
                                    try:
                                        return float(tok) >= 0.0
                                    except ValueError:
                                        return False
                                if _is_f_nonneg(a_s) or _is_f_nonneg(b_s):
                                    fp_non_neg.add(reg)
                        elif "@llvm.minnum." in rhs:
                            mmn = re.search(r"@llvm\.minnum\.[^(]+\((?:float|half|double)\s+([^,]+),\s*(?:float|half|double)\s+([^)]+)\)", rhs)
                            if mmn:
                                a_s, b_s = mmn.group(1).strip(), mmn.group(2).strip()
                                def _is_f_nonneg2(tok: str) -> bool:
                                    if tok in fp_non_neg:
                                        return True
                                    try:
                                        return float(tok) >= 0.0
                                    except ValueError:
                                        return False
                                if _is_f_nonneg2(a_s) and _is_f_nonneg2(b_s):
                                    fp_non_neg.add(reg)
                        msel_c = _SELECT_SIMP_RE.match(rhs)
                        if msel_c:
                            sc, st1, sv1, st2, sv2 = (
                                msel_c.group(1).strip(),
                                msel_c.group(2).strip(),
                                msel_c.group(3).strip(),
                                msel_c.group(4).strip(),
                                msel_c.group(5).strip(),
                            )
                            if st1 == st2 and st1.startswith("i") and re.match(r"^-?\d+$", sv1) and re.match(r"^-?\d+$", sv2):
                                select_const_map[reg] = (sc, st1, int(sv1), int(sv2))
                        mic = _ICMP_SIMP_RE.match(rhs)
                        if mic:
                            icmp_map[reg] = (
                                mic.group(1),
                                mic.group(2),
                                mic.group(3).strip(),
                                mic.group(4).strip(),
                            )
                    if _is_trivially_dead_rhs(rhs):
                        expr_key = re.sub(r"(?:,\s*!(?:invariant\.load|alias\.scope|noalias|tbaa)\s+!\d+)+$", "", rhs) if rhs.startswith("load ") else rhs
                        # Mirror LLVM GVNPass::ValueTable::createExpr operand canonicalization for commutative binops
                        _m_comm = re.match(
                            r"^((?:add|mul|and|or|xor|fadd|fmul)(?:\s+(?:nuw|nsw|nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+\S+\s+)([^,]+),\s*(.+)$",
                            expr_key,
                        )
                        if _m_comm:
                            _op1, _op2 = _m_comm.group(2).strip(), _m_comm.group(3).strip()
                            if _op1 > _op2:
                                expr_key = f"{_m_comm.group(1)}{_op2}, {_op1}"
                        # Mirror LLVM GVN::ValueTable::createExpr: select FMF is not part of the VN key
                        # (intersected on leader via andIRFlags when CSE replaces a duplicate).
                        _sel_fmf_m = re.match(
                            r"^select\s+((?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)+)(i1\s+.+)$",
                            expr_key,
                        )
                        if _sel_fmf_m:
                            expr_key = "select " + _sel_fmf_m.group(2)
                        prev = lookup_dom_expr(lbl, expr_key)
                        if prev is not None:
                            # andIRFlags: intersect fast-math flags on leader if select
                            if rhs.startswith("select "):
                                _cur_flags = set(_sel_fmf_m.group(1).split()) if _sel_fmf_m else set()
                                for _bi_p, (_bl_p, _bh_p, _bins_p) in enumerate(blocks):
                                    for _ii_p, _ins_p in enumerate(_bins_p):
                                        if _ins_p.lstrip().startswith(prev + " = select "):
                                            _pm = re.match(
                                                r"^(\s*%\d+\s*=\s*select\s+)((?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*)(i1\s+.+)$",
                                                _ins_p,
                                            )
                                            if _pm and _pm.group(2):
                                                _pflags = [fl for fl in _pm.group(2).split() if fl in _cur_flags]
                                                _fstr = (" ".join(_pflags) + " ") if _pflags else ""
                                                _bins_p[_ii_p] = f"{_pm.group(1)}{_fstr}{_pm.group(3)}"
                                            break
                            replace_all(reg, prev)
                            blocks[b_idx][2].pop(i)
                            changed = True
                            iter_changed = True
                            continue
                        block_exprs[lbl][expr_key] = reg
                else:
                    ms = _MEM_STORE_RE.match(s.strip())
                    if ms:
                        s_ty, s_val, s_as, s_ptr = ms.group(1), ms.group(2).strip(), ms.group(3), ms.group(4).strip()
                        if s_as in ("1", "3"):
                            s_key = _canonical_mem_key(s_as, s_ptr)
                            block_stores[lbl][s_key] = (i, s_ty, s_val)
                i += 1

        if not iter_changed:
            break

    # Step 3: Split dead critical edges created by constant-folded conditional branches
    # (mirrors GVNPass::splitCriticalEdges / processBlock on `br i1 true/false, label %T, label %F`
    # when the dead successor has multiple predecessors).
    const_br_re = re.compile(r"^br\s+i1\s+(true|false),\s*label\s+%(\d+),\s*label\s+%(\d+)$")
    split_counter = 900000
    # Rebuild current predecessor counts
    cur_preds: dict[str, list[str]] = {bl: [] for bl, _, _ in blocks}
    for bl, _, bi in blocks:
        if not bi:
            continue
        term = bi[-1].strip()
        mu = _UNCOND_BR_RE.match(term)
        if mu and mu.group(1) in cur_preds and bl not in cur_preds[mu.group(1)]:
            cur_preds[mu.group(1)].append(bl)
        mc = _COND_BR_RE.match(term)
        if mc:
            for tgt in (mc.group(2), mc.group(3)):
                if tgt in cur_preds and bl not in cur_preds[tgt]:
                    cur_preds[tgt].append(bl)
        mcb = const_br_re.match(term)
        if mcb:
            for tgt in (mcb.group(2), mcb.group(3)):
                if tgt in cur_preds and bl not in cur_preds[tgt]:
                    cur_preds[tgt].append(bl)

    b_i = 0
    while b_i < len(blocks):
        bl, bh, bi = blocks[b_i]
        if bi:
            mcb = const_br_re.match(bi[-1].strip())
            if mcb:
                cval, t_lbl, f_lbl = mcb.group(1), mcb.group(2), mcb.group(3)
                dead_lbl = f_lbl if cval == "true" else t_lbl
                if t_lbl != f_lbl and len(cur_preds.get(dead_lbl, [])) > 1:
                    # Find dead_lbl block index
                    dead_idx = next((idx for idx, b in enumerate(blocks) if b[0] == dead_lbl), None)
                    if dead_idx is not None:
                        split_lbl = str(split_counter)
                        split_counter += 1
                        # Update branch in bl to target split_lbl on dead arm
                        if cval == "true":
                            bi[-1] = f"br i1 true, label %{t_lbl}, label %{split_lbl}"
                        else:
                            bi[-1] = f"br i1 false, label %{split_lbl}, label %{f_lbl}"
                        # Update dead_lbl header preds (move split_lbl to front, matching LLVM SplitCriticalEdge)
                        d_lbl, d_hdr, d_insns = blocks[dead_idx]
                        if d_hdr:
                            mp = re.search(r";\s*preds\s*=\s*(.+)$", d_hdr)
                            if mp:
                                old_ps = [p.strip() for p in mp.group(1).split(",") if p.strip()]
                                new_ps = [f"%{split_lbl}"] + [p for p in old_ps if p != f"%{bl}"]
                                d_hdr = re.sub(r";\s*preds\s*=\s*.+$", "; preds = " + ", ".join(new_ps), d_hdr)
                        # Replace incoming PHI values from %bl with [ poison, %split_lbl ]
                        pat_inc = re.compile(rf"\[\s*[^,\]]+?\s*,\s*%{re.escape(bl)}\s*\]")
                        new_d_insns = []
                        for ins in d_insns:
                            if "= phi " in ins:
                                new_d_insns.append(pat_inc.sub(f"[ poison, %{split_lbl} ]", ins))
                            else:
                                new_d_insns.append(ins)
                        blocks[dead_idx] = (d_lbl, d_hdr, new_d_insns)
                        # Insert split block right before dead_lbl
                        split_block = (split_lbl, f"{split_lbl}:                                              ; preds = %{bl}", [f"br label %{dead_lbl}"])
                        blocks.insert(dead_idx, split_block)
                        if dead_idx <= b_i:
                            b_i += 1
                        changed = True
        b_i += 1

    while _propagate_equalities():
        changed = True
    if changed:
        # Post-split duplicate-PHI & dominated-expr CSE (matches GVNPass fixed-point iteration)
        preds, edge_conds, dom = _build_cfg_and_dom()
        b_order_post = [lbl for lbl, _, _ in blocks]
        def_block: dict[str, str] = {}
        for bl_d, _, insns_d in blocks:
            for ins_d in insns_d:
                md_d = _DEF_RE.match(ins_d)
                if md_d:
                    def_block[md_d.group(1)] = bl_d
        post_exprs: dict[str, dict[str, str]] = {lbl: {} for lbl in b_order_post}
        post_repl: dict[str, str] = {}
        def _sub_post(s: str) -> str:
            if not post_repl:
                return s
            return re.sub(r"%\d+", lambda mm: post_repl.get(mm.group(0), mm.group(0)), s)
        for b_idx in range(len(blocks)):
            lbl, hdr, insns = blocks[b_idx]
            seen_phi: dict[str, str] = {}
            new_insns_post: list[str] = []
            for ins in insns:
                md = _DEF_RE.match(ins)
                if md:
                    d_reg = md.group(1)
                    d_rhs = _sub_post(md.group(2).strip())
                    ins = f"{d_reg} = {d_rhs}"
                    if d_rhs.startswith("phi "):
                        inc_vals = [m_v.group(1).strip() for m_v in re.finditer(r"\[\s*([^,\]]+?)\s*,\s*%\d+\s*\]", d_rhs)]
                        non_poison = [v for v in inc_vals if v not in ("poison", "undef", d_reg)]
                        if non_poison and len(set(non_poison)) == 1:
                            cand = non_poison[0]
                            if (not cand.startswith("%")) or (def_block.get(cand) in dom.get(lbl, set()) and def_block.get(cand) != lbl):
                                post_repl[d_reg] = cand
                                replace_all(d_reg, cand)
                                continue
                        if d_rhs in seen_phi:
                            post_repl[d_reg] = seen_phi[d_rhs]
                            replace_all(d_reg, seen_phi[d_rhs])
                            continue
                        seen_phi[d_rhs] = d_reg
                    elif _is_trivially_dead_rhs(d_rhs):
                        existing = None
                        if d_rhs in post_exprs[lbl]:
                            existing = post_exprs[lbl][d_rhs]
                        else:
                            for db in b_order_post:
                                if db != lbl and db in dom.get(lbl, set()) and d_rhs in post_exprs[db]:
                                    existing = post_exprs[db][d_rhs]
                                    break
                        if existing is not None:
                            post_repl[d_reg] = existing
                            replace_all(d_reg, existing)
                            continue
                        post_exprs[lbl][d_rhs] = d_reg
                else:
                    ins = _sub_post(ins)
                new_insns_post.append(ins)
            blocks[b_idx] = (lbl, hdr, new_insns_post)

    if run_pre:
        # GVNPass::performScalarPRE (0x28d4110): hoist pure binop (e.g., fadd nsz %inv, %phi)
        # when %phi is in a dominating 2+-pred block PhiBB, simplifies to %inv on all preds
        # except one single-successor PREPred, and %inv dominates PhiBB.
        preds_pre, _, dom_pre = _build_cfg_and_dom()
        by_lbl_pre = {lbl: bi for bi, (lbl, _, _) in enumerate(blocks)}
        def_block_pre: dict[str, str] = {}
        phi_defs_pre: dict[str, tuple[str, str, list[tuple[str, str]]]] = {}
        for bl_p, _, insns_p in blocks:
            for ins_p in insns_p:
                md_p = _DEF_RE.match(ins_p)
                if not md_p:
                    continue
                r_p, rhs_p = md_p.group(1), md_p.group(2).strip()
                def_block_pre[r_p] = bl_p
                if rhs_p.startswith("phi "):
                    m_pt = re.match(r"^phi\s+([^\[]+?)\s+(\[.+)$", rhs_p)
                    if m_pt:
                        pty_p = m_pt.group(1).strip()
                        pairs_p = [
                            (m_v.group(1).strip(), m_v.group(2).strip())
                            for m_v in re.finditer(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", m_pt.group(2))
                        ]
                        phi_defs_pre[r_p] = (bl_p, pty_p, pairs_p)

        succ_counts_pre: dict[str, int] = {}
        for bl_p, _, insns_p in blocks:
            if not insns_p:
                continue
            t_p = insns_p[-1]
            if re.match(r"^br\s+label\s+%\d+$", t_p):
                succ_counts_pre[bl_p] = 1
            else:
                succ_counts_pre[bl_p] = 2

        # Collect scalar PRE candidates in forward order, then process LIFO to match
        # upstream worklist insertion order in PREPred and immediately after PN in PhiBB.
        pre_cands: list[tuple] = []
        fadd_nsz_re = re.compile(r"^(fadd\s+(?:[a-z]+\s+)*)(float|half)\s+(%\d+),\s*(%\d+|[-+]?\d+\.\d+e[+-]\d+|0x[0-9A-Fa-f]+)$")
        add_i32_const_re = re.compile(r"^(add\s+(?:(?:nsw|nuw)\s+)*)(i32)\s+(%\d+),\s*(-?\d+)$")
        fneg_re_pre = re.compile(r"^(fneg\s+(?:[a-z]+\s+)*)(float|half)\s+(%\d+)$")
        # Also track single-use fneg(phi) -> fadd(fneg, const) chains
        fneg_of_phi: dict[str, tuple[str, str, str, str]] = {}
        reg_uses_pre: dict[str, int] = {}
        for _, _, insns_p in blocks:
            for ins_p in insns_p:
                md_u = _DEF_RE.match(ins_p)
                rhs_u = md_u.group(2) if md_u else ins_p
                for rm in re.finditer(r"%\d+", rhs_u):
                    reg_uses_pre[rm.group(0)] = reg_uses_pre.get(rm.group(0), 0) + 1

        for bl_p, _, insns_p in blocks:
            for ins_p in insns_p:
                md_p = _DEF_RE.match(ins_p)
                if not md_p:
                    continue
                r_p, rhs_p = md_p.group(1), md_p.group(2).strip()
                mneg = fneg_re_pre.match(rhs_p)
                if mneg and mneg.group(3) in phi_defs_pre and reg_uses_pre.get(r_p, 0) == 1:
                    fneg_of_phi[r_p] = (bl_p, mneg.group(1), mneg.group(2), mneg.group(3))
                    continue
                m_add = add_i32_const_re.match(rhs_p)
                if m_add:
                    add_pfx, ity_p, phi_op, imm_s = m_add.group(1), m_add.group(2), m_add.group(3), m_add.group(4)
                    if phi_op in phi_defs_pre:
                        phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                        if pty_p == ity_p and len(pairs_p) >= 2 and phi_bb in dom_pre.get(bl_p, set()) and bl_p != phi_bb:
                            const_preds = [(v, pl) for v, pl in pairs_p if re.fullmatch(r"-?\d+", v)]
                            nonconst_preds = [(v, pl) for v, pl in pairs_p if not re.fullmatch(r"-?\d+", v)]
                            if len(nonconst_preds) == 1 and len(const_preds) >= 1:
                                nc_val, nc_pred = nonconst_preds[0]
                                if nc_val.startswith("%") and nc_pred in by_lbl_pre:
                                    # Only hoist when nc_pred is not dominated by bl_p (avoid hoisting into a block we dominate)
                                    # and critical-edge split is safe (not an unreachable/self-edge to phi_bb).
                                    if bl_p not in dom_pre.get(nc_pred, set()):
                                        pre_cands.append(("add_const", bl_p, r_p, add_pfx, ity_p, imm_s, phi_op, phi_bb, nc_pred, pairs_p, "", ""))
                                        continue
                mf_p = fadd_nsz_re.match(rhs_p)
                if not mf_p:
                    continue
                op_pfx, fty_p, lhs_p, rhs_op = mf_p.group(1), mf_p.group(2), mf_p.group(3), mf_p.group(4)
                if "nsz" not in op_pfx:
                    continue
                # Case A: fadd nsz (fneg %phi), C where %phi has 0.0 on all-but-one pred
                if lhs_p in fneg_of_phi and not rhs_op.startswith("%"):
                    neg_bl, neg_pfx, neg_ty, phi_op = fneg_of_phi[lhs_p]
                    if neg_bl == bl_p and neg_ty == fty_p and phi_op in phi_defs_pre:
                        phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                        if pty_p == fty_p and len(pairs_p) >= 2 and phi_bb in dom_pre.get(bl_p, set()):
                            zero_preds = [(v, pl) for v, pl in pairs_p if v in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                            nonzero_preds = [(v, pl) for v, pl in pairs_p if v not in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                            if len(nonzero_preds) == 1 and len(zero_preds) >= 1:
                                nz_val, nz_pred = nonzero_preds[0]
                                if nz_val.startswith('%') and succ_counts_pre.get(nz_pred, 2) == 1 and nz_pred in by_lbl_pre:
                                    pre_cands.append(("fneg_fadd", bl_p, r_p, op_pfx, fty_p, rhs_op, phi_op, phi_bb, nz_pred, pairs_p, lhs_p, neg_pfx))
                                    continue
                # Case B: fadd nsz %inv, %phi where %phi has 0.0 on all-but-one pred and %inv dominates PhiBB
                for inv_op, phi_op in ((lhs_p, rhs_op), (rhs_op, lhs_p)):
                    if phi_op not in phi_defs_pre or not inv_op.startswith("%"):
                        continue
                    phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                    if pty_p != fty_p or len(pairs_p) < 2:
                        continue
                    if phi_bb not in dom_pre.get(bl_p, set()):
                        continue
                    inv_bb = def_block_pre.get(inv_op)
                    if inv_bb is None or inv_bb not in dom_pre.get(phi_bb, set()) or inv_bb == phi_bb:
                        continue
                    zero_preds = [(v, pl) for v, pl in pairs_p if v in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                    nonzero_preds = [(v, pl) for v, pl in pairs_p if v not in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                    if len(nonzero_preds) == 1 and len(zero_preds) >= 1:
                        nz_val, nz_pred = nonzero_preds[0]
                        if nz_val.startswith('%') and succ_counts_pre.get(nz_pred, 2) == 1 and nz_pred in by_lbl_pre:
                            pre_cands.append(("fadd", bl_p, r_p, op_pfx, fty_p, inv_op, phi_op, phi_bb, nz_pred, pairs_p, "", ""))
                            break

        if pre_cands:
            pre_next_id = max(split_counter, 900000)
            pre_repls: dict[str, str] = {}
            split_edge_map: dict[tuple[str, str], str] = {}
            while pre_cands:
                kind_p, bl_p, orig_reg, op_pfx, fty_p, inv_op, phi_op, phi_bb, nz_pred, pairs_p, neg_reg, neg_pfx = pre_cands.pop()
                nz_val = next(v for v, pl in pairs_p if pl == nz_pred)
                target_pred = nz_pred
                if succ_counts_pre.get(nz_pred, 2) > 1:
                    edge_key = (nz_pred, phi_bb)
                    if edge_key in split_edge_map:
                        target_pred = split_edge_map[edge_key]
                    else:
                        # SplitCriticalEdge(nz_pred -> phi_bb): insert new split block immediately before phi_bb
                        split_lbl = str(pre_next_id)
                        pre_next_id += 1
                        split_edge_map[edge_key] = split_lbl
                        target_pred = split_lbl
                        # Rewrite nz_pred's terminator edge label %phi_bb -> %split_lbl
                        np_idx = by_lbl_pre[nz_pred]
                        np_lbl, np_hdr, np_insns = blocks[np_idx]
                        np_term = re.sub(rf"label %{re.escape(phi_bb)}\b", f"label %{split_lbl}", np_insns[-1])
                        blocks[np_idx] = (np_lbl, np_hdr, np_insns[:-1] + [np_term])
                        # Rewrite phi_bb header and all existing PHIs in phi_bb: %nz_pred -> %split_lbl
                        pb_idx0 = by_lbl_pre[phi_bb]
                        pb_lbl0, pb_hdr0, pb_insns0 = blocks[pb_idx0]
                        if pb_hdr0 is not None:
                            m_preds = re.search(r"(;\s*preds\s*=\s*)(.*)$", pb_hdr0)
                            if m_preds:
                                plist = [p.strip() for p in m_preds.group(2).split(",") if p.strip()]
                                plist = [p for p in plist if p != f"%{nz_pred}"]
                                plist.insert(0, f"%{split_lbl}")
                                pb_hdr0 = pb_hdr0[: m_preds.start()] + m_preds.group(1) + ", ".join(plist)
                            else:
                                pb_hdr0 = re.sub(rf"%{re.escape(nz_pred)}\b", f"%{split_lbl}", pb_hdr0)
                        pb_insns0 = [
                            re.sub(rf",\s*%{re.escape(nz_pred)}\s*\]", f", %{split_lbl} ]", x) if " = phi " in x else x
                            for x in pb_insns0
                        ]
                        blocks[pb_idx0] = (pb_lbl0, pb_hdr0, pb_insns0)
                        # Insert split block right before phi_bb
                        split_hdr = f"{split_lbl}:                                               ; preds = %{nz_pred}"
                        blocks.insert(pb_idx0, (split_lbl, split_hdr, [f"br label %{phi_bb}"]))
                        by_lbl_pre = {lbl: bi for bi, (lbl, _, _) in enumerate(blocks)}
                        succ_counts_pre[split_lbl] = 1
                p_idx = by_lbl_pre[target_pred]
                pl_lbl, pl_hdr, pl_insns = blocks[p_idx]
                if kind_p == "fneg_fadd":
                    new_neg_reg = f"%{pre_next_id}"
                    pre_next_id += 1
                    new_op_reg = f"%{pre_next_id}"
                    pre_next_id += 1
                    new_neg_ins = f"{new_neg_reg} = {neg_pfx}{fty_p} {nz_val}"
                    new_op_ins = f"{new_op_reg} = {op_pfx}{fty_p} {new_neg_reg}, {inv_op}"
                    blocks[p_idx] = (pl_lbl, pl_hdr, pl_insns[:-1] + [new_neg_ins, new_op_ins, pl_insns[-1]])
                elif kind_p == "add_const":
                    new_op_reg = f"%{pre_next_id}"
                    pre_next_id += 1
                    new_op_ins = f"{new_op_reg} = {op_pfx}{fty_p} {nz_val}, {inv_op}"
                    blocks[p_idx] = (pl_lbl, pl_hdr, pl_insns[:-1] + [new_op_ins, pl_insns[-1]])
                else:
                    new_op_reg = f"%{pre_next_id}"
                    pre_next_id += 1
                    new_op_ins = f"{new_op_reg} = {op_pfx}{fty_p} {inv_op}, {nz_val}"
                    blocks[p_idx] = (pl_lbl, pl_hdr, pl_insns[:-1] + [new_op_ins, pl_insns[-1]])
                # Insert new PHI right after phi_op in phi_bb
                new_phi_reg = f"%{pre_next_id}"
                pre_next_id += 1
                if kind_p == "add_const":
                    imm_v = int(inv_op)
                    new_pairs = [
                        f"[ {new_op_reg}, %{target_pred} ]"
                        if pl == nz_pred
                        else f"[ {((int(v) + imm_v + (1 << 31)) % (1 << 32)) - (1 << 31)}, %{pl} ]"
                        for v, pl in pairs_p
                    ]
                else:
                    new_pairs = [
                        f"[ {new_op_reg}, %{target_pred} ]" if pl == nz_pred else f"[ {inv_op}, %{pl} ]"
                        for _, pl in pairs_p
                    ]
                new_phi_ins = f"{new_phi_reg} = phi {fty_p} {', '.join(new_pairs)}"
                pb_idx = by_lbl_pre[phi_bb]
                pb_lbl, pb_hdr, pb_insns = blocks[pb_idx]
                ins_pos = next(
                    (ii + 1 for ii, x in enumerate(pb_insns) if x.startswith(f"{phi_op} = ")),
                    0,
                )
                blocks[pb_idx] = (pb_lbl, pb_hdr, pb_insns[:ins_pos] + [new_phi_ins] + pb_insns[ins_pos:])
                # Remove orig_reg (and dead neg_reg) from bl_p and record replacement
                ob_idx = by_lbl_pre[bl_p]
                ob_lbl, ob_hdr, ob_insns = blocks[ob_idx]
                dead_regs = {orig_reg} | ({neg_reg} if neg_reg else set())
                blocks[ob_idx] = (ob_lbl, ob_hdr, [x for x in ob_insns if not any(x.startswith(f"{dr} = ") for dr in dead_regs)])
                pre_repls[orig_reg] = new_phi_reg
                changed = True
            if pre_repls:
                for bi_r, (bl_r, hdr_r, insns_r) in enumerate(blocks):
                    blocks[bi_r] = (
                        bl_r,
                        hdr_r,
                        [re.sub(r"%\d+", lambda mm: pre_repls.get(mm.group(0), mm.group(0)), x) for x in insns_r],
                    )

    if not changed:
        return ir_text, False

    flat: list[str] = []
    for lbl, hdr, insns in blocks:
        if hdr is not None:
            flat.append(hdr)
        flat.extend(f"  {x}" for x in insns)

    renumbered = _renumber_function_lines(flat)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True


def run_mali_pre(ir_text: str) -> tuple[str, bool]:
    """Run Mali's standalone MaliPRE (scalar PRE + critical-edge splitting) pass.

    Matches `NewPM #06: MaliPRE` in the r54p3 NewPM pipeline (previously bundled
    inside `run_gvn_pass` when `MaliPRE` was unhooked).
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False
    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]

    blocks: list[tuple[str, str | None, list[str]]] = []
    cur_label = "0"
    cur_header: str | None = None
    cur_insns: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if _BLOCK_HDR_RE.match(stripped):
            if cur_insns or blocks or cur_header is not None:
                blocks.append((cur_label, cur_header, cur_insns))
            cur_label = stripped.split(":", 1)[0].strip()
            cur_header = stripped
            cur_insns = []
        else:
            cur_insns.append(stripped)
    blocks.append((cur_label, cur_header, cur_insns))

    if not blocks:
        return ir_text, False

    def _build_cfg_and_dom() -> tuple[dict[str, list[str]], list[str], dict[str, set[str]]]:
        bo = [b[0] for b in blocks]
        bset = set(bo)
        pr: dict[str, list[str]] = {lbl: [] for lbl in bo}
        for lbl, _, insns in blocks:
            if not insns:
                continue
            term = insns[-1]
            for tgt in re.findall(r"label\s+%(\d+)", term):
                if tgt in bset and lbl not in pr[tgt]:
                    pr[tgt].append(lbl)
        return pr, bo, _compute_dominators(bo, pr)

    split_counter = 900000
    changed = False
    # GVNPass::performScalarPRE (0x28d4110): hoist pure binop (e.g., fadd nsz %inv, %phi)
    # when %phi is in a dominating 2+-pred block PhiBB, simplifies to %inv on all preds
    # except one single-successor PREPred, and %inv dominates PhiBB.
    preds_pre, _, dom_pre = _build_cfg_and_dom()
    by_lbl_pre = {lbl: bi for bi, (lbl, _, _) in enumerate(blocks)}
    def_block_pre: dict[str, str] = {}
    phi_defs_pre: dict[str, tuple[str, str, list[tuple[str, str]]]] = {}
    for bl_p, _, insns_p in blocks:
        for ins_p in insns_p:
            md_p = _DEF_RE.match(ins_p)
            if not md_p:
                continue
            r_p, rhs_p = md_p.group(1), md_p.group(2).strip()
            def_block_pre[r_p] = bl_p
            if rhs_p.startswith("phi "):
                m_pt = re.match(r"^phi\s+([^\[]+?)\s+(\[.+)$", rhs_p)
                if m_pt:
                    pty_p = m_pt.group(1).strip()
                    pairs_p = [
                        (m_v.group(1).strip(), m_v.group(2).strip())
                        for m_v in re.finditer(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", m_pt.group(2))
                    ]
                    phi_defs_pre[r_p] = (bl_p, pty_p, pairs_p)

    succ_counts_pre: dict[str, int] = {}
    for bl_p, _, insns_p in blocks:
        if not insns_p:
            continue
        t_p = insns_p[-1]
        if re.match(r"^br\s+label\s+%\d+$", t_p):
            succ_counts_pre[bl_p] = 1
        else:
            succ_counts_pre[bl_p] = 2

    # Collect scalar PRE candidates in forward order, then process LIFO to match
    # upstream worklist insertion order in PREPred and immediately after PN in PhiBB.
    pre_cands: list[tuple] = []
    fadd_nsz_re = re.compile(r"^(fadd\s+(?:[a-z]+\s+)*)(float|half)\s+(%\d+),\s*(%\d+|[-+]?\d+\.\d+e[+-]\d+|0x[0-9A-Fa-f]+)$")
    add_i32_const_re = re.compile(r"^(add\s+(?:(?:nsw|nuw)\s+)*)(i32)\s+(%\d+),\s*(-?\d+)$")
    fneg_re_pre = re.compile(r"^(fneg\s+(?:[a-z]+\s+)*)(float|half)\s+(%\d+)$")
    xor_not_re_pre = re.compile(r"^xor\s+i1\s+(%\d+),\s*true$")
    select_pre_re = re.compile(r"^select\s+i1\s+(%\d+),\s*(float|half|i32)\s+([^,]+),\s*(?:float|half|i32)\s+(.+)$")
    # Also track single-use fneg(phi) -> fadd(fneg, const) chains and single-use xor(dom_cond, true)
    fneg_of_phi: dict[str, tuple[str, str, str, str]] = {}
    xor_not_single: dict[str, tuple[str, str]] = {}
    reg_uses_pre: dict[str, int] = {}
    for _, _, insns_p in blocks:
        for ins_p in insns_p:
            md_u = _DEF_RE.match(ins_p)
            rhs_u = md_u.group(2) if md_u else ins_p
            for rm in re.finditer(r"%\d+", rhs_u):
                reg_uses_pre[rm.group(0)] = reg_uses_pre.get(rm.group(0), 0) + 1

    for bl_p, _, insns_p in blocks:
        for ins_p in insns_p:
            md_p = _DEF_RE.match(ins_p)
            if not md_p:
                continue
            r_p, rhs_p = md_p.group(1), md_p.group(2).strip()
            mneg = fneg_re_pre.match(rhs_p)
            if mneg and mneg.group(3) in phi_defs_pre and reg_uses_pre.get(r_p, 0) == 1:
                fneg_of_phi[r_p] = (bl_p, mneg.group(1), mneg.group(2), mneg.group(3))
                continue
            mxor = xor_not_re_pre.match(rhs_p)
            if mxor and reg_uses_pre.get(r_p, 0) == 1:
                xor_not_single[r_p] = (bl_p, mxor.group(1))
                continue
            msel = select_pre_re.match(rhs_p)
            if msel:
                s_cond, s_ty, s_tv, s_fv = msel.group(1), msel.group(2), msel.group(3).strip(), msel.group(4).strip()
                # Check select i1 %cond, C, %phi or select i1 %cond, %phi, C where %phi has C on all-but-one pred
                for phi_is_false, const_op, phi_op in ((True, s_tv, s_fv), (False, s_fv, s_tv)):
                    if phi_op not in phi_defs_pre or const_op.startswith("%"):
                        continue
                    phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                    if pty_p != s_ty or len(pairs_p) < 2 or phi_bb not in dom_pre.get(bl_p, set()):
                        continue
                    # Determine whether s_cond dominates phi_bb directly or via single-use xor(dom_cond, true) in bl_p
                    hoist_xor_reg = ""
                    hoist_xor_src = ""
                    cond_bb = def_block_pre.get(s_cond)
                    if cond_bb is not None and cond_bb in dom_pre.get(phi_bb, set()) and cond_bb != phi_bb:
                        pass
                    elif s_cond in xor_not_single and xor_not_single[s_cond][0] == bl_p:
                        src_c = xor_not_single[s_cond][1]
                        src_bb = def_block_pre.get(src_c)
                        if src_bb is not None and src_bb in dom_pre.get(phi_bb, set()) and src_bb != phi_bb:
                            hoist_xor_reg = s_cond
                            hoist_xor_src = src_c
                        else:
                            continue
                    else:
                        continue
                    same_preds = [(v, pl) for v, pl in pairs_p if v == const_op]
                    other_preds = [(v, pl) for v, pl in pairs_p if v != const_op]
                    if len(other_preds) == 1 and len(same_preds) >= 1:
                        nz_val, nz_pred = other_preds[0]
                        if nz_val.startswith("%") and succ_counts_pre.get(nz_pred, 2) == 1 and nz_pred in by_lbl_pre:
                            sel_tag = "select_c_phi" if phi_is_false else "select_phi_c"
                            pre_cands.append((sel_tag, bl_p, r_p, s_cond, s_ty, const_op, phi_op, phi_bb, nz_pred, pairs_p, hoist_xor_reg, hoist_xor_src))
                            break
                continue
            m_add = add_i32_const_re.match(rhs_p)
            if m_add:
                add_pfx, ity_p, phi_op, imm_s = m_add.group(1), m_add.group(2), m_add.group(3), m_add.group(4)
                if phi_op in phi_defs_pre:
                    phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                    if pty_p == ity_p and len(pairs_p) >= 2 and phi_bb in dom_pre.get(bl_p, set()) and bl_p != phi_bb:
                        const_preds = [(v, pl) for v, pl in pairs_p if re.fullmatch(r"-?\d+", v)]
                        nonconst_preds = [(v, pl) for v, pl in pairs_p if not re.fullmatch(r"-?\d+", v)]
                        if len(nonconst_preds) == 1 and len(const_preds) >= 1:
                            nc_val, nc_pred = nonconst_preds[0]
                            if nc_val.startswith("%") and nc_pred in by_lbl_pre:
                                # Only hoist when nc_pred is not dominated by bl_p (avoid hoisting into a block we dominate)
                                # and nc_pred -> phi_bb is not a loop backedge (phi_bb dominates nc_pred), since
                                # bl_p != phi_bb is not guaranteed to post-dominate phi_bb across the loop header.
                                if (
                                    bl_p not in dom_pre.get(nc_pred, set())
                                    and phi_bb not in dom_pre.get(nc_pred, set())
                                ):
                                    pre_cands.append(("add_const", bl_p, r_p, add_pfx, ity_p, imm_s, phi_op, phi_bb, nc_pred, pairs_p, "", ""))
                                    continue
            mf_p = fadd_nsz_re.match(rhs_p)
            if not mf_p:
                continue
            op_pfx, fty_p, lhs_p, rhs_op = mf_p.group(1), mf_p.group(2), mf_p.group(3), mf_p.group(4)
            if "nsz" not in op_pfx:
                continue
            # Case A: fadd nsz (fneg %phi), C where %phi has 0.0 on all-but-one pred
            if lhs_p in fneg_of_phi and not rhs_op.startswith("%"):
                neg_bl, neg_pfx, neg_ty, phi_op = fneg_of_phi[lhs_p]
                if neg_bl == bl_p and neg_ty == fty_p and phi_op in phi_defs_pre:
                    phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                    if pty_p == fty_p and len(pairs_p) >= 2 and phi_bb in dom_pre.get(bl_p, set()):
                        zero_preds = [(v, pl) for v, pl in pairs_p if v in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                        nonzero_preds = [(v, pl) for v, pl in pairs_p if v not in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                        if len(nonzero_preds) == 1 and len(zero_preds) >= 1:
                            nz_val, nz_pred = nonzero_preds[0]
                            if nz_val.startswith('%') and succ_counts_pre.get(nz_pred, 2) == 1 and nz_pred in by_lbl_pre:
                                pre_cands.append(("fneg_fadd", bl_p, r_p, op_pfx, fty_p, rhs_op, phi_op, phi_bb, nz_pred, pairs_p, lhs_p, neg_pfx))
                                continue
            # Case B: fadd nsz %inv, %phi (or fadd nsz %phi, C) where %phi has 0.0 on all-but-one pred
            # and %inv (or constant C) dominates PhiBB.
            for inv_op, phi_op in ((lhs_p, rhs_op), (rhs_op, lhs_p)):
                if phi_op not in phi_defs_pre:
                    continue
                is_const_inv = not inv_op.startswith("%")
                phi_bb, pty_p, pairs_p = phi_defs_pre[phi_op]
                if pty_p != fty_p or len(pairs_p) < 2:
                    continue
                if phi_bb not in dom_pre.get(bl_p, set()):
                    continue
                if not is_const_inv:
                    inv_bb = def_block_pre.get(inv_op)
                    if inv_bb is None or inv_bb not in dom_pre.get(phi_bb, set()) or inv_bb == phi_bb:
                        continue
                zero_preds = [(v, pl) for v, pl in pairs_p if v in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                nonzero_preds = [(v, pl) for v, pl in pairs_p if v not in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")]
                if len(nonzero_preds) == 1 and len(zero_preds) >= 1:
                    nz_val, nz_pred = nonzero_preds[0]
                    if nz_val.startswith('%') and succ_counts_pre.get(nz_pred, 2) == 1 and nz_pred in by_lbl_pre:
                        kind_b = "fadd_const" if is_const_inv else "fadd"
                        pre_cands.append((kind_b, bl_p, r_p, op_pfx, fty_p, inv_op, phi_op, phi_bb, nz_pred, pairs_p, "", ""))
                        break

    if pre_cands:
        pre_next_id = max(split_counter, 900000)
        pre_repls: dict[str, str] = {}
        split_edge_map: dict[tuple[str, str], str] = {}
        while pre_cands:
            kind_p, bl_p, orig_reg, op_pfx, fty_p, inv_op, phi_op, phi_bb, nz_pred, pairs_p, neg_reg, neg_pfx = pre_cands.pop()
            nz_val = next(v for v, pl in pairs_p if pl == nz_pred)
            target_pred = nz_pred
            if succ_counts_pre.get(nz_pred, 2) > 1:
                edge_key = (nz_pred, phi_bb)
                if edge_key in split_edge_map:
                    target_pred = split_edge_map[edge_key]
                else:
                    # SplitCriticalEdge(nz_pred -> phi_bb): insert new split block immediately before phi_bb
                    split_lbl = str(pre_next_id)
                    pre_next_id += 1
                    split_edge_map[edge_key] = split_lbl
                    target_pred = split_lbl
                    # Rewrite nz_pred's terminator edge label %phi_bb -> %split_lbl
                    np_idx = by_lbl_pre[nz_pred]
                    np_lbl, np_hdr, np_insns = blocks[np_idx]
                    np_term = re.sub(rf"label %{re.escape(phi_bb)}\b", f"label %{split_lbl}", np_insns[-1])
                    blocks[np_idx] = (np_lbl, np_hdr, np_insns[:-1] + [np_term])
                    # Rewrite phi_bb header and all existing PHIs in phi_bb: %nz_pred -> %split_lbl
                    pb_idx0 = by_lbl_pre[phi_bb]
                    pb_lbl0, pb_hdr0, pb_insns0 = blocks[pb_idx0]
                    if pb_hdr0 is not None:
                        m_preds = re.search(r"(;\s*preds\s*=\s*)(.*)$", pb_hdr0)
                        if m_preds:
                            plist = [p.strip() for p in m_preds.group(2).split(",") if p.strip()]
                            plist = [p for p in plist if p != f"%{nz_pred}"]
                            plist.insert(0, f"%{split_lbl}")
                            pb_hdr0 = pb_hdr0[: m_preds.start()] + m_preds.group(1) + ", ".join(plist)
                        else:
                            pb_hdr0 = re.sub(rf"%{re.escape(nz_pred)}\b", f"%{split_lbl}", pb_hdr0)
                    pb_insns0 = [
                        re.sub(rf",\s*%{re.escape(nz_pred)}\s*\]", f", %{split_lbl} ]", x) if " = phi " in x else x
                        for x in pb_insns0
                    ]
                    blocks[pb_idx0] = (pb_lbl0, pb_hdr0, pb_insns0)
                    # Insert split block right before phi_bb
                    split_hdr = f"{split_lbl}:                                               ; preds = %{nz_pred}"
                    blocks.insert(pb_idx0, (split_lbl, split_hdr, [f"br label %{phi_bb}"]))
                    by_lbl_pre = {lbl: bi for bi, (lbl, _, _) in enumerate(blocks)}
                    succ_counts_pre[split_lbl] = 1
            p_idx = by_lbl_pre[target_pred]
            pl_lbl, pl_hdr, pl_insns = blocks[p_idx]
            if kind_p == "fneg_fadd":
                new_neg_reg = f"%{pre_next_id}"
                pre_next_id += 1
                new_op_reg = f"%{pre_next_id}"
                pre_next_id += 1
                new_neg_ins = f"{new_neg_reg} = {neg_pfx}{fty_p} {nz_val}"
                new_op_ins = f"{new_op_reg} = {op_pfx}{fty_p} {new_neg_reg}, {inv_op}"
                blocks[p_idx] = (pl_lbl, pl_hdr, pl_insns[:-1] + [new_neg_ins, new_op_ins, pl_insns[-1]])
            elif kind_p in ("select_c_phi", "select_phi_c"):
                use_cond = op_pfx
                new_pl_insns = list(pl_insns)
                if neg_reg and neg_pfx:
                    new_xor_reg = f"%{pre_next_id}"
                    pre_next_id += 1
                    new_xor_ins = f"{new_xor_reg} = xor i1 {neg_pfx}, true"
                    # Insert hoisted single-use xor at first non-PHI position of target_pred
                    first_non_phi = next((ii for ii, x in enumerate(new_pl_insns) if " = phi " not in x), len(new_pl_insns) - 1)
                    new_pl_insns.insert(first_non_phi, new_xor_ins)
                    use_cond = new_xor_reg
                new_op_reg = f"%{pre_next_id}"
                pre_next_id += 1
                if kind_p == "select_c_phi":
                    new_op_ins = f"{new_op_reg} = select i1 {use_cond}, {fty_p} {inv_op}, {fty_p} {nz_val}"
                else:
                    new_op_ins = f"{new_op_reg} = select i1 {use_cond}, {fty_p} {nz_val}, {fty_p} {inv_op}"
                blocks[p_idx] = (pl_lbl, pl_hdr, new_pl_insns[:-1] + [new_op_ins, new_pl_insns[-1]])
            elif kind_p in ("add_const", "fadd_const"):
                new_op_reg = f"%{pre_next_id}"
                pre_next_id += 1
                new_op_ins = f"{new_op_reg} = {op_pfx}{fty_p} {nz_val}, {inv_op}"
                blocks[p_idx] = (pl_lbl, pl_hdr, pl_insns[:-1] + [new_op_ins, pl_insns[-1]])
            else:
                new_op_reg = f"%{pre_next_id}"
                pre_next_id += 1
                new_op_ins = f"{new_op_reg} = {op_pfx}{fty_p} {inv_op}, {nz_val}"
                blocks[p_idx] = (pl_lbl, pl_hdr, pl_insns[:-1] + [new_op_ins, pl_insns[-1]])
            # Insert new PHI right after phi_op in phi_bb
            new_phi_reg = f"%{pre_next_id}"
            pre_next_id += 1
            if kind_p == "add_const":
                imm_v = int(inv_op)
                new_pairs = [
                    f"[ {new_op_reg}, %{target_pred} ]"
                    if pl == nz_pred
                    else f"[ {((int(v) + imm_v + (1 << 31)) % (1 << 32)) - (1 << 31)}, %{pl} ]"
                    for v, pl in pairs_p
                ]
            else:
                new_pairs = [
                    f"[ {new_op_reg}, %{target_pred} ]" if pl == nz_pred else f"[ {inv_op}, %{pl} ]"
                    for _, pl in pairs_p
                ]
            new_phi_ins = f"{new_phi_reg} = phi {fty_p} {', '.join(new_pairs)}"
            pb_idx = by_lbl_pre[phi_bb]
            pb_lbl, pb_hdr, pb_insns = blocks[pb_idx]
            ins_pos = next(
                (ii + 1 for ii, x in enumerate(pb_insns) if x.startswith(f"{phi_op} = ")),
                0,
            )
            blocks[pb_idx] = (pb_lbl, pb_hdr, pb_insns[:ins_pos] + [new_phi_ins] + pb_insns[ins_pos:])
            # Remove orig_reg (and dead neg_reg) from bl_p and record replacement
            ob_idx = by_lbl_pre[bl_p]
            ob_lbl, ob_hdr, ob_insns = blocks[ob_idx]
            dead_regs = {orig_reg} | ({neg_reg} if neg_reg else set())
            blocks[ob_idx] = (ob_lbl, ob_hdr, [x for x in ob_insns if not any(x.startswith(f"{dr} = ") for dr in dead_regs)])
            pre_repls[orig_reg] = new_phi_reg
            changed = True
        if pre_repls:
            for bi_r, (bl_r, hdr_r, insns_r) in enumerate(blocks):
                blocks[bi_r] = (
                    bl_r,
                    hdr_r,
                    [re.sub(r"%\d+", lambda mm: pre_repls.get(mm.group(0), mm.group(0)), x) for x in insns_r],
                )

    if not changed:
        return ir_text, False

    flat: list[str] = []
    for lbl, hdr, insns in blocks:
        if hdr is not None:
            flat.append(hdr)
        flat.extend(f"  {x}" for x in insns)

    renumbered = _renumber_function_lines(flat)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
