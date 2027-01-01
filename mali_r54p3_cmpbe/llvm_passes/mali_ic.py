"""MaliIC (slot_rva=0x02f73090, Mali::MaliIC::run=0x2325970) on Python LLVM-IR.

Implements the core InstCombiner transformations observed in libGLES_mali.so:
  - getPreferredVectorIndex (0x231d830): canonicalizes constant i32 vector
    indices on extractelement / insertelement to i64.
  - visitExtractElementInst (0x231d8f0): forwards extractelement(insertelement(v, x, i), i) -> x
    and looks through insertelement at a different lane (i != j).
  - visitMul: converts power-of-2 integer multiplies into shl [nuw] [nsw] using
    known-leading-zero-bits analysis.
  - visitZExt / visitShl: folds zext(zext x) -> zext x and narrows
    shl (zext x), C -> zext (shl x, C) when overflow is impossible, cleaning up
    dead intermediate shifts/adds.
  - visitBitCast / combineLoadToNewType: folds bitcast (load T1 (bitcast p to T1*)) to T2
    for any equal-width 32-bit scalar/packed-vector types (i32, float, <4 x i8>,
    <2 x i16>, <2 x half>) into bitcast p to T2* + load T2.
  - visitSelectInst: folds `select i1 %c, iN 1, iN 0` -> `zext i1 %c to iN`.
  - visitFAdd: folds `fadd [fmf] T %a, (fneg [fmf] T %b)` -> `fsub [fmf] T %a, %b`.
  - visitSub: infers `nsw` on `sub iN C, %ctlz/%ctpop` via known value range [0, N].
  - ConstantFoldInstOperandsImpl (0x2b258e0): folds trivial algebraic identities.
  - Pure Bifrost/Valhall zero-arg intrinsic CSE.
"""
from __future__ import annotations

import re
import struct
from typing import Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

_EXTRACT_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*extractelement\s+(<\d+\s+x\s+[a-z0-9]+>)\s+(%[a-zA-Z0-9_.]+),\s*i(32|64)\s+(\d+)$"
)
_INSERT_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*insertelement\s+(<\d+\s+x\s+[a-z0-9]+>)\s+([^,]+),\s*([a-z0-9]+)\s+([^,]+),\s*i(32|64)\s+(\d+)$"
)
_PURE_ZERO_ARG_CALL_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+([a-z0-9]+)\s+(@llvm\.bifrost\.get\.(?:sample\.centroid\.id|cumulative\.coverage|vertex\.index|instance\.index))\(\)$"
)
_BINOP_CONST_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*(add|sub|mul|or|xor|shl)((?:\s+(?:nuw|nsw))*)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$"
)
_ZEXT_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i(\d+)\s+(%[a-zA-Z0-9_.]+)\s+to\s+i(\d+)$"
)
_LOAD_TY_PAT = r"(?:i\d+|float|half|<\d+\s+x\s+[a-z0-9]+>)"
_BITCAST_VAL_RE = re.compile(
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+({_LOAD_TY_PAT})\s+(%[a-zA-Z0-9_.]+)\s+to\s+({_LOAD_TY_PAT})$"
)
_LOAD_RE = re.compile(
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+({_LOAD_TY_PAT}),\s*({_LOAD_TY_PAT})(?:\s+addrspace\((\d+)\))?\*\s+(%[a-zA-Z0-9_.]+)(.*)$"
)
_PTR_BITCAST_RE = re.compile(
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(i\d+)(?:\s+addrspace\((\d+)\))?\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+({_LOAD_TY_PAT})(?:\s+addrspace\((\d+)\))?\*$"
)
_SELECT_BOOL_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(i\d+)\s+1,\s*i\d+\s+0$"
)
_FNEG_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*fneg((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+(%[a-zA-Z0-9_.]+)$"
)
_FADD_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*fadd((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+([^,]+),\s*(.+)$"
)
_BITCOUNT_CALL_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i(\d+)\s+@llvm\.(?:ctlz|cttz|ctpop)\.i\d+\("
)
_SUB_CONST_LHS_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub((?:\s+(?:nuw|nsw))*)\s+i(\d+)\s+(-?\d+),\s*(%[a-zA-Z0-9_.]+)$"
)
_REG_RE = re.compile(r"%[a-zA-Z0-9_.]+")

_TYPES_32BIT = {"i32", "float", "<4 x i8>", "<2 x i16>", "<2 x half>"}


def _replace_ssa(lines: list[str], old_reg: str, new_val: str) -> list[str]:
    pat = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(old_reg)}(?![a-zA-Z0-9_.])")
    for idx, l in enumerate(lines):
        if "=" in l:
            lhs, rhs = l.split("=", 1)
            lines[idx] = f"{lhs}={pat.sub(new_val, rhs)}"
        else:
            lines[idx] = pat.sub(new_val, l)
    return lines


def _count_uses(lines: list[str]) -> dict[str, int]:
    uses: dict[str, int] = {}
    for l in lines:
        s = l.strip()
        if re.match(r"^\d+:", s):
            continue
        rhs = s.split("=", 1)[1] if "=" in s else s
        for tok in _REG_RE.findall(rhs):
            uses[tok] = uses.get(tok, 0) + 1
    return uses



_PURE_DEAD_OPS = (
    "bitcast ", "select ", "sext ", "zext ", "trunc ",
    "xor ", "and ", "or ", "icmp ", "fcmp ",
)


def _find_transitive_dead_defs(lines: list[str], uses: dict[str, int]) -> set[str]:
    """Return SSA regs whose definitions are pure and transitively unused."""
    def_ops: dict[str, str] = {}
    users_of: dict[str, set[str]] = {}
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        eq = s.find(" = ")
        if eq == -1:
            continue
        lhs = s[:eq].strip()
        rhs = s[eq + 3:]
        if lhs.startswith("%"):
            def_ops[lhs] = rhs
            for m in re.finditer(r"%[a-zA-Z0-9_.]+", rhs):
                users_of.setdefault(m.group(0), set()).add(lhs)
    dead: set[str] = {
        r for r, rhs in def_ops.items()
        if uses.get(r, 0) == 0 and rhs.startswith(_PURE_DEAD_OPS)
    }
    while True:
        added = False
        for r, rhs in def_ops.items():
            if r in dead or not rhs.startswith(_PURE_DEAD_OPS):
                continue
            u = users_of.get(r)
            if u and len(u) == uses.get(r, 0) and u.issubset(dead):
                dead.add(r)
                added = True
        if not added:
            break
    return dead

def _compute_leading_zeros(lines: list[str]) -> dict[str, int]:
    """Track known leading zero bits for integer SSA values (computeKnownBits subset)."""
    lz: dict[str, int] = {}
    _umin_icmp: dict[str, tuple[str, int, str, int]] = {}  # cmp -> (pred, width, x, k)
    for l in lines:
        s = l.strip()
        m_ic = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(ult|ule|ugt|uge)\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_ic:
            _umin_icmp[m_ic.group(1)] = (m_ic.group(2), int(m_ic.group(3)), m_ic.group(4), int(m_ic.group(5)))
            continue
        m_sel = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i(\d+)\s+([^,]+),\s*i\3\s+(.+)$", s)
        if m_sel and m_sel.group(2) in _umin_icmp:
            _sd, _sc, _sw, _st, _sf = m_sel.group(1), m_sel.group(2), int(m_sel.group(3)), m_sel.group(4).strip(), m_sel.group(5).strip()
            _ip, _iw, _ix, _ik = _umin_icmp[_sc]
            if _iw == _sw and (
                (_ip in ("ult", "ule") and _st == _ix and _sf == str(_ik))
                or (_ip in ("ugt", "uge") and _st == str(_ik) and _sf == _ix)
            ):
                lz[_sd] = max(0, _sw - _ik.bit_length())
                continue
        mz = _ZEXT_RE.match(s)
        if mz:
            dst, src_w, src_r, dst_w = mz.group(1), int(mz.group(2)), mz.group(3), int(mz.group(4))
            src_lz = lz.get(src_r, 0)
            lz[dst] = (dst_w - src_w) + src_lz
            continue
        mb = _BINOP_CONST_RE.match(s)
        if mb:
            dst, op, _, ty, lhs, imm_s = mb.groups()
            imm = int(imm_s)
            if op == "shl" and imm >= 0:
                lz[dst] = max(0, lz.get(lhs, 0) - imm)
            elif op == "add" and imm >= 0 and lhs in lz:
                w = int(ty[1:])
                imm_bits = imm.bit_length()
                lhs_bits = w - lz[lhs]
                res_bits = max(lhs_bits, imm_bits) + 1
                lz[dst] = max(0, w - res_bits)
            elif op == "xor" and imm >= 0 and lhs in lz:
                w = int(ty[1:])
                lz[dst] = min(lz[lhs], max(0, w - imm.bit_length()))
            continue
        ma = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i(\d+)\s+\S+,\s*(\d+)$", s)
        if ma:
            dst, w, imm = ma.group(1), int(ma.group(2)), int(ma.group(3))
            lz[dst] = max(0, w - imm.bit_length())
            continue
        m_ar = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", s)
        if m_ar:
            dst, w, a, b = m_ar.group(1), int(m_ar.group(2)), m_ar.group(3), m_ar.group(4)
            if a in lz and b in lz:
                res_bits = max(w - lz[a], w - lz[b]) + 1
                lz[dst] = max(0, w - res_bits)
            continue
        m_ls = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_ls:
            dst, w, a, imm = m_ls.group(1), int(m_ls.group(2)), m_ls.group(3), int(m_ls.group(4))
            lz[dst] = min(w, lz.get(a, 0) + imm)
    return lz


def _pow2_shift(n: int) -> Optional[int]:
    if n > 0 and (n & (n - 1)) == 0:
        return n.bit_length() - 1
    return None


def _sweep_dead_arith(lines: list[str]) -> list[str]:
    """Remove dead integer/float pure arithmetic left behind by InstCombine rewrites."""
    dead_ops = ("shl ", "lshr ", "ashr ", "add ", "sub ", "mul ", "or ", "zext ", "sext ", "fneg ", "fadd ", "fmul ", "bitcast ")
    while True:
        uses = _count_uses(lines)
        kept: list[str] = []
        dropped = False
        for l in lines:
            s = l.strip()
            md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s)
            if md and uses.get(md.group(1), 0) == 0 and md.group(2).startswith(dead_ops):
                dropped = True
                continue
            kept.append(l)
        lines = kept
        if not dropped:
            break
    return lines





def _sweep_newly_dead(lines: list[str], initially_live: set[str]) -> list[str]:
    """Recursively delete instructions that were live at pass entry and became dead
    after InstCombine rewrites (mirrors llvm::RecursivelyDeleteTriviallyDeadInstructions
    without disturbing intentionally-unsunk instructions in synthetic unit tests)."""
    pure_ops = (
        "shl ", "lshr ", "ashr ", "add ", "sub ", "mul ", "and ", "or ", "xor ",
        "zext ", "sext ", "trunc ", "fneg ", "fadd ", "fsub ", "fmul ", "bitcast ",
        "getelementptr ",
    )
    while True:
        uses = _count_uses(lines)
        kept: list[str] = []
        dropped = False
        for l in lines:
            s = l.strip()
            md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s)
            if md and md.group(1) in initially_live and uses.get(md.group(1), 0) == 0:
                rhs = md.group(2)
                is_dead = rhs.startswith(pure_ops)
                if not is_dead and rhs.startswith("load ") and not rhs.startswith("load volatile ") and not rhs.startswith("load atomic "):
                    is_dead = True
                if not is_dead and rhs.startswith("call ") and (
                    "@llvm.bifrost.ld.uniform." in rhs
                    or "@llvm.bifrost.get.buffer.of(" in rhs
                    or "@llvm.bifrost.ld.var.sys." in rhs
                ):
                    is_dead = True
                if is_dead:
                    dropped = True
                    continue
            kept.append(l)
        lines = kept
        if not dropped:
            return lines

def _simplify_bool_identities(work: list[str]) -> tuple[list[str], bool]:
    """Mirror InstructionSimplify SimplifyOrInst / SimplifyAndInst / SimplifySelectInst
    for universal boolean identities and complements:
      - `or i1 %x, (xor i1 %x, true)` -> `true` (and commuted)
      - `and i1 %x, (xor i1 %x, true)` -> `false` (and commuted)
      - `or/and i1` with `true`/`false` constants
      - `xor i1 true/false, true` -> `false`/`true`
      - `select i1 %c, i1 true, i1 false` -> `%c`
      - `select i1 %c, i1 false, i1 true` -> `xor i1 %c, true`
      - `select i1 true/false, T %a, T %b` -> `%a`/`%b`
    """
    changed = False
    cur = list(work)
    for _ in range(8):
        step = False
        xor_not: dict[str, str] = {}
        for idx in range(len(cur)):
            s = cur[idx].strip()
            if not s:
                continue
            mx = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+([^,]+),\s*(.+)$", s)
            if mx:
                d, a, b = mx.group(1), mx.group(2).strip(), mx.group(3).strip()
                if b == "true":
                    if a == "true":
                        cur = _replace_ssa(cur, d, "false")
                        cur[idx] = ""
                        step = True
                        continue
                    if a == "false":
                        cur = _replace_ssa(cur, d, "true")
                        cur[idx] = ""
                        step = True
                        continue
                    xor_not[d] = a
                elif a == "true":
                    if b == "false":
                        cur = _replace_ssa(cur, d, "true")
                        cur[idx] = ""
                        step = True
                        continue
                    xor_not[d] = b
                continue

            mo = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(or|and)\s+i1\s+([^,]+),\s*(.+)$", s)
            if mo:
                d, op, a, b = mo.group(1), mo.group(2), mo.group(3).strip(), mo.group(4).strip()
                rep = None
                if op == "or":
                    if a == "true" or b == "true":
                        rep = "true"
                    elif a == "false":
                        rep = b
                    elif b == "false" or a == b:
                        rep = a
                    elif xor_not.get(a) == b or xor_not.get(b) == a:
                        rep = "true"
                else:
                    if a == "false" or b == "false":
                        rep = "false"
                    elif a == "true":
                        rep = b
                    elif b == "true" or a == b:
                        rep = a
                    elif xor_not.get(a) == b or xor_not.get(b) == a:
                        rep = "false"
                if rep is not None:
                    cur = _replace_ssa(cur, d, rep)
                    cur[idx] = ""
                    step = True
                continue

            ms = re.match(
                r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+([^,]+),\s*([a-z0-9_<> *]+?)\s+([^,]+),\s*([a-z0-9_<> *]+?)\s+(.+)$",
                s,
            )
            if ms:
                d, c, ty1, tv, ty2, fv = ms.groups()
                c, ty1, tv, fv = c.strip(), ty1.strip(), tv.strip(), fv.strip()
                if c == "true":
                    cur = _replace_ssa(cur, d, tv)
                    cur[idx] = ""
                    step = True
                elif c == "false":
                    cur = _replace_ssa(cur, d, fv)
                    cur[idx] = ""
                    step = True
                elif tv == fv:
                    cur = _replace_ssa(cur, d, tv)
                    cur[idx] = ""
                    step = True
                elif ty1 == "i1" and tv == "true" and fv == "false":
                    cur = _replace_ssa(cur, d, c)
                    cur[idx] = ""
                    step = True
                elif ty1 == "i1" and tv == "false" and fv == "true":
                    cur[idx] = f"  {d} = xor i1 {c}, true"
                    step = True
                continue
        if not step:
            break
        cur = _sweep_dead_arith([l for l in cur if l != ""])
        changed = True
    return cur, changed



def _fold_select_value_equivalence(work: list[str]) -> tuple[list[str], bool]:
    """InstCombinerImpl::foldSelectValueEquivalence (1-hop BinaryOperator, bitcast-transparent,
    and m_Not(Cond) condition-inversion aware).

    For %S = select i1 %C, %TV, %FV: if %TV is a single-use BinaryOperator (or only used in the
    same arm of selects with condition %C) whose operand is %X = select i1 %C, %A, %B (or %X has
    condition not(%C), or bitcast thereof), replace %X with %A (or %B for inverted cond) inside %TV.
    """
    new_work = list(work)
    changed = False
    _uses_sve = _count_uses(new_work)
    _sel_sve: dict[str, tuple[str, str, str]] = {}
    _sel_line_sve: dict[str, int] = {}
    _binop_sve: dict[str, tuple[int, str, str, str, str, str]] = {}
    _bc_sve: dict[str, tuple[str, str, str]] = {}  # dst -> (src_ty, src_val, dst_ty)
    _not_sve: dict[str, str] = {}  # dst -> src for `xor i1 %src, true`
    _binop_sve_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|fsub|add|sub|mul|shl|lshr|ashr|and|or|xor)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*)\s+([a-z0-9_<> *]+?)\s+([^,]+),\s*(.+)$"
    )
    _sel_sve_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(?:[a-z0-9_<> *]+?)\s+([^,]+),\s*(?:[a-z0-9_<> *]+?)\s+(.+)$"
    )
    _bc_sve_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+([a-z0-9_<> *]+?)\s+(%[a-zA-Z0-9_.]+)\s+to\s+([a-z0-9_<> *]+?)$")
    _not_sve_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$")
    for _isv, _lsv in enumerate(new_work):
        _ssv = _lsv.strip()
        _msv = _sel_sve_re.match(_ssv)
        if _msv:
            _sel_sve[_msv.group(1)] = (_msv.group(2), _msv.group(3).strip(), _msv.group(4).strip())
            _sel_line_sve[_msv.group(1)] = _isv
            continue
        _mnot = _not_sve_re.match(_ssv)
        if _mnot:
            _not_sve[_mnot.group(1)] = _mnot.group(2)
        _mbv = _binop_sve_re.match(_ssv)
        if _mbv:
            _binop_sve[_mbv.group(1)] = (_isv, _mbv.group(2), _mbv.group(3), _mbv.group(4).strip(), _mbv.group(5).strip(), _mbv.group(6).strip())
            continue
        _mbc = _bc_sve_re.match(_ssv)
        if _mbc:
            _bc_sve[_mbc.group(1)] = (_mbc.group(2).strip(), _mbc.group(3).strip(), _mbc.group(4).strip())

    def _match_cond(op_cond: str, outer_cond: str, pick_idx: int) -> int:
        """Return effective pick_idx (1 or 2) if op_cond matches outer_cond or its negation, else 0."""
        if op_cond == outer_cond:
            return pick_idx
        if _not_sve.get(outer_cond) == op_cond or _not_sve.get(op_cond) == outer_cond:
            return 2 if pick_idx == 1 else 1
        return 0

    def _resolve_sel_op(op_reg: str, cond_reg: str, pick_idx: int, want_ty: str) -> str:
        if op_reg in _sel_sve:
            eff = _match_cond(_sel_sve[op_reg][0], cond_reg, pick_idx)
            if eff:
                return _sel_sve[op_reg][eff]
        return op_reg

    for _sreg_v, (_sc_v, _stv_v, _sfv_v) in _sel_sve.items():
        if _uses_sve.get(_sreg_v, 0) == 0:
            continue
        for _arm_raw, _pick_idx in ((_stv_v, 1), (_sfv_v, 2)):
            if (
                _arm_raw in _bc_sve
                and _bc_sve[_arm_raw][1] in _sel_sve
                and _uses_sve.get(_bc_sve[_arm_raw][1], 0) == 1
            ):
                _eff_bc = _match_cond(_sel_sve[_bc_sve[_arm_raw][1]][0], _sc_v, _pick_idx)
                if _eff_bc:
                    _picked_arm = _sel_sve[_bc_sve[_arm_raw][1]][_eff_bc]
                    _bc_dty = _bc_sve[_arm_raw][2]
                    if _picked_arm in _bc_sve and _bc_sve[_picked_arm][0] == _bc_dty:
                        _s_li_r = _sel_line_sve.get(_sreg_v, -1)
                        if _s_li_r >= 0:
                            _orig_line = new_work[_s_li_r]
                            _ntv = _bc_sve[_picked_arm][1] if _pick_idx == 1 else _stv_v
                            _nfv = _bc_sve[_picked_arm][1] if _pick_idx == 2 else _sfv_v
                            _ms_rw = re.match(r"^(\s*%[a-zA-Z0-9_.]+\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+%[a-zA-Z0-9_.]+,\s*([a-z0-9_<> *]+?)\s+)[^,]+(,\s*[a-z0-9_<> *]+?\s+).+$", _orig_line)
                            if _ms_rw:
                                new_work[_s_li_r] = f"{_ms_rw.group(1)}{_ntv}{_ms_rw.group(3)}{_nfv}"
                                _sel_sve[_sreg_v] = (_sc_v, _ntv, _nfv)
                                changed = True
                                continue
            _arm_v = _arm_raw
            _all_same_arm_sve = (
                _arm_v in _binop_sve
                and _uses_sve.get(_arm_v, 0) == 1
            )
            if _all_same_arm_sve:
                _bi_v, _bop_v, _bfmf_v, _bty_v, _ba_v, _bb_v = _binop_sve[_arm_v]
                _nba_v = _resolve_sel_op(_ba_v, _sc_v, _pick_idx, _bty_v)
                _nbb_v = _resolve_sel_op(_bb_v, _sc_v, _pick_idx, _bty_v)
                if _nba_v != _ba_v or _nbb_v != _bb_v:
                    new_work[_bi_v] = f"  {_arm_v} = {_bop_v}{_bfmf_v} {_bty_v} {_nba_v}, {_nbb_v}"
                    _binop_sve[_arm_v] = (_bi_v, _bop_v, _bfmf_v, _bty_v, _nba_v, _nbb_v)
                    changed = True
    return new_work, changed


def _fold_dom_branch_selects(work: list[str], *, skip_binop_bc_arms: bool = False, requeued_sels: Optional[set[str]] = None) -> tuple[list[str], bool]:
    """Simplify select i1 %C, TV, FV defined in B when B ends with `br i1 %C, T, F`
    and all uses of the select lie in a single-predecessor target T (or F).

    Mirrors InstCombinerImpl::replacedSelectWithOperand / TryToSinkInstruction
    followed by SimplifySelectInst for same-block branch conditions.
    """
    blocks: list[tuple[str, Optional[str], list[str]]] = []
    cur_bid, cur_hdr, cur_body = "0", None, []
    for ln in work:
        ml = re.match(r"^(\d+):(?:\s*;.*)?$", ln.strip())
        if ml:
            blocks.append((cur_bid, cur_hdr, cur_body))
            cur_bid, cur_hdr, cur_body = ml.group(1), ln, []
        else:
            cur_body.append(ln)
    blocks.append((cur_bid, cur_hdr, cur_body))
    if len(blocks) < 2:
        return work, False

    preds: dict[str, list[str]] = {bid: [] for bid, _, _ in blocks}
    br_conds: dict[str, tuple[str, str, str]] = {}
    br_line: dict[str, int] = {}
    next_blk: dict[str, str] = {blocks[i][0]: blocks[i + 1][0] for i in range(len(blocks) - 1)}
    sels: dict[str, tuple[str, str, str, str]] = {}  # sel_reg -> (def_bid, cond, tv, fv)
    sel_line: dict[str, int] = {}
    def_blks: dict[str, str] = {}
    use_blks: dict[str, set[str]] = {}
    user_insts: dict[str, set[tuple[str, int]]] = {}
    phi_used: set[str] = set()
    for bid, _, body in blocks:
        for li, ln in enumerate(body):
            s = ln.strip()
            md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", s)
            if md:
                def_blks[md.group(1)] = bid
            ms = re.match(
                r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(?:[a-z0-9_<> *]+?)\s+([^,]+),\s*(?:[a-z0-9_<> *]+?)\s+(.+)$",
                s,
            )
            if ms:
                sels[ms.group(1)] = (bid, ms.group(2), ms.group(3).strip(), ms.group(4).strip())
                sel_line[ms.group(1)] = li
            eq_pos = s.find(" = ")
            rhs = s[eq_pos + 3:] if eq_pos != -1 else s
            if "= phi " in s:
                for tok in _REG_RE.findall(rhs):
                    phi_used.add(tok)
                    use_blks.setdefault(tok, set()).add(bid)
                    user_insts.setdefault(tok, set()).add((bid, li))
            else:
                for tok in _REG_RE.findall(rhs):
                    use_blks.setdefault(tok, set()).add(bid)
                    user_insts.setdefault(tok, set()).add((bid, li))
        if body:
            term = body[-1].strip()
            for tgt in re.findall(r"label\s+%(\d+)", term):
                if tgt in preds and bid not in preds[tgt]:
                    preds[tgt].append(bid)
            mc = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+%(\d+),\s*label\s+%(\d+)$", term)
            if mc and mc.group(2) != mc.group(3):
                br_conds[bid] = (mc.group(1), mc.group(2), mc.group(3))
                br_line[bid] = len(body) - 1

    if not sels or not br_conds:
        return work, False

    repl_map: dict[str, str] = {}
    for sreg, (def_bid, c_reg, tv, fv) in sels.items():
        if sreg in phi_used or def_bid not in br_conds:
            continue
        if (tv, fv) in (("0", "1"), ("1", "0")):
            continue
        if len(user_insts.get(sreg, ())) != 1 and not (requeued_sels and sreg in requeued_sels) and not (
            def_blks.get(c_reg) == def_bid
            and sel_line.get(sreg, -99) == br_line.get(def_bid, -1) - 1
            and next_blk.get(def_bid) in (br_conds[def_bid][1], br_conds[def_bid][2])
            and next(iter(use_blks.get(sreg, ())), None) == next_blk.get(def_bid)
            and any(
                _osr != sreg and _ob == def_bid and _oc == c_reg and (_otv == tv or _ofv == fv)
                for _osr, (_ob, _oc, _otv, _ofv) in sels.items()
            )
        ):
            continue
        bc, t_bid, f_bid = br_conds[def_bid]
        if bc != c_reg:
            continue
        ub = use_blks.get(sreg, set())
        if ub == {t_bid} and preds.get(t_bid) == [def_bid]:
            repl_map[sreg] = tv
        elif ub == {f_bid} and preds.get(f_bid) == [def_bid]:
            repl_map[sreg] = fv

    if not repl_map:
        return work, False
    if skip_binop_bc_arms:
        _bc_regs_pre = set()
        _binop_ops_pre: dict[str, tuple[str, str]] = {}
        _binop_pre_re = re.compile(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:fmul|fadd|fsub|add|sub|mul|shl|lshr|ashr|and|or|xor)"
            r"(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*\s+"
            r"(?:[a-z0-9_<> *]+?)\s+([^,]+),\s*(.+)$"
        )
        for _, _, _body in blocks:
            for _ln in _body:
                _s = _ln.strip()
                _mbc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+", _s)
                if _mbc:
                    _bc_regs_pre.add(_mbc.group(1))
                    continue
                _mbp = _binop_pre_re.match(_s)
                if _mbp:
                    _binop_ops_pre[_mbp.group(1)] = (_mbp.group(2).strip(), _mbp.group(3).strip())
        repl_map = {
            k: v for k, v in repl_map.items()
            if not (v in _binop_ops_pre and (_binop_ops_pre[v][0] in _bc_regs_pre or _binop_ops_pre[v][1] in _bc_regs_pre))
        }
        if not repl_map:
            return work, False

    # Before eliminating sreg in repl_map, apply 1-hop foldSelectValueEquivalence to its
    # chosen_arm BinaryOperator (mirroring LLVM visitSelectInst running before TryToSinkInstruction).
    _not_dom: dict[str, str] = {}
    _binop_dom: dict[str, tuple[int, int, str, str, str, str, str]] = {}
    _fma_dom: dict[str, tuple[int, int, str, str, str, str, str, str]] = {}
    _fma_dom_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half)\s+(@llvm\.fma\.(?:f32|f16))\(\3\s+([^,]+),\s*\3\s+([^,]+),\s*\3\s+([^)]+)\)$"
    )
    _bc_dom_live: set[str] = set()
    _bc_dom_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+")
    _not_dom_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$")
    _binop_dom_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|fsub|add|sub|mul|shl|lshr|ashr|and|or|xor)"
        r"((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*)\s+"
        r"([a-z0-9_<> *]+?)\s+([^,]+),\s*(.+)$"
    )
    for _bi, (_bid, _, _body) in enumerate(blocks):
        for _li, _ln in enumerate(_body):
            _s = _ln.strip()
            _mn = _not_dom_re.match(_s)
            if _mn:
                _not_dom[_mn.group(1)] = _mn.group(2)
            _mb = _binop_dom_re.match(_s)
            if _mb:
                _binop_dom[_mb.group(1)] = (_bi, _li, _mb.group(2), _mb.group(3), _mb.group(4).strip(), _mb.group(5).strip(), _mb.group(6).strip())
            _mf = _fma_dom_re.match(_s)
            if _mf:
                _fma_dom[_mf.group(1)] = (_bi, _li, _mf.group(2), _mf.group(3), _mf.group(4), _mf.group(5).strip(), _mf.group(6).strip(), _mf.group(7).strip())
            _mbc = _bc_dom_re.match(_s)
            if _mbc and len(user_insts.get(_mbc.group(1), ())) == 0:
                _bc_dom_live.add(_mbc.group(1))
    _removed_use_insts: dict[str, int] = {}
    _repl_key_locs = {
        (sels[_sr2][0], sel_line[_sr2])
        for _sr2 in repl_map
        if _sr2 in sels and _sr2 in sel_line
    }
    for _sr2, _ch2 in repl_map.items():
        if _sr2 in sels:
            _, _, _stv2, _sfv2 = sels[_sr2]
            _unchosen2 = _sfv2 if _ch2 == _stv2 else _stv2
            if _unchosen2.startswith("%"):
                _removed_use_insts[_unchosen2] = _removed_use_insts.get(_unchosen2, 0) + 1
    _bc_src_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+\S+\s+(%[a-zA-Z0-9_.]+)\s+to\s+")
    for _bi, (_bid, _, _body) in enumerate(blocks):
        for _li, _ln in enumerate(_body):
            _mbs = _bc_src_re.match(_ln.strip())
            if _mbs:
                _bcreg, _bcsrc = _mbs.group(1), _mbs.group(2)
                _bcu = user_insts.get(_bcreg, ())
                if ((not _bcu) or all(_loc in _repl_key_locs for _loc in _bcu)) and _bcreg not in repl_map.values():
                    _removed_use_insts[_bcsrc] = _removed_use_insts.get(_bcsrc, 0) + 1
                    _repl_key_locs.add((_bid, _li))
    _fma_cands: list[tuple[str, str, str, int]] = []
    for _sreg, _chosen in repl_map.items():
        if _chosen not in _binop_dom and _chosen not in _fma_dom:
            continue
        _live_u = 0
        for _ubid, _uli in user_insts.get(_chosen, ()):
            _uln = next((b[_uli] for bid2, _, b in blocks if bid2 == _ubid), "").strip()
            _md2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", _uln)
            if _md2 and _md2.group(1) in _bc_dom_live:
                continue
            _live_u += 1
        if _live_u != 1:
            continue
        _def_bid, _c_reg, _tv, _fv = sels[_sreg]
        _pick = 1 if _chosen == _tv else 2  # 1 = true arm, 2 = false arm
        if _chosen in _binop_dom:
            _repl_def_locs = set(_repl_key_locs)
            for _sr2, _ch2 in repl_map.items():
                if _sr2 in sels and _sr2 in sel_line:
                    _repl_def_locs.add((sels[_sr2][0], sel_line[_sr2]))
                if _ch2 in _binop_dom:
                    _repl_def_locs.add((blocks[_binop_dom[_ch2][0]][0], _binop_dom[_ch2][1]))
                elif _ch2 in _fma_dom:
                    _repl_def_locs.add((blocks[_fma_dom[_ch2][0]][0], _fma_dom[_ch2][1]))
            def _pick_b(_opv: str) -> str:
                _rem = len(user_insts.get(_opv, ())) - _removed_use_insts.get(_opv, 0)
                _u_opv = user_insts.get(_opv, ())
                _all_in_repl = bool(_u_opv) and all(loc in _repl_def_locs for loc in _u_opv)
                if _opv in sels and (_rem <= 1 or _all_in_repl):
                    _, _ic, _itv, _ifv = sels[_opv]
                    if _ic == _c_reg:
                        return _itv if _pick == 1 else _ifv
                    if _not_dom.get(_c_reg) == _ic or _not_dom.get(_ic) == _c_reg:
                        return _ifv if _pick == 1 else _itv
                return _opv
            _bwork = [_chosen]
            _bseen = {_chosen}
            while _bwork:
                _cur_b = _bwork.pop()
                _bi, _li, _op, _fmf, _ty, _oa, _ob = _binop_dom[_cur_b]
                _noa, _nob = _pick_b(_oa), _pick_b(_ob)
                if _noa != _oa or _nob != _ob:
                    blocks[_bi][2][_li] = f"  {_cur_b} = {_op}{_fmf} {_ty} {_noa}, {_nob}"
                    _binop_dom[_cur_b] = (_bi, _li, _op, _fmf, _ty, _noa, _nob)
                    if _noa != _oa and _oa != _nob:
                        _removed_use_insts[_oa] = _removed_use_insts.get(_oa, 0) + 1
                    if _nob != _ob and _ob != _oa and _ob != _noa:
                        _removed_use_insts[_ob] = _removed_use_insts.get(_ob, 0) + 1
                for _nxt in (_noa, _nob):
                    if _nxt in _binop_dom and _nxt not in _bseen:
                        _n_live = 0
                        for _ubid2, _uli2 in user_insts.get(_nxt, ()):
                            _uln2 = next((b[_uli2] for bid2, _, b in blocks if bid2 == _ubid2), "").strip()
                            _md3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", _uln2)
                            if _md3 and _md3.group(1) in _bc_dom_live:
                                continue
                            _n_live += 1
                        if _n_live <= 1:
                            _bseen.add(_nxt)
                            _bwork.append(_nxt)
        else:
            _fma_cands.append((_sreg, _chosen, _c_reg, _pick))
    for _sreg, _chosen, _c_reg, _pick in _fma_cands:
        _bi, _li, _ffmf, _fty, _ffn, _fa, _fb, _fc = _fma_dom[_chosen]
        def _pick_f(_opv: str) -> str:
            _rem = len(user_insts.get(_opv, ())) - _removed_use_insts.get(_opv, 0)
            if _opv in sels and _rem <= 1:
                _, _ic, _itv, _ifv = sels[_opv]
                if _ic == _c_reg:
                    return _itv if _pick == 1 else _ifv
                if _not_dom.get(_c_reg) == _ic or _not_dom.get(_ic) == _c_reg:
                    return _ifv if _pick == 1 else _itv
            return _opv
        _nfa, _nfb, _nfc = _pick_f(_fa), _pick_f(_fb), _pick_f(_fc)
        if _nfa != _fa or _nfb != _fb or _nfc != _fc:
            blocks[_bi][2][_li] = f"  {_chosen} = call{_ffmf} {_fty} {_ffn}({_fty} {_nfa}, {_fty} {_nfb}, {_fty} {_nfc})"

    out: list[str] = []
    for _, hdr, body in blocks:
        if hdr is not None:
            out.append(hdr)
        for ln in body:
            s = ln.strip()
            md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", s)
            if md and md.group(1) in repl_map:
                continue
            eq_pos = ln.find(" = ")
            lhs_p, rhs_p = (ln[:eq_pos + 3], ln[eq_pos + 3:]) if eq_pos != -1 else ("", ln)
            new_rhs = rhs_p
            for sreg, rep in repl_map.items():
                if sreg in new_rhs:
                    new_rhs = re.sub(re.escape(sreg) + r"(?![a-zA-Z0-9_.])", rep, new_rhs)
            out.append(lhs_p + new_rhs)
    return out, True


def _fold_select_to_phi(work: list[str], defer_bc_phi_blocks: bool = False) -> tuple[list[str], bool]:
    """Mirror InstCombinerImpl::foldSelectToPhi (0x22c7500) gated by
    Mali::MaliInstCombiner::shouldFoldSelectToPhi (0x227cf30).

    When `select i1 %C, T %TV, T %FV` lives in a multi-predecessor merge block BB
    whose incoming edges all have a known constant truth value for `%C` (either
    directly from `br i1 %C` in the predecessor or dominated by a single-pred
    branch target of `br i1 %C`), and at least one arm is non-constant, replace
    the select with a PHI node inserted at `BB.begin()`.
    """
    blocks: list[tuple[str, Optional[str], list[str]]] = []
    cur_bid, cur_hdr, cur_body = "0", None, []
    for ln in work:
        ml = re.match(r"^(\d+):(?:\s*;.*)?$", ln.strip())
        if ml:
            blocks.append((cur_bid, cur_hdr, cur_body))
            cur_bid, cur_hdr, cur_body = ml.group(1), ln, []
        else:
            cur_body.append(ln)
    blocks.append((cur_bid, cur_hdr, cur_body))
    if len(blocks) < 2:
        return work, False

    blk_order = [bid for bid, _, _ in blocks]
    preds: dict[str, list[str]] = {bid: [] for bid in blk_order}
    br_conds: dict[str, tuple[str, str, str]] = {}
    def_blk: dict[str, str] = {}
    phi_incomings: dict[tuple[str, str], dict[str, str]] = {}

    for bid, hdr, body in blocks:
        if hdr:
            mp = re.search(r";\s*preds\s*=\s*(.+)$", hdr)
            if mp:
                preds[bid] = [p.strip().lstrip("%") for p in mp.group(1).split(",") if p.strip()]
        for ln in body:
            s = ln.strip()
            md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s)
            if md:
                reg, rhs = md.group(1), md.group(2)
                def_blk[reg] = bid
                if rhs.startswith("phi "):
                    inc_map: dict[str, str] = {}
                    for pv, pb in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", rhs):
                        inc_map[pb] = pv.strip()
                    phi_incomings[(bid, reg)] = inc_map
        if body:
            term = body[-1].strip()
            mc = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+%(\d+),\s*label\s+%(\d+)$", term)
            if mc and mc.group(2) != mc.group(3):
                br_conds[bid] = (mc.group(1), mc.group(2), mc.group(3))

    if not br_conds:
        return work, False

    all_set = set(blk_order)
    dom: dict[str, set[str]] = {blk_order[0]: {blk_order[0]}}
    for bid in blk_order[1:]:
        dom[bid] = set(all_set)
    dch = True
    while dch:
        dch = False
        for bid in blk_order[1:]:
            ps = [p for p in preds.get(bid, []) if p in dom]
            nd = (set.intersection(*(dom[p] for p in ps)) | {bid}) if ps else {bid}
            if nd != dom[bid]:
                dom[bid] = nd
                dch = True

    not_map: dict[str, str] = {}
    for _, _, body in blocks:
        for ln in body:
            mn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", ln.strip())
            if mn:
                not_map[mn.group(1)] = mn.group(2)

    cond_branches: dict[str, list[tuple[str, str, str]]] = {}
    for b_bid, (c_reg, t_bid, f_bid) in br_conds.items():
        cond_branches.setdefault(c_reg, []).append((b_bid, t_bid, f_bid))
        if c_reg in not_map:
            cond_branches.setdefault(not_map[c_reg], []).append((b_bid, f_bid, t_bid))

    def _edge_cond_truth(pred_bid: str, succ_bid: str, c_reg: str) -> Optional[bool]:
        invert = False
        if c_reg not in cond_branches and c_reg in not_map and not_map[c_reg] in cond_branches:
            c_reg = not_map[c_reg]
            invert = True
        bc = br_conds.get(pred_bid)
        if bc is not None:
            if bc[0] == c_reg:
                if bc[1] == succ_bid:
                    return not invert
                if bc[2] == succ_bid:
                    return invert
            elif not_map.get(bc[0]) == c_reg:
                if bc[1] == succ_bid:
                    return invert
                if bc[2] == succ_bid:
                    return not invert
        p_dom = dom.get(pred_bid, set())
        for b_bid, t_bid, f_bid in cond_branches.get(c_reg, ()):
            if preds.get(t_bid) == [b_bid] and t_bid in p_dom:
                return not invert
            if preds.get(f_bid) == [b_bid] and f_bid in p_dom:
                return invert
        return None

    sel_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+(%[a-zA-Z0-9_.]+),\s*([a-z0-9_<> *]+?)\s+([^,]+),\s*([a-z0-9_<> *]+?)\s+(.+)$"
    )

    changed = False
    _s2p_repls: list[tuple[str, str]] = []
    for bi, (bid, hdr, body) in enumerate(blocks):
        ps = preds.get(bid, [])
        if len(ps) < 2 or bid in ps:
            continue
        if not body or "= phi " not in body[0]:
            continue
        if defer_bc_phi_blocks:
            # If this block still has a local `bitcast i32 %phi_in_bid to float` used by a
            # `select` in this block, defer folding selects in this block until PHI-bitcast
            # propagation converges so all selects in the block fold in exact forward order.
            _local_i32_bc: set[str] = set()
            _has_pending_bc_sel = False
            for _bln in body:
                _bs = _bln.strip()
                _mbc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _bs)
                if _mbc and (bid, _mbc.group(2)) in phi_incomings:
                    _local_i32_bc.add(_mbc.group(1))
                elif _local_i32_bc:
                    _ms_chk = sel_re.match(_bs)
                    if _ms_chk and (_ms_chk.group(4).strip() in _local_i32_bc or _ms_chk.group(6).strip() in _local_i32_bc):
                        _has_pending_bc_sel = True
                        break
            if _has_pending_bc_sel:
                continue
        li = 0
        while li < len(body):
            s = body[li].strip()
            ms = sel_re.match(s)
            if not ms:
                li += 1
                continue
            sreg, c_reg, ty1, tv, ty2, fv = ms.groups()
            tv, fv = tv.strip(), fv.strip()
            if not tv.startswith("%") and not fv.startswith("%"):
                li += 1
                continue
            if c_reg not in cond_branches and not_map.get(c_reg) not in cond_branches:
                li += 1
                continue
            edge_vals: list[tuple[str, str]] = []
            seen_t = seen_f = False
            ok = True
            for p_bid in ps:
                truth = _edge_cond_truth(p_bid, bid, c_reg)
                if truth is None:
                    ok = False
                    break
                if truth:
                    seen_t = True
                    arm = tv
                else:
                    seen_f = True
                    arm = fv
                if (bid, arm) in phi_incomings:
                    arm_val = phi_incomings[(bid, arm)].get(p_bid)
                    if arm_val is None:
                        ok = False
                        break
                    edge_vals.append((arm_val, p_bid))
                elif arm.startswith("%"):
                    arm_def = def_blk.get(arm)
                    if arm_def is None or arm_def == bid or arm_def not in dom.get(p_bid, set()):
                        ok = False
                        break
                    edge_vals.append((arm, p_bid))
                else:
                    edge_vals.append((arm, p_bid))
            if ok and seen_t and seen_f:
                _ty_s = ty1.strip()
                _ev_map = {p: v for v, p in edge_vals}
                _dup_phi = None
                for _bln_p in body:
                    _mp_e = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+([a-z0-9_<> *]+?)\s+(\[.+)$", _bln_p)
                    if not _mp_e:
                        break
                    if _mp_e.group(2).strip() == _ty_s and phi_incomings.get((bid, _mp_e.group(1))) == _ev_map:
                        _dup_phi = _mp_e.group(1)
                        break
                if _dup_phi is not None:
                    body.pop(li)
                    _s2p_repls.append((sreg, _dup_phi))
                    changed = True
                    continue
                phi_args = ", ".join(f"[ {v}, %{p} ]" for v, p in edge_vals)
                phi_line = f"  {sreg} = phi {_ty_s} {phi_args}"
                body.pop(li)
                body.insert(0, phi_line)
                phi_incomings[(bid, sreg)] = _ev_map
                changed = True
                li += 1
            else:
                li += 1

    if not changed:
        return work, False
    out: list[str] = []
    for _, hdr, body in blocks:
        if hdr is not None:
            out.append(hdr)
        out.extend(body)
    for _old_r, _new_r in _s2p_repls:
        out = _replace_ssa(out, _old_r, _new_r)
    return out, True


def _compute_sink_release_positions(
    orig_lines: list[str],
    cur_lines: list[str],
    pre_orig_lines: Optional[list[str]] = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Compute per-SSA-def original block-local position and LLVM RPO release position.

    When an instruction `%r` had >= 2 uses at the start of an iteration and drops to 1
    use because a later instruction in the same basic block was erased (DCE) or
    rewritten (e.g., foldSelectValueEquivalence), LLVM's single forward RPO scan does
    not re-queue `%r` for TryToSinkInstruction until visiting that later user. Tracking
    `release_pos[%r]` lets `_sink_single_bb_uses` respect that exact intra-block order.
    """
    orig_blk: dict[str, str] = {}
    orig_pos: dict[str, int] = {}
    orig_blk_cnt: dict[str, int] = {}
    orig_uses_in_blk: dict[str, list[tuple[int, Optional[str]]]] = {}
    orig_uses_other_blk: dict[str, list[tuple[str, int, int, Optional[str]]]] = {}
    orig_total_uses: dict[str, int] = {}
    orig_bc_src: dict[str, tuple[str, str]] = {}
    cur_b = "0"
    b_li = 0
    for gi, l in enumerate(orig_lines):
        s = l.strip()
        m_lbl = re.match(r"^(\d+):", s)
        if m_lbl:
            cur_b = m_lbl.group(1)
            b_li = 0
            continue
        md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.+)$", s)
        def_r = md.group(1) if md else None
        rhs = md.group(2) if md else s
        if def_r:
            orig_blk[def_r] = cur_b
            orig_pos[def_r] = b_li
            mbc = re.match(r"^\s*bitcast\s+\S+\s+(%[a-zA-Z0-9_.]+)\s+to\s+\S+$", rhs)
            if mbc:
                orig_bc_src[def_r] = (cur_b, mbc.group(1))
        for tok in set(_REG_RE.findall(rhs)):
            orig_total_uses[tok] = orig_total_uses.get(tok, 0) + 1
            if orig_blk.get(tok) == cur_b:
                orig_uses_in_blk.setdefault(tok, []).append((b_li, def_r))
            elif tok in orig_blk:
                orig_uses_other_blk.setdefault(tok, []).append((cur_b, b_li, gi, def_r))
        b_li += 1
        orig_blk_cnt[cur_b] = b_li

    # Map surviving defs -> their current RHS tokens, and count distinct current user instructions
    cur_def_rhs_toks: dict[str, set[str]] = {}
    cur_total_uses: dict[str, int] = {}
    for l in cur_lines:
        s = l.strip()
        if not s or re.match(r"^\d+:", s):
            continue
        md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.+)$", s)
        def_r = md.group(1) if md else None
        rhs = md.group(2) if md else s
        toks = set(_REG_RE.findall(rhs))
        if def_r:
            cur_def_rhs_toks[def_r] = toks
        for tok in toks:
            cur_total_uses[tok] = cur_total_uses.get(tok, 0) + 1

    release_pos: dict[str, int] = {}
    for reg, o_cnt in orig_total_uses.items():
        if o_cnt < 2 or cur_total_uses.get(reg, 0) != 1:
            continue
        max_drop = -1
        for u_li, u_def in orig_uses_in_blk.get(reg, ()):
            if u_def is None:
                continue
            if u_def not in cur_def_rhs_toks:
                # Erased user: if it was a bitcast, follow its erased users in the same block
                # (e.g. dead `%132 = select ... %113` erasing `%113 = bitcast %112`).
                if u_def in orig_bc_src:
                    bc_drops = [
                        bu_li for bu_li, bu_def in orig_uses_in_blk.get(u_def, ())
                        if bu_def is not None and (bu_def not in cur_def_rhs_toks or u_def not in cur_def_rhs_toks[bu_def])
                    ]
                    if bc_drops:
                        max_drop = max(max_drop, max(bc_drops))
                        continue
                max_drop = max(max_drop, u_li)
            elif reg not in cur_def_rhs_toks[u_def]:
                # Surviving user that dropped its reference to `reg` (e.g. select-of-select fold)
                max_drop = max(max_drop, u_li)
        ob_len_reg = orig_blk_cnt.get(orig_blk.get(reg, "0"), 0)
        for u_cb, u_li, u_gi, u_def in orig_uses_other_blk.get(reg, ()):
            if u_def is None:
                continue
            if u_def not in cur_def_rhs_toks or reg not in cur_def_rhs_toks[u_def]:
                max_drop = max(max_drop, ob_len_reg + 10000 + u_gi)
        if max_drop > orig_pos.get(reg, -1):
            release_pos[reg] = max_drop

    # If `PYLLVM_NEWPM_MALI_IC_PRE` simplified/erased a user (including a cross-block
    # user in a successor block or a dead bitcast whose user was simplified) before
    # `orig_lines` was captured, recover its RPO release position in O(N).
    if pre_orig_lines:
        def _parse_insts(ls: list[str]) -> list[tuple[str, int, int, Optional[str], str, str]]:
            out_i: list[tuple[str, int, int, Optional[str], str, str]] = []
            cb = "0"
            li = 0
            for gi, ln in enumerate(ls):
                st = ln.strip()
                ml = re.match(r"^(\d+):", st)
                if ml:
                    cb = ml.group(1)
                    li = 0
                    continue
                md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.+)$", st)
                dr = md.group(1) if md else None
                rh = md.group(2).strip() if md else st
                key = re.sub(r"%[a-zA-Z0-9_.]+", "%R", rh)
                out_i.append((cb, li, gi, dr, rh, key))
                li += 1
            return out_i

        p_all = _parse_insts(pre_orig_lines)
        o_all = _parse_insts(orig_lines)
        # Group by block order
        p_by_blk: list[list[tuple[str, int, int, Optional[str], str, str]]] = []
        for item in p_all:
            if not p_by_blk or p_by_blk[-1][0][0] != item[0]:
                p_by_blk.append([item])
            else:
                p_by_blk[-1].append(item)
        o_by_blk: list[list[tuple[str, int, int, Optional[str], str, str]]] = []
        for item in o_all:
            if not o_by_blk or o_by_blk[-1][0][0] != item[0]:
                o_by_blk.append([item])
            else:
                o_by_blk[-1].append(item)

        if len(p_by_blk) == len(o_by_blk):
            # O(N) greedy alignment per block (with small lookahead window = 12)
            pre_reg_to_org: dict[str, str] = {}
            pre_gi_to_org_li: dict[int, tuple[str, int]] = {}
            org_blk_len: dict[str, int] = {}
            for p_items, o_items in zip(p_by_blk, o_by_blk):
                ob = o_items[0][0]
                org_blk_len[ob] = len(o_items)
                if len(p_items) == len(o_items):
                    for pi_it, oi_it in zip(p_items, o_items):
                        if pi_it[5] == oi_it[5]:
                            pre_gi_to_org_li[pi_it[2]] = (ob, oi_it[1])
                            if pi_it[3] and oi_it[3]:
                                pre_reg_to_org[pi_it[3]] = oi_it[3]
                    continue
                def _norm_align_key(k: str) -> str:
                    if k in ("select i1 %R, i32 %R, i32 %R", "select i1 %R, float %R, float %R"):
                        return "select i1 %R, <32> %R, <32> %R"
                    return k

                import difflib as _difflib
                p_blk_defs = {it[3] for it in p_items if it[3]}
                # Pass 1: Align non-bitcast instructions via LCS so inserted/deleted
                # bitcasts (from foldSelectOpOp / optimizeBitCastFromPhi) never
                # displace select/fmul anchors.
                p_nb = [(idx, it) for idx, it in enumerate(p_items) if not it[5].startswith("bitcast ")]
                o_nb = [(idx, it) for idx, it in enumerate(o_items) if not it[5].startswith("bitcast ")]
                sm_nb = _difflib.SequenceMatcher(
                    None,
                    [_norm_align_key(it[5]) for _, it in p_nb],
                    [_norm_align_key(it[5]) for _, it in o_nb],
                    autojunk=False,
                )
                matched_p_idx: set[int] = set()
                matched_o_idx: set[int] = set()
                for tag, i1, i2, j1, j2 in sm_nb.get_opcodes():
                    if tag == "equal":
                        for k in range(i2 - i1):
                            pi_idx, p_it = p_nb[i1 + k]
                            oi_idx, o_it = o_nb[j1 + k]
                            pre_gi_to_org_li[p_it[2]] = (ob, o_it[1])
                            if p_it[3] and o_it[3]:
                                pre_reg_to_org[p_it[3]] = o_it[3]
                            matched_p_idx.add(pi_idx)
                            matched_o_idx.add(oi_idx)

                # Pass 2: Align bitcast instructions using operand-verified matching
                # so deleted multi-use bitcasts (e.g. folded phi bitcasts) never
                # alias surviving single-use bitcasts.
                p_bcs = [(idx, it) for idx, it in enumerate(p_items) if it[5].startswith("bitcast ")]
                o_bcs = [(idx, it) for idx, it in enumerate(o_items) if it[5].startswith("bitcast ")]
                used_p_bcs: set[int] = set()
                for oi_idx, o_it in o_bcs:
                    o_ops = set(_REG_RE.findall(o_it[4]))
                    best_pi = None
                    # First preference: exact key + mapped intra-block operand match
                    for pi_idx, p_it in p_bcs:
                        if pi_idx in used_p_bcs or p_it[5] != o_it[5]:
                            continue
                        p_ops = [r for r in _REG_RE.findall(p_it[4]) if r in p_blk_defs]
                        if p_ops and all(pre_reg_to_org.get(po) in o_ops for po in p_ops):
                            best_pi = (pi_idx, p_it)
                            break
                    # Second preference: external-operand bitcast with identical key
                    if best_pi is None:
                        for pi_idx, p_it in p_bcs:
                            if pi_idx in used_p_bcs or p_it[5] != o_it[5]:
                                continue
                            p_ops = [r for r in _REG_RE.findall(p_it[4]) if r in p_blk_defs]
                            if not p_ops:
                                best_pi = (pi_idx, p_it)
                                break
                    if best_pi is not None:
                        pi_idx, p_it = best_pi
                        used_p_bcs.add(pi_idx)
                        pre_gi_to_org_li[p_it[2]] = (ob, o_it[1])
                        if p_it[3] and o_it[3]:
                            pre_reg_to_org[p_it[3]] = o_it[3]

            # Build global uses and bitcast map in p_all
            p_uses_all: dict[str, list[tuple[str, int, int, Optional[str]]]] = {}
            p_bc_src_all: dict[str, str] = {}
            p_def_blk: dict[str, str] = {}
            for cb, li, gi, dr, rh, _ in p_all:
                if dr:
                    p_def_blk[dr] = cb
                    mbc = re.match(r"^bitcast\s+\S+\s+(%[a-zA-Z0-9_.]+)\s+to\s+\S+$", rh)
                    if mbc:
                        p_bc_src_all[dr] = mbc.group(1)
                for tok in set(_REG_RE.findall(rh)):
                    p_uses_all.setdefault(tok, []).append((cb, li, gi, dr))

            # Build surviving RHS tokens in orig_lines
            org_def_toks: dict[str, set[str]] = {}
            for _, _, _, dr, rh, _ in o_all:
                if dr:
                    org_def_toks[dr] = set(_REG_RE.findall(rh))

            for cb, li, gi, pr, _, _ in p_all:
                if not pr or pr not in pre_reg_to_org:
                    continue
                orr = pre_reg_to_org[pr]
                uses_pr = p_uses_all.get(pr, ())
                if len(uses_pr) < 2:
                    continue
                target_orr = orr
                if cur_total_uses.get(orr, 0) != 1:
                    # Only transfer release_pos to a bitcast user when `orr` itself was folded
                    # away (0 remaining uses), never when `orr` is still multi-use and its
                    # single-use bitcast was already sinkable on iteration 1.
                    if cur_total_uses.get(orr, 0) == 0:
                        _bc_users = [
                            ud for _, ud in orig_uses_in_blk.get(orr, ())
                            if ud and ud in orig_bc_src and orig_bc_src[ud][1] == orr
                        ]
                        if len(_bc_users) == 1 and cur_total_uses.get(_bc_users[0], 0) == 1:
                            target_orr = _bc_users[0]
                        else:
                            continue
                    else:
                        continue
                max_drop_score = -1
                ob_len = org_blk_len.get(orig_blk.get(orr, cb), 0)
                for u_cb, u_li, u_gi, u_dr in uses_pr:
                    dropped = False
                    drop_cb, drop_li, drop_gi = u_cb, u_li, u_gi
                    if u_dr and u_dr not in pre_reg_to_org:
                        dropped = True
                        if u_dr in p_bc_src_all:
                            bc_u = p_uses_all.get(u_dr, ())
                            if bc_u:
                                last_u = max(bc_u, key=lambda x: x[2])
                                drop_cb, drop_li, drop_gi = last_u[0], last_u[1], last_u[2]
                    elif u_dr and u_dr in pre_reg_to_org:
                        o_udr = pre_reg_to_org[u_dr]
                        if orr not in org_def_toks.get(o_udr, ()):
                            dropped = True
                    if dropped:
                        if drop_cb == cb:
                            score = pre_gi_to_org_li.get(drop_gi, (cb, drop_li))[1]
                        else:
                            # Cross-block release in a later block: strictly after all
                            # intra-block positions, ordered by global pre-IR line index.
                            score = ob_len + 10000 + drop_gi
                        if score > max_drop_score:
                            max_drop_score = score
                if max_drop_score > orig_pos.get(target_orr, -1):
                    release_pos[target_orr] = max(release_pos.get(target_orr, -1), max_drop_score)
    return orig_pos, release_pos


def _sink_single_bb_uses(
    work: list[str],
    orig_pos: Optional[dict[str, int]] = None,
    release_pos: Optional[dict[str, int]] = None,
    cross_bb_une_regs: Optional[set[str]] = None,
    deferred_out: Optional[dict[tuple[int, str], int]] = None,
) -> tuple[list[str], bool]:
    """Mirror InstCombinerImpl::TryToSinkInstruction for single-pred successor blocks.

    When an instruction in block B0 is used exclusively inside a single successor
    block B1 whose sole predecessor is B0 (`preds = %<B0>`), and sinking is legal
    (pure arithmetic/cast/gep or a load with no intervening stores/calls in B0),
    sink the instruction and its single-use operand chain to the top of B1.
    """
    # Partition lines into basic blocks: (label_id, header_line_or_None, [body_lines])
    blocks: list[tuple[str, Optional[str], list[str]]] = []
    cur_id = "0"
    cur_hdr: Optional[str] = None
    cur_body: list[str] = []
    for l in work:
        s = l.strip()
        m_lbl = re.match(r"^(\d+):(.*)$", s)
        if m_lbl:
            blocks.append((cur_id, cur_hdr, cur_body))
            cur_id = m_lbl.group(1)
            cur_hdr = l
            cur_body = []
        else:
            cur_body.append(l)
    blocks.append((cur_id, cur_hdr, cur_body))
    if len(blocks) <= 1:
        return work, False

    # Build predecessor map, single_pred map, dominators, and loop-body block set
    single_pred: dict[str, str] = {}
    all_preds: dict[str, list[str]] = {bid: [] for bid, _, _ in blocks}
    for bid, hdr, _ in blocks:
        if hdr:
            mp = re.search(r";\s*preds\s*=\s*(.+)$", hdr)
            if mp:
                preds = [p.strip().lstrip("%") for p in mp.group(1).split(",") if p.strip()]
                all_preds[bid] = preds
                if len(preds) == 1:
                    single_pred[bid] = preds[0]

    blk_order = [bid for bid, _, _ in blocks]
    all_set = set(blk_order)
    dom: dict[str, set[str]] = {blk_order[0]: {blk_order[0]}}
    for bid in blk_order[1:]:
        dom[bid] = set(all_set)
    _dch = True
    while _dch:
        _dch = False
        for bid in blk_order[1:]:
            ps = [p for p in all_preds.get(bid, []) if p in dom]
            nd = (set.intersection(*(dom[p] for p in ps)) | {bid}) if ps else {bid}
            if nd != dom[bid]:
                dom[bid] = nd
                _dch = True

    # Identify blocks inside natural loops (backedge p -> h where h dominates p)
    loop_blks: set[str] = set()
    for h in blk_order:
        for p in all_preds.get(h, []):
            if h in dom.get(p, set()):
                loop_blks.add(h)
                stack = [p]
                while stack:
                    cur = stack.pop()
                    if cur not in loop_blks:
                        loop_blks.add(cur)
                        for pp in all_preds.get(cur, []):
                            stack.append(pp)

    if not single_pred and len(blocks) <= 1:
        return work, False

    changed = False
    pending_stack: list[tuple[str, int]] = []
    _sank_bc_tgts: set[int] = set()
    _orig_pos = orig_pos or {}
    _release_pos = release_pos or {}

    def _eff_pos_of(reg: str, li: int) -> int:
        base = _orig_pos.get(reg, li)
        rel = _release_pos.get(reg, -1)
        return rel if rel > base else base
    sinkable_pure = ("add ", "sub ", "mul ", "shl ", "lshr ", "ashr ", "and ", "or ", "xor ",
                     "zext ", "sext ", "trunc ", "fpext ", "fptrunc ", "bitcast ", "getelementptr ",
                     "select ", "fmul ", "fadd ", "fsub ", "fneg ", "fcmp ", "icmp ")

    while True:
        # Map every SSA reg -> (block_idx, line_idx) and collect uses per block_idx
        blk_id_to_idx = {bid: bi for bi, (bid, _, _) in enumerate(blocks)}
        def_loc: dict[str, tuple[int, int]] = {}
        use_blocks: dict[str, set[int]] = {}
        use_counts: dict[str, int] = {}
        user_locs: dict[str, set[tuple[int, int]]] = {}
        phi_used_regs: set[str] = set()
        for bi, (_, _, body) in enumerate(blocks):
            for li, l in enumerate(body):
                s = l.strip()
                md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.+)$", s)
                rhs = md.group(2) if md else s
                if md:
                    def_loc[md.group(1)] = (bi, li)
                if md and rhs.strip().startswith("phi "):
                    # Upstream TryToSinkInstruction: PHI incoming [ %val, %PredBB ] uses %val in %PredBB
                    for pv, pb in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", rhs):
                        pb_idx = blk_id_to_idx.get(pb, bi)
                        for tok in _REG_RE.findall(pv):
                            use_blocks.setdefault(tok, set()).add(pb_idx)
                            use_counts[tok] = use_counts.get(tok, 0) + 1
                            user_locs.setdefault(tok, set()).add((bi, li))
                            phi_used_regs.add(tok)
                else:
                    for tok in _REG_RE.findall(rhs):
                        use_blocks.setdefault(tok, set()).add(bi)
                        use_counts[tok] = use_counts.get(tok, 0) + 1
                        user_locs.setdefault(tok, set()).add((bi, li))

        _sinkable_calls = (
            "@llvm.bifrost.ld.attr.",
            "@llvm.bifrost.ld.var.",
            "@llvm.bifrost.get.attribute.index",
            "@llvm.bifrost.get.workgroup.id",
            "@llvm.bifrost.get.buffer.of",
            "@llvm.bifrost.ld.uniform.",
            "@llvm.bifrost.get.uniform.buffer.offset.",
            "@llvm.bifrost.default.uniform.buffer",
            "@llvm.fabs.",
            "@llvm.fma.",
            "@llvm.maxnum.",
            "@llvm.minnum.",
            "@llvm.maximum.",
            "@llvm.minimum.",
            "@llvm.floor.",
            "@llvm.trunc.",
            "@llvm.bifrost.recip.fast.",
            "@llvm.bifrost.sqrt.fast.",
            "@llvm.bifrost.rsqrt.fast.",
            "@llvm.bifrost.log2.fast.",
            "@llvm.bifrost.exp2.fast.",
            "@llvm.bifrost.sitofp.te.",
            "@llvm.bifrost.uitofp.te.",
            "@llvm.bifrost.isnan.",
            "@llvm.bifrost.texture.",
            "@llvm.abs.",
            "@llvm.bifrost.cos.gles.",
            "@llvm.bifrost.sin.gles.",
        )

        def _try_sink_at(bi: int, li: int) -> Optional[list[str]]:
            bid, _, body = blocks[bi]
            s = body[li].strip()
            md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s)
            if not md:
                return None
            reg, rhs = md.group(1), md.group(2)
            ub = use_blocks.get(reg)
            if not ub or len(ub) != 1:
                return None
            tgt_bi = next(iter(ub))
            if tgt_bi == bi:
                return None
            tgt_bid = blocks[tgt_bi][0]
            if single_pred.get(tgt_bid) != bid:
                return None
            is_pure = ((rhs.startswith(sinkable_pure) or rhs.startswith("extractelement ")) and len(user_locs.get(reg, ())) == 1) or (cross_bb_une_regs is not None and reg in cross_bb_une_regs)
            is_pure_call = rhs.startswith("call ") and any(k in rhs for k in _sinkable_calls) and "@llvm.bifrost.texture.conv." not in rhs and len(user_locs.get(reg, ())) == 1
            is_load = rhs.startswith("load ") and reg not in phi_used_regs and len(user_locs.get(reg, ())) == 1
            if not (is_pure or is_load or is_pure_call):
                return None
            if is_load:
                later = body[li + 1 :]
                if any(x.strip().startswith("store ") or "call void " in x for x in later):
                    return None
            elif is_pure_call and "@llvm.bifrost.texture." in rhs:
                later = body[li + 1 :]
                if any(
                    x.strip().startswith("store ")
                    or ("call void " in x and "@llvm.bifrost.st.cvt." not in x)
                    for x in later
                ):
                    return None
            line_to_move = body.pop(li)
            tgt_body = blocks[tgt_bi][2]
            ins_pos = 0
            while ins_pos < len(tgt_body) and "= phi " in tgt_body[ins_pos]:
                ins_pos += 1
            tgt_body.insert(ins_pos, line_to_move)
            return _REG_RE.findall(rhs)

        sank_any = False
        # Upstream InstCombine LIFO worklist: first try operands pushed by the previous sink
        while pending_stack:
            cand, cur_ep = pending_stack.pop()
            loc = def_loc.get(cand)
            if loc is not None:
                cand_ep = _eff_pos_of(cand, loc[1])
                cand_is_fneg = " = fneg " in blocks[loc[0]][2][loc[1]]
                if _release_pos and cand in _release_pos and cand_ep > cur_ep and not cand_is_fneg:
                    continue
                ops = _try_sink_at(loc[0], loc[1])
                if ops is not None:
                    pending_stack.extend((op, cur_ep) for op in ops)
                    sank_any = True
                    changed = True
                    break
        if not sank_any:
            for _allow_xblk_rel in (False, True):
                for bi, (bid, _, body) in enumerate(blocks):
                    if _release_pos:
                        order = sorted(
                            range(len(body)),
                            key=lambda li: (
                                _eff_pos_of(
                                    (r := m.group(1) if (m := re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", body[li].strip())) else ""),
                                    li,
                                ),
                                1 if r in _release_pos else 0,
                                li,
                            ),
                        )
                    else:
                        order = range(len(body))
                    for li in order:
                        s_li = body[li].strip()
                        m_li = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", s_li)
                        r_li = m_li.group(1) if m_li else ""
                        ep_li = _eff_pos_of(r_li, li) if r_li else li
                        _is_xblk_rel = bool(r_li and _release_pos and _release_pos.get(r_li, -1) >= 10000)
                        if _is_xblk_rel and not _allow_xblk_rel:
                            continue
                        if (
                            _is_xblk_rel
                            and len(use_blocks.get(r_li, ())) == 1
                            and next(iter(use_blocks[r_li])) in _sank_bc_tgts
                        ):
                            if deferred_out is not None:
                                _dmd_s = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s_li)
                                if _dmd_s:
                                    deferred_out[(bi, re.sub(r"%[a-zA-Z0-9_.]+", "%R", _dmd_s.group(2)))] = _release_pos[r_li]
                            continue
                        _is_bc_li = " = bitcast " in s_li
                        _tgt_bi_li = next(iter(use_blocks[r_li])) if (r_li and len(use_blocks.get(r_li, ())) == 1) else -1
                        ops = _try_sink_at(bi, li)
                        if ops is not None and _is_bc_li and _tgt_bi_li >= 0:
                            _sank_bc_tgts.add(_tgt_bi_li)
                        if ops is not None:
                            pending_stack.extend((op, ep_li) for op in ops)
                            sank_any = True
                            changed = True
                            break
                    if sank_any:
                        break
                if sank_any:
                    break
        if not sank_any:
            break

    if not changed:
        return work, False
    out: list[str] = []
    for _, hdr, body in blocks:
        if hdr is not None:
            out.append(hdr)
        out.extend(body)
    return out, True




def _fold_select_bitcast_op_op(lines: list[str]) -> tuple[list[str], bool]:
    """InstCombinerImpl::foldSelectOpOp for BitCastInst (multi-use select).

    Folds `select i1 %c, DstTy (bitcast SrcTy %a to DstTy), DstTy (bitcast SrcTy %b to DstTy)`
    into `bitcast SrcTy (select i1 %c, SrcTy %a, SrcTy %b) to DstTy` whenever at least one
    bitcast arm has a single use, even when the select itself has multiple uses.
    """
    bc_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+([a-z0-9_<> *]+?)\s+(%[a-zA-Z0-9_.]+)\s+to\s+([a-z0-9_<> *]+?)$")
    sel_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+(%[a-zA-Z0-9_.]+)$")
    uses = _count_uses(lines)
    bc_defs: dict[str, tuple[str, str, str]] = {}
    sel_conds: dict[str, str] = {}
    phi_used: set[str] = set()
    for ln in lines:
        s = ln.strip()
        m = bc_re.match(s)
        if m:
            bc_defs[m.group(1)] = (m.group(2).strip(), m.group(3), m.group(4).strip())
            continue
        ms0 = sel_re.match(s)
        if ms0:
            sel_conds[ms0.group(1)] = ms0.group(2)
            continue
        if "= phi " in s:
            rhs = s.split("=", 1)[1]
            for rm in re.finditer(r"%[a-zA-Z0-9_.]+", rhs):
                phi_used.add(rm.group(0))
    changed = False
    out = list(lines)
    for idx, ln in enumerate(out):
        ms = sel_re.match(ln.strip())
        if not ms:
            continue
        dst, cond, ty1, tv, ty2, fv = ms.groups()
        if ty1 != ty2 or uses.get(dst, 0) < 2:
            continue
        if tv not in bc_defs or fv not in bc_defs:
            continue
        sty1, a, dty1 = bc_defs[tv]
        sty2, b, dty2 = bc_defs[fv]
        if sty1 != sty2 or dty1 != ty1 or dty2 != ty1:
            continue
        # RE: MaliInstCombiner::foldSelectOpOp (0x0227d910) requires BOTH arms single-use
        if uses.get(tv, 0) != 1 or uses.get(fv, 0) != 1:
            continue
        if sel_conds.get(a) == cond or sel_conds.get(b) == cond:
            continue
        if dst in phi_used:
            continue
        tmp = f"%_fsbc_{idx}"
        out[idx] = f"  {tmp} = select i1 {cond}, {sty1} {a}, {sty1} {b}\n  {dst} = bitcast {sty1} {tmp} to {ty1}"
        changed = True
    if changed:
        out = [sub for ln in out for sub in ln.split("\n") if sub]
    return out, changed


def _fold_add_nuw_nsw_and_minmax(lines: list[str]) -> tuple[list[str], bool]:
    """Infer nuw/nsw on adds of known non-negative smax(X, >=0) values, and apply
    moveAddAfterMinMax (0x22c5c80), foldSPFofSPF (0x22c12d0), and FoldOpIntoSelect(add).
    """
    icmp_c_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(sgt|sge|slt|sle|ugt|uge|ult|ule)\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$")
    sel_c_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+([^,]+),\s*i32\s+(.+)$")
    add_c_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add((?:\s+(?:nuw|nsw))*)\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$")

    def _classify_spf(pred: str, x: str, c: int, tv: str, fv: str) -> Optional[tuple[str, str, int]]:
        if tv == x and fv == str(c):
            if pred in ("sgt", "sge"):
                return ("smax", x, c)
            if pred in ("slt", "sle"):
                return ("smin", x, c)
            if pred in ("ugt", "uge"):
                return ("umax", x, c)
            if pred in ("ult", "ule"):
                return ("umin", x, c)
        elif fv == x and tv == str(c):
            if pred in ("slt", "sle"):
                return ("smax", x, c)
            if pred in ("sgt", "sge"):
                return ("smin", x, c)
            if pred in ("ult", "ule"):
                return ("umax", x, c)
            if pred in ("ugt", "uge"):
                return ("umin", x, c)
        return None

    out = list(lines)
    changed = False
    uses = _count_uses(out)

    icmps: dict[str, tuple[int, str, str, int]] = {}
    spfs: dict[str, tuple[int, str, str, int, str]] = {}
    nonneg: set[str] = set()
    adds: dict[str, tuple[int, str, str, int]] = {}
    sels: dict[str, tuple[int, str, str, str]] = {}

    for idx, ln in enumerate(out):
        s = ln.strip()
        mi = icmp_c_re.match(s)
        if mi:
            icmps[mi.group(1)] = (idx, mi.group(2), mi.group(3), int(mi.group(4)))
            continue
        ms = sel_c_re.match(s)
        if ms:
            sdst, sc, stv, sfv = ms.group(1), ms.group(2), ms.group(3).strip(), ms.group(4).strip()
            sels[sdst] = (idx, sc, stv, sfv)
            if sc in icmps:
                _, pred, x, c = icmps[sc]
                spf = _classify_spf(pred, x, c, stv, sfv)
                if spf is not None:
                    flav, sx, sc_val = spf
                    spfs[sdst] = (idx, flav, sx, sc_val, sc)
                    if flav == "smax" and sc_val >= 0:
                        nonneg.add(sdst)
            continue
        ma = add_c_re.match(s)
        if ma:
            adst, aflags, alhs, ac = ma.group(1), ma.group(2), ma.group(3), int(ma.group(4))
            adds[adst] = (idx, aflags, alhs, ac)
            if alhs in nonneg:
                has_nuw = "nuw" in aflags
                has_nsw = "nsw" in aflags
                new_nuw = has_nuw or (0 < ac <= 0x7FFFFFFF)
                new_nsw = has_nsw or (-0x80000000 <= ac < 0)
                if new_nuw != has_nuw or new_nsw != has_nsw:
                    fstr = (" nuw" if new_nuw else "") + (" nsw" if new_nsw else "")
                    out[idx] = f"  {adst} = add{fstr} i32 {alhs}, {ac}"
                    adds[adst] = (idx, fstr, alhs, ac)
                    changed = True

    _spf_pred = {"smax": "sgt", "smin": "slt", "umax": "ugt", "umin": "ult"}
    for sdst, (sidx, flav, sx, c2, cmp_r) in list(spfs.items()):
        if sx not in adds or uses.get(sx, 0) != 2 or uses.get(cmp_r, 0) != 1:
            continue
        aidx, aflags, base_x, c1 = adds[sx]
        if flav in ("smax", "smin"):
            if "nsw" not in aflags:
                continue
            diff = c2 - c1
            if not (-0x80000000 <= diff <= 0x7FFFFFFF):
                continue
            ov_flag = "nsw"
        else:
            if "nuw" not in aflags:
                continue
            if (c2 & 0xFFFFFFFF) < (c1 & 0xFFFFFFFF):
                continue
            diff = (c2 - c1) & 0xFFFFFFFF
            ov_flag = "nuw"
        cidx = icmps[cmp_r][0]
        new_cmp = f"%_mm_c_{sidx}"
        new_sel = f"%_mm_s_{sidx}"
        pred = _spf_pred[flav]
        out[aidx] = ""
        out[cidx] = ""
        out[sidx] = (
            f"  {new_cmp} = icmp {pred} i32 {base_x}, {diff}\n"
            f"  {new_sel} = select i1 {new_cmp}, i32 {base_x}, i32 {diff}\n"
            f"  {sdst} = add {ov_flag} i32 {new_sel}, {c1}"
        )
        changed = True

    if changed:
        out = [sub for ln in out for sub in ln.split("\n") if sub]
        return out, True

    for sdst, (sidx, flav, sx, c_out, cmp_r) in list(spfs.items()):
        if sx not in spfs:
            continue
        _, in_flav, y, c_in, _ = spfs[sx]
        if in_flav != flav:
            continue
        can_fold = False
        if flav == "smax" and c_out > c_in:
            can_fold = True
        elif flav == "smin" and c_out < c_in:
            can_fold = True
        elif flav == "umax" and (c_out & 0xFFFFFFFF) > (c_in & 0xFFFFFFFF):
            can_fold = True
        elif flav == "umin" and (c_out & 0xFFFFFFFF) < (c_in & 0xFFFFFFFF):
            can_fold = True
        if can_fold:
            _, sc, stv, sfv = sels[sdst]
            ntv = y if stv == sx else stv
            nfv = y if sfv == sx else sfv
            out[sidx] = f"  {sdst} = select i1 {sc}, i32 {ntv}, i32 {nfv}"
            changed = True

    if changed:
        return out, True

    for adst, (aidx, aflags, alhs, c1) in list(adds.items()):
        if alhs not in sels or uses.get(alhs, 0) != 1:
            continue
        sidx, sc, stv, sfv = sels[alhs]
        if stv.startswith("%") and re.match(r"^-?\d+$", sfv):
            c_out = int(sfv)
            c_new = c_out + c1
            if -0x80000000 <= c_new <= 0x7FFFFFFF:
                tmp_add = f"%_fas_{aidx}"
                out[sidx] = ""
                out[aidx] = (
                    f"  {tmp_add} = add{aflags} i32 {stv}, {c1}\n"
                    f"  {adst} = select i1 {sc}, i32 {tmp_add}, i32 {c_new}"
                )
                changed = True
        elif sfv.startswith("%") and re.match(r"^-?\d+$", stv):
            c_out = int(stv)
            c_new = c_out + c1
            if -0x80000000 <= c_new <= 0x7FFFFFFF:
                tmp_add = f"%_fas_{aidx}"
                out[sidx] = ""
                out[aidx] = (
                    f"  {tmp_add} = add{aflags} i32 {sfv}, {c1}\n"
                    f"  {adst} = select i1 {sc}, i32 {c_new}, i32 {tmp_add}"
                )
                changed = True

    if changed:
        out = [sub for ln in out for sub in ln.split("\n") if sub]
    return out, changed


def _fold_sub_and_neg_mul(lines: list[str]) -> tuple[list[str], bool]:
    """InstCombinerImpl::visitSub / visitMul / visitAdd negation & sub-of-sub folds:
    1. `mul iN %x, (sub iN 0, %y)` (single-use neg) -> `mul iN %x, %y` + `sub iN 0, %mul`
    2. `add iN (sub iN 0, %a), (sub iN C, %b)` (single-use subs) -> `add iN %b, %a` + `sub iN C, %add`
    3. `sub iN (sub iN C, %x), %y` (single-use inner sub) -> `add iN %x, %y` + `sub iN C, %add`
    """
    sub_c_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(-?\d+),\s*(%[a-zA-Z0-9_.]+)$")
    sub_r_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$")
    mul_r_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$")
    add_r_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$")

    out = list(lines)
    uses = _count_uses(out)
    sub_c: dict[str, tuple[int, str, int, str]] = {}
    changed = False

    for idx, ln in enumerate(out):
        s = ln.strip()
        msc = sub_c_re.match(s)
        if msc:
            sub_c[msc.group(1)] = (idx, msc.group(2), int(msc.group(3)), msc.group(4))
            continue
        mm = mul_r_re.match(s)
        if mm:
            mdst, mty, ma, mb = mm.groups()
            if mb in sub_c and sub_c[mb][2] == 0 and sub_c[mb][1] == mty and uses.get(mb, 0) == 1:
                sidx, _, _, y = sub_c[mb]
                tmp = f"%_nmul_{idx}"
                out[sidx] = ""
                out[idx] = f"  {tmp} = mul {mty} {ma}, {y}\n  {mdst} = sub {mty} 0, {tmp}"
                changed = True
                continue
            if ma in sub_c and sub_c[ma][2] == 0 and sub_c[ma][1] == mty and uses.get(ma, 0) == 1:
                sidx, _, _, x = sub_c[ma]
                tmp = f"%_nmul_{idx}"
                out[sidx] = ""
                out[idx] = f"  {tmp} = mul {mty} {x}, {mb}\n  {mdst} = sub {mty} 0, {tmp}"
                changed = True
                continue
        mad = add_r_re.match(s)
        if mad:
            adst, aty, aa, ab = mad.groups()
            if aa in sub_c and ab in sub_c and uses.get(aa, 0) == 1 and uses.get(ab, 0) == 1:
                ia, tya, ca, xa = sub_c[aa]
                ib, tyb, cb, xb = sub_c[ab]
                if tya == aty and tyb == aty and (ca == 0 or cb == 0) and (ca != 0 or cb != 0):
                    if ca == 0:
                        c_val, first, second = cb, xb, xa
                    else:
                        c_val, first, second = ca, xa, xb
                    tmp = f"%_asub_{idx}"
                    out[ia] = ""
                    out[ib] = ""
                    out[idx] = f"  {tmp} = add {aty} {first}, {second}\n  {adst} = sub {aty} {c_val}, {tmp}"
                    changed = True
                    continue
        msr = sub_r_re.match(s)
        if msr:
            sdst, sty, sa, sb = msr.groups()
            if sa in sub_c and uses.get(sa, 0) == 1:
                ia, tya, ca, xa = sub_c[sa]
                if tya == sty:
                    tmp = f"%_ssub_{idx}"
                    out[ia] = ""
                    out[idx] = f"  {tmp} = add {sty} {xa}, {sb}\n  {sdst} = sub {sty} {ca}, {tmp}"
                    changed = True
                    continue

    if changed:
        out = [sub for ln in out for sub in ln.split("\n") if sub]
    return out, changed


def _shrink_demanded_and_masks(ir_text: str) -> tuple[str, bool]:
    """Mirror InstCombinerImpl::ShrinkDemandedConstant (0x22931d0) on `and i32 %x, -M`
    using LLVM's exact depth-6 recursive computeKnownBits + KnownBits::computeForAddCarry.
    Runs post-fixed-point so in-place constant narrowing does not spuriously re-trigger
    nuw/nsw inference on downstream `add` users.
    """
    if " = and i32 " not in ir_text:
        return ir_text, False
    lines = ir_text.splitlines()
    _M32 = 0xFFFFFFFF
    kb_defs: dict[str, tuple] = {}

    def _kb_add(kz_a: int, ko_a: int, kz_b: int, ko_b: int) -> tuple[int, int]:
        max_a = (~kz_a) & _M32
        max_b = (~kz_b) & _M32
        min_a = ko_a & _M32
        min_b = ko_b & _M32
        carry_max = ((max_a + max_b) ^ max_a ^ max_b) & _M32
        carry_min = ((min_a + min_b) ^ min_a ^ min_b) & _M32
        ckz = (~carry_max) & _M32
        cko = carry_min & _M32
        kz = ((kz_a & kz_b & ckz) | (ko_a & ko_b & ckz) | (kz_a & ko_b & cko) | (ko_a & kz_b & cko)) & _M32
        ko = ((ko_a & kz_b & ckz) | (kz_a & ko_b & ckz) | (kz_a & kz_b & cko) | (ko_a & ko_b & cko)) & _M32
        return kz, ko

    def _compute_kb(reg: str, depth: int = 0) -> tuple[int, int]:
        if depth >= 6:
            return 0, 0
        info = kb_defs.get(reg)
        if info is None:
            return 0, 0
        kind = info[0]
        if kind == "zext":
            w = info[1]
            return (~((1 << w) - 1)) & _M32, 0
        if kind == "shl":
            _, sx, sk = info
            kzx, kox = _compute_kb(sx, depth + 1)
            if sk == 0:
                return kzx, kox
            return (((kzx << sk) | ((1 << sk) - 1)) & _M32), ((kox << sk) & _M32)
        if kind == "lshr":
            _, sx, sk = info
            kzx, kox = _compute_kb(sx, depth + 1)
            if sk == 0:
                return kzx, kox
            top = (~((1 << (32 - sk)) - 1)) & _M32
            return ((kzx >> sk) | top) & _M32, (kox >> sk) & _M32
        if kind == "add_c":
            _, sx, c = info
            kzx, kox = _compute_kb(sx, depth + 1)
            return _kb_add(kzx, kox, (~c) & _M32, c)
        if kind == "add_r":
            _, sa, sb = info
            kza, koa = _compute_kb(sa, depth + 1)
            kzb, kob = _compute_kb(sb, depth + 1)
            return _kb_add(kza, koa, kzb, kob)
        if kind == "and_c":
            _, sx, m = info
            kzx, kox = _compute_kb(sx, depth + 1)
            return (kzx | ((~m) & _M32)) & _M32, (kox & m) & _M32
        return 0, 0

    changed = False
    for idx, ln in enumerate(lines):
        s = ln.strip()
        mz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i(1|8|16)\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", s)
        if mz:
            kb_defs[mz.group(1)] = ("zext", int(mz.group(2)))
            continue
        mls = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if mls and 0 <= int(mls.group(3)) < 32:
            kb_defs[mls.group(1)] = ("lshr", mls.group(2), int(mls.group(3)))
            continue
        mar = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", s)
        if mar:
            kb_defs[mar.group(1)] = ("add_r", mar.group(2), mar.group(3))
            continue
        msh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if msh and 0 <= int(msh.group(3)) < 32:
            kb_defs[msh.group(1)] = ("shl", msh.group(2), int(msh.group(3)))
            continue
        mad = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if mad:
            kb_defs[mad.group(1)] = ("add_c", mad.group(2), int(mad.group(3)) & _M32)
            continue
        man = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", s)
        if man:
            nd, nx, nm = man.group(1), man.group(2), int(man.group(3))
            um = nm & _M32
            kb_defs[nd] = ("and_c", nx, um)
            if nm < 0:
                kzx, _ = _compute_kb(nx, 1)
                if kzx:
                    new_u = um & (~kzx) & _M32
                    if new_u != um:
                        new_s = new_u - 0x100000000 if new_u >= 0x80000000 else new_u
                        lines[idx] = f"  {nd} = and i32 {nx}, {new_s}"
                        kb_defs[nd] = ("and_c", nx, new_u)
                        changed = True
            continue
    if not changed:
        return ir_text, False
    return "\n".join(lines) + ("\n" if ir_text.endswith("\n") else ""), True


def run_mali_ic(ir_text: str, *, after_pilot: bool = False) -> tuple[str, bool]:
    """Run MaliIC instruction-combining rules on @__start to fixed point (InstCombinerImpl::run)."""
    any_changed = False
    cur = ir_text
    pre_orig_ir: Optional[str] = None
    try:
        from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC_PRE
        from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15

        pre_out, pre_changed = run_newpm_pass_llvm15(cur, PYLLVM_NEWPM_MALI_IC_PRE)
        if pre_changed:
            pre_orig_ir = cur
            cur = pre_out
            any_changed = True
    except Exception:
        pass
    _deferred_sink_rel: dict[tuple[int, str], int] = {}
    for _iter_idx in range(8):
        _next_deferred_rel: dict[tuple[int, str], int] = {}
        nxt, ch = _run_mali_ic_once(
            cur,
            allow_bc_commute=False,
            after_pilot=after_pilot,
            is_first_iter=(_iter_idx == 0),
            pre_orig_ir=(pre_orig_ir if _iter_idx == 0 else None),
            deferred_sink_rel_in=_deferred_sink_rel if _iter_idx > 0 else None,
            deferred_sink_rel_out=_next_deferred_rel,
        )
        _deferred_sink_rel = _next_deferred_rel
        if not ch:
            break
        cur = nxt
        any_changed = True
    cur, shrunk = _shrink_demanded_and_masks(cur)
    if shrunk:
        any_changed = True
    try:
        from mali_r54p3_cmpbe.pyllvm.ffi import (
            PYLLVM_NEWPM_MALI_IC,
            PYLLVM_NEWPM_MALI_IC_POST_PILOT,
        )
        from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15

        native_pass_id = (
            PYLLVM_NEWPM_MALI_IC_POST_PILOT if after_pilot else PYLLVM_NEWPM_MALI_IC
        )
        native_out, native_changed = run_newpm_pass_llvm15(cur, native_pass_id)
        if native_changed:
            cur = native_out
            any_changed = True
            for _post_iter in range(6):
                nxt_p, ch_p = _run_mali_ic_once(
                    cur,
                    allow_bc_commute=True,
                    after_pilot=after_pilot,
                    is_first_iter=False,
                    allow_undeferred_s2p=True,
                )
                if not ch_p:
                    break
                cur = nxt_p
                any_changed = True
                cur, shrunk_p = _shrink_demanded_and_masks(cur)
                if shrunk_p:
                    any_changed = True
                native_out2, native_changed2 = run_newpm_pass_llvm15(cur, native_pass_id)
                if native_changed2:
                    cur = native_out2
                    any_changed = True
        else:
            nxt_p, ch_p = _run_mali_ic_once(
                cur,
                allow_bc_commute=True,
                after_pilot=after_pilot,
                is_first_iter=False,
                allow_undeferred_s2p=True,
            )
            if ch_p:
                cur = nxt_p
                any_changed = True
                for _post_iter in range(5):
                    cur, shrunk_p = _shrink_demanded_and_masks(cur)
                    if shrunk_p:
                        any_changed = True
                    native_out2, native_changed2 = run_newpm_pass_llvm15(cur, native_pass_id)
                    if native_changed2:
                        cur = native_out2
                        any_changed = True
                    nxt_p2, ch_p2 = _run_mali_ic_once(
                        cur,
                        allow_bc_commute=True,
                        after_pilot=after_pilot,
                        is_first_iter=False,
                        allow_undeferred_s2p=True,
                    )
                    if not ch_p2:
                        break
                    cur = nxt_p2
                    any_changed = True
    except Exception:
        pass
    return cur, any_changed


def _run_mali_ic_once(ir_text: str, allow_bc_commute: bool = True, after_pilot: bool = False, is_first_iter: bool = True, pre_orig_ir: Optional[str] = None, deferred_sink_rel_in: Optional[dict[tuple[int, str], int]] = None, deferred_sink_rel_out: Optional[dict[tuple[int, str], int]] = None, allow_undeferred_s2p: bool = False) -> tuple[str, bool]:
    """Single iteration of MaliIC instruction-combining rules on @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    single_bb = not any(re.match(r"^\d+:", l.strip()) for l in raw_lines)

    changed = False
    work = list(raw_lines)
    _initially_live = {r for r, cnt in _count_uses(work).items() if cnt > 0}

    # Pass 0: InstCombinerImpl::freelyInvertAllUsersOf (0x22608a0) on icmp with
    # `xor i1 %cmp, true` + freely-invertible users (BranchInst/SelectInst).
    # In upstream LLVM RPO order, visitICmpInst(%cmp) runs before visitXor erases
    # a dead `xor i1 %cmp, true`, so invert %cmp and swap BranchInst targets here
    # before Pass 2's _sweep_dead_arith removes dead xor instructions.
    if is_first_iter:
        _icmp_inv_p0 = {
            "eq": "ne", "ne": "eq", "slt": "sge", "sge": "slt",
            "sgt": "sle", "sle": "sgt", "ult": "uge", "uge": "ult",
            "ugt": "ule", "ule": "ugt",
        }
        _ic_defs_p0: dict[str, tuple[int, str, str, str, str]] = {}
        _xor_not_p0: list[tuple[int, str, str]] = []
        for _ip0, _lp0 in enumerate(work):
            _sp0 = _lp0.strip()
            _mic0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(\w+)\s+(i\d+)\s+([^,]+),\s*(.+)$", _sp0)
            if _mic0 and _mic0.group(2) in _icmp_inv_p0:
                _ic_defs_p0[_mic0.group(1)] = (_ip0, _mic0.group(2), _mic0.group(3), _mic0.group(4).strip(), _mic0.group(5).strip())
            _mx0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _sp0)
            if _mx0:
                _xor_not_p0.append((_ip0, _mx0.group(1), _mx0.group(2)))
        if _xor_not_p0:
            _uses_p0 = _count_uses(work)
            for _xi0, _xdst0, _xsrc0 in _xor_not_p0:
                if _xsrc0 not in _ic_defs_p0 or _uses_p0.get(_xdst0, 0) != 0:
                    continue
                _xpat0 = re.compile(rf"{re.escape(_xsrc0)}(?![a-zA-Z0-9_.])")
                _br_users0: list[tuple[int, str]] = []
                _all_ok0 = True
                for _ui0, _ul0 in enumerate(work):
                    if _ui0 == _xi0 or not _ul0 or not _ul0.strip():
                        continue
                    _us0 = _ul0.strip()
                    _ueq0 = _us0.find(" = ")
                    _urhs0 = _us0[_ueq0 + 3:] if _ueq0 != -1 else _us0
                    if not _xpat0.search(_urhs0):
                        continue
                    _mbr0 = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", _us0)
                    if _mbr0 and _mbr0.group(1) == _xsrc0:
                        _br_users0.append((_ui0, f"  br i1 {_xsrc0}, label {_mbr0.group(3)}, label {_mbr0.group(2)}"))
                        continue
                    _all_ok0 = False
                    break
                if _all_ok0 and _br_users0:
                    _ii0, _ipred0, _ity0, _ia0, _ib0 = _ic_defs_p0[_xsrc0]
                    work[_ii0] = f"  {_xsrc0} = icmp {_icmp_inv_p0[_ipred0]} {_ity0} {_ia0}, {_ib0}"
                    _ic_defs_p0[_xsrc0] = (_ii0, _icmp_inv_p0[_ipred0], _ity0, _ia0, _ib0)
                    for _ui0, _new_br0 in _br_users0:
                        work[_ui0] = _new_br0
                    work[_xi0] = None  # type: ignore[assignment]
                    changed = True
            if changed:
                work = [l for l in work if l is not None]

    # Pass 1: Canonicalize extractelement / insertelement constant i32 indices to i64
    for i, l in enumerate(work):
        s = l.strip()
        me = _EXTRACT_RE.match(s)
        if me and me.group(4) == "32":
            work[i] = f"  {me.group(1)} = extractelement {me.group(2)} {me.group(3)}, i64 {me.group(5)}"
            changed = True
            continue
        mi = _INSERT_RE.match(s)
        if mi and mi.group(6) == "32":
            work[i] = f"  {mi.group(1)} = insertelement {mi.group(2)} {mi.group(3)}, {mi.group(4)} {mi.group(5)}, i64 {mi.group(7)}"
            changed = True

    # Pass 2: Convert power-of-2 integer multiplies into shl [nuw] [nsw]
    lz = _compute_leading_zeros(work)
    for i, l in enumerate(work):
        s = l.strip()
        mb = _BINOP_CONST_RE.match(s)
        if mb and mb.group(2) == "mul":
            dst, _, flags, ty, lhs, imm_s = mb.groups()
            imm = int(imm_s)
            sh = _pow2_shift(imm)
            if sh is not None and sh > 0:
                lhs_lz = lz.get(lhs, 0)
                nuw = " nuw" if (lhs_lz >= sh or "nuw" in flags) else ""
                nsw = " nsw" if (lhs_lz > sh or "nsw" in flags) else ""
                work[i] = f"  {dst} = shl{nuw}{nsw} {ty} {lhs}, {sh}"
                changed = True
        elif mb and mb.group(2) == "add":
            dst, _, flags, ty, lhs, imm_s = mb.groups()
            if ty == "i32" and ("nuw" not in flags or "nsw" not in flags):
                imm = int(imm_s)
                if 0 <= imm <= 0xFFFF:
                    and_pat = re.compile(rf"^\s*{re.escape(lhs)}\s*=\s*and\s+i32\s+%\d+,\s*(\d+)$")
                    and_m = None
                    for w in work:
                        and_m = and_pat.match(w.strip())
                        if and_m:
                            break
                    if and_m and int(and_m.group(1)) <= 0xFFFF:
                        _and_c = int(and_m.group(1))
                        _ldu_only = (_and_c & imm) == 0
                        if not _ldu_only:
                            new_line = f"  {dst} = add nuw nsw {ty} {lhs}, {imm}"
                            if new_line != l:
                                work[i] = new_line
                                changed = True

    # Pass 2b: Upstream LLVM 15 visitLShr / SimplifyDemandedBits:
    #   lshr (shl nuw [nsw] X, C1), C2 (C1 > C2) -> shl nuw [nsw] X, (C1 - C2)
    #   lshr (add (shl nuw [nsw] X, S), K), S (0 <= K < (1 << S)) -> X
    _shl_nuw_p2b: dict[str, tuple[str, str, str, int]] = {}  # reg -> (flags, ty, x, sh)
    _shl_from_lshr: set[str] = set()
    _add_shl_p2b: dict[str, tuple[str, str, int, int]] = {}  # reg -> (ty, x, sh, k)
    for _i2b, _l2b in enumerate(work):
        _s2b = _l2b.strip()
        _msh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl\s+(nuw(?:\s+nsw)?)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s2b)
        if _msh:
            _shl_nuw_p2b[_msh.group(1)] = (_msh.group(2), _msh.group(3), _msh.group(4), int(_msh.group(5)))
            continue
        _mad = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s2b)
        if _mad and _mad.group(3) in _shl_from_lshr:
            _, _sty, _sx, _ssh = _shl_nuw_p2b[_mad.group(3)]
            _ak = int(_mad.group(4))
            if _sty == _mad.group(2) and 0 <= _ak < (1 << _ssh):
                _add_shl_p2b[_mad.group(1)] = (_sty, _sx, _ssh, _ak)
            continue
        _mls = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s2b)
        if _mls:
            _ldst, _lty, _lsrc, _lsh = _mls.group(1), _mls.group(2), _mls.group(3), int(_mls.group(4))
            if _lsrc in _shl_nuw_p2b:
                _sflags, _sty, _sx, _ssh = _shl_nuw_p2b[_lsrc]
                if _sty == _lty and _ssh > _lsh > 0:
                    _nsh = _ssh - _lsh
                    work[_i2b] = f"  {_ldst} = shl {_sflags} {_lty} {_sx}, {_nsh}"
                    _shl_nuw_p2b[_ldst] = (_sflags, _lty, _sx, _nsh)
                    _shl_from_lshr.add(_ldst)
                    changed = True
            elif _lsrc in _add_shl_p2b:
                _sty, _sx, _ssh, _ak = _add_shl_p2b[_lsrc]
                if _sty == _lty and _lsh == _ssh:
                    work[_i2b] = ""
                    work = _replace_ssa(work, _ldst, _sx)
                    changed = True
    if changed:
        work = [w for w in work if w != ""]

    # Pass 3: Fold nested zext(zext x) -> zext x
    zext_src: dict[str, tuple[int, str]] = {}
    for i, l in enumerate(work):
        s = l.strip()
        mz = _ZEXT_RE.match(s)
        if mz:
            dst, sw, sr, dw = mz.group(1), int(mz.group(2)), mz.group(3), int(mz.group(4))
            if sr in zext_src:
                orig_w, orig_r = zext_src[sr]
                work[i] = f"  {dst} = zext i{orig_w} {orig_r} to i{dw}"
                zext_src[dst] = (orig_w, orig_r)
                changed = True
            else:
                zext_src[dst] = (sw, sr)


    # Pass 4: Narrow shl (zext i32 X to i64), k2 -> zext (shl i32 X, k2) to i64 when safe.
    # Snapshot original shl/add definitions before mutating so multi-use base shifts are
    # handled accurately (e.g. add %4, 1 / add %4, 2 / add %4, 3 sharing %4 = shl %3, 2).
    lz = _compute_leading_zeros(work)
    uses = _count_uses(work)
    defs_by_reg: dict[str, int] = {}
    orig_shl_i32: dict[str, tuple[str, int]] = {}
    orig_add_i32: dict[str, tuple[str, int]] = {}
    orig_xor_i32: dict[str, tuple[str, int]] = {}
    orig_and_i32: dict[str, tuple[str, int]] = {}
    for idx, l in enumerate(work):
        s = l.strip()
        md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", s)
        if md:
            defs_by_reg[md.group(1)] = idx
        mb = _BINOP_CONST_RE.match(s)
        if mb and mb.group(4) == "i32":
            if mb.group(2) == "shl":
                orig_shl_i32[mb.group(1)] = (mb.group(5), int(mb.group(6)))
            elif mb.group(2) == "add":
                orig_add_i32[mb.group(1)] = (mb.group(5), int(mb.group(6)))
            elif mb.group(2) == "xor":
                orig_xor_i32[mb.group(1)] = (mb.group(5), int(mb.group(6)))
        m_and32 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_and32:
            orig_and_i32[m_and32.group(1)] = (m_and32.group(2), int(m_and32.group(3)))

    # Mirror LLVM InstCombine's hasOneUse() placement for shl (zext (shl|add)), k2:
    # while base shift S still has >1 remaining uses, emit a fresh scaled shift right
    # before the rewritten zext/add; on the last remaining use of S, rewrite S in place.
    rem_uses: dict[str, int] = dict(uses)
    insert_before_idx: dict[int, list[str]] = {}
    tmp_idx = 0

    for i in range(len(work)):
        s = work[i].strip()
        mb = _BINOP_CONST_RE.match(s)
        if not (mb and mb.group(2) == "shl" and mb.group(4) == "i64"):
            continue
        dst, _, _, _, lhs, sh_s = mb.groups()
        k2 = int(sh_s)
        if lhs not in defs_by_reg or uses.get(lhs, 0) != 1:
            continue
        z_idx = defs_by_reg[lhs]
        mz = _ZEXT_RE.match(work[z_idx].strip())
        if not (mz and int(mz.group(2)) == 32 and int(mz.group(4)) == 64):
            continue
        inner_r = mz.group(3)
        if inner_r not in defs_by_reg or lz.get(inner_r, 0) < k2:
            continue

        if inner_r in orig_shl_i32:
            base_r, k1 = orig_shl_i32[inner_r]
            base_lz = lz.get(base_r, 0)
            tot_k = k1 + k2
            if base_lz >= tot_k:
                nuw = " nuw" if base_lz >= tot_k else ""
                nsw = " nsw" if base_lz > tot_k else ""
                if rem_uses.get(inner_r, 0) <= 1:
                    work[defs_by_reg[inner_r]] = f"  {inner_r} = shl{nuw}{nsw} i32 {base_r}, {tot_k}"
                    work[z_idx] = ""
                    work[i] = f"  {dst} = zext i32 {inner_r} to i64"
                else:
                    rem_uses[inner_r] -= 1
                    tmp_idx += 1
                    new_shl = f"%_ic{tmp_idx}"
                    work[z_idx] = ""
                    insert_before_idx.setdefault(i, []).append(
                        f"  {new_shl} = shl{nuw}{nsw} i32 {base_r}, {tot_k}"
                    )
                    work[i] = f"  {dst} = zext i32 {new_shl} to i64"
                changed = True
        elif inner_r in orig_add_i32:
            add_lhs, add_c = orig_add_i32[inner_r]
            if add_lhs in orig_shl_i32:
                base_r, k1 = orig_shl_i32[add_lhs]
                base_lz = lz.get(base_r, 0)
                tot_k = k1 + k2
                if base_lz >= tot_k:
                    nuw = " nuw" if base_lz >= tot_k else ""
                    nsw = " nsw" if base_lz > tot_k else ""
                    same_bb_add = not any(
                        re.match(r"^\d+:", work[k].strip())
                        for k in range(defs_by_reg[add_lhs] + 1, i)
                    )
                    if rem_uses.get(add_lhs, 0) <= 1 and same_bb_add:
                        work[defs_by_reg[add_lhs]] = f"  {add_lhs} = shl{nuw}{nsw} i32 {base_r}, {tot_k}"
                        s_reg = add_lhs
                    else:
                        rem_uses[add_lhs] -= 1
                        tmp_idx += 1
                        s_reg = f"%_ic{tmp_idx}"
                        insert_before_idx.setdefault(i, []).append(
                            f"  {s_reg} = shl{nuw}{nsw} i32 {base_r}, {tot_k}"
                        )
                    tmp_idx += 1
                    add_reg = f"%_ic{tmp_idx}"
                    work[z_idx] = ""
                    insert_before_idx.setdefault(i, []).append(
                        f"  {add_reg} = add i32 {s_reg}, {add_c << k2}"
                    )
                    work[i] = f"  {dst} = zext i32 {add_reg} to i64"
                    changed = True
        elif inner_r in orig_and_i32:
            and_src, and_mask = orig_and_i32[inner_r]
            src_is_load = (and_src in defs_by_reg and "= load i32," in work[defs_by_reg[and_src]])
            in_lz = lz.get(inner_r, 0)
            if in_lz >= k2 and not (src_is_load and 0 < and_mask <= 0xFFFF):
                nuw = " nuw" if in_lz >= k2 else ""
                nsw = " nsw" if in_lz > k2 else ""
                tmp_idx += 1
                s_reg = f"%_ic{tmp_idx}"
                work[z_idx] = ""
                insert_before_idx.setdefault(i, []).append(
                    f"  {s_reg} = shl{nuw}{nsw} i32 {inner_r}, {k2}"
                )
                work[i] = f"  {dst} = zext i32 {s_reg} to i64"
                changed = True
        elif inner_r in orig_xor_i32:
            xor_lhs, xor_c = orig_xor_i32[inner_r]
            lhs_lz = lz.get(xor_lhs, 0)
            if lhs_lz >= k2:
                nuw = " nuw" if lhs_lz >= k2 else ""
                nsw = " nsw" if lhs_lz > k2 else ""
                tmp_idx += 1
                s_reg = f"%_ic{tmp_idx}"
                tmp_idx += 1
                x_reg = f"%_ic{tmp_idx}"
                work[z_idx] = ""
                insert_before_idx.setdefault(i, []).append(
                    f"  {s_reg} = shl{nuw}{nsw} i32 {xor_lhs}, {k2}"
                )
                insert_before_idx.setdefault(i, []).append(
                    f"  {x_reg} = xor i32 {s_reg}, {xor_c << k2}"
                )
                work[i] = f"  {dst} = zext i32 {x_reg} to i64"
                changed = True

    if insert_before_idx:
        rebuilt: list[str] = []
        for idx, line in enumerate(work):
            if idx in insert_before_idx:
                rebuilt.extend(insert_before_idx[idx])
            if line:
                rebuilt.append(line)
        work = rebuilt
    else:
        work = [sub for l in work if l for sub in l.split("\n") if sub]

    if changed:
        work = _sweep_dead_arith(work)

    # Pass 5: Fold bitcast (load T1 (bitcast i8* p to T1*)) to T2 -> bitcast p to T2* + load T2
    # for any equal-width 32-bit scalar/packed-vector types.
    uses = _count_uses(work)
    defs_by_reg = {}
    for idx, l in enumerate(work):
        md = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=", l)
        if md:
            defs_by_reg[md.group(1)] = idx

    bc_replacements: list[tuple[str, str]] = []
    for idx, l in enumerate(work):
        mbc = _BITCAST_VAL_RE.match(l.strip())
        if not mbc:
            continue
        bc_dst, src_ty, src_r, dst_ty = mbc.groups()
        if src_ty not in _TYPES_32BIT or dst_ty not in _TYPES_32BIT or src_ty == dst_ty:
            continue
        if src_r not in defs_by_reg or uses.get(src_r, 0) != 1:
            continue
        ld_idx = defs_by_reg[src_r]
        ld_line_s = work[ld_idx].strip()
        mld = _LOAD_RE.match(ld_line_s)
        if not mld or mld.group(2) != src_ty:
            # Also handle ConstantExpr pointer bitcast:
            # `load T1, T1 [addrspace(N)]* bitcast (<expr> to T1 [addrspace(N)]*)<tail>`
            mld_ce = re.match(
                r"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+([^,]+),\s*([^*]+?)(?:\s+addrspace\((\d+)\))?\*\s+bitcast\s*\((.+)\s+to\s+([^*]+?)(?:\s+addrspace\((\d+)\))?\*\)(.*)$",
                ld_line_s,
            )
            if (
                mld_ce
                and mld_ce.group(2).strip() == src_ty
                and mld_ce.group(3).strip() == src_ty
                and mld_ce.group(6).strip() == src_ty
                and mld_ce.group(4) == mld_ce.group(7)
            ):
                ce_ld_reg = mld_ce.group(1)
                ce_as = f" addrspace({mld_ce.group(4)})" if mld_ce.group(4) is not None else ""
                ce_inner = mld_ce.group(5)
                ce_tail = mld_ce.group(8)
                work[ld_idx] = (
                    f"  {ce_ld_reg} = load {dst_ty}, {dst_ty}{ce_as}* "
                    f"bitcast ({ce_inner} to {dst_ty}{ce_as}*){ce_tail}"
                )
                work[idx] = ""
                bc_replacements.append((bc_dst, ce_ld_reg))
                changed = True
            continue
        ld_reg, _, _, aspace, ptr_r, tail = mld.groups()
        if ptr_r not in defs_by_reg:
            continue
        pbc_idx = defs_by_reg[ptr_r]
        mpbc = _PTR_BITCAST_RE.match(work[pbc_idx].strip())
        if not mpbc or mpbc.group(5) != src_ty or mpbc.group(6) != aspace:
            continue
        src_as = f" addrspace({mpbc.group(3)})" if mpbc.group(3) is not None else ""
        dst_as = f" addrspace({aspace})" if aspace is not None else ""
        if uses.get(ptr_r, 0) == 1:
            work[pbc_idx] = (
                f"  {ptr_r} = bitcast {mpbc.group(2)}{src_as}* "
                f"{mpbc.group(4)} to {dst_ty}{dst_as}*"
            )
            work[ld_idx] = f"  {ld_reg} = load {dst_ty}, {dst_ty}{dst_as}* {ptr_r}{tail}"
        else:
            new_ptr = f"%_cltnt_{ld_idx}"
            work[ld_idx] = (
                f"  {new_ptr} = bitcast {mpbc.group(2)}{src_as}* "
                f"{mpbc.group(4)} to {dst_ty}{dst_as}*\n"
                f"  {ld_reg} = load {dst_ty}, {dst_ty}{dst_as}* {new_ptr}{tail}"
            )
        work[idx] = ""
        bc_replacements.append((bc_dst, ld_reg))
        changed = True

    work = [l for l in work if l]
    for old_r, new_v in bc_replacements:
        work = _replace_ssa(work, old_r, new_v)

    # Canonicalize constant GEP first index `i32 0` -> `i64 0` on 64-bit addrspace(3) globals
    for _gi, _gl in enumerate(work):
        if "getelementptr inbounds (" in _gl and "addrspace(3)* @" in _gl and ", i32 0, i64 " in _gl:
            work[_gi] = _gl.replace(", i32 0, i64 ", ", i64 0, i64 ")
            changed = True

    # Pass 6: visitSelectInst (select i1 c, iN 1, iN 0 -> zext),
    # visitFAdd (fadd a, fneg b -> fsub a, b),
    # visitSub (sub C, ctlz/ctpop -> sub nsw C, ...),
    # extract-of-insert forwarding, trivial integer identities, and pure zero-arg CSE.
    uses = _count_uses(work)
    fneg_defs: dict[str, tuple[str, str, str]] = {}
    fneg_cancel_repl: dict[str, str] = {}
    fsub_defs: dict[str, tuple[str, str, str, str]] = {}
    fadd_const_defs: dict[str, tuple[str, str, str, str]] = {}
    _pass1_use_counts: dict[str, int] = {}
    for _ul in work:
        _us = _ul.strip()
        _umd = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.*)$", _us)
        _urhs = _umd.group(2) if _umd else _us
        for _rm in re.finditer(r"%[a-zA-Z0-9_.]+", _urhs):
            _pass1_use_counts[_rm.group(0)] = _pass1_use_counts.get(_rm.group(0), 0) + 1
    bitcount_regs: dict[str, int] = {}
    inserts: dict[str, tuple[str, str, int]] = {}
    seen_pure_calls: dict[str, str] = {}
    new_work: list[str] = []
    replacements: list[tuple[str, str]] = []

    for l in work:
        s = l.strip()

        m_bc = _BITCOUNT_CALL_RE.match(s)
        if m_bc:
            bitcount_regs[m_bc.group(1)] = int(m_bc.group(2))

        m_subc = _SUB_CONST_LHS_RE.match(s)
        if m_subc:
            dst, flags, w_s, c_s, rhs_r = m_subc.groups()
            w, c = int(w_s), int(c_s)
            if rhs_r in bitcount_regs and bitcount_regs[rhs_r] == w and "nsw" not in flags:
                # rhs is in [0, w]; c - rhs fits in signed iW if -(1<<(w-1)) <= c - w and c < (1<<(w-1))
                lo = -(1 << (w - 1))
                hi = (1 << (w - 1)) - 1
                if lo <= c - w and c <= hi:
                    new_work.append(f"  {dst} = sub{flags} nsw i{w} {c}, {rhs_r}")
                    changed = True
                    continue

        m_sel = _SELECT_BOOL_RE.match(s)
        if m_sel:
            dst, cond_r, dst_ty = m_sel.groups()
            new_work.append(f"  {dst} = zext i1 {cond_r} to {dst_ty}")
            changed = True
            continue

        m_sel_inv = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(i\d+)\s+0,\s*i\d+\s+1$",
            s,
        )
        if m_sel_inv and uses.get(m_sel_inv.group(2), 0) == 1 and new_work:
            dst, cond_r, dst_ty = m_sel_inv.groups()
            _FCMP_INV = {
                "oeq": "une", "une": "oeq",
                "ogt": "ule", "ule": "ogt",
                "oge": "ult", "ult": "oge",
                "olt": "uge", "uge": "olt",
                "ole": "ugt", "ugt": "ole",
                "one": "ueq", "ueq": "one",
                "ord": "uno", "uno": "ord",
            }
            for _ki in range(len(new_work) - 1, max(-1, len(new_work) - 8), -1):
                _mfc = re.match(
                    rf"^(\s*{re.escape(cond_r)}\s*=\s*fcmp(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+)(oeq|une|ogt|ule|oge|ult|olt|uge|ole|ugt|one|ueq|ord|uno)(\s+.+)$",
                    new_work[_ki],
                )
                if _mfc:
                    new_work[_ki] = f"{_mfc.group(1)}{_FCMP_INV[_mfc.group(2)]}{_mfc.group(3)}"
                    new_work.append(f"  {dst} = zext i1 {cond_r} to {dst_ty}")
                    changed = True
                    break
            else:
                new_work.append(l)
            continue

        m_fn = _FNEG_RE.match(s)
        if m_fn:
            fn_dst, fn_fmf, fn_ty, fn_src = m_fn.groups()
            if fn_src in fneg_defs and fneg_defs[fn_src][1] == fn_ty:
                fneg_cancel_repl[fn_dst] = fneg_defs[fn_src][2]
                changed = True
                continue
            if fn_src in fsub_defs and _pass1_use_counts.get(fn_src, 0) == 1:
                fs_fmf, fs_ty, fs_a, fs_b = fsub_defs[fn_src]
                if fs_ty == fn_ty and ("nsz" in fs_fmf and "nsz" in fn_fmf):
                    # Erase the consumed single-use fsub definition from new_work
                    for _ki in range(len(new_work) - 1, -1, -1):
                        if new_work[_ki].strip().startswith(f"{fn_src} = fsub"):
                            new_work[_ki] = ""
                            break
                    new_work.append(f"  {fn_dst} = fsub{fn_fmf} {fn_ty} {fs_b}, {fs_a}")
                    fsub_defs[fn_dst] = (fn_fmf, fn_ty, fs_b, fs_a)
                    changed = True
                    continue
            if fn_src in fadd_const_defs and _pass1_use_counts.get(fn_src, 0) == 1:
                fa_fmf, fa_ty, fa_x, fa_neg_c = fadd_const_defs[fn_src]
                if fa_ty == fn_ty and ("nsz" in fa_fmf or "nsz" in fn_fmf):
                    for _ki in range(len(new_work) - 1, -1, -1):
                        if new_work[_ki].strip().startswith(f"{fn_src} = fadd"):
                            new_work[_ki] = ""
                            break
                    new_work.append(f"  {fn_dst} = fsub{fn_fmf} {fn_ty} {fa_neg_c}, {fa_x}")
                    fsub_defs[fn_dst] = (fn_fmf, fn_ty, fa_neg_c, fa_x)
                    changed = True
                    continue
            fneg_defs[fn_dst] = (fn_fmf, fn_ty, fn_src)
            new_work.append(l)
            continue

        m_fa = _FADD_RE.match(s)
        if m_fa:
            dst, fmf, ty, a_s, b_s = m_fa.groups()
            a_s, b_s = a_s.strip(), b_s.strip()
            if a_s in fneg_defs and b_s in fneg_defs and fneg_defs[a_s][1] == ty and fneg_defs[b_s][1] == ty and (_pass1_use_counts.get(a_s, 0) == 1 or _pass1_use_counts.get(b_s, 0) == 1):
                _add_tmp = f"%_ic_fadd_neg_{len(new_work)}"
                new_work.append(f"  {_add_tmp} = fadd{fmf} {ty} {fneg_defs[b_s][2]}, {fneg_defs[a_s][2]}")
                new_work.append(f"  {dst} = fneg{fmf} {ty} {_add_tmp}")
                fneg_defs[dst] = (fmf, ty, _add_tmp)
                changed = True
                continue
            if a_s in fneg_defs and fneg_defs[a_s][1] == ty:
                new_work.append(f"  {dst} = fsub{fmf} {ty} {b_s}, {fneg_defs[a_s][2]}")
                fsub_defs[dst] = (fmf, ty, b_s, fneg_defs[a_s][2])
                changed = True
                continue
            if b_s in fneg_defs and fneg_defs[b_s][1] == ty:
                new_work.append(f"  {dst} = fsub{fmf} {ty} {a_s}, {fneg_defs[b_s][2]}")
                fsub_defs[dst] = (fmf, ty, a_s, fneg_defs[b_s][2])
                changed = True
                continue
            if a_s.startswith("%") and not b_s.startswith("%") and b_s not in ("undef", "poison"):
                _neg_c: Optional[str] = None
                if b_s.startswith("-"):
                    _neg_c = b_s[1:]
                elif b_s.startswith("0xH") and len(b_s) == 7:
                    _neg_c = f"0xH{int(b_s[3:], 16) ^ 0x8000:04X}"
                elif b_s.startswith("0x") and len(b_s) == 18:
                    _neg_c = f"0x{int(b_s[2:], 16) ^ 0x8000000000000000:016X}"
                elif re.match(r"^\d", b_s):
                    _neg_c = "-" + b_s
                if _neg_c is not None:
                    fadd_const_defs[dst] = (fmf, ty, a_s, _neg_c)

        m_fs = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fsub((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+([^,]+),\s*(.+)$",
            s,
        )
        if m_fs:
            dst, fmf, ty, a_s, b_s = m_fs.groups()
            a_s, b_s = a_s.strip(), b_s.strip()
            if b_s in fneg_defs and fneg_defs[b_s][1] == ty:
                new_work.append(f"  {dst} = fadd{fmf} {ty} {a_s}, {fneg_defs[b_s][2]}")
                changed = True
                continue
            if a_s in fneg_defs and fneg_defs[a_s][1] == ty and _pass1_use_counts.get(a_s, 0) == 1:
                add_tmp = f"%_ic_fsub_add_{len(new_work)}"
                new_work.append(f"  {add_tmp} = fadd{fmf} {ty} {fneg_defs[a_s][2]}, {b_s}")
                new_work.append(f"  {dst} = fneg{fmf} {ty} {add_tmp}")
                changed = True
                continue
            if (
                b_s in fsub_defs
                and _pass1_use_counts.get(b_s, 0) == 1
                and "nsz" in fmf
                and "nsz" in fsub_defs[b_s][0]
                and fsub_defs[b_s][1] == ty
            ):
                _fs_fmf, _fs_ty, _fs_a, _fs_b = fsub_defs[b_s]
                for _ki in range(len(new_work) - 1, -1, -1):
                    if new_work[_ki].strip().startswith(f"{b_s} = fsub"):
                        new_work[_ki] = f"  {b_s} = fsub{_fs_fmf} {_fs_ty} {_fs_b}, {_fs_a}"
                        break
                fsub_defs[b_s] = (_fs_fmf, _fs_ty, _fs_b, _fs_a)
                new_work.append(f"  {dst} = fadd{fmf} {ty} {a_s}, {b_s}")
                changed = True
                continue
            fsub_defs[dst] = (fmf, ty, a_s, b_s)

        mi = _INSERT_RE.match(s)
        if mi:
            inserts[mi.group(1)] = (mi.group(3).strip(), mi.group(5).strip(), int(mi.group(7)))
            new_work.append(l)
            continue

        me = _EXTRACT_RE.match(s)
        if me:
            dst, vty, vec_reg, idx_w, lane_s = me.group(1), me.group(2), me.group(3), me.group(4), me.group(5)
            lane = int(lane_s)
            cur = vec_reg
            forwarded = None
            while cur in inserts:
                base_v, ins_val, ins_lane = inserts[cur]
                if ins_lane == lane:
                    forwarded = ins_val
                    break
                cur = base_v
            if forwarded is not None:
                replacements.append((dst, forwarded))
                changed = True
                continue
            if cur != vec_reg and cur.startswith("%"):
                new_work.append(f"  {dst} = extractelement {vty} {cur}, i{idx_w} {lane}")
                changed = True
                continue
            new_work.append(l)
            continue

        mc = _PURE_ZERO_ARG_CALL_RE.match(s)
        if mc and single_bb:
            dst, intr = mc.group(1), mc.group(3)
            if intr in seen_pure_calls:
                replacements.append((dst, seen_pure_calls[intr]))
                changed = True
                continue
            seen_pure_calls[intr] = dst
            new_work.append(l)
            continue

        mb = _BINOP_CONST_RE.match(s)
        if mb:
            dst, op, _, ty, lhs, imm_s = mb.groups()
            imm = int(imm_s)
            if (op in ("add", "sub", "or", "xor", "shl") and imm == 0) or (op == "mul" and imm == 1):
                replacements.append((dst, lhs))
                changed = True
                continue
            if op == "mul" and imm == 0:
                replacements.append((dst, "0"))
                changed = True
                continue

        # Commutative identity with constant on LHS: add/or/xor 0, %x -> %x ; mul 1, %x -> %x
        m_lhs0 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(add|or|xor|mul)(?:\s+(?:nuw|nsw))*\s+i\d+\s+(-?\d+),\s*(%[a-zA-Z0-9_.]+)$",
            s,
        )
        if m_lhs0:
            dst, op, imm_s, rhs_r = m_lhs0.groups()
            imm = int(imm_s)
            if (op in ("add", "or", "xor") and imm == 0) or (op == "mul" and imm == 1):
                replacements.append((dst, rhs_r))
                changed = True
                continue
            if op == "mul" and imm == 0:
                replacements.append((dst, "0"))
                changed = True
                continue
            if op == "add" and 0 <= imm <= 0xFFFF:
                and_pat = re.compile(rf"^\s*{re.escape(rhs_r)}\s*=\s*and\s+i32\s+%\d+,\s*(\d+)$")
                and_m = None
                for w in work:
                    and_m = and_pat.match(w.strip())
                    if and_m:
                        break
                if and_m and int(and_m.group(1)) <= 0xFFFF:
                    new_work.append(f"  {dst} = add nuw nsw i32 {rhs_r}, {imm}")
                    changed = True
                    continue

        # Unary 2-lane shufflevector <N x T> %v, undef, <2 x i32> <i32 k0, i32 k1>
        # -> extractelement + insertelement pair (canonical i64 indices)
        m_shuf2 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+(<\d+\s+x\s+([a-z0-9]+)>)\s+(%[a-zA-Z0-9_.]+),\s*<\d+\s+x\s+[a-z0-9]+>\s+undef,\s*<2\s+x\s+i32>\s+<i32\s+(\d+),\s*i32\s+(\d+)>$",
            s,
        )
        if m_shuf2:
            dst, in_vty, ety, src_r, k0, k1 = m_shuf2.groups()
            t0 = f"%_sh0_{len(new_work)}"
            t1 = f"%_sh1_{len(new_work)}"
            t2 = f"%_sh2_{len(new_work)}"
            new_work.append(f"  {t0} = extractelement {in_vty} {src_r}, i64 {k0}")
            new_work.append(f"  {t1} = insertelement <2 x {ety}> undef, {ety} {t0}, i64 0")
            new_work.append(f"  {t2} = extractelement {in_vty} {src_r}, i64 {k1}")
            new_work.append(f"  {dst} = insertelement <2 x {ety}> {t1}, {ety} {t2}, i64 1")
            changed = True
            continue

        new_work.append(l)

    for old_r, new_v in replacements:
        new_work = _replace_ssa(new_work, old_r, new_v)

    # Funnel-shift left (rotate): or i32 (shl i32 %x, k), (lshr i32 %x, 32-k) -> @llvm.fshl.i32
    shl_map: dict[str, tuple[str, int]] = {}
    lshr_map: dict[str, tuple[str, int]] = {}
    for idx_r, lr in enumerate(new_work):
        sr = lr.strip()
        m_sh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(shl|lshr)(?:\s+(?:nuw|nsw|exact))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sr)
        if m_sh:
            if m_sh.group(2) == "shl":
                shl_map[m_sh.group(1)] = (m_sh.group(3), int(m_sh.group(4)))
            else:
                lshr_map[m_sh.group(1)] = (m_sh.group(3), int(m_sh.group(4)))
            continue
        m_or = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", sr)
        if m_or:
            odst, oa, ob = m_or.groups()
            pair = None
            if oa in shl_map and ob in lshr_map:
                pair = (shl_map[oa], lshr_map[ob])
            elif ob in shl_map and oa in lshr_map:
                pair = (shl_map[ob], lshr_map[oa])
            if pair is not None and pair[0][0] == pair[1][0] and pair[0][1] + pair[1][1] == 32:
                xreg, sh_amt = pair[0]
                new_work[idx_r] = f"  {odst} = call i32 @llvm.fshl.i32(i32 {xreg}, i32 {xreg}, i32 {sh_amt})"
                changed = True

    # Pass 7: Additional general InstCombine rules:
    # (a) Fold <1 x T> insertelement + <2 x i32> shufflevector pair -> 2x insertelement <2 x T>
    ins1_map: dict[str, tuple[str, str]] = {}  # reg -> (elem_ty, scalar_val)
    shuf1to2_map: dict[str, tuple[str, str, int]] = {}  # reg -> (elem_ty, scalar_val, target_lane)
    p7_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_i1 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*insertelement\s+<1\s+x\s+([a-z0-9]+)>\s+undef,\s*[a-z0-9]+\s+(\S+),\s*i(?:32|64)\s+0$",
            s,
        )
        if m_i1:
            ins1_map[m_i1.group(1)] = (m_i1.group(2), m_i1.group(3))
            p7_out.append(line)
            continue
        m_s12 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+<1\s+x\s+([a-z0-9]+)>\s+(%[a-zA-Z0-9_.]+),\s*<1\s+x\s+[a-z0-9]+>\s+undef,\s*<2\s+x\s+i32>\s+<(i32\s+0,\s*i32\s+undef|i32\s+undef,\s*i32\s+0)>$",
            s,
        )
        if m_s12 and m_s12.group(3) in ins1_map:
            ety, sval = ins1_map[m_s12.group(3)]
            lane = 0 if m_s12.group(4).startswith("i32 0") else 1
            shuf1to2_map[m_s12.group(1)] = (ety, sval, lane)
            p7_out.append(line)
            continue
        m_s22 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+<2\s+x\s+([a-z0-9]+)>\s+(%[a-zA-Z0-9_.]+),\s*<2\s+x\s+[a-z0-9]+>\s+(%[a-zA-Z0-9_.]+),\s*<2\s+x\s+i32>\s+<i32\s+0,\s*i32\s+3>$",
            s,
        )
        if m_s22 and m_s22.group(3) in shuf1to2_map and m_s22.group(4) in shuf1to2_map:
            ety, v0, l0 = shuf1to2_map[m_s22.group(3)]
            _, v1, l1 = shuf1to2_map[m_s22.group(4)]
            if l0 == 0 and l1 == 1:
                t_ins = f"%_p7i_{len(p7_out)}"
                p7_out.append(f"  {t_ins} = insertelement <2 x {ety}> undef, {ety} {v0}, i64 0")
                p7_out.append(f"  {m_s22.group(1)} = insertelement <2 x {ety}> {t_ins}, {ety} {v1}, i64 1")
                changed = True
                continue
        m_s2c = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+<2\s+x\s+([a-z0-9]+)>\s+<([a-z0-9]+\s+[^,>]+),\s*[a-z0-9]+\s+[^>]+>,\s*<2\s+x\s+[a-z0-9]+>\s+(%[a-zA-Z0-9_.]+),\s*<2\s+x\s+i32>\s+<i32\s+0,\s*i32\s+3>$",
            s,
        )
        if m_s2c:
            dst_sc, ety_sc, c0_sc, src_sc = m_s2c.groups()
            t_ext = f"%_p7e_{len(p7_out)}"
            p7_out.append(f"  {t_ext} = extractelement <2 x {ety_sc}> {src_sc}, i64 1")
            p7_out.append(f"  {dst_sc} = insertelement <2 x {ety_sc}> <{c0_sc}, {ety_sc} undef>, {ety_sc} {t_ext}, i64 1")
            changed = True
            continue
        p7_out.append(line)
    new_work = p7_out

    if fneg_cancel_repl:
        for _fk, _fv in fneg_cancel_repl.items():
            while _fv in fneg_cancel_repl:
                _fv = fneg_cancel_repl[_fv]
            new_work = _replace_ssa(new_work, _fk, _fv)

    # (b) Fold and (xor %x, -1), C -> xor (and %x, C), C (scalar or splat vector)
    xor_not_map: dict[str, tuple[str, str]] = {}  # reg -> (ty, src_reg)
    p7b_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_xn = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+(<4\s+x\s+i8>|i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(<i8\s+-1,\s*i8\s+-1,\s*i8\s+-1,\s*i8\s+-1>|-1)$",
            s,
        )
        if m_xn:
            xor_not_map[m_xn.group(1)] = (m_xn.group(2), m_xn.group(3))
            p7b_out.append(line)
            continue
        m_an = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+(<4\s+x\s+i8>|i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(.+)$",
            s,
        )
        if m_an and m_an.group(3) in xor_not_map and xor_not_map[m_an.group(3)][0] == m_an.group(2):
            ty, orig_x = xor_not_map[m_an.group(3)]
            mask_c = m_an.group(4).strip()
            t_and = f"%_p7a_{len(p7b_out)}"
            p7b_out.append(f"  {t_and} = and {ty} {orig_x}, {mask_c}")
            p7b_out.append(f"  {m_an.group(1)} = xor {ty} {t_and}, {mask_c}")
            changed = True
            continue
        p7b_out.append(line)
    new_work = p7b_out

    # (b1) Canonicalize `add i32 C, %x` -> `add i32 %x, C` and distribute single-use
    #      `shl (add i32 %x, C1), k` -> `add (shl i32 %x, k), C1<<k`
    for _i_c, _l_c in enumerate(new_work):
        _m_ca = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*add((?:\s+(?:nuw|nsw))*)\s+i32\s+(-?\d+),\s*(%[a-zA-Z0-9_.]+)$", _l_c)
        if _m_ca:
            new_work[_i_c] = f"  {_m_ca.group(1)} = add{_m_ca.group(2)} i32 {_m_ca.group(4)}, {_m_ca.group(3)}"
            changed = True
    u_b1 = _count_uses(new_work)
    add_b1: dict[str, tuple[str, int]] = {}
    p7b1_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_a1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", s)
        if m_a1:
            add_b1[m_a1.group(1)] = (m_a1.group(2), int(m_a1.group(3)))
            p7b1_out.append(line)
            continue
        m_s1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_s1 and m_s1.group(2) in add_b1 and u_b1.get(m_s1.group(2), 0) == 1:
            base_x, c1 = add_b1[m_s1.group(2)]
            k_sh = int(m_s1.group(3))
            if 0 < k_sh < 32:
                t_sh = f"%_p7sa_{len(p7b1_out)}"
                p7b1_out.append(f"  {t_sh} = shl i32 {base_x}, {k_sh}")
                p7b1_out.append(f"  {m_s1.group(1)} = add i32 {t_sh}, {(c1 << k_sh) & 0xFFFFFFFF}")
                changed = True
                continue
        p7b1_out.append(line)
    new_work = _sweep_dead_arith(p7b1_out)

    # (b2) Fold single-use `shl (and i32 %x, C1), k -> and (shl [nuw] [nsw] i32 %x, k), C1<<k`
    u_b2 = _count_uses(new_work)
    lz_b2 = _compute_leading_zeros(new_work)
    and_b2: dict[str, tuple[str, int]] = {}
    p7b2_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_a:
            and_b2[m_a.group(1)] = (m_a.group(2), int(m_a.group(3)))
            p7b2_out.append(line)
            continue
        m_s = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_s and m_s.group(2) in and_b2 and u_b2.get(m_s.group(2), 0) == 1:
            base_x, mask_c = and_b2[m_s.group(2)]
            k_sh = int(m_s.group(3))
            if 0 < k_sh < 32:
                nuw = " nuw" if lz_b2.get(base_x, 0) >= k_sh else ""
                nsw = " nsw" if lz_b2.get(base_x, 0) > k_sh else ""
                t_sh = f"%_p7sh_{len(p7b2_out)}"
                p7b2_out.append(f"  {t_sh} = shl{nuw}{nsw} i32 {base_x}, {k_sh}")
                p7b2_out.append(f"  {m_s.group(1)} = and i32 {t_sh}, {(mask_c << k_sh) & 0xFFFFFFFF}")
                changed = True
                continue
        p7b2_out.append(line)
    new_work = p7b2_out

    # (b3) Fold single-use `add (add i32 %x, C1), C2` -> `add [nuw] [nsw] i32 %x, C1+C2`
    u_b3 = _count_uses(new_work)
    lz_b3 = _compute_leading_zeros(new_work)
    add_b3: dict[str, tuple[str, int]] = {}
    p7b3_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_a3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_a3:
            dst3, lhs3, c3_s = m_a3.groups()
            c3 = int(c3_s)
            if lhs3 in add_b3 and u_b3.get(lhs3, 0) == 1:
                orig_x, c1 = add_b3[lhs3]
                tot = (c1 + c3) & 0xFFFFFFFF
                xlz = lz_b3.get(orig_x, 0)
                max_x = (1 << (32 - xlz)) - 1 if xlz > 0 else 0xFFFFFFFF
                nuw = " nuw" if (max_x + tot) <= 0xFFFFFFFF else ""
                nsw = " nsw" if (xlz > 0 and (max_x + tot) <= 0x7FFFFFFF) else ""
                p7b3_out.append(f"  {dst3} = add{nuw}{nsw} i32 {orig_x}, {tot}")
                add_b3[dst3] = (orig_x, tot)
                changed = True
                continue
            add_b3[dst3] = (lhs3, c3)
        p7b3_out.append(line)
    new_work = p7b3_out

    # (b4) MaliInstCombiner::visitShuffleVectorInst: scalarize 4-lane combine of two unary shuffles
    #      into extractelement (placed right after each source def) + 4x insertelement (i64 0..3)
    shuf4_unary: dict[str, tuple[str, str, list[Optional[int]]]] = {}
    shuf4_combine: list[tuple[int, str, str, str, list[tuple[str, int]]]] = []
    for idx_s4, ls4 in enumerate(new_work):
        ss4 = ls4.strip()
        m_u4 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+<4\s+x\s+([a-z0-9]+)>\s+(%[a-zA-Z0-9_.]+),\s*<4\s+x\s+[a-z0-9]+>\s+undef,\s*<4\s+x\s+i32>\s+<([^>]+)>$",
            ss4,
        )
        if m_u4:
            lanes = [None if "undef" in p else int(p.strip().split()[-1]) for p in m_u4.group(4).split(",")]
            if len(lanes) == 4:
                shuf4_unary[m_u4.group(1)] = (m_u4.group(2), m_u4.group(3), lanes)
            continue
        m_c4 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+<4\s+x\s+([a-z0-9]+)>\s+(%[a-zA-Z0-9_.]+),\s*<4\s+x\s+[a-z0-9]+>\s+(%[a-zA-Z0-9_.]+),\s*<4\s+x\s+i32>\s+<([^>]+)>$",
            ss4,
        )
        if m_c4 and m_c4.group(3) in shuf4_unary and m_c4.group(4) in shuf4_unary:
            ety_a, src_a, la = shuf4_unary[m_c4.group(3)]
            ety_b, src_b, lb = shuf4_unary[m_c4.group(4)]
            if ety_a == ety_b == m_c4.group(2):
                mask = [int(p.strip().split()[-1]) for p in m_c4.group(5).split(",") if "undef" not in p]
                if len(mask) == 4:
                    resolved: list[tuple[str, int]] = []
                    ok = True
                    for mv in mask:
                        if 0 <= mv < 4 and la[mv] is not None:
                            resolved.append((src_a, la[mv]))
                        elif 4 <= mv < 8 and lb[mv - 4] is not None:
                            resolved.append((src_b, lb[mv - 4]))
                        else:
                            ok = False
                            break
                    if ok:
                        shuf4_combine.append((idx_s4, m_c4.group(1), ety_a, m_c4.group(3), resolved))
    # Direct 2-source <4 x T> shufflevector (neither operand in shuf4_unary) -> interleaved extract+insert
    shuf4_direct: list[tuple[int, str, str, list[tuple[str, int]]]] = []
    for idx_s4, ls4 in enumerate(new_work):
        ss4 = ls4.strip()
        m_c4 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*shufflevector\s+<4\s+x\s+([a-z0-9]+)>\s+(%[a-zA-Z0-9_.]+),\s*<4\s+x\s+[a-z0-9]+>\s+(%[a-zA-Z0-9_.]+),\s*<4\s+x\s+i32>\s+<([^>]+)>$",
            ss4,
        )
        if m_c4 and m_c4.group(3) not in shuf4_unary and m_c4.group(4) not in shuf4_unary:
            mask = [int(p.strip().split()[-1]) for p in m_c4.group(5).split(",") if "undef" not in p]
            if len(mask) == 4 and all(0 <= mv < 8 for mv in mask):
                resolved = [(m_c4.group(3), mv) if mv < 4 else (m_c4.group(4), mv - 4) for mv in mask]
                shuf4_direct.append((idx_s4, m_c4.group(1), m_c4.group(2), resolved))
    if shuf4_direct:
        rep_d: dict[int, list[str]] = {}
        for idx_s4, dst_s4, ety, resolved in shuf4_direct:
            ins_lines = []
            prev = "undef"
            for lane_i, (sreg, slane) in enumerate(resolved):
                ereg = f"%_sh4de_{idx_s4}_{lane_i}"
                ins_lines.append(f"  {ereg} = extractelement <4 x {ety}> {sreg}, i64 {slane}")
                out_r = dst_s4 if lane_i == 3 else f"%_sh4di_{idx_s4}_{lane_i}"
                ins_lines.append(f"  {out_r} = insertelement <4 x {ety}> {prev}, {ety} {ereg}, i64 {lane_i}")
                prev = out_r
            rep_d[idx_s4] = ins_lines
            changed = True
        new_work = [x for idx_d, ld in enumerate(new_work) for x in (rep_d[idx_d] if idx_d in rep_d else [ld])]

    if shuf4_combine:
        def_idx_s4 = {}
        for idx_d, ld in enumerate(new_work):
            md = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=", ld)
            if md:
                def_idx_s4[md.group(1)] = idx_d
        after_def_ins: dict[int, list[str]] = {}
        replace_idx_s4: dict[int, list[str]] = {}
        ext_cache: dict[tuple[str, int], str] = {}
        ext_seq = 0
        for idx_s4, dst_s4, ety, _, resolved in shuf4_combine:
            lane_regs: list[str] = []
            for sreg, slane in resolved:
                key = (sreg, slane)
                if key not in ext_cache:
                    ext_seq += 1
                    ereg = f"%_sh4e_{ext_seq}"
                    ext_cache[key] = ereg
                    ins_at = def_idx_s4.get(sreg, idx_s4)
                    after_def_ins.setdefault(ins_at, []).append(
                        f"  {ereg} = extractelement <4 x {ety}> {sreg}, i64 {slane}"
                    )
                lane_regs.append(ext_cache[key])
            ins_lines = []
            prev = "undef"
            for lane_i, lreg in enumerate(lane_regs):
                out_r = dst_s4 if lane_i == 3 else f"%_sh4i_{idx_s4}_{lane_i}"
                ins_lines.append(f"  {out_r} = insertelement <4 x {ety}> {prev}, {ety} {lreg}, i64 {lane_i}")
                prev = out_r
            replace_idx_s4[idx_s4] = ins_lines
            changed = True
        rebuilt_s4: list[str] = []
        for idx_d, ld in enumerate(new_work):
            if idx_d in replace_idx_s4:
                rebuilt_s4.extend(replace_idx_s4[idx_d])
            else:
                rebuilt_s4.append(ld)
            if idx_d in after_def_ins:
                rebuilt_s4.extend(after_def_ins[idx_d])
        new_work = rebuilt_s4

    # (c) Hoist constant addition out of @llvm.bifrost.subgroup.broadcast.any.i32
    add_const_map: dict[str, tuple[str, int]] = {}
    p7c_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_ac1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(\d+),\s*(%[a-zA-Z0-9_.]+)$", s)
        m_ac2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if m_ac1:
            add_const_map[m_ac1.group(1)] = (m_ac1.group(3), int(m_ac1.group(2)))
            p7c_out.append(line)
            continue
        if m_ac2:
            add_const_map[m_ac2.group(1)] = (m_ac2.group(2), int(m_ac2.group(3)))
            p7c_out.append(line)
            continue
        m_bcst = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i32\s+@llvm\.bifrost\.subgroup\.broadcast\.any\.i32\(i32\s+(%[a-zA-Z0-9_.]+)\)$",
            s,
        )
        if m_bcst and m_bcst.group(2) in add_const_map:
            base_x, c_val = add_const_map[m_bcst.group(2)]
            t_b = f"%_p7b_{len(p7c_out)}"
            p7c_out.append(f"  {t_b} = call i32 @llvm.bifrost.subgroup.broadcast.any.i32(i32 {base_x})")
            p7c_out.append(f"  {m_bcst.group(1)} = add i32 {t_b}, {c_val}")
            changed = True
            continue
        p7c_out.append(line)
    new_work = p7c_out

    # (d) Fold bitcast/GEP through `bitcast [N x i8]* %a to i8*`, fold
    #     GEP-of-constant-array-GEP, and widen i32 GEP indices to i64
    alloca_i8_cast: dict[str, tuple[str, str]] = {}  # i8_ptr_reg -> (arr_ty, alloca_reg)
    p7d_out: list[str] = []
    for line in new_work:
        s = line.strip()
        m_abc = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(\[\d+\s+x\s+i8\])\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+i8\*$",
            s,
        )
        if m_abc:
            alloca_i8_cast[m_abc.group(1)] = (m_abc.group(2), m_abc.group(3))
            p7d_out.append(line)
            continue
        m_bc_thru = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i8\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+(.+\*)$",
            s,
        )
        if m_bc_thru and m_bc_thru.group(2) in alloca_i8_cast:
            arr_ty, base_a = alloca_i8_cast[m_bc_thru.group(2)]
            p7d_out.append(f"  {m_bc_thru.group(1)} = bitcast {arr_ty}* {base_a} to {m_bc_thru.group(3)}")
            changed = True
            continue
        m_gep_thru = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr(\s+inbounds)?\s+i8,\s*i8\*\s+(%[a-zA-Z0-9_.]+),\s*i64\s+(\S+)$",
            s,
        )
        if m_gep_thru and m_gep_thru.group(3) in alloca_i8_cast:
            arr_ty, base_a = alloca_i8_cast[m_gep_thru.group(3)]
            has_inb = bool(m_gep_thru.group(2))
            idx_str = m_gep_thru.group(4)
            if not has_inb:
                m_arr_n = re.match(r"^\[(\d+)\s+x\s+i8\]$", arr_ty)
                if m_arr_n and re.match(r"^-?\d+$", idx_str):
                    if 0 <= int(idx_str) <= int(m_arr_n.group(1)):
                        has_inb = True
            inb_kw = " inbounds" if has_inb else ""
            p7d_out.append(
                f"  {m_gep_thru.group(1)} = getelementptr{inb_kw} {arr_ty}, {arr_ty}* {base_a}, i64 0, i64 {idx_str}"
            )
            changed = True
            continue
        s = line.strip()
        m_gep_arr = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr\s+inbounds\s+i8,\s*i8\s+addrspace\((\d+)\)\*\s+getelementptr\s+inbounds\s+\((\[\d+\s+x\s+i8\]),\s*\[\d+\s+x\s+i8\]\s+addrspace\(\d+\)\*\s+(@[^,]+),\s*i32\s+0,\s*i32\s+0\),\s*i64\s+(\S+)$",
            s,
        )
        if m_gep_arr:
            dst, asp, arr_ty, gname, idx_v = m_gep_arr.groups()
            p7d_out.append(f"  {dst} = getelementptr inbounds {arr_ty}, {arr_ty} addrspace({asp})* {gname}, i64 0, i64 {idx_v}")
            changed = True
            continue
        m_gep32 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr\s+inbounds\s+([^,]+),\s*([^,]+)\s+(%[a-zA-Z0-9_.]+),\s*i32\s+(%[a-zA-Z0-9_.]+)$",
            s,
        )
        if m_gep32:
            dst, ety, pty, ptr_r, idx32 = m_gep32.groups()
            t_z = f"%_p7g_{len(p7d_out)}"
            p7d_out.append(f"  {t_z} = zext i32 {idx32} to i64")
            p7d_out.append(f"  {dst} = getelementptr inbounds {ety}, {pty} {ptr_r}, i64 {t_z}")
            changed = True
            continue
        p7d_out.append(line)
    new_work = p7d_out

    # (e) Narrow single-use `load i32` + `and i32 %ld, C` (0 < C <= 0xffff) -> `load i16` + `and i16` + `zext`
    u_p7e = _count_uses(new_work)
    d_p7e: dict[str, int] = {}
    for idx_e, le in enumerate(new_work):
        md = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=", le)
        if md:
            d_p7e[md.group(1)] = idx_e
    for idx_e in range(len(new_work)):
        s = new_work[idx_e].strip()
        m_and = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", s)
        if not m_and:
            continue
        and_dst, ld_r, mask_s = m_and.groups()
        mask_v = int(mask_s)
        if not (0 < mask_v <= 0xFFFF) or ld_r not in d_p7e or u_p7e.get(ld_r, 0) != 1:
            continue
        ld_i = d_p7e[ld_r]
        m_ld = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+i32,\s*i32\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+),\s*align\s+4(.*)$",
            new_work[ld_i].strip(),
        )
        if not m_ld:
            continue
        _, asp, ptr_r, tail = m_ld.groups()
        if ptr_r not in d_p7e or u_p7e.get(ptr_r, 0) != 1:
            continue
        pbc_i = d_p7e[ptr_r]
        m_pbc = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i8\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32\s+addrspace\((\d+)\)\*$",
            new_work[pbc_i].strip(),
        )
        if not m_pbc:
            continue
        new_work[pbc_i] = f"  {ptr_r} = bitcast i8 addrspace({m_pbc.group(2)})* {m_pbc.group(3)} to i16 addrspace({asp})*"
        new_work[ld_i] = f"  {ld_r} = load i16, i16 addrspace({asp})* {ptr_r}, align 2{tail}"
        t_a16 = f"%_p7n_{idx_e}"
        new_work[idx_e] = f"  {t_a16} = and i16 {ld_r}, {mask_v}\n  {and_dst} = zext i16 {t_a16} to i32"
        changed = True
    # Also handle multi-use `load i32` whose users are ALL `and i32 %ld, C` (0 < C <= 0xffff):
    # MaliInstCombiner::visitLoadInst narrows `load i32` -> `load i16` + `zext i16 to i32`.
    _ld_and_users_p7e: dict[str, int] = {}
    for _le_m in new_work:
        _m_am = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _le_m.strip())
        if _m_am and 0 < int(_m_am.group(2)) <= 0xFFFF:
            _ld_and_users_p7e[_m_am.group(1)] = _ld_and_users_p7e.get(_m_am.group(1), 0) + 1
    for _ld_r_m, _and_cnt_m in _ld_and_users_p7e.items():
        if _and_cnt_m < 2 or _and_cnt_m != u_p7e.get(_ld_r_m, 0) or _ld_r_m not in d_p7e:
            continue
        _ld_im = d_p7e[_ld_r_m]
        _m_ldm = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+i32,\s*i32\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+),\s*align\s+4(.*)$",
            new_work[_ld_im].strip(),
        )
        if not _m_ldm:
            continue
        _, _asp_m, _ptr_rm, _tail_m = _m_ldm.groups()
        if _ptr_rm not in d_p7e or u_p7e.get(_ptr_rm, 0) != 1:
            continue
        _pbc_im = d_p7e[_ptr_rm]
        _m_pbcm = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i8\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32\s+addrspace\((\d+)\)\*$",
            new_work[_pbc_im].strip(),
        )
        if not _m_pbcm:
            continue
        _t_ld16 = f"%_p7nm_{_ld_im}"
        new_work[_pbc_im] = f"  {_ptr_rm} = bitcast i8 addrspace({_m_pbcm.group(2)})* {_m_pbcm.group(3)} to i16 addrspace({_asp_m})*"
        new_work[_ld_im] = f"  {_t_ld16} = load i16, i16 addrspace({_asp_m})* {_ptr_rm}, align 2{_tail_m}\n  {_ld_r_m} = zext i16 {_t_ld16} to i32"
        changed = True
    if any("\n" in x for x in new_work):
        flat_e: list[str] = []
        for x in new_work:
            flat_e.extend(x.splitlines())
        new_work = flat_e
        # Re-fold zext(zext i16 -> i32 -> i64) exposed by narrow load
        z_map: dict[str, tuple[int, str]] = {}
        for idx_z, lz_l in enumerate(new_work):
            mz = _ZEXT_RE.match(lz_l.strip())
            if mz:
                zd, sw, sr, dw = mz.group(1), int(mz.group(2)), mz.group(3), int(mz.group(4))
                if sr in z_map:
                    ow, or_r = z_map[sr]
                    new_work[idx_z] = f"  {zd} = zext i{ow} {or_r} to i{dw}"
                    z_map[zd] = (ow, or_r)
                else:
                    z_map[zd] = (sw, sr)

    # (f) Canonicalize `fcmp olt %bitcast, %load` -> `fcmp ogt %load, %bitcast`
    # and `fadd %uitofp, %fmul` -> `fadd %fmul, %uitofp` (InstCombine operand complexity ordering)
    op_kind: dict[str, str] = {}
    for idx_f, lf in enumerate(new_work):
        sf = lf.strip()
        md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*([a-z]+)\b", sf)
        if md:
            op_kind[md.group(1)] = md.group(2)
        m_fc = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(olt|ogt|ole|oge)\s+(float|half|double)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$",
            sf,
        )
        if m_fc:
            fdst, fmf, pred, fty, fa, fb = m_fc.groups()
            if op_kind.get(fa) == "bitcast" and op_kind.get(fb) == "load":
                swap = {"olt": "ogt", "ogt": "olt", "ole": "oge", "oge": "ole"}[pred]
                new_work[idx_f] = f"  {fdst} = fcmp{fmf} {swap} {fty} {fb}, {fa}"
                changed = True
                continue
        m_fa2 = _FADD_RE.match(sf)
        if m_fa2:
            fdst, fmf, fty, fa, fb = m_fa2.groups()
            fa, fb = fa.strip(), fb.strip()
            if op_kind.get(fa) == "uitofp" and op_kind.get(fb) == "fmul":
                new_work[idx_f] = f"  {fdst} = fadd{fmf} {fty} {fb}, {fa}"
                changed = True

    # (g) v51 InstCombine folds:
    #   1. Chained bitcast: bitcast T2 (bitcast T1 %x to T2) to T3 -> bitcast T1 %x to T3
    new_work, _c_mm = _fold_add_nuw_nsw_and_minmax(new_work)
    if _c_mm:
        changed = True
    new_work, _c_snm = _fold_sub_and_neg_mul(new_work)
    if _c_snm:
        changed = True
    #   2. bitcast(select(c, bitcast(a), bitcast(b))) -> select(c, a, b)
    #   3. fptoui/fptosi.tz(fround.even(%x)) -> fptoui/fptosi.te(%x), and fptosi/fptoui.tz(trunc(%x)) -> %x
    #   4. shl(lshr(%x, k), k) -> and %x, -(1 << k) + known-trailing-zero-bits folding
    import struct as _struct
    def _i32_const_to_f32_str(v: str) -> Optional[str]:
        if not re.match(r"^-?\d+$", v):
            return None
        iv = int(v) & 0xFFFFFFFF
        if iv == 0:
            return "0.000000e+00"
        if iv == 0x80000000:
            return "-0.000000e+00"
        if (iv & 0x7FFFFFFF) < 0x00800000:
            return None
        fv = _struct.unpack("<f", _struct.pack("<I", iv))[0]
        if fv != fv:  # NaN
            return None
        # Check if exact short decimal (like 1.0, -1.0, 0.5) matches LLVM's APFloat print
        d_bits = _struct.unpack("<Q", _struct.pack("<d", float(fv)))[0]
        if fv == float(f"{fv:.6e}") and abs(fv) in (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 16.0, 100.0, 255.0, 256.0):
            return f"{fv:.6e}"
        return f"0x{d_bits:016X}"

    def _f32_const_to_i32_str(tok: str) -> Optional[str]:
        t = tok.strip()
        if t.startswith("0x") and len(t) == 18:
            try:
                d = struct.unpack(">d", bytes.fromhex(t[2:]))[0]
                return str(struct.unpack("<i", struct.pack("<f", d))[0])
            except (ValueError, OverflowError):
                return None
        try:
            d = float(t)
            return str(struct.unpack("<i", struct.pack("<f", d))[0])
        except (ValueError, OverflowError):
            return None

    bc_defs: dict[str, tuple[str, str, str]] = {}
    sel_defs: dict[str, tuple[str, str, str, str]] = {}
    fcmp_olt_2a: dict[str, tuple[str, str, str, str]] = {}
    xor_not_2a: dict[str, str] = {}
    sel_line_idx: dict[str, int] = {}
    _phi_i32_2a: set[str] = {
        _mp2a.group(1)
        for _l2a in new_work
        for _mp2a in (re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+i32\s+", _l2a.strip()),)
        if _mp2a
    }
    phi_defs_g: dict[str, tuple[int, str, list[tuple[str, str]]]] = {}
    fround_defs: dict[str, str] = {}
    ftrunc_defs: dict[str, str] = {}
    lshr_defs: dict[str, tuple[str, int]] = {}
    tz_bits: dict[str, int] = {}
    _uses_g = _count_uses(new_work)
    bc_blk_g: dict[str, str] = {}
    _cur_pb_g = "0"
    for _pi, _pl in enumerate(new_work):
        _ps = _pl.strip()
        _mpb = re.match(r"^(\d+):", _ps)
        if _mpb:
            _cur_pb_g = _mpb.group(1)
            continue
        _mb = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(.+?)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(.+)$", _ps)
        if _mb:
            bc_defs[_mb.group(1)] = (_mb.group(2).strip(), _mb.group(3), _mb.group(4).strip())
            bc_blk_g[_mb.group(1)] = _cur_pb_g
            continue
        _mfc2a = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))+)\s+olt\s+(float|half|double)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$",
            _ps,
        )
        if _mfc2a and "nsz" in _mfc2a.group(2) and ("malinnan" in _mfc2a.group(2) or "nnan" in _mfc2a.group(2)):
            fcmp_olt_2a[_mfc2a.group(1)] = (_mfc2a.group(2), _mfc2a.group(3), _mfc2a.group(4), _mfc2a.group(5))
            continue
        _mx2a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _ps)
        if _mx2a:
            xor_not_2a[_mx2a.group(1)] = _mx2a.group(2)
            continue
        _ms = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*\S+\s+(.+)$", _ps)
        if _ms:
            sel_defs[_ms.group(1)] = (_ms.group(2), _ms.group(3), _ms.group(4).strip(), _ms.group(5).strip())
            sel_line_idx[_ms.group(1)] = _pi
            continue
        _mp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+(\S+)\s+(.+)$", _ps)
        if _mp:
            phi_defs_g[_mp.group(1)] = (
                _pi,
                _mp.group(2),
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mp.group(3))],
            )

    _orig_def_idx_g: dict[str, int] = {}
    _requeued_dom_sels: set[str] = set()
    _freed_by_phi_bc_orig_idx: dict[str, int] = {}
    _cur_blk_g = "0"
    for idx_g in range(len(new_work)):
        sg = new_work[idx_g].strip()
        _mbg = re.match(r"^(\d+):", sg)
        if _mbg:
            _cur_blk_g = _mbg.group(1)
            continue
        _mdef_g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", sg)
        if _mdef_g:
            _orig_def_idx_g[_mdef_g.group(1)] = idx_g
        # 1. Chained bitcast & bitcast(select(bitcast, bitcast))
        mbc = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(.+?)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(.+)$",
            sg,
        )
        if mbc:
            bdst, bsty, bsrc, bdty = mbc.group(1), mbc.group(2).strip(), mbc.group(3), mbc.group(4).strip()
            if bsrc in bc_defs:
                orig_ty, orig_r, mid_ty = bc_defs[bsrc]
                if mid_ty == bsty:
                    if orig_ty == bdty:
                        if orig_r in sel_defs:
                            _requeued_dom_sels.add(orig_r)
                        new_work = _replace_ssa(new_work, bdst, orig_r)
                        new_work[idx_g] = ""
                        changed = True
                        continue
                    new_work[idx_g] = f"  {bdst} = bitcast {orig_ty} {orig_r} to {bdty}"
                    bc_defs[bdst] = (orig_ty, orig_r, bdty)
                    changed = True
                    continue
            if bsrc in sel_defs and _uses_g.get(bsrc, 0) == 1:
                scond, sty, sv1, sv2 = sel_defs[bsrc]
                if sty == bsty:
                    def _unbc(v: str) -> Optional[str]:
                        if v in bc_defs and bc_defs[v][2] == sty and bc_defs[v][0] == bdty:
                            _orig = bc_defs[v][1]
                            if sty == "float" and bdty == "i32" and _orig in sel_defs:
                                _, _osty, _os1, _os2 = sel_defs[_orig]
                                if _osty == "i32" and (
                                    (_os1 in bc_defs and bc_defs[_os1][0] == "float" and _uses_g.get(_os1, 0) == 1)
                                    or (_os2 in bc_defs and bc_defs[_os2][0] == "float" and _uses_g.get(_os2, 0) == 1)
                                ):
                                    return None
                            if sty == "float" and bdty == "i32" and _orig in phi_defs_g and _uses_g.get(_orig, 0) == 1:
                                _, _opty, _opairs = phi_defs_g[_orig]
                                if _opty == "i32" and all(
                                    (_ov in bc_defs and bc_defs[_ov][0] == "float" and bc_defs[_ov][2] == "i32")
                                    or _ov in ("undef", "poison")
                                    or _i32_const_to_f32_str(_ov) is not None
                                    for _ov, _ in _opairs
                                ):
                                    return None
                            return _orig
                        if v in ("undef", "poison"):
                            return v
                        if sty == "i32" and bdty == "float":
                            return _i32_const_to_f32_str(v)
                        if sty == "float" and bdty == "i32" and v == "0.000000e+00":
                            return "0"
                        return None
                    r1, r2 = _unbc(sv1), _unbc(sv2)
                    # Upstream foldOpIntoSelect: require same block and at least one arm constant or single-use bitcast
                    s_li_g = sel_line_idx.get(bsrc, -1)
                    same_blk_sel = (
                        s_li_g >= 0
                        and s_li_g < idx_g
                        and not any(re.match(r"^\d+:", new_work[k].strip()) for k in range(s_li_g + 1, idx_g))
                    )
                    arm1_ok = (sv1.startswith("%") and _uses_g.get(sv1, 0) == 1)
                    arm2_ok = (sv2.startswith("%") and _uses_g.get(sv2, 0) == 1)
                    if (not sv1.startswith("%")) and (not sv2.startswith("%")):
                        # RE: InstCombinerImpl::commonCastTransforms (0x022b1e60) skips
                        # FoldOpIntoSelect when Cond is a CmpInst whose operand type
                        # equals the Select's type (e.g. icmp i32 feeding select i32 C1, C2).
                        _sc_unnot_2a = xor_not_2a.get(scond)
                        _is_same_ty_cmp_2a = (
                            sty == "i32"
                            and any(
                                (_cl.strip().startswith(f"{scond} = icmp ") or (_sc_unnot_2a and _cl.strip().startswith(f"{_sc_unnot_2a} = icmp ")))
                                and " i32 " in _cl
                                for _cl in new_work
                            )
                        )
                        if not _is_same_ty_cmp_2a:
                            arm1_ok = True
                    _fc_key_pre = scond if scond in fcmp_olt_2a else (xor_not_2a.get(scond) if xor_not_2a.get(scond) in fcmp_olt_2a else None)
                    _fc_inv_pre = (_fc_key_pre is not None and _fc_key_pre != scond)
                    _is_spf_fmin_2a = False
                    if sty == "i32" and bdty == "float" and _fc_key_pre is not None and r1 is not None and r2 is not None:
                        _, _fty_p, _fl_p, _fr_p = fcmp_olt_2a[_fc_key_pre]
                        if _fty_p == "float" and ((not _fc_inv_pre and r1 == _fl_p and r2 == _fr_p) or (_fc_inv_pre and r1 == _fr_p and r2 == _fl_p)):
                            _is_spf_fmin_2a = True
                    # RE: InstCombinerImpl::visitBitCast (0x022b9840) folds bitcast(one-use select)
                    # whenever EITHER arm is a single-use bitcast from DestTy (not both required).
                    # Placement is at s_li_g iff foldSelectOpOp (0x0227d910) fired (both arms single-use),
                    # otherwise at idx_g (visitBitCast position).
                    _arms_use_ok = (arm1_ok or arm2_ok)
                    if same_blk_sel and r1 is not None and r2 is not None and (_arms_use_ok or _is_spf_fmin_2a):
                        # Upstream InstCombine visitSelectInst (foldSelectOpOp) runs before visitBitCast
                        # when both arms are single-use bitcasts from the same type, placing the new
                        # select at the select's position (s_li_g) rather than the trailing bitcast's.
                        _same_cond_nested_bc = (
                            (r1 in sel_defs and sel_defs[r1][0] == scond)
                            or (r2 in sel_defs and sel_defs[r2][0] == scond)
                        )
                        both_single_use_bc = (
                            sv1 in bc_defs
                            and sv2 in bc_defs
                            and (
                                (_uses_g.get(sv1, 0) == 1 and _uses_g.get(sv2, 0) == 1)
                                or (_same_cond_nested_bc and (_uses_g.get(sv1, 0) == 1 or _uses_g.get(sv2, 0) == 1))
                            )
                        )

                        if (
                            is_first_iter
                            and both_single_use_bc
                            and (
                                (bc_blk_g.get(sv1) != _cur_blk_g and _uses_g.get(r1, 0) == 2)
                                or (bc_blk_g.get(sv2) != _cur_blk_g and _uses_g.get(r2, 0) == 2)
                            )
                        ):
                            continue
                        if both_single_use_bc and s_li_g >= 0:
                            new_work[s_li_g] = f"  {bdst} = select i1 {scond}, {bdty} {r1}, {bdty} {r2}"
                            new_work[idx_g] = ""
                        else:
                            new_work[idx_g] = f"  {bdst} = select i1 {scond}, {bdty} {r1}, {bdty} {r2}"
                        bc_defs.pop(bdst, None)
                        changed = True
                        continue
                    elif (
                        same_blk_sel
                        and sty == "float"
                        and bdty == "i32"
                        and not (is_first_iter and ((r1 in _phi_i32_2a) or (r2 in _phi_i32_2a)))
                        and (
                            (r1 is not None and sv1 in bc_defs and _uses_g.get(sv1, 0) == 1)
                            or (r2 is not None and sv2 in bc_defs and _uses_g.get(sv2, 0) == 1)
                        )
                    ):
                        _pre_2a: list[str] = []
                        if r1 is not None:
                            _nr1 = r1
                        else:
                            _nr1 = f"%_bc2aa_{idx_g}"
                            _pre_2a.append(f"  {_nr1} = bitcast {sty} {sv1} to {bdty}")
                        if r2 is not None:
                            _nr2 = r2
                        else:
                            _nr2 = f"%_bc2ab_{idx_g}"
                            _pre_2a.append(f"  {_nr2} = bitcast {sty} {sv2} to {bdty}")
                        new_work[s_li_g] = ""
                        new_work[idx_g] = "\n".join(_pre_2a + [f"  {bdst} = select i1 {scond}, {bdty} {_nr1}, {bdty} {_nr2}"])
                        sel_defs[bdst] = (scond, bdty, _nr1, _nr2)
                        sel_line_idx[bdst] = idx_g
                        bc_defs.pop(bdst, None)
                        changed = True
                        continue
            # 2b. Upstream InstCombinerImpl::foldOpIntoPhi for bitcast i32 (phi i32 ...) to float
            if bsrc in phi_defs_g and _uses_g.get(bsrc, 0) == 1 and bsty == "i32" and bdty == "float":
                p_idx, p_ty, p_pairs = phi_defs_g[bsrc]
                if p_idx < idx_g and p_ty == "i32":
                    def _unbc_phi_arm(v: str) -> Optional[str]:
                        if v in bc_defs and bc_defs[v][2] == "i32" and bc_defs[v][0] == "float":
                            _fsrc = bc_defs[v][1]
                            if _fsrc in phi_defs_g and phi_defs_g[_fsrc][1] == "float" and _uses_g.get(_fsrc, 0) == 1:
                                if any(
                                    (_fpv in bc_defs and bc_defs[_fpv][0] == "i32" and bc_defs[_fpv][2] == "float")
                                    or _fpv in ("undef", "poison")
                                    or not _fpv.startswith("%")
                                    for _fpv, _ in phi_defs_g[_fsrc][2]
                                ):
                                    return None
                            # RE: InstCombinerImpl::commonCastTransforms (0x022b1e60) ->
                            # FoldOpIntoSelect (0x02260d50) folds `bitcast float (select C, Const, X) to i32`
                            # in RPO order before visitPHINode reaches downstream PHIs when C is not fcmp float.
                            if _fsrc in sel_defs and sel_defs[_fsrc][1] == "float" and _uses_g.get(_fsrc, 0) == 1:
                                _fs_c, _, _fs_a, _fs_b = sel_defs[_fsrc]
                                if (not _fs_a.startswith("%") or not _fs_b.startswith("%")) and not any(
                                    _cl.strip().startswith(f"{_fs_c} = fcmp ") and " float " in _cl
                                    for _cl in new_work
                                ) and not (
                                    (_fs_a.startswith("%") or _fs_b.startswith("%"))
                                    and p_idx < sel_line_idx.get(_fsrc, -1)
                                ):
                                    return None
                            return _fsrc
                        if v in ("undef", "poison"):
                            return v
                        cf = _i32_const_to_f32_str(v)
                        if cf is not None:
                            return cf
                        return None
                    # Upstream InstCombinerImpl::foldOpIntoPhi(BitCastInst) only folds when
                    # every incoming arm is directly _unbc-able (bitcast float->i32, const, undef,
                    # or poison); it does not look through SelectInsts.
                    can_fold_phi = True
                    new_phi_pairs: list[tuple[str, str]] = []
                    sels_to_convert: list[tuple[str, int, str, str, str]] = []
                    for pv, pb in p_pairs:
                        uv = _unbc_phi_arm(pv)
                        if uv is not None:
                            new_phi_pairs.append((uv, pb))
                        else:
                            can_fold_phi = False
                            break
                    if can_fold_phi and new_phi_pairs:
                        for s_reg, s_li, sc, ua, ub in sels_to_convert:
                            new_work[s_li] = f"  {s_reg} = select i1 {sc}, float {ua}, float {ub}"
                        # Insert new float phi at end of PHI group in this block, delete old i32 phi and bitcast
                        p_str = ", ".join(f"[ {v}, %{b} ]" for v, b in new_phi_pairs)
                        new_work[idx_g] = ""
                        # Upstream InstCombinerImpl::foldOpIntoPhi inserts NewPN in-place at PN's position
                        new_work[p_idx] = f"  {bdst} = phi float {p_str}"
                        for _pv_f, _ in p_pairs:
                            if _pv_f.startswith("%"):
                                _freed_by_phi_bc_orig_idx[_pv_f] = min(
                                    _freed_by_phi_bc_orig_idx.get(_pv_f, idx_g), idx_g
                                )
                        changed = True
                        continue
            bc_defs[bdst] = (bsty, bsrc, bdty)
            continue

        mphi_g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+(\S+)\s+(.+)$", sg)
        if mphi_g:
            phi_defs_g[mphi_g.group(1)] = (
                idx_g,
                mphi_g.group(2),
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", mphi_g.group(3))],
            )
            continue

        msel = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*\S+\s+(.+)$",
            sg,
        )
        if msel:
            sel_defs[msel.group(1)] = (msel.group(2), msel.group(3), msel.group(4), msel.group(5))
            sel_line_idx[msel.group(1)] = idx_g
            continue

        mfr = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*call(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+float\s+@llvm\.bifrost\.fround\.even\.f32\(float\s+(%[a-zA-Z0-9_.]+)\)$",
            sg,
        )
        if mfr:
            fround_defs[mfr.group(1)] = mfr.group(2)
            continue

        mft = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*call(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+float\s+@llvm\.trunc\.f32\(float\s+(%[a-zA-Z0-9_.]+)\)$",
            sg,
        )
        if mft:
            ftrunc_defs[mft.group(1)] = mft.group(2)
            continue

        mcv = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+(i\d+)\s+@llvm\.bifrost\.(fptoui|fptosi)\.tz\.(i\d+)\.f32\(float\s+(%[a-zA-Z0-9_.]+)\)$",
            sg,
        )
        if mcv:
            cdst, cty, cop, cty2, csrc = mcv.groups()
            if csrc in fround_defs:
                new_work[idx_g] = f"  {cdst} = call {cty} @llvm.bifrost.{cop}.te.{cty2}.f32(float {fround_defs[csrc]})"
                changed = True
                continue
            if csrc in ftrunc_defs:
                new_work[idx_g] = f"  {cdst} = call {cty} @llvm.bifrost.{cop}.tz.{cty2}.f32(float {ftrunc_defs[csrc]})"
                changed = True
                continue

        # 4. shl(lshr(x, k), k) -> and x, -(1 << k) + known trailing zeros
        mmul = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sg)
        if mmul:
            c = int(mmul.group(3))
            if c > 0:
                tz = (c & -c).bit_length() - 1
                tz_bits[mmul.group(1)] = min(32, tz + tz_bits.get(mmul.group(2), 0))
            continue

        mlsh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sg)
        if mlsh:
            lshr_defs[mlsh.group(1)] = (mlsh.group(2), int(mlsh.group(3)))
            continue

        mshl = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sg)
        if mshl:
            sdst, ssrc, sk = mshl.group(1), mshl.group(2), int(mshl.group(3))
            if ssrc in lshr_defs and lshr_defs[ssrc][1] == sk:
                orig_x = lshr_defs[ssrc][0]
                if tz_bits.get(orig_x, 0) >= sk:
                    new_work = _replace_ssa(new_work, sdst, orig_x)
                    new_work[idx_g] = ""
                    changed = True
                    continue
                mask_neg = -(1 << sk)
                _lshr_li = next(
                    (_li for _li in range(idx_g - 1, -1, -1) if new_work[_li].strip().startswith(f"{ssrc} = lshr ")),
                    -1,
                )
                _same_blk_lshr = (
                    _lshr_li >= 0
                    and _uses_g.get(ssrc, 0) == 1
                    and not any(re.match(r"^\d+:", new_work[_k].strip()) for _k in range(_lshr_li + 1, idx_g))
                )
                if _same_blk_lshr:
                    new_work[_lshr_li] = f"  {sdst} = and i32 {orig_x}, {mask_neg}"
                    new_work[idx_g] = ""
                else:
                    new_work[idx_g] = f"  {sdst} = and i32 {orig_x}, {mask_neg}"
                tz_bits[sdst] = max(sk, tz_bits.get(orig_x, 0))
                changed = True
                continue

        mand = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", sg)
        if mand:
            adst, asrc, amask = mand.group(1), mand.group(2), int(mand.group(3))
            tz = tz_bits.get(asrc, 0)
            if tz > 0 and amask >= 0 and (amask & ~((1 << tz) - 1)) == 0:
                new_work = _replace_ssa(new_work, adst, "0")
                new_work[idx_g] = ""
                changed = True
                continue

        madd0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*0$", sg)
        if madd0:
            new_work = _replace_ssa(new_work, madd0.group(1), madd0.group(2))
            new_work[idx_g] = ""
            changed = True
            continue

    new_work = [sub for x in new_work if x != "" for sub in x.split("\n")]

    # 2b9. ConstantFoldCastInstruction: fold `bitcast float <const> to i32` and `bitcast i32 <const> to float`
    _cf_bc_changed = False
    for _ci, _cl in enumerate(new_work):
        _cs = _cl.strip()
        if not _cs:
            continue
        _m_f2i_c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+([^%\s][^\s]*)\s+to\s+i32$", _cs)
        if _m_f2i_c:
            _cd, _cv = _m_f2i_c.groups()
            if _cv in ("undef", "poison"):
                _ci32 = _cv
            else:
                import struct as _st_cf
                try:
                    if _cv.startswith("0x") and not _cv.startswith("0xH") and len(_cv) == 18:
                        _fv = _st_cf.unpack(">d", bytes.fromhex(_cv[2:]))[0]
                    else:
                        _fv = float(_cv)
                    _u32 = _st_cf.unpack("<I", _st_cf.pack("<f", _fv))[0]
                    _ci32 = str(_u32 - (1 << 32) if _u32 >= (1 << 31) else _u32)
                except Exception:
                    _ci32 = None
            if _ci32 is not None:
                new_work[_ci] = ""
                new_work = _replace_ssa(new_work, _cd, _ci32)
                _cf_bc_changed = True
                changed = True
                continue
        _m_i2f_c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(-?\d+|undef|poison)\s+to\s+float$", _cs)
        if _m_i2f_c:
            _cd, _cv = _m_i2f_c.groups()
            _cf32 = _cv if _cv in ("undef", "poison") else _i32_const_to_f32_str(_cv)
            if _cf32 is not None:
                new_work[_ci] = ""
                new_work = _replace_ssa(new_work, _cd, _cf32)
                _cf_bc_changed = True
                changed = True
                continue
    if _cf_bc_changed:
        new_work = [ln for ln in new_work if ln]

    # 2c. Upstream InstCombinerImpl::foldIntegerTypedPHI (0x2317830) web closure:
    #     Convert closed webs of (phi i32 / select i32) whose external inputs are all
    #     bitcast float->i32 / constants / undef / poison and whose external uses are
    #     all bitcast i32->float into native float phis/selects.
    _web_bc_f2i: dict[str, str] = {}   # i32 reg -> float src
    _web_bc_i2f: dict[str, tuple[int, str]] = {}  # f32 dst -> (line_idx, i32 src)
    _web_phis: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    _web_fphis: dict[str, list[tuple[str, str]]] = {}
    _web_sels: dict[str, tuple[int, str, str, str]] = {}
    _web_fsels: dict[str, tuple[int, str, str, str]] = {}
    _web_fcmp_f32: set[str] = set()
    _web_uses_map: dict[str, list[tuple[int, str]]] = {}
    for _wi, _wl in enumerate(new_work):
        _ws = _wl.strip()
        if not _ws:
            continue
        _mbf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _ws)
        if _mbf:
            _web_bc_f2i[_mbf.group(1)] = _mbf.group(2)
        _mbi = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _ws)
        if _mbi:
            _web_bc_i2f[_mbi.group(1)] = (_wi, _mbi.group(2))
        _mwfp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+float\s+(.+)$", _ws)
        if _mwfp:
            _web_fphis[_mwfp.group(1)] = [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mwfp.group(2))]
        _mwp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+i32\s+(.+)$", _ws)
        if _mwp:
            _web_phis[_mwp.group(1)] = (
                _wi,
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mwp.group(2))],
            )
        _mws = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+([^,]+),\s*i32\s+(.+)$", _ws)
        if _mws:
            _web_sels[_mws.group(1)] = (_wi, _mws.group(2), _mws.group(3).strip(), _mws.group(4).strip())
        _mwfs = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*float\s+([^,]+),\s*float\s+(.+)$", _ws)
        if _mwfs:
            _web_fsels[_mwfs.group(1)] = (_wi, _mwfs.group(2), _mwfs.group(3).strip(), _mwfs.group(4).strip())
        _mwfc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp\b.*\bfloat\b", _ws)
        if _mwfc:
            _web_fcmp_f32.add(_mwfc.group(1))
        _mwd = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.*)$", _ws)
        _w_rhs = _mwd.group(2) if _mwd else _ws
        _w_dst = _mwd.group(1) if _mwd else ""
        for _rm in re.finditer(r"%[a-zA-Z0-9_.]+", _w_rhs):
            _web_uses_map.setdefault(_rm.group(0), []).append((_wi, _w_dst))

    _web_demotable_fphis: set[str] = {
        _fp for _fp, _fpairs in _web_fphis.items()
        if len(_web_uses_map.get(_fp, ())) == 1
        and any(
            _fpv in _web_bc_i2f or _fpv in ("undef", "poison") or not _fpv.startswith("%")
            for _fpv, _ in _fpairs
        )
    }
    # RE: InstCombinerImpl::commonCastTransforms (0x022b1e60) -> FoldOpIntoSelect (0x02260d50)
    # folds `bitcast float (select i1 C, float Const, float X) to i32` in RPO order
    # before visitPHINode reaches downstream `phi i32`s whenever C is not an fcmp on float.
    _web_foldable_fsels: dict[str, tuple[int, bool]] = {
        _fs: (_fsli, (not _fsa.startswith("%") and not _fsb.startswith("%")))
        for _fs, (_fsli, _fsc, _fsa, _fsb) in _web_fsels.items()
        if len(_web_uses_map.get(_fs, ())) == 1
        and _fsc not in _web_fcmp_f32
        and (not _fsa.startswith("%") or not _fsb.startswith("%"))
    }

    if _web_phis:
        # Upstream InstCombinerImpl::optimizeBitCastFromPhi (InstCombineCasts.cpp):
        # Phase 1: Single-root backward DFS from a BitCast(PHI) root over incoming PHIs.
        # Phase 2: Every user of every visited PHI must be either in Visited or a
        #          BitCast i32->float (rejecting diamond-shared PHIs like %2861 feeding
        #          two independent roots %723 and %730).
        _web_nodes = set(_web_phis.keys())
        _converted_web: set[str] = set()
        _cyc_cloned = False
        _web_roots: list[tuple[int, str]] = []
        _seen_roots: set[str] = set()
        for _udst, (_uli, _usrc) in _web_bc_i2f.items():
            if _usrc in _web_nodes and _usrc not in _seen_roots:
                _seen_roots.add(_usrc)
                _web_roots.append((_uli, _usrc))
        for _root_bc_li, _seed_phi in _web_roots:
            if _seed_phi in _converted_web:
                continue
            # Phase 1: backward DFS over incoming phi/select i32 operands
            _comp: set[str] = set()
            _q = [_seed_phi]
            _valid_comp = True
            while _q and _valid_comp:
                _cur = _q.pop()
                if _cur in _comp:
                    continue
                if _cur in _converted_web:
                    _valid_comp = False
                    break
                _comp.add(_cur)
                if _cur in _web_phis:
                    _in_vals = [_iv for _iv, _ in _web_phis[_cur][1]]
                else:
                    _, _, _sa, _sb = _web_sels[_cur]
                    _in_vals = [_sa, _sb]
                for _iv in _in_vals:
                    if _iv in _web_nodes:
                        if _iv not in _comp:
                            _q.append(_iv)
                    elif _iv in _web_bc_f2i:
                        _fsrc_iv = _web_bc_f2i[_iv]
                        if _fsrc_iv in _web_demotable_fphis:
                            _valid_comp = False
                            break
                        if _fsrc_iv in _web_foldable_fsels:
                            _fs_li, _fs_both_const = _web_foldable_fsels[_fsrc_iv]
                            # In forward RPO, visitBitCast folds select(C, Const, X) before
                            # optimizeBitCastFromPhi(root_bc) only if defined earlier than
                            # the root bitcast i32->float (or both arms are constants).
                            if _fs_both_const or _fs_li < _root_bc_li:
                                _valid_comp = False
                                break
                    elif _iv in ("undef", "poison") or _i32_const_to_f32_str(_iv) is not None:
                        pass
                    else:
                        _valid_comp = False
                        break
            if not _valid_comp:
                continue
            # Phase 2: verify all users of every PHI in _comp are inside _comp or bitcast i32->float
            _ext_i2f: list[tuple[int, str, str]] = []
            for _cur in _comp:
                for _uli, _udst in _web_uses_map.get(_cur, []):
                    if _udst in _comp:
                        continue
                    elif _udst in _web_bc_i2f and _web_bc_i2f[_udst][1] == _cur:
                        _ext_i2f.append((_uli, _udst, _cur))
                    else:
                        _valid_comp = False
                        break
                if not _valid_comp:
                    break
            if not _valid_comp or not _ext_i2f:
                continue
            _converted_web |= _comp
            # Detect whether the phi i32 web contains a cycle (loop-carried PHI cycle).
            # InstCombine creates parallel phi float nodes before each phi i32 and relies
            # on local DCE (isInstructionTriviallyDead) to erase the old phi i32s; for
            # cyclic webs, the old phi i32s retain self/cycle uses and remain alive.
            _comp_edges: dict[str, list[str]] = {}
            for _cn in _comp:
                if _cn in _web_phis:
                    _comp_edges[_cn] = [v for v, _ in _web_phis[_cn][1] if v in _comp]
                elif _cn in _web_sels:
                    _, _, _sa, _sb = _web_sels[_cn]
                    _comp_edges[_cn] = [v for v in (_sa, _sb) if v in _comp]
            _has_cycle = False
            _state: dict[str, int] = {}
            def _dfs_cyc(u: str) -> bool:
                _state[u] = 1
                for nxt in _comp_edges.get(u, []):
                    st = _state.get(nxt, 0)
                    if st == 1:
                        return True
                    if st == 0 and _dfs_cyc(nxt):
                        return True
                _state[u] = 2
                return False
            for _cn in _comp:
                if _state.get(_cn, 0) == 0 and _dfs_cyc(_cn):
                    _has_cycle = True
                    break

            if _has_cycle:
                _clone_map = {_cn: f"%_fweb_{_cn.lstrip('%')}" for _cn in _comp}
                def _map_web_val_cyc(v: str) -> str:
                    if v in _clone_map:
                        return _clone_map[v]
                    if v in ("undef", "poison"):
                        return v
                    if v in _web_bc_f2i:
                        return _web_bc_f2i[v]
                    cf = _i32_const_to_f32_str(v)
                    return cf if cf is not None else v
                for _cn in _comp:
                    if _cn in _web_phis:
                        _cli, _cpairs = _web_phis[_cn]
                        _pstr = ", ".join(f"[ {_map_web_val_cyc(v)}, %{b} ]" for v, b in _cpairs)
                        new_work[_cli] = f"  {_clone_map[_cn]} = phi float {_pstr}\n" + new_work[_cli]
                    elif _cn in _web_sels:
                        _cli, _sc, _sa, _sb = _web_sels[_cn]
                        new_work[_cli] = (
                            f"  {_clone_map[_cn]} = select i1 {_sc}, float {_map_web_val_cyc(_sa)}, float {_map_web_val_cyc(_sb)}\n"
                            + new_work[_cli]
                        )
                for _uli, _udst, _usrc in _ext_i2f:
                    new_work[_uli] = ""
                    new_work = _replace_ssa(new_work, _udst, _clone_map[_usrc])
                _cyc_cloned = True
                changed = True
            else:
                def _map_web_val(v: str) -> str:
                    if v in _comp or v in ("undef", "poison"):
                        return v
                    if v in _web_bc_f2i:
                        return _web_bc_f2i[v]
                    cf = _i32_const_to_f32_str(v)
                    return cf if cf is not None else v
                for _cn in _comp:
                    if _cn in _web_phis:
                        _cli, _cpairs = _web_phis[_cn]
                        _pstr = ", ".join(f"[ {_map_web_val(v)}, %{b} ]" for v, b in _cpairs)
                        new_work[_cli] = f"  {_cn} = phi float {_pstr}"
                    elif _cn in _web_sels:
                        _cli, _sc, _sa, _sb = _web_sels[_cn]
                        _ma2c, _mb2c = _map_web_val(_sa), _map_web_val(_sb)
                        new_work[_cli] = f"  {_cn} = select i1 {_sc}, float {_ma2c}, float {_mb2c}"
                for _uli, _udst, _usrc in _ext_i2f:
                    new_work[_uli] = ""
                    new_work = _replace_ssa(new_work, _udst, _usrc)
                changed = True

        if _cyc_cloned:
            new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # 2c2. Upstream InstCombinerImpl::FoldOpIntoSelect (0x2260d50) for BitCastInst i32 -> float:
    #      bitcast i32 (select i1 %C, i32 TV, i32 FV) to float (single-use select, >=1 ConstantInt arm)
    #      -> bitcast non-const arm to float + select i1 %C, float TV_f, float FV_f
    _fios_uses = _count_uses(new_work)
    _fios_sels: dict[str, tuple[int, str, str, str]] = {}
    _fios_sel_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+([^,]+),\s*i32\s+(.+)$")
    _fios_bc_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$")
    for _fi, _fl in enumerate(new_work):
        _ms = _fios_sel_re.match(_fl.strip())
        if _ms:
            _fios_sels[_ms.group(1)] = (_fi, _ms.group(2), _ms.group(3).strip(), _ms.group(4).strip())
    _fios_changed = False
    for _fi, _fl in enumerate(new_work):
        _mb = _fios_bc_re.match(_fl.strip())
        if not _mb:
            continue
        _bdst, _bsrc = _mb.groups()
        if _bsrc not in _fios_sels or _fios_uses.get(_bsrc, 0) != 1:
            continue
        _sli, _sc, _stv, _sfv = _fios_sels[_bsrc]
        _tv_c = re.match(r"^-?\d+$", _stv) is not None
        _fv_c = re.match(r"^-?\d+$", _sfv) is not None
        if not (_tv_c ^ _fv_c):
            continue
        _const_str = _stv if _tv_c else _sfv
        _var_str = _sfv if _tv_c else _stv
        if not _var_str.startswith("%"):
            continue
        # Do not push bitcast i32->float into `select C, ConstInt, %var` when
        # %var is a multi-use `bitcast float->i32`: that does not eliminate %var
        # and prevents matching oracle's `select i1 C, i32 Const, i32 %var` +
        # `bitcast i32 to float` (08fcf1b5ebe1).
        if _fios_uses.get(_var_str, 0) > 1 and any(
            _vl.strip().startswith(f"{_var_str} = bitcast float ")
            for _vl in new_work
        ):
            continue
        _cf32 = _i32_const_to_f32_str(_const_str)
        if _cf32 is None:
            continue
        _tmp_bc = f"%_fios_bc_{_fi}"
        _ftv = _cf32 if _tv_c else _tmp_bc
        _ffv = _tmp_bc if _tv_c else _cf32
        new_work[_sli] = ""
        new_work[_fi] = f"  {_tmp_bc} = bitcast i32 {_var_str} to float\n  {_bdst} = select i1 {_sc}, float {_ftv}, float {_ffv}"
        _fios_changed = True
        changed = True
    if _fios_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # 2c3. Upstream InstCombinerImpl::visitSelectInst (select i1 A, i1 B, i1 false -> and i1 A, B
    #      when B is guaranteed not to be poison, e.g. fcmp without nnan/ninf).
    _non_poison_i1: set[str] = set()
    for _fl in new_work:
        _fs = _fl.strip()
        _mfc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp\s+(.+)$", _fs)
        if _mfc and not re.search(r"\b(?:nnan|ninf)\b", _mfc.group(2)):
            _non_poison_i1.add(_mfc.group(1))
    _s2a_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i1\s+(%[a-zA-Z0-9_.]+),\s*i1\s+false$")
    for _fi, _fl in enumerate(new_work):
        _ms2a = _s2a_re.match(_fl.strip())
        if _ms2a and _ms2a.group(3) in _non_poison_i1:
            new_work[_fi] = f"  {_ms2a.group(1)} = and i1 {_ms2a.group(2)}, {_ms2a.group(3)}"
            changed = True

    # 2d. InstCombinerImpl::foldOpIntoPhi(BitCastInst):
    #     For `%bc = bitcast i32 %phi to float` where `%phi` has single use `%bc`,
    #     at least one incoming arm is poison/undef/const/bitcast(float->i32), and every
    #     other incoming arm comes from an unconditional predecessor (`br label %merge`),
    #     materialize `bitcast i32 %v to float` before that predecessor's terminator and
    #     rewrite `%phi` to `phi float`.
    _blk_ranges_2d: dict[str, tuple[int, int]] = {}
    _def_blk_2d: dict[str, str] = {}
    _cur_b2d = "0"
    _cur_start2d = 0
    for _i2d, _l2d in enumerate(new_work):
        _s2d = _l2d.strip()
        _mb2d = re.match(r"^(\d+):", _s2d)
        if _mb2d:
            _blk_ranges_2d[_cur_b2d] = (_cur_start2d, _i2d)
            _cur_b2d = _mb2d.group(1)
            _cur_start2d = _i2d
        else:
            _md2d = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", _s2d)
            if _md2d:
                _def_blk_2d[_md2d.group(1)] = _cur_b2d
    _blk_ranges_2d[_cur_b2d] = (_cur_start2d, len(new_work))

    _2d_changed = False
    _2d_done_phis: set[str] = set()
    for _bc_dst, (_bc_li, _bc_src) in list(_web_bc_i2f.items()):
        if _bc_src not in _web_phis or _bc_src in _2d_done_phis:
            continue
        _p_uses = _web_uses_map.get(_bc_src, [])
        if not _p_uses:
            continue
        # All uses of the i32 PHI must be `bitcast i32 %phi to float`
        if not all(_ud in _web_bc_i2f and _web_bc_i2f[_ud][1] == _bc_src for _, _ud in _p_uses):
            continue
        _p_li, _p_pairs = _web_phis[_bc_src]
        if not _p_pairs or not new_work[_p_li].strip():
            continue

        # Must have at least one cheap/constant arm (poison/undef/const/bitcast) AND at least one non-cheap arm
        _has_const_cheap = False
        _has_bc_cheap = False
        _need_bc: list[tuple[int, str, str]] = []  # (arm_idx, val, pred_lbl)
        _ok_2d = True
        for _ai, (_av, _ab) in enumerate(_p_pairs):
            if _av in ("undef", "poison") or _i32_const_to_f32_str(_av) is not None:
                _has_const_cheap = True
            elif _av in _web_bc_f2i and _web_bc_f2i[_av] not in _web_demotable_fphis:
                _has_bc_cheap = True
            else:
                # Check predecessor ends with unconditional `br label %...`
                _brng = _blk_ranges_2d.get(_ab)
                if _brng is None:
                    _ok_2d = False
                    break
                _term_i = _brng[1] - 1
                while _term_i > _brng[0] and not new_work[_term_i].strip():
                    _term_i -= 1
                if not new_work[_term_i].splitlines()[-1].strip().startswith("br label %"):
                    _ok_2d = False
                    break
                _need_bc.append((_ai, _av, _ab))
        # RE: InstCombinerImpl::foldOpIntoPhi (0x022612c0, lines 88-112) only treats
        # Constant incoming values as cheap (never non-constant bitcasts) and allows
        # at most one non-constant incoming value.
        if not (_ok_2d and _has_const_cheap and _need_bc):
            continue
        # Materialize bitcast before each needed predecessor's terminator
        _arm_map: dict[int, str] = {}
        for _ai, _av, _ab in _need_bc:
            _brng = _blk_ranges_2d[_ab]
            _term_i = _brng[1] - 1
            while _term_i > _brng[0] and not new_work[_term_i].strip():
                _term_i -= 1
            _new_bc = f"%_fop_bc_{_p_li}_{_ai}"
            _tlines = new_work[_term_i].splitlines()
            # If this multi-use PHI was delayed past Iteration 1 while its earlier
            # select user folded, place its predecessor bitcast before an existing
            # trailing bitcast in the same predecessor block from a sibling PHI.
            _ins_before_prev = False
            if not is_first_iter and len(_p_uses) >= 2 and _term_i > _brng[0]:
                _prev_i = _term_i - 1
                while _prev_i > _brng[0] and not new_work[_prev_i].strip():
                    _prev_i -= 1
                _prev_s = new_work[_prev_i].strip()
                _mprev_bc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+%[a-zA-Z0-9_.]+\s+to\s+float$", _prev_s)
                if _mprev_bc:
                    _pbc_reg = _mprev_bc.group(1)
                    _my_pblk = _def_blk_2d.get(_bc_src)
                    for _fp_r, _fp_arms in _web_fphis.items():
                        if _def_blk_2d.get(_fp_r) == _my_pblk and any(_fv == _pbc_reg and _fb == _ab for _fv, _fb in _fp_arms):
                            new_work[_prev_i] = f"  {_new_bc} = bitcast i32 {_av} to float\n" + new_work[_prev_i]
                            _ins_before_prev = True
                            break
            if not _ins_before_prev:
                new_work[_term_i] = "\n".join(_tlines[:-1] + [f"  {_new_bc} = bitcast i32 {_av} to float", _tlines[-1]])
            _arm_map[_ai] = _new_bc
        _new_arms: list[str] = []
        for _ai, (_av, _ab) in enumerate(_p_pairs):
            if _ai in _arm_map:
                _mv = _arm_map[_ai]
            elif _av in _web_bc_f2i:
                _mv = _web_bc_f2i[_av]
            elif _av in ("undef", "poison"):
                _mv = _av
            else:
                _mv = _i32_const_to_f32_str(_av) or _av
            _new_arms.append(f"[ {_mv}, %{_ab} ]")
        new_work[_p_li] = f"  {_bc_src} = phi float " + ", ".join(_new_arms)
        for _uli2d, _ud2d in _p_uses:
            new_work[_uli2d] = ""
            new_work = _replace_ssa(new_work, _ud2d, _bc_src)
        _2d_done_phis.add(_bc_src)
        _2d_changed = True
        changed = True
    # Symmetric InstCombinerImpl::foldOpIntoPhi(BitCastInst) for `bitcast float (phi float) to i32`
    _fphis_2d: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    _f2i_2d: dict[str, tuple[int, str]] = {}
    _i2f_2d_src: dict[str, str] = {}
    for _i2df, _l2df in enumerate(new_work):
        _s2df = _l2df.strip()
        if not _s2df:
            continue
        _mfphi = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+float\s+(.+)$", _s2df)
        if _mfphi:
            _fphis_2d[_mfphi.group(1)] = (
                _i2df,
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mfphi.group(2))],
            )
        _mf2i = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s2df)
        if _mf2i:
            _f2i_2d[_mf2i.group(1)] = (_i2df, _mf2i.group(2))
        _mi2f = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s2df)
        if _mi2f:
            _i2f_2d_src[_mi2f.group(1)] = _mi2f.group(2)

    # Build CFG successor map for LLVM 15 llvm::isPotentiallyReachable (Analysis/CFG.cpp, Limit=32).
    # In LLVM 15 InstructionCombining.cpp::foldOpIntoPhi, hoisting a non-simplifying op (e.g. bitcast)
    # into a predecessor block InBB is rejected when isPotentiallyReachable(PN->getParent(), InBB)
    # returns true (either a real backedge/cycle or the 32-block DFS search cap is hit).
    _cfg_succs_2d: dict[str, list[str]] = {}
    for _bb_lbl_2d, (_bb_s_2d, _bb_e_2d) in _blk_ranges_2d.items():
        _ti_2d = _bb_e_2d - 1
        while _ti_2d >= _bb_s_2d and not new_work[_ti_2d].strip():
            _ti_2d -= 1
        if _ti_2d >= _bb_s_2d:
            _tline_2d = new_work[_ti_2d].splitlines()[-1].strip()
            if _tline_2d.startswith(("br ", "switch ")):
                _cfg_succs_2d[_bb_lbl_2d] = re.findall(r"label\s+%(\d+)", _tline_2d)
            else:
                _cfg_succs_2d[_bb_lbl_2d] = []
        else:
            _cfg_succs_2d[_bb_lbl_2d] = []

    def _is_potentially_reachable_2d(start_bb: str, target_bb: str, limit: int = 32) -> bool:
        # Exact mirror of LLVM 15 isPotentiallyReachableFromMany (SmallVector LIFO DFS, Limit=32).
        wl = [start_bb]
        vis: set[str] = set()
        rem = limit
        while wl:
            bb = wl.pop()
            if bb in vis:
                continue
            vis.add(bb)
            if bb == target_bb:
                return True
            rem -= 1
            if rem == 0:
                return True
            for succ in _cfg_succs_2d.get(bb, ()):
                wl.append(succ)
        return False

    _f2i_2d_created: set[str] = set()
    for _bc_dst, (_bc_li, _bc_src) in (list(_f2i_2d.items()) if is_first_iter else []):
        if _bc_src not in _fphis_2d:
            continue
        _p_uses = _web_uses_map.get(_bc_src, [])
        if len(_p_uses) != 1 or _p_uses[0][1] != _bc_dst:
            continue
        _bc_dst_uses = _web_uses_map.get(_bc_dst, [])
        if any(_u_dst in _i2f_2d_src for _, _u_dst in _bc_dst_uses):
            continue
        if any(
            _u_dst in _web_sels and any(_su in _i2f_2d_src for _, _su in _web_uses_map.get(_u_dst, []))
            for _, _u_dst in _bc_dst_uses
        ):
            continue
        _p_li, _p_pairs = _fphis_2d[_bc_src]
        if not _p_pairs or not new_work[_p_li].strip() or not new_work[_bc_li].strip():
            continue
        _phi_bb_2d = _def_blk_2d.get(_bc_src)
        _has_cheap = False
        _need_bc: list[tuple[int, str, str]] = []
        _ok_2df = True
        for _ai, (_av, _ab) in enumerate(_p_pairs):
            if _av in _i2f_2d_src or _av in ("undef", "poison") or _f32_const_to_i32_str(_av) is not None:
                _has_cheap = True
            else:
                _brng = _blk_ranges_2d.get(_ab)
                if _brng is None:
                    _ok_2df = False
                    break
                _term_i = _brng[1] - 1
                while _term_i > _brng[0] and not new_work[_term_i].strip():
                    _term_i -= 1
                if not new_work[_term_i].splitlines()[-1].strip().startswith("br label %"):
                    _ok_2df = False
                    break
                if _phi_bb_2d is not None and _is_potentially_reachable_2d(_phi_bb_2d, _ab):
                    _ok_2df = False
                    break
                _need_bc.append((_ai, _av, _ab))
        if not (_ok_2df and _has_cheap):
            continue
        _arm_map_f: dict[int, str] = {}
        for _ai, _av, _ab in _need_bc:
            _brng = _blk_ranges_2d[_ab]
            _term_i = _brng[1] - 1
            while _term_i > _brng[0] and not new_work[_term_i].strip():
                _term_i -= 1
            _new_bc = f"%_fop_f2i_{_p_li}_{_ai}"
            _tlines = new_work[_term_i].splitlines()
            new_work[_term_i] = "\n".join(_tlines[:-1] + [f"  {_new_bc} = bitcast float {_av} to i32", _tlines[-1]])
            _arm_map_f[_ai] = _new_bc
        _new_arms_f: list[str] = []
        for _ai, (_av, _ab) in enumerate(_p_pairs):
            if _ai in _arm_map_f:
                _mv = _arm_map_f[_ai]
            elif _av in _i2f_2d_src:
                _mv = _i2f_2d_src[_av]
            elif _av in ("undef", "poison"):
                _mv = _av
            else:
                _mv = _f32_const_to_i32_str(_av) or _av
            _new_arms_f.append(f"[ {_mv}, %{_ab} ]")
        new_work[_p_li] = f"  {_bc_src} = phi i32 " + ", ".join(_new_arms_f)
        _f2i_2d_created.add(_bc_src)
        new_work[_bc_li] = ""
        new_work = _replace_ssa(new_work, _bc_dst, _bc_src)
        _2d_changed = True
        changed = True
    if _2d_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # 2d2. InstCombinerImpl::foldOpIntoPhi(BinaryOperator):
    #      For `fmul nsz [flags] float %phi, C` where `%phi` is a single-use `phi float`
    #      with at least one `0.000000e+00` (or undef/poison) arm and every non-zero arm
    #      comes from an unconditional predecessor (`br label %merge`), materialize `fmul`
    #      before each such predecessor's terminator and fold `0.0 * C -> 0.0`.
    _blk_ranges_2d2: dict[str, tuple[int, int]] = {}
    _cur_b2d2 = "0"
    _cur_s2d2 = 0
    _phi_f_2d2: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    _uses_2d2 = _count_uses(new_work)
    for _i2d2, _l2d2 in enumerate(new_work):
        _s2d2 = _l2d2.strip()
        _mb2d2 = re.match(r"^(\d+):", _s2d2)
        if _mb2d2:
            _blk_ranges_2d2[_cur_b2d2] = (_cur_s2d2, _i2d2)
            _cur_b2d2 = _mb2d2.group(1)
            _cur_s2d2 = _i2d2
            continue
        _mpf2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+float\s+(.+)$", _s2d2)
        if _mpf2:
            _phi_f_2d2[_mpf2.group(1)] = (
                _i2d2,
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mpf2.group(2))],
            )
    _blk_ranges_2d2[_cur_b2d2] = (_cur_s2d2, len(new_work))

    _2d2_changed = False
    for _i2d2, _l2d2 in enumerate(new_work):
        _s2d2 = _l2d2.strip()
        _mfm2 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fmul((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+float\s+(%[a-zA-Z0-9_.]+),\s*([^%\s][^,\s]*)$",
            _s2d2,
        )
        if not _mfm2:
            continue
        _fd2, _ffmf2, _fphi2, _fconst2 = _mfm2.groups()
        if "nsz" not in _ffmf2 or _fphi2 not in _phi_f_2d2 or _uses_2d2.get(_fphi2, 0) != 1:
            continue
        _pli2, _ppairs2 = _phi_f_2d2[_fphi2]
        # PHI must appear before the FMul (FMul with constant RHS is safe to hoist across blocks)
        _has_const2 = False
        _const_folded2: dict[int, str] = {}
        _need_op2: list[tuple[int, str, str]] = []
        _ok_2d2 = True
        _ic_rhs2 = _f32_const_to_i32_str(_fconst2)
        for _ai2, (_av2, _ab2) in enumerate(_ppairs2):
            if _av2 in ("undef", "poison"):
                _has_const2 = True
                _const_folded2[_ai2] = _av2
            elif _av2 in ("0.000000e+00", "-0.000000e+00"):
                _has_const2 = True
                _const_folded2[_ai2] = "0.000000e+00"
            elif not _av2.startswith("%") and _ic_rhs2 is not None:
                _ic_lhs2 = _f32_const_to_i32_str(_av2)
                if _ic_lhs2 is not None:
                    _fa2 = _struct.unpack("<f", _struct.pack("<i", int(_ic_lhs2)))[0]
                    _fb2 = _struct.unpack("<f", _struct.pack("<i", int(_ic_rhs2)))[0]
                    _pr2 = _struct.unpack("<f", _struct.pack("<f", _fa2 * _fb2))[0]
                    if _pr2 == _pr2:
                        _pi2 = _struct.unpack("<i", _struct.pack("<f", _pr2))[0]
                        _fs2 = _i32_const_to_f32_str(str(_pi2))
                        if _fs2 is not None:
                            _has_const2 = True
                            _const_folded2[_ai2] = _fs2
                            continue
                _ok_2d2 = False
                break
            else:
                _br2 = _blk_ranges_2d2.get(_ab2)
                if _br2 is None:
                    _ok_2d2 = False
                    break
                _ti2 = _br2[1] - 1
                while _ti2 > _br2[0] and not new_work[_ti2].strip():
                    _ti2 -= 1
                if not new_work[_ti2].splitlines()[-1].strip().startswith("br label %"):
                    _ok_2d2 = False
                    break
                _need_op2.append((_ai2, _av2, _ab2))
        if not (_ok_2d2 and _has_const2 and len(_need_op2) == 1):
            continue
        _arm_m2: dict[int, str] = {}
        for _ai2, _av2, _ab2 in _need_op2:
            _br2 = _blk_ranges_2d2[_ab2]
            _ti2 = _br2[1] - 1
            while _ti2 > _br2[0] and not new_work[_ti2].strip():
                _ti2 -= 1
            _nfm = f"%_fop_fm_{_pli2}_{_ai2}"
            _tl2 = new_work[_ti2].splitlines()
            new_work[_ti2] = "\n".join(_tl2[:-1] + [f"  {_nfm} = fmul{_ffmf2} float {_av2}, {_fconst2}", _tl2[-1]])
            _arm_m2[_ai2] = _nfm
        _narms2 = [
            f"[ {_arm_m2[_ai2] if _ai2 in _arm_m2 else _const_folded2[_ai2]}, %{_ab2} ]"
            for _ai2, (_av2, _ab2) in enumerate(_ppairs2)
        ]
        new_work[_pli2] = f"  {_fphi2} = phi float " + ", ".join(_narms2)
        new_work[_i2d2] = ""
        new_work = _replace_ssa(new_work, _fd2, _fphi2)
        _2d2_changed = True
        changed = True
    if _2d2_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # 2e. InstCombinerImpl::foldPHIArgOpIntoPHI(BitCastInst):
    #     When all incoming values of `phi i32` are single-use `bitcast float %x to i32`
    #     (or 0/undef/poison), rewrite the phi to `phi float` and insert a single
    #     `bitcast float %phi to i32` right after the block's PHIs.
    _bc_f2i_2e: dict[str, tuple[int, str]] = {}
    _load_i32_2e: dict[str, int] = {}
    _phi_i32_2e: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    _use_cnt_2e: dict[str, int] = {}
    for _i2e, _l2e in enumerate(new_work):
        _s2e = _l2e.strip()
        if not _s2e:
            continue
        _mbf2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s2e)
        if _mbf2 and _mbf2.group(2) not in _web_foldable_fsels:
            _bc_f2i_2e[_mbf2.group(1)] = (_i2e, _mbf2.group(2))
        _mld2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+i32,\s*i32\b", _s2e)
        if _mld2:
            _load_i32_2e[_mld2.group(1)] = _i2e
        _mwp2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+i32\s+(.+)$", _s2e)
        if _mwp2:
            _phi_i32_2e[_mwp2.group(1)] = (
                _i2e,
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mwp2.group(2))],
            )
        _mwd2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.*)$", _s2e)
        _rhs2 = _mwd2.group(2) if _mwd2 else _s2e
        for _rm2 in re.finditer(r"%[a-zA-Z0-9_.]+", _rhs2):
            _use_cnt_2e[_rm2.group(0)] = _use_cnt_2e.get(_rm2.group(0), 0) + 1

    def _is_convertible_child_phi_2e(_cp: str) -> bool:
        if _cp not in _phi_i32_2e or _use_cnt_2e.get(_cp, 0) != 1:
            return False
        _cpli, _cppairs = _phi_i32_2e[_cp]
        if not _cppairs or not new_work[_cpli].strip():
            return False
        for _cav, _ in _cppairs:
            if _cav in ("undef", "poison") or _i32_const_to_f32_str(_cav) is not None:
                continue
            if _cav in _load_i32_2e and _use_cnt_2e.get(_cav, 0) == 1:
                continue
            return False
        return True

    _2e_changed = False
    _2e_deferred: dict[int, list[str]] = {}
    for _p_reg, (_p_li, _p_pairs) in _phi_i32_2e.items():
        if not _p_pairs or not new_work[_p_li].strip():
            continue
        _in_phi_cnt: dict[str, int] = {}
        for _av, _ in _p_pairs:
            _in_phi_cnt[_av] = _in_phi_cnt.get(_av, 0) + 1
        # Upstream foldPHIArgOpIntoPHI / foldIntegerTypedPHI: find first non-constant incoming
        # bitcast with hasOneUser() (all uses in this PHI).
        _first_bc = None
        for _av0, _ in _p_pairs:
            if _av0 in ("undef", "poison") or _i32_const_to_f32_str(_av0) is not None:
                continue
            _first_bc = _av0
            break
        if _first_bc is None or _first_bc not in _bc_f2i_2e or _use_cnt_2e.get(_first_bc, 0) != _in_phi_cnt[_first_bc]:
            continue
        _child_phis_2e: list[str] = []
        _ok_2e = True
        for _av, _ in _p_pairs:
            if _av in _bc_f2i_2e:
                if _use_cnt_2e.get(_av, 0) != _in_phi_cnt[_av]:
                    _ok_2e = False
                    break
            elif _av in ("undef", "poison") or _i32_const_to_f32_str(_av) is not None:
                pass
            elif _is_convertible_child_phi_2e(_av):
                _child_phis_2e.append(_av)
            else:
                _ok_2e = False
                break
        _num_bc_arms_2e = sum(1 for _av, _ in _p_pairs if _av in _bc_f2i_2e)
        if not _ok_2e or _num_bc_arms_2e < 2:
            continue
        # Convert any single-use child load-backed phi i32s to phi float first (foldIntegerTypedPHI).
        for _cp in _child_phis_2e:
            _cpli, _cppairs = _phi_i32_2e[_cp]
            _new_cparms: list[str] = []
            for _ci, (_cav, _cab) in enumerate(_cppairs):
                if _cav in _load_i32_2e:
                    _ldi = _load_i32_2e[_cav]
                    _lbc = f"%_phi2e_lbc_{_ldi}"
                    new_work[_ldi] = new_work[_ldi] + f"\n  {_lbc} = bitcast i32 {_cav} to float"
                    _new_cparms.append(f"[ {_lbc}, %{_cab} ]")
                elif _cav in ("undef", "poison"):
                    _new_cparms.append(f"[ {_cav}, %{_cab} ]")
                else:
                    _new_cparms.append(f"[ {_i32_const_to_f32_str(_cav)}, %{_cab} ]")
            new_work[_cpli] = f"  {_cp} = phi float " + ", ".join(_new_cparms)
        # Find end of PHI block right after _p_li
        _phi_end = _p_li + 1
        while _phi_end < len(new_work) and "= phi " in new_work[_phi_end]:
            _phi_end += 1
        _new_arms_2e: list[str] = []
        for _av, _ab in _p_pairs:
            if _av in _bc_f2i_2e:
                _b_li, _f_src = _bc_f2i_2e[_av]
                if _use_cnt_2e.get(_av, 0) == _in_phi_cnt[_av]:
                    new_work[_b_li] = ""
                _new_arms_2e.append(f"[ {_f_src}, %{_ab} ]")
            elif _av in _child_phis_2e:
                _new_arms_2e.append(f"[ {_av}, %{_ab} ]")
            elif _av in ("undef", "poison"):
                _new_arms_2e.append(f"[ {_av}, %{_ab} ]")
            else:
                _new_arms_2e.append(f"[ {_i32_const_to_f32_str(_av)}, %{_ab} ]")
        _new_phi_r = f"%_fphi_f_{_p_li}"
        new_work[_p_li] = f"  {_new_phi_r} = phi float " + ", ".join(_new_arms_2e)
        # Prepend at BB->getFirstInsertionPt() (LIFO order matching LLVM InstCombine)
        _2e_deferred.setdefault(_phi_end - 1, []).insert(0, f"  {_p_reg} = bitcast float {_new_phi_r} to i32")
        _2e_changed = True
        changed = True
    if _2e_changed:
        for _anchor_i, _ins_list in _2e_deferred.items():
            new_work[_anchor_i] = new_work[_anchor_i] + "\n" + "\n".join(_ins_list)
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]
        # Immediately cancel `bitcast i32 (bitcast float %x to i32) to float` -> `%x`
        # so downstream fcmp complexity sees the phi float directly (matching top-down InstCombine).
        _f2i_now: dict[str, str] = {}
        for _i_c, _l_c in enumerate(new_work):
            _s_c = _l_c.strip()
            _mf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s_c)
            if _mf:
                _f2i_now[_mf.group(1)] = _mf.group(2)
                continue
            _mi = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s_c)
            if _mi and _mi.group(2) in _f2i_now:
                new_work[_i_c] = ""
                new_work = _replace_ssa(new_work, _mi.group(1), _f2i_now[_mi.group(2)])
        new_work = [ln for ln in new_work if ln]

    # 2f. InstCombinerImpl::visitICmpInst(zext i1, 0) + visitBranchInst(xor i1, true)
    #     + foldPHIArgOpIntoPHI(zext i1 -> i32):
    #     - `icmp eq i32 (zext i1 %X to i32), 0` -> `xor i1 %X, true`
    #     - `icmp ne i32 (zext i1 %X to i32), 0` -> `%X`
    #     - `br i1 (xor i1 %X, true), label %T, label %F` -> `br i1 %X, label %F, label %T`
    #     - `phi i32 [ (zext i1 %a), %b1 ], [ 0/1, %b2 ]` -> `phi i1 [ %a, %b1 ], [ false/true, %b2 ]` + `zext i1`
    _zext_i1_2f: dict[str, tuple[int, str]] = {}
    _sext_i1_2f: dict[str, tuple[int, str]] = {}
    _xor_true_2f: dict[str, tuple[int, str]] = {}
    _use_2f: dict[str, int] = {}
    for _i2f, _l2f in enumerate(new_work):
        _s2f = _l2f.strip()
        if not _s2f:
            continue
        _mz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s2f)
        if _mz:
            _zext_i1_2f[_mz.group(1)] = (_i2f, _mz.group(2))
        _msx = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32|select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+-1,\s*i32\s+0)$", _s2f)
        if _msx:
            _sext_i1_2f[_msx.group(1)] = (_i2f, _msx.group(2) or _msx.group(3))
        # Only swap br i1 on xor i1 created from `icmp eq (zext i1), 0` above,
        # avoiding unwanted branch inversions on pre-existing loop-exit `xor i1, true`.
        _md2f = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.*)$", _s2f)
        _r2f = _md2f.group(2) if _md2f else _s2f
        for _rm2f in re.finditer(r"%[a-zA-Z0-9_.]+", _r2f):
            _use_2f[_rm2f.group(0)] = _use_2f.get(_rm2f.group(0), 0) + 1

    _2f_changed = False
    _2f_deferred: dict[int, list[str]] = {}
    for _i2f, _l2f in enumerate(new_work):
        _s2f = _l2f.strip()
        _mic2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne)\s+i32\s+(%[a-zA-Z0-9_.]+),\s*0$", _s2f)
        if _mic2 and (_mic2.group(3) in _zext_i1_2f or _mic2.group(3) in _sext_i1_2f):
            _idst, _ipred, _iz = _mic2.groups()
            _xsrc = _zext_i1_2f[_iz][1] if _iz in _zext_i1_2f else _sext_i1_2f[_iz][1]
            if _ipred == "eq":
                new_work[_i2f] = f"  {_idst} = xor i1 {_xsrc}, true"
                _xor_true_2f[_idst] = (_i2f, _xsrc)
            else:
                new_work[_i2f] = ""
                new_work = _replace_ssa(new_work, _idst, _xsrc)
            _2f_changed = True
            changed = True
            continue
        _mbr2 = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", _s2f)
        if _mbr2 and _mbr2.group(1) in _xor_true_2f and _use_2f.get(_mbr2.group(1), 0) == 1:
            _xreg, _lt, _lf = _mbr2.groups()
            _xli, _xorig = _xor_true_2f[_xreg]
            new_work[_i2f] = f"  br i1 {_xorig}, label {_lf}, label {_lt}"
            new_work[_xli] = ""
            _2f_changed = True
            changed = True
            continue
        _mp2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+i32\s+(.+)$", _s2f)
        if _mp2:
            _pr, _pbody = _mp2.group(1), _mp2.group(2)
            _ppairs = [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _pbody)]
            # Upstream foldPHIArgOpIntoPHI: FirstInst must be zext with hasOneUse(),
            # and every incoming zext must have hasOneUser() (all its uses are in this PHI).
            if _ppairs and _ppairs[0][0] in _zext_i1_2f and _use_2f.get(_ppairs[0][0], 0) == 1:
                _in_phi_z: dict[str, int] = {}
                for _av, _ in _ppairs:
                    _in_phi_z[_av] = _in_phi_z.get(_av, 0) + 1
                _ok_z = True
                for _av, _ in _ppairs:
                    if _av in _zext_i1_2f:
                        if _use_2f.get(_av, 0) != _in_phi_z[_av]:
                            _ok_z = False
                            break
                    elif _av in ("0", "1", "undef", "poison"):
                        pass
                    else:
                        _ok_z = False
                        break
                if _ok_z:
                    _phi_end2 = _i2f + 1
                    while _phi_end2 < len(new_work) and "= phi " in new_work[_phi_end2]:
                        _phi_end2 += 1
                    _zmap = {"0": "false", "1": "true", "undef": "undef", "poison": "poison"}
                    _narms = []
                    for _av, _ab in _ppairs:
                        _mv = _zext_i1_2f[_av][1] if _av in _zext_i1_2f else _zmap[_av]
                        _narms.append(f"[ {_mv}, %{_ab} ]")
                    _npr = f"%_fphi_i1_{_i2f}"
                    new_work[_i2f] = f"  {_npr} = phi i1 " + ", ".join(_narms)
                    _2f_deferred.setdefault(_phi_end2 - 1, []).insert(0, f"  {_pr} = zext i1 {_npr} to i32")
                    _2f_changed = True
                    changed = True
    if _2f_changed:
        for _anchor_i2, _ins_list2 in _2f_deferred.items():
            new_work[_anchor_i2] = new_work[_anchor_i2] + "\n" + "\n".join(_ins_list2)
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # 2f1b. InstCombinerImpl::foldOpIntoPhi for `xor i1 %phi, true`:
    # When a single-use `phi i1` is fed directly into `xor i1 %phi, true` in the same block
    # and every incoming arm simplifies (constant bool or `xor i1 %X, true`), fold the xor
    # into the PHI arms and replace the xor with the updated PHI.
    _xor_not_fop: dict[str, str] = {}
    _cmp_fop: set[str] = set()
    _phi_i1_fop: dict[str, tuple[int, int, list[tuple[str, str]]]] = {}
    _uses_fop = _count_uses(new_work)
    _blk_idx_fop = 0
    for _ifop, _lfop in enumerate(new_work):
        _sfop = _lfop.strip()
        if re.match(r"^\d+:", _sfop):
            _blk_idx_fop += 1
            continue
        _mcf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:fcmp|icmp)\s+", _sfop)
        if _mcf:
            _cmp_fop.add(_mcf.group(1))
            continue
        _mxf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _sfop)
        if _mxf:
            if not (_mxf.group(2) in _cmp_fop and _uses_fop.get(_mxf.group(2), 0) == 1):
                _xor_not_fop[_mxf.group(1)] = _mxf.group(2)
            continue
        _mpf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+i1\s+(.+)$", _sfop)
        if _mpf:
            _pairs_f = [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*(%\d+)\s*\]", _mpf.group(2))]
            if _pairs_f:
                _phi_i1_fop[_mpf.group(1)] = (_ifop, _blk_idx_fop, _pairs_f)
    _blk_idx_fop = 0
    for _ifop, _lfop in enumerate(new_work):
        _sfop = _lfop.strip()
        if re.match(r"^\d+:", _sfop):
            _blk_idx_fop += 1
            continue
        _mxf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _sfop)
        if _mxf and _mxf.group(2) in _phi_i1_fop:
            _xdst, _xphi = _mxf.groups()
            _pi_f, _pblk_f, _ppairs_f = _phi_i1_fop[_xphi]
            if _pblk_f == _blk_idx_fop and _uses_fop.get(_xphi, 0) == 1:
                _new_arms_f: list[str] = []
                _ok_f = True
                _has_xor_arm = False
                for _av, _ab in _ppairs_f:
                    if _av == "false":
                        _new_arms_f.append(f"[ true, {_ab} ]")
                    elif _av == "true":
                        _new_arms_f.append(f"[ false, {_ab} ]")
                    elif _av in ("undef", "poison"):
                        _new_arms_f.append(f"[ {_av}, {_ab} ]")
                    elif _av in _xor_not_fop and _uses_fop.get(_av, 0) == 1:
                        _new_arms_f.append(f"[ {_xor_not_fop[_av]}, {_ab} ]")
                        _has_xor_arm = True
                    else:
                        _ok_f = False
                        break
                if _ok_f and _has_xor_arm:
                    new_work[_pi_f] = f"  {_xphi} = phi i1 " + ", ".join(_new_arms_f)
                    new_work[_ifop] = ""
                    new_work = _replace_ssa(new_work, _xdst, _xphi)
                    changed = True

    # 2f2. SimplifyBinOp: idempotent `or/and i1 %X, %X -> %X`
    for _i_id, _l_id in enumerate(new_work):
        _m_id = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:or|and)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _l_id.strip())
        if _m_id and _m_id.group(2) == _m_id.group(3):
            new_work[_i_id] = ""
            new_work = _replace_ssa(new_work, _m_id.group(1), _m_id.group(2))
            changed = True

    # 2g. InstCombinerImpl::visitOr(select i1) + InstCombinerImpl::foldSelectExtConst (0x22c1a20):
    #     - `or i1 (select i1 %c, i1 false, i1 %x), %c` (or commuted) -> `or i1 %c, %x`
    #     - `select i1 %c, iN 0, iN (zext i1 %x to iN)` -> `xor i1 %c, true` + `and i1 %x, %notc` + `zext i1 to iN`
    #     - `select i1 %c, iN (zext i1 %x to iN), iN 0` -> `and i1 %x, %c` + `zext i1 to iN`
    _sel_i1_false_2g: dict[str, tuple[int, str, str]] = {}  # reg -> (idx, cond, other)
    _zext_2g: dict[str, tuple[int, str, str]] = {}  # reg -> (idx, src_i1, dst_ty)
    _sext_2g: dict[str, tuple[int, str, str]] = {}  # reg -> (idx, src_i1, dst_ty)
    _use_2g: dict[str, int] = {}
    for _i2g, _l2g in enumerate(new_work):
        _s2g = _l2g.strip()
        if not _s2g:
            continue
        _msf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i1\s+false,\s*i1\s+(%[a-zA-Z0-9_.]+)$", _s2g)
        if _msf:
            _sel_i1_false_2g[_msf.group(1)] = (_i2g, _msf.group(2), _msf.group(3))
        _mzg = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _s2g)
        if _mzg:
            _zext_2g[_mzg.group(1)] = (_i2g, _mzg.group(2), _mzg.group(3))
        _msg = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _s2g)
        if _msg:
            _sext_2g[_msg.group(1)] = (_i2g, _msg.group(2), _msg.group(3))
        _md2g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.*)$", _s2g)
        _r2g = _md2g.group(2) if _md2g else _s2g
        for _rm2g in re.finditer(r"%[a-zA-Z0-9_.]+", _r2g):
            _use_2g[_rm2g.group(0)] = _use_2g.get(_rm2g.group(0), 0) + 1

    _2g_changed = False
    for _i2g, _l2g in enumerate(new_work):
        _s2g = _l2g.strip()
        _mand1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*1$", _s2g)
        if _mand1 and _mand1.group(3) in _sext_2g:
            _ad, _aty, _as = _mand1.groups()
            _sli, _sx, _sty = _sext_2g[_as]
            if _sty == _aty:
                new_work[_i2g] = f"  {_ad} = zext i1 {_sx} to {_aty}"
                if _use_2g.get(_as, 0) == 1:
                    new_work[_sli] = ""
                _2g_changed = True
                changed = True
                continue
        _morg = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s2g)
        if _morg:
            _odst, _oa, _ob = _morg.groups()
            if _oa in _sel_i1_false_2g and _sel_i1_false_2g[_oa][1] == _ob:
                _sli, _sc, _sx = _sel_i1_false_2g[_oa]
                new_work[_i2g] = f"  {_odst} = or i1 {_sc}, {_sx}"
                if _use_2g.get(_oa, 0) == 1:
                    new_work[_sli] = ""
                _2g_changed = True
                changed = True
                continue
            if _ob in _sel_i1_false_2g and _sel_i1_false_2g[_ob][1] == _oa:
                _sli, _sc, _sx = _sel_i1_false_2g[_ob]
                new_work[_i2g] = f"  {_odst} = or i1 {_sc}, {_sx}"
                if _use_2g.get(_ob, 0) == 1:
                    new_work[_sli] = ""
                _2g_changed = True
                changed = True
                continue
        _msz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(i\d+)\s+([^,]+),\s*(i\d+)\s+(.+)$", _s2g)
        if _msz and _msz.group(3) == _msz.group(5):
            _sdst, _sc, _sty, _st, _, _sf = _msz.groups()
            _st, _sf = _st.strip(), _sf.strip()
            if _st == "0" and _sf in _zext_2g and _use_2g.get(_sf, 0) == 1:
                _zli, _zx, _zty = _zext_2g[_sf]
                if _zty == _sty:
                    _notr = f"%_sec_not_{_i2g}"
                    _andr = f"%_sec_and_{_i2g}"
                    new_work[_zli] = ""
                    new_work[_i2g] = (
                        f"  {_notr} = xor i1 {_sc}, true\n"
                        f"  {_andr} = and i1 {_zx}, {_notr}\n"
                        f"  {_sdst} = zext i1 {_andr} to {_sty}"
                    )
                    _2g_changed = True
                    changed = True
            elif _sf == "0" and _st in _zext_2g and _use_2g.get(_st, 0) == 1:
                _zli, _zx, _zty = _zext_2g[_st]
                if _zty == _sty:
                    _andr = f"%_sec_and_{_i2g}"
                    new_work[_zli] = ""
                    new_work[_i2g] = (
                        f"  {_andr} = and i1 {_zx}, {_sc}\n"
                        f"  {_sdst} = zext i1 {_andr} to {_sty}"
                    )
                    _2g_changed = True
                    changed = True
    if _2g_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    if not single_bb:
        new_work, _pre2h_dom = _fold_dom_branch_selects(new_work, skip_binop_bc_arms=True, requeued_sels=_requeued_dom_sels)
        if _pre2h_dom:
            new_work = _sweep_newly_dead(new_work, _initially_live)
            changed = True

    # Pre-2h: Simplify nested same-condition selects (select c, (select c, a, b), d -> select c, a, d
    # and select c, a, (select c, b, d) -> select c, a, d) when the result remains non-degenerate.
    _sel_pn: dict[str, tuple[int, str, str, str]] = {}
    _fsel_pn: set[str] = set()
    _bc_fsel_pn: set[str] = set()
    _sel_pn_re = re.compile(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(i32)\s+([^,]+),\s*(i32)\s+(.+)$")
    for _ipn, _lpn in enumerate(new_work):
        _spn = _lpn.strip()
        _mpn = _sel_pn_re.match(_spn)
        if _mpn:
            _sel_pn[_mpn.group(1)] = (_ipn, _mpn.group(2), _mpn.group(4).strip(), _mpn.group(6).strip())
            continue
        _mfs_pn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\b.*\bfloat\b", _spn)
        if _mfs_pn:
            _fsel_pn.add(_mfs_pn.group(1))
            continue
        _mbc_pn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _spn)
        if _mbc_pn and _mbc_pn.group(2) in _fsel_pn:
            _bc_fsel_pn.add(_mbc_pn.group(1))
    _uses_pn = _count_uses(new_work)
    _bc_all_pn: set[str] = set()
    _bc_f2i_pn: set[str] = set()
    _has_bc_user_pn: set[str] = set()
    for _lpn_u in new_work:
        _su_pn = _lpn_u.strip()
        _mbc_u = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(\S+)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(\S+)$", _su_pn)
        if _mbc_u:
            _bc_all_pn.add(_mbc_u.group(1))
            _has_bc_user_pn.add(_mbc_u.group(3))
            if _mbc_u.group(2) == "float" and _mbc_u.group(4) == "i32":
                _bc_f2i_pn.add(_mbc_u.group(1))
    for _sd_pn, (_li_pn, _sc_pn, _tv_pn, _fv_pn) in list(_sel_pn.items()):
        _ntv_pn, _nfv_pn = _tv_pn, _fv_pn
        _rw_pn = False
        for _av_pn, _pidx_pn in ((_tv_pn, 1), (_fv_pn, 2)):
            if _av_pn in _sel_pn and _sel_pn[_av_pn][1] == _sc_pn:
                if (
                    is_first_iter
                    and _uses_pn.get(_av_pn, 0) > 1
                    and _av_pn in _has_bc_user_pn
                    and (
                        (_sel_pn[_av_pn][2] in _bc_all_pn and _uses_pn.get(_sel_pn[_av_pn][2], 0) > 1)
                        or (_sel_pn[_av_pn][3] in _bc_all_pn and _uses_pn.get(_sel_pn[_av_pn][3], 0) > 1)
                    )
                ):
                    continue
                if (
                    _uses_pn.get(_av_pn, 0) > 1
                    and _sel_pn[_av_pn][2] in _bc_f2i_pn
                    and _sel_pn[_av_pn][3] in _bc_f2i_pn
                    and _uses_pn.get(_sel_pn[_av_pn][2], 0) == 1
                    and _uses_pn.get(_sel_pn[_av_pn][3], 0) == 1
                ):
                    continue
                _picked_pn = _sel_pn[_av_pn][_pidx_pn + 1]
                if _picked_pn != _av_pn and _picked_pn not in _bc_fsel_pn:
                    if _pidx_pn == 1:
                        _ntv_pn = _picked_pn
                    else:
                        _nfv_pn = _picked_pn
                    _rw_pn = True
        if _rw_pn and _ntv_pn != _nfv_pn:
            _mpn2 = re.match(r"^(\s*%[a-zA-Z0-9_.]+\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+%[a-zA-Z0-9_.]+,\s*[a-z0-9_<> *]+?\s+)[^,]+(,\s*[a-z0-9_<> *]+?\s+).+$", new_work[_li_pn])
            if _mpn2:
                new_work[_li_pn] = f"{_mpn2.group(1)}{_ntv_pn}{_mpn2.group(2)}{_nfv_pn}"
                _sel_pn[_sd_pn] = (_li_pn, _sc_pn, _ntv_pn, _nfv_pn)
                changed = True
    # 2h. InstCombinerImpl::foldSelectOpOp(BitCastInst) + SimplifyPHINode (identical incoming values):
    #     - `select i1 %c, i32 (bitcast float %a to i32), i32 (bitcast float %b to i32)` ->
    #       `%s = select i1 %c, float %a, float %b` + `bitcast float %s to i32`
    #       (when at least one bitcast has single use, plus immediate bitcast-of-bitcast cancel).
    #     - `phi T [ %v, %b1 ], [ %v, %b2 ], ...` -> `%v`
    _bc_f2i_2h: dict[str, tuple[int, str]] = {}
    _bc_i2f_2h: dict[str, tuple[int, str]] = {}
    _fcmp_f32_2h: set[str] = set()
    _i2f_cnt_2h: dict[str, int] = {}
    _use_2h: dict[str, int] = {}
    for _i2h, _l2h in enumerate(new_work):
        _s2h = _l2h.strip()
        if not _s2h:
            continue
        _mfch = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp\b.*\bfloat\s+", _s2h)
        if _mfch:
            _fcmp_f32_2h.add(_mfch.group(1))
        _mbh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s2h)
        if _mbh:
            _bc_f2i_2h[_mbh.group(1)] = (_i2h, _mbh.group(2))
        _mbih = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s2h)
        if _mbih:
            _bc_i2f_2h[_mbih.group(1)] = (_i2h, _mbih.group(2))
            _i2f_cnt_2h[_mbih.group(2)] = _i2f_cnt_2h.get(_mbih.group(2), 0) + 1
        _md2h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.*)$", _s2h)
        _r2h = _md2h.group(2) if _md2h else _s2h
        for _rm2h in re.finditer(r"%[a-zA-Z0-9_.]+", _r2h):
            _use_2h[_rm2h.group(0)] = _use_2h.get(_rm2h.group(0), 0) + 1
    _blk_of_2h: list[str] = []
    _cur_b_2h = "0"
    for _l2hb in new_work:
        _mb2h = re.match(r"^(\d+):", _l2hb.strip())
        if _mb2h:
            _cur_b_2h = _mb2h.group(1)
        _blk_of_2h.append(_cur_b_2h)
    _sel_i32_2h: dict[str, tuple[int, str, str, str]] = {}
    _sel_f32_2h: dict[str, tuple[int, str, str, str]] = {}
    for _i2h, _l2h in enumerate(new_work):
        _msh0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+([^,]+),\s*i32\s+(.+)$", _l2h.strip())
        if _msh0:
            _sel_i32_2h[_msh0.group(1)] = (_i2h, _msh0.group(2), _msh0.group(3).strip(), _msh0.group(4).strip())
            continue
        _mshf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+(%[a-zA-Z0-9_.]+),\s*float\s+([^,]+),\s*float\s+(.+)$", _l2h.strip())
        if _mshf:
            _sel_f32_2h[_mshf.group(1)] = (_i2h, _mshf.group(2), _mshf.group(3).strip(), _mshf.group(4).strip())
    _2h_changed = False
    _f2i_sel_2h: dict[str, str] = {}
    _i2f_cancel_2h: dict[str, str] = {}
    # Identify dead nested selects (e.g. `%s1 = select !c, %x, %r; %s2 = select c, %y, %s1`
    # where `%s1` has 1 use and SimplifySelectInst eliminates `%s1`, dropping its use of `%r`).
    _not_2h: dict[str, str] = {}
    for _ln2h in new_work:
        _mn2h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _ln2h.strip())
        if _mn2h:
            _not_2h[_mn2h.group(1)] = _mn2h.group(2)
    _norm_sel_2h: dict[str, tuple[str, str, str]] = {}
    for _sd2h, (_, _sc2h, _sa2h, _sb2h) in _sel_i32_2h.items():
        if _sc2h in _not_2h:
            _norm_sel_2h[_sd2h] = (_not_2h[_sc2h], _sb2h, _sa2h)
        else:
            _norm_sel_2h[_sd2h] = (_sc2h, _sa2h, _sb2h)
    _dead_nested_sel_uses_2h: dict[str, int] = {}
    for _sd2h, (_nc2h, _na2h, _nb2h) in _norm_sel_2h.items():
        if _na2h in _norm_sel_2h and _norm_sel_2h[_na2h][0] == _nc2h and _use_2h.get(_na2h, 0) == 1:
            _dropped = _norm_sel_2h[_na2h][2]
            if _dropped.startswith("%"):
                _dead_nested_sel_uses_2h[_dropped] = _dead_nested_sel_uses_2h.get(_dropped, 0) + 1
        if _nb2h in _norm_sel_2h and _norm_sel_2h[_nb2h][0] == _nc2h and _use_2h.get(_nb2h, 0) == 1:
            _dropped = _norm_sel_2h[_nb2h][1]
            if _dropped.startswith("%"):
                _dead_nested_sel_uses_2h[_dropped] = _dead_nested_sel_uses_2h.get(_dropped, 0) + 1

    def _is_f2i_sel_2h(reg: str) -> bool:
        if reg not in _sel_i32_2h:
            return False
        _eff_uses = _use_2h.get(reg, 0) - _dead_nested_sel_uses_2h.get(reg, 0)
        if _eff_uses != 1:
            return False
        _, _, _xa, _xb = _sel_i32_2h[reg]
        return (_xa in _bc_f2i_2h and _use_2h.get(_xa, 0) == 1) or (_xb in _bc_f2i_2h and _use_2h.get(_xb, 0) == 1)

    _bc_i2f_in_fsel_pair: set[str] = set()
    for _sf_d, (_, _, _sfa, _sfb) in _sel_f32_2h.items():
        if (
            _sfa in _bc_i2f_2h
            and _sfb in _bc_i2f_2h
            and _use_2h.get(_sfa, 0) == 1
            and _use_2h.get(_sfb, 0) == 1
            and not _is_f2i_sel_2h(_bc_i2f_2h[_sfa][1])
            and not _is_f2i_sel_2h(_bc_i2f_2h[_sfb][1])
        ):
            _bc_i2f_in_fsel_pair.add(_sfa)
            _bc_i2f_in_fsel_pair.add(_sfb)
    # InstCombinerImpl::visitSelectInst -> replaceInInstruction:
    # Before FoldOpIntoSelect pushes bitcast into `Outer = select i1 C, float BinOp, float Other`,
    # simplify a single-use `Inner = select i1 C, float IT, float IF` used by single-use BinOp.
    _fbinop_2h: dict[str, tuple[int, str, str, str]] = {}
    for _ib2h, _lb2h in enumerate(new_work):
        _mfb2h = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|fsub)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+float\s+([^,]+),\s*(.+)$",
            _lb2h.strip(),
        )
        if _mfb2h:
            _fbinop_2h[_mfb2h.group(1)] = (_ib2h, _mfb2h.group(2) + _mfb2h.group(3), _mfb2h.group(4).strip(), _mfb2h.group(5).strip())
    def _simplify_fbinop_arm_2h(_arm_val: str, _os_c: str, _is_true: bool) -> None:
        if _arm_val not in _fbinop_2h or _use_2h.get(_arm_val, 0) != 1:
            return
        _bi, _bop, _bl, _br = _fbinop_2h[_arm_val]
        _new_bl, _new_br = _bl, _br
        _did_s = False
        for _side, _opv in ((0, _bl), (1, _br)):
            if _opv in _sel_f32_2h and _sel_f32_2h[_opv][1] == _os_c and _use_2h.get(_opv, 0) == 1:
                _isi, _, _isa, _isb = _sel_f32_2h[_opv]
                _rep = _isa if _is_true else _isb
                if _side == 0:
                    _new_bl = _rep
                else:
                    _new_br = _rep
                new_work[_isi] = ""
                _sel_f32_2h.pop(_opv, None)
                _did_s = True
        if _did_s:
            new_work[_bi] = f"  {_arm_val} = {_bop} float {_new_bl}, {_new_br}"
            _fbinop_2h[_arm_val] = (_bi, _bop, _new_bl, _new_br)
    for _i2h, _l2h in enumerate(new_work):
        _s2h0 = _l2h.strip()
        # InstCombinerImpl::visitBitCast -> foldOpIntoSelect:
        # `bitcast i32 (select i1 %c, i32 %a, i32 %b) to float` when select has 1 use and >=1 arm is bitcast float->i32 or const
        # InstCombinerImpl::visitBitCast -> foldOpIntoSelect (float -> i32):
        # `bitcast float (select i1 %c, float 0.0, float %x) to i32` (1-use select) ->
        # `bitcast float %x to i32` + `select i1 %c, i32 0, i32 %bc`
        _mbcf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s2h0)
        if _mbcf and _mbcf.group(2) in _sel_f32_2h and _use_2h.get(_mbcf.group(2), 0) == 1:
            _bd, _bs = _mbcf.groups()
            _si, _sc, _sa, _sb = _sel_f32_2h[_bs]
            if _sc not in _fcmp_f32_2h and _sa == "0.000000e+00" and _sb.startswith("%"):
                if _sb in _bc_i2f_2h and (is_first_iter or (_bc_i2f_2h[_sb][1] in _sel_i32_2h and (not allow_bc_commute or any(f' {_bc_i2f_2h[_sb][1]},' in _lp or f'[{_bc_i2f_2h[_sb][1]},' in _lp for _lp in new_work if '= phi i32 ' in _lp)))):
                    continue
                # Forward-RPO InstCombine: if _bd feeds an earlier-block `phi i32`,
                # visitPHINode / optimizeBitCastFromPhi runs before visitBitCast(_bd).
                if is_first_iter and any(
                    _li_p < _i2h and "= phi i32 " in _lp and (f"[ {_bd}," in _lp or f"[{_bd}," in _lp)
                    for _li_p, _lp in enumerate(new_work)
                ):
                    continue
                _sb_eff = _i2f_cancel_2h.get(_sb, _sb)
                _simplify_fbinop_arm_2h(_sb_eff, _sc, False)
                _bcr = f"%_bcfs_{_i2h}"
                new_work[_si] = ""
                new_work[_i2h] = f"  {_bcr} = bitcast float {_sb_eff} to i32\n  {_bd} = select i1 {_sc}, i32 0, i32 {_bcr}"
                _bc_f2i_2h.pop(_bd, None)
                _2h_changed = True
                changed = True
                continue
            if _sc not in _fcmp_f32_2h and _sb == "0.000000e+00" and _sa.startswith("%"):
                if _sa in _bc_i2f_2h and _bc_i2f_2h[_sa][1] in _sel_i32_2h and (not allow_bc_commute or any(f' {_bc_i2f_2h[_sa][1]},' in _lp or f'[{_bc_i2f_2h[_sa][1]},' in _lp for _lp in new_work if '= phi i32 ' in _lp)):
                    continue
                if is_first_iter and any(
                    _li_p < _i2h and "= phi i32 " in _lp and (f"[ {_bd}," in _lp or f"[{_bd}," in _lp)
                    for _li_p, _lp in enumerate(new_work)
                ):
                    continue
                _sa_eff = _i2f_cancel_2h.get(_sa, _sa)
                _simplify_fbinop_arm_2h(_sa_eff, _sc, True)
                _bcr = f"%_bcfs_{_i2h}"
                new_work[_si] = ""
                new_work[_i2h] = f"  {_bcr} = bitcast float {_sa_eff} to i32\n  {_bd} = select i1 {_sc}, i32 {_bcr}, i32 0"
                _bc_f2i_2h.pop(_bd, None)
                _2h_changed = True
                changed = True
                continue
            _fa_1bc = _sa in _bc_i2f_2h and _use_2h.get(_sa, 0) == 1
            _fb_1bc = _sb in _bc_i2f_2h and _use_2h.get(_sb, 0) == 1
            _fa_free = _sa in _bc_i2f_2h or _sa in ("undef", "poison") or _f32_const_to_i32_str(_sa) is not None
            _fb_free = _sb in _bc_i2f_2h or _sb in ("undef", "poison") or _f32_const_to_i32_str(_sb) is not None
            if _fa_1bc or _fb_1bc or (_fa_free and _fb_free and "select i1 " in new_work[_si]):
                _pre_bc_f: list[str] = []
                if _sa in _bc_i2f_2h:
                    if _fa_1bc:
                        new_work[_bc_i2f_2h[_sa][0]] = ""
                    _ia_v = _bc_i2f_2h[_sa][1]
                elif _sa in ("undef", "poison"):
                    _ia_v = _sa
                elif _f32_const_to_i32_str(_sa) is not None:
                    _ia_v = _f32_const_to_i32_str(_sa)
                else:
                    _ia_v = f"%_bcfsa_{_i2h}"
                    _pre_bc_f.append(f"  {_ia_v} = bitcast float {_i2f_cancel_2h.get(_sa, _sa)} to i32")
                if _sb in _bc_i2f_2h:
                    if _fb_1bc:
                        new_work[_bc_i2f_2h[_sb][0]] = ""
                    _ib_v = _bc_i2f_2h[_sb][1]
                elif _sb in ("undef", "poison"):
                    _ib_v = _sb
                elif _f32_const_to_i32_str(_sb) is not None:
                    _ib_v = _f32_const_to_i32_str(_sb)
                else:
                    _ib_v = f"%_bcfsb_{_i2h}"
                    _pre_bc_f.append(f"  {_ib_v} = bitcast float {_i2f_cancel_2h.get(_sb, _sb)} to i32")
                new_work[_si] = ""
                new_work[_i2h] = "\n".join(_pre_bc_f + [f"  {_bd} = select i1 {_sc}, i32 {_ia_v}, i32 {_ib_v}"])
                _bc_f2i_2h.pop(_bd, None)
                _2h_changed = True
                changed = True
                continue
        _mbcs = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s2h0)
        if _mbcs and _mbcs.group(2) in _f2i_sel_2h:
            _i2f_cancel_2h[_mbcs.group(1)] = _f2i_sel_2h[_mbcs.group(2)]
        elif _mbcs and _mbcs.group(1) not in _bc_i2f_in_fsel_pair and _mbcs.group(2) in _sel_i32_2h and _use_2h.get(_mbcs.group(2), 0) == 1:
            _bd, _bs = _mbcs.groups()
            _si, _sc, _sa, _sb = _sel_i32_2h[_bs]
            def _is_non_subnormal_i32(_v: str) -> bool:
                if _i32_const_to_f32_str(_v) is None:
                    return False
                try:
                    _iv = int(_v) & 0x7FFFFFFF
                    return _iv == 0 or _iv >= 0x00800000
                except ValueError:
                    return True
            _a_const = _sa in ("undef", "poison") or _is_non_subnormal_i32(_sa)
            _b_const = _sb in ("undef", "poison") or _is_non_subnormal_i32(_sb)
            # Forward-RPO InstCombine: if an arm's bitcast was only freed to 1 use
            # by a later `bitcast (phi i32) to float` at `idx_g` in this same iteration,
            # any earlier `bitcast (select ...) to float` (`orig_idx < idx_g`) was
            # already visited before `idx_g` and must wait for the next iteration.
            _bd_orig_idx_2h = _orig_def_idx_g.get(_bd, 10**9)
            _a_1bc = (
                _sa in _bc_f2i_2h
                and _use_2h.get(_sa, 0) == 1
                and _bd_orig_idx_2h >= _freed_by_phi_bc_orig_idx.get(_sa, -1)
            )
            _b_1bc = (
                _sb in _bc_f2i_2h
                and _use_2h.get(_sb, 0) == 1
                and _bd_orig_idx_2h >= _freed_by_phi_bc_orig_idx.get(_sb, -1)
            )
            _a_phi = _sa in _phi_i32_2e and _use_2h.get(_sa, 0) == 1
            _b_phi = _sb in _phi_i32_2e and _use_2h.get(_sb, 0) == 1
            _cross_blk_rpo_defer = (
                is_first_iter
                and _a_1bc
                and _b_1bc
                and (
                    (_blk_of_2h[_bc_f2i_2h[_sa][0]] != _blk_of_2h[_i2h] and _use_2h.get(_bc_f2i_2h[_sa][1], 0) == 2)
                    or (_blk_of_2h[_bc_f2i_2h[_sb][0]] != _blk_of_2h[_i2h] and _use_2h.get(_bc_f2i_2h[_sb][1], 0) == 2)
                )
            )
            _is_spf_fmin_2h = False
            if _sa in _bc_f2i_2h and _sb in _bc_f2i_2h:
                _fa_p, _fb_p = _bc_f2i_2h[_sa][1], _bc_f2i_2h[_sb][1]
                for _fl2hp in new_work:
                    _mfl2hp = re.match(
                        r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))+)\s+olt\s+float\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$",
                        _fl2hp.strip(),
                    )
                    if _mfl2hp and "nsz" in _mfl2hp.group(2) and ("malinnan" in _mfl2hp.group(2) or "nnan" in _mfl2hp.group(2)):
                        _fck_p = _mfl2hp.group(1)
                        if (_sc == _fck_p and _fa_p == _mfl2hp.group(3) and _fb_p == _mfl2hp.group(4)) or (_not_2h.get(_sc) == _fck_p and _fa_p == _mfl2hp.group(4) and _fb_p == _mfl2hp.group(3)):
                            _is_spf_fmin_2h = True
                            break
            # RE: InstCombinerImpl::commonCastTransforms (0x022b1e60, lines 62-63) skips
            # FoldOpIntoSelect when Cond is a CmpInst whose operand type == Select's type (i32).
            _cond_is_i32_cmp_2h = False
            _sc_unnot = _not_2h.get(_sc)
            for _cl2h in new_work:
                _cs2h = _cl2h.strip()
                if (_cs2h.startswith(f"{_sc} = icmp ") or (_sc_unnot and _cs2h.startswith(f"{_sc_unnot} = icmp "))) and " i32 " in _cs2h:
                    _cond_is_i32_cmp_2h = True
                    break
            # RE: InstCombinerImpl::visitBitCast (0x022b9840) folds bitcast(one-use select)
            # whenever EITHER arm is a single-use bitcast from DestTy; FoldOpIntoSelect
            # (0x02260d50) fires on >=1 Constant arm only when Cond is not a same-type CmpInst.
            _2h_fold_ok = (
                ((_a_const or _sa in _bc_f2i_2h) and (_b_const or _sb in _bc_f2i_2h)
                 and (((_a_const or _b_const) and not _cond_is_i32_cmp_2h)
                      or _a_1bc or _b_1bc or _is_spf_fmin_2h))
                or _a_1bc
                or _b_1bc
                or (_a_phi and (_b_const or _sb in _bc_f2i_2h) and not _cond_is_i32_cmp_2h)
                or (_b_phi and (_a_const or _sa in _bc_f2i_2h) and not _cond_is_i32_cmp_2h)
            )
            # Upstream LLVM 15 visitSelectInst (SimplifySelectInst) collapses
            # `select C, A, (select C/!C, B, D)` before visitBitCast runs, which
            # can turn the outer select into a 2-bitcast foldSelectOpOp at _si.
            _other_is_same_cond_sel_2h = (
                (_a_1bc and not _b_1bc and _sb in _sel_i32_2h
                 and (_sel_i32_2h[_sb][1] == _sc or _not_2h.get(_sel_i32_2h[_sb][1]) == _sc or _not_2h.get(_sc) == _sel_i32_2h[_sb][1]))
                or (_b_1bc and not _a_1bc and _sa in _sel_i32_2h
                    and (_sel_i32_2h[_sa][1] == _sc or _not_2h.get(_sel_i32_2h[_sa][1]) == _sc or _not_2h.get(_sc) == _sel_i32_2h[_sa][1]))
            )
            # Forward-RPO InstCombine: visitSelectInst runs before visitBitCast on the
            # same block's `select i1 C, i32 A, i32 B; bitcast to float`. If the select
            # is a triangle-merge select (both arms defined outside this block, and this
            # block is a 2-pred triangle merge for C or !C), Mali's visitSelectInst turns
            # it into a `phi i32` before visitBitCast can push the bitcast into the select.
            _is_tri_merge_sel_2h = False
            if not (_a_1bc and _b_1bc) and _blk_of_2h[_si] == _blk_of_2h[_i2h]:
                _sblk = _blk_of_2h[_si]
                # Check both arms are defined outside _sblk
                _arms_outside = True
                for _av in (_sa, _sb):
                    if _av.startswith("%"):
                        for _li_k, _ln_k in enumerate(new_work):
                            if _blk_of_2h[_li_k] == _sblk and _ln_k.strip().startswith(f"{_av} = "):
                                _arms_outside = False
                                break
                if _arms_outside:
                    # Find preds of _sblk from its label line or branch terminators
                    _sblk_preds: list[str] = []
                    for _li_k, _ln_k in enumerate(new_work):
                        _sk = _ln_k.strip()
                        if _sk.startswith(f"{_sblk}:") and "; preds =" in _sk:
                            _sblk_preds = [x.strip().lstrip("%") for x in _sk.split("; preds =")[1].split(",")]
                            break
                    if len(_sblk_preds) == 2:
                        # Map block -> terminator line
                        _blk_term: dict[str, str] = {}
                        for _li_k, _ln_k in enumerate(new_work):
                            _sk = _ln_k.strip()
                            if _sk.startswith("br "):
                                _blk_term[_blk_of_2h[_li_k]] = _sk
                        _p0, _p1 = _sblk_preds[0], _sblk_preds[1]
                        for _pa, _pb in ((_p0, _p1), (_p1, _p0)):
                            _ta = _blk_term.get(_pa, "")
                            _tb = _blk_term.get(_pb, "")
                            if _tb == f"br label %{_sblk}":
                                _m_br = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+%([a-zA-Z0-9_.]+),\s*label\s+%([a-zA-Z0-9_.]+)$", _ta)
                                if _m_br and {_m_br.group(2), _m_br.group(3)} == {_pb, _sblk}:
                                    _bc_cond = _m_br.group(1)
                                    if _bc_cond == _sc or _not_2h.get(_sc) == _bc_cond or _not_2h.get(_bc_cond) == _sc:
                                        _is_tri_merge_sel_2h = True
                                        break
            if not _cross_blk_rpo_defer and not _other_is_same_cond_sel_2h and not _is_tri_merge_sel_2h and _2h_fold_ok:
                _pre_bc: list[str] = []
                if _sa in _bc_f2i_2h:
                    _fa = _bc_f2i_2h[_sa][1]
                elif _sa in ("undef", "poison"):
                    _fa = _sa
                elif _i32_const_to_f32_str(_sa) is not None:
                    _fa = _i32_const_to_f32_str(_sa)
                else:
                    _fa = f"%_bcsel_a_{_i2h}"
                    _pre_bc.append(f"  {_fa} = bitcast i32 {_sa} to float")
                if _sb in _bc_f2i_2h:
                    _fb = _bc_f2i_2h[_sb][1]
                elif _sb in ("undef", "poison"):
                    _fb = _sb
                elif _i32_const_to_f32_str(_sb) is not None:
                    _fb = _i32_const_to_f32_str(_sb)
                else:
                    _fb = f"%_bcsel_b_{_i2h}"
                    _pre_bc.append(f"  {_fb} = bitcast i32 {_sb} to float")
                _simplify_fbinop_arm_2h(_fa, _sc, True)
                _simplify_fbinop_arm_2h(_fb, _sc, False)
                if _a_1bc and _b_1bc and not _pre_bc:
                    new_work[_si] = f"  {_bd} = select i1 {_sc}, float {_fa}, float {_fb}"
                    new_work[_i2h] = ""
                    _sel_f32_2h[_bd] = (_si, _sc, _fa, _fb)
                else:
                    new_work[_si] = ""
                    new_work[_i2h] = "\n".join(_pre_bc + [f"  {_bd} = select i1 {_sc}, float {_fa}, float {_fb}"])
                    _sel_f32_2h[_bd] = (_i2h, _sc, _fa, _fb)
                _2h_changed = True
                changed = True
                continue
        _s2h = _l2h.strip()
        _mbc_cancel_2h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s2h)
        if _mbc_cancel_2h and _mbc_cancel_2h.group(2) in _f2i_sel_2h:
            _cd_2h, _cs_2h = _mbc_cancel_2h.groups()
            _fsel_rep = _f2i_sel_2h[_cs_2h]
            new_work[_i2h] = ""
            new_work = _replace_ssa(new_work, _cd_2h, _fsel_rep)
            _use_2h[_fsel_rep] = _use_2h.get(_fsel_rep, 1) + _use_2h.get(_cd_2h, 1)
            _sel_f32_2h.pop(_fsel_rep, None)
            _use_2h[_cs_2h] = max(0, _use_2h.get(_cs_2h, 1) - 1)
            _i2f_cnt_2h[_cs_2h] = max(0, _i2f_cnt_2h.get(_cs_2h, 1) - 1)
            _2h_changed = True
            changed = True
            continue
        _msh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+(%[a-zA-Z0-9_.]+),\s*i32\s+(%[a-zA-Z0-9_.]+)$", _s2h)
        if _msh:
            _sd, _sc, _sa, _sb = _msh.groups()
            _eff_use_a = _use_2h.get(_sa, 0) - (_i2f_cnt_2h.get(_sa, 0) if _sa in _f2i_sel_2h else 0)
            _eff_use_b = _use_2h.get(_sb, 0) - (_i2f_cnt_2h.get(_sb, 0) if _sb in _f2i_sel_2h else 0)
            if (
                _sa in _bc_f2i_2h
                and _sb in _bc_f2i_2h
                and _eff_use_a == 1
                and _eff_use_b == 1
                and not (
                    is_first_iter
                    and (
                        (_blk_of_2h[_bc_f2i_2h[_sa][0]] != _blk_of_2h[_i2h] and _use_2h.get(_bc_f2i_2h[_sa][1], 0) == 2)
                        or (_blk_of_2h[_bc_f2i_2h[_sb][0]] != _blk_of_2h[_i2h] and _use_2h.get(_bc_f2i_2h[_sb][1], 0) == 2)
                    )
                )
            ):
                _ia, _fa = _bc_f2i_2h[_sa]
                _ib, _fb = _bc_f2i_2h[_sb]
                if _fa in _sel_f32_2h and _sel_f32_2h[_fa][1] == _sc:
                    _fa = _sel_f32_2h[_fa][2]
                if _fb in _sel_f32_2h and _sel_f32_2h[_fb][1] == _sc:
                    _fb = _sel_f32_2h[_fb][3]
                if _eff_use_a == 1:
                    new_work[_ia] = new_work[_ia].rsplit("\n", 1)[0] if "\n" in new_work[_ia] else ""
                if _eff_use_b == 1:
                    new_work[_ib] = new_work[_ib].rsplit("\n", 1)[0] if "\n" in new_work[_ib] else ""
                _fsel = f"%_fsel_{_i2h}"
                _sel_i32_2h.pop(_sd, None)
                _f2i_sel_2h[_sd] = _fsel
                _bc_f2i_2h[_sd] = (_i2h, _fsel)
                _sel_f32_2h[_fsel] = (_i2h, _sc, _fa, _fb)
                new_work[_i2h] = (
                    f"  {_fsel} = select i1 {_sc}, float {_fa}, float {_fb}\n"
                    f"  {_sd} = bitcast float {_fsel} to i32"
                )
                _2h_changed = True
                changed = True
                continue

        _msh_f = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*float\s+(%[a-zA-Z0-9_.]+),\s*float\s+(%[a-zA-Z0-9_.]+)$", _s2h)
        if _msh_f:
            _sd, _sc, _sa, _sb = _msh_f.groups()
            if (
                _sa in _bc_i2f_in_fsel_pair
                and _sb in _bc_i2f_in_fsel_pair
                and _sa in _bc_i2f_2h
                and _sb in _bc_i2f_2h
                and _use_2h.get(_sa, 0) == 1
                and _use_2h.get(_sb, 0) == 1
            ):
                _ia, _ia_src = _bc_i2f_2h[_sa]
                _ib, _ib_src = _bc_i2f_2h[_sb]
                new_work[_ia] = new_work[_ia].rsplit("\n", 1)[0] if "\n" in new_work[_ia] else ""
                new_work[_ib] = new_work[_ib].rsplit("\n", 1)[0] if "\n" in new_work[_ib] else ""
                _isel = f"%_isel_{_i2h}"
                new_work[_i2h] = (
                    f"  {_isel} = select i1 {_sc}, i32 {_ia_src}, i32 {_ib_src}\n"
                    f"  {_sd} = bitcast i32 {_isel} to float"
                )
                _2h_changed = True
                changed = True
                continue
        _mph = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+\S+\s+(.+)$", _s2h)
        if _mph:
            _pd, _pbody = _mph.group(1), _mph.group(2)
            _pvals = [v.strip() for v in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%\d+\s*\]", _pbody)]
            _non_self = [v for v in _pvals if v != _pd]
            if _non_self and len(set(_non_self)) == 1:
                new_work[_i2h] = ""
                new_work = _replace_ssa(new_work, _pd, _non_self[0])
                _2h_changed = True
                changed = True
    if _2h_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]
        _f2i_h: dict[str, str] = {}
        for _i_c, _l_c in enumerate(new_work):
            _s_c = _l_c.strip()
            _mf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s_c)
            if _mf:
                _f2i_h[_mf.group(1)] = _mf.group(2)
                continue
            _mi = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s_c)
            if _mi and _mi.group(2) in _f2i_h:
                new_work[_i_c] = ""
                new_work = _replace_ssa(new_work, _mi.group(1), _f2i_h[_mi.group(2)])
        new_work = [ln for ln in new_work if ln]

    new_work, _c_fsbc = _fold_select_bitcast_op_op(new_work)
    if _c_fsbc:
        changed = True

    # 2i0. InstCombinerImpl::foldBinOpIntoSelect (shl on select with 0 arm)
    #      & SimplifyDemandedBits for 16-bit packed `or(shl(x, 16), zext16(y))`
    _uses_2i0 = _count_uses(new_work)
    _sel_i32_2i0: dict[str, tuple[int, str, str, str]] = {}
    _zext16_2i0: dict[str, str] = {}
    _shl16_2i0: dict[str, str] = {}
    _or_pack16_2i0: dict[str, tuple[str, str]] = {}
    for _i0, _l0 in enumerate(new_work):
        _s0 = _l0.strip()
        if not _s0:
            continue
        _ms0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+([^,]+),\s*i32\s+(.+)$", _s0)
        if _ms0:
            _sel_i32_2i0[_ms0.group(1)] = (_i0, _ms0.group(2), _ms0.group(3).strip(), _ms0.group(4).strip())
            continue
        _mz0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i16\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s0)
        if _mz0:
            _zext16_2i0[_mz0.group(1)] = _mz0.group(2)
            continue
        _msh16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*16$", _s0)
        if _msh16:
            _shl16_2i0[_msh16.group(1)] = _msh16.group(2)
            if _msh16.group(2) in _or_pack16_2i0:
                _, _lo_r = _or_pack16_2i0[_msh16.group(2)]
                new_work[_i0] = f"  {_msh16.group(1)} = shl nuw i32 {_lo_r}, 16"
                changed = True
                continue
        _mor_c0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", _s0)
        if _mor_c0 and _mor_c0.group(2) in _sel_i32_2i0 and _uses_2i0.get(_mor_c0.group(2), 0) == 1:
            _odc, _osc, _oc2 = _mor_c0.groups()
            _sli, _sc, _sa, _sb = _sel_i32_2i0[_osc]
            _ic2 = int(_oc2)
            if not _sa.startswith("%") and _sb.startswith("%") and re.match(r"^-?\d+$", _sa):
                _c_folded = int(_sa) | _ic2
                _no = f"%_orsel_{_i0}"
                new_work[_sli] = ""
                new_work[_i0] = f"  {_no} = or i32 {_sb}, {_oc2}\n  {_odc} = select i1 {_sc}, i32 {_c_folded}, i32 {_no}"
                changed = True
                continue
            if not _sb.startswith("%") and _sa.startswith("%") and re.match(r"^-?\d+$", _sb):
                _c_folded = int(_sb) | _ic2
                _no = f"%_orsel_{_i0}"
                new_work[_sli] = ""
                new_work[_i0] = f"  {_no} = or i32 {_sa}, {_oc2}\n  {_odc} = select i1 {_sc}, i32 {_no}, i32 {_c_folded}"
                changed = True
                continue
        _mor0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s0)
        if _mor0:
            _od, _oa, _ob = _mor0.groups()
            if _oa in _shl16_2i0 and _ob in _zext16_2i0:
                _or_pack16_2i0[_od] = (_shl16_2i0[_oa], _ob)
            elif _ob in _shl16_2i0 and _oa in _zext16_2i0:
                _or_pack16_2i0[_od] = (_shl16_2i0[_ob], _oa)
            continue
        _mlshr16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*16$", _s0)
        if _mlshr16 and _mlshr16.group(2) in _or_pack16_2i0:
            _hi_src, _ = _or_pack16_2i0[_mlshr16.group(2)]
            _ldst = _mlshr16.group(1)
            if _uses_2i0.get(_ldst, 0) == 1:
                for _k0 in range(_i0 + 1, len(new_work)):
                    _mt0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*trunc\s+i32\s+" + re.escape(_ldst) + r"\s+to\s+i16$", new_work[_k0].strip())
                    if _mt0:
                        new_work[_i0] = ""
                        new_work[_k0] = f"  {_mt0.group(1)} = trunc i32 {_hi_src} to i16"
                        changed = True
                        break
            continue
        _mshk = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s0)
        if _mshk and _mshk.group(2) in _sel_i32_2i0 and _uses_2i0.get(_mshk.group(2), 0) == 1:
            _shd, _shs, _shk = _mshk.groups()
            _sli, _sc, _sa, _sb = _sel_i32_2i0[_shs]
            if _sb == "0" and _sa.startswith("%"):
                _ns = f"%_shsel_{_i0}"
                new_work[_sli] = ""
                new_work[_i0] = f"  {_ns} = shl i32 {_sa}, {_shk}\n  {_shd} = select i1 {_sc}, i32 {_ns}, i32 0"
                changed = True
            elif _sa == "0" and _sb.startswith("%"):
                _ns = f"%_shsel_{_i0}"
                new_work[_sli] = ""
                new_work[_i0] = f"  {_ns} = shl i32 {_sb}, {_shk}\n  {_shd} = select i1 {_sc}, i32 0, i32 {_ns}"
                changed = True
    new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # 2i. InstCombinerImpl::visitFPExt (foldOpIntoSelect half->float),
    #     visitSExt (sext i32 (lshr i32 %x, k>=1) to i64 -> zext),
    #     visitShl (shl i64 (zext i32 (lshr i32 %x, k) to i64), k -> zext i32 %x to i64 when tz(x) >= k),
    #     visitTrunc (trunc i32 (mul [nuw] i32 (zext i16 %a), (zext i16 %b)) to i16 -> mul i16 %a, %b).
    def _half_hex_to_f32_str(tok: str) -> Optional[str]:
        if not tok.startswith("0xH") or len(tok) != 7:
            return None
        import struct
        raw = int(tok[3:], 16)
        val = struct.unpack("<e", struct.pack("<H", raw))[0]
        # Format exact IEEE-754 float literal matching LLVM asm printer
        s = f"{val:.6e}"
        if float(s) == val:
            return s
        bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
        return f"0x{bits:016X}"

    _use_2i = _count_uses(new_work)
    _sel_h_2i: dict[str, tuple[int, str, str, str]] = {}
    _lshr_2i: dict[str, tuple[int, str, int]] = {}
    _and_i32_2i: dict[str, tuple[int, str, int]] = {}
    _zext_i32_i64_2i: dict[str, tuple[int, str]] = {}
    _zext_i16_i32_2i: dict[str, tuple[int, str]] = {}
    _mul_i32_2i: dict[str, tuple[int, str, str]] = {}
    _tz_2i: dict[str, int] = {}
    _phi_h_2i: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    for _i2i_p, _l2i_p in enumerate(new_work):
        _mph2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+half\s+(.+)$", _l2i_p.strip())
        if _mph2:
            _phi_h_2i[_mph2.group(1)] = (
                _i2i_p,
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mph2.group(2))],
            )
    for _i2i, _l2i in enumerate(new_work):
        _s2i = _l2i.strip()
        if not _s2i:
            continue
        _msh2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*half\s+([^,]+),\s*half\s+(.+)$", _s2i)
        if _msh2:
            _sel_h_2i[_msh2.group(1)] = (_i2i, _msh2.group(2), _msh2.group(3).strip(), _msh2.group(4).strip())
            continue
        _mls2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s2i)
        if _mls2:
            _lshr_2i[_mls2.group(1)] = (_i2i, _mls2.group(2), int(_mls2.group(3)))
            continue
        _mand2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s2i)
        if _mand2:
            _and_i32_2i[_mand2.group(1)] = (_i2i, _mand2.group(2), int(_mand2.group(3)))
            continue
        _mshl2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+%[a-zA-Z0-9_.]+,\s*(\d+)$", _s2i)
        if _mshl2:
            _tz_2i[_mshl2.group(1)] = int(_mshl2.group(2))
            continue
        _madd2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:add|or)(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+|%[a-zA-Z0-9_.]+)$", _s2i)
        if _madd2:
            _tza = _tz_2i.get(_madd2.group(2), 0)
            if _tza > 0:
                _rhs_a = _madd2.group(3)
                if _rhs_a.startswith("%"):
                    _tzb = _tz_2i.get(_rhs_a, 0)
                else:
                    _iv = int(_rhs_a) & 0xFFFFFFFF
                    _tzb = 32 if _iv == 0 else ((_iv & -_iv).bit_length() - 1)
                if min(_tza, _tzb) > 0:
                    _tz_2i[_madd2.group(1)] = min(_tza, _tzb)
            continue
        _mselz2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+%[a-zA-Z0-9_.]+,\s*i32\s+([^,]+),\s*i32\s+(.+)$", _s2i)
        if _mselz2:
            _sa2, _sb2 = _mselz2.group(2).strip(), _mselz2.group(3).strip()
            _tza2 = 32 if _sa2 == "0" else _tz_2i.get(_sa2, 0)
            _tzb2 = 32 if _sb2 == "0" else _tz_2i.get(_sb2, 0)
            if min(_tza2, _tzb2) > 0:
                _tz_2i[_mselz2.group(1)] = min(_tza2, _tzb2)
            continue
        _mand2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+%[a-zA-Z0-9_.]+,\s*(-?\d+)$", _s2i)
        if _mand2:
            _mv = int(_mand2.group(2)) & 0xFFFFFFFF
            if _mv:
                _tz_2i[_mand2.group(1)] = (_mv & -_mv).bit_length() - 1
            continue
        _mz64 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+i64$", _s2i)
        if _mz64:
            _zext_i32_i64_2i[_mz64.group(1)] = (_i2i, _mz64.group(2))
            continue
        _mz16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i16\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s2i)
        if _mz16:
            _zext_i16_i32_2i[_mz16.group(1)] = (_i2i, _mz16.group(2))
            continue
        _mm32 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s2i)
        if _mm32:
            _mul_i32_2i[_mm32.group(1)] = (_i2i, _mm32.group(2), _mm32.group(3))
            _tzm = min(32, _tz_2i.get(_mm32.group(2), 0) + _tz_2i.get(_mm32.group(3), 0))
            if _tzm > 0:
                _tz_2i[_mm32.group(1)] = _tzm
            continue
        _mm32c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", _s2i)
        if _mm32c:
            _mcv = int(_mm32c.group(3)) & 0xFFFFFFFF
            _tzc = 32 if _mcv == 0 else ((_mcv & -_mcv).bit_length() - 1)
            _tzm = min(32, _tz_2i.get(_mm32c.group(2), 0) + _tzc)
            if _tzm > 0:
                _tz_2i[_mm32c.group(1)] = _tzm
            continue

    _2i_changed = False
    _deferred_fpext_sel: set[str] = set()
    for _i2i, _l2i in enumerate(new_work):
        _s2i = _l2i.strip()
        if not _s2i:
            continue
        # Rule 1: fpext half (select i1 %c, half %a, half %b) to float (1-use select, >=1 const arm)
        _mfp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*fpext\s+half\s+(%[a-zA-Z0-9_.]+)\s+to\s+float$", _s2i)
        if _mfp and _mfp.group(2) in _phi_h_2i and _use_2i.get(_mfp.group(2), 0) == 1:
            _fped, _fpes = _mfp.groups()
            _ph_li, _ph_pairs = _phi_h_2i[_fpes]
            _conv_arms: list[str] = []
            _all_const_h = True
            for _hv, _hb in _ph_pairs:
                if _hv in ("undef", "poison"):
                    _conv_arms.append(f"[ {_hv}, %{_hb} ]")
                else:
                    _fv = _half_hex_to_f32_str(_hv)
                    if _fv is None:
                        _all_const_h = False
                        break
                    _conv_arms.append(f"[ {_fv}, %{_hb} ]")
            if _all_const_h and _conv_arms:
                new_work[_ph_li] = f"  {_fpes} = phi float " + ", ".join(_conv_arms)
                new_work[_i2i] = ""
                new_work = _replace_ssa(new_work, _fped, _fpes)
                changed = True
                continue
        if not after_pilot and _mfp and _mfp.group(2) in _sel_h_2i and _use_2i.get(_mfp.group(2), 0) == 1:
            _fd, _fs = _mfp.groups()
            _si, _sc, _sa, _sb = _sel_h_2i[_fs]
            if (
                (_sb in _sel_h_2i and (_sel_h_2i[_sb][2] == _sa or _sel_h_2i[_sb][3] == _sa) and _use_2i.get(_sb, 0) == 1)
                or (_sa in _sel_h_2i and (_sel_h_2i[_sa][2] == _sb or _sel_h_2i[_sa][3] == _sb) and _use_2i.get(_sa, 0) == 1)
            ):
                _deferred_fpext_sel.add(_fd)
                continue
            _ca = _half_hex_to_f32_str(_sa)
            _cb = _half_hex_to_f32_str(_sb)
            if (_ca is None) != (_cb is None):
                _pre: list[str] = []
                if _ca is not None:
                    _fa = _ca
                else:
                    _fa = f"%_fpxa_{_i2i}"
                    _pre.append(f"  {_fa} = fpext half {_sa} to float")
                if _cb is not None:
                    _fb = _cb
                else:
                    _fb = f"%_fpxb_{_i2i}"
                    _pre.append(f"  {_fb} = fpext half {_sb} to float")
                new_work[_si] = ""
                new_work[_i2i] = "\n".join(_pre + [f"  {_fd} = select i1 {_sc}, float {_fa}, float {_fb}"])
                _2i_changed = True
                changed = True
                continue
        # Rule 2a: sext i32 %v to i64 -> zext i32 %v to i64 when sign bit of %v is known 0
        # (lshr i32 %x, k>=1 OR and i32 %x, C with 0 <= C <= 0x7fffffff)
        _msx = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+i64$", _s2i)
        if _msx and (
            (_msx.group(2) in _lshr_2i and _lshr_2i[_msx.group(2)][2] >= 1)
            or (_msx.group(2) in _and_i32_2i and 0 <= _and_i32_2i[_msx.group(2)][2] <= 0x7FFFFFFF)
        ):
            new_work[_i2i] = f"  {_msx.group(1)} = zext i32 {_msx.group(2)} to i64"
            _zext_i32_i64_2i[_msx.group(1)] = (_i2i, _msx.group(2))
            _2i_changed = True
            changed = True
            continue
        # Rule 2b: shl i64 (zext i32 (lshr i32 %x, k) to i64), k -> zext i32 %x to i64 when tz(x) >= k
        _msh64 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i64\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s2i)
        if _msh64 and _msh64.group(2) in _zext_i32_i64_2i:
            _shd, _zreg, _k64 = _msh64.group(1), _msh64.group(2), int(_msh64.group(3))
            _zi, _lsreg = _zext_i32_i64_2i[_zreg]
            if _lsreg in _lshr_2i and _lshr_2i[_lsreg][2] == _k64 and _use_2i.get(_zreg, 0) == 1:
                _lsi, _xorig, _ = _lshr_2i[_lsreg]
                if _tz_2i.get(_xorig, 0) >= _k64:
                    new_work[_zi] = ""
                    if _use_2i.get(_lsreg, 0) == 1:
                        new_work[_lsi] = ""
                    new_work[_i2i] = f"  {_shd} = zext i32 {_xorig} to i64"
                    _2i_changed = True
                    changed = True
                    continue
            # InstCombinerImpl::EvaluateInDifferentType (0x22b1850):
            # shl i64 (zext i32 (and i32 %x, (1<<(32-K))-1) to i64), K -> shl i32 %x, K + zext i32 to i64
            if _lsreg in _and_i32_2i and 1 <= _k64 <= 31 and _use_2i.get(_zreg, 0) == 1 and _use_2i.get(_lsreg, 0) == 1:
                _andi, _xorig, _andc = _and_i32_2i[_lsreg]
                if _andc == ((1 << (32 - _k64)) - 1):
                    _sh32 = f"%_edt_{_i2i}"
                    new_work[_andi] = ""
                    new_work[_zi] = ""
                    new_work[_i2i] = f"  {_sh32} = shl i32 {_xorig}, {_k64}\n  {_shd} = zext i32 {_sh32} to i64"
                    _2i_changed = True
                    changed = True
                    continue
        # Rule 3: trunc i32 (mul i32 (zext i16 %a), (zext i16 %b)) to i16 -> mul i16 %a, %b
        _mtr = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*trunc\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+i16$", _s2i)
        if _mtr and _mtr.group(2) in _mul_i32_2i and _use_2i.get(_mtr.group(2), 0) == 1:
            _td, _mr = _mtr.groups()
            _mi, _ma, _mb = _mul_i32_2i[_mr]
            if _ma in _zext_i16_i32_2i and _mb in _zext_i16_i32_2i:
                _zai, _a16 = _zext_i16_i32_2i[_ma]
                _zbi, _b16 = _zext_i16_i32_2i[_mb]
                new_work[_mi] = ""
                if _use_2i.get(_ma, 0) == 1:
                    new_work[_zai] = ""
                if _use_2i.get(_mb, 0) == 1:
                    new_work[_zbi] = ""
                new_work[_i2i] = f"  {_td} = mul i16 {_a16}, {_b16}"
                _2i_changed = True
                changed = True
                continue
    if _2i_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # (h3) foldPHIArgOpIntoPHI for bitcast (InstCombinerImpl::visitPHINode):
    # If every incoming value of `phi T2` is `bitcast T1 %x to T2` (or 0/undef/poison for i32<->float),
    # and all uses of the phi are `bitcast T2 %p to T1`, rewrite the phi directly to `phi T1`.
    _all_bc: dict[str, tuple[str, str, str]] = {}
    for lbc in new_work:
        mb = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(.+?)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(.+)$", lbc)
        if mb:
            _all_bc[mb.group(1)] = (mb.group(2).strip(), mb.group(3), mb.group(4).strip())
    if _all_bc:
        for idx_p, lp in enumerate(new_work):
            sp = lp.strip()
            mp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+(\S+)\s+(.+)$", sp)
            if not mp:
                continue
            pdst, pty, pairs_s = mp.group(1), mp.group(2), mp.group(3)
            pairs = re.findall(r"\[\s*([^,\]]+?)\s*,\s*(%\d+)\s*\]", pairs_s)
            if not pairs:
                continue
            # Infer common source type T1 from incoming bitcasts
            src_tys: set[str] = set()
            for pv, _ in pairs:
                pv = pv.strip()
                if pv in _all_bc and _all_bc[pv][2] == pty:
                    src_tys.add(_all_bc[pv][0])
            if len(src_tys) != 1:
                continue
            t1 = next(iter(src_tys))
            if t1 == pty:
                continue
            new_pairs: list[tuple[str, str]] = []
            ok_phi = True
            for pv, pb in pairs:
                pv = pv.strip()
                if pv in _all_bc and _all_bc[pv][2] == pty and _all_bc[pv][0] == t1:
                    new_pairs.append((_all_bc[pv][1], pb))
                elif pv in ("undef", "poison"):
                    new_pairs.append((pv, pb))
                elif pty == "i32" and t1 == "float" and pv == "0":
                    new_pairs.append(("0.000000e+00", pb))
                elif pty == "float" and t1 == "i32" and pv == "0.000000e+00":
                    new_pairs.append(("0", pb))
                else:
                    ok_phi = False
                    break
            if not ok_phi:
                continue
            # Check that all uses of pdst are `bitcast pty pdst to t1`
            pat_p = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(pdst)}(?![a-zA-Z0-9_.])")
            bc_use_idxs: list[tuple[int, str]] = []
            all_bc_uses = True
            for u_idx, ul in enumerate(new_work):
                if u_idx == idx_p or not ul:
                    continue
                rhs_u = ul.split("=", 1)[1] if "=" in ul else ul
                if not pat_p.search(rhs_u):
                    continue
                mub = re.match(
                    rf"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+{re.escape(pty)}\s+{re.escape(pdst)}\s+to\s+{re.escape(t1)}$",
                    ul,
                )
                if mub:
                    bc_use_idxs.append((u_idx, mub.group(1)))
                else:
                    all_bc_uses = False
                    break
            if all_bc_uses and bc_use_idxs:
                pairs_txt = ", ".join(f"[ {v}, {b} ]" for v, b in new_pairs)
                new_work[idx_p] = f"  {pdst} = phi {t1} {pairs_txt}"
                for u_idx, u_dst in bc_use_idxs:
                    new_work = _replace_ssa(new_work, u_dst, pdst)
                    new_work[u_idx] = ""
                changed = True


    new_work = _sweep_newly_dead(_sweep_dead_arith(new_work), _initially_live)

    # (h) v53 InstCombine folds:
    #   1. canonicalizeConstantArg0ToArg1 (0x2311d20): commutative min/max intrinsics with const arg0
    #   2. SimplifySelectInst (0x2b56150): nested select with same condition, select c, x, x -> x,
    #      dominating single-pred branch condition folding, and foldBinOpIntoSelect (fmul on select-zero)
    #   3. bitcast constant folding (bitcast i32 0 to float -> 0.0, bitcast float 0.0 to i32 -> 0)
    #   4. computeKnownBits + visitShl + visitAnd:
    #      shl(add(lshr(x, k), C), k) -> add(x, C << k) when tz(x) >= k;
    #      shl(lshr(add(lshr(x, k2), C), k1), k1+k2) -> and(add(x, C << k2), -(1 << (k1+k2)));
    #      and(x, M) -> (M & known_one) when all bits of M are known.
    _comm_intr_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(\S+)\s+(@llvm\.(?:maximum|minimum|maxnum|minnum|smax|smin|umax|umin)\.[^\s(]+)\((\S+)\s+([^,]+),\s*(\S+)\s+([^)]+)\)$"
    )
    _sel_any_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+|true|false),\s*(\S+)\s+([^,]+),\s*(\S+)\s+(.+)$"
    )
    _sel_fmf_const_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))+\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(float|half|double)\s+([^%][^,]*),\s*(float|half|double)\s+([^%].*)$"
    )
    _fmul_const_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*fmul((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+([^,]+),\s*(.+)$"
    )

    # Track single-pred dominating branch condition per block
    _blk_dom_cond: dict[str, tuple[str, bool]] = {}
    _blk_terms: dict[str, str] = {}
    _blk_preds: dict[str, list[str]] = {}
    _cur_b = "0"
    for _l in new_work:
        _s = _l.strip()
        if not _s:
            continue
        _ml = re.match(r"^(\d+):(.*)$", _s)
        if _ml:
            _cur_b = _ml.group(1)
            _mp = re.search(r";\s*preds\s*=\s*(.+)$", _ml.group(2))
            if _mp:
                _blk_preds[_cur_b] = [p.strip().lstrip("%") for p in _mp.group(1).split(",") if p.strip()]
        else:
            _blk_terms[_cur_b] = _s
    for _bid, _ps in _blk_preds.items():
        if len(_ps) == 1:
            _pterm = _blk_terms.get(_ps[0], "")
            _mbr = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+%(\d+),\s*label\s+%(\d+)$", _pterm)
            if _mbr and _mbr.group(2) != _mbr.group(3):
                if _bid == _mbr.group(2):
                    _blk_dom_cond[_bid] = (_mbr.group(1), True)
                elif _bid == _mbr.group(3):
                    _blk_dom_cond[_bid] = (_mbr.group(1), False)

    # Known bits (kz, ko) for i32 values + add/lshr maps
    _kz: dict[str, int] = {}
    _ko: dict[str, int] = {}
    _add_const: dict[str, tuple[str, int]] = {}
    _lshr_map: dict[str, tuple[str, int]] = {}
    _add_lshr_emitted: dict[tuple[str, int], str] = {}
    _sel_map: dict[str, tuple[str, str, str, str]] = {}
    _bc_f2i_h: dict[str, str] = {}
    _bc_i2f_h: dict[str, str] = {}
    _sel_blk: dict[str, str] = {}
    _fneg_h: dict[str, str] = {}
    _uses_h = _count_uses(new_work)
    # Compute live uses ignoring 0-use synthetic %_fsel_* selects and transitively dead
    # non-constant `select i32` + `bitcast float to i32` pairs left by earlier bitcast folding.
    _live_lines_h = list(new_work)
    while True:
        _lu_tmp = _count_uses(_live_lines_h)
        _next_live_h = []
        _dropped_lu = False
        for _ll in _live_lines_h:
            _mlu_f = re.match(r"^\s*(%_fsel_\d+)\s*=\s*select\s+", _ll)
            if _mlu_f and _lu_tmp.get(_mlu_f.group(1), 0) == 0:
                _dropped_lu = True
                continue
            _mlu_s = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+%[a-zA-Z0-9_.]+,\s*i32\s+%[a-zA-Z0-9_.]+,\s*i32\s+%[a-zA-Z0-9_.]+$", _ll)
            if _mlu_s and _lu_tmp.get(_mlu_s.group(1), 0) == 0:
                _dropped_lu = True
                continue
            _mlu_b = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+%[a-zA-Z0-9_.]+\s+to\s+i32$", _ll)
            if _mlu_b and _lu_tmp.get(_mlu_b.group(1), 0) == 0:
                _dropped_lu = True
                continue
            _next_live_h.append(_ll)
        _live_lines_h = _next_live_h
        if not _dropped_lu:
            _live_uses_h = _lu_tmp
            break
    _bitcast_srcs_h: set[str] = set()
    for _lbc_h in new_work:
        _mbc_h = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*bitcast\s+\S+\s+(%[a-zA-Z0-9_.]+)\s+to\s+", _lbc_h.strip())
        if _mbc_h:
            _bitcast_srcs_h.add(_mbc_h.group(1))
    _extra_before: dict[int, list[str]] = {}
    _val_complexity: dict[str, int] = {}
    _phi_or_sel_regs: set[str] = set()
    _phi_regs_c: set[str] = set()
    _sel_of_phis_c: set[str] = set()
    _cmp_regs_c: set[str] = set()
    _fcmp_regs_c: set[str] = set()
    _bc_of_phi_or_sel: set[str] = set()
    _bc_of_phi_sel_c: set[str] = set()
    _sext_i1_c: set[str] = set()
    _dead_defs_vc = _find_transitive_dead_defs(new_work, _uses_h)
    for _lc in new_work:
        _sc = _lc.strip()
        _mc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(\S+)", _sc)
        if _mc:
            _op_c = _mc.group(2)
            if _op_c in ("phi", "select"):
                _phi_or_sel_regs.add(_mc.group(1))
                if _op_c == "phi":
                    _phi_regs_c.add(_mc.group(1))
                elif _op_c == "select":
                    if re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*select\s+i1\s+%[a-zA-Z0-9_.]+,\s*i\d+\s+-1,\s*i\d+\s+0$", _sc):
                        _sext_i1_c.add(_mc.group(1))
                    _msp = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*select(?:\s+\S+)*\s+i1\s+[^,]+,\s*\S+\s+(%[a-zA-Z0-9_.]+),\s*\S+\s+(%[a-zA-Z0-9_.]+)$", _sc)
                    if _msp and _msp.group(1) in _phi_regs_c and _msp.group(2) in _phi_regs_c:
                        _sel_of_phis_c.add(_mc.group(1))
            if _op_c == "sext" and " i1 " in _sc:
                _sext_i1_c.add(_mc.group(1))
            if _op_c == "icmp":
                _cmp_regs_c.add(_mc.group(1))
            elif _op_c == "fcmp":
                _cmp_regs_c.add(_mc.group(1))
                _fcmp_regs_c.add(_mc.group(1))
            if _op_c in ("bitcast", "zext", "sext", "trunc", "fpext", "fptrunc", "sitofp", "uitofp", "fptosi", "fptoui", "fneg") and _mc.group(1) not in _deferred_fpext_sel:
                _val_complexity[_mc.group(1)] = 2
                if _op_c == "bitcast":
                    _mbps = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*bitcast\s+\S+\s+(%[a-zA-Z0-9_.]+)\s+to\s+\S+$", _sc)
                    if _mbps and _mbps.group(1) in _phi_or_sel_regs:
                        _bc_of_phi_or_sel.add(_mc.group(1))
                        if _mbps.group(1) in _sel_of_phis_c:
                            _bc_of_phi_sel_c.add(_mc.group(1))
            elif _op_c == "xor" and (_sc.endswith(", true") or _sc.endswith(", -1")):
                _mx_c = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _sc)
                if _mx_c and _mx_c.group(1) in _cmp_regs_c:
                    _xbase = _mx_c.group(1)
                    if _uses_h.get(_xbase, 0) == 1:
                        _val_complexity[_mc.group(1)] = 3
                    elif _xbase in _fcmp_regs_c:
                        _val_complexity[_mc.group(1)] = 2
                    else:
                        # Freely-invertible multi-use cmp (all other uses are select conds)
                        # folds via freelyInvertAllUsersOf before visitOr/visitAnd.
                        _xb_pat = re.compile(rf"{re.escape(_xbase)}(?![a-zA-Z0-9_.])")
                        _all_inv_c = True
                        for _ulc in new_work:
                            _usc = _ulc.strip()
                            if not _usc or _usc == _sc:
                                continue
                            _eqc = _usc.find(" = ")
                            _rhsc = _usc[_eqc + 3:] if _eqc != -1 else _usc
                            if not _xb_pat.search(_rhsc):
                                continue
                            if _eqc != -1 and (_uses_h.get(_usc[:_eqc].strip(), 0) == 0 or _usc[:_eqc].strip() in _dead_defs_vc):
                                continue
                            if re.match(
                                r"^%[a-zA-Z0-9_.]+\s*=\s*select(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+i1\s+"
                                + re.escape(_xbase) + r",",
                                _usc,
                            ):
                                continue
                            _all_inv_c = False
                            break
                        _val_complexity[_mc.group(1)] = 3 if _all_inv_c else 2
                else:
                    _val_complexity[_mc.group(1)] = 2
            elif _op_c == "and":
                _ma_c = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*and\s+i\d+\s+(%[a-zA-Z0-9_.]+),\s*1$", _sc)
                if _ma_c and _ma_c.group(1) in _sext_i1_c:
                    _val_complexity[_mc.group(1)] = 2
                else:
                    _val_complexity[_mc.group(1)] = 3
            else:
                _val_complexity[_mc.group(1)] = 3
    # InstCombinerImpl::foldICmpAndConstConst: icmp eq (and X, 1<<k), 1<<k -> icmp ne (and X, 1<<k), 0
    _and_pow2_h: dict[str, tuple[str, int]] = {}
    _icmp_ne_cand_h: set[str] = set()
    for _ih_ic, _lh_ic in enumerate(new_work):
        _sh_ic = _lh_ic.strip()
        _mand_p2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+(i\d+)\s+%[a-zA-Z0-9_.]+,\s*(\d+)$", _sh_ic)
        if _mand_p2:
            _p2v = int(_mand_p2.group(3))
            if _p2v > 0 and (_p2v & (_p2v - 1)) == 0:
                _and_pow2_h[_mand_p2.group(1)] = (_mand_p2.group(2), _p2v)
            continue
        _mic_p2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sh_ic)
        if _mic_p2:
            _id_p2, _pr_p2, _ty_p2, _src_p2, _cv_p2 = _mic_p2.group(1), _mic_p2.group(2), _mic_p2.group(3), _mic_p2.group(4), int(_mic_p2.group(5))
            if _pr_p2 == "eq" and _src_p2 in _and_pow2_h and _and_pow2_h[_src_p2] == (_ty_p2, _cv_p2):
                new_work[_ih_ic] = f"  {_id_p2} = icmp ne {_ty_p2} {_src_p2}, 0"
                _icmp_ne_cand_h.add(_id_p2)
                changed = True
            elif _pr_p2 == "ne":
                _icmp_ne_cand_h.add(_id_p2)
    _icmp_ne_freely_inv_h: set[str] = set()
    for _ne_r in _icmp_ne_cand_h:
        _ne_pat = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(_ne_r)}(?![a-zA-Z0-9_.])")
        _has_xor_u = False
        _all_fi = True
        for _ul_fi in new_work:
            _us_fi = _ul_fi.strip()
            if not _us_fi or _us_fi.startswith(f"{_ne_r} ="):
                continue
            _rhs_fi = _us_fi.split("=", 1)[1] if "=" in _us_fi else _us_fi
            if not _ne_pat.search(_rhs_fi):
                continue
            if _sel_any_re.match(_us_fi) and _sel_any_re.match(_us_fi).group(2) == _ne_r:
                continue
            if re.match(r"^br\s+i1\s+" + re.escape(_ne_r) + r",\s*label\s+%\d+,\s*label\s+%\d+$", _us_fi):
                continue
            if re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*xor\s+i1\s+" + re.escape(_ne_r) + r",\s*true$", _us_fi):
                _has_xor_u = True
                continue
            _all_fi = False
            break
        if _all_fi and _has_xor_u:
            _icmp_ne_freely_inv_h.add(_ne_r)
    _cur_b = "0"

    for idx_h in range(len(new_work)):
        sh = new_work[idx_h].strip()
        if not sh:
            continue
        _ml = re.match(r"^(\d+):", sh)
        if _ml:
            _cur_b = _ml.group(1)
            continue

        # 1. canonicalizeConstantArg0ToArg1
        mci = _comm_intr_re.match(sh)
        if mci:
            idst, ifmf, irty, iname, t0, a0, t1, a1 = mci.groups()
            a0, a1 = a0.strip(), a1.strip()
            if not a0.startswith("%") and a1.startswith("%"):
                new_work[idx_h] = f"  {idst} = call{ifmf} {irty} {iname}({t1} {a1}, {t0} {a0})"
                changed = True
                continue
        mci3 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(\S+)\s+(@llvm\.(?:fma|fmuladd)\.[^\s(]+)\((\S+)\s+([^,]+),\s*(\S+)\s+([^,]+),\s*(\S+)\s+([^)]+)\)$",
            sh,
        )
        if mci3:
            idst, ifmf, irty, iname, t0, a0, t1, a1, t2, a2 = mci3.groups()
            a0, a1, a2 = a0.strip(), a1.strip(), a2.strip()
            if not a0.startswith("%") and a1.startswith("%"):
                new_work[idx_h] = f"  {idst} = call{ifmf} {irty} {iname}({t1} {a1}, {t0} {a0}, {t2} {a2})"
                changed = True
                continue

        # 1b. SimplifyAssociativeOrCommutative (0x225eb30): upstream getComplexity(V) operand ordering
        #   Constant -> 0, CastInst (bitcast/zext/sext/trunc/fpext/fptrunc) or fneg -> 2, other inst -> 3.
        mcbin = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|add|mul|and|or|xor)((?:\s+(?:nuw|nsw|nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(i\d+|float|half|double)\s+([^,]+),\s*(.+)$",
            sh,
        )
        if mcbin:
            bdst, bop, bfl, bty, blhs, brhs = mcbin.groups()
            blhs, brhs = blhs.strip(), brhs.strip()
            def _ic_complexity(v: str) -> int:
                if not v.startswith("%"):
                    return 0
                return _val_complexity.get(v, 3)
            if _ic_complexity(blhs) < _ic_complexity(brhs):
                # Defer commuting a bitcast of a phi/select until bitcast-folding has settled
                if (not allow_bc_commute and blhs in _bc_of_phi_or_sel) or blhs in _bc_of_phi_sel_c:
                    pass
                else:
                    new_work[idx_h] = f"  {bdst} = {bop}{bfl} {bty} {brhs}, {blhs}"
                    changed = True
                    continue

        # 2a. bitcast constant folding
        mbcc = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i32\s+0\s+to\s+float$", sh)
        if mbcc:
            new_work = _replace_ssa(new_work, mbcc.group(1), "0.000000e+00")
            new_work[idx_h] = ""
            changed = True
            continue
        mbcc2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+float\s+0\.000000e\+00\s+to\s+i32$", sh)
        if mbcc2:
            new_work = _replace_ssa(new_work, mbcc2.group(1), "0")
            new_work[idx_h] = ""
            changed = True
            continue
        # 2a0. FoldOpIntoSelect (0x2260d50) via visitZExt:
        # zext iN (single-use select i1 %c, iN C1, iN C2) to iM -> select i1 %c, iM C1, iM C2
        _mzsel = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+(i\d+)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", sh)
        if _mzsel:
            _zdst, _zsrc_ty, _zsrc, _zdst_ty = _mzsel.groups()
            if _zsrc in _sel_map and _uses_h.get(_zsrc, 0) == 1:
                _zsc, _zsty, _zsv1, _zsv2 = _sel_map[_zsrc]
                if _zsty == _zsrc_ty and re.match(r"^-?\d+$", _zsv1) and re.match(r"^-?\d+$", _zsv2):
                    _zbits = int(_zsrc_ty[1:])
                    _zmask = (1 << _zbits) - 1
                    _zv1 = str(int(_zsv1) & _zmask)
                    _zv2 = str(int(_zsv2) & _zmask)
                    new_work[idx_h] = f"  {_zdst} = select i1 {_zsc}, {_zdst_ty} {_zv1}, {_zdst_ty} {_zv2}"
                    _sel_map[_zdst] = (_zsc, _zdst_ty, _zv1, _zv2)
                    _sel_blk[_zdst] = _cur_b
                    changed = True
                    continue
        # 2a1a. InstCombinerImpl::visitFCmpInst: fcmp (oeq|une|ueq|one) (fabs X), 0.0 -> fcmp pred X, 0.0
        _m_fcmp0 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(oeq|une|ueq|one)\s+(float|half|double)\s+(%[a-zA-Z0-9_.]+),\s*(?:0\.000000e\+00|-0\.000000e\+00|0xH0000|0xH8000)$",
            sh,
        )
        if _m_fcmp0:
            _fdst0, _ffmf0, _fpred0, _fty0, _flhs0 = _m_fcmp0.groups()
            # Check if _flhs0 is @llvm.fabs.<ty>(X)
            for _fi0 in range(idx_h - 1, -1, -1):
                _fl0 = new_work[_fi0].strip()
                if _fl0.startswith(_flhs0 + " = "):
                    _m_fab0 = re.match(
                        r"^%[a-zA-Z0-9_.]+\s*=\s*call(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+" + re.escape(_fty0) + r"\s+@llvm\.fabs\.[^\s(]+\(" + re.escape(_fty0) + r"\s+(%[a-zA-Z0-9_.]+)\)$",
                        _fl0,
                    )
                    if _m_fab0:
                        _rhs_z0 = sh.rsplit(",", 1)[1].strip()
                        new_work[idx_h] = f"  {_fdst0} = fcmp{_ffmf0} {_fpred0} {_fty0} {_m_fab0.group(1)}, {_rhs_z0}"
                        changed = True
                    break
            if changed and new_work[idx_h].strip() != sh:
                continue

        # 2a1b. InstCombinerImpl::visitFCmpInst operand complexity canonicalization:
        # Swap LHS/RHS when getComplexity(LHS) < getComplexity(RHS) (e.g. fcmp ogt (fneg X), (call ...) -> fcmp olt (call ...), (fneg X)).
        m_fcmp_c = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(oeq|ogt|oge|olt|ole|one|ueq|ugt|uge|ult|ule|une)\s+(float|half|double)\s+([^,]+),\s*(.+)$",
            sh,
        )
        if m_fcmp_c:
            cdst, cfmf, cpred, cty, ca, cb = m_fcmp_c.groups()
            ca, cb = ca.strip(), cb.strip()
            c_ca = 0 if not ca.startswith("%") else _val_complexity.get(ca, 3)
            c_cb = 0 if not cb.startswith("%") else _val_complexity.get(cb, 3)
            if c_ca < c_cb:
                _fcmp_swap = {
                    "ogt": "olt", "olt": "ogt", "oge": "ole", "ole": "oge",
                    "ugt": "ult", "ult": "ugt", "uge": "ule", "ule": "uge",
                    "oeq": "oeq", "one": "one", "ueq": "ueq", "une": "une",
                }
                new_work[idx_h] = f"  {cdst} = fcmp{cfmf} {_fcmp_swap[cpred]} {cty} {cb}, {ca}"
                changed = True
                continue

        # 2a2. InstSimplify FP identity folds (fadd nsz X, 0.0 -> X; fsub nsz X, 0.0 -> X; fmul X, 1.0 -> X)
        mfid = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fadd|fsub|fmul)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+([^,]+),\s*(.+)$",
            sh,
        )
        if mfid:
            fdst, fop, ffmf, fty, fa, fb = mfid.groups()
            fa, fb = fa.strip(), fb.strip()
            has_nsz = "nsz" in ffmf.split()
            if fop == "fadd" and has_nsz:
                if fb in ("0.000000e+00", "0xH0000"):
                    new_work = _replace_ssa(new_work, fdst, fa)
                    new_work[idx_h] = ""
                    changed = True
                    continue
                if fa in ("0.000000e+00", "0xH0000"):
                    new_work = _replace_ssa(new_work, fdst, fb)
                    new_work[idx_h] = ""
                    changed = True
                    continue
            elif fop == "fsub" and has_nsz and fb in ("0.000000e+00", "0xH0000"):
                new_work = _replace_ssa(new_work, fdst, fa)
                new_work[idx_h] = ""
                changed = True
                continue
            elif fop == "fmul" and (
                (fa in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000") and fb in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000"))
                or (has_nsz and "malinnan" in ffmf.split() and (fa in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000") or fb in ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")))
            ):
                zero_res = "0xH0000" if fty == "half" else "0.000000e+00"
                new_work = _replace_ssa(new_work, fdst, zero_res)
                new_work[idx_h] = ""
                changed = True
                continue
            elif fop == "fmul" and fb in ("1.000000e+00", "0xH3C00") and fa.startswith("%"):
                new_work = _replace_ssa(new_work, fdst, fa)
                new_work[idx_h] = ""
                changed = True
                continue
            elif fop == "fmul" and fa in ("1.000000e+00", "0xH3C00") and fb.startswith("%"):
                new_work = _replace_ssa(new_work, fdst, fb)
                new_work[idx_h] = ""
                changed = True
                continue

        # Track fneg definitions for visitCallInst(Intrinsic::fma): fma(-a, -b, c) -> fma(a, b, c)
        _mfn_h = _FNEG_RE.match(sh)
        if _mfn_h:
            _fneg_h[_mfn_h.group(1)] = _mfn_h.group(4)

        # 2a3. InstCombinerImpl::visitCallInst (Intrinsic::fma):
        #   - fma [nsz] (a, b, 0.0) -> fmul [fmf] a, b
        #   - fma (-a, -b, c) -> fma (a, b, c)
        _mfma_h = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half|double)\s+@llvm\.fma\.(f32|f16|f64)\((?:float|half|double)\s+([^,]+),\s*(?:float|half|double)\s+([^,]+),\s*(?:float|half|double)\s+([^)]+)\)$",
            sh,
        )
        if _mfma_h:
            _fdst_m, _ffmf_m, _fty_m, _fsfx_m, _fa_m, _fb_m, _fc_m = _mfma_h.groups()
            _fa_m, _fb_m, _fc_m = _fa_m.strip(), _fb_m.strip(), _fc_m.strip()
            _has_nsz_m = "nsz" in _ffmf_m.split()
            _z_lits_m = ("0.000000e+00", "-0.000000e+00", "0xH0000", "0xH8000")
            if _has_nsz_m and "malinnan" in _ffmf_m.split() and (_fa_m in _z_lits_m or _fb_m in _z_lits_m):
                new_work = _replace_ssa(new_work, _fdst_m, _fc_m)
                new_work[idx_h] = ""
                changed = True
                continue
            if _has_nsz_m and _fc_m in _z_lits_m:
                if _fa_m in _fneg_h and _fb_m in _fneg_h:
                    _fa_m, _fb_m = _fneg_h[_fa_m], _fneg_h[_fb_m]
                new_work[idx_h] = f"  {_fdst_m} = fmul{_ffmf_m} {_fty_m} {_fa_m}, {_fb_m}"
                changed = True
                continue
            if _fa_m in _fneg_h and _fb_m in _fneg_h:
                new_work[idx_h] = (
                    f"  {_fdst_m} = call{_ffmf_m} {_fty_m} @llvm.fma.{_fsfx_m}"
                    f"({_fty_m} {_fneg_h[_fa_m]}, {_fty_m} {_fneg_h[_fb_m]}, {_fty_m} {_fc_m})"
                )
                changed = True
                continue

        # 2b0. Record FMF-annotated constant-arm FP selects for FoldOpIntoSelect(FMul)
        _msel_fc = _sel_fmf_const_re.match(sh)
        if _msel_fc and _msel_fc.group(3) == _msel_fc.group(5):
            _sel_map[_msel_fc.group(1)] = (_msel_fc.group(2), _msel_fc.group(3), _msel_fc.group(4).strip(), _msel_fc.group(6).strip())
            _sel_blk[_msel_fc.group(1)] = _cur_b
        # 2b. SimplifySelectInst + dominating branch condition
        _mbc_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(float|i32)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i32|float)$", sh)
        if _mbc_h:
            if _mbc_h.group(2) == "float" and _mbc_h.group(4) == "i32":
                _bc_f2i_h[_mbc_h.group(1)] = _mbc_h.group(3)
            elif _mbc_h.group(2) == "i32" and _mbc_h.group(4) == "float":
                _bc_i2f_h[_mbc_h.group(1)] = _mbc_h.group(3)
        msel = _sel_any_re.match(sh)
        if msel:
            sdst, sc, st1, sv1, st2, sv2 = msel.groups()
            sv1, sv2 = sv1.strip(), sv2.strip()
            if sc.startswith("%") and st1 == st2 and re.match(r"^i\d+$", st1):
                if sv1 == "-1" and sv2 == "0":
                    if sc in _icmp_ne_freely_inv_h:
                        pass
                    else:
                        new_work[idx_h] = f"  {sdst} = sext i1 {sc} to {st1}"
                        changed = True
                        continue
                if sv1 == "0" and sv2 == "-1" and _uses_h.get(sc, 0) > 1:
                    _not_r = f"%_snot_{idx_h}"
                    _extra_before.setdefault(idx_h, []).append(f"  {_not_r} = xor i1 {sc}, true")
                    new_work[idx_h] = f"  {sdst} = sext i1 {_not_r} to {st1}"
                    changed = True
                    continue
                if sv1 == "1" and sv2 == "0":
                    new_work[idx_h] = f"  {sdst} = zext i1 {sc} to {st1}"
                    changed = True
                    continue
            if sc == "true" or sv1 == sv2:
                new_work = _replace_ssa(new_work, sdst, sv1)
                new_work[idx_h] = ""
                changed = True
                continue
            if sc == "false":
                new_work = _replace_ssa(new_work, sdst, sv2)
                new_work[idx_h] = ""
                changed = True
                continue
            # Dominating single-pred branch condition (skip i32 0/1 bool selects
            # which visitSelectInst turns into zext(xor) before TryToSinkInstruction).
            dom_c = _blk_dom_cond.get(_cur_b)
            if dom_c is not None and dom_c[0] == sc and not (st1 == "i32" and (sv1, sv2) in (("0", "1"), ("1", "0"))):
                chosen = sv1 if dom_c[1] else sv2
                new_work = _replace_ssa(new_work, sdst, chosen)
                new_work[idx_h] = ""
                changed = True
                continue
            # Nested select with same condition:
            #   select c, (select c, a, b), d -> select c, a, d
            #   select c, a, (select c, b, d) -> select c, a, d
            nsv1, nsv2 = sv1, sv2
            if nsv1 in _sel_map and _sel_map[nsv1][0] == sc and _sel_map[nsv1][1] == st1:
                nsv1 = _sel_map[nsv1][2]
            if nsv2 in _sel_map and _sel_map[nsv2][0] == sc and _sel_map[nsv2][1] == st2:
                nsv2 = _sel_map[nsv2][3]
            _sel_fmf_m = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+", sh)
            _sel_fmf = _sel_fmf_m.group(1) if _sel_fmf_m else ""
            if nsv1 != sv1 or nsv2 != sv2:
                if nsv1 == nsv2:
                    new_work = _replace_ssa(new_work, sdst, nsv1)
                    new_work[idx_h] = ""
                    changed = True
                    continue
                new_work[idx_h] = f"  {sdst} = select{_sel_fmf} i1 {sc}, {st1} {nsv1}, {st2} {nsv2}"
                sv1, sv2 = nsv1, nsv2
                changed = True
            _sel_map[sdst] = (sc, st1, sv1, sv2)
            _sel_blk[sdst] = _cur_b
            # foldSelectValueEquivalence (simplifyWithOpReplaced 0x2b55b40):
            # If tv (or fv) is a single-use pure op (or bitcast of a single-use pure op)
            # referencing an inner `select i1 sc, a, b`, replace that operand with `a` (or `b`).
            for _arm_reg, _use_true in ((sv1, True), (sv2, False)):
                _cur_arm = _arm_reg
                for _hop in range(2):
                    if not _cur_arm.startswith("%"):
                        break
                    _both_nonconst_sel = sv1.startswith("%") and sv2.startswith("%")
                    _arm_u = _live_uses_h.get(_cur_arm, _uses_h.get(_cur_arm, 0)) if _both_nonconst_sel else _uses_h.get(_cur_arm, 0)
                    _all_same_sel_arm = False
                    if _arm_u != 1:
                        break
                    _found_next = None
                    for _k in range(idx_h - 1, -1, -1):
                        _lk = new_work[_k].strip()
                        if _lk.startswith(_cur_arm + " ="):
                            _rhs_k = _lk.split("=", 1)[1].strip()
                            if _rhs_k.startswith(("fmul ", "fadd ", "fsub ", "add ", "sub ", "mul ", "shl ", "lshr ", "ashr ", "and ", "or ", "bitcast ")):
                                _new_rhs_k = _rhs_k
                                if _arm_u == 1 and not _rhs_k.startswith("bitcast "):
                                    for _tok in _REG_RE.findall(_rhs_k):
                                        _rep = None
                                        if _tok in _sel_map and _sel_map[_tok][0] == sc:
                                            if _uses_h.get(_cur_arm, 0) != 1 and (not (_sel_map[_tok][2].startswith("%") and _sel_map[_tok][3].startswith("%")) or _sel_blk.get(_tok) != _cur_b):
                                                continue
                                            _rep = _sel_map[_tok][2] if _use_true else _sel_map[_tok][3]
                                        elif _both_nonconst_sel and _tok in _bc_i2f_h and _bc_i2f_h[_tok] in _sel_map and _sel_map[_bc_i2f_h[_tok]][0] == sc and _sel_blk.get(_bc_i2f_h[_tok]) == _cur_b and _live_uses_h.get(_bc_i2f_h[_tok], 0) == 1:
                                            _s_inner = _sel_map[_bc_i2f_h[_tok]]
                                            _arm_i = _s_inner[2] if _use_true else _s_inner[3]
                                            _other_i = _s_inner[3] if _use_true else _s_inner[2]
                                            if _arm_i in _bc_f2i_h and _other_i.startswith("%"):
                                                _rep = _bc_f2i_h[_arm_i]
                                        if _rep is not None:
                                            _new_rhs_k = re.sub(rf"(?<![a-zA-Z0-9_.]){re.escape(_tok)}(?![a-zA-Z0-9_.])", _rep, _new_rhs_k)
                                if _new_rhs_k != _rhs_k:
                                    new_work[_k] = f"  {_cur_arm} = {_new_rhs_k}"
                                    changed = True
                                elif _rhs_k.startswith("bitcast ") and _all_same_sel_arm:
                                    _hop_regs = [t for t in _REG_RE.findall(_rhs_k) if _uses_h.get(t, 0) == 1]
                                    if len(_hop_regs) == 1:
                                        _found_next = _hop_regs[0]
                            break
                    if not _found_next:
                        break
                    _cur_arm = _found_next
            continue

        # 2c. foldBinOpIntoSelect (0x2262400 / SimplifySelectsFeedingBinaryOp 0x227d2d0):
        # fmul [nsz] (select i1 %c, %a, 0.0), Y -> select i1 %c, (fmul %a, Y), 0.0
        # Allowed when Y is constant (under nsz) or any SSA value (under nsz + malinnan).
        mfm = _fmul_const_re.match(sh)
        if mfm:
            fdst, ffmf, fty, fa_s, fb_s = mfm.groups()
            fa_s, fb_s = fa_s.strip(), fb_s.strip()
            zero_lit = "0.000000e+00"
            one_lit = "1.000000e+00"
            if (
                fa_s in _sel_map
                and fb_s in _sel_map
                and _uses_h.get(fa_s, 0) == 1
                and _uses_h.get(fb_s, 0) == 1
            ):
                sc1, sty1, a1, a2 = _sel_map[fa_s]
                sc2, sty2, b1, b2 = _sel_map[fb_s]
                if sc1 == sc2 and sty1 == fty and sty2 == fty:
                    _simp_t = None
                    _simp_f = None
                    _need_t_mul = False
                    _need_f_mul = False
                    if a1 == one_lit:
                        _simp_t = b1
                    elif b1 == one_lit:
                        _simp_t = a1
                    elif "nsz" in ffmf and "malinnan" in ffmf and (a1 == zero_lit or b1 == zero_lit):
                        _simp_t = zero_lit
                    else:
                        _need_t_mul = True
                    if a2 == one_lit:
                        _simp_f = b2
                    elif b2 == one_lit:
                        _simp_f = a2
                    elif "nsz" in ffmf and "malinnan" in ffmf and (a2 == zero_lit or b2 == zero_lit):
                        _simp_f = zero_lit
                    else:
                        _need_f_mul = True
                    if _need_t_mul != _need_f_mul:
                        mreg = f"%_bsel2_{idx_h}"
                        if _need_t_mul:
                            _extra_before.setdefault(idx_h, []).append(
                                f"  {mreg} = fmul{ffmf} {fty} {a1}, {b1}"
                            )
                            new_work[idx_h] = f"  {fdst} = select{ffmf} i1 {sc1}, {fty} {mreg}, {fty} {_simp_f}"
                            _sel_map[fdst] = (sc1, fty, mreg, _simp_f)
                        else:
                            _extra_before.setdefault(idx_h, []).append(
                                f"  {mreg} = fmul{ffmf} {fty} {a2}, {b2}"
                            )
                            new_work[idx_h] = f"  {fdst} = select{ffmf} i1 {sc1}, {fty} {_simp_t}, {fty} {mreg}"
                            _sel_map[fdst] = (sc1, fty, _simp_t, mreg)
                        _sel_blk[fdst] = _cur_b
                        changed = True
                        continue
            def _eval_f32_mul_lit(a_tok: str, b_tok: str) -> Optional[str]:
                if a_tok == one_lit:
                    return b_tok
                if b_tok == one_lit:
                    return a_tok
                if "nsz" in ffmf and (a_tok == zero_lit or b_tok == zero_lit):
                    return zero_lit
                if a_tok.startswith("%") or b_tok.startswith("%") or fty != "float":
                    return None
                ia = _f32_const_to_i32_str(a_tok)
                ib = _f32_const_to_i32_str(b_tok)
                if ia is None or ib is None:
                    return None
                fa_v = _struct.unpack("<f", _struct.pack("<i", int(ia)))[0]
                fb_v = _struct.unpack("<f", _struct.pack("<i", int(ib)))[0]
                prod = _struct.unpack("<f", _struct.pack("<f", fa_v * fb_v))[0]
                if prod != prod:
                    return None
                pi = _struct.unpack("<i", _struct.pack("<f", prod))[0]
                return _i32_const_to_f32_str(str(pi))

            # FoldOpIntoSelect (0x2260d50) via foldBinOpIntoSelectOrPhi (0x2262400):
            # Requires the non-select operand to be a Constant (isa<Constant>(RHS) at 0x2262410).
            if fa_s in _sel_map and _uses_h.get(fa_s, 0) == 1 and not fb_s.startswith("%"):
                sc, sty, sv1, sv2 = _sel_map[fa_s]
                if sty == fty:
                    if not sv1.startswith("%") and not sv2.startswith("%"):
                        r1 = _eval_f32_mul_lit(sv1, fb_s)
                        r2 = _eval_f32_mul_lit(sv2, fb_s)
                        if r1 is not None and r2 is not None:
                            new_work[idx_h] = f"  {fdst} = select i1 {sc}, {fty} {r1}, {fty} {r2}"
                            _sel_map[fdst] = (sc, fty, r1, r2)
                            _sel_blk[fdst] = _cur_b
                            changed = True
                            continue
                    if "nsz" in ffmf:
                        if sv2 == zero_lit and sv1.startswith("%"):
                            mreg = f"%_bsel_{idx_h}"
                            _extra_before.setdefault(idx_h, []).append(
                                f"  {mreg} = fmul{ffmf} {fty} {sv1}, {fb_s}"
                            )
                            new_work[idx_h] = f"  {fdst} = select i1 {sc}, {fty} {mreg}, {fty} {zero_lit}"
                            _sel_map[fdst] = (sc, fty, mreg, zero_lit)
                            _sel_blk[fdst] = _cur_b
                            changed = True
                            continue
                        if sv1 == zero_lit and sv2.startswith("%"):
                            mreg = f"%_bsel_{idx_h}"
                            _extra_before.setdefault(idx_h, []).append(
                                f"  {mreg} = fmul{ffmf} {fty} {sv2}, {fb_s}"
                            )
                            new_work[idx_h] = f"  {fdst} = select i1 {sc}, {fty} {zero_lit}, {fty} {mreg}"
                            _sel_map[fdst] = (sc, fty, zero_lit, mreg)
                            _sel_blk[fdst] = _cur_b
                            changed = True
                            continue
            if fb_s in _sel_map and _uses_h.get(fb_s, 0) == 1 and not fa_s.startswith("%"):
                sc, sty, sv1, sv2 = _sel_map[fb_s]
                if sty == fty:
                    if not sv1.startswith("%") and not sv2.startswith("%"):
                        r1 = _eval_f32_mul_lit(fa_s, sv1)
                        r2 = _eval_f32_mul_lit(fa_s, sv2)
                        if r1 is not None and r2 is not None:
                            new_work[idx_h] = f"  {fdst} = select i1 {sc}, {fty} {r1}, {fty} {r2}"
                            _sel_map[fdst] = (sc, fty, r1, r2)
                            _sel_blk[fdst] = _cur_b
                            changed = True
                            continue
                    if "nsz" in ffmf:
                        if sv2 == zero_lit and sv1.startswith("%"):
                            mreg = f"%_bsel_{idx_h}"
                            _extra_before.setdefault(idx_h, []).append(
                                f"  {mreg} = fmul{ffmf} {fty} {fa_s}, {sv1}"
                            )
                            new_work[idx_h] = f"  {fdst} = select i1 {sc}, {fty} {mreg}, {fty} {zero_lit}"
                            _sel_map[fdst] = (sc, fty, mreg, zero_lit)
                            _sel_blk[fdst] = _cur_b
                            changed = True
                            continue
                        if sv1 == zero_lit and sv2.startswith("%"):
                            mreg = f"%_bsel_{idx_h}"
                            _extra_before.setdefault(idx_h, []).append(
                                f"  {mreg} = fmul{ffmf} {fty} {fa_s}, {sv2}"
                            )
                            new_work[idx_h] = f"  {fdst} = select i1 {sc}, {fty} {zero_lit}, {fty} {mreg}"
                            _sel_map[fdst] = (sc, fty, zero_lit, mreg)
                            _sel_blk[fdst] = _cur_b
                            changed = True
                            continue

        # 4. Known-bits + shl/add/lshr/and folding
        mmul_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sh)
        if mmul_h:
            mdst, msrc, mc_v = mmul_h.group(1), mmul_h.group(2), int(mmul_h.group(3))
            if mc_v > 0:
                ctz_c = (mc_v & -mc_v).bit_length() - 1
                src_kz = _kz.get(msrc, 0)
                src_tz = ((~src_kz) & 0xFFFFFFFF)
                src_tz = (src_tz & -src_tz).bit_length() - 1 if src_tz else 32
                tot_tz = min(32, ctz_c + src_tz)
                _kz[mdst] = ((1 << tot_tz) - 1) if tot_tz < 32 else 0xFFFFFFFF
                _ko[mdst] = 0
            continue

        mlsh_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sh)
        if mlsh_h:
            ldst, lsrc, lk = mlsh_h.group(1), mlsh_h.group(2), int(mlsh_h.group(3))
            _lshr_map[ldst] = (lsrc, lk)
            if 0 <= lk < 32:
                _kz[ldst] = (_kz.get(lsrc, 0) >> lk) | (((1 << lk) - 1) << (32 - lk))
                _ko[ldst] = _ko.get(lsrc, 0) >> lk
            continue

        madd_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sh)
        if madd_h:
            adst, asrc, ac_v = madd_h.group(1), madd_h.group(2), int(madd_h.group(3))
            _add_const[adst] = (asrc, ac_v)
            _add_lshr_emitted[(asrc, ac_v)] = adst
            src_kz = _kz.get(asrc, 0)
            src_ko = _ko.get(asrc, 0)
            inv = (~(src_kz | src_ko)) & 0xFFFFFFFF
            known_low = (inv & -inv).bit_length() - 1 if inv else 32
            if known_low > 0:
                lmask = (1 << known_low) - 1
                low_sum = ((src_ko & lmask) + (ac_v & lmask)) & lmask
                _ko[adst] = low_sum
                _kz[adst] = (~low_sum) & lmask
            continue

        mshl_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sh)
        if mshl_h:
            sdst, ssrc, sk = mshl_h.group(1), mshl_h.group(2), int(mshl_h.group(3))
            # Pattern A: shl(add(lshr(x, sk), C), sk) -> add(x, C << sk) when tz(x) >= sk
            if ssrc in _add_const:
                a_in, ac_v = _add_const[ssrc]
                if a_in in _lshr_map and _lshr_map[a_in][1] == sk:
                    orig_x = _lshr_map[a_in][0]
                    ox_kz = _kz.get(orig_x, 0)
                    if sk > 0 and (ox_kz & ((1 << sk) - 1)) == ((1 << sk) - 1):
                        shifted_c = (ac_v << sk) & 0xFFFFFFFF
                        existing = _add_lshr_emitted.get((orig_x, shifted_c))
                        if existing is not None:
                            new_work = _replace_ssa(new_work, sdst, existing)
                            new_work[idx_h] = ""
                        else:
                            new_work[idx_h] = f"  {sdst} = add i32 {orig_x}, {shifted_c}"
                            _add_const[sdst] = (orig_x, shifted_c)
                            _add_lshr_emitted[(orig_x, shifted_c)] = sdst
                            inv = (~ox_kz) & 0xFFFFFFFF
                            ox_tz = (inv & -inv).bit_length() - 1 if inv else 32
                            if ox_tz > 0 and shifted_c < (1 << ox_tz):
                                lmask = (1 << ox_tz) - 1
                                _ko[sdst] = shifted_c & lmask
                                _kz[sdst] = (~shifted_c) & lmask
                        changed = True
                        continue
            # Pattern B: shl(lshr(add(lshr(x, k2), C), k1), k1 + k2) -> and(add(x, C << k2), -(1 << (k1 + k2)))
            if ssrc in _lshr_map:
                l_in, k1 = _lshr_map[ssrc]
                k2 = sk - k1
                if k1 > 0 and k2 > 0 and l_in in _add_const:
                    a_in, ac_v = _add_const[l_in]
                    if a_in in _lshr_map and _lshr_map[a_in][1] == k2:
                        orig_x = _lshr_map[a_in][0]
                        ox_kz = _kz.get(orig_x, 0)
                        if (ox_kz & ((1 << k2) - 1)) == ((1 << k2) - 1):
                            shifted_c = (ac_v << k2) & 0xFFFFFFFF
                            add_reg = _add_lshr_emitted.get((orig_x, shifted_c))
                            if add_reg is None:
                                add_reg = f"%_shladd_{idx_h}"
                                _extra_before.setdefault(idx_h, []).append(
                                    f"  {add_reg} = add i32 {orig_x}, {shifted_c}"
                                )
                                _add_lshr_emitted[(orig_x, shifted_c)] = add_reg
                            mask_neg = -(1 << sk)
                            new_work[idx_h] = f"  {sdst} = and i32 {add_reg}, {mask_neg}"
                            _kz[sdst] = ((1 << sk) - 1) if sk < 32 else 0xFFFFFFFF
                            _ko[sdst] = 0
                            changed = True
                            continue
            if 0 <= sk < 32:
                _kz[sdst] = ((_kz.get(ssrc, 0) << sk) | ((1 << sk) - 1)) & 0xFFFFFFFF
                _ko[sdst] = (_ko.get(ssrc, 0) << sk) & 0xFFFFFFFF
            continue

        mand_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", sh)
        if mand_h:
            adst, asrc, amask_s = mand_h.group(1), mand_h.group(2), int(mand_h.group(3))
            amask_u = amask_s & 0xFFFFFFFF
            skz, sko = _kz.get(asrc, 0), _ko.get(asrc, 0)
            if (amask_u & ~(skz | sko)) == 0:
                const_val = amask_u & sko
                new_work = _replace_ssa(new_work, adst, str(const_val))
                new_work[idx_h] = ""
                changed = True
                continue
            if ((~amask_u & 0xFFFFFFFF) & ~skz) == 0:
                _low_m = (~amask_u) & 0xFFFFFFFF
                if (
                    asrc in _add_const
                    and amask_s < 0
                    and _low_m > 0
                    and (_low_m & (_low_m + 1)) == 0
                ):
                    _ab_base, _ab_c = _add_const[asrc]
                    _has_earlier_use = any(
                        f"add i32 {asrc}," in _pl or f"add nuw i32 {asrc}," in _pl or f"add nsw i32 {asrc}," in _pl or f"add nuw nsw i32 {asrc}," in _pl
                        for _pl in (new_work[:idx_h] + [el for _ei, _els in _extra_before.items() if _ei < idx_h for el in _els])
                    )
                    if _has_earlier_use and (_low_m & ~_kz.get(_ab_base, 0)) == 0 and (_ab_c & _low_m) == 0:
                        new_work[idx_h] = f"  {adst} = add i32 {_ab_base}, {_ab_c}"
                        _add_const[adst] = (_ab_base, _ab_c)
                        _kz[adst] = skz
                        _ko[adst] = sko
                        changed = True
                        continue
                new_work = _replace_ssa(new_work, adst, asrc)
                new_work[idx_h] = ""
                changed = True
                continue
            _kz[adst] = skz | (~amask_u & 0xFFFFFFFF)
            _ko[adst] = sko & amask_u
            continue

    if _extra_before:
        _rebuilt_h: list[str] = []
        for idx_h, lh in enumerate(new_work):
            if idx_h in _extra_before:
                _rebuilt_h.extend(_extra_before[idx_h])
            _rebuilt_h.append(lh)
        new_work = _rebuilt_h

    # (h0a) InstCombinerImpl::visitFNeg / hoistFNegAboveFMulFDiv (0x22fbe20):
    #   fneg(fneg(%x)) -> %x
    #   fneg(fmul(%a, fneg(%b))) -> fmul(%a, %b)  (single-use fmul)
    #   fneg(fmul(fneg(%a), %b)) -> fmul(%a, %b)  (single-use fmul)
    _h0a_iter = 0
    while _h0a_iter < 8 and any("fneg " in _l for _l in new_work):
        _h0a_iter += 1
        _h0a_ch = False
        _fneg_h0: dict[str, str] = {}
        _fmul_h0: dict[str, tuple[int, str, str, str, str]] = {}
        _uses_h0 = _count_uses(new_work)
        _extra_h0a: dict[int, list[str]] = {}
        for _i0 in range(len(new_work)):
            _s0 = new_work[_i0].strip()
            _mfn0 = _FNEG_RE.match(_s0)
            if _mfn0:
                _fd0, _fmf0, _fty0, _fs0 = _mfn0.groups()
                if _fs0 in _fneg_h0:
                    new_work = _replace_ssa(new_work, _fd0, _fneg_h0[_fs0])
                    new_work[_i0] = ""
                    changed = True
                    _h0a_ch = True
                    continue
                if _fs0 in _fmul_h0 and _uses_h0.get(_fs0, 0) == 1:
                    _mi0, _mfmf0, _mty0, _ma0, _mb0 = _fmul_h0[_fs0]
                    _fmf_order = ("nsz", "contract", "malinnan", "nnan", "ninf", "arcp", "afn", "reassoc", "fast")
                    _u_flags = set(_mfmf0.split()) | set(_fmf0.split())
                    _comb_fmf0 = "".join(f" {fl}" for fl in _fmf_order if fl in _u_flags)
                    if _mb0 in _fneg_h0:
                        new_work[_mi0] = ""
                        new_work[_i0] = f"  {_fd0} = fmul{_comb_fmf0} {_mty0} {_ma0}, {_fneg_h0[_mb0]}"
                        changed = True
                        _h0a_ch = True
                        continue
                    if _ma0 in _fneg_h0:
                        new_work[_mi0] = ""
                        new_work[_i0] = f"  {_fd0} = fmul{_comb_fmf0} {_mty0} {_fneg_h0[_ma0]}, {_mb0}"
                        changed = True
                        _h0a_ch = True
                        continue
                    if _ma0.startswith("%") and _mb0.startswith("%"):
                        _neg_reg = f"%_hfneg_{_h0a_iter}_{_i0}"
                        new_work[_mi0] = ""
                        _extra_h0a.setdefault(_i0, []).append(f"  {_neg_reg} = fneg{_fmf0} {_mty0} {_ma0}")
                        new_work[_i0] = f"  {_fd0} = fmul{_comb_fmf0} {_mty0} {_neg_reg}, {_mb0}"
                        changed = True
                        _h0a_ch = True
                        continue
                _fneg_h0[_fd0] = _fs0
                continue
            _mfm0 = _fmul_const_re.match(_s0)
            if _mfm0:
                _md0, _mfmf0, _mty0, _ma0, _mb0 = _mfm0.group(1), _mfm0.group(2), _mfm0.group(3), _mfm0.group(4).strip(), _mfm0.group(5).strip()
                if _ma0 in _fneg_h0 and _mb0 in _fneg_h0:
                    new_work[_i0] = f"  {_md0} = fmul{_mfmf0} {_mty0} {_fneg_h0[_ma0]}, {_fneg_h0[_mb0]}"
                    changed = True
                    _h0a_ch = True
                    continue
                _fmul_h0[_md0] = (_i0, _mfmf0, _mty0, _ma0, _mb0)
                continue
        if _extra_h0a:
            _rebuilt_h0a: list[str] = []
            for _i0, _l0 in enumerate(new_work):
                if _i0 in _extra_h0a:
                    _rebuilt_h0a.extend(_extra_h0a[_i0])
                _rebuilt_h0a.append(_l0)
            new_work = _rebuilt_h0a
        if not _h0a_ch:
            break

    # (h0a2) InstCombinerImpl::visitInsertElementInst (widen i32 const idx -> i64) + visitFCmpInst (fcmp (fneg X), (fneg Y))
    _fcmp_swap = {
        "ogt": "olt", "olt": "ogt", "oge": "ole", "ole": "oge",
        "ugt": "ult", "ult": "ugt", "uge": "ule", "ule": "uge",
        "oeq": "oeq", "one": "one", "ueq": "ueq", "une": "une",
    }
    _fneg_fc: dict[str, str] = {}
    for _ifc0 in range(len(new_work)):
        _sfc0 = new_work[_ifc0].strip()
        if "= insertelement " in _sfc0 and _sfc0.endswith(tuple(f", i32 {k}" for k in range(16))):
            _nline = re.sub(r", i32 (\d+)$", r", i64 \1", new_work[_ifc0])
            if _nline != new_work[_ifc0]:
                new_work[_ifc0] = _nline
                changed = True
                continue
        _mfn_fc = _FNEG_RE.match(_sfc0)
        if _mfn_fc:
            _fneg_fc[_mfn_fc.group(1)] = _mfn_fc.group(4)
            continue
        _mfc_n = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(ogt|olt|oge|ole|ugt|ult|uge|ule|oeq|one|ueq|une)\s+(float|half|double)\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$",
            _sfc0,
        )
        if _mfc_n and _mfc_n.group(5) in _fneg_fc and _mfc_n.group(6) in _fneg_fc:
            _fd, _ffmf, _fp, _fty, _fa, _fb = _mfc_n.groups()
            new_work[_ifc0] = f"  {_fd} = fcmp{_ffmf} {_fcmp_swap[_fp]} {_fty} {_fneg_fc[_fa]}, {_fneg_fc[_fb]}"
            changed = True
            continue

    # (h0b) InstCombinerImpl::visitICmpInst (foldICmpWithSelect):
    #   icmp eq/ne iN (select i1 %c, iN C1, iN C2), K -> %c or (xor i1 %c, true)
    _sel_int_h0: dict[str, tuple[str, str, int, int]] = {}
    for _i0, _l0 in enumerate(new_work):
        _s0 = _l0.strip()
        _msi0 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(i\d+)\s+(-?\d+),\s*i\d+\s+(-?\d+)$",
            _s0,
        )
        if _msi0:
            _sel_int_h0[_msi0.group(1)] = (_msi0.group(2), _msi0.group(3), int(_msi0.group(4)), int(_msi0.group(5)))
            continue
        _mic0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", _s0)
        if _mic0 and _mic0.group(4) in _sel_int_h0:
            _id0, _ip0, _ity0, _isrc0, _ik0 = _mic0.group(1), _mic0.group(2), _mic0.group(3), _mic0.group(4), int(_mic0.group(5))
            _sc0, _sty0, _c1, _c2 = _sel_int_h0[_isrc0]
            if _sty0 == _ity0:
                t_true = (_c1 == _ik0) if _ip0 == "eq" else (_c1 != _ik0)
                f_true = (_c2 == _ik0) if _ip0 == "eq" else (_c2 != _ik0)
                if t_true and not f_true:
                    new_work = _replace_ssa(new_work, _id0, _sc0)
                    new_work[_i0] = ""
                    changed = True
                elif f_true and not t_true:
                    new_work[_i0] = f"  {_id0} = xor i1 {_sc0}, true"
                    changed = True
                elif t_true and f_true:
                    new_work = _replace_ssa(new_work, _id0, "true")
                    new_work[_i0] = ""
                    changed = True
                else:
                    new_work = _replace_ssa(new_work, _id0, "false")
                    new_work[_i0] = ""
                    changed = True

    # (h1a) InstCombinerImpl::visitCallInst(@llvm.abs):
    # - abs(sub 0, sext/select(-1,0)) -> sub 0, sext (known non-negative {0, 1})
    # - abs(sub 0, %x) -> abs(%x)
    _sub0_h1a: dict[str, str] = {}
    _sext_h1a: set[str] = set()
    _sel_m1_h1a: set[str] = set()
    for _i1a, _l1a in enumerate(new_work):
        _s1a = _l1a.strip()
        _msx_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i1\s+%[a-zA-Z0-9_.]+\s+to\s+i\d+$", _s1a)
        if _msx_a:
            _sext_h1a.add(_msx_a.group(1))
            continue
        _msl_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+%[a-zA-Z0-9_.]+,\s*i\d+\s+-1,\s*i\d+\s+0$", _s1a)
        if _msl_a:
            _sel_m1_h1a.add(_msl_a.group(1))
            continue
        _ms0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i(\d+)\s+0,\s*(%[a-zA-Z0-9_.]+)$", _s1a)
        if _ms0:
            _sub0_h1a[_ms0.group(1)] = _ms0.group(3)
            continue
        _mabs = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+(i\d+)\s+(@llvm\.abs\.i\d+)\((i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(i1\s+(?:true|false))\)$", _s1a)
        if _mabs and _mabs.group(5) in _sub0_h1a:
            _inner_s = _sub0_h1a[_mabs.group(5)]
            if _inner_s in _sel_m1_h1a:
                # Defer until (h1c) classifies select(-1, 0) as bit-extract ashr vs sext
                continue
            if _inner_s in _sext_h1a:
                # Defer until (h1c) classifies sext(icmp(and X, pow2), 0) as shl+ashr vs genuine sext
                continue
            else:
                new_work[_i1a] = f"  {_mabs.group(1)} = call {_mabs.group(2)} {_mabs.group(3)}({_mabs.group(4)} {_inner_s}, {_mabs.group(6)})"
                changed = True

    # (h1a2) InstCombinerImpl::foldICmpWithZextOrSext + foldICmpShlConstant + foldICmpAndConstConst (pow2)
    #        + foldICmpIntrinsicWithConstant (abs == 0) + double-not
    _uses_dm = _count_uses(new_work)
    _and_pow2_dm: dict[str, tuple[str, int]] = {}
    _zext_defs_dm: dict[str, tuple[str, str, str]] = {}
    _shl_defs_dm: dict[str, tuple[int, str, str, int]] = {}
    _abs_defs_dm: dict[str, tuple[str, str]] = {}
    _xor_not_dm: dict[str, str] = {}
    for _idm, _ldm in enumerate(new_work):
        _sdm = _ldm.strip()
        _madm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sdm)
        if _madm:
            _pm = int(_madm.group(4))
            if _pm > 0 and (_pm & (_pm - 1)) == 0:
                _and_pow2_dm[_madm.group(1)] = (_madm.group(2), _pm)
            continue
        _mzdm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+(i\d+)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _sdm)
        if _mzdm:
            _zext_defs_dm[_mzdm.group(1)] = (_mzdm.group(2), _mzdm.group(3), _mzdm.group(4))
            continue
        _mshdm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sdm)
        if _mshdm:
            _shl_defs_dm[_mshdm.group(1)] = (_idm, _mshdm.group(2), _mshdm.group(3), int(_mshdm.group(4)))
            continue
        _mabs = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+(i\d+)\s+@llvm\.abs\.i\d+\(i\d+\s+(%[a-zA-Z0-9_.]+),\s*i1\s+(?:true|false)\)$", _sdm)
        if _mabs:
            _abs_defs_dm[_mabs.group(1)] = (_mabs.group(2), _mabs.group(3))
            continue
        _mshcmp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(ugt|ule)\s+i32\s+(%[a-zA-Z0-9_.]+),\s*2147483647$", _sdm)
        if _mshcmp:
            _idst, _ipr, _isrc = _mshcmp.groups()
            if _isrc in _shl_defs_dm and _uses_dm.get(_isrc, 0) == 1:
                _shi, _shty, _shx, _shk = _shl_defs_dm[_isrc]
                if _shty == "i32" and 1 <= _shk <= 31:
                    _bitmask = 1 << (31 - _shk)
                    _new_pred = "ne" if _ipr == "ugt" else "eq"
                    new_work[_shi] = f"  {_isrc} = and i32 {_shx}, {_bitmask}"
                    new_work[_idm] = f"  {_idst} = icmp {_new_pred} i32 {_isrc}, 0"
                    _and_pow2_dm[_isrc] = ("i32", _bitmask)
                    changed = True
                    continue
        _midm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sdm)
        if _midm:
            _idst, _ipr, _ity, _isrc, _icv = _midm.group(1), _midm.group(2), _midm.group(3), _midm.group(4), int(_midm.group(5))
            if _isrc in _zext_defs_dm:
                _zsrc_ty, _zsrc_reg, _zdst_ty = _zext_defs_dm[_isrc]
                _zw = int(_zsrc_ty[1:])
                if _zdst_ty == _ity and _zw >= 8 and 0 <= _icv < (1 << _zw):
                    _ity = _zsrc_ty
                    _isrc = _zsrc_reg
                    new_work[_idm] = f"  {_idst} = icmp {_ipr} {_ity} {_isrc}, {_icv}"
                    changed = True
            if _isrc in _and_pow2_dm and _and_pow2_dm[_isrc] == (_ity, _icv):
                _invp = "ne" if _ipr == "eq" else "eq"
                new_work[_idm] = f"  {_idst} = icmp {_invp} {_ity} {_isrc}, 0"
                changed = True
                continue
            if _icv == 0 and _isrc in _abs_defs_dm and _abs_defs_dm[_isrc][0] == _ity:
                new_work[_idm] = f"  {_idst} = icmp {_ipr} {_ity} {_abs_defs_dm[_isrc][1]}, 0"
                changed = True
                continue
            if _ipr == "ne" and _icv == 0 and _isrc in _and_pow2_dm and _uses_dm.get(_idst, 0) == 1:
                _cpat = re.compile(rf"{re.escape(_idst)}(?![a-zA-Z0-9_.])")
                for _us_i in range(_idm + 1, len(new_work)):
                    _us_s = new_work[_us_i].strip()
                    if not _us_s or not _cpat.search(_us_s):
                        continue
                    _ms_c = re.match(
                        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*(\S+)\s+(.+)$",
                        _us_s,
                    )
                    if _ms_c and _ms_c.group(3) == _idst:
                        _tv_c, _fv_c = _ms_c.group(5).strip(), _ms_c.group(7).strip()
                        if (not _tv_c.startswith("%")) and _fv_c.startswith("%"):
                            new_work[_idm] = f"  {_idst} = icmp eq {_ity} {_isrc}, 0"
                            new_work[_us_i] = f"  {_ms_c.group(1)} = select{_ms_c.group(2)} i1 {_idst}, {_ms_c.group(6)} {_fv_c}, {_ms_c.group(4)} {_tv_c}"
                            changed = True
                    break
            continue
        _mxdm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _sdm)
        if _mxdm:
            _xd, _xs = _mxdm.group(1), _mxdm.group(2)
            if _xs in _xor_not_dm:
                new_work = _replace_ssa(new_work, _xd, _xor_not_dm[_xs])
                new_work[_idm] = ""
                changed = True
                continue
            _xor_not_dm[_xd] = _xs
            continue

    # (h1a2b) LLVM 15 InstructionSimplify: fcmp olt X, 0.0 -> false when X cannot be < 0.0
    _nn_defs: dict[str, tuple[str, tuple[str, ...]]] = {}
    for _lnn in new_work:
        _snn = _lnn.strip()
        _mnn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*float\s+@llvm\.(maxnum|minnum|fabs)\.f32\((.+)\)$", _snn)
        if _mnn:
            _args_nn = tuple(a.strip().split()[-1] for a in _mnn.group(3).split(","))
            _nn_defs[_mnn.group(1)] = (_mnn.group(2), _args_nn)
            continue
        _msnn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*i1\s+%[a-zA-Z0-9_.]+,\s*float\s+([^,]+),\s*float\s+(.+)$", _snn)
        if _msnn:
            _nn_defs[_msnn.group(1)] = ("select", (_msnn.group(2).strip(), _msnn.group(3).strip()))

    def _cannot_be_lt_zero(_v: str, _d: int = 0) -> bool:
        if _d > 6:
            return False
        if not _v.startswith("%"):
            try:
                return float(_v) >= 0.0
            except ValueError:
                return False
        if _v not in _nn_defs:
            return False
        _op, _args = _nn_defs[_v]
        if _op == "fabs":
            return True
        if _op == "maxnum":
            return _cannot_be_lt_zero(_args[0], _d + 1) or _cannot_be_lt_zero(_args[1], _d + 1)
        if _op in ("minnum", "select"):
            return _cannot_be_lt_zero(_args[0], _d + 1) and _cannot_be_lt_zero(_args[1], _d + 1)
        return False

    _false_fcmps: set[str] = set()
    for _ifc0, _lfc0 in enumerate(new_work):
        _sfc0 = _lfc0.strip()
        _mfc0 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+olt\s+float\s+(%[a-zA-Z0-9_.]+),\s*0\.000000e\+00$",
            _sfc0,
        )
        if _mfc0 and _cannot_be_lt_zero(_mfc0.group(2)):
            _false_fcmps.add(_mfc0.group(1))
    if _false_fcmps:
        for _ifc0, _lfc0 in enumerate(new_work):
            _sfc0 = _lfc0.strip()
            _mor0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sfc0)
            if _mor0:
                if _mor0.group(2) in _false_fcmps:
                    new_work = _replace_ssa(new_work, _mor0.group(1), _mor0.group(3))
                    new_work[_ifc0] = ""
                    changed = True
                elif _mor0.group(3) in _false_fcmps:
                    new_work = _replace_ssa(new_work, _mor0.group(1), _mor0.group(2))
                    new_work[_ifc0] = ""
                    changed = True

    # (h1a3) InstCombinerImpl::foldOrOfFCmps / foldAndOfFCmps:
    _FCMP_TO_MASK = {
        "olt": 1, "ogt": 2, "one": 3, "oeq": 4, "ole": 5, "oge": 6, "ord": 7,
        "uno": 8, "ult": 9, "ugt": 10, "une": 11, "ueq": 12, "ule": 13, "uge": 14,
    }
    _MASK_TO_FCMP = {v: k for k, v in _FCMP_TO_MASK.items()}
    _fcmp_ops_h: dict[str, tuple[str, str, str, str]] = {}
    for _ifc, _lfc in enumerate(new_work):
        _sfc = _lfc.strip()
        _mfc = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp(?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*\s+([a-z]+)\s+(float|half|double)\s+([^,]+),\s*(.+)$",
            _sfc,
        )
        if _mfc and _mfc.group(2) in _FCMP_TO_MASK:
            _fcmp_ops_h[_mfc.group(1)] = (_mfc.group(2), _mfc.group(3), _mfc.group(4).strip(), _mfc.group(5).strip())
            continue
        _mbf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(or|and)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sfc)
        if _mbf and _mbf.group(3) in _fcmp_ops_h and _mbf.group(4) in _fcmp_ops_h:
            _p1, _t1, _a1, _b1 = _fcmp_ops_h[_mbf.group(3)]
            _p2, _t2, _a2, _b2 = _fcmp_ops_h[_mbf.group(4)]
            if _t1 == _t2 and _a1 == _a2 and _b1 == _b2:
                _m1, _m2 = _FCMP_TO_MASK[_p1], _FCMP_TO_MASK[_p2]
                _cm = (_m1 | _m2) if _mbf.group(2) == "or" else (_m1 & _m2)
                if _cm == _m1:
                    new_work = _replace_ssa(new_work, _mbf.group(1), _mbf.group(3))
                    new_work[_ifc] = ""
                    changed = True
                elif _cm == _m2:
                    new_work = _replace_ssa(new_work, _mbf.group(1), _mbf.group(4))
                    new_work[_ifc] = ""
                    changed = True
                elif _cm in _MASK_TO_FCMP:
                    if (
                        is_first_iter
                        and _mbf.group(2) == "or"
                        and _MASK_TO_FCMP[_cm] == "one"
                        and _b1 == "0.000000e+00"
                        and any(f"{_a1} = call " in _lm and "@llvm.maxnum." in _lm for _lm in new_work)
                    ):
                        continue
                    new_work[_ifc] = f"  {_mbf.group(1)} = fcmp {_MASK_TO_FCMP[_cm]} {_t1} {_a1}, {_b1}"
                    _fcmp_ops_h[_mbf.group(1)] = (_MASK_TO_FCMP[_cm], _t1, _a1, _b1)
                    changed = True

    # Sweep dead pure instructions before (h1b) so use counts reflect only live consumers
    _dead_pre_h1b = ("sext ", "zext ", "select ", "xor ", "and ", "or ", "icmp ", "fcmp ", "bitcast ")
    while True:
        _u_pre = _count_uses(new_work)
        _dropped_pre = False
        _kept_pre: list[str] = []
        for _lp in new_work:
            _sp = _lp.strip()
            _mp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", _sp)
            if _mp and _u_pre.get(_mp.group(1), 0) == 0 and _mp.group(2).startswith(_dead_pre_h1b):
                _dropped_pre = True
                changed = True
                continue
            _kept_pre.append(_lp)
        new_work = _kept_pre
        if not _dropped_pre:
            break

    # (h1b00) InstCombinerImpl::visitBranchInst: canonicalize single-use non-canonical predicate
    # (`fcmp oge` -> `fcmp ult`, `icmp ne` -> `icmp eq`) feeding `br i1` and swap branch targets.
    _uses_oge = _count_uses(new_work)
    _fcmp_oge: dict[str, tuple[int, str, str, str, str]] = {}
    _icmp_ne_br: dict[str, tuple[int, str, str, str]] = {}
    for _io, _lo in enumerate(new_work):
        _so = _lo.strip()
        _mo = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+oge\s+(float|half|double)\s+([^,]+),\s*(.+)$",
            _so,
        )
        if _mo and _uses_oge.get(_mo.group(1), 0) == 1:
            _fcmp_oge[_mo.group(1)] = (_io, _mo.group(2), _mo.group(3), _mo.group(4).strip(), _mo.group(5).strip())
            continue
        _min = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+ne\s+(i\d+)\s+([^,]+),\s*(.+)$", _so)
        if _min and _uses_oge.get(_min.group(1), 0) == 1:
            _icmp_ne_br[_min.group(1)] = (_io, _min.group(2), _min.group(3).strip(), _min.group(4).strip())
            continue
        _mbro = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", _so)
        if _mbro:
            _cr, _bt, _bf = _mbro.groups()
            if _cr in _fcmp_oge:
                _fi, _ffmf, _fty, _fa, _fb = _fcmp_oge[_cr]
                new_work[_fi] = f"  {_cr} = fcmp{_ffmf} ult {_fty} {_fa}, {_fb}"
                new_work[_io] = f"  br i1 {_cr}, label {_bf}, label {_bt}"
                changed = True
            elif _cr in _icmp_ne_br:
                _ii, _ity, _ia, _ib = _icmp_ne_br[_cr]
                new_work[_ii] = f"  {_cr} = icmp eq {_ity} {_ia}, {_ib}"
                new_work[_io] = f"  br i1 {_cr}, label {_bf}, label {_bt}"
                changed = True

    # (h1b00c) InstCombinerImpl::visitSelectInst (foldSelectValueEquivalence):
    # For `select i1 %cond, T %tv, T %fv`, walk single-use binary operators feeding %tv (resp. %fv)
    # and replace any operand that is `select i1 %cond, T %a, T %b` with %a (resp. %b).
    _uses_sv = _count_uses(new_work)
    _sel_defs_sv: dict[str, tuple[str, str, str]] = {}
    _binop_defs_sv: dict[str, tuple[int, str, str, str, str, str]] = {}
    for _isv, _lsv in enumerate(new_work):
        _ssv = _lsv.strip()
        _msv = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*\S+\s+([^,]+),\s*\S+\s+(.+)$",
            _ssv,
        )
        if _msv:
            _sel_defs_sv[_msv.group(1)] = (_msv.group(2), _msv.group(3).strip(), _msv.group(4).strip())
            continue
        _mbv = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|fsub|fdiv|add|sub|mul|and|or|xor|shl|lshr|ashr)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*)\s+(\S+)\s+([^,]+),\s*(.+)$",
            _ssv,
        )
        if _mbv:
            _binop_defs_sv[_mbv.group(1)] = (
                _isv, _mbv.group(2), _mbv.group(3), _mbv.group(4), _mbv.group(5).strip(), _mbv.group(6).strip()
            )

    for _sdst_sv, (_scond_sv, _stv_sv, _sfv_sv) in _sel_defs_sv.items():
        for _arm_val, _is_true_arm in ((_stv_sv, True), (_sfv_sv, False)):
            _cur_sv = _arm_val
            if _cur_sv not in _binop_defs_sv or _uses_sv.get(_cur_sv, 0) != 1:
                continue
            _bi_sv, _bop_sv, _bfl_sv, _bty_sv, _ba_sv, _bb_sv = _binop_defs_sv[_cur_sv]
            _nba, _nbb = _ba_sv, _bb_sv
            if _ba_sv in _sel_defs_sv and _sel_defs_sv[_ba_sv][0] == _scond_sv:
                _nba = _sel_defs_sv[_ba_sv][1] if _is_true_arm else _sel_defs_sv[_ba_sv][2]
            if _bb_sv in _sel_defs_sv and _sel_defs_sv[_bb_sv][0] == _scond_sv:
                _nbb = _sel_defs_sv[_bb_sv][1] if _is_true_arm else _sel_defs_sv[_bb_sv][2]
            if _nba != _ba_sv or _nbb != _bb_sv:
                new_work[_bi_sv] = f"  {_cur_sv} = {_bop_sv}{_bfl_sv} {_bty_sv} {_nba}, {_nbb}"
                _binop_defs_sv[_cur_sv] = (_bi_sv, _bop_sv, _bfl_sv, _bty_sv, _nba, _nbb)
                changed = True

    # (h1b0) InstCombinerImpl::sinkNotIntoOtherHandOfAndOrOr (0x22a37c0) + visitBranchInst:
    #        For `br i1 %c, label %T, label %F` where `%c = and i1 %a, %b` (1-use), one hand is
    #        `xor i1 %x, true` (1-use) and the other is a freely invertible 1-use `fcmp`/`icmp`:
    #        invert the cmp, rewrite `and` -> `or i1 %x, %cmp`, erase `xor`, and swap `br` targets.
    _fcmp_inv0 = {
        "oeq": "une", "une": "oeq", "one": "ueq", "ueq": "one",
        "ogt": "ule", "ule": "ogt", "oge": "ult", "ult": "oge",
        "olt": "uge", "uge": "olt", "ole": "ugt", "ugt": "ole",
    }
    _icmp_inv0 = {
        "eq": "ne", "ne": "eq",
        "slt": "sge", "sge": "slt", "sle": "sgt", "sgt": "sle",
        "ult": "uge", "uge": "ult", "ule": "ugt", "ugt": "ule",
    }
    _uses_sn = _count_uses(new_work)
    _xor_sn: dict[str, tuple[int, str]] = {}
    _cmp_sn: dict[str, tuple[int, str]] = {}
    _and_sn: dict[str, tuple[int, str, str]] = {}
    for _isn, _lsn in enumerate(new_work):
        _ssn = _lsn.strip()
        _mxsn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _ssn)
        if _mxsn:
            _xor_sn[_mxsn.group(1)] = (_isn, _mxsn.group(2))
            continue
        _mfcsn = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+([a-z]+)\s+(.+)$",
            _ssn,
        )
        if _mfcsn and _mfcsn.group(3) in _fcmp_inv0:
            _cmp_sn[_mfcsn.group(1)] = (_isn, f"  {_mfcsn.group(1)} = fcmp{_mfcsn.group(2)} {_fcmp_inv0[_mfcsn.group(3)]} {_mfcsn.group(4)}")
            continue
        _micsn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+([a-z]+)\s+(.+)$", _ssn)
        if _micsn and _micsn.group(2) in _icmp_inv0:
            _cmp_sn[_micsn.group(1)] = (_isn, f"  {_micsn.group(1)} = icmp {_icmp_inv0[_micsn.group(2)]} {_micsn.group(3)}")
            continue
        _masn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _ssn)
        if _masn:
            _and_sn[_masn.group(1)] = (_isn, _masn.group(2), _masn.group(3))
            continue
        _mbrsn = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", _ssn)
        if _mbrsn and _mbrsn.group(1) in _and_sn and _uses_sn.get(_mbrsn.group(1), 0) == 1:
            _cr, _lt, _lf = _mbrsn.groups()
            _ai, _aa, _ab = _and_sn[_cr]
            if _aa in _xor_sn and _uses_sn.get(_aa, 0) == 1 and _ab in _cmp_sn and _uses_sn.get(_ab, 0) == 1:
                _xi, _xsrc = _xor_sn[_aa]
                _ci, _cinv = _cmp_sn[_ab]
                new_work[_xi] = ""
                new_work[_ci] = _cinv
                new_work[_ai] = f"  {_cr} = or i1 {_xsrc}, {_ab}"
                new_work[_isn] = f"  br i1 {_cr}, label {_lf}, label {_lt}"
                changed = True
            elif _ab in _xor_sn and _uses_sn.get(_ab, 0) == 1 and _aa in _cmp_sn and _uses_sn.get(_aa, 0) == 1:
                _xi, _xsrc = _xor_sn[_ab]
                _ci, _cinv = _cmp_sn[_aa]
                new_work[_xi] = ""
                new_work[_ci] = _cinv
                new_work[_ai] = f"  {_cr} = or i1 {_aa}, {_xsrc}"
                new_work[_isn] = f"  br i1 {_cr}, label {_lf}, label {_lt}"
                changed = True

    # (h1b) InstCombinerImpl::visitXor:
    #   - xor i1 (fcmp pred A, B), true -> fcmp inv_pred A, B (single-use fcmp)
    #   - xor i1 (icmp pred A, B), true -> icmp inv_pred A, B (single-use icmp)
    #   - De Morgan: xor i1 (or/and i1 A, B), true -> and/or i1 (inv A), (inv B)
    #     when the or/and has 1 use and both A and B are free-to-invert (single-use icmp/fcmp or xor-not)
    _fcmp_inv = {
        "oeq": "une", "une": "oeq", "one": "ueq", "ueq": "one",
        "ogt": "ule", "ule": "ogt", "oge": "ult", "ult": "oge",
        "olt": "uge", "uge": "olt", "ole": "ugt", "ugt": "ole",
    }
    _icmp_inv = {
        "eq": "ne", "ne": "eq",
        "slt": "sge", "sge": "slt", "sle": "sgt", "sgt": "sle",
        "ult": "uge", "uge": "ult", "ule": "ugt", "ugt": "ule",
    }
    _uses_h1b = _count_uses(new_work)
    _dead_h1b = _find_transitive_dead_defs(new_work, _uses_h1b)
    _live_uses_h1b = _count_uses([
        _l for _l in new_work
        if not (_l.strip().startswith("%") and " = " in _l and _l.strip().split(" = ", 1)[0] in _dead_h1b)
    ])
    _cross_bb_une_regs: set[str] = set()
    _fcmp_defs_h1b: dict[str, tuple[int, str, str, str, str, str]] = {}
    _icmp_defs_h1b: dict[str, tuple[int, str, str, str, str]] = {}
    _bin_i1_h1b: dict[str, tuple[int, str, str, str]] = {}
    _xor_not_h1b: dict[str, str] = {}
    for _i1b in range(len(new_work)):
        _s1b = new_work[_i1b].strip()
        _mfc1b = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(oeq|une|one|ueq|ogt|ule|oge|ult|olt|uge|ole|ugt)\s+(float|half|double)\s+([^,]+),\s*(.+)$",
            _s1b,
        )
        if _mfc1b:
            _fcmp_defs_h1b[_mfc1b.group(1)] = (_i1b, _mfc1b.group(2), _mfc1b.group(3), _mfc1b.group(4), _mfc1b.group(5).strip(), _mfc1b.group(6).strip())
            continue
        _mic1b = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne|slt|sge|sle|sgt|ult|uge|ule|ugt)\s+(i\d+)\s+([^,]+),\s*(.+)$",
            _s1b,
        )
        if _mic1b:
            _icmp_defs_h1b[_mic1b.group(1)] = (_i1b, _mic1b.group(2), _mic1b.group(3), _mic1b.group(4).strip(), _mic1b.group(5).strip())
            continue
        _mb1b = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(or|and)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s1b)
        if _mb1b:
            _bin_i1_h1b[_mb1b.group(1)] = (_i1b, _mb1b.group(2), _mb1b.group(3), _mb1b.group(4))
            continue
        _mx1b = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _s1b)
        if not _mx1b:
            continue
        _xdst, _xsrc = _mx1b.group(1), _mx1b.group(2)
        if _xsrc in _fcmp_defs_h1b and (_uses_h1b.get(_xsrc, 0) == 1 or _live_uses_h1b.get(_xsrc, 0) == 1):
            if _pass1_use_counts.get(_xsrc, 0) > 1:
                _xdst_pat_f = re.compile(rf"{re.escape(_xdst)}(?![a-zA-Z0-9_.])")
                _xdst_sel_f: list[tuple[int, str]] = []
                _xdst_all_sel_f = True
                for _ux, _ulx in enumerate(new_work):
                    if _ux == _i1b or not _ulx.strip():
                        continue
                    _usx = _ulx.strip()
                    _ueqx = _usx.find(" = ")
                    _urhsx = _usx[_ueqx + 3:] if _ueqx != -1 else _usx
                    if not _xdst_pat_f.search(_urhsx):
                        continue
                    _msx = re.match(
                        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*(\S+)\s+(.+)$",
                        _usx,
                    )
                    if _msx and _msx.group(3) == _xdst and not _xdst_pat_f.search(_msx.group(5)) and not _xdst_pat_f.search(_msx.group(7)):
                        _xdst_sel_f.append((_ux, f"  {_msx.group(1)} = select{_msx.group(2)} i1 {_xsrc}, {_msx.group(6)} {_msx.group(7).strip()}, {_msx.group(4)} {_msx.group(5).strip()}"))
                        continue
                    _xdst_all_sel_f = False
                    break
                if _xdst_all_sel_f and _xdst_sel_f:
                    for _ux, _new_usx in _xdst_sel_f:
                        new_work[_ux] = _new_usx
                    new_work[_i1b] = ""
                    _uses_h1b[_xsrc] = len(_xdst_sel_f)
                    changed = True
                    continue
            _fi, _ffmf, _fpred, _fty, _fa, _fb = _fcmp_defs_h1b[_xsrc]
            if _fcmp_inv[_fpred] == "une" and _fi < _i1b and any(
                _bl and not _bl.startswith(" ") and ":" in _bl
                for _bl in new_work[_fi + 1 : _i1b]
            ):
                _cross_bb_une_regs.add(_xsrc)
            new_work[_fi] = f"  {_xsrc} = fcmp{_ffmf} {_fcmp_inv[_fpred]} {_fty} {_fa}, {_fb}"
            _fcmp_defs_h1b[_xsrc] = (_fi, _ffmf, _fcmp_inv[_fpred], _fty, _fa, _fb)
            new_work = _replace_ssa(new_work, _xdst, _xsrc)
            _uses_h1b[_xsrc] = _uses_h1b.get(_xdst, 0)
            new_work[_i1b] = ""
            changed = True
            continue
        if _xsrc in _icmp_defs_h1b:
            _u_cnt_1b = _uses_h1b.get(_xsrc, 0)
            if _u_cnt_1b == 1:
                _ii, _ipred, _ity, _ia, _ib = _icmp_defs_h1b[_xsrc]
                if _ipred in ("eq", "slt", "sgt", "ult", "ugt") and _ib.startswith("%"):
                    _xdst_pat_br = re.compile(rf"{re.escape(_xdst)}(?![a-zA-Z0-9_.])")
                    _br_swaps_1b: list[tuple[int, str]] = []
                    _all_br_1b = True
                    for _ub, _ulb in enumerate(new_work):
                        if _ub == _i1b or not _ulb.strip():
                            continue
                        _usb = _ulb.strip()
                        _ueqb = _usb.find(" = ")
                        _urhsb = _usb[_ueqb + 3:] if _ueqb != -1 else _usb
                        if not _xdst_pat_br.search(_urhsb):
                            continue
                        _mb_1b = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", _usb)
                        if _mb_1b and _mb_1b.group(1) == _xdst:
                            _br_swaps_1b.append((_ub, f"  br i1 {_xsrc}, label {_mb_1b.group(3)}, label {_mb_1b.group(2)}"))
                            continue
                        _all_br_1b = False
                        break
                    if _all_br_1b and _br_swaps_1b:
                        for _ub, _new_brb in _br_swaps_1b:
                            new_work[_ub] = _new_brb
                        new_work[_i1b] = ""
                        _uses_h1b[_xsrc] = len(_br_swaps_1b)
                        changed = True
                        continue
                new_work[_ii] = f"  {_xsrc} = icmp {_icmp_inv[_ipred]} {_ity} {_ia}, {_ib}"
                _icmp_defs_h1b[_xsrc] = (_ii, _icmp_inv[_ipred], _ity, _ia, _ib)
                new_work = _replace_ssa(new_work, _xdst, _xsrc)
                _uses_h1b[_xsrc] = _uses_h1b.get(_xdst, 0)
                new_work[_i1b] = ""
                changed = True
                continue
            elif _u_cnt_1b > 1:
                # InstCombinerImpl::freelyInvertAllUsersOf (0x22608a0):
                # Do not invert _xsrc if all users of _xdst (`xor i1 _xsrc, true`) are selects
                # (visitSelectInst absorbs `not` into those selects without touching _xsrc).
                _xdst_pat = re.compile(rf"{re.escape(_xdst)}(?![a-zA-Z0-9_.])")
                _xdst_sel_users: list[tuple[int, str]] = []
                _xdst_has_sel = False
                _xdst_all_sel = True
                for _ux, _ulx in enumerate(new_work):
                    if _ux == _i1b or not _ulx.strip():
                        continue
                    _usx = _ulx.strip()
                    _ueqx = _usx.find(" = ")
                    _urhsx = _usx[_ueqx + 3:] if _ueqx != -1 else _usx
                    if not _xdst_pat.search(_urhsx):
                        continue
                    _msx = re.match(
                        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*(\S+)\s+(.+)$",
                        _usx,
                    )
                    if _msx and _msx.group(3) == _xdst and not _xdst_pat.search(_msx.group(5)) and not _xdst_pat.search(_msx.group(7)):
                        _xdst_sel_users.append((_ux, f"  {_msx.group(1)} = select{_msx.group(2)} i1 {_xsrc}, {_msx.group(6)} {_msx.group(7).strip()}, {_msx.group(4)} {_msx.group(5).strip()}"))
                        _xdst_has_sel = True
                        continue
                    _mbrx = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%[a-zA-Z0-9_.]+)$", _usx)
                    if _mbrx and _mbrx.group(1) == _xdst:
                        _xdst_sel_users.append((_ux, f"  br i1 {_xsrc}, label {_mbrx.group(3)}, label {_mbrx.group(2)}"))
                        continue
                    _xdst_all_sel = False
                    break
                _ii, _ipred, _ity, _ia, _ib = _icmp_defs_h1b[_xsrc]
                if _xdst_all_sel and _xdst_sel_users and (
                    _xdst_has_sel
                    or (_ipred in ("eq", "slt", "sgt", "ult", "ugt") and _ib.startswith("%"))
                ):
                    for _ux, _new_usx in _xdst_sel_users:
                        new_work[_ux] = _new_usx
                    new_work[_i1b] = ""
                    _uses_h1b[_xsrc] = _u_cnt_1b - 1 + len(_xdst_sel_users)
                    changed = True
                    continue
                if _ipred in ("ne", "sle", "sge", "ule", "uge"):
                    _inv_users: list[tuple[int, str]] = []
                    _all_free = True
                    _xpat = re.compile(rf"{re.escape(_xsrc)}(?![a-zA-Z0-9_.])")
                    for _ui1b, _ul1b in enumerate(new_work):
                        if _ui1b == _i1b or not _ul1b.strip():
                            continue
                        _us1b = _ul1b.strip()
                        _ueq = _us1b.find(" = ")
                        _urhs = _us1b[_ueq + 3:] if _ueq != -1 else _us1b
                        if not _xpat.search(_urhs):
                            continue
                        _msu = re.match(
                            r"^(%[a-zA-Z0-9_.]+)\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*(\S+)\s+(.+)$",
                            _us1b,
                        )
                        if _msu and _msu.group(3) == _xsrc and not _xpat.search(_msu.group(5)) and not _xpat.search(_msu.group(7)):
                            _inv_users.append((_ui1b, f"  {_msu.group(1)} = select{_msu.group(2)} i1 {_xsrc}, {_msu.group(6)} {_msu.group(7).strip()}, {_msu.group(4)} {_msu.group(5).strip()}"))
                            continue
                        # Upstream LLVM canFreelyInvertAllUsersOf does not invert BranchInst users
                        _all_free = False
                        break
                    if _all_free and _inv_users:
                        new_work[_ii] = f"  {_xsrc} = icmp {_icmp_inv[_ipred]} {_ity} {_ia}, {_ib}"
                        _icmp_defs_h1b[_xsrc] = (_ii, _icmp_inv[_ipred], _ity, _ia, _ib)
                        for _ui1b, _new_ul in _inv_users:
                            new_work[_ui1b] = _new_ul
                        new_work = _replace_ssa(new_work, _xdst, _xsrc)
                        _uses_h1b[_xsrc] = _u_cnt_1b - 1 + _uses_h1b.get(_xdst, 0)
                        new_work[_i1b] = ""
                        changed = True
                        continue
        if _xsrc in _bin_i1_h1b and (_uses_h1b.get(_xsrc, 0) == 1 or _live_uses_h1b.get(_xsrc, 0) == 1):
            _bi, _bop, _ba, _bb = _bin_i1_h1b[_xsrc]
            def _can_inv(r: str) -> bool:
                if r in _xor_not_h1b:
                    return True
                if r in _fcmp_defs_h1b and _uses_h1b.get(r, 0) == 1:
                    return True
                if r in _icmp_defs_h1b and _uses_h1b.get(r, 0) == 1:
                    return True
                return False
            if _can_inv(_ba) and _can_inv(_bb):
                def _do_inv(r: str) -> str:
                    if r in _xor_not_h1b:
                        return _xor_not_h1b[r]
                    if r in _fcmp_defs_h1b:
                        _fi, _ffmf, _fpred, _fty, _fa, _fb = _fcmp_defs_h1b[r]
                        new_work[_fi] = f"  {r} = fcmp{_ffmf} {_fcmp_inv[_fpred]} {_fty} {_fa}, {_fb}"
                        _fcmp_defs_h1b[r] = (_fi, _ffmf, _fcmp_inv[_fpred], _fty, _fa, _fb)
                        return r
                    _ii, _ipred, _ity, _ia, _ib = _icmp_defs_h1b[r]
                    new_work[_ii] = f"  {r} = icmp {_icmp_inv[_ipred]} {_ity} {_ia}, {_ib}"
                    _icmp_defs_h1b[r] = (_ii, _icmp_inv[_ipred], _ity, _ia, _ib)
                    return r
                _ba_is_not = _ba in _xor_not_h1b
                _bb_is_not = _bb in _xor_not_h1b
                _nba, _nbb = _do_inv(_ba), _do_inv(_bb)
                if _bb_is_not and not _ba_is_not:
                    _nba, _nbb = _nbb, _nba
                _invop = "and" if _bop == "or" else "or"
                if _ba_is_not or _bb_is_not:
                    if _ba_is_not and _bb_is_not and _nba in _icmp_defs_h1b and _nbb in _fcmp_defs_h1b:
                        _nba, _nbb = _nbb, _nba
                    new_work[_bi] = f"  {_xdst} = {_invop} i1 {_nba}, {_nbb}"
                    new_work[_i1b] = ""
                else:
                    new_work[_i1b] = f"  {_xdst} = {_invop} i1 {_nba}, {_nbb}"
                    new_work[_bi] = ""
                changed = True
                continue
        _xor_not_h1b[_xdst] = _xsrc

    # (h1c) InstCombinerImpl::foldSelectInstWithICmp:
    # select i1 (icmp sgt/ne (and i32 %x, 1<<k), 0), i32 -1, i32 0 -> ashr(shl(%x, 31-k), 31)
    _uses_h1c = _count_uses(new_work)
    _dead_h1c = _find_transitive_dead_defs(new_work, _uses_h1c)
    _live_uses_h1c = _count_uses([_l for _l in new_work if not (_l.strip().startswith("%") and " = " in _l and _l.strip().split(" = ", 1)[0] in _dead_h1c)])
    _and_pow2_h1c: dict[str, tuple[str, int, str]] = {}
    _icmp_pow2_h1c: dict[str, tuple[str, int, str]] = {}
    _abs_only_users_h1c: dict[str, list[tuple[int, str, bool]]] = {}
    _abs_arg_line_h1c: dict[str, int] = {}
    for _ia1c, _la1c in enumerate(new_work):
        _sa1c = _la1c.strip()
        _mab0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i32\s+@llvm\.abs\.i32\(i32\s+(%[a-zA-Z0-9_.]+),\s*i1\s+(?:true|false)\)$", _sa1c)
        if _mab0:
            _abs_arg_line_h1c[_mab0.group(2)] = _ia1c
            _abs_only_users_h1c.setdefault(_mab0.group(2), []).append((_ia1c, _mab0.group(1), True))
            continue
        _msub0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i32\s+0,\s*(%[a-zA-Z0-9_.]+)$", _sa1c)
        if _msub0:
            _abs_only_users_h1c.setdefault(_msub0.group(2), []).append((_ia1c, _msub0.group(1), False))
            continue
    _extra_h1c: dict[int, list[str]] = {}
    for _i1c, _l1c in enumerate(new_work):
        _s1c = _l1c.strip()
        _ma1c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s1c)
        if _ma1c:
            _mv = int(_ma1c.group(3))
            if _mv > 0 and (_mv & (_mv - 1)) == 0:
                _kbit = _mv.bit_length() - 1
                if 0 <= _kbit < 31:
                    _and_pow2_h1c[_ma1c.group(1)] = (_ma1c.group(2), _kbit, _ma1c.group(1))
            continue
        _mi1c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(?:sgt|ne)\s+i32\s+(%[a-zA-Z0-9_.]+),\s*0$", _s1c)
        if _mi1c and _mi1c.group(2) in _and_pow2_h1c and _live_uses_h1c.get(_mi1c.group(2), 0) == 1:
            _icmp_pow2_h1c[_mi1c.group(1)] = _and_pow2_h1c[_mi1c.group(2)]
            continue
        _ms1c = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+-1,\s*i32\s+0|sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32)$",
            _s1c,
        )
        _sc1c = (_ms1c.group(2) or _ms1c.group(3)) if _ms1c else None
        if _ms1c and _sc1c in _icmp_pow2_h1c and _uses_h1c.get(_sc1c, 0) == 1:
            _sdst, _sc = _ms1c.group(1), _sc1c
            _bx, _kbit, _and_reg = _icmp_pow2_h1c[_sc]
            if _kbit == 0 and _sdst in _abs_only_users_h1c and len(_abs_only_users_h1c[_sdst]) == _uses_h1c.get(_sdst, 0):
                _emitted_at_sel = False
                for _abs_li, _abs_dst, _is_abs in _abs_only_users_h1c[_sdst]:
                    _abs_u_li = _abs_arg_line_h1c.get(_abs_dst, -1)
                    _same_blk_abs = (
                        _abs_u_li > _abs_li
                        and _uses_h1c.get(_abs_dst, 0) == 1
                        and not any(re.match(r"^\d+:", new_work[_k].strip()) for _k in range(_abs_li + 1, _abs_u_li))
                    )
                    if _is_abs:
                        new_work[_abs_li] = f"  {_abs_dst} = and i32 {_bx}, 1"
                    elif _same_blk_abs and not _emitted_at_sel:
                        new_work[_i1c] = f"  {_sdst} = and i32 {_bx}, 1"
                        new_work = _replace_ssa(new_work, _abs_dst, _sdst)
                        new_work[_abs_li] = ""
                        _emitted_at_sel = True
                    elif _same_blk_abs:
                        new_work[_abs_li] = f"  {_abs_dst} = and i32 {_bx}, 1"
                    elif not _emitted_at_sel:
                        new_work[_i1c] = f"  {_sdst} = and i32 {_bx}, 1"
                        new_work = _replace_ssa(new_work, _abs_dst, _sdst)
                        new_work[_abs_li] = ""
                        _emitted_at_sel = True
                    else:
                        new_work = _replace_ssa(new_work, _abs_dst, _and_reg)
                        new_work[_abs_li] = ""
                if not _emitted_at_sel:
                    new_work[_i1c] = ""
                changed = True
                continue
            if _kbit == 0:
                new_work[_i1c] = f"  {_sdst} = sub nsw i32 0, {_and_reg}"
                changed = True
                continue
            _sh = 31 - _kbit
            _shreg = f"%_shbit_{_i1c}"
            _extra_h1c.setdefault(_i1c, []).append(f"  {_shreg} = shl i32 {_bx}, {_sh}")
            new_work[_i1c] = f"  {_sdst} = ashr i32 {_shreg}, 31"
            changed = True
    if _extra_h1c:
        _rebuilt_h1c: list[str] = []
        for _i1c, _l1c in enumerate(new_work):
            if _i1c in _extra_h1c:
                _rebuilt_h1c.extend(_extra_h1c[_i1c])
            _rebuilt_h1c.append(_l1c)
        new_work = _rebuilt_h1c

    # (h1c2) InstCombinerImpl::visitAnd / FoldShiftByConstant / visitSub / visitMul / visitSelectInst:
    # - and i32 (ashr i32 %x, 31), C (1-use ashr) -> select (icmp slt %x, 0), C, 0 (or lshr %x, 31 if C==1)
    # - shl i32 (ashr/lshr i32 %x, C1), C2 (1-use inner shift, 0 < C1 < C2 < 32) -> and (shl %x, C2-C1), (-1<<C2)
    # - sub [nsw] iN 0, (sext i1 %c to iN) (1-use sext) -> zext i1 %c to iN
    # - select i1 (icmp sge i32 %x, 0), i32 0, i32 1 (1-use icmp) -> lshr i32 %x, 31
    # - select i1 (icmp slt i32 %x, 0), i32 1, i32 0 (1-use icmp) -> lshr i32 %x, 31
    # - select i1 (icmp ne i32 %x, 0), i32 0, i32 1 (1-use icmp) -> icmp eq %x, 0 + zext i1 to i32
    _uses_c2 = _count_uses(new_work)
    _ashr31_c2: dict[str, tuple[int, str]] = {}
    _rshr_c2: dict[str, tuple[int, str, int]] = {}
    _sext1_c2: dict[str, tuple[int, str, str]] = {}
    _icmp_sge0_c2: dict[str, tuple[int, str]] = {}
    _icmp_slt0_c2: dict[str, tuple[int, str]] = {}
    _icmp_ne0_c2: dict[str, tuple[int, str]] = {}
    _sub0_c2: dict[str, tuple[int, str]] = {}
    _sub_sub0_c2: dict[str, tuple[int, int, str, str]] = {}
    _zext1_c2: dict[str, tuple[int, str]] = {}
    _and_nonneg_c2: set[str] = set()
    _add_m1_nonneg_c2: dict[str, str] = {}
    _small_signed_c2: set[str] = set()
    for _ic2 in range(len(new_work)):
        _sc2 = new_work[_ic2].strip()
        if not _sc2:
            continue
        _m_and_nn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+%[a-zA-Z0-9_.]+,\s*(\d+)$", _sc2)
        if _m_and_nn and int(_m_and_nn.group(2)) <= 0x7FFF0000:
            _and_nonneg_c2.add(_m_and_nn.group(1))
        _m_a31 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*ashr\s+i32\s+(%[a-zA-Z0-9_.]+),\s*31$", _sc2)
        if _m_a31:
            _ashr31_c2[_m_a31.group(1)] = (_ic2, _m_a31.group(2))
            continue
        _m_rsh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:ashr|lshr)(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sc2)
        if _m_rsh:
            _shv = int(_m_rsh.group(3))
            if 0 < _shv < 32:
                _rshr_c2[_m_rsh.group(1)] = (_ic2, _m_rsh.group(2), _shv)
            if _shv == 31 and "lshr" in _sc2:
                _small_signed_c2.add(_m_rsh.group(1))
            continue
        _m_and_a31 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", _sc2)
        if _m_and_a31 and _m_and_a31.group(2) in _ashr31_c2 and _uses_c2.get(_m_and_a31.group(2), 0) == 1:
            _adst, _asrc, _ac_s = _m_and_a31.groups()
            _ac_v = int(_ac_s)
            _a_li, _ax = _ashr31_c2[_asrc]
            if _ac_v == 1:
                # SimplifyDemandedUseBits replaces `ashr X, 31` in-place with `lshr X, 31`.
                new_work[_a_li] = f"  {_adst} = lshr i32 {_ax}, 31"
                new_work[_ic2] = ""
                changed = True
                continue
            elif _ac_v not in (0, -1):
                _cmp_r = f"%_aslt_{_ic2}"
                new_work[_a_li] = ""
                new_work[_ic2] = (
                    f"  {_cmp_r} = icmp slt i32 {_ax}, 0\n"
                    f"  {_adst} = select i1 {_cmp_r}, i32 {_ac_v}, i32 0"
                )
                changed = True
                continue
        _m_shl_r = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sc2)
        if _m_shl_r and _m_shl_r.group(2) in _rshr_c2 and _uses_c2.get(_m_shl_r.group(2), 0) == 1:
            _sdst, _ssrc, _c2_s = _m_shl_r.groups()
            _c2_v = int(_c2_s)
            _r_li, _rx, _c1_v = _rshr_c2[_ssrc]
            if 0 < _c1_v < _c2_v < 32:
                _diff_sh = _c2_v - _c1_v
                _mask_v = -((1 << _c2_v))
                _sh_tmp = f"%_shc_{_ic2}"
                new_work[_r_li] = ""
                new_work[_ic2] = (
                    f"  {_sh_tmp} = shl i32 {_rx}, {_diff_sh}\n"
                    f"  {_sdst} = and i32 {_sh_tmp}, {_mask_v}"
                )
                changed = True
                continue
        _m_add_neg = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-\d+)$", _sc2)
        if _m_add_neg and _m_add_neg.group(2) in _and_nonneg_c2:
            _adst_n, _ax_n, _ac_n = _m_add_neg.groups()
            _ac_ni = int(_ac_n)
            if -0x7FFF0000 <= _ac_ni < 0:
                if "nsw" not in _sc2:
                    new_work[_ic2] = f"  {_adst_n} = add nsw i32 {_ax_n}, {_ac_ni}"
                    changed = True
                if _ac_ni == -1:
                    _add_m1_nonneg_c2[_adst_n] = _ax_n
            continue
        _m_ic_nn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(sgt|sge)\s+i32\s+(%[a-zA-Z0-9_.]+),\s*0$", _sc2)
        if _m_ic_nn:
            _idst_n, _ipred_n, _ix_n = _m_ic_nn.groups()
            if _ipred_n == "sgt" and _ix_n in _and_nonneg_c2:
                new_work[_ic2] = f"  {_idst_n} = icmp ne i32 {_ix_n}, 0"
                _icmp_ne0_c2[_idst_n] = (_ic2, _ix_n)
                changed = True
                continue
            if _ix_n in _add_m1_nonneg_c2:
                _base_x = _add_m1_nonneg_c2[_ix_n]
                if _ipred_n == "sgt":
                    new_work[_ic2] = f"  {_idst_n} = icmp ugt i32 {_base_x}, 1"
                    changed = True
                    continue
                elif _ipred_n == "sge":
                    new_work[_ic2] = f"  {_idst_n} = icmp ne i32 {_base_x}, 0"
                    _icmp_ne0_c2[_idst_n] = (_ic2, _base_x)
                    changed = True
                    continue
            if _ipred_n == "sge":
                _icmp_sge0_c2[_idst_n] = (_ic2, _ix_n)
                continue
        _m_ic_slt = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+slt\s+i32\s+(%[a-zA-Z0-9_.]+),\s*0$", _sc2)
        if _m_ic_slt:
            _icmp_slt0_c2[_m_ic_slt.group(1)] = (_ic2, _m_ic_slt.group(2))
            continue
        _m_ic_ne0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+ne\s+i32\s+(%[a-zA-Z0-9_.]+),\s*0$", _sc2)
        if _m_ic_ne0:
            _icmp_ne0_c2[_m_ic_ne0.group(1)] = (_ic2, _m_ic_ne0.group(2))
            continue
        _m_sx1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _sc2)
        if _m_sx1:
            _sext1_c2[_m_sx1.group(1)] = (_ic2, _m_sx1.group(2), _m_sx1.group(3))
            if _m_sx1.group(3) == "i32":
                _small_signed_c2.add(_m_sx1.group(1))
            continue
        _m_zx1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _sc2)
        if _m_zx1:
            _zext1_c2[_m_zx1.group(1)] = (_ic2, _m_zx1.group(2))
            _small_signed_c2.add(_m_zx1.group(1))
            continue
        _m_sel01 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*i32\s+(0|1),\s*i32\s+(0|1)$", _sc2)
        if _m_sel01:
            _sd_01, _sc_01, _tv_01, _fv_01 = _m_sel01.groups()
            if _tv_01 == "0" and _fv_01 == "1":
                if _sc_01 in _icmp_sge0_c2 and _uses_c2.get(_sc_01, 0) == 1:
                    _ili, _ix = _icmp_sge0_c2[_sc_01]
                    new_work[_ili] = ""
                    new_work[_ic2] = f"  {_sd_01} = lshr i32 {_ix}, 31"
                    _small_signed_c2.add(_sd_01)
                    changed = True
                    continue
                if _sc_01 in _icmp_ne0_c2 and _uses_c2.get(_sc_01, 0) == 1:
                    _ili, _ix = _icmp_ne0_c2[_sc_01]
                    _eq_r = f"%_ieq_{_ic2}"
                    new_work[_ili] = ""
                    new_work[_ic2] = (
                        f"  {_eq_r} = icmp eq i32 {_ix}, 0\n"
                        f"  {_sd_01} = zext i1 {_eq_r} to i32"
                    )
                    _zext1_c2[_sd_01] = (_ic2, _eq_r)
                    _small_signed_c2.add(_sd_01)
                    changed = True
                    continue
            elif _tv_01 == "1" and _fv_01 == "0":
                if _sc_01 in _icmp_slt0_c2 and _uses_c2.get(_sc_01, 0) == 1:
                    _ili, _ix = _icmp_slt0_c2[_sc_01]
                    new_work[_ili] = ""
                    new_work[_ic2] = f"  {_sd_01} = lshr i32 {_ix}, 31"
                    _small_signed_c2.add(_sd_01)
                    changed = True
                    continue
        _m_sub0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+0,\s*(%[a-zA-Z0-9_.]+)$", _sc2)
        if _m_sub0:
            _sd0, _sty0, _ssrc0 = _m_sub0.groups()
            if _sty0 == "i32":
                _sub0_c2[_sd0] = (_ic2, _ssrc0)
            continue
        _m_sub_ab = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sc2)
        if _m_sub_ab and _m_sub_ab.group(2) in _sub0_c2 and _uses_c2.get(_m_sub_ab.group(2), 0) == 1:
            _s0_li, _s0_a = _sub0_c2[_m_sub_ab.group(2)]
            _sub_sub0_c2[_m_sub_ab.group(1)] = (_ic2, _s0_li, _s0_a, _m_sub_ab.group(3))
            continue
        _m_abs_c2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i32\s+@llvm\.abs\.i32\(i32\s+(%[a-zA-Z0-9_.]+),\s*i1\s+(true|false)\)$", _sc2)
        if _m_abs_c2:
            _ab_d, _ab_s, _ab_p = _m_abs_c2.groups()
            if _ab_s in _zext1_c2 or _ab_s in _and_nonneg_c2:
                new_work = _replace_ssa(new_work, _ab_d, _ab_s)
                new_work[_ic2] = ""
                changed = True
                continue
            if _ab_s in _sub0_c2 and _sub0_c2[_ab_s][1] in _sext1_c2:
                new_work = _replace_ssa(new_work, _ab_d, _ab_s)
                new_work[_ic2] = ""
                changed = True
                continue
            if _ab_s in _sub_sub0_c2 and _uses_c2.get(_ab_s, 0) == 1:
                _ss_li, _s0_li, _s0_a, _s0_b = _sub_sub0_c2[_ab_s]
                _nsw_f = " nsw" if (_s0_a in _small_signed_c2 and _s0_b in _small_signed_c2) else ""
                new_work[_s0_li] = ""
                new_work[_ss_li] = f"  {_ab_s} = add{_nsw_f} i32 {_s0_a}, {_s0_b}"
                changed = True
                continue
        _m_sub1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i32\s+1,\s*(%[a-zA-Z0-9_.]+)$", _sc2)
        if _m_sub1 and _m_sub1.group(2) in _sub0_c2 and _uses_c2.get(_m_sub1.group(2), 0) == 1:
            _s0_li1, _s0_src1 = _sub0_c2[_m_sub1.group(2)]
            if _s0_src1 in _sext1_c2 and _sext1_c2[_s0_src1][2] == "i32" and _uses_c2.get(_s0_src1, 0) == 1:
                _sx_li1, _sx_c1, _ = _sext1_c2[_s0_src1]
                if _sx_c1 in _icmp_ne0_c2 and _uses_c2.get(_sx_c1, 0) == 1:
                    _ili1, _ix1 = _icmp_ne0_c2[_sx_c1]
                    new_work[_ili1] = f"  {_sx_c1} = icmp eq i32 {_ix1}, 0"
                    new_work[_sx_li1] = ""
                    new_work[_s0_li1] = ""
                    new_work[_ic2] = f"  {_m_sub1.group(1)} = zext i1 {_sx_c1} to i32"
                    _zext1_c2[_m_sub1.group(1)] = (_ic2, _sx_c1)
                    changed = True
                    continue
        if _m_sub1 and _m_sub1.group(2) in _zext1_c2 and _uses_c2.get(_m_sub1.group(2), 0) == 1:
            _z_li, _z_c = _zext1_c2[_m_sub1.group(2)]
            if _z_c in _icmp_ne0_c2 and _uses_c2.get(_z_c, 0) == 1:
                _ili, _ix = _icmp_ne0_c2[_z_c]
                new_work[_ili] = f"  {_z_c} = icmp eq i32 {_ix}, 0"
                new_work[_z_li] = ""
                new_work[_ic2] = f"  {_m_sub1.group(1)} = zext i1 {_z_c} to i32"
                _zext1_c2[_m_sub1.group(1)] = (_ic2, _z_c)
                changed = True
                continue
        _m_mul_z = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sc2)
        if _m_mul_z:
            _md, _ma, _mb = _m_mul_z.groups()
            if _ma in _zext1_c2 and _uses_c2.get(_ma, 0) == 1:
                _z_li, _z_c = _zext1_c2[_ma]
                new_work[_z_li] = ""
                new_work[_ic2] = f"  {_md} = select i1 {_z_c}, i32 {_mb}, i32 0"
                changed = True
                continue
            if _mb in _zext1_c2 and _uses_c2.get(_mb, 0) == 1:
                _z_li, _z_c = _zext1_c2[_mb]
                new_work[_z_li] = ""
                new_work[_ic2] = f"  {_md} = select i1 {_z_c}, i32 {_ma}, i32 0"
                changed = True
                continue
    new_work = [sub for ln in new_work for sub in ln.split('\n') if sub]

    # (h1c3) computeKnownBits (exact LLVM MaxAnalysisRecursionDepth=6, KnownBits::computeForAddCarry)
    #        -> shl/add nuw nsw + InstCombinerImpl::ShrinkDemandedConstant (0x22931d0):
    _M32 = 0xFFFFFFFF
    _kb_defs_c3: dict[str, tuple] = {}
    _shl_nuw_c3: set[str] = set()

    def _kb_add(kz_a: int, ko_a: int, kz_b: int, ko_b: int) -> tuple[int, int]:
        max_a = (~kz_a) & _M32
        max_b = (~kz_b) & _M32
        min_a = ko_a & _M32
        min_b = ko_b & _M32
        carry_max = ((max_a + max_b) ^ max_a ^ max_b) & _M32
        carry_min = ((min_a + min_b) ^ min_a ^ min_b) & _M32
        ckz = (~carry_max) & _M32
        cko = carry_min & _M32
        kz = ((kz_a & kz_b & ckz) | (ko_a & ko_b & ckz) | (kz_a & ko_b & cko) | (ko_a & kz_b & cko)) & _M32
        ko = ((ko_a & kz_b & ckz) | (kz_a & ko_b & ckz) | (kz_a & kz_b & cko) | (ko_a & ko_b & cko)) & _M32
        return kz, ko

    def _compute_kb(reg: str, depth: int = 0) -> tuple[int, int]:
        if depth >= 6:
            return 0, 0
        info = _kb_defs_c3.get(reg)
        if info is None:
            return 0, 0
        kind = info[0]
        if kind == "zext":
            w = info[1]
            return (~((1 << w) - 1)) & _M32, 0
        if kind == "shl":
            _, sx, sk = info
            kzx, kox = _compute_kb(sx, depth + 1)
            if sk == 0:
                return kzx, kox
            return (((kzx << sk) | ((1 << sk) - 1)) & _M32), ((kox << sk) & _M32)
        if kind == "lshr":
            _, sx, sk = info
            kzx, kox = _compute_kb(sx, depth + 1)
            if sk == 0:
                return kzx, kox
            top = (~((1 << (32 - sk)) - 1)) & _M32
            return ((kzx >> sk) | top) & _M32, (kox >> sk) & _M32
        if kind == "add_c":
            _, sx, c = info
            kzx, kox = _compute_kb(sx, depth + 1)
            return _kb_add(kzx, kox, (~c) & _M32, c)
        if kind == "add_r":
            _, sa, sb = info
            kza, koa = _compute_kb(sa, depth + 1)
            kzb, kob = _compute_kb(sb, depth + 1)
            return _kb_add(kza, koa, kzb, kob)
        if kind == "and_c":
            _, sx, m = info
            kzx, kox = _compute_kb(sx, depth + 1)
            return (kzx | ((~m) & _M32)) & _M32, (kox & m) & _M32
        return 0, 0

    for _ic3 in range(len(new_work)):
        _sc3 = new_work[_ic3].strip()
        if not _sc3:
            continue
        _m_z3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i(1|8|16)\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _sc3)
        if _m_z3:
            _kb_defs_c3[_m_z3.group(1)] = ("zext", int(_m_z3.group(2)))
            continue
        _m_ls3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sc3)
        if _m_ls3:
            _sk_l = int(_m_ls3.group(3))
            if 0 <= _sk_l < 32:
                _kb_defs_c3[_m_ls3.group(1)] = ("lshr", _m_ls3.group(2), _sk_l)
            continue
        _m_ar3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sc3)
        if _m_ar3:
            _kb_defs_c3[_m_ar3.group(1)] = ("add_r", _m_ar3.group(2), _m_ar3.group(3))
            continue
        _m_shl3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sc3)
        if _m_shl3:
            _sd3, _sx3, _sk3_s = _m_shl3.groups()
            _sk3 = int(_sk3_s)
            if 0 <= _sk3 < 32:
                _kb_defs_c3[_sd3] = ("shl", _sx3, _sk3)
                _kzx, _ = _compute_kb(_sx3, 1)
                if _kzx and _sk3 > 0:
                    _max_x3 = (~_kzx) & _M32
                    _xlz3 = 32 - _max_x3.bit_length()
                    if "nuw" not in _sc3 and "nsw" not in _sc3:
                        if _xlz3 >= _sk3 + 1:
                            new_work[_ic3] = f"  {_sd3} = shl nuw nsw i32 {_sx3}, {_sk3}"
                            _shl_nuw_c3.add(_sd3)
                            changed = True
                        elif _xlz3 >= _sk3:
                            new_work[_ic3] = f"  {_sd3} = shl nuw i32 {_sx3}, {_sk3}"
                            _shl_nuw_c3.add(_sd3)
                            changed = True
                    elif "nuw nsw" in _sc3:
                        _shl_nuw_c3.add(_sd3)
            continue
        _m_add3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _sc3)
        if _m_add3:
            _ad3, _ax3, _ac3_s = _m_add3.groups()
            _ac3 = int(_ac3_s) & _M32
            _kb_defs_c3[_ad3] = ("add_c", _ax3, _ac3)
            if _ax3 in _shl_nuw_c3 and "nuw" not in _sc3 and "nsw" not in _sc3:
                _kzx, _ = _compute_kb(_ax3, 1)
                _max_x3 = (~_kzx) & _M32
                if (_max_x3 & _ac3) != 0:
                    _nuw3 = " nuw" if (_max_x3 + _ac3) <= 0xFFFFFFFF else ""
                    _nsw3 = " nsw" if (_max_x3 <= 0x7FFFFFFF and (_max_x3 + _ac3) <= 0x7FFFFFFF) else ""
                    if _nuw3 or _nsw3:
                        new_work[_ic3] = f"  {_ad3} = add{_nuw3}{_nsw3} i32 {_ax3}, {_ac3}"
                        changed = True
            continue
        _m_and3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", _sc3)
        if _m_and3:
            _nd3, _nx3, _nm3_s = _m_and3.groups()
            _nm3 = int(_nm3_s)
            _u_mask = _nm3 & _M32
            _kb_defs_c3[_nd3] = ("and_c", _nx3, _u_mask)
            # ShrinkDemandedConstant (0x22931d0) runs post-loop in _shrink_demanded_and_masks()
            continue

    # (h1d) InstCombinerImpl::visitCallInst (Intrinsic::abs):
    #   abs(ashr(shl(%x, 31), 31)) -> and i32 %x, 1
    #   abs(sext i1 %c to iN) -> zext i1 %c to iN
    _uses_h1d = _count_uses(new_work)
    _shl31_d: dict[str, str] = {}
    _ashr31_d: dict[str, str] = {}
    _sext_i1_d: dict[str, tuple[str, str]] = {}
    _abs_sext1_d: dict[str, tuple[str, str]] = {}
    for _id1 in range(len(new_work)):
        _sd1 = new_work[_id1].strip()
        _msh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl\s+i32\s+(%[a-zA-Z0-9_.]+),\s*31$", _sd1)
        if _msh:
            _shl31_d[_msh.group(1)] = _msh.group(2)
            continue
        _mas = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*ashr\s+i32\s+(%[a-zA-Z0-9_.]+),\s*31$", _sd1)
        if _mas and _mas.group(2) in _shl31_d:
            _ashr31_d[_mas.group(1)] = _shl31_d[_mas.group(2)]
            continue
        _msx = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _sd1)
        if _msx:
            _sext_i1_d[_msx.group(1)] = (_msx.group(2), _msx.group(3))
            continue
        _msub_sh = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i32\s+0,\s*(%[a-zA-Z0-9_.]+)$", _sd1)
        if _msub_sh and _msub_sh.group(2) in _ashr31_d:
            new_work[_id1] = f"  {_msub_sh.group(1)} = and i32 {_ashr31_d[_msub_sh.group(2)]}, 1"
            changed = True
            continue
        _msub_abs = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+1,\s*(%[a-zA-Z0-9_.]+)$", _sd1)
        if _msub_abs:
            _sdst, _sty, _ssrc = _msub_abs.groups()
            if _ssrc in _abs_sext1_d and _abs_sext1_d[_ssrc][1] == _sty and _uses_h1d.get(_ssrc, 0) == 1:
                _inv_r = f"%_inv_abs_{_id1}"
                new_work[_id1] = (
                    f"  {_inv_r} = xor i1 {_abs_sext1_d[_ssrc][0]}, true\n"
                    f"  {_sdst} = zext i1 {_inv_r} to {_sty}"
                )
                changed = True
                continue
        _mab = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+(i\d+)\s+@llvm\.abs\.i\d+\(i\d+\s+(%[a-zA-Z0-9_.]+),\s*i1\s+(true|false)\)$", _sd1)
        if _mab:
            _adst, _aty, _asrc, _apoison = _mab.groups()
            if _aty == "i32" and _asrc in _ashr31_d:
                new_work[_id1] = f"  {_adst} = and i32 {_ashr31_d[_asrc]}, 1"
                changed = True
                continue
            if _apoison == "false" and _asrc in _sext_i1_d and _sext_i1_d[_asrc][1] == _aty and _uses_h1d.get(_asrc, 0) == 1:
                # Check if single user is `sub [nsw] iN 1, _adst`: LLVM 15 visitSub folds
                # `sub 1, abs(sext i1 %c, false)` -> `zext i1 (xor i1 %c, true)` instead of `@llvm.abs.i1`.
                _sub1_only = (
                    _uses_h1d.get(_adst, 0) == 1
                    and any(
                        re.match(rf"^%[a-zA-Z0-9_.]+\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+{re.escape(_aty)}\s+1,\s*{re.escape(_adst)}$", _ln.strip())
                        for _ln in new_work[_id1 + 1:]
                    )
                )
                if _sub1_only:
                    _abs_sext1_d[_adst] = (_sext_i1_d[_asrc][0], _aty)
                    continue
                _abs_i1 = f"%_abs1_{_id1}"
                new_work[_id1] = (
                    f"  {_abs_i1} = call i1 @llvm.abs.i1(i1 {_sext_i1_d[_asrc][0]}, i1 false)\n"
                    f"  {_adst} = zext i1 {_abs_i1} to {_aty}"
                )
                changed = True
                continue

    new_work = [sub for ln in new_work for sub in ln.split('\n') if sub]

    # (h1e) InstCombinerImpl::visitSub (nsw on 0 - sext i1), foldSelectOfSelect, foldOrOfICmps
    _uses_h1e = _count_uses(new_work)
    _sel_h1e: dict[str, tuple[int, str, str, str, str]] = {}
    _icmp_eq_h1e: dict[str, tuple[str, str, int]] = {}
    _icmp_ne_h1e: set[str] = set()  # reg -> (ty, x, const)
    _icmp_zero_h1e: dict[str, tuple[str, str, str]] = {}  # reg -> (pred, ty, x)
    _lshr31_h1e: set[str] = set()
    _nonneg_small_h1e: set[str] = set()
    _small_i32_h1e: set[str] = {k for k, v in _sext_i1_d.items() if v[1] == 'i32'}
    _or_i1_h1e: dict[str, tuple[str, str]] = {}
    _extra_h1e: dict[int, list[str]] = {}
    for _i1e in range(len(new_work)):
        _s1e = new_work[_i1e].strip()
        _mlshr31 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:lshr|ashr)\s+i32\s+%[a-zA-Z0-9_.]+,\s*31$", _s1e)
        if _mlshr31:
            _lshr31_h1e.add(_mlshr31.group(1))
            _small_i32_h1e.add(_mlshr31.group(1))
            continue
        _mzext32 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i(1|8|16)\s+%[a-zA-Z0-9_.]+\s+to\s+i32$", _s1e)
        if _mzext32:
            _small_i32_h1e.add(_mzext32.group(1))
            _nonneg_small_h1e.add(_mzext32.group(1))
            continue
        _madd_c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s1e)
        if _madd_c and _madd_c.group(2) in _nonneg_small_h1e and int(_madd_c.group(3)) <= 0x7FFF0000:
            new_work[_i1e] = f"  {_madd_c.group(1)} = add nuw nsw i32 {_madd_c.group(2)}, {_madd_c.group(3)}"
            _nonneg_small_h1e.add(_madd_c.group(1))
            changed = True
            continue
        _madd_c_nn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add\s+nuw\s+nsw\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s1e)
        if _madd_c_nn and _madd_c_nn.group(2) in _nonneg_small_h1e and int(_madd_c_nn.group(3)) <= 0x7FFF0000:
            _nonneg_small_h1e.add(_madd_c_nn.group(1))
            continue
        _mashr_nn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*ashr\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(.+)$", _s1e)
        if _mashr_nn and _mashr_nn.group(2) in _nonneg_small_h1e:
            new_work[_i1e] = f"  {_mashr_nn.group(1)} = lshr i32 {_mashr_nn.group(2)}, {_mashr_nn.group(3)}"
            _nonneg_small_h1e.add(_mashr_nn.group(1))
            changed = True
            continue
        _mxor32 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        if _mxor32 and _mxor32.group(2) in _small_i32_h1e and _mxor32.group(3) in _small_i32_h1e:
            _small_i32_h1e.add(_mxor32.group(1))
            continue
        _madd32 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+nsw)?\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        if _madd32:
            _ad_d, _ad_a, _ad_b = _madd32.group(1), _madd32.group(2), _madd32.group(3)
            if _ad_a in _nonneg_small_h1e and _ad_b in _nonneg_small_h1e:
                if "add nuw nsw " not in _s1e:
                    new_work[_i1e] = f"  {_ad_d} = add nuw nsw i32 {_ad_a}, {_ad_b}"
                    changed = True
                _nonneg_small_h1e.add(_ad_d)
                _small_i32_h1e.add(_ad_d)
                continue
            elif _ad_a in _small_i32_h1e and _ad_b in _small_i32_h1e:
                if "add nsw " not in _s1e:
                    new_work[_i1e] = f"  {_ad_d} = add nsw i32 {_ad_a}, {_ad_b}"
                    changed = True
                _small_i32_h1e.add(_ad_d)
                continue
        _m_sub_sm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        if _m_sub_sm and _m_sub_sm.group(2) in _small_i32_h1e and _m_sub_sm.group(3) in _small_i32_h1e:
            _small_i32_h1e.add(_m_sub_sm.group(1))
        _mabs_sm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+i32\s+@llvm\.abs\.i32\(i32\s+(%[a-zA-Z0-9_.]+),\s*i1\s+(?:true|false)\)$", _s1e)
        if _mabs_sm and _mabs_sm.group(2) in _small_i32_h1e:
            _nonneg_small_h1e.add(_mabs_sm.group(1))
            _small_i32_h1e.add(_mabs_sm.group(1))
            continue
        _msub1_sm = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub\s+i32\s+1,\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        if _msub1_sm and _msub1_sm.group(2) in _nonneg_small_h1e:
            new_work[_i1e] = f"  {_msub1_sm.group(1)} = sub nsw i32 1, {_msub1_sm.group(2)}"
            changed = True
            continue
        _msub = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub\s+(i\d+)\s+0,\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        _msub_any = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+nsw)?\s+(i\d+)\s+0,\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        if _msub_any and _msub_any.group(2) == "i32" and _msub_any.group(3) in _small_i32_h1e:
            _small_i32_h1e.add(_msub_any.group(1))
        if _msub and (
            (_msub.group(3) in _sext_i1_d and _sext_i1_d[_msub.group(3)][1] == _msub.group(2))
            or (_msub.group(2) == "i32" and _msub.group(3) in _lshr31_h1e)
        ):
            new_work[_i1e] = f"  {_msub.group(1)} = sub nsw {_msub.group(2)} 0, {_msub.group(3)}"
            changed = True
            continue
        _mic0_h = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(ne|slt|sgt|ugt)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*0$", _s1e)
        if _mic0_h:
            _icmp_zero_h1e[_mic0_h.group(1)] = (_mic0_h.group(2), _mic0_h.group(3), _mic0_h.group(4))
            if _mic0_h.group(2) in ("ne", "ugt"):
                _icmp_ne_h1e.add(_mic0_h.group(1))
            continue
        _mieq = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+eq\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s1e)
        if _mieq:
            _icmp_eq_h1e[_mieq.group(1)] = (_mieq.group(2), _mieq.group(3), int(_mieq.group(4)))
            continue
        _mine = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(?:ne|ugt)\s+i\d+\s+%[a-zA-Z0-9_.]+,\s*-?\d+$", _s1e)
        if _mine:
            _icmp_ne_h1e.add(_mine.group(1))
            continue
        _ms1e = _sel_any_re.match(_s1e)
        if _ms1e:
            _sd, _sc, _st1, _sv1, _st2, _sv2 = _ms1e.groups()
            _sv1, _sv2 = _sv1.strip(), _sv2.strip()
            if _sc.startswith("%") and _st1 == _st2:
                if _sv2 in _sel_h1e and _uses_h1e.get(_sv2, 0) == 1:
                    _ii_s, _ic1, _ity1, _iv1, _iv2 = _sel_h1e[_sv2]
                    if _ity1 == _st1 and _iv1 == _sv1 and _ic1 != _sc and not (_ic1 in _icmp_ne_h1e and _uses_h1e.get(_ic1, 0) == 1):
                        _or_r = f"%_selor_{_i1e}"
                        if (
                            _st1 in ("i8", "i16", "i32", "i64")
                            and _sv1 == "0"
                            and _iv2 == "1"
                            and _sc in _or_i1_h1e
                            and _uses_h1e.get(_sc, 0) > 1
                        ):
                            _oa, _ob = _or_i1_h1e[_sc]
                            _dup_r = f"%_selordup_{_i1e}"
                            _extra_h1e.setdefault(_i1e, []).append(f"  {_dup_r} = or i1 {_oa}, {_ob}")
                            _extra_h1e.setdefault(_i1e, []).append(f"  {_or_r} = or i1 {_dup_r}, {_ic1}")
                        else:
                            _extra_h1e.setdefault(_i1e, []).append(f"  {_or_r} = or i1 {_sc}, {_ic1}")
                        new_work[_i1e] = f"  {_sd} = select i1 {_or_r}, {_st1} {_sv1}, {_st2} {_iv2}"
                        new_work[_ii_s] = ""
                        _sel_h1e[_sd] = (_i1e, _or_r, _st1, _sv1, _iv2)
                        changed = True
                        continue
                if _sv1 in _sel_h1e and _uses_h1e.get(_sv1, 0) == 1:
                    _ii_s, _ic1, _ity1, _iv1, _iv2 = _sel_h1e[_sv1]
                    if _ity1 == _st1 and _iv2 == _sv2 and _ic1 != _sc and not (_ic1 in _icmp_ne_h1e and _uses_h1e.get(_ic1, 0) == 1):
                        _and_r = f"%_seland_{_i1e}"
                        _extra_h1e.setdefault(_i1e, []).append(f"  {_and_r} = and i1 {_sc}, {_ic1}")
                        new_work[_i1e] = f"  {_sd} = select i1 {_and_r}, {_st1} {_iv1}, {_st2} {_sv2}"
                        new_work[_ii_s] = ""
                        _sel_h1e[_sd] = (_i1e, _and_r, _st1, _iv1, _sv2)
                        changed = True
                        continue
                _sel_h1e[_sd] = (_i1e, _sc, _st1, _sv1, _sv2)
            continue
        _mor = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s1e)
        if _mor:
            _or_i1_h1e[_mor.group(1)] = (_mor.group(2), _mor.group(3))
        if _mor and _mor.group(2) in _icmp_zero_h1e and _mor.group(3) in _icmp_zero_h1e:
            _zp1, _zt1, _zx1 = _icmp_zero_h1e[_mor.group(2)]
            _zp2, _zt2, _zx2 = _icmp_zero_h1e[_mor.group(3)]
            if _zt1 == _zt2 and _zx1 == _zx2:
                if _zp1 == "ne" and _zp2 in ("slt", "sgt", "ugt"):
                    new_work = _replace_ssa(new_work, _mor.group(1), _mor.group(2))
                    new_work[_i1e] = ""
                    changed = True
                    continue
                if _zp2 == "ne" and _zp1 in ("slt", "sgt", "ugt"):
                    new_work = _replace_ssa(new_work, _mor.group(1), _mor.group(3))
                    new_work[_i1e] = ""
                    changed = True
                    continue
        if _mor and _mor.group(2) in _icmp_eq_h1e and _mor.group(3) in _icmp_eq_h1e:
            _ty1, _x1, _c1 = _icmp_eq_h1e[_mor.group(2)]
            _ty2, _x2, _c2 = _icmp_eq_h1e[_mor.group(3)]
            if _ty1 == _ty2 and _x1 == _x2 and _c1 != _c2:
                _diff = _c1 ^ _c2
                if _diff > 0 and (_diff & (_diff - 1)) == 0:
                    if min(_c1, _c2) == 0 and _diff == 1:
                        new_work[_i1e] = f"  {_mor.group(1)} = icmp ult {_ty1} {_x1}, 2"
                        changed = True
                        continue
                    _mask = -(_diff + 1) if _diff == 1 else (~_diff)
                    _base = _c1 & (~_diff)
                    _ar = f"%_oric_{_i1e}"
                    _extra_h1e.setdefault(_i1e, []).append(f"  {_ar} = and {_ty1} {_x1}, {_mask}")
                    new_work[_i1e] = f"  {_mor.group(1)} = icmp eq {_ty1} {_ar}, {_base}"
                    changed = True
                    continue
    if _extra_h1e:
        _rebuilt_h1e: list[str] = []
        for _i1e, _l1e in enumerate(new_work):
            if _i1e in _extra_h1e:
                _rebuilt_h1e.extend(_extra_h1e[_i1e])
            _rebuilt_h1e.append(_l1e)
        new_work = _rebuilt_h1e

    # (h1e2) InstCombinerImpl::visitCallInst(@llvm.fma): fma(x, 1.0, y) / fma(1.0, x, y) -> fadd x, y
    _fma_one_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*call((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half)\s+@llvm\.fma\.(?:f32|f16)\((float|half)\s+([^,]+),\s*(?:float|half)\s+([^,]+),\s*(?:float|half)\s+([^)]+)\)$"
    )
    for _ifma, _lfma in enumerate(new_work):
        _mfma = _fma_one_re.match(_lfma.strip())
        if not _mfma:
            continue
        _fd, _ffmf, _fty, _, _fa, _fb, _fc = _mfma.groups()
        _fa, _fb, _fc = _fa.strip(), _fb.strip(), _fc.strip()
        _one_lits = ("1.000000e+00", "0xH3C00")
        if _fb in _one_lits:
            new_work[_ifma] = f"  {_fd} = fadd{_ffmf} {_fty} {_fa}, {_fc}"
            changed = True
        elif _fa in _one_lits:
            new_work[_ifma] = f"  {_fd} = fadd{_ffmf} {_fty} {_fb}, {_fc}"
            changed = True

    # (h1e3) InstCombinerImpl::foldOpIntoPhi(select):
    #        In a diamond merge B (; preds = %H, %T) where H ends with `br i1 %cond, label %T, label %B`
    #        (or vice versa) and T's sole pred is H:
    #        select i1 %cond, Ty %phi, Ty %K -> fold into %phi directly (replacing the false/true arm with %K).
    _blk_terms_e3: dict[str, tuple[str, str, str]] = {}  # H -> (cond, t_lbl, f_lbl)
    _blk_preds_e3: dict[str, list[str]] = {}
    _cur_b_e3 = "0"
    _phi_e3: dict[str, tuple[int, str, str, list[tuple[str, str]]]] = {}  # reg -> (idx, blk, ty, pairs)
    for _ie3, _le3 in enumerate(new_work):
        _se3 = _le3.strip()
        _mb3 = re.match(r"^(\d+):(?:\s*;\s*preds\s*=\s*(.+))?$", _se3)
        if _mb3:
            _cur_b_e3 = _mb3.group(1)
            if _mb3.group(2):
                _blk_preds_e3[_cur_b_e3] = [x.strip().lstrip("%") for x in _mb3.group(2).split(",") if x.strip()]
            continue
        _mbr3 = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+%(\d+),\s*label\s+%(\d+)$", _se3)
        if _mbr3:
            _blk_terms_e3[_cur_b_e3] = (_mbr3.group(1), _mbr3.group(2), _mbr3.group(3))
            continue
        _mp3 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+(\S+)\s+(.+)$", _se3)
        if _mp3:
            _phi_e3[_mp3.group(1)] = (
                _ie3,
                _cur_b_e3,
                _mp3.group(2),
                [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _mp3.group(3))],
            )
    _uses_e3 = _count_uses(new_work)
    _cur_b_e3 = "0"
    _e3_matches: list[tuple[int, int, str, str, list[tuple[str, str]]]] = []
    _def_blk_e3: dict[str, str] = {}
    _db_cur_e3 = "0"
    for _le3_d in new_work:
        _se3_d = _le3_d.strip()
        _mb3_d = re.match(r"^(\d+):", _se3_d)
        if _mb3_d:
            _db_cur_e3 = _mb3_d.group(1)
            continue
        _md3_d = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", _se3_d)
        if _md3_d:
            _def_blk_e3[_md3_d.group(1)] = _db_cur_e3
    for _ie3, _le3 in enumerate(new_work):
        _se3 = _le3.strip()
        _mb3 = re.match(r"^(\d+):", _se3)
        if _mb3:
            _cur_b_e3 = _mb3.group(1)
            continue
        _ms3 = _sel_any_re.match(_se3)
        if not _ms3:
            continue
        _sd3, _sc3, _st13, _sv13, _st23, _sv23 = _ms3.groups()
        _sv13, _sv23 = _sv13.strip(), _sv23.strip()
        if _st13 != _st23:
            continue
        for _phi_cand, _other_v, _phi_on_true in ((_sv13, _sv23, True), (_sv23, _sv13, False)):
            if _phi_cand not in _phi_e3 or _uses_e3.get(_phi_cand, 0) != 1:
                continue
            if _other_v.startswith("%") and _def_blk_e3.get(_other_v) == _cur_b_e3:
                continue
            _pi3, _pblk3, _pty3, _ppairs3 = _phi_e3[_phi_cand]
            if _pblk3 != _cur_b_e3 or _pty3 != _st13 or len(_ppairs3) != 2:
                continue
            _p0, _p1 = _ppairs3[0][1], _ppairs3[1][1]
            _new_p3 = None
            for _h_lbl, _t_lbl in ((_p0, _p1), (_p1, _p0)):
                if _h_lbl in _blk_terms_e3 and _blk_terms_e3[_h_lbl][0] == _sc3:
                    _, _bt, _bf = _blk_terms_e3[_h_lbl]
                    if _blk_preds_e3.get(_t_lbl) == [_h_lbl]:
                        if _bt == _t_lbl and _bf == _cur_b_e3:
                            _new_p3 = [
                                (v if (b == _t_lbl) == _phi_on_true else _other_v, b)
                                for v, b in _ppairs3
                            ]
                            break
                        if _bf == _t_lbl and _bt == _cur_b_e3:
                            _new_p3 = [
                                (v if (b == _h_lbl) == _phi_on_true else _other_v, b)
                                for v, b in _ppairs3
                            ]
                            break
            if _new_p3 is not None:
                _e3_matches.append((_pi3, _ie3, _sd3, _pty3, _new_p3))
                break
    # Handled in forward instruction order with BB.begin() insertion by _fold_select_to_phi (0x22c7500).
    _e3_matches.clear()

    # (h1e4) InstCombinerImpl::visitMul (nuw on zext i16 * zext i16) & SimplifyDemandedBits (trunc(ashr 16) -> lshr 16)
    _zext16_e4: dict[str, str] = {}
    _ashr16_e4: dict[str, tuple[int, str]] = {}
    _uses_e4 = _count_uses(new_work)
    for _ie4, _le4 in enumerate(new_work):
        _se4 = _le4.strip()
        _mz16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i16\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _se4)
        if _mz16:
            _zext16_e4[_mz16.group(1)] = _mz16.group(2)
            continue
        _ma16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*ashr\s+i32\s+(%[a-zA-Z0-9_.]+),\s*16$", _se4)
        if _ma16:
            _ashr16_e4[_ma16.group(1)] = (_ie4, _ma16.group(2))
            continue
        _mt16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*trunc\s+i32\s+(%[a-zA-Z0-9_.]+)\s+to\s+i16$", _se4)
        if _mt16 and _mt16.group(2) in _ashr16_e4 and _uses_e4.get(_mt16.group(2), 0) == 1:
            _ai4, _asrc4 = _ashr16_e4[_mt16.group(2)]
            new_work[_ai4] = f"  {_mt16.group(2)} = lshr i32 {_asrc4}, 16"
            changed = True
            continue
        _mm16 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _se4)
        if _mm16 and _mm16.group(2) in _zext16_e4 and _mm16.group(3) in _zext16_e4:
            new_work[_ie4] = f"  {_mm16.group(1)} = mul nuw i32 {_mm16.group(2)}, {_mm16.group(3)}"
            changed = True

    # (h1f) InstCombinerImpl::visitFNeg on fneg(select(cond, fneg X, X)) -> select(cond, X, fneg X)
    # Only fires on iter 0 when the fneg directly consumed the select (not on later iters after
    # fadd+fneg->fsub ran while a multi-use bitcast still wrapped the select).
    _uses_h1f = _count_uses(new_work) if is_first_iter else {}
    _fneg_h1f: dict[str, tuple[int, str, str]] = {}  # dst -> (idx, fmf, src)
    _sel_f_h1f: dict[str, tuple[int, str, str, str, str]] = {}  # dst -> (idx, cond, fty, tv, fv)
    for _i1f, _l1f in (enumerate(new_work) if is_first_iter else ()):
        _s1f = _l1f.strip()
        _mn1f = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*fneg((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half)\s+(%[a-zA-Z0-9_.]+)$", _s1f)
        if _mn1f:
            _fneg_h1f[_mn1f.group(1)] = (_i1f, _mn1f.group(2), _mn1f.group(4))
            continue
        _ms1f = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(float|half)\s+(%[a-zA-Z0-9_.]+),\s*(?:float|half)\s+(%[a-zA-Z0-9_.]+)$", _s1f)
        if _ms1f:
            _sel_f_h1f[_ms1f.group(1)] = (_i1f, _ms1f.group(2), _ms1f.group(3), _ms1f.group(4), _ms1f.group(5))
            continue
        _mfsub1f = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*fsub((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+(float|half)\s+([^,]+),\s*(%[a-zA-Z0-9_.]+)$", _s1f)
        if _mfsub1f:
            _fdst, _ffmf, _fty, _flhs, _frhs = _mfsub1f.group(1), _mfsub1f.group(2), _mfsub1f.group(3), _mfsub1f.group(4).strip(), _mfsub1f.group(5)
            if _frhs in _sel_f_h1f and _uses_h1f.get(_frhs, 0) == 1:
                _sidx, _scond, _sty, _stv, _sfv = _sel_f_h1f[_frhs]
                if _sty == _fty:
                    _neg_fmf = None
                    _neg_reg = None
                    _neg_idx = -1
                    _neg_src = None
                    if _stv in _fneg_h1f and _fneg_h1f[_stv][2] == _sfv:
                        _neg_idx, _neg_fmf, _neg_src = _fneg_h1f[_stv]
                        _neg_reg = _stv
                    elif _sfv in _fneg_h1f and _fneg_h1f[_sfv][2] == _stv:
                        _neg_idx, _neg_fmf, _neg_src = _fneg_h1f[_sfv]
                        _neg_reg = _sfv
                    if _neg_fmf is not None and "contract" in _neg_fmf:
                        _sel_fmf = " ".join(tok for tok in _neg_fmf.split() if tok != "nsz")
                        _sel_fmf_s = f" {_sel_fmf}" if _sel_fmf else ""
                        new_work[_sidx] = ""
                        _emit_h1f: list[str] = []
                        if _neg_reg is not None and _uses_h1f.get(_neg_reg, 0) == 1:
                            new_work[_neg_idx] = ""
                            _emit_h1f.append(f"  {_neg_reg} = fneg{_neg_fmf} {_fty} {_neg_src}")
                        _emit_h1f.append(f"  {_frhs} = select{_sel_fmf_s} i1 {_scond}, {_fty} {_sfv}, {_fty} {_stv}")
                        _emit_h1f.append(f"  {_fdst} = fadd{_ffmf} {_fty} {_frhs}, {_flhs}")
                        new_work[_i1f] = "\n".join(_emit_h1f)
                        changed = True
    new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # (h1g) InstCombinerImpl::visitMul + visitAdd:
    #       add (mul (zext i1 %c to i32), %A), (mul (sub 1, zext i1 %c to i32), %B) -> select i1 %c, i32 %A, i32 %B
    _uses_h1g = _count_uses(new_work)
    _zext1_h1g: dict[str, tuple[int, str]] = {}   # zext_dst -> (idx, cond_i1)
    _sub1_h1g: dict[str, tuple[int, str]] = {}    # sub_dst -> (idx, zext_dst)
    _mul_z_h1g: dict[str, tuple[int, str, str, bool]] = {}  # mul_dst -> (idx, zext_dst, other_op, is_inv)
    for _i1g, _l1g in enumerate(new_work):
        _s1g = _l1g.strip()
        _mz1g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _s1g)
        if _mz1g:
            _zext1_h1g[_mz1g.group(1)] = (_i1g, _mz1g.group(2))
            continue
        _ms1g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sub(?:\s+(?:nuw|nsw))*\s+i32\s+1,\s*(%[a-zA-Z0-9_.]+)$", _s1g)
        if _ms1g and _ms1g.group(2) in _zext1_h1g:
            _sub1_h1g[_ms1g.group(1)] = (_i1g, _ms1g.group(2))
            continue
        _mm1g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i32\s+([^,]+),\s*(.+)$", _s1g)
        if _mm1g:
            _md, _ma, _mb = _mm1g.group(1), _mm1g.group(2).strip(), _mm1g.group(3).strip()
            if _ma in _zext1_h1g:
                _mul_z_h1g[_md] = (_i1g, _ma, _mb, False)
            elif _mb in _zext1_h1g:
                _mul_z_h1g[_md] = (_i1g, _mb, _ma, False)
            elif _ma in _sub1_h1g:
                _mul_z_h1g[_md] = (_i1g, _sub1_h1g[_ma][1], _mb, True)
            elif _mb in _sub1_h1g:
                _mul_z_h1g[_md] = (_i1g, _sub1_h1g[_mb][1], _ma, True)
            continue
        _ma1g = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _s1g)
        if _ma1g:
            _ad, _aa, _ab = _ma1g.group(1), _ma1g.group(2), _ma1g.group(3)
            if _aa in _mul_z_h1g and _ab in _mul_z_h1g:
                _ia, _za, _va, _inva = _mul_z_h1g[_aa]
                _ib, _zb, _vb, _invb = _mul_z_h1g[_ab]
                if _za == _zb and _inva != _invb:
                    _cond_c = _zext1_h1g[_za][1]
                    _tval, _fval = (_va, _vb) if not _inva else (_vb, _va)
                    new_work[_i1g] = f"  {_ad} = select i1 {_cond_c}, i32 {_tval}, i32 {_fval}"
                    changed = True

    # (h1h) Mali::MaliInstCombiner::visitCallInst / shouldBeHoisted (0x227d0d0):
    #       Hoist multi-block duplicate extractelements of @llvm.bifrost.ld.var.* immediately
    #       after the ld.var definition in LLVM use_list (reverse last-use) order.
    _ldvar_defs_h1h: dict[str, tuple[int, str, str]] = {}  # reg -> (line_idx, vty, blk_lbl)
    _cur_blk_h1h = "0"
    _ee_uses_h1h: dict[str, list[tuple[int, str, str, str]]] = {}  # vec_reg -> [(line_idx, dst, lane, blk)]
    for _i1h, _l1h in enumerate(new_work):
        _s1h = _l1h.strip()
        _mb1h = re.match(r"^(\d+):", _s1h)
        if _mb1h:
            _cur_blk_h1h = _mb1h.group(1)
            continue
        _mlv = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*call\s+(<\d+\s+x\s+[a-z0-9]+>)\s+@llvm\.bifrost\.(ld\.var|ld\.uniform)\.", _s1h)
        if _mlv:
            _ldvar_defs_h1h[_mlv.group(1)] = (_i1h, _mlv.group(2), _cur_blk_h1h, _mlv.group(3))
            continue
        _mee = _EXTRACT_RE.match(_s1h)
        if _mee and _mee.group(3) in _ldvar_defs_h1h:
            _ee_uses_h1h.setdefault(_mee.group(3), []).append((_i1h, _mee.group(1), _mee.group(5), _cur_blk_h1h))
    for _vreg, _ulist in _ee_uses_h1h.items():
        _def_i, _vty, _def_blk, _vkind = _ldvar_defs_h1h[_vreg]
        _ext_blks = {b for _, _, _, b in _ulist if b != _def_blk}
        _lane_counts: dict[str, int] = {}
        for _, _, _ln, _ in _ulist:
            _lane_counts[_ln] = _lane_counts.get(_ln, 0) + 1
        _dup_lanes = {ln for ln, c in _lane_counts.items() if c > 1}
        if _vkind == "ld.var" and _dup_lanes:
            # Forward-order visits hoist each first-seen lane via insertAfter(def),
            # yielding reversed(first_use_order).
            _first_lanes: list[str] = []
            for _, _, _ln, _ in _ulist:
                if _ln not in _first_lanes:
                    _first_lanes.append(_ln)
            _lane_order: list[str] = list(reversed(_first_lanes))
            _hoisted_lines: list[str] = []
            _lane_reg: dict[str, str] = {}
            for _ln in _lane_order:
                _hr = f"%_hlv_{_def_i}_{_ln}"
                _lane_reg[_ln] = _hr
                _hoisted_lines.append(f"  {_hr} = extractelement {_vty} {_vreg}, i64 {_ln}")
            new_work[_def_i] = new_work[_def_i] + "\n" + "\n".join(_hoisted_lines)
            for _ui, _udst, _uln, _ in _ulist:
                new_work[_ui] = ""
                new_work = _replace_ssa(new_work, _udst, _lane_reg[_uln])
            changed = True
        elif _vkind == "ld.uniform" and _dup_lanes:
            # Deduplicate only lanes with >1 extract, hoisting them right after ld.uniform in reverse last-use order
            _lane_order = []
            for _, _, _ln, _ in reversed(_ulist):
                if _ln in _dup_lanes and _ln not in _lane_order:
                    _lane_order.append(_ln)
            _hoisted_lines = []
            _lane_reg = {}
            for _ln in _lane_order:
                _hr = f"%_hlv_{_def_i}_{_ln}"
                _lane_reg[_ln] = _hr
                _hoisted_lines.append(f"  {_hr} = extractelement {_vty} {_vreg}, i64 {_ln}")
            new_work[_def_i] = new_work[_def_i] + "\n" + "\n".join(_hoisted_lines)
            for _ui, _udst, _uln, _ in _ulist:
                if _uln in _dup_lanes:
                    new_work[_ui] = ""
                    new_work = _replace_ssa(new_work, _udst, _lane_reg[_uln])
            changed = True

    new_work = [sub for ln in new_work for sub in ln.split('\n') if sub]

    # (h1z) Fold `icmp eq/ne i32 (xor i32 (and i32 %A, %S), %S), 0` where `%S = sext i1 %C to i32`
    #       (from `and (xor %A, -1), (sext i1 %C to i32) == 0`):
    #       `(%A & sext(C)) ^ sext(C) == 0` <=> `!C || (%A == -1)`.
    _uses_h1z = _count_uses(new_work)
    _sext_i1_h1z: dict[str, tuple[int, str]] = {}
    _icmp_h1z: dict[str, tuple[int, str, str, str, str]] = {}
    _and_h1z: dict[str, tuple[int, str, str]] = {}
    _xor_h1z: dict[str, tuple[int, str, str]] = {}
    _icmp_inv_h1z = {
        "eq": "ne", "ne": "eq", "slt": "sge", "sge": "slt",
        "sgt": "sle", "sle": "sgt", "ult": "uge", "uge": "ult",
        "ugt": "ule", "ule": "ugt",
    }
    _h1z_changed = False
    for _iz, _lz in enumerate(new_work):
        _sz = _lz.strip()
        _micz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(\w+)\s+(i\d+)\s+([^,]+),\s*(.+)$", _sz)
        if _micz:
            _dstz, _predz, _tyz, _az, _bz = _micz.group(1), _micz.group(2), _micz.group(3), _micz.group(4).strip(), _micz.group(5).strip()
            _icmp_h1z[_dstz] = (_iz, _predz, _tyz, _az, _bz)
            if _predz in ("eq", "ne") and _tyz == "i32" and _bz == "0" and _az in _xor_h1z and _uses_h1z.get(_az, 0) == 1:
                _xi, _xa, _xb = _xor_h1z[_az]
                _sreg = _xb if (_xb in _sext_i1_h1z and _xa in _and_h1z) else (_xa if (_xa in _sext_i1_h1z and _xb in _and_h1z) else None)
                _areg = _xa if _sreg == _xb else _xb
                if _sreg is not None and _uses_h1z.get(_sreg, 0) == 2 and _uses_h1z.get(_areg, 0) == 1:
                    _ai, _aa, _ab = _and_h1z[_areg]
                    if _aa == _sreg or _ab == _sreg:
                        _other = _ab if _aa == _sreg else _aa
                        _si, _creg = _sext_i1_h1z[_sreg]
                        if _creg in _icmp_h1z and _uses_h1z.get(_creg, 0) == 1:
                            _ci, _cpred, _cty, _ca, _cb = _icmp_h1z[_creg]
                            if _cpred in _icmp_inv_h1z:
                                new_work[_si] = ""
                                new_work[_ai] = ""
                                new_work[_xi] = ""
                                _eqm1 = f"%_h1z_{_iz}"
                                if _predz == "eq":
                                    new_work[_ci] = f"  {_creg} = icmp {_icmp_inv_h1z[_cpred]} {_cty} {_ca}, {_cb}"
                                    new_work[_iz] = f"  {_eqm1} = icmp eq i32 {_other}, -1\n  {_dstz} = or i1 {_creg}, {_eqm1}"
                                else:
                                    new_work[_iz] = f"  {_eqm1} = icmp ne i32 {_other}, -1\n  {_dstz} = and i1 {_creg}, {_eqm1}"
                                _h1z_changed = True
                                changed = True
            continue
        _msxz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+i32$", _sz)
        if _msxz:
            _sext_i1_h1z[_msxz.group(1)] = (_iz, _msxz.group(2))
            continue
        _mandz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sz)
        if _mandz:
            _and_h1z[_mandz.group(1)] = (_iz, _mandz.group(2), _mandz.group(3))
            continue
        _mxorz = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i32\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sz)
        if _mxorz:
            _xor_h1z[_mxorz.group(1)] = (_iz, _mxorz.group(2), _mxorz.group(3))
            continue
    if _h1z_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # (h2) InstCombinerImpl::visitSelectInst / visitBranchInst / foldAndOfICmps:
    #   - select(xor(c, true), a, b) -> select(c, b, a)
    #   - br i1 (xor(c, true)), label %T, label %F -> br i1 c, label %F, label %T
    #   - select(icmp ne %x, C), a, b -> select(icmp eq %x, C), b, a (single-use icmp ne)
    #   - and(icmp eq/ne (and %x, M1), 0, icmp eq/ne (and %x, M2), 0) -> icmp eq (and %x, M1|M2), C
    _xor_not_h: dict[str, str] = {}
    _xor_not_li_h: dict[str, int] = {}
    _or_i1_h2: dict[str, tuple[str, str]] = {}
    _freely_inv_h2: set[str] = set()
    _icmp_ne_h: dict[str, tuple[int, str, str, str]] = {}
    _and_const_h: dict[str, tuple[str, str, int]] = {}
    _bit_test_h: dict[str, tuple[str, str, int, int]] = {}  # reg -> (x, ty, mask, expected_val)
    _uses_h2 = _count_uses(new_work)
    _extra_h2: dict[int, list[str]] = {}
    for idx_xn, lxn in enumerate(new_work):
        sxn = lxn.strip()
        _mfi_h2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:fcmp|icmp)\s+", sxn)
        if _mfi_h2:
            _freely_inv_h2.add(_mfi_h2.group(1))
        _mor_h2 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", sxn)
        if _mor_h2:
            _or_i1_h2[_mor_h2.group(1)] = (_mor_h2.group(2), _mor_h2.group(3))
            continue
        mxn = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", sxn)
        if mxn:
            _freely_inv_h2.add(mxn.group(1))
            _xor_not_h[mxn.group(1)] = mxn.group(2)
            _xor_not_li_h[mxn.group(1)] = idx_xn
            if mxn.group(2) in _bit_test_h:
                bx, bty, bm, bv = _bit_test_h[mxn.group(2)]
                if bm > 0 and (bm & (bm - 1)) == 0:
                    _bit_test_h[mxn.group(1)] = (bx, bty, bm, bm if bv == 0 else 0)
            continue
        mand_c = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sxn)
        if mand_c:
            _and_const_h[mand_c.group(1)] = (mand_c.group(3), mand_c.group(2), int(mand_c.group(4)))
            continue
        mic_bt = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne)\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", sxn)
        if mic_bt:
            idst, ipr, ity, isrc, icv = mic_bt.group(1), mic_bt.group(2), mic_bt.group(3), mic_bt.group(4), int(mic_bt.group(5))
            if ipr == "ne":
                _icmp_ne_h[idst] = (idx_xn, ity, isrc, str(icv))
            if isrc in _and_const_h and _and_const_h[isrc][1] == ity:
                bx, bty, bm = _and_const_h[isrc]
                if ipr == "eq":
                    _bit_test_h[idst] = (bx, bty, bm, icv)
                elif ipr == "ne" and icv == 0 and bm > 0 and (bm & (bm - 1)) == 0:
                    _bit_test_h[idst] = (bx, bty, bm, bm)
            continue
        mand_i1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", sxn)
        if mand_i1:
            adst, a1, a2 = mand_i1.groups()
            if a1 in _bit_test_h and a2 in _bit_test_h:
                x1, ty1, m1, v1 = _bit_test_h[a1]
                x2, ty2, m2, v2 = _bit_test_h[a2]
                if x1 == x2 and ty1 == ty2 and (m1 & m2) == 0:
                    comb_m = m1 | m2
                    comb_v = v1 | v2
                    areg = f"%_andic_{idx_xn}"
                    _extra_h2.setdefault(idx_xn, []).append(f"  {areg} = and {ty1} {x1}, {comb_m}")
                    new_work[idx_xn] = f"  {adst} = icmp eq {ty1} {areg}, {comb_v}"
                    _bit_test_h[adst] = (x1, ty1, comb_m, comb_v)
                    changed = True
                    continue
        mbr_xn = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", sxn)
        if mbr_xn and mbr_xn.group(1) in _xor_not_h:
            _xreg_br = mbr_xn.group(1)
            _xsrc_br = _xor_not_h[_xreg_br]
            if (
                _xsrc_br in _or_i1_h2
                and _or_i1_h2[_xsrc_br][0] in _freely_inv_h2
                and _or_i1_h2[_xsrc_br][1] in _freely_inv_h2
                and _uses_h2.get(_xsrc_br, 0) > 1
                and _uses_h2.get(_xreg_br, 0) == 1
                and _xreg_br in _xor_not_li_h
            ):
                _oa_br, _ob_br = _or_i1_h2[_xsrc_br]
                new_work[_xor_not_li_h[_xreg_br]] = f"  {_xreg_br} = or i1 {_oa_br}, {_ob_br}"
                new_work[idx_xn] = f"  br i1 {_xreg_br}, label {mbr_xn.group(3)}, label {mbr_xn.group(2)}"
            else:
                new_work[idx_xn] = f"  br i1 {_xsrc_br}, label {mbr_xn.group(3)}, label {mbr_xn.group(2)}"
            changed = True
            continue
        msxn = _sel_any_re.match(sxn)
        if msxn:
            sdst, sc, st1, sv1, st2, sv2 = msxn.groups()
            if sc in _xor_not_h:
                _xsrc_s = _xor_not_h[sc]
                _rem_uses_sc = _uses_h2.get(sc, 0)
                _uses_h2[sc] = max(0, _rem_uses_sc - 1)
                _did_oge = False
                if _rem_uses_sc >= 1 and st1 == "float" and st2 == "float":
                    _sv1_s, _sv2_s = sv1.strip(), sv2.strip()
                    for _lf_o in new_work:
                        _mf_o = re.match(
                            rf"^{re.escape(_xsrc_s)}\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))+)\s+olt\s+float\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$",
                            _lf_o.strip(),
                        )
                        if _mf_o and "nsz" in _mf_o.group(1) and ("malinnan" in _mf_o.group(1) or "nnan" in _mf_o.group(1)):
                            _ff_o, _fl_o, _fr_o = _mf_o.groups()
                            if _sv1_s == _fr_o and _sv2_s == _fl_o:
                                _aliases_o = {sdst}
                                _first_is_minnum = False
                                _minnum_rhs_o = ""
                                for _ul_o in new_work[idx_xn + 1:]:
                                    if "=" not in _ul_o:
                                        continue
                                    _lhs_o, _rhs_o = _ul_o.split("=", 1)
                                    _lhs_o = _lhs_o.strip()
                                    if not any(re.search(rf"(?<![A-Za-z0-9_.]){re.escape(_a_o)}(?![A-Za-z0-9_.])", _rhs_o) for _a_o in _aliases_o):
                                        continue
                                    if "@llvm.minnum." in _rhs_o:
                                        _first_is_minnum = True
                                        _minnum_rhs_o = _rhs_o
                                        break
                                    if any(_op_o in _rhs_o for _op_o in ("fsub ", "fneg ", "fadd ")):
                                        break
                                    if "select " in _rhs_o or "bitcast " in _rhs_o:
                                        _aliases_o.add(_lhs_o)
                                _xsrc_pat_o = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(_xsrc_s)}(?![A-Za-z0-9_.])")
                                _has_and_o = any("= and i1 " in _ul_o and _xsrc_pat_o.search(_ul_o) for _ul_o in new_work)
                                _both_minnum_oge = False
                                if _first_is_minnum and not (_has_and_o and _rem_uses_sc == 1):
                                    _mm_o = re.search(r"@llvm\.minnum\.f32\(float\s+(%[a-zA-Z0-9_.]+),\s*float\s+(%[a-zA-Z0-9_.]+)\)", _minnum_rhs_o)
                                    if _mm_o:
                                        _other_arg = _mm_o.group(2) if _mm_o.group(1) in _aliases_o else _mm_o.group(1)
                                        for _hop_o in range(2):
                                            _next_arg = None
                                            for _ol_o in new_work:
                                                for _sub_ol in _ol_o.splitlines():
                                                    _sub_s = _sub_ol.strip()
                                                    if _sub_s.startswith(f"{_other_arg} = "):
                                                        _mbc_o = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*bitcast\s+\S+\s+(%[a-zA-Z0-9_.]+)\s+to\s+", _sub_s)
                                                        if _mbc_o:
                                                            _next_arg = _mbc_o.group(1)
                                                        else:
                                                            _ms_other = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*select(?:\s+\w+)*\s+i1\s+(%[a-zA-Z0-9_.]+),", _sub_s)
                                                            if _ms_other and (_ms_other.group(1) in _xor_not_h or _ms_other.group(1).startswith("%_fminoge_")):
                                                                _both_minnum_oge = True
                                                        break
                                                if _both_minnum_oge or _next_arg is not None:
                                                    break
                                            if _both_minnum_oge or _next_arg is None:
                                                break
                                            _other_arg = _next_arg
                                if _first_is_minnum and ((_has_and_o and _rem_uses_sc == 1) or _both_minnum_oge):
                                    _oge_r = f"%_fminoge_{idx_xn}"
                                    new_work[idx_xn] = (
                                        f"  {_oge_r} = fcmp{_ff_o} oge float {_fl_o}, {_fr_o}\n"
                                        f"  {sdst} = select{_ff_o} i1 {_oge_r}, float {_sv1_s}, float {_sv2_s}"
                                    )
                                    _did_oge = True
                                    changed = True
                            break
                if _did_oge:
                    continue
                _mfmf_sxn = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+", sxn)
                _sfmf_sxn = _mfmf_sxn.group(1) if _mfmf_sxn else ""
                new_work[idx_xn] = f"  {sdst} = select{_sfmf_sxn} i1 {_xsrc_s}, {st2} {sv2.strip()}, {st1} {sv1.strip()}"
                changed = True
                continue
            if sc in _icmp_ne_h and _uses_h2.get(sc, 0) >= 1:
                _pat_ne = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(sc)}(?![a-zA-Z0-9_.])")
                _sel_use_idxs: list[tuple[int, str, str, str, str, str]] = []
                _br_use_idxs: list[tuple[int, str, str]] = []
                _xor_use_idxs: list[tuple[int, str]] = []
                _sext_use_idxs: list[tuple[int, str, str]] = []
                _all_sel_ne = True
                for _ui, _ul in enumerate(new_work):
                    if _ui == _icmp_ne_h[sc][0] or not _ul:
                        continue
                    _rhs_u = _ul.split("=", 1)[1] if "=" in _ul else _ul
                    if not _pat_ne.search(_rhs_u):
                        continue
                    _msu = _sel_any_re.match(_ul.strip())
                    if _msu and _msu.group(2) == sc:
                        _sel_use_idxs.append((_ui, _msu.group(1), _msu.group(3), _msu.group(4).strip(), _msu.group(5), _msu.group(6).strip()))
                        continue
                    _mbru = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+(%\d+),\s*label\s+(%\d+)$", _ul.strip())
                    if _mbru and _mbru.group(1) == sc:
                        _br_use_idxs.append((_ui, _mbru.group(2), _mbru.group(3)))
                        continue
                    _mxru = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _ul.strip())
                    if _mxru and _mxru.group(2) == sc:
                        _xor_use_idxs.append((_ui, _mxru.group(1)))
                        continue
                    _msextu = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*sext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _ul.strip())
                    if _msextu and _msextu.group(2) == sc:
                        _sext_use_idxs.append((_ui, _msextu.group(1), _msextu.group(3)))
                        continue
                    _all_sel_ne = False
                    break
                if _all_sel_ne and _sel_use_idxs:
                    ne_idx, ne_ty, ne_src, ne_c = _icmp_ne_h[sc]
                    new_work[ne_idx] = f"  {sc} = icmp eq {ne_ty} {ne_src}, {ne_c}"
                    del _icmp_ne_h[sc]
                    for _ui, _usd, _ust1, _usv1, _ust2, _usv2 in _sel_use_idxs:
                        new_work[_ui] = f"  {_usd} = select i1 {sc}, {_ust2} {_usv2}, {_ust1} {_usv1}"
                    for _ui, _bt, _bf in _br_use_idxs:
                        new_work[_ui] = f"  br i1 {sc}, label {_bf}, label {_bt}"
                    for _ui, _xd in _xor_use_idxs:
                        new_work[_ui] = ""
                        new_work = _replace_ssa(new_work, _xd, sc)
                    for _ui, _sxd, _sxty in _sext_use_idxs:
                        _sxnot = f"%_ne_sxnot_{_ui}"
                        new_work[_ui] = f"  {_sxnot} = xor i1 {sc}, true\n  {_sxd} = sext i1 {_sxnot} to {_sxty}"
                    changed = True
                    continue
    if any("\n" in _ln_h2 for _ln_h2 in new_work):
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]
    # InstCombinerImpl::visitSelectInst (canonicalizeSPF / SPF_FMAXNUM):
    # Canonicalize non-canonical `select i1 %c, float %b, float %a` where
    # `%c = fcmp <fmf> olt float %a, %b` (nsz + malinnan/nnan, multi-use) ->
    # `fcmp <fmf> ogt float %a, %b` + `select i1 %nc, float %a, float %b`.
    _fc_olt_h2: dict[str, tuple[str, str, str]] = {}
    _fc_uses_h2 = _count_uses(new_work)
    _live_xor_src_h2 = {
        _xsrc for _xreg, _xsrc in _xor_not_h.items() if _fc_uses_h2.get(_xreg, 0) > 0
    }
    for _lf_h2 in new_work:
        _mf_h2 = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*fcmp((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))+)\s+olt\s+float\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$",
            _lf_h2.strip(),
        )
        if _mf_h2 and "nsz" in _mf_h2.group(2) and ("malinnan" in _mf_h2.group(2) or "nnan" in _mf_h2.group(2)):
            _fc_olt_h2[_mf_h2.group(1)] = (_mf_h2.group(2), _mf_h2.group(3), _mf_h2.group(4))
    if _fc_olt_h2:
        _fmin_split_h2 = False
        for _is_h2, _ls_h2 in enumerate(new_work):
            _ms_h2 = re.match(
                r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*float\s+(%[a-zA-Z0-9_.]+),\s*float\s+(%[a-zA-Z0-9_.]+)$",
                _ls_h2.strip(),
            )
            if _ms_h2 and _ms_h2.group(2) in _fc_olt_h2 and _fc_uses_h2.get(_ms_h2.group(2), 0) >= 2 and _ms_h2.group(2) not in _live_xor_src_h2:
                _sd_h2, _sc_h2, _sa_h2, _sb_h2 = _ms_h2.groups()
                _ff_h2, _fl_h2, _fr_h2 = _fc_olt_h2[_sc_h2]
                if _sa_h2 == _fr_h2 and _sb_h2 == _fl_h2:
                    # Only split when the max select feeds a downstream fcmp
                    # (matches MaliIC worklist canonicalization on cascaded fmax/fmin).
                    _sd_pat_h2 = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(_sd_h2)}(?![A-Za-z0-9_.])")
                    if not any("= fcmp" in _ul_h2 and _sd_pat_h2.search(_ul_h2) for _ul_h2 in new_work[_is_h2 + 1:]):
                        continue
                    _sc_pat_h2 = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(_sc_h2)}(?![A-Za-z0-9_.])")
                    if any(f" oge float {_fl_h2}, {_fr_h2}" in _ul_h2 for _ul_h2 in new_work[_is_h2 + 1:]) and not any(
                        "= and i1 " in _ul_h2 and _sc_pat_h2.search(_ul_h2) for _ul_h2 in new_work
                    ):
                        continue
                    _nc_h2 = f"%_fmaxh2_{_is_h2}"
                    new_work[_is_h2] = (
                        f"  {_nc_h2} = fcmp{_ff_h2} ogt float {_fl_h2}, {_fr_h2}\n"
                        f"  {_sd_h2} = select i1 {_nc_h2}, float {_fl_h2}, float {_fr_h2}"
                    )
                    _fmin_split_h2 = True
                    changed = True
        if _fmin_split_h2:
            new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    if _extra_h2:
        _rebuilt_h2: list[str] = []
        for idx_xn, lxn in enumerate(new_work):
            if idx_xn in _extra_h2:
                _rebuilt_h2.extend(_extra_h2[idx_xn])
            _rebuilt_h2.append(lxn)
        new_work = _rebuilt_h2

    # 4b. InstCombinerImpl::canonicalizeICmpPredicate:
    #   sle iN %x, C -> slt iN %x, C+1 (C != SMAX)
    #   sge iN %x, C -> sgt iN %x, C-1 (C != SMIN and C != 0)
    #   ule iN %x, C -> ult iN %x, C+1 (C != UMAX)
    #   uge iN %x, C -> ugt iN %x, C-1 (C != 0)
    for idx_c in range(len(new_work)):
        sc = new_work[idx_c].strip()
        mic_u = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(ult|uge|ugt)\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$",
            sc,
        )
        if mic_u:
            cdst, cpred, cw_s, csrc, cc_s = mic_u.groups()
            cc = int(cc_s)
            if cpred == "ult" and cc == 1:
                new_work[idx_c] = f"  {cdst} = icmp eq i{cw_s} {csrc}, 0"
                changed = True
                continue
            if (cpred == "uge" and cc == 1) or (cpred == "ugt" and cc == 0):
                new_work[idx_c] = f"  {cdst} = icmp ne i{cw_s} {csrc}, 0"
                changed = True
                continue
        mic_c = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(sle|sge|ule|uge)\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$",
            sc,
        )
        if not mic_c:
            continue
        cdst, cpred, cw_s, csrc, cc_s = mic_c.groups()
        cw = int(cw_s)
        cc = int(cc_s)
        smin = -(1 << (cw - 1))
        smax = (1 << (cw - 1)) - 1
        umax = (1 << cw) - 1
        if cpred == "sle" and cc < smax and cc != -1:
            new_work[idx_c] = f"  {cdst} = icmp slt i{cw} {csrc}, {cc + 1}"
            changed = True
        elif cpred == "sge" and cc > smin and cc != 0:
            new_work[idx_c] = f"  {cdst} = icmp sgt i{cw} {csrc}, {cc - 1}"
            changed = True
        elif cpred == "ule" and 0 <= cc < umax:
            new_work[idx_c] = f"  {cdst} = icmp ult i{cw} {csrc}, {cc + 1}"
            changed = True
        elif cpred == "uge" and cc > 0:
            new_work[idx_c] = f"  {cdst} = icmp ugt i{cw} {csrc}, {cc - 1}"
            changed = True

    # 5. foldICmpShrConstant:
    #   icmp eq iN (lshr iN %x, k), 0 -> icmp ult iN %x, (1 << k)
    #   icmp eq iN (lshr iN %x, k), C -> (%and = and iN %x, -(1 << k)) + icmp eq iN %and, (C << k)
    lshr_any: dict[str, tuple[str, int, int, int]] = {}
    for idx_s, ls in enumerate(new_work):
        ml_any = re.match(
            r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*lshr(?:\s+exact)?\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$",
            ls,
        )
        if ml_any:
            lshr_any[ml_any.group(1)] = (ml_any.group(3), int(ml_any.group(2)), int(ml_any.group(4)), idx_s)

    if lshr_any:
        inserted_and: dict[str, str] = {}
        extra_lines: dict[int, list[str]] = {}
        for idx_s in range(len(new_work)):
            ss = new_work[idx_s].strip()
            mic_s = re.match(
                r"^(%[a-zA-Z0-9_.]+)\s*=\s*icmp\s+(eq|ne)\s+i(\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$",
                ss,
            )
            if not mic_s:
                continue
            idst, ipred, iw_s, isrc, ic_s = mic_s.groups()
            if isrc not in lshr_any:
                continue
            orig_x, lw, lk, _ = lshr_any[isrc]
            iw = int(iw_s)
            ic_v = int(ic_s)
            if lw != iw or lk <= 0 or lk >= iw:
                continue
            if ic_v == 0:
                new_pred = "ult" if ipred == "eq" else "uge"
                new_work[idx_s] = f"  {idst} = icmp {new_pred} i{iw} {orig_x}, {1 << lk}"
                changed = True
            elif (ic_v << lk) < (1 << iw):
                mask_u = ((1 << iw) - 1) ^ ((1 << lk) - 1)
                mask_s = mask_u - (1 << iw) if mask_u >= (1 << (iw - 1)) else mask_u
                key = f"{orig_x}:{iw}:{mask_s}"
                if key not in inserted_and:
                    and_reg = f"%_icshr_{idx_s}"
                    inserted_and[key] = and_reg
                    extra_lines.setdefault(idx_s, []).append(
                        f"  {and_reg} = and i{iw} {orig_x}, {mask_s}"
                    )
                and_reg = inserted_and[key]
                new_work[idx_s] = f"  {idst} = icmp {ipred} i{iw} {and_reg}, {ic_v << lk}"
                changed = True
        if extra_lines:
            rebuilt: list[str] = []
            for idx_s, ls in enumerate(new_work):
                if idx_s in extra_lines:
                    rebuilt.extend(extra_lines[idx_s])
                rebuilt.append(ls)
            new_work = rebuilt

    new_work = [x for x in new_work if x]

    # Sweep dead instructions including shufflevector/insertelement/xor/bitcast left behind
    _dead_p7 = (
        "shl ", "lshr ", "ashr ", "add ", "sub ", "mul ", "or ", "xor ", "and ", "zext ",
        "sext ", "trunc ", "fpext ", "fptrunc ", "fneg ", "fadd ", "fmul ", "bitcast ", "shufflevector ", "insertelement ", "extractelement ", "icmp ", "fcmp ", "select ", "phi ",
    )
    _dead_pure_calls = (
        "@llvm.bifrost.sitofp.te.",
        "@llvm.bifrost.uitofp.te.",
        "@llvm.bifrost.fround.even.",
        "@llvm.trunc.",
        "@llvm.abs.",
        "@llvm.fabs.",
        "@llvm.maxnum.",
        "@llvm.minnum.",
        "@llvm.maximum.",
        "@llvm.minimum.",
        "@llvm.fma.",
        "@llvm.bifrost.get.buffer.of",
        "@llvm.bifrost.get.attribute.index",
        "@llvm.bifrost.ld.var.sys.",
        "@llvm.bifrost.recip.fast.",
        "@llvm.bifrost.rsqrt.fast.",
        "@llvm.bifrost.sqrt.fast.",
        "@llvm.bifrost.log2.fast.",
        "@llvm.bifrost.exp2.fast.",
    )
    _dead_ins1_only = set(ins1_map.keys())
    _pre_len = len(new_work)
    while True:
        _u = _count_uses(new_work)
        _kept: list[str] = []
        _dropped = False
        for _l in new_work:
            _md = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", _l)
            if _md and _u.get(_md.group(1), 0) == 0 and (
                _md.group(2).startswith(_dead_p7)
                or _md.group(1) in _dead_ins1_only
                or any(k in _md.group(2) for k in _dead_pure_calls)
            ):
                _dropped = True
                continue
            _kept.append(_l)
        new_work = _kept
        if not _dropped:
            break
    if len(new_work) != _pre_len or len(new_work) != len(work):
        changed = True

    # (h3) InstCombinerImpl::matchDeMorgansLaws (post-visitXor):
    #      and i1 (xor A, true), (xor B, true) -> xor (or A, B), true
    #      or  i1 (xor A, true), (xor B, true) -> xor (and A, B), true
    #      Skip when A or B is a single-use fcmp/icmp (visitXor folds those directly).
    _uses_dm = _count_uses(new_work)
    _cmp_dm: set[str] = set()
    _xor_dm: dict[str, str] = {}
    _xor_user_of: dict[str, tuple[int, str]] = {}
    _free_inv_users_dm: dict[str, bool] = {}
    for _ixd, _ldm in enumerate(new_work):
        _sdm = _ldm.strip()
        _mcmp = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:fcmp|icmp)\s+", _sdm)
        if _mcmp:
            _cmp_dm.add(_mcmp.group(1))
        _mxd = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", _sdm)
        if _mxd:
            _xor_dm[_mxd.group(1)] = _mxd.group(2)
            _xor_user_of[_mxd.group(2)] = (_ixd, _mxd.group(1))
    # Track i1 values whose ONLY use is a select condition or br i1 or xor true
    for _ldm in new_work:
        _sdm = _ldm.strip()
        _msel_u = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),", _sdm)
        if _msel_u and _uses_dm.get(_msel_u.group(1), 0) == 1:
            _free_inv_users_dm[_msel_u.group(1)] = True
        _mbr_u = re.match(r"^br\s+i1\s+(%[a-zA-Z0-9_.]+),\s*label\s+", _sdm)
        if _mbr_u and _uses_dm.get(_mbr_u.group(1), 0) == 1:
            _free_inv_users_dm[_mbr_u.group(1)] = True
        _mand_u = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*(?:and|or)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sdm)
        if _mand_u:
            _ua, _ub = _mand_u.groups()
            if _ub in _xor_dm and _uses_dm.get(_ua, 0) == 1:
                _free_inv_users_dm[_ua] = True
            if _ua in _xor_dm and _uses_dm.get(_ub, 0) == 1:
                _free_inv_users_dm[_ub] = True
    for _idm, _ldm in enumerate(new_work):
        _sdm = _ldm.strip()
        _mbd = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(and|or)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$", _sdm)
        if _mbd:
            _ddm, _opdm, _adm, _bdm = _mbd.groups()
            if _adm in _xor_dm and _bdm in _xor_dm:
                _xa, _xb = _xor_dm[_adm], _xor_dm[_bdm]
                if (_xa in _cmp_dm and _uses_dm.get(_xa, 0) == 1) or (_xb in _cmp_dm and _uses_dm.get(_xb, 0) == 1):
                    continue
                _u1 = _uses_dm.get(_adm, 0) == 1
                _u2 = _uses_dm.get(_bdm, 0) == 1
                if (_u1 and _u2) or ((_u1 or _u2) and _free_inv_users_dm.get(_ddm, False)):
                    _inv_op = "or" if _opdm == "and" else "and"
                    _reassoc_done = False
                    if _u1 and not _u2 and _uses_dm.get(_ddm, 0) == 1:
                        for _i_out, _l_out in enumerate(new_work):
                            _mo = re.match(
                                rf"^(%[a-zA-Z0-9_.]+)\s*=\s*{_opdm}\s+i1\s+{re.escape(_ddm)},\s*(%[a-zA-Z0-9_.]+)$",
                                _l_out.strip(),
                            )
                            if _mo:
                                _odst, _oc = _mo.groups()
                                _odst_all_free = _free_inv_users_dm.get(_odst, False)
                                if not _odst_all_free and _uses_dm.get(_odst, 0) >= 2:
                                    _odst_pat = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(_odst)}(?![a-zA-Z0-9_.])")
                                    _odst_all_free = True
                                    for _u_dm_i, _u_dm_l in enumerate(new_work):
                                        if _u_dm_i == _i_out or not _u_dm_l.strip():
                                            continue
                                        _u_dm_s = _u_dm_l.strip()
                                        _u_dm_rhs = _u_dm_s.split(" = ", 1)[1] if " = " in _u_dm_s else _u_dm_s
                                        if not _odst_pat.search(_u_dm_rhs):
                                            continue
                                        if (re.match(rf"^%[a-zA-Z0-9_.]+\s*=\s*select\s+i1\s+{re.escape(_odst)},", _u_dm_s)
                                                or re.match(rf"^br\s+i1\s+{re.escape(_odst)},\s*label\s+", _u_dm_s)
                                                or re.match(rf"^%[a-zA-Z0-9_.]+\s*=\s*xor\s+i1\s+{re.escape(_odst)},\s*true$", _u_dm_s)):
                                            continue
                                        _odst_all_free = False
                                        break
                                if _oc in _xor_dm and _uses_dm.get(_oc, 0) == 1 and _odst_all_free:
                                    _xc = _xor_dm[_oc]
                                    _t1 = f"%_dm1_{_idm}"
                                    _t2 = f"%_dm2_{_i_out}"
                                    new_work[_idm] = ""
                                    new_work[_i_out] = (
                                        f"  {_t1} = {_inv_op} i1 {_xb}, {_xc}\n"
                                        f"  {_t2} = {_inv_op} i1 {_xa}, {_t1}\n"
                                        f"  {_odst} = xor i1 {_t2}, true"
                                    )
                                    _xor_dm[_odst] = _t2
                                    changed = True
                                    _reassoc_done = True
                                break
                    if _reassoc_done:
                        continue
                    if _uses_dm.get(_ddm, 0) == 1 and _ddm in _xor_user_of:
                        _xli, _xdst = _xor_user_of[_ddm]
                        new_work[_xli] = f"  {_xdst} = {_inv_op} i1 {_xa}, {_xb}"
                        new_work[_idm] = ""
                        changed = True
                    else:
                        _tmp_dm = f"%_dm_{_idm}"
                        new_work[_idm] = f"  {_tmp_dm} = {_inv_op} i1 {_xa}, {_xb}\n  {_ddm} = xor i1 {_tmp_dm}, true"
                        _xor_dm[_ddm] = _tmp_dm
                        changed = True
    new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]

    # Pass 3a4b: InstCombinerImpl::foldSelectOpOp(BinaryOperator)
    # select i1 %C, (op FMF Ty %A, %Y), (op FMF Ty %B, %Y) -> op FMF Ty (select i1 %C, %A, %B), %Y
    # (and symmetric LHS common operand) when at least one arm has single use.
    _bop_soo_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|fsub|add|sub|mul|and|or|xor|shl|lshr|ashr)"
        r"((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*)\s+"
        r"(float|half|double|i\d+)\s+([^,]+),\s*(.+)$"
    )
    _sel_soo_re = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+"
        r"i1\s+(%[a-zA-Z0-9_.]+),\s*(float|half|double|i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(float|half|double|i\d+)\s+(%[a-zA-Z0-9_.]+)$"
    )
    _uses_soo = _count_uses(new_work)
    _bop_soo: dict[str, tuple[str, str, str, str, str]] = {}  # reg -> (op, fmf, ty, a, b)
    _comm_ops_soo = {"fmul", "fadd", "add", "mul", "and", "or", "xor"}
    _soo_changed = False
    for _i_soo, _l_soo in enumerate(new_work):
        _s_soo = _l_soo.strip()
        _mb_soo = _bop_soo_re.match(_s_soo)
        if _mb_soo:
            _bop_soo[_mb_soo.group(1)] = (
                _mb_soo.group(2),
                _mb_soo.group(3),
                _mb_soo.group(4),
                _mb_soo.group(5).strip(),
                _mb_soo.group(6).strip(),
            )
            continue
        _ms_soo = _sel_soo_re.match(_s_soo)
        if not _ms_soo:
            continue
        _sd_soo, _sfmf_soo, _sc_soo, _st1_soo, _sv1_soo, _st2_soo, _sv2_soo = _ms_soo.groups()
        if _st1_soo != _st2_soo or _sv1_soo not in _bop_soo or _sv2_soo not in _bop_soo:
            continue
        if _uses_soo.get(_sv1_soo, 0) > 1 or _uses_soo.get(_sv2_soo, 0) > 1:
            continue
        _op1, _fmf1, _ty1, _a1, _b1 = _bop_soo[_sv1_soo]
        _op2, _fmf2, _ty2, _a2, _b2 = _bop_soo[_sv2_soo]
        if _op1 != _op2 or _ty1 != _ty2 or _ty1 != _st1_soo or _fmf1 != _fmf2:
            continue
        _new_sel_r = f"%_ic_soo_{_i_soo}"
        if _a1 == _a2:
            new_work[_i_soo] = (
                f"  {_new_sel_r} = select{_sfmf_soo} i1 {_sc_soo}, {_ty1} {_b1}, {_ty1} {_b2}\n"
                f"  {_sd_soo} = {_op1}{_fmf1} {_ty1} {_a1}, {_new_sel_r}"
            )
            _soo_changed = True
        elif _b1 == _b2:
            new_work[_i_soo] = (
                f"  {_new_sel_r} = select{_sfmf_soo} i1 {_sc_soo}, {_ty1} {_a1}, {_ty1} {_a2}\n"
                f"  {_sd_soo} = {_op1}{_fmf1} {_ty1} {_new_sel_r}, {_b1}"
            )
            _soo_changed = True
        elif _op1 in _comm_ops_soo and _a1 == _b2:
            new_work[_i_soo] = (
                f"  {_new_sel_r} = select{_sfmf_soo} i1 {_sc_soo}, {_ty1} {_b1}, {_ty1} {_a2}\n"
                f"  {_sd_soo} = {_op1}{_fmf1} {_ty1} {_new_sel_r}, {_a1}"
            )
            _soo_changed = True
        elif _op1 in _comm_ops_soo and _b1 == _a2:
            new_work[_i_soo] = (
                f"  {_new_sel_r} = select{_sfmf_soo} i1 {_sc_soo}, {_ty1} {_a1}, {_ty1} {_b2}\n"
                f"  {_sd_soo} = {_op1}{_fmf1} {_ty1} {_new_sel_r}, {_b1}"
            )
            _soo_changed = True
    if _soo_changed:
        new_work = [sub for ln in new_work for sub in ln.split("\n") if sub]
        new_work = _sweep_newly_dead(new_work, _initially_live)
        changed = True

    # Pass 3a4: InstCombinerImpl::foldSelectValueEquivalence (1-hop BinaryOperator, bitcast-transparent)
    new_work, _sve_chg = _fold_select_value_equivalence(new_work)
    if _sve_chg:
        changed = True

    # Pass 3a5: Sink single-BB uses BEFORE dominating-branch select simplification
    # so instructions freed by cross-block select/bitcast folding sink in the next iteration
    # (matching LLVM RPO worklist order where predecessor block sinks before successor folds).
    if not single_bb:
        new_work, bool_id_chg = _simplify_bool_identities(new_work)
        if bool_id_chg:
            changed = True
        new_work, dom_sel_chg = _fold_dom_branch_selects(new_work, requeued_sels=_requeued_dom_sels)
        new_work = _sweep_newly_dead(new_work, _initially_live)
        if dom_sel_chg:
            changed = True
        new_work, s2p_chg = _fold_select_to_phi(new_work, defer_bc_phi_blocks=(changed or not allow_undeferred_s2p))
        if s2p_chg:
            changed = True

    # Pass 3a6: InstCombinerImpl::visitMul / visitShl on `zext i1 %c to iN`:
    #   mul iN (zext i1 %c to iN), %x -> select i1 %c, iN %x, iN 0
    #   shl iN (zext i1 %c to iN), C  -> select i1 %c, iN (1 << C), iN 0
    _zext_i1_3a6: dict[str, tuple[str, str]] = {}
    for _i3a6, _l3a6 in enumerate(new_work):
        _s3a6 = _l3a6.strip()
        _mz1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i1\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+)$", _s3a6)
        if _mz1:
            _zext_i1_3a6[_mz1.group(1)] = (_mz1.group(2), _mz1.group(3))
            continue
        _mm1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+([^,]+),\s*(.+)$", _s3a6)
        if _mm1:
            _md, _mty, _ma, _mb = _mm1.group(1), _mm1.group(2), _mm1.group(3).strip(), _mm1.group(4).strip()
            if _ma in _zext_i1_3a6 and _zext_i1_3a6[_ma][1] == _mty:
                new_work[_i3a6] = f"  {_md} = select i1 {_zext_i1_3a6[_ma][0]}, {_mty} {_mb}, {_mty} 0"
                changed = True
                continue
            if _mb in _zext_i1_3a6 and _zext_i1_3a6[_mb][1] == _mty:
                new_work[_i3a6] = f"  {_md} = select i1 {_zext_i1_3a6[_mb][0]}, {_mty} {_ma}, {_mty} 0"
                changed = True
                continue
        _mlsh1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:lshr|ashr)(?:\s+exact)?\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s3a6)
        if _mlsh1:
            _ld, _lty, _la, _lk = _mlsh1.group(1), _mlsh1.group(2), _mlsh1.group(3), int(_mlsh1.group(4))
            if _la in _zext_i1_3a6 and _zext_i1_3a6[_la][1] == _lty and _lk >= 1:
                new_work[_i3a6] = ""
                new_work = _replace_ssa(new_work, _ld, "0")
                changed = True
                continue
        _mz0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:zext|sext)\s+i\d+\s+0\s+to\s+i\d+$", _s3a6)
        if _mz0:
            new_work[_i3a6] = ""
            new_work = _replace_ssa(new_work, _mz0.group(1), "0")
            changed = True
            continue
        _mor0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i\d+\s+([^,]+),\s*(.+)$", _s3a6)
        if _mor0:
            _oa, _ob = _mor0.group(2).strip(), _mor0.group(3).strip()
            if _oa == "0":
                new_work[_i3a6] = ""
                new_work = _replace_ssa(new_work, _mor0.group(1), _ob)
                changed = True
                continue
            if _ob == "0":
                new_work[_i3a6] = ""
                new_work = _replace_ssa(new_work, _mor0.group(1), _oa)
                changed = True
                continue
        _mtr0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*trunc\s+i\d+\s+0\s+to\s+i\d+$", _s3a6)
        if _mtr0:
            new_work[_i3a6] = ""
            new_work = _replace_ssa(new_work, _mtr0.group(1), "0")
            changed = True
            continue
        _mmul0 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i\d+\s+([^,]+),\s*(.+)$", _s3a6)
        if _mmul0 and (_mmul0.group(2).strip() == "0" or _mmul0.group(3).strip() == "0"):
            new_work[_i3a6] = ""
            new_work = _replace_ssa(new_work, _mmul0.group(1), "0")
            changed = True
            continue
        _msh1 = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+(i\d+)\s+(%[a-zA-Z0-9_.]+),\s*(\d+)$", _s3a6)
        if _msh1:
            _sd, _sty, _sa, _sk = _msh1.group(1), _msh1.group(2), _msh1.group(3), int(_msh1.group(4))
            _bw = int(_sty[1:])
            if _sa in _zext_i1_3a6 and _zext_i1_3a6[_sa][1] == _sty and 0 <= _sk < _bw:
                _sv = (1 << _sk)
                if _sv >= (1 << (_bw - 1)):
                    _sv -= (1 << _bw)
                new_work[_i3a6] = f"  {_sd} = select i1 {_zext_i1_3a6[_sa][0]}, {_sty} {_sv}, {_sty} 0"
                changed = True
                continue

    # Collapse same-condition nested selects (`select C, A, (select C, B, D) -> select C, A, D`
    # and `select C, (select C, A, B), D -> select C, A, D`) before Pass 3b so inner selects
    # that drop to single-use participate in the same sink release wave (d937ef27d390).
    _sc_sels_pre3b: dict[str, tuple[str, str, str, str]] = {}
    _sc_sel_re_pre3b = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast))*)\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*\S+\s+(.+)$"
    )
    for _l_p3b in new_work:
        _ms_p3b = _sc_sel_re_pre3b.match(_l_p3b.strip())
        if _ms_p3b:
            _sc_sels_pre3b[_ms_p3b.group(1)] = (
                _ms_p3b.group(3),
                _ms_p3b.group(4),
                _ms_p3b.group(5).strip(),
                _ms_p3b.group(6).strip(),
            )
    _replaced_sels_pre3b: set[str] = set()
    for _i_p3b, _l_p3b in enumerate(new_work):
        _ms_p3b = _sc_sel_re_pre3b.match(_l_p3b.strip())
        if not _ms_p3b:
            continue
        _sd_p, _sfmf_p, _sc_p, _sty_p, _stv_p, _sfv_p = (
            _ms_p3b.group(1),
            _ms_p3b.group(2),
            _ms_p3b.group(3),
            _ms_p3b.group(4),
            _ms_p3b.group(5).strip(),
            _ms_p3b.group(6).strip(),
        )
        _ntv_p, _nfv_p = _stv_p, _sfv_p
        if _stv_p in _sc_sels_pre3b and _sc_sels_pre3b[_stv_p][0] == _sc_p and _sc_sels_pre3b[_stv_p][1] == _sty_p:
            _ntv_p = _sc_sels_pre3b[_stv_p][2]
            _replaced_sels_pre3b.add(_stv_p)
        if _sfv_p in _sc_sels_pre3b and _sc_sels_pre3b[_sfv_p][0] == _sc_p and _sc_sels_pre3b[_sfv_p][1] == _sty_p:
            _nfv_p = _sc_sels_pre3b[_sfv_p][3]
            _replaced_sels_pre3b.add(_sfv_p)
        if _ntv_p != _stv_p or _nfv_p != _sfv_p:
            new_work[_i_p3b] = f"  {_sd_p} = select{_sfmf_p} i1 {_sc_p}, {_sty_p} {_ntv_p}, {_sty_p} {_nfv_p}"
            _sc_sels_pre3b[_sd_p] = (_sc_p, _sty_p, _ntv_p, _nfv_p)
            changed = True
    if _replaced_sels_pre3b:
        _uses_p3b = _count_uses(new_work)
        _dead_sels_p3b = {r for r in _replaced_sels_pre3b if _uses_p3b.get(r, 0) == 0}
        if _dead_sels_p3b:
            new_work = [
                _l for _l in new_work
                if not ((_m_ds := re.match(r"^(%[a-zA-Z0-9_.]+)\s*=", _l.strip())) and _m_ds.group(1) in _dead_sels_p3b and "%_bcsel_" not in _l)
            ]
            new_work = _sweep_newly_dead(new_work, _initially_live)

    # Pass 3b (post-fold/DCE): Sink single-block-used instructions into single-predecessor successor blocks
    if not single_bb:
        _pre_orig_body_lines: Optional[list[str]] = None
        if pre_orig_ir is not None:
            _mp_orig = re.search(r"define void @__start\(\)[^{]*\{\n(.*?)\n\}", pre_orig_ir, re.S)
            if _mp_orig:
                _pre_orig_body_lines = [l for l in _mp_orig.group(1).splitlines() if l.strip()]
        _sink_orig_pos, _sink_rel_pos = _compute_sink_release_positions(
            raw_lines, new_work, pre_orig_lines=_pre_orig_body_lines
        )
        if deferred_sink_rel_in:
            _dbi = 0
            for _dl in new_work:
                _ds = _dl.strip()
                if re.match(r"^\d+:", _ds):
                    _dbi += 1
                    continue
                _dmd = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", _ds)
                if _dmd:
                    _dkey = (_dbi, re.sub(r"%[a-zA-Z0-9_.]+", "%R", _dmd.group(2)))
                    if _dkey in deferred_sink_rel_in:
                        _sink_rel_pos[_dmd.group(1)] = max(_sink_rel_pos.get(_dmd.group(1), -1), deferred_sink_rel_in[_dkey])
        new_work, sank = _sink_single_bb_uses(new_work, orig_pos=_sink_orig_pos, release_pos=_sink_rel_pos, cross_bb_une_regs=_cross_bb_une_regs, deferred_out=deferred_sink_rel_out)
        if sank:
            changed = True

    # InstCombinerImpl::foldPHIArgBinOpIntoPHI (InstCombinePHI.cpp):
    # When every incoming value of a `phi T` is a single-use identical binary op
    # (same opcode, flags, type, and identical constant RHS, e.g., `fmul nsz malinnan float %X, C`),
    # sink the binary op immediately after the block's PHIs and feed the LHS values into the PHI.
    _uses_fpb = _count_uses(new_work)
    _binop_const_fpb: dict[str, tuple[int, str, str, str, str, str]] = {}
    for _ifb, _lfb in enumerate(new_work):
        _sfb = _lfb.strip()
        _mfb = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*(fmul|fadd|fsub|add|sub|mul|shl|lshr|ashr|and|or|xor)((?:\s+(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact))*)\s+(float|half|double|i\d+)\s+(%[a-zA-Z0-9_.]+),\s*([^%\s][^,]*)$",
            _sfb,
        )
        if _mfb:
            _binop_const_fpb[_mfb.group(1)] = (
                _ifb,
                _mfb.group(2),
                _mfb.group(3),
                _mfb.group(4),
                _mfb.group(5),
                _mfb.group(6).strip(),
            )
    _fpb_after_phi: dict[int, list[str]] = {}
    _ifb = 0
    while _ifb < len(new_work):
        _sfb = new_work[_ifb].strip()
        if re.match(r"^\d+:", _sfb):
            # Find end of PHI block
            _phi_start = _ifb + 1
            _phi_end = _phi_start
            while _phi_end < len(new_work) and "= phi " in new_work[_phi_end]:
                _phi_end += 1
            for _pi in range(_phi_start, _phi_end):
                _mpf = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+(\S+)\s+(.+)$", new_work[_pi].strip())
                if not _mpf:
                    continue
                _pdst, _pty, _pbody = _mpf.group(1), _mpf.group(2), _mpf.group(3)
                _pairs = [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*(%\d+)\s*\]", _pbody)]
                if len(_pairs) < 2:
                    continue
                _infos = [_binop_const_fpb.get(v) for v, _ in _pairs]
                if any(x is None for x in _infos):
                    continue
                # Every incoming op must be single-use and share (op, flags, ty, const_rhs)
                if any(_uses_fpb.get(v, 0) != 1 for v, _ in _pairs):
                    continue
                _sig0 = (_infos[0][1], _infos[0][2], _infos[0][3], _infos[0][5])
                if _sig0[2] != _pty or any((x[1], x[2], x[3], x[5]) != _sig0 for x in _infos):
                    continue
                # Sink the common binop after all PHIs in this block
                _new_phi_reg = f"%_phibop_{_pi}"
                _new_pairs = ", ".join(f"[ {inf[4]}, {b} ]" for inf, (_, b) in zip(_infos, _pairs))
                new_work[_pi] = f"  {_new_phi_reg} = phi {_pty} {_new_pairs}"
                for inf in _infos:
                    new_work[inf[0]] = ""
                _fpb_after_phi.setdefault(_phi_end - 1, []).append(
                    f"  {_pdst} = {_sig0[0]}{_sig0[1]} {_sig0[2]} {_new_phi_reg}, {_sig0[3]}"
                )
                changed = True
            _ifb = _phi_end
            continue
        _ifb += 1
    if _fpb_after_phi:
        _rebuilt_fpb: list[str] = []
        for _k, _ln in enumerate(new_work):
            if _ln:
                _rebuilt_fpb.append(_ln)
            if _k in _fpb_after_phi:
                _rebuilt_fpb.extend(_fpb_after_phi[_k])
        new_work = _rebuilt_fpb

    # InstCombinerImpl::visitLoadInst / visitStoreInst -> getOrEnforceKnownAlignment:
    # Propagate known alignment from alloca through GEP (constant or known-trailing-zero offsets)
    # and pointer bitcasts onto load/store instructions when known_align > current align.
    _ptr_align: dict[str, int] = {}
    _tz_align: dict[str, int] = {}
    for _ia, _la in enumerate(new_work):
        _sa = _la.strip()
        if not _sa:
            continue
        _mal = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*alloca\s+.+,\s*align\s+(\d+)$", _sa)
        if _mal:
            _ptr_align[_mal.group(1)] = int(_mal.group(2))
            continue
        _msh_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i\d+\s+(?:%[a-zA-Z0-9_.]+),\s*(\d+)$", _sa)
        if _msh_a:
            _tz_align[_msh_a.group(1)] = 1 << min(int(_msh_a.group(2)), 10)
            continue
        _mao_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(?:add|or)(?:\s+(?:nuw|nsw))*\s+i\d+\s+(%[a-zA-Z0-9_.]+),\s*(-?\d+)$", _sa)
        if _mao_a and _mao_a.group(2) in _tz_align:
            _cv_a = abs(int(_mao_a.group(3)))
            _tz_align[_mao_a.group(1)] = min(_tz_align[_mao_a.group(2)], (_cv_a & -_cv_a) if _cv_a else _tz_align[_mao_a.group(2)])
            continue
        _mzx_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*zext\s+i\d+\s+(%[a-zA-Z0-9_.]+)\s+to\s+i64$", _sa)
        if _mzx_a and _mzx_a.group(2) in _tz_align:
            _tz_align[_mzx_a.group(1)] = _tz_align[_mzx_a.group(2)]
            continue
        _mgep_a = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr(?:\s+inbounds)?\s+(?:i8,\s*i8\*|\[\d+\s+x\s+i8\],\s*\[\d+\s+x\s+i8\]\*)\s+(%[a-zA-Z0-9_.]+),(?:\s*i\d+\s+0,)?\s*i\d+\s+(-?\d+|%[a-zA-Z0-9_.]+)$",
            _sa,
        )
        if _mgep_a and _mgep_a.group(2) in _ptr_align:
            _ba = _ptr_align[_mgep_a.group(2)]
            _off_tok = _mgep_a.group(3)
            if _off_tok.startswith("%"):
                _oa = _tz_align.get(_off_tok, 1)
            else:
                _ov = abs(int(_off_tok))
                _oa = (_ov & -_ov) if _ov != 0 else _ba
            _ptr_align[_mgep_a.group(1)] = min(_ba, _oa)
            continue
        _mpbc_a = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+[^*]+\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+[^*]+\*$", _sa)
        if _mpbc_a and _mpbc_a.group(2) in _ptr_align:
            _ptr_align[_mpbc_a.group(1)] = _ptr_align[_mpbc_a.group(2)]
            continue
        _mls_a = re.match(r"^((?:%[a-zA-Z0-9_.]+\s*=\s*load\s+[^,]+,\s*[^*]+\*|store\s+[^,]+,\s*[^*]+\*)\s+(%[a-zA-Z0-9_.]+),\s*align\s+)(\d+)(.*)$", _sa)
        if _mls_a:
            _pref_a, _pr_a, _cur_al, _tail_a = _mls_a.group(1), _mls_a.group(2), int(_mls_a.group(3)), _mls_a.group(4)
            _ka = _ptr_align.get(_pr_a, 0)
            if _ka > _cur_al:
                new_work[_ia] = f"  {_pref_a}{_ka}{_tail_a}"
                changed = True

    # InstCombinerImpl::visitPHINode (0x231b7f0): canonicalize incoming block order of every
    # PHINode in a BasicBlock to match the first PHINode in that block.
    _first_phi_order: Optional[list[str]] = None
    for _ip, _lp in enumerate(new_work):
        _sp = _lp.strip()
        if not _sp:
            continue
        if re.match(r"^\d+:", _sp):
            _first_phi_order = None
            continue
        _mp = re.match(r"^(%[a-zA-Z0-9_.]+\s*=\s*phi\s+\S+)\s+(.+)$", _sp)
        if not _mp:
            continue
        _ppref, _pbody = _mp.group(1), _mp.group(2)
        _pairs = [(v.strip(), b) for v, b in re.findall(r"\[\s*([^,\]]+?)\s*,\s*(%\d+)\s*\]", _pbody)]
        if len(_pairs) < 2:
            continue
        _blks = [b for _, b in _pairs]
        if _first_phi_order is None:
            _first_phi_order = _blks
        elif _blks != _first_phi_order and len(_blks) == len(_first_phi_order) and len(set(_blks)) == len(_blks) and set(_blks) == set(_first_phi_order):
            _b2v = {b: v for v, b in _pairs}
            _reordered = ", ".join(f"[ {_b2v[b]}, {b} ]" for b in _first_phi_order)
            new_work[_ip] = f"  {_ppref} {_reordered}"
            changed = True

    if not changed:
        return ir_text, False

    new_work = _sweep_dead_arith(new_work)
    new_work = _renumber_function_lines(new_work)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(new_work) + suffix + ir_text[m.end() :]
    return new_ir, True
