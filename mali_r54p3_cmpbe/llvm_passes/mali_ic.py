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
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+({_LOAD_TY_PAT}),\s*({_LOAD_TY_PAT})\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+)(.*)$"
)
_PTR_BITCAST_RE = re.compile(
    rf"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(i\d+)\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+({_LOAD_TY_PAT})\s+addrspace\((\d+)\)\*$"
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
    out: list[str] = []
    for l in lines:
        if "=" in l:
            lhs, rhs = l.split("=", 1)
            out.append(f"{lhs}={pat.sub(new_val, rhs)}")
        else:
            out.append(pat.sub(new_val, l))
    return out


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


def _compute_leading_zeros(lines: list[str]) -> dict[str, int]:
    """Track known leading zero bits for integer SSA values (computeKnownBits subset)."""
    lz: dict[str, int] = {}
    for l in lines:
        s = l.strip()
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
            continue
        ma = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*and\s+i(\d+)\s+\S+,\s*(\d+)$", s)
        if ma:
            dst, w, imm = ma.group(1), int(ma.group(2)), int(ma.group(3))
            lz[dst] = max(0, w - imm.bit_length())
    return lz


def _pow2_shift(n: int) -> Optional[int]:
    if n > 0 and (n & (n - 1)) == 0:
        return n.bit_length() - 1
    return None


def _sweep_dead_arith(lines: list[str]) -> list[str]:
    """Remove dead integer/float pure arithmetic left behind by InstCombine rewrites."""
    dead_ops = ("shl ", "lshr ", "add ", "sub ", "mul ", "or ", "zext ", "fneg ", "bitcast ")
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


def run_mali_ic(ir_text: str) -> tuple[str, bool]:
    """Run MaliIC instruction-combining rules on @__start."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    single_bb = not any(re.match(r"^\d+:", l.strip()) for l in raw_lines)

    changed = False
    work = list(raw_lines)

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
                    if rem_uses.get(add_lhs, 0) <= 1:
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

    if insert_before_idx:
        rebuilt: list[str] = []
        for idx, line in enumerate(work):
            if idx in insert_before_idx:
                rebuilt.extend(insert_before_idx[idx])
            if line:
                rebuilt.append(line)
        work = rebuilt
    else:
        work = [l for l in work if l]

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
        mld = _LOAD_RE.match(work[ld_idx].strip())
        if not mld or mld.group(2) != src_ty:
            continue
        ld_reg, _, _, aspace, ptr_r, tail = mld.groups()
        if ptr_r not in defs_by_reg or uses.get(ptr_r, 0) != 1:
            continue
        pbc_idx = defs_by_reg[ptr_r]
        mpbc = _PTR_BITCAST_RE.match(work[pbc_idx].strip())
        if not mpbc or mpbc.group(5) != src_ty or mpbc.group(6) != aspace:
            continue
        work[pbc_idx] = (
            f"  {ptr_r} = bitcast {mpbc.group(2)} addrspace({mpbc.group(3)})* "
            f"{mpbc.group(4)} to {dst_ty} addrspace({aspace})*"
        )
        work[ld_idx] = f"  {ld_reg} = load {dst_ty}, {dst_ty} addrspace({aspace})* {ptr_r}{tail}"
        work[idx] = ""
        bc_replacements.append((bc_dst, ld_reg))
        changed = True

    work = [l for l in work if l]
    for old_r, new_v in bc_replacements:
        work = _replace_ssa(work, old_r, new_v)

    # Pass 6: visitSelectInst (select i1 c, iN 1, iN 0 -> zext),
    # visitFAdd (fadd a, fneg b -> fsub a, b),
    # visitSub (sub C, ctlz/ctpop -> sub nsw C, ...),
    # extract-of-insert forwarding, trivial integer identities, and pure zero-arg CSE.
    uses = _count_uses(work)
    fneg_defs: dict[str, tuple[str, str, str]] = {}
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

        m_fn = _FNEG_RE.match(s)
        if m_fn:
            fneg_defs[m_fn.group(1)] = (m_fn.group(2), m_fn.group(3), m_fn.group(4))
            new_work.append(l)
            continue

        m_fa = _FADD_RE.match(s)
        if m_fa:
            dst, fmf, ty, a_s, b_s = m_fa.groups()
            a_s, b_s = a_s.strip(), b_s.strip()
            if b_s in fneg_defs and fneg_defs[b_s][1] == ty and uses.get(b_s, 0) == 1:
                new_work.append(f"  {dst} = fsub{fmf} {ty} {a_s}, {fneg_defs[b_s][2]}")
                changed = True
                continue
            if a_s in fneg_defs and fneg_defs[a_s][1] == ty and uses.get(a_s, 0) == 1:
                new_work.append(f"  {dst} = fsub{fmf} {ty} {b_s}, {fneg_defs[a_s][2]}")
                changed = True
                continue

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

    # Sweep dead bitcasts even if no other MaliIC rule fired
    _pre_len = len(new_work)
    new_work = _sweep_dead_arith(new_work)
    if len(new_work) != _pre_len:
        changed = True

    if not changed:
        return ir_text, False

    new_work = _sweep_dead_arith(new_work)
    new_work = _renumber_function_lines(new_work)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(new_work) + suffix + ir_text[m.end() :]
    return new_ir, True
