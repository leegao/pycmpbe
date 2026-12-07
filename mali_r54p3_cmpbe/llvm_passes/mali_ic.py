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
            elif op == "xor" and imm >= 0 and lhs in lz:
                w = int(ty[1:])
                lz[dst] = min(lz[lhs], max(0, w - imm.bit_length()))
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
    dead_ops = ("shl ", "lshr ", "add ", "sub ", "mul ", "or ", "zext ", "fneg ", "fadd ", "fmul ", "bitcast ")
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


def _sink_single_bb_uses(work: list[str]) -> tuple[list[str], bool]:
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

    # Identify blocks with a single predecessor from "; preds = %X"
    single_pred: dict[str, str] = {}
    for bid, hdr, _ in blocks:
        if hdr:
            mp = re.search(r";\s*preds\s*=\s*(.+)$", hdr)
            if mp:
                preds = [p.strip().lstrip("%") for p in mp.group(1).split(",") if p.strip()]
                if len(preds) == 1:
                    single_pred[bid] = preds[0]

    if not single_pred:
        return work, False

    changed = False
    sinkable_pure = ("add ", "sub ", "mul ", "shl ", "lshr ", "ashr ", "and ", "or ", "xor ",
                     "zext ", "sext ", "trunc ", "bitcast ", "getelementptr ")

    while True:
        # Map every SSA reg -> (block_idx, line_idx) and collect uses per block_idx
        def_loc: dict[str, tuple[int, int]] = {}
        use_blocks: dict[str, set[int]] = {}
        use_counts: dict[str, int] = {}
        for bi, (_, _, body) in enumerate(blocks):
            for li, l in enumerate(body):
                s = l.strip()
                md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=(.+)$", s)
                rhs = md.group(2) if md else s
                if md:
                    def_loc[md.group(1)] = (bi, li)
                for tok in _REG_RE.findall(rhs):
                    use_blocks.setdefault(tok, set()).add(bi)
                    use_counts[tok] = use_counts.get(tok, 0) + 1

        sank_any = False
        for bi, (bid, _, body) in enumerate(blocks):
            # Scan backwards so consumers sink first, exposing their single-use operands
            for li in range(len(body) - 1, -1, -1):
                s = body[li].strip()
                md = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$", s)
                if not md:
                    continue
                reg, rhs = md.group(1), md.group(2)
                ub = use_blocks.get(reg)
                if not ub or len(ub) != 1:
                    continue
                tgt_bi = next(iter(ub))
                if tgt_bi == bi:
                    continue
                tgt_bid = blocks[tgt_bi][0]
                if single_pred.get(tgt_bid) != bid:
                    continue
                is_pure = rhs.startswith(sinkable_pure)
                is_load = rhs.startswith("load ")
                if not (is_pure or is_load):
                    continue
                if is_load:
                    # Ensure no store or side-effecting call after li in this block
                    later = body[li + 1 :]
                    if any(x.strip().startswith("store ") or "call void " in x for x in later):
                        continue
                # Move body[li] to the top of target block (after any PHI nodes)
                line_to_move = body.pop(li)
                tgt_body = blocks[tgt_bi][2]
                ins_pos = 0
                while ins_pos < len(tgt_body) and "= phi " in tgt_body[ins_pos]:
                    ins_pos += 1
                tgt_body.insert(ins_pos, line_to_move)
                sank_any = True
                changed = True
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
                        new_line = f"  {dst} = add nuw nsw {ty} {lhs}, {imm}"
                        if new_line != l:
                            work[i] = new_line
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

    # Pass 3b: Sink single-block-used instructions into single-predecessor successor blocks
    if not single_bb:
        work, sank = _sink_single_bb_uses(work)
        if sank:
            changed = True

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
        p7_out.append(line)
    new_work = p7_out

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
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr\s+inbounds\s+i8,\s*i8\*\s+(%[a-zA-Z0-9_.]+),\s*i64\s+(\S+)$",
            s,
        )
        if m_gep_thru and m_gep_thru.group(2) in alloca_i8_cast:
            arr_ty, base_a = alloca_i8_cast[m_gep_thru.group(2)]
            p7d_out.append(
                f"  {m_gep_thru.group(1)} = getelementptr inbounds {arr_ty}, {arr_ty}* {base_a}, i64 0, i64 {m_gep_thru.group(3)}"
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
    #   2. bitcast(select(c, bitcast(a), bitcast(b))) -> select(c, a, b)
    #   3. fptoui/fptosi.tz(fround.even(%x)) -> fptoui/fptosi.te(%x), and fptosi/fptoui.tz(trunc(%x)) -> %x
    #   4. shl(lshr(%x, k), k) -> and %x, -(1 << k) + known-trailing-zero-bits folding
    bc_defs: dict[str, tuple[str, str, str]] = {}
    sel_defs: dict[str, tuple[str, str, str, str]] = {}
    fround_defs: dict[str, str] = {}
    ftrunc_defs: dict[str, str] = {}
    lshr_defs: dict[str, tuple[str, int]] = {}
    tz_bits: dict[str, int] = {}

    for idx_g in range(len(new_work)):
        sg = new_work[idx_g].strip()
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
                        new_work = _replace_ssa(new_work, bdst, orig_r)
                        new_work[idx_g] = ""
                        changed = True
                        continue
                    new_work[idx_g] = f"  {bdst} = bitcast {orig_ty} {orig_r} to {bdty}"
                    bc_defs[bdst] = (orig_ty, orig_r, bdty)
                    changed = True
                    continue
            if bsrc in sel_defs:
                scond, sty, sv1, sv2 = sel_defs[bsrc]
                if sty == bsty and sv1 in bc_defs and sv2 in bc_defs:
                    t1, r1, m1 = bc_defs[sv1]
                    t2, r2, m2 = bc_defs[sv2]
                    if m1 == sty and m2 == sty and t1 == bdty and t2 == bdty:
                        new_work[idx_g] = f"  {bdst} = select i1 {scond}, {bdty} {r1}, {bdty} {r2}"
                        changed = True
                        continue
            bc_defs[bdst] = (bsty, bsrc, bdty)
            continue

        msel = re.match(
            r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+(%[a-zA-Z0-9_.]+),\s*\S+\s+(%[a-zA-Z0-9_.]+)$",
            sg,
        )
        if msel:
            sel_defs[msel.group(1)] = (msel.group(2), msel.group(3), msel.group(4), msel.group(5))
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

    # 4b. InstCombinerImpl::canonicalizeICmpPredicate:
    #   sle iN %x, C -> slt iN %x, C+1 (C != SMAX)
    #   sge iN %x, C -> sgt iN %x, C-1 (C != SMIN and C != 0)
    #   ule iN %x, C -> ult iN %x, C+1 (C != UMAX)
    #   uge iN %x, C -> ugt iN %x, C-1 (C != 0)
    for idx_c in range(len(new_work)):
        sc = new_work[idx_c].strip()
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
        "shl ", "lshr ", "add ", "sub ", "mul ", "or ", "xor ", "and ", "zext ",
        "fneg ", "fadd ", "fmul ", "bitcast ", "shufflevector ", "icmp ", "fcmp ", "select ",
    )
    _dead_pure_calls = (
        "@llvm.bifrost.sitofp.te.",
        "@llvm.bifrost.uitofp.te.",
        "@llvm.bifrost.fround.even.",
        "@llvm.trunc.",
        "@llvm.bifrost.get.buffer.of",
        "@llvm.bifrost.get.attribute.index",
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

    if not changed:
        return ir_text, False

    new_work = _sweep_dead_arith(new_work)
    new_work = _renumber_function_lines(new_work)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(new_work) + suffix + ir_text[m.end() :]
    return new_ir, True
