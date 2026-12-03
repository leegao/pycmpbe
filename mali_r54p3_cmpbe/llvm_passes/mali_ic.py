"""MaliIC (slot_rva=0x02f73090, Mali::MaliIC::run=0x2325970) on Python LLVM-IR.

Implements the core InstCombiner transformations observed in libGLES_mali.so:
  - getPreferredVectorIndex (0x231d830): canonicalizes constant i32 vector
    indices on extractelement / insertelement to i64.
  - visitExtractElementInst (0x231d8f0): forwards extractelement(insertelement(v, x, i), i) -> x
    and looks through insertelement at a different lane (i != j).
  - visitMul: converts power-of-2 integer multiplies into shl [nuw] [nsw] using
    known-leading-zero-bits analysis.
  - visitZExt / visitShl: folds zext(zext x) -> zext x and narrows
    shl (zext x), C -> zext (shl x, C) when overflow is impossible.
  - visitBitCast / combineLoadToNewType: folds bitcast (load i32 (bitcast p to i32*)) to float
    into bitcast p to float* + load float.
  - ConstantFoldInstOperandsImpl (0x2b258e0): folds trivial algebraic identities.
  - Pure Bifrost/Valhall zero-arg intrinsic CSE.
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.llvm_passes.scalarizer import _renumber_body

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
_BITCAST_SCALAR_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(i\d+|float|half)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+|float|half)$"
)
_LOAD_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*load\s+(i\d+|float|half),\s*(i\d+|float|half)\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+)(.*)$"
)
_PTR_BITCAST_RE = re.compile(
    r"^(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(i\d+)\s+addrspace\((\d+)\)\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+(i\d+|float|half)\s+addrspace\((\d+)\)\*$"
)
_REG_RE = re.compile(r"%[a-zA-Z0-9_.]+")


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
                # Adding a small positive constant can carry at most 1 bit above max(lhs, imm)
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

    # Pass 4: Narrow shl (zext i32 X to i64), k -> zext (shl i32 X, k) to i64 when safe,
    # folding shl(shl(y, k1), k2) -> shl(y, k1+k2) and shl(add(shl(y, k1), c), k2) -> add(shl(y, k1+k2), c<<k2)
    lz = _compute_leading_zeros(work)
    uses = _count_uses(work)
    defs_by_reg: dict[str, int] = {}
    for idx, l in enumerate(work):
        md = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=", l)
        if md:
            defs_by_reg[md.group(1)] = idx

    tmp_idx = 0
    i = 0
    while i < len(work):
        s = work[i].strip()
        mb = _BINOP_CONST_RE.match(s)
        if mb and mb.group(2) == "shl" and mb.group(4) == "i64":
            dst, _, _, _, lhs, sh_s = mb.groups()
            k2 = int(sh_s)
            if lhs in defs_by_reg and uses.get(lhs, 0) == 1:
                z_idx = defs_by_reg[lhs]
                mz = _ZEXT_RE.match(work[z_idx].strip())
                if mz and int(mz.group(2)) == 32 and int(mz.group(4)) == 64:
                    inner_r = mz.group(3)
                    if inner_r in defs_by_reg and lz.get(inner_r, 0) >= k2:
                        in_line = work[defs_by_reg[inner_r]].strip()
                        mi_shl = _BINOP_CONST_RE.match(in_line)
                        if mi_shl and mi_shl.group(2) == "shl" and mi_shl.group(4) == "i32":
                            base_r = mi_shl.group(5)
                            k1 = int(mi_shl.group(6))
                            base_lz = lz.get(base_r, 0)
                            tot_k = k1 + k2
                            if base_lz >= tot_k:
                                nuw = " nuw" if base_lz >= tot_k else ""
                                nsw = " nsw" if base_lz > tot_k else ""
                                tmp_idx += 1
                                new_shl = f"%_ic{tmp_idx}"
                                work[z_idx] = f"  {new_shl} = shl{nuw}{nsw} i32 {base_r}, {tot_k}"
                                work[i] = f"  {dst} = zext i32 {new_shl} to i64"
                                changed = True
                                i += 1
                                continue
                        elif mi_shl and mi_shl.group(2) == "add" and mi_shl.group(4) == "i32":
                            add_lhs = mi_shl.group(5)
                            add_c = int(mi_shl.group(6))
                            if add_lhs in defs_by_reg:
                                al_match = _BINOP_CONST_RE.match(work[defs_by_reg[add_lhs]].strip())
                                if al_match and al_match.group(2) == "shl" and al_match.group(4) == "i32":
                                    base_r = al_match.group(5)
                                    k1 = int(al_match.group(6))
                                    base_lz = lz.get(base_r, 0)
                                    tot_k = k1 + k2
                                    if base_lz >= tot_k:
                                        nuw = " nuw" if base_lz >= tot_k else ""
                                        nsw = " nsw" if base_lz > tot_k else ""
                                        # Update the shared shl i32 base_r, k1 -> tot_k if only used here,
                                        # or emit scaled add directly.
                                        work[defs_by_reg[add_lhs]] = f"  {add_lhs} = shl{nuw}{nsw} i32 {base_r}, {tot_k}"
                                        work[defs_by_reg[inner_r]] = ""
                                        work[z_idx] = f"  {inner_r} = add i32 {add_lhs}, {add_c << k2}"
                                        work[i] = f"  {dst} = zext i32 {inner_r} to i64"
                                        changed = True
                                        i += 1
                                        continue
        i += 1
    work = [l for l in work if l]

    # Pass 5: Fold bitcast (load i32 (bitcast i8* p to i32*)) to float -> bitcast p to float* + load float
    uses = _count_uses(work)
    defs_by_reg = {}
    for idx, l in enumerate(work):
        md = re.match(r"^\s*(%[a-zA-Z0-9_.]+)\s*=", l)
        if md:
            defs_by_reg[md.group(1)] = idx

    bc_replacements: list[tuple[str, str]] = []
    for idx, l in enumerate(work):
        mbc = _BITCAST_SCALAR_RE.match(l.strip())
        if not mbc:
            continue
        bc_dst, src_ty, src_r, dst_ty = mbc.groups()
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
        # Only fold 32-bit <-> 32-bit (i32 <-> float)
        if {src_ty, dst_ty} == {"i32", "float"}:
            work[pbc_idx] = f"  {ptr_r} = bitcast {mpbc.group(2)} addrspace({mpbc.group(3)})* {mpbc.group(4)} to {dst_ty} addrspace({aspace})*"
            work[ld_idx] = f"  {ld_reg} = load {dst_ty}, {dst_ty} addrspace({aspace})* {ptr_r}{tail}"
            work[idx] = ""
            bc_replacements.append((bc_dst, ld_reg))
            changed = True

    work = [l for l in work if l]
    for old_r, new_v in bc_replacements:
        work = _replace_ssa(work, old_r, new_v)

    # Pass 6: Extract-of-insert forwarding, trivial integer identities, and pure zero-arg intrinsic CSE.
    inserts: dict[str, tuple[str, str, int]] = {}
    seen_pure_calls: dict[str, str] = {}
    new_work: list[str] = []
    replacements: list[tuple[str, str]] = []

    for l in work:
        s = l.strip()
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

        new_work.append(l)

    for old_r, new_v in replacements:
        new_work = _replace_ssa(new_work, old_r, new_v)

    if not changed:
        return ir_text, False

    new_work = _renumber_body(new_work)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(new_work) + suffix + ir_text[m.end() :]
    return new_ir, True
