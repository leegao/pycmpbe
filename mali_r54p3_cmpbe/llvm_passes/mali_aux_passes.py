"""Auxiliary upstream Mali & LLVM NewPM passes attributed under DummyModulePass.

Implements exact structural equivalents of the 9 upstream passes observed in
libGLES_mali.so traces:
  1. Mali::MaliIncreaseAlignment::run (0x24647a0)
  2. eliminateDeadStores / DSEState (0x2934f3c)
  3. JumpThreadingPass::run / LazyValueInfoImpl (0x29541c8)
  4. Mali::MaliPerFragment::run (0x24904d0)
  5. Mali::ValhallPromotePrecision::run (0x1f967b0)
  6. Mali::MaliFindBestBlockFragment::run / FindBestBlock (0x244fe60)
  7. Mali::ValhallSIMDConv::run (0x1f9ab40)
  8. Mali::MaliAlphaInfo::run / MaliAlphaInfoImpl::processColor (0x2430850)
  9. Mali::MaliOptimizeBarrier::run (0x24880f0)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import (
    _BLOCK_HDR_RE,
    _DEF_RE,
    _REG_USE_RE,
    _compute_dominators,
    _is_trivially_dead_rhs,
    _renumber_function_lines,
)

_FN_RE = re.compile(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", re.S)
_UNCOND_BR_RE = re.compile(r"^br\s+label\s+%(\d+)$")
_COND_BR_RE = re.compile(r"^br\s+i1\s+([^,\s]+),\s*label\s+%(\d+),\s*label\s+%(\d+)$")
_PHI_RE = re.compile(r"^(%\d+)\s*=\s*phi\s+(.+?)\s+(\[.+\])$")
_PHI_PAIR_RE = re.compile(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]")


def _split_blocks(body: str) -> list[tuple[str, Optional[str], list[str]]]:
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    blocks: list[tuple[str, Optional[str], list[str]]] = []
    cur_lbl = "0"
    cur_hdr: Optional[str] = None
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
    return blocks


def _rebuild_ir(
    ir_text: str,
    match: re.Match[str],
    blocks: list[tuple[str, Optional[str], list[str]]],
    *,
    renumber: bool = True,
) -> str:
    flat: list[str] = []
    for _, hdr, insns in blocks:
        if hdr is not None:
            flat.append(hdr)
        flat.extend(f"  {x}" for x in insns)
    if renumber:
        flat = _renumber_function_lines(flat)
    return (
        ir_text[: match.start()]
        + match.group(1)
        + "\n".join(flat)
        + match.group(3)
        + ir_text[match.end() :]
    )


def _compute_preds(
    blocks: list[tuple[str, Optional[str], list[str]]],
) -> dict[str, list[str]]:
    preds: dict[str, list[str]] = {lbl: [] for lbl, _, _ in blocks}
    for lbl, _, insns in blocks:
        if not insns:
            continue
        term = insns[-1]
        mu = _UNCOND_BR_RE.match(term)
        if mu and mu.group(1) in preds:
            if lbl not in preds[mu.group(1)]:
                preds[mu.group(1)].append(lbl)
            continue
        mc = _COND_BR_RE.match(term)
        if mc:
            for tgt in (mc.group(2), mc.group(3)):
                if tgt in preds and lbl not in preds[tgt]:
                    preds[tgt].append(lbl)
    return preds


def _largest_pow2_divisor(n: int, cap: int = 32) -> int:
    if n == 0:
        return cap
    lowbit = abs(n) & -abs(n)
    return min(lowbit, cap)


def _type_byte_size(ty: str) -> int:
    t = ty.strip()
    mv = re.match(r"^<(\d+)\s*x\s*(.+)>$", t)
    if mv:
        return int(mv.group(1)) * _type_byte_size(mv.group(2))
    if t in ("i8", "i1"):
        return 1
    if t in ("i16", "half"):
        return 2
    if t in ("i32", "float"):
        return 4
    if t in ("i64", "double"):
        return 8
    return 4


_LOAD_ALIGN_RE = re.compile(
    r"^(%\d+\s*=\s*load\s+(?:volatile\s+)?.+?,\s*[^,]*?\baddrspace\((\d+)\)\*\s*(%\d+)(?:,\s*align\s+(\d+))?)(.*)$"
)
_LOAD_FLAT_ALIGN_RE = re.compile(
    r"^(%\d+\s*=\s*load\s+(?:volatile\s+)?.+?,\s*[^,]*?\*\s*(%\d+)(?:,\s*align\s+(\d+))?)(.*)$"
)
_STORE_ALIGN_RE = re.compile(
    r"^(store\s+(?:volatile\s+)?.+?,\s*[^,]*?\baddrspace\((\d+)\)\*\s*(%\d+)(?:,\s*align\s+(\d+))?)(.*)$"
)
_STORE_FLAT_ALIGN_RE = re.compile(
    r"^(store\s+(?:volatile\s+)?.+?,\s*[^,]*?\*\s*(%\d+)(?:,\s*align\s+(\d+))?)(.*)$"
)
_ALLOCA_ALIGN_RE = re.compile(r"^(%\d+)\s*=\s*alloca\s+([^,]+?)(?:,\s*align\s+(\d+))?$")
_GEP_RE = re.compile(
    r"^(%\d+)\s*=\s*getelementptr(?:\s+inbounds)?\s+([^,]+),\s*[^,]+?\s+(%\d+),\s*(.+)$"
)
_BITCAST_PTR_RE = re.compile(r"^(%\d+)\s*=\s*(?:bitcast|addrspacecast)\s+.+?\s+(%\d+)\s+to\s+.+$")
_INTTOPTR_RE = re.compile(r"^(%\d+)\s*=\s*inttoptr\s+i\d+\s+(%\d+)\s+to\s+.+$")
_ADD_CONST_RE = re.compile(
    r"^(%\d+)\s*=\s*add(?:\s+(?:nuw|nsw))*\s+i\d+\s+(%\d+),\s*(-?\d+)$"
)
_SHL_CONST_RE = re.compile(
    r"^(%\d+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i\d+\s+(%\d+),\s*(\d+)$"
)
_MUL_CONST_RE = re.compile(
    r"^(%\d+)\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+i\d+\s+(%\d+),\s*(-?\d+)$"
)


def run_mali_increase_alignment(ir_text: str) -> tuple[str, bool]:
    """Mali::MaliIncreaseAlignment::run (0x24647a0).

    Mirrors the disassembled pass in libGLES_mali.so:
      - Iterates all load (0x3b) and store (0x3c) instructions with addrspace <= 0xff.
      - Computes SCEV-equivalent known alignment of the pointer operand
        (SE->getSCEV + knownAlignmentLog2), clamped to 32 bytes (0x20).
      - Widens `, align N` in-place whenever new_align > cur_align.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    known_align: dict[str, int] = {}

    for _, _, insns in blocks:
        for ins in insns:
            ma = _ALLOCA_ALIGN_RE.match(ins)
            if ma:
                reg, ty, al = ma.group(1), ma.group(2), ma.group(3)
                known_align[reg] = min(int(al) if al else _type_byte_size(ty), 32)
                continue
            mbc = _BITCAST_PTR_RE.match(ins)
            if mbc and mbc.group(2) in known_align:
                known_align[mbc.group(1)] = known_align[mbc.group(2)]
                continue
            mitp = _INTTOPTR_RE.match(ins)
            if mitp and mitp.group(2) in known_align:
                known_align[mitp.group(1)] = known_align[mitp.group(2)]
                continue
            mshl = _SHL_CONST_RE.match(ins)
            if mshl:
                shift = int(mshl.group(3))
                known_align[mshl.group(1)] = min(1 << min(shift, 5), 32)
                continue
            mmul = _MUL_CONST_RE.match(ins)
            if mmul:
                c = int(mmul.group(3))
                base_al = known_align.get(mmul.group(2), 1)
                known_align[mmul.group(1)] = min(_largest_pow2_divisor(c * base_al, 32), 32)
                continue
            madd = _ADD_CONST_RE.match(ins)
            if madd:
                base_al = known_align.get(madd.group(2), 1)
                off_al = _largest_pow2_divisor(int(madd.group(3)), 32)
                known_align[madd.group(1)] = min(math.gcd(base_al, off_al), 32)
                continue
            mgep = _GEP_RE.match(ins)
            if mgep:
                dst, elem_ty, base_ptr, idx_part = (
                    mgep.group(1),
                    mgep.group(2).strip(),
                    mgep.group(3),
                    mgep.group(4),
                )
                base_al = known_align.get(base_ptr, 1)
                elem_sz = _type_byte_size(elem_ty)
                # Compute alignment of constant or known-aligned index offsets
                idxs = [x.strip() for x in idx_part.split(",")]
                step_al = base_al
                for idx_tok in idxs:
                    parts = idx_tok.split()
                    if len(parts) >= 2:
                        val = parts[-1]
                        if re.match(r"^-?\d+$", val):
                            byte_off = int(val) * elem_sz
                            step_al = math.gcd(step_al, _largest_pow2_divisor(byte_off, 32))
                        elif val in known_align:
                            step_al = math.gcd(step_al, min(known_align[val] * elem_sz, 32))
                        else:
                            step_al = math.gcd(step_al, _largest_pow2_divisor(elem_sz, 32))
                known_align[dst] = min(max(step_al, 1), 32)

    changed = False
    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        new_insns: list[str] = []
        for ins in insns:
            updated = ins
            for is_as, pat in (
                (True, _LOAD_ALIGN_RE),
                (False, _LOAD_FLAT_ALIGN_RE),
                (True, _STORE_ALIGN_RE),
                (False, _STORE_FLAT_ALIGN_RE),
            ):
                mm = pat.match(ins)
                if not mm:
                    continue
                if is_as:
                    addrspace = int(mm.group(2))
                    if addrspace > 0xFF:
                        break
                    ptr_reg = mm.group(3)
                    cur_al_s = mm.group(4)
                    tail = mm.group(5)
                else:
                    ptr_reg = mm.group(2)
                    cur_al_s = mm.group(3)
                    tail = mm.group(4)
                if ptr_reg not in known_align:
                    break
                cur_al = int(cur_al_s) if cur_al_s else 1
                new_al = min(known_align[ptr_reg], 32)
                if new_al > cur_al:
                    head = mm.group(1)
                    if cur_al_s is not None:
                        head = re.sub(r",\s*align\s+\d+$", f", align {new_al}", head)
                    else:
                        head = f"{head}, align {new_al}"
                    updated = head + tail
                    changed = True
                break
            new_insns.append(updated)
        blocks[b_idx] = (lbl, hdr, new_insns)

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=False), True


_STORE_LOC_RE = re.compile(
    r"^store\s+(?:volatile\s+)?(.+?)\s+[^,]+,\s*[^,]+?\s+(%\d+)(?:,|$)"
)
_LOAD_LOC_RE = re.compile(
    r"^%\d+\s*=\s*load\s+(?:volatile\s+)?(.+?),\s*[^,]+?\s+(%\d+)(?:,|$)"
)


def _is_dse_noop_intrinsic(ins: str) -> bool:
    return any(
        k in ins
        for k in (
            "@llvm.lifetime.start",
            "@llvm.lifetime.end",
            "@llvm.dbg.",
            "@llvm.assume",
        )
    )


def _is_dse_mem_terminator(ins: str) -> bool:
    if ins.startswith(("ret ", "ret", "unreachable", "fence ", "atomicrmw ", "cmpxchg ")):
        return True
    if ("call " in ins) and not _is_dse_noop_intrinsic(ins):
        md = _DEF_RE.match(ins)
        if md and _is_trivially_dead_rhs(md.group(2)):
            return False
        return True
    return False


def run_eliminate_dead_stores(ir_text: str) -> tuple[str, bool]:
    """eliminateDeadStores / DSEState (0x2934f3c).

    Mirrors LLVM Dead Store Elimination:
      - getLocForWrite: extracts (ptr_reg, byte_size) for non-volatile stores.
      - Intra-block backward scan: removes any store to `(ptr, size)` overwritten
        by a later store to the same `(ptr, size)` with no intervening read or
        memory terminator (`isMemTerminatorInst` / `isRemovable`).
      - End-of-function local alloca elimination (`isInvisibleToCallerAfterRet`):
        removes stores to non-escaping local `alloca` slots never loaded afterwards
        before `ret void`.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    local_allocas: set[str] = set()
    alloca_uses_non_store: set[str] = set()
    for _, _, insns in blocks:
        for ins in insns:
            ma = _ALLOCA_ALIGN_RE.match(ins)
            if ma:
                local_allocas.add(ma.group(1))
    # Track whether any local alloca escapes (used in anything other than direct load/store/lifetime)
    escaping_allocas: set[str] = set()
    for _, _, insns in blocks:
        for ins in insns:
            if _ALLOCA_ALIGN_RE.match(ins) or _is_dse_noop_intrinsic(ins):
                continue
            ms = _STORE_LOC_RE.match(ins)
            ml = _LOAD_LOC_RE.match(ins)
            for reg in _REG_USE_RE.findall(ins):
                if reg not in local_allocas:
                    continue
                if ms and ms.group(2) == reg and reg not in ins.split(",", 1)[0]:
                    continue
                if ml and ml.group(2) == reg:
                    alloca_uses_non_store.add(reg)
                    continue
                escaping_allocas.add(reg)

    changed = False
    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        kill_indices: set[int] = set()
        # Backward scan tracking live overwritten locations (ptr -> size)
        overwritten: dict[str, int] = {}
        ends_with_ret = bool(insns and insns[-1].startswith("ret"))
        seen_read_since_ret: set[str] = set()
        for i in range(len(insns) - 1, -1, -1):
            ins = insns[i]
            if _is_dse_noop_intrinsic(ins):
                continue
            if "volatile" in ins:
                overwritten.clear()
                seen_read_since_ret.update(local_allocas)
                continue
            ms = _STORE_LOC_RE.match(ins)
            if ms:
                sz = _type_byte_size(ms.group(1))
                ptr = ms.group(2)
                if ptr in overwritten and overwritten[ptr] >= sz:
                    kill_indices.add(i)
                    changed = True
                    continue
                if (
                    ends_with_ret
                    and ptr in local_allocas
                    and ptr not in escaping_allocas
                    and ptr not in seen_read_since_ret
                ):
                    kill_indices.add(i)
                    changed = True
                    continue
                overwritten[ptr] = max(overwritten.get(ptr, 0), sz)
                continue
            ml = _LOAD_LOC_RE.match(ins)
            if ml:
                ptr = ml.group(2)
                overwritten.pop(ptr, None)
                seen_read_since_ret.add(ptr)
                if ptr not in local_allocas:
                    # May alias any non-local pointer
                    for k in list(overwritten.keys()):
                        if k not in local_allocas:
                            overwritten.pop(k, None)
                continue
            if _is_dse_mem_terminator(ins):
                if not ins.startswith("ret"):
                    overwritten.clear()
                    seen_read_since_ret.update(local_allocas)
        if kill_indices:
            blocks[b_idx] = (lbl, hdr, [ins for idx, ins in enumerate(insns) if idx not in kill_indices])

    # DSEState::eliminateRedundantStoresOfExistingValues (upstream LLVM DeadStoreElimination.cpp):
    # Remove any non-volatile `store T %val, T addrspace(N)* %ptr` where `%val` was loaded from the
    # exact same `%ptr` (same type & addrspace) in a dominating block with no intervening clobbering
    # write (respecting `!alias.scope` / `!noalias`), then clean up any now-dead 0-use load.
    _b_order = [b[0] for b in blocks]
    _b_by_lbl = {b[0]: idx for idx, b in enumerate(blocks)}
    _preds: dict[str, list[str]] = {bl: [] for bl in _b_order}
    for _bl, _, _bins in blocks:
        if not _bins:
            continue
        _term = _bins[-1]
        _mu = _UNCOND_BR_RE.match(_term)
        if _mu and _mu.group(1) in _preds and _bl not in _preds[_mu.group(1)]:
            _preds[_mu.group(1)].append(_bl)
            continue
        _mc = _COND_BR_RE.match(_term)
        if _mc:
            for _tgt in (_mc.group(2), _mc.group(3)):
                if _tgt in _preds and _bl not in _preds[_tgt]:
                    _preds[_tgt].append(_bl)
    _dom: dict[str, set[str]] = {}
    if _b_order:
        _all_b = set(_b_order)
        _dom[_b_order[0]] = {_b_order[0]}
        for _bl in _b_order[1:]:
            _dom[_bl] = set(_all_b)
        _dom_ch = True
        while _dom_ch:
            _dom_ch = False
            for _bl in _b_order[1:]:
                _ps = [p for p in _preds[_bl] if p in _dom]
                _nd = (set.intersection(*(_dom[p] for p in _ps)) if _ps else set()) | {_bl}
                if _nd != _dom[_bl]:
                    _dom[_bl] = _nd
                    _dom_ch = True

    _DSE_LD_RE = re.compile(
        r"^(%\d+)\s*=\s*load\s+([^,]+),\s*[^,]+\s+addrspace\((\d+)\)\*\s+(%\d+)\b"
    )
    _DSE_ST_RE = re.compile(
        r"^store\s+([^,]+?)\s+(%\d+),\s*[^,]+\s+addrspace\((\d+)\)\*\s+(%\d+)\b"
    )
    _ASCOPE_RE = re.compile(r"!alias\.scope\s+(!\d+)")
    # Collect loads: reg -> (b_lbl, ins_idx, ty, aspace, ptr, alias_scope)
    _loads: dict[str, tuple[str, int, str, str, str, Optional[str]]] = {}
    for _bl, _, _bins in blocks:
        for _ii, _ins in enumerate(_bins):
            if "volatile" in _ins:
                continue
            _ml = _DSE_LD_RE.match(_ins)
            if _ml:
                _sm = _ASCOPE_RE.search(_ins)
                _loads[_ml.group(1)] = (
                    _bl, _ii, _ml.group(2).strip(), _ml.group(3), _ml.group(4),
                    _sm.group(1) if _sm else None,
                )

    def _dse_clobbers(ins: str, aspace: str, ptr: str, scope: Optional[str]) -> bool:
        if _is_dse_noop_intrinsic(ins):
            return False
        if ins.startswith("store "):
            _as_m = re.search(r"addrspace\((\d+)\)\*", ins)
            if _as_m and _as_m.group(1) != aspace:
                return False
            _ms2 = _DSE_ST_RE.match(ins)
            if _ms2:
                if _ms2.group(4) == ptr:
                    return True
                if scope is not None:
                    _sm2 = _ASCOPE_RE.search(ins)
                    if _sm2 and _sm2.group(1) != scope and "!noalias " in ins:
                        return False
            return True
        if _is_dse_mem_terminator(ins) and not ins.startswith("ret"):
            # Read-only / pure math intrinsics cannot write to memory
            if "call " in ins and any(
                k in ins
                for k in (
                    "@llvm.bifrost.sin.",
                    "@llvm.bifrost.cos.",
                    "@llvm.bifrost.sqrt.",
                    "@llvm.bifrost.rsqrt.",
                    "@llvm.bifrost.recip.",
                    "@llvm.bifrost.log2.",
                    "@llvm.bifrost.exp2.",
                    "@llvm.bifrost.ld.",
                    "@llvm.bifrost.tex.",
                    "@llvm.bifrost.cf.",
                    "@llvm.fma.",
                    "@llvm.fabs.",
                    "@llvm.maxnum.",
                    "@llvm.minnum.",
                    "@llvm.floor.",
                    "@llvm.ceil.",
                    "@llvm.trunc.",
                    "@llvm.round.",
                    "@llvm.sqrt.",
                    "@llvm.smax.",
                    "@llvm.smin.",
                    "@llvm.umax.",
                    "@llvm.umin.",
                )
            ):
                return False
            return True
        return False

    def _dse_path_clobbered(src_lbl: str, src_idx: int, dst_lbl: str, dst_idx: int, aspace: str, ptr: str, scope: Optional[str]) -> bool:
        if src_lbl == dst_lbl:
            return any(_dse_clobbers(blocks[_b_by_lbl[src_lbl]][2][k], aspace, ptr, scope) for k in range(src_idx + 1, dst_idx))
        if any(_dse_clobbers(ins, aspace, ptr, scope) for ins in blocks[_b_by_lbl[src_lbl]][2][src_idx + 1 :]):
            return True
        if any(_dse_clobbers(ins, aspace, ptr, scope) for ins in blocks[_b_by_lbl[dst_lbl]][2][:dst_idx]):
            return True
        # Backward walk from dst_lbl's preds stopping at src_lbl
        _seen = {src_lbl, dst_lbl}
        _work = [p for p in _preds.get(dst_lbl, []) if p not in _seen]
        while _work:
            _cur = _work.pop()
            if _cur in _seen:
                continue
            _seen.add(_cur)
            if any(_dse_clobbers(ins, aspace, ptr, scope) for ins in blocks[_b_by_lbl[_cur]][2]):
                return True
            for _p in _preds.get(_cur, []):
                if _p not in _seen:
                    _work.append(_p)
        return False

    _cand_dead_loads: set[str] = set()
    for _bi, (_bl, _hdr, _bins) in enumerate(blocks):
        _rm_idx: set[int] = set()
        for _ii, _ins in enumerate(_bins):
            if "volatile" in _ins:
                continue
            _ms = _DSE_ST_RE.match(_ins)
            if not _ms:
                continue
            _sty, _sval, _sas, _sptr = _ms.group(1).strip(), _ms.group(2), _ms.group(3), _ms.group(4)
            _lrec = _loads.get(_sval)
            if _lrec is None:
                continue
            _lbl_l, _idx_l, _lty, _las, _lptr, _lsc = _lrec
            if _lty != _sty or _las != _sas or _lptr != _sptr:
                continue
            if _lbl_l not in _dom.get(_bl, set()):
                continue
            if _lbl_l == _bl and _idx_l >= _ii:
                continue
            _ssm = _ASCOPE_RE.search(_ins)
            _sc = _lsc or (_ssm.group(1) if _ssm else None)
            if not _dse_path_clobbered(_lbl_l, _idx_l, _bl, _ii, _sas, _sptr, _sc):
                _rm_idx.add(_ii)
                _cand_dead_loads.add(_sval)
                changed = True
        if _rm_idx:
            blocks[_bi] = (_bl, _hdr, [x for k, x in enumerate(_bins) if k not in _rm_idx])

    if _cand_dead_loads:
        for _lreg in _cand_dead_loads:
            _pat = re.compile(rf"{re.escape(_lreg)}\b")
            _uses = 0
            _dloc: Optional[tuple[int, int]] = None
            for _bi, (_, _, _bins) in enumerate(blocks):
                for _ii, _ins in enumerate(_bins):
                    if _ins.startswith(_lreg + " = load "):
                        _dloc = (_bi, _ii)
                        _uses += len(_pat.findall(_ins.split("=", 1)[1]))
                    else:
                        _uses += len(_pat.findall(_ins))
            if _dloc is not None and _uses == 0:
                _bi, _ii = _dloc
                _bl, _hdr, _bins = blocks[_bi]
                blocks[_bi] = (_bl, _hdr, [x for k, x in enumerate(_bins) if k != _ii])
                changed = True

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True


def run_jump_threading(ir_text: str) -> tuple[str, bool]:
    """JumpThreadingPass::run (0x29541c8) + LazyValueInfoImpl.

    Mirrors LLVM JumpThreadingPass::processThreadableEdges /
    computeValueKnownInPredecessors:
      - Identifies blocks ending in `br i1 %cond, label %T, label %F` where
        `%cond` is a `phi i1` (or `icmp` of a `phi`) whose value is a known
        constant along at least one predecessor edge `P -> BB`.
      - When `BB` has no side-effecting instructions whose results escape,
        threads `P`'s terminator directly to `%T` (if true) or `%F` (if false)
        and updates PHI nodes in the target and `BB`.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    if len(blocks) <= 2:
        return ir_text, False

    changed = False
    while True:
        threaded = False
        by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}
        for b_idx, (b_lbl, b_hdr, b_insns) in enumerate(blocks):
            if b_idx == 0 or not b_insns:
                continue
            mc = _COND_BR_RE.match(b_insns[-1])
            if not mc:
                continue
            cond_reg, t_lbl, f_lbl = mc.group(1), mc.group(2), mc.group(3)
            if t_lbl == f_lbl or t_lbl not in by_lbl or f_lbl not in by_lbl:
                continue

            # Only thread through blocks containing PHIs + optional pure icmp + cond br
            phis: list[tuple[str, str, list[tuple[str, str]]]] = []
            cond_phi_map: Optional[dict[str, str]] = None
            non_phi_body: list[str] = []
            for ins in b_insns[:-1]:
                mp = _PHI_RE.match(ins)
                if mp:
                    pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                    phis.append((mp.group(1), mp.group(2), pairs))
                else:
                    non_phi_body.append(ins)

            # Case 1: cond_reg is directly a phi i1
            for pdst, pty, pairs in phis:
                if pdst == cond_reg and pty.strip() == "i1" and not non_phi_body:
                    cond_phi_map = {pl: v for v, pl in pairs}
                    break

            # Case 2: cond_reg = icmp eq/ne i32 %phi, K (LazyValueInfo known constant)
            if cond_phi_map is None and len(non_phi_body) == 1:
                mic = re.match(
                    rf"^{re.escape(cond_reg)}\s*=\s*icmp\s+(eq|ne|ugt|ult|sgt|slt)\s+i\d+\s+(%\d+),\s*(-?\d+)$",
                    non_phi_body[0],
                )
                if mic:
                    pred_op, src_phi, k_val = mic.group(1), mic.group(2), int(mic.group(3))
                    for pdst, _, pairs in phis:
                        if pdst == src_phi:
                            cmap: dict[str, str] = {}
                            for v, pl in pairs:
                                if re.match(r"^-?\d+$", v):
                                    iv = int(v)
                                    res = (
                                        (iv == k_val)
                                        if pred_op == "eq"
                                        else (iv != k_val)
                                        if pred_op == "ne"
                                        else ((iv & 0xFFFFFFFF) > (k_val & 0xFFFFFFFF))
                                        if pred_op == "ugt"
                                        else ((iv & 0xFFFFFFFF) < (k_val & 0xFFFFFFFF))
                                        if pred_op == "ult"
                                        else (iv > k_val)
                                        if pred_op == "sgt"
                                        else (iv < k_val)
                                    )
                                    cmap[pl] = "true" if res else "false"
                            if cmap:
                                cond_phi_map = cmap
                            break

            # Case 3: JumpThreadingPass::processBranchOnSameCond / LazyValueInfo
            # When b_lbl contains PHIs + at most BBDuplicateThreshold (6) pure duplicatable
            # instructions + `br i1 %cond, label %T, label %F` and %cond is known constant on
            # every predecessor edge P -> b_lbl, thread predecessor edges to %T / %F, merge
            # single-pred target blocks into their predecessor, and materialize escaping values
            # via SSAUpdater at T->begin().
            _can_dup_body = len(non_phi_body) <= 1 and all(
                not re.search(r"\b(call|store|load|atomicrmw|cmpxchg|fence|alloca)\b", ins)
                and re.match(r"^(%\S+)\s*=\s*", ins)
                for ins in non_phi_body
            )
            if cond_phi_map is None and _can_dup_body:
                # Compute incoming edge truth values for cond_reg from dominating branches
                preds_map = _compute_preds(blocks)
                b_preds = preds_map.get(b_lbl, [])
                if len(b_preds) == 2:
                    known_edge: dict[str, str] = {}
                    for pl in b_preds:
                        p_ins = blocks[by_lbl[pl]][2]
                        if not p_ins:
                            continue
                        mpc = _COND_BR_RE.match(p_ins[-1])
                        if mpc and mpc.group(1) == cond_reg:
                            if mpc.group(2) == b_lbl and mpc.group(3) != b_lbl:
                                known_edge[pl] = "true"
                            elif mpc.group(3) == b_lbl and mpc.group(2) != b_lbl:
                                known_edge[pl] = "false"
                        elif re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", p_ins[-1]):
                            # Single-predecessor block whose predecessor branches on cond_reg
                            pp_list = preds_map.get(pl, [])
                            if len(pp_list) == 1:
                                pp_ins = blocks[by_lbl[pp_list[0]]][2]
                                if pp_ins:
                                    mppc = _COND_BR_RE.match(pp_ins[-1])
                                    if mppc and mppc.group(1) == cond_reg:
                                        if mppc.group(2) == pl and mppc.group(3) != pl:
                                            known_edge[pl] = "true"
                                        elif mppc.group(3) == pl and mppc.group(2) != pl:
                                            known_edge[pl] = "false"
                    if len(known_edge) < 2:
                        dom_map2 = _compute_dominators([l for l, _, _ in blocks], preds_map)
                        for d_lbl in dom_map2.get(b_lbl, set()):
                            if d_lbl == b_lbl:
                                continue
                            d_ins = blocks[by_lbl[d_lbl]][2]
                            if not d_ins:
                                continue
                            mdc = _COND_BR_RE.match(d_ins[-1])
                            if not mdc or mdc.group(1) != cond_reg:
                                continue
                            dt, df = mdc.group(2), mdc.group(3)
                            if dt == df or preds_map.get(dt) != [d_lbl] or preds_map.get(df) != [d_lbl]:
                                continue
                            cand_ke2: dict[str, str] = {}
                            for pl in b_preds:
                                pl_doms = dom_map2.get(pl, set())
                                if dt in pl_doms:
                                    cand_ke2[pl] = "true"
                                elif df in pl_doms:
                                    cand_ke2[pl] = "false"
                            if len(cand_ke2) == 2 and set(cand_ke2.values()) == {"true", "false"}:
                                known_edge = cand_ke2
                                break
                    if len(known_edge) == 2 and set(known_edge.values()) == {"true", "false"}:
                        p_true = next(pl for pl, cv in known_edge.items() if cv == "true")
                        p_false = next(pl for pl, cv in known_edge.items() if cv == "false")
                        # Subcase 3a-both: both t_lbl and f_lbl have sole pred b_lbl and both
                        # p_true / p_false branch unconditionally to b_lbl -> thread both edges,
                        # merge t_lbl into p_true and f_lbl into p_false, and update SSA.
                        if (
                            preds_map.get(t_lbl) == [b_lbl]
                            and preds_map.get(f_lbl) == [b_lbl]
                            and re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", blocks[by_lbl[p_true]][2][-1])
                            and re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", blocks[by_lbl[p_false]][2][-1])
                            and not any(_PHI_RE.match(x) for x in blocks[by_lbl[t_lbl]][2])
                            and not any(_PHI_RE.match(x) for x in blocks[by_lbl[f_lbl]][2])
                        ):
                            dom_map_both = _compute_dominators([l for l, _, _ in blocks], preds_map)
                            dom_t = {l for l, ds in dom_map_both.items() if t_lbl in ds}
                            dom_f = {l for l, ds in dom_map_both.items() if f_lbl in ds}
                            b_phi_both: dict[str, tuple[str, str, str]] = {}
                            cand_dead_phis: set[str] = set()
                            for pdst, pty, pairs in phis:
                                vt = next((v for v, pl in pairs if pl == p_true), None)
                                vf = next((v for v, pl in pairs if pl == p_false), None)
                                if vt is not None and vf is not None:
                                    b_phi_both[pdst] = (vt, vf, pty)
                                    if vt.startswith("%"):
                                        cand_dead_phis.add(vt)
                                    if vf.startswith("%"):
                                        cand_dead_phis.add(vf)
                            pt_rmap = {pdst: vt for pdst, (vt, _, _) in b_phi_both.items()}
                            pf_rmap = {pdst: vf for pdst, (_, vf, _) in b_phi_both.items()}
                            def _sub_b(ins_s: str, rmp: dict[str, str]) -> str:
                                if not rmp:
                                    return ins_s
                                eqp = ins_s.find(" = ")
                                lhs = ins_s[: eqp + 3] if eqp != -1 else ""
                                rhs = ins_s[eqp + 3 :] if eqp != -1 else ins_s
                                return lhs + _REG_USE_RE.sub(lambda m0: rmp.get(m0.group(0), m0.group(0)), rhs)
                            cloned_pt: list[str] = []
                            cloned_pf: list[str] = []
                            both_ok = True
                            for ci, cins in enumerate(non_phi_body):
                                mc_d = re.match(r"^(%\S+)\s*=\s*(.+)$", cins)
                                if not mc_d:
                                    both_ok = False
                                    break
                                orig_r = mc_d.group(1)
                                rt = f"%_jtbt_{b_lbl}_{ci}"
                                rf = f"%_jtbf_{b_lbl}_{ci}"
                                cloned_pt.append(_sub_b(f"{rt} = {mc_d.group(2)}", pt_rmap))
                                cloned_pf.append(_sub_b(f"{rf} = {mc_d.group(2)}", pf_rmap))
                                pt_rmap[orig_r] = rt
                                pf_rmap[orig_r] = rf
                            if both_ok:
                                pt_idx = by_lbl[p_true]
                                pf_idx = by_lbl[p_false]
                                t_ins_b = [_sub_b(x, pt_rmap) for x in blocks[by_lbl[t_lbl]][2]]
                                f_ins_b = [_sub_b(x, pf_rmap) for x in blocks[by_lbl[f_lbl]][2]]
                                blocks[pt_idx] = (blocks[pt_idx][0], blocks[pt_idx][1], blocks[pt_idx][2][:-1] + cloned_pt + t_ins_b)
                                blocks[pf_idx] = (blocks[pf_idx][0], blocks[pf_idx][1], blocks[pf_idx][2][:-1] + cloned_pf + f_ins_b)
                                # Rewrite uses in dom_t / dom_f and update successor PHIs referencing t_lbl/f_lbl
                                out_uses: set[str] = set()
                                join_cands: list[tuple[int, str, str]] = []
                                for oi, (ol, oh, oins) in enumerate(blocks):
                                    if ol in (b_lbl, t_lbl, f_lbl):
                                        continue
                                    if ol in dom_t:
                                        oins2 = [_sub_b(x, pt_rmap) for x in oins]
                                    elif ol in dom_f:
                                        oins2 = [_sub_b(x, pf_rmap) for x in oins]
                                    else:
                                        oins2 = list(oins)
                                        for x in oins2:
                                            eqp = x.find(" = ")
                                            rhs = x[eqp + 3 :] if eqp != -1 else x
                                            out_uses.update(_REG_USE_RE.findall(rhs))
                                        # Check if ol is a join block with one pred in dom_t and one in dom_f
                                        ops = preds_map.get(ol, [])
                                        if len(ops) == 2:
                                            pt_j = next((p0 for p0 in ops if p0 in dom_t or p0 == p_true), None)
                                            pf_j = next((p0 for p0 in ops if p0 in dom_f or p0 == p_false), None)
                                            if pt_j and pf_j and pt_j != pf_j:
                                                join_cands.append((oi, pt_j, pf_j))
                                    # Update PHI labels t_lbl -> p_true, f_lbl -> p_false
                                    oins3 = []
                                    for x in oins2:
                                        mpo = _PHI_RE.match(x)
                                        if mpo:
                                            opairs = [(v.strip(), p_true if p0 == t_lbl else (p_false if p0 == f_lbl else p0)) for v, p0 in _PHI_PAIR_RE.findall(mpo.group(3))]
                                            ptxt = ", ".join(f"[ {v}, %{p0} ]" for v, p0 in opairs)
                                            oins3.append(f"{mpo.group(1)} = phi {mpo.group(2)} {ptxt}")
                                        else:
                                            oins3.append(x)
                                    oh2 = oh
                                    if oh2:
                                        oh2 = re.sub(rf"%{re.escape(t_lbl)}\b", f"%{p_true}", oh2)
                                        oh2 = re.sub(rf"%{re.escape(f_lbl)}\b", f"%{p_false}", oh2)
                                    blocks[oi] = (ol, oh2, oins3)
                                # SSAUpdater: insert PHIs at join block for any b_lbl PHI escaping outside dom_t | dom_f
                                escaping_b = [pdst for pdst, _, _ in phis if pdst in out_uses and pdst in b_phi_both]
                                if escaping_b and join_cands:
                                    ji, pt_j, pf_j = join_cands[0]
                                    jl, jh, jins = blocks[ji]
                                    # Preserve existing PHI pred order in jl
                                    j_order = [pf_j, pt_j]
                                    for x in jins:
                                        mpj = _PHI_RE.match(x)
                                        if mpj:
                                            j_order = [p0 for _, p0 in _PHI_PAIR_RE.findall(mpj.group(3))]
                                            break
                                    prep_j: list[str] = []
                                    for pdst in escaping_b:
                                        vt, vf, pty = b_phi_both[pdst]
                                        v_by_p = {pt_j: vt, pf_j: vf}
                                        ptxt = ", ".join(f"[ {v_by_p[p0]}, %{p0} ]" for p0 in j_order if p0 in v_by_p)
                                        prep_j.insert(0, f"{pdst} = phi {pty} {ptxt}")
                                    blocks[ji] = (jl, jh, prep_j + jins)
                                # Place merged p_true at t_lbl's slot and drop b_lbl, f_lbl.
                                # LLVM MergeBasicBlockIntoOnlyPred merges p_true into t_lbl and calls
                                # p_true->replaceAllUsesWith(t_lbl), reversing p_true's predecessor use-list.
                                pt_l, pt_h, pt_ins = blocks[pt_idx]
                                if pt_h:
                                    pt_h_preds = re.findall(r"%(\d+)", pt_h)
                                    if len(pt_h_preds) >= 2:
                                        pt_h = f"{pt_l}: ; preds = " + ", ".join(f"%{p}" for p in reversed(pt_h_preds))
                                pt_blk = (pt_l, pt_h, pt_ins)
                                new_blks_both = []
                                for blk in blocks:
                                    if blk[0] in (b_lbl, f_lbl, p_true):
                                        continue
                                    if blk[0] == t_lbl:
                                        new_blks_both.append(pt_blk)
                                    else:
                                        new_blks_both.append(blk)
                                blocks = new_blks_both
                                # RecursivelyDeleteDeadPHINode on cand_dead_phis
                                used_after: set[str] = set()
                                for _, _, bins_a in blocks:
                                    for ins_a in bins_a:
                                        eqp = ins_a.find(" = ")
                                        rhs = ins_a[eqp + 3 :] if eqp != -1 else ins_a
                                        used_after.update(_REG_USE_RE.findall(rhs))
                                dead_cands = cand_dead_phis - used_after
                                if dead_cands:
                                    for bi_d, (bl_d, bh_d, bins_d) in enumerate(blocks):
                                        nb_d = [x for x in bins_d if not (_PHI_RE.match(x) and _PHI_RE.match(x).group(1) in dead_cands)]
                                        if len(nb_d) != len(bins_d):
                                            blocks[bi_d] = (bl_d, bh_d, nb_d)
                                changed = True
                                threaded = True
                                break
                        # Check that one target (say t_lbl) is the merge block and the other (f_lbl)
                        # has sole pred b_lbl and branches unconditionally to t_lbl (or symmetric).
                        for main_t, side_t, p_main, p_side in (
                            (t_lbl, f_lbl, p_true, p_false),
                            (f_lbl, t_lbl, p_false, p_true),
                        ):
                            st_preds = preds_map.get(side_t, [])
                            st_ins = blocks[by_lbl[side_t]][2]
                            if (
                                st_preds == [b_lbl]
                                and st_ins
                                and re.match(rf"^br\s+label\s+%{re.escape(main_t)}\b", st_ins[-1])
                                and not any(_PHI_RE.match(x) for x in st_ins[:-1])
                                and re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", blocks[by_lbl[p_side]][2][-1])
                            ):
                                # Map each PHI in b_lbl -> (val_from_p_main, val_from_p_side, pty)
                                b_phi_info: dict[str, tuple[str, str, str]] = {}
                                for pdst, pty, pairs in phis:
                                    v_pm = next((v for v, pl in pairs if pl == p_main), None)
                                    v_ps = next((v for v, pl in pairs if pl == p_side), None)
                                    if v_pm is not None and v_ps is not None:
                                        b_phi_info[pdst] = (v_pm, v_ps, pty)

                                def _subst_regs(ins_str: str, rmap: dict[str, str]) -> str:
                                    if not rmap:
                                        return ins_str
                                    eqp = ins_str.find(" = ")
                                    lhs = ins_str[: eqp + 3] if eqp != -1 else ""
                                    rhs = ins_str[eqp + 3 :] if eqp != -1 else ins_str
                                    rhs = _REG_USE_RE.sub(lambda m0: rmap.get(m0.group(0), m0.group(0)), rhs)
                                    return lhs + rhs

                                def _infer_inst_type(ins_str: str) -> Optional[str]:
                                    m_bc = re.match(r"^%\S+\s*=\s*(?:bitcast|zext|sext|trunc|fpext|fptrunc|fptosi|fptoui|sitofp|uitofp|inttoptr|ptrtoint)\s+.+?\s+to\s+(.+)$", ins_str)
                                    if m_bc:
                                        return m_bc.group(1).strip()
                                    m_bin = re.match(r"^%\S+\s*=\s*(?:add|sub|mul|udiv|sdiv|urem|srem|shl|lshr|ashr|and|or|xor|fadd|fsub|fmul|fdiv|frem|fneg)\s+(?:(?:nsw|nuw|exact|fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|malinnan)\s+)*(\S+(?:\s*<[^>]+>)?)\s+", ins_str)
                                    if m_bin:
                                        return m_bin.group(1).strip()
                                    m_cmp = re.match(r"^%\S+\s*=\s*(?:icmp|fcmp)\b", ins_str)
                                    if m_cmp:
                                        return "i1"
                                    m_sel = re.match(r"^%\S+\s*=\s*select\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|malinnan)\s+)*i1\s+\S+,\s*(\S+(?:\s*<[^>]+>)?)\s+", ins_str)
                                    if m_sel:
                                        return m_sel.group(1).strip()
                                    return None

                                cloned_body_info: list[tuple[str, str, str, str]] = []
                                if non_phi_body:
                                    # Verify all non-phi instructions have inferable types if escaping
                                    ps_rmap = {pdst: v_ps for pdst, (_, v_ps, _) in b_phi_info.items()}
                                    pm_rmap = {}
                                    cloned_ps_ins: list[str] = []
                                    kept_b_ins: list[str] = []
                                    dup_ok = True
                                    _threaded_main = (main_t == t_lbl)
                                    kept_b_phis: list[str] = []
                                    kept_phi_reg: dict[str, str] = {}
                                    for pi_k, (pdst, pty, pairs) in enumerate(phis):
                                        if pdst in b_phi_info:
                                            v_pm = b_phi_info[pdst][0]
                                            if _threaded_main:
                                                # Threaded p_true=p_main -> b_lbl.thread -> main_t: cloned block has no 1-pred PHIs
                                                kept_phi_reg[pdst] = v_pm
                                            else:
                                                # Threaded p_true=p_side -> side_t: original b_lbl keeps 1-pred PHIs until DCEPass
                                                kreg = f"%_jtkp_{b_lbl}_{pi_k}"
                                                kept_phi_reg[pdst] = kreg
                                                kept_b_phis.append(f"{kreg} = phi {pty} [ {v_pm}, %{p_main} ]")
                                    pm_rmap = dict(kept_phi_reg)
                                    for ci, cins in enumerate(non_phi_body):
                                        mc_def = re.match(r"^(%\S+)\s*=\s*(.+)$", cins)
                                        ity = _infer_inst_type(cins)
                                        if not mc_def or not ity:
                                            dup_ok = False
                                            break
                                        orig_reg = mc_def.group(1)
                                        clone_reg = f"%_jt_{b_lbl}_{ci}"
                                        ps_ins_str = _subst_regs(f"{clone_reg} = {mc_def.group(2)}", ps_rmap)
                                        cloned_ps_ins.append(ps_ins_str)
                                        ps_rmap[orig_reg] = clone_reg
                                        kept_reg = f"%_jtb_{b_lbl}_{ci}"
                                        kept_b_ins.append(_subst_regs(f"{kept_reg} = {mc_def.group(2)}", pm_rmap))
                                        pm_rmap[orig_reg] = kept_reg
                                        cloned_body_info.append((orig_reg, ity, kept_reg, clone_reg))
                                    if not dup_ok:
                                        continue
                                    # 1. Keep b_lbl as single-pred threaded block from p_main -> main_t (preserving 1-pred PHIs)
                                    blocks[b_idx] = (b_lbl, f"{b_lbl}: ; preds = %{p_main}", kept_b_phis + kept_b_ins + [f"br label %{main_t}"])
                                    # 2. Clone non_phi_body + merge side_t into p_side (substituting b_lbl defs in st_ins)
                                    ps_idx = by_lbl[p_side]
                                    ps_l, ps_h, ps_ins = blocks[ps_idx]
                                    st_ins_subst = [_subst_regs(x, ps_rmap) for x in st_ins]
                                    blocks[ps_idx] = (ps_l, ps_h, ps_ins[:-1] + cloned_ps_ins + st_ins_subst)
                                    main_pred_lbl = b_lbl
                                else:
                                    # 1. Redirect p_main: b_lbl -> main_t
                                    pm_idx = by_lbl[p_main]
                                    pm_l, pm_h, pm_ins = blocks[pm_idx]
                                    blocks[pm_idx] = (
                                        pm_l,
                                        pm_h,
                                        pm_ins[:-1] + [re.sub(rf"label\s+%{re.escape(b_lbl)}\b", f"label %{main_t}", pm_ins[-1])],
                                    )
                                    # 2. Merge side_t into p_side (MergeBlockIntoPredecessor), substituting b_lbl PHIs
                                    ps_rmap = {pdst: v_ps for pdst, (_, v_ps, _) in b_phi_info.items()}
                                    pm_rmap = {pdst: v_pm for pdst, (v_pm, _, _) in b_phi_info.items()}
                                    ps_idx = by_lbl[p_side]
                                    ps_l, ps_h, ps_ins = blocks[ps_idx]
                                    st_ins_subst = [_subst_regs(x, ps_rmap) for x in st_ins]
                                    blocks[ps_idx] = (ps_l, ps_h, ps_ins[:-1] + st_ins_subst)
                                    main_pred_lbl = p_main

                                # 3. Update existing PHIs in main_t (LLVM removeIncomingValue swaps last into removed slot, then appends new)
                                mt_idx = by_lbl[main_t]
                                mt_l, mt_h, mt_ins = blocks[mt_idx]
                                new_mt_phis: list[str] = []
                                mt_rest_idx = 0
                                for mi, mins in enumerate(mt_ins):
                                    mpm = _PHI_RE.match(mins)
                                    if not mpm:
                                        mt_rest_idx = mi
                                        break
                                    mpairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpm.group(3))]
                                    # Replace side_t -> p_side (substituting ps_rmap).
                                    # When main_pred_lbl == b_lbl, keep b_lbl in-place; otherwise remove b_lbl and append main_pred_lbl.
                                    _pm_uncond = (main_pred_lbl == b_lbl and main_t != t_lbl) or (main_pred_lbl != b_lbl and bool(re.match(rf"^br\s+label\s+%{re.escape(main_t)}\b", blocks[by_lbl[p_main]][2][-1])))
                                    if _pm_uncond:
                                        upd_pairs = [
                                            (
                                                ps_rmap.get(v, v) if pl == side_t else (pm_rmap.get(v, v) if pl == b_lbl else v),
                                                p_side if pl == side_t else (main_pred_lbl if pl == b_lbl else pl),
                                            )
                                            for v, pl in mpairs
                                        ]
                                    else:
                                        val_from_b = next((v for v, pl in mpairs if pl == b_lbl), None)
                                        upd_pairs = [
                                            (ps_rmap.get(v, v) if pl == side_t else v, p_side if pl == side_t else pl)
                                            for v, pl in mpairs
                                            if pl != b_lbl
                                        ]
                                        if val_from_b is not None:
                                            res_v = pm_rmap.get(val_from_b, val_from_b)
                                            upd_pairs.append((res_v, main_pred_lbl))
                                    ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in upd_pairs)
                                    new_mt_phis.append(f"{mpm.group(1)} = phi {mpm.group(2)} {ptxt}")
                                else:
                                    mt_rest_idx = len(mt_ins)

                                # 4. Determine which b_lbl values still have uses outside b_lbl / side_t (excluding updated main_t PHIs)
                                rem_uses: set[str] = set()
                                for oi, (olbl, _, oins) in enumerate(blocks):
                                    if olbl in (b_lbl, side_t):
                                        continue
                                    scan_ins = (new_mt_phis + mt_ins[mt_rest_idx:]) if olbl == main_t else oins
                                    for ins_o in scan_ins:
                                        eqp = ins_o.find(" = ")
                                        rhs_o = ins_o[eqp + 3 :] if eqp != -1 else ins_o
                                        rem_uses.update(_REG_USE_RE.findall(rhs_o))

                                # SSAUpdater prepends each needed PHI at main_t->begin() in original order -> reversed at top!
                                prepended_phis: list[str] = []
                                for pdst, pty, pairs in phis:
                                    if pdst in rem_uses and pdst in b_phi_info:
                                        v_pm, v_ps, _ = b_phi_info[pdst]
                                        if non_phi_body:
                                            if main_t == t_lbl:
                                                ptxt = f"[ {v_ps}, %{p_side} ], [ {pm_rmap.get(pdst, v_pm)}, %{main_pred_lbl} ]"
                                            else:
                                                ptxt = f"[ {pm_rmap.get(pdst, v_pm)}, %{main_pred_lbl} ], [ {v_ps}, %{p_side} ]"
                                        elif bool(re.match(rf"^br\s+label\s+%{re.escape(main_t)}\b", blocks[by_lbl[p_main]][2][-1])):
                                            ptxt = f"[ {v_pm}, %{main_pred_lbl} ], [ {v_ps}, %{p_side} ]"
                                        else:
                                            ptxt = f"[ {v_ps}, %{p_side} ], [ {v_pm}, %{p_main} ]"
                                        prepended_phis.insert(0, f"{pdst} = phi {pty} {ptxt}")
                                for orig_reg, ity, kept_reg, clone_reg in cloned_body_info:
                                    if orig_reg in rem_uses:
                                        if main_t == t_lbl:
                                            ptxt = f"[ {clone_reg}, %{p_side} ], [ {kept_reg}, %{main_pred_lbl} ]"
                                        else:
                                            ptxt = f"[ {kept_reg}, %{main_pred_lbl} ], [ {clone_reg}, %{p_side} ]"
                                        prepended_phis.insert(0, f"{orig_reg} = phi {ity} {ptxt}")

                                new_mt_preds = [main_pred_lbl if pr == b_lbl else (p_side if pr == side_t else pr) for pr in preds_map.get(main_t, [])]
                                new_mt_hdr = f"{mt_l}: ; preds = " + ", ".join(f"%{pr}" for pr in new_mt_preds)
                                blocks[mt_idx] = (mt_l, new_mt_hdr, prepended_phis + new_mt_phis + mt_ins[mt_rest_idx:])
                                # 5. Remove dead blocks
                                drop_set = {side_t} if non_phi_body else {b_lbl, side_t}
                                blocks = [blk for blk in blocks if blk[0] not in drop_set]
                                changed = True
                                threaded = True
                                break
                        if threaded:
                            break
                elif len(b_preds) >= 3:
                    # Case 3b: Multi-predecessor JumpThreadingPass::processBranchOnSameCond
                    # when a dominating branch `br i1 cond_reg, label %dt, label %df` determines
                    # cond_reg on every predecessor edge of b_lbl, with exactly one predecessor
                    # p_solo taking solo_t and all others taking other_t.
                    dom_map = _compute_dominators([l for l, _, _ in blocks], preds_map)
                    known_edge_m: dict[str, str] = {}
                    for d_lbl in dom_map.get(b_lbl, set()):
                        if d_lbl == b_lbl:
                            continue
                        d_ins = blocks[by_lbl[d_lbl]][2]
                        if not d_ins:
                            continue
                        mdc = _COND_BR_RE.match(d_ins[-1])
                        if not mdc or mdc.group(1) != cond_reg:
                            continue
                        dt, df = mdc.group(2), mdc.group(3)
                        if dt == df:
                            continue
                        if preds_map.get(dt) != [d_lbl] or preds_map.get(df) != [d_lbl]:
                            continue
                        cand_ke: dict[str, str] = {}
                        for pl in b_preds:
                            pl_doms = dom_map.get(pl, set())
                            if dt in pl_doms:
                                cand_ke[pl] = "true"
                            elif df in pl_doms:
                                cand_ke[pl] = "false"
                        if len(cand_ke) == len(b_preds):
                            known_edge_m = cand_ke
                            break
                    if len(known_edge_m) == len(b_preds):
                        t_preds = [pl for pl in b_preds if known_edge_m[pl] == "true"]
                        f_preds = [pl for pl in b_preds if known_edge_m[pl] == "false"]
                        solo_cfg = None
                        if len(t_preds) == 1 and len(f_preds) >= 2:
                            solo_cfg = (t_preds[0], t_lbl, f_lbl, f_preds)
                        elif len(f_preds) == 1 and len(t_preds) >= 2:
                            solo_cfg = (f_preds[0], f_lbl, t_lbl, t_preds)
                        if solo_cfg is not None:
                            p_solo, solo_t, other_t, rem_preds = solo_cfg
                            st_ins = blocks[by_lbl[solo_t]][2]
                            ot_ins = blocks[by_lbl[other_t]][2]
                            ps_ins = blocks[by_lbl[p_solo]][2]
                            m_st_br = re.match(r"^br\s+label\s+%(\d+)$", st_ins[-1]) if st_ins else None
                            if (
                                preds_map.get(solo_t) == [b_lbl]
                                and preds_map.get(other_t) == [b_lbl]
                                and m_st_br
                                and m_st_br.group(1) in by_lbl
                                and ps_ins
                                and re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", ps_ins[-1])
                                and not any(_PHI_RE.match(x) for x in st_ins[:-1])
                                and not any(_PHI_RE.match(x) for x in ot_ins[:-1])
                            ):
                                join_lbl = m_st_br.group(1)
                                # Find max numeric reg currently in function for fresh SSAUpdater PHIs
                                max_r = 0
                                for _, _, bins_r in blocks:
                                    for ins_r in bins_r:
                                        for tok_r in _REG_USE_RE.findall(ins_r):
                                            rv = int(tok_r[1:])
                                            if rv > max_r:
                                                max_r = rv
                                next_r = max_r + 1000

                                # Map b_lbl PHI -> val from p_solo
                                solo_phi_val: dict[str, str] = {}
                                for pdst, _, pairs in phis:
                                    for v, pl in pairs:
                                        if pl == p_solo:
                                            solo_phi_val[pdst] = v
                                            break

                                # 1. Merge solo_t into p_solo (substituting any b_lbl PHI uses with solo_phi_val)
                                def _sub_regs(line: str, repl: dict[str, str]) -> str:
                                    if not repl:
                                        return line
                                    return _REG_USE_RE.sub(lambda mm: repl.get(mm.group(0), mm.group(0)), line)

                                # Place merged p_solo+solo_t at solo_t's position (matching LLVM
                                # MergeBlockIntoPredecessor / block list order when p_solo is moved).
                                ps_idx = by_lbl[p_solo]
                                st_idx = by_lbl[solo_t]
                                ps_l, ps_h, ps_ins0 = blocks[ps_idx]
                                merged_st = [_sub_regs(x, solo_phi_val) for x in st_ins]
                                blocks[st_idx] = (ps_l, ps_h, ps_ins0[:-1] + merged_st)
                                blocks[ps_idx] = (solo_t, "", [])

                                # 2. Remove p_solo from b_lbl PHIs (LLVM removeIncomingValue swaps last
                                #    entry into removed slot), folding trivial PHIs whose remaining
                                #    incoming values are all identical, and merge other_t into b_lbl.
                                new_b_phis: list[str] = []
                                trivial_b_phi: dict[str, str] = {}
                                for pdst, pty, pairs in phis:
                                    upd = list(pairs)
                                    for idx_p in range(len(upd)):
                                        if upd[idx_p][1] == p_solo:
                                            upd[idx_p] = upd[-1]
                                            upd.pop()
                                            break
                                    uniq_v = {v for v, _ in upd if v != pdst}
                                    if len(uniq_v) == 1:
                                        trivial_b_phi[pdst] = next(iter(uniq_v))
                                    else:
                                        ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in upd)
                                        new_b_phis.append(f"{pdst} = phi {pty} {ptxt}")
                                new_b_preds = [pr for pr in b_preds if pr != p_solo]
                                new_b_hdr = f"{b_lbl}: ; preds = " + ", ".join(f"%{pr}" for pr in new_b_preds)
                                blocks[b_idx] = (b_lbl, new_b_hdr, new_b_phis + ot_ins)

                                # Update any PHIs/headers in other_t's successors: other_t -> b_lbl
                                for oi, (olbl, ohdr, oins) in enumerate(blocks):
                                    if olbl in (solo_t, other_t):
                                        continue
                                    o_changed = False
                                    new_oins = list(oins)
                                    for ii_o, ins_o in enumerate(new_oins):
                                        mpo = _PHI_RE.match(ins_o)
                                        if not mpo:
                                            break
                                        opairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpo.group(3))]
                                        if any(pl == other_t for _, pl in opairs):
                                            opairs = [(v, b_lbl if pl == other_t else pl) for v, pl in opairs]
                                            ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in opairs)
                                            new_oins[ii_o] = f"{mpo.group(1)} = phi {mpo.group(2)} {ptxt}"
                                            o_changed = True
                                    new_ohdr = ohdr
                                    if ohdr and re.search(rf"%{re.escape(other_t)}\b", ohdr):
                                        new_ohdr = re.sub(rf"%{re.escape(other_t)}\b", f"%{b_lbl}", ohdr)
                                        o_changed = True
                                    if o_changed:
                                        blocks[oi] = (olbl, new_ohdr, new_oins)

                                # 3. Update join_lbl existing PHIs: solo_t -> p_solo, and get pred order
                                j_idx = by_lbl[join_lbl]
                                j_l, j_h, j_ins = blocks[j_idx]
                                new_j_phis: list[str] = []
                                j_rest_idx = 0
                                join_pred_order: list[str] = []
                                for ji, jins in enumerate(j_ins):
                                    mpj = _PHI_RE.match(jins)
                                    if not mpj:
                                        j_rest_idx = ji
                                        break
                                    jpairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpj.group(3))]
                                    jpairs = [(v, p_solo if pl == solo_t else pl) for v, pl in jpairs]
                                    if not join_pred_order:
                                        join_pred_order = [pl for _, pl in jpairs]
                                    ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in jpairs)
                                    new_j_phis.append(f"{mpj.group(1)} = phi {mpj.group(2)} {ptxt}")
                                else:
                                    j_rest_idx = len(j_ins)
                                if not join_pred_order:
                                    join_pred_order = [p_solo if pr == solo_t else pr for pr in preds_map.get(join_lbl, [])]
                                other_join_preds = [pr for pr in join_pred_order if pr != p_solo]

                                # Remove dead blocks solo_t and other_t before recomputing post-edit doms
                                blocks[j_idx] = (j_l, j_h, new_j_phis + j_ins[j_rest_idx:])
                                blocks = [blk for blk in blocks if blk[0] not in (solo_t, other_t)]
                                new_by_lbl = {l: idx for idx, (l, _, _) in enumerate(blocks)}
                                new_preds_map = _compute_preds(blocks)
                                new_dom_map = _compute_dominators([l for l, _, _ in blocks], new_preds_map)

                                # 4. SSAUpdater: for each PHI in b_lbl used in join_lbl (non-PHI) or
                                #    blocks dominated by join_lbl, prepend a new PHI at join_lbl->begin()
                                #    and rewrite those uses.
                                dom_by_join = {l for l, dset in new_dom_map.items() if join_lbl in dset}
                                used_in_dom_join: set[str] = set()
                                for olbl in dom_by_join:
                                    oins = blocks[new_by_lbl[olbl]][2]
                                    for ins_o in oins:
                                        if olbl == join_lbl and _PHI_RE.match(ins_o):
                                            continue
                                        eqp = ins_o.find(" = ")
                                        rhs_o = ins_o[eqp + 3 :] if eqp != -1 else ins_o
                                        used_in_dom_join.update(_REG_USE_RE.findall(rhs_o))

                                repl_map: dict[str, str] = {}
                                prepended_j_phis: list[str] = []
                                for pdst, pty, _ in phis:
                                    if pdst in used_in_dom_join and pdst in solo_phi_val:
                                        new_reg = f"%{next_r}"
                                        next_r += 1
                                        b_val = trivial_b_phi.get(pdst, pdst)
                                        jp_list = [(solo_phi_val[pdst], p_solo)] + [(b_val, pr) for pr in other_join_preds]
                                        ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in jp_list)
                                        prepended_j_phis.insert(0, f"{new_reg} = phi {pty} {ptxt}")
                                        repl_map[pdst] = new_reg

                                if repl_map:
                                    for olbl in dom_by_join:
                                        oi = new_by_lbl[olbl]
                                        ol, oh, oins = blocks[oi]
                                        upd_oins = []
                                        for ins_o in oins:
                                            if olbl == join_lbl and _PHI_RE.match(ins_o):
                                                upd_oins.append(ins_o)
                                            else:
                                                eqp = ins_o.find(" = ")
                                                if eqp != -1:
                                                    lhs_o, rhs_o = ins_o[: eqp + 3], ins_o[eqp + 3 :]
                                                    upd_oins.append(lhs_o + _sub_regs(rhs_o, repl_map))
                                                else:
                                                    upd_oins.append(_sub_regs(ins_o, repl_map))
                                        blocks[oi] = (ol, oh, upd_oins)
                                if trivial_b_phi:
                                    for oi_t, (ol_t, oh_t, oins_t) in enumerate(blocks):
                                        upd_t = []
                                        for ins_t in oins_t:
                                            eqp_t = ins_t.find(" = ")
                                            if eqp_t != -1:
                                                upd_t.append(ins_t[: eqp_t + 3] + _sub_regs(ins_t[eqp_t + 3 :], trivial_b_phi))
                                            else:
                                                upd_t.append(_sub_regs(ins_t, trivial_b_phi))
                                        blocks[oi_t] = (ol_t, oh_t, upd_t)

                                j_idx2 = new_by_lbl[join_lbl]
                                jl2, jh2, jins2 = blocks[j_idx2]
                                new_jh2 = re.sub(rf"%{re.escape(solo_t)}\b", f"%{p_solo}", jh2) if jh2 else jh2
                                blocks[j_idx2] = (jl2, new_jh2, prepended_j_phis + jins2)
                                changed = True
                                threaded = True
                                break
                        if threaded:
                            break

            # Case 4: JumpThreadingPass::TryToUnfoldSelectInCurrBB
            # When b_lbl has a single `phi i1` whose incoming values are all constant `false`
            # (or all `true`) except one unconditional-branch predecessor `p_var` supplying
            # `%var_cond`, and that PHI feeds a single `select i1 %phi, T %tv, T %fv` in b_lbl
            # (with at most 1 pure pre-select instruction computing the constant-edge value),
            # unfold the select into a branch in `p_var` + split block + PHI in `tail_lbl`.
            if cond_phi_map is None and len(phis) == 1 and phis[0][1].strip() == "i1":
                phi_dst, _, phi_pairs = phis[0]
                sel_idx = None
                sel_m = None
                for ni, nins in enumerate(non_phi_body):
                    ms = re.match(
                        rf"^(%\d+)\s*=\s*select\s+i1\s+{re.escape(phi_dst)},\s*([a-z0-9<> x*]+?)\s+([^,]+),\s*[a-z0-9<> x*]+?\s+(.+)$",
                        nins,
                    )
                    if ms:
                        sel_idx = ni
                        sel_m = ms
                        break
                if sel_m is not None and sel_idx <= 1:
                    const_vals = {v for v, _ in phi_pairs if v in ("true", "false")}
                    var_pairs = [(v, pl) for v, pl in phi_pairs if v not in ("true", "false")]
                    if len(const_vals) == 1 and len(var_pairs) == 1 and next(iter(const_vals)) == "false":
                        var_cond, p_var = var_pairs[0]
                        if p_var in by_lbl and p_var != b_lbl:
                            pv_idx = by_lbl[p_var]
                            pv_l, pv_h, pv_ins = blocks[pv_idx]
                            if pv_ins and re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", pv_ins[-1]):
                                # Verify phi_dst is only used by the select
                                phi_uses = 0
                                for _, _, bins_u in blocks:
                                    for ins_u in bins_u:
                                        eq_u = ins_u.find(" = ")
                                        rhs_u = ins_u[eq_u + 3 :] if eq_u != -1 else ins_u
                                        phi_uses += _REG_USE_RE.findall(rhs_u).count(phi_dst)
                                sel_dst, sel_ty, sel_tv, sel_fv = (
                                    sel_m.group(1),
                                    sel_m.group(2).strip(),
                                    sel_m.group(3).strip(),
                                    sel_m.group(4).strip(),
                                )
                                pre_sel = non_phi_body[:sel_idx]
                                post_sel = non_phi_body[sel_idx + 1 :]
                                # Verify pre_sel (if present) is a pure instruction defining sel_fv
                                pre_ok = True
                                cloned_fv = sel_fv
                                cloned_pre: list[str] = []
                                max_r = 0
                                for _, _, bins_r in blocks:
                                    for ins_r in bins_r:
                                        for tok_r in _REG_USE_RE.findall(ins_r):
                                            rv = int(tok_r[1:])
                                            if rv > max_r:
                                                max_r = rv
                                next_r = max_r + 1000
                                if pre_sel:
                                    mp_pre = _DEF_RE.match(pre_sel[0])
                                    if not mp_pre or mp_pre.group(1) != sel_fv:
                                        pre_ok = False
                                    else:
                                        cloned_fv = f"%{next_r}"
                                        next_r += 1
                                        cloned_pre = [f"{cloned_fv} = {mp_pre.group(2)}"]
                                if phi_uses == 1 and pre_ok:
                                    split_lbl = str(next_r)
                                    next_r += 1
                                    tail_lbl = str(next_r)
                                    next_r += 1
                                    # Build updated b_lbl (preserve LLVM use-list pred order from phi_pairs excluding p_var)
                                    new_b_preds = [pl for _, pl in phi_pairs if pl != p_var]
                                    new_b_hdr = f"{b_lbl}: ; preds = " + ", ".join(f"%{pr}" for pr in new_b_preds)
                                    b_head_block = (b_lbl, new_b_hdr, pre_sel + [f"br label %{tail_lbl}"])
                                    # Build updated p_var (moved right after b_lbl)
                                    pv_block = (
                                        p_var,
                                        pv_h,
                                        pv_ins[:-1] + cloned_pre + [f"br i1 {var_cond}, label %{split_lbl}, label %{tail_lbl}"],
                                    )
                                    split_block = (split_lbl, f"{split_lbl}: ; preds = %{p_var}", [f"br label %{tail_lbl}"])
                                    new_sel_phi = (
                                        f"{sel_dst} = phi {sel_ty} "
                                        f"[ {sel_tv}, %{split_lbl} ], [ {cloned_fv}, %{p_var} ], [ {sel_fv}, %{b_lbl} ]"
                                    )
                                    tail_block = (
                                        tail_lbl,
                                        f"{tail_lbl}: ; preds = %{b_lbl}, %{p_var}, %{split_lbl}",
                                        [new_sel_phi] + post_sel + [b_insns[-1]],
                                    )
                                    # Update all PHIs and headers referencing b_lbl as a predecessor -> tail_lbl
                                    new_blocks_c4: list[tuple[str, str, list[str]]] = []
                                    for oi, (olbl, ohdr, oins) in enumerate(blocks):
                                        if olbl == p_var:
                                            continue
                                        if olbl == b_lbl:
                                            new_blocks_c4.extend([b_head_block, pv_block, split_block, tail_block])
                                            continue
                                        upd_oins = list(oins)
                                        for ii_o, ins_o in enumerate(upd_oins):
                                            mpo = _PHI_RE.match(ins_o)
                                            if not mpo:
                                                break
                                            opairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpo.group(3))]
                                            if any(pl == b_lbl for _, pl in opairs):
                                                opairs = [(v, tail_lbl if pl == b_lbl else pl) for v, pl in opairs]
                                                ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in opairs)
                                                upd_oins[ii_o] = f"{mpo.group(1)} = phi {mpo.group(2)} {ptxt}"
                                        upd_ohdr = (
                                            re.sub(rf"%{re.escape(b_lbl)}\b", f"%{tail_lbl}", ohdr)
                                            if ohdr
                                            else ohdr
                                        )
                                        new_blocks_c4.append((olbl, upd_ohdr, upd_oins))
                                    blocks = new_blocks_c4
                                    changed = True
                                    threaded = True
                                    break

            if not cond_phi_map:
                continue

            # Ensure no PHI in b_lbl escapes outside b_lbl
            b_phi_regs = {pdst for pdst, _, _ in phis}
            escapes = False
            for oi, (_, _, oins) in enumerate(blocks):
                if oi == b_idx:
                    continue
                for ins in oins:
                    if any(r in _REG_USE_RE.findall(ins) for r in b_phi_regs):
                        escapes = True
                        break
                if escapes:
                    break
            if escapes:
                continue

            # Find a predecessor edge with known constant condition
            for pred_lbl, cval in cond_phi_map.items():
                if cval not in ("true", "false") or pred_lbl not in by_lbl:
                    continue
                dest_lbl = t_lbl if cval == "true" else f_lbl
                # Ensure target block does not have PHIs referencing b_lbl that conflict with pred_lbl
                d_idx = by_lbl[dest_lbl]
                _, _, d_insns = blocks[d_idx]
                conflict = False
                for dins in d_insns:
                    mpd = _PHI_RE.match(dins)
                    if mpd:
                        dpairs = _PHI_PAIR_RE.findall(mpd.group(3))
                        if any(pl == pred_lbl for _, pl in dpairs):
                            conflict = True
                            break
                if conflict:
                    continue

                p_idx = by_lbl[pred_lbl]
                p_lbl, p_hdr, p_insns = blocks[p_idx]
                if not p_insns or f"label %{b_lbl}" not in p_insns[-1]:
                    continue
                new_term = re.sub(
                    rf"label\s+%{re.escape(b_lbl)}\b", f"label %{dest_lbl}", p_insns[-1]
                )
                blocks[p_idx] = (p_lbl, p_hdr, p_insns[:-1] + [new_term])

                # Update PHIs in dest_lbl to add incoming edge from pred_lbl matching b_lbl's value
                new_d_insns: list[str] = []
                for dins in d_insns:
                    mpd = _PHI_RE.match(dins)
                    if mpd:
                        dpairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpd.group(3))]
                        val_from_b = next((v for v, pl in dpairs if pl == b_lbl), None)
                        if val_from_b is not None:
                            dpairs.append((val_from_b, pred_lbl))
                            ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in dpairs)
                            new_d_insns.append(f"{mpd.group(1)} = phi {mpd.group(2)} {ptxt}")
                            continue
                    new_d_insns.append(dins)
                blocks[d_idx] = (dest_lbl, blocks[d_idx][1], new_d_insns)

                # Remove pred_lbl from PHIs in b_lbl
                new_b_insns: list[str] = []
                for bins in b_insns:
                    mpb = _PHI_RE.match(bins)
                    if mpb:
                        bpairs = [
                            (v.strip(), pl)
                            for v, pl in _PHI_PAIR_RE.findall(mpb.group(3))
                            if pl != pred_lbl
                        ]
                        if len(bpairs) == 1:
                            # Single incoming left -> replace uses inside b_lbl
                            sole_val = bpairs[0][0]
                            b_dst = mpb.group(1)
                            b_insns = [
                                re.sub(rf"(?<!\w){re.escape(b_dst)}(?!\w)", sole_val, x)
                                if not x.startswith(b_dst + " =")
                                else x
                                for x in b_insns
                            ]
                            continue
                        if bpairs:
                            ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in bpairs)
                            new_b_insns.append(f"{mpb.group(1)} = phi {mpb.group(2)} {ptxt}")
                            continue
                    new_b_insns.append(bins)
                blocks[b_idx] = (b_lbl, b_hdr, new_b_insns)
                threaded = True
                changed = True
                break
            if threaded:
                break
        if not threaded:
            break

    # JumpThreadingPass::processImpliedCondition:
    # Back-to-back identical-condition diamonds:
    #   H: br i1 %C, label %M, label %S1   (or swapped)
    #   S1 (sole pred H): ...; br label %M
    #   M (preds H, S1; PHI-only): %p_i = phi [ %v_s1, %S1 ], [ %v_h, %H ]; br i1 %C, label %E, label %S2
    #   S2 (sole pred M): ...; br label %E
    #   E (preds M, S2): %q_j = phi [ %w_s2, %S2 ], [ %w_m, %M ]; ...
    # Thread H -> E directly and S1 -> S2 (merged into S1) -> E, moving M's PHIs into E.
    while True:
        threaded_ic = False
        by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}
        preds_all: dict[str, list[str]] = {}
        for pl, _, pins in blocks:
            if not pins:
                continue
            for succ in re.findall(r"label\s+%(\d+)", pins[-1]):
                preds_all.setdefault(succ, []).append(pl)

        for m_idx, (m_lbl, m_hdr, m_insns) in enumerate(blocks):
            if m_idx == 0 or not m_insns:
                continue
            mc_m = _COND_BR_RE.match(m_insns[-1])
            if not mc_m:
                continue
            m_phis = m_insns[:-1]
            if not all(_PHI_RE.match(x) for x in m_phis):
                continue
            cond_c, e_lbl, s2_lbl = mc_m.group(1), mc_m.group(2), mc_m.group(3)
            m_preds = preds_all.get(m_lbl, [])
            if len(m_preds) != 2:
                continue
            h_lbl = s1_lbl = None
            swapped = False
            for cand_h, cand_s1 in ((m_preds[0], m_preds[1]), (m_preds[1], m_preds[0])):
                if cand_h not in by_lbl or cand_s1 not in by_lbl:
                    continue
                h_ins = blocks[by_lbl[cand_h]][2]
                s1_ins = blocks[by_lbl[cand_s1]][2]
                if not h_ins or not s1_ins:
                    continue
                mc_h = _COND_BR_RE.match(h_ins[-1])
                mu_s1 = _UNCOND_BR_RE.match(s1_ins[-1])
                if not mc_h or not mu_s1 or mu_s1.group(1) != m_lbl:
                    continue
                if mc_h.group(1) != cond_c:
                    continue
                if preds_all.get(cand_s1, []) != [cand_h]:
                    continue
                if mc_h.group(2) == m_lbl and mc_h.group(3) == cand_s1:
                    h_lbl, s1_lbl, swapped = cand_h, cand_s1, False
                    break
                if mc_h.group(3) == m_lbl and mc_h.group(2) == cand_s1:
                    h_lbl, s1_lbl, swapped = cand_h, cand_s1, True
                    break
            if h_lbl is None or s1_lbl is None:
                continue
            h_dest, s1_side = (s2_lbl, e_lbl) if swapped else (e_lbl, s2_lbl)
            if h_dest not in by_lbl or s1_side not in by_lbl:
                continue
            s2_ins = blocks[by_lbl[s1_side]][2]
            if preds_all.get(s1_side, []) != [m_lbl]:
                continue
            if not s2_ins or _UNCOND_BR_RE.match(s2_ins[-1]) is None:
                continue
            if _UNCOND_BR_RE.match(s2_ins[-1]).group(1) != h_dest:
                continue
            if set(preds_all.get(h_dest, [])) != {m_lbl, s1_side}:
                continue
            m_phi_regs = {_PHI_RE.match(x).group(1) for x in m_phis}
            if any(_PHI_RE.match(x) for x in s2_ins):
                continue
            if any(r in m_phi_regs for ins in s2_ins for r in _REG_USE_RE.findall(ins)):
                continue

            h_idx = by_lbl[h_lbl]
            hl, hh, hins = blocks[h_idx]
            hins = list(hins)
            hins[-1] = re.sub(rf"label\s+%{m_lbl}\b", f"label %{h_dest}", hins[-1])
            blocks[h_idx] = (hl, hh, hins)

            s1_idx = by_lbl[s1_lbl]
            s1l, s1h, s1ins = blocks[s1_idx]
            merged_s1 = list(s1ins[:-1]) + list(s2_ins)
            blocks[s1_idx] = (s1l, s1h, merged_s1)

            e_idx = by_lbl[h_dest]
            el, eh, eins = blocks[e_idx]
            new_eh = f"{el}: ; preds = %{h_lbl}, %{s1_lbl}"
            updated_e_insns: list[str] = []
            for ins in eins:
                mpe = _PHI_RE.match(ins)
                if mpe:
                    epairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpe.group(3))]
                    val_m = next((v for v, pl in epairs if pl == m_lbl), None)
                    rem_pairs = [
                        (v, s1_lbl if pl == s1_side else pl)
                        for v, pl in epairs
                        if pl != m_lbl
                    ]
                    if val_m is not None:
                        rem_pairs.append((val_m, h_lbl))
                    ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in rem_pairs)
                    ins = f"{mpe.group(1)} = phi {mpe.group(2)} {ptxt}"
                updated_e_insns.append(ins)
            prepended_phis = list(reversed(m_phis))
            blocks[e_idx] = (el, new_eh, prepended_phis + updated_e_insns)

            s2_idx = by_lbl[s1_side]
            for rm_i in sorted((m_idx, s2_idx), reverse=True):
                blocks.pop(rm_i)
            changed = True
            threaded_ic = True
            break
        if not threaded_ic:
            break

    # JumpThreadingPass::tryToUnfoldSelectInCurrBB + implied-condition diamond threading:
    # Unfolds contiguous runs of `select i1 %cond, T %tv, T %fv` when %cond is known
    # constant on predecessor edges (phi i1 with both true/false arms, or dominating diamond
    # condition) and %cond feeds a branch/guard pattern enabling threading.
    _SEL_RE_JT = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*select\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(\S+)\s+([^,]+),\s*\S+\s+(.+)$"
    )
    _OR_I1_RE_JT = re.compile(
        r"^(%[a-zA-Z0-9_.]+)\s*=\s*or\s+i1\s+(%[a-zA-Z0-9_.]+),\s*(%[a-zA-Z0-9_.]+)$"
    )
    _next_synth_lbl = max((int(lbl) for lbl, _, _ in blocks if lbl.isdigit()), default=0) + 10000

    def _jt_preds(blks):
        pm: dict[str, list[str]] = {}
        for pl, _, pins in blks:
            if not pins:
                continue
            for succ in re.findall(r"label\s+%(\d+)", pins[-1]):
                pm.setdefault(succ, []).append(pl)
        return pm

    def _jt_replace_reg(blks, old_r: str, new_v: str):
        pat = re.compile(rf"(?<![a-zA-Z0-9_.]){re.escape(old_r)}(?![a-zA-Z0-9_.])")
        for idx_b, (bl, bh, bins) in enumerate(blks):
            nb = []
            for ins in bins:
                if "=" in ins:
                    lhs, rhs = ins.split("=", 1)
                    nb.append(f"{lhs}={pat.sub(new_v, rhs)}")
                else:
                    nb.append(pat.sub(new_v, ins))
            blks[idx_b] = (bl, bh, nb)

    def _jt_replace_phi_pred(blks, target_lbl: str, old_pred: str, new_pred: str):
        for idx_b, (bl, bh, bins) in enumerate(blks):
            if bl != target_lbl:
                continue
            nb = []
            for ins in bins:
                mp = _PHI_RE.match(ins)
                if mp:
                    pairs = [(v.strip(), new_pred if pl == old_pred else pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                    ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in pairs)
                    nb.append(f"{mp.group(1)} = phi {mp.group(2)} {ptxt}")
                else:
                    nb.append(ins)
            nh = re.sub(rf"%{re.escape(old_pred)}\b", f"%{new_pred}", bh) if bh else bh
            blks[idx_b] = (bl, nh, nb)
            break

    while True:
        did_unfold_or_thread = False
        by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}
        preds_all = _jt_preds(blocks)

        # Collect global `or i1` definitions for implied-condition checks
        or_i1_defs: dict[str, tuple[str, str]] = {}
        for _, _, bins in blocks:
            for ins in bins:
                mo = _OR_I1_RE_JT.match(ins)
                if mo:
                    or_i1_defs[mo.group(1)] = (mo.group(2), mo.group(3))

        # Phase 0: JumpThreadingPass::processThreadableEdges + LazyValueInfo for PHI-only
        # conditional-branch blocks where every predecessor edge resolves %cond_phi to a
        # known boolean constant (literal or implied by a dominating `br i1 %c` along a
        # single-predecessor chain, optionally negated via `xor i1 %c, true`).
        xor_not_defs: dict[str, str] = {}
        for _, _, bins in blocks:
            for ins in bins:
                mx = re.match(r"^(%[a-zA-Z0-9_.]+)\s*=\s*xor\s+i1\s+(%[a-zA-Z0-9_.]+),\s*true$", ins)
                if mx:
                    xor_not_defs[mx.group(1)] = mx.group(2)

        def _lvi_eval_bool_on_edge(val: str, pred_lbl: str, succ_lbl: str) -> Optional[bool]:
            if val == "true":
                return True
            if val == "false":
                return False
            inv = False
            base = val
            if base in xor_not_defs:
                base = xor_not_defs[base]
                inv = True
            # Walk back from (pred_lbl -> succ_lbl) along single-predecessor chain
            cur_p, cur_s = pred_lbl, succ_lbl
            seen_walk: set[str] = set()
            while cur_p in by_lbl and cur_p not in seen_walk:
                seen_walk.add(cur_p)
                p_ins = blocks[by_lbl[cur_p]][2]
                if p_ins:
                    mcp = _COND_BR_RE.match(p_ins[-1])
                    if mcp and mcp.group(1) == base and mcp.group(2) != mcp.group(3):
                        if mcp.group(2) == cur_s:
                            return (not inv)
                        if mcp.group(3) == cur_s:
                            return inv
                pp = preds_all.get(cur_p, [])
                if len(pp) != 1:
                    break
                cur_s = cur_p
                cur_p = pp[0]
            return None

        for b_idx, (b_lbl, b_hdr, b_insns) in enumerate(blocks):
            if b_idx == 0 or not b_insns:
                continue
            mc_b = _COND_BR_RE.match(b_insns[-1])
            if not mc_b:
                continue
            cond_r, t_lbl, f_lbl = mc_b.group(1), mc_b.group(2), mc_b.group(3)
            if t_lbl == f_lbl or t_lbl not in by_lbl or f_lbl not in by_lbl:
                continue
            if not all(_PHI_RE.match(x) for x in b_insns[:-1]):
                continue
            b_phis: list[tuple[str, str, list[tuple[str, str]]]] = []
            cond_pairs = None
            for ins in b_insns[:-1]:
                mp = _PHI_RE.match(ins)
                pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                b_phis.append((mp.group(1), mp.group(2), pairs))
                if mp.group(1) == cond_r and mp.group(2).strip() == "i1":
                    cond_pairs = pairs
            if not cond_pairs:
                continue
            t_preds: list[str] = []
            f_preds: list[str] = []
            u_preds: list[str] = []
            for v, pl in cond_pairs:
                ev = _lvi_eval_bool_on_edge(v, pl, b_lbl)
                if ev is True:
                    t_preds.append(pl)
                elif ev is False:
                    f_preds.append(pl)
                else:
                    u_preds.append(pl)
            if not t_preds and not f_preds:
                continue

            # Partial-known threading: one edge group (t_preds or f_preds) is known constant,
            # the other is empty, and exactly 1 unknown predecessor remains (so after threadEdge
            # + TryToSimplifyUncondBranchFromEmptyBlock, b_lbl has sole pred u_preds[0] and
            # maybeMergeBasicBlockIntoOnlyPred merges u_preds[0] into b_lbl).
            if u_preds:
                if len(u_preds) != 1 or (t_preds and f_preds):
                    continue
                known_preds = t_preds if t_preds else f_preds
                tgt_lbl = t_lbl if t_preds else f_lbl
                other_lbl = f_lbl if t_preds else t_lbl
                sole_u = u_preds[0]
                if sole_u not in by_lbl or tgt_lbl not in by_lbl or other_lbl not in by_lbl:
                    continue
                u_ins = blocks[by_lbl[sole_u]][2]
                if not u_ins or not re.match(rf"^br\s+label\s+%{re.escape(b_lbl)}\b", u_ins[-1]):
                    continue
                if any(_PHI_RE.match(x) for x in u_ins):
                    continue
                tgt_existing = set(preds_all.get(tgt_lbl, [])) - {b_lbl}
                if tgt_existing & set(known_preds):
                    continue
                if preds_all.get(other_lbl) != [b_lbl]:
                    continue

                phi_lookup = {pdst: dict((pl, v) for v, pl in pairs) for pdst, _, pairs in b_phis}
                b_phi_regs = set(phi_lookup.keys())

                # Verify no b_lbl PHI escapes outside {b_lbl, other_lbl, tgt_lbl PHIs}
                # (all uses in other_lbl are dominated by b_lbl, and uses in tgt_lbl are PHIs).
                phi_used_non_phi_tgt = False
                for ins in blocks[by_lbl[tgt_lbl]][2]:
                    if not _PHI_RE.match(ins):
                        if any(r in b_phi_regs for r in _REG_USE_RE.findall(ins)):
                            phi_used_non_phi_tgt = True
                            break
                if phi_used_non_phi_tgt:
                    continue

                # Order known_preds in b_lbl's predecessor use-list order (b_hdr)
                b_hdr_preds = re.findall(r"%(\d+)", b_hdr or "")
                ordered_kp = [p for p in b_hdr_preds if p in known_preds]
                for p in known_preds:
                    if p not in ordered_kp:
                        ordered_kp.append(p)

                # Redirect each known predecessor's terminator from b_lbl -> tgt_lbl
                for pl in ordered_kp:
                    pi = by_lbl[pl]
                    pl_l, pl_h, pl_ins = blocks[pi]
                    nt = re.sub(rf"label\s+%{re.escape(b_lbl)}\b", f"label %{tgt_lbl}", pl_ins[-1])
                    blocks[pi] = (pl_l, pl_h, pl_ins[:-1] + [nt])

                # Update PHIs and preds header in tgt_lbl (mirroring threadEdge ->
                # b.thread -> TryToSimplifyUncondBranchFromEmptyBlock):
                # - b.thread's pred use-list is reversed(ordered_kp) (each redirect prepends).
                # - If a b_lbl PHI has distinct values across ordered_kp, b.thread holds a PHI
                #   in ordered_kp order; folding expands it in ordered_kp order.
                # - If all values across ordered_kp are identical, b.thread simplifies it to a
                #   scalar; folding expands it in b.thread's pred order = reversed(ordered_kp).
                ti = by_lbl[tgt_lbl]
                tl, th, tins = blocks[ti]
                rev_kp = list(reversed(ordered_kp))
                new_tins: list[str] = []
                for ins in tins:
                    mp = _PHI_RE.match(ins)
                    if mp:
                        dpairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                        val_b = next((v for v, pl in dpairs if pl == b_lbl), None)
                        rem = list(dpairs)
                        if val_b is not None:
                            # Replace val_b from b_lbl with sole_u's incoming value (since u merges into b)
                            u_val = phi_lookup[val_b][sole_u] if val_b in phi_lookup else val_b
                            rem = [(u_val if pl == b_lbl else v, pl) for v, pl in rem]
                            if val_b in phi_lookup:
                                vals_kp = [phi_lookup[val_b][kp] for kp in ordered_kp]
                                if len(set(vals_kp)) > 1:
                                    for kp, kv in zip(ordered_kp, vals_kp):
                                        rem.append((kv, kp))
                                else:
                                    for kp in rev_kp:
                                        rem.append((vals_kp[0], kp))
                            else:
                                for kp in rev_kp:
                                    rem.append((val_b, kp))
                        ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in rem)
                        new_tins.append(f"{mp.group(1)} = phi {mp.group(2)} {ptxt}")
                    else:
                        new_tins.append(ins)
                cur_preds = re.findall(r"%(\d+)", th or "")
                for kp in rev_kp:
                    if kp not in cur_preds:
                        cur_preds.insert(0, kp)
                new_th = f"{tl}: ; preds = " + ", ".join(f"%{p}" for p in cur_preds)
                blocks[ti] = (tl, new_th, new_tins)

                # Merge sole_u into b_lbl at b_lbl's position (maybeMergeBasicBlockIntoOnlyPred)
                # and substitute all b_lbl PHIs with their sole_u incoming values.
                u_idx = by_lbl[sole_u]
                u_l, u_h, u_ins_cur = blocks[u_idx]
                u_subs = {pdst: phi_lookup[pdst][sole_u] for pdst in phi_lookup}
                new_cond = u_subs.get(cond_r, cond_r)
                new_b_term = f"br i1 {new_cond}, label %{t_lbl}, label %{f_lbl}"
                # Keep sole_u's header preds (rewritten to b_lbl)
                u_preds_hdr = re.findall(r"%(\d+)", u_h or "")
                new_b_hdr = f"{b_lbl}: ; preds = " + ", ".join(f"%{p}" for p in u_preds_hdr)
                blocks[b_idx] = (b_lbl, new_b_hdr, u_ins_cur[:-1] + [new_b_term])

                # Replace all uses of b_lbl PHIs across remaining blocks (e.g. other_lbl)
                def _sub_u_phis(ins_s: str) -> str:
                    eqp = ins_s.find(" = ")
                    lhs = ins_s[: eqp + 3] if eqp != -1 else ""
                    rhs = ins_s[eqp + 3 :] if eqp != -1 else ins_s
                    return lhs + _REG_USE_RE.sub(lambda m0: u_subs.get(m0.group(0), m0.group(0)), rhs)

                for oi, (ol, oh, oins) in enumerate(blocks):
                    if oi == b_idx or oi == u_idx:
                        continue
                    oins2 = [_sub_u_phis(x) for x in oins]
                    # Redirect sole_u's predecessors' branches from sole_u -> b_lbl
                    if oins2 and f"label %{sole_u}" in oins2[-1]:
                        oins2[-1] = re.sub(rf"label\s+%{re.escape(sole_u)}\b", f"label %{b_lbl}", oins2[-1])
                    blocks[oi] = (ol, oh, oins2)

                blocks.pop(u_idx)
                changed = True
                did_unfold_or_thread = True
                break

            # Ensure no conflict with existing preds of t_lbl / f_lbl
            t_existing = set(preds_all.get(t_lbl, [])) - {b_lbl}
            f_existing = set(preds_all.get(f_lbl, [])) - {b_lbl}
            if (t_existing & set(t_preds)) or (f_existing & set(f_preds)):
                continue

            phi_lookup = {pdst: dict((pl, v) for v, pl in pairs) for pdst, _, pairs in b_phis}
            b_phi_regs = set(phi_lookup.keys())

            # Partition B's PHIs into those used on the B->T edge vs those used strictly
            # downstream of sole-pred F (or symmetrically B->F vs sole-pred T).
            t_idx = by_lbl[t_lbl]
            f_idx = by_lbl[f_lbl]
            t_sole = preds_all.get(t_lbl) == [b_lbl]
            f_sole = preds_all.get(f_lbl) == [b_lbl]
            t_edge_used: set[str] = set()
            for ins in blocks[t_idx][2]:
                mp = _PHI_RE.match(ins)
                if mp:
                    for v, pl in _PHI_PAIR_RE.findall(mp.group(3)):
                        if pl == b_lbl and v.strip() in b_phi_regs:
                            t_edge_used.add(v.strip())
                else:
                    t_edge_used.update(r for r in _REG_USE_RE.findall(ins) if r in b_phi_regs)
            f_edge_used: set[str] = set()
            for ins in blocks[f_idx][2]:
                mp = _PHI_RE.match(ins)
                if mp:
                    for v, pl in _PHI_PAIR_RE.findall(mp.group(3)):
                        if pl == b_lbl and v.strip() in b_phi_regs:
                            f_edge_used.add(v.strip())
                else:
                    f_edge_used.update(r for r in _REG_USE_RE.findall(ins) if r in b_phi_regs)
            if t_edge_used & f_edge_used:
                continue
            # All uses outside (B->T edge) must be dominated by sole-pred F (or vice versa)
            all_used_outside_b: set[str] = set()
            for oi, (ol, _, oins) in enumerate(blocks):
                if oi == b_idx:
                    continue
                for ins in oins:
                    all_used_outside_b.update(r for r in _REG_USE_RE.findall(ins) if r in b_phi_regs)
            non_t_regs = all_used_outside_b - t_edge_used - {cond_r}
            non_f_regs = all_used_outside_b - f_edge_used - {cond_r}
            if non_t_regs and not f_sole and non_f_regs and not t_sole:
                continue

            # Redirect each pred's terminator
            for pl in t_preds:
                pi = by_lbl[pl]
                pl_l, pl_h, pl_ins = blocks[pi]
                nt = re.sub(rf"label\s+%{re.escape(b_lbl)}\b", f"label %{t_lbl}", pl_ins[-1])
                blocks[pi] = (pl_l, pl_h, pl_ins[:-1] + [nt])
            for pl in f_preds:
                pi = by_lbl[pl]
                pl_l, pl_h, pl_ins = blocks[pi]
                nt = re.sub(rf"label\s+%{re.escape(b_lbl)}\b", f"label %{f_lbl}", pl_ins[-1])
                blocks[pi] = (pl_l, pl_h, pl_ins[:-1] + [nt])

            # Helper to update target block's PHIs and preds header
            def _update_target(tgt_lbl: str, new_preds: list[str]):
                ti = by_lbl[tgt_lbl]
                tl, th, tins = blocks[ti]
                # Preserve predecessor order from b_hdr (or reversed cond_pairs)
                b_hdr_preds = re.findall(r"%(\d+)", b_hdr or "")
                ordered_np = [p for p in b_hdr_preds if p in new_preds]
                for p in new_preds:
                    if p not in ordered_np:
                        ordered_np.append(p)
                # Update existing PHIs in tgt_lbl
                has_phi_ref = any(_PHI_RE.match(x) for x in tins)
                new_tins: list[str] = []
                if has_phi_ref:
                    for ins in tins:
                        mp = _PHI_RE.match(ins)
                        if mp:
                            dpairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                            rem = []
                            val_b = None
                            for v, pl in dpairs:
                                if pl == b_lbl:
                                    val_b = v
                                else:
                                    rem.append((v, pl))
                            if val_b is not None:
                                for np_l in ordered_np:
                                    mv = phi_lookup[val_b][np_l] if val_b in phi_lookup else val_b
                                    rem.append((mv, np_l))
                            ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in rem)
                            new_tins.append(f"{mp.group(1)} = phi {mp.group(2)} {ptxt}")
                        else:
                            new_tins.append(ins)
                else:
                    # Target had sole pred b_lbl: move B PHIs not used on the other edge into target
                    other_edge_used = t_edge_used if tgt_lbl == f_lbl else f_edge_used
                    for pdst, pty, pairs in b_phis:
                        if pdst == cond_r or pdst in other_edge_used or pdst not in all_used_outside_b:
                            continue
                        if len(ordered_np) == 1:
                            sole_v = phi_lookup[pdst][ordered_np[0]]
                            tins = [
                                re.sub(rf"(?<![a-zA-Z0-9_.]){re.escape(pdst)}(?![a-zA-Z0-9_.])", sole_v, x)
                                for x in tins
                            ]
                        else:
                            ptxt = ", ".join(f"[ {phi_lookup[pdst][np_l]}, %{np_l} ]" for np_l in ordered_np)
                            new_tins.append(f"{pdst} = phi {pty} {ptxt}")
                    new_tins.extend(tins)
                cur_preds = [p for p in re.findall(r"%(\d+)", th or "") if p != b_lbl]
                # LLVM Value::UseList prepends each newly redirected predecessor at head
                for np_l in ordered_np:
                    if np_l not in cur_preds:
                        cur_preds.insert(0, np_l)
                new_th = f"{tl}: ; preds = " + ", ".join(f"%{p}" for p in cur_preds)
                blocks[ti] = (tl, new_th, new_tins)

            _update_target(t_lbl, t_preds)
            _update_target(f_lbl, f_preds)
            blocks.pop(b_idx)
            changed = True
            did_unfold_or_thread = True
            break

        if did_unfold_or_thread:
            continue

        # Phase A: thread implied-condition diamond:
        #   B: br i1 %cond, label %T_empty, label %Tail
        #   T_empty (sole pred B): br label %Tail
        #   Tail (preds B, T_empty): ... br i1 %br_c, label %Guard, label %Other
        #   Guard (sole pred Tail, empty): br i1 %cond, label %T2, label %F2
        # where %cond == true implies %br_c == true (e.g. %br_c == %cond or `or i1 %cond, _`).
        for b_idx, (b_lbl, b_hdr, b_insns) in enumerate(blocks):
            if not b_insns:
                continue
            mc_b = _COND_BR_RE.match(b_insns[-1])
            if not mc_b:
                continue
            cond_c, t_lbl, tail_lbl = mc_b.group(1), mc_b.group(2), mc_b.group(3)
            if t_lbl == tail_lbl or t_lbl not in by_lbl or tail_lbl not in by_lbl:
                continue
            t_idx = by_lbl[t_lbl]
            tail_idx = by_lbl[tail_lbl]
            t_ins = blocks[t_idx][2]
            tail_ins = blocks[tail_idx][2]
            if preds_all.get(t_lbl) != [b_lbl] or len(t_ins) != 1:
                continue
            mu_t = _UNCOND_BR_RE.match(t_ins[0])
            if not mu_t or mu_t.group(1) != tail_lbl:
                continue
            if set(preds_all.get(tail_lbl, [])) != {b_lbl, t_lbl} or not tail_ins:
                continue
            mc_tail = _COND_BR_RE.match(tail_ins[-1])
            if not mc_tail:
                continue
            br_c, bt_lbl, bf_lbl = mc_tail.group(1), mc_tail.group(2), mc_tail.group(3)
            cond_implies_true = (
                br_c == cond_c
                or (br_c in or_i1_defs and cond_c in or_i1_defs[br_c])
            )
            if not cond_implies_true or bt_lbl not in by_lbl:
                continue
            g_idx = by_lbl[bt_lbl]
            g_ins = blocks[g_idx][2]
            if preds_all.get(bt_lbl) != [tail_lbl] or len(g_ins) != 1:
                continue
            mc_g = _COND_BR_RE.match(g_ins[0])
            if not mc_g or mc_g.group(1) != cond_c:
                continue
            t2_lbl, f2_lbl = mc_g.group(2), mc_g.group(3)
            if t2_lbl not in by_lbl or f2_lbl not in by_lbl:
                continue

            # LLVM JumpThreading BBDuplicateThreshold check: only thread Tail when
            # non-PHI, non-select body instructions in Tail fit within duplication budget.
            non_sel_cost = sum(
                1 for ins in tail_ins[:-1]
                if not _PHI_RE.match(ins) and not (_SEL_RE_JT.match(ins) and _SEL_RE_JT.match(ins).group(2) == cond_c)
            )
            if non_sel_cost > 4:
                continue

            # Map values in Tail when cond_c == true vs cond_c == false
            true_val_map: dict[str, str] = {}
            false_val_map: dict[str, str] = {}
            tail_defs: list[tuple[str, str, str]] = []
            new_tail_ins: list[str] = []
            for ins in tail_ins[:-1]:
                mp = _PHI_RE.match(ins)
                if mp:
                    pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                    tv = next((v for v, pl in pairs if pl == t_lbl), None)
                    fv = next((v for v, pl in pairs if pl == b_lbl), None)
                    if tv is not None:
                        true_val_map[mp.group(1)] = tv
                    if fv is not None:
                        # Keep single-entry PHI in Tail matching LLVM JumpThreading
                        new_tail_ins.append(f"{mp.group(1)} = phi {mp.group(2)} [ {fv}, %{b_lbl} ]")
                        tail_defs.append((mp.group(1), mp.group(2).strip(), mp.group(1)))
                    continue
                ms = _SEL_RE_JT.match(ins)
                if ms and ms.group(2) == cond_c:
                    sdst, _, sty, stv, sfv = ms.groups()
                    true_val_map[sdst] = stv.strip()
                    false_val_map[sdst] = sfv.strip()
                    tail_defs.append((sdst, sty.strip(), sfv.strip()))
                    continue
                new_tail_ins.append(ins)

            # Update Tail's terminator: cond_c == false -> thread Tail -> Guard -> F2
            new_tail_ins.append(f"br i1 {br_c}, label %{f2_lbl}, label %{bf_lbl}")
            tail_hdr = f"{tail_lbl}: ; preds = %{b_lbl}"
            blocks[tail_idx] = (tail_lbl, tail_hdr, new_tail_ins)

            # Update B's terminator: cond_c == true -> thread B -> T_empty -> Tail -> Guard -> T2
            blocks[b_idx] = (b_lbl, b_hdr, b_insns[:-1] + [f"br i1 {cond_c}, label %{t2_lbl}, label %{tail_lbl}"])

            # Update PHIs in T2: replace incoming edge from Guard (bt_lbl) with b_lbl (evaluating true_val_map)
            t2_idx = by_lbl[t2_lbl]
            t2_l, t2_h, t2_ins = blocks[t2_idx]
            new_t2_ins: list[str] = []
            for ins in t2_ins:
                mp = _PHI_RE.match(ins)
                if mp:
                    pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                    rem_p = []
                    val_from_g = None
                    for v, pl in pairs:
                        if pl == bt_lbl:
                            val_from_g = true_val_map.get(v, v)
                        else:
                            rem_p.append((v, pl))
                    if val_from_g is not None:
                        rem_p.append((val_from_g, b_lbl))
                    ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in rem_p)
                    new_t2_ins.append(f"{mp.group(1)} = phi {mp.group(2)} {ptxt}")
                else:
                    new_t2_ins.append(ins)
            # Update T2 preds header: prepend b_lbl (replacing bt_lbl)
            t2_preds_cur = [p for p in re.findall(r"%(\d+)", t2_h or "") if p != bt_lbl]
            t2_preds_cur.insert(0, b_lbl)
            new_t2_h = f"{t2_l}: ; preds = " + ", ".join(f"%{p}" for p in t2_preds_cur)
            blocks[t2_idx] = (t2_l, new_t2_h, new_t2_ins)

            # Update PHIs in F2: replace incoming edge from Guard (bt_lbl) with tail_lbl
            _jt_replace_phi_pred(blocks, f2_lbl, bt_lbl, tail_lbl)

            # Emit SSAUpdater single-entry PHIs in F2 for Tail-defined values used in
            # F2, blocks dominated by F2, or PHI incoming edges from F2-dominated blocks.
            f2_dom: set[str] = {f2_lbl}
            changed_dom = True
            while changed_dom:
                changed_dom = False
                for dl, _, _ in blocks:
                    if dl in f2_dom or dl == b_lbl or dl == tail_lbl:
                        continue
                    dpreds = [p for p in preds_all.get(dl, []) if p != bt_lbl]
                    if dpreds and all(p in f2_dom for p in dpreds):
                        f2_dom.add(dl)
                        changed_dom = True

            def _used_in_f2_region(reg: str) -> bool:
                pat = re.compile(re.escape(reg) + r"(?!\d)")
                for bl, _, bins in blocks:
                    if bl in f2_dom:
                        for ins in bins:
                            if pat.search(ins):
                                return True
                    else:
                        for ins in bins:
                            mp = _PHI_RE.match(ins)
                            if not mp:
                                break
                            for v, pl in _PHI_PAIR_RE.findall(mp.group(3)):
                                if pl in f2_dom and v.strip() == reg:
                                    return True
                return False

            live_f2 = [td for td in tail_defs if _used_in_f2_region(td[0])]
            if live_f2:
                # Upstream JumpThreading/SSAUpdater PHI order for N live-out defs:
                # odd indices descending, then even indices ascending.
                n_live = len(live_f2)
                ordered_live = (
                    [live_f2[i] for i in range(n_live - 1, -1, -1) if i % 2 == 1]
                    + [live_f2[i] for i in range(n_live) if i % 2 == 0]
                )
                f2_new_phis: list[str] = []
                f2_reg_map: dict[str, str] = {}
                for orig_reg, ty, false_val in ordered_live:
                    phi_reg = f"%jtssa{_next_synth_lbl}"
                    _next_synth_lbl += 1
                    f2_new_phis.append(f"{phi_reg} = phi {ty} [ {false_val}, %{tail_lbl} ]")
                    f2_reg_map[orig_reg] = phi_reg
                f2_idx = by_lbl[f2_lbl]
                f2_l, f2_h, f2_ins = blocks[f2_idx]
                # Rewrite uses in f2_dom blocks and PHI edges coming from f2_dom
                for bi, (bl, bh, bins) in enumerate(blocks):
                    if bl in f2_dom:
                        new_bins = list(bins)
                        for orig_reg, phi_reg in f2_reg_map.items():
                            pat = re.compile(re.escape(orig_reg) + r"(?!\d)")
                            new_bins = [pat.sub(phi_reg, ins) for ins in new_bins]
                        if bl == f2_lbl:
                            new_bins = f2_new_phis + new_bins
                        blocks[bi] = (bl, bh, new_bins)
                    else:
                        new_bins = []
                        mod_b = False
                        for ins in bins:
                            mp = _PHI_RE.match(ins)
                            if mp:
                                pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                                new_pairs = []
                                for v, pl in pairs:
                                    if pl in f2_dom and v in f2_reg_map:
                                        new_pairs.append((f2_reg_map[v], pl))
                                        mod_b = True
                                    else:
                                        new_pairs.append((v, pl))
                                if mod_b:
                                    ptxt = ", ".join(f"[ {v}, %{pl} ]" for v, pl in new_pairs)
                                    new_bins.append(f"{mp.group(1)} = phi {mp.group(2)} {ptxt}")
                                else:
                                    new_bins.append(ins)
                            else:
                                new_bins.append(ins)
                        if mod_b:
                            blocks[bi] = (bl, bh, new_bins)

            # Substitute false_val_map across remaining uses outside F2
            for old_s, new_fv in false_val_map.items():
                _jt_replace_reg(blocks, old_s, new_fv)

            # Remove dead T_empty and Guard blocks
            for rm_i in sorted((t_idx, g_idx), reverse=True):
                blocks.pop(rm_i)

            changed = True
            did_unfold_or_thread = True
            break

        if did_unfold_or_thread:
            continue

        # Phase B: tryToUnfoldSelectInCurrBB
        for b_idx, (b_lbl, b_hdr, b_insns) in enumerate(blocks):
            if not b_insns:
                continue
            mc_b = _COND_BR_RE.match(b_insns[-1])
            if not mc_b:
                continue
            br_c, bt_lbl, bf_lbl = mc_b.group(1), mc_b.group(2), mc_b.group(3)
            # Require a downstream guard block `bt_lbl` (single pred b_lbl, empty, br i1 %cond)
            # OR that %cond feeds br_c (matching JumpThreading's profitability for unfolding)
            if bt_lbl not in by_lbl or preds_all.get(bt_lbl) != [b_lbl]:
                continue
            g_ins = blocks[by_lbl[bt_lbl]][2]
            if len(g_ins) != 1:
                continue
            mc_g = _COND_BR_RE.match(g_ins[0])
            if not mc_g:
                continue
            guard_cond = mc_g.group(1)
            if not (br_c == guard_cond or (br_c in or_i1_defs and guard_cond in or_i1_defs[br_c])):
                continue

            # Check if guard_cond is known constant on predecessors of b_lbl:
            # (1) phi i1 in b_lbl with both true and false incoming values, OR
            # (2) dominating diamond P1 -> (P2, b_lbl) branching on guard_cond.
            cond_known = False
            for ins in b_insns:
                mp = _PHI_RE.match(ins)
                if mp and mp.group(1) == guard_cond and mp.group(2).strip() == "i1":
                    vals = {v.strip() for v, _ in _PHI_PAIR_RE.findall(mp.group(3))}
                    if "true" in vals and "false" in vals:
                        cond_known = True
                    break
            if not cond_known:
                b_preds = preds_all.get(b_lbl, [])
                if len(b_preds) == 2:
                    for p1, p2 in ((b_preds[0], b_preds[1]), (b_preds[1], b_preds[0])):
                        if p1 in by_lbl and p2 in by_lbl and preds_all.get(p2) == [p1]:
                            p1_ins = blocks[by_lbl[p1]][2]
                            p2_ins = blocks[by_lbl[p2]][2]
                            if p1_ins and p2_ins:
                                mc_p1 = _COND_BR_RE.match(p1_ins[-1])
                                mu_p2 = _UNCOND_BR_RE.match(p2_ins[-1])
                                if mc_p1 and mu_p2 and mc_p1.group(1) == guard_cond and mu_p2.group(1) == b_lbl:
                                    if {mc_p1.group(2), mc_p1.group(3)} == {p2, b_lbl}:
                                        cond_known = True
                                        break
            if not cond_known:
                continue

            # Find the first contiguous run of `select i1 guard_cond, ...` in b_insns
            run_start = None
            run_sels: list[tuple[str, str, str, str]] = []
            for ii, ins in enumerate(b_insns[:-1]):
                ms = _SEL_RE_JT.match(ins)
                if ms and ms.group(2) == guard_cond:
                    if run_start is None:
                        run_start = ii
                    run_sels.append((ms.group(1), ms.group(3), ms.group(4).strip(), ms.group(5).strip()))
                elif run_start is not None:
                    break
            if run_start is None:
                continue

            run_end = run_start + len(run_sels)
            true_lbl = str(_next_synth_lbl)
            merge_lbl = str(_next_synth_lbl + 1)
            _next_synth_lbl += 2

            # Upstream tryToUnfoldSelectInCurrBB PHI order:
            # last select first, then earlier selects prepended at begin() -> [s_{k-2}, ..., s_0, s_{k-1}]
            if len(run_sels) >= 2:
                ordered_sels = list(reversed(run_sels[:-1])) + [run_sels[-1]]
            else:
                ordered_sels = list(run_sels)
            merge_phis = [
                f"{sdst} = phi {sty} [ {stv}, %{true_lbl} ], [ {sfv}, %{b_lbl} ]"
                for sdst, sty, stv, sfv in ordered_sels
            ]

            head_insns = b_insns[:run_start] + [f"br i1 {guard_cond}, label %{true_lbl}, label %{merge_lbl}"]
            true_insns = [f"br label %{merge_lbl}"]
            merge_insns = merge_phis + b_insns[run_end:]

            blocks[b_idx] = (b_lbl, b_hdr, head_insns)
            blocks.insert(b_idx + 1, (true_lbl, f"{true_lbl}: ; preds = %{b_lbl}", true_insns))
            blocks.insert(b_idx + 2, (merge_lbl, f"{merge_lbl}: ; preds = %{b_lbl}, %{true_lbl}", merge_insns))

            # Update successors of original b_lbl (bt_lbl, bf_lbl) to reference merge_lbl instead of b_lbl
            for succ_lbl in (bt_lbl, bf_lbl):
                _jt_replace_phi_pred(blocks, succ_lbl, b_lbl, merge_lbl)

            changed = True
            did_unfold_or_thread = True
            break

        if not did_unfold_or_thread:
            break

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True


@dataclass
class PerFragmentInfo:
    is_per_sample: bool = False
    per_sample_reasons: list[str] = field(default_factory=list)


_PER_SAMPLE_INTRINSICS = (
    "@llvm.bifrost.ld.var.sample",
    "@llvm.bifrost.sample.id",
    "@llvm.bifrost.sample.pos",
    "@llvm.bifrost.sample.mask",
    "@llvm.bifrost.interpolate.at.sample",
    "@llvm.bifrost.ld.sysval.sample_id",
    "@llvm.bifrost.ld.sysval.sample_position",
)


def analyze_mali_per_fragment(ir_text: str) -> PerFragmentInfo:
    """Mali::MaliPerFragment::run (0x24904d0) analysis.

    Inspects @__start for per-sample fragment execution intrinsics and
    `function_metadata` to classify whether the shader can run at per-fragment
    rate or must execute at per-sample rate.
    """
    info = PerFragmentInfo()
    for intr in _PER_SAMPLE_INTRINSICS:
        if intr in ir_text:
            info.is_per_sample = True
            info.per_sample_reasons.append(intr)
    return info


def run_mali_per_fragment(ir_text: str) -> tuple[str, bool]:
    """NewPM wrapper for Mali::MaliPerFragment::run (0x24904d0).

    Performs per-fragment vs per-sample classification without mutating SSA IR
    (upstream records the result in `function_metadata`).
    """
    _ = analyze_mali_per_fragment(ir_text)
    return ir_text, False


_FPTRUNC_RE = re.compile(r"^(%\d+)\s*=\s*fptrunc\s+float\s+(%\d+)\s+to\s+half$")
_FPEXT_RE = re.compile(r"^(%\d+)\s*=\s*fpext\s+half\s+(%\d+)\s+to\s+float$")
_HALF_BINOP_RE = re.compile(
    r"^(%\d+)\s*=\s*(fadd|fsub|fmul)\s+((?:[a-z]+\s+)*)half\s+([^,]+),\s*(.+)$"
)


def run_valhall_promote_precision(ir_text: str) -> tuple[str, bool]:
    """Mali::ValhallPromotePrecision::run (0x1f967b0).

    Mirrors Valhall fp16/fp32 precision promotion:
      - Eliminates round-trip `fpext half (fptrunc float %x to half) to float`
        when the `fptrunc` has no other uses.
      - Promotes single-use `half` arithmetic (`fadd`/`fsub`/`fmul`) whose
        operands come from `fptrunc float -> half` (or half constants) and whose
        only use is `fpext half -> float` directly to `float` arithmetic.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    # Count uses of every SSA reg
    uses: dict[str, int] = {}
    for _, _, insns in blocks:
        for ins in insns:
            md = _DEF_RE.match(ins)
            rhs = md.group(2) if md else ins
            for tok in _REG_USE_RE.findall(rhs):
                uses[tok] = uses.get(tok, 0) + 1

    fptrunc_src: dict[str, str] = {}
    half_binop_info: dict[str, tuple[str, str, str, str]] = {}
    for _, _, insns in blocks:
        for ins in insns:
            mt = _FPTRUNC_RE.match(ins)
            if mt:
                fptrunc_src[mt.group(1)] = mt.group(2)
                continue
            mb = _HALF_BINOP_RE.match(ins)
            if mb:
                half_binop_info[mb.group(1)] = (
                    mb.group(2),
                    mb.group(3),
                    mb.group(4).strip(),
                    mb.group(5).strip(),
                )

    changed = False
    repls: dict[str, str] = {}
    dead_regs: set[str] = set()

    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        new_insns: list[str] = []
        for ins in insns:
            me = _FPEXT_RE.match(ins)
            if me:
                dst, src = me.group(1), me.group(2)
                if src in fptrunc_src and uses.get(src, 0) == 1:
                    repls[dst] = fptrunc_src[src]
                    dead_regs.add(src)
                    changed = True
                    continue
                if src in half_binop_info and uses.get(src, 0) == 1:
                    op, fmf, a, b = half_binop_info[src]
                    a_f32 = fptrunc_src.get(a) if a.startswith("%") else a
                    b_f32 = fptrunc_src.get(b) if b.startswith("%") else b
                    if a_f32 is not None and b_f32 is not None:
                        new_insns.append(f"{dst} = {op} {fmf}float {a_f32}, {b_f32}")
                        dead_regs.add(src)
                        if a.startswith("%") and uses.get(a, 0) == 1:
                            dead_regs.add(a)
                        if b.startswith("%") and uses.get(b, 0) == 1:
                            dead_regs.add(b)
                        changed = True
                        continue
            new_insns.append(ins)
        blocks[b_idx] = (lbl, hdr, new_insns)

    if not changed:
        return ir_text, False

    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        cleaned: list[str] = []
        for ins in insns:
            md = _DEF_RE.match(ins)
            if md and md.group(1) in dead_regs:
                continue
            cur = ins
            for old_r, new_r in repls.items():
                cur = re.sub(rf"(?<!\w){re.escape(old_r)}(?!\w)", new_r, cur)
            cleaned.append(cur)
        blocks[b_idx] = (lbl, hdr, cleaned)

    return _rebuild_ir(ir_text, m, blocks, renumber=True), True


_SINKABLE_ARITH_OPS = (
    "add ", "sub ", "mul ", "and ", "or ", "xor ", "shl ", "lshr ", "ashr ",
    "fadd ", "fsub ", "fmul ", "fneg ",
    "trunc ", "zext ", "sext ", "fptrunc ", "fpext ", "bitcast ",
    "sitofp ", "uitofp ", "fptosi ", "fptoui ",
)


def run_mali_find_best_block_fragment(ir_text: str) -> tuple[str, bool]:
    """Mali::MaliFindBestBlockFragment::run (0x244fe60) + FindBestBlock::*.

    Mirrors FindBestBlock::{gatherInstructions, findHoistTargetBB, addBlocksBetween,
    hoistSingleInst, trySink, sinkArith}:
      - Computes CFG dominators.
      - Sinks pure single-use arithmetic instructions (`sinkArith` / `trySink`)
        defined in block B into their sole consumer block U when B strictly
        dominates U, U has no backedge loop nesting above B, and the sole use
        is not a PHI node (reducing live-range register pressure across branches).
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    if len(blocks) <= 1:
        return ir_text, False

    block_order = [lbl for lbl, _, _ in blocks]
    preds = _compute_preds(blocks)
    dom = _compute_dominators(block_order, preds)
    by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}

    # Detect loop headers (any block with a predecessor that it dominates)
    loop_blocks: set[str] = set()
    for lbl in block_order:
        for p in preds.get(lbl, []):
            if lbl in dom.get(p, set()):
                loop_blocks.add(lbl)
                loop_blocks.add(p)

    # Gather use sites (block_lbl, ins_idx) for every SSA register
    use_sites: dict[str, list[tuple[str, bool]]] = {}
    for lbl, _, insns in blocks:
        for ins in insns:
            md = _DEF_RE.match(ins)
            rhs = md.group(2) if md else ins
            is_phi = rhs.startswith("phi ")
            for tok in _REG_USE_RE.findall(rhs):
                use_sites.setdefault(tok, []).append((lbl, is_phi))

    changed = False
    # Sink pure arithmetic instructions from dominator B into sole non-PHI user block U
    for b_idx in range(len(blocks)):
        b_lbl, b_hdr, b_insns = blocks[b_idx]
        if not b_insns:
            continue
        to_move: list[tuple[int, str, str]] = []
        for i, ins in enumerate(b_insns[:-1]):
            md = _DEF_RE.match(ins)
            if not md:
                continue
            reg, rhs = md.group(1), md.group(2).strip()
            if not rhs.startswith(_SINKABLE_ARITH_OPS):
                continue
            sites = use_sites.get(reg, [])
            if not sites:
                continue
            target_blocks = {s_lbl for s_lbl, _ in sites}
            if len(target_blocks) != 1:
                continue
            u_lbl = next(iter(target_blocks))
            if u_lbl == b_lbl or any(is_phi for _, is_phi in sites):
                continue
            if b_lbl not in dom.get(u_lbl, set()):
                continue
            if u_lbl in loop_blocks and b_lbl not in loop_blocks:
                continue
            to_move.append((i, ins, u_lbl))

        if to_move:
            moved_indices = {i for i, _, _ in to_move}
            blocks[b_idx] = (
                b_lbl,
                b_hdr,
                [ins for idx, ins in enumerate(b_insns) if idx not in moved_indices],
            )
            for _, ins, u_lbl in to_move:
                u_idx = by_lbl[u_lbl]
                ul, uh, uins = blocks[u_idx]
                # Insert immediately after any PHI nodes in target block
                insert_pos = 0
                while insert_pos < len(uins) and "= phi " in uins[insert_pos]:
                    insert_pos += 1
                uins = uins[:insert_pos] + [ins] + uins[insert_pos:]
                blocks[u_idx] = (ul, uh, uins)
                changed = True

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True


_VEC_FPTRUNC_RE = re.compile(r"^(%\d+)\s*=\s*fptrunc\s+<2 x float>\s+(%\d+)\s+to\s+<2 x half>$")
_VEC_FPEXT_RE = re.compile(r"^(%\d+)\s*=\s*fpext\s+<2 x half>\s+(%\d+)\s+to\s+<2 x float>$")
_VEC_BC_TO_I32_RE = re.compile(r"^(%\d+)\s*=\s*bitcast\s+<2 x half>\s+(%\d+)\s+to\s+i32$")
_VEC_BC_FROM_I32_RE = re.compile(r"^(%\d+)\s*=\s*bitcast\s+i32\s+(%\d+)\s+to\s+<2 x half>$")


def run_valhall_simd_conv(ir_text: str) -> tuple[str, bool]:
    """Mali::ValhallSIMDConv::run (0x1f9ab40).

    Mirrors Valhall SIMD conversion pass on `<2 x half>` / `<2 x float>` pairs:
      - Eliminates round-trip `bitcast i32 (bitcast <2 x half> %x to i32) to <2 x half>`.
      - Eliminates redundant `fpext <2 x half> (fptrunc <2 x float> %x to <2 x half>) to <2 x float>`.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    trunc_map: dict[str, str] = {}
    bc_map: dict[str, str] = {}
    repls: dict[str, str] = {}
    changed = False

    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        new_insns: list[str] = []
        for ins in insns:
            cur = ins
            for old_r, new_r in repls.items():
                cur = re.sub(rf"(?<!\w){re.escape(old_r)}(?!\w)", new_r, cur)
            mt = _VEC_FPTRUNC_RE.match(cur)
            if mt:
                trunc_map[mt.group(1)] = mt.group(2)
                new_insns.append(cur)
                continue
            me = _VEC_FPEXT_RE.match(cur)
            if me and me.group(2) in trunc_map:
                repls[me.group(1)] = trunc_map[me.group(2)]
                changed = True
                continue
            mb1 = _VEC_BC_TO_I32_RE.match(cur)
            if mb1:
                bc_map[mb1.group(1)] = mb1.group(2)
                new_insns.append(cur)
                continue
            mb2 = _VEC_BC_FROM_I32_RE.match(cur)
            if mb2 and mb2.group(2) in bc_map:
                repls[mb2.group(1)] = bc_map[mb2.group(2)]
                changed = True
                continue
            new_insns.append(cur)
        blocks[b_idx] = (lbl, hdr, new_insns)

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True


@dataclass
class AlphaInfo:
    blend_count: int = 0
    alpha_kind: str = "unknown"  # "const_one" | "const_zero" | "const" | "dynamic" | "unknown"
    const_alpha: Optional[float] = None


_BLEND_CALL_RE = re.compile(r"call\s+void\s+@llvm\.bifrost\.blend\.[^(]+\((.+)\)")
_INS_LANE3_RE = re.compile(
    r"^(%\d+)\s*=\s*insertelement\s+<4 x float>\s+[^,]+,\s*float\s+([^,]+),\s*i(?:32|64)\s+3$"
)


def process_color_alpha(ir_text: str) -> AlphaInfo:
    """Mali::MaliAlphaInfo::run (0x2430850) + MaliAlphaInfoImpl::processColor (0x24312a0).

    Locates `@llvm.bifrost.blend.*` calls in fragment shaders and traces the
    alpha component of the color operand (`insertelement <4 x float> ..., 3` or
    constant vector literal) to determine whether the output alpha is constant
    1.0 (opaque), 0.0 (transparent), another constant, or dynamic.
    """
    info = AlphaInfo()
    lane3_def: dict[str, str] = {}
    for line in ir_text.splitlines():
        s = line.strip()
        mi = _INS_LANE3_RE.match(s)
        if mi:
            lane3_def[mi.group(1)] = mi.group(2).strip()
        mb = _BLEND_CALL_RE.search(s)
        if mb:
            info.blend_count += 1
            args = mb.group(1)
            # Check for <4 x float> %reg or <4 x float> <float ..., float a>
            m_cv = re.search(
                r"<4 x float>\s*<float\s+[^,]+,\s*float\s+[^,]+,\s*float\s+[^,]+,\s*float\s+([^>]+)>",
                args,
            )
            alpha_tok: Optional[str] = None
            if m_cv:
                alpha_tok = m_cv.group(1).strip()
            else:
                m_rv = re.search(r"<4 x float>\s+(%\d+)", args)
                if m_rv and m_rv.group(1) in lane3_def:
                    alpha_tok = lane3_def[m_rv.group(1)]
            if alpha_tok is not None:
                try:
                    val = float(alpha_tok)
                    info.const_alpha = val
                    if val == 1.0:
                        info.alpha_kind = "const_one"
                    elif val == 0.0:
                        info.alpha_kind = "const_zero"
                    else:
                        info.alpha_kind = "const"
                except ValueError:
                    info.alpha_kind = "dynamic"
            elif info.alpha_kind == "unknown":
                info.alpha_kind = "dynamic"
    return info


def run_mali_alpha_info(ir_text: str) -> tuple[str, bool]:
    """NewPM wrapper for Mali::MaliAlphaInfo::run (0x2430850).

    Pure analysis pass recording alpha metadata in `function_metadata` without
    mutating SSA IR.
    """
    _ = process_color_alpha(ir_text)
    return ir_text, False


_BARRIER_CALL_RE = re.compile(r"^(?:tail\s+)?call\s+void\s+@llvm\.bifrost\.barrier\b")


def _is_memory_side_effect(ins: str) -> bool:
    if ins.startswith(("load ", "store ", "atomicrmw ", "cmpxchg ")):
        return True
    md = _DEF_RE.match(ins)
    if md:
        rhs = md.group(2).strip()
        if rhs.startswith(("load ", "atomicrmw ", "cmpxchg ")):
            return True
        if _is_trivially_dead_rhs(rhs):
            return False
        if rhs.startswith(("call ", "tail call ")):
            return True
        return False
    if ins.startswith(("call ", "tail call ")) and not _BARRIER_CALL_RE.match(ins):
        return True
    return False


def run_mali_optimize_barrier(ir_text: str) -> tuple[str, bool]:
    """Mali::MaliOptimizeBarrier::run (0x24880f0).

    Eliminates redundant consecutive `@llvm.bifrost.barrier*` calls within a
    basic block when no memory-accessing or side-effecting instruction
    intervenes between them.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    changed = False

    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        new_insns: list[str] = []
        barrier_active = False
        for ins in insns:
            if _BARRIER_CALL_RE.match(ins):
                if barrier_active:
                    changed = True
                    continue
                barrier_active = True
                new_insns.append(ins)
                continue
            if _is_memory_side_effect(ins):
                barrier_active = False
            new_insns.append(ins)
        blocks[b_idx] = (lbl, hdr, new_insns)

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True




def _run_mali_find_best_block_pre_ua(ir_text: str) -> tuple[str, bool]:
    """Unprinted Mali::FindBestBlock::run (0x244edb0) running before MaliUniformAllocation:
      1. hoistSingleInst (0x244d7c0): hoist constant-value `@llvm.bifrost.st.cvt.f16.p9f16`
         output stores (and their entry-independent operand chain: get.internal.vertex.id,
         lea.attr.f16, extractelement, insertelement, bitcast, inttoptr) from a post-dominating
         exit block into the entry block right before its terminator.
      2. trySink (0x244e0a0): sink `@llvm.bifrost.ld.attr.*` calls from block B to the
         nearest common dominator U of all their uses (inserted right after U's PHIs)
         when B strictly dominates U and U is not inside a loop deeper than B.
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False
    blocks = _split_blocks(m.group(2))
    if len(blocks) <= 1:
        return ir_text, False

    block_order = [lbl for lbl, _, _ in blocks]
    preds = _compute_preds(blocks)
    dom = _compute_dominators(block_order, preds)
    by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}

    # Detect loop blocks (any block with a backedge pred dominated by it)
    loop_blocks: set[str] = set()
    for lbl in block_order:
        for pr in preds.get(lbl, []):
            if lbl in dom.get(pr, set()):
                loop_blocks.add(lbl)
                loop_blocks.add(pr)

    changed = False

    # Compute post-dominators (reverse CFG from exit blocks) for safe hoisting
    succs: dict[str, list[str]] = {lbl: [] for lbl in block_order}
    for lbl in block_order:
        for pr in preds.get(lbl, []):
            if pr in succs and lbl not in succs[pr]:
                succs[pr].append(lbl)
    all_blks_set = set(block_order)
    pdom: dict[str, set[str]] = {
        lbl: ({lbl} if not succs[lbl] else set(all_blks_set))
        for lbl in block_order
    }
    pdom_changed = True
    while pdom_changed:
        pdom_changed = False
        for lbl in reversed(block_order):
            s_list = succs[lbl]
            if not s_list:
                continue
            new_pd = {lbl} | set.intersection(*(pdom[s] for s in s_list))
            if new_pd != pdom[lbl]:
                pdom[lbl] = new_pd
                pdom_changed = True

    # 1. hoistSingleInst (0x244bca0): hoist st.cvt.* chains from a post-dominating exit
    #    block into the deepest dominating block that defines all external operands (or
    #    entry %0 if all operands are constants/pure exit-block instructions), provided
    #    the target block is post-dominated by the exit block and not in a loop.
    entry_lbl = block_order[0]
    def_blk: dict[str, str] = {}
    for _lbl, _, _bins in blocks:
        for _eins in _bins:
            _emd = _DEF_RE.match(_eins)
            if _emd:
                def_blk[_emd.group(1)] = _lbl
    _HOISTABLE_KEYS = (
        "@llvm.bifrost.get.internal.vertex.id()",
        "@llvm.bifrost.lea.attr.",
        "@llvm.bifrost.sitofp.",
        "@llvm.bifrost.uitofp.",
        "= extractelement ",
        "= insertelement ",
        "= bitcast ",
        "= inttoptr ",
        "= fsub ",
        "= fadd ",
        "= fmul ",
        "= fneg ",
    )
    for b_idx in range(1, len(blocks)):
        b_lbl, b_hdr, b_insns = blocks[b_idx]
        if not b_insns or not b_insns[-1].startswith("ret "):
            continue
        blk_defs: dict[str, int] = {}
        for ii, ins in enumerate(b_insns):
            md = _DEF_RE.match(ins)
            if md:
                blk_defs[md.group(1)] = ii
        b_doms = dom.get(b_lbl, set())
        hoist_target: dict[int, str] = {}
        hoist_order: list[int] = []
        for ii, ins in enumerate(b_insns):
            mst = re.match(
                r"^call\s+void\s+@llvm\.bifrost\.st\.cvt\.[a-z0-9]+\.p9[a-z0-9]+\(",
                ins,
            )
            if not mst:
                continue
            # Mirror Mali::FindBestBlock::hoistOperands (0x244bca0): post-order DFS of operands
            chain_order: list[int] = []
            visited_c: set[int] = set()
            ext_doms: set[str] = set()
            ok = True

            def _dfs_hoist(idx_i: int) -> None:
                nonlocal ok
                if not ok or idx_i in visited_c:
                    return
                visited_c.add(idx_i)
                dins = b_insns[idx_i]
                if idx_i != ii and not any(k in dins for k in _HOISTABLE_KEYS):
                    ok = False
                    return
                md_c = _DEF_RE.match(dins)
                rhs_c = md_c.group(2) if md_c else dins
                for tok in _REG_USE_RE.findall(rhs_c):
                    if tok in blk_defs:
                        _dfs_hoist(blk_defs[tok])
                    else:
                        db = def_blk.get(tok, entry_lbl)
                        if db == b_lbl or db not in b_doms:
                            ok = False
                            return
                        ext_doms.add(db)
                chain_order.append(idx_i)

            _dfs_hoist(ii)
            if ok:
                target_lbl = (
                    max(ext_doms, key=lambda d: len(dom.get(d, set())))
                    if ext_doms
                    else entry_lbl
                )
                if (
                    target_lbl != b_lbl
                    and target_lbl not in loop_blocks
                    and b_lbl in pdom.get(target_lbl, set())
                    and blocks[by_lbl[target_lbl]][2]
                ):
                    for ci in chain_order:
                        if ci not in hoist_target:
                            hoist_target[ci] = target_lbl
                            hoist_order.append(ci)
                        else:
                            prev_t = hoist_target[ci]
                            if len(dom.get(target_lbl, set())) < len(dom.get(prev_t, set())):
                                hoist_target[ci] = target_lbl
        if hoist_target:
            by_target: dict[str, list[int]] = {}
            for ci in hoist_order:
                by_target.setdefault(hoist_target[ci], []).append(ci)
            for t_lbl, ci_list in by_target.items():
                t_idx = by_lbl[t_lbl]
                tl, th, tinsns = blocks[t_idx]
                blocks[t_idx] = (tl, th, tinsns[:-1] + [b_insns[ci] for ci in ci_list] + [tinsns[-1]])
            blocks[b_idx] = (b_lbl, b_hdr, [ins for ii, ins in enumerate(b_insns) if ii not in hoist_target])
            changed = True

    # 2. trySink (0x244e0a0) driven by Mali::FindBestBlock::run (0x244f0fc..0x244f43c):
    #    Iterate blocks in reverse order; within each block collect sinkable candidates
    #    (@llvm.bifrost.ld.attr.*) and walk them in reverse order, running `while trySink(I):`.
    #    Each trySink(I) computes the same-block pure-use transitive closure ToSink (no PHI,
    #    no terminator, no memory read/write) and sinks ToSink (in original block order)
    #    to the nearest common dominator BestBB of all out-of-block uses (before FirstInsertionPt).
    _PHI_PAIR_RE = re.compile(r"\[\s*([^,\]]+),\s*%(\d+)\s*\]")

    def _is_pure_sinkable_user(ins: str) -> bool:
        md_u = _DEF_RE.match(ins)
        if not md_u:
            return False
        rhs_u = md_u.group(2)
        if rhs_u.startswith("phi ") or rhs_u.startswith("load ") or rhs_u.startswith("store "):
            return False
        if rhs_u.startswith(("br ", "ret ", "switch ", "unreachable")):
            return False
        if rhs_u.startswith("call "):
            # Only pure (readnone/readonly-free) math/intrinsic calls can be sunk with ld.attr
            if any(k in rhs_u for k in ("@llvm.fma.", "@llvm.fabs.", "@llvm.minnum.", "@llvm.maxnum.",
                                        "@llvm.floor.", "@llvm.ceil.", "@llvm.trunc.", "@llvm.round.",
                                        "@llvm.abs.", "@llvm.smin.", "@llvm.smax.", "@llvm.umin.", "@llvm.umax.",
                                        "@llvm.fshl.", "@llvm.fshr.", "@llvm.bitreverse.", "@llvm.ctpop.",
                                        "@llvm.bifrost.recip.", "@llvm.bifrost.rsqrt.", "@llvm.bifrost.sqrt.",
                                        "@llvm.bifrost.log2.", "@llvm.bifrost.exp2.", "@llvm.bifrost.sin.",
                                        "@llvm.bifrost.cos.", "@llvm.bifrost.fclamp.", "@llvm.bifrost.f2i",
                                        "@llvm.bifrost.i2f", "@llvm.bifrost.cvt.")):
                return True
            return False
        return True

    def _try_sink_reg(seed_reg: str, cur_b_idx: int) -> tuple[bool, int]:
        b_lbl, b_hdr, b_insns = blocks[cur_b_idx]
        # Build use index across all blocks: reg -> list of (blk_idx, ins_idx, ins)
        # Fast scan: only needed for regs in worklist, so build global def->uses map once per call
        uses_map: dict[str, list[tuple[int, int, str]]] = {}
        reg_to_idx_in_b: dict[str, int] = {}
        for ii, ins in enumerate(b_insns):
            md_i = _DEF_RE.match(ins)
            if md_i:
                reg_to_idx_in_b[md_i.group(1)] = ii
        if seed_reg not in reg_to_idx_in_b:
            return False, cur_b_idx

        for bi, (lbl, _, insns) in enumerate(blocks):
            for ii, ins in enumerate(insns):
                md_i = _DEF_RE.match(ins)
                rhs_i = md_i.group(2) if md_i else ins
                for tok in _REG_USE_RE.findall(rhs_i):
                    uses_map.setdefault(tok, []).append((bi, ii, ins))

        worklist = [seed_reg]
        to_sink: set[str] = set()
        best_bb: Optional[str] = None
        popped_in_b = 0
        while worklist:
            if popped_in_b >= 16:
                return False, cur_b_idx
            cur_reg = worklist.pop()
            popped_in_b += 1
            if cur_reg in to_sink:
                continue
            for ubi, uii, uins in reversed(uses_map.get(cur_reg, ())):
                if ubi == cur_b_idx:
                    if not _is_pure_sinkable_user(uins):
                        return False, cur_b_idx
                    umd = _DEF_RE.match(uins)
                    if not umd:
                        return False, cur_b_idx
                    ureg = umd.group(1)
                    if ureg not in to_sink:
                        worklist.append(ureg)
                else:
                    ulbl = blocks[ubi][0]
                    umd = _DEF_RE.match(uins)
                    urhs = umd.group(2) if umd else uins
                    if urhs.startswith("phi "):
                        # Upstream trySink (0x244e250..0x244e3fc) computes NCD over all
                        # incoming blocks of the PHINode (so a PHI merging from another
                        # branch anchored at B keeps BestBB == B and aborts sinking).
                        use_bbs = [plbl for _, plbl in _PHI_PAIR_RE.findall(urhs)]
                        if not use_bbs:
                            return False, cur_b_idx
                    else:
                        use_bbs = [ulbl]
                    for ubb in use_bbs:
                        if best_bb is None:
                            best_bb = ubb
                        else:
                            common = dom[best_bb] & dom[ubb]
                            if not common:
                                return False, cur_b_idx
                            best_bb = max(common, key=lambda b: len(dom[b]))
                        if best_bb == b_lbl or b_lbl not in dom.get(best_bb, set()):
                            return False, cur_b_idx
            to_sink.add(cur_reg)

        if best_bb is None or best_bb == b_lbl or best_bb in loop_blocks or b_lbl not in dom.get(best_bb, set()):
            return False, cur_b_idx

        # Preserve original program order of to_sink instructions in b_insns
        sunk_insns: list[str] = []
        new_b_insns: list[str] = []
        for ins in b_insns:
            md_i = _DEF_RE.match(ins)
            if md_i and md_i.group(1) in to_sink:
                sunk_insns.append(ins)
            else:
                new_b_insns.append(ins)
        if not sunk_insns:
            return False, cur_b_idx

        blocks[cur_b_idx] = (b_lbl, b_hdr, new_b_insns)
        ti = by_lbl[best_bb]
        tl, th, tinsns = blocks[ti]
        phi_end = 0
        while phi_end < len(tinsns) and " = phi " in tinsns[phi_end]:
            phi_end += 1
        blocks[ti] = (tl, th, tinsns[:phi_end] + sunk_insns + tinsns[phi_end:])
        return True, ti

    for b_idx in range(len(blocks) - 1, -1, -1):
        _, _, b_insns = blocks[b_idx]
        cands: list[str] = []
        for ins in b_insns:
            md_c = _DEF_RE.match(ins)
            if md_c and "@llvm.bifrost.ld.attr." in md_c.group(2):
                cands.append(md_c.group(1))
        for reg in reversed(cands):
            cur_bi = b_idx
            while True:
                ok_s, next_bi = _try_sink_reg(reg, cur_bi)
                if not ok_s:
                    break
                changed = True
                cur_bi = next_bi

    if not changed:
        return ir_text, False

    flat: list[str] = []
    for idx, (lbl, hdr, insns) in enumerate(blocks):
        if idx > 0 and hdr:
            flat.append(hdr)
        flat.extend(f"  {x}" for x in insns)
    flat = _renumber_function_lines(flat)
    new_ir = ir_text[: m.start()] + m.group(1) + "\n".join(flat) + m.group(3) + ir_text[m.end() :]
    return new_ir, True


def run_mali_hoist_atest(ir_text: str) -> tuple[str, bool]:
    """Mali::FindBestBlock::findHoistTargetBB (0x244c120) + hoistSingleInst (0x244d7c0)
    for `@llvm.bifrost.atest.*` in fragment shaders (runs before MaliUniformAllocation).

    Hoists `@llvm.bifrost.atest.*` up the dominator tree to the highest dominating block
    `TargetBB` such that:
      - All SSA operands of `atest` are defined in `TargetBB` or a dominator of `TargetBB`,
      - No `@llvm.bifrost.discard` exists in any block other than `TargetBB` (or dominators of
        `TargetBB`) that can reach `atest`'s block, and
      - `TargetBB` strictly dominates `atest`'s block (placing `atest` right before `TargetBB`'s
        terminator).
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False

    blocks = _split_blocks(m.group(2))
    if len(blocks) <= 1:
        return ir_text, False

    block_order = [lbl for lbl, _, _ in blocks]
    preds = _compute_preds(blocks)
    dom = _compute_dominators(block_order, preds)
    by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}

    # Map each SSA reg -> defining block label, and find all blocks containing discard
    def_blk: dict[str, str] = {}
    discard_blks: set[str] = set()
    for lbl, _, insns in blocks:
        for ins in insns:
            md = _DEF_RE.match(ins)
            if md:
                def_blk[md.group(1)] = lbl
            if "@llvm.bifrost.discard(" in ins:
                discard_blks.add(lbl)

    changed = False
    for b_idx, (b_lbl, _, b_insns) in enumerate(blocks):
        if b_idx == 0:
            continue
        for li, ins in enumerate(b_insns):
            if "@llvm.bifrost.atest." not in ins:
                continue
            md = _DEF_RE.match(ins)
            if not md:
                continue
            rhs = ins.split("=", 1)[1]
            op_regs = _REG_USE_RE.findall(rhs)
            # Walk UP the immediate-dominator chain from b_lbl (mirroring FindBestBlock::run
            # 0x244f628..0x244f714 + 0x244c7f0): hoist from cur_lbl to idom(cur_lbl) as long as
            # all operands dominate idom(cur_lbl) and no block strictly between idom(cur_lbl)
            # and cur_lbl (nor cur_lbl itself when cur_lbl != b_lbl) contains a discard or
            # memory-writing store/call.
            def _has_mem_barrier(bl_name: str, stop_idx: Optional[int] = None) -> bool:
                ins_list = blocks[by_lbl[bl_name]][2]
                lim = len(ins_list) if stop_idx is None else stop_idx
                for k_ins in ins_list[:lim]:
                    if (
                        "@llvm.bifrost.discard(" in k_ins
                        or k_ins.startswith("store ")
                        or " store " in k_ins
                        or "@llvm.bifrost.st." in k_ins
                        or "@llvm.bifrost.blend." in k_ins
                    ):
                        return True
                return False

            def _is_pure_intra(instr: str) -> bool:
                md_p = _DEF_RE.match(instr)
                if not md_p:
                    return False
                rhs_p = md_p.group(2)
                if rhs_p.startswith(("phi ", "alloca ", "load ", "store ", "br ", "ret ", "switch ", "unreachable")):
                    return False
                if rhs_p.startswith("call "):
                    if any(k in rhs_p for k in (
                        "@llvm.bifrost.st.", "@llvm.bifrost.blend", "@llvm.bifrost.atest",
                        "@llvm.bifrost.discard", "@llvm.bifrost.tex", "@llvm.bifrost.ld.attr",
                        "@llvm.bifrost.ld.var", "@llvm.bifrost.get.sample.position.array",
                        "@llvm.bifrost.get.buffer.of", "@llvm.bifrost.get.attribute.index",
                    )):
                        return False
                return True

            target_lbl: Optional[str] = None
            blocked_pair: Optional[tuple[str, str]] = None
            stopped_by_btw = False
            cur_h = b_lbl
            while True:
                strict_d = dom.get(cur_h, set()) - {cur_h}
                if not strict_d:
                    break
                idom_h = max(strict_d, key=lambda d: len(dom.get(d, set())))
                if not blocks[by_lbl[idom_h]][2]:
                    break
                idom_doms = dom.get(idom_h, set())
                if not all(def_blk.get(r, block_order[0]) in idom_doms for r in op_regs):
                    break
                # Check blocks strictly between idom_h and cur_h (addBlocksBetween 0x244bae0)
                btw: set[str] = set()
                wl_chk = [pr for pr in preds.get(cur_h, []) if pr != idom_h]
                while wl_chk:
                    cb = wl_chk.pop()
                    if cb in btw or cb == idom_h or cb == cur_h:
                        continue
                    btw.add(cb)
                    for pr in preds.get(cb, []):
                        if pr not in btw and pr != idom_h:
                            wl_chk.append(pr)
                if any(_has_mem_barrier(cb) for cb in btw):
                    stopped_by_btw = True
                    break
                cur_blocked = (
                    _has_mem_barrier(cur_h, stop_idx=li)
                    if cur_h == b_lbl
                    else _has_mem_barrier(cur_h)
                )
                if cur_blocked:
                    break
                target_lbl = idom_h
                cur_h = idom_h
            if target_lbl is None:
                # Intra-block hoisting (MaliHoistATest 0x244c7f0): when inter-block hoisting
                # is blocked (e.g. by memory/atomic barriers in `btw`), hoist `atest` up within
                # its own block past preceding non-barrier instructions that do not define any
                # of its operands (i.e. right after the last PHI, operand def, or barrier).
                insert_pos = 0
                for idx_k in range(li):
                    ins_k = b_insns[idx_k]
                    if _PHI_RE.match(ins_k):
                        insert_pos = idx_k + 1
                        continue
                    eq_k = ins_k.find(" = ")
                    if eq_k != -1 and ins_k[:eq_k].strip() in op_regs:
                        insert_pos = idx_k + 1
                        continue
                    if not _is_pure_intra(ins_k):
                        insert_pos = idx_k + 1
                        continue
                if insert_pos < li:
                    moved = b_insns.pop(li)
                    b_insns.insert(insert_pos, moved)
                    changed = True
                break
            if target_lbl is not None:
                moved = b_insns.pop(li)
                t_idx = by_lbl[target_lbl]
                t_lbl, t_hdr, t_insns = blocks[t_idx]
                t_strict_d0 = dom.get(target_lbl, set()) - {target_lbl}
                s2_idom = (
                    max(t_strict_d0, key=lambda d: len(dom.get(d, set())))
                    if t_strict_d0
                    else None
                )
                # Mirror 0x244c7f0 (0x244cd4c..0x244d39c): when hoisting atest into target_lbl
                # across >= 3 blocks in the dom chain (target_lbl has a strict idom s2_idom
                # distinct from b_lbl), sink pure non-pre-used insns in target_lbl after atest
                # (keeping memory barriers like store + their operand chains before atest) and
                # sink pure terminator-operand insns in s2_idom before its terminator.
                if stopped_by_btw and s2_idom is not None and s2_idom != b_lbl and _has_mem_barrier(target_lbl):
                    blocked_pair = (target_lbl, s2_idom)
                if blocked_pair is not None and blocked_pair[0] == target_lbl:
                    # Sink 1 on target_lbl (0x244cf1c..0x244cf78): split after atest;
                    # walk pre-atest insns backwards, moving pure insns with no remaining
                    # users in pre-atest to right after atest (preserving relative order).
                    pre_ins = list(t_insns[:-1])
                    post_ins: list[str] = []
                    term_ins = t_insns[-1]
                    for idx_b in range(len(pre_ins) - 1, -1, -1):
                        cand = pre_ins[idx_b]
                        if not _is_pure_intra(cand):
                            continue
                        creg = _DEF_RE.match(cand).group(1)
                        used_in_pre = False
                        for rem in pre_ins[idx_b + 1 :]:
                            rmd = _DEF_RE.match(rem)
                            rrhs = rmd.group(2) if rmd else rem
                            if creg in _REG_USE_RE.findall(rrhs):
                                used_in_pre = True
                                break
                        if not used_in_pre:
                            post_ins.insert(0, pre_ins.pop(idx_b))
                    blocks[t_idx] = (t_lbl, t_hdr, pre_ins + [moved] + post_ins + [term_ins])
                    # Sink 2 on idom_h (0x244ce4c..0x244d410): split before terminator;
                    # seed worklist with same-block operands of terminator, walk backwards
                    # moving pure worklist insns with no remaining users in head to tail.
                    s2_lbl = blocked_pair[1]
                    s2_idx = by_lbl[s2_lbl]
                    s2_l, s2_h, s2_ins = blocks[s2_idx]
                    s2_head = list(s2_ins[:-1])
                    s2_term = s2_ins[-1]
                    s2_defs = {
                        _DEF_RE.match(x).group(1)
                        for x in s2_head
                        if _DEF_RE.match(x)
                    }
                    wl_s2 = {r for r in _REG_USE_RE.findall(s2_term) if r in s2_defs}
                    s2_tail: list[str] = []
                    for idx_b in range(len(s2_head) - 1, -1, -1):
                        cand = s2_head[idx_b]
                        if not _is_pure_intra(cand):
                            continue
                        cmd = _DEF_RE.match(cand)
                        creg = cmd.group(1)
                        if creg not in wl_s2:
                            continue
                        used_in_head = False
                        for rem in s2_head[idx_b + 1 :]:
                            rmd = _DEF_RE.match(rem)
                            rrhs = rmd.group(2) if rmd else rem
                            if creg in _REG_USE_RE.findall(rrhs):
                                used_in_head = True
                                break
                        if not used_in_head:
                            wl_s2.discard(creg)
                            for op_r in _REG_USE_RE.findall(cmd.group(2)):
                                if op_r in s2_defs:
                                    wl_s2.add(op_r)
                            s2_tail.insert(0, s2_head.pop(idx_b))
                    blocks[s2_idx] = (s2_l, s2_h, s2_head + s2_tail + [s2_term])
                else:
                    blocks[t_idx] = (t_lbl, t_hdr, t_insns[:-1] + [moved, t_insns[-1]])
                changed = True
                # Mirror FindBestBlock::run (0x244f734) -> sinkArith(DstBB=target_lbl, SrcBB=idom(target_lbl)) (0x244c4f0):
                # Find immediate dominator SrcBB of target_lbl; collect blocks between SrcBB and target_lbl
                # via addBlocksBetween (0x244bae0); walk SrcBB backwards and sink pure instructions whose
                # users are all outside BetweenBBs and not PHI nodes in target_lbl.
                t_strict_doms = dom.get(target_lbl, set()) - {target_lbl}
                if t_strict_doms:
                    src_lbl = max(t_strict_doms, key=lambda d: len(dom.get(d, set())))
                    # Only sink when target_lbl has predecessors beyond src_lbl (so BetweenBBs is non-trivial)
                    # or in general for any strict idom when atest hoisted across >= 2 blocks (0x244f688: cmp w8, #3)
                    # Note: 0x244f688 checks Blocks.size() >= 3 (OrigBB, DstBB, SrcBB all distinct).
                    if src_lbl != target_lbl and src_lbl != b_lbl:
                        between_bbs: set[str] = {src_lbl}
                        wl_b = [pr for pr in preds.get(target_lbl, []) if pr != src_lbl]
                        while wl_b:
                            cur_b = wl_b.pop()
                            if cur_b in between_bbs or cur_b == target_lbl:
                                continue
                            between_bbs.add(cur_b)
                            for pr in preds.get(cur_b, []):
                                if pr not in between_bbs:
                                    wl_b.append(pr)
                        s_idx = by_lbl[src_lbl]
                        # Track current block of each user dynamically as instructions move from src_lbl -> target_lbl
                        # Build initial instruction-to-block index for non-src blocks and src_lbl
                        def _is_sink_arith_pure(instr: str) -> bool:
                            md_p = _DEF_RE.match(instr)
                            if not md_p:
                                return False
                            rhs_p = md_p.group(2)
                            if rhs_p.startswith(("phi ", "alloca ", "load ", "store ", "br ", "ret ", "switch ", "unreachable")):
                                return False
                            if rhs_p.startswith("call "):
                                if any(k in rhs_p for k in (
                                    "@llvm.bifrost.st.", "@llvm.bifrost.blend", "@llvm.bifrost.atest",
                                    "@llvm.bifrost.discard", "@llvm.bifrost.tex", "@llvm.bifrost.ld.attr",
                                    "@llvm.bifrost.ld.var", "@llvm.bifrost.get.sample.position.array",
                                    "@llvm.bifrost.get.buffer.of", "@llvm.bifrost.get.attribute.index",
                                )):
                                    return False
                            return True

                        while True:
                            s_lbl, s_hdr, s_insns = blocks[s_idx]
                            t_lbl2, t_hdr2, t_insns2 = blocks[t_idx]
                            # Map reg -> list of (blk_lbl, is_phi)
                            u_map: dict[str, list[tuple[str, bool]]] = {}
                            for bl_k, _, bins_k in blocks:
                                for ins_k in bins_k:
                                    md_k = _DEF_RE.match(ins_k)
                                    rhs_k = md_k.group(2) if md_k else ins_k
                                    is_p = rhs_k.startswith("phi ")
                                    for tok_k in _REG_USE_RE.findall(rhs_k):
                                        u_map.setdefault(tok_k, []).append((bl_k, is_p))
                            sunk_one = False
                            for si in range(len(s_insns) - 2, -1, -1):
                                cand_ins = s_insns[si]
                                if not _is_sink_arith_pure(cand_ins):
                                    continue
                                cand_reg = _DEF_RE.match(cand_ins).group(1)
                                c_uses = u_map.get(cand_reg, ())
                                if any(
                                    (ub in between_bbs) or (ub == target_lbl and is_p)
                                    for ub, is_p in c_uses
                                ):
                                    continue
                                # Move cand_ins before target_lbl's FirstInsertionPt (right after PHIs)
                                blocks[s_idx] = (s_lbl, s_hdr, s_insns[:si] + s_insns[si + 1 :])
                                pe = 0
                                while pe < len(t_insns2) and " = phi " in t_insns2[pe]:
                                    pe += 1
                                blocks[t_idx] = (t_lbl2, t_hdr2, t_insns2[:pe] + [cand_ins] + t_insns2[pe:])
                                sunk_one = True
                                break
                            if not sunk_one:
                                break
                break
        if changed:
            break

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True


def run_mali_find_best_block(ir_text: str) -> tuple[str, bool]:
    """Mali::MaliFindBestBlock::run (slot_rva=0x02f73750): hoist/sink across CFG blocks."""
    return _run_mali_find_best_block_pre_ua(ir_text)


def run_mali_uniform_allocation(ir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    """MaliUniformAllocation (slot_rva=0x02f737d0): bind resolved uniform buffer handles
    (`@llvm.bifrost.get.buffer.of(metadata !M, i32 1)`) in `@llvm.bifrost.ld.uniform.*`
    calls to constant buffer slot `i32 0`.
    """
    fbb_changed = False
    if bundled:
        ir_text, fbb_changed = _run_mali_find_best_block_pre_ua(ir_text)
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False
    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    buf_regs: set[str] = set()
    for line in body.splitlines():
        mb = re.match(r"^\s*(%\d+)\s*=\s*call\s+i32\s+@llvm\.bifrost\.get\.buffer\.of\(metadata\s+!\d+,\s*i32\s+1\)\s*$", line)
        if mb:
            buf_regs.add(mb.group(1))
    if not buf_regs:
        return ir_text, fbb_changed
    changed = False
    out_lines: list[str] = []
    ldu_re = re.compile(r"(@llvm\.bifrost\.ld\.uniform\.[a-z0-9_]+\(i32\s+)(%\d+)(,\s*i32\s+)(%\d+|\d+)(,\s*i32\s+)(\d+)(\))")
    for line in body.splitlines():
        if "@llvm.bifrost.ld.uniform." in line:
            def _sub(mm: re.Match[str]) -> str:
                nonlocal changed
                if mm.group(2) in buf_regs:
                    changed = True
                    off_tok, flg_tok = mm.group(4), mm.group(6)
                    slot = "2" if (off_tok.startswith("%") and flg_tok == "0") else "0"
                    return f"{mm.group(1)}{slot}{mm.group(3)}{off_tok}{mm.group(5)}{flg_tok}{mm.group(7)}"
                return mm.group(0)
            line = ldu_re.sub(_sub, line)
        out_lines.append(line)
    if not changed:
        return ir_text, False
    new_ir = ir_text[: m.start()] + prefix + "\n".join(out_lines) + suffix + ir_text[m.end() :]
    return new_ir, True


_INDVAR_PHI_I32_RE = re.compile(
    r"^(%\d+)\s*=\s*phi\s+i32\s+\[\s*0\s*,\s*%(\d+)\s*\],\s*\[\s*(%\d+)\s*,\s*%(\d+)\s*\]$"
)
_INDVAR_PHI_I32_REV_RE = re.compile(
    r"^(%\d+)\s*=\s*phi\s+i32\s+\[\s*(%\d+)\s*,\s*%(\d+)\s*\],\s*\[\s*0\s*,\s*%(\d+)\s*\]$"
)
_INDVAR_ICMP_VAR_RE = re.compile(
    r"^(%\d+)\s*=\s*icmp\s+slt\s+i32\s+(%\d+),\s*(%\d+)$"
)
_INDVAR_GUARD_SGT_RE = re.compile(
    r"^(%\d+)\s*=\s*icmp\s+sgt\s+i32\s+(%\d+),\s*(-?\d+)$"
)
_INDVAR_ADD_NEG_RE = re.compile(
    r"^(%\d+)\s*=\s*add(?:\s+nuw)?(?:\s+nsw)?\s+i32\s+(%\d+),\s*(-\d+)$"
)
_LCSSA_EXIT_PHI_I32_RE = re.compile(
    r"^(%\d+)\s*=\s*phi\s+i32\s+\[\s*(%\d+)\s*,\s*%(\d+)\s*\]$"
)
_PURE_LICM_OP_RE = re.compile(
    r"^(%\d+)\s*=\s*(?:add|sub|mul|shl|lshr|ashr|and|or|xor|select|fcmp|icmp|bitcast|zext|sext|trunc|"
    r"call\s+(?:[a-z]+\s+)*[a-z0-9_<> *()]+\s+@llvm\.bifrost\.(?:ld\.uniform|isnan)\.)"
)
_INDVAR_ADD_I32_RE = re.compile(
    r"^(%\d+)\s*=\s*add(?:\s+nuw)?(?:\s+nsw)?\s+i32\s+(%\d+),\s*(\d+)$"
)
_INDVAR_SHL_I32_RE = re.compile(
    r"^(%\d+)\s*=\s*shl(?:\s+nuw)?(?:\s+nsw)?\s+i32\s+(%\d+),\s*(\d+)$"
)
_INDVAR_ICMP_RE = re.compile(
    r"^(%\d+)\s*=\s*icmp\s+(slt|ult)\s+i32\s+(%\d+),\s*(\d+)$"
)
_PURE_SINK_OP_RE = re.compile(
    r"^(%\d+)\s*=\s*(?:fadd|fsub|fmul|fdiv|add|sub|mul|shl|lshr|ashr|and|or|xor|select|fcmp|icmp|bitcast|zext|sext|trunc|sitofp|uitofp|fptosi|fptoui|fpext|fptrunc|call\s+(?:[a-z]+\s+)*[a-z0-9_<> *]+\s+@llvm\.(?:fma|fabs|minnum|maxnum|floor|ceil|trunc|rint|round|sqrt|sin|cos|exp2|log2|pow|bifrost\.ld\.uniform|bifrost\.recip\.fast|bifrost\.rsqrt\.fast|bifrost\.log2\.fast|bifrost\.exp2\.fast)\.)"
)




def _peel_loop_first_iter(
    blocks: list[tuple[str, Optional[str], list[str]]],
    h_lbl: str,
    l_lbl: str,
    p_lbl: str,
    e_lbl: str,
    loop_body: set[str],
    by_lbl: dict[str, int],
    succs: dict[str, list[str]],
    preds: dict[str, list[str]],
) -> Optional[list[tuple[str, Optional[str], list[str]]]]:
    """LLVM LoopPassManager LICM + LoopPeel (PeelCount=1) + LCSSA for loops with an
    invariant-becoming boolean header PHI (`phi i1 [ C_init, %P ], [ C_back, %L ]`).
    """
    h_idx = by_lbl[h_lbl]
    h_ins = blocks[h_idx][2]
    h_phis: list[tuple[str, str, str, str]] = []
    h_phi_end = 0
    for idx_i, ins in enumerate(h_ins):
        mp = _PHI_RE.match(ins)
        if not mp:
            h_phi_end = idx_i
            break
        pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
        vp = next((v for v, pl in pairs if pl == p_lbl), None)
        vl = next((v for v, pl in pairs if pl == l_lbl), None)
        if vp is None or vl is None:
            return None
        h_phis.append((mp.group(1), mp.group(2).strip(), vp, vl))
    else:
        h_phi_end = len(h_ins)

    inv_bool_phis: dict[str, tuple[str, str]] = {}
    for dst, ty, vp, vl in h_phis:
        if ty == "i1" and vp in ("true", "false") and vl in ("true", "false") and vp != vl:
            inv_bool_phis[dst] = (vp, vl)
    if not inv_bool_phis:
        return None

    feeds_br = False
    for bl in loop_body:
        bins = blocks[by_lbl[bl]][2]
        if not bins:
            continue
        mc = _COND_BR_RE.match(bins[-1])
        if not mc:
            continue
        c_reg = mc.group(1)
        if c_reg in inv_bool_phis:
            feeds_br = True
            break
        for ins in bins[:-1]:
            if ins.startswith(c_reg + " = "):
                if any(r in inv_bool_phis for r in _REG_USE_RE.findall(ins[ins.find(" = ") + 3:])):
                    feeds_br = True
                    break
        if feeds_br:
            break
    if not feeds_br:
        return None

    p_idx = by_lbl[p_lbl]
    p_ins_orig = blocks[p_idx][2]
    if not p_ins_orig or not re.match(rf"^br\s+label\s+%{re.escape(h_lbl)}\b", p_ins_orig[-1]):
        return None

    blks = [(bl, bh, list(bins)) for bl, bh, bins in blocks]
    bmap = {bl: i for i, (bl, _, _) in enumerate(blks)}

    def _infer_ty(ins_str: str) -> Optional[str]:
        mp = _PHI_RE.match(ins_str)
        if mp:
            return mp.group(2).strip()
        m_bc = re.match(r"^%\S+\s*=\s*(?:bitcast|zext|sext|trunc|fpext|fptrunc|fptosi|fptoui|sitofp|uitofp|inttoptr|ptrtoint)\s+.+?\s+to\s+(.+)$", ins_str)
        if m_bc:
            return m_bc.group(1).strip()
        m_bin = re.match(r"^%\S+\s*=\s*(?:add|sub|mul|udiv|sdiv|urem|srem|shl|lshr|ashr|and|or|xor|fadd|fsub|fmul|fdiv|frem|fneg)\s+(?:(?:nsw|nuw|exact|fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|malinnan)\s+)*(\S+)\s+", ins_str)
        if m_bin:
            return m_bin.group(1).strip()
        if re.match(r"^%\S+\s*=\s*(?:icmp|fcmp)\b", ins_str):
            return "i1"
        m_sel = re.match(r"^%\S+\s*=\s*select\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|malinnan)\s+)*i1\s+\S+,\s*(\S+)\s+", ins_str)
        if m_sel:
            return m_sel.group(1).strip()
        m_call = re.match(r"^%\S+\s*=\s*(?:tail\s+)?call\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|malinnan)\s+)*(\S+)\s+@", ins_str)
        if m_call:
            return m_call.group(1).strip()
        return None

    def _is_pure_licm(ins_str: str) -> bool:
        eqp = ins_str.find(" = ")
        if eqp == -1:
            return False
        rhs = ins_str[eqp + 3:]
        if rhs.startswith(("phi ", "store ", "br ", "ret ", "load ")):
            return False
        if rhs.startswith(("call ", "tail call ")):
            return "@llvm.bifrost.ld.uniform." in rhs or "@llvm.fabs." in rhs or "@llvm.fma." in rhs
        return rhs.startswith((
            "add ", "sub ", "mul ", "and ", "or ", "xor ", "shl ", "lshr ", "ashr ",
            "fadd ", "fsub ", "fmul ", "fneg ", "icmp ", "fcmp ", "select ",
            "sext ", "zext ", "trunc ", "bitcast ", "extractelement ", "insertelement ",
        ))

    # Step 1: Dead loop-PHI / dead pure instruction cleanup inside loop_body
    while True:
        reg_users: dict[str, set[str]] = {}
        loop_defs: set[str] = set()
        for bl, _, bins in blks:
            for ins in bins:
                eqp = ins.find(" = ")
                dst = ins[:eqp].strip() if eqp != -1 else f"__term_{bl}"
                if (bl in loop_body or bl == p_lbl) and eqp != -1:
                    loop_defs.add(dst)
                rhs = ins[eqp + 3:] if eqp != -1 else ins
                for r in _REG_USE_RE.findall(rhs):
                    reg_users.setdefault(r, set()).add(dst)
        dead_regs: set[str] = set()
        for r in loop_defs:
            us = reg_users.get(r, set())
            if not us:
                for bl in (loop_body | {p_lbl}):
                    for ins in blks[bmap[bl]][2]:
                        if ins.startswith(r + " = ") and (ins[len(r) + 3:].startswith("phi ") or _is_pure_licm(ins)):
                            dead_regs.add(r)
        for dst, _, _, vl in h_phis:
            if dst in loop_defs and vl in loop_defs:
                u_h = reg_users.get(dst, set())
                u_l = reg_users.get(vl, set())
                if u_h <= {dst, vl} and u_l <= {dst, vl}:
                    dead_regs.add(dst)
                    dead_regs.add(vl)
        if not dead_regs:
            break
        for bl in (loop_body | {p_lbl}):
            bi = bmap[bl]
            bl_n, bh_n, bins_n = blks[bi]
            blks[bi] = (bl_n, bh_n, [x for x in bins_n if not (x.find(" = ") != -1 and x[:x.find(" = ")].strip() in dead_regs)])

    # Re-parse h_phis after dead-PHI cleanup
    h_ins = blks[bmap[h_lbl]][2]
    h_phis = []
    for idx_i, ins in enumerate(h_ins):
        mp = _PHI_RE.match(ins)
        if not mp:
            h_phi_end = idx_i
            break
        pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
        vp = next((v for v, pl in pairs if pl == p_lbl), None)
        vl = next((v for v, pl in pairs if pl == l_lbl), None)
        h_phis.append((mp.group(1), mp.group(2).strip(), vp, vl))
    else:
        h_phi_end = len(h_ins)

    # Step 2: DFS order of loop_body starting at h_lbl
    loop_dfs: list[str] = []
    seen_dfs: set[str] = set()
    def _dfs_loop(u: str) -> None:
        if u in seen_dfs or u not in loop_body:
            return
        seen_dfs.add(u)
        loop_dfs.append(u)
        s_list = [s for s in succs.get(u, []) if s in loop_body and s != h_lbl]
        if len(s_list) == 2:
            t_s, f_s = s_list[0], s_list[1]
            order = [t_s, f_s] if f_s == l_lbl else [f_s, t_s]
        else:
            order = s_list
        for s in order:
            _dfs_loop(s)
    _dfs_loop(h_lbl)
    if l_lbl in loop_dfs:
        loop_dfs.remove(l_lbl)
        loop_dfs.append(l_lbl)

    # Step 3: LICM hoisting + PHI-only sinking
    loop_defined: set[str] = set()
    for bl in loop_body:
        for ins in blks[bmap[bl]][2]:
            eqp = ins.find(" = ")
            if eqp != -1:
                loop_defined.add(ins[:eqp].strip())

    invariant_set: set[str] = set()
    invariant_list: list[tuple[str, str, str]] = []
    # Blocks reachable from h_lbl without passing through an internal merge point
    _licm_hoist_blks: set[str] = {h_lbl}
    for _bl in loop_dfs[1:]:
        _prs = [pr for pr in preds.get(_bl, []) if pr in loop_body]
        if len(_prs) == 1 and _prs[0] in _licm_hoist_blks:
            _licm_hoist_blks.add(_bl)
    changed_inv = True
    while changed_inv:
        changed_inv = False
        for bl in loop_dfs:
            if bl not in _licm_hoist_blks:
                continue
            for ins in blks[bmap[bl]][2]:
                eqp = ins.find(" = ")
                if eqp == -1:
                    continue
                dst = ins[:eqp].strip()
                if dst in invariant_set or not _is_pure_licm(ins):
                    continue
                rhs = ins[eqp + 3:]
                uses = _REG_USE_RE.findall(rhs)
                if all(u not in loop_defined or u in invariant_set for u in uses):
                    invariant_set.add(dst)
                    invariant_list.append((bl, dst, ins))
                    changed_inv = True

    non_phi_uses: dict[str, int] = {}
    reg_to_inv_users: dict[str, set[str]] = {}
    for bl in loop_body:
        for ins in blks[bmap[bl]][2]:
            eqp = ins.find(" = ")
            dst = ins[:eqp].strip() if eqp != -1 else None
            rhs = ins[eqp + 3:] if eqp != -1 else ins
            is_phi = rhs.startswith("phi ")
            for u in _REG_USE_RE.findall(rhs):
                if not is_phi:
                    if dst in invariant_set:
                        reg_to_inv_users.setdefault(u, set()).add(dst)
                    else:
                        non_phi_uses[u] = non_phi_uses.get(u, 0) + 1

    sink_back: set[str] = set()
    sb_changed = True
    while sb_changed:
        sb_changed = False
        for bl, dst, _ in invariant_list:
            if dst in sink_back:
                continue
            if non_phi_uses.get(dst, 0) > 0:
                continue
            inv_u = reg_to_inv_users.get(dst, set())
            if all(u in sink_back for u in inv_u):
                sink_back.add(dst)
                sb_changed = True

    hoisted_insns: list[str] = []
    hoisted_set: set[str] = set()
    for bl, dst, ins in invariant_list:
        if dst not in sink_back:
            hoisted_insns.append(ins)
            hoisted_set.add(dst)

    if hoisted_insns:
        pl_n, ph_n, pins_n = blks[bmap[p_lbl]]
        blks[bmap[p_lbl]] = (pl_n, ph_n, pins_n[:-1] + hoisted_insns + [pins_n[-1]])
        for bl in loop_dfs:
            bi = bmap[bl]
            bl_n, bh_n, bins_n = blks[bi]
            b_phis = [x for x in bins_n if _PHI_RE.match(x)]
            b_non_phis = [x for x in bins_n if not _PHI_RE.match(x)]
            sb_ins: list[tuple[str, str]] = []
            rest_ins: list[str] = []
            for x in b_non_phis:
                eqp = x.find(" = ")
                xdst = x[:eqp].strip() if eqp != -1 else None
                if xdst in hoisted_set:
                    continue
                if xdst in sink_back:
                    sb_ins.append((xdst, x))
                else:
                    rest_ins.append(x)
            if bl not in _licm_hoist_blks:
                # Loop-invariant instructions in merge-dominated blocks are hoisted by LICM
                # and sunk back to the top of the block by LoopSink (pure arithmetic chains
                # first, followed by uniform-load chains).
                blk_inv_set: set[str] = set()
                blk_inv_list: list[tuple[str, str]] = []
                inv_ch = True
                while inv_ch:
                    inv_ch = False
                    for x in b_non_phis:
                        eqp = x.find(" = ")
                        if eqp == -1:
                            continue
                        xd = x[:eqp].strip()
                        if xd in blk_inv_set or not _is_pure_licm(x):
                            continue
                        uses = _REG_USE_RE.findall(x[eqp + 3:])
                        if all(u not in loop_defined or u in hoisted_set or u in blk_inv_set for u in uses):
                            blk_inv_set.add(xd)
                            blk_inv_list.append((xd, x))
                            inv_ch = True
                if blk_inv_list:
                    inv_map = dict(blk_inv_list)
                    mem_rooted: set[str] = set()
                    for xd, x in blk_inv_list:
                        if "@llvm.bifrost.ld.uniform." in x:
                            mem_rooted.add(xd)
                    mr_ch = True
                    while mr_ch:
                        mr_ch = False
                        for xd, x in blk_inv_list:
                            if xd not in mem_rooted:
                                uses = _REG_USE_RE.findall(x[x.find(" = ") + 3:])
                                if any(u in mem_rooted for u in uses):
                                    mem_rooted.add(xd)
                                    mr_ch = True
                    pure_inv = [x for xd, x in blk_inv_list if xd not in mem_rooted]
                    mem_inv = [(xd, x) for xd, x in blk_inv_list if xd in mem_rooted]
                    # Upstream LoopSink two-pass sinking splits trailing load/use pair
                    if len(mem_inv) >= 2 and "@llvm.bifrost.ld.uniform." in mem_inv[-2][1]:
                        mem_ordered = [mem_inv[-2][1]] + [x for _, x in mem_inv[:-2]] + [mem_inv[-1][1]]
                    else:
                        mem_ordered = [x for _, x in mem_inv]
                    rest_non_inv = [x for x in b_non_phis if not (x.find(" = ") != -1 and x[:x.find(" = ")].strip() in blk_inv_set)]
                    blks[bi] = (bl_n, bh_n, b_phis + pure_inv + mem_ordered + rest_non_inv)
                continue
            if len(sb_ins) > 1:
                sb_ordered: list[str] = []
                sb_placed: set[str] = set()
                sb_map = dict(sb_ins)
                sb_pos = {d: idx_s for idx_s, (d, _) in enumerate(sb_ins)}
                sb_deps = {d: [u for u in _REG_USE_RE.findall(ins_s[ins_s.find(" = ") + 3:]) if u in sb_map] for d, ins_s in sb_ins}
                sb_users: dict[str, list[str]] = {d: [] for d, _ in sb_ins}
                for d, ds in sb_deps.items():
                    for dep in ds:
                        sb_users[dep].append(d)
                def _place_sb(d: str) -> None:
                    if d in sb_placed:
                        return
                    for dep in sb_deps[d]:
                        _place_sb(dep)
                    # Place any unplaced standalone roots that preceded `d` in original order
                    # when `d` is a non-trailing dependent leaf
                    if sb_deps[d] and d != sb_ins[-1][0]:
                        for prev_d, _ in sb_ins:
                            if sb_pos[prev_d] < sb_pos[d] and prev_d not in sb_placed and not sb_deps[prev_d] and not sb_users[prev_d]:
                                sb_placed.add(prev_d)
                                sb_ordered.append(sb_map[prev_d])
                    sb_placed.add(d)
                    sb_ordered.append(sb_map[d])
                for d, _ in reversed(sb_ins):
                    _place_sb(d)
                blks[bi] = (bl_n, bh_n, b_phis + sb_ordered + rest_ins)
            else:
                blks[bi] = (bl_n, bh_n, b_phis + [x for _, x in sb_ins] + rest_ins)

    # Step 4: Build peeled iteration (PeelCount = 1)
    def _subst_ins(ins_str: str, rmap: dict[str, str], lmap: dict[str, str]) -> str:
        eqp = ins_str.find(" = ")
        lhs = ins_str[:eqp + 3] if eqp != -1 else ""
        rhs = ins_str[eqp + 3:] if eqp != -1 else ins_str
        if rhs.startswith("phi "):
            def _sub_pair(m0: re.Match) -> str:
                vv = _REG_USE_RE.sub(lambda mr: rmap.get(mr.group(0), mr.group(0)), m0.group(1).strip())
                ll = lmap.get(m0.group(2), m0.group(2))
                return f"[ {vv}, %{ll} ]"
            rhs = _PHI_PAIR_RE.sub(_sub_pair, rhs)
        else:
            rhs = _REG_USE_RE.sub(lambda mr: rmap.get(mr.group(0), mr.group(0)), rhs)
            rhs = re.sub(r"label\s+%([a-zA-Z0-9_]+)", lambda ml: f"label %{lmap.get(ml.group(1), ml.group(1))}", rhs)
        return lhs + rhs

    _next_num_lbl = max((int(bl) for bl, _, _ in blks if bl.isdigit()), default=0) + 10000
    peel_lbl_map: dict[str, str] = {}
    for bl in loop_dfs:
        peel_lbl_map[bl] = str(_next_num_lbl)
        _next_num_lbl += 1
    peel_reg_map: dict[str, str] = {}
    for dst, _, vp, _ in h_phis:
        peel_reg_map[dst] = vp
    for bl in loop_dfs:
        for ins in blks[bmap[bl]][2]:
            eqp = ins.find(" = ")
            if eqp != -1:
                d = ins[:eqp].strip()
                if d not in peel_reg_map:
                    peel_reg_map[d] = f"%_p_{d[1:]}"

    peel_blocks: list[tuple[str, Optional[str], list[str]]] = []
    peel_entry_lbl = str(_next_num_lbl); _next_num_lbl += 1
    peel_next_lbl = str(_next_num_lbl); _next_num_lbl += 1
    peel_newph_lbl = str(_next_num_lbl); _next_num_lbl += 1
    peel_prehdr_lbl = str(_next_num_lbl); _next_num_lbl += 1
    lcssa_exit_lbl = str(_next_num_lbl); _next_num_lbl += 1

    peel_blocks.append((peel_entry_lbl, f"{peel_entry_lbl}: ; preds = %{p_lbl}", [f"br label %{peel_lbl_map[h_lbl]}"]))
    for bl in loop_dfs:
        plbl = peel_lbl_map[bl]
        bins = blks[bmap[bl]][2]
        out_ins: list[str] = []
        for ii, ins in enumerate(bins):
            if bl == h_lbl and ii < h_phi_end:
                continue
            eqp = ins.find(" = ")
            if eqp != -1:
                orig_d = ins[:eqp].strip()
                new_d = peel_reg_map[orig_d]
                ins_r = f"{new_d} = {ins[eqp + 3:]}"
            else:
                ins_r = ins
            lmap_cur = dict(peel_lbl_map)
            if bl == l_lbl and ii == len(bins) - 1:
                lmap_cur[h_lbl] = peel_next_lbl
                lmap_cur[e_lbl] = e_lbl
            out_ins.append(_subst_ins(ins_r, peel_reg_map, lmap_cur))
        if bl == h_lbl:
            p_preds_str = f"%{peel_entry_lbl}"
        else:
            p_preds_str = ", ".join(f"%{peel_lbl_map[pr]}" for pr in reversed(loop_dfs) if pr in preds.get(bl, []) and pr in peel_lbl_map)
        peel_blocks.append((plbl, f"{plbl}: ; preds = {p_preds_str}", out_ins))

    peel_blocks.append((peel_next_lbl, f"{peel_next_lbl}: ; preds = %{peel_lbl_map[l_lbl]}", [f"br label %{peel_newph_lbl}"]))
    peel_blocks.append((peel_newph_lbl, f"{peel_newph_lbl}: ; preds = %{peel_next_lbl}", [f"br label %{peel_prehdr_lbl}"]))
    peel_blocks.append((peel_prehdr_lbl, f"{peel_prehdr_lbl}: ; preds = %{peel_newph_lbl}", [f"br label %{h_lbl}"]))

    pl_n, ph_n, pins_n = blks[bmap[p_lbl]]
    blks[bmap[p_lbl]] = (pl_n, ph_n, pins_n[:-1] + [f"br label %{peel_entry_lbl}"])

    # Step 5: Update remaining loop
    rem_subst: dict[str, str] = {dst: vl for dst, (_, vl) in inv_bool_phis.items()}
    new_h_ins: list[str] = []
    for dst, ty, vp, vl in h_phis:
        if dst in inv_bool_phis:
            continue
        p_val = peel_reg_map.get(vl, vl)
        new_h_ins.append(f"{dst} = phi {ty} [ {p_val}, %{peel_prehdr_lbl} ], [ {vl}, %{l_lbl} ]")
    new_h_ins.extend(blks[bmap[h_lbl]][2][h_phi_end:])
    blks[bmap[h_lbl]] = (h_lbl, f"{h_lbl}: ; preds = %{peel_prehdr_lbl}, %{l_lbl}", new_h_ins)

    simp_changed = True
    while simp_changed:
        simp_changed = False
        for bl in loop_dfs:
            bi = bmap[bl]
            bl_n, bh_n, bins_n = blks[bi]
            nb: list[str] = []
            for ins in bins_n:
                ins2 = _subst_ins(ins, rem_subst, {})
                m_or = re.match(r"^(%\S+)\s*=\s*or\s+i1\s+([^,]+),\s*(\S+)$", ins2)
                if m_or and (m_or.group(2).strip() == "true" or m_or.group(3).strip() == "true"):
                    rem_subst[m_or.group(1)] = "true"
                    simp_changed = True
                    continue
                m_and = re.match(r"^(%\S+)\s*=\s*and\s+i1\s+([^,]+),\s*(\S+)$", ins2)
                if m_and and (m_and.group(2).strip() == "false" or m_and.group(3).strip() == "false"):
                    rem_subst[m_and.group(1)] = "false"
                    simp_changed = True
                    continue
                nb.append(ins2)
            blks[bi] = (bl_n, bh_n, nb)
        # Simplify i1 PHIs in merge blocks where one incoming block is unreachable
        # due to a constant conditional branch in the dominating predecessor.
        const_dead_edge: dict[str, str] = {}  # dead_bb -> dominating_pred
        for bl in loop_dfs:
            bins_c = blks[bmap[bl]][2]
            if not bins_c:
                continue
            m_cb = re.match(r"^br\s+i1\s+(true|false),\s*label\s+%([a-zA-Z0-9_]+),\s*label\s+%([a-zA-Z0-9_]+)", bins_c[-1])
            if m_cb:
                cval, t_lbl, f_lbl = m_cb.group(1), m_cb.group(2), m_cb.group(3)
                dead_s = f_lbl if cval == "true" else t_lbl
                if dead_s in loop_body and [pr for pr in preds.get(dead_s, []) if pr in loop_body] == [bl]:
                    const_dead_edge[dead_s] = bl
        if const_dead_edge:
            for bl in loop_dfs:
                bi = bmap[bl]
                bl_n, bh_n, bins_n = blks[bi]
                nb2: list[str] = []
                for ins in bins_n:
                    mp = _PHI_RE.match(ins)
                    if mp and mp.group(2).strip() == "i1":
                        pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
                        if len(pairs) == 2:
                            live_vals = [v for v, pl in pairs if pl not in const_dead_edge]
                            dead_pls = [pl for _, pl in pairs if pl in const_dead_edge]
                            if len(live_vals) == 1 and len(dead_pls) == 1:
                                rem_subst[mp.group(1)] = live_vals[0]
                                simp_changed = True
                                continue
                    nb2.append(ins)
                blks[bi] = (bl_n, bh_n, nb2)

    while True:
        ext_and_loop_uses: set[str] = set()
        for bl, _, bins in blks:
            for ins in bins:
                eqp = ins.find(" = ")
                rhs = ins[eqp + 3:] if eqp != -1 else ins
                ext_and_loop_uses.update(_REG_USE_RE.findall(rhs))
        removed_any = False
        for bl in loop_dfs:
            bi = bmap[bl]
            bl_n, bh_n, bins_n = blks[bi]
            nb = []
            for ins in bins_n:
                eqp = ins.find(" = ")
                if eqp != -1:
                    d = ins[:eqp].strip()
                    rhs = ins[eqp + 3:]
                    if d not in ext_and_loop_uses and (rhs.startswith("phi ") or _is_pure_licm(ins)):
                        removed_any = True
                        continue
                nb.append(ins)
            if len(nb) != len(bins_n):
                blks[bi] = (bl_n, bh_n, nb)
        if not removed_any:
            break

    # Step 6: LCSSA exit block + merge PHIs in e_lbl
    rem_loop_defs: list[tuple[str, str]] = []
    for bl in loop_dfs:
        for ins in blks[bmap[bl]][2]:
            eqp = ins.find(" = ")
            if eqp != -1:
                d = ins[:eqp].strip()
                ty = _infer_ty(ins)
                if ty:
                    rem_loop_defs.append((d, ty))
    outside_uses: set[str] = set()
    for bl, _, bins in blks:
        if bl in loop_body:
            continue
        for ins in bins:
            eqp = ins.find(" = ")
            rhs = ins[eqp + 3:] if eqp != -1 else ins
            outside_uses.update(_REG_USE_RE.findall(rhs))

    # Check if e_lbl already has 1-pred LCSSA PHIs from l_lbl
    e_ins_orig = blks[bmap[e_lbl]][2]
    existing_e_phis: list[tuple[str, str, str]] = []  # (edst, ety, incoming_val_from_l)
    e_phi_end = 0
    for idx_e, ins_e in enumerate(e_ins_orig):
        mpe = _PHI_RE.match(ins_e)
        if not mpe:
            e_phi_end = idx_e
            break
        epairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mpe.group(3))]
        if len(epairs) == 1 and epairs[0][1] == l_lbl:
            existing_e_phis.append((mpe.group(1), mpe.group(2).strip(), epairs[0][0]))
        else:
            existing_e_phis = []
            break
    else:
        e_phi_end = len(e_ins_orig)

    lcssa_ins: list[str] = []
    exit_phis: list[str] = []
    ext_rmap: dict[str, str] = {}
    if existing_e_phis:
        for k, (edst, ety, d) in enumerate(existing_e_phis):
            lreg = f"%_lcssa_{k}"
            lcssa_ins.append(f"{lreg} = phi {ety} [ {d}, %{l_lbl} ]")
            pv = peel_reg_map.get(d, d)
            exit_phis.append(f"{edst} = phi {ety} [ {pv}, %{peel_lbl_map[l_lbl]} ], [ {lreg}, %{lcssa_exit_lbl} ]")
        e_tail_start = e_phi_end
    else:
        live_out = [(d, ty) for d, ty in rem_loop_defs if d in outside_uses]
        for k, (d, ty) in enumerate(live_out):
            lreg = f"%_lcssa_{k}"
            ereg = f"%_exit_{k}"
            lcssa_ins.append(f"{lreg} = phi {ty} [ {d}, %{l_lbl} ]")
            pv = peel_reg_map.get(d, d)
            exit_phis.append(f"{ereg} = phi {ty} [ {pv}, %{peel_lbl_map[l_lbl]} ], [ {lreg}, %{lcssa_exit_lbl} ]")
            ext_rmap[d] = ereg
        e_tail_start = 0
    lcssa_ins.append(f"br label %{e_lbl}")
    lcssa_blk = (lcssa_exit_lbl, f"{lcssa_exit_lbl}: ; preds = %{l_lbl}", lcssa_ins)

    ll_n, lh_n, lins_n = blks[bmap[l_lbl]]
    new_l_term = re.sub(rf"label\s+%{re.escape(e_lbl)}\b", f"label %{lcssa_exit_lbl}", lins_n[-1])
    blks[bmap[l_lbl]] = (ll_n, lh_n, lins_n[:-1] + [new_l_term])

    for bi, (bl, bh, bins) in enumerate(blks):
        if bl in loop_body:
            continue
        if bl == e_lbl:
            nb = [_subst_ins(x, ext_rmap, {}) for x in bins[e_tail_start:]]
            blks[bi] = (bl, f"{e_lbl}: ; preds = %{lcssa_exit_lbl}, %{peel_lbl_map[l_lbl]}", exit_phis + nb)
        elif ext_rmap:
            blks[bi] = (bl, bh, [_subst_ins(x, ext_rmap, {}) for x in bins])

    final_blks: list[tuple[str, Optional[str], list[str]]] = []
    for bl, bh, bins in blks:
        final_blks.append((bl, bh, bins))
        if bl == p_lbl:
            final_blks.extend(peel_blocks)
        elif bl == l_lbl:
            final_blks.append(lcssa_blk)
    return final_blks


def run_loop_unroll_and_indvars(ir_text: str, *, mode: str = "all", loop_index: Optional[int] = None) -> tuple[str, bool]:
    """LLVM LoopPassManager IndVarSimplify + preheader-to-exit SinkingPass before LoopUnrollPass.

    Implements:
    1. Sinking pure preheader instructions whose only uses are in a loop's dedicated exit block.
    2. Canonical i32 IV deduplication, `add nuw nsw` overflow-flag strengthening, and LFTR
       (`icmp slt/ult %inc, N` -> `icmp ne %inc, N` at the latch branch).
    """
    from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False
    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    if not lines:
        return ir_text, False

    blocks: list[tuple[str, Optional[str], list[str]]] = []
    cur_lbl, cur_hdr, cur_ins = "0", None, []
    for l in lines:
        ml = re.match(r"^(\d+):(?:\s*;.*)?$", l)
        if ml:
            blocks.append((cur_lbl, cur_hdr, cur_ins))
            cur_lbl, cur_hdr, cur_ins = ml.group(1), l, []
        else:
            cur_ins.append(l)
    blocks.append((cur_lbl, cur_hdr, cur_ins))

    by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}
    succs: dict[str, list[str]] = {}
    preds: dict[str, list[str]] = {lbl: [] for lbl, _, _ in blocks}
    for lbl, _, insns in blocks:
        term = insns[-1] if insns else ""
        s_list = re.findall(r"label\s+%(\d+)", term)
        succs[lbl] = s_list
        for s in s_list:
            if s in preds and lbl not in preds[s]:
                preds[s].append(lbl)

    # Compute dominators
    all_lbls = [lbl for lbl, _, _ in blocks]
    dom: dict[str, set[str]] = {lbl: set(all_lbls) for lbl in all_lbls}
    dom["0"] = {"0"}
    dom_changed = True
    while dom_changed:
        dom_changed = False
        for lbl in all_lbls[1:]:
            ps = [p for p in preds[lbl] if p in dom]
            if not ps:
                continue
            new_d = set.intersection(*(dom[p] for p in ps)) | {lbl}
            if new_d != dom[lbl]:
                dom[lbl] = new_d
                dom_changed = True

    def _replace_reg_all(old_r: str, new_r: str) -> None:
        pat = re.compile(re.escape(old_r) + r"(?!\d)")
        for bi, (bl, bh, bins) in enumerate(blocks):
            blocks[bi] = (bl, bh, [
                ins[:ins.find(" = ") + 3] + pat.sub(new_r, ins[ins.find(" = ") + 3:])
                if " = " in ins else pat.sub(new_r, ins)
                for ins in bins
            ])

    changed = False

    # Identify all natural loops and process inner-to-outer (LLVM LoopPassManager postorder)
    discovered_loops: list[tuple[str, str, str, str, str, set[str], bool]] = []
    for h_lbl, _, _ in blocks:
        h_preds = preds.get(h_lbl, [])
        if len(h_preds) != 2:
            continue
        backedges = [p for p in h_preds if h_lbl in dom.get(p, set())]
        preheaders = [p for p in h_preds if h_lbl not in dom.get(p, set())]
        if len(backedges) != 1 or len(preheaders) != 1:
            continue
        l_lbl, p_lbl = backedges[0], preheaders[0]
        loop_body = {h_lbl, l_lbl}
        wl = [l_lbl]
        while wl:
            cur = wl.pop()
            if cur == h_lbl:
                continue
            for pr in preds.get(cur, []):
                if pr not in loop_body:
                    loop_body.add(pr)
                    wl.append(pr)
        l_idx = by_lbl[l_lbl]
        l_ins = blocks[l_idx][2]
        if not l_ins:
            continue
        mc_l = _COND_BR_RE.match(l_ins[-1])
        if not mc_l:
            continue
        cond_r, bt_lbl, bf_lbl = mc_l.group(1), mc_l.group(2), mc_l.group(3)
        if bt_lbl == h_lbl and bf_lbl not in loop_body:
            e_lbl = bf_lbl
            backedge_on_true = True
        elif bf_lbl == h_lbl and bt_lbl not in loop_body:
            e_lbl = bt_lbl
            backedge_on_true = False
        else:
            continue
        if e_lbl not in by_lbl or preds.get(e_lbl) != [l_lbl]:
            continue
        discovered_loops.append((h_lbl, l_lbl, p_lbl, e_lbl, cond_r, loop_body, backedge_on_true))

    discovered_loops.sort(key=lambda item: len(item[5]))

    scev_expanded_blocks: set[str] = set()
    scev_expanded_insns: set[str] = set()
    next_tmp_id = 900000
    def _fresh_reg() -> str:
        nonlocal next_tmp_id
        next_tmp_id += 1
        return f"%{next_tmp_id}"

    def _find_sgt_guard(target_p: str) -> Optional[tuple[str, int]]:
        ps = preds.get(target_p, [])
        if len(ps) != 1:
            return None
        g_lbl = ps[0]
        g_ins = blocks[by_lbl[g_lbl]][2]
        if not g_ins:
            return None
        mg = _COND_BR_RE.match(g_ins[-1])
        if not mg or mg.group(2) != target_p:
            return None
        g_cond = mg.group(1)
        for gins in g_ins[:-1]:
            m_sgt = _INDVAR_GUARD_SGT_RE.match(gins)
            if m_sgt and m_sgt.group(1) == g_cond:
                return m_sgt.group(2), int(m_sgt.group(3))
        return None

    _iter_loops = (
        [discovered_loops[loop_index]]
        if (loop_index is not None and 0 <= loop_index < len(discovered_loops))
        else ([] if loop_index is not None else discovered_loops)
    )
    _do_sink = mode in ("all", "sink")
    _do_peel = mode in ("all", "unroll")
    _do_licm = mode in ("all", "licm")
    _do_indvars = mode in ("all", "indvars")
    for h_lbl, l_lbl, p_lbl, e_lbl, cond_r, loop_body, backedge_on_true in _iter_loops:
        l_idx = by_lbl[l_lbl]

        p_idx = by_lbl[p_lbl]
        e_idx = by_lbl[e_lbl]
        # 1. Preheader-to-exit SinkingPass: sink pure instructions from P used only in E
        # Upstream LLVM Sink.cpp single reverse pass (steps back over predecessor when sunk)
        loop_has_mem_write = any(
            _is_memory_side_effect(lins)
            for lb in loop_body
            for lins in blocks[by_lbl[lb]][2]
        )
        p_l, p_h, p_ins = blocks[p_idx]
        ii = (len(p_ins) - 2) if _do_sink else -1
        while ii >= 0:
            p_l, p_h, p_ins = blocks[p_idx]
            e_l, e_h, e_ins = blocks[e_idx]
            ins = p_ins[ii]
            sunk_here = False
            mpure = _PURE_SINK_OP_RE.match(ins)
            if mpure and not (
                "@llvm.bifrost.ld.uniform." in ins and (
                    loop_has_mem_write or any(_is_memory_side_effect(pins) for pins in p_ins[ii + 1:])
                )
            ):
                def_r = mpure.group(1)
                reg_use_blocks: set[str] = set()
                pat_r = re.compile(re.escape(def_r) + r"(?!\d)")
                for bl, _, bins in blocks:
                    for bins_i in bins:
                        eq_pos = bins_i.find(" = ")
                        rhs = bins_i[eq_pos + 3:] if eq_pos != -1 else bins_i
                        if rhs.startswith("phi "):
                            for pval, plbl in _PHI_PAIR_RE.findall(rhs):
                                if pat_r.search(pval):
                                    reg_use_blocks.add(plbl)
                        elif pat_r.search(rhs):
                            reg_use_blocks.add(bl)
                if reg_use_blocks and all(e_lbl in dom.get(ub, set()) for ub in reg_use_blocks):
                    first_non_phi = 0
                    while first_non_phi < len(e_ins) and _PHI_RE.match(e_ins[first_non_phi]):
                        first_non_phi += 1
                    blocks[p_idx] = (p_l, p_h, p_ins[:ii] + p_ins[ii + 1:])
                    blocks[e_idx] = (e_l, e_h, e_ins[:first_non_phi] + [ins] + e_ins[first_non_phi:])
                    changed = True
                    sunk_here = True
            ii -= 2 if sunk_here else 1

        # 1b. LoopPeel (PeelCount=1) + LICM + LCSSA for invariant-becoming boolean header PHIs
        peeled = (
            _peel_loop_first_iter(blocks, h_lbl, l_lbl, p_lbl, e_lbl, loop_body, by_lbl, succs, preds)
            if (_do_peel and backedge_on_true) else None
        )
        if peeled is not None:
            blocks = peeled
            changed = True
            break

        # 1c. LICMPass: hoist loop-invariant pure instructions from header H (and inner SCEV expansions)
        # to preheader P, plus Mali HoistTrace register-pressure-bounded LICM (0x295b5ac / 0x295c3a0)
        # for outer loops: hoist invariant ops from non-header blocks, then un-hoist excess leaves back
        # to orig_bb->getFirstInsertionPt() (after PHIs) until total_bits <= 96 (3 x 32-bit regs),
        # and un-hoist single-use icmp leaves (0x295c528).
        h_idx = by_lbl[h_lbl]
        if _do_licm and succs.get(p_lbl) == [h_lbl]:
            # When IndVarSimplifyPass and LICMPass run unbundled as separate passes,
            # reconstruct SCEV trip-count/exit-value expansion chains
            # (`add i32 %N, -K` -> `lshr i32 ..., S` -> `shl nuw i32 ..., S` [-> `add i32 ..., K`])
            # in inner-loop preheaders / exit blocks inside this outer loop.
            if not scev_expanded_insns:
                _inner_blks_1c: set[str] = set()
                for oh, _, _, _, _, obody, _ in discovered_loops:
                    if oh != h_lbl and obody < loop_body:
                        _inner_blks_1c |= obody
                if _inner_blks_1c:
                    _def_ins_map: dict[str, tuple[str, str]] = {}
                    for lb in loop_body:
                        if lb == h_lbl or lb in _inner_blks_1c:
                            continue
                        for lins in blocks[by_lbl[lb]][2][:-1]:
                            eq_p = lins.find(" = ")
                            if eq_p != -1:
                                _def_ins_map[lins[:eq_p].strip()] = (lb, lins)
                    _lshr_re = re.compile(r"^(%\d+)\s*=\s*lshr\s+i32\s+(%\d+),\s*(\d+)$")
                    _shl_re = re.compile(r"^(%\d+)\s*=\s*shl\s+nuw\s+i32\s+(%\d+),\s*(\d+)$")
                    _add_neg_re = re.compile(r"^(%\d+)\s*=\s*add(?:\s+nuw)?(?:\s+nsw)?\s+i32\s+(%\d+),\s*(-\d+)$")
                    _add_pos_re = re.compile(r"^(%\d+)\s*=\s*add(?:\s+nuw)?(?:\s+nsw)?\s+i32\s+(%\d+),\s*(\d+)$")
                    for r_shl, (lb_shl, ins_shl) in _def_ins_map.items():
                        ms = _shl_re.match(ins_shl)
                        if not ms:
                            continue
                        r_lshr, sh_amt = ms.group(2), ms.group(3)
                        if r_lshr not in _def_ins_map:
                            continue
                        lb_lshr, ins_lshr = _def_ins_map[r_lshr]
                        ml = _lshr_re.match(ins_lshr)
                        if not ml or ml.group(3) != sh_amt:
                            continue
                        r_addn = ml.group(2)
                        if r_addn not in _def_ins_map:
                            continue
                        lb_addn, ins_addn = _def_ins_map[r_addn]
                        ma = _add_neg_re.match(ins_addn)
                        if not ma:
                            continue
                        step_k = str(-int(ma.group(3)))
                        for lb_c, ins_c in ((lb_addn, ins_addn), (lb_lshr, ins_lshr), (lb_shl, ins_shl)):
                            scev_expanded_blocks.add(lb_c)
                            scev_expanded_insns.add(ins_c)
                        for r_ext, (lb_ext, ins_ext) in _def_ins_map.items():
                            me = _add_pos_re.match(ins_ext)
                            if me and me.group(2) == r_shl and me.group(3) == step_k:
                                scev_expanded_blocks.add(lb_ext)
                                scev_expanded_insns.add(ins_ext)
            hdr_hoisted_insns: list[str] = []
            licm_changed = True
            while licm_changed:
                licm_changed = False
                loop_defs: set[str] = set()
                for lb in loop_body:
                    for lins in blocks[by_lbl[lb]][2]:
                        eq_p = lins.find(" = ")
                        if eq_p != -1:
                            loop_defs.add(lins[:eq_p].strip())
                hoist_blocks = [h_lbl] + [
                    lb for lb in all_lbls if lb in loop_body and lb != h_lbl and lb in scev_expanded_blocks
                ]
                for hb in hoist_blocks:
                    hb_idx = by_lbl[hb]
                    hb_l, hb_h, hb_ins = blocks[hb_idx]
                    for ii, ins in enumerate(hb_ins[:-1]):
                        if hb != h_lbl and ins not in scev_expanded_insns:
                            continue
                        mlicm = _PURE_LICM_OP_RE.match(ins)
                        if not mlicm:
                            continue
                        rhs = ins[ins.find(" = ") + 3:]
                        used_regs = set(re.findall(r"%\d+", rhs))
                        if not (used_regs & loop_defs):
                            p_l, p_h, p_ins = blocks[p_idx]
                            blocks[hb_idx] = (hb_l, hb_h, hb_ins[:ii] + hb_ins[ii + 1:])
                            blocks[p_idx] = (p_l, p_h, p_ins[:-1] + [ins, p_ins[-1]])
                            hdr_hoisted_insns.append(ins)
                            changed = True
                            licm_changed = True
                            break
                    if licm_changed:
                        break

            # Mali HoistTrace register-pressure-bounded LICM for outer loops containing an inner loop
            inner_body_blocks: set[str] = set()
            for oh, _, _, _, _, obody, _ in discovered_loops:
                if oh != h_lbl and obody < loop_body:
                    inner_body_blocks |= obody
            if inner_body_blocks:
                loop_defs_o: set[str] = set()
                for lb in loop_body:
                    for lins in blocks[by_lbl[lb]][2]:
                        eq_p = lins.find(" = ")
                        if eq_p != -1:
                            loop_defs_o.add(lins[:eq_p].strip())
                # Collect non-header, non-inner-loop loop-invariant pure ops (excluding PHIs)
                # Hoist candidates and then un-hoist back to orig_bb->getFirstInsertionPt() per budget (96 bits).
                def _inst_size_bits(ins_s: str) -> int:
                    rhs_s = ins_s[ins_s.find(" = ") + 3:]
                    if rhs_s.startswith(("icmp ", "fcmp ")) or "@llvm.bifrost.isnan." in rhs_s:
                        return 16
                    if rhs_s.startswith("trunc ") and rhs_s.endswith(" to i16"):
                        return 16
                    if " i64 " in rhs_s or "addrspace" in rhs_s:
                        return 64
                    return 32

                # Compute immediate dominators & DomTree DFS order within loop_body
                idom: dict[str, str] = {}
                for lb in loop_body:
                    if lb == h_lbl:
                        continue
                    strict = dom[lb] - {lb}
                    best_d = None
                    for d in strict:
                        if best_d is None or len(dom[d]) > len(dom[best_d]):
                            best_d = d
                    if best_d is not None:
                        idom[lb] = best_d
                dt_children: dict[str, list[str]] = {lb: [] for lb in loop_body}
                for lb in all_lbls:
                    if lb in idom and idom[lb] in dt_children:
                        dt_children[idom[lb]].append(lb)
                # LLVM DomTree children order for conditional branches puts fallthrough/false before true
                for par, chs in dt_children.items():
                    s_par = succs.get(par, [])
                    if len(s_par) == 2 and s_par[0] in chs and s_par[1] in chs:
                        # Prefer false target first (matches LLVM DomTree DFS order)
                        chs.sort(key=lambda c: (0 if c == s_par[1] else (1 if c == s_par[0] else 2)))
                dt_order: list[str] = []
                dt_stack = [h_lbl]
                while dt_stack:
                    cur = dt_stack.pop()
                    dt_order.append(cur)
                    for ch in reversed(dt_children.get(cur, [])):
                        dt_stack.append(ch)

                hoist_trace: list[tuple[str, str, int, int]] = []  # (ins, orig_bb, delta_bits, size_bits)
                for lb in dt_order:
                    if lb not in loop_body or lb == h_lbl or lb in inner_body_blocks:
                        continue
                    lb_idx = by_lbl[lb]
                    lb_l, lb_h, lb_ins = blocks[lb_idx]
                    keep_ins: list[str] = []
                    for ins in lb_ins[:-1]:
                        mlicm = _PURE_LICM_OP_RE.match(ins)
                        if mlicm:
                            rhs = ins[ins.find(" = ") + 3:]
                            used_regs = set(re.findall(r"%\d+", rhs))
                            if not (used_regs & loop_defs_o):
                                sz = _inst_size_bits(ins)
                                hoist_trace.append((ins, lb, sz, sz))
                                def_r = ins[:ins.find(" = ")].strip()
                                loop_defs_o.discard(def_r)
                                continue
                        keep_ins.append(ins)
                    if len(keep_ins) != len(lb_ins) - 1:
                        blocks[lb_idx] = (lb_l, lb_h, keep_ins + [lb_ins[-1]])
                if hoist_trace:
                    # Build a register bit-width map for external operands killed by hoisting
                    ext_reg_bits: dict[str, int] = {}
                    for bl_e, _, bins_e in blocks:
                        if bl_e in loop_body:
                            continue
                        for ins_e in bins_e:
                            eq_e = ins_e.find(" = ")
                            if eq_e != -1:
                                ext_reg_bits[ins_e[:eq_e].strip()] = _inst_size_bits(ins_e)
                    # Collect all registers still referenced inside loop_body (non-hoisted instructions)
                    loop_body_uses: set[str] = set()
                    for lb_u in loop_body:
                        for ins_u2 in blocks[by_lbl[lb_u]][2]:
                            eq_u2 = ins_u2.find(" = ")
                            rhs_u2 = ins_u2[eq_u2 + 3:] if eq_u2 != -1 else ins_u2
                            loop_body_uses.update(re.findall(r"%\d+", rhs_u2))
                    # Compute exact net live-in register-pressure delta of all hoisted ops (header + non-header):
                    #   +size(def) for each hoisted def that has a use inside loop_body
                    #   -size(ext_op) for each external operand used by hoisted ops that has NO remaining use in loop_body
                    all_hoisted_ins = hdr_hoisted_insns + [e[0] for e in hoist_trace]
                    hoisted_defs_map: dict[str, int] = {}
                    hoisted_ext_ops: set[str] = set()
                    for hins in all_hoisted_ins:
                        eq_h = hins.find(" = ")
                        if eq_h != -1:
                            hdef = hins[:eq_h].strip()
                            hoisted_defs_map[hdef] = _inst_size_bits(hins)
                    for hins in all_hoisted_ins:
                        eq_h = hins.find(" = ")
                        hrhs = hins[eq_h + 3:] if eq_h != -1 else hins
                        for r_op in re.findall(r"%\d+", hrhs):
                            if r_op not in hoisted_defs_map:
                                hoisted_ext_ops.add(r_op)
                    live_out_bits = sum(
                        sz_h for r_h, sz_h in hoisted_defs_map.items() if r_h in loop_body_uses
                    )
                    killed_in_bits = sum(
                        ext_reg_bits.get(r_op, 32) for r_op in hoisted_ext_ops if r_op not in loop_body_uses
                    )
                    net_delta_bits = live_out_bits - killed_in_bits
                    # Budget is 96 bits (3 x 32-bit regs) per Mali HoistTrace (0x295c3a0).
                    # If the entire hoisted DAG already fits within 96 bits, no un-hoisting is needed
                    # (except single-use icmp leaves below).
                    rem_budget = 96
                    total_nh = net_delta_bits
                    # Build sorted leaf worklist (ascending by delta_bits, size_bits; stable_sort)
                    # Pop from back while total_nh > rem_budget, then un-hoist single-use icmp leaves.
                    # Count total loop-body uses of identical pure RHS expressions for tie-breaking
                    rhs_use_weight: dict[str, int] = {}
                    for ins_ht, _, _, _ in hoist_trace:
                        eq2 = ins_ht.find(" = ")
                        if eq2 != -1:
                            r2 = ins_ht[:eq2].strip()
                            rhs2 = ins_ht[eq2 + 3:]
                            pat2 = re.compile(re.escape(r2) + r"(?!\d)")
                            uc2 = sum(
                                len(pat2.findall(li3[li3.find(" = ") + 3:] if " = " in li3 else li3))
                                for lb3 in loop_body for li3 in blocks[by_lbl[lb3]][2]
                            )
                            rhs_use_weight[rhs2] = rhs_use_weight.get(rhs2, 0) + uc2
                    wl_ht = list(range(len(hoist_trace)))
                    wl_ht.sort(key=lambda idx: (
                        hoist_trace[idx][2],
                        hoist_trace[idx][3],
                        -rhs_use_weight.get(hoist_trace[idx][0][hoist_trace[idx][0].find(" = ") + 3:], 0),
                    ))
                    unhoist_list: list[tuple[str, str]] = []
                    kept_flags = [True] * len(hoist_trace)
                    # Un-hoist largest-cost leaves until within budget
                    # Note: keep the last-block ld.uniform(64) if present? Wait: let's follow exact back-pop first.
                    while wl_ht and total_nh > rem_budget:
                        idx = wl_ht.pop()
                        ins_u, orig_bb, dbits, _ = hoist_trace[idx]
                        kept_flags[idx] = False
                        total_nh -= dbits
                        unhoist_list.append((ins_u, orig_bb))
                    # Post-budget pass (0x295c528): un-hoist single-use icmp leaves
                    while wl_ht:
                        idx = wl_ht.pop()
                        ins_u, orig_bb, _, _ = hoist_trace[idx]
                        rhs_u = ins_u[ins_u.find(" = ") + 3:]
                        if rhs_u.startswith("icmp "):
                            kept_flags[idx] = False
                            unhoist_list.append((ins_u, orig_bb))
                    # Place kept instructions at end of preheader P
                    p_l, p_h, p_ins = blocks[p_idx]
                    kept_ins = [hoist_trace[i][0] for i in range(len(hoist_trace)) if kept_flags[i]]
                    if kept_ins:
                        blocks[p_idx] = (p_l, p_h, p_ins[:-1] + kept_ins + [p_ins[-1]])
                    # Move un-hoisted instructions to orig_bb->getFirstInsertionPt() (top, after PHIs),
                    # preserving original relative order within each block.
                    unhoist_by_bb: dict[str, list[str]] = {}
                    for i_ht, (ins_ht, orig_bb, _, _) in enumerate(hoist_trace):
                        if not kept_flags[i_ht]:
                            unhoist_by_bb.setdefault(orig_bb, []).append(ins_ht)
                    for orig_bb, u_insns in unhoist_by_bb.items():
                        ob_idx = by_lbl[orig_bb]
                        ob_l, ob_h, ob_ins = blocks[ob_idx]
                        first_non_phi = 0
                        while first_non_phi < len(ob_ins) and _PHI_RE.match(ob_ins[first_non_phi]):
                            first_non_phi += 1
                        blocks[ob_idx] = (ob_l, ob_h, ob_ins[:first_non_phi] + u_insns + ob_ins[first_non_phi:])
                    changed = True

        if not _do_indvars or not backedge_on_true:
            continue

        # 2. IndVarSimplify: find canonical {0, +, step} i32 IVs in H
        h_l, h_h, h_ins = blocks[h_idx]
        add_by_base: dict[str, list[tuple[str, int, str, int]]] = {}
        for bl in loop_body:
            b_i = by_lbl[bl]
            for ii, ins in enumerate(blocks[b_i][2]):
                ma = _INDVAR_ADD_I32_RE.match(ins)
                if ma:
                    add_by_base.setdefault(ma.group(2), []).append((bl, ii, ma.group(1), int(ma.group(3))))

        canon_ivs: list[tuple[str, str, str, int]] = []  # (phi_reg, inc_reg, inc_blk, inc_idx) for step==1
        strided_ivs: list[tuple[str, str, str, int, int]] = []  # (phi_reg, inc_reg, inc_blk, inc_idx, step)
        for ii, ins in enumerate(h_ins):
            mp = _INDVAR_PHI_I32_RE.match(ins)
            if mp:
                phi_r, init_p, inc_r, back_p = mp.groups()
            else:
                mpr = _INDVAR_PHI_I32_REV_RE.match(ins)
                if not mpr:
                    continue
                phi_r, inc_r, back_p, init_p = mpr.groups()
            if init_p == p_lbl and back_p == l_lbl:
                for abl, aii, adst, astep in add_by_base.get(phi_r, []):
                    if adst == inc_r:
                        if astep == 1:
                            canon_ivs.append((phi_r, inc_r, abl, aii))
                        elif astep >= 2 and (astep & (astep - 1)) == 0:
                            strided_ivs.append((phi_r, inc_r, abl, aii, astep))
                        break

        # 2a. Guarded power-of-2 strided IVs (e.g. step=4, guard %M > 3, limit = %M - 3):
        # strengthen `add nuw nsw` on %iv + 1..step and rewrite LCSSA exit PHI to SCEV closed form.
        if not canon_ivs and strided_ivs:
            s_phi, s_inc, _, _, step = strided_ivs[0]
            guard_info = _find_sgt_guard(p_lbl)
            if guard_info is not None and guard_info[1] == step - 1:
                g_bound = guard_info[0]
                limit_reg: Optional[str] = None
                for bl in loop_body:
                    for ins in blocks[by_lbl[bl]][2]:
                        mv = _INDVAR_ICMP_VAR_RE.match(ins)
                        if mv and mv.group(1) == cond_r and mv.group(2) == s_inc:
                            limit_reg = mv.group(3)
                            break
                # Verify limit_reg = add i32 g_bound, -(step - 1)
                limit_ok = False
                if limit_reg is not None:
                    for _, _, bins in blocks:
                        for ins in bins:
                            mn = _INDVAR_ADD_NEG_RE.match(ins)
                            if mn and mn.group(1) == limit_reg and mn.group(2) == g_bound and int(mn.group(3)) == -(step - 1):
                                limit_ok = True
                                break
                if limit_ok:
                    # Strengthen `add nuw nsw` on %s_phi + c (1 <= c <= step)
                    for bl in loop_body:
                        bi = by_lbl[bl]
                        b_l, b_h, bins = blocks[bi]
                        new_bins = []
                        bmod = False
                        for ins in bins:
                            ma = _INDVAR_ADD_I32_RE.match(ins)
                            if ma and ma.group(2) == s_phi and 1 <= int(ma.group(3)) <= step and " nuw nsw " not in ins:
                                new_bins.append(f"{ma.group(1)} = add nuw nsw i32 {s_phi}, {ma.group(3)}")
                                bmod = True
                                changed = True
                                continue
                            new_bins.append(ins)
                        if bmod:
                            blocks[bi] = (b_l, b_h, new_bins)
                    # Rewrite LCSSA exit PHI `%exit = phi i32 [ %s_inc, %l_lbl ]` to SCEV closed form:
                    # (((%g_bound - step) >> log2(step)) << log2(step)) + step
                    e_l, e_h, e_ins = blocks[e_idx]
                    shift_k = step.bit_length() - 1
                    for ei, eins in enumerate(e_ins):
                        mep = _LCSSA_EXIT_PHI_I32_RE.match(eins)
                        if mep and mep.group(2) == s_inc and mep.group(3) == l_lbl:
                            exit_phi_r = mep.group(1)
                            r0, r1, r2, r3 = _fresh_reg(), _fresh_reg(), _fresh_reg(), _fresh_reg()
                            prehdr_scev_ins = [
                                f"{r0} = add i32 {g_bound}, -{step}",
                                f"{r1} = lshr i32 {r0}, {shift_k}",
                                f"{r2} = shl nuw i32 {r1}, {shift_k}",
                            ]
                            exit_add_ins = f"{r3} = add i32 {r2}, {step}"
                            scev_expanded_blocks.add(p_lbl)
                            scev_expanded_insns.update(prehdr_scev_ins)
                            scev_expanded_insns.add(exit_add_ins)
                            sp_idx = by_lbl[p_lbl]
                            sp_l, sp_h, sp_ins = blocks[sp_idx]
                            if mode == "indvars":
                                blocks[sp_idx] = (sp_l, sp_h, sp_ins[:-1] + prehdr_scev_ins + [sp_ins[-1]])
                                rem_e = e_ins[:ei] + e_ins[ei + 1:]
                                ins_pos = 0
                                while ins_pos < len(rem_e) and " = phi " in rem_e[ins_pos]:
                                    ins_pos += 1
                                blocks[e_idx] = (e_l, e_h, rem_e[:ins_pos] + [exit_add_ins] + rem_e[ins_pos:])
                            else:
                                blocks[sp_idx] = (sp_l, sp_h, sp_ins[:-1] + prehdr_scev_ins + [exit_add_ins, sp_ins[-1]])
                                blocks[e_idx] = (e_l, e_h, e_ins[:ei] + e_ins[ei + 1:])
                            _replace_reg_all(exit_phi_r, r3)
                            changed = True
                            break
            continue

        if not canon_ivs:
            continue

        # Deduplicate multiple identical {0, +, 1} IVs
        primary_phi = canon_ivs[0][0]
        primary_inc = canon_ivs[0][1]
        if len(canon_ivs) >= 2:
            # Prefer an increment already in header H so it dominates all loop uses
            hdr_incs = [c for c in canon_ivs if c[2] == h_lbl]
            kept_inc_info = hdr_incs[0] if hdr_incs else canon_ivs[0]
            kept_inc_reg = kept_inc_info[1]
            # Rewrite kept_inc_reg's base to primary_phi
            ki_blk_idx = by_lbl[kept_inc_info[2]]
            kb_l, kb_h, kb_ins = blocks[ki_blk_idx]
            kb_ins = list(kb_ins)
            kb_ins[kept_inc_info[3]] = f"{kept_inc_reg} = add i32 {primary_phi}, 1"
            blocks[ki_blk_idx] = (kb_l, kb_h, kb_ins)
            # Rewrite primary_phi's backedge to kept_inc_reg
            h_l, h_h, h_ins = blocks[h_idx]
            h_ins = [
                f"{primary_phi} = phi i32 [ 0, %{p_lbl} ], [ {kept_inc_reg}, %{l_lbl} ]"
                if ins.startswith(f"{primary_phi} = phi ")
                else ins
                for ins in h_ins
            ]
            blocks[h_idx] = (h_l, h_h, h_ins)
            # Remove duplicate IV PHIs and duplicate increments, substituting uses
            rem_regs: set[str] = set()
            for c_phi, c_inc, c_bl, _ in canon_ivs:
                if c_phi != primary_phi:
                    rem_regs.add(c_phi)
                    _replace_reg_all(c_phi, primary_phi)
                if c_inc != kept_inc_reg:
                    rem_regs.add(c_inc)
                    _replace_reg_all(c_inc, kept_inc_reg)
            for bi, (bl, bh, bins) in enumerate(blocks):
                if bl in loop_body:
                    new_bins = [
                        ins for ins in bins
                        if not any(ins.startswith(f"{rr} = ") for rr in rem_regs)
                    ]
                    if len(new_bins) != len(bins):
                        blocks[bi] = (bl, bh, new_bins)
            primary_inc = kept_inc_reg
            changed = True

        # Find latch exit compare `icmp slt/ult i32 %primary_inc, N`
        trip_n: Optional[int] = None
        cmp_loc: Optional[tuple[int, int]] = None
        for bl in loop_body:
            bi = by_lbl[bl]
            for ii, ins in enumerate(blocks[bi][2]):
                mic = _INDVAR_ICMP_RE.match(ins)
                if mic and mic.group(1) == cond_r and mic.group(3) == primary_inc:
                    trip_n = int(mic.group(4))
                    cmp_loc = (bi, ii)
                    break
            if trip_n is not None:
                break

        if trip_n is None:
            # Check guarded variable trip count: `icmp slt i32 %primary_inc, %N` with guard `%N > 0`
            var_bound: Optional[str] = None
            var_cmp_loc: Optional[tuple[int, int]] = None
            for bl in loop_body:
                bi = by_lbl[bl]
                for ii, ins in enumerate(blocks[bi][2]):
                    mv = _INDVAR_ICMP_VAR_RE.match(ins)
                    if mv and mv.group(1) == cond_r and mv.group(2) == primary_inc:
                        var_bound = mv.group(3)
                        var_cmp_loc = (bi, ii)
                        break
                if var_bound is not None:
                    break
            guard_info = _find_sgt_guard(p_lbl)
            if var_bound is not None and guard_info == (var_bound, 0):
                # Strengthen primary_inc -> add nuw nsw
                for bl in loop_body:
                    bi = by_lbl[bl]
                    b_l, b_h, bins = blocks[bi]
                    new_bins = []
                    bmod = False
                    for ins in bins:
                        ma = _INDVAR_ADD_I32_RE.match(ins)
                        if ma and ma.group(1) == primary_inc and ma.group(2) == primary_phi and ma.group(3) == "1" and " nuw nsw " not in ins:
                            new_bins.append(f"{primary_inc} = add nuw nsw i32 {primary_phi}, 1")
                            bmod = True
                            changed = True
                            continue
                        new_bins.append(ins)
                    if bmod:
                        blocks[bi] = (b_l, b_h, new_bins)
                # LFTR: replace single-use `icmp slt %primary_inc, %N` with `icmp ne %primary_inc, %N` at latch
                cond_uses = 0
                pat_cond = re.compile(re.escape(cond_r) + r"(?!\d)")
                for _, _, bins in blocks:
                    for ins in bins:
                        eq_pos = ins.find(" = ")
                        rhs = ins[eq_pos + 3:] if eq_pos != -1 else ins
                        cond_uses += len(pat_cond.findall(rhs))
                if cond_uses == 1 and var_cmp_loc is not None:
                    cbi, cii = var_cmp_loc
                    cb_l, cb_h, cb_ins = blocks[cbi]
                    cb_ins = cb_ins[:cii] + cb_ins[cii + 1:]
                    blocks[cbi] = (cb_l, cb_h, cb_ins)
                    l_l, l_h, l_ins = blocks[l_idx]
                    new_cmp = f"{cond_r} = icmp ne i32 {primary_inc}, {var_bound}"
                    blocks[l_idx] = (l_l, l_h, l_ins[:-1] + [new_cmp, l_ins[-1]])
                    changed = True
            continue
        if trip_n <= 0 or trip_n >= (1 << 30):
            continue

        # LFTR: replace icmp slt/ult with icmp ne right before latch br if single-use
        cond_uses = 0
        pat_cond = re.compile(re.escape(cond_r) + r"(?!\d)")
        for _, _, bins in blocks:
            for ins in bins:
                eq_pos = ins.find(" = ")
                rhs = ins[eq_pos + 3:] if eq_pos != -1 else ins
                cond_uses += len(pat_cond.findall(rhs))
        if cond_uses == 1 and cmp_loc is not None:
            cbi, cii = cmp_loc
            cb_l, cb_h, cb_ins = blocks[cbi]
            cb_ins = cb_ins[:cii] + cb_ins[cii + 1:]
            blocks[cbi] = (cb_l, cb_h, cb_ins)
            l_l, l_h, l_ins = blocks[l_idx]
            new_cmp = f"{cond_r} = icmp ne i32 {primary_inc}, {trip_n}"
            blocks[l_idx] = (l_l, l_h, l_ins[:-1] + [new_cmp, l_ins[-1]])
            changed = True

        # Strengthen `add nuw nsw` on bounded IV increment and `shl %iv, K` + C
        shl_bounds: dict[str, int] = {}
        for bl in loop_body:
            bi = by_lbl[bl]
            for ins in blocks[bi][2]:
                ms = _INDVAR_SHL_I32_RE.match(ins)
                if ms and ms.group(2) == primary_phi:
                    shift_k = int(ms.group(3))
                    if shift_k < 31:
                        max_v = (trip_n - 1) << shift_k
                        if max_v < (1 << 31):
                            shl_bounds[ms.group(1)] = max_v

        for bl in loop_body:
            bi = by_lbl[bl]
            b_l, b_h, bins = blocks[bi]
            new_bins = []
            bmod = False
            for ins in bins:
                ma = _INDVAR_ADD_I32_RE.match(ins)
                if ma:
                    adst, abase, aconst_s = ma.groups()
                    aconst = int(aconst_s)
                    can_nuw_nsw = False
                    if abase == primary_phi and (trip_n - 1) + aconst < (1 << 31):
                        can_nuw_nsw = True
                    elif abase in shl_bounds and shl_bounds[abase] + aconst < (1 << 31):
                        can_nuw_nsw = True
                    if can_nuw_nsw and " nuw nsw " not in ins:
                        new_bins.append(f"{adst} = add nuw nsw i32 {abase}, {aconst}")
                        bmod = True
                        changed = True
                        continue
                new_bins.append(ins)
            if bmod:
                blocks[bi] = (b_l, b_h, new_bins)

    if not changed:
        return ir_text, False

    out_lines: list[str] = []
    for _, hdr, insns in blocks:
        if hdr is not None:
            out_lines.append(hdr)
        out_lines.extend(insns)
    new_lines = _renumber_function_lines([l if re.match(r"^\d+:", l) else "  " + l for l in out_lines])
    return ir_text[: m.start()] + prefix + "\n".join(new_lines) + suffix + ir_text[m.end() :], True


def run_mali_indvar_simplify(ir_text: str) -> tuple[str, bool]:
    """Mali::MaliIndVarSimplify::run (0x2464910) running between LoopUnrollPass and MaliOptimizeNode:2.

    Strength-reduces integer induction variables whose non-step loop uses are scaled by a
    constant power-of-two shift `shl i32 %iv, K`:
      - Introduces scaled PHI `%iv_s = phi i32 [ C0 << K, %pre ], [ %step_s, %latch ]` right after `%iv`,
      - Rewrites `%step = add [nuw] [nsw] i32 %iv, S` to `add [nuw] [nsw] i32 %iv_s, (S << K)`,
      - Replaces `%shl` uses with `%iv_s` and erases `%shl`,
      - Scales the latch compare `icmp (eq|ne) i32 %step, Limit` to `Limit << K`,
      - Re-binds the now-dead original `%iv`'s latch edge to a latch-end `add i32 %iv_s, (S << K)`
        (matching upstream SCEVExpander / MaliIndVarSimplify IR emission).
    """
    m = _FN_RE.search(ir_text)
    if not m:
        return ir_text, False
    blocks = _split_blocks(m.group(2))
    if len(blocks) <= 1:
        return ir_text, False

    block_order = [lbl for lbl, _, _ in blocks]
    preds = _compute_preds(blocks)
    dom = _compute_dominators(block_order, preds)
    by_lbl = {lbl: idx for idx, (lbl, _, _) in enumerate(blocks)}

    changed = False
    next_tmp = 900000

    for h_idx, (h_lbl, h_hdr, h_insns) in enumerate(blocks):
        h_preds = preds.get(h_lbl, [])
        if len(h_preds) != 2:
            continue
        backedges = [pr for pr in h_preds if h_lbl in dom.get(pr, set())]
        preheaders = [pr for pr in h_preds if h_lbl not in dom.get(pr, set())]
        if len(backedges) != 1 or len(preheaders) != 1:
            continue
        l_lbl, p_lbl = backedges[0], preheaders[0]
        l_idx = by_lbl[l_lbl]

        # Collect uses of every register across the whole function
        reg_uses: dict[str, list[tuple[int, int, str]]] = {}
        for bi, (_, _, bins) in enumerate(blocks):
            for ii, ins in enumerate(bins):
                md_u = _DEF_RE.match(ins)
                rhs_u = md_u.group(2) if md_u else ins
                for tok in _REG_USE_RE.findall(rhs_u):
                    reg_uses.setdefault(tok, []).append((bi, ii, ins))

        for pi, pins in enumerate(h_insns):
            mp = _PHI_RE.match(pins)
            if not mp or mp.group(2).strip() != "i32":
                continue
            iv_reg = mp.group(1)
            pairs = [(v.strip(), pl) for v, pl in _PHI_PAIR_RE.findall(mp.group(3))]
            if len(pairs) != 2:
                continue
            init_v = next((v for v, pl in pairs if pl == p_lbl), None)
            step_reg = next((v for v, pl in pairs if pl == l_lbl), None)
            if init_v is None or step_reg is None or not re.match(r"^-?\d+$", init_v):
                continue
            c0 = int(init_v)

            # Find all uses of iv_reg: must be exactly 1 step `add [nuw] [nsw] i32 %iv, S`
            # and >= 1 `shl i32 %iv, K` with the same constant K > 0.
            iv_u = reg_uses.get(iv_reg, [])
            step_match = None
            shl_matches = []
            ok = True
            for ubi, uii, uins in iv_u:
                m_add = re.match(
                    rf"^{re.escape(step_reg)}\s*=\s*add((?:\s+(?:nuw|nsw))*)\s+i32\s+{re.escape(iv_reg)},\s*(\d+)$",
                    uins,
                )
                if m_add:
                    step_match = (ubi, uii, m_add.group(1), int(m_add.group(2)))
                    continue
                m_shl = re.match(
                    rf"^(%\d+)\s*=\s*shl(?:\s+(?:nuw|nsw))*\s+i32\s+{re.escape(iv_reg)},\s*(\d+)$",
                    uins,
                )
                if m_shl:
                    shl_matches.append((ubi, uii, m_shl.group(1), int(m_shl.group(2))))
                    continue
                ok = False
                break
            if not ok or step_match is None or not shl_matches:
                continue
            shifts = {k for _, _, _, k in shl_matches}
            if len(shifts) != 1:
                continue
            k_shift = next(iter(shifts))
            if k_shift <= 0 or k_shift >= 31:
                continue
            step_bi, step_ii, step_flags, step_const = step_match

            # Check all uses of step_reg: must be only iv_reg's PHI and a single latch `icmp (eq|ne) i32 %step, Limit`
            step_u = reg_uses.get(step_reg, [])
            cmp_match = None
            for ubi, uii, uins in step_u:
                if ubi == h_idx and uii == pi:
                    continue
                m_cmp = re.match(
                    rf"^(%\d+)\s*=\s*icmp\s+(eq|ne)\s+i32\s+{re.escape(step_reg)},\s*(\d+)$",
                    uins,
                )
                if m_cmp and ubi == l_idx and cmp_match is None:
                    cmp_match = (ubi, uii, m_cmp.group(1), m_cmp.group(2), int(m_cmp.group(3)))
                else:
                    ok = False
                    break
            if not ok or cmp_match is None:
                continue

            cmp_bi, cmp_ii, cmp_reg, cmp_pred, lim_val = cmp_match
            scale = 1 << k_shift
            new_c0 = c0 * scale
            new_step = step_const * scale
            new_lim = lim_val * scale
            if new_lim >= (1 << 31) or new_step >= (1 << 31):
                continue

            # Perform the strength-reduction rewrite
            iv_scaled = f"%_iv_s_{next_tmp}"
            dead_add = f"%_iv_dead_{next_tmp + 1}"
            next_tmp += 2

            # 1. Replace all uses of each shl result with iv_scaled and remove shl instructions
            shl_regs = {r for _, _, r, _ in shl_matches}
            for sr in shl_regs:
                pat = re.compile(re.escape(sr) + r"(?!\d)")
                for bi, (bl, bh, bins) in enumerate(blocks):
                    blocks[bi] = (
                        bl,
                        bh,
                        [
                            ins[: ins.find(" = ") + 3] + pat.sub(iv_scaled, ins[ins.find(" = ") + 3 :])
                            if " = " in ins
                            else pat.sub(iv_scaled, ins)
                            for ins in bins
                        ],
                    )
            for ubi, _, sr, _ in shl_matches:
                bl, bh, bins = blocks[ubi]
                blocks[ubi] = (bl, bh, [ins for ins in bins if not ins.startswith(sr + " = ")])

            # 2. Rewrite step instruction: add [nuw] [nsw] i32 %iv_scaled, new_step
            bl, bh, bins = blocks[step_bi]
            blocks[step_bi] = (
                bl,
                bh,
                [
                    f"{step_reg} = add{step_flags} i32 {iv_scaled}, {new_step}"
                    if ins.startswith(step_reg + " = ")
                    else ins
                    for ins in bins
                ],
            )

            # 3. Rewrite latch compare and insert dead_add right before latch terminator
            bl, bh, bins = blocks[l_idx]
            new_l_ins = [
                f"{cmp_reg} = icmp {cmp_pred} i32 {step_reg}, {new_lim}"
                if ins.startswith(cmp_reg + " = ")
                else ins
                for ins in bins
            ]
            new_l_ins = new_l_ins[:-1] + [f"{dead_add} = add i32 {iv_scaled}, {new_step}", new_l_ins[-1]]
            blocks[l_idx] = (bl, bh, new_l_ins)

            # 4. Update original iv PHI to use dead_add, and insert iv_scaled PHI right after it
            bl, bh, bins = blocks[h_idx]
            new_h_ins: list[str] = []
            for ins in bins:
                if ins.startswith(iv_reg + " = "):
                    new_h_ins.append(f"{iv_reg} = phi i32 [ {c0}, %{p_lbl} ], [ {dead_add}, %{l_lbl} ]")
                    new_h_ins.append(f"{iv_scaled} = phi i32 [ {new_c0}, %{p_lbl} ], [ {step_reg}, %{l_lbl} ]")
                else:
                    new_h_ins.append(ins)
            blocks[h_idx] = (bl, bh, new_h_ins)

            changed = True
            break

    if not changed:
        return ir_text, False
    return _rebuild_ir(ir_text, m, blocks, renumber=True), True
