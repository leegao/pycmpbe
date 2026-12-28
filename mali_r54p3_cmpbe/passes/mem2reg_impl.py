"""Upstream-faithful interval-based multi-block mem2reg (libGLES_mali.so 0x1d658f0).

Implements the six phases recovered from `libGLES_mali.so`:
  - `create_access_intervals_recurse` (0x1d68880) + `update_ai_type` (0x1d68bc0):
    splits each promotable `p5` alloca into sorted disjoint byte intervals
    `[lo, hi]` (<= 16 bytes each) and computes each interval's canonical SSA type
    using the `.rodata` base-type priority table at `0x1489d0` (`i < f < u < b`,
    normalizing `u -> i`).
  - `fill_m2r_info_recurse` (0x1d68de0) + backward liveness dataflow (0x1d67158):
    computes per-block `use_bits` (first access is load or partial store) and
    `def_bits` (full-interval store) to build pruned-SSA `live_in` sets.
  - `insert_phi_for_var_in_df_of_bb` (0x1d68700): inserts `PHI` nodes at iterated
    dominance frontiers only where the interval is live-in, plus one initial
    `UNDEF` node per interval in `entry_bb` (0x1d679b4).
  - Dominator-tree DFS renaming (0x1d67a00..0x1d683dc): rewrites full and partial
    stores (`BITCAST` / `EXTRACT_0` + `op_66`) and loads (`EXTRACT_0` + `BITCAST`)
    in place, populates successor `PHI` incoming values, and sweeps dead address
    arithmetic and unused `UNDEF`s.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import DCE_PURE_OPS, LIRBlock, LIRFunction, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information

_TYPE_RE = re.compile(r"^(?:v(\d+))?([fiub])(\d+)$")
_CONST_INT_RE = re.compile(r"^(-?\d+)")

# Upstream `.rodata` priority table at 0x1489d0 (`(3, 0, 2, 1)` for `b, i, u, f`).
_BASE_PRIORITY: dict[str, int] = {"i": 0, "f": 1, "u": 2, "b": 3}


def _parse_lir_type(ty: str) -> Optional[tuple[int, str, int]]:
    """Parse an LIR scalar or vector type into `(vec_size, base_kind, elem_bits)`."""
    m = _TYPE_RE.match(ty.strip())
    if not m:
        return None
    vec = int(m.group(1)) if m.group(1) else 1
    base = m.group(2)
    bits = int(m.group(3))
    if bits not in (8, 16, 32, 64):
        return None
    return vec, base, bits


def _format_lir_type(vec: int, base: str, bits: int) -> str:
    return f"v{vec}{base}{bits}" if vec > 1 else f"{base}{bits}"


def _default_int_type(byte_size: int) -> str:
    """Mirror 0x1d66340..0x1d66368: pick i32/i16/i8 vector type from byte size."""
    if byte_size % 4 == 0:
        return _format_lir_type(byte_size // 4, "i", 32)
    if byte_size % 2 == 0:
        return _format_lir_type(byte_size // 2, "i", 16)
    return _format_lir_type(byte_size, "i", 8)


def _finalize_memcpy_interval_type(iv: _AccessInterval) -> None:
    """Mirror 0x1d66314..0x1d66378: keep existing base/bits if divisible, else i32/i16/i8."""
    bsz = iv.byte_size
    if iv.ty is not None:
        parsed = _parse_lir_type(iv.ty)
        if parsed is not None:
            _, base, bits = parsed
            eb = max(1, bits // 8)
            if bsz % eb == 0:
                iv.ty = _format_lir_type(bsz // eb, base, bits)
                return
    iv.ty = _default_int_type(bsz)


def _type_byte_size(ty: str) -> Optional[int]:
    parsed = _parse_lir_type(ty)
    if parsed is None:
        return None
    vec, _, bits = parsed
    return vec * (bits // 8)


_MEMORY_CDEP_OPS: frozenset[str] = frozenset({
    "LD_BUF", "ST_BUF", "ST_OUT", "LD_TILE", "ST_TILE", "BARRIER", "DISCARD",
    "CALL", "ATOMIC", "IMAGE_LD", "IMAGE_ST",
})


def _is_memory_cdep_op(op: str) -> bool:
    """Mirror `cmpbep_node_is_memory` (0x1da1970) for cdep-barrier placement."""
    if op in _MEMORY_CDEP_OPS:
        return True
    if op.startswith("op_"):
        try:
            code = int(op[3:])
        except ValueError:
            return False
        if 0xDE <= code <= 0xF6 and code != 0xE2:
            return True
        if 0x108 <= code <= 0x11E and ((1 << (code - 0x108)) & 0x007FD1E1):
            return True
        if code in (0x43, 0x44):
            return True
    return False


def _transfer_type_for_interval(div: _AccessInterval, sz: int) -> str:
    """Mirror 0x1d66850..0x1d668b8: compute MEMCPY load/store transfer type from dst interval."""
    if div.ty is not None:
        parsed = _parse_lir_type(div.ty)
        if parsed is not None:
            _, base, bits = parsed
            eb = max(1, bits // 8)
            if sz % eb == 0:
                return _format_lir_type(sz // eb, base, bits)
    return _default_int_type(sz)


def _lower_memcpy_edges(
    fn: LIRFunction,
    infos: list[_AllocaInfo],
    memcpy_edges: dict[int, _MemcpyEdge],
) -> bool:
    """Mirror `find_components` (0x1d68ce0) + sequential `MEMCPY` lowering (0x1d666dc..0x1d66a0c).

    Upstream groups promotable allocas connected by `op_223` (`MEMCPY`) into
    components via DFS (`in_edges` then `out_edges`) in alloca discovery order,
    then lowers each component's edges sequentially in FIFO `cutils_uintdict`
    order: emitting `LD_BUF`/`ST_BUF` before the edge's next live cdep barrier
    (`0x1da00f0`/`0x1da0000`) and immediately removing the `op_223` node
    (`cmpbep_node_remove`, `0x1d66a08`).
    """
    info_by_slot = {inf.slot_uid: inf for inf in infos if inf.promotable}
    in_edges: dict[int, list[_MemcpyEdge]] = {}
    out_edges: dict[int, list[_MemcpyEdge]] = {}
    # Mirror 0x1d65ba8..0x1d65cf8: insert dst then src into FIFO node_set ([sp, 0x210]),
    # and prepend each edge via _essl_graph_api_new_edge (LIFO in_edges / out_edges).
    node_set: list[int] = []
    node_seen: set[int] = set()
    for edge in memcpy_edges.values():
        if edge.dst_slot in info_by_slot and edge.src_slot in info_by_slot:
            for slot in (edge.dst_slot, edge.src_slot):
                if slot not in node_seen:
                    node_seen.add(slot)
                    node_set.append(slot)
            in_edges.setdefault(edge.dst_slot, []).insert(0, edge)
            out_edges.setdefault(edge.src_slot, []).insert(0, edge)

    visited: set[int] = set()
    components: list[list[_MemcpyEdge]] = []

    def _find_component(slot: int, comp_edges: list[_MemcpyEdge], seen_edges: set[int]) -> None:
        visited.add(slot)
        for e in in_edges.get(slot, []):
            if e.node.uid not in seen_edges:
                seen_edges.add(e.node.uid)
                comp_edges.append(e)
            if e.src_slot is not None and e.src_slot not in visited:
                _find_component(e.src_slot, comp_edges, seen_edges)
        for e in out_edges.get(slot, []):
            if e.node.uid not in seen_edges:
                seen_edges.add(e.node.uid)
                comp_edges.append(e)
            if e.dst_slot is not None and e.dst_slot not in visited:
                _find_component(e.dst_slot, comp_edges, seen_edges)

    for slot in node_set:
        if slot in visited:
            continue
        ce: list[_MemcpyEdge] = []
        _find_component(slot, ce, set())
        if ce:
            components.append(ce)

    lowered_any = False
    for comp_edges in components:
        for edge in comp_edges:
            src_inf = info_by_slot.get(edge.src_slot)
            dst_inf = info_by_slot.get(edge.dst_slot)
            if not src_inf or not dst_inf:
                continue
            bb = edge.bb
            nodes = bb.nodes
            idx = next((i for i, n in enumerate(nodes) if n.uid == edge.node.uid), None)
            if idx is None:
                continue
            target_idx = len(nodes)
            for j in range(idx + 1, len(nodes)):
                if _is_memory_cdep_op(nodes[j].op):
                    target_idx = j
                    break

            emitted: list[LIRNode] = []
            for siv in src_inf.intervals:
                if siv.hi < edge.src_off or siv.lo >= edge.src_off + edge.copy_size:
                    continue
                ov_lo = max(siv.lo, edge.src_off)
                ov_hi = min(siv.hi, edge.src_off + edge.copy_size - 1)
                sz = ov_hi - ov_lo + 1
                d_off = (ov_lo - edge.src_off) + edge.dst_off
                div = next(
                    (iv for iv in dst_inf.intervals if iv.lo <= d_off and (d_off + sz - 1) <= iv.hi),
                    None,
                )
                if div is None:
                    continue
                xfer_ty = _transfer_type_for_interval(div, sz)

                if ov_lo == 0:
                    src_ptr = src_inf.slot_uid
                else:
                    sc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i64", imm_text=f"{ov_lo} (0x{ov_lo:x})")
                    sg = LIRNode(uid=fn.alloc_uid(), op="IADD", ty="p5.ptr64", args=[src_inf.slot_uid, sc.uid])
                    src_inf.gep_uids.add(sg.uid)
                    emitted.extend([sc, sg])
                    src_ptr = sg.uid
                ld = LIRNode(uid=fn.alloc_uid(), op="LD_BUF", ty=xfer_ty, args=[src_ptr])
                emitted.append(ld)

                if d_off == 0:
                    dst_ptr = dst_inf.slot_uid
                else:
                    dc = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i64", imm_text=f"{d_off} (0x{d_off:x})")
                    dg = LIRNode(uid=fn.alloc_uid(), op="IADD", ty="p5.ptr64", args=[dst_inf.slot_uid, dc.uid])
                    dst_inf.gep_uids.add(dg.uid)
                    emitted.extend([dc, dg])
                    dst_ptr = dg.uid
                st = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty=xfer_ty, args=[dst_ptr, ld.uid])
                emitted.append(st)

            bb.nodes = nodes[:idx] + nodes[idx + 1:target_idx] + emitted + nodes[target_idx:]
            lowered_any = True

    return lowered_any

def _parse_const_int(imm_text: str) -> Optional[int]:
    m = _CONST_INT_RE.match(imm_text.strip())
    if not m:
        return None
    return int(m.group(1))


@dataclass
class _AccessInterval:
    lo: int
    hi: int  # inclusive byte offset
    ty: Optional[str] = None
    var_id: int = -1
    stores: list[tuple[LIRBlock, LIRNode]] = field(default_factory=list)
    val_stack: list[int] = field(default_factory=list)

    @property
    def byte_size(self) -> int:
        return self.hi - self.lo + 1


@dataclass
class _AllocaInfo:
    slot_uid: int
    promotable: bool = True
    intervals: list[_AccessInterval] = field(default_factory=list)
    gep_uids: set[int] = field(default_factory=set)


@dataclass
class _AccessRecord:
    ai: _AccessInterval
    off: int
    size: int
    is_store: bool


@dataclass
class _MemcpyEdge:
    node: LIRNode
    bb: LIRBlock
    dst_slot: Optional[int] = None
    dst_off: int = 0
    src_slot: Optional[int] = None
    src_off: int = 0
    copy_size: int = 0
    valid: bool = True


def _update_ai_type(ai: _AccessInterval, new_ty: str, off: int) -> None:
    """Mirror `update_ai_type` (0x1d68bc0) for merging access types on an interval."""
    if ai.ty is None:
        ai.ty = new_ty
        return
    p_old = _parse_lir_type(ai.ty)
    p_new = _parse_lir_type(new_ty)
    if p_old is None or p_new is None:
        return
    _, base_old, bits_old = p_old
    _, base_new, bits_new = p_new

    elem_bits = min(bits_old, bits_new)
    total_bytes = ai.byte_size
    rel_off = off - ai.lo
    while elem_bits > 8:
        eb = elem_bits // 8
        if (rel_off % eb) == 0 and (total_bytes % eb) == 0:
            break
        elem_bits //= 2

    pr_old = _BASE_PRIORITY.get(base_old, 4)
    pr_new = _BASE_PRIORITY.get(base_new, 4)
    chosen_base = base_new if pr_new < pr_old else base_old
    if chosen_base == "u":
        chosen_base = "i"
    elem_bytes = max(1, elem_bits // 8)
    vec_size = max(1, total_bytes // elem_bytes)
    ai.ty = _format_lir_type(vec_size, chosen_base, elem_bits)


def _insert_interval(info: _AllocaInfo, off: int, size: int, ty: Optional[str]) -> bool:
    """Insert `[off, off+size-1]` into sorted disjoint `info.intervals`, merging overlaps."""
    if size <= 0 or size > 16 or off < 0:
        return False
    lo = off
    hi = off + size - 1
    intervals = info.intervals

    # Find first interval with iv.hi >= lo
    idx = 0
    while idx < len(intervals) and intervals[idx].hi < lo:
        idx += 1

    if idx == len(intervals) or intervals[idx].lo > hi:
        iv = _AccessInterval(lo=lo, hi=hi, ty=ty)
        if ty is None:
            _finalize_memcpy_interval_type(iv)
        intervals.insert(idx, iv)
        return True

    # Merge into intervals[idx] and absorb any subsequent overlapping intervals
    iv = intervals[idx]
    if lo < iv.lo:
        iv.lo = lo
    if hi > iv.hi:
        iv.hi = hi
    if iv.byte_size > 16:
        return False

    nxt = idx + 1
    while nxt < len(intervals) and intervals[nxt].lo <= iv.hi:
        other = intervals.pop(nxt)
        if other.hi > iv.hi:
            iv.hi = other.hi
        if iv.byte_size > 16:
            return False
        if other.ty is not None:
            _update_ai_type(iv, other.ty, other.lo)

    if ty is not None:
        _update_ai_type(iv, ty, off)
    else:
        _finalize_memcpy_interval_type(iv)
    return True


def _create_access_intervals(
    fn: LIRFunction,
    uses_by_uid: dict[int, list[tuple[LIRBlock, LIRNode, int]]],
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
) -> tuple[list[_AllocaInfo], dict[int, _MemcpyEdge]]:
    """Mirror `create_access_intervals_recurse` (0x1d68880) + `find_components` (0x1d68ce0)."""
    # Mirror upstream _essl_graph_api_new_edge LIFO prepend within each block
    # and fn+0x68 FIFO alloca creation order (pre-split_blocks bb_id asc, entry tls2alloca last).
    lifo_uses: dict[int, list[tuple[LIRBlock, LIRNode, int]]] = {}
    for b in sorted(fn.blocks, key=lambda blk: blk.rpo_idx, reverse=True):
        for n in reversed(b.nodes):
            for idx, arg_u in enumerate(n.args):
                lifo_uses.setdefault(arg_u, []).append((b, n, idx))

    entry_bb = fn.entry_block()
    entry_id = entry_bb.bb_id if entry_bb is not None else -1
    alloca_nodes = [
        (b, ni, n)
        for b in fn.blocks
        for ni, n in enumerate(b.nodes)
        if n.op in ("SYMBOL", "op_196") and n.ty.startswith("p5.")
    ]
    alloca_nodes.sort(key=lambda x: (1 if x[0].bb_id == entry_id else 0, x[0].bb_id, x[1]))

    infos: list[_AllocaInfo] = []
    memcpy_edges: dict[int, _MemcpyEdge] = {}
    for _b, _ni, n in alloca_nodes:
        info = _AllocaInfo(slot_uid=n.uid)
        _walk_access_intervals(n.uid, 0, info, lifo_uses, nmap, memcpy_edges)
        infos.append(info)

    if not memcpy_edges:
        return infos, {}

    info_by_slot = {inf.slot_uid: inf for inf in infos}
    # Validate memcpy edges: both endpoints must be promotable p5 allocas with constant size
    adj: dict[int, list[int]] = {}
    valid_edges: dict[int, _MemcpyEdge] = {}
    for uid, edge in memcpy_edges.items():
        if not edge.valid or edge.dst_slot is None or edge.src_slot is None or edge.copy_size <= 0:
            if edge.dst_slot in info_by_slot:
                info_by_slot[edge.dst_slot].promotable = False
            if edge.src_slot in info_by_slot:
                info_by_slot[edge.src_slot].promotable = False
            continue
        adj.setdefault(edge.dst_slot, []).append(edge.src_slot)
        adj.setdefault(edge.src_slot, []).append(edge.dst_slot)
        valid_edges[uid] = edge

    # Propagate unpromotable status across connected components (find_components 0x1d68ce0)
    visited: set[int] = set()
    for slot in list(adj.keys()):
        if slot in visited:
            continue
        comp: list[int] = []
        stk = [slot]
        while stk:
            cur = stk.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for nb in adj.get(cur, []):
                if nb not in visited:
                    stk.append(nb)
        if any(not info_by_slot[s].promotable for s in comp if s in info_by_slot):
            for s in comp:
                if s in info_by_slot:
                    info_by_slot[s].promotable = False

    # Propagate intervals across valid memcpy edges in both directions to fixed point
    active_edges = {
        uid: e
        for uid, e in valid_edges.items()
        if info_by_slot[e.dst_slot].promotable and info_by_slot[e.src_slot].promotable
    }
    changed = True
    while changed:
        changed = False
        for edge in active_edges.values():
            dst_inf = info_by_slot[edge.dst_slot]
            src_inf = info_by_slot[edge.src_slot]
            if not (dst_inf.promotable and src_inf.promotable):
                continue
            for a_inf, a_off, b_inf, b_off in (
                (src_inf, edge.src_off, dst_inf, edge.dst_off),
                (dst_inf, edge.dst_off, src_inf, edge.src_off),
            ):
                win_lo = a_off
                win_hi = a_off + edge.copy_size - 1
                for iv in list(a_inf.intervals):
                    if iv.hi < win_lo or iv.lo > win_hi:
                        continue
                    ov_lo = max(iv.lo, win_lo)
                    ov_hi = min(iv.hi, win_hi)
                    t_lo = (ov_lo - a_off) + b_off
                    t_sz = ov_hi - ov_lo + 1
                    # Check if b_inf already covers [t_lo, t_lo + t_sz - 1]
                    covering = next(
                        (
                            biv
                            for biv in b_inf.intervals
                            if biv.lo <= t_lo and (t_lo + t_sz - 1) <= biv.hi
                        ),
                        None,
                    )
                    if covering is None:
                        if not _insert_interval(b_inf, t_lo, t_sz, None):
                            a_inf.promotable = False
                            b_inf.promotable = False
                            break
                        changed = True

    # Re-filter active edges after propagation
    active_edges = {
        uid: e
        for uid, e in active_edges.items()
        if info_by_slot[e.dst_slot].promotable and info_by_slot[e.src_slot].promotable
    }
    return infos, active_edges


def _walk_access_intervals(
    ptr_uid: int,
    base_off: int,
    info: _AllocaInfo,
    uses_by_uid: dict[int, list[tuple[LIRBlock, LIRNode, int]]],
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    memcpy_edges: dict[int, _MemcpyEdge],
) -> None:
    for use_bb, use_node, arg_idx in uses_by_uid.get(ptr_uid, []):
        if not info.promotable:
            return
        if use_node.op == "IADD" and len(use_node.args) == 2:
            other_uid = use_node.args[1 - arg_idx]
            c_rec = nmap.get(other_uid)
            if not c_rec or c_rec[1].op != "CONST":
                info.promotable = False
                return
            c_val = _parse_const_int(c_rec[1].imm_text)
            if c_val is None:
                info.promotable = False
                return
            info.gep_uids.add(use_node.uid)
            _walk_access_intervals(use_node.uid, base_off + c_val, info, uses_by_uid, nmap, memcpy_edges)
        elif use_node.op in ("LD_BUF", "ST_BUF") and arg_idx == 0:
            sz = _type_byte_size(use_node.ty)
            if sz is None or not _insert_interval(info, base_off, sz, use_node.ty):
                info.promotable = False
                return
        elif use_node.op == "op_223" and len(use_node.args) >= 3 and arg_idx in (0, 1):
            c_rec = nmap.get(use_node.args[2])
            c_sz = _parse_const_int(c_rec[1].imm_text) if (c_rec and c_rec[1].op == "CONST") else None
            edge = memcpy_edges.get(use_node.uid)
            if edge is None:
                edge = _MemcpyEdge(node=use_node, bb=use_bb, copy_size=c_sz or 0, valid=(c_sz is not None and c_sz > 0))
                memcpy_edges[use_node.uid] = edge
            if c_sz is None or c_sz <= 0:
                edge.valid = False
                info.promotable = False
                return
            if arg_idx == 0:
                edge.dst_slot = info.slot_uid
                edge.dst_off = base_off
            else:
                edge.src_slot = info.slot_uid
                edge.src_off = base_off
        else:
            info.promotable = False
            return


def _fill_m2r_info(
    fn: LIRFunction,
    infos: list[_AllocaInfo],
    uses_by_uid: dict[int, list[tuple[LIRBlock, LIRNode, int]]],
    nmap: dict[int, tuple[LIRBlock, LIRNode]],
    memcpy_edges: dict[int, _MemcpyEdge],
) -> tuple[dict[int, _AccessRecord], dict[int, list[tuple[_AccessInterval, _AccessInterval, int, int, int]]], dict[int, set[int]], dict[int, set[int]]]:
    """Mirror `fill_m2r_info_recurse` (0x1d68de0): map loads/stores and per-BB def/use sets."""
    node_order: dict[int, int] = {}
    seq = 0
    for b in fn.blocks:
        for n in b.nodes:
            node_order[n.uid] = seq
            seq += 1

    node_to_rec: dict[int, _AccessRecord] = {}
    def_bits: dict[int, set[int]] = {b.bb_id: set() for b in fn.blocks}
    first_access: dict[tuple[int, int], tuple[int, bool]] = {}  # (bb_id, var_id) -> (order, is_full_store)

    var_id = 0
    for info in infos:
        if not info.promotable:
            continue
        for iv in info.intervals:
            iv.var_id = var_id
            var_id += 1

    def _walk_fill(ptr_uid: int, base_off: int, info: _AllocaInfo) -> None:
        for use_bb, use_node, arg_idx in uses_by_uid.get(ptr_uid, []):
            if use_node.op == "IADD" and len(use_node.args) == 2:
                other_uid = use_node.args[1 - arg_idx]
                c_val = _parse_const_int(nmap[other_uid][1].imm_text)
                if c_val is not None:
                    _walk_fill(use_node.uid, base_off + c_val, info)
            elif use_node.op in ("LD_BUF", "ST_BUF") and arg_idx == 0:
                sz = _type_byte_size(use_node.ty)
                if sz is None:
                    continue
                end_off = base_off + sz - 1
                ai = next((iv for iv in info.intervals if iv.lo <= base_off and end_off <= iv.hi), None)
                if ai is None:
                    continue
                is_store = use_node.op == "ST_BUF"
                node_to_rec[use_node.uid] = _AccessRecord(ai=ai, off=base_off, size=sz, is_store=is_store)
                if is_store:
                    ai.stores.append((use_bb, use_node))
                is_full_store = is_store and (sz == ai.byte_size)
                if is_full_store:
                    def_bits[use_bb.bb_id].add(ai.var_id)
                # Track earliest access to `ai` in `use_bb` for upward-exposed use_bits
                key = (use_bb.bb_id, ai.var_id)
                ord_n = node_order.get(use_node.uid, 0)
                prev = first_access.get(key)
                if prev is None or ord_n < prev[0]:
                    first_access[key] = (ord_n, is_full_store)

    for info in infos:
        if info.promotable and info.intervals:
            _walk_fill(info.slot_uid, 0, info)

    info_by_slot = {inf.slot_uid: inf for inf in infos if inf.promotable}
    memcpy_transfers: dict[int, list[tuple[_AccessInterval, _AccessInterval, int, int, int]]] = {}
    for uid, edge in memcpy_edges.items():
        src_inf = info_by_slot.get(edge.src_slot)
        dst_inf = info_by_slot.get(edge.dst_slot)
        if not src_inf or not dst_inf:
            continue
        transfers: list[tuple[_AccessInterval, _AccessInterval, int, int, int]] = []
        ord_n = node_order.get(uid, 0)
        for siv in src_inf.intervals:
            if siv.hi < edge.src_off or siv.lo >= edge.src_off + edge.copy_size:
                continue
            ov_lo = max(siv.lo, edge.src_off)
            ov_hi = min(siv.hi, edge.src_off + edge.copy_size - 1)
            sz = ov_hi - ov_lo + 1
            d_off = (ov_lo - edge.src_off) + edge.dst_off
            div = next((iv for iv in dst_inf.intervals if iv.lo <= d_off and (d_off + sz - 1) <= iv.hi), None)
            if div is None:
                continue
            transfers.append((siv, div, ov_lo, d_off, sz))
            # Source interval is read (upward-exposed if earliest in block)
            s_key = (edge.bb.bb_id, siv.var_id)
            prev_s = first_access.get(s_key)
            if prev_s is None or ord_n < prev_s[0]:
                first_access[s_key] = (ord_n, False)
            # Dest interval is written
            div.stores.append((edge.bb, edge.node))
            is_full = (sz == div.byte_size)
            if is_full:
                def_bits[edge.bb.bb_id].add(div.var_id)
            d_key = (edge.bb.bb_id, div.var_id)
            prev_d = first_access.get(d_key)
            if prev_d is None or ord_n < prev_d[0]:
                first_access[d_key] = (ord_n, is_full)
        memcpy_transfers[uid] = transfers

    use_bits: dict[int, set[int]] = {b.bb_id: set() for b in fn.blocks}
    for (bb_id, vid), (_, is_full_store) in first_access.items():
        if not is_full_store:
            use_bits[bb_id].add(vid)

    return node_to_rec, memcpy_transfers, def_bits, use_bits


def _compute_live_in(
    fn: LIRFunction,
    def_bits: dict[int, set[int]],
    use_bits: dict[int, set[int]],
) -> dict[int, set[int]]:
    """Backward liveness dataflow mirroring 0x1d67158..0x1d67874."""
    live_in: dict[int, set[int]] = {b.bb_id: set(use_bits.get(b.bb_id, set())) for b in fn.blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(fn.blocks):
            out_s: set[int] = set()
            for sid in b.succs:
                out_s |= live_in.get(sid, set())
            new_in = use_bits.get(b.bb_id, set()) | (out_s - def_bits.get(b.bb_id, set()))
            if new_in != live_in[b.bb_id]:
                live_in[b.bb_id] = new_in
                changed = True
    return live_in


def _sweep_dead_pure_nodes(fn: LIRFunction, protected_uids: Optional[set[int]] = None) -> bool:
    """Mirror `cmpbep_node_free_unused` / dead pure node cleanup after mem2reg."""
    changed = False
    if fn.sweep_st2():
        changed = True
    prot = set(protected_uids or ())
    uc0 = fn.use_counts()
    for b in fn.blocks:
        if len(b.succs) == 2:
            for n in reversed(b.nodes):
                if n.st != 2 and n.op != "CONST" and n.ty in ("b8", "b16", "b32", "i1") and uc0.get(n.uid, 0) == 0:
                    prot.add(n.uid)
                    break
    _MEM2REG_SWEEP_OPS = DCE_PURE_OPS | {"ICMP", "FCMP", "op_126", "op_127", "op_166"}
    while True:
        uc = fn.use_counts()
        dead = [
            n.uid
            for b in fn.blocks
            for n in b.nodes
            if n.op in _MEM2REG_SWEEP_OPS and uc.get(n.uid, 0) == 0 and n.uid not in prot
        ]
        if not dead:
            break
        dead_set = set(dead)
        for _b in fn.blocks:
            _b.nodes = [_n for _n in _b.nodes if _n.uid not in dead_set]
        changed = True
    return changed


def _emit_store_rewrite(
    fn: LIRFunction,
    ai: _AccessInterval,
    rec: _AccessRecord,
    val_uid: int,
    val_ty: str,
    out_nodes: list[LIRNode],
) -> int:
    """Mirror 0x1d67b10..0x1d680d8: rewrite partial or bitcast-type ST_BUF into SSA."""
    ai_ty = ai.ty or val_ty
    if val_ty == ai_ty:
        return val_uid

    p_ai = _parse_lir_type(ai_ty)
    p_val = _parse_lir_type(val_ty)
    if p_ai is None or p_val is None:
        return val_uid

    ai_vec, ai_base, ai_bits = p_ai
    _, val_base, val_bits = p_val
    elem_bytes = max(1, ai_bits // 8)
    n_lanes = max(1, rec.size // elem_bytes)
    cur_uid = val_uid

    # Emit BITCAST if element width or base kind differs
    if val_bits != ai_bits or val_base != ai_base:
        cast_ty = _format_lir_type(n_lanes, ai_base, ai_bits)
        bc = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty=cast_ty, args=[cur_uid])
        out_nodes.append(bc)
        cur_uid = bc.uid

    # Emit EXTRACT_0 (swizzle) + op_66 (vector combine) when writing a sub-vector
    if n_lanes != ai_vec:
        lane_off = (rec.off - ai.lo) // elem_bytes
        swz_lanes = [-1] * ai_vec
        cmask = [1] * ai_vec
        for k in range(n_lanes):
            if 0 <= lane_off + k < ai_vec:
                swz_lanes[lane_off + k] = k
                cmask[lane_off + k] = 0
        swz = LIRNode(
            uid=fn.alloc_uid(),
            op="EXTRACT_0",
            ty=ai_ty,
            args=[cur_uid],
            swizzle=swz_lanes,
        )
        out_nodes.append(swz)
        prev_uid = ai.val_stack[-1]
        comb = LIRNode(
            uid=fn.alloc_uid(),
            op="op_66",
            ty=ai_ty,
            args=[swz.uid, prev_uid],
            combine_mask=cmask,
        )
        out_nodes.append(comb)
        return comb.uid

    return cur_uid


def _emit_load_rewrite(
    fn: LIRFunction,
    ai: _AccessInterval,
    rec: _AccessRecord,
    ld_ty: str,
    out_nodes: list[LIRNode],
) -> int:
    """Mirror 0x1d67d94..0x1d6824c: rewrite partial or bitcast-type LD_BUF into SSA."""
    cur_uid = ai.val_stack[-1]
    ai_ty = ai.ty or ld_ty
    if ai_ty == ld_ty:
        return cur_uid

    p_ai = _parse_lir_type(ai_ty)
    p_ld = _parse_lir_type(ld_ty)
    if p_ai is None or p_ld is None:
        return cur_uid

    ai_vec, ai_base, ai_bits = p_ai
    elem_bytes = max(1, ai_bits // 8)
    n_lanes = max(1, rec.size // elem_bytes)
    res_ty = ai_ty

    if n_lanes != ai_vec:
        lane_off = (rec.off - ai.lo) // elem_bytes
        res_ty = _format_lir_type(n_lanes, ai_base, ai_bits)
        swz_lanes = [lane_off + k for k in range(n_lanes)]
        swz = LIRNode(
            uid=fn.alloc_uid(),
            op="EXTRACT_0",
            ty=res_ty,
            args=[cur_uid],
            swizzle=swz_lanes,
        )
        out_nodes.append(swz)
        cur_uid = swz.uid

    if res_ty != ld_ty:
        bc = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty=ld_ty, args=[cur_uid])
        out_nodes.append(bc)
        cur_uid = bc.uid

    return cur_uid


def run_mem2reg_function(fn: LIRFunction) -> bool:
    """Execute upstream interval-based pruned-SSA mem2reg on a single LIRFunction."""
    changed = False
    if fn.sweep_st2():
        changed = True

    entry_bb = fn.entry_block()
    if entry_bb is None:
        return changed

    # Build O(N) node map and reverse use list
    nmap: dict[int, tuple[LIRBlock, LIRNode]] = {}
    uses_by_uid: dict[int, list[tuple[LIRBlock, LIRNode, int]]] = {}
    for b in fn.blocks:
        for n in b.nodes:
            nmap[n.uid] = (b, n)
            for idx, arg_u in enumerate(n.args):
                uses_by_uid.setdefault(arg_u, []).append((b, n, idx))
    # Upstream mem2reg (0x1d658f0) only frees operands whose use count drops to
    # 0 via cmpbep_node_remove; pre-existing dead nodes are never swept.
    pre_dead_uids = {uid for uid in nmap if uid not in uses_by_uid}

    infos, memcpy_edges = _create_access_intervals(fn, uses_by_uid, nmap)
    if memcpy_edges and _lower_memcpy_edges(fn, infos, memcpy_edges):
        changed = True
        nmap = {}
        uses_by_uid = {}
        for b in fn.blocks:
            for n in b.nodes:
                nmap[n.uid] = (b, n)
                for idx, arg_u in enumerate(n.args):
                    uses_by_uid.setdefault(arg_u, []).append((b, n, idx))
        memcpy_edges = {}
    promotable_infos = [inf for inf in infos if inf.promotable]
    if not promotable_infos:
        if changed and _sweep_dead_pure_nodes(fn, protected_uids=pre_dead_uids):
            changed = True
        return changed

    # Remove dead promotable allocas with zero accesses right away
    active_infos: list[_AllocaInfo] = []
    dead_slot_uids: set[int] = set()
    for inf in promotable_infos:
        if not inf.intervals:
            dead_slot_uids.add(inf.slot_uid)
            dead_slot_uids |= inf.gep_uids
            changed = True
        else:
            active_infos.append(inf)

    if not active_infos:
        if dead_slot_uids:
            for b in fn.blocks:
                b.nodes = [n for n in b.nodes if n.uid not in dead_slot_uids]
        if _sweep_dead_pure_nodes(fn, protected_uids=pre_dead_uids):
            changed = True
        return changed

    # Compute dominance information and pruned-SSA liveness
    dinfo = compute_dominance_information(fn)
    pm = fn.preds_map()
    node_to_rec, memcpy_transfers, def_bits, use_bits = _fill_m2r_info(fn, active_infos, uses_by_uid, nmap, memcpy_edges)
    live_in = _compute_live_in(fn, def_bits, use_bits)

    # Insert pruned PHIs at iterated dominance frontiers and initial UNDEF in entry_bb
    phis_by_bb: dict[int, list[tuple[_AccessInterval, LIRNode]]] = {}
    created_undef_uids: set[int] = set()
    for inf in active_infos:
        dead_slot_uids.add(inf.slot_uid)
        dead_slot_uids |= inf.gep_uids
        for iv in inf.intervals:
            ai_ty = iv.ty or "i32"
            phi_inserted: set[int] = set()
            worklist = [sb.bb_id for sb, _ in iv.stores]
            while worklist:
                curr_bid = worklist.pop()
                for y_bid in dinfo.df.get(curr_bid, set()):
                    if y_bid in phi_inserted:
                        continue
                    if iv.var_id not in live_in.get(y_bid, set()):
                        continue
                    y_bb = fn.block_by_id(y_bid)
                    if y_bb is None:
                        continue
                    phi_inserted.add(y_bid)
                    phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=ai_ty, args=[], phi_preds=[])
                    y_bb.nodes.insert(0, phi)
                    phis_by_bb.setdefault(y_bid, []).append((iv, phi))
                    worklist.append(y_bid)

            undef_n = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty=ai_ty)
            entry_bb.nodes.append(undef_n)
            created_undef_uids.add(undef_n.uid)
            iv.val_stack.append(undef_n.uid)

    # Record 2-successor block branch conditions before renaming (implicit use in LIR)
    branch_cond_uids: list[int] = [
        b.nodes[-1].uid for b in fn.blocks if len(b.succs) == 2 and b.nodes
    ]

    # Dominator-tree DFS renaming (0x1d67a00..0x1d683dc)
    replacements: dict[int, int] = {}

    def _resolve(uid: int) -> int:
        while uid in replacements:
            uid = replacements[uid]
        return uid

    def _rename_bb(bid: int) -> None:
        bb = fn.block_by_id(bid)
        if bb is None:
            return
        pushed: list[_AccessInterval] = []
        for iv, phi in phis_by_bb.get(bid, []):
            iv.val_stack.append(phi.uid)
            pushed.append(iv)

        new_nodes: list[LIRNode] = []
        appended_nodes: list[LIRNode] = []
        appended_by_uid: dict[int, LIRNode] = {}

        def _hoist_from_appended(uids: list[int]) -> None:
            """Mirror `list_move_up_before` (0x1d9dae0): pull same-block deferred defs before use."""
            needed: set[int] = set()
            stack = [u for u in uids if u in appended_by_uid]
            while stack:
                u = stack.pop()
                if u in needed:
                    continue
                needed.add(u)
                node_a = appended_by_uid[u]
                for a in node_a.args:
                    if a in appended_by_uid and a not in needed:
                        stack.append(a)
            if not needed:
                return
            rem: list[LIRNode] = []
            for an in appended_nodes:
                if an.uid in needed:
                    new_nodes.append(an)
                    appended_by_uid.pop(an.uid, None)
                else:
                    rem.append(an)
            appended_nodes[:] = rem

        for n in bb.nodes:
            if n.uid in dead_slot_uids:
                continue
            if n.op != "PHI":
                n.args = [_resolve(a) for a in n.args]
            if n.uid in memcpy_transfers:
                for siv, div, s_off, d_off, sz in memcpy_transfers[n.uid]:
                    if appended_by_uid:
                        _hoist_from_appended([siv.val_stack[-1]])
                    src_ty = siv.ty or "b32"
                    ld_rec = _AccessRecord(ai=siv, off=s_off, size=sz, is_store=False)
                    # Determine element type of the transferred slice
                    s_parsed = _parse_lir_type(src_ty)
                    if s_parsed and sz < siv.byte_size:
                        eb = max(1, s_parsed[2] // 8)
                        slice_ty = _format_lir_type(max(1, sz // eb), s_parsed[1], s_parsed[2])
                    else:
                        slice_ty = src_ty
                    val_u = _emit_load_rewrite(fn, siv, ld_rec, slice_ty, new_nodes)
                    st_rec = _AccessRecord(ai=div, off=d_off, size=sz, is_store=True)
                    before_len = len(appended_nodes)
                    new_val_u = _emit_store_rewrite(fn, div, st_rec, val_u, slice_ty, appended_nodes)
                    for an in appended_nodes[before_len:]:
                        appended_by_uid[an.uid] = an
                    div.val_stack.append(new_val_u)
                    pushed.append(div)
                continue
            rec = node_to_rec.get(n.uid)
            if rec is None:
                if n.args and appended_by_uid:
                    _hoist_from_appended(n.args)
                new_nodes.append(n)
                continue
            if rec.is_store:
                val_u = n.args[1]
                val_info = nmap.get(val_u)
                val_ty = val_info[1].ty if val_info else (n.ty or rec.ai.ty)
                before_len = len(appended_nodes)
                new_val_u = _emit_store_rewrite(fn, rec.ai, rec, val_u, val_ty, appended_nodes)
                for an in appended_nodes[before_len:]:
                    appended_by_uid[an.uid] = an
                rec.ai.val_stack.append(new_val_u)
                pushed.append(rec.ai)
            else:
                if appended_by_uid:
                    _hoist_from_appended([rec.ai.val_stack[-1]])
                loaded_u = _emit_load_rewrite(fn, rec.ai, rec, n.ty, new_nodes)
                replacements[n.uid] = loaded_u
        bb.nodes = new_nodes + appended_nodes

        for sid in bb.succs:
            succ_phis = phis_by_bb.get(sid)
            if not succ_phis:
                continue
            for iv, phi in succ_phis:
                phi.args.append(iv.val_stack[-1])
                if phi.phi_preds is not None:
                    phi.phi_preds.append(bid)

        for child_bid in sorted(dinfo.dom_children.get(bid, [])):
            _rename_bb(child_bid)

        for iv in pushed:
            iv.val_stack.pop()

    _rename_bb(entry_bb.bb_id)

    # Resolve any remaining deferred replacements (e.g. PHI operands or backedges)
    if replacements:
        for b in fn.blocks:
            if b.cond_uid is not None:
                b.cond_uid = _resolve(b.cond_uid)
            for n in b.nodes:
                if n.args:
                    n.args = [_resolve(a) if a != -1 else a for a in n.args]

    # Pad any unreachable predecessor slots with the interval's entry UNDEF
    for y_bid, bb_phis in phis_by_bb.items():
        npreds = len(pm.get(y_bid, []))
        for iv, phi in bb_phis:
            if len(phi.args) < npreds:
                undef_u = iv.val_stack[0]
                phi.args.extend([undef_u] * (npreds - len(phi.args)))

    protected_uids = {_resolve(u) for u in branch_cond_uids} | pre_dead_uids
    uc = fn.use_counts()
    dead_undefs = {u for u in created_undef_uids if uc.get(u, 0) == 0 and u not in protected_uids}
    if dead_undefs:
        entry_bb.nodes = [n for n in entry_bb.nodes if n.uid not in dead_undefs]
    _sweep_dead_pure_nodes(fn, protected_uids=protected_uids)
    return True


def p_mem2reg_upstream(mod, cfg: CompilerConfig) -> bool:
    """Module-level entry point for upstream interval-based pruned-SSA mem2reg."""
    changed = False
    for fn in mod.functions:
        if run_mem2reg_function(fn):
            changed = True
    return changed
