"""MaliIndexAllocation (slot_rva=0x02f73690, entry=0x24673c0) on Python LLVM-IR.

Parses `!symb.sinp` and `!symb.sout` attribute metadata nodes, allocates
concrete varying/attribute slot indices independently per namespace (honoring
fixed SPIR-V Locations when present on vertex inputs, and otherwise packing
larger multi-slot arrays first followed by single-slot entries in metadata
order, matching r54p3 `MaliIndexAllocationImpl::run` at `0x2467800`), replaces
every `@llvm.bifrost.get.attribute.index(metadata !M)` call with its allocated
`i32` slot immediate, and renumbers SSA registers cleanly.
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines, _replace_ssa_in_lines

_GET_ATTR_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*call\s+i32\s+@llvm\.bifrost\.get\.attribute\.index\(metadata\s+!(\d+)\)$"
)
_SYMB_MD_RE = re.compile(
    r'^!(\d+)\s*=\s*!\{!"(sinp|sout)",\s*i32\s+(\d+),\s*i32\s+(\d+)(?:,\s*i32\s+(\d+))?\}'
)


def _parse_symb_slots(
    ir_text: str,
) -> dict[str, dict[int, tuple[int, int, Optional[int]]]]:
    """Return {kind: {md_id: (slot_count, order_idx, fixed_loc)}} from metadata."""
    info: dict[str, dict[int, tuple[int, int, Optional[int]]]] = {"sinp": {}, "sout": {}}
    for line in ir_text.splitlines():
        m = _SYMB_MD_RE.match(line.strip())
        if m:
            md_id = int(m.group(1))
            kind = m.group(2)
            slots = int(m.group(3))
            order_idx = int(m.group(4))
            fixed_loc = int(m.group(5)) if m.group(5) is not None else None
            info[kind][md_id] = (slots, order_idx, fixed_loc)
    return info


def _allocate_namespace(
    entries: dict[int, tuple[int, int, Optional[int]]],
    used_mds: set[int],
    use_order: Optional[dict[int, int]] = None,
    reverse_single: bool = False,
) -> dict[int, int]:
    """Allocate slot indices for one symbol namespace (`sinp` or `sout`)."""
    slot_map: dict[int, int] = {}
    packed: list[int] = []
    for md_id in sorted(entries):
        if md_id not in used_mds:
            continue
        _, _, fixed_loc = entries[md_id]
        if fixed_loc is not None:
            slot_map[md_id] = fixed_loc
        else:
            packed.append(md_id)

    if reverse_single and use_order is not None:
        packed.sort(
            key=lambda mid: (
                -entries[mid][0],
                -use_order.get(mid, entries[mid][1]) if entries[mid][0] == 1 else entries[mid][1],
            )
        )
    else:
        packed.sort(key=lambda mid: (-entries[mid][0], entries[mid][1]))
    cur_slot = 0
    for md_id in packed:
        slot_map[md_id] = cur_slot
        cur_slot += entries[md_id][0]
    return slot_map


def run_mali_index_allocation(ir_text: str) -> tuple[str, bool]:
    """Allocate concrete attribute slot indices for `@llvm.bifrost.get.attribute.index`."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    attr_calls: list[tuple[int, str, int]] = []  # (line_idx, dst_reg, md_id)
    for idx, l in enumerate(lines):
        ma = _GET_ATTR_RE.match(l)
        if ma:
            attr_calls.append((idx, ma.group(1), int(ma.group(2))))

    if not attr_calls:
        return ir_text, False

    symb_info = _parse_symb_slots(ir_text)
    used_mds = {md for _, _, md in attr_calls}

    # Track first-use order of each attribute metadata ID in the IR
    use_order: dict[int, int] = {}
    reg_to_md = {dst: md for _, dst, md in attr_calls}
    use_seq = 0
    for l in lines:
        if "lea.attr" in l or "ld.attr" in l or "ld.uattr" in l or "ld.var" in l:
            for reg, md in reg_to_md.items():
                if md not in use_order and re.search(rf"{re.escape(reg)}(?!\d)", l):
                    use_order[md] = use_seq
                    use_seq += 1

    slot_map: dict[int, int] = {}
    slot_map.update(_allocate_namespace(symb_info["sinp"], used_mds))
    slot_map.update(_allocate_namespace(symb_info["sout"], used_mds, use_order=use_order, reverse_single=True))

    # Fallback for any metadata IDs not listed in sinp/sout
    unmapped = sorted(md for md in used_mds if md not in slot_map)
    cur_slot = 0
    for md_id in unmapped:
        slot_map[md_id] = cur_slot
        cur_slot += 1

    # Replace every attribute index SSA register with its allocated immediate and drop the call
    drop_indices = {idx for idx, _, _ in attr_calls}
    for _, dst_reg, md_id in attr_calls:
        lines = _replace_ssa_in_lines(lines, dst_reg, str(slot_map[md_id]))

    kept = [l for idx, l in enumerate(lines) if idx not in drop_indices]
    # Constant-fold `add i32 C1, C2` exposed by replacing attribute index calls with immediates
    add_const_re = re.compile(r"^\s*(%\d+)\s*=\s*add(?:\s+nuw)?(?:\s+nsw)?\s+i32\s+(-?\d+),\s*(-?\d+)$")
    changed_fold = True
    while changed_fold:
        changed_fold = False
        next_kept: list[str] = []
        folds: list[tuple[str, str]] = []
        for l in kept:
            ma = add_const_re.match(l)
            if ma:
                val = (int(ma.group(2)) + int(ma.group(3))) & 0xFFFFFFFF
                if val >= 0x80000000:
                    val -= 0x100000000
                folds.append((ma.group(1), str(val)))
                changed_fold = True
            else:
                next_kept.append(l)
        for reg, val_s in folds:
            next_kept = _replace_ssa_in_lines(next_kept, reg, val_s)
        kept = next_kept
    renumbered = _renumber_function_lines(kept)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
