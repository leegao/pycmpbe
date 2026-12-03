"""MaliIndexAllocation (slot_rva=0x02f73690, entry=0x24673c0) on Python LLVM-IR.

Parses `!symb.sinp` attribute metadata nodes, allocates concrete varying/attribute
slot indices (placing larger multi-slot arrays first, then single-slot inputs in
metadata order, matching r54p3 `MaliIndexAllocation`), replaces every
`@llvm.bifrost.get.attribute.index(metadata !M)` call with its allocated `i32`
slot immediate, and renumbers SSA registers cleanly.
"""
from __future__ import annotations

import re

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines, _replace_ssa_in_lines

_GET_ATTR_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*call\s+i32\s+@llvm\.bifrost\.get\.attribute\.index\(metadata\s+!(\d+)\)$"
)
_SINP_MD_RE = re.compile(
    r"^!(\d+)\s*=\s*!\{!\"sinp\",\s*i32\s+(\d+),\s*i32\s+(\d+)\}"
)


def _parse_sinp_slots(ir_text: str) -> dict[int, tuple[int, int]]:
    """Return {md_id: (slot_count, order_idx)} from module metadata footer."""
    info: dict[int, tuple[int, int]] = {}
    for line in ir_text.splitlines():
        m = _SINP_MD_RE.match(line.strip())
        if m:
            info[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    return info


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

    sinp_info = _parse_sinp_slots(ir_text)
    unique_mds = sorted({md for _, _, md in attr_calls})

    # Sort by descending slot count (arrays first), then ascending metadata ID / order
    def _sort_key(md_id: int) -> tuple[int, int]:
        slots, order_idx = sinp_info.get(md_id, (1, md_id))
        return (-slots, order_idx)

    slot_map: dict[int, int] = {}
    cur_slot = 0
    for md_id in sorted(unique_mds, key=_sort_key):
        slot_map[md_id] = cur_slot
        slots, _ = sinp_info.get(md_id, (1, md_id))
        cur_slot += slots

    # Replace every attribute index SSA register with its allocated immediate and drop the call
    drop_indices = {idx for idx, _, _ in attr_calls}
    for _, dst_reg, md_id in attr_calls:
        lines = _replace_ssa_in_lines(lines, dst_reg, str(slot_map[md_id]))

    kept = [l for idx, l in enumerate(lines) if idx not in drop_indices]
    renumbered = _renumber_function_lines(kept)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
