"""MaliIndexAllocation (slot_rva=0x02f73690, entry=0x24673c0) on Python LLVM-IR.

Parses `!symb.sinp` and `!symb.sout` attribute metadata nodes, allocates
concrete varying/attribute slot indices independently per namespace (honoring
fixed SPIR-V Locations when present on vertex inputs, and otherwise packing
outputs by upstream `MaliIndexAllocationImpl::run` (`0x2467800` / `0x24685d4`)
bucket priority: multi-slot arrays first, then regular user varyings in
ascending metadata order, followed by position `addrspace(10)`, primitive/clip
`addrspace(11)`, point-size scalar `addrspace(9)`, and the IDVS position-copy
`addrspace(9)`), replaces every `@llvm.bifrost.get.attribute.index(metadata !M)`
call with its allocated `i32` slot immediate, and renumbers SSA registers cleanly.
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
_LEA_ATTR_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*call\s+<3 x i32>\s+@llvm\.bifrost\.lea\.attr\.(\w+)\([^,]+,\s*[^,]+,\s*i32\s+(%\d+),"
)
_INTTOPTR_AS_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*inttoptr\s+i64\s+%\d+\s+to\s+(.*?)\s+addrspace\((\d+)\)\*$"
)


_YAML_SYMB_RE = re.compile(
    r'^!(\d+)\s*=\s*!\{!!\*"---\n(.*?)\n\.\.\.\n"\}',
    re.M | re.S,
)
_SYMB_LIST_RE = re.compile(r"^!symb\.(sinp|sout)\s*=\s*!\{([^}]*)\}", re.M)


def _parse_symb_slots(
    ir_text: str,
) -> dict[str, dict[int, tuple[int, int, Optional[int]]]]:
    """Return {kind: {md_id: (slot_count, order_idx, fixed_loc)}} from metadata.

    Supports both pycmpbe compact metadata (`!2 = !{!"sinp", i32 1, i32 0[, i32 loc]}`)
    and native oracle YAML metadata (`!2 = !{!!*"---\n296: <slot>\n...\n  370: <slots>\n..."}`).
    """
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
    if not info["sinp"] and not info["sout"] and '!!*"---' in ir_text:
        md_to_kind_ord: dict[int, tuple[str, int]] = {}
        for lm in _SYMB_LIST_RE.finditer(ir_text):
            kind = lm.group(1)
            for ord_i, ref in enumerate(re.findall(r"!(\d+)", lm.group(2))):
                md_to_kind_ord[int(ref)] = (kind, ord_i)
        for ym in _YAML_SYMB_RE.finditer(ir_text):
            mid = int(ym.group(1))
            if mid not in md_to_kind_ord:
                continue
            kind, ord_i = md_to_kind_ord[mid]
            body = ym.group(2)
            m_loc = re.search(r"^296:\s+(\d+)", body, re.M)
            m_slots = re.search(r"^\s+370:\s+(\d+)", body, re.M)
            slots = int(m_slots.group(1)) if m_slots else 1
            loc_val = int(m_loc.group(1)) if m_loc else 65535
            fixed_loc = loc_val if loc_val < 65535 else None
            info[kind][mid] = (slots, ord_i, fixed_loc)
    return info


def _classify_sout_buckets(
    lines: list[str],
    reg_to_md: dict[str, int],
    sout_entries: dict[int, tuple[int, int, Optional[int]]],
) -> dict[int, int]:
    """Classify `!symb.sout` metadata IDs into upstream `MaliIndexAllocationImpl` buckets.

    Upstream `MaliIndexAllocationImpl::run` (`0x24685d4..0x2468674`) assigns
    each output symbol a bucket key before slot allocation:
      - Bucket 0: Multi-slot arrays (`slots > 1`), sorted by `(-slots, order_idx)`
      - Bucket 1: Regular user varyings (`addrspace(9)`), ascending `order_idx`
      - Bucket 2: `BuiltIn Position` (`addrspace(10)`)
      - Bucket 3: Vertex primitive/header output (`addrspace(11)`)
      - Bucket 4: `BuiltIn PointSize` (scalar `half`/`float addrspace(9)` emitted
                  with the `addrspace(10)`/`addrspace(11)` builtin group)
      - Bucket 5: IDVS position-copy varying (`addrspace(9)` paired with `addrspace(10)`)
    """
    md_addrspace: dict[int, int] = {}
    md_elem_ty: dict[int, str] = {}
    md_lea_kind: dict[int, str] = {}

    for i, l in enumerate(lines):
        ml = _LEA_ATTR_RE.match(l)
        if not ml:
            continue
        lea_kind = ml.group(2)
        idx_reg = ml.group(3)
        md_id = reg_to_md.get(idx_reg)
        if md_id is None or md_id not in sout_entries:
            continue
        md_lea_kind[md_id] = lea_kind
        # Look ahead a few lines for the paired `inttoptr ... to <ty> addrspace(<as>)*`
        for j in range(i + 1, min(i + 10, len(lines))):
            mp = _INTTOPTR_AS_RE.match(lines[j])
            if mp:
                md_elem_ty[md_id] = mp.group(2).strip()
                md_addrspace[md_id] = int(mp.group(3))
                break

    pos_mds = {mid for mid, as_id in md_addrspace.items() if as_id == 10}
    has_as11 = any(as_id == 11 for as_id in md_addrspace.values())
    idvs_copy_mds: set[int] = set()
    for pmid in pos_mds:
        if (pmid + 1) in sout_entries and md_addrspace.get(pmid + 1) == 9:
            idvs_copy_mds.add(pmid + 1)

    buckets: dict[int, int] = {}
    for mid, (slots, _, _) in sout_entries.items():
        if slots > 1:
            buckets[mid] = 0
            continue
        as_id = md_addrspace.get(mid, 9)
        ty = md_elem_ty.get(mid, "")
        lea_kind = md_lea_kind.get(mid, "")
        if as_id == 10:
            buckets[mid] = 2
        elif as_id == 11:
            buckets[mid] = 3
        elif mid in idvs_copy_mds:
            buckets[mid] = 5
        elif as_id == 9 and (
            lea_kind == "f16"
            or (has_as11 and pos_mds and mid > max(pos_mds) + 1 and ty in ("half", "float"))
        ):
            buckets[mid] = 4
        else:
            buckets[mid] = 1
    return buckets


def _allocate_namespace(
    entries: dict[int, tuple[int, int, Optional[int]]],
    used_mds: set[int],
    buckets: Optional[dict[int, int]] = None,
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

    if buckets is not None:
        packed.sort(
            key=lambda mid: (
                buckets.get(mid, 1),
                -entries[mid][0],
                entries[mid][1],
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
    reg_to_md = {dst: md for _, dst, md in attr_calls}
    sout_buckets = _classify_sout_buckets(lines, reg_to_md, symb_info["sout"])

    slot_map: dict[int, int] = {}
    slot_map.update(_allocate_namespace(symb_info["sinp"], used_mds))
    slot_map.update(_allocate_namespace(symb_info["sout"], used_mds, buckets=sout_buckets))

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
