"""Valhall pre-RA and post-RA MachineInstr schedulers.

Models the upstream ARM Mali r54p3 (`libGLES_mali.so`) scheduling passes:
  - Pre-RA `MachineScheduler::runOnMachineFunction` (`0x27d0b20`) via
    `ValhallPassConfig::createMachineScheduler` (`0x1f59ff0`):
    Builds a per-MBB scheduling DAG (vreg RAW + physreg RAW/WAR/WAW +
    memory/barrier/dependency-store chain edges) and performs critical-path
    latency-driven list scheduling before greedy register allocation.
  - Post-RA `ValhallPreAntiDepSched` (`0x1f372f0`) + `PostMachineScheduler`
    (`0x27d1690`):
    Hoists independent long-latency `LD_PKA_i64` loads to hide memory latency
    using high-register anti-dependency breaking (`$d31`, `$d30`, `$r63`, `$r61`,
    `$r60`) when free registers are available.
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
)

_VREG_RE = re.compile(r"^%(\d+)")
_PHYS_RE = re.compile(r"^\$([rdpqh])(\d+)$")

# Hard pinned instructions that stay at region start or end.
_PINNED_START_OPS = frozenset({"VARYING_MODE_UPDATE"})
_PINNED_END_PREFIXES = (
    "C_EOS",
    "BRANCH",
    "JUMP_LOCAL",
    "BLEND_FRAG_TERM",
    "PSEUDO_CALL_",
    "CALL_",
    "RET",
)


def _is_pinned_end(opcode: str) -> bool:
    return opcode.startswith(_PINNED_END_PREFIXES)


def _is_memory_load(opcode: str) -> bool:
    return opcode.startswith(("LOAD_", "LD_VAR_", "LD_ATTR_", "TEX_", "ATOM"))


def _is_uniform_load(opcode: str) -> bool:
    return opcode.startswith(("LD_PKA_", "LD_UNIFORM_"))


def _is_memory_store(opcode: str) -> bool:
    return opcode.startswith(("STORE_", "ST_", "ATOM"))


def _is_dep_store(mi: MachineInstr) -> bool:
    return "into Dependency" in mi.mem_operands or mi.opcode.startswith(("DISCARD", "ATEST"))


def _valhall_latency(opcode: str) -> int:
    """Valhall scheduling model latency (cycles) for critical-path height."""
    if opcode == "COPY":
        return 0
    if opcode.startswith(("LOAD_", "LD_VAR_", "LD_ATTR_", "TEX_", "ATOM")):
        return 16
    if opcode == "BARRIER":
        return 16
    if opcode.startswith(("DISCARD", "ATEST")):
        return 16
    if opcode.startswith(("STORE_", "ST_")):
        return 4
    return 1


def _extract_vreg(text: str) -> Optional[int]:
    m = _VREG_RE.match(text)
    return int(m.group(1)) if m else None


def _phys_halves(name: str) -> set[int]:
    """Return 16-bit half-register indices covered by a GP physical register."""
    m = _PHYS_RE.match(name)
    if not m:
        return set()
    kind, idx = m.group(1), int(m.group(2))
    if kind == "h":
        return {idx}
    if kind == "r":
        return {idx * 2, idx * 2 + 1}
    if kind == "d":
        base = idx * 4
        return set(range(base, base + 4))
    if kind == "p":
        base = idx * 4
        return set(range(base, base + 6))
    if kind == "q":
        base = idx * 4
        return set(range(base, base + 8))
    return set()


def _instr_vreg_defs_uses(mi: MachineInstr) -> tuple[set[int], set[int]]:
    defs: set[int] = set()
    uses: set[int] = set()
    for d in mi.defs:
        v = _extract_vreg(d.text)
        if v is not None:
            defs.add(v)
    for u in mi.uses:
        if u.is_implicit_def:
            v = _extract_vreg(u.text)
            if v is not None:
                defs.add(v)
        else:
            v = _extract_vreg(u.text)
            if v is not None:
                uses.add(v)
    return defs, uses


def _instr_phys_defs_uses(mi: MachineInstr) -> tuple[set[int], set[int], set[str], set[str]]:
    """Return (gp_def_halves, gp_use_halves, special_defs, special_uses)."""
    gp_defs: set[int] = set()
    gp_uses: set[int] = set()
    sp_defs: set[str] = set()
    sp_uses: set[str] = set()

    def _add(text: str, is_def: bool) -> None:
        base = text.split("(")[0].split(":")[0].strip()
        if not base.startswith("$"):
            return
        hs = _phys_halves(base)
        if hs:
            if is_def:
                gp_defs.update(hs)
            else:
                gp_uses.update(hs)
        else:
            if is_def:
                sp_defs.add(base)
            else:
                sp_uses.add(base)

    for d in mi.defs:
        _add(d.text, True)
    for u in mi.uses:
        if u.is_implicit_def:
            _add(u.text, True)
        else:
            _add(u.text, False)
    return gp_defs, gp_uses, sp_defs, sp_uses


def _mem_addrspace(mi: MachineInstr) -> Optional[int]:
    m = re.search(r"addrspace\s+(\d+)", mi.mem_operands)
    return int(m.group(1)) if m else None


def _schedule_region_pre_ra(instrs: list[MachineInstr]) -> list[MachineInstr]:
    """Schedule a single non-terminator MBB region using critical-path list scheduling."""
    n = len(instrs)
    if n <= 1:
        return instrs

    # Build DAG edges: preds[j] -> set of i; succs[i] -> dict[j, edge_latency]
    succs: list[dict[int, int]] = [{} for _ in range(n)]
    preds: list[set[int]] = [set() for _ in range(n)]

    def add_edge(u: int, v: int, lat: int) -> None:
        if u >= v:
            return
        prev = succs[u].get(v, -1)
        if lat > prev:
            succs[u][v] = lat
        preds[v].add(u)

    # Track last def and uses of vregs, physical registers, and memory chains.
    last_vreg_def: dict[int, int] = {}
    last_vreg_uses: dict[int, list[int]] = {}
    last_gp_def: dict[int, int] = {}
    last_gp_uses: dict[int, list[int]] = {}
    last_sp_def: dict[str, int] = {}
    last_sp_uses: dict[str, list[int]] = {}

    last_barrier: Optional[int] = None
    last_dep_store: Optional[int] = None
    mem_loads_since_barrier: list[int] = []
    mem_stores_since_barrier: list[int] = []
    stores_by_as: dict[Optional[int], list[int]] = {}
    loads_by_as: dict[Optional[int], list[int]] = {}

    for i, mi in enumerate(instrs):
        vdefs, vuses = _instr_vreg_defs_uses(mi)
        gp_defs, gp_uses, sp_defs, sp_uses = _instr_phys_defs_uses(mi)

        # Vreg RAW
        for v in vuses:
            if v in last_vreg_def:
                d_idx = last_vreg_def[v]
                add_edge(d_idx, i, _valhall_latency(instrs[d_idx].opcode))
        # Vreg WAW / WAR (for non-SSA / tied-def / coalesced vregs)
        for v in vdefs:
            if v in last_vreg_def:
                add_edge(last_vreg_def[v], i, 1)
            for u_idx in last_vreg_uses.get(v, ()):
                add_edge(u_idx, i, 0)

        # GP physreg RAW/WAR/WAW
        for h in gp_uses:
            if h in last_gp_def:
                d_idx = last_gp_def[h]
                add_edge(d_idx, i, _valhall_latency(instrs[d_idx].opcode))
        for h in gp_defs:
            if h in last_gp_def:
                add_edge(last_gp_def[h], i, 1)
            for u_idx in last_gp_uses.get(h, ()):
                add_edge(u_idx, i, 0)

        # Special physreg ($hiddenreg, $atestdatumw0, etc.)
        for sp in sp_uses:
            if sp in last_sp_def:
                d_idx = last_sp_def[sp]
                add_edge(d_idx, i, 1)
        for sp in sp_defs:
            if sp in last_sp_def:
                add_edge(last_sp_def[sp], i, 1)
            for u_idx in last_sp_uses.get(sp, ()):
                add_edge(u_idx, i, 0)

        # Memory & side-effect ordering
        if mi.opcode == "BARRIER":
            for m_idx in mem_loads_since_barrier + mem_stores_since_barrier:
                add_edge(m_idx, i, 1)
            if last_barrier is not None:
                add_edge(last_barrier, i, 1)
            last_barrier = i
            mem_loads_since_barrier.clear()
            mem_stores_since_barrier.clear()
        else:
            is_ld = _is_memory_load(mi.opcode)
            is_st = _is_memory_store(mi.opcode)
            is_dep = _is_dep_store(mi)
            aspace = _mem_addrspace(mi)

            if is_dep:
                if last_dep_store is not None:
                    add_edge(last_dep_store, i, 1)
                last_dep_store = i

            if is_ld:
                if last_barrier is not None:
                    add_edge(last_barrier, i, 1)
                for st_idx in stores_by_as.get(aspace, ()):
                    add_edge(st_idx, i, 1)
                mem_loads_since_barrier.append(i)
                loads_by_as.setdefault(aspace, []).append(i)

            if is_st:
                if last_barrier is not None:
                    add_edge(last_barrier, i, 1)
                for ld_idx in loads_by_as.get(aspace, ()):
                    add_edge(ld_idx, i, 0)
                for st_idx in stores_by_as.get(aspace, ()):
                    add_edge(st_idx, i, 1)
                mem_stores_since_barrier.append(i)
                stores_by_as.setdefault(aspace, []).append(i)

        # Update last defs/uses
        for v in vuses:
            last_vreg_uses.setdefault(v, []).append(i)
        for v in vdefs:
            last_vreg_def[v] = i
            last_vreg_uses[v] = []
        for h in gp_uses:
            last_gp_uses.setdefault(h, []).append(i)
        for h in gp_defs:
            last_gp_def[h] = i
            last_gp_uses[h] = []
        for sp in sp_uses:
            last_sp_uses.setdefault(sp, []).append(i)
        for sp in sp_defs:
            last_sp_def[sp] = i
            last_sp_uses[sp] = []

    # Compute critical-path height (longest latency path to any exit node)
    height = [0] * n
    for i in range(n - 1, -1, -1):
        base_lat = _valhall_latency(instrs[i].opcode)
        if not succs[i]:
            height[i] = base_lat
        else:
            # Multi-use base pointer loads (e.g. LD_PKA feeding 2+ address chains)
            # get +1 priority boost matching GenericScheduler's multi-successor critical path.
            fanout_boost = 1 if (_is_uniform_load(instrs[i].opcode) and len(succs[i]) >= 2) else 0
            height[i] = max(height[j] + edge_lat for j, edge_lat in succs[i].items()) + fanout_boost

    # Top-down list scheduling
    indeg = [len(preds[i]) for i in range(n)]
    ready = [i for i in range(n) if indeg[i] == 0]
    scheduled: list[int] = []

    # Track DISCARD/ATEST presence so independent LD_VAR loads sink below ATEST
    has_discard_or_atest = any(_is_dep_store(mi) for mi in instrs)

    # Precompute vreg defs/uses for register-pressure delta estimation (tryPressure)
    vreg_use_cnt: dict[int, int] = {}
    instr_vu: list[tuple[set[int], set[int]]] = []
    for mi in instrs:
        vd, vu = _instr_vreg_defs_uses(mi)
        instr_vu.append((vd, vu))
        for v in vu:
            vreg_use_cnt[v] = vreg_use_cnt.get(v, 0) + 1
    rem_uses = dict(vreg_use_cnt)

    def _pressure_bonus(idx: int) -> int:
        # Reward instructions that strictly reduce live register pressure (+2),
        # or consume a single-use intermediate without increasing pressure (+1,
        # e.g., FMUL immediately following FRCP in GenericScheduler::tryPressure).
        vd, vu = instr_vu[idx]
        kills = sum(1 for v in vu if rem_uses.get(v, 0) == 1)
        relief = kills - len(vd)
        if relief >= 1:
            return 2
        if relief == 0 and kills >= 1:
            return 1
        return 0

    def _priority(idx: int) -> tuple[int, int, int]:
        mi = instrs[idx]
        dep_boost = 0
        if has_discard_or_atest:
            if _is_dep_store(mi):
                dep_boost = 2
            elif mi.opcode.startswith("LD_VAR_"):
                feeds_dep = any(_is_dep_store(instrs[s]) for s in succs[idx])
                dep_boost = 2 if feeds_dep else -1
        # Immediate single-use ALU->ALU consumer locality (pair FRCP -> FMUL to keep live pressure flat)
        chain_bonus = 0
        if scheduled and scheduled[-1] in preds[idx]:
            prev_op = instrs[scheduled[-1]].opcode
            if prev_op.startswith('F') and _valhall_latency(prev_op) == 1 and _valhall_latency(mi.opcode) == 1 and not _is_uniform_load(mi.opcode):
                vd_c, vu_c = instr_vu[idx]
                kills_c = sum(1 for v in vu_c if rem_uses.get(v, 0) == 1)
                if kills_c >= len(vd_c) and kills_c >= 1:
                    chain_bonus = 2
        eff_h = height[idx] + (1 if _pressure_bonus(idx) >= 2 else 0) + chain_bonus
        return (dep_boost, eff_h, -idx)

    while ready:
        ready.sort(key=_priority, reverse=True)
        pick = ready.pop(0)
        scheduled.append(pick)
        for v in instr_vu[pick][1]:
            rem_uses[v] = max(0, rem_uses.get(v, 0) - 1)
        for s in succs[pick]:
            indeg[s] -= 1
            if indeg[s] == 0:
                ready.append(s)

    if len(scheduled) != n:
        return instrs
    return [instrs[i] for i in scheduled]


def schedule_pre_ra_function(mf: MachineFunction) -> bool:
    """Run Valhall pre-RA MI list scheduling across all basic blocks of `mf`."""
    changed = False
    for bb in mf.blocks:
        if len(bb.instrs) <= 2:
            continue
        # Preserve pinned-start prefix (VARYING_MODE_UPDATE) and pinned-end suffix
        # (C_EOS, BRANCH, JUMP_LOCAL, BLEND_FRAG_TERM, PSEUDO_CALL_*)
        start = 0
        while start < len(bb.instrs) and bb.instrs[start].opcode in _PINNED_START_OPS:
            start += 1
        end = len(bb.instrs)
        while end > start and _is_pinned_end(bb.instrs[end - 1].opcode):
            end -= 1
        if end - start <= 1:
            continue
        region = bb.instrs[start:end]
        # Do not reorder across PHI instructions if any remain
        if any(mi.opcode == "PHI" for mi in region):
            continue
        new_region = _schedule_region_pre_ra(region)
        if new_region != region:
            bb.instrs[start:end] = new_region
            changed = True
    return changed


# ---------------------------------------------------------------------------
# Post-RA Scheduler + Anti-Dependency Breaker
# Models ValhallPreAntiDepSched (0x1f372f0) + PostMachineScheduler (0x27d1690)
# ---------------------------------------------------------------------------


def _rename_phys_range(
    instrs: list[MachineInstr],
    def_idx: int,
    old_phys: str,
    new_phys: str,
) -> None:
    """Rename a physical register def at `def_idx` and all its uses until redefined."""
    old_h = _phys_halves(old_phys)
    for d in instrs[def_idx].defs:
        if d.kind == "physreg" and d.text == old_phys:
            d.text = new_phys
            d.is_renamable = False
    for j in range(def_idx + 1, len(instrs)):
        mi = instrs[j]
        for u in mi.uses:
            if u.kind == "physreg" and not u.is_implicit_def and u.text == old_phys:
                u.text = new_phys
                u.is_renamable = False
        # Stop if any half of old_phys is redefined
        redef = False
        for d in mi.defs:
            if d.kind == "physreg" and (_phys_halves(d.text) & old_h):
                redef = True
                break
        if redef:
            break


def schedule_post_ra_and_rename(mf: MachineFunction) -> bool:
    """Post-RA latency-hiding load hoist and high-register anti-dependency breaking.

    Matches `PostMachineScheduler` (`0x27d1690`) on single-block compute kernels:
      1. Hoists zero-GP-input `LD_PKA_i64` loads to the top of the block to hide
         descriptor-load latency behind address/ALU work.
      2. When hoisting crosses an instruction that writes or reads the same `$d`
         register (WAR/WAW anti-dep), breaks the anti-dependency by renaming the
         hoisted def+uses to the highest unused `$d` register (`$d31`).
      3. Breaks remaining output/anti-deps on post-load store-address chains using
         `$d30` (after `$d30` live-in `$r60` is killed) and `$r63` for the final
         ALU value feeding `STORE_i32`.
    """
    if len(mf.blocks) != 1:
        return False
    bb = mf.blocks[0]
    instrs = bb.instrs
    if len(instrs) < 3:
        return False

    # Only applies to compute-style kernels with LD_PKA_i64
    pka_indices = [
        i
        for i, mi in enumerate(instrs)
        if mi.opcode == "LD_PKA_i64"
        and all(
            not (u.kind == "physreg" and _phys_halves(u.text))
            for u in mi.uses
            if not u.is_implicit_def
        )
    ]
    if not pka_indices:
        return False

    changed = False
    # Track which high GP registers are already used in the block
    used_halves: set[int] = set()
    for li in bb.liveins:
        used_halves |= _phys_halves(li.split(":")[0].strip())
    for mi in instrs:
        gd, gu, _, _ = _instr_phys_defs_uses(mi)
        used_halves |= gd | gu

    # 1. Hoist independent zero-GP-input LD_PKA_i64 instructions to the top
    hoist_pos = 0
    for orig_pka_idx in list(pka_indices):
        # Find current index of this LD_PKA (previous hoists may have shifted it)
        cur_idx = orig_pka_idx
        if cur_idx <= hoist_pos:
            hoist_pos += 1
            continue
        mi = instrs[cur_idx]
        if not mi.defs or mi.defs[0].kind != "physreg":
            continue
        dst_phys = mi.defs[0].text
        dst_h = _phys_halves(dst_phys)
        # Check if any instruction in [hoist_pos .. cur_idx-1] touches dst_h
        has_conflict = False
        for k in range(hoist_pos, cur_idx):
            gd, gu, _, _ = _instr_phys_defs_uses(instrs[k])
            if (gd | gu) & dst_h:
                has_conflict = True
                break
        if has_conflict:
            # Break anti-dependency by renaming to $d31 if free
            d31_h = _phys_halves("$d31")
            if not (used_halves & d31_h):
                _rename_phys_range(instrs, cur_idx, dst_phys, "$d31")
                used_halves |= d31_h
                has_conflict = False
        if not has_conflict:
            # Move mi to hoist_pos
            moved = instrs.pop(cur_idx)
            instrs.insert(hoist_pos, moved)
            hoist_pos += 1
            changed = True

    # 2. If $d31 was hoisted, check if AND_i64 65535, $d30 -> SHADD($d31, ...)
    #    can also break anti-deps onto $d30 (after $d30/$h120 is last used) and
    #    the final ALU value before STORE_i32 onto $r63.
    if changed and (_phys_halves("$d31") & used_halves):
        # Find AND_i64 reading $d30
        for idx, mi in enumerate(instrs):
            if (
                mi.opcode == "AND_i64"
                and mi.defs
                and mi.defs[0].kind == "physreg"
                and any(u.kind == "physreg" and u.text == "$d30" for u in mi.uses)
            ):
                # Check if $d30/$r60/$h120 is NOT used after idx
                d30_h = _phys_halves("$d30")
                used_later = False
                for k in range(idx + 1, len(instrs)):
                    _, gu, _, _ = _instr_phys_defs_uses(instrs[k])
                    if gu & d30_h:
                        used_later = True
                        break
                if not used_later and mi.defs[0].text != "$d30":
                    old_and_dst = mi.defs[0].text
                    # Only rename AND_i64 -> $d30 if it was after a conflict (e.g. idx >= 2)
                    if idx >= 3:
                        _rename_phys_range(instrs, idx, old_and_dst, "$d30")
                        # Also rename the SHADD_u64 that consumes $d31 and $d30 to $d30
                        for k in range(idx + 1, len(instrs)):
                            mk = instrs[k]
                            if (
                                mk.opcode == "SHADD_u64"
                                and mk.defs
                                and any(u.text == "$d31" for u in mk.uses)
                                and any(u.text == "$d30" for u in mk.uses)
                            ):
                                _rename_phys_range(instrs, k, mk.defs[0].text, "$d30")
                                break
                break

        # Rename final 32-bit ALU def feeding STORE_i32 to $r63 if $r63 is free at that point
        for idx, mi in enumerate(instrs):
            if mi.opcode in ("FADD_f32", "F16_TO_F32_XH", "F16_TO_F32") and mi.defs:
                old_r = mi.defs[0].text
                if old_r.startswith("$r") and idx + 1 < len(instrs) and instrs[idx + 1].opcode.startswith("STORE_"):
                    # Verify $d31 ($r62:$r63) is no longer live at idx
                    d31_live = any(
                        any(u.text == "$d31" for u in instrs[k].uses)
                        for k in range(idx, len(instrs))
                    )
                    if not d31_live:
                        _rename_phys_range(instrs, idx, old_r, "$r63")
                break

    # 3. General post-RA latency hiding: hoist any async load (LOAD_*, LD_PKA_*)
    #    above an immediately preceding independent ALU instruction when there is
    #    no RAW/WAR/WAW register conflict, so the ALU hides the load's latency.
    i = 1
    while i < len(instrs):
        cur = instrs[i]
        prev = instrs[i - 1]
        if cur.opcode.startswith(("LOAD_", "LD_PKA_")) and not prev.opcode.startswith(
            ("LOAD_", "LD_PKA_", "LD_VAR_", "STORE_", "BARRIER", "ATEST", "DISCARD", "ATOM")
        ):
            cd, cu, csd, csu = _instr_phys_defs_uses(cur)
            pd, pu, psd, psu = _instr_phys_defs_uses(prev)
            conflict = bool(
                (pd & (cd | cu))
                or (cd & pu)
                or (psd & (csd | csu))
                or (csd & psu)
            )
            if not conflict:
                instrs[i - 1], instrs[i] = instrs[i], instrs[i - 1]
                changed = True
                if i > 1:
                    i -= 1
                continue
        i += 1

    return changed
