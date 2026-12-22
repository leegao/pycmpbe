"""ARM Mali Valhall r54p3 `ValhallUnspiller` MIR pass.

Exact reimplementation of `(anonymous)::ValhallUnspiller::runOnMachineFunction`
(`0x01fc1800`) and its helpers from `libGLES_mali.so`:
  - `tryAllocateReg16` (`0x01fc4c30`)
  - `tryAllocateReg32` (`0x01fc4f10`)
  - `ValhallMachineFunctionInfo::adjustToMatchingRegMode` (`0x01febaa0`)
  - `llvm::Valhall::getRegisterUsage` (`0x01ff48d0`)

See `docs/ValhallUnspiller-decompilation.md` for the full disassembly-verified
specification.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import re
from typing import Optional

from .mir_ir import MachineBasicBlock, MachineFunction, MachineInstr, MachineOperand


_GP_PHYS_RE = re.compile(r"^\$(sep|[hrdpqtso])(\d+)$")
_STACK_FI_RE = re.compile(r"%(?:fixed-)?stack\.(\d+)")
_SUCC_BB_RE = re.compile(r"%bb\.(\d+)")

# Spill size in bytes by Valhall GP physical register prefix.
_GP_SPILL_SIZE: dict[str, int] = {
    "h": 2,
    "r": 4,
    "d": 8,
    "p": 12,
    "q": 16,
    "t": 20,
}


@dataclass
class FreeSeg:
    """Contiguous instruction-index range where a 16-bit half-reg `$h_k` is free."""

    start: int
    end: int
    available: bool = True


@dataclass(frozen=True)
class SpillAccess:
    """Single spill store or reload instruction touching a FixedStack `fi#k`."""

    mbb_number: int
    inst_idx: int
    is_store: bool


@dataclass
class PendingMove:
    """Planned register relay move or reload replacement."""

    used_segs: list[FreeSeg]
    src_reg: str
    dst_reg: str
    at_pos: int


@dataclass
class UnspillPlan:
    """Complete unspill plan for one candidate stack slot in a basic block."""

    fi: int
    obj_size: int
    store_mi: MachineInstr
    moves: list[PendingMove] = field(default_factory=list)


def _strip_tied(text: str) -> str:
    idx = text.find("(")
    if idx != -1:
        text = text[:idx]
    colon = text.find(":")
    if colon != -1:
        text = text[:colon]
    return text.strip()


def _parse_gp_phys(name: str) -> Optional[tuple[str, int]]:
    m = _GP_PHYS_RE.match(_strip_tied(name))
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _phys_covered_halves(name: str) -> list[int]:
    """Return all 16-bit half-register indices `0..127` covered by a GP physreg.

    Uniform/FAU registers (`$ur*`, `$u*`, `$w*`, etc.) return an empty list,
    matching the `libGLES_mali.so` filter on MCRegClasses 2, 22, and 31.
    """
    parsed = _parse_gp_phys(name)
    if parsed is None:
        return []
    kind, idx = parsed
    if kind == "h":
        return [idx] if 0 <= idx < 128 else []
    if kind == "r":
        base = idx * 2
        return [h for h in (base, base + 1) if 0 <= h < 128]
    # Vector GP classes ($d/$p/$q/$t): index `idx` starts at `$r{2*idx}`.
    width_r = {"d": 2, "p": 3, "q": 4, "t": 5, "s": 6, "sep": 7, "o": 8}[kind]
    base_h = idx * 4
    return [h for h in range(base_h, base_h + width_r * 2) if 0 <= h < 128]


def _livein_covered_halves(livein: str) -> list[int]:
    """Return 16-bit half-register indices marked live by a successor live-in token.

    MIR successor live-ins carry an optional LLVM `LaneBitmask` suffix such as
    `$q10:0x00000000000000CF` (one bit per 16-bit half-register from LSB).
    Ignoring the mask over-clobbers dead lanes (e.g. `$r22` inside `$q10`).
    """
    halves = _phys_covered_halves(livein)
    if not halves:
        return []
    stripped = livein.strip()
    colon = stripped.find(":")
    if colon == -1:
        return halves
    mask_str = stripped[colon + 1 :].split()[0].rstrip(",;")
    try:
        mask = int(mask_str, 0)
    except ValueError:
        return halves
    return [h for offset, h in enumerate(halves) if (mask >> offset) & 1]


def _find_instr_identity(instrs: list[MachineInstr], target: MachineInstr) -> int:
    """Find the index of `target` by object identity (`is`), not dataclass equality."""
    for i, mi in enumerate(instrs):
        if mi is target:
            return i
    raise ValueError("Target MachineInstr not found in basic block by identity")


def _phys_covered_r_regs(name: str) -> list[int]:
    """Return all 32-bit GPR indices `0..63` covered by a GP physreg."""
    halves = _phys_covered_halves(name)
    if not halves:
        return []
    return sorted({h // 2 for h in halves})


def get_register_usage(mf: MachineFunction) -> int:
    """Compute a 64-bit bitmask of used 32-bit GPRs (`$r0..$r63`).

    Mirrors `llvm::Valhall::getRegisterUsage(const MachineFunction&)` (`0x01ff48d0`).
    """
    mask = 0
    for phys, _ in mf.live_ins:
        for r in _phys_covered_r_regs(phys):
            mask |= 1 << r
    for bb in mf.blocks:
        for li in bb.liveins:
            for r in _phys_covered_r_regs(li):
                mask |= 1 << r
        for mi in bb.instrs:
            for op in mi.all_operands():
                if op.kind != "physreg" or op.is_undef:
                    continue
                for r in _phys_covered_r_regs(op.text):
                    mask |= 1 << r
    return mask


def adjust_to_matching_reg_mode(
    mf: MachineFunction, *, current_mode: int = 4
) -> int:
    """Select the tightest supported Valhall register mode (2=32-reg, 4=64-reg).

    Mirrors `ValhallMachineFunctionInfo::adjustToMatchingRegMode()` (`0x01febaa0`).
    """
    used = get_register_usage(mf)
    if (used & ~0xFFFFFFFF) == 0:
        return 2
    return max(current_mode, 4)


def _split_mmos(mem_operands: str) -> list[str]:
    """Split a MIR `mem_operands` tail into top-level parenthesized MMO strings."""
    if not mem_operands:
        return []
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(mem_operands):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                parts.append(mem_operands[start : i + 1].strip())
    return parts


def _extract_single_fixed_stack_fi(mi: MachineInstr) -> Optional[int]:
    """Return `FI` iff `mi` has exactly one MMO targeting a FixedStack slot."""
    mmos = _split_mmos(mi.mem_operands)
    if len(mmos) != 1:
        return None
    m = _STACK_FI_RE.search(mmos[0])
    if not m:
        return None
    return int(m.group(1))


def _is_spill_store(mi: MachineInstr) -> bool:
    op = mi.opcode
    if op.startswith("STORE_") or op.startswith("ST_"):
        return True
    return "store " in mi.mem_operands or "(store " in mi.mem_operands


def _access_value_reg(mi: MachineInstr, is_store: bool) -> Optional[str]:
    """Return operand 0's physical register name for a spill store or reload."""
    if is_store:
        if mi.uses and mi.uses[0].kind == "physreg":
            return _strip_tied(mi.uses[0].text)
        return None
    if mi.defs and mi.defs[0].kind == "physreg":
        return _strip_tied(mi.defs[0].text)
    return None


def _reg_spill_size(phys_name: str) -> Optional[int]:
    parsed = _parse_gp_phys(phys_name)
    if parsed is None:
        return None
    return _GP_SPILL_SIZE.get(parsed[0])


def _find_covering_seg(segs: list[FreeSeg], pos: int) -> Optional[FreeSeg]:
    """Binary-search (`lower_bound` on `seg.end >= pos + 1`) for an available covering segment."""
    if not segs:
        return None
    target = pos + 1
    idx = bisect_left(segs, target, key=lambda s: s.end)
    if idx >= len(segs):
        return None
    seg = segs[idx]
    if not seg.available or seg.start > pos:
        return None
    return seg


def try_allocate_reg16(
    free_segs: list[list[FreeSeg]], pos: int
) -> tuple[Optional[str], list[FreeSeg]]:
    """Furthest-reach 16-bit (`gp16regs`) segment allocator (`0x01fc4c30`).

    Iterates `h = 0 .. 127` and selects the available segment covering `pos`
    with the strictly largest `seg.end` (ties prefer the lowest `$h` index).
    """
    best_h = -1
    best_end = -1
    best_seg: Optional[FreeSeg] = None
    for h in range(128):
        seg = _find_covering_seg(free_segs[h], pos)
        if seg is not None and seg.end > best_end:
            best_end = seg.end
            best_h = h
            best_seg = seg
    if best_seg is None:
        return None, []
    return f"$h{best_h}", [best_seg]


def try_allocate_reg32(
    free_segs: list[list[FreeSeg]], pos: int
) -> tuple[Optional[str], list[FreeSeg]]:
    """Furthest-reach 32-bit (`gpregs`) paired-half allocator (`0x01fc4f10`).

    Iterates even pairs `h = 0, 2, ..., 126` and selects the pair where both
    halves have available segments covering `pos` with strictly largest
    `min(seg_lo.end, seg_hi.end)` (ties prefer the lowest `$r` index).
    """
    best_h = -1
    best_reach = -1
    best_pair: list[FreeSeg] = []
    for h in range(0, 128, 2):
        seg_lo = _find_covering_seg(free_segs[h], pos)
        if seg_lo is None:
            continue
        seg_hi = _find_covering_seg(free_segs[h + 1], pos)
        if seg_hi is None:
            continue
        reach = min(seg_lo.end, seg_hi.end)
        if reach > best_reach:
            best_reach = reach
            best_h = h
            best_pair = [seg_lo, seg_hi]
    if not best_pair:
        return None, []
    return f"$r{best_h >> 1}", best_pair


def _build_free_segments(
    bb: MachineBasicBlock,
    mbb_by_id: dict[int, MachineBasicBlock],
    allocatable_gp16: set[int],
) -> list[list[FreeSeg]]:
    """Phase 3: Per-MBB backward free-segment analysis (`0x1fc2380 .. 0x1fc3200`)."""
    num_insts = len(bb.instrs)
    free_segs: list[list[FreeSeg]] = [
        [FreeSeg(0, num_insts, available=(h in allocatable_gp16))]
        for h in range(128)
    ]

    # Live-out clobbering via successor live-ins.
    for succ_tok in bb.successors:
        m = _SUCC_BB_RE.search(succ_tok)
        if not m:
            continue
        succ_bb = mbb_by_id.get(int(m.group(1)))
        if succ_bb is None:
            continue
        for li in succ_bb.liveins:
            for h in _livein_covered_halves(li):
                if free_segs[h] and free_segs[h][-1].available:
                    free_segs[h].clear()

    # Backward scan over instructions in MBB (`cur = num_insts - 1` down to `1`).
    # Verified against libGLES_mali.so (`0x01fc28b0..0x01fc28cc`): the loop
    # terminates when `x22 == MBB.begin()` (`cur == 0`), then appends
    # `MBB.begin()` to `inst_ptrs` at `0x01fc3008` without running Pass A/B on
    # instruction 0 (so a spill STORE at `cur == 0` keeps its source register
    # available starting at `pos == 0`).
    for cur in range(num_insts - 1, 0, -1):
        mi = bb.instrs[cur]
        nxt = cur + 1

        # Pass A: Def operands (explicit defs + implicit-defs).
        def_ops = list(mi.defs) + [
            u for u in mi.uses if u.kind == "physreg" and u.is_implicit_def
        ]
        for op in def_ops:
            if op.kind != "physreg":
                continue
            for h in _phys_covered_halves(op.text):
                segs = free_segs[h]
                if not segs:
                    segs.append(FreeSeg(0, cur, True))
                elif segs[-1].available and segs[-1].end != cur:
                    back = segs[-1]
                    if back.start == 0:
                        if back.end == nxt:
                            segs.pop()
                        else:
                            back.start = nxt
                    segs.append(FreeSeg(0, cur, True))

        # Pass B: Use operands (skipping implicit-defs and uniform/FAU classes).
        for op in mi.uses:
            if op.kind != "physreg" or op.is_implicit_def or op.is_undef:
                continue
            for h in _phys_covered_halves(op.text):
                segs = free_segs[h]
                if segs and segs[-1].available:
                    back = segs[-1]
                    if back.end - cur < 2:
                        segs.pop()
                    elif back.start < nxt:
                        back.start = nxt

    # Reverse each half-register's segment list into ascending `end` order.
    for segs in free_segs:
        segs.reverse()

    return free_segs


def _make_relay_move(opc: str, dst_reg: str, src_reg: str) -> MachineInstr:
    return MachineInstr(
        opcode=opc,
        defs=[
            MachineOperand(
                kind="physreg",
                text=dst_reg,
                is_def=True,
                is_renamable=False,
            )
        ],
        uses=[
            MachineOperand(kind="physreg", text=src_reg, is_renamable=False),
            MachineOperand(kind="imm", text="0"),
            MachineOperand(kind="imm", text="0"),
        ],
    )


def run_valhall_unspiller_pass(
    mf: MachineFunction, *, reg_mode: Optional[int] = None
) -> bool:
    """Run the Valhall r54p3 `ValhallUnspiller` pass (`0x01fc1800`) in-place.

    Eliminates eligible block-local 16-bit and 32-bit spill slots (`fi#k`) by
    relaying values through temporarily free physical GP registers (`$h0..$h127`
    or `$r0..$r63`). Returns `True` if any spill slot was unspilled.
    """
    # Phase 0: Zero-cost early exit if there are no frame objects.
    num_objects = len(mf.frame_objects)
    if num_objects == 0:
        return False

    effective_mode = (
        reg_mode if reg_mode is not None else adjust_to_matching_reg_mode(mf)
    )
    max_gp16 = 64 if effective_mode == 2 else 128
    allocatable_gp16 = set(range(max_gp16))

    # Renumber blocks densely `0 .. NumMBBs - 1` (MF.RenumberBlocks).
    for idx, bb in enumerate(mf.blocks):
        bb.mbb_id = idx
    mbb_by_id = {bb.mbb_id: bb for bb in mf.blocks}

    # Phase 1: Collect spill-slot accesses across the function.
    spill_accesses: list[list[SpillAccess]] = [[] for _ in range(num_objects)]
    blacklisted_fis: set[int] = set()

    for mbb_num, bb in enumerate(mf.blocks):
        for inst_idx, mi in enumerate(bb.instrs):
            fi = _extract_single_fixed_stack_fi(mi)
            if fi is None or fi < 0 or fi >= num_objects:
                continue
            fo = mf.frame_objects[fi]
            if fo.is_dead or not fo.is_spill_slot or fi in blacklisted_fis:
                continue
            is_store = _is_spill_store(mi)
            val_reg = _access_value_reg(mi, is_store)
            reg_size = _reg_spill_size(val_reg) if val_reg is not None else None
            if (
                reg_size is None
                or fo.size != reg_size
                or fo.size not in (2, 4)
            ):
                blacklisted_fis.add(fi)
                spill_accesses[fi].clear()
                continue
            spill_accesses[fi].append(
                SpillAccess(mbb_number=mbb_num, inst_idx=inst_idx, is_store=is_store)
            )

    # Phase 2: Filter to block-local single-store, multi-access, store-first candidates.
    candidates_by_mbb: list[list[tuple[int, list[SpillAccess]]]] = [
        [] for _ in range(len(mf.blocks))
    ]
    for fi, accesses in enumerate(spill_accesses):
        if len(accesses) < 2:
            continue
        mbb0 = accesses[0].mbb_number
        if any(a.mbb_number != mbb0 for a in accesses):
            continue
        num_stores = sum(1 for a in accesses if a.is_store)
        if num_stores != 1 or not accesses[0].is_store:
            continue
        candidates_by_mbb[mbb0].append((fi, accesses))

    changed = False

    # Phases 3, 4, 5 per MBB with candidates.
    for mbb_num, candidates in enumerate(candidates_by_mbb):
        if not candidates:
            continue
        bb = mf.blocks[mbb_num]
        free_segs = _build_free_segments(bb, mbb_by_id, allocatable_gp16)
        inst_ptrs: list[MachineInstr] = list(bb.instrs)
        plans: list[UnspillPlan] = []

        # Phase 4: Greedy furthest-reach relay allocation with rollback.
        for fi, accesses in candidates:
            store_pos = accesses[0].inst_idx
            store_mi = inst_ptrs[store_pos]
            cur_reg = _access_value_reg(store_mi, is_store=True)
            if cur_reg is None:
                continue
            cur_pos = store_pos
            alloc_fn = (
                try_allocate_reg16 if cur_reg.startswith("$h") else try_allocate_reg32
            )
            plan = UnspillPlan(
                fi=fi,
                obj_size=mf.frame_objects[fi].size,
                store_mi=store_mi,
            )
            aborted = False
            for reload_acc in accesses[1:]:
                reload_pos = reload_acc.inst_idx
                while cur_pos < reload_pos:
                    new_reg, segs = alloc_fn(free_segs, cur_pos)
                    if new_reg is None:
                        # Rollback all segments claimed by this candidate FI.
                        for mv in plan.moves:
                            for seg in mv.used_segs:
                                seg.available = True
                        plan.moves.clear()
                        aborted = True
                        break
                    plan.moves.append(
                        PendingMove(
                            used_segs=segs,
                            src_reg=cur_reg,
                            dst_reg=new_reg,
                            at_pos=cur_pos,
                        )
                    )
                    for seg in segs:
                        seg.available = False
                    cur_pos = min(seg.end for seg in segs)
                    cur_reg = new_reg
                if aborted:
                    break
                reload_dst = _access_value_reg(inst_ptrs[reload_pos], is_store=False)
                if reload_dst is None:
                    for mv in plan.moves:
                        for seg in mv.used_segs:
                            seg.available = True
                    plan.moves.clear()
                    aborted = True
                    break
                plan.moves.append(
                    PendingMove(
                        used_segs=[],
                        src_reg=cur_reg,
                        dst_reg=reload_dst,
                        at_pos=reload_pos,
                    )
                )
            if not aborted and plan.moves:
                plans.append(plan)

        # Phase 5: Commit & rewrite.
        for plan in plans:
            mf.frame_objects[plan.fi].size = -1  # MFI.RemoveStackObject(FI)
            opc = "MOV_i32" if plan.obj_size == 4 else "SWZ_HH_v2i16"
            for mv in plan.moves:
                target_mi = inst_ptrs[mv.at_pos]
                pos_in_bb = _find_instr_identity(bb.instrs, target_mi)
                inserted_mi: Optional[MachineInstr] = None
                if mv.src_reg != mv.dst_reg:
                    inserted_mi = _make_relay_move(opc, mv.dst_reg, mv.src_reg)
                    bb.instrs.insert(pos_in_bb, inserted_mi)
                    pos_in_bb += 1
                is_reload = len(mv.used_segs) == 0
                if is_reload or target_mi is plan.store_mi:
                    bb.instrs.pop(pos_in_bb)
                    if inserted_mi is not None:
                        inst_ptrs[mv.at_pos] = inserted_mi
                    elif mv.at_pos > 0:
                        inst_ptrs[mv.at_pos] = inst_ptrs[mv.at_pos - 1]
                    elif len(inst_ptrs) > 1:
                        inst_ptrs[mv.at_pos] = inst_ptrs[1]
            changed = True

    return changed
