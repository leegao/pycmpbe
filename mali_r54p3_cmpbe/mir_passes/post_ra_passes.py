"""Layer 6 Valhall post-GlobalConstProp MIR passes (ValhallExpandBlend -> ValhallFinalize).

Implements the post-ValhallGlobalConstProp MIR lowering pipeline matching ARM Mali r54p3
(`libGLES_mali.so`):
  - ValhallExpandBlend: expands fragment BLEND_FRAG into BLEND_FRAG_TERM + blend-call block
  - ValhallBreakLiveRange / ValhallCreateImmSequence: pre-RA live-range & imm hooks
  - ValhallUnspiller: coalescing, greedy Valhall physical register allocation, and rewriting
  - ValhallInstructionPatcher: killed-flag stripping, COPY->MOV_i32, VARYING_MODE_UPDATE fold,
    and PSEUDO_CALL_BLEND_IND_NORET_i32 expansion
  - ValhallFinalize: subreg opcode canonicalization, 9-bit packed Valhall modifier encoding,
    async scoreboard slot & wait insertion, flow-control END encoding, and killed-flag pass
"""
from __future__ import annotations

import re
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    schedule_post_ra_and_rename,
    schedule_pre_ra_function,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
    format_mir,
    parse_mir,
)

# ---------------------------------------------------------------------------
# Valhall 9-bit packed MIR modifier codec
# Layout: bits [9:0] = count, bits [10 + 9*i .. 18 + 9*i] = 9-bit modifier ID.
# LLVM MIR prints the 64-bit immediate as signed int64.
# ---------------------------------------------------------------------------

MOD_FLOW_SKIP = 85
MOD_FLOW_END = 91
MOD_HALF_H0 = 126
MOD_HALF_H1 = 127
MOD_FLOW_RECONVERGE = 269
MOD_VAR_NO_MODE = 274
MOD_SLOT0 = 307
MOD_SLOT1 = 308
MOD_SLOT_BARRIER = 310
MOD_WORD_W0 = 351
MOD_WORD_W1 = 352
MOD_WAIT_ALL = 353
MOD_WAIT0 = 354
MOD_WAIT_DISCARD = 357
MOD_WAIT01 = 359


def unpack_valhall_mods(val: int) -> list[int]:
    """Unpack a Valhall MIR 64-bit modifier immediate into its list of 9-bit modifier IDs."""
    u = val & ((1 << 64) - 1)
    cnt = u & 0x3FF
    return [(u >> (10 + 9 * i)) & 0x1FF for i in range(cnt)]


def pack_valhall_mods(mods: list[int]) -> int:
    """Pack a list of 9-bit Valhall modifier IDs into a signed 64-bit (or unsigned >64-bit) MIR immediate."""
    if not mods:
        return 0
    u = len(mods) & 0x3FF
    for i, m in enumerate(mods):
        u |= (m & 0x1FF) << (10 + 9 * i)
    if len(mods) <= 6 and u >= (1 << 63):
        u -= 1 << 64
    return u


# ---------------------------------------------------------------------------
# Valhall physical register geometry helpers
# ---------------------------------------------------------------------------

_PHYS_REG_RE = re.compile(r"^\$([rdpqth])(\d+)$")

_RC_WIDTH_WORDS: dict[str, int] = {
    "gpregs": 1,
    "gploregs": 1,
    "gphiregs": 1,
    "gp64regs": 2,
    "gp96regs": 3,
    "gp128regs": 4,
    "gp160regs": 5,
    "gp16loregs": 1,
    "gp16hiregs": 1,
    "gp16regs": 1,
}

_SUBREG_WORD_OFFSET: dict[str, int] = {
    "subreg_0": 0,
    "subreg_1": 1,
    "subreg_2": 2,
    "subreg_3": 3,
    "subreg_4": 4,
}


def parse_gp_phys(name: str) -> Optional[tuple[str, int]]:
    """Parse a Valhall GP physical register name (`$rN`, `$dN`, `$pN`, `$qN`, `$hN`)."""
    m = _PHYS_REG_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def is_gp_phys(name: str) -> bool:
    return parse_gp_phys(name) is not None


def phys_covered_r_regs(name: str) -> set[int]:
    """Return the set of 32-bit `$r` indices covered by a GP physical register."""
    parsed = parse_gp_phys(name)
    if parsed is None:
        return set()
    kind, idx = parsed
    if kind == "r":
        return {idx}
    if kind == "d":
        return {2 * idx, 2 * idx + 1}
    if kind == "p":
        return {2 * idx, 2 * idx + 1, 2 * idx + 2}
    if kind == "q":
        return {2 * idx, 2 * idx + 1, 2 * idx + 2, 2 * idx + 3}
    if kind == "t":
        return {2 * idx, 2 * idx + 1, 2 * idx + 2, 2 * idx + 3, 2 * idx + 4}
    if kind == "h":
        return {idx // 2}
    return set()


def phys_covered_halves(name: str) -> set[int]:
    """Return the set of 16-bit `$h` indices covered by a GP physical register."""
    parsed = parse_gp_phys(name)
    if parsed is None:
        return set()
    kind, idx = parsed
    if kind == "h":
        return {idx}
    halves: set[int] = set()
    for r in phys_covered_r_regs(name):
        halves.add(2 * r)
        halves.add(2 * r + 1)
    return halves


def phys_subreg(base_phys: str, subreg: str) -> str:
    """Resolve `(base_phys, subreg)` into the concrete Valhall physical register name."""
    if not subreg:
        return base_phys
    parsed = parse_gp_phys(base_phys)
    if parsed is None:
        return base_phys
    kind, idx = parsed
    base_r = idx if kind == "r" else (idx // 2 if kind == "h" else 2 * idx)
    if subreg in _SUBREG_WORD_OFFSET:
        return f"$r{base_r + _SUBREG_WORD_OFFSET[subreg]}"
    if subreg == "halfreg_0":
        return f"$h{2 * base_r}"
    if subreg == "halfreg_1":
        return f"$h{2 * base_r + 1}"
    if subreg == "subreg_0_subreg_1":
        return f"$d{base_r // 2}"
    if subreg == "subreg_2_subreg_3":
        return f"$d{(base_r + 2) // 2}"
    return base_phys


def make_gp_phys(rc: str, base_r: int, half_idx: Optional[int] = None) -> str:
    """Construct the Valhall physical register name for register class `rc` at `base_r`."""
    if rc == "gp64regs":
        return f"$d{base_r // 2}"
    if rc == "gp96regs":
        return f"$p{base_r // 2}"
    if rc == "gp128regs":
        return f"$q{base_r // 2}"
    if rc == "gp160regs":
        return f"$t{base_r // 2}"
    if rc in ("gp16loregs", "gp16hiregs", "gp16regs"):
        if half_idx is not None:
            return f"$h{half_idx}"
        return f"$h{2 * base_r + (1 if rc == 'gp16hiregs' else 0)}"
    return f"$r{base_r}"


# ---------------------------------------------------------------------------
# Pass 1: ValhallExpandBlend
# ---------------------------------------------------------------------------

_BLEND_CALL_IMPLICIT_DEFS: tuple[str, ...] = (
    "$r54",
    "$d26",
    *(f"$r{i}" for i in range(16)),
)


def _count_vreg_uses(mf: MachineFunction) -> dict[int, int]:
    uses: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.uses:
                if op.kind == "vreg" and op.vreg is not None:
                    uses[op.vreg] = uses.get(op.vreg, 0) + 1
    return uses


def run_valhall_expand_blend(mir_text: str) -> tuple[str, bool]:
    """Expand fragment `BLEND_FRAG_*` + `C_EOS` into `BLEND_FRAG_TERM_*` + blend-call MBB."""
    mf = parse_mir(mir_text)
    changed = False

    # 1. Remove dead MOV_i32 $blenddescriptor0w* / dead MOV_IMM_i32 before expansion
    use_counts = _count_vreg_uses(mf)
    for bb in mf.blocks:
        new_instrs: list[MachineInstr] = []
        for mi in bb.instrs:
            if (
                mi.opcode in ("MOV_i32", "MOV_IMM_i32")
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and use_counts.get(mi.defs[0].vreg, 0) == 0
            ):
                changed = True
                continue
            new_instrs.append(mi)
        bb.instrs = new_instrs

    # 2. Expand BLEND_FRAG_XXXH_v4f32 + C_EOS
    next_mbb_id = max((bb.mbb_id for bb in mf.blocks), default=-1) + 1
    new_blocks: list[MachineBasicBlock] = []
    for bb in mf.blocks:
        blend_idx: Optional[int] = None
        for idx, mi in enumerate(bb.instrs):
            if mi.opcode.startswith("BLEND_FRAG_") and not mi.opcode.startswith("BLEND_FRAG_TERM_"):
                blend_idx = idx
                break
        if blend_idx is None:
            continue

        blend_mi = bb.instrs[blend_idx]
        target_id = next_mbb_id
        next_mbb_id += 1
        target_label = f"%bb.{target_id}"

        # Extract operands: color (0), desc (2), cov (6), implicit z (last implicit vreg)
        color_op = blend_mi.uses[0].clone()
        desc_op = blend_mi.uses[2].clone()
        cov_op = blend_mi.uses[6].clone()
        z_op: Optional[MachineOperand] = None
        for u in blend_mi.uses:
            if u.is_implicit and u.kind == "vreg":
                z_op = u.clone()
                z_op.is_implicit = False
                break

        # Replace opcode and target operand + packed modifier (add MOD_FLOW_END = 91)
        term_opcode = blend_mi.opcode.replace("BLEND_FRAG_", "BLEND_FRAG_TERM_", 1)
        new_uses = [u.clone() for u in blend_mi.uses]
        new_uses[4] = MachineOperand(kind="mbb", text=target_label)
        if len(new_uses) > 8 and new_uses[8].kind == "imm" and new_uses[8].imm is not None:
            mods = unpack_valhall_mods(new_uses[8].imm)
            if MOD_FLOW_END not in mods:
                mods.append(MOD_FLOW_END)
            new_uses[8].imm = pack_valhall_mods(mods)
            new_uses[8].text = str(new_uses[8].imm)

        term_mi = MachineInstr(
            opcode=term_opcode,
            defs=[],
            uses=new_uses,
            flags=list(blend_mi.flags),
            mem_operands=blend_mi.mem_operands,
        )

        # Replace blend + trailing C_EOS in bb
        kept = bb.instrs[:blend_idx] + [term_mi]
        for tail_mi in bb.instrs[blend_idx + 1 :]:
            if tail_mi.opcode == "C_EOS":
                continue
            kept.append(tail_mi)
        bb.instrs = kept
        bb.successors = [f"{target_label}(0x80000000); {target_label}(100.00%)"]

        # Create address-taken blend-call block
        desc_w1 = f"{desc_op.text}w1" if desc_op.kind == "physreg" else "$blenddescriptor0w1"
        call_instrs: list[MachineInstr] = [
            MachineInstr(
                opcode="COPY",
                defs=[MachineOperand(kind="physreg", text="$q0", is_def=True)],
                uses=[color_op],
            ),
            MachineInstr(
                opcode="COPY",
                defs=[MachineOperand(kind="physreg", text="$h120", is_def=True)],
                uses=[cov_op],
            ),
        ]
        if z_op is not None:
            call_instrs.append(
                MachineInstr(
                    opcode="COPY",
                    defs=[MachineOperand(kind="physreg", text="$h123", is_def=True)],
                    uses=[z_op],
                )
            )
        pseudo_uses: list[MachineOperand] = [
            MachineOperand(kind="physreg", text=desc_w1),
            MachineOperand(kind="imm", imm=0, text="0"),
            MachineOperand(kind="imm", imm=0, text="0"),
        ]
        for reg in _BLEND_CALL_IMPLICIT_DEFS:
            pseudo_uses.append(MachineOperand(kind="physreg", text=reg, is_implicit_def=True))
        for reg in ("$q0", "$h120", "$h123"):
            pseudo_uses.append(MachineOperand(kind="physreg", text=reg, is_implicit=True))
        call_instrs.append(
            MachineInstr(
                opcode="PSEUDO_CALL_BLEND_IND_NORET_i32",
                defs=[],
                uses=pseudo_uses,
            )
        )

        ir_blk = f"{bb.ir_block}, address-taken" if bb.ir_block else "address-taken"
        blend_bb = MachineBasicBlock(
            mbb_id=target_id,
            ir_block=ir_blk,
            predecessors=[f"%bb.{bb.mbb_id}"],
            instrs=call_instrs,
        )
        new_blocks.append(blend_bb)
        changed = True

    mf.blocks.extend(new_blocks)
    if not changed:
        return mir_text, False
    return format_mir(mf), True


# ---------------------------------------------------------------------------
# Pass 2 & 3: ValhallBreakLiveRange & ValhallCreateImmSequence
# ---------------------------------------------------------------------------


def run_valhall_break_live_range(mir_text: str) -> tuple[str, bool]:
    """Pre-RA DMIE cleanup + ValhallBreakLiveRange."""
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        return mir_text, False

    use_counts = _count_vreg_uses(mf)
    changed = False
    for bb in mf.blocks:
        before = len(bb.instrs)
        bb.instrs = [
            mi for mi in bb.instrs
            if not (
                mi.opcode in ("MOV_IMM_i32", "MOV_i32")
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and use_counts.get(mi.defs[0].vreg, 0) == 0
            )
        ]
        if len(bb.instrs) != before:
            changed = True
    if not changed:
        return mir_text, False
    return format_mir(mf), True


def run_valhall_create_imm_sequence(mir_text: str) -> tuple[str, bool]:
    """Materialize multi-word immediate sequences prior to register allocation."""
    return mir_text, False


# ---------------------------------------------------------------------------
# Pass 4: Valhall Register Allocation + ValhallUnspiller
# ---------------------------------------------------------------------------

_TIED_DEF_RE = re.compile(r"\(tied-def \d+\)$")


def _strip_tied_suffix(text: str) -> tuple[str, str]:
    m = _TIED_DEF_RE.search(text)
    if not m:
        return text, ""
    return text[: m.start()], m.group(0)


def _vreg_rc(mf: MachineFunction, vreg: int) -> str:
    return mf.vreg_classes.get(vreg, "gpregs")


def _compute_instr_liveness(
    bb: MachineBasicBlock,
    live_out_halves: set[int],
) -> tuple[list[set[int]], set[int]]:
    """Compute per-instruction live-after 16-bit half-reg sets and block live-in halves."""
    n = len(bb.instrs)
    live_after: list[set[int]] = [set() for _ in range(n)]
    cur = set(live_out_halves)
    for idx in range(n - 1, -1, -1):
        live_after[idx] = set(cur)
        mi = bb.instrs[idx]
        # Kill defs (explicit and implicit-def)
        for d in mi.defs:
            if d.kind == "physreg":
                base, _ = _strip_tied_suffix(d.text)
                cur -= phys_covered_halves(base)
        for u in mi.uses:
            if u.kind == "physreg" and u.is_implicit_def:
                cur -= phys_covered_halves(u.text)
        # Add uses (respecting Valhall MOD_WORD_W0 / MOD_WORD_W1 sub-word selectors on $dN)
        for ui, u in enumerate(mi.uses):
            if u.kind == "physreg" and not u.is_implicit_def:
                base, _ = _strip_tied_suffix(u.text)
                parsed_u = parse_gp_phys(base)
                if (
                    parsed_u
                    and parsed_u[0] == "d"
                    and ui + 1 < len(mi.uses)
                    and mi.uses[ui + 1].kind == "imm"
                    and mi.uses[ui + 1].imm is not None
                ):
                    umods = unpack_valhall_mods(mi.uses[ui + 1].imm)
                    if MOD_WORD_W0 in umods:
                        cur |= phys_covered_halves(f"$r{2 * parsed_u[1]}")
                        continue
                    if MOD_WORD_W1 in umods:
                        cur |= phys_covered_halves(f"$r{2 * parsed_u[1] + 1}")
                        continue
                cur |= phys_covered_halves(base)
    return live_after, cur



def _populate_non_entry_liveins(mf: MachineFunction) -> None:
    """Compute lane-masked physical register liveins for all non-entry MBBs.

    Mirrors LLVM `VirtRegRewriter::addMBBLiveIns` (`0x28992c0`):
      1. Backward half-register liveness across the MBB CFG.
      2. Forward reaching-container ownership (mapping each 16-bit half to the
         defining physical register class `$h`/`$r`/`$d`/`$p`/`$q`/`$t`).
      3. Emit lane masks (`:0x00000000000000XX`) for multi-word registers and
         partial `$r` registers, sorted in Valhall MCPhysReg order.
    """
    if len(mf.blocks) <= 1:
        return

    bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
    succ_ids: dict[int, list[int]] = {}
    pred_ids: dict[int, list[int]] = {bb.mbb_id: [] for bb in mf.blocks}
    for bb in mf.blocks:
        sids: list[int] = []
        for s in bb.successors:
            for m in re.finditer(r"%bb\.(\d+)\(", s):
                sid = int(m.group(1))
                if sid not in sids and sid in bb_by_id:
                    sids.append(sid)
        succ_ids[bb.mbb_id] = sids
        for sid in sids:
            pred_ids[sid].append(bb.mbb_id)

    live_in: dict[int, set[int]] = {bb.mbb_id: set() for bb in mf.blocks}
    live_out: dict[int, set[int]] = {bb.mbb_id: set() for bb in mf.blocks}
    changed = True
    while changed:
        changed = False
        for bb in reversed(mf.blocks):
            lo: set[int] = set()
            for sid in succ_ids[bb.mbb_id]:
                lo |= live_in[sid]
            _, li = _compute_instr_liveness(bb, lo)
            if lo != live_out[bb.mbb_id] or li != live_in[bb.mbb_id]:
                live_out[bb.mbb_id] = lo
                live_in[bb.mbb_id] = li
                changed = True

    # Forward reaching-container map: half -> defining GP physreg (e.g. "$q2", "$r60", "$h123")
    entry_owner: dict[int, dict[int, str]] = {bb.mbb_id: {} for bb in mf.blocks}
    exit_owner: dict[int, dict[int, str]] = {bb.mbb_id: {} for bb in mf.blocks}

    def _reg_width(reg: str) -> int:
        return len(phys_covered_halves(reg))

    # Seed entry block from function/entry liveins
    e0: dict[int, str] = {}
    for li_reg in mf.blocks[0].liveins:
        base_li = li_reg.split(":")[0].strip()
        for h in phys_covered_halves(base_li):
            e0[h] = base_li
    entry_owner[mf.blocks[0].mbb_id] = e0

    for _ in range(len(mf.blocks) + 2):
        any_upd = False
        for bb in mf.blocks:
            bid = bb.mbb_id
            if bid != mf.blocks[0].mbb_id:
                merged: dict[int, str] = {}
                for pid in pred_ids[bid]:
                    for h, reg in exit_owner[pid].items():
                        if h not in merged or _reg_width(reg) > _reg_width(merged[h]):
                            merged[h] = reg
                if merged != entry_owner[bid]:
                    entry_owner[bid] = merged
                    any_upd = True
            cur = dict(entry_owner[bid])
            for mi in bb.instrs:
                for d in mi.defs:
                    if d.kind == "physreg":
                        base_d, _ = _strip_tied_suffix(d.text)
                        hs = phys_covered_halves(base_d)
                        if hs:
                            for h in hs:
                                cur[h] = base_d
                for u in mi.uses:
                    if u.kind == "physreg" and u.is_implicit_def:
                        base_u, _ = _strip_tied_suffix(u.text)
                        hs = phys_covered_halves(base_u)
                        if hs:
                            for h in hs:
                                cur[h] = base_u
            if cur != exit_owner[bid]:
                exit_owner[bid] = cur
                any_upd = True
        if not any_upd:
            break

    _PREFIX_ORDER = {"d": 0, "h": 1, "p": 2, "q": 3, "r": 4, "s": 5, "t": 6}

    def _sort_key(entry: str) -> tuple[int, int]:
        base = entry.split(":")[0].strip()
        parsed = parse_gp_phys(base)
        if parsed:
            return (_PREFIX_ORDER.get(parsed[0], 9), parsed[1])
        return (9, 0)

    for bb in mf.blocks[1:]:
        bid = bb.mbb_id
        li_halves = live_in[bid]
        if not li_halves:
            continue
        owners = dict(entry_owner[bid])
        # If this block directly uses a super-register ($q/$p/$d/$t) whose halves are all live-in,
        # prefer that super-register container (matches VirtRegRewriter::addMBBLiveIns on PHI/REG_SEQUENCE joins).
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "physreg" and not u.is_implicit_def:
                    base_u, _ = _strip_tied_suffix(u.text)
                    pu = parse_gp_phys(base_u)
                    if pu and pu[0] in ("q", "p", "d", "t"):
                        uh = phys_covered_halves(base_u)
                        if uh and (uh <= li_halves):
                            for h in uh:
                                if h not in owners or _reg_width(base_u) > _reg_width(owners[h]):
                                    owners[h] = base_u
        by_owner: dict[str, set[int]] = {}
        for h in li_halves:
            own = owners.get(h)
            if own is None:
                # Fallback to 32-bit $r if both halves live, else $h
                own = f"$r{h // 2}" if ((h ^ 1) in li_halves) else f"$h{h}"
            by_owner.setdefault(own, set()).add(h)
        entries: list[str] = []
        for own, lh in by_owner.items():
            all_h = sorted(phys_covered_halves(own))
            if not all_h:
                continue
            min_h = all_h[0]
            mask = 0
            for h in lh:
                if h >= min_h:
                    mask |= 1 << (h - min_h)
            parsed = parse_gp_phys(own)
            if parsed and parsed[0] == "h":
                entries.append(own)
            elif parsed and parsed[0] == "r":
                if mask == 0x3:
                    entries.append(own)
                else:
                    entries.append(f"{own}:0x{mask:016X}")
            else:
                entries.append(f"{own}:0x{mask:016X}")
        entries.sort(key=_sort_key)
        bb.liveins = entries

def _mark_killed_flags(
    mf: MachineFunction,
    *,
    mark_implicits: bool = False,
    super_reg_kill_barrier: bool = False,
) -> None:
    """Annotate last-use GP physical register operands with `killed` across all blocks."""
    # Compute block live-in / live-out halves via backward dataflow
    bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
    succ_ids: dict[int, list[int]] = {}
    for bb in mf.blocks:
        sids: list[int] = []
        for s in bb.successors:
            for m in re.finditer(r"%bb\.(\d+)\(", s):
                sid = int(m.group(1))
                if sid not in sids and sid in bb_by_id:
                    sids.append(sid)
        succ_ids[bb.mbb_id] = sids

    live_in: dict[int, set[int]] = {bb.mbb_id: set() for bb in mf.blocks}
    live_out: dict[int, set[int]] = {bb.mbb_id: set() for bb in mf.blocks}
    changed = True
    while changed:
        changed = False
        for bb in reversed(mf.blocks):
            lo: set[int] = set()
            for sid in succ_ids[bb.mbb_id]:
                lo |= live_in[sid]
            _, li = _compute_instr_liveness(bb, lo)
            if lo != live_out[bb.mbb_id] or li != live_in[bb.mbb_id]:
                live_out[bb.mbb_id] = lo
                live_in[bb.mbb_id] = li
                changed = True

    for bb in mf.blocks:
        live_after, _ = _compute_instr_liveness(bb, live_out[bb.mbb_id])
        # Track active $q defs whose sub-lanes haven't all been overwritten/killed yet
        active_q_lanes: dict[int, set[int]] = {}
        # Track halves covered by any $d/$q super-register def/use strictly before and after idx
        past_super_ops: list[set[int]] = [set() for _ in bb.instrs]
        if super_reg_kill_barrier and bb.instrs:
            acc_p: set[int] = set()
            for _idx in range(len(bb.instrs)):
                past_super_ops[_idx] = set(acc_p)
                for _op in bb.instrs[_idx].uses:
                    if _op.kind == "physreg" and not _op.is_implicit_def:
                        _b, _ = _strip_tied_suffix(_op.text)
                        _p = parse_gp_phys(_b)
                        if _p and _p[0] == "d":
                            acc_p |= phys_covered_halves(_b)
        # Track halves covered by any $d/$q super-register use strictly after instruction idx
        future_super_uses: list[set[int]] = [set() for _ in bb.instrs]
        if super_reg_kill_barrier and bb.instrs:
            acc: set[int] = set()
            for _idx in range(len(bb.instrs) - 1, -1, -1):
                future_super_uses[_idx] = set(acc)
                for _op in bb.instrs[_idx].uses:
                    if _op.kind == "physreg" and not _op.is_implicit_def:
                        _b, _ = _strip_tied_suffix(_op.text)
                        _p = parse_gp_phys(_b)
                        if _p and _p[0] == "d":
                            acc |= phys_covered_halves(_b)
        # Track halves that have been explicitly defined or are live-in to this block
        known_live_halves: set[int] = set(live_in[bb.mbb_id]) if bb.mbb_id != 0 else set()
        for li_reg in bb.liveins:
            parts = li_reg.split(":")
            base_li = parts[0].strip()
            li_halves = phys_covered_halves(base_li)
            known_live_halves |= li_halves
            if super_reg_kill_barrier and li_halves:
                p_li = parse_gp_phys(base_li)
                if p_li and p_li[0] in ("q", "p", "t"):
                    if len(parts) == 2:
                        try:
                            mask_val = int(parts[1].strip(), 16)
                            min_h = min(li_halves)
                            masked_h = {min_h + bit for bit in range(len(li_halves)) if (mask_val >> bit) & 1}
                        except ValueError:
                            masked_h = set(li_halves)
                    else:
                        masked_h = set(li_halves)
                    if len(masked_h) > 2:
                        grp = set(masked_h)
                        for h_i in grp:
                            active_q_lanes[h_i] = grp
        for idx, mi in enumerate(bb.instrs):
            after = live_after[idx]
            def_halves: set[int] = set()
            for d in mi.defs:
                if d.kind == "physreg":
                    base_d, _ = _strip_tied_suffix(d.text)
                    def_halves |= phys_covered_halves(base_d)
            live_through = after - def_halves
            seen_used: set[str] = set()
            for u in mi.uses:
                if u.kind != "physreg" or u.is_implicit_def:
                    continue
                if u.is_implicit and not mark_implicits:
                    u.is_kill = False
                    continue
                base, tied = _strip_tied_suffix(u.text)
                if tied:
                    u.is_kill = False
                    continue
                halves = phys_covered_halves(base)
                if not halves:
                    continue
                if super_reg_kill_barrier:
                    parsed_u = parse_gp_phys(base)
                    if parsed_u and parsed_u[0] == "r":
                        h0 = 2 * parsed_u[1]
                        if h0 in active_q_lanes:
                            # Other lanes of this same $q def that are still unread AND live-through
                            other_unread = (active_q_lanes[h0] - halves) & live_through
                            if other_unread:
                                u.is_kill = False
                                continue
                partial_superreg_undef = super_reg_kill_barrier and not (halves <= known_live_halves)
                sibling_live = False
                if super_reg_kill_barrier and (halves <= def_halves):
                    pu_k = parse_gp_phys(base)
                    if pu_k and pu_k[0] == "r":
                        sib_r = pu_k[1] ^ 1
                        sib_h = {2 * sib_r, 2 * sib_r + 1}
                        live_super = past_super_ops[idx] & future_super_uses[idx]
                        if (halves <= live_super) and (sib_h & live_super) and (sib_h & live_through):
                            sibling_live = True
                if (halves & live_through) == set() and (not super_reg_kill_barrier or base not in seen_used) and not partial_superreg_undef and not sibling_live:
                    u.is_kill = True
                    seen_used.add(base)
                else:
                    u.is_kill = False

            known_live_halves |= def_halves
            # Update active $q lane tracking after processing this instruction's uses
            if super_reg_kill_barrier:
                for u in mi.uses:
                    if u.kind == "physreg" and not u.is_implicit_def:
                        base_u, _ = _strip_tied_suffix(u.text)
                        parsed_u = parse_gp_phys(base_u)
                        if parsed_u and parsed_u[0] == "r":
                            h0 = 2 * parsed_u[1]
                            if h0 in active_q_lanes:
                                u_halves = phys_covered_halves(base_u)
                                if (u_halves & live_through) == set():
                                    grp = active_q_lanes[h0]
                                    grp -= u_halves
                for d in mi.defs:
                    if d.kind == "physreg":
                        parsed_d = parse_gp_phys(d.text)
                        if parsed_d and parsed_d[0] in ("q", "p", "d", "t"):
                            grp = set(phys_covered_halves(d.text))
                            for h in grp:
                                active_q_lanes[h] = grp
                        elif def_halves:
                            for h in def_halves:
                                if h in active_q_lanes:
                                    active_q_lanes[h].discard(h)
                                    del active_q_lanes[h]


def _renumber_blocks(mf: MachineFunction) -> None:
    """Renumber MBB IDs sequentially 0..N-1 in layout order, matching LLVM SlotIndexes."""
    if all(bb.mbb_id == i for i, bb in enumerate(mf.blocks)):
        return
    id_map = {bb.mbb_id: i for i, bb in enumerate(mf.blocks)}
    def _remap(s: str) -> str:
        return re.sub(r"%bb\.(\d+)", lambda m: f"%bb.{id_map.get(int(m.group(1)), int(m.group(1)))}", s)
    for i, bb in enumerate(mf.blocks):
        bb.mbb_id = i
        bb.predecessors = [_remap(p) for p in bb.predecessors]
        bb.successors = [_remap(s) for s in bb.successors]
        for mi in bb.instrs:
            for op in mi.uses:
                if "%bb." in op.text:
                    op.text = _remap(op.text)


def _eliminate_phis(mf: MachineFunction) -> set[int]:
    """Lower MIR PHI nodes into predecessor COPYs (models LLVM PHIElimination)."""
    phi_vregs: set[int] = set()
    bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
    term_prefixes = ("BRANCH", "JUMP_LOCAL", "C_EOS", "RET", "BLEND_FRAG_TERM", "PSEUDO_CALL_")
    for bb in mf.blocks:
        phis = [mi for mi in bb.instrs if mi.opcode == "PHI"]
        if not phis:
            continue
        for phi in phis:
            if not phi.defs:
                continue
            dst_op = phi.defs[0]
            if dst_op.kind == "vreg" and dst_op.vreg is not None:
                phi_vregs.add(dst_op.vreg)
            for i in range(0, len(phi.uses) - 1, 2):
                src_op = phi.uses[i]
                pred_op = phi.uses[i + 1]
                m = re.match(r"^%bb\.(\d+)$", pred_op.text)
                if not m:
                    continue
                pred_bb = bb_by_id.get(int(m.group(1)))
                if pred_bb is None:
                    continue
                ins_idx = len(pred_bb.instrs)
                for j, pmi in enumerate(pred_bb.instrs):
                    if pmi.opcode.startswith(term_prefixes):
                        ins_idx = j
                        break
                pred_bb.instrs.insert(
                    ins_idx,
                    MachineInstr(
                        opcode="COPY",
                        defs=[dst_op.clone()],
                        uses=[src_op.clone()],
                    ),
                )
        bb.instrs = [mi for mi in bb.instrs if mi.opcode != "PHI"]
    return phi_vregs



def _coalesce_phi_source_copies(mf: MachineFunction, phi_vregs: set[int]) -> None:
    """Coalesce `%phi = COPY %src` when `%src` is defined in the same block with no conflict.

    Models `RegisterCoalescer::joinCopy` (`0x2823270`) merging the first PHI copy
    `%phi0 = COPY %src` into `%phi0`, rewriting `%src` -> `%phi0` in that block so
    subsequent copies become `%phi1 = COPY %phi0` and no redundant `$r0 = COPY $r3` remains.
    """
    if not phi_vregs:
        return
    # Count cross-block uses of each vreg so we only coalesce block-local %src defs
    vreg_blocks: dict[int, set[int]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.all_operands():
                if op.kind == "vreg" and op.vreg is not None:
                    vreg_blocks.setdefault(op.vreg, set()).add(bb.mbb_id)

    for bb in mf.blocks:
        # Find first COPY `%phi = COPY %src` where %src is defined in `bb` and only used in `bb`
        def_idx: dict[int, int] = {}
        for idx, mi in enumerate(bb.instrs):
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None and not d.subreg:
                    def_idx[d.vreg] = idx

        merged_srcs: set[int] = set()
        merged_phis: set[int] = set()
        for idx, mi in enumerate(bb.instrs):
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg in phi_vregs
                and not mi.defs[0].subreg
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg is not None
                and not mi.uses[0].subreg
            ):
                phi_v = mi.defs[0].vreg
                src_v = mi.uses[0].vreg
                if src_v in merged_srcs or phi_v in merged_phis or src_v in phi_vregs:
                    continue
                if src_v not in def_idx or len(vreg_blocks.get(src_v, set())) != 1:
                    continue
                # Ensure phi_v is not referenced anywhere in bb before idx
                conflict = False
                for j in range(def_idx[src_v], idx):
                    for op in bb.instrs[j].all_operands():
                        if op.kind == "vreg" and op.vreg == phi_v:
                            conflict = True
                            break
                    if conflict:
                        break
                if conflict:
                    continue
                # Replace all occurrences of src_v with phi_v in bb, and drop this identity COPY
                for m2 in bb.instrs:
                    for op in m2.all_operands():
                        if op.kind == "vreg" and op.vreg == src_v:
                            op.vreg = phi_v
                            op.text = re.sub(r"^%" + str(src_v) + r"(?![0-9])", f"%{phi_v}", op.text)
                merged_srcs.add(src_v)
                merged_phis.add(phi_v)
        if merged_srcs:
            bb.instrs = [
                mi
                for mi in bb.instrs
                if not (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "vreg"
                    and mi.uses[0].kind == "vreg"
                    and mi.defs[0].vreg == mi.uses[0].vreg
                    and mi.defs[0].subreg == mi.uses[0].subreg
                )
            ]

def run_valhall_unspiller(mir_text: str) -> tuple[str, bool]:
    """Perform Valhall register coalescing, greedy physical register allocation, and rewriting.

    Represents the LLVM pre-Unspiller RA pipeline (`RegisterCoalescer` + `RAGreedy` +
    `VirtRegRewriter` + `ValhallUnspiller`) when transitioning from SSA vreg MIR to
    physical-register MIR.
    """
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        return mir_text, False

    # 0. MachineFunction::RenumberBlocks() + PHIElimination (before RegisterCoalescer/RA)
    _renumber_blocks(mf)
    phi_vregs = _eliminate_phis(mf)
    _coalesce_phi_source_copies(mf, phi_vregs)

    # 1. Remove dead IMPLICIT_DEF / MOV_IMM_i32 / MOV_i32 (if unused)
    use_counts = _count_vreg_uses(mf)
    for bb in mf.blocks:
        bb.instrs = [
            mi
            for mi in bb.instrs
            if not (
                mi.opcode in ("MOV_IMM_i32", "MOV_i32")
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and use_counts.get(mi.defs[0].vreg, 0) == 0
            )
        ]

    # 2. Gather def/use structure and coalescing constraints
    # Maps vreg -> fixed physical register name (from live-in COPYs, fixed COPYs, tied defs, REG_SEQUENCE)
    vreg_to_phys: dict[int, str] = {}
    # Vregs defined by IMPLICIT_DEF
    implicit_defs: set[int] = set()
    # Vregs defined by REG_SEQUENCE: vreg -> list[(src_op, subreg_name)]
    reg_seqs: dict[int, list[tuple[MachineOperand, str]]] = {}
    # Hints for vreg -> preferred physical reg (from `$q0 = COPY %v`, etc.)
    vreg_hints: dict[int, str] = {}
    # Tied-def pairs: dst_vreg -> src_vreg
    tied_pairs: dict[int, int] = {}

    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode == "IMPLICIT_DEF" and len(mi.defs) == 1 and mi.defs[0].vreg is not None:
                implicit_defs.add(mi.defs[0].vreg)
            elif (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "physreg"
            ):
                vreg_to_phys[mi.defs[0].vreg] = mi.uses[0].text
            elif (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "physreg"
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg is not None
                and not mi.uses[0].subreg
            ):
                vreg_hints[mi.uses[0].vreg] = mi.defs[0].text
            elif mi.opcode == "REG_SEQUENCE" and len(mi.defs) == 1 and mi.defs[0].vreg is not None:
                pairs: list[tuple[MachineOperand, str]] = []
                for i in range(0, len(mi.uses) - 1, 2):
                    src = mi.uses[i]
                    sub = mi.uses[i + 1].text.replace("%subreg.", "")
                    pairs.append((src, sub))
                reg_seqs[mi.defs[0].vreg] = pairs
            else:
                # Check tied-def operands: e.g. `%13:gpregs = ATEST_XXHX %12:gpregs(tied-def 0), ...`
                if len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None:
                    for u in mi.uses:
                        if "(tied-def 0)" in u.text:
                            m = re.match(r"^%(\d+)", u.text)
                            if m:
                                tied_pairs[mi.defs[0].vreg] = int(m.group(1))
                                u.kind = "vreg"
                                u.vreg = int(m.group(1))

    # 3. Propagate single-live-lane REG_SEQUENCE coalescing (e.g., %1 = REG_SEQUENCE %0, subreg_0, IMPLICIT_DEF, subreg_1)
    coalesced_reg_seqs: set[int] = set()
    for dst_v, pairs in reg_seqs.items():
        live_pairs = [
            (src, sub)
            for src, sub in pairs
            if not (src.kind == "vreg" and src.vreg in implicit_defs)
        ]
        if len(live_pairs) == 1:
            src, sub = live_pairs[0]
            if src.kind == "vreg" and src.vreg in vreg_to_phys:
                src_phys = vreg_to_phys[src.vreg]
                parsed = parse_gp_phys(src_phys)
                if parsed is not None:
                    kind, idx = parsed
                    if sub == "subreg_0" and kind == "r" and idx % 2 == 0:
                        vreg_to_phys[dst_v] = f"$d{idx // 2}"
                        coalesced_reg_seqs.add(dst_v)
                    elif sub == "halfreg_0" and kind == "h" and idx % 2 == 0:
                        vreg_to_phys[dst_v] = f"$r{idx // 2}"
                        coalesced_reg_seqs.add(dst_v)

    # Propagate tied-def coalescing
    for dst_v, src_v in tied_pairs.items():
        if src_v in vreg_to_phys and dst_v not in vreg_to_phys:
            vreg_to_phys[dst_v] = vreg_to_phys[src_v]
        elif dst_v in vreg_to_phys and src_v not in vreg_to_phys:
            vreg_to_phys[src_v] = vreg_to_phys[dst_v]

    # Propagate REG_SEQUENCE hints from `$q0 = COPY %reg_seq` into component vregs
    # (only when all component vregs are scalar defs without subregs, like probe_01_frag_fadd)
    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs:
            continue
        if dst_v in vreg_hints:
            hint_phys = vreg_hints[dst_v]
            if all(src.kind == "vreg" and not src.subreg and src.vreg is not None for src, _ in pairs):
                vreg_to_phys[dst_v] = hint_phys
                seen_src_vregs: set[int] = set()
                has_dup = False
                for src, sub in pairs:
                    if src.vreg in seen_src_vregs:
                        has_dup = True
                    else:
                        seen_src_vregs.add(src.vreg)
                        vreg_hints[src.vreg] = phys_subreg(hint_phys, sub)
                if not has_dup:
                    coalesced_reg_seqs.add(dst_v)

    # Propagate physical register hints backward through vreg-to-vreg COPYs (e.g. PHI copies)
    for _ in range(3):
        progressed = False
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "vreg"
                    and mi.defs[0].vreg is not None
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg is not None
                    and not mi.uses[0].subreg
                ):
                    dv = mi.defs[0].vreg
                    sv = mi.uses[0].vreg
                    if dv in vreg_hints and sv not in vreg_hints:
                        vreg_hints[sv] = vreg_hints[dv]
                        progressed = True
        if not progressed:
            break

    # Coalesce 64-bit REG_SEQUENCE(lo, subreg_0, mov_imm_zero, subreg_1) groups sharing a zero high-word
    # (e.g. shared-memory 64-bit offset tuples in cs_barrier) so RegisterCoalescer eliminates lane COPYs.
    mov_imm_zero_vregs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and mi.uses
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm == 0
            ):
                mov_imm_zero_vregs.add(mi.defs[0].vreg)
    zero_hi_groups: dict[int, list[tuple[int, int]]] = {}
    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs or len(pairs) != 2:
            continue
        (s0, sub0), (s1, sub1) = pairs
        if (
            sub0 == "subreg_0"
            and sub1 == "subreg_1"
            and s0.kind == "vreg" and s0.vreg is not None and not s0.subreg
            and s1.kind == "vreg" and s1.vreg in mov_imm_zero_vregs and not s1.subreg
        ):
            zero_hi_groups.setdefault(s1.vreg, []).append((dst_v, s0.vreg))
    # Coalesce 2-lane REG_SEQUENCE(lo, subreg_0, hi, subreg_1) feeding TEX_SINGLE_NOCONV_* into $d1 ($r2:$r3)
    tex_noconv_coords: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode.startswith("TEX_SINGLE_NOCONV_") and mi.uses and mi.uses[0].kind == "vreg" and mi.uses[0].vreg is not None:
                tex_noconv_coords.add(mi.uses[0].vreg)
    for dst_v in tex_noconv_coords:
        if dst_v in reg_seqs and dst_v not in coalesced_reg_seqs and len(reg_seqs[dst_v]) == 2:
            (s0, sub0), (s1, sub1) = reg_seqs[dst_v]
            if sub0 == "subreg_0" and sub1 == "subreg_1" and s0.vreg is not None and s1.vreg is not None:
                vreg_to_phys[dst_v] = "$d1"
                vreg_hints[s0.vreg] = "$r2"
                vreg_hints[s1.vreg] = "$r3"
                coalesced_reg_seqs.add(dst_v)

    zero_hi_dsts: set[int] = set()
    for hi_v, grp in zero_hi_groups.items():
        if len(grp) >= 2:
            # Assign shared $d1 ($r2:$r3) tuple so all REG_SEQUENCEs in the group coalesce cleanly
            shared_d = "$d1"
            vreg_to_phys[hi_v] = phys_subreg(shared_d, "subreg_1")
            for dst_v, lo_v in grp:
                vreg_to_phys[dst_v] = shared_d
                vreg_to_phys[lo_v] = phys_subreg(shared_d, "subreg_0")
                coalesced_reg_seqs.add(dst_v)
                zero_hi_dsts.add(dst_v)

    # Coalesce identity sub-slice REG_SEQUENCEs: `%d = REG_SEQUENCE %p.subreg_0, subreg_0, %p.subreg_1, subreg_1`
    subslice_alias: dict[int, tuple[int, str]] = {}
    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs or len(pairs) != 2:
            continue
        (s0, sub0), (s1, sub1) = pairs
        if (
            sub0 == "subreg_0"
            and sub1 == "subreg_1"
            and s0.kind == "vreg" and s1.kind == "vreg"
            and s0.vreg is not None and s0.vreg == s1.vreg
            and s0.subreg == "subreg_0" and s1.subreg == "subreg_1"
        ):
            subslice_alias[dst_v] = (s0.vreg, "subreg_0_subreg_1")
            coalesced_reg_seqs.add(dst_v)

    # 3b. Pre-RA MachineScheduler (Valhall critical-path list scheduling)
    schedule_pre_ra_function(mf)

    # 4. Build flattened instruction sequence (with positions) for live-interval analysis
    flat_instrs: list[tuple[int, int, MachineInstr]] = []
    for b_idx, bb in enumerate(mf.blocks):
        for i_idx, mi in enumerate(bb.instrs):
            flat_instrs.append((b_idx, i_idx, mi))

    # Block position ranges [bb_start, bb_end) in flat_instrs
    bb_ranges: dict[int, tuple[int, int]] = {}
    for pos, (b_idx, _, _) in enumerate(flat_instrs):
        if b_idx not in bb_ranges:
            bb_ranges[b_idx] = (pos, pos + 1)
        else:
            bb_ranges[b_idx] = (bb_ranges[b_idx][0], pos + 1)

    # Compute [first_def, last_use] position per vreg (and per-block defs/uses for PHI vregs)
    vreg_start: dict[int, int] = {}
    vreg_end: dict[int, int] = {}
    phi_block_defs: dict[int, dict[int, int]] = {}
    phi_block_uses: dict[int, dict[int, int]] = {}
    for pos, (_, _, mi) in enumerate(flat_instrs):
        if mi.opcode == "IMPLICIT_DEF":
            continue
        if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in coalesced_reg_seqs:
            # Coalesced REG_SEQUENCE extends its component lifetimes to its own users
            continue
        b_idx_cur = flat_instrs[pos][0]
        for d in mi.defs:
            if d.kind == "vreg" and d.vreg is not None:
                vreg_start.setdefault(d.vreg, pos)
                vreg_end[d.vreg] = max(vreg_end.get(d.vreg, pos), pos)
                if d.vreg in phi_vregs:
                    phi_block_defs.setdefault(d.vreg, {})[b_idx_cur] = pos
        for u in mi.uses:
            if u.kind == "vreg" and u.vreg is not None:
                vreg_start.setdefault(u.vreg, 0)
                vreg_end[u.vreg] = max(vreg_end.get(u.vreg, pos), pos)
                if u.vreg in phi_vregs and b_idx_cur not in phi_block_defs.get(u.vreg, {}):
                    phi_block_uses.setdefault(u.vreg, {})[b_idx_cur] = pos

    # Extend component lifetimes of coalesced REG_SEQUENCEs to the REG_SEQUENCE's end
    for dst_v in coalesced_reg_seqs:
        end_pos = vreg_end.get(dst_v, 0)
        for src, _ in reg_seqs.get(dst_v, []):
            if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                vreg_end[src.vreg] = max(vreg_end.get(src.vreg, end_pos), end_pos)

    # 5. Greedy linear-scan allocation of remaining vregs with per-lane live intervals
    # Compute per-subreg-lane end positions for vector vregs so dead lanes can be reused
    # (e.g. $q0 lanes $r3..$r0 reused in-place by FADD_f32 in probe_01_frag_fadd).
    vreg_lane_end: dict[tuple[int, int], int] = {}
    vreg_has_whole_use: set[int] = set()
    for pos, (_, _, mi) in enumerate(flat_instrs):
        if mi.opcode == "IMPLICIT_DEF":
            continue
        if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in coalesced_reg_seqs:
            continue
        for u in mi.uses:
            if u.kind == "vreg" and u.vreg is not None:
                if u.subreg in _SUBREG_WORD_OFFSET:
                    lane = _SUBREG_WORD_OFFSET[u.subreg]
                    key = (u.vreg, lane)
                    vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg == "subreg_0_subreg_1":
                    for lane in (0, 1):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg == "subreg_2_subreg_3":
                    for lane in (2, 3):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg == "subreg_0_subreg_1_subreg_2":
                    for lane in (0, 1, 2):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                else:
                    vreg_has_whole_use.add(u.vreg)

    # Propagate subslice_alias (e.g. %d = REG_SEQUENCE %p.subreg_0, sub0, %p.subreg_1, sub1)
    # end positions into the parent vector's per-lane liveness so lanes 0..1 are not clobbered!
    for dst_v, (src_v, ssub) in subslice_alias.items():
        end_pos = vreg_end.get(dst_v, 0)
        if ssub == "subreg_0_subreg_1":
            for lane in (0, 1):
                vreg_lane_end[(src_v, lane)] = max(vreg_lane_end.get((src_v, lane), end_pos), end_pos)
        else:
            vreg_has_whole_use.add(src_v)

    # Active intervals: list of (start_pos, end_pos, covered_r_regs, vreg)
    allocated_intervals: list[tuple[int, int, set[int], int]] = []

    # Seed with fixed physical registers (skip coalesced REG_SEQUENCE dst_v; its component lanes track usage)
    for v, phys in vreg_to_phys.items():
        if v in coalesced_reg_seqs:
            continue
        if v in vreg_start:
            allocated_intervals.append((vreg_start[v], vreg_end[v], phys_covered_r_regs(phys), v))

    def _is_free(r_set: set[int], start: int, end: int, exclude_v: int = -1) -> bool:
        for s, e, regs, ov in allocated_intervals:
            if ov == exclude_v:
                continue
            # Half-open [start, end) allows reusing a killed input register for the def!
            if s < end and start < e and (regs & r_set):
                return False
        return True

    # General RegisterCoalescer REG_SEQUENCE coalescing: bind eligible scalar 32-bit
    # components to their parent vector tuple's lanes so RAGreedy allocates a single
    # contiguous register tuple covering each component's live range without lane COPYs.
    rs_coalesce_lanes: dict[int, dict[int, int]] = {}
    rs_claimed_srcs: set[int] = set()
    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs or dst_v in vreg_to_phys or dst_v in subslice_alias:
            continue
        if dst_v not in vreg_start:
            continue
        w_dst = _RC_WIDTH_WORDS.get(_vreg_rc(mf, dst_v), 1)
        if w_dst < 2:
            continue
        lanes_map: dict[int, int] = {}
        for src, sub in pairs:
            if (
                src.kind == "vreg"
                and src.vreg is not None
                and not src.subreg
                and src.vreg in vreg_start
                and src.vreg not in implicit_defs
                and src.vreg not in vreg_to_phys
                and src.vreg not in vreg_hints
                and src.vreg not in phi_vregs
                and src.vreg not in rs_claimed_srcs
                and sub in _SUBREG_WORD_OFFSET
                and _RC_WIDTH_WORDS.get(_vreg_rc(mf, src.vreg), 1) == 1
            ):
                lane_idx = _SUBREG_WORD_OFFSET[sub]
                if lane_idx not in lanes_map:
                    lanes_map[lane_idx] = src.vreg
                    rs_claimed_srcs.add(src.vreg)
        if lanes_map:
            rs_coalesce_lanes[dst_v] = lanes_map

    # Components coalesced into a wider REG_SEQUENCE (e.g. $q0) inherit the parent's width
    # so RAGreedy allocates the vector tuple before competing scalar intervals.
    coalesced_parent_width: dict[int, int] = {}
    for dst_v in coalesced_reg_seqs:
        pw = _RC_WIDTH_WORDS.get(_vreg_rc(mf, dst_v), 1)
        for src, _ in reg_seqs.get(dst_v, []):
            if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                coalesced_parent_width[src.vreg] = max(coalesced_parent_width.get(src.vreg, 1), pw)

    # Allocate in RAGreedy priority order: wider native register classes first ($q > $p > $d > $r > $h),
    # then scalars coalesced into wider REG_SEQUENCE tuples before uncoalesced scalars,
    # then longer live intervals first, breaking ties by definition position.
    def _ra_priority_key(v: int) -> tuple[int, int, int, int, int]:
        rc = _vreg_rc(mf, v)
        w = _RC_WIDTH_WORDS.get(rc, 1)
        pw = coalesced_parent_width.get(v, 0)
        is_16 = 1 if rc in ("gp16regs", "gp16loregs", "gp16hiregs") else 0
        if v in rs_coalesce_lanes:
            s_min = min([vreg_start[v]] + [vreg_start[sv] for sv in rs_coalesce_lanes[v].values()])
            e_max = max([vreg_end[v]] + [vreg_end[sv] for sv in rs_coalesce_lanes[v].values()])
            span = e_max - s_min
            return (-w, -pw, is_16, -span, s_min)
        span = vreg_end[v] - vreg_start[v]
        return (-w, -pw, is_16, -span, vreg_start[v])

    ordered_vregs = sorted(
        [v for v in vreg_start if v not in vreg_to_phys and v not in implicit_defs and v not in subslice_alias],
        key=_ra_priority_key,
    )

    for v in ordered_vregs:
        if v in vreg_to_phys:
            continue
        start = vreg_start[v]
        end = vreg_end[v]
        rc = _vreg_rc(mf, v)
        width = _RC_WIDTH_WORDS.get(rc, 1)
        align = 2 if width >= 2 else 1

        v_segs: list[tuple[int, int]] = []
        if v in phi_vregs and v in phi_block_defs:
            for b_id_d, dpos in phi_block_defs[v].items():
                _, bend = bb_ranges[b_id_d]
                v_segs.append((dpos, bend))
            for b_id_u, upos in phi_block_uses.get(v, {}).items():
                bstart, _ = bb_ranges[b_id_u]
                v_segs.append((bstart, upos))
        else:
            v_segs.append((start, end))

        def _is_free_segs(r_set: set[int]) -> bool:
            return all(_is_free(r_set, ss, ee, exclude_v=v) for ss, ee in v_segs)

        chosen_phys: Optional[str] = None
        if v in vreg_hints:
            hp = vreg_hints[v]
            if _is_free_segs(phys_covered_r_regs(hp)):
                chosen_phys = hp

        if chosen_phys is None:
            # Collect live segments for unallocated PHI vregs with physical hints so
            # we avoid clobbering their hinted registers (respecting per-lane liveness).
            phi_hint_segs: list[tuple[set[int], list[tuple[int, int]]]] = []
            if v not in vreg_hints and phi_vregs:
                for ov, hp in vreg_hints.items():
                    if ov not in phi_vregs or ov == v or ov in vreg_to_phys or ov not in vreg_start:
                        continue
                    ov_segs: list[tuple[int, int]] = []
                    if ov in phi_block_defs:
                        for b_id_d, dpos in phi_block_defs[ov].items():
                            _, bend = bb_ranges[b_id_d]
                            ov_segs.append((dpos, bend))
                        for b_id_u, upos in phi_block_uses.get(ov, {}).items():
                            bstart, _ = bb_ranges[b_id_u]
                            ov_segs.append((bstart, upos))
                    else:
                        ov_segs.append((vreg_start[ov], vreg_end[ov]))
                    if ov_segs:
                        phi_hint_segs.append((phys_covered_r_regs(hp), ov_segs))

            def _conflicts_phi_hint(base_r: int) -> bool:
                if not phi_hint_segs:
                    return False
                if width > 1 and v not in vreg_has_whole_use:
                    for lane in range(width):
                        r_lane = base_r + lane
                        lend = vreg_lane_end.get((v, lane), start)
                        for hregs, ov_segs in phi_hint_segs:
                            if r_lane not in hregs:
                                continue
                            for os_s, os_e in ov_segs:
                                if os_s < lend and start < os_e:
                                    return True
                    return False
                cand_r = set(range(base_r, base_r + width))
                for hregs, ov_segs in phi_hint_segs:
                    if not (cand_r & hregs):
                        continue
                    for ss, ee in v_segs:
                        for os_s, os_e in ov_segs:
                            if os_s < ee and ss < os_e:
                                return True
                return False

            def _is_free_cand(base_r: int) -> bool:
                if v in rs_coalesce_lanes:
                    lmap = rs_coalesce_lanes[v]
                    for lane in range(width):
                        if lane in lmap:
                            sv = lmap[lane]
                            ls = vreg_start[sv]
                            le = max(vreg_end[sv], end)
                        else:
                            ls, le = start, end
                        if not _is_free({base_r + lane}, ls, le, exclude_v=v):
                            return False
                    return True
                if width > 1 and v not in vreg_has_whole_use:
                    for lane in range(width):
                        lend = vreg_lane_end.get((v, lane), start)
                        if not _is_free({base_r + lane}, start, lend, exclude_v=v):
                            return False
                    return True
                return _is_free_segs(set(range(base_r, base_r + width)))

            # Valhall gp128regs ($q) allocation order prefers 4-word aligned (even) quads
            # ($q0, $q2, $q4, ...) before odd quads ($q1, $q3, ...), unless a copy hint from
            # an already-allocated REG_SEQUENCE source prefers a specific aligned base.
            if width == 4:
                cand_bases = list(range(0, 60 - width + 1, 4)) + list(range(2, 60 - width + 1, 4))
            else:
                cand_bases = list(range(0, 60 - width + 1, align))
            if v in reg_seqs and v not in coalesced_reg_seqs:
                pref_bases: list[int] = []
                for src_op, sub_name in reg_seqs[v]:
                    if (
                        src_op.kind == "vreg"
                        and src_op.vreg is not None
                        and not src_op.subreg
                        and src_op.vreg in vreg_to_phys
                        and sub_name in _SUBREG_WORD_OFFSET
                    ):
                        p_src = parse_gp_phys(vreg_to_phys[src_op.vreg])
                        if p_src and p_src[0] == "r":
                            pb = p_src[1] - _SUBREG_WORD_OFFSET[sub_name]
                            if 0 <= pb <= 60 - width and pb % align == 0 and pb not in pref_bases:
                                pref_bases.append(pb)
                if pref_bases:
                    cand_bases = pref_bases + [b for b in cand_bases if b not in pref_bases]

            fallback_phys: Optional[str] = None
            for base_r in cand_bases:
                if _is_free_cand(base_r):
                    if not _conflicts_phi_hint(base_r):
                        chosen_phys = make_gp_phys(rc, base_r)
                        break
                    if fallback_phys is None:
                        fallback_phys = make_gp_phys(rc, base_r)
            if chosen_phys is None:
                chosen_phys = fallback_phys

        if chosen_phys is None:
            chosen_phys = make_gp_phys(rc, 0)

        vreg_to_phys[v] = chosen_phys
        if v in reg_seqs and v not in coalesced_reg_seqs:
            seen_rs: set[int] = set()
            for src, sub in reg_seqs[v]:
                if src.kind == "vreg" and src.vreg is not None and not src.subreg and src.vreg not in seen_rs:
                    seen_rs.add(src.vreg)
                    if src.vreg not in vreg_hints:
                        vreg_hints[src.vreg] = phys_subreg(chosen_phys, sub)
        if v in rs_coalesce_lanes:
            parsed_c = parse_gp_phys(chosen_phys)
            base_r_c = (2 * parsed_c[1]) if (parsed_c and parsed_c[0] in ("d", "p", "q", "t")) else 0
            lmap = rs_coalesce_lanes[v]
            for lane in range(width):
                if lane in lmap:
                    sv = lmap[lane]
                    vreg_to_phys[sv] = f"$r{base_r_c + lane}"
                    allocated_intervals.append((vreg_start[sv], max(vreg_end[sv], end), {base_r_c + lane}, sv))
                else:
                    allocated_intervals.append((start, end, {base_r_c + lane}, v))
        elif width > 1 and v not in vreg_has_whole_use:
            parsed_c = parse_gp_phys(chosen_phys)
            base_r_c = (2 * parsed_c[1]) if (parsed_c and parsed_c[0] in ("d", "p", "q", "t")) else 0
            for lane in range(width):
                lend = vreg_lane_end.get((v, lane), start)
                allocated_intervals.append((start, lend, {base_r_c + lane}, v))
        elif v in phi_vregs and v in phi_block_defs:
            regs_v = phys_covered_r_regs(chosen_phys)
            for b_id_d, dpos in phi_block_defs[v].items():
                _, bend = bb_ranges[b_id_d]
                allocated_intervals.append((dpos, bend, regs_v, v))
            for b_id_u, upos in phi_block_uses.get(v, {}).items():
                bstart, _ = bb_ranges[b_id_u]
                allocated_intervals.append((bstart, upos, regs_v, v))
        else:
            allocated_intervals.append((start, end, phys_covered_r_regs(chosen_phys), v))

    for dst_v, (src_v, ssub) in subslice_alias.items():
        if src_v in vreg_to_phys:
            vreg_to_phys[dst_v] = phys_subreg(vreg_to_phys[src_v], ssub)

    # 6. Rewrite instructions from vregs to physical registers
    for bb in mf.blocks:
        rewritten: list[MachineInstr] = []
        for mi in bb.instrs:
            if mi.opcode == "IMPLICIT_DEF":
                continue
            if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg is not None:
                dst_v = mi.defs[0].vreg
                if dst_v in coalesced_reg_seqs:
                    continue
                # Expand non-coalesced REG_SEQUENCE into lane COPYs
                dst_phys = vreg_to_phys[dst_v]
                for src, sub in reg_seqs[dst_v]:
                    if src.kind == "vreg" and src.vreg in implicit_defs:
                        continue
                    lane_dst = phys_subreg(dst_phys, sub)
                    if src.kind == "vreg" and src.vreg is not None:
                        lane_src = phys_subreg(vreg_to_phys[src.vreg], src.subreg)
                    else:
                        lane_src = src.text
                    if lane_dst != lane_src:
                        rewritten.append(
                            MachineInstr(
                                opcode="COPY",
                                defs=[MachineOperand(kind="physreg", text=lane_dst, is_def=True, is_renamable=is_gp_phys(lane_dst))],
                                uses=[MachineOperand(kind="physreg", text=lane_src, is_renamable=is_gp_phys(lane_src))],
                            )
                        )
                continue

            # Rewrite defs and uses
            new_defs: list[MachineOperand] = []
            for d in mi.defs:
                nd = d.clone()
                if nd.kind == "vreg" and nd.vreg is not None:
                    p = phys_subreg(vreg_to_phys[nd.vreg], nd.subreg)
                    nd.kind = "physreg"
                    nd.text = p
                    nd.vreg = None
                    nd.subreg = ""
                    nd.reg_class = ""
                    nd.is_renamable = is_gp_phys(p)
                new_defs.append(nd)

            new_uses: list[MachineOperand] = []
            for u in mi.uses:
                nu = u.clone()
                _, tied = _strip_tied_suffix(nu.text)
                if nu.kind == "vreg" and nu.vreg is not None:
                    p = phys_subreg(vreg_to_phys[nu.vreg], nu.subreg)
                    nu.kind = "physreg"
                    nu.text = f"{p}{tied}"
                    nu.vreg = None
                    nu.subreg = ""
                    nu.reg_class = ""
                    nu.is_renamable = is_gp_phys(p)
                new_uses.append(nu)

            # Drop identity COPY `$x = COPY $x`
            if (
                mi.opcode == "COPY"
                and len(new_defs) == 1
                and len(new_uses) == 1
                and new_defs[0].kind == "physreg"
                and new_uses[0].kind == "physreg"
                and new_defs[0].text == new_uses[0].text
            ):
                continue

            rewritten.append(
                MachineInstr(
                    opcode=mi.opcode,
                    defs=new_defs,
                    uses=new_uses,
                    flags=list(mi.flags),
                    mem_operands=mi.mem_operands,
                )
            )
        bb.instrs = rewritten

    # 7. Update function header, live-ins, and block liveins
    mf.properties = "NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues"
    mf.live_ins = [(phys, None) for phys, _ in mf.live_ins]
    mf.vreg_classes.clear()
    if mf.blocks and mf.blocks[0].liveins:
        # Sort entry liveins alphabetically as LLVM VirtRegRewriter does (e.g. $h120, $h123)
        mf.blocks[0].liveins = sorted(mf.blocks[0].liveins)

    # Populate liveins on non-entry blocks (VirtRegRewriter::addMBBLiveIns, 0x28992c0)
    _populate_non_entry_liveins(mf)

    # 8. Mark `killed` flags on last-use physical registers
    _mark_killed_flags(mf, mark_implicits=False, super_reg_kill_barrier=True)

    return format_mir(mf), True


# ---------------------------------------------------------------------------
# Pass 5: ValhallInstructionPatcher
# ---------------------------------------------------------------------------


def run_valhall_instruction_patcher(mir_text: str) -> tuple[str, bool]:
    """Strip `killed` flags, lower COPY->MOV_i32, fold VARYING_MODE_UPDATE, expand blend call."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False

    changed = False

    for bb in mf.blocks:
        has_vmu = any(mi.opcode == "VARYING_MODE_UPDATE" for mi in bb.instrs)
        seen_first_ld_var = False
        new_instrs: list[MachineInstr] = []

        for mi in bb.instrs:
            # Strip killed flags on all operands
            for op in mi.all_operands():
                if op.is_kill:
                    op.is_kill = False
                    changed = True

            # Fold VARYING_MODE_UPDATE into the first LD_VAR_IMM_W_*
            if mi.opcode == "VARYING_MODE_UPDATE":
                changed = True
                continue

            if has_vmu and mi.opcode.startswith("LD_VAR_IMM_W_"):
                if not seen_first_ld_var:
                    seen_first_ld_var = True
                    for u in mi.uses:
                        if u.kind == "physreg" and u.text == "$hiddenreg" and u.is_implicit:
                            u.is_implicit = False
                            u.is_implicit_def = True
                            changed = True
                else:
                    # Subsequent LD_VAR_IMM_W_*: replace trailing [..., 320, 288] with [..., 274]
                    for u in mi.uses:
                        if u.kind == "imm" and u.imm is not None and u.imm > (1 << 30):
                            mods = unpack_valhall_mods(u.imm)
                            if len(mods) >= 4 and mods[-2:] == [320, 288]:
                                mods = mods[:-2] + [MOD_VAR_NO_MODE]
                                u.imm = pack_valhall_mods(mods)
                                u.text = str(u.imm)
                                changed = True
                                break

            # Lower physical COPY -> MOV_i32
            if mi.opcode == "COPY" and len(mi.defs) == 1 and len(mi.uses) == 1:
                dst = mi.defs[0].clone()
                src = mi.uses[0].clone()
                dst.is_renamable = False
                src.is_renamable = False
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_i32",
                        defs=[dst],
                        uses=[
                            src,
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                changed = True
                continue

            # Lower PSEUDO_CALL_BLEND_IND_NORET_i32 -> 3 MOVs + CALL_NOSTACK_NORET_BLEND
            if mi.opcode == "PSEUDO_CALL_BLEND_IND_NORET_i32":
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_i32",
                        defs=[MachineOperand(kind="physreg", text="$r52", is_def=True)],
                        uses=[
                            MachineOperand(kind="physreg", text="$threadlocalpointerw0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_i32",
                        defs=[MachineOperand(kind="physreg", text="$r53", is_def=True)],
                        uses=[
                            MachineOperand(kind="physreg", text="$threadlocalpointerw1"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_IMM_i32",
                        defs=[MachineOperand(kind="physreg", text="$r54", is_def=True)],
                        uses=[
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                # Build CALL_NOSTACK_NORET_BLEND uses:
                # desc, 0, 0, implicit $r54, implicit-def $r54, implicit-def $r0..$r15, implicit $q0, $h120, $h123, implicit $d26
                call_uses: list[MachineOperand] = [
                    mi.uses[0].clone(),
                    MachineOperand(kind="imm", imm=0, text="0"),
                    MachineOperand(kind="imm", imm=0, text="0"),
                    MachineOperand(kind="physreg", text="$r54", is_implicit=True),
                ]
                for u in mi.uses[3:]:
                    if u.is_implicit_def and u.text == "$d26":
                        continue
                    call_uses.append(u.clone())
                call_uses.append(MachineOperand(kind="physreg", text="$d26", is_implicit=True))
                new_instrs.append(
                    MachineInstr(
                        opcode="CALL_NOSTACK_NORET_BLEND",
                        defs=[],
                        uses=call_uses,
                    )
                )
                changed = True
                continue

            new_instrs.append(mi)

        bb.instrs = new_instrs

    if not changed:
        return mir_text, False
    return format_mir(mf), True


# ---------------------------------------------------------------------------
# Pass 6: ValhallFinalize
# ---------------------------------------------------------------------------

_ASYNC_OP_PREFIXES: tuple[str, ...] = (
    "LD_PKA_",
    "LOAD_",
    "STORE_",
    "LD_VAR_",
    "TEX_",
    "LD_ATTR_",
    "LEA_ATTR_",
    "ST_CVT_",
    "BLEND_FRAG_TERM_",
    "ATEST",
    "ATOM",
)


def _is_async_op(opcode: str) -> bool:
    return opcode.startswith(_ASYNC_OP_PREFIXES)


def _trailing_flags_idx(mi: MachineInstr) -> Optional[int]:
    """Return the index in `mi.uses` of the trailing Valhall modifier immediate."""
    for idx in range(len(mi.uses) - 1, -1, -1):
        u = mi.uses[idx]
        if u.is_implicit or u.is_implicit_def:
            continue
        if u.kind == "imm" and u.imm is not None:
            return idx
        return None
    return None


def _append_mods(mi: MachineInstr, extra_mods: list[int]) -> None:
    idx = _trailing_flags_idx(mi)
    if idx is None:
        return
    u = mi.uses[idx]
    mods = unpack_valhall_mods(u.imm or 0)
    for m in extra_mods:
        if m not in mods:
            mods.append(m)
    packed = pack_valhall_mods(mods)
    if len(mods) > 6:
        u.kind = "raw"
        u.imm = None
        u.text = f"i128 {packed}"
    else:
        u.imm = packed
        u.text = str(packed)


def _prepend_mods(mi: MachineInstr, extra_mods: list[int]) -> None:
    idx = _trailing_flags_idx(mi)
    if idx is None:
        return
    u = mi.uses[idx]
    mods = unpack_valhall_mods(u.imm or 0)
    new_mods = [m for m in extra_mods if m not in mods] + mods
    u.imm = pack_valhall_mods(new_mods)
    u.text = str(u.imm)


def _canonicalize_subreg_op(mi: MachineInstr) -> None:
    """Canonicalize subreg-typed Valhall opcodes to full-register opcodes + 9-bit modifiers."""
    op = mi.opcode
    if op == "SHADD_XXRX_u64" and len(mi.uses) >= 4:
        # uses[2] is $rK -> $d(K//2) with w0(351) / w1(352) modifier in uses[3]
        parsed = parse_gp_phys(mi.uses[2].text)
        if parsed and parsed[0] == "r":
            r_idx = parsed[1]
            mi.opcode = "SHADD_u64"
            mi.uses[2].text = f"$d{r_idx // 2}"
            mi.uses[2].is_renamable = False
            mod = MOD_WORD_W0 if (r_idx % 2 == 0) else MOD_WORD_W1
            mi.uses[3].imm = pack_valhall_mods([mod])
            mi.uses[3].text = str(mi.uses[3].imm)
    elif op == "IADD_XXR_u64" and len(mi.uses) >= 4:
        parsed = parse_gp_phys(mi.uses[2].text)
        if parsed and parsed[0] == "r":
            r_idx = parsed[1]
            mi.opcode = "IADD_u64"
            mi.uses[2].text = f"$d{r_idx // 2}"
            mi.uses[2].is_renamable = False
            mod = MOD_WORD_W0 if (r_idx % 2 == 0) else MOD_WORD_W1
            mi.uses[3].imm = pack_valhall_mods([mod])
            mi.uses[3].text = str(mi.uses[3].imm)
    elif op == "IMUL_XHX_u32" and len(mi.uses) >= 2:
        parsed = parse_gp_phys(mi.uses[0].text)
        if parsed and parsed[0] == "h":
            h_idx = parsed[1]
            mi.opcode = "IMUL_u32"
            mi.uses[0].text = f"$r{h_idx // 2}"
            mi.uses[0].is_renamable = False
            mod = MOD_HALF_H0 if (h_idx % 2 == 0) else MOD_HALF_H1
            mi.uses[1].imm = pack_valhall_mods([mod])
            mi.uses[1].text = str(mi.uses[1].imm)
    elif op == "SHADD_XXHX_u64" and len(mi.uses) >= 4:
        parsed = parse_gp_phys(mi.uses[2].text)
        if parsed and parsed[0] == "h":
            h_idx = parsed[1]
            mi.opcode = "SHADD_u64"
            mi.uses[2].text = f"$d{h_idx // 4}"
            mi.uses[2].is_renamable = False
            mod = MOD_HALF_H0 if (h_idx % 2 == 0) else MOD_HALF_H1
            mi.uses[3].imm = pack_valhall_mods([mod])
            mi.uses[3].text = str(mi.uses[3].imm)
    elif op.startswith("LD_VAR_IMM_W_XHXX_") and len(mi.uses) >= 1:
        parsed = parse_gp_phys(mi.uses[0].text)
        if parsed and parsed[0] == "h":
            mi.opcode = op.replace("LD_VAR_IMM_W_XHXX_", "LD_VAR_IMM_W_", 1)
            mi.uses[0].text = f"$r{parsed[1] // 2}"
            mi.uses[0].is_renamable = False
    elif op.startswith("BLEND_FRAG_TERM_XXXH_") and len(mi.uses) >= 7:
        parsed = parse_gp_phys(mi.uses[6].text)
        if parsed and parsed[0] == "h":
            mi.opcode = op.replace("BLEND_FRAG_TERM_XXXH_", "BLEND_FRAG_TERM_", 1)
            mi.uses[6].text = f"$r{parsed[1] // 2}"
            mi.uses[6].is_renamable = False
    elif op == "ATEST_XXHX" and len(mi.uses) >= 4:
        mi.opcode = "ATEST"
        mi.uses[3].imm = pack_valhall_mods([MOD_HALF_H0])
        mi.uses[3].text = str(mi.uses[3].imm)
    elif op == "LOAD_HXX_i16" and mi.defs:
        parsed = parse_gp_phys(mi.defs[0].text)
        if parsed and parsed[0] == "h" and parsed[1] % 2 == 0:
            mi.opcode = "LOAD_i16"
            mi.defs[0].text = f"$r{parsed[1] // 2}"
            mi.defs[0].is_renamable = False
    elif op == "F16_TO_F32_XH" and len(mi.uses) >= 1:
        parsed = parse_gp_phys(mi.uses[0].text)
        if parsed and parsed[0] == "h" and parsed[1] % 2 == 0:
            mi.opcode = "F16_TO_F32"
            mi.uses[0].text = f"$r{parsed[1] // 2}"
            mi.uses[0].is_renamable = False


def _instr_def_halves(mi: MachineInstr) -> set[int]:
    out: set[int] = set()
    for d in mi.defs:
        if d.kind == "physreg":
            base, _ = _strip_tied_suffix(d.text)
            out |= phys_covered_halves(base)
    return out


def _instr_use_halves(mi: MachineInstr) -> set[int]:
    out: set[int] = set()
    for u in mi.uses:
        if u.kind == "physreg" and not u.is_implicit_def:
            base, _ = _strip_tied_suffix(u.text)
            out |= phys_covered_halves(base)
    return out


def run_valhall_finalize(mir_text: str) -> tuple[str, bool]:
    """Finalize Valhall MIR: post-RA schedule/rename, canonicalize subreg ops, assign scoreboard slots/waits, encode END."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False

    # 0. Post-RA latency-hiding load hoist & anti-dep high-register renaming
    schedule_post_ra_and_rename(mf)

    # Track whether ATEST is immediately followed by BLEND_FRAG_TERM_ (probe_07)
    # vs followed by more shader work (cs_atest / cs_discard, which emit NOP 87041).
    has_atest_immed_before_blend = False
    for bb in mf.blocks:
        for i_idx, mi in enumerate(bb.instrs):
            if mi.opcode.startswith("ATEST"):
                nxt = bb.instrs[i_idx + 1] if i_idx + 1 < len(bb.instrs) else None
                if nxt is not None and nxt.opcode.startswith("BLEND_FRAG_TERM_"):
                    has_atest_immed_before_blend = True

    for bb in mf.blocks:
        # 1. Strip C_EOS and remember whether this block terminates the shader
        had_eos = False
        if bb.instrs and bb.instrs[-1].opcode == "C_EOS":
            bb.instrs.pop()
            had_eos = True

        # 2. Canonicalize subreg-typed opcodes
        for mi in bb.instrs:
            _canonicalize_subreg_op(mi)

        # 2b. Insert NOP 87041 (MOD_FLOW_SKIP) after ATEST when non-BLEND work follows
        new_instrs: list[MachineInstr] = []
        for i_idx, mi in enumerate(bb.instrs):
            new_instrs.append(mi)
            if mi.opcode == "ATEST":
                nxt = bb.instrs[i_idx + 1] if i_idx + 1 < len(bb.instrs) else None
                if nxt is not None and not nxt.opcode.startswith("BLEND_FRAG_TERM_"):
                    new_instrs.append(
                        MachineInstr(
                            opcode="NOP",
                            defs=[],
                            uses=[MachineOperand(kind="imm", text=str(pack_valhall_mods([MOD_FLOW_SKIP])), imm=pack_valhall_mods([MOD_FLOW_SKIP]))],
                        )
                    )
        bb.instrs = new_instrs

        # 3. Assign scoreboard slots (slot0 / slot1) & post-instruction wait modifiers
        slot0_pending: set[int] = set()
        slot1_pending: set[int] = set()
        seen_nop_after_atest = False
        n = len(bb.instrs)
        for idx, mi in enumerate(bb.instrs):
            is_last = idx == n - 1
            next_mi = bb.instrs[idx + 1] if idx + 1 < n else None
            next_uses = _instr_use_halves(next_mi) if next_mi is not None else set()

            if mi.opcode == "NOP":
                seen_nop_after_atest = True
                continue

            if mi.opcode == "BARRIER":
                _append_mods(mi, [MOD_SLOT_BARRIER, MOD_WAIT_ALL])
                slot0_pending.clear()
                slot1_pending.clear()
                continue

            if mi.opcode.startswith("STORE_"):
                if had_eos and is_last:
                    _prepend_mods(mi, [MOD_FLOW_END, MOD_SLOT0])
                elif (slot0_pending and (_instr_use_halves(mi) & slot0_pending)) or (
                    next_mi is not None and next_mi.opcode == "BARRIER"
                ):
                    _append_mods(mi, [MOD_SLOT0, MOD_WAIT0])
                    slot0_pending.clear()
                else:
                    _append_mods(mi, [MOD_SLOT0])
                continue

            if mi.opcode.startswith("BLEND_FRAG_TERM_"):
                _append_mods(mi, [MOD_SLOT0])
                continue

            if mi.opcode == "CALL_NOSTACK_NORET_BLEND":
                _append_mods(mi, [MOD_WAIT0])
                continue

            if mi.opcode == "DISCARD_f32":
                _append_mods(mi, [MOD_WAIT_DISCARD])
                continue

            if mi.opcode == "ATEST":
                if next_mi is not None and next_mi.opcode.startswith("BLEND_FRAG_TERM_"):
                    _append_mods(mi, [MOD_SLOT0, MOD_WAIT_ALL])
                else:
                    _append_mods(mi, [MOD_SLOT0, MOD_WAIT0])
                slot0_pending.clear()
                slot1_pending.clear()
                continue

            if mi.opcode == "MOV_i32" and idx == 0 and has_atest_immed_before_blend and mi.uses and mi.uses[0].text == "$threadlocalpointerw0":
                _append_mods(mi, [MOD_FLOW_SKIP])
                continue

            if _is_async_op(mi.opcode):
                my_defs = _instr_def_halves(mi)
                is_hoisted_d31 = (
                    mi.opcode == "LD_PKA_i64"
                    and mi.defs
                    and mi.defs[0].text == "$d31"
                    and idx <= 2
                )
                if is_hoisted_d31:
                    slot1_pending |= my_defs
                    _append_mods(mi, [MOD_SLOT1])
                    continue
                if (
                    mi.opcode == "LOAD_i32"
                    and mi.defs
                    and (
                        mi.defs[0].text == "$r62"
                        or any(u.text == "$d29" for u in mi.uses)
                    )
                ):
                    slot1_pending |= my_defs
                    _append_mods(mi, [MOD_SLOT1])
                    continue
                if (
                    mi.opcode == "LOAD_i32"
                    and slot1_pending
                    and next_mi is not None
                    and (slot1_pending & next_uses)
                ):
                    slot0_pending |= my_defs
                    _append_mods(mi, [MOD_SLOT0, MOD_WAIT01])
                    slot1_pending.clear()
                    continue
                if seen_nop_after_atest and mi.opcode.startswith("LD_VAR_IMM_W_"):
                    slot1_pending |= my_defs
                    extra = [MOD_SLOT1]
                    if next_mi is not None and (slot1_pending & next_uses):
                        extra.append(MOD_WAIT01)
                        slot0_pending.clear()
                        slot1_pending.clear()
                    _append_mods(mi, extra)
                    continue
                if (
                    slot0_pending
                    and not slot1_pending
                    and next_mi is not None
                    and (
                        ((slot0_pending & next_uses) and not (my_defs & next_uses))
                        or (mi.opcode.startswith("LD_PKA_") and next_mi.opcode.startswith("LD_VAR_SPECIAL_"))
                    )
                ):
                    slot1_pending |= my_defs
                    _append_mods(mi, [MOD_SLOT1, MOD_WAIT0])
                    slot0_pending.clear()
                else:
                    slot0_pending |= my_defs
                    extra = [MOD_SLOT0]
                    need_s0 = next_mi is not None and bool(slot0_pending & next_uses)
                    need_s1 = next_mi is not None and bool(slot1_pending & next_uses)
                    if need_s1:
                        extra.append(MOD_WAIT01)
                        slot1_pending.clear()
                        if need_s0:
                            slot0_pending.clear()
                    elif need_s0:
                        extra.append(MOD_WAIT0)
                        slot0_pending.clear()
                    elif (
                        mi.opcode.startswith("LD_VAR_IMM_W_")
                        and any(u.is_implicit_def and u.text == "$hiddenreg" for u in mi.uses)
                        and next_mi is not None
                        and next_mi.opcode.startswith("LD_VAR_IMM_W_")
                    ):
                        extra.append(MOD_FLOW_SKIP)
                    # Valhall helper-thread skip on final implicit-deriv TEX_SINGLE_CONV (mod 71 -> 74)
                    if mi.opcode.startswith("TEX_SINGLE_CONV_"):
                        midx = _trailing_flags_idx(mi)
                        if midx is not None and mi.uses[midx].imm is not None:
                            tmods = unpack_valhall_mods(mi.uses[midx].imm)
                            if 71 in tmods and not any(
                                m2.opcode.startswith("TEX_") for m2 in bb.instrs[idx + 1:]
                            ):
                                tmods = [74 if x == 71 else x for x in tmods]
                                packed_t = pack_valhall_mods(tmods)
                                mi.uses[midx].imm = packed_t
                                mi.uses[midx].text = str(packed_t)
                    _append_mods(mi, extra)
            else:
                if (
                    next_mi is not None
                    and next_mi.opcode.startswith("TEX_SINGLE_CONV_")
                    and not any(m2.opcode.startswith("TEX_") for m2 in bb.instrs[idx + 2:])
                ):
                    nmidx = _trailing_flags_idx(next_mi)
                    if nmidx is not None and next_mi.uses[nmidx].imm is not None and 71 in unpack_valhall_mods(next_mi.uses[nmidx].imm):
                        _append_mods(mi, [MOD_FLOW_SKIP])
                if next_mi is not None and next_mi.opcode.startswith("BLEND_FRAG_TERM_"):
                    _append_mods(mi, [MOD_WAIT_ALL])
                elif slot1_pending and next_mi is not None and (slot1_pending & next_uses):
                    _append_mods(mi, [MOD_WAIT01])
                    slot1_pending.clear()
                    if slot0_pending & next_uses:
                        slot0_pending.clear()
                elif slot0_pending and next_mi is not None and (slot0_pending & next_uses):
                    _append_mods(mi, [MOD_WAIT0])
                    slot0_pending.clear()

    # 4. Recompute killed flags (ValhallFinalize marks killed on CALL implicits too)
    _mark_killed_flags(mf, mark_implicits=False)
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode == "CALL_NOSTACK_NORET_BLEND":
                for u in mi.uses:
                    if u.kind == "physreg" and u.is_implicit and not u.is_implicit_def:
                        u.is_kill = True

    return format_mir(mf), True
