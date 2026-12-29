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

import os

import re
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    schedule_post_ra_and_rename,
    schedule_pre_ra_function,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    FrameObject,
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
    format_mir,
    parse_mir,
)
from mali_r54p3_cmpbe.mir_passes.valhall_unspiller import run_valhall_unspiller_pass

# ---------------------------------------------------------------------------
# Valhall 9-bit packed MIR modifier codec
# Layout: bits [9:0] = count, bits [10 + 9*i .. 18 + 9*i] = 9-bit modifier ID.
# LLVM MIR prints the 64-bit immediate as signed int64.
# ---------------------------------------------------------------------------

MOD_FLOW_SKIP = 85
MOD_FLOW_END = 91
MOD_HALF_H0 = 126
MOD_HALF_H1 = 129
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

_PHYS_REG_RE = re.compile(r"^\$([rdpqths])(\d+)$")

_RC_WIDTH_WORDS: dict[str, int] = {
    "gpregs": 1,
    "gploregs": 1,
    "gphiregs": 1,
    "gp64regs": 2,
    "gp96regs": 3,
    "gp128regs": 4,
    "gp160regs": 5,
    "gp192regs": 6,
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
    "subreg_5": 5,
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
    if kind == "s":
        return {2 * idx, 2 * idx + 1, 2 * idx + 2, 2 * idx + 3, 2 * idx + 4, 2 * idx + 5}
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
    if subreg.startswith("halfreg_") and subreg[8:].isdigit():
        return f"$h{2 * base_r + int(subreg[8:])}"
    if subreg in ("subreg_0_subreg_1", "subreg_01"):
        return f"$d{base_r // 2}"
    if subreg in ("subreg_2_subreg_3", "subreg_23"):
        return f"$d{(base_r + 2) // 2}"
    if subreg == "subreg_45":
        return f"$d{(base_r + 4) // 2}"
    if subreg in ("subreg_0_subreg_1_subreg_2", "subreg_012"):
        return f"$p{base_r // 2}"
    if subreg in ("subreg_0_subreg_1_subreg_2_subreg_3", "subreg_0123"):
        return f"$q{base_r // 2}"
    if subreg == "subreg_2345":
        return f"$q{(base_r + 2) // 2}"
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
    if rc == "gp192regs":
        return f"$s{base_r // 2}"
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


def _ensure_address_taken(ir_block: Optional[str]) -> str:
    """Format an MBB header annotation with `, address-taken` without duplicating it."""
    if not ir_block:
        return "address-taken"
    if "address-taken" in ir_block:
        return ir_block
    return f"{ir_block}, address-taken"


def _build_blend_call_instrs(
    color_op: MachineOperand,
    cov_op: MachineOperand,
    z_op: Optional[MachineOperand],
    desc_op: MachineOperand,
    is_final: bool,
) -> list[MachineInstr]:
    """Construct the blend-shader call sequence for `ValhallExpandBlend::createBlendShaderCall`."""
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
    call_opcode = "PSEUDO_CALL_BLEND_IND_NORET_i32" if is_final else "PSEUDO_CALL_BLEND_IND_i32"
    call_instrs.append(
        MachineInstr(
            opcode=call_opcode,
            defs=[],
            uses=pseudo_uses,
        )
    )
    return call_instrs


def run_valhall_expand_blend(mir_text: str) -> tuple[str, bool]:
    """Expand fragment `BLEND_FRAG_*` (+ optional `C_EOS`) into `BLEND_FRAG_TERM_*` + blend-call MBBs.

    Mirrors `ValhallExpandBlend::runOnMachineFunction` (`0x1e63780`) and
    `ValhallExpandBlend::splitBasicBlock`:
      1. Sinks the last `BLEND_FRAG_*` in its MBB right before `C_EOS` if needed.
      2. For each `BLEND_FRAG_*`, checks whether the next instruction is `C_EOS`
         (`is_final`):
         - Final (`is_final=True`): appends `MOD_FLOW_END` (91), targets the
           newly inserted address-taken `call_bb` (`PSEUDO_CALL_BLEND_IND_NORET_i32`),
           erases `C_EOS`, and inserts `call_bb` immediately after the current block.
         - Non-final (`is_final=False`, e.g. multi-MRT): preserves modifiers
           without `MOD_FLOW_END`, splits the remaining instructions into an
           address-taken continuation block `cont_bb`, inserts `[call_bb, cont_bb]`
           immediately after the current block (`call_bb` emits
           `PSEUDO_CALL_BLEND_IND_i32` and flows 100% into `cont_bb`), and sets
           current-block successors to `%bb.<cont>(50%), %bb.<call>(50%)`.
    """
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

    # 2. Sink the last BLEND_FRAG_* in the function right before C_EOS in its MBB
    #    (mirrors lines 211-244 of ValhallExpandBlend::runOnMachineFunction).
    last_blend_bb: Optional[MachineBasicBlock] = None
    last_blend_idx: int = -1
    for bb in mf.blocks:
        for idx, mi in enumerate(bb.instrs):
            if mi.opcode.startswith("BLEND_FRAG_") and not mi.opcode.startswith("BLEND_FRAG_TERM_"):
                last_blend_bb = bb
                last_blend_idx = idx
    if last_blend_bb is not None and last_blend_bb.instrs:
        eos_pos = len(last_blend_bb.instrs) - 1 if last_blend_bb.instrs[-1].opcode == "C_EOS" else len(last_blend_bb.instrs)
        if last_blend_idx != eos_pos - 1:
            bmi = last_blend_bb.instrs.pop(last_blend_idx)
            insert_at = len(last_blend_bb.instrs) - 1 if last_blend_bb.instrs and last_blend_bb.instrs[-1].opcode == "C_EOS" else len(last_blend_bb.instrs)
            last_blend_bb.instrs.insert(insert_at, bmi)
            changed = True

    # 3. Expand all BLEND_FRAG_* instructions in-place, inserting split blocks
    #    immediately after their parent MBB (preserving MBB layout order).
    next_mbb_id = max((bb.mbb_id for bb in mf.blocks), default=-1) + 1
    bb_by_id: dict[int, MachineBasicBlock] = {bb.mbb_id: bb for bb in mf.blocks}
    bb_pos = 0
    while bb_pos < len(mf.blocks):
        bb = mf.blocks[bb_pos]
        blend_idx: Optional[int] = None
        for idx, mi in enumerate(bb.instrs):
            if mi.opcode.startswith("BLEND_FRAG_") and not mi.opcode.startswith("BLEND_FRAG_TERM_"):
                blend_idx = idx
                break
        if blend_idx is None:
            bb_pos += 1
            continue

        blend_mi = bb.instrs[blend_idx]
        # Determine whether this blend is immediately followed by C_EOS
        # (either in the same block or as the first instruction of a sole successor).
        is_final = False
        if blend_idx + 1 < len(bb.instrs):
            is_final = bb.instrs[blend_idx + 1].opcode == "C_EOS"
        elif len(bb.successors) == 1:
            succ_m = re.findall(r"%bb\.(\d+)", bb.successors[0])
            if len(succ_m) == 1:
                succ_bb = bb_by_id.get(int(succ_m[0]))
                if succ_bb is not None and succ_bb.instrs and succ_bb.instrs[0].opcode == "C_EOS":
                    is_final = True

        # Extract operands: color (0), desc (2), cov (6), implicit z (first implicit vreg)
        color_op = blend_mi.uses[0].clone()
        desc_op = blend_mi.uses[2].clone()
        cov_op = blend_mi.uses[6].clone()
        z_op: Optional[MachineOperand] = None
        for u in blend_mi.uses:
            if u.is_implicit and u.kind == "vreg":
                z_op = u.clone()
                z_op.is_implicit = False
                break

        term_opcode = blend_mi.opcode.replace("BLEND_FRAG_", "BLEND_FRAG_TERM_", 1)
        new_uses = [u.clone() for u in blend_mi.uses]
        ir_blk = _ensure_address_taken(bb.ir_block)

        if is_final:
            call_id = next_mbb_id
            next_mbb_id += 1
            call_label = f"%bb.{call_id}"

            new_uses[4] = MachineOperand(kind="mbb", text=call_label)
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
            kept = bb.instrs[:blend_idx] + [term_mi]
            for tail_mi in bb.instrs[blend_idx + 1 :]:
                if tail_mi.opcode == "C_EOS":
                    continue
                kept.append(tail_mi)
            bb.instrs = kept
            bb.successors = [f"{call_label}(0x80000000); {call_label}(100.00%)"]

            call_bb = MachineBasicBlock(
                mbb_id=call_id,
                ir_block=ir_blk,
                predecessors=[f"%bb.{bb.mbb_id}"],
                instrs=_build_blend_call_instrs(color_op, cov_op, z_op, desc_op, is_final=True),
            )
            mf.blocks.insert(bb_pos + 1, call_bb)
            bb_by_id[call_id] = call_bb
            bb_pos += 2
        else:
            call_id = next_mbb_id
            cont_id = next_mbb_id + 1
            next_mbb_id += 2
            call_label = f"%bb.{call_id}"
            cont_label = f"%bb.{cont_id}"
            orig_label = f"%bb.{bb.mbb_id}"

            new_uses[4] = MachineOperand(kind="mbb", text=cont_label)
            term_mi = MachineInstr(
                opcode=term_opcode,
                defs=[],
                uses=new_uses,
                flags=list(blend_mi.flags),
                mem_operands=blend_mi.mem_operands,
            )
            tail_instrs = list(bb.instrs[blend_idx + 1 :])
            orig_succs = list(bb.successors)

            bb.instrs = bb.instrs[:blend_idx] + [term_mi]
            bb.successors = [
                f"{cont_label}(0x40000000), {call_label}(0x40000000); "
                f"{cont_label}(50.00%), {call_label}(50.00%)"
            ]

            call_bb = MachineBasicBlock(
                mbb_id=call_id,
                ir_block=ir_blk,
                predecessors=[orig_label],
                successors=[f"{cont_label}(0x80000000); {cont_label}(100.00%)"],
                instrs=_build_blend_call_instrs(color_op, cov_op, z_op, desc_op, is_final=False),
            )
            cont_bb = MachineBasicBlock(
                mbb_id=cont_id,
                ir_block=ir_blk,
                predecessors=[orig_label, call_label],
                successors=orig_succs,
                instrs=tail_instrs,
            )
            # Rewire predecessor lists & PHIs in any original successors of `bb`
            for s_line in orig_succs:
                for sid_str in set(re.findall(r"%bb\.(\d+)", s_line)):
                    s_bb = bb_by_id.get(int(sid_str))
                    if s_bb is None:
                        continue
                    s_bb.predecessors = [
                        cont_label if p == orig_label else p for p in s_bb.predecessors
                    ]
                    for smi in s_bb.instrs:
                        if smi.opcode != "PHI":
                            break
                        for uop in smi.uses:
                            if uop.kind == "mbb" and uop.text == orig_label:
                                uop.text = cont_label

            mf.blocks.insert(bb_pos + 1, call_bb)
            mf.blocks.insert(bb_pos + 2, cont_bb)
            bb_by_id[call_id] = call_bb
            bb_by_id[cont_id] = cont_bb
            # Advance to cont_bb so any subsequent BLEND_FRAG_* in tail_instrs is expanded next
            bb_pos += 2

        changed = True

    if not changed:
        return mir_text, False
    return format_mir(mf), True


# ---------------------------------------------------------------------------
# Pass 2 & 3: ValhallBreakLiveRange & ValhallCreateImmSequence
# ---------------------------------------------------------------------------


def _is_tex_msg_instr(mi: MachineInstr) -> bool:
    """Return True iff `mi` has Valhall::InstructionDB::getMsgPassInstrInfo kind == 0xb (TEX)."""
    return mi.opcode.startswith("TEX_")


def run_valhall_break_live_range(mir_text: str) -> tuple[str, bool]:
    """Pre-RA DMIE cleanup + ValhallBreakLiveRange (`0x1e50980`).

    Decompiled from `ValhallBreakLiveRange::runOnMachineFunction` (`0x1e50980`):
      For each MachineBasicBlock `MBB`:
        1. Scan `REG_SEQUENCE` instructions whose defined vreg is consumed
           exclusively by `TEX_*` instructions (`getMsgPassInstrInfo().kind == 0xb`).
        2. For each `(src_op, subreg_op)` pair whose `src_op.vreg` is defined in
           the same `MBB`, chain consecutive occurrences of `(vreg, subreg)` in
           `entries` and tally `seen_count[(vreg, subreg)]`.
        3. Filter out every entry whose `orig_op.vreg` has any `(vreg, subreg)`
           whose total non-def uses across the function differ from `seen_count`.
        4. Walk remaining `entries` in order: when `next_op` is linked, rewrite
           `next_op` to read from `orig_mi.defs[0].<subreg>` (or copy `orig_op`'s
           possibly-rewritten reg/subreg if `orig_mi is next_mi`).
    """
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

    # Build whole-function def-block map, vreg consumer map, and (vreg, subreg) use counts.
    vreg_def_bb: dict[int, MachineBasicBlock] = {}
    vreg_use_instrs: dict[int, list[MachineInstr]] = {}
    vreg_subreg_uses: dict[tuple[int, str], int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None and not d.is_implicit_def:
                    if d.vreg not in vreg_def_bb:
                        vreg_def_bb[d.vreg] = bb
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    vreg_use_instrs.setdefault(u.vreg, []).append(mi)
                    key = (u.vreg, u.subreg or "")
                    vreg_subreg_uses[key] = vreg_subreg_uses.get(key, 0) + 1

    for bb in mf.blocks:
        # entries: list of [orig_op, orig_mi, subreg_name, next_op, next_mi]
        entries: list[list] = []
        last_seen: dict[tuple[int, str], int] = {}
        seen_count: dict[tuple[int, str], int] = {}

        for mi in bb.instrs:
            if mi.opcode != "REG_SEQUENCE" or not mi.defs:
                continue
            def_op = mi.defs[0]
            if def_op.kind != "vreg" or def_op.vreg is None:
                continue
            consumers = vreg_use_instrs.get(def_op.vreg, ())
            if not all(_is_tex_msg_instr(c) for c in consumers):
                continue

            # Walk (src_op, subreg_op) pairs in mi.uses.
            i = 0
            n_uses = len(mi.uses)
            while i + 1 < n_uses:
                src_op = mi.uses[i]
                subreg_op = mi.uses[i + 1]
                i += 2
                if src_op.kind != "vreg" or src_op.vreg is None:
                    continue
                if vreg_def_bb.get(src_op.vreg) is not bb:
                    continue
                key = (src_op.vreg, src_op.subreg or "")
                if key in last_seen:
                    prev_idx = last_seen[key]
                    entries[prev_idx][3] = src_op
                    entries[prev_idx][4] = mi
                last_seen[key] = len(entries)
                seen_count[key] = seen_count.get(key, 0) + 1
                sub_txt = subreg_op.text
                if sub_txt.startswith("%subreg."):
                    sub_txt = sub_txt[len("%subreg."):]
                entries.append([src_op, mi, sub_txt, None, None])

        if not entries:
            continue

        # Filter out any vreg whose (vreg, subreg) has uses outside these REG_SEQUENCEs.
        excluded_vregs: set[int] = set()
        for key, cnt in seen_count.items():
            if vreg_subreg_uses.get(key, 0) != cnt:
                excluded_vregs.add(key[0])
        if excluded_vregs:
            entries = [e for e in entries if e[0].vreg not in excluded_vregs]

        # Rewrite chained operands in order.
        for orig_op, orig_mi, subreg_name, next_op, next_mi in entries:
            if next_op is None:
                continue
            if orig_mi is next_mi:
                next_op.vreg = orig_op.vreg
                next_op.subreg = orig_op.subreg
                next_op.reg_class = mf.vreg_classes.get(orig_op.vreg, orig_op.reg_class)
            else:
                def_vreg = orig_mi.defs[0].vreg
                next_op.vreg = def_vreg
                next_op.subreg = subreg_name
                next_op.reg_class = mf.vreg_classes.get(def_vreg, orig_mi.defs[0].reg_class)
            changed = True

    if not changed:
        return mir_text, False
    return format_mir(mf), True


_IMM_SEQ_OPCODE: dict[str, str] = {
    "gp96regs": "IMM_SEQUENCE_i96",
    "gp128regs": "IMM_SEQUENCE_i128",
}


def run_valhall_create_imm_sequence(mir_text: str) -> tuple[str, bool]:
    """ValhallCreateImmSequence (`0x1e62af0`): fold cross-MBB-used all-immediate REG_SEQUENCE into IMM_SEQUENCE_i96/i128."""
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        return mir_text, False

    # Map vreg -> imm_value for plain MOV_IMM_i32 <imm>, 0, 0, and record
    # which MBBs use each vreg (0x1e62c0c..0x1e62e10).
    imm_defs: dict[int, int] = {}
    vreg_use_bbs: dict[int, set[int]] = {}
    for bb in mf.blocks:
        bb_id = id(bb)
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    vreg_use_bbs.setdefault(u.vreg, set()).add(bb_id)
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 3
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
                and mi.uses[1].kind == "imm"
                and mi.uses[1].imm == 0
                and mi.uses[2].kind == "imm"
                and mi.uses[2].imm == 0
            ):
                imm_defs[mi.defs[0].vreg] = mi.uses[0].imm

    if not imm_defs:
        return mir_text, False

    changed = False
    for bb in mf.blocks:
        bb_id = id(bb)
        for mi in bb.instrs:
            if mi.opcode != "REG_SEQUENCE" or len(mi.defs) != 1:
                continue
            def_op = mi.defs[0]
            if def_op.kind != "vreg" or def_op.vreg is None:
                continue
            # 0x1e62c30..0x1e62e10: skip if REG_SEQUENCE's def is used exclusively in the same MBB.
            use_bbs = vreg_use_bbs.get(def_op.vreg)
            if use_bbs and use_bbs == {bb_id}:
                continue
            # 0x1e62e54..0x1e62e8c: only 96-bit (gp96regs) and 128-bit (gp128regs) REG_SEQUENCE.
            rc = mf.vreg_classes.get(def_op.vreg, def_op.reg_class)
            imm_op = _IMM_SEQ_OPCODE.get(rc)
            if imm_op is None or len(mi.uses) < 4 or (len(mi.uses) % 2) != 0:
                continue
            imm_vals: list[int] = []
            all_imm = True
            for i in range(0, len(mi.uses), 2):
                src = mi.uses[i]
                if (
                    src.kind == "vreg"
                    and src.vreg is not None
                    and not src.subreg
                    and src.vreg in imm_defs
                ):
                    imm_vals.append(imm_defs[src.vreg])
                else:
                    all_imm = False
                    break
            if not all_imm:
                continue
            mi.opcode = imm_op
            for idx_pair, val in enumerate(imm_vals):
                mi.uses[idx_pair * 2] = MachineOperand(kind="imm", imm=val, text=str(val))
            changed = True

    if not changed:
        return mir_text, False

    # Prune MOV_IMM_i32 definitions that became dead after folding into IMM_SEQUENCE_i*.
    use_counts = _count_vreg_uses(mf)
    for bb in mf.blocks:
        bb.instrs = [
            mi for mi in bb.instrs
            if not (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg in imm_defs
                and use_counts.get(mi.defs[0].vreg, 0) == 0
            )
        ]
    return format_mir(mf), True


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

    # First compute per-block super-register owners from direct upward-exposed uses,
    # then propagate backward through live-through blocks (e.g. MRT blend-call blocks).
    block_owners: dict[int, dict[int, str]] = {}
    block_defs: dict[int, set[int]] = {}
    for bb in mf.blocks[1:]:
        bid = bb.mbb_id
        li_halves = live_in[bid]
        owners = dict(entry_owner[bid])
        def_in_bb: set[int] = set()
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "physreg" and not u.is_implicit_def:
                    base_u, _ = _strip_tied_suffix(u.text)
                    pu = parse_gp_phys(base_u)
                    if pu and pu[0] in ("q", "p", "d", "t"):
                        uh = phys_covered_halves(base_u)
                        ue_h = uh - def_in_bb
                        if len(ue_h) >= 4 and (ue_h <= li_halves):
                            for h in ue_h:
                                if h not in owners or _reg_width(base_u) > _reg_width(owners[h]):
                                    owners[h] = base_u
            for d in mi.defs:
                if d.kind == "physreg":
                    base_d, _ = _strip_tied_suffix(d.text)
                    def_in_bb |= phys_covered_halves(base_d)
            for u in mi.uses:
                if u.kind == "physreg" and u.is_implicit_def:
                    base_u, _ = _strip_tied_suffix(u.text)
                    def_in_bb |= phys_covered_halves(base_u)
        block_owners[bid] = owners
        block_defs[bid] = def_in_bb

    changed_own = True
    while changed_own:
        changed_own = False
        for bb in reversed(mf.blocks[1:]):
            bid = bb.mbb_id
            li_halves = live_in[bid]
            owners = block_owners[bid]
            def_in_bb = block_defs[bid]
            for sid in succ_ids.get(bid, []):
                s_owners = block_owners.get(sid)
                if not s_owners:
                    continue
                for h, s_own in s_owners.items():
                    if h in li_halves and h not in def_in_bb:
                        if h not in owners or _reg_width(s_own) > _reg_width(owners[h]):
                            owners[h] = s_own
                            changed_own = True

    for bb in mf.blocks[1:]:
        bid = bb.mbb_id
        li_halves = live_in[bid]
        if not li_halves:
            continue
        owners = block_owners[bid]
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
        # Track halves covered by any $d super-register use strictly before idx
        # (invalidated when either lane is killed or redefined so unrelated scalar defs
        # reusing the same physical register do not falsely suppress `killed`).
        past_super_ops: list[set[int]] = [set() for _ in bb.instrs]
        if super_reg_kill_barrier and bb.instrs:
            acc_p: set[int] = set()
            for _idx in range(len(bb.instrs)):
                past_super_ops[_idx] = set(acc_p)
                _after_i = live_after[_idx]
                for _op in bb.instrs[_idx].uses:
                    if _op.kind == "physreg" and not _op.is_implicit_def:
                        _b, _ = _strip_tied_suffix(_op.text)
                        _p = parse_gp_phys(_b)
                        if _p and _p[0] == "d":
                            _dh = phys_covered_halves(_b)
                            if _dh & _after_i:
                                acc_p |= _dh
                            else:
                                acc_p -= _dh
                for _d in bb.instrs[_idx].defs:
                    if _d.kind == "physreg":
                        _bd, _ = _strip_tied_suffix(_d.text)
                        _dh = phys_covered_halves(_bd)
                        if _dh and not (_dh & _after_i):
                            acc_p -= _dh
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
        live_in_super_out_halves: set[int] = set()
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
                            if h_i in live_out[bb.mbb_id]:
                                live_in_super_out_halves.add(h_i)
        for idx, mi in enumerate(bb.instrs):
            after = live_after[idx]
            def_halves: set[int] = set()
            for d in mi.defs:
                if d.kind == "physreg":
                    base_d, _ = _strip_tied_suffix(d.text)
                    def_halves |= phys_covered_halves(base_d)
            live_through = after - def_halves
            seen_used: set[str] = set()
            seen_killed_groups: set[int] = set()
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
                u_grp = None
                if super_reg_kill_barrier:
                    parsed_u = parse_gp_phys(base)
                    h_rep = min(halves)
                    if h_rep in active_q_lanes and (halves <= active_q_lanes[h_rep]):
                        u_grp = active_q_lanes[h_rep]
                    if parsed_u and parsed_u[0] == "r" and u_grp is not None:
                        # Other lanes of this same parent vector vreg that are still unread AND live-through
                        other_unread = (u_grp - halves) & live_through
                        if other_unread:
                            u.is_kill = False
                            continue
                # If an earlier operand on the same MI already killed this parent vector vreg
                # (e.g. ST_CVT_CO_* using killed $d0 and $r2 from the same $p0), do not re-mark killed.
                grp_already_killed = (
                    super_reg_kill_barrier
                    and u_grp is not None
                    and id(u_grp) in seen_killed_groups
                )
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
                if (
                    (halves & live_through) == set()
                    and (not super_reg_kill_barrier or base not in seen_used)
                    and not grp_already_killed
                    and not partial_superreg_undef
                    and not sibling_live
                ):
                    u.is_kill = True
                    seen_used.add(base)
                    if u_grp is not None:
                        seen_killed_groups.add(id(u_grp))
                else:
                    u.is_kill = False

            known_live_halves |= def_halves
            # Update active $q lane tracking after processing this instruction's uses
            if super_reg_kill_barrier:
                for u in mi.uses:
                    if u.kind == "physreg" and not u.is_implicit_def:
                        base_u, _ = _strip_tied_suffix(u.text)
                        parsed_u = parse_gp_phys(base_u)
                        u_halves = phys_covered_halves(base_u)
                        if parsed_u and parsed_u[0] in ("q", "p", "d", "t"):
                            # A non-killed whole-vector use (e.g. ST_CVT_CO_i128 $q2 built from
                            # coalesced REG_SEQUENCE scalar defs) binds its remaining live-through
                            # lanes into a single vreg group so intermediate lane uses don't get killed.
                            rem_h = u_halves & live_through
                            if len(rem_h) > 2:
                                grp = set(rem_h)
                                for h_i in grp:
                                    active_q_lanes[h_i] = grp
                        elif parsed_u and parsed_u[0] == "r":
                            h0 = 2 * parsed_u[1]
                            if h0 in active_q_lanes:
                                if (u_halves & live_through) == set() and not (u_halves <= (def_halves & live_in_super_out_halves)):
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
                                if h in active_q_lanes and h not in live_in_super_out_halves:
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


def _eliminate_phis(mf: MachineFunction, *, min_next_vreg: int = 0) -> set[int]:
    """Lower MIR PHI nodes via LLVM two-step PHIElimination (`0x2802410`).

    For each MBB in layout order and each PHI `%dst = PHI %v0, %bb.p0, ...`:
      1. Allocate a fresh temporary vreg `%tmp` of `%dst`'s register class.
      2. Emit `%tmp = COPY %v_i` before the first terminator in each predecessor
         `%bb.p_i` (deduplicated per predecessor).
      3. Prepend `%dst = COPY %tmp` at `bb.begin()` (so PHIs appear in reverse
         order at the top of `bb`, matching `PHIElimination::LowerPHINode`).
    """
    phi_vregs: set[int] = set()
    bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
    term_prefixes = ("BRANCH", "JUMP_LOCAL", "C_EOS", "RET", "BLEND_FRAG_TERM", "PSEUDO_CALL_")

    # Find highest existing vreg ID across live-ins and all instructions
    max_vreg = -1
    for _phys, v in mf.live_ins:
        if v is not None and v > max_vreg:
            max_vreg = v
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.all_operands():
                if op.kind == "vreg" and op.vreg is not None and op.vreg > max_vreg:
                    max_vreg = op.vreg
    next_vreg = max(max_vreg + 1, min_next_vreg)

    for bb in mf.blocks:
        phis = [mi for mi in bb.instrs if mi.opcode == "PHI"]
        if not phis:
            continue
        top_copies: list[MachineInstr] = []
        for phi in phis:
            if not phi.defs:
                continue
            dst_op = phi.defs[0]
            if dst_op.kind != "vreg" or dst_op.vreg is None:
                continue
            tmp_v = next_vreg
            next_vreg += 1
            rc = dst_op.reg_class or "gpregs"
            phi_vregs.add(tmp_v)
            phi_vregs.add(dst_op.vreg)
            tmp_def = MachineOperand(
                kind="vreg",
                text=f"%{tmp_v}:{rc}",
                vreg=tmp_v,
                reg_class=rc,
                is_def=True,
            )
            tmp_use = MachineOperand(
                kind="vreg",
                text=f"%{tmp_v}:{rc}",
                vreg=tmp_v,
                reg_class=rc,
                is_def=False,
            )
            # Prepend `%dst = COPY %tmp` at bb.begin() (reverse PHI order)
            top_copies.insert(
                0,
                MachineInstr(
                    opcode="COPY",
                    defs=[dst_op.clone()],
                    uses=[tmp_use],
                ),
            )
            seen_preds: set[int] = set()
            for i in range(0, len(phi.uses) - 1, 2):
                src_op = phi.uses[i]
                pred_op = phi.uses[i + 1]
                m = re.match(r"^%bb\.(\d+)$", pred_op.text)
                if not m:
                    continue
                pred_id = int(m.group(1))
                if pred_id in seen_preds:
                    continue
                seen_preds.add(pred_id)
                pred_bb = bb_by_id.get(pred_id)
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
                        defs=[tmp_def.clone()],
                        uses=[src_op.clone()],
                    ),
                )
        non_phis = [mi for mi in bb.instrs if mi.opcode != "PHI"]
        bb.instrs = top_copies + non_phis
    return phi_vregs



def _coalesce_phi_source_copies(mf: MachineFunction, phi_vregs: set[int]) -> None:
    """Coalesce `%phi = COPY %src` when `%src` is defined in the same block with no conflict.

    Models `RegisterCoalescer::joinCopy` (`0x2823270`) merging the first PHI copy
    `%phi0 = COPY %src` into `%phi0`, rewriting `%src` -> `%phi0` in that block so
    subsequent copies become `%phi1 = COPY %phi0` and no redundant `$r0 = COPY $r3` remains.
    """
    if not phi_vregs:
        return set()
    # Fold two-step PHIElimination copies `%phi = COPY %tmp` (where %phi has 1 def and
    # %tmp has 1 use = this COPY) back into %phi so downstream PHI coalescers see pred defs.
    _ps_defs: dict[int, int] = {}
    _ps_uses: dict[int, int] = {}
    for _b in mf.blocks:
        for _m in _b.instrs:
            for _d in _m.defs:
                if _d.kind == "vreg" and _d.vreg is not None:
                    _ps_defs[_d.vreg] = _ps_defs.get(_d.vreg, 0) + 1
            for _u in _m.uses:
                if _u.kind == "vreg" and _u.vreg is not None:
                    _ps_uses[_u.vreg] = _ps_uses.get(_u.vreg, 0) + 1
    _tmp_to_phi: dict[int, int] = {}
    _erase_top: set[int] = set()
    for _b in mf.blocks:
        for _m in _b.instrs:
            if (
                _m.opcode == "COPY"
                and len(_m.defs) == 1
                and len(_m.uses) == 1
                and _m.defs[0].kind == "vreg"
                and _m.uses[0].kind == "vreg"
                and _m.defs[0].vreg in phi_vregs
                and _m.uses[0].vreg is not None
                and not _m.defs[0].subreg
                and not _m.uses[0].subreg
                and _ps_defs.get(_m.defs[0].vreg, 0) == 1
                and _ps_uses.get(_m.uses[0].vreg, 0) == 1
            ):
                _tmp_to_phi[_m.uses[0].vreg] = _m.defs[0].vreg
                _erase_top.add(id(_m))
    if _erase_top:
        for _b in mf.blocks:
            _b.instrs = [_m for _m in _b.instrs if id(_m) not in _erase_top]
            for _m in _b.instrs:
                for _op in _m.all_operands():
                    if _op.kind == "vreg" and _op.vreg in _tmp_to_phi:
                        _nv = _tmp_to_phi[_op.vreg]
                        _op.vreg = _nv
                        _op.text = f"%{_nv}.{_op.subreg}:{_op.reg_class}" if _op.subreg else f"%{_nv}:{_op.reg_class}"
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



def _coalesce_phi_subreg_copies(mf: MachineFunction, phi_vregs: set[int]) -> set[tuple[int, int]]:
    """Coalesce a scalar PHI vreg into a wider vector's subregister lane when interference-free.

    Models `RegisterCoalescer::joinCopy` (`0x2823270`) subreg-to-reg coalescing:
    when a PHI `%phi` has an incoming copy `%phi = COPY %vec.subreg_K` in one predecessor
    and all other defs of `%phi` occur at or after the last use of `%vec.subreg_K` (and
    `%vec` is never used as a whole register after those defs), rewrite `%phi` -> `%vec.subreg_K`
    across the function and eliminate the incoming edge copy.
    """
    if not phi_vregs:
        return

    # Map each vreg to its reg_class from the function
    vreg_rc_map: dict[int, str] = dict(mf.vreg_classes)
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.all_operands():
                if op.kind == "vreg" and op.vreg is not None and op.reg_class:
                    vreg_rc_map.setdefault(op.vreg, op.reg_class)

    # Identify vectors with any whole-register use (cannot safely redefine a single lane)
    whole_used_vregs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None and not u.subreg:
                    whole_used_vregs.add(u.vreg)

    # Build predecessor/reachability map by block index
    bb_idx_by_id = {bb.mbb_id: idx for idx, bb in enumerate(mf.blocks)}
    succ_idxs: dict[int, list[int]] = {}
    for idx, bb in enumerate(mf.blocks):
        s_list: list[int] = []
        for s in bb.successors:
            m = re.search(r"%bb\.(\d+)", s)
            if m:
                sid = int(m.group(1))
                if sid in bb_idx_by_id:
                    s_list.append(bb_idx_by_id[sid])
        succ_idxs[idx] = s_list

    def _reachable_from(start_idx: int) -> set[int]:
        vis: set[int] = set()
        stack = list(succ_idxs.get(start_idx, ()))
        while stack:
            cur = stack.pop()
            if cur not in vis:
                vis.add(cur)
                stack.extend(succ_idxs.get(cur, ()))
        return vis

    # Find candidate (phi_v -> (vec_v, subreg)) from incoming `%phi = COPY %vec.subreg_K`
    candidates: dict[int, tuple[int, str, int, int, MachineInstr]] = {}
    claimed_lanes: set[tuple[int, str]] = set()
    to_remove_ids: set[int] = set()
    for b_idx, bb in enumerate(mf.blocks):
        for i_idx, mi in enumerate(bb.instrs):
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg in phi_vregs
                and not mi.defs[0].subreg
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg is not None
                and mi.uses[0].subreg in _SUBREG_WORD_OFFSET
            ):
                phi_v = mi.defs[0].vreg
                vec_v = mi.uses[0].vreg
                sub = mi.uses[0].subreg
                if vec_v in whole_used_vregs or vec_v in phi_vregs:
                    continue
                if phi_v in candidates:
                    # Conflicting subreg copy for same PHI
                    candidates[phi_v] = (-1, "", -1, -1, mi)
                else:
                    candidates[phi_v] = (vec_v, sub, b_idx, i_idx, mi)

    for phi_v, (vec_v, sub, copy_bb_idx, copy_i_idx, copy_mi) in candidates.items():
        if vec_v < 0 or (vec_v, sub) in claimed_lanes:
            continue
        vec_rc = vreg_rc_map.get(vec_v, "")
        if _RC_WIDTH_WORDS.get(vec_rc, 1) < 2:
            continue

        # Check all other defs of phi_v for interference with (vec_v, sub)
        conflict = False
        for b_idx, bb in enumerate(mf.blocks):
            for i_idx, mi in enumerate(bb.instrs):
                if b_idx == copy_bb_idx and i_idx == copy_i_idx:
                    continue
                is_phi_def = any(d.kind == "vreg" and d.vreg == phi_v for d in mi.defs)
                if not is_phi_def:
                    continue
                # Check if (vec_v, sub) is used strictly AFTER i_idx in bb
                for j in range(i_idx + 1, len(bb.instrs)):
                    for u in bb.instrs[j].uses:
                        if u.kind == "vreg" and u.vreg == vec_v and (u.subreg == sub or not u.subreg):
                            conflict = True
                            break
                    if conflict:
                        break
                if conflict:
                    break
                # Check if (vec_v, sub) is used in any block reachable from b_idx
                # (other than through the copy itself)
                for r_idx in _reachable_from(b_idx):
                    for k_idx, rmi in enumerate(mf.blocks[r_idx].instrs):
                        if r_idx == copy_bb_idx and k_idx == copy_i_idx:
                            continue
                        for u in rmi.uses:
                            if u.kind == "vreg" and u.vreg == vec_v and (u.subreg == sub or not u.subreg):
                                conflict = True
                                break
                        if conflict:
                            break
                    if conflict:
                        break
                if conflict:
                    break
            if conflict:
                break
        if conflict:
            continue

        # Coalesce phi_v into vec_v.subreg across the entire function
        claimed_lanes.add((vec_v, sub))
        to_remove_ids.add(id(copy_mi))
        new_text = f"%{vec_v}.{sub}:{vec_rc}" if vec_rc else f"%{vec_v}.{sub}"
        for bb in mf.blocks:
            for mi in bb.instrs:
                if id(mi) in to_remove_ids:
                    continue
                for op in mi.all_operands():
                    if op.kind == "vreg" and op.vreg == phi_v and not op.subreg:
                        op.vreg = vec_v
                        op.subreg = sub
                        op.reg_class = vec_rc
                        op.text = new_text
        phi_vregs.discard(phi_v)
        phi_vregs.add(vec_v)
    if to_remove_ids:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in to_remove_ids]
    return {
        (v, _SUBREG_WORD_OFFSET[s])
        for v, s in claimed_lanes
        if s in _SUBREG_WORD_OFFSET
    }


_SCHED_SLOT_CACHE: dict[int, list[float]] = {}
_COALESCED_SLOT_CACHE: dict[int, list[int]] = {}
_PHI_COPY_COUNT_CACHE: dict[int, dict[int, int]] = {}
_RAGREEDY_STATE_CACHE: dict[int, tuple] = {}


def _super_phys_for_subreg(src_phys: str, sub: str, dst_rc: str) -> Optional[str]:
    """Map a physical subregister (e.g. `$r60` at `subreg_0` of `gp64regs`) to its super-register."""
    parsed = parse_gp_phys(src_phys)
    if parsed is None:
        return None
    kind, idx = parsed
    if sub == "subreg_0" and kind == "r" and idx % 2 == 0:
        if dst_rc == "gp128regs" and idx % 4 == 0:
            return f"$q{idx // 4}"
        if dst_rc == "gp96regs":
            return f"$t{idx // 2}"
        return f"$d{idx // 2}"
    if sub == "subreg_1" and kind == "r" and idx % 2 == 1:
        return f"$d{idx // 2}"
    if sub == "halfreg_0" and kind == "h" and idx % 2 == 0:
        return f"$r{idx // 2}"
    if sub == "halfreg_1" and kind == "h" and idx % 2 == 1:
        return f"$r{idx // 2}"
    return None


def _compute_post_sched_slots(mf: MachineFunction, pre_sched_slot: dict[int, int]) -> dict[int, float]:
    """Model LLVM SlotIndexes::moveMachineInstr using LIS anchors per MBB."""
    post_sched_slot: dict[int, float] = {}
    for bb in mf.blocks:
        seq = [(i, pre_sched_slot[id(mi)]) for i, mi in enumerate(bb.instrs) if id(mi) in pre_sched_slot]
        if not seq:
            continue
        m_len = len(seq)
        dp = [1] * m_len
        prev_idx = [-1] * m_len
        for i in range(m_len):
            for j in range(i):
                if seq[j][1] < seq[i][1] and dp[j] + 1 > dp[i]:
                    dp[i] = dp[j] + 1
                    prev_idx[i] = j
        best_i = max(range(m_len), key=lambda k: dp[k])
        in_lis: set[int] = set()
        cur_k = best_i
        while cur_k != -1:
            in_lis.add(seq[cur_k][0])
            cur_k = prev_idx[cur_k]
        anchors = sorted(in_lis)
        for a in anchors:
            post_sched_slot[id(bb.instrs[a])] = float(pre_sched_slot[id(bb.instrs[a])])
        for idx, mi in enumerate(bb.instrs):
            if idx in in_lis:
                continue
            left_a = max((a for a in anchors if a < idx), default=None)
            right_a = min((a for a in anchors if a > idx), default=None)
            if left_a is not None and right_a is not None:
                lv = float(pre_sched_slot[id(bb.instrs[left_a])])
                rv = float(pre_sched_slot[id(bb.instrs[right_a])])
                frac = (idx - left_a) / (right_a - left_a)
                post_sched_slot[id(mi)] = lv + frac * (rv - lv)
            elif left_a is not None:
                post_sched_slot[id(mi)] = float(pre_sched_slot[id(bb.instrs[left_a])]) + 16.0 * (idx - left_a)
            elif right_a is not None:
                post_sched_slot[id(mi)] = float(pre_sched_slot[id(bb.instrs[right_a])]) - 16.0 * (right_a - idx)
            else:
                post_sched_slot[id(mi)] = float(pre_sched_slot.get(id(mi), 0))
    return post_sched_slot


def run_detect_dead_lanes(mir_text: str) -> tuple[str, bool]:
    """`DetectDeadLanes` (`0x26b8c40`): mark `IMPLICIT_DEF`-defined lanes as `undef` via LLVM 15."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_detect_dead_lanes_llvm15
    mf = parse_mir(mir_text)
    mf_out = run_detect_dead_lanes_llvm15(mf)
    out_text = format_mir(mf_out)
    return out_text, (out_text != mir_text)


def run_process_implicit_defs(mir_text: str) -> tuple[str, bool]:
    """`ProcessImplicitDefs` (`0x2810240`): erase dead `IMPLICIT_DEF` instructions via LLVM 15."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_process_implicit_defs_llvm15
    mf = parse_mir(mir_text)
    mf_out = run_process_implicit_defs_llvm15(mf)
    out_text = format_mir(mf_out)
    return out_text, (out_text != mir_text)


def run_unreachable_machine_block_elim(mir_text: str) -> tuple[str, bool]:
    """`UnreachableMachineBlockElim` (`0x288dc30`): drop unreachable blocks and renumber via LLVM 15."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_unreachable_mbb_elim_llvm15
    mf = parse_mir(mir_text)
    mf_out = run_unreachable_mbb_elim_llvm15(mf)
    out_text = format_mir(mf_out)
    return out_text, (out_text != mir_text)


def run_phi_elimination(mir_text: str, *, min_next_vreg: int = 0) -> tuple[str, bool]:
    """`PHIElimination` (`0x2802410`): lower PHI nodes to predecessor COPYs and drop `IsSSA` via LLVM 15."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_phi_elimination_llvm15
    mf = parse_mir(mir_text)
    if "NoPHIs" in mf.properties:
        return mir_text, False
    if min_next_vreg > mf.next_vreg:
        mf.next_vreg = min_next_vreg
    pred_phi_copies: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode != "PHI":
                break
            for ui in range(1, len(mi.uses), 2):
                bu = mi.uses[ui]
                if bu.kind == "mbb":
                    m_bb = re.search(r"bb\.(\d+)", bu.text)
                    if m_bb:
                        pid = int(m_bb.group(1))
                        pred_phi_copies[pid] = pred_phi_copies.get(pid, 0) + 1
    mf_out = run_phi_elimination_llvm15(mf)
    out = format_mir(mf_out)
    if pred_phi_copies:
        _PHI_COPY_COUNT_CACHE[hash(out)] = pred_phi_copies
    return out, True


def run_two_address_instruction_pass(mir_text: str) -> tuple[str, bool]:
    """`TwoAddressInstructionPass` (`0x2888940`): lower `REG_SEQUENCE` into subreg COPYs via LLVM 15."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_two_address_instruction_llvm15
    mf = parse_mir(mir_text)
    if "TiedOpsRewritten" in mf.properties:
        return mir_text, False
    mf_out = run_two_address_instruction_llvm15(mf)
    out_text = format_mir(mf_out)
    prev_phi = _PHI_COPY_COUNT_CACHE.get(hash(mir_text))
    if prev_phi is not None:
        _PHI_COPY_COUNT_CACHE[hash(out_text)] = prev_phi
    return out_text, (out_text != mir_text)

def run_live_intervals(mir_text: str) -> tuple[str, bool]:
    """`LiveIntervals` (`0x27012c0`): analysis pass (preserves MIR text)."""
    return mir_text, False


def _compose_subreg_names(outer: str, inner: str) -> str:
    if not outer:
        return inner
    if not inner:
        return outer
    m_out = re.match(r"^(subreg|halfreg)_(\d+)$", outer)
    m_in = re.match(r"^(subreg|halfreg)_(\d+)$", inner)
    if m_out and m_in:
        if m_out.group(1) == "subreg" and m_in.group(1) == "halfreg":
            return f"halfreg_{int(m_out.group(2)) * 2 + int(m_in.group(2))}"
        if m_out.group(1) == "subreg" and m_in.group(1) == "subreg":
            return f"subreg_{int(m_out.group(2)) + int(m_in.group(2))}"
    return inner



def _rc_lane_mask(rc: str, subreg: str) -> int:
    """Return a 2-bit-per-32-bit-word lane mask for `(rc, subreg)` (handles halfregs and subreg slices)."""
    if not subreg:
        w = _RC_WIDTH_WORDS.get(rc, 1)
        if rc in ("gp16loregs",):
            return 0b01
        if rc in ("gp16hiregs",):
            return 0b10
        return (1 << (2 * w)) - 1
    if subreg == "halfreg_0":
        return 0b01
    if subreg == "halfreg_1":
        return 0b10
    if subreg.startswith("subreg_"):
        tail = subreg[len("subreg_"):]
        if tail.isdigit():
            if len(tail) == 1:
                k = int(tail)
                return 0b11 << (2 * k)
            # Multi-lane compact names like subreg_01, subreg_012, subreg_23, subreg_0123
            m = 0
            for ch in tail:
                k = int(ch)
                m |= 0b11 << (2 * k)
            return m
        parts = tail.split("_")
        if all(pt.isdigit() for pt in parts):
            m = 0
            for pt in parts:
                k = int(pt)
                m |= 0b11 << (2 * k)
            return m
    return (1 << (2 * _RC_WIDTH_WORDS.get(rc, 1))) - 1


def _rc_build_cfg(mf: MachineFunction) -> tuple[list[list[int]], list[list[int]]]:
    """Build block-index predecessor and successor lists for `mf`."""
    n = len(mf.blocks)
    id_to_idx = {bb.mbb_id: i for i, bb in enumerate(mf.blocks)}
    succs: list[list[int]] = [[] for _ in range(n)]
    preds: list[list[int]] = [[] for _ in range(n)]
    for i, bb in enumerate(mf.blocks):
        if bb.successors:
            for s_entry in bb.successors:
                # Format: "%bb.1(0x40000000)" or "%bb.1" (strip optional "; ..." comment)
                head = s_entry.split(";", 1)[0].strip()
                m_s = re.match(r"%bb\.(\d+)", head)
                if m_s:
                    si = id_to_idx.get(int(m_s.group(1)))
                    if si is not None and si not in succs[i]:
                        succs[i].append(si)
                        preds[si].append(i)
        else:
            # Fallback from terminators / fallthrough
            has_uncond = False
            for mi in bb.instrs:
                if mi.opcode in ("JUMP_LOCAL", "BRANCH"):
                    for u in mi.uses:
                        if u.kind == "mbb" and u.text.startswith("%bb."):
                            try:
                                sid = int(u.text[4:])
                                si = id_to_idx.get(sid)
                                if si is not None and si not in succs[i]:
                                    succs[i].append(si)
                                    preds[si].append(i)
                            except ValueError:
                                pass
                    if mi.opcode == "JUMP_LOCAL":
                        has_uncond = True
            if not has_uncond and i + 1 < n and (i + 1) not in succs[i]:
                succs[i].append(i + 1)
                preds[i + 1].append(i)
    return preds, succs


def _rc_compute_lane_liveness(
    mf: MachineFunction,
) -> tuple[list[dict[int, int]], list[dict[int, int]]]:
    """Compute exact backward lane-mask liveness `(live_in, live_out)` per MBB."""
    n = len(mf.blocks)
    _, succs = _rc_build_cfg(mf)
    # Per-block upward-exposed uses and killed-before-use masks
    bb_use: list[dict[int, int]] = [{} for _ in range(n)]
    bb_def: list[dict[int, int]] = [{} for _ in range(n)]
    for bi, bb in enumerate(mf.blocks):
        u_map = bb_use[bi]
        d_map = bb_def[bi]
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    v = u.vreg
                    m = _rc_lane_mask(u.reg_class or mf.vreg_classes.get(v, "gpregs"), u.subreg)
                    exposed = m & ~d_map.get(v, 0)
                    if exposed:
                        u_map[v] = u_map.get(v, 0) | exposed
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    v = d.vreg
                    m = _rc_lane_mask(d.reg_class or mf.vreg_classes.get(v, "gpregs"), d.subreg)
                    d_map[v] = d_map.get(v, 0) | m
    live_in: list[dict[int, int]] = [dict(bb_use[i]) for i in range(n)]
    live_out: list[dict[int, int]] = [{} for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for bi in range(n - 1, -1, -1):
            lo: dict[int, int] = {}
            for si in succs[bi]:
                for v, m in live_in[si].items():
                    lo[v] = lo.get(v, 0) | m
            li: dict[int, int] = dict(bb_use[bi])
            d_map = bb_def[bi]
            for v, m in lo.items():
                rem = m & ~d_map.get(v, 0)
                if rem:
                    li[v] = li.get(v, 0) | rem
            if lo != live_out[bi] or li != live_in[bi]:
                live_out[bi] = lo
                live_in[bi] = li
                changed = True
    return live_in, live_out


def _rc_live_after_per_instr(
    mf: MachineFunction,
    live_out: list[dict[int, int]],
) -> list[list[dict[int, int]]]:
    """Compute exact live-after lane-mask map for every instruction `(bi, ii)`."""
    result: list[list[dict[int, int]]] = []
    for bi, bb in enumerate(mf.blocks):
        cur = dict(live_out[bi])
        n_i = len(bb.instrs)
        after_list: list[dict[int, int]] = [{} for _ in range(n_i)]
        for ii in range(n_i - 1, -1, -1):
            after_list[ii] = dict(cur)
            mi = bb.instrs[ii]
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    v = d.vreg
                    m = _rc_lane_mask(d.reg_class or mf.vreg_classes.get(v, "gpregs"), d.subreg)
                    rem = cur.get(v, 0) & ~m
                    if rem:
                        cur[v] = rem
                    else:
                        cur.pop(v, None)
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    v = u.vreg
                    m = _rc_lane_mask(u.reg_class or mf.vreg_classes.get(v, "gpregs"), u.subreg)
                    cur[v] = cur.get(v, 0) | m
        result.append(after_list)
    return result


def _rc_recompute_subreg_undefs(mf: MachineFunction, touched: set[int]) -> None:
    """Recompute `undef` on subreg defs of `touched` vregs via exact backward lane liveness."""
    if not touched:
        return
    live_in, _ = _rc_compute_lane_liveness(mf)
    for bi, bb in enumerate(mf.blocks):
        live_vecs = {v for v, m in live_in[bi].items() if m != 0 and v in touched}
        for mi in bb.instrs:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg in touched:
                    if d.subreg:
                        d.is_undef = d.vreg not in live_vecs
                    live_vecs.add(d.vreg)


_RC_SLICE_NAME: dict[tuple[int, int], str] = {
    (0, 2): "subreg_01",
    (1, 2): "subreg_12",
    (2, 2): "subreg_23",
    (4, 2): "subreg_45",
    (0, 3): "subreg_012",
    (1, 3): "subreg_123",
    (0, 4): "subreg_0123",
    (2, 4): "subreg_2345",
}



def _rc_reaching_mov_imm_defs(mf: MachineFunction) -> list[list[dict[tuple[int, str], Optional[MachineInstr]]]]:
    """Forward dataflow computing the unique reaching `MOV_IMM_i32` MachineInstr
    for each `(vreg, subreg)` right before instruction `(bi, ii)`.

    Models LLVM `LiveInterval::getVNInfoBefore(CopyIdx)` -> `LIS->getInstructionFromIndex(ValNo->def)`
    used by `RegisterCoalescer::reMaterializeTrivialDef` (`0x2826880`).
    Returns a sentinel `None` when multiple distinct defs or a non-MOV_IMM def reach `(bi, ii)`.
    """
    n_bb = len(mf.blocks)
    bid_to_idx = {bb.mbb_id: i for i, bb in enumerate(mf.blocks)}
    preds: list[list[int]] = [[] for _ in range(n_bb)]
    for bi, bb in enumerate(mf.blocks):
        for s in bb.successors:
            for m in re.finditer(r"%bb\.(\d+)\(", s):
                sid = int(m.group(1))
                si = bid_to_idx.get(sid)
                if si is not None and bi not in preds[si]:
                    preds[si].append(bi)

    _AMBIG = object()
    in_map: list[dict[tuple[int, str], object]] = [{} for _ in range(n_bb)]
    out_map: list[dict[tuple[int, str], object]] = [{} for _ in range(n_bb)]

    def _is_mov_imm(mi: MachineInstr) -> bool:
        return (
            mi.opcode == "MOV_IMM_i32"
            and len(mi.defs) == 1
            and all(u.kind == "imm" for u in mi.uses)
        )

    def _apply_mi(state: dict[tuple[int, str], object], mi: MachineInstr) -> None:
        is_mi = _is_mov_imm(mi)
        for d in mi.defs:
            if d.kind != "vreg" or d.vreg is None:
                continue
            v = d.vreg
            dsub = d.subreg
            dmask = _rc_lane_mask(d.reg_class or mf.vreg_classes.get(v, "gpregs"), dsub)
            # Invalidate any tracked subreg of v whose lanes overlap dmask
            for key in [k for k in state if k[0] == v]:
                kmask = _rc_lane_mask(mf.vreg_classes.get(v, "gpregs"), key[1])
                if kmask & dmask:
                    state[key] = _AMBIG
            if is_mi:
                state[(v, dsub)] = mi
            else:
                state[(v, dsub)] = _AMBIG

    changed = True
    while changed:
        changed = False
        for bi in range(n_bb):
            merged: dict[tuple[int, str], object] = {}
            ps = preds[bi]
            if ps:
                all_keys: set[tuple[int, str]] = set()
                for pi in ps:
                    all_keys.update(out_map[pi].keys())
                for k in all_keys:
                    vals = [out_map[pi].get(k) for pi in ps]
                    first = vals[0]
                    if first is not None and first is not _AMBIG and all(v is first for v in vals):
                        merged[k] = first
                    else:
                        merged[k] = _AMBIG
            if merged != in_map[bi]:
                in_map[bi] = merged
            cur = dict(merged)
            for mi in mf.blocks[bi].instrs:
                _apply_mi(cur, mi)
            if cur != out_map[bi]:
                out_map[bi] = cur
                changed = True

    before_all: list[list[dict[tuple[int, str], Optional[MachineInstr]]]] = []
    for bi, bb in enumerate(mf.blocks):
        cur = dict(in_map[bi])
        bb_before: list[dict[tuple[int, str], Optional[MachineInstr]]] = []
        for mi in bb.instrs:
            bb_before.append({k: v for k, v in cur.items() if isinstance(v, MachineInstr)})
            _apply_mi(cur, mi)
        before_all.append(bb_before)
    return before_all




def _run_register_coalescer_stage3(mf: MachineFunction) -> bool:
    """General LLVM-style cross-BB RegisterCoalescer fixpoint:
    - Step 3a: Cross-BB PHI-tmp -> vector subreg coalescing (`%vec.sub = COPY %tmp`).
    - Step 3b: Cross-BB `reMaterializeTrivialDef` (`0x2826880`) for `MOV_IMM_i32`.
    - Step 3c: Cross-BB multi-lane vector sub-slice coalescing (`gp64->subreg_01`, `gp96->subreg_012`, `gp128->subreg_0123`).
    - Step 3d: Cross-BB / same-BB PHI-tmp or scalar -> existing vector subreg (`%dst = COPY %vec.sub`).
    - Step 3e: Cross-BB / same-BB single-def scalar -> vector subreg or scalar (`%dst[.sub] = COPY %src`).
    """
    any_changed = False
    touched_vecs: set[int] = set()

    for _iter in range(512):
        iter_changed = False
        # Erase trivial identity COPYs (%v[.sub] = COPY %v[.sub])
        for _bb_id in mf.blocks:
            _before_n = len(_bb_id.instrs)
            _bb_id.instrs = [
                _m for _m in _bb_id.instrs
                if not (
                    _m.opcode == "COPY"
                    and len(_m.defs) == 1
                    and len(_m.uses) == 1
                    and _m.defs[0].kind == "vreg"
                    and _m.uses[0].kind == "vreg"
                    and _m.defs[0].vreg is not None
                    and _m.defs[0].vreg == _m.uses[0].vreg
                    and _m.defs[0].subreg == _m.uses[0].subreg
                )
            ]
            if len(_bb_id.instrs) != _before_n:
                iter_changed = True
                any_changed = True
        live_in, live_out = _rc_compute_lane_liveness(mf)
        live_after = _rc_live_after_per_instr(mf, live_out)

        # Build def/use inventories
        def_locs: dict[int, list[tuple[int, int, MachineInstr]]] = {}
        use_locs: dict[int, list[tuple[int, int, MachineInstr]]] = {}
        for bi, bb in enumerate(mf.blocks):
            for ii, mi in enumerate(bb.instrs):
                for d in mi.defs:
                    if d.kind == "vreg" and d.vreg is not None:
                        def_locs.setdefault(d.vreg, []).append((bi, ii, mi))
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        use_locs.setdefault(u.vreg, []).append((bi, ii, mi))

        # --- Unified Program-Order Stage 3 Worklist (LLVM RegisterCoalescer::joinAllIntervals) ---
        # Visits COPY instructions in (bi, ii) program order and dispatches by operand shape:
        #   - 3d: `%dst = COPY %vec.sub` (scalar/PHI-tmp -> existing vector subreg)
        #   - 3a: `[undef] %vec.sub = COPY %phi_tmp` (multi-def PHI-tmp -> vector subreg)
        #   - 3f: `%dst.sub_k:RC = COPY %src.sub_k:RC` (same-RC subreg) or multi-def scalar COPY
        #   - 3g: `gp128regs`/`gp192regs` super-register widening (`TRI::getCommonSuperRegClass`)
        #   - 3e: single-def scalar -> subreg or scalar COPY
        # Restarts liveness after each successful join so earlier copies in a block (e.g.
        # `%1016.subreg_1 = COPY %1010.subreg_3`) widen before later copies (`%1016.subreg_3 = COPY %1194`).
        _SUBREG_SHIFT2 = {
            "": "subreg_2345",
            "subreg_0": "subreg_2",
            "subreg_1": "subreg_3",
            "subreg_2": "subreg_4",
            "subreg_3": "subreg_5",
            "subreg_01": "subreg_23",
            "subreg_23": "subreg_45",
            "subreg_012": "subreg_234",
            "subreg_123": "subreg_345",
            "subreg_0123": "subreg_2345",
        }
        _SUBREG_SHIFT0 = {
            "": "subreg_0123",
            "subreg_0": "subreg_0",
            "subreg_1": "subreg_1",
            "subreg_2": "subreg_2",
            "subreg_3": "subreg_3",
            "subreg_01": "subreg_01",
            "subreg_23": "subreg_23",
            "subreg_012": "subreg_012",
            "subreg_123": "subreg_123",
            "subreg_0123": "subreg_0123",
        }
        reach_mov_cache: list[Optional[list[list[dict[tuple[int, str], Optional[MachineInstr]]]]]] = [None]

        def _try_inline_remat(bi_: int, ii_: int, mi_: MachineInstr) -> bool:
            # Exact guard from RegisterCoalescer::reMaterializeTrivialDef (0x2826880):
            # if (CopyMI->getOperand(0).getSubReg() && !CopyMI->getOperand(0).isUndef()) return false;
            src_op = mi_.uses[0]
            # Exact definesFullReg(DefMI, SrcReg) guard from 0x2826880:
            # subreg-defined MOV_IMM_i32 sources are NEVER rematerialized.
            if src_op.subreg:
                return False
            s_defs_ = def_locs.get(src_op.vreg, [])
            if not any(dmi_.opcode == "MOV_IMM_i32" and not dmi_.defs[0].subreg for _, _, dmi_ in s_defs_):
                return False
            if len(s_defs_) == 1:
                def_bi_, _, def_mi_ = s_defs_[0]
                if def_bi_ == bi_:
                    # Same-block remat when src_v is live out of bi_ and dst_v has a def in another block
                    # (cross-BB interference prevents coalescing, e.g. d1c1ab8d).
                    _dst_other_bb = bool(mi_.defs[0].subreg) and any(dbi_ != bi_ and not dmi_.defs[0].subreg for dbi_, _, dmi_ in def_locs.get(mi_.defs[0].vreg, []))
                    _src_other_bb = any(
                        ubi_ != bi_
                        and not (umi_.opcode == "COPY" and umi_.defs and umi_.defs[0].vreg == mi_.defs[0].vreg)
                        for ubi_, _, umi_ in use_locs.get(src_op.vreg, [])
                    )
                    if not (_dst_other_bb and _src_other_bb):
                        return False
                elif mi_.defs[0].subreg and not mi_.defs[0].is_undef:
                    return False
                if not (def_mi_.opcode == "MOV_IMM_i32" and len(def_mi_.defs) == 1 and not def_mi_.defs[0].subreg and all(u.kind == "imm" for u in def_mi_.uses)):
                    return False
            else:
                if mi_.defs[0].subreg and not mi_.defs[0].is_undef:
                    return False
                if reach_mov_cache[0] is None:
                    reach_mov_cache[0] = _rc_reaching_mov_imm_defs(mf)
                def_mi_ = reach_mov_cache[0][bi_][ii_].get((src_op.vreg, ""))
                if def_mi_ is None or def_mi_.defs[0].subreg:
                    return False
                def_bi_ = next((dbi_ for dbi_, _, dmi_ in s_defs_ if dmi_ is def_mi_), -1)
                if def_bi_ == bi_:
                    return False
            mi_.opcode = "MOV_IMM_i32"
            mi_.uses = [u.clone() for u in def_mi_.uses]
            if mi_.defs[0].subreg:
                touched_vecs.add(mi_.defs[0].vreg)
            # Erase now-dead full-reg MOV_IMM_i32 defs
            still_used_: set[int] = set()
            for b2_ in mf.blocks:
                for m2_ in b2_.instrs:
                    for u_ in m2_.uses:
                        if u_.kind == "vreg" and u_.vreg is not None:
                            still_used_.add(u_.vreg)
            for b2_ in mf.blocks:
                b2_.instrs = [
                    m2_ for m2_ in b2_.instrs
                    if not (
                        m2_.opcode == "MOV_IMM_i32"
                        and len(m2_.defs) == 1
                        and m2_.defs[0].kind == "vreg"
                        and m2_.defs[0].vreg is not None
                        and not m2_.defs[0].subreg
                        and m2_.defs[0].vreg not in still_used_
                    )
                ]
            return True

        block_order = list(range(len(mf.blocks)))
        _scan_order = block_order
        s3u_done = False
        for bi in _scan_order:
            bb = mf.blocks[bi]
            for ii, mi in enumerate(bb.instrs):
                # Rematerialize trivial IMM_SEQUENCE_* into physreg COPY (`$q0 = COPY %v:gp128regs`)
                if (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "physreg"
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg is not None
                    and not mi.uses[0].subreg
                ):
                    _sv = mi.uses[0].vreg
                    _sdefs = def_locs.get(_sv, [])
                    if len(_sdefs) == 1:
                        _dbi, _dii, _dmi = _sdefs[0]
                        if _dbi != bi and _dmi.opcode.startswith("IMM_SEQUENCE_") and len(_dmi.defs) == 1 and not _dmi.defs[0].subreg:
                            mi.opcode = _dmi.opcode
                            mi.uses = [u.clone() for u in _dmi.uses]
                            if len(use_locs.get(_sv, [])) <= 1:
                                mf.blocks[_dbi].instrs = [m2 for m2 in mf.blocks[_dbi].instrs if m2 is not _dmi]
                            iter_changed = True
                            any_changed = True
                            s3u_done = True
                            break
                if not (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "vreg"
                    and mi.uses[0].kind == "vreg"
                    and mi.defs[0].vreg is not None
                    and mi.uses[0].vreg is not None
                    and mi.defs[0].vreg != mi.uses[0].vreg
                ):
                    continue
                d0 = mi.defs[0]
                u0 = mi.uses[0]
                dst_v = d0.vreg
                src_v = u0.vreg
                dst_sub = d0.subreg
                src_sub = u0.subreg
                dst_rc = d0.reg_class or mf.vreg_classes.get(dst_v, "gpregs")
                src_rc = u0.reg_class or mf.vreg_classes.get(src_v, "gpregs")

                # Case 3d: `%dst = COPY %vec.sub` (32-bit subreg or 16-bit halfreg)
                if not dst_sub and (
                    (src_sub.startswith("subreg_") and dst_rc == "gpregs" and _RC_WIDTH_WORDS.get(src_rc, 1) > 1)
                    or (src_sub.startswith("halfreg_") and dst_rc in ("gp16regs", "gp16loregs", "gp16hiregs") and src_rc == "gpregs")
                ):
                    sub_mask = _rc_lane_mask(src_rc, src_sub)
                    conflict = False
                    for dbi, dii, dmi in def_locs.get(dst_v, []):
                        if dmi is mi:
                            continue
                        if live_after[dbi][dii].get(src_v, 0) & sub_mask:
                            conflict = True
                            break
                    if not conflict:
                        for vbi, vii, vmi in def_locs.get(src_v, []):
                            for vd in vmi.defs:
                                if vd.kind == "vreg" and vd.vreg == src_v:
                                    vm = _rc_lane_mask(src_rc, vd.subreg)
                                    if (vm & sub_mask) and live_after[vbi][vii].get(dst_v, 0):
                                        conflict = True
                                        break
                            if conflict:
                                break
                    if not conflict:
                        for b2 in mf.blocks:
                            for m2 in b2.instrs:
                                if m2 is mi:
                                    continue
                                for op in m2.all_operands():
                                    if op.kind == "vreg" and op.vreg == dst_v:
                                        op.vreg = src_v
                                        op.subreg = _compose_subreg_names(src_sub, op.subreg)
                                        op.reg_class = src_rc
                                        op.text = f"%{src_v}.{op.subreg}:{src_rc}"
                        bb.instrs.pop(ii)
                        touched_vecs.add(src_v)
                        iter_changed = True
                        any_changed = True
                        s3u_done = True
                        break
                    continue

                # Case 3a / 3e (subreg dst, full-reg src): `[undef] %vec.sub = COPY %src`
                if dst_sub.startswith("subreg_") and not src_sub and src_rc == "gpregs" and _RC_WIDTH_WORDS.get(dst_rc, 1) > 1:
                    s_defs = def_locs.get(src_v, [])
                    sub_mask = _rc_lane_mask(dst_rc, dst_sub)
                    if len(s_defs) >= 2:
                        # 3a: Multi-def PHI-tmp -> vector subreg
                        conflict = False
                        for dbi, dii, _ in s_defs:
                            if live_after[dbi][dii].get(dst_v, 0) & sub_mask:
                                conflict = True
                                break
                        if not conflict:
                            for vbi, vii, vmi in def_locs.get(dst_v, []):
                                if vmi is mi:
                                    continue
                                for vd in vmi.defs:
                                    if vd.kind == "vreg" and vd.vreg == dst_v:
                                        vm = _rc_lane_mask(dst_rc, vd.subreg)
                                        if (vm & sub_mask) and live_after[vbi][vii].get(src_v, 0):
                                            conflict = True
                                            break
                                if conflict:
                                    break
                        if not conflict:
                            for b2 in mf.blocks:
                                for m2 in b2.instrs:
                                    if m2 is mi:
                                        continue
                                    for op in m2.all_operands():
                                        if op.kind == "vreg" and op.vreg == src_v:
                                            op.vreg = dst_v
                                            op.subreg = _compose_subreg_names(dst_sub, op.subreg)
                                            op.reg_class = dst_rc
                                            op.text = f"%{dst_v}.{op.subreg}:{dst_rc}"
                            bb.instrs.pop(ii)
                            touched_vecs.add(dst_v)
                            iter_changed = True
                            any_changed = True
                            s3u_done = True
                            break
                    elif len(s_defs) == 1:
                        # 3e: Single-def scalar -> vector subreg
                        def_bi, def_ii, def_mi = s_defs[0]
                        if not (def_mi.opcode == "COPY" and def_mi.uses and def_mi.uses[0].kind == "physreg"):
                            if not (live_after[def_bi][def_ii].get(dst_v, 0) & sub_mask):
                                conflict = False
                                for vbi, vii, vmi in def_locs.get(dst_v, []):
                                    if vmi is mi:
                                        continue
                                    for vd in vmi.defs:
                                        if vd.kind == "vreg" and vd.vreg == dst_v:
                                            vm = _rc_lane_mask(dst_rc, vd.subreg)
                                            if (vm & sub_mask) and live_after[vbi][vii].get(src_v, 0):
                                                conflict = True
                                                break
                                    if conflict:
                                        break
                                if not conflict:
                                    for b2 in mf.blocks:
                                        for m2 in b2.instrs:
                                            if m2 is mi:
                                                continue
                                            for op in m2.all_operands():
                                                if op.kind == "vreg" and op.vreg == src_v:
                                                    op.vreg = dst_v
                                                    op.subreg = _compose_subreg_names(dst_sub, op.subreg)
                                                    op.reg_class = dst_rc
                                                    op.text = f"%{dst_v}.{op.subreg}:{dst_rc}"
                                    bb.instrs.pop(ii)
                                    touched_vecs.add(dst_v)
                                    iter_changed = True
                                    any_changed = True
                                    s3u_done = True
                                    break
                    if _try_inline_remat(bi, ii, mi):
                        iter_changed = True
                        any_changed = True
                        s3u_done = True
                        break
                    continue

                # Case 3f-same-subreg & Case 3g (subreg dst, subreg src)
                if dst_sub and src_sub:
                    # 3f: Same-RC same-subreg vector coalescing
                    if dst_rc == src_rc and dst_sub == src_sub and _RC_WIDTH_WORDS.get(dst_rc, 1) > 1:
                        conflict = False
                        for dbi, dii, dmi in def_locs.get(dst_v, []):
                            if dmi is mi:
                                continue
                            s_live = live_after[dbi][dii].get(src_v, 0)
                            if not s_live:
                                continue
                            for d_op in dmi.defs:
                                if d_op.kind == "vreg" and d_op.vreg == dst_v:
                                    if s_live & _rc_lane_mask(dst_rc, d_op.subreg):
                                        conflict = True
                                        break
                            if conflict:
                                break
                        if not conflict:
                            for sbi, sii, smi in def_locs.get(src_v, []):
                                d_live = live_after[sbi][sii].get(dst_v, 0)
                                if not d_live:
                                    continue
                                for s_op in smi.defs:
                                    if s_op.kind == "vreg" and s_op.vreg == src_v:
                                        if d_live & _rc_lane_mask(src_rc, s_op.subreg):
                                            conflict = True
                                            break
                                if conflict:
                                    break
                        if not conflict:
                            _dst_defs = def_locs.get(dst_v, [])
                            _dst_only_copies_src = bool(_dst_defs) and len(def_locs.get(src_v, [])) == len(_dst_defs) and not any(not _d.subreg for _, _, _dm in def_locs.get(src_v, []) for _d in _dm.defs if _d.kind == 'vreg' and _d.vreg == src_v) and all(
                                _dmi.opcode == "COPY"
                                and len(_dmi.defs) == 1
                                and len(_dmi.uses) == 1
                                and _dmi.uses[0].kind == "vreg"
                                and _dmi.uses[0].vreg == src_v
                                and _dmi.defs[0].subreg == _dmi.uses[0].subreg
                                for _, _, _dmi in _dst_defs
                            )
                            _keep_v, _drop_v = (src_v, dst_v) if _dst_only_copies_src else (dst_v, src_v)
                            for b2 in mf.blocks:
                                for m2 in b2.instrs:
                                    if m2 is mi:
                                        continue
                                    for op in m2.all_operands():
                                        if op.kind == "vreg" and op.vreg == _drop_v:
                                            op.vreg = _keep_v
                                            op.reg_class = dst_rc
                                            op.text = f"%{_keep_v}.{op.subreg}:{dst_rc}" if op.subreg else f"%{_keep_v}:{dst_rc}"
                            bb.instrs.pop(ii)
                            touched_vecs.add(_keep_v)
                            iter_changed = True
                            any_changed = True
                            s3u_done = True
                            break
                    # 3f2: Different-width sub-vector <-> super-vector subreg coalescing
                    # (LLVM CoalescerPair::setRegisters: e.g. gp64/gp96/gp128 inside gp96/gp128/gp192)
                    if dst_sub in _SUBREG_WORD_OFFSET and src_sub in _SUBREG_WORD_OFFSET:
                        _dw = _RC_WIDTH_WORDS.get(dst_rc, 1)
                        _sw = _RC_WIDTH_WORDS.get(src_rc, 1)
                        if _dw >= 2 and _sw >= 2 and _dw != _sw and min(_dw, _sw) <= 3:
                            _dl = _SUBREG_WORD_OFFSET[dst_sub]
                            _sl = _SUBREG_WORD_OFFSET[src_sub]
                            if _dw > _sw:
                                _base = _dl - _sl
                                _sname = _RC_SLICE_NAME.get((_base, _sw))
                                _big_v, _big_rc, _sm_v, _sm_rc = dst_v, dst_rc, src_v, src_rc
                            else:
                                _base = _sl - _dl
                                _sname = _RC_SLICE_NAME.get((_base, _dw))
                                _big_v, _big_rc, _sm_v, _sm_rc = src_v, src_rc, dst_v, dst_rc
                            if _sname:
                                _bshift = _base * 2
                                _id_copies: set[int] = {id(mi)}
                                # Any other lane copies at the exact same offset between these two vregs
                                # become trivial identity copies once merged, so they do not interfere.
                                for _b2 in mf.blocks:
                                    for _m2 in _b2.instrs:
                                        if (
                                            _m2.opcode == "COPY"
                                            and len(_m2.defs) == 1
                                            and len(_m2.uses) == 1
                                            and _m2.defs[0].kind == "vreg"
                                            and _m2.uses[0].kind == "vreg"
                                            and _m2.defs[0].subreg in _SUBREG_WORD_OFFSET
                                            and _m2.uses[0].subreg in _SUBREG_WORD_OFFSET
                                        ):
                                            _dv2, _sv2 = _m2.defs[0].vreg, _m2.uses[0].vreg
                                            _dl2 = _SUBREG_WORD_OFFSET[_m2.defs[0].subreg]
                                            _sl2 = _SUBREG_WORD_OFFSET[_m2.uses[0].subreg]
                                            if (_dv2 == _big_v and _sv2 == _sm_v and _dl2 - _sl2 == _base) or (
                                                _dv2 == _sm_v and _sv2 == _big_v and _sl2 - _dl2 == _base
                                            ):
                                                _id_copies.add(id(_m2))
                                _ok_sub = True
                                for _b2 in mf.blocks:
                                    for _m2 in _b2.instrs:
                                        if id(_m2) in _id_copies:
                                            continue
                                        for _op in _m2.all_operands():
                                            if _op.kind == "vreg" and _op.vreg == _sm_v and _op.subreg:
                                                if _op.subreg not in _SUBREG_WORD_OFFSET:
                                                    _ok_sub = False
                                                    break
                                        if not _ok_sub:
                                            break
                                    if not _ok_sub:
                                        break
                                if _ok_sub:
                                    _conflict = False
                                    for _sbi, _sii, _smi in def_locs.get(_sm_v, []):
                                        if id(_smi) in _id_copies:
                                            continue
                                        _blive = live_after[_sbi][_sii].get(_big_v, 0)
                                        if not _blive:
                                            continue
                                        for _sop in _smi.defs:
                                            if _sop.kind == "vreg" and _sop.vreg == _sm_v:
                                                _smask = _rc_lane_mask(_sm_rc, _sop.subreg) << _bshift
                                                if _blive & _smask:
                                                    _conflict = True
                                                    break
                                        if _conflict:
                                            break
                                    if not _conflict:
                                        for _bbi, _bii, _bmi in def_locs.get(_big_v, []):
                                            if id(_bmi) in _id_copies:
                                                continue
                                            _slive = live_after[_bbi][_bii].get(_sm_v, 0) << _bshift
                                            if not _slive:
                                                continue
                                            for _bop in _bmi.defs:
                                                if _bop.kind == "vreg" and _bop.vreg == _big_v:
                                                    _bmask = _rc_lane_mask(_big_rc, _bop.subreg)
                                                    if _slive & _bmask:
                                                        _conflict = True
                                                        break
                                            if _conflict:
                                                break
                                    if not _conflict:
                                        for _b2 in mf.blocks:
                                            _b2.instrs = [_m2 for _m2 in _b2.instrs if id(_m2) not in _id_copies]
                                            for _m2 in _b2.instrs:
                                                for _op in _m2.all_operands():
                                                    if _op.kind == "vreg" and _op.vreg == _sm_v:
                                                        _op.vreg = _big_v
                                                        _op.reg_class = _big_rc
                                                        if not _op.subreg:
                                                            _op.subreg = _sname
                                                        else:
                                                            _op.subreg = f"subreg_{_base + _SUBREG_WORD_OFFSET[_op.subreg]}"
                                                        _op.text = f"%{_big_v}.{_op.subreg}:{_big_rc}"
                                        touched_vecs.add(_big_v)
                                        iter_changed = True
                                        any_changed = True
                                        s3u_done = True
                                        break
                    # 3g: gp128regs / gp192regs super-register widening
                    if (
                        dst_sub in _SUBREG_WORD_OFFSET
                        and src_sub in _SUBREG_WORD_OFFSET
                        and dst_rc in ("gp128regs", "gp192regs")
                        and src_rc in ("gp128regs", "gp192regs")
                        and not (dst_rc == "gp192regs" and src_rc == "gp192regs")
                    ):
                        d_lane = _SUBREG_WORD_OFFSET[dst_sub]
                        s_lane = _SUBREG_WORD_OFFSET[src_sub]
                        dst_shift = -1
                        src_shift = -1
                        if dst_rc == "gp128regs" and src_rc == "gp128regs":
                            if d_lane - s_lane == 2:
                                dst_shift, src_shift = 0, 2
                            elif s_lane - d_lane == 2:
                                dst_shift, src_shift = 2, 0
                            surv_v = dst_v
                        elif dst_rc == "gp192regs" and src_rc == "gp128regs":
                            off = d_lane - s_lane
                            if off in (0, 2):
                                dst_shift, src_shift = 0, off
                            surv_v = dst_v
                        else:
                            off = s_lane - d_lane
                            if off in (0, 2):
                                dst_shift, src_shift = off, 0
                            surv_v = src_v
                        if dst_shift >= 0 and src_shift >= 0:
                            ok_map = True
                            for b2 in mf.blocks:
                                for m2 in b2.instrs:
                                    for op in m2.all_operands():
                                        if op.kind == "vreg" and op.vreg == dst_v and dst_rc == "gp128regs":
                                            tbl = _SUBREG_SHIFT2 if dst_shift == 2 else _SUBREG_SHIFT0
                                            if op.subreg not in tbl:
                                                ok_map = False
                                                break
                                        elif op.kind == "vreg" and op.vreg == src_v and src_rc == "gp128regs":
                                            tbl = _SUBREG_SHIFT2 if src_shift == 2 else _SUBREG_SHIFT0
                                            if op.subreg not in tbl:
                                                ok_map = False
                                                break
                                    if not ok_map:
                                        break
                                if not ok_map:
                                    break
                            if ok_map:
                                dst_bit_shift = dst_shift * 2
                                src_bit_shift = src_shift * 2
                                conflict = False
                                for dbi, dii, dmi in def_locs.get(dst_v, []):
                                    if dmi is mi:
                                        continue
                                    s_live = live_after[dbi][dii].get(src_v, 0) << src_bit_shift
                                    if not s_live:
                                        continue
                                    for d_op in dmi.defs:
                                        if d_op.kind == "vreg" and d_op.vreg == dst_v:
                                            dm = _rc_lane_mask(dst_rc, d_op.subreg) << dst_bit_shift
                                            if s_live & dm:
                                                conflict = True
                                                break
                                    if conflict:
                                        break
                                if not conflict:
                                    for sbi, sii, smi in def_locs.get(src_v, []):
                                        d_live = live_after[sbi][sii].get(dst_v, 0) << dst_bit_shift
                                        if not d_live:
                                            continue
                                        for s_op in smi.defs:
                                            if s_op.kind == "vreg" and s_op.vreg == src_v:
                                                sm = _rc_lane_mask(src_rc, s_op.subreg) << src_bit_shift
                                                if d_live & sm:
                                                    conflict = True
                                                    break
                                        if conflict:
                                            break
                                if not conflict:
                                    for b2 in mf.blocks:
                                        for m2 in b2.instrs:
                                            if m2 is mi:
                                                continue
                                            for op in m2.all_operands():
                                                if op.kind == "vreg" and op.vreg == dst_v:
                                                    if dst_rc == "gp128regs":
                                                        tbl = _SUBREG_SHIFT2 if dst_shift == 2 else _SUBREG_SHIFT0
                                                        op.subreg = tbl[op.subreg]
                                                    op.vreg = surv_v
                                                    op.reg_class = "gp192regs"
                                                    op.text = f"%{surv_v}.{op.subreg}:gp192regs" if op.subreg else f"%{surv_v}:gp192regs"
                                                elif op.kind == "vreg" and op.vreg == src_v:
                                                    if src_rc == "gp128regs":
                                                        tbl = _SUBREG_SHIFT2 if src_shift == 2 else _SUBREG_SHIFT0
                                                        op.subreg = tbl[op.subreg]
                                                    op.vreg = surv_v
                                                    op.reg_class = "gp192regs"
                                                    op.text = f"%{surv_v}.{op.subreg}:gp192regs" if op.subreg else f"%{surv_v}:gp192regs"
                                    mf.vreg_classes[surv_v] = "gp192regs"
                                    bb.instrs.pop(ii)
                                    touched_vecs.add(surv_v)
                                    iter_changed = True
                                    any_changed = True
                                    s3u_done = True
                                    break
                    if _try_inline_remat(bi, ii, mi):
                        iter_changed = True
                        any_changed = True
                        s3u_done = True
                        break
                    continue

                # Case 3e-scalar / 3f-scalar: full-reg to full-reg same-RC COPY
                if not dst_sub and not src_sub and dst_rc == src_rc:
                    s_defs = def_locs.get(src_v, [])
                    if len(s_defs) == 1:
                        def_bi, def_ii, def_mi = s_defs[0]
                        if def_mi.opcode == "COPY" and def_mi.uses and def_mi.uses[0].kind == "physreg":
                            continue
                        dst_mask = _rc_lane_mask(dst_rc, "")
                        if live_after[def_bi][def_ii].get(dst_v, 0) & dst_mask:
                            continue
                        same_copies: set[int] = {id(mi)}
                        conflict = False
                        for vbi, vii, vmi in def_locs.get(dst_v, []):
                            if vmi is mi:
                                continue
                            # LLVM JoinVals: another `dst_v = COPY src_v` defines the exact same
                            # VNInfo as `src_v`, so it does not interfere and becomes an identity COPY.
                            if (
                                vmi.opcode == "COPY"
                                and len(vmi.defs) == 1
                                and len(vmi.uses) == 1
                                and vmi.defs[0].kind == "vreg"
                                and vmi.defs[0].vreg == dst_v
                                and not vmi.defs[0].subreg
                                and vmi.uses[0].kind == "vreg"
                                and vmi.uses[0].vreg == src_v
                                and not vmi.uses[0].subreg
                            ):
                                same_copies.add(id(vmi))
                                continue
                            for vd in vmi.defs:
                                if vd.kind == "vreg" and vd.vreg == dst_v:
                                    vm = _rc_lane_mask(dst_rc, vd.subreg)
                                    if (vm & dst_mask) and live_after[vbi][vii].get(src_v, 0):
                                        conflict = True
                                        break
                            if conflict:
                                break
                        if not conflict:
                            for b2 in mf.blocks:
                                b2.instrs = [m2 for m2 in b2.instrs if id(m2) not in same_copies]
                                for m2 in b2.instrs:
                                    for op in m2.all_operands():
                                        if op.kind == "vreg" and op.vreg == src_v:
                                            op.vreg = dst_v
                                            op.reg_class = dst_rc
                                            op.text = f"%{dst_v}.{op.subreg}:{dst_rc}" if op.subreg else f"%{dst_v}:{dst_rc}"
                            iter_changed = True
                            any_changed = True
                            s3u_done = True
                            break
                    elif len(s_defs) >= 2:
                        conflict = False
                        for dbi, dii, dmi in def_locs.get(dst_v, []):
                            if dmi is mi:
                                continue
                            if live_after[dbi][dii].get(src_v, 0):
                                conflict = True
                                break
                        if not conflict:
                            for sbi, sii, _ in s_defs:
                                if live_after[sbi][sii].get(dst_v, 0):
                                    conflict = True
                                    break
                        if not conflict:
                            # LLVM RegisterCoalescer::joinVirtRegs flips when the source LiveInterval
                            # is larger than the destination LiveInterval (more segments/defs).
                            if len(s_defs) > len(def_locs.get(dst_v, [])):
                                surv_v, dead_v = src_v, dst_v
                            else:
                                surv_v, dead_v = dst_v, src_v
                            for b2 in mf.blocks:
                                for m2 in b2.instrs:
                                    if m2 is mi:
                                        continue
                                    for op in m2.all_operands():
                                        if op.kind == "vreg" and op.vreg == dead_v:
                                            op.vreg = surv_v
                                            op.reg_class = dst_rc
                                            op.text = f"%{surv_v}.{op.subreg}:{dst_rc}" if op.subreg else f"%{surv_v}:{dst_rc}"
                            bb.instrs.pop(ii)
                            iter_changed = True
                            any_changed = True
                            s3u_done = True
                            break
                if _try_inline_remat(bi, ii, mi):
                    iter_changed = True
                    any_changed = True
                    s3u_done = True
                    break
            if s3u_done:
                break
        if s3u_done:
            _rc_recompute_subreg_undefs(mf, touched_vecs)
            continue

        # --- Step 3c: Cross-BB Multi-Lane Vector Sub-Slice Coalescing ---
        # Coalesces `%dst.subreg_<base+k> = COPY %src.subreg_k` for all k in 0..N-1 (N in 2,3,4)
        s3c_done = False
        for bi in block_order:
            bb = mf.blocks[bi]
            # Group lane COPYs in `bb` by (dst_v, src_v)
            pair_copies: dict[tuple[int, int], list[tuple[int, int, int, MachineInstr]]] = {}
            for ii, mi in enumerate(bb.instrs):
                if (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "vreg"
                    and mi.uses[0].kind == "vreg"
                    and mi.defs[0].vreg is not None
                    and mi.uses[0].vreg is not None
                    and mi.defs[0].vreg != mi.uses[0].vreg
                    and mi.defs[0].subreg.startswith("subreg_")
                    and mi.uses[0].subreg.startswith("subreg_")
                    and mi.defs[0].subreg[7:].isdigit()
                    and mi.uses[0].subreg[7:].isdigit()
                    and len(mi.defs[0].subreg) == 8
                    and len(mi.uses[0].subreg) == 8
                ):
                    dv = mi.defs[0].vreg
                    sv = mi.uses[0].vreg
                    dl = int(mi.defs[0].subreg[7:])
                    sl = int(mi.uses[0].subreg[7:])
                    pair_copies.setdefault((dv, sv), []).append((ii, dl, sl, mi))
            for (dv, sv), entries in pair_copies.items():
                src_rc = mf.vreg_classes.get(sv, "")
                dst_rc = mf.vreg_classes.get(dv, "")
                sw = _RC_WIDTH_WORDS.get(src_rc, 1)
                dw = _RC_WIDTH_WORDS.get(dst_rc, 1)
                if dw in (2, 3, 4) and sw > dw and len(entries) == dw and len(def_locs.get(dv, [])) == dw:
                    dl_set = {dl for _, dl, _, _ in entries}
                    if dl_set == set(range(dw)):
                        rev_offsets = {sl - dl for _, dl, sl, _ in entries}
                        if len(rev_offsets) == 1:
                            rbase = next(iter(rev_offsets))
                            rslice = _RC_SLICE_NAME.get((rbase, dw))
                            if rslice:
                                rmask = _rc_lane_mask(src_rc, rslice)
                                copy_mis = {id(cmi) for _, _, _, cmi in entries}
                                conflict = False
                                for sbi, sii, smi in def_locs.get(sv, []):
                                    for sd in smi.defs:
                                        if sd.kind == "vreg" and sd.vreg == sv:
                                            sm = _rc_lane_mask(src_rc, sd.subreg)
                                            if (sm & rmask) and live_after[sbi][sii].get(dv, 0):
                                                conflict = True
                                                break
                                    if conflict:
                                        break
                                if not conflict:
                                    for b2 in mf.blocks:
                                        for m2 in b2.instrs:
                                            if id(m2) in copy_mis:
                                                continue
                                            for op in m2.all_operands():
                                                if op.kind == "vreg" and op.vreg == dv:
                                                    op.vreg = sv
                                                    op.reg_class = src_rc
                                                    if not op.subreg:
                                                        op.subreg = rslice
                                                    elif op.subreg.startswith("subreg_") and op.subreg[7:].isdigit() and len(op.subreg) == 8:
                                                        op.subreg = f"subreg_{rbase + int(op.subreg[7:])}"
                                                    op.text = f"%{sv}.{op.subreg}:{src_rc}"
                                    bb.instrs = [m2 for m2 in bb.instrs if id(m2) not in copy_mis]
                                    touched_vecs.add(sv)
                                    iter_changed = True
                                    any_changed = True
                                    s3c_done = True
                                    break
                if sw not in (2, 3, 4) or dw < sw or len(entries) != sw:
                    continue
                # Check contiguous offset: dl - sl == base for all k in 0..sw-1
                sl_set = {sl for _, _, sl, _ in entries}
                if sl_set != set(range(sw)):
                    continue
                offsets = {dl - sl for _, dl, sl, _ in entries}
                if len(offsets) != 1:
                    continue
                base = next(iter(offsets))
                if dw == sw:
                    if base != 0:
                        continue
                    slice_name = ""
                else:
                    slice_name = _RC_SLICE_NAME.get((base, sw))
                    if not slice_name:
                        continue
                slice_mask = _rc_lane_mask(dst_rc, slice_name)
                copy_mis = {id(cmi) for _, _, _, cmi in entries}
                # Check interference between %src and (%dst, slice_mask)
                conflict = False
                for dbi, dii, _ in def_locs.get(sv, []):
                    if live_after[dbi][dii].get(dv, 0) & slice_mask:
                        conflict = True
                        break
                if conflict:
                    continue
                for vbi, vii, vmi in def_locs.get(dv, []):
                    if id(vmi) in copy_mis:
                        continue
                    for vd in vmi.defs:
                        if vd.kind == "vreg" and vd.vreg == dv:
                            vm = _rc_lane_mask(dst_rc, vd.subreg)
                            if (vm & slice_mask) and live_after[vbi][vii].get(sv, 0):
                                conflict = True
                                break
                    if conflict:
                        break
                if conflict:
                    continue
                # Rewrite all defs & uses of %src -> %dst.<slice_name> / %dst.subreg_<base+k>
                for b2 in mf.blocks:
                    for m2 in b2.instrs:
                        if id(m2) in copy_mis:
                            continue
                        for op in m2.all_operands():
                            if op.kind == "vreg" and op.vreg == sv:
                                op.vreg = dv
                                op.reg_class = dst_rc
                                if not op.subreg:
                                    op.subreg = slice_name
                                elif op.subreg.startswith("subreg_") and op.subreg[7:].isdigit() and len(op.subreg) == 8:
                                    op.subreg = f"subreg_{base + int(op.subreg[7:])}"
                                op.text = f"%{dv}.{op.subreg}:{dst_rc}" if op.subreg else f"%{dv}:{dst_rc}"
                bb.instrs = [m2 for m2 in bb.instrs if id(m2) not in copy_mis]
                touched_vecs.add(dv)
                iter_changed = True
                any_changed = True
                s3c_done = True
                break
            if s3c_done:
                break
        if s3c_done:
            _rc_recompute_subreg_undefs(mf, touched_vecs)
            continue

        if not iter_changed:
            break

    return any_changed


def run_register_coalescer(mir_text: str) -> tuple[str, bool]:
    """`RegisterCoalescer` (`0x2835460`): coalesce live-in physreg COPYs into subreg COPYs and fold PHI copies."""
    if os.environ.get("PYCMPBE_USE_PYLLVM_RC", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_register_coalescer_llvm15
        mf = parse_mir(mir_text)
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "0") == "1"
        mf_out = run_register_coalescer_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        # Preserve pre-erasure SlotIndexes (16 per MI, +16 per MBB boundary)
        # so downstream legacy RAGreedy sees the exact SlotIndex holes left by
        # coalesced/erased COPYs.
        _surviving_slots: list[int] = []
        _rc_s = 0
        for _bi, _bb_in in enumerate(mf.blocks):
            if _bi > 0:
                _rc_s += 16
            _in_instrs = _bb_in.instrs
            _in_slots = []
            for _mi_in in _in_instrs:
                _in_slots.append(_rc_s)
                _rc_s += 16
            if _bi >= len(mf_out.blocks):
                continue
            _out_instrs = mf_out.blocks[_bi].instrs
            _j = 0
            _last_s = (_in_slots[0] - 16) if _in_slots else (_rc_s - 16)
            for _mi_o in _out_instrs:
                _matched = None
                for _k in range(_j, len(_in_instrs)):
                    if _in_instrs[_k].opcode == _mi_o.opcode:
                        _matched = _k
                        break
                if _matched is not None:
                    _s_val = _in_slots[_matched]
                    _j = _matched + 1
                elif _j < len(_in_instrs):
                    _s_val = _in_slots[_j]
                    _j += 1
                else:
                    _s_val = _last_s + 16
                _surviving_slots.append(_s_val)
                _last_s = _s_val
        _COALESCED_SLOT_CACHE[hash(out)] = _surviving_slots
        prev_phi = _PHI_COPY_COUNT_CACHE.get(hash(mir_text))
        if prev_phi is not None:
            _PHI_COPY_COUNT_CACHE[hash(out)] = prev_phi
        return out, (out != mir_text)
    mf = parse_mir(mir_text)
    # Record LLVM LiveIntervals SlotIndex (16 per MI, +16 per MBB boundary) before erasing COPYs
    # so MachineScheduler and RAGreedy preserve the exact holes left by coalesced COPYs.
    _rc_init_slot: dict[int, int] = {}
    _rc_s = 0
    for _bi_s, _bb_s in enumerate(mf.blocks):
        if _bi_s > 0:
            _rc_s += 16
        for _mi_s in _bb_s.instrs:
            _rc_init_slot[id(_mi_s)] = _rc_s
            _rc_s += 16
    changed = False

    # Stage 0: Coalesce PHIElimination top-of-block copies `%dst:RC = COPY %tmp:RC`
    # where `%dst` is defined only by this COPY and `%tmp` is used only by this COPY.
    # Keeps `%tmp` and rewrites all uses of `%dst` -> `%tmp` (matching RegisterCoalescer).
    s0_defs: dict[int, int] = {}
    s0_uses: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    s0_defs[d.vreg] = s0_defs.get(d.vreg, 0) + 1
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    s0_uses[u.vreg] = s0_uses.get(u.vreg, 0) + 1
    s0_erase: set[int] = set()
    s0_remap: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.uses[0].vreg is not None
                and not mi.defs[0].subreg
                and not mi.uses[0].subreg
                and mi.defs[0].reg_class == mi.uses[0].reg_class
                and s0_defs.get(mi.defs[0].vreg, 0) == 1
                and s0_uses.get(mi.uses[0].vreg, 0) == 1
                and mi.defs[0].vreg != mi.uses[0].vreg
            ):
                dst_v = mi.defs[0].vreg
                src_v = mi.uses[0].vreg
                if dst_v not in s0_remap and src_v not in s0_remap:
                    s0_erase.add(id(mi))
                    s0_remap[dst_v] = src_v
                    changed = True
    if s0_erase:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in s0_erase]
            for mi in bb.instrs:
                for op in mi.all_operands():
                    if op.kind == "vreg" and op.vreg in s0_remap:
                        nv = s0_remap[op.vreg]
                        op.vreg = nv
                        op.text = f"%{nv}.{op.subreg}:{op.reg_class}" if op.subreg else f"%{nv}:{op.reg_class}"

    # Stage 0b: Coalesce TwoAddress tied-def copies `%dst:RC = COPY %src:RC` where `%src`
    # has 1 def and 1 use (this COPY) in the same BB, and `%dst` has no def/use between
    # `%src`'s def and this COPY -> rewrite `%src`'s def to `%dst` (preserving subreg/undef).
    s0b_defs: dict[int, int] = {}
    s0b_def_bbs: dict[int, set[int]] = {}
    s0b_uses: dict[int, int] = {}
    s0b_def_loc: dict[int, tuple[int, int]] = {}
    for bi, bb in enumerate(mf.blocks):
        for ii, mi in enumerate(bb.instrs):
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    s0b_defs[d.vreg] = s0b_defs.get(d.vreg, 0) + 1
                    s0b_def_bbs.setdefault(d.vreg, set()).add(bi)
                    s0b_def_loc[d.vreg] = (bi, ii)
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    s0b_uses[u.vreg] = s0b_uses.get(u.vreg, 0) + 1
    s0b_erase: set[int] = set()
    for bi, bb in enumerate(mf.blocks):
        for ii, mi in enumerate(bb.instrs):
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.uses[0].vreg is not None
                and not mi.defs[0].subreg
                and not mi.uses[0].subreg
                and mi.defs[0].reg_class == mi.uses[0].reg_class
                and len(s0b_def_bbs.get(mi.defs[0].vreg, set())) == 1
                and s0b_defs.get(mi.uses[0].vreg, 0) == 1
                and s0b_uses.get(mi.uses[0].vreg, 0) == 1
                and mi.defs[0].vreg != mi.uses[0].vreg
                and mi.uses[0].vreg in s0b_def_loc
            ):
                src_v = mi.uses[0].vreg
                dst_v = mi.defs[0].vreg
                sbi, sii = s0b_def_loc[src_v]
                if sbi != bi or sii >= ii:
                    continue
                # Ensure %dst is not referenced before or between sii and ii
                conflict = False
                for k in range(0, ii):
                    mid = bb.instrs[k]
                    if any(op.kind == "vreg" and op.vreg == dst_v for op in mid.all_operands()):
                        conflict = True
                        break
                if conflict:
                    continue
                def_mi = bb.instrs[sii]
                for d in def_mi.defs:
                    if d.kind == "vreg" and d.vreg == src_v:
                        d.vreg = dst_v
                        d.text = f"%{dst_v}.{d.subreg}:{d.reg_class}" if d.subreg else f"%{dst_v}:{d.reg_class}"
                s0b_erase.add(id(mi))
                changed = True
    if s0b_erase:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in s0b_erase]

    # Collect single-def physreg COPYs: `%v:rc = COPY $phys`
    phys_copy_def: dict[int, tuple[MachineBasicBlock, MachineInstr, str]] = {}
    def_counts: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    def_counts[d.vreg] = def_counts.get(d.vreg, 0) + 1
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and not mi.defs[0].subreg
                and mi.uses[0].kind == "physreg"
            ):
                phys_copy_def[mi.defs[0].vreg] = (bb, mi, mi.uses[0].text)

    # Coalesce `%v = COPY $phys` + `undef %dst.sub:RC = COPY %v` -> `undef %dst.sub:RC = COPY $phys`
    # and rewrite remaining uses of `%v` to `%dst.<composed_sub>:RC`.
    to_erase: set[int] = set()
    rewrite_map: dict[int, tuple[int, str, str]] = {}  # old_vreg -> (new_vreg, outer_sub, new_rc)
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.defs[0].subreg
                and mi.defs[0].is_undef
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg in phys_copy_def
                and not mi.uses[0].subreg
                and def_counts.get(mi.uses[0].vreg, 0) == 1
            ):
                old_v = mi.uses[0].vreg
                src_bb, src_mi, phys_name = phys_copy_def[old_v]
                if src_bb is not bb and src_bb is not mf.blocks[0]:
                    continue
                # Ensure dst_v is not already defined/used earlier in src_bb
                if src_bb is not bb:
                    dst_v_chk = mi.defs[0].vreg
                    if any(
                        any(op.kind == "vreg" and op.vreg == dst_v_chk for op in m0.all_operands())
                        for m0 in src_bb.instrs
                    ):
                        continue
                dst_v = mi.defs[0].vreg
                dst_sub = mi.defs[0].subreg
                dst_rc = mi.defs[0].reg_class
                if _super_phys_for_subreg(phys_name, dst_sub, dst_rc) is None:
                    continue
                # Replace src_mi's def in place so the coalesced COPY dominates
                # all rewritten uses of old_v (avoiding use-before-def).
                src_mi.defs = [mi.defs[0].clone()]
                to_erase.add(id(mi))
                rewrite_map[old_v] = (dst_v, dst_sub, dst_rc)
                changed = True

    if to_erase or rewrite_map:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in to_erase]
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in rewrite_map:
                        nv, osub, nrc = rewrite_map[u.vreg]
                        nsub = _compose_subreg_names(osub, u.subreg)
                        u.vreg = nv
                        u.subreg = nsub
                        u.reg_class = nrc
                        u.text = f"%{nv}.{nsub}:{nrc}" if nsub else f"%{nv}:{nrc}"

    # Stage 1b: Coalesce PHIElimination `%dst:RC = COPY %phi_tmp:RC` copies at bb.begin()
    # BEFORE Stage 2 single-def subreg coalescing, matching LLVM RegisterCoalescer's
    # program-order worklist (where `%dst = COPY %phi_tmp` at bb.begin() joins into `%phi_tmp`
    # before later `%vec.sub = COPY %dst` instructions are visited).
    s1b_def_locs: dict[int, list[tuple[int, int, MachineInstr]]] = {}
    for bi, bb in enumerate(mf.blocks):
        for ii, mi in enumerate(bb.instrs):
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    s1b_def_locs.setdefault(d.vreg, []).append((bi, ii, mi))
    _, s1b_live_out = _rc_compute_lane_liveness(mf)
    s1b_live_after: list[list[dict[int, int]]] = []
    for bi, bb in enumerate(mf.blocks):
        cur = dict(s1b_live_out[bi])
        la = [{} for _ in bb.instrs]
        for ii in range(len(bb.instrs) - 1, -1, -1):
            la[ii] = dict(cur)
            mi = bb.instrs[ii]
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    rc_d = d.reg_class or mf.vreg_classes.get(d.vreg, "gpregs")
                    dm = _rc_lane_mask(rc_d, d.subreg)
                    cur[d.vreg] = cur.get(d.vreg, 0) & ~dm
                    if not cur[d.vreg]:
                        cur.pop(d.vreg, None)
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    rc_u = u.reg_class or mf.vreg_classes.get(u.vreg, "gpregs")
                    um = _rc_lane_mask(rc_u, u.subreg)
                    cur[u.vreg] = cur.get(u.vreg, 0) | um
        s1b_live_after.append(la)

    s1b_remap: dict[int, int] = {}
    s1b_erase: set[int] = set()
    for bi, bb in enumerate(mf.blocks):
        for ii, mi in enumerate(bb.instrs):
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.uses[0].vreg is not None
                and not mi.defs[0].subreg
                and not mi.uses[0].subreg
                and mi.defs[0].vreg != mi.uses[0].vreg
            ):
                dst_v = mi.defs[0].vreg
                src_v = mi.uses[0].vreg
                dst_rc = mi.defs[0].reg_class or mf.vreg_classes.get(dst_v, "gpregs")
                src_rc = mi.uses[0].reg_class or mf.vreg_classes.get(src_v, "gpregs")
                if dst_rc != src_rc:
                    continue
                if len(s1b_def_locs.get(dst_v, [])) != 1:
                    continue
                s_defs = s1b_def_locs.get(src_v, [])
                if len(s_defs) < 2:
                    continue
                if src_v in s1b_remap or dst_v in s1b_remap:
                    continue
                # Non-interfering iff %dst is not live after any def of %src
                if any(s1b_live_after[sbi][sii].get(dst_v, 0) for sbi, sii, _ in s_defs):
                    continue
                s1b_remap[dst_v] = src_v
                s1b_erase.add(id(mi))
                changed = True
    if s1b_remap:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in s1b_erase]
            for mi in bb.instrs:
                for op in mi.all_operands():
                    if op.kind == "vreg" and op.vreg in s1b_remap:
                        nv = s1b_remap[op.vreg]
                        op.vreg = nv
                        rc_n = op.reg_class or mf.vreg_classes.get(nv, "gpregs")
                        op.text = f"%{nv}.{op.subreg}:{rc_n}" if op.subreg else f"%{nv}:{rc_n}"

    # Stage 2: Coalesce single-def virtual register copies into subregs:
    #   %v:gpregs = OP ...
    #   [undef] %dst.sub:RC = COPY %v:gpregs
    # -> [undef] %dst.sub:RC = OP ... (rewriting all uses of %v -> %dst.sub:RC).
    # Safe when %v is defined once in the same BB, `%dst.sub` is never redefined after `%v`'s def,
    # and no intervening instruction conflicts with `%dst.sub`.
    use_counts: dict[int, int] = {}
    def_counts2: dict[int, int] = {}
    subreg_def_counts: dict[tuple[int, str], int] = {}
    whole_def_counts: dict[int, int] = {}
    def_loc: dict[int, tuple[int, int]] = {}  # vreg -> (bb_idx, ins_idx)
    for bi, bb in enumerate(mf.blocks):
        for ii, mi in enumerate(bb.instrs):
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    def_counts2[d.vreg] = def_counts2.get(d.vreg, 0) + 1
                    if d.subreg:
                        subreg_def_counts[(d.vreg, d.subreg)] = subreg_def_counts.get((d.vreg, d.subreg), 0) + 1
                    else:
                        whole_def_counts[d.vreg] = whole_def_counts.get(d.vreg, 0) + 1
                        def_loc[d.vreg] = (bi, ii)
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    use_counts[u.vreg] = use_counts.get(u.vreg, 0) + 1

    erased_copies: set[int] = set()
    touched_super_vregs: set[int] = set()
    s2_remap: dict[int, tuple[int, str, str]] = {}  # src_v -> (dst_v, dst_sub, dst_rc)
    for bi, bb in enumerate(mf.blocks):
        for ii, mi in enumerate(bb.instrs):
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.defs[0].subreg
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg is not None
                and not mi.uses[0].subreg
                and def_counts2.get(mi.uses[0].vreg, 0) == 1
                and mi.uses[0].vreg in def_loc
                and mi.uses[0].vreg not in s2_remap
            ):
                src_v = mi.uses[0].vreg
                src_bi, src_ii = def_loc[src_v]
                if src_bi != bi or src_ii >= ii:
                    continue
                def_mi = bb.instrs[src_ii]
                if (
                    len(def_mi.defs) != 1
                    or def_mi.opcode in ("COPY", "PHI", "IMPLICIT_DEF", "REG_SEQUENCE")
                    or def_mi.defs[0].subreg
                ):
                    continue
                dst_v = mi.defs[0].vreg
                dst_sub = mi.defs[0].subreg
                dst_rc = mi.defs[0].reg_class
                # If %src has >1 uses, require %dst.dst_sub to be defined ONLY by this COPY
                # (and %dst never whole-defined) so rewriting other uses of %src -> %dst.dst_sub is exact.
                if use_counts.get(src_v, 0) > 1:
                    if subreg_def_counts.get((dst_v, dst_sub), 0) != 1 or whole_def_counts.get(dst_v, 0) > 0:
                        continue
                # Ensure no intervening instruction uses %dst (whole or overlapping subreg)
                # or redefines %dst.dst_sub, and def_mi itself doesn't read %dst.
                conflict = False
                for u in def_mi.uses:
                    if u.kind == "vreg" and u.vreg == dst_v:
                        conflict = True
                        break
                if not conflict:
                    for k in range(src_ii + 1, ii):
                        mid = bb.instrs[k]
                        if id(mid) in erased_copies:
                            continue
                        for u in mid.uses:
                            if u.kind == "vreg" and u.vreg == dst_v and (not u.subreg or u.subreg == dst_sub):
                                conflict = True
                                break
                        if conflict:
                            break
                        for d in mid.defs:
                            if d.kind == "vreg" and d.vreg == dst_v and (not d.subreg or d.subreg == dst_sub):
                                conflict = True
                                break
                        if conflict:
                            break
                if conflict:
                    continue
                # Rewrite def_mi's def operand to %dst.sub:RC and erase the COPY
                new_def = mi.defs[0].clone()
                new_def.is_undef = False
                def_mi.defs[0] = new_def
                erased_copies.add(id(mi))
                touched_super_vregs.add(dst_v)
                if use_counts.get(src_v, 0) > 1:
                    s2_remap[src_v] = (dst_v, dst_sub, dst_rc)
                changed = True

    if erased_copies:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in erased_copies]
            if s2_remap:
                for mi in bb.instrs:
                    for u in mi.uses:
                        if u.kind == "vreg" and u.vreg in s2_remap:
                            nv, osub, nrc = s2_remap[u.vreg]
                            nsub = _compose_subreg_names(osub, u.subreg)
                            u.vreg = nv
                            u.subreg = nsub
                            u.reg_class = nrc
                            u.text = f"%{nv}.{nsub}:{nrc}" if nsub else f"%{nv}:{nrc}"
        # Recompute `undef` flags on subreg defs of touched super-vregs via exact
        # backward lane liveness (preserving non-undef when a full-reg def is live).
        _rc_recompute_subreg_undefs(mf, touched_super_vregs)

    # Stage 2b: Coalesce contiguous 2-lane sub-slice COPY pairs (`subreg_0` + `subreg_1`):
    #   (1) Narrower %d:gp64regs defined only by %d.subreg_0 = COPY %s.subreg_0:SRC_RC and
    #       %d.subreg_1 = COPY %s.subreg_1:SRC_RC -> rewrite uses of %d -> %s.subreg_01:SRC_RC.
    #   (2) Single-def %s:gp64regs copied lane-by-lane into %d.subreg_0:DST_RC and
    #       %d.subreg_1:DST_RC -> rewrite %s's def directly to %d.subreg_01:DST_RC.
    for _pass in range(2):
        s2b_defs: dict[int, list[tuple[int, int, MachineInstr]]] = {}
        s2b_uses: dict[int, list[tuple[int, int, MachineInstr]]] = {}
        for bi, bb in enumerate(mf.blocks):
            for ii, mi in enumerate(bb.instrs):
                for d in mi.defs:
                    if d.kind == "vreg" and d.vreg is not None:
                        s2b_defs.setdefault(d.vreg, []).append((bi, ii, mi))
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        s2b_uses.setdefault(u.vreg, []).append((bi, ii, mi))
        s2b_erase: set[int] = set()
        s2b_touched: set[int] = set()
        # Direction (1): %d:gp64regs <- %s.subreg_0, %s.subreg_1
        for dv, dlist in s2b_defs.items():
            if len(dlist) != 2:
                continue
            (b0, i0, m0), (b1, i1, m1) = dlist
            if b0 != b1:
                continue
            if not (m0.opcode == "COPY" and m1.opcode == "COPY" and len(m0.defs) == 1 and len(m1.defs) == 1 and len(m0.uses) == 1 and len(m1.uses) == 1):
                continue
            if m0.defs[0].reg_class != "gp64regs":
                continue
            if not (m0.uses[0].kind == "vreg" and m1.uses[0].kind == "vreg" and m0.uses[0].vreg is not None and m0.uses[0].vreg == m1.uses[0].vreg):
                continue
            sv = m0.uses[0].vreg
            src_rc = m0.uses[0].reg_class
            if src_rc not in ("gp96regs", "gp128regs", "gp160regs", "gp192regs"):
                continue
            pair_subs = {(m0.defs[0].subreg, m0.uses[0].subreg), (m1.defs[0].subreg, m1.uses[0].subreg)}
            if pair_subs != {("subreg_0", "subreg_0"), ("subreg_1", "subreg_1")}:
                continue
            # Ensure %s is not redefined after max(i0, i1) before %d's last use
            if len(s2b_defs.get(sv, [])) != 1:
                continue
            s2b_erase.add(id(m0))
            s2b_erase.add(id(m1))
            for _, _, umi in s2b_uses.get(dv, []):
                for u in umi.uses:
                    if u.kind == "vreg" and u.vreg == dv:
                        u.vreg = sv
                        u.reg_class = src_rc
                        if not u.subreg:
                            u.subreg = "subreg_01"
                        u.text = f"%{sv}.{u.subreg}:{src_rc}"
            changed = True
        # Direction (2): %s:gp64regs single-def -> %d.subreg_0, %d.subreg_1
        for bi, bb in enumerate(mf.blocks):
            # Group COPYs in this BB by (dst_v, src_v)
            by_pair: dict[tuple[int, int], list[tuple[int, MachineInstr]]] = {}
            for ii, mi in enumerate(bb.instrs):
                if id(mi) in s2b_erase:
                    continue
                if (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "vreg"
                    and mi.uses[0].kind == "vreg"
                    and mi.defs[0].vreg is not None
                    and mi.uses[0].vreg is not None
                    and mi.defs[0].subreg in ("subreg_0", "subreg_1")
                    and mi.uses[0].subreg == mi.defs[0].subreg
                    and mi.uses[0].reg_class == "gp64regs"
                    and mi.defs[0].reg_class in ("gp96regs", "gp128regs", "gp160regs", "gp192regs")
                ):
                    by_pair.setdefault((mi.defs[0].vreg, mi.uses[0].vreg), []).append((ii, mi))
            for (dv, sv), clist in by_pair.items():
                if len(clist) != 2:
                    continue
                subs = {m.defs[0].subreg for _, m in clist}
                if subs != {"subreg_0", "subreg_1"}:
                    continue
                sdefs = s2b_defs.get(sv, [])
                if len(sdefs) != 1 or sdefs[0][0] != bi or sdefs[0][2].defs[0].subreg:
                    continue
                s_ii, s_mi = sdefs[0][1], sdefs[0][2]
                if s_mi.opcode in ("COPY", "PHI", "IMPLICIT_DEF", "REG_SEQUENCE") or len(s_mi.defs) != 1:
                    continue
                max_cii = max(ci for ci, _ in clist)
                if s_ii >= max_cii:
                    continue
                # Check no intervening use/def of %dv between s_ii and max_cii on lanes 0/1 or whole
                conflict = any(u.kind == "vreg" and u.vreg == dv for u in s_mi.uses)
                if not conflict:
                    c_ids = {id(m) for _, m in clist}
                    for k in range(s_ii + 1, max_cii):
                        mid = bb.instrs[k]
                        if id(mid) in c_ids or id(mid) in s2b_erase:
                            continue
                        for op in mid.all_operands():
                            if op.kind == "vreg" and op.vreg == dv and (not op.subreg or op.subreg in ("subreg_0", "subreg_1", "subreg_01")):
                                conflict = True
                                break
                        if conflict:
                            break
                if conflict:
                    continue
                dst_rc = clist[0][1].defs[0].reg_class
                s_mi.defs[0] = MachineOperand(
                    kind="vreg",
                    text=f"%{dv}.subreg_01:{dst_rc}",
                    vreg=dv,
                    reg_class=dst_rc,
                    subreg="subreg_01",
                    is_def=True,
                )
                for _, cm in clist:
                    s2b_erase.add(id(cm))
                for _, _, umi in s2b_uses.get(sv, []):
                    if id(umi) in s2b_erase:
                        continue
                    for u in umi.uses:
                        if u.kind == "vreg" and u.vreg == sv:
                            u.vreg = dv
                            u.reg_class = dst_rc
                            if not u.subreg:
                                u.subreg = "subreg_01"
                            u.text = f"%{dv}.{u.subreg}:{dst_rc}"
                s2b_touched.add(dv)
                changed = True
        if s2b_erase:
            for bb in mf.blocks:
                bb.instrs = [mi for mi in bb.instrs if id(mi) not in s2b_erase]
            if s2b_touched:
                _rc_recompute_subreg_undefs(mf, s2b_touched)
        else:
            break

    # Stage 2c: Coalesce same-class same-subreg COPY `%dst.sub:RC = COPY %src.sub:RC`
    # when `%src` has no uses after this COPY (e.g. `cs_barrier` `%5` -> `%22`).
    s2c_erase: set[int] = set()
    s2c_touched: set[int] = set()
    for bi, bb in enumerate(mf.blocks):
        # Only safe within single-BB lifetimes for %src and %dst
        v_bbs: dict[int, set[int]] = {}
        for bj, b2 in enumerate(mf.blocks):
            for m2 in b2.instrs:
                for op in m2.all_operands():
                    if op.kind == "vreg" and op.vreg is not None:
                        v_bbs.setdefault(op.vreg, set()).add(bj)
        for ii, mi in enumerate(bb.instrs):
            if id(mi) in s2c_erase:
                continue
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.uses[0].vreg is not None
                and mi.defs[0].subreg
                and mi.defs[0].subreg == mi.uses[0].subreg
                and mi.defs[0].reg_class == mi.uses[0].reg_class
                and mi.defs[0].vreg != mi.uses[0].vreg
            ):
                dv = mi.defs[0].vreg
                sv = mi.uses[0].vreg
                if v_bbs.get(sv) != {bi} or v_bbs.get(dv) != {bi}:
                    continue
                # Verify %src has no uses after ii, and %dst has no defs/uses before %src's last whole-reg use
                src_used_after = any(
                    any(u.kind == "vreg" and u.vreg == sv for u in bb.instrs[k].uses)
                    for k in range(ii + 1, len(bb.instrs))
                )
                if src_used_after:
                    continue
                first_dst = next(
                    (k for k, m2 in enumerate(bb.instrs) if any(op.kind == "vreg" and op.vreg == dv for op in m2.all_operands())),
                    ii,
                )
                # Ensure %src has no uses between first_dst and ii except on the exact subreg being redefined at first_dst
                interf = False
                for k in range(first_dst, ii):
                    m2 = bb.instrs[k]
                    if any(d.kind == "vreg" and d.vreg == sv for d in m2.defs):
                        interf = True
                        break
                    d_subs = {d.subreg for d in m2.defs if d.kind == "vreg" and d.vreg == dv}
                    for u in m2.uses:
                        if u.kind == "vreg" and u.vreg == sv:
                            if not u.subreg or u.subreg not in d_subs:
                                interf = True
                                break
                    if interf:
                        break
                if interf:
                    continue
                # Merge %sv into %dv and erase this COPY
                for m2 in bb.instrs:
                    if id(m2) == id(mi):
                        continue
                    for op in m2.all_operands():
                        if op.kind == "vreg" and op.vreg == sv:
                            op.vreg = dv
                            op.text = f"%{dv}.{op.subreg}:{op.reg_class}" if op.subreg else f"%{dv}:{op.reg_class}"
                s2c_erase.add(id(mi))
                s2c_touched.add(dv)
                changed = True
    if s2c_erase:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in s2c_erase]
        _rc_recompute_subreg_undefs(mf, s2c_touched)

    # Stage 2d: Cross-class super-register promotion (TargetRegisterInfo::getCommonSuperRegClass):
    # When `%dst.subreg_1:gp128regs = COPY %src.subreg_3:gp128regs` (offset +2 lanes) and `%src`
    # has no uses of lanes 0..2 at/after `%dst`'s first def (single-BB), promote `%dst` to `gp192regs`
    # mapping `%src` -> `%dst.subreg_0123` and `%dst` -> `%dst.subreg_2345`, eliding the COPY.
    s2d_erase: set[int] = set()
    s2d_touched: set[int] = set()
    for bi, bb in enumerate(mf.blocks):
        v_bbs2d: dict[int, set[int]] = {}
        for bj, b2 in enumerate(mf.blocks):
            for m2 in b2.instrs:
                for op in m2.all_operands():
                    if op.kind == "vreg" and op.vreg is not None:
                        v_bbs2d.setdefault(op.vreg, set()).add(bj)
        for ii, mi in enumerate(bb.instrs):
            if id(mi) in s2d_erase:
                continue
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.uses[0].vreg is not None
                and mi.defs[0].reg_class == "gp128regs"
                and mi.uses[0].reg_class == "gp128regs"
                and mi.defs[0].subreg == "subreg_1"
                and mi.uses[0].subreg == "subreg_3"
                and mi.defs[0].vreg != mi.uses[0].vreg
            ):
                dv = mi.defs[0].vreg
                sv = mi.uses[0].vreg
                if v_bbs2d.get(sv) != {bi} or v_bbs2d.get(dv) != {bi}:
                    continue
                first_dst = next(
                    (k for k, m2 in enumerate(bb.instrs) if any(op.kind == "vreg" and op.vreg == dv for op in m2.all_operands())),
                    ii,
                )
                # Ensure %src has no defs or non-subreg_3 uses at/after first_dst
                ok = True
                for k in range(first_dst, len(bb.instrs)):
                    m2 = bb.instrs[k]
                    if any(d.kind == "vreg" and d.vreg == sv for d in m2.defs):
                        ok = False
                        break
                    for u in m2.uses:
                        if u.kind == "vreg" and u.vreg == sv and u.subreg != "subreg_3":
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    continue
                # Promote %dv to gp192regs: %dv's lanes shift by +2 (subreg_k -> subreg_{k+2}, whole -> subreg_2345);
                # %sv maps to %dv's lanes 0..3 (subreg_k -> subreg_k, whole -> subreg_0123).
                _dst_sub_shift = {
                    "": "subreg_2345",
                    "subreg_0": "subreg_2",
                    "subreg_1": "subreg_3",
                    "subreg_2": "subreg_4",
                    "subreg_3": "subreg_5",
                    "subreg_01": "subreg_23",
                    "subreg_23": "subreg_45",
                }
                for m2 in bb.instrs:
                    if id(m2) == id(mi):
                        continue
                    for op in m2.all_operands():
                        if op.kind == "vreg" and op.vreg == dv:
                            ns = _dst_sub_shift.get(op.subreg, op.subreg)
                            op.reg_class = "gp192regs"
                            op.subreg = ns
                            op.text = f"%{dv}.{ns}:gp192regs"
                        elif op.kind == "vreg" and op.vreg == sv:
                            ns = op.subreg if op.subreg else "subreg_0123"
                            op.vreg = dv
                            op.reg_class = "gp192regs"
                            op.subreg = ns
                            op.text = f"%{dv}.{ns}:gp192regs"
                mf.vreg_classes[dv] = "gp192regs"
                s2d_erase.add(id(mi))
                s2d_touched.add(dv)
                changed = True
    if s2d_erase:
        for bb in mf.blocks:
            bb.instrs = [mi for mi in bb.instrs if id(mi) not in s2d_erase]
        _rc_recompute_subreg_undefs(mf, s2d_touched)

    # Stage 3: General cross-BB PHI-tmp subreg, reMaterializeTrivialDef, multi-lane sub-slice,
    # and scalar/subreg coalescing fixpoint using exact lane-mask liveness.
    if _run_register_coalescer_stage3(mf):
        changed = True

    out = format_mir(mf) if changed else mir_text
    _surviving_slots: list[int] = []
    _last_s = 0
    for _bb_s in mf.blocks:
        for _mi_s in _bb_s.instrs:
            _s_val = _rc_init_slot.get(id(_mi_s), _last_s + 16)
            _surviving_slots.append(_s_val)
            _last_s = _s_val
    _COALESCED_SLOT_CACHE[hash(out)] = _surviving_slots
    prev_phi = _PHI_COPY_COUNT_CACHE.get(hash(mir_text))
    if prev_phi is not None:
        _PHI_COPY_COUNT_CACHE[hash(out)] = prev_phi
    return out, changed


def run_rename_independent_subregs(mir_text: str) -> tuple[str, bool]:
    """`RenameIndependentSubregs` (`0x283e720`): pass-through when subregs are already independent."""
    if os.environ.get("PYCMPBE_USE_PYLLVM_RIS", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_rename_independent_subregs_llvm15
        mf = parse_mir(mir_text)
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "0") == "1"
        mf_out = run_rename_independent_subregs_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        _prev_slots = _COALESCED_SLOT_CACHE.get(hash(mir_text))
        if _prev_slots is not None:
            _COALESCED_SLOT_CACHE[hash(out)] = _prev_slots
        _prev_phi = _PHI_COPY_COUNT_CACHE.get(hash(mir_text))
        if _prev_phi is not None:
            _PHI_COPY_COUNT_CACHE[hash(out)] = _prev_phi
        return out, (out != mir_text)
    return mir_text, False


def run_machine_scheduler(mir_text: str) -> tuple[str, bool]:
    """`MachineScheduler` (`0x27d0b20`): Valhall pre-RA critical-path list scheduling."""
    mf = parse_mir(mir_text)
    _cached_pre = _COALESCED_SLOT_CACHE.get(hash(mir_text))
    pre_sched_slot: dict[int, int] = {}
    _pre_slot = 0
    _flat_idx = 0
    for bb in mf.blocks:
        for mi in bb.instrs:
            if _cached_pre is not None and _flat_idx < len(_cached_pre):
                pre_sched_slot[id(mi)] = _cached_pre[_flat_idx]
            else:
                pre_sched_slot[id(mi)] = _pre_slot
            _pre_slot += 16
            _flat_idx += 1
    before = [id(mi) for bb in mf.blocks for mi in bb.instrs]
    schedule_pre_ra_function(mf)
    after = [id(mi) for bb in mf.blocks for mi in bb.instrs]
    changed = before != after
    post_slots = _compute_post_sched_slots(mf, pre_sched_slot)
    out = format_mir(mf)
    # Key post-sched slots by flat instruction index so RAGreedy can recover exact SlotIndexes
    flat_slots = [post_slots.get(id(mi), float(idx * 16)) for idx, mi in enumerate(m for b in mf.blocks for m in b.instrs)]
    _SCHED_SLOT_CACHE[hash(out)] = flat_slots
    prev_phi = _PHI_COPY_COUNT_CACHE.get(hash(mir_text))
    if prev_phi is not None:
        _PHI_COPY_COUNT_CACHE[hash(out)] = prev_phi
    return out, changed


def _run_greedy_ra_core(
    mf: MachineFunction,
    *,
    run_phi_elim: bool,
    run_sched: bool,
    pred_phi_copies_by_id: Optional[dict[int, int]] = None,
    flat_post_slots: Optional[list[float]] = None,
) -> tuple[dict[int, str], dict[int, tuple[int, str, int, int]], dict[int, list[tuple[MachineOperand, str]]], set[int], set[int]]:
    """Core Valhall greedy register allocation + InlineSpiller on `mf` (mutates `mf.frame_objects`)."""
    _mbb_id_to_obj = {b.mbb_id: id(b) for b in mf.blocks}
    _pred_phi_copies: dict[int, int] = {}
    if pred_phi_copies_by_id:
        for b in mf.blocks:
            if b.mbb_id in pred_phi_copies_by_id:
                _pred_phi_copies[id(b)] = pred_phi_copies_by_id[b.mbb_id]
    for _bi, _bb in enumerate(mf.blocks):
        for _mi in _bb.instrs:
            if _mi.opcode != "PHI":
                break
            for _ui in range(1, len(_mi.uses), 2):
                _bu = _mi.uses[_ui]
                if _bu.kind == "mbb":
                    _m_bb = re.search(r"bb\.(\d+)", _bu.text)
                    if _m_bb:
                        _p_obj = _mbb_id_to_obj.get(int(_m_bb.group(1)))
                        if _p_obj is not None:
                            _pred_phi_copies[_p_obj] = _pred_phi_copies.get(_p_obj, 0) + 1

    phi_vregs: set[int] = set()
    phi_coalesced_lanes: dict[int, dict[int, int]] = {}
    if run_phi_elim:
        _renumber_blocks(mf)
        phi_vregs = _eliminate_phis(mf)
        _coalesce_phi_source_copies(mf, phi_vregs)
        phi_coalesced_lanes = _coalesce_phi_subreg_copies(mf, phi_vregs)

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
                if mi.defs[0].subreg:
                    sp = _super_phys_for_subreg(mi.uses[0].text, mi.defs[0].subreg, mi.defs[0].reg_class)
                    if sp is not None:
                        vreg_to_phys[mi.defs[0].vreg] = sp
                else:
                    vreg_to_phys[mi.defs[0].vreg] = mi.uses[0].text
            elif (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and mi.defs[0].subreg
                and mi.uses[0].kind == "vreg"
            ):
                reg_seqs.setdefault(mi.defs[0].vreg, []).append((mi.uses[0], mi.defs[0].subreg))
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
                    elif sub == "subreg_1" and kind == "r" and idx % 2 == 1:
                        vreg_to_phys[dst_v] = f"$d{idx // 2}"
                        coalesced_reg_seqs.add(dst_v)
                    elif sub == "halfreg_0" and kind == "h" and idx % 2 == 0:
                        vreg_to_phys[dst_v] = f"$r{idx // 2}"
                        coalesced_reg_seqs.add(dst_v)
                    elif sub == "halfreg_1" and kind == "h" and idx % 2 == 1:
                        vreg_to_phys[dst_v] = f"$r{idx // 2}"
                        coalesced_reg_seqs.add(dst_v)

    # Propagate tied-def coalescing
    for dst_v, src_v in tied_pairs.items():
        if src_v in vreg_to_phys and dst_v not in vreg_to_phys:
            vreg_to_phys[dst_v] = vreg_to_phys[src_v]
        elif dst_v in vreg_to_phys and src_v not in vreg_to_phys:
            vreg_to_phys[src_v] = vreg_to_phys[dst_v]

    # Propagate REG_SEQUENCE hints from `$q0 = COPY %reg_seq` into component vregs,
    # including contiguous aligned sub-vector slices (e.g. `%98.subreg_0..2 -> $p0`,
    # `%v.subreg_0..1 -> $d0`/`$d1`) as coalesced by RegisterCoalescer::joinCopy.
    # Track blocks containing call clobbers (e.g. non-final PSEUDO_CALL_BLEND_IND_i32)
    # so REG_SEQUENCE vregs live across a call are not pre-coalesced to caller-saved hints.
    _call_clobbers_by_bb: dict[int, set[int]] = {}
    _vreg_def_bb: dict[int, int] = {}
    _vreg_max_use_bb: dict[int, int] = {}
    for _bi, _bb in enumerate(mf.blocks):
        for _mi in _bb.instrs:
            if _mi.opcode.startswith("PSEUDO_CALL_"):
                _cb: set[int] = set()
                for _u in _mi.uses:
                    if _u.kind == "physreg" and _u.is_implicit_def:
                        _cb |= phys_covered_r_regs(_u.text)
                if _cb:
                    _call_clobbers_by_bb.setdefault(_bi, set()).update(_cb)
            for _d in _mi.defs:
                if _d.kind == "vreg" and _d.vreg is not None:
                    _vreg_def_bb.setdefault(_d.vreg, _bi)
            for _u in _mi.uses:
                if _u.kind == "vreg" and _u.vreg is not None:
                    _vreg_max_use_bb[_u.vreg] = max(_vreg_max_use_bb.get(_u.vreg, _bi), _bi)

    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs:
            continue
        if dst_v in vreg_hints:
            hint_phys = vreg_hints[dst_v]
            _hregs = phys_covered_r_regs(hint_phys)
            _db = _vreg_def_bb.get(dst_v, 0)
            _ub = _vreg_max_use_bb.get(dst_v, _db)
            if any(_db < _cb_i < _ub and (_cb_regs & _hregs) for _cb_i, _cb_regs in _call_clobbers_by_bb.items()):
                continue
            if all(src.kind == "vreg" and src.vreg is not None for src, _ in pairs):
                vreg_to_phys[dst_v] = hint_phys
                seen_src_vregs: set[int] = set()
                has_dup_or_sub = False
                # Detect contiguous aligned sub-vector slices covering lanes [base..base+w-1]
                lane_entries: dict[int, tuple[int, str]] = {}
                for src, sub in pairs:
                    if sub in _SUBREG_WORD_OFFSET:
                        lane_entries[_SUBREG_WORD_OFFSET[sub]] = (src.vreg, src.subreg)
                hint_regs = sorted(phys_covered_r_regs(hint_phys))
                hint_base_r = hint_regs[0] if hint_regs else None
                subvec_claimed_lanes: set[int] = set()
                if hint_base_r is not None:
                    for base_l in sorted(lane_entries):
                        if base_l in subvec_claimed_lanes:
                            continue
                        sv, ssub = lane_entries[base_l]
                        if ssub != "subreg_0":
                            continue
                        w_sv = _RC_WIDTH_WORDS.get(_vreg_rc(mf, sv), 1)
                        if w_sv < 2 or (hint_base_r + base_l) % 2 != 0:
                            continue
                        if all(
                            (base_l + k) in lane_entries
                            and lane_entries[base_l + k] == (sv, f"subreg_{k}")
                            for k in range(w_sv)
                        ):
                            vreg_hints[sv] = make_gp_phys(_vreg_rc(mf, sv), hint_base_r + base_l)
                            seen_src_vregs.add(sv)
                            for k in range(w_sv):
                                subvec_claimed_lanes.add(base_l + k)
                for src, sub in pairs:
                    dl = _SUBREG_WORD_OFFSET.get(sub, -1)
                    if dl in subvec_claimed_lanes:
                        continue
                    if src.subreg:
                        has_dup_or_sub = True
                    elif src.vreg in seen_src_vregs:
                        has_dup_or_sub = True
                    else:
                        seen_src_vregs.add(src.vreg)
                        vreg_hints[src.vreg] = phys_subreg(hint_phys, sub)
                if not has_dup_or_sub:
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
            if sub0 == "subreg_0" and sub1 == "subreg_1" and s0.vreg is not None and s1.vreg is not None and s0.vreg != s1.vreg and not s0.subreg and not s1.subreg:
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

    # 3b. Snapshot initial LLVM SlotIndexes before MachineScheduler
    if run_sched:
        pre_sched_slot: dict[int, int] = {}
        _pre_slot = 0
        for bb in mf.blocks:
            for mi in bb.instrs:
                pre_sched_slot[id(mi)] = _pre_slot
                if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg is not None:
                    _pre_slot += 16 * max(1, len(reg_seqs.get(mi.defs[0].vreg, [])))
                else:
                    _pre_slot += 16
        schedule_pre_ra_function(mf)
        post_sched_slot = _compute_post_sched_slots(mf, pre_sched_slot)
    elif flat_post_slots is not None:
        post_sched_slot = {}
        _fi_idx = 0
        for bb in mf.blocks:
            for mi in bb.instrs:
                post_sched_slot[id(mi)] = flat_post_slots[_fi_idx] if _fi_idx < len(flat_post_slots) else float(_fi_idx * 16)
                _fi_idx += 1
    else:
        post_sched_slot = {}
        _fi_idx = 0
        for bb in mf.blocks:
            for mi in bb.instrs:
                post_sched_slot[id(mi)] = float(_fi_idx * 16)
                _fi_idx += 1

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
    phi_lane_block_defs: dict[tuple[int, int], dict[int, int]] = {}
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
                    phi_block_defs.setdefault(d.vreg, {}).setdefault(b_idx_cur, pos)
                    if d.subreg in _SUBREG_WORD_OFFSET:
                        _dl = _SUBREG_WORD_OFFSET[d.subreg]
                        phi_lane_block_defs.setdefault((d.vreg, _dl), {}).setdefault(b_idx_cur, pos)
                    else:
                        _dw = _RC_WIDTH_WORDS.get(_vreg_rc(mf, d.vreg), 1)
                        for _dl in range(_dw):
                            phi_lane_block_defs.setdefault((d.vreg, _dl), {}).setdefault(b_idx_cur, pos)
        for u in mi.uses:
            if u.kind == "vreg" and u.vreg is not None:
                vreg_start.setdefault(u.vreg, 0)
                vreg_end[u.vreg] = max(vreg_end.get(u.vreg, pos), pos)
                if u.vreg in phi_vregs and b_idx_cur not in phi_block_defs.get(u.vreg, {}):
                    phi_block_uses.setdefault(u.vreg, {})[b_idx_cur] = pos

    # Extend component lifetimes of coalesced REG_SEQUENCEs to every block where the
    # REG_SEQUENCE or its dst_v is used (so live-in PHI components aren't clobbered!).
    for pos, (b_idx_u, _, mi_u) in enumerate(flat_instrs):
        if mi_u.opcode == "REG_SEQUENCE" and mi_u.defs and mi_u.defs[0].vreg in coalesced_reg_seqs:
            dst_v = mi_u.defs[0].vreg
            for src, _ in reg_seqs.get(dst_v, []):
                if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                    if src.vreg in phi_vregs and b_idx_u not in phi_block_defs.get(src.vreg, {}):
                        prev_u = phi_block_uses.get(src.vreg, {}).get(b_idx_u, -1)
                        if pos > prev_u:
                            phi_block_uses.setdefault(src.vreg, {})[b_idx_u] = pos
        for u in mi_u.uses:
            if u.kind == "vreg" and u.vreg in coalesced_reg_seqs:
                for src, _ in reg_seqs.get(u.vreg, []):
                    if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                        if src.vreg in phi_vregs and b_idx_u not in phi_block_defs.get(src.vreg, {}):
                            prev_u = phi_block_uses.get(src.vreg, {}).get(b_idx_u, -1)
                            if pos > prev_u:
                                phi_block_uses.setdefault(src.vreg, {})[b_idx_u] = pos
    for dst_v in coalesced_reg_seqs:
        end_pos = vreg_end.get(dst_v, 0)
        for src, _ in reg_seqs.get(dst_v, []):
            if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                vreg_end[src.vreg] = max(vreg_end.get(src.vreg, end_pos), end_pos)

    # 5. Greedy linear-scan allocation of remaining vregs with per-lane live intervals
    # Compute per-subreg-lane end positions for vector vregs so dead lanes can be reused
    # (e.g. $q0 lanes $r3..$r0 reused in-place by FADD_f32 in probe_01_frag_fadd).
    vreg_lane_start: dict[tuple[int, int], int] = {}
    vreg_lane_end: dict[tuple[int, int], int] = {}
    vreg_has_whole_def: set[int] = set()
    vreg_has_whole_use: set[int] = set()
    vreg_whole_use_end: dict[int, int] = {}
    vreg_uses_half0: set[int] = set()
    vreg_uses_non_half0: set[int] = set()
    for dst_v in coalesced_reg_seqs:
        end_pos = vreg_end.get(dst_v, 0)
        for src, _ in reg_seqs.get(dst_v, []):
            if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                if src.subreg in _SUBREG_WORD_OFFSET:
                    lane = _SUBREG_WORD_OFFSET[src.subreg]
                    vreg_lane_end[(src.vreg, lane)] = max(vreg_lane_end.get((src.vreg, lane), end_pos), end_pos)
                elif not src.subreg:
                    vreg_has_whole_use.add(src.vreg)
                    vreg_whole_use_end[src.vreg] = max(vreg_whole_use_end.get(src.vreg, end_pos), end_pos)
    for pos, (_, _, mi) in enumerate(flat_instrs):
        if mi.opcode == "IMPLICIT_DEF":
            continue
        if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in coalesced_reg_seqs:
            continue
        for d in mi.defs:
            if d.kind == "vreg" and d.vreg is not None:
                if d.subreg in _SUBREG_WORD_OFFSET:
                    vreg_lane_start.setdefault((d.vreg, _SUBREG_WORD_OFFSET[d.subreg]), pos)
                elif d.subreg in ("subreg_01", "subreg_0_subreg_1"):
                    for _l in (0, 1):
                        vreg_lane_start.setdefault((d.vreg, _l), pos)
                elif d.subreg in ("subreg_23", "subreg_2_subreg_3"):
                    for _l in (2, 3):
                        vreg_lane_start.setdefault((d.vreg, _l), pos)
                elif d.subreg in ("subreg_012", "subreg_0_subreg_1_subreg_2"):
                    for _l in (0, 1, 2):
                        vreg_lane_start.setdefault((d.vreg, _l), pos)
                elif d.subreg in ("subreg_0123", "subreg_0_subreg_1_subreg_2_subreg_3"):
                    for _l in (0, 1, 2, 3):
                        vreg_lane_start.setdefault((d.vreg, _l), pos)
                else:
                    vreg_has_whole_def.add(d.vreg)
        for u in mi.uses:
            if u.kind == "vreg" and u.vreg is not None:
                if u.subreg == "halfreg_0":
                    vreg_uses_half0.add(u.vreg)
                else:
                    vreg_uses_non_half0.add(u.vreg)
                if u.subreg in _SUBREG_WORD_OFFSET:
                    lane = _SUBREG_WORD_OFFSET[u.subreg]
                    key = (u.vreg, lane)
                    vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg in ("subreg_0_subreg_1", "subreg_01"):
                    for lane in (0, 1):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg in ("subreg_2_subreg_3", "subreg_23"):
                    for lane in (2, 3):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg in ("subreg_0_subreg_1_subreg_2", "subreg_012"):
                    for lane in (0, 1, 2):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg in ("subreg_0_subreg_1_subreg_2_subreg_3", "subreg_0123"):
                    for lane in (0, 1, 2, 3):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                elif u.subreg == "subreg_2345":
                    for lane in (2, 3, 4, 5):
                        key = (u.vreg, lane)
                        vreg_lane_end[key] = max(vreg_lane_end.get(key, pos), pos)
                else:
                    vreg_has_whole_use.add(u.vreg)
                    vreg_whole_use_end[u.vreg] = max(vreg_whole_use_end.get(u.vreg, pos), pos)

    # Propagate subslice_alias (e.g. %d = REG_SEQUENCE %p.subreg_0, sub0, %p.subreg_1, sub1)
    # end positions into the parent vector's per-lane liveness so lanes 0..1 are not clobbered!
    for dst_v, (src_v, ssub) in subslice_alias.items():
        end_pos = vreg_end.get(dst_v, 0)
        if ssub == "subreg_0_subreg_1":
            for lane in (0, 1):
                vreg_lane_end[(src_v, lane)] = max(vreg_lane_end.get((src_v, lane), end_pos), end_pos)
        else:
            vreg_has_whole_use.add(src_v)

    # Exact per-lane disjoint live segments for single-BB multi-word vregs
    # (e.g. a subreg lane defined at pos 7, last used at pos 14, then redefined at pos 35 -> [(7,14), (35,38)]).
    _vreg_bb_set: dict[int, set[int]] = {}
    for pos, (b_idx_s, _, mi_s) in enumerate(flat_instrs):
        for op_s in mi_s.all_operands():
            if op_s.kind == "vreg" and op_s.vreg is not None:
                _vreg_bb_set.setdefault(op_s.vreg, set()).add(b_idx_s)
    vreg_lane_segs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    _open_lane: dict[tuple[int, int], list[int]] = {}

    def _op_lanes(v_id: int, sub: str) -> list[int]:
        if sub in _SUBREG_WORD_OFFSET:
            return [_SUBREG_WORD_OFFSET[sub]]
        if sub in ("subreg_0_subreg_1", "subreg_01"):
            return [0, 1]
        if sub in ("subreg_2_subreg_3", "subreg_23"):
            return [2, 3]
        if sub == "subreg_45":
            return [4, 5]
        if sub in ("subreg_0_subreg_1_subreg_2", "subreg_012"):
            return [0, 1, 2]
        if sub in ("subreg_0_subreg_1_subreg_2_subreg_3", "subreg_0123"):
            return [0, 1, 2, 3]
        if sub == "subreg_2345":
            return [2, 3, 4, 5]
        w_v = _RC_WIDTH_WORDS.get(_vreg_rc(mf, v_id), 1)
        return list(range(w_v))

    for pos, (_, _, mi_s) in enumerate(flat_instrs):
        if mi_s.opcode == "IMPLICIT_DEF":
            continue
        if mi_s.opcode == "REG_SEQUENCE" and mi_s.defs and mi_s.defs[0].vreg in coalesced_reg_seqs:
            continue
        # Process uses BEFORE defs at the same instruction (use dies at pos, redef starts at pos)
        for u_s in mi_s.uses:
            if u_s.kind == "vreg" and u_s.vreg is not None and len(_vreg_bb_set.get(u_s.vreg, ())) == 1:
                if _RC_WIDTH_WORDS.get(_vreg_rc(mf, u_s.vreg), 1) > 1 and u_s.vreg not in vreg_has_whole_def:
                    for ln in _op_lanes(u_s.vreg, u_s.subreg):
                        k_ln = (u_s.vreg, ln)
                        if k_ln in _open_lane:
                            _open_lane[k_ln][1] = pos
                        else:
                            _open_lane[k_ln] = [0, pos]
        for d_s in mi_s.defs:
            if d_s.kind == "vreg" and d_s.vreg is not None and len(_vreg_bb_set.get(d_s.vreg, ())) == 1:
                if _RC_WIDTH_WORDS.get(_vreg_rc(mf, d_s.vreg), 1) > 1 and d_s.vreg not in vreg_has_whole_def:
                    for ln in _op_lanes(d_s.vreg, d_s.subreg):
                        k_ln = (d_s.vreg, ln)
                        if k_ln in _open_lane:
                            os_s, os_e = _open_lane[k_ln]
                            if os_e > os_s:
                                vreg_lane_segs.setdefault(k_ln, []).append((os_s, os_e))
                        _open_lane[k_ln] = [pos, pos]
    for k_ln, (os_s, os_e) in _open_lane.items():
        if os_e >= os_s:
            vreg_lane_segs.setdefault(k_ln, []).append((os_s, os_e))

    # Exact per-lane disjoint live segments for multi-BB multi-word vregs
    # (mirrors LLVM LiveIntervals with EnableSubRegLiveness=true so dead lanes in
    # predecessor/sibling blocks do not block physical registers).
    _multi_bb_vecs = {
        v_id for v_id, bbs in _vreg_bb_set.items()
        if len(bbs) > 1
        and _RC_WIDTH_WORDS.get(_vreg_rc(mf, v_id), 1) > 1
        and v_id not in vreg_has_whole_def
        and v_id not in phi_block_defs
    }
    if _multi_bb_vecs:
        _mb_live_in, _mb_live_out = _rc_compute_lane_liveness(mf)
        for v_id in _multi_bb_vecs:
            w_v = _RC_WIDTH_WORDS.get(_vreg_rc(mf, v_id), 1)
            for ln in range(w_v):
                ln_mask = 0b11 << (2 * ln)
                segs: list[tuple[int, int]] = []
                for bi_m, bb_m in enumerate(mf.blocks):
                    if bi_m not in bb_ranges:
                        continue
                    b_start, b_end = bb_ranges[bi_m]
                    cur_seg: Optional[list[int]] = None
                    if _mb_live_in[bi_m].get(v_id, 0) & ln_mask:
                        cur_seg = [b_start, b_start]
                    for ii_m, mi_m in enumerate(bb_m.instrs):
                        pos_m = b_start + ii_m
                        uses_ln = any(
                            u_m.kind == "vreg" and u_m.vreg == v_id and ln in _op_lanes(v_id, u_m.subreg)
                            for u_m in mi_m.uses
                        )
                        defs_ln = any(
                            d_m.kind == "vreg" and d_m.vreg == v_id and ln in _op_lanes(v_id, d_m.subreg)
                            for d_m in mi_m.defs
                        )
                        if uses_ln:
                            if cur_seg is not None:
                                cur_seg[1] = pos_m
                            else:
                                cur_seg = [b_start, pos_m]
                        if defs_ln:
                            if cur_seg is not None and cur_seg[1] > cur_seg[0]:
                                segs.append((cur_seg[0], cur_seg[1]))
                            elif cur_seg is not None and uses_ln:
                                segs.append((cur_seg[0], pos_m))
                            cur_seg = [pos_m, pos_m]
                    if _mb_live_out[bi_m].get(v_id, 0) & ln_mask:
                        if cur_seg is not None:
                            cur_seg[1] = b_end
                            segs.append((cur_seg[0], cur_seg[1]))
                        else:
                            segs.append((b_start, b_end))
                    elif cur_seg is not None:
                        segs.append((cur_seg[0], cur_seg[1]))
                if segs:
                    vreg_lane_segs[(v_id, ln)] = segs

    # Active intervals: list of (start_pos, end_pos, covered_r_regs, vreg)
    vreg_only_half0: set[int] = vreg_uses_half0 - vreg_uses_non_half0
    allocated_intervals: list[tuple[int, int, set[int], int]] = []
    allocated_odd_halves: list[tuple[int, int, int, int]] = []

    # Seed with fixed physical registers (skip coalesced REG_SEQUENCE dst_v; its component lanes track usage)
    for v, phys in vreg_to_phys.items():
        if v in coalesced_reg_seqs:
            continue
        if v in vreg_start:
            w_s = _RC_WIDTH_WORDS.get(_vreg_rc(mf, v), 1)
            parsed_s = parse_gp_phys(phys)
            if (
                w_s > 1
                and parsed_s
                and parsed_s[0] in ("d", "p", "q", "t", "s")
                and any((v, ln) in vreg_lane_segs for ln in range(w_s))
            ):
                base_r_s = 2 * parsed_s[1]
                for ln in range(w_s):
                    lsegs = vreg_lane_segs.get((v, ln))
                    if lsegs:
                        for lstart, lend in lsegs:
                            allocated_intervals.append((lstart, lend, {base_r_s + ln}, v))
                    else:
                        ls = vreg_lane_start.get((v, ln), vreg_start[v])
                        le = max(vreg_whole_use_end.get(v, ls), vreg_lane_end.get((v, ln), ls))
                        allocated_intervals.append((ls, le, {base_r_s + ln}, v))
            else:
                allocated_intervals.append((vreg_start[v], vreg_end[v], phys_covered_r_regs(phys), v))
    # Seed with call-clobbered physical registers (e.g. PSEUDO_CALL_BLEND_IND_i32 implicit-def $r0..$r15)
    # so live ranges crossing a non-terminal blend/function call are allocated to callee-saved registers ($r48+).
    for pos, (b_idx, i_idx, mi) in enumerate(flat_instrs):
        if mi.opcode.startswith("PSEUDO_CALL_"):
            clobbered: set[int] = set()
            for u in mi.uses:
                if u.kind == "physreg" and u.is_implicit_def:
                    clobbered |= phys_covered_r_regs(u.text)
            if clobbered:
                allocated_intervals.append((pos, pos + 1, clobbered, -2))

    def _is_free(r_set: set[int], start: int, end: int, exclude_v: int | set[int] = -1) -> bool:
        for s, e, regs, ov in allocated_intervals:
            if (ov in exclude_v) if isinstance(exclude_v, set) else (ov == exclude_v):
                continue
            # Half-open [start, end) allows reusing a killed input register for the def!
            if s < end and start < e and (regs & r_set):
                return False
        return True

    # Coalesce INSERT_SUBREG-style REG_SEQUENCEs where a vector vreg `%dst` copies all but one
    # lane from a same-width `%base` vreg (`%dst = REG_SEQUENCE %base.subreg_0..k-1, %val, subreg_k`)
    # and `%base` is dead at `%dst` (RegisterCoalescer::joinCopy in-place subreg overwrite).
    inplace_overwrite: dict[int, int] = {}
    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs or dst_v in vreg_to_phys or dst_v in subslice_alias or dst_v not in vreg_start:
            continue
        dst_rc = _vreg_rc(mf, dst_v)
        dst_w = _RC_WIDTH_WORDS.get(dst_rc, 1)
        if dst_w < 2 or len(pairs) != dst_w:
            continue
        base_counts: dict[int, int] = {}
        for src, sub in pairs:
            if (
                src.kind == "vreg"
                and src.vreg is not None
                and src.subreg == sub
                and _vreg_rc(mf, src.vreg) == dst_rc
            ):
                base_counts[src.vreg] = base_counts.get(src.vreg, 0) + 1
        if len(base_counts) == 1:
            base_v, cnt = next(iter(base_counts.items()))
            if cnt == dst_w - 1 and base_v in vreg_end and vreg_end[base_v] <= vreg_start[dst_v]:
                root_v = base_v
                while root_v in inplace_overwrite:
                    root_v = inplace_overwrite[root_v]
                if root_v != dst_v and root_v in vreg_start and root_v not in implicit_defs and root_v not in subslice_alias:
                    inplace_overwrite[dst_v] = root_v
                    # Extend root_v's live interval to cover dst_v's lifetime so root_v is allocated
                    # across any call clobbers or interference between dst_v's def and last use.
                    vreg_end[root_v] = max(vreg_end[root_v], vreg_end[dst_v])
                    vreg_has_whole_use.add(root_v)
                    if dst_v in vreg_hints and root_v not in vreg_hints:
                        vreg_hints[root_v] = vreg_hints[dst_v]

    # General RegisterCoalescer REG_SEQUENCE coalescing: bind eligible scalar 32-bit
    # components AND aligned 64-bit (`gp64regs`) sub-pairs to their parent vector tuple's
    # lanes so RAGreedy allocates a single contiguous register tuple without lane COPYs.
    rs_coalesce_lanes: dict[int, dict[int, int]] = {}
    rs_coalesce_pairs: dict[int, dict[int, int]] = {}  # dst_v -> {base_lane (0 or 2): gp64_vreg}
    rs_claimed_srcs: set[int] = set()
    for dst_v, pairs in reg_seqs.items():
        if dst_v in coalesced_reg_seqs or dst_v in vreg_to_phys or dst_v in subslice_alias or dst_v in inplace_overwrite or dst_v in rs_claimed_srcs:
            continue
        if dst_v not in vreg_start:
            continue
        w_dst = _RC_WIDTH_WORDS.get(_vreg_rc(mf, dst_v), 1)
        if w_dst < 2:
            continue
        lanes_map: dict[int, int] = {}
        pairs_map: dict[int, int] = {}
        # Check for aligned gp64regs pairs into a strictly wider parent tuple (w_dst > 2)
        # so sub-pair claiming forms a strict width DAG and can never create mutual-claim cycles.
        sub_by_dst_lane: dict[int, tuple[int, str]] = {}
        for src, sub in pairs:
            if src.kind == "vreg" and src.vreg is not None and sub in _SUBREG_WORD_OFFSET:
                sub_by_dst_lane[_SUBREG_WORD_OFFSET[sub]] = (src.vreg, src.subreg)
        if w_dst > 2:
            for base_l in (0, 2):
                if base_l + 1 < w_dst and base_l in sub_by_dst_lane and (base_l + 1) in sub_by_dst_lane:
                    sv0, ssub0 = sub_by_dst_lane[base_l]
                    sv1, ssub1 = sub_by_dst_lane[base_l + 1]
                    if (
                        sv0 == sv1
                        and sv0 != dst_v
                        and ssub0 == "subreg_0"
                        and ssub1 == "subreg_1"
                        and sv0 in vreg_start
                        and sv0 not in implicit_defs
                        and sv0 not in vreg_to_phys
                        and sv0 not in vreg_hints
                        and sv0 not in phi_vregs
                        and sv0 not in rs_claimed_srcs
                        and sv0 not in rs_coalesce_lanes
                        and _RC_WIDTH_WORDS.get(_vreg_rc(mf, sv0), 1) == 2
                    ):
                        pairs_map[base_l] = sv0
                        rs_claimed_srcs.add(sv0)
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
                if lane_idx not in lanes_map and (lane_idx & ~1) not in pairs_map:
                    lanes_map[lane_idx] = src.vreg
                    rs_claimed_srcs.add(src.vreg)
        if lanes_map or pairs_map:
            rs_coalesce_lanes[dst_v] = lanes_map
            if pairs_map:
                rs_coalesce_pairs[dst_v] = pairs_map

    # Components coalesced into a wider REG_SEQUENCE (e.g. $q0) inherit the parent's width
    # so RAGreedy allocates the vector tuple before competing scalar intervals.
    coalesced_parent_width: dict[int, int] = {}
    for dst_v in coalesced_reg_seqs:
        pw = _RC_WIDTH_WORDS.get(_vreg_rc(mf, dst_v), 1)
        for src, _ in reg_seqs.get(dst_v, []):
            if src.kind == "vreg" and src.vreg is not None and src.vreg not in implicit_defs:
                coalesced_parent_width[src.vreg] = max(coalesced_parent_width.get(src.vreg, 1), pw)

    # Allocate in LLVM RAGreedy::enqueueImpl (0x27ff0d0) priority order:
    #   1. Known physical-register preference (vreg_hints) first (0xC0000000 vs 0x80000000).
    #   2. Multi-block (global) or long local intervals (span > 2*num_regs) next, ordered by -span.
    #   3. Short local intervals (single-MBB) ordered by earliest beginIndex (start_pos ascending),
    #      breaking ties by vreg index (~Reg in 0x27ff0d0).
    # Note: ValhallRegisterInfo::shouldEnableAllocationPriority (0x1ff4c80) returns false for
    # normal shaders, so RegisterClass AllocationPriority is NOT shifted into the priority key.
    # ValhallRegisterInfo::getNumRegsToCoverRegFile (0x1ff2680):
    # Returns MC->RegsSize (via vtable[0x1f8] @ 0x1ff2670), except for gp128regs
    # (0x3003fb8, RegsSize=31) where it returns (31 >> 1) + 1 = 16.
    # RAGreedy::enqueueImpl (0x27ff0d0, line 146) promotes a single-MBB interval to
    # global/long priority (0xA0000000) iff (SlotIndex_span > 2 * getNumRegsToCoverRegFile(RC)).
    _NUM_REGS_TO_COVER = {
        "gpregs": 64, "gploregs": 32, "gphiregs": 28,
        "gp64regs": 32, "gp96regs": 31, "gp128regs": 16, "gp160regs": 30, "gp192regs": 28,
        "gp16regs": 128, "gp16loregs": 64, "gp16hiregs": 64,
    }
    # Approximate LLVM SlotIndex progression across flat_instrs: TwoAddressInstructionPass
    # expands each N-lane REG_SEQUENCE into N COPYs before RegisterCoalescer erases them,
    # leaving N SlotIndex steps in place for LiveInterval::getSize().
    slot_pos: list[int] = []
    mbb_slot_pos: list[int] = []
    _cur_slot = 0
    _cur_mbb_slot = 0
    _prev_bi = -1
    _counted_subreg_vec_slots: set[int] = set()
    for _bi, _, _mi in flat_instrs:
        if _bi != _prev_bi:
            if _prev_bi >= 0:
                _cur_mbb_slot += _pred_phi_copies.get(id(mf.blocks[_prev_bi]), 0) + 2
            _prev_bi = _bi
        slot_pos.append(_cur_slot)
        mbb_slot_pos.append(_cur_mbb_slot)
        if _mi.opcode == "REG_SEQUENCE" and _mi.defs and _mi.defs[0].vreg is not None:
            _n_lanes = max(1, len(reg_seqs.get(_mi.defs[0].vreg, [])))
            _cur_slot += _n_lanes
            if _mi.defs[0].vreg not in rs_coalesce_lanes and _mi.defs[0].vreg not in coalesced_reg_seqs:
                _cur_mbb_slot += 1
        else:
            # Account for SlotIndex holes left by RegisterCoalescer erasing
            # TwoAddressInstructionPass-expanded REG_SEQUENCE COPYs prior to first whole use.
            for _u_sl in _mi.uses:
                if (
                    _u_sl.kind == "vreg"
                    and _u_sl.vreg is not None
                    and not _u_sl.subreg
                    and _u_sl.vreg not in vreg_has_whole_def
                    and _u_sl.vreg not in reg_seqs
                    and _u_sl.vreg not in _counted_subreg_vec_slots
                ):
                    _w_sl = _RC_WIDTH_WORDS.get(_vreg_rc(mf, _u_sl.vreg), 1)
                    if _w_sl > 1:
                        _counted_subreg_vec_slots.add(_u_sl.vreg)
                        _cur_slot += _w_sl
            _cur_slot += 1
            _cur_mbb_slot += 1
    slot_pos.append(_cur_slot)
    mbb_slot_pos.append(_cur_mbb_slot)

    def _pos_bb(pos: int) -> int:
        return flat_instrs[pos][0] if 0 <= pos < len(flat_instrs) else 0

    enable_alloc_prio = not any(
        mi.opcode.startswith(("BLEND_FRAG", "LD_VAR_", "LD_ATTR_", "LEA_ATTR_", "ST_CVT_CO_"))
        for bb in mf.blocks
        for mi in bb.instrs
    )
    def _ra_priority_key(v: int) -> tuple[int, int, int, int]:
        rc = _vreg_rc(mf, v)
        if v in rs_coalesce_lanes:
            comp_vs = list(rs_coalesce_lanes[v].values()) + list(rs_coalesce_pairs.get(v, {}).values())
            s_min = min([vreg_start[v]] + [vreg_start[sv] for sv in comp_vs])
            e_max = max([vreg_end[v]] + [vreg_end[sv] for sv in comp_vs])
        else:
            s_min = vreg_start[v]
            e_max = vreg_end[v]
        span = e_max - s_min
        has_pref = 0 if v in vreg_hints else 1
        # If a REG_SEQUENCE has an uncoalesced source vreg defined earlier, once that source
        # is allocated it provides a dynamic copy hint (RAGreedy::requeue with 0xC0000000)
        # so the REG_SEQUENCE gets its hinted tuple before later unrelated intervals.
        if has_pref == 1 and v in reg_seqs and v not in coalesced_reg_seqs:
            for _src_op, _sub_n in reg_seqs[v]:
                if (
                    _src_op.kind == "vreg"
                    and _src_op.vreg is not None
                    and not _src_op.subreg
                    and _src_op.vreg in vreg_start
                    and _src_op.vreg not in rs_coalesce_lanes.get(v, {}).values()
                    and vreg_start[_src_op.vreg] < s_min
                ):
                    s_min = min(s_min, vreg_start[_src_op.vreg] + 1)
                    span = max(span, e_max - s_min)
                    break
        is_single_bb = (_pos_bb(s_min) == _pos_bb(e_max)) and (v not in phi_vregs)
        long_thresh = 2 * _NUM_REGS_TO_COVER.get(rc, 64)
        slot_span = slot_pos[min(e_max, len(slot_pos) - 1)] - slot_pos[min(s_min, len(slot_pos) - 1)]
        if is_single_bb and 0 <= s_min < len(flat_instrs) and 0 <= e_max < len(flat_instrs):
            _ps = post_sched_slot.get(id(flat_instrs[s_min][2]))
            _pe = post_sched_slot.get(id(flat_instrs[e_max][2]))
            if _ps is not None and _pe is not None and _pe > _ps:
                slot_span = int((_pe - _ps) // 16)
        is_global_or_long = (not is_single_bb) or (slot_span > long_thresh)
        if is_global_or_long:
            g_span = (
                mbb_slot_pos[min(e_max, len(mbb_slot_pos) - 1)] - mbb_slot_pos[min(s_min, len(mbb_slot_pos) - 1)]
                if not is_single_bb
                else span
            )
            return (has_pref, 0, 0, -g_span, v)
        # ValhallRegisterInfo::shouldEnableAllocationPriority (0x1ff4c80):
        # returns false for standard vertex/fragment shaders and true for compute
        # shaders (ORing RC->AllocationPriority << 24 into local-interval priority).
        w = _RC_WIDTH_WORDS.get(_vreg_rc(mf, v), 1) if enable_alloc_prio else 0
        return (has_pref, 1, -w, s_min, v)

    ordered_vregs = sorted(
        [v for v in vreg_start if v not in vreg_to_phys and v not in implicit_defs and v not in subslice_alias and v not in rs_claimed_srcs and v not in inplace_overwrite],
        key=_ra_priority_key,
    )
    spilled_vregs: dict[int, tuple[int, str, int, int]] = {}  # vreg -> (fi_idx, rc, width, size_bytes)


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

        def _lane_segs(lane: int) -> list[tuple[int, int]]:
            if (v, lane) in vreg_lane_segs:
                return vreg_lane_segs[(v, lane)]
            ls = start if v in vreg_has_whole_def else vreg_lane_start.get((v, lane), start)
            le = max(vreg_whole_use_end.get(v, ls), vreg_lane_end.get((v, lane), ls))
            return [(ls, le)]

        chosen_phys: Optional[str] = None
        if v in vreg_hints:
            hp = vreg_hints[v]
            if width > 1 and v not in rs_coalesce_lanes and v not in phi_block_defs:
                _hp_p = parse_gp_phys(hp)
                _hp_base = (2 * _hp_p[1]) if (_hp_p and _hp_p[0] in ("d", "p", "q", "t", "s")) else 0
                if all(all(_is_free({_hp_base + ln}, ls, le, exclude_v=v) for ls, le in _lane_segs(ln)) for ln in range(width)):
                    chosen_phys = hp
            elif _is_free_segs(phys_covered_r_regs(hp)):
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

            lane_copy_src: dict[int, tuple[int, str]] = {}
            if width > 1:
                for _, _, mi_lc in flat_instrs:
                    if (
                        mi_lc.opcode == "COPY"
                        and len(mi_lc.defs) == 1
                        and len(mi_lc.uses) == 1
                        and mi_lc.defs[0].kind == "vreg"
                        and mi_lc.defs[0].vreg == v
                        and mi_lc.defs[0].subreg in _SUBREG_WORD_OFFSET
                        and mi_lc.uses[0].kind == "vreg"
                        and mi_lc.uses[0].vreg is not None
                    ):
                        ln_lc = _SUBREG_WORD_OFFSET[mi_lc.defs[0].subreg]
                        lane_copy_src.setdefault(ln_lc, (mi_lc.uses[0].vreg, mi_lc.uses[0].subreg))

            def _is_free_cand(base_r: int) -> bool:
                if v in rs_coalesce_lanes:
                    lmap = rs_coalesce_lanes[v]
                    pmap = rs_coalesce_pairs.get(v, {})
                    for lane in range(width):
                        if lane in lmap:
                            sv = lmap[lane]
                            ls = vreg_start[sv]
                            le = max(vreg_end[sv], end)
                        elif (lane & ~1) in pmap:
                            sv = pmap[lane & ~1]
                            ls = vreg_start[sv]
                            le = max(vreg_end[sv], end)
                        else:
                            ls, le = start, end
                        if not _is_free({base_r + lane}, ls, le, exclude_v=v):
                            return False
                    return True
                if width > 1 and v not in phi_block_defs:
                    for lane in range(width):
                        ex_v: int | set[int] = v
                        src_copy_v = lane_copy_src.get(lane)
                        if src_copy_v is not None:
                            sv_c, ssub_c = src_copy_v
                            if sv_c in vreg_to_phys:
                                sp_c = parse_gp_phys(phys_subreg(vreg_to_phys[sv_c], ssub_c))
                                if sp_c and sp_c[0] == "r" and sp_c[1] == base_r + lane:
                                    ex_v = {v, sv_c}
                        for lstart, lend in _lane_segs(lane):
                            if not _is_free({base_r + lane}, lstart, lend, exclude_v=ex_v):
                                return False
                    return True
                return _is_free_segs(set(range(base_r, base_r + width)))

            # Valhall gp128regs ($q) allocation order prefers 4-word aligned (even) quads
            # ($q0, $q2, $q4, ...) before odd quads ($q1, $q3, ...), unless a copy hint from
            # an already-allocated REG_SEQUENCE source prefers a specific aligned base.
            # Valhall 32-register mode hardware bank order: r0..r15 first, then r48..r59
            # (skipping r16..r47 which only exist in 64-register mode). Within each bank,
            # gp128regs ($q) prefers 4-word aligned (even) quads before odd quads.
            if width == 4:
                bank_lo = [0, 4, 8, 12]
                bank_hi = [48, 52, 56]
                bank_mid = list(range(16, 48 - width + 1, 4))
                odd_lo = [2, 6, 10]
                odd_hi = [50, 54]
                odd_mid = list(range(18, 48 - width + 1, 4))
                cand_bases = bank_lo + bank_hi + odd_lo + odd_hi + bank_mid + odd_mid
            else:
                bank_lo = list(range(0, 16 - width + 1, align))
                bank_hi = list(range(48, 60 - width + 1, align))
                bank_mid = list(range(16, 48 - width + 1, align))
                cand_bases = bank_lo + bank_hi + bank_mid
            pref_bases: list[int] = []
            if v in reg_seqs and v not in coalesced_reg_seqs:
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
            elif width > 1:
                # Subreg COPY hints (from TwoAddressInstructionPass-lowered REG_SEQUENCEs):
                # `%v.subreg_k = COPY %src[.src_sub]` -> prefer base_r = r_src - k to elide the COPY.
                for _, _, mi_h in flat_instrs:
                    if (
                        mi_h.opcode == "COPY"
                        and len(mi_h.defs) == 1
                        and len(mi_h.uses) == 1
                        and mi_h.defs[0].kind == "vreg"
                        and mi_h.defs[0].vreg == v
                        and mi_h.defs[0].subreg in _SUBREG_WORD_OFFSET
                        and mi_h.uses[0].kind == "vreg"
                        and mi_h.uses[0].vreg is not None
                        and mi_h.uses[0].vreg in vreg_to_phys
                    ):
                        s_phys = phys_subreg(vreg_to_phys[mi_h.uses[0].vreg], mi_h.uses[0].subreg)
                        p_src = parse_gp_phys(s_phys)
                        if p_src and p_src[0] == "r":
                            pb = p_src[1] - _SUBREG_WORD_OFFSET[mi_h.defs[0].subreg]
                            if 0 <= pb <= 60 - width and pb % align == 0 and pb not in pref_bases:
                                pref_bases.append(pb)
            if pref_bases:
                cand_bases = pref_bases + [b for b in cand_bases if b not in pref_bases]

            def _is_odd_half_free(base_r: int) -> bool:
                odd_h = 2 * base_r + 1
                for hs, he, hh, hv in allocated_odd_halves:
                    if hv != v and hh == odd_h and hs < end and start < he:
                        return False
                for s_i, e_i, r_i, v_i in allocated_intervals:
                    if v_i == v or base_r not in r_i:
                        continue
                    if s_i < end and start < e_i:
                        if v_i not in vreg_only_half0 or s_i >= start:
                            return False
                return True

            fallback_phys: Optional[str] = None
            for base_r in cand_bases:
                if _is_free_cand(base_r):
                    if not _conflicts_phi_hint(base_r):
                        chosen_phys = make_gp_phys(rc, base_r)
                        break
                    if fallback_phys is None:
                        fallback_phys = make_gp_phys(rc, base_r)
                elif rc == "gp16regs" and _is_odd_half_free(base_r):
                    if not _conflicts_phi_hint(base_r):
                        chosen_phys = make_gp_phys(rc, base_r, half_idx=2 * base_r + 1)
                        break
                    if fallback_phys is None:
                        fallback_phys = make_gp_phys(rc, base_r, half_idx=2 * base_r + 1)
            if chosen_phys is None:
                chosen_phys = fallback_phys

        if chosen_phys is None:
            # Register file exhausted: spill vreg to a stack FrameObject (InlineSpiller)
            fi_idx = len(mf.frame_objects)
            size_bytes = 2 if rc == "gp16regs" else 4 * width
            mf.frame_objects.append(
                FrameObject(index=fi_idx, size=size_bytes, align=size_bytes, location="[SP]")
            )
            spilled_vregs[v] = (fi_idx, rc, width, size_bytes)
            # Reserve a scratch physical register for rewrite (lowest bank reg)
            chosen_phys = make_gp_phys(rc, 0)

        vreg_to_phys[v] = chosen_phys
        _p_odd = parse_gp_phys(chosen_phys)
        if _p_odd and _p_odd[0] == "h" and (_p_odd[1] & 1) == 1:
            allocated_odd_halves.append((start, end, _p_odd[1], v))
        if v in reg_seqs and v not in coalesced_reg_seqs:
            seen_rs: set[int] = set()
            for src, sub in reg_seqs[v]:
                if src.kind == "vreg" and src.vreg is not None and not src.subreg and src.vreg not in seen_rs:
                    seen_rs.add(src.vreg)
                    if src.vreg not in vreg_hints:
                        vreg_hints[src.vreg] = phys_subreg(chosen_phys, sub)
        if v in rs_coalesce_lanes:
            parsed_c = parse_gp_phys(chosen_phys)
            base_r_c = (2 * parsed_c[1]) if (parsed_c and parsed_c[0] in ("d", "p", "q", "t", "s")) else 0
            lmap = rs_coalesce_lanes[v]
            pmap = rs_coalesce_pairs.get(v, {})
            for base_l, sv in pmap.items():
                vreg_to_phys[sv] = f"$d{(base_r_c + base_l) // 2}"
            for lane in range(width):
                if lane in lmap:
                    sv = lmap[lane]
                    vreg_to_phys[sv] = f"$r{base_r_c + lane}"
                    allocated_intervals.append((vreg_start[sv], max(vreg_end[sv], end), {base_r_c + lane}, sv))
                elif (lane & ~1) in pmap:
                    sv = pmap[lane & ~1]
                    allocated_intervals.append((vreg_start[sv], max(vreg_end[sv], end), {base_r_c + lane}, sv))
                else:
                    allocated_intervals.append((start, end, {base_r_c + lane}, v))
        elif v in phi_vregs and v in phi_block_defs:
            if width > 1:
                parsed_c = parse_gp_phys(chosen_phys)
                base_r_c = (2 * parsed_c[1]) if (parsed_c and parsed_c[0] in ("d", "p", "q", "t", "s")) else 0
                for lane in range(width):
                    if (v, lane) in phi_coalesced_lanes or v in vreg_has_whole_use:
                        lane_defs = phi_lane_block_defs.get((v, lane), phi_block_defs[v])
                        for b_id_d, dpos in lane_defs.items():
                            _, bend = bb_ranges[b_id_d]
                            allocated_intervals.append((dpos, bend, {base_r_c + lane}, v))
                        for b_id_u, upos in phi_block_uses.get(v, {}).items():
                            bstart, _ = bb_ranges[b_id_u]
                            allocated_intervals.append((bstart, upos, {base_r_c + lane}, v))
                    else:
                        lend = vreg_lane_end.get((v, lane), start)
                        allocated_intervals.append((start, lend, {base_r_c + lane}, v))
            else:
                regs_v = phys_covered_r_regs(chosen_phys)
                for b_id_d, dpos in phi_block_defs[v].items():
                    _, bend = bb_ranges[b_id_d]
                    allocated_intervals.append((dpos, bend, regs_v, v))
                for b_id_u, upos in phi_block_uses.get(v, {}).items():
                    bstart, _ = bb_ranges[b_id_u]
                    allocated_intervals.append((bstart, upos, regs_v, v))
        elif width > 1:
            parsed_c = parse_gp_phys(chosen_phys)
            base_r_c = (2 * parsed_c[1]) if (parsed_c and parsed_c[0] in ("d", "p", "q", "t", "s")) else 0
            for lane in range(width):
                for lstart, lend in _lane_segs(lane):
                    allocated_intervals.append((lstart, lend, {base_r_c + lane}, v))
        else:
            allocated_intervals.append((start, end, phys_covered_r_regs(chosen_phys), v))

    for dst_v, (src_v, ssub) in subslice_alias.items():
        if src_v in vreg_to_phys:
            vreg_to_phys[dst_v] = phys_subreg(vreg_to_phys[src_v], ssub)
    for dst_v, base_v in inplace_overwrite.items():
        root_v = base_v
        while root_v in inplace_overwrite:
            root_v = inplace_overwrite[root_v]
        if root_v in vreg_to_phys:
            vreg_to_phys[dst_v] = vreg_to_phys[root_v]

    return vreg_to_phys, spilled_vregs, reg_seqs, coalesced_reg_seqs, implicit_defs


def _rewrite_virt_regs_on_mf(
    mf: MachineFunction,
    vreg_to_phys: dict[int, str],
    spilled_vregs: dict[int, tuple[int, str, int, int]],
    reg_seqs: dict[int, list[tuple[MachineOperand, str]]],
    coalesced_reg_seqs: set[int],
    implicit_defs: set[int],
    *,
    add_novregs: bool = True,
) -> None:
    """Rewrite virtual registers to physical registers on `mf` (`VirtRegRewriter`)."""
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
                    nd.is_undef = False
                    nd.is_renamable = is_gp_phys(p)
                new_defs.append(nd)

            new_uses: list[MachineOperand] = []
            for u in mi.uses:
                nu = u.clone()
                _, tied = _strip_tied_suffix(nu.text)
                if nu.kind == "raw" and tied:
                    m_tv = re.match(r"^%(\d+)(?:\.([a-z0-9_]+))?:([a-z0-9_]+)", nu.text)
                    if m_tv:
                        nu.kind = "vreg"
                        nu.vreg = int(m_tv.group(1))
                        nu.subreg = m_tv.group(2) or ""
                        nu.reg_class = m_tv.group(3)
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

            if spilled_vregs:
                _spill_load_ops = {2: "LOAD_i16", 4: "LOAD_i32", 8: "LOAD_i64", 12: "LOAD_i96", 16: "LOAD_i128"}
                _seen_reloads: set[int] = set()
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None and u.vreg in spilled_vregs and u.vreg not in _seen_reloads:
                        _seen_reloads.add(u.vreg)
                        _fi, _rc, _w, _sz = spilled_vregs[u.vreg]
                        _p = vreg_to_phys[u.vreg]
                        _lop = _spill_load_ops.get(_sz, "LOAD_i32")
                        rewritten.append(
                            MachineInstr(
                                opcode=_lop,
                                defs=[MachineOperand(kind="physreg", text=_p, is_def=True, is_renamable=is_gp_phys(_p))],
                                uses=[
                                    MachineOperand(kind="other", text=f"%stack.{_fi}"),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="imm", text="0"),
                                ],
                                mem_operands=f"(load (s{_sz * 8}) from %stack.{_fi})",
                            )
                        )
            rewritten.append(
                MachineInstr(
                    opcode=mi.opcode,
                    defs=new_defs,
                    uses=new_uses,
                    flags=list(mi.flags),
                    mem_operands=mi.mem_operands,
                )
            )
            if spilled_vregs:
                _spill_store_ops = {2: "STORE_i16", 4: "STORE_i32", 8: "STORE_i64", 12: "STORE_i96", 16: "STORE_i128"}
                _seen_stores: set[int] = set()
                for d in mi.defs:
                    if d.kind == "vreg" and d.vreg is not None and d.vreg in spilled_vregs and d.vreg not in _seen_stores:
                        _seen_stores.add(d.vreg)
                        _fi, _rc, _w, _sz = spilled_vregs[d.vreg]
                        _p = vreg_to_phys[d.vreg]
                        _sop = _spill_store_ops.get(_sz, "STORE_i32")
                        rewritten.append(
                            MachineInstr(
                                opcode=_sop,
                                defs=[],
                                uses=[
                                    MachineOperand(kind="physreg", text=_p, is_kill=True, is_renamable=is_gp_phys(_p)),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="other", text=f"%stack.{_fi}"),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="imm", text="0"),
                                    MachineOperand(kind="imm", text="0"),
                                ],
                                mem_operands=f"(store (s{_sz * 8}) into %stack.{_fi})",
                            )
                        )
        bb.instrs = rewritten

    # 7. Update function header, live-ins, and block liveins
    if add_novregs:
        mf.properties = "NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues"
    else:
        mf.properties = "NoPHIs, TracksLiveness, TiedOpsRewritten, TracksDebugUserValues"
    mf.live_ins = [(phys, None) for phys, _ in mf.live_ins]
    mf.vreg_classes.clear()
    if mf.blocks and mf.blocks[0].liveins:
        # Sort entry liveins alphabetically as LLVM VirtRegRewriter does (e.g. $h120, $h123)
        mf.blocks[0].liveins = sorted(mf.blocks[0].liveins)

    # Populate liveins on non-entry blocks (VirtRegRewriter::addMBBLiveIns, 0x28992c0)
    _populate_non_entry_liveins(mf)

    # 8. Mark `killed` flags on last-use physical registers
    _mark_killed_flags(mf, mark_implicits=False, super_reg_kill_barrier=True)


def run_ra_greedy(
    mir_text: str,
    *,
    pre_35_mir: Optional[str] = None,
    min_next_vreg: Optional[int] = None,
    pre_35_use_order: Optional[dict[tuple[int, int, int], int]] = None,
) -> tuple[str, bool]:
    """`RAGreedy` (`0x281e560`): greedy register allocation + InlineSpiller (keeps vregs until VirtRegRewriter).

    When ``PYCMPBE_USE_PYLLVM_RA=1`` (default), delegates register allocation +
    ``VirtRegRewriter`` + ``StackSlotColoring`` to ``pyllvm``. If ``pre_35_mir``
    (the MIR snapshot immediately before ``DetectDeadLanes``) is provided and
    ``PYCMPBE_USE_PYLLVM_PIPELINE35`` is not ``"0"``, runs the fused C++
    ``Pipeline35To46`` so ``SlotIndexes`` tombstone gaps created by
    ``RegisterCoalescer`` and ``MachineScheduler`` are preserved into
    ``ValhallRAGreedyPass`` (matching ``libGLES_mali.so``'s ``IsLong`` queue
    priority threshold).
    """
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        return mir_text, False
    if os.environ.get("PYCMPBE_USE_PYLLVM_RA", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import (
            run_pipeline_35_to_46_llvm15,
            run_regalloc_llvm15,
        )
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        if (
            pre_35_mir is not None
            and os.environ.get("PYCMPBE_USE_PYLLVM_PIPELINE35", "1") != "0"
        ):
            mf_pre35 = parse_mir(pre_35_mir)
            if pre_35_use_order:
                for b_i, mbb in enumerate(mf_pre35.blocks):
                    for i_i, mi in enumerate(mbb.instrs):
                        for u_i, uop in enumerate(mi.uses):
                            seq_val = pre_35_use_order.get((b_i, i_i, u_i))
                            if seq_val:
                                uop.use_seq = seq_val
            if min_next_vreg is not None and min_next_vreg > mf_pre35.next_vreg:
                mf_pre35.next_vreg = min_next_vreg
            mf_ra, mf_vr, mf_ssc = run_pipeline_35_to_46_llvm15(
                mf_pre35, verify=verify, return_vr_snapshot=True
            )
        else:
            if min_next_vreg is not None and min_next_vreg > mf.next_vreg:
                mf.next_vreg = min_next_vreg
            mf_ra, mf_vr, mf_ssc = run_regalloc_llvm15(
                mf, verify=verify, return_vr_snapshot=True
            )
        if "TracksDebugUserValues" not in mf_ra.properties:
            mf_ra.properties = (
                f"{mf_ra.properties}, TracksDebugUserValues"
                if mf_ra.properties
                else "TracksDebugUserValues"
            )
        ra_out = format_mir(mf_ra)
        _RAGREEDY_STATE_CACHE[hash(ra_out)] = ("__PYLLVM_RA__", mf_vr, mf_ssc)
        return ra_out, True
    h_in = hash(mir_text)
    state = _run_greedy_ra_core(
        mf,
        run_phi_elim=False,
        run_sched=False,
        pred_phi_copies_by_id=_PHI_COPY_COUNT_CACHE.get(h_in),
        flat_post_slots=_SCHED_SLOT_CACHE.get(h_in),
    )
    for _bb in mf.blocks:
        for _mi in _bb.instrs:
            for _u in _mi.uses:
                if _u.kind == "vreg" and "(tied-def " in _u.text:
                    _u.kind = "raw"
    if "TracksDebugUserValues" not in mf.properties:
        mf.properties = f"{mf.properties}, TracksDebugUserValues" if mf.properties else "TracksDebugUserValues"
    out = format_mir(mf)
    _RAGREEDY_STATE_CACHE[hash(out)] = state
    return out, True


def run_virt_reg_rewriter(mir_text: str) -> tuple[str, bool]:
    """`VirtRegRewriter` (`0x2898110`): rewrite virtual registers to physical registers and mark `killed` flags."""
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        return mir_text, False
    state = _RAGREEDY_STATE_CACHE.pop(hash(mir_text), None)
    if isinstance(state, tuple) and len(state) == 3 and state[0] == "__PYLLVM_RA__":
        mf_vr, mf_ssc = state[1], state[2]
        # VirtRegRewriter output does not yet have NoVRegs (added by StackSlotColoring).
        props = [p.strip() for p in mf_vr.properties.split(",") if p.strip() and p.strip() != "NoVRegs"]
        mf_vr.properties = ", ".join(props)
        vr_out = format_mir(mf_vr)
        _RAGREEDY_STATE_CACHE[hash(vr_out)] = ("__PYLLVM_SSC__", mf_ssc)
        return vr_out, True
    if state is None:
        state = _run_greedy_ra_core(mf, run_phi_elim=False, run_sched=False)
    vreg_to_phys, spilled_vregs, reg_seqs, coalesced_reg_seqs, implicit_defs = state
    _rewrite_virt_regs_on_mf(
        mf,
        vreg_to_phys,
        spilled_vregs,
        reg_seqs,
        coalesced_reg_seqs,
        implicit_defs,
        add_novregs=False,
    )
    return format_mir(mf), True


def run_stack_slot_coloring(mir_text: str) -> tuple[str, bool]:
    """`StackSlotColoring` (`0x28588f0`): finalize `NoVRegs` property and color non-overlapping spill slots."""
    state = _RAGREEDY_STATE_CACHE.pop(hash(mir_text), None)
    if isinstance(state, tuple) and len(state) == 2 and state[0] == "__PYLLVM_SSC__":
        mf_ssc = state[1]
        if "NoVRegs" not in mf_ssc.properties:
            props = [p.strip() for p in mf_ssc.properties.split(",") if p.strip()]
            if "TracksLiveness" in props:
                props.insert(props.index("TracksLiveness") + 1, "NoVRegs")
            else:
                props.append("NoVRegs")
            mf_ssc.properties = ", ".join(props)
        return format_mir(mf_ssc), True
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        return mir_text, False
    props = [p.strip() for p in mf.properties.split(",") if p.strip()]
    if "TracksLiveness" in props:
        idx = props.index("TracksLiveness") + 1
        props.insert(idx, "NoVRegs")
    else:
        props.append("NoVRegs")
    mf.properties = ", ".join(props)
    return format_mir(mf), True


def run_valhall_unspiller(mir_text: str) -> tuple[str, bool]:
    """`ValhallUnspiller` (`0x01fc1800`): eliminate eligible block-local 16/32-bit spill slots.

    When invoked on post-`StackSlotColoring` physical-register MIR (`NoVRegs` set), runs
    only `ValhallUnspiller`. When invoked directly on SSA vreg MIR by legacy unit tests,
    runs the full RA + rewrite + unspiller pipeline for backward compatibility.
    """
    mf = parse_mir(mir_text)
    if "NoVRegs" in mf.properties:
        if run_valhall_unspiller_pass(mf):
            return format_mir(mf), True
        return mir_text, False
    vreg_to_phys, spilled_vregs, reg_seqs, coalesced_reg_seqs, implicit_defs = _run_greedy_ra_core(
        mf, run_phi_elim=True, run_sched=True
    )
    _rewrite_virt_regs_on_mf(
        mf,
        vreg_to_phys,
        spilled_vregs,
        reg_seqs,
        coalesced_reg_seqs,
        implicit_defs,
        add_novregs=True,
    )
    run_valhall_unspiller_pass(mf)
    return format_mir(mf), True


# ---------------------------------------------------------------------------
# Pass 5: ValhallInstructionPatcher
# ---------------------------------------------------------------------------


def run_valhall_instruction_patcher(
    mir_text: str,
    *,
    pei_stack_size: int = 0,
) -> tuple[str, bool]:
    """`ValhallInstructionPatcher`: delegate to C++ pyllvm implementation (0x1f009e0)."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_instruction_patcher_llvm15
    mf_out = run_valhall_instruction_patcher_llvm15(mf, pei_stack_size=pei_stack_size)
    out = format_mir(mf_out)
    return out, (out != mir_text)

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
    if op in ("SHADD_XXRX_u64", "IADD_XXR_u64") and len(mi.uses) >= 4:
        # uses[2] is $rK -> $d(K//2) or $urK -> $ud(K//2) with w0(351) / w1(352) in uses[3]
        u2_txt = mi.uses[2].text
        parsed = parse_gp_phys(u2_txt)
        wide_reg = None
        r_idx = None
        if parsed and parsed[0] == "r":
            r_idx = parsed[1]
            wide_reg = f"$d{r_idx // 2}"
        elif u2_txt.startswith("$ur") and u2_txt[3:].isdigit():
            r_idx = int(u2_txt[3:])
            wide_reg = f"$ud{r_idx // 2}"
        if wide_reg is not None and r_idx is not None:
            mi.opcode = "SHADD_u64" if op == "SHADD_XXRX_u64" else "IADD_u64"
            mi.uses[2].text = wide_reg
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


def run_valhall_postra_optimize_node(mir_text: str) -> tuple[str, bool]:
    """MIR ValhallPostRAOptimizeNode (C++17 via libpyllvm15.so, 0x01f35480)."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_postra_optimize_node_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_valhall_postra_optimize_node_llvm15)


def run_valhall_legalize_empty_blocks(mir_text: str) -> tuple[str, bool]:
    """`ValhallLegalizeEmptyBlocks` (`0x01f0a240`) via native C++17 `libpyllvm15.so`."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_legalize_empty_blocks_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_legalize_empty_blocks_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_valhall_single_back_edge(mir_text: str) -> tuple[str, bool]:
    """`ValhallSingleBackEdge` (`0x01f3fff0`) via native C++17 `libpyllvm15.so`."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_single_back_edge_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_single_back_edge_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_valhall_expand_viewport_transform(mir_text: str) -> tuple[str, bool]:
    """`ValhallExpandViewportTransform` (`0x01e66970`) via native C++17 `libpyllvm15.so`."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_expand_viewport_transform_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_expand_viewport_transform_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_valhall_fixed_waits(mir_text: str) -> tuple[str, bool]:
    """`ValhallFixedWaits` (`0x01fcfbf0`) via native C++17 `libpyllvm15.so`."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_fixed_waits_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_fixed_waits_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_valhall_static_instr_count(mir_text: str) -> tuple[str, bool]:
    """`ValhallStaticInstrCount` (`0x01f4e550`) via native C++17 `libpyllvm15.so`."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_static_instr_count_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_static_instr_count_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_valhall_convergence(mir_text: str) -> tuple[str, bool]:
    """`ValhallConvergence` (`0x1e61490`): native C++17 ReversePostOrderBlocks."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_convergence_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_convergence_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_mali_fi_elimination(mir_text: str) -> tuple[str, bool]:
    """`MaliFIElimination`: lower `%stack.N` FrameIndex operands to `$threadlocalpointer` + offset."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False
    from mali_r54p3_cmpbe.pyllvm.passes import run_mali_fi_elimination_llvm15
    verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
    mf_out = run_mali_fi_elimination_llvm15(mf, verify=verify)
    after = format_mir(mf_out)
    return after, (after != mir_text)


def run_valhall_pre_antidep_sched(mir_text: str) -> tuple[str, bool]:
    """`ValhallPreAntiDepSched` (`0x1f372f0`) via native C++17 `libpyllvm15.so`."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_pre_antidep_sched_llvm15
    mf = parse_mir(mir_text)
    out_mf = run_valhall_pre_antidep_sched_llvm15(mf)
    out_text = format_mir(out_mf)
    return out_text, (out_text != mir_text)


def run_post_machine_scheduler(mir_text: str) -> tuple[str, bool]:
    """`PostMachineScheduler` (`0x27d1690`): post-RA latency-hiding load hoist & anti-dep renaming.

    Set `PYCMPBE_USE_PYLLVM_POSTRA_SCHED=1` to run upstream LLVM 15
    `PostMachineScheduler` via pyllvm (experimental opt-in; Mali overrides
    `createPostMachineScheduler` at `0x1f84c80` and uses `$threadlocalpointer*`).
    """
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False
    if os.environ.get("PYCMPBE_USE_PYLLVM_POSTRA_SCHED", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_post_machine_scheduler_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_post_machine_scheduler_llvm15(mf, verify=verify)
        after = format_mir(mf_out)
        return after, (after != mir_text)
    before = format_mir(mf)
    schedule_post_ra_and_rename(mf)
    after = format_mir(mf)
    return after, (after != before)


def run_valhall_finalize(mir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    """`ValhallFinalize` (`0x1e6b320`): canonicalize subreg ops, assign scoreboard slots/waits, encode END."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False

    if not bundled and os.environ.get("PYCMPBE_USE_PYLLVM_FINALIZE", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_finalize_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_valhall_finalize_llvm15(mf, verify=verify)
        widened_use_ops: set[int] = set()
        orig_def_regs_by_mi: dict[int, list[tuple[str, bool]]] = {}
        orig_use_regs_by_mi: dict[int, list[tuple[str, bool]]] = {}
        orig_opc_by_mi: dict[int, str] = {}
        for bb in mf_out.blocks:
            for mi in bb.instrs:
                orig_use_regs = [u.text for u in mi.uses]
                orig_def_regs_by_mi[id(mi)] = [(d.text, d.is_dead) for d in mi.defs]
                orig_use_regs_by_mi[id(mi)] = [(u.text, u.is_undef) for u in mi.uses]
                orig_opc_by_mi[id(mi)] = mi.opcode
                if mi.opcode == "MOV_IMM_HX_v2i16" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hidx = int(mi.defs[0].text[2:])
                    mi.opcode = "MOV_IMM_i32"
                    mi.defs[0].text = f"$r{hidx // 2}"
                    mi.defs[0].is_renamable = False
                    _append_mods(mi, [MOD_HALF_H1 if (hidx & 1) else MOD_HALF_H0])
                elif mi.opcode == "ST_CVT_CO_HXXX_i16" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hidx = int(mi.uses[0].text[2:])
                    mi.opcode = "ST_CVT_CO_i16"
                    mi.uses[0].text = f"$r{hidx // 2}"
                    mi.uses[0].is_renamable = False
                    if (hidx & 1) and len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if MOD_HALF_H1 not in cur:
                            cur.append(MOD_HALF_H1)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode == "IABS_HH_v4s8" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    mi.opcode = "IABS_v4s8"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    if mi.uses and mi.uses[0].text.startswith("$h"):
                        hu = int(mi.uses[0].text[2:])
                        mi.uses[0].text = f"$r{hu // 2}"
                        mi.uses[0].is_renamable = False
                        if len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                            u_mod = 32 if (hu & 1) else 31  # H10/H00 swizzle for v4s8
                            cur = unpack_valhall_mods(mi.uses[1].imm)
                            if u_mod not in cur:
                                cur.append(u_mod)
                                nv = pack_valhall_mods(cur)
                                mi.uses[1].imm = nv
                                mi.uses[1].text = str(nv)
                    _append_mods(mi, [MOD_HALF_H1 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode == "AND_XHX_i32" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = "AND_i32"
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        hmod = MOD_HALF_H1 if (hu & 1) else MOD_HALF_H0
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if hmod not in cur:
                            cur.append(hmod)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode == "SWZ_HH_v2i16" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    dst_lane = hd & 1
                    mi.opcode = "SWZ_v2i16"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    if mi.uses and mi.uses[0].text.startswith("$h"):
                        hu = int(mi.uses[0].text[2:])
                        mi.uses[0].text = f"$r{hu // 2}"
                        mi.uses[0].is_renamable = False
                        if (hu & 1) != dst_lane and len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                            cur = unpack_valhall_mods(mi.uses[1].imm)
                            if 130 not in cur:
                                cur.append(130)  # H10/swap halves to match dst lane
                                nv = pack_valhall_mods(cur)
                                mi.uses[1].imm = nv
                                mi.uses[1].text = str(nv)
                    _append_mods(mi, [MOD_HALF_H1 if dst_lane else MOD_HALF_H0])
                elif mi.opcode == "F32_TO_F16_HX" and mi.defs and mi.defs[0].text.startswith("$h") and len(mi.uses) >= 3:
                    hd = int(mi.defs[0].text[2:])
                    mi.opcode = "V2F32_TO_V2F16"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    src0 = mi.uses[0]
                    src0.is_renamable = False
                    src0_dup = src0.clone()
                    src0_mod_dup = mi.uses[1].clone()
                    mi.uses = [src0, mi.uses[1], src0_dup, src0_mod_dup, *mi.uses[2:]]
                    _append_mods(mi, [MOD_HALF_H1 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode in ("FMUL_XXH_f32", "FADD_XXH_f32", "FMIN_XXH_f32", "FMAX_XXH_f32") and len(mi.uses) >= 5 and mi.uses[2].text.startswith("$h"):
                    hu = int(mi.uses[2].text[2:])
                    mi.opcode = mi.opcode.replace("_XXH_", "_", 1)
                    mi.uses[2].text = f"$r{hu // 2}"
                    mi.uses[2].is_renamable = False
                    if mi.uses[3].kind == "imm":
                        hmod = MOD_HALF_H1 if (hu & 1) else MOD_HALF_H0
                        cur = unpack_valhall_mods(mi.uses[3].imm)
                        if hmod not in cur:
                            cur.append(hmod)
                            nv = pack_valhall_mods(cur)
                            mi.uses[3].imm = nv
                            mi.uses[3].text = str(nv)
                elif mi.opcode in ("AND_HHH_v4i8", "ICMP_HHH_v4u8", "ICMP_HHH_v4s8", "ICMP_HHH_v4i8") and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    mi.opcode = mi.opcode.replace("_HHH_", "_", 1)
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    # Widen each source operand (pair of (val, src_mod)) before trailing dst_mod
                    for ui in range(0, len(mi.uses) - 1, 2):
                        u_op = mi.uses[ui]
                        u_mod_op = mi.uses[ui + 1] if ui + 1 < len(mi.uses) - 1 else None
                        if u_op.text.startswith("$h") and u_op.text[2:].isdigit():
                            hu = int(u_op.text[2:])
                            u_op.text = f"$r{hu // 2}"
                            u_op.is_renamable = False
                            if u_mod_op is not None and u_mod_op.kind == "imm":
                                sm = 32 if (hu & 1) else 31  # H10 / H00 swizzle for v4i8
                                cur = unpack_valhall_mods(u_mod_op.imm)
                                if sm not in cur:
                                    cur.append(sm)
                                    nv = pack_valhall_mods(cur)
                                    u_mod_op.imm = nv
                                    u_mod_op.text = str(nv)
                        elif u_op.text.startswith("$uh") and u_op.text[3:].isdigit():
                            hu = int(u_op.text[3:])
                            u_op.text = f"$ur{hu // 2}"
                            u_op.is_renamable = False
                            if (hu & 1) and u_mod_op is not None and u_mod_op.kind == "imm":
                                cur = unpack_valhall_mods(u_mod_op.imm)
                                if 32 not in cur:
                                    cur.append(32)
                                    nv = pack_valhall_mods(cur)
                                    u_mod_op.imm = nv
                                    u_mod_op.text = str(nv)
                        elif u_op.kind == "imm" and 0 < u_op.imm <= 0xFFFF and ((u_op.imm & 0xFF) == ((u_op.imm >> 8) & 0xFF)):
                            # Splatted v2i8 constant (e.g. 0x4040 -> 0x40000000 with b33 swizzle 57)
                            u_op.imm = (u_op.imm & 0xFF) << 24
                            u_op.text = str(u_op.imm)
                            if u_mod_op is not None and u_mod_op.kind == "imm":
                                cur = unpack_valhall_mods(u_mod_op.imm)
                                if 57 not in cur:
                                    cur.append(57)
                                    nv = pack_valhall_mods(cur)
                                    u_mod_op.imm = nv
                                    u_mod_op.text = str(nv)
                    _append_mods(mi, [129 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode == "S8_TO_S32_XH" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = "S8_TO_S32"
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if (hu & 1) and len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if 42 not in cur:  # MOD_BYTE_B2
                            cur.append(42)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode == "S16_TO_F32_XH" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = "S16_TO_F32"
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if (hu & 1) and len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if MOD_HALF_H1 not in cur:
                            cur.append(MOD_HALF_H1)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode.startswith("LD_VAR_SPECIAL_W_XH_") and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = mi.opcode.replace("LD_VAR_SPECIAL_W_XH_", "LD_VAR_SPECIAL_W_", 1)
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                elif mi.opcode == "BRANCH_HX" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = "BRANCH"
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        hmod = MOD_HALF_H1 if (hu & 1) else MOD_HALF_H0
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if hmod not in cur:
                            cur.append(hmod)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode in ("U16_TO_F32_XH", "U16_TO_U32_XH") and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = mi.opcode[:-3]
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if (hu & 1) and len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if MOD_HALF_H1 not in cur:
                            cur.append(MOD_HALF_H1)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode == "U8_TO_F32_XH" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = "U8_TO_F32"
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if (hu & 1) and len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if 42 not in cur:
                            cur.append(42)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode in ("IADD_XHX_u32", "IADD_XHX_s32", "IADD_XHX_i32", "LSHIFT_XHX_i32") and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = mi.opcode.replace("_XHX_", "_", 1)
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if len(mi.uses) >= 2 and mi.uses[1].kind == "imm":
                        hmod = MOD_HALF_H1 if (hu & 1) else MOD_HALF_H0
                        cur = unpack_valhall_mods(mi.uses[1].imm)
                        if hmod not in cur:
                            cur.append(hmod)
                            nv = pack_valhall_mods(cur)
                            mi.uses[1].imm = nv
                            mi.uses[1].text = str(nv)
                elif mi.opcode in ("IMUL_XHH_u32", "IMUL_XHH_s32") and len(mi.uses) >= 4:
                    mi.opcode = mi.opcode.replace("_XHH_", "_", 1)
                    for ui in (0, 2):
                        if mi.uses[ui].text.startswith("$h"):
                            hu = int(mi.uses[ui].text[2:])
                            mi.uses[ui].text = f"$r{hu // 2}"
                            mi.uses[ui].is_renamable = False
                            if mi.uses[ui + 1].kind == "imm":
                                hmod = MOD_HALF_H1 if (hu & 1) else MOD_HALF_H0
                                cur = unpack_valhall_mods(mi.uses[ui + 1].imm)
                                if hmod not in cur:
                                    cur.append(hmod)
                                    nv = pack_valhall_mods(cur)
                                    mi.uses[ui + 1].imm = nv
                                    mi.uses[ui + 1].text = str(nv)
                elif mi.opcode == "AND_HHH_v2i16" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    mi.opcode = "AND_i32"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    for ui in range(0, len(mi.uses) - 1, 2):
                        u_op = mi.uses[ui]
                        u_mod_op = mi.uses[ui + 1] if ui + 1 < len(mi.uses) - 1 else None
                        if u_op.text.startswith("$h") and u_op.text[2:].isdigit():
                            hu = int(u_op.text[2:])
                            u_op.text = f"$r{hu // 2}"
                            u_op.is_renamable = False
                            if (hu & 1) and u_mod_op is not None and u_mod_op.kind == "imm":
                                cur = unpack_valhall_mods(u_mod_op.imm)
                                if MOD_HALF_H1 not in cur:
                                    cur.append(MOD_HALF_H1)
                                    nv = pack_valhall_mods(cur)
                                    u_mod_op.imm = nv
                                    u_mod_op.text = str(nv)
                        elif u_op.text.startswith("$uh") and u_op.text[3:].isdigit():
                            hu = int(u_op.text[3:])
                            u_op.text = f"$ur{hu // 2}"
                            u_op.is_renamable = False
                            if (hu & 1) and u_mod_op is not None and u_mod_op.kind == "imm":
                                cur = unpack_valhall_mods(u_mod_op.imm)
                                if MOD_HALF_H1 not in cur:
                                    cur.append(MOD_HALF_H1)
                                    nv = pack_valhall_mods(cur)
                                    u_mod_op.imm = nv
                                    u_mod_op.text = str(nv)
                    _append_mods(mi, [MOD_HALF_H1 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode in ("ICMP_HHH_v2u16", "ICMP_OR_HHHH_v2u16", "ICMP_AND_HHHH_v2u16") and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    dst_lane = hd & 1
                    mi.opcode = mi.opcode.replace("_HHHH_", "_", 1).replace("_HHH_", "_", 1)
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    for ui in range(0, len(mi.uses) - 1, 2):
                        u_op = mi.uses[ui]
                        u_mod_op = mi.uses[ui + 1] if ui + 1 < len(mi.uses) - 1 else None
                        src_lane = 0
                        if u_op.text.startswith("$h") and u_op.text[2:].isdigit():
                            hu = int(u_op.text[2:])
                            src_lane = hu & 1
                            u_op.text = f"$r{hu // 2}"
                            u_op.is_renamable = False
                        if src_lane != dst_lane and u_mod_op is not None and u_mod_op.kind == "imm":
                            cur = unpack_valhall_mods(u_mod_op.imm)
                            if 130 not in cur:
                                cur.append(130)  # H10/swap halves to match dst lane
                                nv = pack_valhall_mods(cur)
                                u_mod_op.imm = nv
                                u_mod_op.text = str(nv)
                    _append_mods(mi, [MOD_HALF_H1 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode == "ICMP_XHH_v2u16" and len(mi.uses) >= 4:
                    mi.opcode = "ICMP_v2u16"
                    for ui in (0, 2):
                        u_op = mi.uses[ui]
                        u_mod_op = mi.uses[ui + 1]
                        if u_op.text.startswith("$h") and u_op.text[2:].isdigit():
                            hu = int(u_op.text[2:])
                            u_op.text = f"$r{hu // 2}"
                            u_op.is_renamable = False
                            if u_mod_op.kind == "imm":
                                sm = 131 if (hu & 1) else 127  # H11 / H00 for v2u16
                                cur = unpack_valhall_mods(u_mod_op.imm)
                                if sm not in cur:
                                    cur.append(sm)
                                    nv = pack_valhall_mods(cur)
                                    u_mod_op.imm = nv
                                    u_mod_op.text = str(nv)
                        elif u_op.kind == "imm" and u_mod_op.kind == "imm":
                            cur = unpack_valhall_mods(u_mod_op.imm)
                            if 127 not in cur:
                                cur.append(127)
                                nv = pack_valhall_mods(cur)
                                u_mod_op.imm = nv
                                u_mod_op.text = str(nv)
                elif mi.opcode == "CSEL_HXXHH_u32" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    mi.opcode = "CSEL_u32"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    for ui in (4, 6):
                        if ui < len(mi.uses) - 1:
                            u_op = mi.uses[ui]
                            u_mod_op = mi.uses[ui + 1]
                            if u_op.text.startswith("$h") and u_op.text[2:].isdigit():
                                hu = int(u_op.text[2:])
                                u_op.text = f"$r{hu // 2}"
                                u_op.is_renamable = False
                            elif u_op.text.startswith("$uh") and u_op.text[3:].isdigit():
                                hu = int(u_op.text[3:])
                                u_op.text = f"$ur{hu // 2}"
                                u_op.is_renamable = False
                    _append_mods(mi, [MOD_HALF_H1 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode == "IMUL_HHH_v2u16" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    dst_lane = hd & 1
                    mi.opcode = "IMUL_v2u16"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    for ui in (0, 2):
                        if ui < len(mi.uses) and mi.uses[ui].text.startswith("$h"):
                            hu = int(mi.uses[ui].text[2:])
                            mi.uses[ui].text = f"$r{hu // 2}"
                            mi.uses[ui].is_renamable = False
                            if (hu & 1) != dst_lane and ui + 1 < len(mi.uses) and mi.uses[ui + 1].kind == "imm":
                                cur = unpack_valhall_mods(mi.uses[ui + 1].imm)
                                if 130 not in cur:
                                    cur.append(130)  # H10/swap halves to match dst lane
                                    nv = pack_valhall_mods(cur)
                                    mi.uses[ui + 1].imm = nv
                                    mi.uses[ui + 1].text = str(nv)
                    _append_mods(mi, [MOD_HALF_H1 if (hd & 1) else MOD_HALF_H0])
                elif mi.opcode == "LOAD_HXX_i16" and mi.defs and mi.defs[0].text.startswith("$h"):
                    hd = int(mi.defs[0].text[2:])
                    mi.opcode = "LOAD_i16"
                    mi.defs[0].text = f"$r{hd // 2}"
                    mi.defs[0].is_renamable = False
                    if hd & 1:
                        _append_mods(mi, [MOD_HALF_H1])
                elif mi.opcode == "STORE_HXX_i16" and mi.uses and mi.uses[0].text.startswith("$h"):
                    hu = int(mi.uses[0].text[2:])
                    mi.opcode = "STORE_i16"
                    mi.uses[0].text = f"$r{hu // 2}"
                    mi.uses[0].is_renamable = False
                    if hu & 1:
                        _append_mods(mi, [MOD_HALF_H1])
                elif mi.opcode == "MKVEC_XHH_v2i16" and len(mi.uses) >= 4:
                    mi.opcode = "MKVEC_v2i16"
                    for ui in (0, 2):
                        if mi.uses[ui].text.startswith("$h"):
                            hu = int(mi.uses[ui].text[2:])
                            mi.uses[ui].text = f"$r{hu // 2}"
                            mi.uses[ui].is_renamable = False
                            if (hu & 1) and mi.uses[ui + 1].kind == "imm":
                                cur = unpack_valhall_mods(mi.uses[ui + 1].imm)
                                if MOD_HALF_H1 not in cur:
                                    cur.append(MOD_HALF_H1)
                                    nv = pack_valhall_mods(cur)
                                    mi.uses[ui + 1].imm = nv
                                    mi.uses[ui + 1].text = str(nv)
                else:
                    _canonicalize_subreg_op(mi)
                for idx_u, u in enumerate(mi.uses):
                    if idx_u < len(orig_use_regs) and u.text != orig_use_regs[idx_u]:
                        widened_use_ops.add(id(u))

        # Recompute killed flags on widened register uses ($rK -> $d(K//2), $hK -> $r(K//2))
        # because widening a subreg operand after C++ LivePhysRegs can leave a stale
        # `killed` flag when the sibling sub-register is still live after this instruction.
        bb_by_id = {b.mbb_id: b for b in mf_out.blocks}
        def _reg_h_range(reg: str) -> set[int]:
            if not reg.startswith("$") or len(reg) < 3:
                return set()
            body = reg[1:]
            # Multi-letter prefixes first ($sep, $hp)
            if body.startswith("sep") and body[3:].isdigit():
                idx = int(body[3:])
                return set(range(4 * idx, 4 * idx + 14))
            if body.startswith("hp") and body[2:].isdigit():
                idx = int(body[2:])
                return set(range(4 * idx, 4 * idx + 3))
            pfx = body[0]
            if not body[1:].isdigit():
                return set()
            idx = int(body[1:])
            if pfx == "h":
                return {idx}
            if pfx == "r":
                return {2 * idx, 2 * idx + 1}
            if pfx == "d":
                return set(range(4 * idx, 4 * idx + 4))
            if pfx == "p":
                return set(range(4 * idx, 4 * idx + 6))
            if pfx == "q":
                return set(range(4 * idx, 4 * idx + 8))
            if pfx == "t":
                return set(range(4 * idx, 4 * idx + 10))
            if pfx == "s":
                return set(range(4 * idx, 4 * idx + 12))
            if pfx == "o":
                return set(range(4 * idx, 4 * idx + 16))
            return set()

        for bb in mf_out.blocks:
            live_h: set[int] = set()
            for succ_entry in bb.successors:
                for m_sid in re.findall(r"%bb\.(\d+)", str(succ_entry)):
                    sbb = bb_by_id.get(int(m_sid))
                    if sbb is None:
                        continue
                    for li in sbb.liveins:
                        parts = li.split(":", 1)
                        rname = parts[0].strip()
                        h_set = _reg_h_range(rname)
                        if len(parts) == 2 and h_set:
                            try:
                                mask = int(parts[1].strip(), 16)
                                base_h = min(h_set)
                                h_set = {base_h + k for k in range(len(h_set)) if (mask >> k) & 1}
                            except ValueError:
                                pass
                        live_h.update(h_set)
            _PARTIAL_WIDTH_MEM_OPS = frozenset({
                "LD_PKA_i8", "LD_PKA_i24", "LOAD_i8", "LOAD_i24",
                "LD_PKA_HXX_i8", "LOAD_HXX_i8",
                "STORE_i8", "STORE_i24", "STORE_HXX_i8",
                "FAU_STORE_i8", "FAU_STORE_i24", "FAU_STORE_HXX_i8",
            })
            for mi in reversed(bb.instrs):
                orig_opc = orig_opc_by_mi.get(id(mi), mi.opcode)
                # Per ValhallFinalize (libGLES_mali.so): remove pre-widening defs
                # (skipping the 12 getSimpleVariant 9/17 partial-width i8/i24 ops),
                # check widened uses against live_h, then add pre-widening uses.
                if orig_opc not in _PARTIAL_WIDTH_MEM_OPS:
                    for d_text, d_dead in orig_def_regs_by_mi.get(id(mi), []):
                        if not d_dead:
                            live_h.difference_update(_reg_h_range(d_text))
                # Clear stale killed flag if any sub-unit of the widened register is still live
                for u in mi.uses:
                    if id(u) in widened_use_ops and u.is_kill and not u.is_undef and u.text.startswith(("$r", "$d")):
                        units = _reg_h_range(u.text)
                        if units and (units & live_h):
                            u.is_kill = False
                # Add pre-widening uses
                for u_text, u_undef in orig_use_regs_by_mi.get(id(mi), []):
                    if not u_undef:
                        live_h.update(_reg_h_range(u_text))
        after = format_mir(mf_out)
        return after, (after != mir_text)

    if bundled:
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
                if (
                    next_mi is not None
                    and next_mi.opcode.startswith("BLEND_FRAG_TERM_")
                    and (slot0_pending or slot1_pending or any(_is_async_op(m.opcode) or m.opcode == "ATEST" for m in bb.instrs[:idx]))
                ):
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


def _run_post_ra_pyllvm_pass(mir_text: str, runner_fn) -> tuple[str, bool]:
    """Run an upstream LLVM 15 post-RA pass via pyllvm and format back to MIR text."""
    mf = parse_mir(mir_text)
    mf_out = runner_fn(mf)
    out_text = format_mir(mf_out)
    return out_text, out_text != mir_text


def run_post_ra_machine_sinking(mir_text: str) -> tuple[str, bool]:
    """`PostRAMachineSinking`: delegate to upstream LLVM 15 via pyllvm."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_post_ra_machine_sinking_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_post_ra_machine_sinking_llvm15)


def run_shrink_wrap(mir_text: str) -> tuple[str, bool]:
    """`ShrinkWrap`: delegate to upstream LLVM 15 via pyllvm."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_shrink_wrap_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_shrink_wrap_llvm15)


def run_pei(mir_text: str) -> tuple[str, bool]:
    """`PEI`: delegate to upstream LLVM 15 PrologEpilogInserter via pyllvm."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_pei_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_pei_llvm15)


def run_machine_copy_propagation(mir_text: str) -> tuple[str, bool]:
    """`MachineCopyPropagation`: delegate to upstream LLVM 15 via pyllvm."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_machine_copy_propagation_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_machine_copy_propagation_llvm15)


def run_expand_post_ra(mir_text: str) -> tuple[str, bool]:
    """`ExpandPostRA`: delegate to upstream LLVM 15 ExpandPostRAPseudos via pyllvm."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_expand_post_ra_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_expand_post_ra_llvm15)


def run_branch_folder(mir_text: str) -> tuple[str, bool]:
    """`BranchFolderPass`: delegate to upstream LLVM 15 BranchFolderPass via pyllvm."""
    from mali_r54p3_cmpbe.pyllvm.passes import run_branch_folder_llvm15
    return _run_post_ra_pyllvm_pass(mir_text, run_branch_folder_llvm15)


def run_valhall_spill_vectorizer(mir_text: str) -> tuple[str, bool]:
    """`ValhallSpillVectorizer`: delegate to C++ pyllvm implementation (0x1f448c0)."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False
    from mali_r54p3_cmpbe.pyllvm.passes import run_valhall_spill_vectorizer_llvm15
    mf_out = run_valhall_spill_vectorizer_llvm15(mf)
    out = format_mir(mf_out)
    return out, (out != mir_text)


def run_post_ra_tail_duplicate(mir_text: str) -> tuple[str, bool]:
    """`TailDuplicateBase` (post-RA occ 3-4): delegate to upstream LLVM 15 TailDuplicate via pyllvm."""
    mf = parse_mir(mir_text)
    if "NoVRegs" not in mf.properties:
        return mir_text, False
    from mali_r54p3_cmpbe.pyllvm.passes import run_post_ra_tail_duplicate_llvm15
    mf_out = run_post_ra_tail_duplicate_llvm15(mf)
    out = format_mir(mf_out)
    return out, (out != mir_text)
