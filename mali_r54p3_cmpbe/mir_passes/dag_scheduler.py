"""Valhall SelectionDAG bottom-up register-reduction list scheduler.

Models ARM DDK r54p3 ``createValhallDAGScheduler`` (0x1f72880),
``ValhallDAGScheduler_Priority`` (0x1f72910), ``ScheduleDAGRRList::ListScheduleBottomUp``
(0x253fcd0), ``CustomRegReductionPriorityQueue::pop`` (0x2547620), and
``BURRSort`` (0x2546100).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .mir_ir import MachineBasicBlock, MachineFunction, MachineInstr


# Exact opcode sets from ValhallDAGScheduler_Priority (0x1f72910 in libGLES_mali.so):
#   +1 (earliest in forward order / held back in bottom-up): ATEST, DISCARD, ZS_EMIT
#   -1 (latest in forward order / popped first in bottom-up): PSEUDO_BLEND_*, PSEUDO_UBLEND_*
#    0: all other machine opcodes
_PRIORITY_PLUS_ONE_OPCODES: Set[str] = {
    "PSEUDO_ATEST",
    "PSEUDO_ATEST_XHX",
    "ATEST",
    "ATEST_XXHX",
    "DISCARD_f32",
    "DISCARD_HH_f32",
    "DISCARD_HX_f32",
    "DISCARD_XH_f32",
    "ZS_EMIT",
    "ZS_EMIT_HXHH",
}

_TERMINATOR_OPCODES: Set[str] = {
    "BRANCH",
    "BRANCH_HX",
    "BRANCHZ_i16",
    "JUMP_LOCAL",
    "RETURN",
    "END_SHADER",
    "C_EOS",
}

# Side-effecting opcodes threaded on the SelectionDAG token chain.
_CHAIN_PREFIXES: Tuple[str, ...] = (
    "STORE",
    "ST_",
    "DISCARD",
    "ATEST",
    "PSEUDO_ATEST",
    "ZS_EMIT",
    "PSEUDO_BLEND",
    "PSEUDO_UBLEND",
    "BARRIER",
    "ATOM",
    "IMAGE_STORE",
    "TEX_STORE",
)


def valhall_dag_scheduler_priority(opcode: str) -> int:
    """Return ValhallDAGScheduler_Priority (0x1f72910) for a Valhall MIR opcode.

    Returns:
        +1 for ATEST/DISCARD/ZS_EMIT (schedule earliest in forward order),
        -1 for PSEUDO_BLEND_*/PSEUDO_UBLEND_* (schedule latest in forward order),
         0 for all other opcodes.
    """
    if opcode in _PRIORITY_PLUS_ONE_OPCODES:
        return 1
    if opcode.startswith("PSEUDO_BLEND") or opcode.startswith("PSEUDO_UBLEND"):
        return -1
    return 0


def _is_pending_load_op(mi: MachineInstr) -> bool:
    """Return True for read-only chained loads (LD_ATTR_*, non-invariant LOAD_*) in SelectionDAGBuilder::PendingLoads (+0x68)."""
    if mi.opcode.startswith("LD_ATTR_") and "load" in mi.mem_operands:
        return True
    if mi.opcode.startswith("LOAD_") and "invariant" not in mi.mem_operands:
        return True
    return False


def _is_chain_op(mi: MachineInstr) -> bool:
    """Return True for side-effecting / store ops that call SelectionDAGBuilder::getRoot() (0x2588980)."""
    op = mi.opcode
    if op.startswith(_CHAIN_PREFIXES):
        return True
    if mi.mem_operands and "store" in mi.mem_operands:
        return True
    return False


def _is_entry_phys_copy(mi: MachineInstr) -> bool:
    return (
        mi.opcode == "COPY"
        and len(mi.uses) == 1
        and mi.uses[0].kind == "physreg"
    )


@dataclass
class _SUnit:
    idx: int
    instrs: List[MachineInstr]
    custom_prio: int
    is_copy_to_reg: bool = False
    is_phi_const_c2r: bool = False
    is_constant_like: bool = False
    is_schedule_high: bool = False
    is_virtual: bool = False
    ext_vreg_uses: int = 0
    data_preds: List[int] = field(default_factory=list)
    chain_preds: List[int] = field(default_factory=list)
    data_succs: List[int] = field(default_factory=list)
    chain_succs: List[int] = field(default_factory=list)
    sethi_ullman: int = 0
    height: int = 0
    depth: int = 0
    num_succs_left: int = 0
    sched_cycle: int = -1
    node_queue_id: int = 0


def _group_body_instrs(body: List[MachineInstr]) -> List[List[MachineInstr]]:
    """Glue IMPLICIT_DEF preambles emitted directly before REG_SEQUENCE into one SUnit."""
    groups: List[List[MachineInstr]] = []
    i = 0
    n = len(body)
    while i < n:
        if body[i].opcode == "IMPLICIT_DEF":
            j = i
            while j < n and body[j].opcode == "IMPLICIT_DEF":
                j += 1
            if j < n and body[j].opcode == "REG_SEQUENCE":
                groups.append(body[i : j + 1])
                i = j + 1
                continue
        groups.append([body[i]])
        i += 1
    return groups


def _compute_sethi_ullman(units: List[_SUnit], def_to_su: Dict[int, int]) -> None:
    """Compute bottom-up Sethi-Ullman numbers matching CalcNodeSethiUllmanNumber (0x2545dd0).

    Counts data preds plus external CopyFromReg vreg uses and glued IMPLICIT_DEF
    leaf SUnits (each with SU = 1): updates MaxSU on strictly larger pred SU,
    and increments Extra only when PredSU == MaxSU.
    """
    for su in units:
        if su.is_virtual:
            su.sethi_ullman = 0
            continue
        if su.is_constant_like and not su.data_preds:
            su.sethi_ullman = 1
            continue
        ext_vregs: Set[int] = set()
        for mi in su.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None and u.vreg not in def_to_su:
                    ext_vregs.add(u.vreg)
        su.ext_vreg_uses = len(ext_vregs)
        main_used = {u.vreg for u in su.instrs[-1].uses if u.kind == "vreg" and u.vreg is not None}
        glued_leaves = sum(
            1 for mi in su.instrs[:-1]
            if mi.opcode == "IMPLICIT_DEF" and mi.defs and mi.defs[0].vreg in main_used
        )
        if not su.data_preds and not su.ext_vreg_uses and not glued_leaves:
            su.sethi_ullman = 1
            continue
        max_su = 0
        extra = 0
        seen: Set[int] = set()
        for p_idx in su.data_preds:
            if p_idx in seen:
                continue
            seen.add(p_idx)
            p_su = units[p_idx].sethi_ullman
            if p_su > max_su:
                max_su = p_su
                extra = 0
            elif p_su == max_su:
                extra += 1
        for _ in range(su.ext_vreg_uses + glued_leaves):
            if 1 > max_su:
                max_su = 1
                extra = 0
            elif 1 == max_su:
                extra += 1
        su.sethi_ullman = max(1, max_su + extra)


def _sched_latency(mi: MachineInstr) -> int:
    """Return Valhall SelectionDAG scheduling latency (0 for transient/pseudo ops, 1 for HW ops)."""
    op = mi.opcode
    if op in ("COPY", "REG_SEQUENCE", "IMPLICIT_DEF") or op.startswith("PSEUDO_"):
        return 0
    return 1


def _compute_depths_and_heights(units: List[_SUnit]) -> None:
    for su in units:
        d = 0
        for p_idx in su.data_preds:
            p_mi = units[p_idx].instrs[-1]
            # Transient/pseudo ops (COPY, REG_SEQUENCE, IMPLICIT_DEF, PSEUDO_*) have 0 latency in SUnit::ComputeDepth
            edge_lat = 0 if (p_mi.opcode == "COPY" and p_mi.uses and p_mi.uses[0].subreg) else (0 if p_mi.opcode in ("REG_SEQUENCE", "IMPLICIT_DEF") or p_mi.opcode.startswith("PSEUDO_") else 1)
            cand = units[p_idx].depth + edge_lat
            if cand > d:
                d = cand
        for p_idx in su.chain_preds:
            cand = units[p_idx].depth + 1
            if cand > d:
                d = cand
        su.depth = d

    has_virt_branch = any(u.is_virtual and not u.is_copy_to_reg for u in units)
    for su in reversed(units):
        if su.is_virtual:
            su.height = 1 if (has_virt_branch and su.is_copy_to_reg) else 0
            continue
        lat = _sched_latency(su.instrs[-1])
        h = 0
        for s_idx in su.data_succs:
            cand = units[s_idx].height + (0 if units[s_idx].is_virtual else lat)
            if cand > h:
                h = cand
        for s_idx in su.chain_succs:
            cand = units[s_idx].height + lat
            if cand > h:
                h = cand
        su.height = h


def _closest_succ(su: _SUnit, units: List[_SUnit]) -> int:
    """Return the highest bottom-up schedule cycle among scheduled data successors.

    Matches closestSucc (libGLES_mali.so 0x25465b0) which skips all ctrl/chain
    edges ((*puVar5 & 6) == 0).
    """
    best = 0
    for s_idx in su.data_succs:
        c = units[s_idx].sched_cycle
        if c > best:
            best = c
    return best


def _burr_key(su: _SUnit, units: List[_SUnit], cur_cycle: int = 0) -> Tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
    """Return a comparison tuple where LARGER tuple is popped FIRST in bottom-up scheduling.

    Matches ``CustomRegReductionPriorityQueue::pop`` (0x2547620) + ``BURRSort`` (0x2546100):
    1. ``-ValhallDAGScheduler_Priority``: -1 (BLEND) popped first (latest in forward order),
       +1 (ATEST/DISCARD/ZS_EMIT) popped last (earliest in forward order).
    2. ``is_copy_to_reg``: CopyToReg / cross-BB exports popped early in bottom-up.
    3. ``-sethi_ullman``: smaller Sethi-Ullman popped first in bottom-up so heavier subtrees
       execute earlier in forward program order (minimizing peak live registers).
    4. ``closest_succ``: finish scheduling predecessors of the most recently scheduled consumer.
    5. ``-num_data_preds``: fewer data predecessors popped first in bottom-up.
    6. ``-height``: smaller height popped first in bottom-up.
    7. ``depth``: larger depth popped first in bottom-up.
    8. ``idx``: later original IR index popped first in bottom-up (preserves forward IR order on ties).
    """
    has_any_vreg_use = any(u.kind == "vreg" for mi in su.instrs for u in mi.uses)
    is_chain_root = not su.data_succs and (bool(su.data_preds) or su.is_phi_const_c2r or (su.is_copy_to_reg and su.ext_vreg_uses > 0))
    if is_chain_root:
        burr_prio = 0xFFFF
    elif not su.data_preds and su.data_succs and not has_any_vreg_use:
        burr_prio = 0
    else:
        burr_prio = su.sethi_ullman
    cs = _closest_succ(su, units)
    num_dp = len(su.data_preds) + su.ext_vreg_uses + (1 if su.is_phi_const_c2r and not su.data_preds else 0)
    if su.is_virtual:
        # Virtual branch SUnit pops before virtual CopyToReg SUnits; virtual CopyToReg
        # SUnits sort by (-height, depth, -node_queue_id) matching BURRSort + BUCompareLatency.
        return (1, 0 if su.is_copy_to_reg else 1, 0, 0, 0, 0, 0, 0, -su.height, su.depth, 0, -su.node_queue_id)
    return (
        0,
        -su.custom_prio,
        1 if su.is_copy_to_reg else 0,
        -1 if is_chain_root else 0,
        -burr_prio,
        cs,
        -num_dp,
        -(1 if su.height > cur_cycle else 0),
        -su.height,
        su.depth,
        -_sched_latency(su.instrs[-1]),
        -su.node_queue_id,
    )


def schedule_mbb_bottom_up(
    mbb: MachineBasicBlock,
    exported_vregs: Optional[Set[int]] = None,
    phi_const_vregs: Optional[Set[int]] = None,
) -> List[MachineInstr]:
    """Schedule a single MachineBasicBlock using Valhall bottom-up register-reduction scheduling."""
    exported = exported_vregs or set()
    phi_consts = phi_const_vregs or set()
    prefix: List[MachineInstr] = []
    suffix: List[MachineInstr] = []

    i = 0
    n = len(mbb.instrs)
    while i < n and (mbb.instrs[i].opcode == "PHI" or _is_entry_phys_copy(mbb.instrs[i])):
        prefix.append(mbb.instrs[i])
        i += 1
    end = n
    while end > i and mbb.instrs[end - 1].opcode in _TERMINATOR_OPCODES:
        end -= 1
    body = mbb.instrs[i:end]
    suffix = mbb.instrs[end:]

    groups = _group_body_instrs(body)
    if len(groups) <= 1:
        return prefix + body + suffix

    units: List[_SUnit] = []
    def_to_su: Dict[int, int] = {}
    last_chain_su: Optional[int] = None
    pending_loads: List[int] = []

    for idx, grp in enumerate(groups):
        main_mi = grp[-1]
        prio = valhall_dag_scheduler_priority(main_mi.opcode)
        is_phi_c2r = (
            main_mi.opcode == "MOV_IMM_i32"
            and bool(main_mi.defs)
            and main_mi.defs[0].vreg in phi_consts
        )
        is_c2r = is_phi_c2r or (
            main_mi.opcode == "COPY"
            and bool(main_mi.defs)
            and main_mi.defs[0].vreg in exported
            and not (main_mi.uses and main_mi.uses[0].subreg)
        )
        is_const = main_mi.opcode == "IMPLICIT_DEF"
        has_hw_phys_use = any(
            u.kind == "physreg" and not (u.text or "").startswith("$blenddescriptor")
            for mi in grp for u in mi.uses
        )
        su = _SUnit(
            idx=idx,
            instrs=grp,
            custom_prio=prio,
            is_copy_to_reg=is_c2r,
            is_phi_const_c2r=is_phi_c2r,
            is_constant_like=is_const,
            is_schedule_high=has_hw_phys_use,
        )
        units.append(su)
        for mi in grp:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    def_to_su[d.vreg] = idx

    for idx, su in enumerate(units):
        seen_data: Set[int] = set()
        for mi in su.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    p_idx = def_to_su.get(u.vreg)
                    if p_idx is not None and p_idx != idx and p_idx not in seen_data:
                        seen_data.add(p_idx)
                        su.data_preds.append(p_idx)
                        units[p_idx].data_succs.append(idx)

        if any(_is_chain_op(mi) for mi in su.instrs):
            # SelectionDAGBuilder::getRoot() (0x2588980): flush PendingLoads into a
            # TokenFactor chain predecessor of this side-effecting/store op.
            if pending_loads:
                for p_idx in pending_loads:
                    if p_idx != idx and p_idx not in seen_data and p_idx not in su.chain_preds:
                        su.chain_preds.append(p_idx)
                        units[p_idx].chain_succs.append(idx)
                pending_loads.clear()
            elif last_chain_su is not None and last_chain_su not in seen_data:
                su.chain_preds.append(last_chain_su)
                units[last_chain_su].chain_succs.append(idx)
            last_chain_su = idx
        elif any(_is_pending_load_op(mi) for mi in su.instrs):
            # SelectionDAGBuilder::visitTargetIntrinsic (0x25a69b0) / visitLoad:
            # read-only chained loads depend on prior serialized root, and queue into PendingLoads.
            if last_chain_su is not None and last_chain_su not in seen_data:
                su.chain_preds.append(last_chain_su)
                units[last_chain_su].chain_succs.append(idx)
            pending_loads.append(idx)

    # Synthesize virtual CopyToReg SUnits for cross-BB exported defs and a virtual
    # BRANCH SUnit for conditional terminators using local defs. In LLVM SelectionDAG
    # (BURRSort 0x2546100, bitmask 0x1000000000b04), CopyToReg has burr_prio = 0 and
    # gives its producer a data successor (NumSuccs > 0), preventing the producer from
    # being misclassified as a chain root (burr_prio = 0xFFFF).
    num_real = len(units)
    term_preds: List[int] = []
    for t_mi in suffix:
        for u in t_mi.uses:
            if u.kind == "vreg" and u.vreg is not None:
                p_idx = def_to_su.get(u.vreg)
                if p_idx is not None and p_idx not in term_preds:
                    term_preds.append(p_idx)
    if term_preds:
        v_idx = len(units)
        v_su = _SUnit(
            idx=v_idx,
            instrs=[],
            custom_prio=0,
            is_virtual=True,
            data_preds=term_preds,
        )
        units.append(v_su)
        for p_idx in term_preds:
            units[p_idx].data_succs.append(v_idx)

    # Create virtual CopyToReg SUnits in exported vreg (LLVM IR definition) order so
    # SelectionDAGBuilder::CopyValueToVirtualRegister export order is preserved even
    # when extractelement COPYs are materialized lazily.
    export_candidates: List[Tuple[int, int]] = []
    for idx in range(num_real):
        su = units[idx]
        if su.is_phi_const_c2r and su.data_succs:
            su.is_copy_to_reg = False
            ev = min(
                (d.vreg for mi in su.instrs for d in mi.defs if d.kind == "vreg" and d.vreg is not None),
                default=10**9,
            )
            export_candidates.append((ev, idx))
            continue
        if su.is_copy_to_reg or su.is_phi_const_c2r:
            continue
        evs = [
            d.vreg
            for mi in su.instrs
            for d in mi.defs
            if d.kind == "vreg" and d.vreg in exported
        ]
        if evs:
            export_candidates.append((min(evs), idx))
    export_candidates.sort(key=lambda kv: (kv[0], kv[1]))
    for _, idx in export_candidates:
        su = units[idx]
        v_idx = len(units)
        v_su = _SUnit(
            idx=v_idx,
            instrs=[],
            custom_prio=0,
            is_copy_to_reg=True,
            is_virtual=True,
            data_preds=[idx],
        )
        units.append(v_su)
        su.data_succs.append(v_idx)

    _compute_sethi_ullman(units, def_to_su)
    _compute_depths_and_heights(units)
    for su in units:
        if su.is_phi_const_c2r and not su.data_preds:
            su.depth = 1

    ready: List[int] = []
    next_queue_id = 1
    for su in units:
        uniq_succs = set(su.data_succs) | set(su.chain_succs)
        su.num_succs_left = len(uniq_succs)
        if su.num_succs_left == 0:
            su.node_queue_id = next_queue_id
            next_queue_id += 1
            ready.append(su.idx)

    bottom_up_order: List[_SUnit] = []
    cycle = 1
    while ready:
        best_pos = 0
        best_key = _burr_key(units[ready[0]], units, cycle)
        for pos in range(1, len(ready)):
            cand_key = _burr_key(units[ready[pos]], units, cycle)
            if cand_key > best_key:
                best_key = cand_key
                best_pos = pos
        chosen_idx = ready.pop(best_pos)
        chosen = units[chosen_idx]
        if chosen.is_virtual:
            chosen.sched_cycle = 0
            if chosen.height < cycle:
                chosen.height = cycle
        else:
            chosen.sched_cycle = 0 if (chosen.is_copy_to_reg and not chosen.is_phi_const_c2r) else cycle
            if chosen.height < cycle:
                chosen.height = cycle
            bottom_up_order.append(chosen)

        seen_p: Set[int] = set()
        for p_idx in chosen.chain_preds + chosen.data_preds:
            if p_idx in seen_p:
                continue
            seen_p.add(p_idx)
            p = units[p_idx]
            p_lat = 0 if p.is_virtual else _sched_latency(p.instrs[-1])
            if p.height < chosen.height + p_lat:
                p.height = chosen.height + p_lat
            p.num_succs_left -= 1
            if p.num_succs_left == 0:
                p.node_queue_id = next_queue_id
                next_queue_id += 1
                ready.append(p_idx)
        cycle += 1

    if len(bottom_up_order) < num_real:
        scheduled_set = {su.idx for su in bottom_up_order}
        for su in reversed(units[:num_real]):
            if su.idx not in scheduled_set:
                bottom_up_order.append(su)

    forward_body: List[MachineInstr] = []
    for su in reversed(bottom_up_order):
        forward_body.extend(su.instrs)
    return prefix + forward_body + suffix


def _renumber_mbb_local_vregs(
    mbb: MachineBasicBlock,
    mf: MachineFunction,
    skip_defs: Set[int],
    reserved_ids: Set[int],
    next_id: int,
    vreg_map: Dict[int, int],
    new_classes: Dict[int, str],
) -> int:
    """Assign sequential local vreg IDs for one MBB in EmitSchedule order.

    Preserves LLVM's ``EmitSubregNode`` ordering where ``REG_SEQUENCE`` allocates
    its output vreg before emitting its preceding ``IMPLICIT_DEF`` operands.
    """
    instrs = mbb.instrs
    i = 0
    n = len(instrs)
    while i < n:
        # Handle IMPLICIT_DEF* + REG_SEQUENCE group: allocate REG_SEQUENCE def first
        if instrs[i].opcode == "IMPLICIT_DEF":
            j = i
            while j < n and instrs[j].opcode == "IMPLICIT_DEF":
                j += 1
            if j < n and instrs[j].opcode == "REG_SEQUENCE":
                order = [instrs[j]] + instrs[i:j]
                for mi in order:
                    for d in mi.defs:
                        if d.kind == "vreg" and d.vreg is not None and d.vreg not in skip_defs:
                            if d.vreg not in vreg_map:
                                while next_id in reserved_ids:
                                    next_id += 1
                                vreg_map[d.vreg] = next_id
                                new_classes[next_id] = d.reg_class or mf.vreg_classes.get(d.vreg, "gpregs")
                                next_id += 1
                i = j + 1
                continue
        mi = instrs[i]
        for d in mi.defs:
            if d.kind == "vreg" and d.vreg is not None and d.vreg not in skip_defs:
                if d.vreg not in vreg_map:
                    while next_id in reserved_ids:
                        next_id += 1
                    vreg_map[d.vreg] = next_id
                    new_classes[next_id] = d.reg_class or mf.vreg_classes.get(d.vreg, "gpregs")
                    next_id += 1
        i += 1
    return next_id


def schedule_and_renumber_function(
    mf: MachineFunction,
    fixed_vregs: Set[int],
    bb_order: Optional[List[int]] = None,
    bb_liveins: Optional[Dict[int, List[int]]] = None,
    bb_phi_consts: Optional[Dict[int, List[int]]] = None,
) -> None:
    """Schedule every MBB in ``mf`` and renumber local + per-BB live-in vregs in EmitSchedule order.

    ``fixed_vregs`` are cross-BB exported values and PHIs allocated by ``FunctionLoweringInfo::set``.
    ``bb_liveins`` maps ``bb_idx -> [livein_vregs_discovered_in_bb]`` (allocated by ``MF.addLiveIn``
    during ``SelectionDAG::Legalize`` of that BB, immediately before that BB's ``EmitSchedule``).
    """
    order = bb_order if bb_order is not None else list(range(len(mf.blocks)))
    bb_li = bb_liveins or {}

    bb_pc_sched = bb_phi_consts or {}
    for bb_idx in order:
        mbb = mf.blocks[bb_idx]
        mbb.instrs = schedule_mbb_bottom_up(
            mbb,
            exported_vregs=fixed_vregs,
            phi_const_vregs=set(bb_pc_sched.get(bb_idx, [])),
        )

    next_id = (max(fixed_vregs) + 1) if fixed_vregs else 0
    vreg_map: Dict[int, int] = {}
    new_classes: Dict[int, str] = {
        v: rc for v, rc in mf.vreg_classes.items() if v in fixed_vregs
    }

    # All live-ins and HandlePHINodesInSuccessorBlocks constants discovered per BB
    # are renumbered at the start of their discovering BB (matching LLVM
    # SelectionDAGBuilder::HandlePHINodesInSuccessorBlocks -> SelectionDAG::Legalize -> EmitSchedule).
    bb_pc = bb_phi_consts or {}
    all_bb_li: Set[int] = set()
    for vs in bb_li.values():
        all_bb_li.update(vs)
    all_bb_pc: Set[int] = set()
    for vs in bb_pc.values():
        all_bb_pc.update(vs)
    skip_in_body = fixed_vregs | all_bb_li | all_bb_pc

    old_to_phys: Dict[int, str] = {v: phys for phys, v in mf.live_ins}
    ordered_live_ins: List[Tuple[str, int]] = []
    seen_li_ordered: Set[int] = set()

    for bb_idx in order:
        for pv in bb_pc.get(bb_idx, []):
            if pv not in vreg_map:
                while next_id in fixed_vregs:
                    next_id += 1
                vreg_map[pv] = next_id
                new_classes[next_id] = mf.vreg_classes.get(pv, "gpregs")
                next_id += 1
        for lv in bb_li.get(bb_idx, []):
            if lv not in vreg_map:
                while next_id in fixed_vregs:
                    next_id += 1
                vreg_map[lv] = next_id
                new_classes[next_id] = mf.vreg_classes.get(lv, "gpregs")
                next_id += 1
            if lv not in seen_li_ordered and lv in old_to_phys:
                seen_li_ordered.add(lv)
                ordered_live_ins.append((old_to_phys[lv], vreg_map[lv]))
        next_id = _renumber_mbb_local_vregs(
            mf.blocks[bb_idx], mf, skip_in_body, fixed_vregs, next_id, vreg_map, new_classes
        )

    if vreg_map:
        for mbb in mf.blocks:
            for mi in mbb.instrs:
                for d in mi.defs:
                    if d.kind == "vreg" and d.vreg in vreg_map:
                        d.vreg = vreg_map[d.vreg]
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in vreg_map:
                        u.vreg = vreg_map[u.vreg]
        if ordered_live_ins:
            mf.live_ins = ordered_live_ins
            if mf.blocks:
                entry = mf.blocks[0]
                entry.liveins = [phys for phys, _ in ordered_live_ins]
                # Rebuild entry COPY $phys prefix in reverse order of Function Live Ins (MF.addLiveIn prepend)
                non_copy = [mi for mi in entry.instrs if not _is_entry_phys_copy(mi)]
                from .mir_ir import MachineOperand
                copies = [
                    MachineInstr(
                        "COPY",
                        [MachineOperand("vreg", vreg=v, reg_class=new_classes.get(v, "gpregs"), is_def=True)],
                        [MachineOperand("physreg", text=phys)],
                    )
                    for phys, v in reversed(ordered_live_ins)
                ]
                entry.instrs = copies + non_copy
        else:
            mf.live_ins = [(phys, vreg_map.get(v, v)) for phys, v in mf.live_ins]
        mf.vreg_classes = new_classes
        mf.next_vreg = max(next_id, (max(fixed_vregs) + 1) if fixed_vregs else 0)
