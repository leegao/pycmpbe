"""High-level LLVM 15 MIR pass runners backed by libpyllvm15.so."""

from __future__ import annotations

import ctypes
import re
from dataclasses import dataclass

from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineFunction
from mali_r54p3_cmpbe.pyllvm.ffi import (
    C_PyLLVMLiveInfoResult,
    C_PyLLVMMIRResult,
    C_PyLLVMSchedResult,
    PYLLVM_OK,
    PYLLVM_PASS_DETECT_DEAD_LANES,
    PYLLVM_PASS_PHI_ELIMINATION,
    PYLLVM_PASS_PROCESS_IMPLICIT_DEFS,
    PYLLVM_PASS_DEAD_MI_ELIM,
    PYLLVM_PASS_EARLY_TAIL_DUPLICATE,
    PYLLVM_PASS_LOCAL_STACK_SLOT,
    PYLLVM_PASS_MACHINE_BLOCK_PLACEMENT,
    PYLLVM_PASS_MACHINE_CSE,
    PYLLVM_PASS_MACHINE_LICM,
    PYLLVM_PASS_MACHINE_SINKING,
    PYLLVM_PASS_OPTIMIZE_PHIS,
    PYLLVM_PASS_PEEPHOLE_OPT,
    PYLLVM_PASS_BRANCH_FOLDER,
    PYLLVM_PASS_POST_RA_TAIL_DUPLICATE,
    PYLLVM_PASS_VALHALL_INSTRUCTION_PATCHER,
    PYLLVM_PASS_VALHALL_SPILL_VECTORIZER,
    PYLLVM_PASS_VALHALL_LEGALIZE_EMPTY_BLOCKS,
    PYLLVM_PASS_VALHALL_PRE_ANTIDEP_SCHED,
    PYLLVM_PASS_VALHALL_CONVERGENCE,
    PYLLVM_PASS_MALI_FI_ELIMINATION,
    PYLLVM_PASS_VALHALL_FINALIZE,
    PYLLVM_PASS_VALHALL_POSTRA_OPTIMIZE_NODE,
    PYLLVM_PASS_VALHALL_SINGLE_BACK_EDGE,
    PYLLVM_PASS_VALHALL_EXPAND_VIEWPORT_TRANSFORM,
    PYLLVM_PASS_VALHALL_FIXED_WAITS,
    PYLLVM_PASS_VALHALL_STATIC_INSTR_COUNT,
    PYLLVM_PASS_EXPAND_POST_RA,
    PYLLVM_PASS_MACHINE_COPY_PROPAGATION,
    PYLLVM_PASS_PEI,
    PYLLVM_PASS_POST_MACHINE_SCHEDULER,
    PYLLVM_PASS_POST_RA_MACHINE_SINKING,
    PYLLVM_PASS_SHRINK_WRAP,
    PYLLVM_PASS_STACK_COLORING,
    PYLLVM_PASS_TWO_ADDRESS_INSTRUCTION,
    PYLLVM_PASS_UNREACHABLE_MBB_ELIM,
    PyLLVMError,
    _consume_err,
    load_lib,
)
from mali_r54p3_cmpbe.pyllvm.mir_adapter import (
    apply_sched_result,
    decode_machine_function,
    encode_machine_function,
)


@dataclass
class VRegLiveInfo:
    mir_vreg_id: int
    num_segments: int
    num_subranges: int
    combined_lane_mask: int
    start_slot: int
    end_slot: int


@dataclass
class LiveIntervalsReport:
    vregs: dict[int, VRegLiveInfo]
    block_max_gp16_pressure: list[int]


@dataclass
class MachineSchedulerReport:
    changed: bool
    block_max_gp16_pressure: list[int]


def roundtrip_mir_llvm15(mf: MachineFunction, *, verify: bool = False) -> bool:
    """Build a real llvm::MachineFunction from ``mf`` and export its order unchanged."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMSchedResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_roundtrip_mir(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        changed, _ = apply_sched_result(mf, encoded, res, update_flags=False)
        return not changed
    finally:
        lib.pyllvm_free_sched_result(ctypes.byref(res))


def export_roundtrip_mir_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Full ABI v2 structural round-trip: import into LLVM 15 MF and export back."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_export_roundtrip_mir(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_live_intervals_llvm15(
    mf: MachineFunction, *, rp_limit: int = 128
) -> LiveIntervalsReport:
    """Run upstream LLVM 15 SlotIndexes + LiveIntervals + RegPressureTracker on ``mf``."""
    lib = load_lib()
    encoded = encode_machine_function(mf, rp_limit=rp_limit)
    res = C_PyLLVMLiveInfoResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_live_intervals(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))

        vregs: dict[int, VRegLiveInfo] = {}
        for i in range(res.num_vregs):
            v = res.vregs[i]
            vregs[int(v.mir_vreg_id)] = VRegLiveInfo(
                mir_vreg_id=int(v.mir_vreg_id),
                num_segments=int(v.num_segments),
                num_subranges=int(v.num_subranges),
                combined_lane_mask=int(v.combined_lane_mask),
                start_slot=int(v.start_slot),
                end_slot=int(v.end_slot),
            )
        block_rp = [int(res.block_max_gp16_pressure[i]) for i in range(res.num_blocks)]
        return LiveIntervalsReport(vregs=vregs, block_max_gp16_pressure=block_rp)
    finally:
        lib.pyllvm_free_live_result(ctypes.byref(res))


def run_machine_scheduler_llvm15(
    mf: MachineFunction,
    *,
    rp_limit: int = 0,
    enable_tex_sched: bool = False,
    enable_tex_early: bool = False,
) -> MachineSchedulerReport:
    """Run upstream LLVM 15 ScheduleDAGMILive + ValhallPreRASchedulingStrategy on ``mf``.

    ``rp_limit=0`` (default) selects dynamic per-region GP16 pressure limits
    (64 for regions with max GP16 pressure < 124, else 128).
    """
    lib = load_lib()
    encoded = encode_machine_function(
        mf,
        rp_limit=rp_limit,
        enable_tex_sched=enable_tex_sched,
        enable_tex_early=enable_tex_early,
    )
    res = C_PyLLVMSchedResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_machine_scheduler(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        changed, block_rp = apply_sched_result(mf, encoded, res, update_flags=True)
        return MachineSchedulerReport(changed=changed, block_max_gp16_pressure=block_rp)
    finally:
        lib.pyllvm_free_sched_result(ctypes.byref(res))


def run_register_coalescer_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 Simple Register Coalescing on ``mf`` and return mutated MF."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_register_coalescer(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_rename_independent_subregs_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 RenameIndependentSubregs on ``mf`` and return mutated MF."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_rename_independent_subregs(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def _livein_sort_key(entry: str) -> tuple[str, int, str]:
    name = entry.split(":", 1)[0].lstrip("$")
    i = 0
    while i < len(name) and not name[i].isdigit():
        i += 1
    pfx = name[:i]
    num = int(name[i:]) if i < len(name) and name[i:].isdigit() else -1
    return (pfx, num, name)


def _normalize_ra_snapshot_mf(mf_ra: MachineFunction) -> None:
    props = [p.strip() for p in mf_ra.properties.split(",") if p.strip()]
    props = [p for p in props if p not in ("IsSSA", "NoVRegs")]
    if "NoPHIs" not in props:
        props.insert(0, "NoPHIs")
    if "TracksLiveness" not in props:
        props.append("TracksLiveness")
    if "TiedOpsRewritten" not in props:
        props.append("TiedOpsRewritten")
    if "TracksDebugUserValues" not in props:
        props.append("TracksDebugUserValues")
    mf_ra.properties = ", ".join(props)


def _normalize_post_ssc_mf(mf_out: MachineFunction, *, sort_liveins: bool = False) -> None:
    if sort_liveins:
        for bb in mf_out.blocks:
            if bb.liveins:
                bb.liveins = sorted(bb.liveins, key=_livein_sort_key)
    props = [p.strip() for p in mf_out.properties.split(",") if p.strip()]
    props = [p for p in props if p != "IsSSA"]
    if "NoPHIs" not in props:
        props.insert(0, "NoPHIs")
    if "NoVRegs" not in props:
        if "TracksLiveness" in props:
            props.insert(props.index("TracksLiveness") + 1, "NoVRegs")
        else:
            props.append("NoVRegs")
    if "TiedOpsRewritten" not in props:
        props.append("TiedOpsRewritten")
    if "TracksDebugUserValues" not in props:
        props.append("TracksDebugUserValues")
    mf_out.properties = ", ".join(props)
    if mf_out.live_ins:
        mf_out.live_ins = [
            (li[0], None) if isinstance(li, tuple) else re.sub(r"\s+in\s+%\d+$", "", li)
            for li in mf_out.live_ins
        ]


def run_regalloc_llvm15(
    mf: MachineFunction,
    *,
    verify: bool = False,
    rp_limit: int = 128,
    return_ra_snapshot: bool = False,
    return_vr_snapshot: bool = False,
):
    """Run upstream LLVM 15 RAGreedy + VirtRegRewriter + StackSlotColoring on ``mf``.

    When ``return_vr_snapshot`` is True, returns ``(mf_after_ra, mf_after_vr, mf_after_ssc)``.
    When ``return_ra_snapshot`` is True (and ``return_vr_snapshot`` is False), returns ``(mf_after_ra, mf_after_ssc)``.
    """
    lib = load_lib()
    encoded = encode_machine_function(mf, rp_limit=rp_limit, verify=verify)
    ra_res = C_PyLLVMMIRResult()
    vr_res = C_PyLLVMMIRResult()
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        if return_vr_snapshot:
            rc = lib.pyllvm_run_regalloc_with_snapshots(
                ctypes.byref(encoded.c_func),
                ctypes.byref(ra_res),
                ctypes.byref(vr_res),
                ctypes.byref(res),
                ctypes.byref(err),
            )
        elif return_ra_snapshot:
            rc = lib.pyllvm_run_regalloc_with_ra_snapshot(
                ctypes.byref(encoded.c_func),
                ctypes.byref(ra_res),
                ctypes.byref(res),
                ctypes.byref(err),
            )
        else:
            rc = lib.pyllvm_run_regalloc(
                ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
            )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        mf_out = decode_machine_function(mf, encoded, res)
        _normalize_post_ssc_mf(mf_out, sort_liveins=True)
        if return_vr_snapshot:
            mf_ra = decode_machine_function(mf, encoded, ra_res)
            _normalize_ra_snapshot_mf(mf_ra)
            mf_vr = decode_machine_function(mf, encoded, vr_res)
            _normalize_post_ssc_mf(mf_vr, sort_liveins=True)
            return mf_ra, mf_vr, mf_out
        if return_ra_snapshot:
            mf_ra = decode_machine_function(mf, encoded, ra_res)
            _normalize_ra_snapshot_mf(mf_ra)
            return mf_ra, mf_out
        return mf_out
    finally:
        if return_vr_snapshot or return_ra_snapshot:
            lib.pyllvm_free_mir_result(ctypes.byref(ra_res))
        if return_vr_snapshot:
            lib.pyllvm_free_mir_result(ctypes.byref(vr_res))
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def _run_codegen_pass_llvm15(
    mf: MachineFunction,
    pass_id: int,
    *,
    verify: bool = False,
    sort_liveins: bool = True,
    pei_stack_size: int = 0,
) -> MachineFunction:
    lib = load_lib()
    encoded = encode_machine_function(mf, rp_limit=128, verify=verify, pei_stack_size=pei_stack_size)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_codegen_pass(
            ctypes.byref(encoded.c_func),
            ctypes.c_uint32(pass_id),
            ctypes.byref(res),
            ctypes.byref(err),
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res, sort_liveins=sort_liveins)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_detect_dead_lanes_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 DetectDeadLanes pass on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_DETECT_DEAD_LANES, verify=verify)


def run_process_implicit_defs_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 ProcessImplicitDefs pass on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_PROCESS_IMPLICIT_DEFS, verify=verify)


def run_unreachable_mbb_elim_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 UnreachableMachineBlockElim pass on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_UNREACHABLE_MBB_ELIM, verify=verify)


def run_phi_elimination_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 PHIElimination pass on ``mf``."""
    mf_out = _run_codegen_pass_llvm15(mf, PYLLVM_PASS_PHI_ELIMINATION, verify=verify)
    props = [prop.strip() for prop in mf_out.properties.split(",") if prop.strip()]
    props = [prop for prop in props if prop != "IsSSA"]
    if "NoPHIs" not in props:
        props.insert(0, "NoPHIs")
    mf_out.properties = ", ".join(props)
    return mf_out


def run_two_address_instruction_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 TwoAddressInstructionPass on ``mf``."""
    mf_out = _run_codegen_pass_llvm15(mf, PYLLVM_PASS_TWO_ADDRESS_INSTRUCTION, verify=verify)
    props = [prop.strip() for prop in mf_out.properties.split(",") if prop.strip()]
    if "TiedOpsRewritten" not in props:
        props.append("TiedOpsRewritten")
    mf_out.properties = ", ".join(props)
    return mf_out


def run_optimize_phis_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 OptimizePHIs on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_OPTIMIZE_PHIS, verify=verify)


def run_stack_coloring_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 StackColoring on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_STACK_COLORING, verify=verify)


def run_local_stack_slot_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 LocalStackSlotAllocation on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_LOCAL_STACK_SLOT, verify=verify)


def run_dead_mi_elim_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 DeadMachineInstructionElim on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_DEAD_MI_ELIM, verify=verify)


def run_machine_licm_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 MachineLICM on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_MACHINE_LICM, verify=verify)


def run_machine_cse_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 MachineCSE on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_MACHINE_CSE, verify=verify)


def run_machine_sinking_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 MachineSinking on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_MACHINE_SINKING, verify=verify)


def run_peephole_opt_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 PeepholeOptimizer on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_PEEPHOLE_OPT, verify=verify)


def run_early_tail_duplicate_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 EarlyTailDuplicate on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_EARLY_TAIL_DUPLICATE, verify=verify)


def run_machine_block_placement_llvm15(mf: MachineFunction, *, verify: bool = False) -> MachineFunction:
    """Run upstream LLVM 15 MachineBlockPlacement on ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_MACHINE_BLOCK_PLACEMENT, verify=verify)


def run_post_machine_scheduler_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run native C++17 Valhall PostMachineScheduler on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_POST_MACHINE_SCHEDULER, verify=verify, sort_liveins=False
    )


def run_post_ra_machine_sinking_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 PostRAMachineSinking on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_POST_RA_MACHINE_SINKING, verify=verify)


def run_shrink_wrap_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 ShrinkWrap on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_SHRINK_WRAP, verify=verify)


def run_pei_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 PrologEpilogInserter (PEI) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_PEI, verify=verify)


def run_machine_copy_propagation_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 MachineCopyPropagation on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_MACHINE_COPY_PROPAGATION, verify=verify)


def run_expand_post_ra_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 ExpandPostRAPseudos on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_EXPAND_POST_RA, verify=verify)


def run_branch_folder_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 BranchFolderPass on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_BRANCH_FOLDER, verify=verify, sort_liveins=False)


def run_valhall_instruction_patcher_llvm15(
    mf: MachineFunction, *, verify: bool = False, pei_stack_size: int = 0
) -> MachineFunction:
    """Run C++ ValhallInstructionPatcher (0x1f009e0) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf,
        PYLLVM_PASS_VALHALL_INSTRUCTION_PATCHER,
        verify=verify,
        pei_stack_size=pei_stack_size,
    )


def run_post_ra_tail_duplicate_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 post-RA TailDuplicate on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_POST_RA_TAIL_DUPLICATE, verify=verify)


def run_valhall_spill_vectorizer_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallSpillVectorizer (0x1f448c0) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(mf, PYLLVM_PASS_VALHALL_SPILL_VECTORIZER, verify=verify, sort_liveins=False)


def run_valhall_legalize_empty_blocks_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallLegalizeEmptyBlocks (0x01f0a240) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_LEGALIZE_EMPTY_BLOCKS, verify=verify, sort_liveins=False
    )


def run_valhall_pre_antidep_sched_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallPreAntiDepSched (0x1f372f0) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_PRE_ANTIDEP_SCHED, verify=verify, sort_liveins=False
    )


def run_pipeline_35_to_46_llvm15(
    mf: MachineFunction,
    *,
    rp_limit: int = 0,
    verify: bool = False,
    return_ra_snapshot: bool = False,
    return_vr_snapshot: bool = False,
):
    """Run passes #35 (DetectDeadLanes) through #46 (StackSlotColoring) in a single
    LLVM 15 `legacy::PassManager` without per-pass FFI round-trips.

    Input `mf` must be SSA MIR (the state immediately before `DetectDeadLanes`).
    Returns the post-`StackSlotColoring` `MachineFunction` with physical registers,
    ``(mf_after_ra, mf_after_ssc)`` when ``return_ra_snapshot`` is True, or
    ``(mf_after_ra, mf_after_vr, mf_after_ssc)`` when ``return_vr_snapshot`` is True.
    """
    lib = load_lib()
    encoded = encode_machine_function(mf, rp_limit=rp_limit, verify=verify)
    ra_res = C_PyLLVMMIRResult()
    vr_res = C_PyLLVMMIRResult()
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        if return_vr_snapshot:
            rc = lib.pyllvm_run_pipeline_35_to_46_with_snapshots(
                ctypes.byref(encoded.c_func),
                ctypes.byref(ra_res),
                ctypes.byref(vr_res),
                ctypes.byref(res),
                ctypes.byref(err),
            )
        elif return_ra_snapshot:
            rc = lib.pyllvm_run_pipeline_35_to_46_with_ra_snapshot(
                ctypes.byref(encoded.c_func),
                ctypes.byref(ra_res),
                ctypes.byref(res),
                ctypes.byref(err),
            )
        else:
            rc = lib.pyllvm_run_pipeline_35_to_46(
                ctypes.byref(encoded.c_func),
                ctypes.byref(res),
                ctypes.byref(err),
            )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        mf_out = decode_machine_function(mf, encoded, res)
        _normalize_post_ssc_mf(mf_out, sort_liveins=False)
        if return_vr_snapshot:
            mf_ra = decode_machine_function(mf, encoded, ra_res)
            _normalize_ra_snapshot_mf(mf_ra)
            mf_vr = decode_machine_function(mf, encoded, vr_res)
            _normalize_post_ssc_mf(mf_vr, sort_liveins=False)
            return mf_ra, mf_vr, mf_out
        if return_ra_snapshot:
            mf_ra = decode_machine_function(mf, encoded, ra_res)
            _normalize_ra_snapshot_mf(mf_ra)
            return mf_ra, mf_out
        return mf_out
    finally:
        if return_vr_snapshot or return_ra_snapshot:
            lib.pyllvm_free_mir_result(ctypes.byref(ra_res))
        if return_vr_snapshot:
            lib.pyllvm_free_mir_result(ctypes.byref(vr_res))
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_regalloc_with_ra_snapshot_llvm15(
    mf: MachineFunction,
    *,
    rp_limit: int = 128,
    verify: bool = False,
) -> tuple[MachineFunction, MachineFunction]:
    """Run ValhallRAGreedy -> VirtRegRewriter -> StackSlotColoring, returning (mf_after_ra, mf_after_ssc)."""
    return run_regalloc_llvm15(mf, verify=verify, rp_limit=rp_limit, return_ra_snapshot=True)


def run_pipeline_35_to_46_with_ra_snapshot_llvm15(
    mf: MachineFunction,
    *,
    rp_limit: int = 0,
    verify: bool = False,
) -> tuple[MachineFunction, MachineFunction]:
    """Run fused Pipeline #35..#46, returning (mf_after_ra, mf_after_ssc)."""
    return run_pipeline_35_to_46_llvm15(mf, rp_limit=rp_limit, verify=verify, return_ra_snapshot=True)


def run_valhall_convergence_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run native C++17 ValhallConvergence (ReversePostOrderBlocks, 0x240fac0)."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_CONVERGENCE, verify=verify, sort_liveins=False
    )


def run_mali_fi_elimination_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run native C++17 MaliFIElimination via libpyllvm15.so."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_MALI_FI_ELIMINATION, verify=verify, sort_liveins=False
    )


def run_valhall_postra_optimize_node_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallPostRAOptimizeNode (0x01f35480) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_POSTRA_OPTIMIZE_NODE, verify=verify, sort_liveins=False
    )


def run_valhall_finalize_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run native C++17 ValhallFinalize (0x1e6bc10) via libpyllvm15.so."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_FINALIZE, verify=verify, sort_liveins=False
    )


def run_valhall_single_back_edge_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallSingleBackEdge (0x01f3fff0) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_SINGLE_BACK_EDGE, verify=verify, sort_liveins=False
    )


def run_valhall_expand_viewport_transform_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallExpandViewportTransform (0x01e66970) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf,
        PYLLVM_PASS_VALHALL_EXPAND_VIEWPORT_TRANSFORM,
        verify=verify,
        sort_liveins=False,
    )


def run_valhall_fixed_waits_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallFixedWaits (0x01fcfbf0, analysis) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_FIXED_WAITS, verify=verify, sort_liveins=False
    )


def run_valhall_static_instr_count_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run C++ ValhallStaticInstrCount (0x01f4e550, analysis) on post-RA ``mf``."""
    return _run_codegen_pass_llvm15(
        mf, PYLLVM_PASS_VALHALL_STATIC_INSTR_COUNT, verify=verify, sort_liveins=False
    )


_NEWPM_BLK_HDR_RE = re.compile(r"^(\d+):(\s*;\s*preds\s*=\s*)(.+)$")
_NEWPM_UNCOND_BR_RE = re.compile(r"^\s*br\s+label\s+%(\d+)\s*$")


def _parse_llvm_blocks_for_preds(ir_text: str):
    lines = ir_text.splitlines()
    blks = []
    cur = None
    for idx, line in enumerate(lines):
        m = _NEWPM_BLK_HDR_RE.match(line)
        if m:
            if cur is not None:
                blks.append(cur)
            cur = [
                idx,
                m.group(1),
                m.group(2),
                [p.strip().lstrip("%") for p in m.group(3).split(",")],
                [],
            ]
        elif cur is not None:
            s = line.strip()
            if s == "}":
                blks.append(cur)
                cur = None
            elif s:
                cur[4].append(s)
    if cur is not None:
        blks.append(cur)
    return lines, blks


def _trivial_uncond_br_dest(blk) -> str | None:
    if len(blk[3]) == 1 and len(blk[4]) == 1:
        mb = _NEWPM_UNCOND_BR_RE.match(blk[4][0])
        if mb:
            return mb.group(1)
    return None


def _preserve_newpm_preds_order(before_ir: str, after_ir: str, align_new_phis: bool = False) -> str:
    """Restore LLVM BasicBlock predecessor comment order after parseAssemblyString.

    `parseAssemblyString` in libpyllvm15.so rebuilds each BasicBlock's use-list
    by prepending branch operands in textual order, which reverses `; preds =`
    comments relative to Mali's in-memory Module. When the CFG is preserved
    (or only critical edges were split by GVN), map each original block's
    predecessor order forward, prepending any newly created split-edge block
    (matching LLVM's SplitCriticalEdge `addUse` prepend semantics).
    """
    b_lines, b_blks = _parse_llvm_blocks_for_preds(before_ir)
    a_lines, a_blks = _parse_llvm_blocks_for_preds(after_ir)
    if not b_blks or not a_blks:
        return after_ir

    split_edge_map: dict[tuple[str, str], str] = {}
    orig_a_blks = []
    bi = 0
    ai = 0
    while ai < len(a_blks) and bi < len(b_blks):
        rem_a = len(a_blks) - ai
        rem_b = len(b_blks) - bi
        dest_a = _trivial_uncond_br_dest(a_blks[ai])
        dest_b = _trivial_uncond_br_dest(b_blks[bi])
        if rem_a > rem_b and dest_a is not None and dest_b is None:
            split_edge_map[(a_blks[ai][3][0], dest_a)] = a_blks[ai][1]
            ai += 1
            continue
        orig_a_blks.append(a_blks[ai])
        ai += 1
        bi += 1
    while ai < len(a_blks):
        dest_a = _trivial_uncond_br_dest(a_blks[ai])
        if dest_a is not None:
            split_edge_map[(a_blks[ai][3][0], dest_a)] = a_blks[ai][1]
        else:
            orig_a_blks.append(a_blks[ai])
        ai += 1

    if len(b_blks) != len(orig_a_blks):
        return after_ir

    old_to_new = {"0": "0"}
    for (_, bl, _, _, _), (_, al, _, _, _) in zip(b_blks, orig_a_blks):
        old_to_new[bl] = al

    changed = False
    for (b_idx, _, _, b_preds, _), (a_idx, a_lbl, sep, a_preds, _) in zip(b_blks, orig_a_blks):
        prepended = []
        rest = []
        for p in b_preds:
            np = old_to_new.get(p, p)
            if (np, a_lbl) in split_edge_map:
                prepended.append(split_edge_map[(np, a_lbl)])
            else:
                rest.append(np)
        mapped = prepended + rest
        if len(mapped) == len(a_preds) and sorted(mapped) == sorted(a_preds):
            if mapped != a_preds:
                a_lines[a_idx] = f"{a_lbl}:{sep}" + ", ".join(f"%{p}" for p in mapped)
                changed = True
            # Align newly created (or LLParser-reordered) PHIs to `mapped` order when
            # all pre-existing PHIs in `before_ir` already used `mapped` order, or for
            # newly inserted leading PHIs (from C++ fold_select_to_phi).
            b_phi_cnt = 0
            b_all_mapped = True
            for _bln in b_lines[b_idx + 1:]:
                _bs = _bln.strip()
                if not _bs:
                    continue
                if "= phi " not in _bs:
                    break
                b_phi_cnt += 1
                _b_br = _bs.find("[", _bs.find("= phi "))
                if _b_br != -1:
                    _bp = [old_to_new.get(pb, pb) for _, pb in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _bs[_b_br:])]
                    if _bp != mapped:
                        b_all_mapped = False
            a_phi_idxs = []
            for _ai in range(a_idx + 1, len(a_lines)):
                _as = a_lines[_ai].strip()
                if not _as:
                    continue
                if "= phi " in _as:
                    a_phi_idxs.append(_ai)
                else:
                    break
            target_phis = (a_phi_idxs if (b_phi_cnt == 0 or (len(a_phi_idxs) > b_phi_cnt and mapped and mapped[0].isdigit() and mapped[-1].isdigit() and a_lbl.isdigit() and int(mapped[0]) > int(a_lbl) and int(mapped[-1]) < int(a_lbl))) else []) if align_new_phis else []
            for _ai in target_phis:
                _ln = a_lines[_ai]
                _eq_phi = _ln.find("= phi ")
                _br_pos = _ln.find("[", _eq_phi)
                if _br_pos == -1:
                    continue
                _pairs = re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\d+)\s*\]", _ln[_br_pos:])
                _pblks = [pb for _, pb in _pairs]
                if _pblks != mapped and sorted(_pblks) == sorted(mapped):
                    _val_by_p = {pb: pv.strip() for pv, pb in _pairs}
                    _new_tail = ", ".join(f"[ {_val_by_p[p]}, %{p} ]" for p in mapped)
                    a_lines[_ai] = _ln[:_br_pos] + _new_tail
                    changed = True
    if not changed:
        return after_ir
    return "\n".join(a_lines) + ("\n" if after_ir.endswith("\n") else "")


def run_newpm_pass_llvm15(ir_text: str, pass_id: int, loop_index: int = -1) -> tuple[str, bool]:
    """Run an LLVM 15.0.6 NewPM IR pass via libpyllvm15.so (`newpm_runner.cpp`).

    Accepts either a full LLVM module or a standalone `define ... { ... }`
    function dump, handles Mali's `malinnan` FMF flag and metadata IDs
    losslessly, and returns `(updated_ir_text, changed)`.
    """
    lib = load_lib()
    out_ptr = ctypes.c_void_p(0)
    changed = ctypes.c_uint32(0)
    err = ctypes.c_void_p(0)
    rc = lib.pyllvm_run_newpm_loop_pass(
        ir_text.encode("utf-8"),
        ctypes.c_uint32(pass_id),
        ctypes.c_int32(loop_index),
        ctypes.byref(out_ptr),
        ctypes.byref(changed),
        ctypes.byref(err),
    )
    if rc != PYLLVM_OK:
        raise PyLLVMError(rc, _consume_err(lib, err))
    try:
        out_str = ctypes.cast(out_ptr, ctypes.c_char_p).value.decode("utf-8")
    finally:
        if out_ptr.value:
            lib.pyllvm_free_string(out_ptr)
    from .ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_MID, PYLLVM_NEWPM_MALI_IC_POST_PILOT, PYLLVM_NEWPM_MALI_IC_PRE
    out_str = _preserve_newpm_preds_order(
        ir_text,
        out_str,
        align_new_phis=pass_id in (PYLLVM_NEWPM_MALI_IC_PRE, PYLLVM_NEWPM_MALI_IC_MID, PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_POST_PILOT),
    )
    return out_str, bool(changed.value)


def run_newpm_pass(ir_text: str, pass_id: int, loop_index: int = -1) -> str:
    """Run a NewPM pass via libpyllvm15.so and return the transformed IR text."""
    return run_newpm_pass_llvm15(ir_text, pass_id, loop_index=loop_index)[0]


def run_newpm_find_best_block_fragment(ir_text: str) -> str:
    """Run MaliFindBestBlockFragment via libpyllvm15.so and return the transformed IR text."""
    from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT)[0]
