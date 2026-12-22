"""Layer 6: Mali r54p3 Valhall MIR pass pipeline (ValhallDAGToDAGISel -> ValhallStaticInstrCount)."""
from __future__ import annotations

import re
from dataclasses import dataclass

_VREG_ID_RE = re.compile(r"%(\d+)(?:\.[a-z0-9_]+)?:")
from typing import Callable, Optional

from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_detect_dead_lanes,
    run_live_intervals,
    run_machine_scheduler,
    run_phi_elimination,
    run_post_machine_scheduler,
    run_process_implicit_defs,
    run_ra_greedy,
    run_register_coalescer,
    run_rename_independent_subregs,
    run_stack_slot_coloring,
    run_two_address_instruction_pass,
    run_unreachable_machine_block_elim,
    run_valhall_break_live_range,
    run_valhall_create_imm_sequence,
    run_valhall_expand_blend,
    run_valhall_finalize,
    run_valhall_instruction_patcher,
    run_valhall_unspiller,
    run_virt_reg_rewriter,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_dead_machine_instruction_elim,
    run_local_stack_slot_pass,
    run_optimize_phis,
    run_stack_coloring,
    run_finalize_isel,
    run_machine_block_placement,
    run_machine_cse,
    run_early_tail_duplicate,
    run_machine_licm_base,
    run_machine_sinking,
    run_mali_pre_regalloc,
    run_mali_remove_kill_flag,
    run_peephole_optimizer,
    run_valhall_allocate_fau,
    run_valhall_const_cse,
    run_valhall_global_const_prop,
    run_valhall_machine_optimize_node,
    run_valhall_optimize_reg_sequence,
    run_valhall_peephole_optimizer,
    run_valhall_process_implicit_defs,
    run_valhall_propagate_input_modifiers,
    run_valhall_propagate_output_modifiers,
    run_valhall_small_constant_propagation,
    run_valhall_tex_combine,
    run_valhall_truncate_immediates,
    run_valhall_update_mode,
)

MIRPassFn = Callable[[str], tuple[str, bool]]


def _noop_mir_pass(mir_text: str) -> tuple[str, bool]:
    return mir_text, False


def _isel_entry(text: str) -> tuple[str, bool]:
    """Run ValhallDAGToDAGISel if given LLVM-IR, or pass through existing MIR text."""
    stripped = text.lstrip()
    if stripped.startswith("# Machine code for function"):
        return text, False
    return run_valhall_dag_to_dag_isel(text)


# Canonical r54p3 Valhall MIR pass order matching libGLES_mali.so & ddk_google_r54p3_compiler
DEFAULT_VALHALL_MIR_PASS_ORDER: tuple[str, ...] = (
    "ValhallDAGToDAGISel",
    "FinalizeISel",
    "ValhallPilotOffset",
    "ValhallQuadDivergentTex",
    "MachineBlockPlacement",
    "TailDuplicateBase",
    "TailDuplicateBase",
    "OptimizePHIs",
    "StackColoring",
    "LocalStackSlotPass",
    "DeadMachineInstructionElim",
    "MaliVRegLiveOverLoops",
    "MachineLICMBase",
    "ValhallTruncateImmediates",
    "MachineCSE",
    "PeepholeOptimizer",
    "DeadMachineInstructionElim",
    "MaliRemoveKillFlag",
    "ValhallTexCombine",
    "ValhallMachineOptimizeNode",
    "MachineSinking",
    "ValhallAllocateFAU",
    "ValhallConstCSE",
    "ValhallOptimizeRegSequence",
    "ValhallPropagateOutputModifiers",
    "ValhallPropagateInputModifiers",
    "ValhallPeepholeOptimizer",
    "MaliPreRegAlloc",
    "ValhallUpdateMode",
    "DeadMachineInstructionElim",
    "ValhallSmallConstantPropagation",
    "ValhallGlobalConstProp",
    "ValhallProcessImplicitDefs",
    "ValhallConstCSE",
    "DeadMachineInstructionElim",
    "ValhallExpandBlend",
    "ValhallBreakLiveRange",
    "ValhallCreateImmSequence",
    "DetectDeadLanes",
    "ProcessImplicitDefs",
    "UnreachableMachineBlockElim",
    "PHIElimination",
    "TwoAddressInstructionPass",
    "LiveIntervals",
    "RegisterCoalescer",
    "RenameIndependentSubregs",
    "MachineScheduler",
    "RAGreedy",
    "VirtRegRewriter",
    "StackSlotColoring",
    "ValhallUnspiller",
    "ValhallSIMDStateSaveRestore",
    "PostRAMachineSinking",
    "ValhallPostRALICM",
    "ShrinkWrap",
    "PEI",
    "ValhallSpillVectorizer",
    "TailDuplicateBase",
    "TailDuplicateBase",
    "MachineCopyPropagation",
    "ExpandPostRA",
    "ValhallInstructionPatcher",
    "ValhallPostRAOptimizeNode",
    "BranchFolderPass",
    "ValhallSingleBackEdge",
    "ValhallConvergence",
    "ValhallLegalizeEmptyBlocks",
    "ValhallPreAntiDepSched",
    "PostMachineScheduler",
    "ValhallSpillVectorizer",
    "MaliFIElimination",
    "ValhallExpandViewportTransform",
    "ValhallLegalizeEmptyBlocks",
    "ValhallFixedWaits",
    "ValhallClauseDepAnalysis",
    "ValhallFinalize",
    "ValhallStaticInstrCount",
)

VALHALL_MIR_PASS_REGISTRY: dict[str, MIRPassFn] = {
    name: _noop_mir_pass for name in DEFAULT_VALHALL_MIR_PASS_ORDER
}
VALHALL_MIR_PASS_REGISTRY.update(
    {
        "ValhallDAGToDAGISel": _isel_entry,
        "FinalizeISel": run_finalize_isel,
        "MachineBlockPlacement": run_machine_block_placement,
        "OptimizePHIs": run_optimize_phis,
        "StackColoring": run_stack_coloring,
        "LocalStackSlotPass": run_local_stack_slot_pass,
        "DeadMachineInstructionElim": run_dead_machine_instruction_elim,
        "MachineLICMBase": run_machine_licm_base,
        "ValhallTruncateImmediates": run_valhall_truncate_immediates,
        "MachineCSE": run_machine_cse,
        "PeepholeOptimizer": run_peephole_optimizer,
        "MaliRemoveKillFlag": run_mali_remove_kill_flag,
        "ValhallTexCombine": lambda mir: run_valhall_tex_combine(mir, bundled=False),
        "ValhallMachineOptimizeNode": run_valhall_machine_optimize_node,
        "MachineSinking": run_machine_sinking,
        "ValhallAllocateFAU": lambda mir: run_valhall_allocate_fau(mir, bundled=False),
        "ValhallConstCSE": run_valhall_const_cse,
        "ValhallOptimizeRegSequence": run_valhall_optimize_reg_sequence,
        "ValhallPropagateOutputModifiers": run_valhall_propagate_output_modifiers,
        "ValhallPropagateInputModifiers": run_valhall_propagate_input_modifiers,
        "ValhallPeepholeOptimizer": run_valhall_peephole_optimizer,
        "MaliPreRegAlloc": run_mali_pre_regalloc,
        "ValhallUpdateMode": run_valhall_update_mode,
        "ValhallSmallConstantPropagation": lambda mir: run_valhall_small_constant_propagation(mir, bundled=False),
        "ValhallGlobalConstProp": run_valhall_global_const_prop,
        "ValhallProcessImplicitDefs": run_valhall_process_implicit_defs,
        "ValhallExpandBlend": run_valhall_expand_blend,
        "ValhallBreakLiveRange": run_valhall_break_live_range,
        "ValhallCreateImmSequence": run_valhall_create_imm_sequence,
        "DetectDeadLanes": run_detect_dead_lanes,
        "ProcessImplicitDefs": run_process_implicit_defs,
        "UnreachableMachineBlockElim": run_unreachable_machine_block_elim,
        "PHIElimination": run_phi_elimination,
        "TwoAddressInstructionPass": run_two_address_instruction_pass,
        "LiveIntervals": run_live_intervals,
        "RegisterCoalescer": run_register_coalescer,
        "RenameIndependentSubregs": run_rename_independent_subregs,
        "MachineScheduler": run_machine_scheduler,
        "RAGreedy": run_ra_greedy,
        "VirtRegRewriter": run_virt_reg_rewriter,
        "StackSlotColoring": run_stack_slot_coloring,
        "ValhallUnspiller": run_valhall_unspiller,
        "ValhallInstructionPatcher": run_valhall_instruction_patcher,
        "PostMachineScheduler": run_post_machine_scheduler,
        "ValhallFinalize": lambda mir: run_valhall_finalize(mir, bundled=False),
    }
)


@dataclass
class MIRSnapshot:
    pass_name: str
    occurrence: int
    mir_text: str
    changed: bool


def run_mir_pipeline(
    mir_text: str,
    *,
    pass_sequence: Optional[list[str]] = None,
    stop_at: Optional[str] = None,
) -> tuple[str, list[MIRSnapshot]]:
    """Run the Layer 6 Valhall MIR pass sequence and capture per-pass snapshots."""
    seq = list(pass_sequence) if pass_sequence is not None else list(DEFAULT_VALHALL_MIR_PASS_ORDER)
    cur = mir_text
    snapshots: list[MIRSnapshot] = []
    occ_counts: dict[str, int] = {}
    vreg_hwm = -1
    pre_35_mir: Optional[str] = None
    pre_35_vreg_hwm: int = -1

    stop_name: Optional[str] = None
    stop_occ: Optional[int] = None
    if stop_at:
        if ":" in stop_at:
            parts = stop_at.rsplit(":", 1)
            stop_name = parts[0]
            try:
                stop_occ = int(parts[1])
            except ValueError:
                stop_name = stop_at
        else:
            stop_name = stop_at

    # Detect whether callers passed an unbundled pass sequence (new oracle / default)
    # vs a legacy truncated sequence (e.g. ["ValhallTexCombine"] in older unit tests).
    has_finalize_isel = "FinalizeISel" in seq
    has_machine_sinking = "MachineSinking" in seq
    has_mali_pre_ra = "MaliPreRegAlloc" in seq
    has_post_sched = "PostMachineScheduler" in seq

    for pname in seq:
        occ = occ_counts.get(pname, 0) + 1
        occ_counts[pname] = occ
        fn = VALHALL_MIR_PASS_REGISTRY.get(pname, _noop_mir_pass)
        if pname == "ValhallTexCombine" and not has_finalize_isel:
            has_post_fau = any(
                p in seq
                for p in (
                    "ValhallOptimizeRegSequence",
                    "ValhallPropagateOutputModifiers",
                    "ValhallGlobalConstProp",
                    "ValhallExpandBlend",
                    "ValhallUnspiller",
                )
            )
            if has_post_fau:
                is_compute = "ValhallConstCSE" not in seq
            else:
                is_compute = "C_EOS" in cur and not any(
                    m in cur for m in ("BLEND_FRAG", "ATEST", "LD_VAR", "STORE_VAR")
                )
            cur, changed = run_valhall_tex_combine(cur, is_compute=is_compute, bundled=True)
        elif pname == "ValhallAllocateFAU" and not has_machine_sinking:
            cur, changed = run_valhall_allocate_fau(cur, bundled=True)
        elif pname == "ValhallSmallConstantPropagation" and not has_mali_pre_ra:
            cur, changed = run_valhall_small_constant_propagation(cur, bundled=True)
        elif pname == "ValhallFinalize" and not has_post_sched:
            cur, changed = run_valhall_finalize(cur, bundled=True)
        elif pname == "TailDuplicateBase" and occ <= 2:
            cur, changed = run_early_tail_duplicate(cur)
        elif pname == "DetectDeadLanes":
            pre_35_mir = cur
            pre_35_vreg_hwm = vreg_hwm
            cur, changed = fn(cur)
        elif pname == "PHIElimination":
            cur, changed = run_phi_elimination(cur, min_next_vreg=vreg_hwm + 1)
        elif pname == "RAGreedy":
            ra_min_next = (pre_35_vreg_hwm + 1) if pre_35_mir is not None else (vreg_hwm + 1)
            cur, changed = run_ra_greedy(cur, pre_35_mir=pre_35_mir, min_next_vreg=ra_min_next)
        else:
            cur, changed = fn(cur)
        for m_v in _VREG_ID_RE.finditer(cur):
            vid = int(m_v.group(1))
            if vid > vreg_hwm:
                vreg_hwm = vid
        snapshots.append(MIRSnapshot(pass_name=pname, occurrence=occ, mir_text=cur, changed=changed))
        if stop_name == pname and (stop_occ is None or stop_occ == occ):
            break

    return cur, snapshots
