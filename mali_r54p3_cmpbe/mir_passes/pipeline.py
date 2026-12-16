"""Layer 6: Mali r54p3 Valhall MIR pass pipeline (ValhallDAGToDAGISel -> ValhallFinalize)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_valhall_break_live_range,
    run_valhall_create_imm_sequence,
    run_valhall_expand_blend,
    run_valhall_finalize,
    run_valhall_instruction_patcher,
    run_valhall_unspiller,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_allocate_fau,
    run_valhall_const_cse,
    run_valhall_global_const_prop,
    run_valhall_machine_optimize_node,
    run_valhall_optimize_reg_sequence,
    run_valhall_peephole_optimizer,
    run_valhall_propagate_input_modifiers,
    run_valhall_propagate_output_modifiers,
    run_valhall_small_constant_propagation,
    run_valhall_tex_combine,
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


# Canonical r54p3 Valhall MIR pass order matching libGLES_mali.so
DEFAULT_VALHALL_MIR_PASS_ORDER: tuple[str, ...] = (
    "ValhallDAGToDAGISel",
    "ValhallTexCombine",
    "ValhallMachineOptimizeNode",
    "ValhallAllocateFAU",
    "ValhallConstCSE",
    "ValhallOptimizeRegSequence",
    "ValhallPropagateOutputModifiers",
    "ValhallPropagateInputModifiers",
    "ValhallPeepholeOptimizer",
    "ValhallSmallConstantPropagation",
    "ValhallGlobalConstProp",
    "ValhallConstCSE",
    "ValhallExpandBlend",
    "ValhallBreakLiveRange",
    "ValhallCreateImmSequence",
    "ValhallUnspiller",
    "ValhallSIMDStateSaveRestore",
    "ValhallPostRALICM",
    "ValhallInstructionPatcher",
    "ValhallPostRAOptimizeNode",
    "ValhallConvergence",
    "ValhallExpandViewportTransform",
    "ValhallFinalize",
)

VALHALL_MIR_PASS_REGISTRY: dict[str, MIRPassFn] = {
    name: _noop_mir_pass for name in DEFAULT_VALHALL_MIR_PASS_ORDER
}
VALHALL_MIR_PASS_REGISTRY.update(
    {
        "ValhallDAGToDAGISel": _isel_entry,
        "ValhallTexCombine": run_valhall_tex_combine,
        "ValhallMachineOptimizeNode": run_valhall_machine_optimize_node,
        "ValhallAllocateFAU": run_valhall_allocate_fau,
        "ValhallConstCSE": run_valhall_const_cse,
        "ValhallOptimizeRegSequence": run_valhall_optimize_reg_sequence,
        "ValhallPropagateOutputModifiers": run_valhall_propagate_output_modifiers,
        "ValhallPropagateInputModifiers": run_valhall_propagate_input_modifiers,
        "ValhallPeepholeOptimizer": run_valhall_peephole_optimizer,
        "ValhallSmallConstantPropagation": run_valhall_small_constant_propagation,
        "ValhallGlobalConstProp": run_valhall_global_const_prop,
        "ValhallExpandBlend": run_valhall_expand_blend,
        "ValhallBreakLiveRange": run_valhall_break_live_range,
        "ValhallCreateImmSequence": run_valhall_create_imm_sequence,
        "ValhallUnspiller": run_valhall_unspiller,
        "ValhallInstructionPatcher": run_valhall_instruction_patcher,
        "ValhallFinalize": run_valhall_finalize,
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

    for pname in seq:
        occ = occ_counts.get(pname, 0) + 1
        occ_counts[pname] = occ
        fn = VALHALL_MIR_PASS_REGISTRY.get(pname, _noop_mir_pass)
        if pname == "ValhallTexCombine" and pass_sequence is not None:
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
            cur, changed = run_valhall_tex_combine(cur, is_compute=is_compute)
        else:
            cur, changed = fn(cur)
        snapshots.append(MIRSnapshot(pass_name=pname, occurrence=occ, mir_text=cur, changed=changed))
        if stop_at and stop_at == pname:
            break

    return cur, snapshots
