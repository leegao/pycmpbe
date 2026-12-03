"""Layer 6: Mali r54p3 Valhall MIR pass pipeline scaffold (ValhallDAGToDAGISel -> ValhallFinalize)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

MIRPassFn = Callable[[str], tuple[str, bool]]


def _noop_mir_pass(mir_text: str) -> tuple[str, bool]:
    return mir_text, False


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
        cur, changed = fn(cur)
        snapshots.append(MIRSnapshot(pass_name=pname, occurrence=occ, mir_text=cur, changed=changed))
        if stop_at and stop_at == pname:
            break

    return cur, snapshots
