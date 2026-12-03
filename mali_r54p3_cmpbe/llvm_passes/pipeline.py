"""Layer 5: Mali r54p3 NewPM LLVM-IR pass pipeline runner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_dce_pass, run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg

NewPMPassFn = Callable[[str], tuple[str, bool]]


def _noop_pass(ir_text: str) -> tuple[str, bool]:
    return ir_text, False


# Canonical r54p3 NewPM pass order after DummyModulePass Entry
DEFAULT_NEWPM_PASS_ORDER: tuple[str, ...] = (
    "mali-simplifycfg",
    "MaliScalarizer",
    "DCEPass",
    "GVNPass",
    "MaliTexGatherOptimize",
    "MaliOptimizeNode",
    "MaliIC",
    "mali-simplifycfg",
    "GVNPass",
    "mali-loop-schedule",
    "LoopUnrollPass",
    "MaliIC",
    "EarlyCSEPass",
    "MaliPilotShader",
    "MaliIDVSVariants",
    "MaliDeadVectorElementRemoval",
    "mali-simplifycfg",
    "ADCEPass",
    "MaliIndexAllocation",
    "mali-sink-eos-intrinsics",
    "mali-expand-lib-calls",
    "mali-simplifycfg",
    "MaliUniformAllocation",
    "MaliLoadStoreVectorizer",
    "MaliIC",
    "MaliOptimizeNode",
    "mali-latesimplifycfg",
    "DCEPass",
    "MaliSplitSelects",
)

NEWPM_PASS_REGISTRY: dict[str, NewPMPassFn] = {
    "mali-simplifycfg": run_mali_simplifycfg,
    "mali-latesimplifycfg": run_mali_simplifycfg,
    "MaliScalarizer": run_mali_scalarizer,
    "DCEPass": run_dce_pass,
    "ADCEPass": run_dce_pass,
    "GVNPass": run_gvn_pass,
    "EarlyCSEPass": run_gvn_pass,
    "MaliTexGatherOptimize": _noop_pass,
    "MaliOptimizeNode": run_mali_optimize_node,
    "MaliIC": run_mali_ic,
    "mali-loop-schedule": _noop_pass,
    "LoopUnrollPass": _noop_pass,
    "MaliPilotShader": _noop_pass,
    "MaliIDVSVariants": _noop_pass,
    "MaliDeadVectorElementRemoval": _noop_pass,
    "MaliIndexAllocation": _noop_pass,
    "mali-sink-eos-intrinsics": _noop_pass,
    "mali-expand-lib-calls": _noop_pass,
    "MaliUniformAllocation": _noop_pass,
    "MaliLoadStoreVectorizer": _noop_pass,
    "MaliSplitSelects": _noop_pass,
}


@dataclass
class NewPMSnapshot:
    pass_name: str
    occurrence: int
    ir_text: str
    changed: bool


def run_newpm_pipeline(
    llvm_ir: str,
    *,
    pass_sequence: Optional[list[str]] = None,
    stop_at: Optional[str] = None,
) -> tuple[str, list[NewPMSnapshot]]:
    """Run the NewPM LLVM-IR pass sequence and capture per-pass IR snapshots."""
    seq = list(pass_sequence) if pass_sequence is not None else list(DEFAULT_NEWPM_PASS_ORDER)
    cur_ir = llvm_ir
    snapshots: list[NewPMSnapshot] = []
    occ_counts: dict[str, int] = {}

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

    for pname in seq:
        occ = occ_counts.get(pname, 0) + 1
        occ_counts[pname] = occ
        fn = NEWPM_PASS_REGISTRY.get(pname, _noop_pass)
        cur_ir, changed = fn(cur_ir)
        snapshots.append(
            NewPMSnapshot(pass_name=pname, occurrence=occ, ir_text=cur_ir, changed=changed)
        )
        if stop_name == pname and (stop_occ is None or stop_occ == occ):
            break

    return cur_ir, snapshots
