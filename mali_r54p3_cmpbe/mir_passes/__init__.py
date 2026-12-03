"""Layer 6: Valhall Machine IR (MIR) passes (ValhallDAGToDAGISel -> ValhallFinalize)."""
from mali_r54p3_cmpbe.mir_passes.pipeline import (
    DEFAULT_VALHALL_MIR_PASS_ORDER,
    MIRSnapshot,
    VALHALL_MIR_PASS_REGISTRY,
    run_mir_pipeline,
)

__all__ = [
    "DEFAULT_VALHALL_MIR_PASS_ORDER",
    "MIRSnapshot",
    "VALHALL_MIR_PASS_REGISTRY",
    "run_mir_pipeline",
]
