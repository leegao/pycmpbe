"""Layer 5: Mali r54p3 NewPM LLVM-IR passes operating on mali_r54p3_cmpbe.llvm_ir."""
from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_dce_pass, run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.index_alloc import run_mali_index_allocation
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.pilot_shader import run_mali_pilot_shader
from mali_r54p3_cmpbe.llvm_passes.pipeline import (
    DEFAULT_NEWPM_PASS_ORDER,
    NEWPM_PASS_REGISTRY,
    NewPMSnapshot,
    run_newpm_pipeline,
)
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg

__all__ = [
    "DEFAULT_NEWPM_PASS_ORDER",
    "NEWPM_PASS_REGISTRY",
    "NewPMSnapshot",
    "run_dce_pass",
    "run_gvn_pass",
    "run_mali_ic",
    "run_mali_index_allocation",
    "run_mali_optimize_node",
    "run_mali_pilot_shader",
    "run_mali_scalarizer",
    "run_mali_simplifycfg",
    "run_newpm_pipeline",
]
