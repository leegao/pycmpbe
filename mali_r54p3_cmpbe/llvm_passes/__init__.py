"""Layer 5: Mali r54p3 NewPM LLVM-IR passes operating on mali_r54p3_cmpbe.llvm_ir."""
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg

__all__ = [
    "run_mali_ic",
    "run_mali_optimize_node",
    "run_mali_scalarizer",
    "run_mali_simplifycfg",
]
