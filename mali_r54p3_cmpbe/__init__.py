"""Mali Valhall r54p3-00eac0 Python CMPBE LIR & lir2llvm Reference Engine."""
from mali_r54p3_cmpbe.codec import (
    extract_oracle_pass_dump,
    format_f32_const,
    parse_f32_const,
    parse_oracle_lir_dump,
)
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import (
    DCE_PURE_OPS,
    LIRBlock,
    LIRFunction,
    LIRModule,
    LIRNode,
    PURE_OPS,
    SIDE_EFFECT_OPS,
)
from mali_r54p3_cmpbe.lir2llvm import (
    Lir2LlvmLowerer,
    LoweredLLVMModule,
    normalize_llvm_body,
)
from mali_r54p3_cmpbe.registry import PASS_REGISTRY, PassDescriptor
from mali_r54p3_cmpbe.schedules import (
    GLES_EARLY_TABLE,
    GLES_LATE_TABLE,
    SPIRV_EARLY_TABLE,
    SPIRV_LATE_TABLE,
    run_full_lir_pipeline,
    run_pass_table,
)

__all__ = [
    "CompilerConfig", "DCE_PURE_OPS", "GLES_EARLY_TABLE", "GLES_LATE_TABLE",
    "LIRBlock", "LIRFunction", "LIRModule", "LIRNode", "Lir2LlvmLowerer",
    "LoweredLLVMModule", "PASS_REGISTRY", "PURE_OPS", "PassDescriptor",
    "SIDE_EFFECT_OPS", "SPIRV_EARLY_TABLE", "SPIRV_LATE_TABLE",
    "extract_oracle_pass_dump", "format_f32_const", "normalize_llvm_body",
    "parse_f32_const", "parse_oracle_lir_dump", "run_full_lir_pipeline",
    "run_pass_table",
]
