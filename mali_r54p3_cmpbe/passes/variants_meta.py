"""Stage 6-8 Precision, Metadata, Robustness & Variant policy passes."""
from __future__ import annotations

from typing import Callable

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule


def p_optimize_precision(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if not cfg.allow_fp16():
        mod.metadata["precision_narrowing"] = "disabled_by_config"
        return False
    mod.metadata["precision_narrowing"] = "enabled"
    return False


def p_varying_precision(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if not cfg.allow_fp16():
        return False
    return False


def p_mix_fast_path(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


# ---- Stage 7 & 8: Lowering, AddrAlloc, Vectorizer, Graphics/RT/Variants ----
def p_program_metadata_pass(mod: LIRModule, cfg: CompilerConfig) -> bool:
    ops = {n.op for fn in mod.functions for b in fn.blocks for n in b.nodes}
    mod.metadata.update({
        "has_discard": "DISCARD" in ops,
        "has_atest": "ATEST" in ops,
        "has_blend": "BLEND" in ops,
        "robustness": cfg.has_robustness(),
        "unsafe_math": cfg.enable_unsafe_math_optimizations,
        "allow_fp16": cfg.allow_fp16(),
    })
    return False


def p_texture_index_masking(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if cfg.has_robustness():
        mod.metadata["texture_index_masked"] = True
    return False


def p_variant_stub(flag: int) -> Callable[[LIRModule, CompilerConfig], bool]:
    def _fn(mod: LIRModule, cfg: CompilerConfig) -> bool:
        mod.variant_flags |= flag
        return False
    return _fn


def p_noop(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False

