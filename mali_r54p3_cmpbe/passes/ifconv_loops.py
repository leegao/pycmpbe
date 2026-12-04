"""Stage 5 & Stage 6 Loop, If-Conversion & Range passes: loop_unroll, conditional_select, range_analysis."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule, LIRNode


def p_loop_unroll(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if not cfg.aggressive_unrolling:
        return False
    mod.metadata["loop_unroll_checked"] = True
    return False


def p_conditional_select(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """If-convert diamonds, triangles, and DISCARD branches (0x1d38e30)."""
    from mali_r54p3_cmpbe.passes.conditional_select_impl import run_conditional_select
    return run_conditional_select(mod, cfg)




def p_range_analysis(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
    return changed
