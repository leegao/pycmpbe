"""MaliIC (slot_rva=0x02f73090, Mali::MaliIC::run=0x2325970) thin C++ wrapper.

All MaliIC InstCombiner rules are implemented natively in C++17 inside
`mali_r54p3_cmpbe/pyllvm/cpp/mali_ic_native.cpp` and `mali_ic_g_folds.cpp`
(Phase 4B Batches 1–9, reaching 43/43 pure C++ pyllvm NewPM passes).
"""
from __future__ import annotations

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_POST_PILOT,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def run_mali_ic(ir_text: str, *, after_pilot: bool = False) -> tuple[str, bool]:
    """Run native C++ MaliIC instruction combining to fixed point."""
    pass_id = PYLLVM_NEWPM_MALI_IC_POST_PILOT if after_pilot else PYLLVM_NEWPM_MALI_IC
    return run_newpm_pass_llvm15(ir_text, pass_id)


def _run_mali_ic_once(
    ir_text: str,
    allow_bc_commute: bool = True,
    after_pilot: bool = False,
    is_first_iter: bool = True,
) -> tuple[str, bool]:
    """Backward-compatibility alias delegating to native C++ run_mali_ic."""
    return run_mali_ic(ir_text, after_pilot=after_pilot)
