"""Regression tests for Checkpoint v186 pre-RA MIR and ISel fixes."""
from __future__ import annotations

import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_create_imm_sequence
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _is_varying_barrier_op,
    run_valhall_global_const_prop,
    run_valhall_propagate_input_modifiers,
)

SWEEP_DIR = Path("shaders/sweep-200")


class TestV186PreRAUnitFixes(unittest.TestCase):
    """Targeted unit tests for Checkpoint v186 pre-RA pass fixes."""

    def test_update_mode_barrier_opcodes_match_0x1fc64ec(self) -> None:
        self.assertTrue(_is_varying_barrier_op("PSEUDO_ATEST_XHX"))
        self.assertTrue(_is_varying_barrier_op("ATEST_XXHX"))
        self.assertTrue(_is_varying_barrier_op("ZS_EMIT_u32"))
        self.assertTrue(_is_varying_barrier_op("DISCARD_f32"))
        self.assertFalse(_is_varying_barrier_op("BLEND_FRAG_TERM_XXXH_v4f32"))
        self.assertFalse(_is_varying_barrier_op("PSEUDO_BLEND_v4f32"))

    def test_create_imm_sequence_folds_shared_mov_imm_for_cross_bb_used_gp128(self) -> None:
        mir = """# *** IR Dump After ValhallBreakLiveRange (ValhallBreakLiveRange) ***:
# Machine code for function test_fn: NoPHIs, TracksLiveness
Function Live Ins: $r0

bb.0:
  successors: %bb.1(0x80000000)

  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %2:gp128regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %1:gpregs, %subreg.subreg_1, %0:gpregs, %subreg.subreg_2, %1:gpregs, %subreg.subreg_3
  %3:gp128regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1, %0:gpregs, %subreg.subreg_2, %0:gpregs, %subreg.subreg_3

bb.1:
  BLEND_FRAG_TERM_XXXH_v4f32 %2:gp128regs, 0, %3:gp128regs, 0

# End machine code for function test_fn.
"""
        out, changed = run_valhall_create_imm_sequence(mir)
        self.assertTrue(changed)
        self.assertIn("IMM_SEQUENCE_i128 0, %subreg.subreg_0, 1065353216, %subreg.subreg_1", out)
        self.assertIn("IMM_SEQUENCE_i128 0, %subreg.subreg_0, 0, %subreg.subreg_1", out)
        self.assertNotIn("MOV_IMM_i32", out)

    def test_create_imm_sequence_skips_same_bb_only_and_gp64(self) -> None:
        mir = """# *** IR Dump After ValhallBreakLiveRange (ValhallBreakLiveRange) ***:
# Machine code for function test_fn: NoPHIs, TracksLiveness
Function Live Ins: $r0

bb.0:
  successors: %bb.1(0x80000000)

  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gp64regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1

bb.1:
  %2:gp64regs = COPY %1:gp64regs

# End machine code for function test_fn.
"""
        out, changed = run_valhall_create_imm_sequence(mir)
        self.assertFalse(changed)
        self.assertIn("REG_SEQUENCE", out)

    def test_propagate_input_modifiers_folds_f16_to_f32_into_fmul_xxh(self) -> None:
        mir = """# *** IR Dump After ValhallPropagateOutputModifiers (ValhallPropagateOutputModifiers) ***:
# Machine code for function test_fn: NoPHIs, TracksLiveness
Function Live Ins: $r0

bb.0:
  %2:gpregs = F16_TO_F32_XH %1:gp16loregs, 0, 0
  %3:gpregs = nnan nsz FMUL_f32 %0:gpregs, 0, %2:gpregs, 0, 0

# End machine code for function test_fn.
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertIn("FMUL_XXH_f32 %0:gpregs, 0, %1:gp16loregs, 0, 0", out)
        self.assertNotIn("F16_TO_F32_XH", out)

    def test_global_const_prop_promotes_csel_f32_with_single_inline_imm(self) -> None:
        mir = """# *** IR Dump After ValhallSmallConstantPropagation (ValhallSmallConstantPropagation) ***:
# Machine code for function test_fn: NoPHIs, TracksLiveness
Function Live Ins: $r0

bb.0:
  %0:gpregs = COPY $r0
  %1:gpregs = MOV_IMM_i32 1148846080, 0, 0
  %2:gpregs = CSEL_f32 %0:gpregs, 0, 1065353216, 0, %1:gpregs, 0, %0:gpregs, 0, 94209

# End machine code for function test_fn.
"""
        out, changed = run_valhall_global_const_prop(mir)
        self.assertTrue(changed)
        self.assertIn("CSEL_f32 %0:gpregs, 0, 1065353216, 0, $ur", out)
        self.assertNotIn("MOV_IMM_i32 1148846080", out)


class TestV186SweepParity(unittest.TestCase):
    """End-to-end ValhallUnspiller parity checks for all 9 shaders closed in v186."""

    def _assert_unspiller_exact(self, prefix: str) -> None:
        matches = list(SWEEP_DIR.glob(f"{prefix}*.spv"))
        if not matches:
            self.skipTest(f"Shader {prefix} not present in {SWEEP_DIR}")
        rep = compare_waterfall(
            str(matches[0]),
            stage="auto",
            start_from="mir",
            stop_at="ValhallUnspiller",
        )
        self.assertTrue(
            rep.comparisons[-1].matched,
            f"{prefix} did not match at {rep.comparisons[-1].stage_label}",
        )

    def test_v186_closed_shaders_exact(self) -> None:
        for prefix in (
            "f666e0a9",
            "f80a1e2b",
            "fa5e9a0a",
            "fb8889fd",
            "f920e630",
            "f97218f0",
            "faa3437c",
            "ffbcf80e",
            "ff46e536",
        ):
            with self.subTest(shader=prefix):
                self._assert_unspiller_exact(prefix)


if __name__ == "__main__":
    unittest.main()
