"""Checkpoint v108 unit tests for Valhall ISel, DAG scheduler, and pre-RA MIR passes."""
from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_global_const_prop,
    run_valhall_propagate_output_modifiers,
    run_valhall_small_constant_propagation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV108MirAndIsel(unittest.TestCase):
    def test_propagate_output_modifiers_fneg_backward_into_fma(self) -> None:
        """ValhallPropagateOutputModifiers folds FNEG_f32 backward into FMA_f32
        when its single consumer is FADD_f32 with a non-FAU MOV_IMM_i32 operand."""
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %1:gpregs = COPY $r0
  %2:gpregs = COPY $r1
  %3:gpregs = COPY $r2
  %4:gpregs = nnan nsz FMA_f32 %1:gpregs, 0, %2:gpregs, 0, %3:gpregs, 0, 0
  %5:gpregs = FNEG_f32 %4:gpregs, 0, 0
  %6:gpregs = MOV_IMM_i32 1048911544, 0, 0
  %7:gpregs = nnan nsz FADD_f32 %5:gpregs, 0, %6:gpregs, 0, 0
  %8:gpregs = nnan nsz FMA_f32 %7:gpregs, 0, %2:gpregs, 0, %4:gpregs, 0, 0

# End machine code for function main.
"""
        out, changed = run_valhall_propagate_output_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("FNEG_f32", out)
        self.assertIn("FMA_f32 %1:gpregs, 236545, %2:gpregs, 0, %3:gpregs, 236545, 0", out)
        self.assertIn("FADD_f32 %4:gpregs, 0, %6:gpregs, 0, 0", out)
        self.assertIn("FMA_f32 %7:gpregs, 0, %2:gpregs, 0, %4:gpregs, 236545, 0", out)

    def test_small_const_prop_fma_neg_constant_sign_flip(self) -> None:
        """ValhallSmallConstantPropagation folds .neg (231) into the FP sign bit
        of a Valhall small constant on FMA_f32."""
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %1:gpregs = COPY $r0
  %2:gpregs = MOV_IMM_i32 1056964608, 0, 0
  %3:gpregs = MOV_IMM_i32 1036831949, 0, 0
  %4:gpregs = nnan nsz FMA_f32 %1:gpregs, 236545, %2:gpregs, 0, %3:gpregs, 236545, 0
  ST_CVT_CO_i32 %4:gpregs, 0, %10:gp64regs, 0, 0, 0, %11:gpregs, 0, 0

# End machine code for function main.
"""
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertIn("FMA_f32 %1:gpregs, 236545, 1056964608, 0, 3184315597, 0, 0", out)

    def test_global_const_prop_fmul_rscale_single_fau_and_phi_guard(self) -> None:
        """ValhallGlobalConstProp promotes at most 1 FAU uniform on FMUL_RSCALE_f32
        and does not sink a partially-folded MOV_IMM_i32 into a PHI block."""
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %1:gpregs = COPY $r0
  %2:gpregs = MOV_IMM_i32 24, 0, 0
  %3:gpregs = MOV_IMM_i32 1067869798, 0, 0
  %4:gpregs = nnan nsz contract FMUL_RSCALE_f32 %1:gpregs, 0, %3:gpregs, 0, %2:gpregs, 0, 0
  %5:gpregs = MOV_IMM_i32 1050253722, 0, 0
  %6:gpregs = nnan nsz FMUL_f32 %4:gpregs, 0, %5:gpregs, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  %7:gpregs = PHI %5:gpregs, %bb.0

# End machine code for function main.
"""
        out, changed = run_valhall_global_const_prop(mir)
        self.assertTrue(changed)
        self.assertIn("FMUL_RSCALE_f32 %1:gpregs, 0, %3:gpregs, 0, $ur0, 0, 0", out)
        bb0, bb1 = out.split("\nbb.1 ")
        self.assertIn("%5:gpregs = MOV_IMM_i32 1050253722, 0, 0", bb0)
        self.assertNotIn("MOV_IMM_i32 1050253722", bb1)

    def test_sweep200_df40b355_and_d1c1ab8d_full_parity(self) -> None:
        """Both df40b355 and d1c1ab8d achieve 100% bit-equivalent parity through ValhallGlobalConstProp."""
        for prefix in ("df40b355", "d1c1ab8d"):
            matches = glob.glob(str(REPO_ROOT / f"shaders/sweep-200/{prefix}*.spv"))
            if not matches:
                self.skipTest(f"Shader {prefix} not present in workspace")
            rep = compare_waterfall(matches[0], stop_at="ValhallGlobalConstProp")
            self.assertIsNone(
                rep.first_divergence,
                f"{prefix} diverged at {rep.first_divergence.stage_label if rep.first_divergence else ''}",
            )


if __name__ == "__main__":
    unittest.main()
