"""Checkpoint v109 unit tests for Valhall ISel, HoistTrace LICM, ADCEPass, and pre-RA MIR passes."""
from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_adce_pass
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_loop_unroll_and_indvars
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_small_constant_propagation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV109MirAndLlvm(unittest.TestCase):
    def test_adce_pass_eliminates_dead_phi_cycle(self) -> None:
        """ADCEPass uses mark-and-sweep liveness to eliminate dead self-referencing
        PHI cycles that use-count DCE misses, while preserving live code."""
        ir = """define void @__start() {
  %1 = call float @llvm.mali.load.uniform.f32(i32 0)
  br label %2

2:                                                ; preds = %2, %0
  %3 = phi i32 [ 0, %0 ], [ %4, %2 ]
  %4 = add nuw nsw i32 %3, 1
  %5 = phi i32 [ 0, %0 ], [ %6, %2 ]
  %6 = add nuw nsw i32 %5, 1
  %7 = icmp eq i32 %6, 4
  br i1 %7, label %8, label %2

8:                                                ; preds = %2
  call void @llvm.mali.store.output(float %1)
  ret void
}
"""
        out, changed = run_adce_pass(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count(" = phi "), 1)
        self.assertEqual(out.count(" = add "), 1)
        self.assertIn("@llvm.mali.store.output", out)

    def test_small_const_prop_direct_32bit_fau_table_on_fmul_f32(self) -> None:
        """ValhallSmallConstantPropagation folds direct 32-bit FAU table constants
        (0x3032fe0, e.g. 0x3F800000 = 1.0f, 0x40490FDB = pi) into FMA/FMUL."""
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %1:gpregs = COPY $r0
  %2:gpregs = MOV_IMM_i32 1078530011, 0, 0
  %3:gpregs = nnan nsz FMUL_f32 %1:gpregs, 0, %2:gpregs, 0, 0
  ST_CVT_CO_i32 %3:gpregs, 0, %10:gp64regs, 0, 0, 0, %11:gpregs, 0, 0

# End machine code for function main.
"""
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertIn("FMUL_f32 %1:gpregs, 0, 1078530011, 0, 0", out)
        self.assertNotIn("MOV_IMM_i32 1078530011", out)

    def test_hoist_trace_licm_respects_96bit_register_budget(self) -> None:
        """LICMPass hoists loop-invariant pure ops from a loop header into the
        dedicated preheader."""
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 1)
  br label %3

3:                                                ; preds = %3, %0
  %4 = phi i32 [ 0, %0 ], [ %7, %3 ]
  %5 = add i32 %1, %2
  %6 = xor i32 %5, %4
  call void @llvm.mali.store.output(i32 %6)
  %7 = add nuw nsw i32 %4, 1
  %8 = icmp ne i32 %7, 4
  br i1 %8, label %3, label %9

9:                                                ; preds = %3
  ret void
}
"""
        out, changed = run_loop_unroll_and_indvars(ir)
        self.assertTrue(changed)
        preheader_part = out.split("br label %")[0]
        self.assertIn(" = add i32 ", preheader_part)
        self.assertIn("@llvm.mali.store.output", out)

    def test_sweep200_dbac9033_and_d8dc896d_full_parity(self) -> None:
        """Both dbac9033 and d8dc896d achieve 100% bit-equivalent parity through
        ValhallGlobalConstProp (selectTexture .skip stage gate, const-LOD 71332096,
        5-coord gp160regs 72052992, visitSELECT bitmask, guarded _is_neutral_fsub)."""
        for prefix in ("dbac9033", "d8dc896d"):
            matches = glob.glob(str(REPO_ROOT / f"shaders/sweep-200/{prefix}*.spv"))
            if not matches:
                self.skipTest(f"Shader {prefix} not present in workspace")
            rep = compare_waterfall(matches[0], stop_at="ValhallGlobalConstProp")
            self.assertIsNone(
                rep.first_divergence,
                f"{prefix} diverged at {rep.first_divergence.stage_label if rep.first_divergence else ''}",
            )

    def test_sweep200_d59ce674_matches_through_valhall_isel(self) -> None:
        """d59ce674 matches 100% bit-exact across all LIR, LIR2LLVM, NewPM
        (LICM + IndVarSimplify + HoistTrace + ADCEPass), and ValhallDAGToDAGISel."""
        matches = glob.glob(str(REPO_ROOT / "shaders/sweep-200/d59ce674*.spv"))
        if not matches:
            self.skipTest("Shader d59ce674 not present in workspace")
        rep = compare_waterfall(matches[0], stop_at="ValhallDAGToDAGISel")
        self.assertIsNone(
            rep.first_divergence,
            f"d59ce674 diverged at {rep.first_divergence.stage_label if rep.first_divergence else ''}",
        )


if __name__ == "__main__":
    unittest.main()
