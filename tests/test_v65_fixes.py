"""Unit tests for Checkpoint v65 fixes (mali-simplifycfg:2 + MaliIC Wave 15)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


class TestV65Fixes(unittest.TestCase):
    def test_simplifycfg_spec_exec_folds_const_true_select(self) -> None:
        ir = """define void @__start() {
  br i1 true, label %2, label %3
2: ; preds = %0
  %1 = fadd nsz malinnan float 1.000000e+00, 2.000000e+00
  br label %3
3: ; preds = %0, %2
  %4 = phi float [ %1, %2 ], [ poison, %0 ]
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertNotIn("select i1 true", out)
        self.assertNotIn("poison", out)

    def test_simplifycfg_empty_phi_block_preserves_order(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  br i1 %1, label %2, label %3
2: ; preds = %0
  %4 = call i1 @llvm.bifrost.isnan.i1.f32(float 2.000000e+00)
  br i1 %4, label %5, label %6
3: ; preds = %0
  %7 = call i1 @llvm.bifrost.isnan.i1.f32(float 3.000000e+00)
  br i1 %7, label %8, label %9
5: ; preds = %2
  br label %10
6: ; preds = %2
  br label %10
8: ; preds = %3
  br label %10
9: ; preds = %3
  %11 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  br label %10
10: ; preds = %5, %6, %8, %9
  %12 = phi float [ 1.000000e+00, %5 ], [ 2.000000e+00, %6 ], [ 3.000000e+00, %8 ], [ %11, %9 ]
  call void @__sink(float %12)
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        # Remaining entries keep their relative order (no swap-with-last permutation)
        self.assertIn("2.000000e+00", out)
        self.assertIn("3.000000e+00", out)
        self.assertLess(out.index("2.000000e+00"), out.index("3.000000e+00"))

    def test_simplifycfg_thread_phi_cond_br_respects_external_use(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  br i1 %1, label %2, label %3
2: ; preds = %0
  %4 = call i1 @llvm.bifrost.isnan.i1.f32(float 2.000000e+00)
  br label %3
3: ; preds = %0, %2
  %5 = phi i1 [ %4, %2 ], [ false, %0 ]
  br i1 %5, label %6, label %7
6: ; preds = %3, %7
  ret void
7: ; preds = %3
  %8 = select i1 %5, float 1.000000e+00, float 2.000000e+00
  br label %6
}
"""
        out, _ = run_mali_simplifycfg(ir)
        # Block 3 must not be deleted because %5 is used externally in block 7
        self.assertIn("phi i1", out)

    def test_mali_ic_fold_binop_into_select_cross_block_guard(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %3 = select i1 %1, float %2, float 0.000000e+00
  %4 = call i1 @llvm.bifrost.isnan.i1.f32(float 2.000000e+00)
  br i1 %4, label %5, label %6
5: ; preds = %0
  br label %6
6: ; preds = %0, %5
  %7 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %8 = fmul nsz malinnan float %7, %3
  call void @__sink(float %8)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        # Cross-block fmul with SSA operand must NOT pull select into block 6
        self.assertIn("select i1 %1, float %2, float 0.000000e+00", out)

    def test_mali_ic_sweeps_dead_insertelement_and_extractelement(self) -> None:
        ir = """define void @__start() {
  %1 = call <3 x i16> @llvm.bifrost.ld.uniform.v3i16(i32 4, i32 68, i32 62)
  %2 = extractelement <3 x i16> %1, i64 1
  %3 = extractelement <3 x i16> %1, i64 2
  %4 = insertelement <2 x i16> undef, i16 %2, i64 0
  %5 = insertelement <2 x i16> %4, i16 %3, i64 1
  %6 = zext i16 %2 to i32
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("insertelement", out)


if __name__ == "__main__":
    unittest.main()
