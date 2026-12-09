"""Regression tests for Checkpoint v68 fixes (T1 JumpThreading, T2 LoopUnroll/IndVars, T3 SimplifyCFG + MaliIC Wave 18)."""

import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    run_loop_unroll_and_indvars,
)
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV68Fixes(unittest.TestCase):
    def test_simplifycfg_phi_cond_br_updates_successor_phis(self):
        """_try_thread_phi_cond_br must rewrite incoming block labels in successor PHIs and pred lists."""
        ir = """define void @__start() {
  %1 = call i1 @cond0()
  %2 = call i1 @cond1()
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  br i1 %1, label %4, label %5

4:                                                ; preds = %0
  call void @side_effect()
  br label %5

5:                                                ; preds = %0, %4
  %6 = phi i1 [ %2, %4 ], [ true, %0 ]
  br i1 %6, label %7, label %8

7:                                                ; preds = %5
  call void @use(float %3)
  ret void

8:                                                ; preds = %5
  %9 = phi float [ %3, %5 ]
  call void @use(float %9)
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertNotIn("[ %3, %7 ]", out)
        self.assertNotIn("[ %3, %8 ]", out)
        self.assertIn("[ %3, %4 ]", out)

    def test_mali_ic_dom_branch_select_fold(self):
        """select i1 %C, TV, FV used only in single-pred true successor of br i1 %C folds to TV."""
        ir = """define void @__start() {
  %1 = call i1 @cond0()
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %4 = select i1 %1, float %2, float %3
  br i1 %1, label %5, label %6

5:                                                ; preds = %0
  call void @use(float %4)
  ret void

6:                                                ; preds = %0
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("select i1", out)
        self.assertIn("ld.uniform.f32(i32 0, i32 0, i32 4)", out)
        self.assertNotIn("ld.uniform.f32(i32 0, i32 4, i32 4)", out)
        self.assertIn("call void @use(float %3)", out)

    def test_mali_ic_redundant_fcmp_or_reuses_existing(self):
        """or i1 %cmp, %cmp where %cmp is fcmp reuses %cmp instead of emitting a flagless fcmp."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call i1 @cond0()
  %3 = fcmp nsz contract malinnan olt float %1, 1.000000e+00
  %4 = select i1 %3, i32 -1, i32 0
  %5 = icmp eq i32 %4, 0
  %6 = xor i1 %5, true
  %7 = or i1 %3, %6
  %8 = and i1 %2, %7
  call void @use_i1(i1 %8)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("fcmp "), 1)
        self.assertIn("fcmp nsz contract malinnan olt", out)

    def test_mali_ic_fmul_nsz_malinnan_zero_fold(self):
        """fmul nsz malinnan %x, 0.0 folds to 0.0."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fmul nsz malinnan float %1, 0.000000e+00
  call void @use(float %2)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("call void @use(float 0.000000e+00)", out)

    def test_loop_unroll_indvars_lftr(self):
        """run_loop_unroll_and_indvars converts icmp slt %inc, N to icmp ne %inc, N on bounded IV."""
        ir = """define void @__start() {
  br label %1

1:                                                ; preds = %0, %1
  %2 = phi i32 [ 0, %0 ], [ %3, %1 ]
  %3 = add i32 %2, 1
  %4 = icmp slt i32 %3, 4
  br i1 %4, label %1, label %5

5:                                                ; preds = %1
  ret void
}
"""
        out, _ = run_loop_unroll_and_indvars(ir)
        self.assertIn("add nuw nsw i32", out)
        self.assertIn("icmp ne i32", out)


if __name__ == "__main__":
    unittest.main()
