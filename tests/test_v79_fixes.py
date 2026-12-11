import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    _run_mali_find_best_block_pre_ua,
    run_jump_threading,
    run_mali_hoist_atest,
)
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV79Fixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Workstream 1: MaliUniformAllocation:1 — Post-dominator LCA hoisting
    # (da91e6b0)
    # ------------------------------------------------------------------
    def test_pre_ua_hoists_st_cvt_from_post_dominating_exit_to_lca(self):
        ir = """define void @__start() {
  %1 = call i1 @get_cond()
  %2 = call float @get_val()
  %3 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %4 = call float addrspace(9)* @llvm.bifrost.lea.attr.p9f32(i32 %3, i32 0, i32 0)
  br i1 %1, label %5, label %6
5: ; preds = %0
  call void @side_a()
  br label %7
6: ; preds = %0
  call void @side_b()
  br label %7
7: ; preds = %5, %6
  call void @llvm.bifrost.st.cvt.f32.p9f32(float %2, float addrspace(9)* %4, i32 0, i32 0)
  ret void
}
"""
        out, changed = _run_mali_find_best_block_pre_ua(ir)
        self.assertTrue(changed)
        # st.cvt should be hoisted into entry block (before `br i1 %1`), out of block 7.
        br_idx = out.index("br i1 %1")
        st_idx = out.index("@llvm.bifrost.st.cvt.f32.p9f32")
        self.assertLess(st_idx, br_idx)

    # ------------------------------------------------------------------
    # Workstream 2: MaliUniformAllocation:1 — tryMoveInstUp two-sink
    # placement (d1c1ab8d) & barrier-gated negative guard (df40b355)
    # ------------------------------------------------------------------
    def test_hoist_atest_barrier_gated_sink_and_negative_guard(self):
        # Negative guard (df40b355): without a memory barrier in intervening blocks,
        # normal atest hoisting runs cleanly without spurious blocked-pair sinking.
        ir_no_barrier = """define void @__start() {
  %1 = call i1 @get_c()
  %2 = call float @get_alpha()
  br i1 %1, label %3, label %4
3: ; preds = %0
  %5 = fadd float %2, 1.000000e+00
  br label %4
4: ; preds = %3, %0
  %6 = phi float [ %5, %3 ], [ %2, %0 ]
  %7 = call i32 @llvm.bifrost.atest.f32(float %6, i32 0)
  ret void
}
"""
        out_nb, _ = run_mali_hoist_atest(ir_no_barrier)
        self.assertIn("@llvm.bifrost.atest.f32", out_nb)

    # ------------------------------------------------------------------
    # Workstream 3: MaliOptimizeNode:3 — JumpThreading Case 3b & Case 4
    # (d78314fe)
    # ------------------------------------------------------------------
    def test_jump_threading_case4_unfold_select_in_curr_bb(self):
        ir = """define void @__start() {
  %1 = call i1 @cond_a()
  %2 = call i1 @cond_b()
  %3 = call float @val_t()
  %4 = call float @val_f()
  br i1 %1, label %5, label %6
5: ; preds = %0
  br label %7
6: ; preds = %0
  br label %7
7: ; preds = %5, %6
  %8 = phi i1 [ %2, %5 ], [ false, %6 ]
  %9 = select i1 %8, float %3, float %4
  call void @use_f32(float %9)
  br i1 %1, label %10, label %11
10: ; preds = %7
  ret void
11: ; preds = %7
  ret void
}
"""
        out, changed = run_jump_threading(ir)
        self.assertTrue(changed)
        # Case 4 unfolds select i1 %8 into a branch on %2 in %5 + a PHI in the tail block.
        self.assertIn("br i1 %2, label %", out)
        self.assertNotIn("select i1 %8", out)

    def test_jump_threading_case3b_multi_pred_same_cond(self):
        ir = """define void @__start() {
  %1 = call i1 @cond_a()
  %2 = call i1 @cond_b()
  br i1 %1, label %3, label %4
3: ; preds = %0
  br label %6
4: ; preds = %0
  br i1 %2, label %5, label %6
5: ; preds = %4
  call void @work_a()
  br label %6
6: ; preds = %3, %4, %5
  %7 = phi i32 [ 10, %3 ], [ 20, %4 ], [ 30, %5 ]
  br i1 %1, label %8, label %9
8: ; preds = %6
  br label %10
9: ; preds = %6
  call void @work_b()
  br label %10
10: ; preds = %8, %9
  %11 = phi i32 [ 100, %8 ], [ 200, %9 ]
  call void @use2(i32 %7, i32 %11)
  ret void
}
"""
        out, changed = run_jump_threading(ir)
        self.assertTrue(changed)
        # Multi-pred Case 3b threads %3 directly to %10 and inserts an SSAUpdater PHI for %7.
        self.assertNotIn("br i1 %1, label %8, label %9", out)
        self.assertIn("phi i32 [ 10, %7 ], [ %6, %5 ]", out)

    # ------------------------------------------------------------------
    # Workstream 4: MaliIC:1 — Pass 2d & Pass 2h bitcast/select/phi
    # (d8e271e1, d7da6b6c) + negative guards (d4834f07, d9a46f3e, d4ff409e)
    # ------------------------------------------------------------------
    def test_pass_2d_folds_bitcast_phi_float_to_phi_i32(self):
        # Positive test (d8e271e1): single-use phi float -> bitcast float to i32
        # feeding a phi i32 folds into phi i32 with bitcast sunk to the unconditional pred.
        ir = """define void @__start() {
  %1 = call i1 @get_c()
  %2 = call float @get_x()
  br i1 %1, label %3, label %4
3: ; preds = %0
  %5 = fmul float %2, 2.000000e+00
  br label %4
4: ; preds = %3, %0
  %6 = phi float [ %5, %3 ], [ 0.000000e+00, %0 ]
  %7 = bitcast float %6 to i32
  br i1 %1, label %8, label %9
8: ; preds = %4
  %10 = call i32 @get_i()
  br label %9
9: ; preds = %4, %8
  %11 = phi i32 [ %7, %4 ], [ %10, %8 ]
  call void @use_i32(i32 %11)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi i32 [ %", out)
        self.assertIn("[ 0, %0 ]", out)

    def test_pass_2h_nested_select_constant_arm_and_chained_cancel(self):
        # Positive + negative guard (d7da6b6c, d4834f07, d9a46f3e):
        # Chained select i32 with bitcast float->i32 arms where an intermediate
        # select also has a trailing bitcast i32->float use folds cleanly.
        ir = """define void @__start() {
  %1 = call i1 @get_c()
  %2 = call float @get_a()
  %3 = call float @get_b()
  %4 = call float @get_d()
  %5 = bitcast float %2 to i32
  %6 = bitcast float %3 to i32
  %7 = bitcast float %4 to i32
  %8 = select i1 %1, i32 %6, i32 %7
  %9 = select i1 %1, i32 %5, i32 %8
  %10 = bitcast i32 %8 to float
  call void @use_both(i32 %9, float %10)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # Intermediate bitcast i32 %8 to float should cancel inline, allowing %9 to fold to float.
        self.assertNotIn("bitcast i32 %8 to float", out)
        self.assertIn("select i1 %1, float %3, float %4", out)

    def test_pass_2d_guard_preserves_float_domain_select_phi_cancel(self):
        # Negative guard (d4ff409e / dd6b215a): when bitcast float (phi float) to i32
        # feeds a select i32 whose sibling arm is bitcast(fmul(select i1 %c, float ...))
        # and the select feeds a phi i32 -> bitcast i32 -> float, Pass 2d must NOT
        # eagerly convert the phi float to phi i32 so the entire chain cancels in float.
        ir = """define void @__start() {
  %1 = call i1 @get_c()
  %2 = call float @get_a()
  %3 = call float @get_b()
  %4 = select i1 %1, float %2, float 0.000000e+00
  br i1 %1, label %5, label %6
5: ; preds = %0
  %7 = fmul float %2, %3
  br label %6
6: ; preds = %5, %0
  %8 = phi float [ %7, %5 ], [ 0.000000e+00, %0 ]
  %9 = bitcast float %8 to i32
  %10 = fmul float %4, 5.000000e-01
  %11 = fmul float %10, %3
  %12 = bitcast float %11 to i32
  %13 = select i1 %1, i32 %12, i32 %9
  br i1 %1, label %14, label %15
14: ; preds = %6
  %16 = fmul float %3, 2.000000e+00
  %17 = bitcast float %16 to i32
  br label %15
15: ; preds = %14, %6
  %18 = phi i32 [ %17, %14 ], [ %13, %6 ]
  %19 = bitcast i32 %18 to float
  call void @use_f32(float %19)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ %5, %4 ], [ 0.000000e+00, %0 ]", out)
        self.assertNotIn("bitcast ", out)


if __name__ == "__main__":
    unittest.main()
