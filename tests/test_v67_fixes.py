"""Regression tests for Checkpoint v67 fixes."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.pipeline import _run_mali_loop_schedule


class TestV67Fixes(unittest.TestCase):
    def test_mali_ic_fmul_double_fneg(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fneg float %1
  %3 = fmul nsz malinnan float %2, %2
  call void @use(float %3)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %1, %1", out)

    def test_mali_ic_hoist_fneg_preserves_complexity_order(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = bitcast i32 %1 to float
  %3 = call nsz malinnan float @llvm.bifrost.sin.gles.f32(float %2)
  %4 = fmul nsz malinnan float %3, %2
  %5 = fneg nsz malinnan float %4
  call void @use(float %5)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %4, %2", out)

    def test_mali_ic_fneg_fsub_preserves_fsub_fmf(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fneg nsz contract malinnan float %1
  %4 = fneg nsz contract malinnan float %2
  %5 = fadd nsz malinnan float %4, %3
  %6 = fneg nsz contract malinnan float %5
  call void @use(float %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fadd nsz malinnan float", out)
        self.assertNotIn("fadd nsz contract malinnan float", out)

    def test_mali_ic_branch_icmp_ne_canonicalizes_to_eq(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = and i32 %1, 8
  %3 = icmp ne i32 %2, 0
  br i1 %3, label %4, label %5

4:                                                ; preds = %0
  ret void

5:                                                ; preds = %0
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32 %2, 0", out)
        self.assertIn("br i1 %3, label %5, label %4", out)

    def test_mali_ic_not_complexity_commutes_and_i1(self):
        ir = """define void @__start() {
  %1 = call i1 @get_b(i32 0)
  %2 = call i1 @get_b(i32 1)
  %3 = call i1 @get_b(i32 2)
  %4 = or i1 %1, %2
  %5 = xor i1 %3, true
  %6 = and i1 %5, %4
  call void @use_i1(i1 %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("and i1 %4, %5", out)

    def test_mali_ic_fold_op_into_phi_xor_i1(self):
        ir = """define void @__start() {
  %1 = call i1 @get_b(i32 0)
  br i1 %1, label %2, label %4

2:                                                ; preds = %0
  %3 = xor i1 %1, true
  br label %4

4:                                                ; preds = %0, %2
  %5 = phi i1 [ %3, %2 ], [ false, %0 ]
  %6 = xor i1 %5, true
  br i1 %6, label %7, label %8

7:                                                ; preds = %4
  ret void

8:                                                ; preds = %4
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi i1 [ %1, %2 ], [ true, %0 ]", out)

    def test_mali_loop_schedule_lcssa_single_entry_phi(self):
        ir = """define void @__start() {
  br label %1

1:                                                ; preds = %0, %1
  %2 = phi i32 [ 0, %0 ], [ %3, %1 ]
  %3 = add i32 %2, 1
  %4 = icmp eq i32 %3, 4
  br i1 %4, label %5, label %1

5:                                                ; preds = %1
  call void @use(i32 %3)
  ret void
}
"""
        out, changed = _run_mali_loop_schedule(ir)
        self.assertTrue(changed)
        self.assertIn("phi i32 [ %3, %1 ]", out)


if __name__ == "__main__":
    unittest.main()
