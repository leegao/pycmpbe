"""Unit tests for Checkpoint v269 MaliIC(1) fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV269Fixes(unittest.TestCase):
    """Targeted regression tests for the four Checkpoint v269 fixes."""

    def test_fneg_does_not_sink_across_multi_pred_merge(self):
        """59f329e6a311: multi-hop fneg sinking must walk single_pred all the way to def block."""
        ir = """\
define void @__start(i1 %0, i1 %1, float %2, float %3) {
  %5 = fneg nsz malinnan float %2
  br i1 %0, label %6, label %7

6:                                                ; preds = %4
  br label %8

7:                                                ; preds = %4
  br label %8

8:                                                ; preds = %6, %7
  br i1 %1, label %9, label %11

9:                                                ; preds = %8
  %10 = fadd nsz malinnan float %3, %5
  call void @use_f(float %10)
  br label %11

11:                                               ; preds = %9, %8
  ret void
}

declare void @use_f(float)
"""
        out, _ = run_mali_ic(ir)
        blk0 = out.split("\n6:")[0]
        self.assertIn("fneg nsz malinnan float %2", blk0)

    def test_shl_add_shl_in_place_and_adjacent_shl_move(self):
        """b08e92c3143f: 3a2 emits combined shl at ShlIn; 3a3 moves adjacent Shl before AddOut."""
        ir = """\
define i32 @__start(i32 %0, i32 %1) {
  %3 = shl i32 %0, 7
  %4 = add i32 %3, 2
  %5 = add i32 %1, 1
  %6 = add i32 %5, 3
  %7 = shl i32 %4, 2
  %8 = add i32 %7, 5
  %9 = add i32 %8, %6
  ret i32 %9
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("shl i32 %0, 9", out)
        self.assertIn("add i32 %3, 13", out)

    def test_visit_bitcast_one_arm_single_use_select(self):
        """fa414cbd9256: visitBitCast folds bitcast(one-use select C, bc(a), bc(b)) when only one arm is single-use."""
        ir = """\
define void @__start(i1 %0, float %1, float %2) {
  %4 = bitcast float %1 to i32
  %5 = bitcast float %2 to i32
  %6 = select i1 %0, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  call void @use_i(i32 %4)
  call void @use_f(float %7)
  ret void
}

declare void @use_i(i32)
declare void @use_f(float)
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, float %1, float %2", out)
        self.assertNotIn("bitcast i32", out)

    def test_triangle_phi_select_no_premature_fmul_commute(self):
        """fa414cbd9256: triangle-CFG select of PHIs folds to phi float without commuting fmul against CallInst."""
        ir = """\
define float @__start(i1 %cond, float %x, float %y, float %z) {
0:
  %ix = bitcast float %x to i32
  %iy = bitcast float %y to i32
  br i1 %cond, label %1, label %2

1:                                                ; preds = %0
  %iz = bitcast float %z to i32
  br label %2

2:                                                ; preds = %0, %1
  %p0 = phi i32 [ %ix, %0 ], [ %iz, %1 ]
  %p1 = phi i32 [ %iy, %0 ], [ %ix, %1 ]
  %flag = phi i16 [ 1, %1 ], [ 0, %0 ]
  %cmp = icmp eq i16 %flag, 1
  %sel = select i1 %cmp, i32 %p0, i32 %p1
  br label %3

3:                                                ; preds = %2
  %bc = bitcast i32 %sel to float
  %u = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %m = fmul nsz malinnan float %bc, %u
  ret float %m
}

declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        for line in out.splitlines():
            if "= fmul nsz malinnan float" in line:
                call_reg = None
                for l2 in out.splitlines():
                    if "@llvm.bifrost.ld.uniform.f32" in l2 and "=" in l2:
                        call_reg = l2.strip().split("=")[0].strip()
                self.assertIsNotNone(call_reg)
                self.assertTrue(
                    line.strip().endswith(f", {call_reg}"),
                    f"Expected call {call_reg} on RHS, got: {line}",
                )


if __name__ == "__main__":
    unittest.main()
