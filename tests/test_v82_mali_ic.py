"""Unit tests for Checkpoint v82/v83 MaliIC fixes."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV82MaliIC(unittest.TestCase):
    def test_fneg_fsub_inherits_fneg_fmf(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fsub nsz float %1, %2
  %4 = fneg nsz contract float %3
  call void @use(float %4)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fsub nsz contract float %2, %1", out)
        self.assertNotIn("fneg", out)

    def test_simplify_with_op_replaced_skips_bitcast_select(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %4 = select i1 %2, float 0.000000e+00, float %3
  %5 = bitcast float %4 to i32
  call void @use_f(float %4)
  %6 = select i1 %2, i32 %5, i32 %1
  call void @use(i32 %6)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %2, float 0.000000e+00, float %3", out)
        self.assertIn("bitcast float %4 to i32", out)

    def test_fold_bitcast_phi_hex_float_literal(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  br i1 %2, label %3, label %4
3:
  br label %5
4:
  br label %5
5:
  %6 = phi float [ 0x3FEDA62240000000, %3 ], [ 0.000000e+00, %4 ]
  %7 = bitcast float %6 to i32
  call void @use(i32 %7)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi i32 [ 1064120594, %3 ], [ 0, %4 ]", out)


if __name__ == "__main__":
    unittest.main()
