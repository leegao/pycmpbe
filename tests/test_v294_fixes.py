"""v294 unit tests for Phase 4B Batch 9 — complete C++ MaliIC ((g) folds + thin wrapper)."""

import inspect
import unittest

from mali_r54p3_cmpbe.llvm_passes import mali_ic
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm import ffi


class TestV294PureCppMaliIC(unittest.TestCase):
    def test_mali_ic_py_is_thin_cpp_wrapper_without_mid_pass(self):
        src = inspect.getsource(mali_ic)
        self.assertLessEqual(len(src.splitlines()), 40)
        self.assertFalse(hasattr(ffi, "PYLLVM_NEWPM_MALI_IC_MID"))

    def test_g1_chained_bitcast_and_select_of_bitcasts(self):
        ir = """define float @__start(i1 %0, float %1, float %2) {
  %4 = bitcast float %1 to i32
  %5 = bitcast float %2 to i32
  %6 = select i1 %0, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  ret float %7
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("select i1 %0, float %1, float %2", out)
        self.assertNotIn("bitcast", out)

    def test_g2_integer_typed_phi_web_promotion(self):
        ir = """define float @__start(i1 %0, float %1, float %2) {
  br i1 %0, label %4, label %6

4:
  %5 = bitcast float %1 to i32
  br label %8

6:
  %7 = bitcast float %2 to i32
  br label %8

8:
  %9 = phi i32 [ %5, %4 ], [ %7, %6 ]
  %10 = bitcast i32 %9 to float
  ret float %10
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("phi float", out)
        self.assertNotIn("bitcast", out)

    def test_g4_xor_of_phi_i1_folds_into_phi(self):
        ir = """define i1 @__start(i1 %0, i1 %1) {
  br i1 %0, label %3, label %5

3:
  %4 = xor i1 %1, true
  br label %6

5:
  br label %6

6:
  %7 = phi i1 [ %4, %3 ], [ false, %5 ]
  %8 = xor i1 %7, true
  ret i1 %8
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("phi i1 [ %1, %3 ], [ true, %4 ]", out)
        self.assertNotIn("xor i1", out)

    def test_g6_trunc_mul_zext_i16_folds_to_mul_i16(self):
        ir = """define i16 @__start(i16 %0, i16 %1) {
  %3 = zext i16 %0 to i32
  %4 = zext i16 %1 to i32
  %5 = mul i32 %3, %4
  %6 = trunc i32 %5 to i16
  ret i16 %6
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("mul i16 %0, %1", out)
        self.assertNotIn("zext i16", out)

    def test_g6_fpext_select_half_const_folds_to_float(self):
        ir = """define float @__start(i1 %0) {
  %2 = select i1 %0, half 0xH3C00, half 0xH0000
  %3 = fpext half %2 to float
  ret float %3
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("select i1 %0, float 1.000000e+00, float 0.000000e+00", out)
        self.assertNotIn("fpext", out)

    def test_g1_const_arm_select_preserves_inner_select_for_multi_hop_fmul(self):
        """Regression for 02d5c4950ea6: G1 (!both_1use_bc) leaves dead i32 select
        until mid-step sweep so fold_select_value_equivalence does not over-fold."""
        ir = """define float @__start(i1 %0, float %1, float %2, float %3, float %4) {
  %6 = bitcast float %1 to i32
  %7 = select i1 %0, i32 %6, i32 0
  %8 = bitcast i32 %7 to float
  %9 = fmul nsz malinnan float %2, %8
  %10 = bitcast float %9 to i32
  %11 = select i1 %0, i32 %10, i32 %7
  %12 = bitcast i32 %11 to float
  %13 = fmul nsz malinnan float %12, 5.000000e-01
  %14 = fmul nsz malinnan float %13, %3
  %15 = select i1 %0, float %14, float %4
  ret float %15
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertNotIn("bitcast", out)
        self.assertIn("select i1 %0, float %1, float 0.000000e+00", out)

    def test_2h_static_use_snapshot_shared_phi_bitcast(self):
        """Regression for 6a57fd463f19: shared TailBC across two selects must use
        orig_uses_2h so the second select is not deferred into a later-iter PHI fold."""
        ir = """define float @__start(i1 %0, i1 %1, float %2, float %3, float %4) {
  %6 = bitcast float %2 to i32
  %7 = bitcast float %3 to i32
  %8 = bitcast float %4 to i32
  br i1 %1, label %9, label %16

9:
  %10 = fmul nsz malinnan float %2, 2.000000e+00
  %11 = fmul nsz malinnan float %3, 2.000000e+00
  %12 = fmul nsz malinnan float %4, 2.000000e+00
  %13 = bitcast float %10 to i32
  %14 = bitcast float %11 to i32
  %15 = bitcast float %12 to i32
  br label %16

16:
  %17 = phi i32 [ %6, %5 ], [ %13, %9 ]
  %18 = phi i32 [ %7, %5 ], [ %14, %9 ]
  %19 = phi i32 [ %8, %5 ], [ %15, %9 ]
  %20 = select i1 %0, i32 %19, i32 %18
  %21 = select i1 %0, i32 %18, i32 %17
  br i1 %1, label %22, label %23

22:
  br label %23

23:
  %24 = bitcast i32 %20 to float
  %25 = bitcast i32 %21 to float
  %26 = fadd nsz malinnan float %24, %25
  ret float %26
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertNotIn("bitcast", out)
        self.assertEqual(out.count("select i1 %0, float"), 2)


if __name__ == "__main__":
    unittest.main()
