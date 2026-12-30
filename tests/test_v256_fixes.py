"""Unit tests for Checkpoint v256 MaliIC parity fixes (Batches 10-13)."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV256Fixes(unittest.TestCase):
    """Targeted regression tests for Checkpoint v256 MaliIC rules."""

    def test_fold_op_into_phi_not_and_select_const(self):
        """foldOpIntoPhi on single-use i1 PHI -> xor true -> select const (3090b2021a0b)."""
        ir = """\
define void @f(float %0, float %1, i1 %2) {
  br i1 %2, label %4, label %6

4:                                                ; preds = %3
  %5 = fcmp nsz malinnan une float %0, %1
  br label %6

6:                                                ; preds = %4, %3
  %7 = phi i1 [ false, %3 ], [ %5, %4 ]
  %8 = xor i1 %7, true
  %9 = select i1 %8, float 1.000000e+00, float 0.000000e+00
  call void @use_f(float %9)
  ret void
}

declare void @use_f(float)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fcmp nsz malinnan oeq float", out)
        self.assertIn("phi float [ 1.000000e+00,", out)
        self.assertNotIn("phi i1", out)

    def test_bitcast_select_icmp_zero_before_fold_select_op_op(self):
        """bitcast float (select (icmp ...), 0.0, X) to i32 folds before outer select (04f1c28aec39)."""
        ir = """\
define void @f(i32 %0, float %1, float %2, i1 %3) {
  %5 = icmp ne i32 %0, 0
  %6 = select nsz malinnan i1 %5, float 0.000000e+00, float %1
  %7 = bitcast float %6 to i32
  %8 = bitcast float %2 to i32
  %9 = select i1 %3, i32 %7, i32 %8
  %10 = bitcast i32 %9 to float
  call void @use_i(i32 %9)
  call void @use_f(float %10)
  ret void
}

declare void @use_i(i32)
declare void @use_f(float)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("bitcast float %1 to i32", out)
        self.assertIn("select i1 %5, i32 %6, i32 0", out)

    def test_no_fold_select_sext_i1_feeding_icmp(self):
        """Preserve select(C, sext i1 A, sext i1 B) when feeding icmp eq -1 (04f1c28aec39)."""
        ir = """\
define i1 @f(i1 %0, float %1, float %2) {
  %4 = fcmp nsz malinnan ogt float %1, %2
  %5 = sext i1 %4 to i32
  %6 = fcmp nsz malinnan oeq float %1, 0.000000e+00
  %7 = sext i1 %6 to i32
  %8 = select i1 %0, i32 %5, i32 %7
  %9 = icmp eq i32 %8, -1
  ret i1 %9
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("sext i1", out)
        self.assertIn("icmp eq i32", out)

    def test_no_two_hop_fmul_fneg_select_value_equiv(self):
        """Do not substitute inner select through 2-hop fmul(fneg(select)) (6cf6a57e365d)."""
        ir = """\
define float @f(i1 %0, float %1, float %2, float %3, float %4) {
  %6 = select i1 %0, float %1, float %2
  %7 = fneg nsz contract malinnan float %6
  %8 = fmul nsz malinnan float %3, %7
  %9 = select i1 %0, float %8, float %4
  ret float %9
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fneg nsz contract malinnan float %6", out)

    def test_simplify_constant_phi_cycle(self):
        """Simplify self-referential PHI cycle whose only external value is false (4a7ab81b2e74)."""
        ir = """\
define i1 @f(i1 %0) {
  br label %2

2:                                                ; preds = %1, %4
  %3 = phi i1 [ false, %1 ], [ %5, %4 ]
  br i1 %0, label %4, label %6

4:                                                ; preds = %2
  %5 = phi i1 [ %3, %2 ]
  br label %2

6:                                                ; preds = %2
  ret i1 %3
}
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("phi i1", out)
        self.assertIn("ret i1 false", out)

    def test_shufflevector_const_2lane_scalarize(self):
        """Scalarize shufflevector <2 x half> <const, const>, %v, <0, 3> (4a7ab81b2e74)."""
        ir = """\
define void @__start() {
  %1 = call i32 @get_i()
  %2 = bitcast i32 %1 to <2 x half>
  %3 = shufflevector <2 x half> <half 0xH3C00, half 0xH3C00>, <2 x half> %2, <2 x i32> <i32 0, i32 3>
  %4 = bitcast <2 x half> %3 to i32
  call void @use_i(i32 %4)
  ret void
}

declare i32 @get_i()
declare void @use_i(i32)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("extractelement <2 x half>", out)
        self.assertIn("insertelement <2 x half> <half 0xH3C00, half undef>", out)
        self.assertNotIn("shufflevector", out)

    def test_fmul_select_neg1_pos1_to_xor_signbit(self):
        """MaliInstCombiner::visitFMul: fmul (select C, -1.0, 1.0), X -> xor signbit (ff0927911dd9)."""
        ir = """\
define float @f(i1 %0, float %1) {
  %3 = select i1 %0, float -1.000000e+00, float 1.000000e+00
  %4 = fmul nsz malinnan float %3, %1
  ret float %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %0, i32 -2147483648, i32 0", out)
        self.assertIn("xor i32", out)
        self.assertNotIn("fmul", out)

    def test_icmp_and_pow2_canonicalize(self):
        """icmp ne (and X, Pow2), Pow2 -> icmp eq (and X, Pow2), 0."""
        ir = """\
define i1 @f(i32 %0) {
  %2 = and i32 %0, 512
  %3 = icmp ne i32 %2, 512
  ret i1 %3
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp eq i32 %2, 0", out)


if __name__ == "__main__":
    unittest.main()
