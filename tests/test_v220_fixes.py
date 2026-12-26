"""Regression tests for Checkpoint v220 MaliIC (occ=1) parity fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV220MaliICFixes(unittest.TestCase):
    """Targeted unit tests for the 7 Checkpoint v220 MaliIC fixes."""

    def test_fpext_half_nested_select_and_two_const_select_preserved(self):
        """fpext half of a 2-const select or nested select must stay in half domain."""
        ir_two_const = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = and i32 %1, 1
  %3 = icmp ne i32 %2, 0
  %4 = xor i1 %3, true
  %5 = select i1 %3, half 0xH4000, half 0xH0000
  %6 = select i1 %4, half 0xHC000, half %5
  %7 = fpext half %6 to float
  call void @llvm.bifrost.st.uniform.f32(float %7, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir_two_const)
        self.assertTrue(changed)
        self.assertIn("select i1 ", out)
        self.assertIn("half 0xHC000, half 0xH4000", out)
        self.assertIn("fpext half ", out)
        self.assertNotIn("float -2.000000e+00", out)

        ir_nested = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ogt float %1, 1.000000e+00
  %4 = fcmp nsz contract malinnan oge float %2, 0.000000e+00
  %5 = select i1 %4, half 0xH3C00, half 0xH0000
  %6 = select i1 %3, half 0xH0000, half %5
  %7 = fpext half %6 to float
  call void @llvm.bifrost.st.uniform.f32(float %7, i32 0)
  ret void
}
"""
        out_n, _ = run_mali_ic(ir_nested)
        self.assertIn("half 0xH3C00, half 0xH0000", out_n)
        self.assertIn("fpext half ", out_n)

    def test_fold_xor_and_select_into_phi(self):
        """xor i1 %phi, true and select i1 %phi, 1.0, 0.0 fold into PHI (8820dc02ab08)."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  br i1 %3, label %4, label %7

4:                                                ; preds = %0
  %5 = fcmp nsz contract malinnan oeq float %1, %2
  %6 = xor i1 %5, true
  br label %7

7:                                                ; preds = %0, %4
  %8 = phi i1 [ false, %0 ], [ %6, %4 ]
  %9 = xor i1 %8, true
  %10 = select i1 %9, float 1.000000e+00, float 0.000000e+00
  call void @llvm.bifrost.st.uniform.f32(float %10, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ 1.000000e+00, %0 ]", out)
        self.assertNotIn("xor i1 ", out)

    def test_fold_icmp_neg_sext_i1(self):
        """icmp eq (sub 0, sext i1 A), (sub 0, sext i1 B) folds to fcmp inverse + xor i1."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ole float %1, %2
  %4 = select i1 %3, i32 -1, i32 0
  %5 = sub i32 0, %4
  %6 = fcmp nsz contract malinnan olt float %1, 1.000000e+00
  %7 = select i1 %6, i32 -1, i32 0
  %8 = sub i32 0, %7
  %9 = icmp eq i32 %8, %5
  %10 = select i1 %9, float %1, float %2
  call void @llvm.bifrost.st.uniform.f32(float %10, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz contract malinnan uge float ", out)
        self.assertIn("xor i1 ", out)
        self.assertNotIn("sub nsw i32 0", out)
        self.assertNotIn("sext i1 ", out)

    def test_sink_multiuse_bitcast_i32_to_float_and_cos_gles(self):
        """Multi-use bitcast i32->float used by selects and cos.gles sink into single-pred succ."""
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00
  %4 = bitcast i32 %1 to float
  %5 = call nsz contract malinnan float @llvm.bifrost.cos.gles.f32(float %2)
  br i1 %3, label %6, label %10

6:                                                ; preds = %0
  %c2 = fcmp nsz contract malinnan ogt float %2, 1.000000e+00
  %7 = select i1 %c2, float %5, float %4
  %8 = select i1 %c2, float %7, float %4
  call void @llvm.bifrost.st.uniform.f32(float %8, i32 0)
  br label %10

10:                                               ; preds = %0, %6
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        pre_br, post_br = out.split("br i1 ", 1)
        self.assertNotIn("bitcast i32 ", pre_br)
        self.assertNotIn("@llvm.bifrost.cos.gles.f32", pre_br)
        self.assertIn("bitcast i32 ", post_br)
        self.assertIn("@llvm.bifrost.cos.gles.f32", post_br)

    def test_br_xor_multiuse_or_duplicates_or_and_preserves_fmf_select_bitcast(self):
        """br(xor(multi-use or)) duplicates `or i1`, and FMF float select keeps bitcast."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ole float %1, 1.000000e+00
  %4 = fcmp nsz contract malinnan ole float %2, 1.000000e+00
  %5 = or i1 %4, %3
  %6 = xor i1 %5, true
  %7 = select i1 %5, float %1, float %2
  call void @llvm.bifrost.st.uniform.f32(float %7, i32 0)
  br i1 %6, label %8, label %11

8:                                                ; preds = %0
  %9 = select nsz contract malinnan i1 %3, float 1.000000e+00, float 0.000000e+00
  %10 = bitcast float %9 to i32
  call void @llvm.bifrost.st.uniform.i32(i32 %10, i32 0)
  br label %11

11:                                               ; preds = %0, %8
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count(" = or i1 "), 2)
        self.assertIn("select nsz contract malinnan i1 ", out)
        self.assertIn("bitcast float ", out)

    def test_fmul_multiuse_select_bitcast_commute(self):
        """fmul (bitcast (multi-use select)), (bitcast (single-use select)) commutes in pre-pass."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)
  %4 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 12, i32 4)
  %5 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %6 = call nsz malinnan float @llvm.fma.f32(float %1, float %2, float %2)
  %7 = bitcast float %6 to i32
  %8 = select i1 %5, i32 %7, i32 %3
  %9 = bitcast i32 %8 to float
  %10 = call nsz malinnan float @llvm.bifrost.recip.fast.f32(float %1)
  %11 = bitcast float %10 to i32
  %12 = select i1 %5, i32 %11, i32 %4
  %13 = bitcast i32 %12 to float
  %14 = fmul nsz malinnan float %9, %13
  %15 = bitcast float %14 to i32
  %16 = select i1 %5, i32 %15, i32 %8
  %17 = bitcast i32 %16 to float
  call void @llvm.bifrost.st.uniform.f32(float %17, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # recip (%10 -> earlier RHS) should appear as LHS of fmul after swap
        fma_reg = None
        recip_reg = None
        fmul_line = None
        for line in out.splitlines():
            s = line.strip()
            if "@llvm.fma.f32" in s:
                fma_reg = s.split()[0]
            elif "@llvm.bifrost.recip.fast.f32" in s:
                recip_reg = s.split()[0]
            elif " = fmul " in s:
                fmul_line = s
        self.assertIsNotNone(fma_reg)
        self.assertIsNotNone(recip_reg)
        self.assertIsNotNone(fmul_line)
        self.assertIn(f"float {recip_reg}, {fma_reg}", fmul_line)


if __name__ == "__main__":
    unittest.main()
