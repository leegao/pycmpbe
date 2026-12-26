import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV222Fixes(unittest.TestCase):
    def test_bit0_mask_select_emits_sub_nsw_zero(self):
        """Bit-0 mask select (and X, 1 != 0 ? -1 : 0) lowers to `sub nsw i32 0, %and`."""
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %2 = and i32 %1, 1
  %3 = icmp ne i32 %2, 0
  %4 = select i1 %3, i32 -1, i32 0
  call void @llvm.bifrost.st.uniform.i32(i32 %4, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("sub nsw i32 0,", out)
        self.assertNotIn("shl i32", out)
        self.assertNotIn("ashr i32", out)

    def test_fold_select_bitcast_op_op_skips_phi_used_select(self):
        """Multi-use select feeding a PHI must not be rewritten into bitcast(select float)."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz contract malinnan olt float %1, %2
  %5 = fcmp nsz contract malinnan olt float %2, %3
  %6 = bitcast float %1 to i32
  br i1 %4, label %7, label %11

7:                                                ; preds = %0, %11
  %8 = phi i32 [ %6, %0 ], [ %14, %11 ]
  call void @llvm.bifrost.st.uniform.i32(i32 %8, i32 0, i32 0, i32 0)
  ret void

11:                                               ; preds = %0
  %12 = call nsz malinnan float @llvm.bifrost.recip.fast.f32(float %2)
  %13 = bitcast float %12 to i32
  %14 = select i1 %5, i32 %13, i32 %6
  %15 = bitcast i32 %14 to float
  %16 = fmul nsz malinnan float %15, %3
  call void @llvm.bifrost.st.uniform.f32(float %16, i32 0, i32 4, i32 4)
  br label %7
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("= phi i32", out)
        self.assertIn("= select i1", out)

    def test_section_2h_nested_same_cond_float_select_ssa_arm(self):
        """Section 2h simplifies select c, f2i(A), f2i(select c, B, %ssa) -> bitcast(select c, A, %ssa)."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan olt float %1, %2
  %4 = select i1 %3, float 5.000000e-01, float %2
  %5 = call nsz malinnan float @llvm.fma.f32(float %1, float 5.000000e-01, float %4)
  %6 = bitcast float %5 to i32
  %7 = bitcast float %4 to i32
  %8 = select i1 %3, i32 %6, i32 %7
  call void @llvm.bifrost.st.uniform.i32(i32 %8, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %3, float %5, float %2", out)

    def test_sve_matches_inverted_cond_and_preserves_2hop_bitcast(self):
        """_fold_select_value_equivalence handles negated select condition without 2-hop bitcast lookthrough."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz contract malinnan olt float %1, %2
  %5 = xor i1 %4, true
  %6 = select i1 %4, float %3, float %2
  %7 = fmul nsz malinnan float %1, %6
  %8 = select i1 %5, float %7, float 1.000000e+00
  call void @llvm.bifrost.st.uniform.f32(float %8, i32 0, i32 0, i32 4)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %1, %2", out)


if __name__ == "__main__":
    unittest.main()
