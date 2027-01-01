"""Unit tests for Checkpoint v285 C++ pyllvm MaliIC transforms.

Covers the 5 general upstream LLVM / MaliIC transforms implemented natively in
`mali_r54p3_cmpbe/pyllvm/cpp/mali_ic_native.cpp`:
  1. `fold_icmp_neg_sext_i1`: `icmp eq/ne (sub 0, (sext i1 X)), 0|1` -> `X` / `not X`
  2. `fold_forward_demorgan_pre`: `not(or/and (not A), (not B))` with dead pure users
     and `only_used_when_cond_true` select-equivalence tie-breaker
  3. `fold_fmul_select_one_zero` / `_post`: cross-BB single-use `select C, 0.0|1.0`
     folded into `fmul nsz malinnan`
  4. `fold_select_under_same_cond`: backward `foldSelectValueEquivalence` through
     pure single-use FP `fmul` chains into `select C, RootBO, ConstantFP`
  5. `canonicalize_vec_index_i64`: native C++ `extractelement`/`insertelement`
     constant index `i32` -> `i64` canonicalization
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV285MaliICNativeFixes(unittest.TestCase):
    def test_icmp_neg_sext_i1_eq_1(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan ogt float %1, %2
  %4 = select i1 %3, i32 -1, i32 0
  %5 = sub i32 0, %4
  %6 = icmp eq i32 %5, 1
  %7 = select i1 %6, float %1, float %2
  call void @llvm.bifrost.st.cvt.f32(float %7, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("sext i1", out)
        self.assertNotIn("sub", out)
        self.assertNotIn("icmp eq", out)
        self.assertIn("fcmp nsz malinnan ogt float %1, %2", out)

    def test_icmp_neg_sext_i1_eq_0_inverts_cmp(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan ogt float %1, %2
  %4 = select i1 %3, i32 -1, i32 0
  %5 = sub i32 0, %4
  %6 = icmp eq i32 %5, 0
  %7 = select i1 %6, float %1, float %2
  call void @llvm.bifrost.st.cvt.f32(float %7, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("sext i1", out)
        self.assertNotIn("sub", out)
        self.assertIn("fcmp nsz malinnan ule float %1, %2", out)

    def test_forward_demorgan_with_dead_pure_user(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = icmp sgt i32 %1, 5
  %4 = icmp slt i32 %2, 3
  %5 = xor i1 %3, true
  %6 = xor i1 %4, true
  %7 = or i1 %5, %6
  %8 = select i1 %7, i32 -1, i32 0
  %9 = xor i1 %7, true
  %10 = select i1 %9, i32 %1, i32 %2
  call void @llvm.bifrost.st.cvt.i32(i32 %10, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("xor i1", out)
        self.assertNotIn("i32 -1, i32 0", out)
        self.assertIn("and i1", out)

    def test_fmul_select_one_zero_cross_bb(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = select i1 %1, float 1.000000e+00, float 0.000000e+00
  br label %4

4:                                                ; preds = %0
  %5 = fmul nsz malinnan float %2, %3
  call void @llvm.bifrost.st.cvt.f32(float %5, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("fmul", out)
        self.assertIn("select nsz malinnan i1 %2, float %3, float 0.000000e+00", out)

    def test_select_value_equivalence_backward_fmul_chain(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  %5 = select i1 %1, float %2, float %3
  %6 = fmul nsz malinnan float %5, %4
  %7 = select i1 %1, float %6, float 0.000000e+00
  call void @llvm.bifrost.st.cvt.f32(float %7, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %2, %3", out)
        self.assertEqual(out.count("select i1"), 1)

    def test_select_value_equivalence_control_same_operand_fmul(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = select i1 %1, float %2, float %3
  %5 = fmul nsz malinnan float %4, %4
  %6 = select i1 %1, float %5, float 0.000000e+00
  %7 = fadd nsz malinnan float %6, %4
  call void @llvm.bifrost.st.cvt.f32(float %7, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("ret void", out)
        # Multi-use %4 remains alive for %7 = fadd while %5 uses %2.
        self.assertIn("= select i1 %1, float %2, float %3", out)
        self.assertIn("= fadd nsz malinnan float %6, %4", out)

    def test_canonicalize_vec_index_i64(self) -> None:
        ir = """define void @__start() {
  %1 = call <4 x float> @llvm.bifrost.ld.uniform.v4f32(i32 0, i32 0, i32 4)
  %2 = extractelement <4 x float> %1, i32 2
  %3 = insertelement <4 x float> %1, float %2, i32 1
  %4 = extractelement <4 x float> %3, i32 0
  call void @llvm.bifrost.st.cvt.f32(float %4, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("extractelement <4 x float> %1, i64 0", out)


if __name__ == "__main__":
    unittest.main()
