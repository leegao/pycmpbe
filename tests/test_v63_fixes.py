"""Unit tests for Checkpoint v63: MaliIC Wave 13 (+7 exact shaders, 56/100 isolated)."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV63Fixes(unittest.TestCase):
    def test_fneg_fmul_placement_and_fmf_union(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 20, i32 4)
  %2 = fneg nsz malinnan float %1
  %3 = fmul nsz malinnan float %1, %2
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 24, i32 4)
  %5 = fneg nsz contract malinnan float %3
  %6 = call nsz malinnan float @llvm.fma.f32(float %4, float %2, float %5)
  %7 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 32, i32 8)
  %8 = bitcast i8 addrspace(1)* %7 to float addrspace(1)*
  store float %6, float addrspace(1)* %8, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        # New fmul must be emitted at the fneg site (after ld.uniform 24) with unioned `contract` FMF
        self.assertIn("fmul nsz contract malinnan float", out)
        self.assertLess(out.index("i32 24"), out.index("fmul nsz contract malinnan float"))

    def test_fold_op_into_phi_fpext_const_half(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %4
3: ; preds = %0
  br label %4
4: ; preds = %0, %3
  %5 = phi half [ 0xH3C00, %0 ], [ 0xH0000, %3 ]
  %6 = fpext half %5 to float
  %7 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %8 = bitcast i8 addrspace(1)* %7 to float addrspace(1)*
  store float %6, float addrspace(1)* %8, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("phi float [ 1.000000e+00, %0 ], [ 0.000000e+00, %3 ]", out)
        self.assertNotIn("fpext half", out)

    def test_fold_op_into_phi_fmul_nsz_const(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %5
3: ; preds = %0
  %4 = fadd nsz malinnan float %1, 1.000000e+00
  br label %5
5: ; preds = %0, %3
  %6 = phi float [ 0.000000e+00, %0 ], [ %4, %3 ]
  %7 = fmul nsz malinnan float %6, 2.550000e+02
  %8 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %9 = bitcast i8 addrspace(1)* %8 to float addrspace(1)*
  store float %7, float addrspace(1)* %9, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        # fmul should be materialized in block 3 before br label %5, not after phi in block 5
        b3, b5 = out.split("; preds = %0, %3")
        self.assertIn("fmul nsz malinnan float", b3)
        self.assertNotIn("fmul nsz malinnan float", b5)

    def test_sink_pure_call_unique_user_multi_operand(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = call nsz malinnan float @llvm.fma.f32(float %1, float 5.000000e-01, float %1)
  br i1 %2, label %4, label %8
4: ; preds = %0
  %5 = fmul nsz malinnan float %3, %3
  %6 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %7 = bitcast i8 addrspace(1)* %6 to float addrspace(1)*
  store float %5, float addrspace(1)* %7, align 4
  br label %8
8: ; preds = %0, %4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        # %3 has 2 operand uses inside the single fmul in block 4, so it must sink into block 4
        b0, b4 = out.split("; preds = %0\n", 1)
        self.assertNotIn("@llvm.fma.f32", b0)
        self.assertIn("@llvm.fma.f32", b4)

    def test_visit_branch_inst_single_use_fcmp_oge_to_ult(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan oge float %1, 1.000000e+00
  br i1 %2, label %4, label %3
3: ; preds = %0
  ret void
4: ; preds = %0
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("fcmp nsz contract malinnan ult float %1, 1.000000e+00", out)
        self.assertIn("br i1 %2, label %3, label %4", out)

    def test_2b_bitcast_phi_does_not_fold_const_only_select(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan olt float %1, 1.000000e+00
  %3 = select i1 %2, i32 1065353216, i32 0
  br i1 %2, label %4, label %6
4: ; preds = %0
  %5 = bitcast float %1 to i32
  br label %6
6: ; preds = %0, %4
  %7 = phi i32 [ %3, %0 ], [ %5, %4 ]
  %8 = bitcast i32 %7 to float
  %9 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %10 = bitcast i8 addrspace(1)* %9 to float addrspace(1)*
  store float %8, float addrspace(1)* %10, align 4
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %2, i32 1065353216, i32 0", out)
        self.assertIn("phi i32", out)


if __name__ == "__main__":
    unittest.main()
