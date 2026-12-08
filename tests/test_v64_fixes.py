"""Unit tests for Checkpoint v64: GVNPass:2 bool equality propagation + MaliIC Wave 14."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV64Fixes(unittest.TestCase):
    def test_gvn_propagate_bool_equality_into_or_and_select(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz malinnan ogt float %1, 0.000000e+00
  br i1 %2, label %8, label %3

3:                                                ; preds = %0
  %4 = fcmp nsz malinnan olt float %1, -1.000000e+00
  %5 = or i1 %4, %2
  %6 = select i1 %2, float 1.000000e+00, float %1
  br i1 %5, label %8, label %7

7:                                                ; preds = %3
  %9 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %10 = bitcast i8 addrspace(1)* %9 to float addrspace(1)*
  store float %6, float addrspace(1)* %10, align 4
  br label %8

8:                                                ; preds = %0, %3, %7
  ret void
}
"""
        out, ch = run_gvn_pass(ir)
        self.assertTrue(ch)
        self.assertNotIn("or i1", out)
        self.assertNotIn("select i1", out)

    def test_mali_ic_dead_phi_swept(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %4
3: ; preds = %0
  br label %4
4: ; preds = %0, %3
  %5 = phi float [ 0.000000e+00, %0 ], [ %1, %3 ]
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertNotIn("= phi float", out)

    def test_mali_ic_h1f_fneg_select_placement_at_fsub(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = fneg nsz contract malinnan float %1
  %4 = select i1 %2, float %3, float %1
  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %6 = fsub nsz malinnan float 5.000000e-01, %4
  %7 = fadd nsz malinnan float %6, %5
  %8 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %9 = bitcast i8 addrspace(1)* %8 to float addrspace(1)*
  store float %7, float addrspace(1)* %9, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        # fneg + select must be placed AFTER ld.uniform 8 (at the fsub/fadd site)
        self.assertLess(out.index("i32 8"), out.index("fneg nsz contract malinnan float"))
        self.assertLess(out.index("fneg nsz contract malinnan float"), out.index("select contract malinnan i1"))

    def test_mali_ic_demorgan_chained_and_not(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = call i1 @llvm.bifrost.isnan.i1.f32(float %1)
  %3 = call i1 @llvm.bifrost.isnan.i1.f32(float %1)
  %4 = xor i1 %2, true
  %5 = xor i1 %3, true
  %6 = and i1 %4, %5
  %7 = select i1 %6, float 5.000000e-01, float %1
  %8 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %9 = bitcast i8 addrspace(1)* %8 to float addrspace(1)*
  store float %7, float addrspace(1)* %9, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("or i1", out)
        self.assertNotIn("xor i1", out)


if __name__ == "__main__":
    unittest.main()
