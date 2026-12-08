"""Unit tests for Checkpoint v61 fixes (MaliIC Wave 11 + LSV 92/93)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestCheckpointV61Fixes(unittest.TestCase):
    def test_mali_ic_sink_not_into_and_branch_swap(self) -> None:
        """InstCombinerImpl::sinkNotIntoOtherHandOfAndOrOr (0x22a37c0) + visitBranchInst swap."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = xor i1 %1, true
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %4 = fcmp nsz contract malinnan ogt float %3, 0.000000e+00
  %5 = and i1 %2, %4
  br i1 %5, label %6, label %7

6:                                                ; preds = %0
  call void @llvm.bifrost.st.f32(float %3)
  ret void

7:                                                ; preds = %0
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz contract malinnan ule float", out)
        self.assertIn("= or i1 %1, ", out)
        self.assertNotIn("xor i1", out)

    def test_mali_ic_bitcast_float_select_zero_to_i32(self) -> None:
        """InstCombinerImpl::visitBitCast pushes float->i32 into single-use select(c, 0.0, x)."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = select i1 %1, float 0.000000e+00, float %2
  %4 = bitcast float %3 to i32
  call void @llvm.bifrost.st.i32(i32 %4)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= bitcast float %2 to i32", out)
        self.assertIn("= select i1 %1, i32 0, i32 %3", out)

    def test_mali_ic_visit_fpext_half_select_chain(self) -> None:
        """InstCombinerImpl::visitFPExt folds half->float through constant-armed select chain."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 4, i32 4)
  %3 = select i1 %1, half 0xHBC00, half 0xH0000
  %4 = select i1 %2, half 0xH3C00, half %3
  %5 = fpext half %4 to float
  call void @llvm.bifrost.st.f32(float %5)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %1, float -1.000000e+00, float 0.000000e+00", out)
        self.assertIn("select i1 %2, float 1.000000e+00, float %3", out)
        self.assertNotIn("fpext", out)

    def test_mali_ic_sext_lshr_and_shl_zext_lshr_collapse(self) -> None:
        """visitSExt(lshr x, k>=1) -> zext and shl(zext(lshr x, k), k) -> zext x when tz(x) >= k."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = shl i32 %1, 4
  %3 = lshr i32 %2, 2
  %4 = sext i32 %3 to i64
  %5 = shl i64 %4, 2
  call void @llvm.bifrost.st.i64(i64 %5)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= zext i32 %2 to i64", out)
        self.assertNotIn("sext", out)
        self.assertNotIn("lshr", out)

    def test_mali_ic_trunc_mul_zext_i16(self) -> None:
        """visitTrunc narrows trunc i32 (mul i32 (zext i16 a), (zext i16 b)) to mul i16 a, b."""
        ir = """define void @__start() #0 {
  %1 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 0, i32 4)
  %2 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 4, i32 4)
  %3 = zext i16 %1 to i32
  %4 = zext i16 %2 to i32
  %5 = mul nuw i32 %3, %4
  %6 = trunc i32 %5 to i16
  call void @llvm.bifrost.st.i16(i16 %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= mul i16 %1, %2", out)
        self.assertNotIn("zext", out)

    def test_lsv_as1_mixed_float_i32_loads(self) -> None:
        """LSV vectorizes adjacent addrspace(1) float + i32 loads into <2 x i32> + bitcast."""
        ir = """define void @__start() #0 {
  %1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %2 = getelementptr i8, i8 addrspace(1)* %1, i64 64
  %3 = bitcast i8 addrspace(1)* %2 to float addrspace(1)*
  %4 = load float, float addrspace(1)* %3, align 4
  %5 = getelementptr i8, i8 addrspace(1)* %1, i64 68
  %6 = bitcast i8 addrspace(1)* %5 to i32 addrspace(1)*
  %7 = load i32, i32 addrspace(1)* %6, align 4
  call void @llvm.bifrost.st.f32(float %4)
  call void @llvm.bifrost.st.i32(i32 %7)
  ret void
}
"""
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertIn("load <2 x i32>, <2 x i32> addrspace(1)*", out)
        self.assertIn("= bitcast i32 ", out)

    def test_lsv_as3_const_gep_stores(self) -> None:
        """LSV vectorizes contiguous addrspace(3) constant-expression GEP stores into <4 x float>."""
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  store float %4, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i64 0, i64 16) to float addrspace(3)*), align 4
  store float %3, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i64 0, i64 12) to float addrspace(3)*), align 4
  store float %2, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i64 0, i64 8) to float addrspace(3)*), align 4
  store float %1, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i64 0, i64 4) to float addrspace(3)*), align 4
  ret void
}
"""
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertIn("store <4 x float>", out)
        self.assertIn("i32 0, i64 4) to <4 x float> addrspace(3)*), align 4", out)

    def test_lsv_overlapping_v2i16_to_v3i16(self) -> None:
        """LSV merges overlapping ld.uniform.v2i16 at off and off+2 into ld.uniform.v3i16."""
        ir = """define void @__start() #0 {
  %1 = call <2 x i16> @llvm.bifrost.ld.uniform.v2i16(i32 4, i32 70, i32 62)
  %2 = call <2 x i16> @llvm.bifrost.ld.uniform.v2i16(i32 4, i32 68, i32 62)
  call void @llvm.bifrost.st.v2i16(<2 x i16> %1)
  call void @llvm.bifrost.st.v2i16(<2 x i16> %2)
  ret void
}
"""
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.ld.uniform.v3i16(i32 4, i32 68, i32 62)", out)
        self.assertNotIn("ld.uniform.v2i16", out)


if __name__ == "__main__":
    unittest.main()
