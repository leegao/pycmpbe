"""Unit tests for Checkpoint v62: LSV 93/93 (100%) and MaliIC Wave 12 transforms."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV62Fixes(unittest.TestCase):
    def test_lsv_as0_alloca_v3f32_stores(self) -> None:
        ir = """define void @__start() {
  %1 = alloca [512 x i8], align 16
  %2 = bitcast [512 x i8]* %1 to float*
  store float 1.000000e+00, float* %2, align 16
  %3 = getelementptr inbounds [512 x i8], [512 x i8]* %1, i64 0, i64 4
  %4 = bitcast i8* %3 to float*
  store float 2.000000e+00, float* %4, align 4
  %5 = getelementptr inbounds [512 x i8], [512 x i8]* %1, i64 0, i64 8
  %6 = bitcast i8* %5 to float*
  store float 3.000000e+00, float* %6, align 8
  ret void
}
"""
        out, ch = run_mali_load_store_vectorizer(ir)
        self.assertTrue(ch)
        self.assertIn("bitcast [512 x i8]* %1 to i8*", out)
        self.assertIn("store <3 x float>", out)
        self.assertNotIn("store float ", out)

    def test_lsv_as3_const_store_with_alias_metadata(self) -> None:
        ir = """@_53 = internal addrspace(3) global [4096 x i8] undef, align 4

define void @__start(float %a, float %b) {
  store float %a, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i64 0, i64 4) to float addrspace(3)*), align 4, !alias.scope !1
  store float %b, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i64 0, i64 8) to float addrspace(3)*), align 4, !alias.scope !1
  ret void
}
"""
        out, ch = run_mali_load_store_vectorizer(ir)
        self.assertTrue(ch)
        self.assertIn("store <2 x float>", out)

    def test_mali_ic_fcmp_fabs_zero(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = call nsz contract malinnan float @llvm.fabs.f32(float %1)
  %3 = fcmp nsz contract malinnan oeq float %2, 0.000000e+00
  call void @llvm.bifrost.discard(i1 %3)
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("fcmp nsz contract malinnan oeq float %1, 0.000000e+00", out)

    def test_mali_ic_sext_i1_icmp_ne_zero_and_idempotent_or(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = sext i1 %2 to i32
  %4 = icmp ne i32 %3, 0
  %5 = or i1 %2, %4
  call void @llvm.bifrost.discard(i1 %5)
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertNotIn("sext i1", out)
        self.assertNotIn("or i1", out)

    def test_mali_ic_shl_into_select_and_2hop_equiv(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)
  %3 = icmp eq i32 %1, %2
  %4 = and i32 %1, 1048575
  %5 = select i1 %3, i32 %4, i32 %1
  %6 = add i32 %5, %2
  %7 = shl i32 %6, 4
  %8 = select i1 %3, i32 %7, i32 0
  %9 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %10 = bitcast i8 addrspace(1)* %9 to i32 addrspace(1)*
  store i32 %8, i32 addrspace(1)* %10, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertEqual(out.count(" = select "), 1)

    def test_mali_ic_or_into_select_const(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = select i1 %2, i32 0, i32 %1
  %4 = or i32 %3, 232
  %5 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %6 = bitcast i8 addrspace(1)* %5 to i32 addrspace(1)*
  store i32 %4, i32 addrspace(1)* %6, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("or i32 %1, 232", out)
        self.assertIn("select i1 %2, i32 232,", out)

    def test_mali_ic_pack16_simplify_demanded_bits_and_tz_add(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %2 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 8, i32 2)
  %3 = zext i16 %2 to i32
  %4 = shl i32 %1, 16
  %5 = or i32 %4, %3
  %6 = lshr i32 %5, 16
  %7 = trunc i32 %6 to i16
  %8 = shl i32 %5, 16
  %9 = zext i16 %7 to i32
  %10 = add i32 %8, %9
  %11 = shl i32 %10, 4
  %12 = add i32 %11, 452
  %13 = lshr i32 %12, 2
  %14 = zext i32 %13 to i64
  %15 = shl i64 %14, 2
  %16 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %17 = getelementptr i8, i8 addrspace(1)* %16, i64 %15
  %18 = bitcast i8 addrspace(1)* %17 to i32 addrspace(1)*
  store i32 1, i32 addrspace(1)* %18, align 4
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("shl nuw i32", out)
        self.assertNotIn("shl i64", out)

    def test_mali_ic_lifo_operand_sinking(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 368, i32 4)
  %4 = fmul nsz malinnan float %1, %3
  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 372, i32 4)
  %6 = call nsz malinnan float @llvm.fma.f32(float %1, float %5, float %4)
  br i1 %2, label %7, label %11
7: ; preds = %0
  %8 = fadd nsz malinnan float %6, 1.000000e+00
  %9 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 16, i32 8)
  %10 = bitcast i8 addrspace(1)* %9 to float addrspace(1)*
  store float %8, float addrspace(1)* %10, align 4
  br label %11
11: ; preds = %0, %7
  ret void
}
"""
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        # Block labels are renumbered by the pass (7: -> 3:), so anchor
        # on the branch instead of the original label.
        b7 = out[out.index("br i1"):]
        self.assertLess(b7.index("i32 372"), b7.index("i32 368"))
        self.assertLess(b7.index("i32 368"), b7.index("fmul "))


if __name__ == "__main__":
    unittest.main()
