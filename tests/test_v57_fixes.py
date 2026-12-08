"""Unit tests for Checkpoint v57 fixes (SimplifyCFG, GVN scalar PRE, MaliIC)."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_mali_uniform_allocation
from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


class TestV57Fixes(unittest.TestCase):
    def test_hoist_then_else_load_and_uniform_call(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  br i1 %1, label %2, label %8

2:                                                ; preds = %0
  %3 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 264, i32 62)
  %4 = getelementptr i8, i8 addrspace(1)* %3, i64 52
  %5 = bitcast i8 addrspace(1)* %4 to i32 addrspace(1)*
  %6 = load i32, i32 addrspace(1)* %5, align 4
  %7 = bitcast i32 %6 to float
  br label %14

8:                                                ; preds = %0
  %9 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 264, i32 62)
  %10 = getelementptr i8, i8 addrspace(1)* %9, i64 52
  %11 = bitcast i8 addrspace(1)* %10 to i32 addrspace(1)*
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = bitcast i32 %12 to float
  br label %14

14:                                               ; preds = %8, %2
  %15 = phi float [ %7, %2 ], [ %13, %8 ]
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("@llvm.bifrost.ld.uniform.p1i8"), 1)
        self.assertEqual(out.count("load i32"), 1)

    def test_gvn_scalar_pre_fadd_nsz_phi(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  br i1 %1, label %4, label %6

4:                                                ; preds = %0
  %5 = fmul nsz malinnan float %3, 2.000000e+00
  br label %6

6:                                                ; preds = %0, %4
  %7 = phi float [ %5, %4 ], [ 0.000000e+00, %0 ]
  br label %8

8:                                                ; preds = %6
  %9 = fadd nsz malinnan float %2, %7
  call void @llvm.bifrost.st.tile.f32(float %9)
  ret void
}
"""
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("= phi float "), 2)

    def test_mali_ic_abs_sext_i1_to_abs_i1_and_zext(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = select i1 %2, i32 -1, i32 0
  %4 = call i32 @llvm.abs.i32(i32 %3, i1 false)
  call void @llvm.bifrost.st.tile.i32(i32 %4)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("call i1 @llvm.abs.i1(", out)
        self.assertIn("zext i1 ", out)

    def test_mali_ic_fma_one_to_fadd(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call nsz malinnan float @llvm.fma.f32(float %1, float 1.000000e+00, float %2)
  call void @llvm.bifrost.st.tile.f32(float %3)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= fadd nsz malinnan float ", out)
        self.assertNotIn("@llvm.fma.f32", out)

    def test_mali_ic_fold_integer_typed_phi_web(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  %5 = bitcast float %3 to i32
  br i1 %1, label %6, label %8

6:                                                ; preds = %0
  %7 = bitcast float %4 to i32
  br label %8

8:                                                ; preds = %0, %6
  %9 = phi i32 [ %5, %0 ], [ %7, %6 ]
  %10 = select i1 %2, i32 %9, i32 %5
  %11 = bitcast i32 %10 to float
  call void @llvm.bifrost.st.tile.f32(float %11)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= phi float ", out)
        self.assertNotIn("bitcast", out)

    def test_mali_ic_mul_zext_add_to_select(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)
  %4 = zext i1 %1 to i32
  %5 = sub i32 1, %4
  %6 = mul i32 %5, %3
  %7 = mul i32 %4, %2
  %8 = add i32 %7, %6
  call void @llvm.bifrost.st.tile.i32(i32 %8)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= select i1 ", out)

    def test_mali_ic_mul_nuw_and_trunc_ashr16_to_lshr16(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = zext i16 %1 to i32
  %4 = ashr i32 %2, 16
  %5 = trunc i32 %4 to i16
  %6 = zext i16 %5 to i32
  %7 = mul i32 %3, %6
  call void @llvm.bifrost.st.tile.i32(i32 %7)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= lshr i32 ", out)
        self.assertIn("= mul nuw i32 ", out)


    def test_lsv_vectorizes_contiguous_uniform_f32_with_dup_lanes(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %6 = fadd nsz malinnan float %1, %2
  %7 = fadd nsz malinnan float %3, %4
  %8 = fadd nsz malinnan float %6, %5
  %9 = fadd nsz malinnan float %7, %8
  call void @llvm.bifrost.st.tile.f32(float %9)
  ret void
}
"""
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.ld.uniform.v4f32(i32 0, i32 0, i32 4)", out)
        self.assertEqual(out.count("extractelement <4 x float> %1, i64 1"), 2)

    def test_mali_ic_dedup_ld_uniform_extractelements_only_dup_lanes(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call <4 x float> @llvm.bifrost.ld.uniform.v4f32(i32 0, i32 16, i32 4)
  %2 = extractelement <4 x float> %1, i64 3
  %3 = extractelement <4 x float> %1, i64 2
  %4 = extractelement <4 x float> %1, i64 1
  %5 = extractelement <4 x float> %1, i64 1
  %6 = extractelement <4 x float> %1, i64 0
  %7 = extractelement <4 x float> %1, i64 0
  %8 = fadd nsz malinnan float %2, %3
  %9 = fadd nsz malinnan float %4, %5
  %10 = fadd nsz malinnan float %6, %7
  %11 = fadd nsz malinnan float %8, %9
  %12 = fadd nsz malinnan float %11, %10
  call void @llvm.bifrost.st.tile.f32(float %12)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # Duplicated lanes 0, 1 hoisted in reverse last-use order (0 then 1); single lanes 3, 2 stay in place
        lanes = [int(l.split("i64 ")[1]) for l in out.splitlines() if "extractelement <4 x float>" in l]
        self.assertEqual(lanes, [0, 1, 3, 2])

    def test_simplifycfg_speculates_clamp_pair_on_fcmp_diamond(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  br i1 %2, label %6, label %3

3:                                                ; preds = %0
  %4 = call float @llvm.maxnum.f32(float %1, float 0.000000e+00)
  %5 = call float @llvm.minnum.f32(float %4, float 1.000000e+00)
  br label %6

6:                                                ; preds = %0, %3
  %7 = phi float [ 0.000000e+00, %0 ], [ %5, %3 ]
  call void @llvm.bifrost.st.tile.f32(float %7)
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 ", out)
        self.assertNotIn("phi float", out)

    def test_find_best_block_hoists_const_st_cvt_f16_postorder(self) -> None:
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  br i1 %1, label %2, label %3

2:                                                ; preds = %0
  br label %3

3:                                                ; preds = %0, %2
  %4 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %5 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %4, i32 0, i32 8, i32 3)
  %6 = extractelement <3 x i32> %5, i64 0
  %7 = extractelement <3 x i32> %5, i64 1
  %8 = insertelement <2 x i32> undef, i32 %6, i64 0
  %9 = insertelement <2 x i32> %8, i32 %7, i64 1
  %10 = bitcast <2 x i32> %9 to i64
  %11 = inttoptr i64 %10 to half addrspace(9)*
  %12 = extractelement <3 x i32> %5, i64 2
  call void @llvm.bifrost.st.cvt.f16.p9f16(half 0xH3C00, half addrspace(9)* %11, i32 %12), !tbaa !1
  ret void
}
"""
        out, changed = run_mali_uniform_allocation(ir)
        self.assertTrue(changed)
        # Inserted into entry block before br i1 %1
        br_pos = out.index("br i1 %1")
        st_pos = out.index("@llvm.bifrost.st.cvt.f16.p9f16")
        self.assertLess(st_pos, br_pos)


if __name__ == "__main__":
    unittest.main()
