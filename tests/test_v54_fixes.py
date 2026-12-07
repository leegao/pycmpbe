"""Unit tests for Checkpoint v54 upstream MaliIndexAllocation and MaliIC fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.index_alloc import run_mali_index_allocation
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV54MaliIndexAllocation(unittest.TestCase):
    def test_sout_six_bucket_priority_order(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.internal.vertex.id()\n"
            "  %2 = call i32 @llvm.bifrost.get.attribute.index(metadata !4)\n"
            "  %3 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 %1, i32 0, i32 %2, i32 3)\n"
            "  %4 = inttoptr i64 %3 to <4 x float> addrspace(9)*\n"
            "  %5 = call i32 @llvm.bifrost.get.attribute.index(metadata !5)\n"
            "  %6 = call i32 @llvm.bifrost.get.attribute.index(metadata !6)\n"
            "  %7 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 %1, i32 0, i32 %6, i32 3)\n"
            "  %8 = inttoptr i64 %7 to <4 x float> addrspace(9)*\n"
            "  %9 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 %1, i32 0, i32 %5, i32 3)\n"
            "  %10 = inttoptr i64 %9 to <4 x float> addrspace(10)*\n"
            "  %11 = call i32 @llvm.bifrost.get.attribute.index(metadata !7)\n"
            "  %12 = call i32 @llvm.bifrost.get.attribute.index(metadata !8)\n"
            "  %13 = call <3 x i32> @llvm.bifrost.lea.attr.u32(i32 %1, i32 0, i32 %12, i32 3)\n"
            "  %14 = inttoptr i64 %13 to <4 x i32> addrspace(11)*\n"
            "  %15 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %1, i32 0, i32 %11, i32 3)\n"
            "  %16 = inttoptr i64 %15 to half addrspace(9)*\n"
            "  ret void\n"
            "}\n"
            '!symb.sout = !{!4, !5, !6, !7, !8}\n'
            '!4 = !{!"sout", i32 1, i32 0}\n'
            '!5 = !{!"sout", i32 1, i32 1}\n'
            '!6 = !{!"sout", i32 1, i32 2}\n'
            '!7 = !{!"sout", i32 1, i32 3}\n'
            '!8 = !{!"sout", i32 1, i32 4}\n'
        )
        out, changed = run_mali_index_allocation(ir)
        self.assertTrue(changed)
        # User varying !4 -> 0, IDVS pos copy !6 -> 4, Position !5 -> 1, Prim !8 -> 2, PointSize !7 -> 3
        self.assertIn("lea.attr.f32(i32 %1, i32 0, i32 0, i32 3)", out)
        self.assertIn("lea.attr.f32(i32 %1, i32 0, i32 4, i32 3)", out)
        self.assertIn("lea.attr.f32(i32 %1, i32 0, i32 1, i32 3)", out)
        self.assertIn("lea.attr.u32(i32 %1, i32 0, i32 2, i32 3)", out)
        self.assertIn("lea.attr.f16(i32 %1, i32 0, i32 3, i32 3)", out)


class TestV54MaliIC(unittest.TestCase):
    def test_fma_canonicalize_const_arg0(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = call nsz malinnan float @llvm.fma.f32(float 5.000000e-01, float %1, float %2)\n"
            "  call void @llvm.bifrost.st.f32(float %3)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.fma.f32(float %1, float 5.000000e-01, float %2)", out)

    def test_pow2_icmp_and_demorgan_xor(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %1, 5.000000e-01\n"
            "  %4 = xor i1 %3, true\n"
            "  %5 = and i32 %2, 4\n"
            "  %6 = icmp eq i32 %5, 4\n"
            "  %7 = xor i1 %6, true\n"
            "  %8 = or i1 %7, %4\n"
            "  %9 = select i1 %8, i32 -1, i32 0\n"
            "  %10 = xor i1 %8, true\n"
            "  %11 = select i1 %10, float %1, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.f32(float %11)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz contract malinnan ogt float %1, 5.000000e-01", out)
        self.assertIn("icmp ne i32 %4, 0", out)
        self.assertIn("and i1 %5, %3", out)
        self.assertNotIn("sext", out)

    def test_bitcast_select_multi_use_preserved(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp ogt float %1, 0.000000e+00\n"
            "  %4 = fcmp olt float %2, 1.000000e+00\n"
            "  %5 = bitcast float %1 to i32\n"
            "  %6 = bitcast float %2 to i32\n"
            "  %7 = select i1 %3, i32 %5, i32 %6\n"
            "  %8 = bitcast i32 %7 to float\n"
            "  %9 = select i1 %4, i32 %5, i32 %6\n"
            "  call void @llvm.bifrost.st.f32(float %8)\n"
            "  call void @llvm.bifrost.st.i32(i32 %9)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        # Both %5 and %6 have 2 uses -> upstream foldSelectOpOp must keep select i32 + bitcast
        self.assertIn("select i1 %3, i32 %5, i32 %6", out)
        self.assertIn("bitcast i32 %7 to float", out)

    def test_fold_or_of_fcmps_and_icmps(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp nsz malinnan ogt float %1, 0.000000e+00\n"
            "  %4 = fcmp nsz malinnan olt float %1, 0.000000e+00\n"
            "  %5 = or i1 %3, %4\n"
            "  %6 = icmp eq i32 %2, 0\n"
            "  %7 = select i1 %6, float -1.000000e+00, float %1\n"
            "  %8 = icmp eq i32 %2, 1\n"
            "  %9 = select i1 %8, float -1.000000e+00, float %7\n"
            "  %10 = select i1 %5, float %9, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.f32(float %10)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp one float %1, 0.000000e+00", out)
        self.assertIn("icmp ult i32 %2, 2", out)

    def test_abs_zero_cmp_and_abs_ashr_shl(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = call i32 @llvm.abs.i32(i32 %1, i1 false)\n"
            "  %3 = icmp eq i32 %2, 0\n"
            "  %4 = shl i32 %1, 31\n"
            "  %5 = ashr i32 %4, 31\n"
            "  %6 = call i32 @llvm.abs.i32(i32 %5, i1 false)\n"
            "  %7 = select i1 %3, i32 %6, i32 0\n"
            "  call void @llvm.bifrost.st.i32(i32 %7)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("@llvm.abs.i32", out)
        self.assertIn("icmp eq i32 %1, 0", out)
        self.assertIn("and i32 %1, 1", out)

    def test_get_complexity_bitcast_rhs_and_fadd_zero(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = bitcast i32 %1 to float\n"
            "  %4 = fmul nsz malinnan float %3, %2\n"
            "  %5 = fadd nsz malinnan float %4, 0.000000e+00\n"
            "  call void @llvm.bifrost.st.f32(float %5)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %2, %3", out)
        self.assertNotIn("fadd", out)

    def test_phi_edge_sink_and_insertelement_i64_widen(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp ogt float %1, 0.000000e+00\n"
            "  %3 = fmul nsz malinnan float %1, 6.250000e-02\n"
            "  br i1 %2, label %4, label %5\n"
            "4: ; preds = %0\n"
            "  br label %6\n"
            "5: ; preds = %0\n"
            "  br label %6\n"
            "6: ; preds = %4, %5\n"
            "  %7 = phi float [ 0.000000e+00, %4 ], [ %3, %5 ]\n"
            "  %8 = insertelement <4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float undef>, float %7, i32 3\n"
            "  call void @llvm.bifrost.st.v4f32(<4 x float> %8)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # %3 should be sunk into block 5 (the incoming PHI edge block)
        b5_idx = out.index("4: ; preds = %0")
        fmul_idx = out.index("fmul nsz malinnan float %1, 6.250000e-02")
        self.assertGreater(fmul_idx, b5_idx)
        self.assertIn(", i64 3", out)

    def test_non_adjacent_hoist_fneg_and_fcmp_fneg_fneg(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fmul nsz malinnan float %1, %2\n"
            "  %4 = fneg nsz contract malinnan float %1\n"
            "  %5 = fneg nsz contract malinnan float %2\n"
            "  %6 = fcmp nsz contract malinnan ogt float %4, %5\n"
            "  %7 = fneg nsz contract malinnan float %3\n"
            "  %8 = select i1 %6, float %7, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.f32(float %8)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz contract malinnan olt float %1, %2", out)
        self.assertIn("fmul nsz contract malinnan float %2, %", out)


if __name__ == "__main__":
    unittest.main()
