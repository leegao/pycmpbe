"""Unit tests for Checkpoint v56 NewPM pass parity fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_mali_uniform_allocation
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


def _wrap(body: str) -> str:
    return f"define void @__start() #0 {{\n{body}\n}}\n"


class TestV56Fixes(unittest.TestCase):
    def test_scalarizer_const_prefix_insertelement_literal(self) -> None:
        ir = _wrap(
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = insertelement <4 x float> undef, float 0.000000e+00, i32 0\n"
            "  %3 = insertelement <4 x float> %2, float %1, i32 1\n"
            "  %4 = insertelement <4 x float> %3, float 0.000000e+00, i32 2\n"
            "  %5 = insertelement <4 x float> %4, float 0.000000e+00, i32 3\n"
            "  call void @llvm.bifrost.blend.v4f32(<4 x float> %5, i64 0, i16 0)\n"
            "  ret void"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertIn(
            "insertelement <4 x float> <float 0.000000e+00, float undef, float undef, float undef>, float %1, i32 1",
            out,
        )

    def test_optimize_node_fma_one_to_fadd_and_preserves_dead_fneg(self) -> None:
        ir = _wrap(
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fneg nsz contract malinnan float %1\n"
            "  %4 = call nsz malinnan float @llvm.fma.f32(float 1.000000e+00, float %1, float %2)\n"
            "  %5 = call nsz malinnan float @llvm.fma.f32(float %4, float 1.000000e+00, float %2)\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %5, float addrspace(10)* null, i32 0)\n"
            "  ret void"
        )
        out, changed = run_mali_optimize_node(ir)
        self.assertTrue(changed)
        self.assertIn("fadd nsz malinnan float %1, %2", out)
        self.assertIn("fneg nsz contract malinnan float %1", out)
        self.assertNotIn("@llvm.fma.f32", out)

    def test_simplifycfg_fcmp_guard_on_multi_pred_speculation(self) -> None:
        ir = _wrap(
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp nsz contract malinnan oeq float %1, 1.000000e+00\n"
            "  br i1 %2, label %3, label %5\n"
            "3: ; preds = %0\n"
            "  %4 = fcmp nsz contract malinnan oeq float %1, 2.000000e+00\n"
            "  br i1 %4, label %4b, label %5\n"
            "4b: ; preds = %3\n"
            "  %6 = bitcast float %1 to i32\n"
            "  br label %5\n"
            "5: ; preds = %0, %3, %4b\n"
            "  %7 = phi i32 [ 0, %0 ], [ 1, %3 ], [ %6, %4b ]\n"
            "  ret void"
        )
        out, _ = run_mali_simplifycfg(ir)
        self.assertIn("br i1 %", out)
        self.assertIn("phi i32", out)

    def test_gvn_do_not_pilot_cse_and_or_false_propagation(self) -> None:
        ir = _wrap(
            "  %1 = call i32 @llvm.bifrost.do.not.pilot.i32(i32 88)\n"
            "  %2 = call i32 @llvm.bifrost.do.not.pilot.i32(i32 88)\n"
            "  %3 = add i32 %1, %2\n"
            "  ret void"
        )
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("@llvm.bifrost.do.not.pilot.i32(i32 88)"), 1)

    def test_mali_ic_fsub_fneg_lhs_and_fold_op_into_phi(self) -> None:
        ir = _wrap(
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fneg nsz contract malinnan float %1\n"
            "  %4 = fsub nsz malinnan float %3, %2\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %4, float addrspace(10)* null, i32 0)\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fadd nsz malinnan float %2, %1", out)
        self.assertIn("fneg nsz malinnan float %3", out)

    def test_mali_uniform_allocation_binds_buffer_zero(self) -> None:
        ir = _wrap(
            "  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !10, i32 1)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 16, i32 4)\n"
            "  %3 = call i32 @llvm.bifrost.ld.uniform.i32(i32 2, i32 80, i32 0)\n"
            "  ret void"
        )
        out, changed = run_mali_uniform_allocation(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)", out)
        self.assertIn("@llvm.bifrost.ld.uniform.i32(i32 2, i32 80, i32 0)", out)

    def test_mali_ic_fcmp_complexity_swap_and_zext16_add_lshr(self) -> None:
        ir = _wrap(
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fneg nsz contract malinnan float %1\n"
            "  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %4 = fcmp nsz contract malinnan ogt float %2, %3\n"
            "  %5 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 8, i32 2)\n"
            "  %6 = zext i16 %5 to i32\n"
            "  %7 = add i32 %6, 1\n"
            "  %8 = ashr i32 %7, 2\n"
            "  %9 = select i1 %4, i32 %8, i32 0\n"
            "  call void @llvm.bifrost.st.cvt.i32.p10i32(i32 %9, i32 addrspace(10)* null, i32 0)\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz contract malinnan olt float %3, %2", out)
        self.assertIn("add nuw nsw i32 %6, 1", out)
        self.assertIn("lshr i32 %7, 2", out)


if __name__ == "__main__":
    unittest.main()
