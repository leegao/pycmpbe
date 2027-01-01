"""Unit tests for Checkpoint v277: 10 NewPM passes migrated to pyllvm C++ (enums 30..39)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_OPTIMIZE_NODE,
    PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE,
    PYLLVM_NEWPM_MALI_PILOT_SHADER,
    PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT,
    PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION,
    PYLLVM_NEWPM_SINKING,
    PYLLVM_NEWPM_VALHALL_SIMD_CONV,
    PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER,
    PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION,
    PYLLVM_NEWPM_MALI_SCALARIZER,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestCheckpointV277PyLLVMMigrations(unittest.TestCase):
    def test_mali_optimize_node_fneg_fneg_and_fma_zero(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fneg float %1\n"
            "  %3 = fneg float %2\n"
            "  %4 = call nsz float @llvm.fma.f32(float %3, float 2.000000e+00, float 0.000000e+00)\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %4, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_OPTIMIZE_NODE)
        self.assertTrue(changed)
        self.assertNotIn("llvm.fma.f32", out)
        self.assertIn("fmul nsz float %1, 2.000000e+00", out)

    def test_mali_range_optimize_clamp_redundancy(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.fabs.f32(float %1)\n"
            "  %3 = call float @llvm.maxnum.f32(float %2, float 0.000000e+00)\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %3, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE)
        # Should run cleanly without crashing or corrupting IR
        self.assertIn("define void @__start()", out)
        self.assertIsInstance(changed, bool)

    def test_mali_pilot_shader_runs_cleanly(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %1, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_PILOT_SHADER)
        self.assertFalse(changed)
        self.assertIn("ld.uniform.f32", out)

    def test_mali_increase_alignment_runs_cleanly(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = alloca <4 x float>, align 4\n"
            "  store <4 x float> zeroinitializer, <4 x float>* %1, align 4\n"
            "  %2 = load <4 x float>, <4 x float>* %1, align 4\n"
            "  %3 = extractelement <4 x float> %2, i32 0\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %3, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT)
        self.assertIn("define void @__start()", out)
        self.assertIsInstance(changed, bool)

    def test_valhall_promote_precision_roundtrip(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fptrunc float %1 to half\n"
            "  %3 = fpext half %2 to float\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %3, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION)
        self.assertTrue(changed)
        self.assertNotIn("fptrunc", out)
        self.assertNotIn("fpext", out)

    def test_upstream_sinking_pass(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = add i32 %1, 7\n"
            "  %3 = icmp eq i32 %1, 0\n"
            "  br i1 %3, label %4, label %5\n"
            "\n"
            "4:\n"
            "  call void @llvm.bifrost.st.cvt.i32.p10i32(i32 %2, i32 addrspace(10)* null, i32 0)\n"
            "  br label %5\n"
            "\n"
            "5:\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SINKING)
        self.assertTrue(changed)
        # add i32 should be sunk into block %4 (after br i1)
        self.assertGreater(out.find("add i32"), out.find("br i1"))

    def test_valhall_simd_conv_runs_cleanly(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call <2 x half> @llvm.bifrost.ld.uniform.v2f16(i32 0, i32 0, i32 4)\n"
            "  %2 = fpext <2 x half> %1 to <2 x float>\n"
            "  %3 = extractelement <2 x float> %2, i32 0\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %3, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_VALHALL_SIMD_CONV)
        self.assertIn("define void @__start()", out)
        self.assertIsInstance(changed, bool)

    def test_mali_optimize_barrier_deduplicates_consecutive(self):
        ir = (
            "define void @__start() {\n"
            "  call void @llvm.bifrost.barrier()\n"
            "  call void @llvm.bifrost.barrier()\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER)
        self.assertTrue(changed)
        self.assertEqual(out.count("@llvm.bifrost.barrier()"), 1)

    def test_mali_uniform_allocation_binds_slots(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !0, i32 1)\n"
            "  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 %1, i32 16, i32 4)\n"
            "  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 %2, i32 0)\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %3, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.ld.uniform.i32(i32 0, i32 16, i32 4)", out)
        self.assertIn("@llvm.bifrost.ld.uniform.f32(i32 2, i32 %2, i32 0)", out)

    def test_mali_scalarizer_splits_v4f32_and_preserves_v2f16(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call <4 x float> @llvm.bifrost.ld.uniform.v4f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call <4 x float> @llvm.bifrost.ld.uniform.v4f32(i32 0, i32 16, i32 4)\n"
            "  %3 = fadd nsz <4 x float> %1, %2\n"
            "  %4 = extractelement <4 x float> %3, i32 0\n"
            "  %5 = call <2 x half> @llvm.bifrost.ld.uniform.v2f16(i32 0, i32 32, i32 4)\n"
            "  %6 = fadd nsz <2 x half> %5, %5\n"
            "  %7 = extractelement <2 x half> %6, i32 0\n"
            "  %8 = fpext half %7 to float\n"
            "  %9 = fadd nsz float %4, %8\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %9, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_SCALARIZER)
        self.assertTrue(changed)
        # >32-bit <4 x float> fadd must be scalarized
        self.assertNotIn("fadd nsz <4 x float>", out)
        # <=32-bit <2 x half> fadd must be preserved
        self.assertIn("fadd nsz <2 x half>", out)

    def test_mali_scalarizer_v2i8_to_v2f16_intrinsic(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call <2 x i8> @llvm.bifrost.ld.uniform.v2i8(i32 0, i32 0, i32 4)\n"
            "  %2 = sitofp <2 x i8> %1 to <2 x half>\n"
            "  %3 = extractelement <2 x half> %2, i32 0\n"
            "  %4 = fpext half %3 to float\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %4, float addrspace(10)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_SCALARIZER)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.sitofp.te.v2f16.v2i8", out)


if __name__ == "__main__":
    unittest.main()
