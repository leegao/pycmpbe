"""Unit tests for Checkpoint v51:
  - P0: All 10 upstream passes modeled under DummyModulePass (simplifycfg + mali_aux_passes)
  - M8.3: GVNPass, MaliInvariantContract, MaliOptimizeNode, and MaliIC parity fixes
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.invariant_contract import run_mali_invariant_contract
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    analyze_mali_per_fragment,
    process_color_alpha,
    run_eliminate_dead_stores,
    run_jump_threading,
    run_mali_alpha_info,
    run_mali_find_best_block_fragment,
    run_mali_increase_alignment,
    run_mali_optimize_barrier,
    run_mali_per_fragment,
    run_valhall_promote_precision,
    run_valhall_simd_conv,
)
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


def _wrap_fn(body: str) -> str:
    return f"define void @__start() {{\n{body.strip()}\n}}\n"


class TestV51P0UpstreamPasses(unittest.TestCase):
    def test_01_simplifycfg_hoist_then_else_code_to_if(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %7
3: ; preds = %0
  %4 = fmul float %1, 2.000000e+00
  %5 = call float @llvm.bifrost.log2.fast.f32(float %4)
  call void @llvm.bifrost.barrier(i32 1)
  br label %11
7: ; preds = %0
  %8 = fmul float %1, 2.000000e+00
  %9 = call float @llvm.bifrost.exp2.fast.f32(float %8)
  call void @llvm.bifrost.barrier(i32 2)
  br label %11
11: ; preds = %3, %7
  %12 = phi float [ %5, %3 ], [ %9, %7 ]
  ret void
"""
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        # Common `fmul float %1, 2.0` must appear exactly once, hoisted before `br i1`
        self.assertEqual(out.count("fmul float %1, 2.000000e+00"), 1)
        self.assertLess(out.index("fmul float %1, 2.000000e+00"), out.index("br i1"))

    def test_02_mali_increase_alignment(self) -> None:
        ir = _wrap_fn(
            """
  %1 = alloca <4 x float>, align 16
  %2 = bitcast <4 x float>* %1 to float*
  %3 = getelementptr inbounds float, float* %2, i32 0
  store float 1.000000e+00, float* %3, align 4
  %4 = load float, float* %3, align 4
  ret void
"""
        )
        out, changed = run_mali_increase_alignment(ir)
        self.assertTrue(changed)
        self.assertIn("store float 1.000000e+00, float* %3, align 16", out)
        self.assertIn("%4 = load float, float* %3, align 16", out)

    def test_03_eliminate_dead_stores(self) -> None:
        ir = _wrap_fn(
            """
  %1 = alloca float, align 4
  store float 1.000000e+00, float* %1, align 4
  store float 2.000000e+00, float* %1, align 4
  %2 = load float, float* %1, align 4
  store float 3.000000e+00, float* %1, align 4
  ret void
"""
        )
        out, changed = run_eliminate_dead_stores(ir)
        self.assertTrue(changed)
        # Overwritten store 1.0 and post-read dead local store 3.0 must both be eliminated
        self.assertNotIn("store float 1.000000e+00", out)
        self.assertNotIn("store float 3.000000e+00", out)
        self.assertIn("store float 2.000000e+00", out)

    def test_04_jump_threading(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %4
3: ; preds = %0
  call void @llvm.bifrost.barrier(i32 1)
  br label %5
4: ; preds = %0
  call void @llvm.bifrost.barrier(i32 2)
  br label %5
5: ; preds = %3, %4
  %6 = phi i1 [ true, %3 ], [ false, %4 ]
  br i1 %6, label %7, label %8
7: ; preds = %5
  call void @llvm.bifrost.barrier(i32 3)
  ret void
8: ; preds = %5
  call void @llvm.bifrost.barrier(i32 4)
  ret void
"""
        )
        out, changed = run_jump_threading(ir)
        self.assertTrue(changed)
        # Predecessor block 3 must now jump directly to target block (skipping %5)
        self.assertNotIn("phi i1 [ true,", out)

    def test_05_mali_per_fragment_analysis(self) -> None:
        frag_ir = _wrap_fn(
            """
  %1 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 0, i32 0, i32 0)
  ret void
"""
        )
        sample_ir = _wrap_fn(
            """
  %1 = call i32 @llvm.bifrost.sample.id()
  ret void
"""
        )
        self.assertFalse(analyze_mali_per_fragment(frag_ir).is_per_sample)
        s_info = analyze_mali_per_fragment(sample_ir)
        self.assertTrue(s_info.is_per_sample)
        self.assertIn("@llvm.bifrost.sample.id", s_info.per_sample_reasons)
        out, changed = run_mali_per_fragment(sample_ir)
        self.assertFalse(changed)
        self.assertEqual(out, sample_ir)

    def test_06_valhall_promote_precision(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fptrunc float %1 to half
  %3 = fadd nsz half %2, 0xH3C00
  %4 = fpext half %3 to float
  %5 = fmul float %4, 2.000000e+00
  ret void
"""
        )
        out, changed = run_valhall_promote_precision(ir)
        self.assertTrue(changed)
        self.assertNotIn("fptrunc", out)
        self.assertNotIn("fpext", out)
        self.assertIn("fadd nsz float %1, 0xH3C00", out)

    def test_07_mali_find_best_block_fragment_sink_arith(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fmul float %1, 3.000000e+00
  %3 = fcmp ogt float %1, 0.000000e+00
  br i1 %3, label %4, label %6
4: ; preds = %0
  %5 = fadd float %2, 1.000000e+00
  ret void
6: ; preds = %0
  ret void
"""
        )
        out, changed = run_mali_find_best_block_fragment(ir)
        self.assertTrue(changed)
        # `fmul float %1, 3.0` should be sunk after the conditional branch into block 4
        self.assertGreater(out.index("fmul float %1, 3.000000e+00"), out.index("br i1"))

    def test_08_valhall_simd_conv(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call <2 x float> @llvm.bifrost.ld.uniform.v2f32(i32 0, i32 0, i32 4)
  %2 = fptrunc <2 x float> %1 to <2 x half>
  %3 = fpext <2 x half> %2 to <2 x float>
  %4 = extractelement <2 x float> %3, i32 0
  ret void
"""
        )
        out, changed = run_valhall_simd_conv(ir)
        self.assertTrue(changed)
        self.assertNotIn("fpext <2 x half>", out)
        self.assertIn("extractelement <2 x float> %1, i32 0", out)

    def test_09_mali_alpha_info(self) -> None:
        opaque_ir = _wrap_fn(
            """
  %1 = insertelement <4 x float> undef, float 1.000000e+00, i64 3
  call void @llvm.bifrost.blend.v4f32(<4 x float> %1, i64 0, i16 0)
  ret void
"""
        )
        info = process_color_alpha(opaque_ir)
        self.assertEqual(info.blend_count, 1)
        self.assertEqual(info.alpha_kind, "const_one")
        self.assertEqual(info.const_alpha, 1.0)
        out, changed = run_mali_alpha_info(opaque_ir)
        self.assertFalse(changed)
        self.assertEqual(out, opaque_ir)

    def test_10_mali_optimize_barrier(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  call void @llvm.bifrost.barrier(i32 1)
  %2 = fadd float %1, 1.000000e+00
  call void @llvm.bifrost.barrier(i32 1)
  ret void
"""
        )
        out, changed = run_mali_optimize_barrier(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("@llvm.bifrost.barrier"), 1)

    def test_11_trace_shape_registers_all_10_p0_passes(self) -> None:
        helpers = KNOWN_PASS_SHAPES["DummyModulePass"].expected_helpers
        for sym in (
            "SimplifyCFGOpt::HoistThenElseCodeToIf",
            "Mali::MaliPerFragment::run",
            "Mali::ValhallPromotePrecision::run",
            "Mali::MaliFindBestBlockFragment::run",
            "eliminateDeadStores",
            "Mali::MaliIncreaseAlignment::run",
            "JumpThreadingPass::run",
            "Mali::ValhallSIMDConv::run",
            "Mali::MaliAlphaInfo::run",
            "MaliAlphaInfoImpl::processColor",
            "Mali::MaliOptimizeBarrier::run",
        ):
            self.assertIn(sym, helpers)


class TestV51M83ParityFixes(unittest.TestCase):
    def test_gvn_double_xor_select_and_known_nonneg(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp sle i32 %1, 0
  %3 = xor i1 %2, true
  %4 = xor i1 %3, true
  %5 = select i1 %4, float 0.000000e+00, float 0.000000e+00
  %6 = and i32 %1, 268435456
  %7 = icmp sge i32 %6, 0
  %8 = select i1 %7, i32 0, i32 1
  %9 = icmp ne i32 %8, 0
  %10 = select i1 %9, float %5, float 1.000000e+00
  ret void
"""
        )
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertNotIn("select i1 %4, float 0.000000e+00, float 0.000000e+00", out)
        self.assertNotIn("icmp sge", out)

    def test_optimize_node_fpext_sitofp_and_fma_zero(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 0, i32 2)
  %2 = call half @llvm.bifrost.sitofp.te.f16.i16(i16 %1)
  %3 = fpext half %2 to float
  %4 = call nsz malinnan float @llvm.fma.f32(float 5.000000e-01, float %3, float 0.000000e+00)
  %5 = call nsz malinnan float @llvm.fma.f32(float 0.000000e+00, float %4, float 1.000000e+00)
  %6 = fadd float %5, 2.000000e+00
  ret void
"""
        )
        out, changed = run_mali_optimize_node(ir)
        self.assertTrue(changed)
        self.assertIn("sitofp i16 %1 to float", out)
        self.assertIn("fmul nsz malinnan float 5.000000e-01, %3", out)
        self.assertIn("fadd float 1.000000e+00, 2.000000e+00", out)

    def test_mali_ic_chained_bitcast_fround_and_shr_icmp(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call <2 x float> @llvm.bifrost.ld.uniform.v2f32(i32 0, i32 0, i32 4)
  %2 = bitcast <2 x float> %1 to i64
  %3 = bitcast i64 %2 to <4 x i16>
  %4 = extractelement <4 x i16> %3, i32 0
  call void @__sink(i16 %4)
  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %6 = call nsz contract malinnan float @llvm.bifrost.fround.even.f32(float %5)
  %7 = call i32 @llvm.bifrost.fptoui.tz.i32.f32(float %6)
  %8 = icmp sle i32 %7, 0
  %9 = call i8 @llvm.bifrost.ld.uniform.i8(i32 4, i32 163, i32 62)
  %10 = lshr i8 %9, 6
  %11 = icmp eq i8 %10, 0
  %12 = select i1 %8, i1 %11, i1 false
  call void @llvm.bifrost.discard(i1 %12)
  ret void
"""
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("bitcast <2 x float> %1 to <4 x i16>", out)
        self.assertIn("@llvm.bifrost.fptoui.te.i32.f32(float", out)
        self.assertIn("icmp slt i32", out)
        self.assertIn("icmp ult i8", out)

    def test_invariant_contract_backward_slice(self) -> None:
        ir = _wrap_fn(
            """
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fmul nsz contract malinnan float %1, 2.000000e+00
  %3 = fadd nsz contract malinnan float %2, 1.000000e+00
  %4 = fneg nsz contract malinnan float %1
  %5 = insertelement <4 x float> undef, float %3, i64 0
  call void @llvm.bifrost.st.cvt.v4f32.p10v4f32(<4 x float> %5, <4 x float> addrspace(10)* null, i32 0)
  ret void
"""
        )
        out, changed = run_mali_invariant_contract(ir)
        self.assertTrue(changed)
        # %4 is NOT in the backward slice of addrspace(10), so it must retain `contract`
        self.assertIn("fneg nsz contract malinnan float %1", out)
        self.assertIn("@llvm.fma.f32", out)


if __name__ == "__main__":
    unittest.main()
