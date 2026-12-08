"""Unit tests for Checkpoint v59 reverse-engineered compiler parity & trace attribution fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_mali_uniform_allocation
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.verify.trace_shape import (
    TraceCallNode,
    TracePassEntry,
    analyze_trace,
    format_trace_shape_report,
)


class TestCheckpointV59Fixes(unittest.TestCase):
    def test_dummy_module_pass_bridge_attribution(self) -> None:
        """Unhooked NewPM passes folded into #92 DummyModulePass are explicitly rerouted
        to `DummyModulePass::bridge::*` buckets instead of LIR2LLVM [GAP]s."""
        entry = TracePassEntry(
            pass_seq=92,
            layer="LIR2LLVM",
            pass_name="DummyModulePass",
            status="RAN",
            dur_us=1200.0,
            calls=[
                TraceCallNode(
                    name="DummyModulePass::runOnModule",
                    canonical_name="DummyModulePass::runOnModule",
                    rva="0x1f5aa30",
                    depth=1,
                    calls=1,
                ),
                TraceCallNode(
                    name="JumpThreadingPass::threadEdge",
                    canonical_name="JumpThreadingPass::threadEdge",
                    rva="0x295a42c",
                    depth=2,
                    calls=10,
                ),
                TraceCallNode(
                    name="LazyValueInfoImpl::getEdgeValue",
                    canonical_name="LazyValueInfoImpl::getEdgeValue",
                    rva="0x2c648a8",
                    depth=2,
                    calls=25,
                ),
                TraceCallNode(
                    name="SimplifyICmpInst",
                    canonical_name="SimplifyICmpInst",
                    rva="0x2b535f0",
                    depth=2,
                    calls=8,
                ),
                TraceCallNode(
                    name="computeKnownBits",
                    canonical_name="computeKnownBits",
                    rva="0x2bf9700",
                    depth=2,
                    calls=12,
                ),
            ],
        )
        matches = analyze_trace([entry])
        self.assertEqual(len(matches), 1)
        m = matches[0]
        self.assertEqual(m.status, "MATCHED")
        self.assertEqual(m.unmodeled_helpers, [])
        buckets = {b for _, b, _, _ in m.bridge_rerouted_helpers}
        self.assertIn("DummyModulePass::bridge::JumpThreadingPass", buckets)
        self.assertIn("DummyModulePass::bridge::LazyValueInfo", buckets)
        self.assertIn("DummyModulePass::bridge::InstSimplify", buckets)
        self.assertIn("DummyModulePass::bridge::ValueTracking", buckets)
        rep = format_trace_shape_report(matches)
        self.assertIn("[BRIDGE] DummyModulePass::bridge::JumpThreadingPass", rep)
        self.assertNotIn("[GAP  ]", rep)

    def test_find_best_block_hoists_st_cvt_v4f32_with_entry_operands(self) -> None:
        """Mali::FindBestBlock::hoistOperands (0x244bca0) hoists st.cvt.v4f32.p9v4f32
        chains whose inputs are defined in entry %0."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = icmp eq i32 %1, 0
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  br i1 %2, label %5, label %4
4:                                                ; preds = %0
  br label %5
5:                                                ; preds = %4, %0
  %6 = insertelement <4 x float> undef, float %3, i64 0
  %7 = insertelement <4 x float> %6, float 0.000000e+00, i64 1
  %8 = insertelement <4 x float> %7, float 0.000000e+00, i64 2
  %9 = insertelement <4 x float> %8, float 1.000000e+00, i64 3
  %10 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %11 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 %10, i32 0, i32 0, i32 3)
  %12 = extractelement <3 x i32> %11, i64 0
  %13 = insertelement <2 x i32> undef, i32 %12, i64 0
  %14 = extractelement <3 x i32> %11, i64 1
  %15 = insertelement <2 x i32> %13, i32 %14, i64 1
  %16 = bitcast <2 x i32> %15 to i64
  %17 = inttoptr i64 %16 to <4 x float> addrspace(9)*
  %18 = extractelement <3 x i32> %11, i64 2
  call void @llvm.bifrost.st.cvt.v4f32.p9v4f32(<4 x float> %9, <4 x float> addrspace(9)* %17, i32 %18)
  ret void
}
"""
        out, changed = run_mali_uniform_allocation(ir)
        self.assertTrue(changed)
        self.assertLess(out.find("st.cvt.v4f32.p9v4f32"), out.find("br i1 %2"))

    def test_mali_ic_fold_op_into_phi_bitcast(self) -> None:
        """InstCombinerImpl::foldOpIntoPhi pushes bitcast i32->float into unconditional
        predecessor for a single-use phi i32 with a poison arm."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  br i1 %2, label %3, label %4
3:                                                ; preds = %0
  br label %6
4:                                                ; preds = %0
  %5 = select i1 %2, i32 %1, i32 1065353216
  br label %6
6:                                                ; preds = %4, %3
  %7 = phi i32 [ poison, %3 ], [ %5, %4 ]
  %8 = bitcast i32 %7 to float
  call void @llvm.bifrost.blend.f32(float %8)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ poison, %3 ]", out)
        self.assertLess(out.find("bitcast i32"), out.find("phi float"))

    def test_mali_ic_fold_phi_arg_op_bitcast_sinking(self) -> None:
        """InstCombinerImpl::foldPHIArgOpIntoPHI sinks single-use bitcast float->i32
        arms out of phi i32 into a single bitcast after the PHIs."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = icmp eq i32 %1, 0
  br i1 %4, label %5, label %7
5:                                                ; preds = %0
  %6 = bitcast float %2 to i32
  br label %9
7:                                                ; preds = %0
  %8 = bitcast float %3 to i32
  br label %9
9:                                                ; preds = %7, %5
  %10 = phi i32 [ %6, %5 ], [ %8, %7 ]
  %11 = select i1 %4, i32 0, i32 %10
  call void @llvm.bifrost.blend.i32(i32 %11)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ %4, %3 ], [ %6, %5 ]", out)
        self.assertIn("bitcast float %8 to i32", out)

    def test_mali_ic_icmp_eq_zext_i1_branch_swap_and_phi_narrow(self) -> None:
        """InstCombinerImpl folds icmp eq (zext i1 %c to i32), 0 + br into swapped br i1 %c
        and narrows phi i32 [zext i1 %c], [0] to phi i1 + zext i1."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = zext i1 %2 to i32
  %4 = icmp eq i32 %3, 0
  br i1 %4, label %5, label %6
5:                                                ; preds = %0
  br label %6
6:                                                ; preds = %5, %0
  %7 = phi i32 [ %3, %0 ], [ 0, %5 ]
  call void @llvm.bifrost.blend.i32(i32 %7)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("br i1 %2, label %4, label %3", out)
        self.assertIn("phi i1 [ %2, %0 ], [ false, %3 ]", out)


if __name__ == "__main__":
    unittest.main()
