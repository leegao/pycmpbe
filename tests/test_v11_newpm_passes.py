"""Checkpoint v11 unit tests covering NewPM LLVM-IR passes and rules:
  - mali-simplifycfg predecessor use-list order preservation
  - MaliScalarizer bitwidth gate, <1 x T> preservation, vector casts/select/intrinsics, two-pass renumbering
  - GVNPass bitcast roundtrip folding, dominator-scoped CSE, branch-condition PHI edge propagation
  - MaliOptimizeNode non-speculative FMA/fmul-1.0 behavior
  - MaliIC hasOneUse() shift-zext-add narrowing, 32-bit combineLoadToNewType, select->zext,
    fadd(fneg)->fsub, ctlz sub nsw, LHS-0 identity, 2-lane shuffle lowering, fshl rotate
  - MaliPilotShader integer range nuw/nsw inference
  - MaliIndexAllocation !symb.sinp slot allocation
  - mali-sink-eos-intrinsics end-of-shader blend sinking
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.index_alloc import run_mali_index_allocation
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.pilot_shader import run_mali_pilot_shader
from mali_r54p3_cmpbe.llvm_passes.pipeline import run_newpm_pipeline
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


def _wrap_fn(body: str, footer: str = "") -> str:
    return f"define void @__start() #0 {{\n{body}\n}}\n{footer}"


class TestV11EarlyNewPMPasses(unittest.TestCase):
    def test_simplifycfg_preserves_pred_order(self) -> None:
        ir = _wrap_fn(
            "  br label %1\n"
            "1: ; preds = %0\n"
            "  %2 = call i1 @llvm.bifrost.cf.provably.uniform()\n"
            "  br i1 %2, label %6, label %3\n"
            "3: ; preds = %1\n"
            "  br label %4\n"
            "4: ; preds = %6, %3\n"
            "  %5 = phi i32 [ 1, %6 ], [ 2, %3 ]\n"
            "  ret void\n"
            "6: ; preds = %1\n"
            "  br label %4"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("; preds = %5, %2", out)

    def test_scalarizer_bitwidth_gate_and_bifrost_v2i8_to_v2f16(self) -> None:
        ir = _wrap_fn(
            "  %1 = load i32, i32 addrspace(1)* null, align 4\n"
            "  %2 = bitcast i32 %1 to <4 x i8>\n"
            "  %3 = shufflevector <4 x i8> %2, <4 x i8> undef, <2 x i32> <i32 0, i32 1>\n"
            "  %4 = sitofp <2 x i8> %3 to <2 x half>\n"
            "  store <2 x half> %4, <2 x half> addrspace(1)* null, align 4\n"
            "  ret void"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertIn("shufflevector <4 x i8> %2, <4 x i8> undef, <2 x i32> <i32 0, i32 1>", out)
        self.assertIn("call <2 x half> @llvm.bifrost.sitofp.te.v2f16.v2i8(<2 x i8> %3)", out)

    def test_scalarizer_preserves_vec1_and_scalarizes_vec4_intrinsic_and_select(self) -> None:
        ir = _wrap_fn(
            "  %1 = call nsz contract malinnan <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 0, i32 0)\n"
            "  %2 = call nsz contract malinnan <4 x float> @llvm.fabs.v4f32(<4 x float> %1)\n"
            "  %3 = select nsz contract malinnan i1 true, <4 x float> %2, <4 x float> zeroinitializer\n"
            "  %4 = insertelement <1 x float> undef, float 1.000000e+00, i32 0\n"
            "  call void @llvm.bifrost.blend.v4f32(<4 x float> %3, i64 0, i16 0)\n"
            "  ret void"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("@llvm.fabs.f32("), 4)
        self.assertEqual(out.count("select i1 true, float "), 4)
        self.assertIn("insertelement <1 x float> undef, float 1.000000e+00, i32 0", out)

    def test_scalarizer_two_pass_multiblock_renumbering(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i32 @llvm.bifrost.get.global.id(i32 0)\n"
            "  %2 = insertelement <3 x i32> undef, i32 %1, i32 0\n"
            "  %3 = icmp ult i32 %1, 4\n"
            "  br i1 %3, label %5, label %4\n"
            "4: ; preds = %0, %5\n"
            "  ret void\n"
            "5: ; preds = %0\n"
            "  br label %4"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertIn("br i1 %2, label %4, label %3", out)
        self.assertIn("3: ; preds = %0, %4", out)

    def test_gvn_bitcast_roundtrip_dom_cse_and_phi_edge_prop(self) -> None:
        ir = _wrap_fn(
            "  %1 = call <2 x float> @foo()\n"
            "  %2 = bitcast <2 x float> %1 to i64\n"
            "  %3 = bitcast i64 %2 to <2 x float>\n"
            "  %4 = extractelement <2 x float> %3, i32 0\n"
            "  %5 = call i32 @llvm.bifrost.default.uniform.buffer(metadata !2)\n"
            "  %6 = call i32 @llvm.bifrost.default.uniform.buffer(metadata !2)\n"
            "  %7 = call i1 @llvm.bifrost.cf.provably.uniform()\n"
            "  br i1 %7, label %9, label %8\n"
            "8: ; preds = %0\n"
            "  %90 = call i32 @llvm.bifrost.default.uniform.buffer(metadata !2)\n"
            "  br label %9\n"
            "9: ; preds = %0, %8\n"
            "  %10 = phi i1 [ %7, %0 ], [ false, %8 ]\n"
            "  ret void"
        )
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertIn("extractelement <2 x float> %1, i32 0", out)
        self.assertEqual(out.count("@llvm.bifrost.default.uniform.buffer"), 1)
        self.assertIn("phi i1 [ true, %0 ], [ false, %6 ]", out)

    def test_optimize_node_preserves_fmul_fadd_and_fmul_one(self) -> None:
        ir = _wrap_fn(
            "  %1 = fmul nsz contract malinnan float 2.000000e+00, 1.000000e+00\n"
            "  %2 = fadd nsz contract malinnan float %1, 3.000000e+00\n"
            "  ret void"
        )
        out, changed = run_mali_optimize_node(ir)
        self.assertFalse(changed)
        self.assertEqual(out, ir)


class TestV11MidLateNewPMPasses(unittest.TestCase):
    def test_mali_ic_combine_load_vec4i8_select_zext_fadd_fneg_rotate(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 8, i32 62)\n"
            "  %2 = bitcast i8 addrspace(1)* %1 to i32 addrspace(1)*\n"
            "  %3 = load i32, i32 addrspace(1)* %2, align 4\n"
            "  %4 = bitcast i32 %3 to <4 x i8>\n"
            "  %5 = shufflevector <4 x i8> %4, <4 x i8> undef, <2 x i32> <i32 0, i32 1>\n"
            "  %6 = call i1 @llvm.bifrost.cf.provably.uniform()\n"
            "  %7 = select i1 %6, i32 1, i32 0\n"
            "  %8 = call float @llvm.bifrost.ld.var.sys.f32(i64 2, i32 0)\n"
            "  %9 = fneg nsz contract malinnan float %8\n"
            "  %10 = fadd nsz contract malinnan float 2.000000e+00, %9\n"
            "  %11 = lshr i32 %7, 27\n"
            "  %12 = shl i32 %7, 5\n"
            "  %13 = or i32 %12, %11\n"
            "  %14 = add i32 0, %13\n"
            "  call void @__sink(<2 x i8> %5)\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("load <4 x i8>, <4 x i8> addrspace(1)*", out)
        self.assertIn("insertelement <2 x i8> undef", out)
        self.assertIn("zext i1 %", out)
        self.assertIn("fsub nsz contract malinnan float 2.000000e+00, %", out)
        self.assertIn("call i32 @llvm.fshl.i32(", out)
        self.assertNotIn("add i32 0,", out)

    def test_mali_pilot_shader_range_nuw_nsw(self) -> None:
        ir = _wrap_fn(
            "  %1 = zext i16 10 to i32\n"
            "  %2 = shl nuw nsw i32 %1, 4\n"
            "  %3 = add i32 %2, 4\n"
            "  ret void"
        )
        out, changed = run_mali_pilot_shader(ir)
        self.assertTrue(changed)
        self.assertIn("%3 = add nuw nsw i32 %2, 4", out)

    def test_mali_index_allocation_array_priority(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)\n"
            "  %2 = call i32 @llvm.bifrost.get.attribute.index(metadata !4)\n"
            "  %3 = call i32 @llvm.bifrost.get.attribute.index(metadata !3)\n"
            "  %4 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 0, i32 %1)\n"
            "  %5 = call i32 @llvm.bifrost.ld.var.uflat.i32(i64 0, i32 %2)\n"
            "  %6 = add i32 %3, %5\n"
            "  ret void",
            footer=(
                "!symb.sinp = !{!2, !3, !4}\n"
                '!2 = !{!"sinp", i32 1, i32 0}\n'
                '!3 = !{!"sinp", i32 4, i32 1}\n'
                '!4 = !{!"sinp", i32 1, i32 2}\n'
            ),
        )
        out, changed = run_mali_index_allocation(ir)
        self.assertTrue(changed)
        self.assertNotIn("get.attribute.index", out)
        self.assertIn("ld.var.v4f32(i64 2, i32 0, i32 4)", out)
        self.assertIn("ld.var.uflat.i32(i64 0, i32 5)", out)
        self.assertIn("add i32 0, %2", out)

    def test_mali_sink_eos_intrinsics_sinks_blends(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)\n"
            "  call void @llvm.bifrost.blend.v4f32(<4 x float> zeroinitializer, i64 %1, i16 0)\n"
            "  %2 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 1)\n"
            "  call void @llvm.bifrost.blend.v4f32(<4 x float> zeroinitializer, i64 %2, i16 0)\n"
            "  ret void"
        )
        out, snaps = run_newpm_pipeline(ir, pass_sequence=["mali-sink-eos-intrinsics"])
        self.assertTrue(snaps[0].changed)
        body_lines = [l.strip() for l in out.splitlines() if l.strip().startswith(("%", "call ", "ret "))]
        self.assertTrue(body_lines[0].startswith("%1 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)"))
        self.assertTrue(body_lines[1].startswith("%2 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 1)"))
        self.assertTrue(body_lines[2].startswith("call void @llvm.bifrost.blend.v4f32"))
        self.assertTrue(body_lines[3].startswith("call void @llvm.bifrost.blend.v4f32"))


if __name__ == "__main__":
    unittest.main()
