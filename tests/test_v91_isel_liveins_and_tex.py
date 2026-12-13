"""Checkpoint v91 unit tests: SelectionDAG::Legalize live-in ordering,
CodeGenPrepare cmp/bitcast sinking, HandlePHINodesInSuccessorBlocks constant
vreg numbering, deferred live-in CopyToReg exports, LD_ATTR_IMM_CO demand-width
narrowing, static alloca Frame Objects, and TEX_SINGLE_CONV .skip / zero-LOD
folding.
"""

import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.isel import format_mir, run_valhall_dag_to_dag_isel


class TestV91ISelLiveInsAndTex(unittest.TestCase):
    def test_legalize_livein_reverse_topological_order_and_workgroup_id(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = call i32 @llvm.bifrost.get.instance.index()
  %3 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %4 = add i32 %1, %2
  %5 = add i32 %4, %3
  %6 = bitcast i32 %5 to float
  %7 = insertelement <4 x float> undef, float %6, i64 0
  call void @llvm.bifrost.blend.v4f32(<4 x float> %7, i64 0, i16 0)
  ret void
}
"""
        mf = run_valhall_dag_to_dag_isel(ir)[0]
        text = format_mir(mf)
        # SelectionDAG::Legalize walks AllNodes in reverse topological order:
        # blend ($h123) -> internal.vertex.id ($r59) -> instance.index ($r61) -> vertex.index ($r60)
        self.assertIn("Function Live Ins:", text)
        livein_line = [l for l in text.splitlines() if l.startswith("Function Live Ins:")][0]
        self.assertLess(livein_line.index("$r59"), livein_line.index("$r61"))
        self.assertLess(livein_line.index("$r61"), livein_line.index("$r60"))

    def test_workgroup_id_livein_registers(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.get.workgroup.id(i32 0)
  %2 = call i32 @llvm.bifrost.get.workgroup.id(i32 1)
  %3 = add i32 %1, %2
  %4 = bitcast i32 %3 to float
  %5 = insertelement <4 x float> undef, float %4, i64 0
  call void @llvm.bifrost.blend.v4f32(<4 x float> %5, i64 0, i16 0)
  ret void
}
"""
        mf = run_valhall_dag_to_dag_isel(ir)[0]
        text = format_mir(mf)
        self.assertIn("$r57", text)
        self.assertIn("$r58", text)

    def test_ld_attr_demand_width_narrowing(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = call i32 @llvm.bifrost.get.instance.index()
  %3 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %1, i32 %2, i32 0, i32 1)
  %4 = extractelement <4 x float> %3, i64 0
  %5 = extractelement <4 x float> %3, i64 1
  %6 = insertelement <4 x float> undef, float %4, i64 0
  %7 = insertelement <4 x float> %6, float %5, i64 1
  call void @llvm.bifrost.blend.v4f32(<4 x float> %7, i64 0, i16 0)
  ret void
}
"""
        mf = run_valhall_dag_to_dag_isel(ir)[0]
        text = format_mir(mf)
        self.assertIn("LD_ATTR_IMM_CO_v2f32", text)
        self.assertIn("176262146", text)

    def test_static_alloca_frame_objects(self):
        ir = """define void @__start() {
  %1 = alloca [4 x i32], align 4
  ret void
}
"""
        mf = run_valhall_dag_to_dag_isel(ir)[0]
        text = format_mir(mf)
        self.assertIn("Frame Objects:", text)
        self.assertIn("fi#0: size=16, align=4", text)

    def test_tex_single_conv_skip_modifier_and_zero_lod_folding(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call <4 x float> @llvm.bifrost.texture.conv.v4f32(float %1, float %2, i32 71852288, i32 0, i32 0, float 0.000000e+00)
  call void @llvm.bifrost.blend.v4f32(<4 x float> %3, i64 0, i16 0)
  ret void
}
"""
        mf = run_valhall_dag_to_dag_isel(ir)[0]
        text = format_mir(mf)
        self.assertIn("TEX_SINGLE_CONV_i128_i64", text)
        # No downstream implicit-derivative user -> .skip (45099082106884)
        self.assertIn("45099082106884", text)

    def test_ddb2a4a0_exact_valhall_dag_to_dag_isel(self):
        matches = list(Path("shaders/sweep-200").rglob("*ddb2a4a0037c271d1592*.spv"))
        if not matches:
            self.skipTest("sweep-200 shader not present")
        rep = compare_waterfall(str(matches[0]), stop_at="ValhallDAGToDAGISel", start_from="mir")
        isel_stages = [c for c in rep.comparisons if c.pass_name == "ValhallDAGToDAGISel"]
        self.assertTrue(isel_stages and isel_stages[0].matched)


if __name__ == "__main__":
    unittest.main()
