"""Regression tests for Checkpoint v235 DummyModulePass (LIR -> LLVM IR) fixes."""

import unittest

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream


def _lower(fn: LIRFunction, stage: str = "fragment", metadata: dict | None = None) -> str:
    mod = LIRModule(functions=[fn], metadata=dict(metadata or {}))
    cfg = CompilerConfig(stage=stage)
    return Lir2LlvmLowerer(mod, cfg).lower().ir_text


class TestV235DummyModulePassFixes(unittest.TestCase):
    def test_op_41_zext_shl_half_width(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i16", imm_text="7 (0x7)"),
                LIRNode(uid=2, op="op_41", ty="i32", args=[1]),
                LIRNode(uid=3, op="op_44", ty="i16", args=[2]),
                LIRNode(uid=4, op="RETURN", ty="void", args=[]),
            ],
        )
        ir = _lower(LIRFunction(name="main", blocks=[bb]))
        self.assertIn("zext i16 7 to i32", ir)
        self.assertIn("shl i32 %2, 16", ir)
        self.assertIn("ashr i32 %3, 16", ir)
        self.assertIn("trunc i32 %4 to i16", ir)

    def test_op_134_op_135_umax_umin(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i32", imm_text="3 (0x3)"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="9 (0x9)"),
                LIRNode(uid=3, op="op_134", ty="i32", args=[1, 2]),
                LIRNode(uid=4, op="op_135", ty="i32", args=[1, 2]),
                LIRNode(uid=5, op="RETURN", ty="void", args=[]),
            ],
        )
        ir = _lower(LIRFunction(name="main", blocks=[bb]))
        self.assertIn("icmp ugt i32 3, 9", ir)
        self.assertIn("icmp ult i32 3, 9", ir)
        self.assertEqual(ir.count("select i1 "), 2)

    def test_descriptor_v2i16_extract_always_lane_0(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i32", imm_text="4 (0x4)"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="70 (0x46)"),
                LIRNode(uid=3, op="CONST", ty="i32", imm_text="62 (0x3e)"),
                LIRNode(uid=4, op="LD_BUF_BASE", ty="v2i16", args=[1, 2, 3]),
                LIRNode(uid=5, op="EXTRACT_0", ty="i16", args=[4], swizzle=[1]),
                LIRNode(uid=6, op="RETURN", ty="void", args=[]),
            ],
        )
        ir = _lower(LIRFunction(name="main", blocks=[bb]))
        self.assertIn("extractelement <2 x i16> %2, i32 0", ir)
        self.assertNotIn("extractelement <2 x i16> %1, i32 1", ir)

    def test_op_126_const_fold_scalar_int(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i32", imm_text="2 (0x2)"),
                LIRNode(uid=2, op="op_126", ty="i32", args=[1]),
                LIRNode(uid=3, op="IADD", ty="i32", args=[2, 1]),
                LIRNode(uid=4, op="RETURN", ty="void", args=[]),
            ],
        )
        ir = _lower(LIRFunction(name="main", blocks=[bb]))
        self.assertNotIn("xor i32 2, -1", ir)

    def test_f2i_rnd_tags_emit_up_and_down(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="1.5 (0x3fc00000)"),
                LIRNode(uid=2, op="op_38", ty="i32", args=[1], tags={"f2i_rnd:up"}),
                LIRNode(uid=3, op="op_38", ty="i32", args=[1], tags={"f2i_rnd:down"}),
                LIRNode(uid=4, op="op_38", ty="i32", args=[1]),
                LIRNode(uid=5, op="RETURN", ty="void", args=[]),
            ],
        )
        ir = _lower(LIRFunction(name="main", blocks=[bb]))
        self.assertIn("@llvm.bifrost.fptosi.up.i32.f32", ir)
        self.assertIn("@llvm.bifrost.fptosi.down.i32.f32", ir)
        self.assertIn("@llvm.bifrost.fptosi.tz.i32.f32", ir)

    def test_synth_fminmax_preserves_fmf_under_no_contraction(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
                LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)"),
                LIRNode(uid=3, op="op_147", ty="f32", args=[1, 2]),
                LIRNode(uid=4, op="op_147", ty="f32", args=[1, 2], tags={"synth_fminmax"}),
                LIRNode(uid=5, op="RETURN", ty="void", args=[]),
            ],
        )
        ir = _lower(LIRFunction(name="main", blocks=[bb]), metadata={"has_no_contraction": True})
        self.assertIn("%2 = call float @llvm.minnum.f32(", ir)
        self.assertIn("%3 = call nsz contract malinnan float @llvm.minnum.f32(", ir)

    def test_simplify_nodes_tags_synthesized_fminmax(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="f32"),
                LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)"),
                LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2], tags={"pred:olt"}),
                LIRNode(uid=4, op="op_166", ty="f32", args=[1, 2, 3]),
                LIRNode(uid=5, op="RETURN", ty="void", args=[]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        p_simplify_nodes_upstream(LIRModule(functions=[fn]), CompilerConfig(stage='fragment'))
        fmin_nodes = [n for n in bb.nodes if n.op == "op_147"]
        self.assertEqual(len(fmin_nodes), 1)
        self.assertIn("synth_fminmax", fmin_nodes[0].tags)



    def test_op_188_respects_deriv_axes_metadata(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", args=[], imm_text="1 (0x3f800000)"),
                LIRNode(uid=2, op="op_188", ty="f32", args=[1]),
                LIRNode(uid=3, op="op_188", ty="f32", args=[1]),
                LIRNode(uid=4, op="RETURN", ty="void", args=[]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        ir = _lower(fn, metadata={"deriv_axes": ["x", "x"]})
        self.assertEqual(ir.count("@llvm.bifrost.delta.x.coarse.f32("), 3)  # 2 calls + 1 decl
        self.assertNotIn("@llvm.bifrost.delta.y.coarse.f32", ir)

    def test_op_85_frag_w_rcp_and_z_only(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="op_85", ty="f32", args=[]),
                LIRNode(uid=2, op="op_9", ty="f32", args=[1]),
                LIRNode(uid=3, op="op_85", ty="f32", args=[]),
                LIRNode(uid=4, op="RETURN", ty="void", args=[]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        ir = _lower(fn)
        self.assertIn("ld.var.sys.f32(i64 65538,", ir)
        self.assertIn("ld.var.sys.f32(i64 2,", ir)
        ir_z = _lower(fn, metadata={"op85_z_only": True})
        self.assertNotIn("65538", ir_z)

    def test_gather_vector_swizzle_composes_to_zeroinitializer(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p3.ptr32", args=[]),
                LIRNode(uid=2, op="SYMBOL", ty="p4.ptr32", args=[]),
                LIRNode(uid=3, op="CONST", ty="v2f32", args=[], imm_text="0 (0x0)"),
                LIRNode(uid=4, op="op_192", ty="v4f32", args=[1, 2, 3]),
                LIRNode(uid=5, op="EXTRACT_0", ty="v4f32", args=[4], swizzle=[3, 3, 3, 3]),
                LIRNode(uid=6, op="RETURN", ty="void", args=[]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        ir = _lower(fn, metadata={"has_image_gather": True})
        self.assertIn("shufflevector <4 x float> %2, <4 x float> undef, <4 x i32> zeroinitializer", ir)

    def test_inf_nan_fcmp_select_emits_ogt_and_no_select_fmf(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", args=[], imm_text="1 (0x3f800000)"),
                LIRNode(uid=2, op="CONST", ty="f32", args=[], imm_text="0 (0x0)"),
                LIRNode(uid=3, op="CONST", ty="f32", args=[], imm_text="inf (0x7f800000)"),
                LIRNode(uid=4, op="CONST", ty="f32", args=[], imm_text="nan (0x7fc00000)"),
                LIRNode(uid=5, op="FCMP", ty="b1", args=[1, 2]),
                LIRNode(uid=6, op="op_166", ty="f32", args=[3, 4, 5]),
                LIRNode(uid=7, op="RETURN", ty="void", args=[]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        ir = _lower(fn, metadata={"has_no_contraction": True, "has_isnan": True})
        self.assertIn("fcmp nsz malinnan ogt float", ir)
        self.assertIn("= select i1 %2,", ir)

    def test_fmul_no_fmf_with_frag_w_and_sign_select(self):
        bb = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="op_85", ty="f32", args=[], tags={"builtin:frag_w"}),
                LIRNode(uid=2, op="CONST", ty="f32", args=[], imm_text="2 (0x40000000)"),
                LIRNode(uid=3, op="op_5", ty="f32", args=[2, 1]),
                LIRNode(uid=4, op="RETURN", ty="void", args=[]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        ir = _lower(fn, metadata={"has_no_contraction": True})
        self.assertIn("= fmul float 2.000000e+00, %2", ir)

if __name__ == "__main__":
    unittest.main()
