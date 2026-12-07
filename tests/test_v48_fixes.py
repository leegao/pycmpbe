"""Regression tests for Checkpoint v48 fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.cli import IMPLEMENTED_NEWPM_PASSES, validate_requested_pipeline
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.llvm_passes.pipeline import DEFAULT_NEWPM_PASS_ORDER, run_newpm_pipeline
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import cmpbep_constant_fold_node


class TestV48Fixes(unittest.TestCase):
    def test_op83_fuses_sample_pos_scale_before_op49(self) -> None:
        """op_83 emits sitofp + fmul 1/256 before op_49; op_61 aliases op_83 (d78867ed, f0ab0201)."""
        b0 = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="op_82", ty="v2i16"),
                LIRNode(uid=2, op="CONST", ty="v2f32", imm_text="8 (0x41000000)"),
                LIRNode(uid=3, op="op_83", ty="v2f32"),
                LIRNode(uid=4, op="op_49", ty="v2f32", args=[1]),
                LIRNode(uid=5, op="op_61", ty="v2f32", args=[2, 3]),
                LIRNode(uid=6, op="FADD", ty="v2f32", args=[4, 5]),
            ],
        )
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn])
        ir = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower().ir_text
        idx_sitofp = ir.index("sitofp <2 x i16>")
        idx_fmul = ir.index("<float 3.906250e-03, float 3.906250e-03>")
        idx_uitofp = ir.index("uitofp <2 x i16>")
        self.assertLess(idx_sitofp, idx_fmul)
        self.assertLess(idx_fmul, idx_uitofp)

    def test_op66_multi_arg_const_preserves_non_contiguous_lanes(self) -> None:
        """3-arg op_66(CONST, lane1, lane3) preserves CONST lanes {0, 2} instead of undef (f03472ae)."""
        b0 = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="0 (0x0)", const_lanes=[0, 0, 0, 0]),
                LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
                LIRNode(uid=3, op="CONST", ty="f32", imm_text="2 (0x40000000)"),
                LIRNode(uid=4, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[-1, 0, -1, -1]),
                LIRNode(uid=5, op="EXTRACT_0", ty="v4f32", args=[3], swizzle=[-1, -1, -1, 0]),
                LIRNode(uid=6, op="op_66", ty="v4f32", args=[1, 4, 5]),
            ],
        )
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn])
        ir = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower().ir_text
        self.assertIn("<i32 0, i32 5, i32 2, i32 undef>", ir)
        self.assertIn("<i32 0, i32 1, i32 2, i32 7>", ir)

    def test_addrspace3_const_gep_bitcast_and_i32_to_b32(self) -> None:
        """Constant p6.ptr64 GEP+bitcast fold to ConstantExpr; BITCAST i32->b32 emits icmp ne (d7d2b692)."""
        b0 = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p6.ptr64"),
                LIRNode(uid=2, op="CONST", ty="i64", imm_text="16 (0x10)"),
                LIRNode(uid=3, op="IADD", ty="p6.ptr64", args=[1, 2]),
                LIRNode(uid=4, op="LD_BUF", ty="i32", args=[3]),
                LIRNode(uid=5, op="ST_BUF", ty="i32", args=[1, 4]),
                LIRNode(uid=6, op="BITCAST", ty="b32", args=[4]),
            ],
        )
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn], metadata={"workgroup_var": ("@_53", 4096)})
        ir = Lir2LlvmLowerer(mod, CompilerConfig(stage="compute")).lower().ir_text
        self.assertIn("bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i32 0, i64 16) to i32 addrspace(3)*)", ir)
        self.assertIn("store i32 %2, i32 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @_53 to i32 addrspace(3)*), align 4", ir)
        self.assertIn("icmp ne i32 %2, 0", ir)

    def test_pushed_op166_sets_no_fmf(self) -> None:
        """Pushing op_48 through op_166 with constant int arms tags the resulting op_166 with no_fmf (f2297f03)."""
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        c1 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="2 (0x2)")
        cond = LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2])
        sel = LIRNode(uid=4, op="op_166", ty="i32", args=[1, 2, 3])
        cvt = LIRNode(uid=5, op="op_48", ty="f32", args=[4])
        b0 = LIRBlock(bb_id=0, nodes=[c0, c1, cond, sel, cvt])
        fn = LIRFunction(name="__start", blocks=[b0])
        changed = cmpbep_constant_fold_node(fn, b0, cvt, fn.node_map())
        self.assertTrue(changed)
        self.assertEqual(cvt.op, "op_166")
        self.assertIn("no_fmf", cvt.tags)

    def test_slp_vectorizer_stop_at_wired(self) -> None:
        """SLPVectorizerPass is registered in IMPLEMENTED_NEWPM_PASSES and DEFAULT_NEWPM_PASS_ORDER."""
        self.assertIn("SLPVectorizerPass", IMPLEMENTED_NEWPM_PASSES)
        self.assertEqual(DEFAULT_NEWPM_PASS_ORDER[-1], "SLPVectorizerPass")
        validate_requested_pipeline("ll", "SLPVectorizerPass")
        ir = "define void @__start() {\nentry:\n  ret void\n}\n"
        out_ir, snaps = run_newpm_pipeline(ir, stop_at="SLPVectorizerPass")
        self.assertEqual(snaps[-1].pass_name, "SLPVectorizerPass")
        self.assertIn("ret void", out_ir)


if __name__ == "__main__":
    unittest.main()
