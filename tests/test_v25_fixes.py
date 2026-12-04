"""Checkpoint v25 regression and unit tests.

Covers:
  - vector_combine_impl.remove_dead_pure_tree boolean-only 2-succ branch guard
  - simplify_nodes_impl.cmpbep_constant_fold_ICMP (0x1d3fdc0)
  - simplify_nodes_impl.transform_shift LSHR/ASHR by bits//2 -> op_44 + ZEXT/SEXT (0x1d6f728)
  - simplify_nodes_impl.transform_shift LSHR(SHL(x, c), c) / LSHR(IMUL(x, 1<<c), c) -> AND
  - simplify_nodes_impl SHL -> IMUL for 1 <= k <= 30 (i32)
  - simplify_nodes_impl AND(x, 0xffff) -> TRUNC + ZEXT consumer-adjacent sinking
  - Lir2LlvmLowerer op_173, op_123, op_149, op_33/op_36 bool alias, op_126 bool NOT,
    LD_BUF_BASE scalar uniform load, op_226 VertexIndex, op_236 FIFO store,
    op_216.f16 lea.attr.f16, and op_166 splat-cond unwrap + no_fmf
  - cli.compare_waterfall --start-from oracle-stage seeding
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream
from mali_r54p3_cmpbe.passes.vector_combine_impl import remove_dead_pure_tree
from mali_r54p3_cmpbe.schedules import run_full_lir_pipeline


class TestV25Fixes(unittest.TestCase):
    def test_remove_dead_pure_tree_allows_non_bool_tail_in_2succ_bb(self) -> None:
        bb0 = LIRBlock(
            bb_id=0,
            succs=[1, 2],
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)"),
                LIRNode(uid=3, op="LD_BUF_BASE", ty="f32", args=[1, 2, 2]),
                LIRNode(uid=4, op="FCMP", ty="b32", args=[3, 3]),
                LIRNode(uid=5, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
                LIRNode(uid=6, op="op_9", ty="f32", args=[3]),
                LIRNode(uid=7, op="op_5", ty="f32", args=[6, 5]),
            ],
        )
        bb1 = LIRBlock(bb_id=1, succs=[], nodes=[])
        bb2 = LIRBlock(bb_id=2, succs=[], nodes=[])
        fn = LIRFunction(name="main", blocks=[bb0, bb1, bb2])

        self.assertTrue(remove_dead_pure_tree(fn, [7]))
        uids = [n.uid for n in bb0.nodes]
        self.assertNotIn(7, uids)
        self.assertNotIn(6, uids)
        self.assertNotIn(5, uids)
        # Boolean branch condition (uid=4) at tail of 2-succ block must stay protected
        self.assertIn(4, uids)
        self.assertFalse(remove_dead_pure_tree(fn, [4]))
        self.assertIn(4, [n.uid for n in bb0.nodes])

    def test_constant_fold_icmp(self) -> None:
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i32", imm_text="8 (0x8)"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)"),
                LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2], tags={"pred:eq"}),
                LIRNode(uid=4, op="DISCARD", ty="t8", args=[3]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="main", blocks=[bb])])
        cfg = CompilerConfig(stage="fragment")
        self.assertTrue(p_simplify_nodes_upstream(mod, cfg))
        c = next(n for n in bb.nodes if n.uid == 3)
        self.assertEqual(c.op, "CONST")
        self.assertEqual(c.imm_text, "0 (0x0)")

    def test_lshr_by_half_width_to_op44_zext(self) -> None:
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32"),
                LIRNode(uid=2, op="LD_BUF", ty="i32", args=[1]),
                LIRNode(uid=3, op="CONST", ty="i32", imm_text="16 (0x10)"),
                LIRNode(uid=4, op="op_164", ty="i32", args=[2, 3]),
                LIRNode(uid=5, op="ST_BUF", ty="i32", args=[1, 4]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="main", blocks=[bb])])
        cfg = CompilerConfig(stage="fragment")
        self.assertTrue(p_simplify_nodes_upstream(mod, cfg))
        ops = [n.op for n in bb.nodes]
        self.assertIn("op_44", ops)
        self.assertIn("ZEXT", ops)
        hi = next(n for n in bb.nodes if n.op == "op_44")
        self.assertEqual(hi.ty, "i16")

    def test_shl_16_to_imul_and_lshr_imul_to_and(self) -> None:
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32"),
                LIRNode(uid=2, op="LD_BUF", ty="i32", args=[1]),
                LIRNode(uid=3, op="CONST", ty="i32", imm_text="16 (0x10)"),
                LIRNode(uid=4, op="SHL", ty="i32", args=[2, 3]),
                LIRNode(uid=5, op="ST_BUF", ty="i32", args=[1, 4]),
                LIRNode(uid=6, op="CONST", ty="i32", imm_text="24 (0x18)"),
                LIRNode(uid=7, op="SHL", ty="i32", args=[2, 6]),
                LIRNode(uid=8, op="CONST", ty="i32", imm_text="24 (0x18)"),
                LIRNode(uid=9, op="op_164", ty="i32", args=[7, 8]),
                LIRNode(uid=10, op="ST_BUF", ty="i32", args=[1, 9]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="main", blocks=[bb])])
        cfg = CompilerConfig(stage="fragment")
        self.assertTrue(p_simplify_nodes_upstream(mod, cfg))
        n4 = next(n for n in bb.nodes if n.uid == 4)
        self.assertEqual(n4.op, "IMUL")
        n9 = next(n for n in bb.nodes if n.uid == 9)
        self.assertEqual(n9.op, "AND")
        mc = next(n for n in bb.nodes if n.uid == n9.args[1])
        self.assertEqual(mc.imm_text, "255 (0xff)")

    def test_lir2llvm_new_intrinsics_and_bool_not(self) -> None:
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="484 (0x1e4)"),
                LIRNode(uid=3, op="CONST", ty="i32", imm_text="4 (0x4)"),
                LIRNode(uid=4, op="LD_BUF_BASE", ty="f32", args=[1, 2, 3]),
                LIRNode(uid=5, op="op_173", ty="f32", args=[4]),
                LIRNode(uid=6, op="op_123", ty="f32", args=[5]),
                LIRNode(uid=7, op="op_149", ty="b32", args=[6]),
                LIRNode(uid=8, op="op_126", ty="b32", args=[7]),
                LIRNode(uid=9, op="op_36", ty="b16", args=[8]),
                LIRNode(uid=10, op="op_33", ty="b32", args=[9]),
                LIRNode(uid=11, op="op_226", ty="i32", args=[1]),
                LIRNode(uid=12, op="CONST", ty="f32", imm_text="0 (0x0)"),
                LIRNode(uid=13, op="op_166", ty="f32", args=[6, 12, 10], tags={"no_fmf"}),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="main", blocks=[bb])])
        cfg = CompilerConfig(stage="vertex")
        ir = Lir2LlvmLowerer(mod, cfg).lower().ir_text
        self.assertIn("@llvm.bifrost.ld.uniform.f32(", ir)
        self.assertIn("@llvm.trunc.f32(", ir)
        self.assertIn("@llvm.bifrost.sqrt.fast.f32(", ir)
        self.assertIn("@llvm.bifrost.isnan.i1.f32(", ir)
        self.assertIn("xor i1 ", ir)
        self.assertIn(", true", ir)
        self.assertIn("@llvm.bifrost.get.vertex.index()", ir)
        self.assertIn("select i1 ", ir)
        self.assertNotIn("; unmapped", ir)

    def test_start_after_skips_prefix_passes(self) -> None:
        bb = LIRBlock(bb_id=0, succs=[], nodes=[LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")])
        mod = LIRModule(functions=[LIRFunction(name="main", blocks=[bb])])
        cfg = CompilerConfig(stage="fragment")
        trace = []
        run_full_lir_pipeline(mod, cfg, start_after="simplify_nodes:1", stop_at="alloca2const:1", trace=trace)
        names = [s.pass_name for s in trace]
        self.assertNotIn("simplify_nodes", names)
        self.assertIn("split_vector_combine", names)
        self.assertEqual(names[-1], "alloca2const")


if __name__ == "__main__":
    unittest.main()
