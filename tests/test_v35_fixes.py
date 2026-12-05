"""Checkpoint v35 unit tests: coalesce_fifo_attributes anchoring, conditional_select
short-circuit folding & op-weight table, constant_fold_blocks DISCARD PHI edge removal,
and normalize_before_llvm folded CONST placement."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import constant_fold_function
from mali_r54p3_cmpbe.passes.conditional_select_impl import (
    _calc_op_weight,
    _fold_shortcircuit_branches,
)
from mali_r54p3_cmpbe.passes.variants_meta import (
    p_coalesce_fifo_attributes,
    p_normalize_before_llvm,
)


class TestV35Fixes(unittest.TestCase):
    def test_coalesce_fifo_attributes_single_block_anchor(self) -> None:
        """Single-block vertex shader places SYMBOL.p1.ptr32 between EXTRACT_0 and op_66."""
        val = LIRNode(uid=1, op="CONST", ty="f32", imm_text="16 (0x41800000)")
        old_sym = LIRNode(uid=2, op="SYMBOL", ty="p1.ptr32", tags={"pos_fifo:PointSize"})
        st = LIRNode(uid=3, op="op_216", ty="f32", args=[2, 1])
        b0 = LIRBlock(bb_id=5, nodes=[val, old_sym, st])
        fn = LIRFunction(name="main", blocks=[b0])
        mod = LIRModule(functions=[fn])
        self.assertTrue(p_coalesce_fifo_attributes(mod, CompilerConfig(stage="vertex")))
        ops = [n.op for n in b0.nodes]
        # UNDEF[st=2], CONST, op_40, BITCAST, EXTRACT_0, SYMBOL, op_66, BITCAST, op_236
        self.assertEqual(
            ops,
            ["CONST", "SYMBOL", "UNDEF", "CONST", "op_40", "BITCAST", "EXTRACT_0", "SYMBOL", "op_66", "BITCAST", "op_236"],
        )

    def test_calc_op_weight_free_ops_and_bitcast_unwrap(self) -> None:
        """cmpbep_calc_op_weight (0x1da8630) assigns weight 0 to BITCAST/op_166/FCMP/FNEG."""
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        neg = LIRNode(uid=2, op="op_8", ty="f32", args=[1])
        fcmp = LIRNode(uid=3, op="FCMP", ty="b32", args=[2, 1])
        mux = LIRNode(uid=4, op="op_166", ty="f32", args=[1, 2, 3])
        bc = LIRNode(uid=5, op="BITCAST", ty="i32", args=[4])
        bb = LIRBlock(bb_id=1, nodes=[c0, neg, fcmp, mux, bc])
        bb_nodes = {n.uid: n for n in bb.nodes}
        # 0x1da8630: BITCAST unwraps op_166 (0x40e4d7 -> 0); op_166(3-arg)=1, FCMP(2-arg)=2, op_8(1-arg)=3, CONST=1 => 7.
        self.assertEqual(_calc_op_weight(5, bb, bb_nodes, set()), 7)

    def test_fold_shortcircuit_and_branch(self) -> None:
        """Phase 1 folds pred -> (other, bb) -> (other, target) into pred -> (other, target) with AND."""
        c1 = LIRNode(uid=1, op="FCMP", ty="b32", args=[])
        c2 = LIRNode(uid=2, op="FCMP", ty="b32", args=[])
        p0 = LIRNode(uid=3, op="CONST", ty="i32", imm_text="7 (0x7)")
        phi = LIRNode(uid=4, op="PHI", ty="i32", args=[3, 3])
        pred = LIRBlock(bb_id=10, succs=[30, 20], nodes=[c1])
        bb = LIRBlock(bb_id=20, succs=[30, 40], nodes=[c2])
        other = LIRBlock(bb_id=30, succs=[], nodes=[p0, phi])
        target = LIRBlock(bb_id=40, succs=[], nodes=[])
        fn = LIRFunction(name="main", blocks=[pred, bb, other, target])
        cached: dict[int, LIRNode | None] = {}
        self.assertTrue(_fold_shortcircuit_branches(fn, cached))
        self.assertEqual(pred.succs, [30, 40])
        self.assertEqual([b.bb_id for b in fn.blocks], [10, 30, 40])
        self.assertEqual(pred.nodes[-1].op, "AND")
        self.assertEqual(phi.args, [3])

    def test_constant_fold_dead_discard_removes_undef_phi_arg(self) -> None:
        """Folding CONST.b16 0 branch removes UNDEF slot from exit PHI even if dead_bb != succs[0]."""
        undef = LIRNode(uid=1, op="UNDEF", ty="v4f32")
        val = LIRNode(uid=2, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        c0 = LIRNode(uid=3, op="CONST", ty="b16", imm_text="0 (0x0)")
        tomb = LIRNode(uid=4, op="CONST", ty="b16", imm_text="65535 (0xffff)", st=2)
        phi = LIRNode(uid=5, op="PHI", ty="v4f32", args=[1, 2])
        use = LIRNode(uid=6, op="BLEND", ty="t8", args=[5])
        b0 = LIRBlock(bb_id=10, succs=[20, 30], nodes=[undef, val, c0])
        b_keep = LIRBlock(bb_id=20, succs=[40], nodes=[])
        b_dead = LIRBlock(bb_id=30, succs=[40], nodes=[tomb])
        b_exit = LIRBlock(bb_id=40, succs=[], nodes=[phi, use])
        fn = LIRFunction(name="main", blocks=[b0, b_keep, b_dead, b_exit])
        self.assertTrue(constant_fold_function(fn))
        self.assertEqual(use.args, [2])
        self.assertEqual(phi.st, 2)
        self.assertEqual(undef.st, 2)

    def test_normalize_before_llvm_folded_vc_const_placement(self) -> None:
        """Folded op_66 -> CONST in normalize_before_llvm moves after non-consuming nodes if no same-BB user."""
        c1 = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        undef = LIRNode(uid=2, op="UNDEF", ty="v4f32")
        vc = LIRNode(uid=3, op="op_66", ty="v4f32", args=[1, 2], combine_mask=[0, 0, 1, 1])
        other = LIRNode(uid=4, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        b0 = LIRBlock(bb_id=1, succs=[2], nodes=[c1, undef, vc, other])
        phi = LIRNode(uid=5, op="PHI", ty="v4f32", args=[3])
        b1 = LIRBlock(bb_id=2, succs=[], nodes=[phi])
        fn = LIRFunction(name="main", blocks=[b0, b1])
        mod = LIRModule(functions=[fn])
        self.assertTrue(p_normalize_before_llvm(mod, CompilerConfig()))
        # Folded CONST (uid=3) should now sit after `other` (uid=4) in b0
        self.assertEqual([n.op for n in b0.nodes if n.st != 2][-1], "CONST")
        self.assertEqual([n.uid for n in b0.nodes if n.st != 2][-1], 3)


if __name__ == "__main__":
    unittest.main()
