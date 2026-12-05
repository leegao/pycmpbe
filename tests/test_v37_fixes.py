"""Unit tests for Checkpoint v37 fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_constant_fold_blocks
from mali_r54p3_cmpbe.passes.conditional_select_impl import (
    _calc_op_weight,
    run_conditional_select,
)
from mali_r54p3_cmpbe.passes.shrink_phis_impl import p_shrink_phis_upstream
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream


class TestV37Fixes(unittest.TestCase):
    def test_conditional_select_uses_phi_preds_for_mux_order(self) -> None:
        """MUX operand order follows phi.phi_preds rather than preds_map iteration order."""
        cond = LIRNode(uid=1, op="FCMP", ty="b32", args=[])
        v_t = LIRNode(uid=2, op="CONST", ty="i32", imm_text="10 (0xa)")
        v_f = LIRNode(uid=3, op="CONST", ty="i32", imm_text="20 (0x14)")
        # phi.args is [v_f, v_t] with phi_preds=[2, 3], matching false_bb=2, true_bb=3
        phi = LIRNode(uid=4, op="PHI", ty="i32", args=[3, 2], phi_preds=[2, 3])
        use = LIRNode(uid=5, op="IADD", ty="i32", args=[4, 4])

        head = LIRBlock(bb_id=1, succs=[2, 3], nodes=[cond], cond_uid=1)
        false_bb = LIRBlock(bb_id=2, succs=[4], nodes=[v_f])
        true_bb = LIRBlock(bb_id=3, succs=[4], nodes=[v_t])
        join = LIRBlock(bb_id=4, succs=[], nodes=[phi, use])
        fn = LIRFunction(name="main", blocks=[head, false_bb, true_bb, join])
        mod = LIRModule(functions=[fn])

        self.assertTrue(run_conditional_select(mod, CompilerConfig()))
        mux = next(n for b in fn.blocks for n in b.nodes if n.op == "op_166")
        self.assertEqual(mux.args[0], 2)
        self.assertEqual(mux.args[1], 3)

    def test_try_ifconv_discard_false_branch_and_constant_fold(self) -> None:
        """DISCARD in false_bb (succs[0]) hoists with op_126 + CONST.b16 65535 and folds."""
        cond = LIRNode(uid=1, op="FCMP", ty="b32", args=[])
        c_all = LIRNode(uid=2, op="CONST", ty="b16", imm_text="65535 (0xffff)")
        disc = LIRNode(uid=3, op="DISCARD", ty="t8", args=[2])
        ret = LIRNode(uid=4, op="UNDEF", ty="f32")

        head = LIRBlock(bb_id=1, succs=[2, 3], nodes=[cond], cond_uid=1)
        false_bb = LIRBlock(bb_id=2, succs=[3], nodes=[c_all, disc])
        join = LIRBlock(bb_id=3, succs=[], nodes=[ret])
        fn = LIRFunction(name="main", blocks=[head, false_bb, join])
        mod = LIRModule(functions=[fn])

        self.assertTrue(run_conditional_select(mod, CompilerConfig()))
        self.assertTrue(any(n.op == "op_126" for n in head.nodes))
        self.assertTrue(any(n.op == "DISCARD" for n in head.nodes))
        self.assertEqual(head.nodes[-1].imm_text, "65535 (0xffff)")

        self.assertTrue(p_constant_fold_blocks(mod, CompilerConfig()))
        self.assertEqual(head.succs, [3])
        self.assertIsNone(fn.block_by_id(2))

    def test_calc_op_weight_only_unwraps_0x20_to_0x32(self) -> None:
        """cmpbep_calc_op_weight (0x1da8630) applies 0x40e4d7 only when unwrapping BITCAST/conv ops."""
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        neg = LIRNode(uid=2, op="op_8", ty="f32", args=[1])
        bc = LIRNode(uid=3, op="BITCAST", ty="i32", args=[2])
        bb = LIRBlock(bb_id=1, nodes=[c0, neg, bc])
        bb_nodes = {n.uid: n for n in bb.nodes}
        # direct op_8 (1-arg) = 3 + CONST(1) = 4; BITCAST unwraps op_8 (0) -> still 4
        self.assertEqual(_calc_op_weight(2, bb, bb_nodes, set()), 4)
        self.assertEqual(_calc_op_weight(3, bb, bb_nodes, set()), 4)

    def test_shrink_phis_blend_and_vector_f16_fold(self) -> None:
        """shrink_phis shrinks v4f32 CONST PHIs feeding BLEND and simplify_nodes folds op_32.v4f32."""
        c1 = LIRNode(
            uid=1, op="CONST", ty="v4f32",
            imm_text="1 (0x3f800000)",
            const_lanes=[0x3F800000, 0x3F800000, 0x3F800000, 0],
        )
        c2 = LIRNode(
            uid=2, op="CONST", ty="v4f32",
            imm_text="1 (0x3f800000)",
            const_lanes=[0x3F800000, 0x3F800000, 0x3F800000, 0],
        )
        phi = LIRNode(uid=3, op="PHI", ty="v4f32", args=[1, 2], phi_preds=[1, 2])
        desc = LIRNode(uid=4, op="LD_BLEND_DESC", ty="i64", args=[])
        cov = LIRNode(uid=5, op="LD_COVERAGE", ty="i16", args=[])
        blend = LIRNode(uid=6, op="BLEND", ty="t8", args=[3, 4, 5])

        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[])
        b1 = LIRBlock(bb_id=1, succs=[3], nodes=[c1])
        b2 = LIRBlock(bb_id=2, succs=[3], nodes=[c2])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[phi, desc, cov, blend])
        fn = LIRFunction(name="main", blocks=[b0, b1, b2, b3])
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig()

        self.assertTrue(p_shrink_phis_upstream(mod, cfg))
        self.assertTrue(any(n.op == "PHI" and n.ty == "v4f16" for n in b3.nodes))
        self.assertTrue(any(n.op == "CONST" and n.ty == "v4f16" and "0x3c003c003c00" in (n.imm_text or "") for n in b1.nodes))

        # simplify_nodes folds op_32.v4f32(CONST.v4f16) -> CONST.v4f32
        self.assertTrue(p_simplify_nodes_upstream(mod, cfg))
        self.assertTrue(any(n.op == "CONST" and n.ty == "v4f32" for n in b3.nodes))


if __name__ == "__main__":
    unittest.main()
