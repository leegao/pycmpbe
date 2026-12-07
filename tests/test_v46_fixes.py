"""Regression unit tests for Checkpoint v46 fixes."""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRNode
from mali_r54p3_cmpbe.lir2llvm.spirv_match import LirIOSig, SpvIOSig, _greedy_bipartite_match
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    canonicalize_compare_const_lhs,
    p_simplify_nodes_upstream,
)
from mali_r54p3_cmpbe.passes.vector_combine_impl import _fold_swizzle_of_const


class TestV46Fixes(unittest.TestCase):
    def test_swizzle_const_undef_lanes_fill_first_valid(self) -> None:
        """0x1d517d0 (0x1d52064-0x1d52080): undef swizzle lanes fill with src[first_valid_idx]."""
        fn = LIRFunction(name="f")
        b = LIRBlock(bb_id=0)
        c = LIRNode(uid=1, op="CONST", ty="v2f32", imm_text="1 (0x3f800000)", const_lanes=[0x3F800000, 0x40000000])
        swz = LIRNode(uid=2, op="EXTRACT_0", ty="v4f32", args=[1], swizzle=[-1, -1, -1, 1])
        b.nodes = [c, swz]
        fn.blocks = [b]
        self.assertTrue(_fold_swizzle_of_const(fn, swz, c))
        self.assertEqual(swz.op, "CONST")
        self.assertEqual(swz.const_lanes, [0x40000000, 0x40000000, 0x40000000, 0x40000000])

    def test_canonicalize_compare_const_lhs_swaps_cse_pred(self) -> None:
        """0x1d6eb20: swapping ICMP/FCMP(CONST, x) -> (x, CONST) must also swap cse_pred."""
        fn = LIRFunction(name="f")
        b = LIRBlock(bb_id=0)
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        x = LIRNode(uid=2, op="op_38", ty="i32", args=[])
        cmp_n = LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2], tags={"cse_pred:OpUGreaterThanEqual"})
        b.nodes = [c0, x, cmp_n]
        fn.blocks = [b]
        self.assertTrue(canonicalize_compare_const_lhs(cmp_n, fn.node_map()))
        self.assertEqual(cmp_n.args, [2, 1])
        self.assertIn("cse_pred:OpULessThanEqual", cmp_n.tags)
        self.assertNotIn("cse_pred:OpUGreaterThanEqual", cmp_n.tags)

    def test_canonicalize_fcmp_not_equal_swaps_cse_pred_polarity(self) -> None:
        """Swapping FCMP(CONST, x) flips OpFOrdNotEqual_0 <-> OpFOrdNotEqual_1."""
        fn = LIRFunction(name="f")
        b = LIRBlock(bb_id=0)
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        x = LIRNode(uid=2, op="LD_BUF_BASE", ty="f32", args=[])
        fcmp = LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2], tags={"cse_pred:OpFOrdNotEqual_0"})
        b.nodes = [c0, x, fcmp]
        fn.blocks = [b]
        self.assertTrue(canonicalize_compare_const_lhs(fcmp, fn.node_map()))
        self.assertIn("cse_pred:OpFOrdNotEqual_1", fcmp.tags)

    def test_hungarian_bipartite_match_avoids_greedy_trap(self) -> None:
        """Hungarian matching finds global optimum where greedy matching fails (d5058f27 pattern)."""
        s0 = LIRNode(uid=10, op="SYMBOL", ty="p1.ptr32")
        s1 = LIRNode(uid=11, op="SYMBOL", ty="p1.ptr32")
        l0 = LirIOSig(sym=s0, order_idx=0, lanes={0, 1}, sig_ops={"clamp"}, sig_consts={("mul", 1), ("mul", 2)})
        l1 = LirIOSig(sym=s1, order_idx=1, lanes={0, 1, 2, 3}, sig_ops=set(), sig_consts={("mul", 1)})
        spv0 = SpvIOSig(vid=100, decl_idx=0, storage_class="Input", lanes={0, 1, 2, 3}, sig_ops={"clamp"}, sig_consts={("mul", 1)}, first_use_pos=10)
        spv1 = SpvIOSig(vid=101, decl_idx=1, storage_class="Input", lanes={0, 1}, sig_ops={"clamp"}, sig_consts={("mul", 1), ("mul", 2)}, first_use_pos=20)
        res = _greedy_bipartite_match([l0, l1], [spv0, spv1], is_output=False)
        self.assertEqual(res[10].vid, 101)
        self.assertEqual(res[11].vid, 100)


if __name__ == "__main__":
    unittest.main()
