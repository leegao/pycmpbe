"""Checkpoint v34 unit tests: loop_unroll BB-ID accounting, -0.0 formatting,
recursive shift re-simplification, and M2 late-LIR pass helpers."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.codec import format_f32_const
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.ifconv_loops import (
    cmpbep_create_broadcast_swizzle,
    node_cse_equal,
    p_loop_unroll,
    pred_bb_unreachable_given_condition,
    swizzled_components_are_equal,
)
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import transform_shift
from mali_r54p3_cmpbe.passes.variants_meta import (
    all_uses_are_integer_values,
    cmpbep_combine_swizzles,
    upconvert_precision,
)


class TestV34Fixes(unittest.TestCase):
    def test_format_f32_negative_zero(self) -> None:
        self.assertEqual(format_f32_const(-0.0), "-0 (0x80000000)")
        self.assertEqual(format_f32_const(0.0), "0 (0x0)")
        self.assertEqual(format_f32_const(1.0), "1 (0x3f800000)")

    def test_loop_unroll_sim_loop_iterations_bb_id_accounting(self) -> None:
        """Inner natural loop with conditional exit reserves 4 scratch BB IDs (0x1d9c160)."""
        b0 = LIRBlock(bb_id=0, succs=[1])
        b1 = LIRBlock(bb_id=1, succs=[1, 2])  # header == latch, conditional exit to b2
        b2 = LIRBlock(bb_id=2, succs=[])
        fn = LIRFunction(name="main", blocks=[b0, b1, b2], next_bb_id=10)
        mod = LIRModule(functions=[fn])
        p_loop_unroll(mod, CompilerConfig())
        self.assertEqual(fn.next_bb_id, 14)

    def test_transform_shift_chained_lsr_of_imul_pow2(self) -> None:
        """LSHR(LSHR(IMUL(x, 16), 2), 2) simplifies recursively to AND(x, 0xfffffff)."""
        x = LIRNode(uid=1, op="SYMBOL", ty="i32")
        c16 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="16 (0x10)")
        mul = LIRNode(uid=3, op="IMUL", ty="i32", args=[1, 2])
        c2a = LIRNode(uid=4, op="CONST", ty="i32", imm_text="2 (0x2)")
        shr1 = LIRNode(uid=5, op="op_164", ty="i32", args=[3, 4])
        c2b = LIRNode(uid=6, op="CONST", ty="i32", imm_text="2 (0x2)")
        shr2 = LIRNode(uid=7, op="op_164", ty="i32", args=[5, 6])
        use = LIRNode(uid=8, op="IADD", ty="i32", args=[7, 1])
        b0 = LIRBlock(bb_id=0, nodes=[x, c16, mul, c2a, shr1, c2b, shr2, use])
        fn = LIRFunction(name="main", blocks=[b0])
        nmap = fn.node_map()
        changed = transform_shift(fn, b0, shr2, nmap)
        self.assertTrue(changed)
        self.assertEqual(shr2.op, "AND")
        self.assertEqual(shr2.args[0], 1)
        mask_node = fn.node_map()[shr2.args[1]][1]
        self.assertEqual(mask_node.imm_text, "268435455 (0xfffffff)")

    def test_range_analysis_helpers(self) -> None:
        swz = cmpbep_create_broadcast_swizzle(2, 4)
        self.assertEqual(swz[:5], [2, 2, 2, 2, -1])

        a = LIRNode(uid=1, op="CONST", ty="i32", imm_text="7 (0x7)")
        b = LIRNode(uid=2, op="CONST", ty="i32", imm_text="9 (0x9)")
        add1 = LIRNode(uid=3, op="IADD", ty="i32", args=[1, 2])
        add2 = LIRNode(uid=4, op="IADD", ty="i32", args=[2, 1])
        cond1 = LIRNode(uid=5, op="ICMP", ty="b32", args=[3, 4])
        cond2 = LIRNode(uid=6, op="ICMP", ty="b32", args=[3, 4])
        bb0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[a, b, add1, add2, cond1])
        bb1 = LIRBlock(bb_id=1, succs=[], nodes=[cond2])
        bb2 = LIRBlock(bb_id=2, succs=[], nodes=[])
        fn = LIRFunction(name="main", blocks=[bb0, bb1, bb2])
        nmap = fn.node_map()

        self.assertTrue(node_cse_equal(3, 4, nmap))
        self.assertTrue(swizzled_components_are_equal(5, cmpbep_create_broadcast_swizzle(0, 1), 6, nmap))
        preds_map = {1: [bb0], 2: [bb0]}
        self.assertTrue(pred_bb_unreachable_given_condition(fn, bb1, 6, False, nmap, preds_map))
        self.assertFalse(pred_bb_unreachable_given_condition(fn, bb1, 6, True, nmap, preds_map))

    def test_upconvert_precision_memoized_unwrap(self) -> None:
        v = LIRNode(uid=1, op="LD_VAR", ty="f16")
        cast = LIRNode(uid=2, op="op_40", ty="f32", args=[1])
        b0 = LIRBlock(bb_id=0, nodes=[v, cast])
        fn = LIRFunction(name="main", blocks=[b0])
        memo: dict[int, int] = {}
        self.assertEqual(upconvert_precision(2, fn.node_map(), memo), 1)
        self.assertEqual(memo[2], 1)

    def test_normalize_before_llvm_swizzle_and_int_uses(self) -> None:
        self.assertEqual(
            cmpbep_combine_swizzles([1, 0, -1, 2], [3, 2, 1, 0])[:4],
            [2, 3, -1, 1],
        )
        src = LIRNode(uid=1, op="FADD", ty="v2f32")
        ext = LIRNode(uid=2, op="EXTRACT_0", ty="f32", args=[1], tags={"lane:0"})
        f2i = LIRNode(uid=3, op="op_39", ty="i32", args=[2])
        users_ok = {1: [ext], 2: [f2i]}
        self.assertTrue(all_uses_are_integer_values(1, list(range(16)), users_ok))

        fadd_user = LIRNode(uid=4, op="FADD", ty="f32", args=[2, 2])
        users_bad = {1: [ext], 2: [f2i, fadd_user]}
        self.assertFalse(all_uses_are_integer_values(1, list(range(16)), users_bad))


if __name__ == "__main__":
    unittest.main()
