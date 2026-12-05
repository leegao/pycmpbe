"""Regression tests for Checkpoint v32 fixes.

Covers:
1. `cse_nodes` `cmpbep_node_cse_equal_fadd_flip_sign` (`0x1d9f030`) Case 2:
   `FADD(FNEG(a), FNEG(b))` vs `FADD(a, b)` -> `FNEG(FADD(a, b))` (both
   operand orders and double-negation reuse `0x1d61068`).
2. `p_remove_dead_code` per-lane vector `PHI` narrowing (`process_node`
   `0x1d84438..0x1d8458c` + `0x1d857f8..0x1d85864` + `0x1da4720`):
   narrows `PHI.v4f32` to `PHI.f32` when all live users demand only lane 2,
   emits incoming operands in `cmpbe_add_phi_node_src` (`0x1da72d0`) order,
   and replaces old `PHI` with a widening `EXTRACT_0.v4f32` at BB tail.
3. `trace_shape.py` conformance registrations for `remove_dead_code`,
   `constant_fold_blocks`, `optimize_basic_block_joins`, `conditional_select`,
   and `optimize_precision`.
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes, p_remove_dead_code
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV32Fixes(unittest.TestCase):
    def test_cse_fadd_both_negated_vs_unnegated(self) -> None:
        """cmpbep_node_cse_equal_fadd_flip_sign (0x1d9f030) Case 2: FADD(-a, -b) -> -(a + b)."""
        b = LIRBlock(bb_id=4, succs=[], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="f32", args=[]),
            LIRNode(uid=2, op="LD_BUF_BASE", ty="f32", args=[]),
            LIRNode(uid=3, op="op_8", ty="f32", args=[1]),       # -a
            LIRNode(uid=4, op="op_8", ty="f32", args=[2]),       # -b
            LIRNode(uid=5, op="FADD", ty="f32", args=[3, 4]),    # (-a) + (-b)
            LIRNode(uid=6, op="FADD", ty="f32", args=[2, 1]),    # b + a (commuted!)
            LIRNode(uid=7, op="FADD", ty="f32", args=[5, 6]),    # uses both
        ])
        fn = LIRFunction(name="main", blocks=[b])
        mod = LIRModule(functions=[fn])
        changed = p_cse_nodes(mod, CompilerConfig())
        self.assertTrue(changed)
        # Either %5 or %6 was replaced by op_8(other) and marked st=2
        nmap = fn.node_map()
        self.assertEqual((nmap[5][1].st == 2) + (nmap[6][1].st == 2), 1)
        # A new op_8 node was emitted referencing the surviving FADD
        surv = 6 if nmap[5][1].st == 2 else 5
        fneg_of_surv = [n for n in b.nodes if n.op == "op_8" and n.args == [surv]]
        self.assertEqual(len(fneg_of_surv), 1)
        self.assertIn(fneg_of_surv[0].uid, nmap[7][1].args)

    def test_remove_dead_code_narrows_single_live_lane_vector_phi(self) -> None:
        """process_node (0x1d84438) narrows PHI.v4f32 -> PHI.f32 when only lane 2 is live."""
        b_p0 = LIRBlock(bb_id=4, succs=[6], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="v4f32", args=[]),
            LIRNode(uid=2, op="BITCAST", ty="f32", args=[]),
            LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[-1, -1, 0, -1]),
            LIRNode(uid=4, op="op_66", ty="v4f32", args=[1, 3], combine_mask=[0, 0, 1, 0]),
        ])
        b_p1 = LIRBlock(bb_id=5, succs=[6], nodes=[
            LIRNode(uid=5, op="BITCAST", ty="f32", args=[]),
            LIRNode(uid=6, op="EXTRACT_0", ty="v4f32", args=[5], swizzle=[-1, -1, 0, -1]),
            LIRNode(uid=7, op="op_66", ty="v4f32", args=[1, 6], combine_mask=[0, 0, 1, 0]),
        ])
        b_join = LIRBlock(bb_id=6, succs=[], nodes=[
            LIRNode(uid=8, op="PHI", ty="v4f32", args=[4, 7]),
            LIRNode(uid=9, op="EXTRACT_0", ty="f32", args=[8], swizzle=[2]),
            LIRNode(uid=10, op="ST_BUF", ty="f32", args=[1, 9]),
        ])
        fn = LIRFunction(name="main", blocks=[b_p0, b_p1, b_join])
        mod = LIRModule(functions=[fn])
        changed = p_remove_dead_code(mod, CompilerConfig())
        self.assertTrue(changed)
        # b_join[0] is now narrowed PHI.f32 with reversed incoming order [5, 2]
        self.assertEqual(b_join.nodes[0].op, "PHI")
        self.assertEqual(b_join.nodes[0].ty, "f32")
        self.assertEqual(b_join.nodes[0].args, [5, 2])
        # Widening EXTRACT_0.v4f32 of the new PHI was inserted and wired into %9
        widen = [n for n in b_join.nodes if n.op == "EXTRACT_0" and n.ty == "v4f32" and n.args == [b_join.nodes[0].uid]]
        self.assertEqual(len(widen), 1)
        self.assertEqual(widen[0].swizzle, [-1, -1, 0, -1])
        self.assertEqual(fn.node_map()[9][1].args, [widen[0].uid])

    def test_trace_shape_v32_helpers_registered(self) -> None:
        """Verify trace_shape.py registers newly modeled v32 helpers across passes."""
        self.assertIn("cmpbep_create_identity_swizzle_from_mask", KNOWN_PASS_SHAPES["remove_dead_code"].expected_helpers)
        self.assertIn("cmpbe_add_phi_node_src", KNOWN_PASS_SHAPES["remove_dead_code"].expected_helpers)
        self.assertIn("cmpbep_fix_phi_preds_on_edge_delete", KNOWN_PASS_SHAPES["constant_fold_blocks"].expected_helpers)
        self.assertIn("cmpbep_cdep_tracker_add", KNOWN_PASS_SHAPES["optimize_basic_block_joins"].expected_helpers)
        self.assertIn("cmpbep_node_edge_change_pred", KNOWN_PASS_SHAPES["conditional_select"].expected_helpers)
        self.assertIn("optimize_swizzle_of_phi", KNOWN_PASS_SHAPES["optimize_precision"].expected_helpers)


if __name__ == "__main__":
    unittest.main()
