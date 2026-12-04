"""Unit tests for Checkpoint v22 upstream-verified LIR fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_sequences
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes
from mali_r54p3_cmpbe.passes.mem_ssa import p_forward_tls_const


class TestV22Fixes(unittest.TestCase):
    def test_forward_tls_const_sweeps_st2_tombstones(self) -> None:
        b = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i32", imm_text="1 (0x1)"),
                LIRNode(uid=2, op="UNDEF", ty="i32", st=2),
                LIRNode(uid=3, op="UNDEF", ty="i32", st=2),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b], next_bb_id=2)])
        changed = p_forward_tls_const(mod, CompilerConfig())
        self.assertTrue(changed)
        self.assertEqual([n.uid for n in b.nodes], [1])

    def test_transform_add_checks_lhs_sub_zero_first_and_removes_dead_op15(self) -> None:
        # IADD(SUB(0, a), SUB(0, b)) -> SUB(SUB(0, b), a), removing dead SUB(0, a) & its CONST 0
        b = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="i32"),
                LIRNode(uid=2, op="SYMBOL", ty="i32"),
                LIRNode(uid=3, op="CONST", ty="i32", imm_text="0 (0x0)"),
                LIRNode(uid=4, op="op_15", ty="i32", args=[3, 1]),
                LIRNode(uid=5, op="CONST", ty="i32", imm_text="0 (0x0)"),
                LIRNode(uid=6, op="op_15", ty="i32", args=[5, 2]),
                LIRNode(uid=7, op="IADD", ty="i32", args=[4, 6]),
                LIRNode(uid=8, op="op_129", ty="i32", args=[7]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b], next_bb_id=2)])
        p_simplify_nodes(mod, CompilerConfig())
        uids = [n.uid for n in b.nodes]
        self.assertNotIn(3, uids)
        self.assertNotIn(4, uids)
        sub_node = next(n for n in b.nodes if n.uid == 7)
        self.assertEqual(sub_node.op, "op_15")
        self.assertEqual(sub_node.args, [6, 1])

    def test_transform_add_reassociates_iadd_constants_and_zero_sum(self) -> None:
        # IADD(IADD(x, 16), 24) -> IADD(x, 40) and IADD(IADD(x, 16), -16) -> x
        b = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="i32"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="16 (0x10)"),
                LIRNode(uid=3, op="IADD", ty="i32", args=[1, 2]),
                LIRNode(uid=4, op="CONST", ty="i32", imm_text="24 (0x18)"),
                LIRNode(uid=5, op="IADD", ty="i32", args=[3, 4]),
                LIRNode(uid=6, op="CONST", ty="i32", imm_text="4294967280 (0xfffffff0)"),
                LIRNode(uid=7, op="IADD", ty="i32", args=[3, 6]),
                LIRNode(uid=8, op="op_129", ty="i32", args=[5]),
                LIRNode(uid=9, op="op_129", ty="i32", args=[7]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b], next_bb_id=2)])
        p_simplify_nodes(mod, CompilerConfig())
        nmap = mod.functions[0].node_map()
        n5 = nmap[5][1]
        self.assertEqual(n5.op, "IADD")
        self.assertEqual(n5.args[0], 1)
        self.assertEqual(nmap[n5.args[1]][1].imm_text, "40 (0x28)")
        self.assertNotIn(7, nmap)
        self.assertEqual(nmap[9][1].args, [1])

    def test_fround_of_sitofp_and_fround_folds_to_child(self) -> None:
        b = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="i32"),
                LIRNode(uid=2, op="op_48", ty="f32", args=[1]),
                LIRNode(uid=3, op="op_169", ty="f32", args=[2]),
                LIRNode(uid=4, op="op_39", ty="i32", args=[3]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b], next_bb_id=2)])
        p_simplify_nodes(mod, CompilerConfig())
        nmap = mod.functions[0].node_map()
        self.assertNotIn(3, nmap)
        self.assertEqual(nmap[4][1].args, [2])

    def test_optimize_basic_block_sequences_respects_max_nodes_and_phi_order(self) -> None:
        b0 = LIRBlock(bb_id=1, nodes=[LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")], succs=[2])
        b1 = LIRBlock(
            bb_id=2,
            nodes=[
                LIRNode(uid=2, op="PHI", ty="i32", args=[1, 1]),
                LIRNode(uid=3, op="PHI", ty="i32", args=[1, 1]),
                LIRNode(uid=4, op="CONST", ty="i32", imm_text="1 (0x1)"),
            ],
            succs=[3],
        )
        b2 = LIRBlock(bb_id=3, nodes=[LIRNode(uid=5, op="CONST", ty="i32", imm_text="2 (0x2)")], succs=[])
        mod = LIRModule(
            functions=[LIRFunction(name="f", blocks=[b2, b1, b0], next_bb_id=4)],
            metadata={"max_nodes_in_bb": 4},
        )
        p_optimize_basic_block_sequences(mod, CompilerConfig())
        # b0 (1) + b1 (3) = 4 <= 4 merges; b2 (1) would make 5 > 4 so stops at 2 blocks!
        fn = mod.functions[0]
        self.assertEqual(len(fn.blocks), 2)
        merged = next(blk for blk in fn.blocks if blk.bb_id == 4)
        # PHI nodes are prepended in reverse order: [3, 2, ...]
        self.assertEqual([n.uid for n in merged.nodes[:2]], [3, 2])

    def test_cse_nodes_does_not_equate_cross_bb_phis(self) -> None:
        b_entry = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
                LIRNode(uid=2, op="CONST", ty="f32", imm_text="2 (0x40000000)"),
            ],
            succs=[2, 3],
        )
        b_a = LIRBlock(
            bb_id=2,
            nodes=[LIRNode(uid=3, op="PHI", ty="f32", args=[1, 2])],
            succs=[4],
        )
        b_b = LIRBlock(
            bb_id=3,
            nodes=[LIRNode(uid=4, op="PHI", ty="f32", args=[1, 2])],
            succs=[4],
        )
        b_join = LIRBlock(
            bb_id=4,
            nodes=[
                LIRNode(uid=5, op="BITCAST", ty="i32", args=[3]),
                LIRNode(uid=6, op="BITCAST", ty="i32", args=[4]),
                LIRNode(uid=7, op="IADD", ty="i32", args=[5, 6]),
            ],
            succs=[],
        )
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b_join, b_b, b_a, b_entry], next_bb_id=5)])
        p_cse_nodes(mod, CompilerConfig())
        nmap = mod.functions[0].node_map()
        self.assertEqual(nmap[5][1].st, 0)
        self.assertEqual(nmap[6][1].st, 0)
        self.assertEqual(nmap[7][1].args, [5, 6])


if __name__ == "__main__":
    unittest.main()
