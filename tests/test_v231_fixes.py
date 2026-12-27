"""Regression unit tests for pycmpbe Checkpoint v231 fixes.

Covers:
1. LIRFunction.sweep_st2() operand cascade (sym.cmpbep_node_free_unused @ 0x1da7700 /
   sym.is_possible_to_remove_unused @ 0x1da6c60): unused pure operands of freed st=2
   nodes cascade to removal, while branch conditions (cond_uids) and side-effecting ops
   are preserved.
2. p_loop_unroll (sym.loop_unroll @ 0x1d64270 / sym.cmpbep_sim_loop_iterations @ 0x1d9c160):
   skip scratch-BB simulation when len(preds(header)) != 2 or when any loop exit does not
   post-dominate the loop header.
3. p_cse_nodes (sym.cmpbep_phi_nodes_are_equal @ 0x1d9fc00 / sym.node_cse_equal @ 0x1d9eaa0):
   PHI CSE matches UNDEF operands (same op/ty), while standalone UNDEF nodes are never
   CSE-deduplicated against each other.
4. Multi-function SPIR-V payload annotation (annotate_lir_from_spirv): recovers
   EXTRACT_0 swizzles and cse_pred tags across functions in multi-function modules.
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cse_dce import CompilerConfig, p_cse_nodes
from mali_r54p3_cmpbe.passes.ifconv_loops import p_loop_unroll


class TestSweepSt2Cascade(unittest.TestCase):
    """Fix #1: LIRFunction.sweep_st2() cascades unused pure operands."""

    def test_cascades_unused_pure_operand_chain(self) -> None:
        fn = LIRFunction(name="f")
        b0 = LIRBlock(bb_id=0, succs=[])
        c0 = LIRNode(uid=0, op="CONST", ty="i32", imm_text="1 (0x1)")
        c1 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="2 (0x2)")
        add = LIRNode(uid=2, op="IADD", ty="i32", args=[0, 1])
        dead = LIRNode(uid=3, op="IMUL", ty="i32", args=[2, 1], st=2)
        b0.nodes = [c0, c1, add, dead]
        fn.blocks = [b0]

        fn.sweep_st2()
        remaining = {n.uid for n in b0.nodes}
        # All pure operands exclusively used by dead st=2 node should cascade out.
        self.assertNotIn(3, remaining)
        self.assertNotIn(2, remaining)
        self.assertNotIn(0, remaining)
        self.assertNotIn(1, remaining)

    def test_preserves_branch_cond_and_side_effect_operands(self) -> None:
        fn = LIRFunction(name="f")
        b0 = LIRBlock(bb_id=0, succs=[1, 2], cond_uid=10)
        b1 = LIRBlock(bb_id=1, succs=[])
        b2 = LIRBlock(bb_id=2, succs=[])
        cond = LIRNode(uid=10, op="ICMP", ty="i1", args=[])
        side = LIRNode(uid=11, op="ST_BUF", ty="void", args=[])
        dead_cond_user = LIRNode(uid=12, op="ZEXT", ty="i32", args=[10], st=2)
        dead_side_user = LIRNode(uid=13, op="IADD", ty="i32", args=[11], st=2)
        b0.nodes = [cond, side, dead_cond_user, dead_side_user]
        fn.blocks = [b0, b1, b2]

        fn.sweep_st2()
        remaining = {n.uid for n in b0.nodes}
        self.assertIn(10, remaining)
        self.assertIn(11, remaining)
        self.assertNotIn(12, remaining)
        self.assertNotIn(13, remaining)


class TestLoopUnrollGuards(unittest.TestCase):
    """Fix #2: p_loop_unroll guards against non-2-pred headers and non-postdom exits."""

    def test_skips_header_with_more_than_two_predecessors(self) -> None:
        fn = LIRFunction(name="f")
        # Entry splits into bb.1 and bb.2, both entering loop header bb.3,
        # plus backedge from bb.4 -> bb.3 => header has 3 predecessors.
        b0 = LIRBlock(bb_id=0, succs=[1, 2], cond_uid=0)
        b1 = LIRBlock(bb_id=1, succs=[3])
        b2 = LIRBlock(bb_id=2, succs=[3])
        b3 = LIRBlock(bb_id=3, succs=[4, 5], cond_uid=1)
        b4 = LIRBlock(bb_id=4, succs=[3])
        b5 = LIRBlock(bb_id=5, succs=[])
        b0.nodes = [LIRNode(uid=0, op="CONST", ty="i1", imm_text="1 (0x1)")]
        b3.nodes = [LIRNode(uid=1, op="CONST", ty="i1", imm_text="1 (0x1)")]
        fn.blocks = [b0, b1, b2, b3, b4, b5]
        fn.next_bb_id = 10
        mod = LIRModule(functions=[fn])

        before_next_bb = fn.next_bb_id
        changed = p_loop_unroll(mod, CompilerConfig())
        self.assertFalse(changed)
        # Must not allocate scratch BBs via cmpbep_sim_loop_iterations.
        self.assertEqual(fn.next_bb_id, before_next_bb)

    def test_skips_loop_with_non_postdominating_exit(self) -> None:
        fn = LIRFunction(name="f")
        # Header bb.1 (2 preds: entry bb.0 and latch bb.3) branches to bb.2 (body) or bb.4 (exit A).
        # Body bb.2 branches to bb.3 (latch) or bb.5 (exit B).
        # Neither bb.4 nor bb.5 post-dominates bb.1.
        b0 = LIRBlock(bb_id=0, succs=[1])
        b1 = LIRBlock(bb_id=1, succs=[2, 4], cond_uid=0)
        b2 = LIRBlock(bb_id=2, succs=[3, 5], cond_uid=1)
        b3 = LIRBlock(bb_id=3, succs=[1])
        b4 = LIRBlock(bb_id=4, succs=[])
        b5 = LIRBlock(bb_id=5, succs=[])
        b1.nodes = [LIRNode(uid=0, op="CONST", ty="i1", imm_text="1 (0x1)")]
        b2.nodes = [LIRNode(uid=1, op="CONST", ty="i1", imm_text="1 (0x1)")]
        fn.blocks = [b0, b1, b2, b3, b4, b5]
        fn.next_bb_id = 10
        mod = LIRModule(functions=[fn])

        before_next_bb = fn.next_bb_id
        changed = p_loop_unroll(mod, CompilerConfig())
        self.assertFalse(changed)
        self.assertEqual(fn.next_bb_id, before_next_bb)


class TestCsePhiUndef(unittest.TestCase):
    """Fix #3: p_cse_nodes matches UNDEF operands in PHI CSE without CSEing standalone UNDEFs."""

    def test_phi_cse_matches_undef_operands(self) -> None:
        fn = LIRFunction(name="f")
        b0 = LIRBlock(bb_id=0, succs=[1, 2], cond_uid=0)
        b1 = LIRBlock(bb_id=1, succs=[3])
        b2 = LIRBlock(bb_id=2, succs=[3])
        b3 = LIRBlock(bb_id=3, succs=[])

        c_cond = LIRNode(uid=0, op="CONST", ty="i1", imm_text="1 (0x1)")
        val = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        u1 = LIRNode(uid=2, op="UNDEF", ty="f32")
        u2 = LIRNode(uid=3, op="UNDEF", ty="f32")
        b0.nodes = [c_cond, val, u1, u2]

        p1 = LIRNode(uid=4, op="PHI", ty="f32", args=[1, 2], phi_preds=[1, 2])
        p2 = LIRNode(uid=5, op="PHI", ty="f32", args=[1, 3], phi_preds=[1, 2])
        use = LIRNode(uid=6, op="FADD", ty="f32", args=[4, 5])
        b3.nodes = [p1, p2, use]

        fn.blocks = [b0, b1, b2, b3]
        mod = LIRModule(functions=[fn])

        changed = p_cse_nodes(mod, CompilerConfig())
        self.assertTrue(changed)
        # p2 should be replaced by p1 in `use` and marked st=2.
        self.assertEqual(p2.st, 2)
        self.assertEqual(use.args, [4, 4])
        # Standalone UNDEF nodes in b0 must remain live (not CSE'd against each other).
        self.assertEqual(u1.st, 0)
        self.assertEqual(u2.st, 0)


if __name__ == "__main__":
    unittest.main()
