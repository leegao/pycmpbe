"""Unit tests for Checkpoint v33 fixes (M1-M3)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_joins
from mali_r54p3_cmpbe.passes.cse_dce import p_remove_dead_code
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream
from mali_r54p3_cmpbe.passes.vector_combine_impl import remove_dead_pure_tree


class TestV33Fixes(unittest.TestCase):
    """Regression tests for Checkpoint v33 RE-driven fixes."""

    def test_remove_dead_code_narrows_vector_alu_chain_with_tombstones(self) -> None:
        """process_node (0x1d84eb8) narrows op_66->ZEXT->IADD->op_150->op_131 to scalar."""
        b = LIRBlock(bb_id=1, succs=[], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="v2i16", args=[]),
            LIRNode(uid=2, op="LD_BUF_BASE", ty="v2i16", args=[]),
            LIRNode(uid=3, op="EXTRACT_0", ty="v2i16", args=[2], swizzle=[-1, 0]),
            LIRNode(uid=4, op="op_66", ty="v2i16", args=[1, 3]),
            LIRNode(uid=5, op="ZEXT", ty="v2i32", args=[4]),
            LIRNode(uid=6, op="CONST", ty="v2i32", imm_text="4294967297 (0x100000001)"),
            LIRNode(uid=7, op="IADD", ty="v2i32", args=[5, 6]),
            LIRNode(uid=8, op="EXTRACT_0", ty="i32", args=[7], swizzle=[1]),
            LIRNode(uid=9, op="ST_BUF", ty="i32", args=[1, 8]),
        ])
        fn = LIRFunction(name="main", blocks=[b])
        mod = LIRModule(functions=[fn])
        changed = p_remove_dead_code(mod, CompilerConfig())
        self.assertTrue(changed)
        live_ops = [(n.op, n.ty) for n in b.nodes if n.st != 2]
        self.assertIn(("ZEXT", "i32"), live_ops)
        self.assertIn(("IADD", "i32"), live_ops)
        self.assertIn(("CONST", "i32"), live_ops)
        st2_ops = [(n.op, n.ty) for n in b.nodes if n.st == 2]
        self.assertIn(("op_66", "v2i16"), st2_ops)
        self.assertIn(("ZEXT", "v2i32"), st2_ops)
        self.assertIn(("IADD", "v2i32"), st2_ops)

    def test_remove_dead_pure_tree_sweeps_dead_fcmp(self) -> None:
        """remove_dead_pure_tree deletes dead FCMP and its CONST operand."""
        b = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="f32", args=[]),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)"),
            LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2]),
            LIRNode(uid=4, op="ST_BUF", ty="f32", args=[1, 1]),
        ])
        fn = LIRFunction(name="main", blocks=[b])
        removed = remove_dead_pure_tree(fn, [3])
        self.assertTrue(removed)
        remaining = {n.uid for n in b.nodes}
        self.assertNotIn(3, remaining)
        self.assertNotIn(2, remaining)

    def test_local_size_1_folds_local_invocation_id_and_i64_chain(self) -> None:
        """LocalSize (1, 1, 1) folds EXTRACT(op_248, 0) -> 0 and i64 SEXT/IMUL chain."""
        b = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="op_248", ty="v3i32", args=[]),
            LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)"),
            LIRNode(uid=3, op="EXTRACT", ty="i32", args=[1, 2]),
            LIRNode(uid=4, op="CONST", ty="i32", imm_text="4 (0x4)"),
            LIRNode(uid=5, op="IADD", ty="i32", args=[3, 4]),
            LIRNode(uid=6, op="CONST", ty="i32", imm_text="2 (0x2)"),
            LIRNode(uid=7, op="op_164", ty="i32", args=[5, 6]),
            LIRNode(uid=8, op="op_47", ty="i64", args=[7]),
            LIRNode(uid=9, op="CONST", ty="i64", imm_text="4 (0x4)"),
            LIRNode(uid=10, op="IMUL", ty="i64", args=[8, 9]),
            LIRNode(uid=11, op="ST_BUF", ty="i64", args=[10, 10]),
        ])
        fn = LIRFunction(name="main", blocks=[b])
        mod = LIRModule(functions=[fn], metadata={"local_size": (1, 1, 1)})
        changed = p_simplify_nodes_upstream(mod, CompilerConfig())
        self.assertTrue(changed)
        c_nodes = [n for n in b.nodes if n.op == "CONST" and n.ty == "i64" and n.imm_text == "4 (0x4)"]
        self.assertTrue(len(c_nodes) >= 1)
        self.assertFalse(any(n.op == "IMUL" for n in b.nodes))

    def test_transform_phi_preserves_non_const_duplicate_phi(self) -> None:
        """transform_phi (0x1d7ce08) does not fold multi-edge PHI(x, x) for non-CONST/EXTRACT_0."""
        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="i32", args=[]),
            LIRNode(uid=2, op="ICMP", ty="b32", args=[1, 1]),
        ])
        b1 = LIRBlock(bb_id=1, succs=[3], nodes=[])
        b2 = LIRBlock(bb_id=2, succs=[3], nodes=[])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[
            LIRNode(uid=3, op="PHI", ty="i32", args=[1, 1]),
            LIRNode(uid=4, op="ST_BUF", ty="i32", args=[3, 3]),
        ])
        fn = LIRFunction(name="main", blocks=[b3, b2, b1, b0])
        mod = LIRModule(functions=[fn])
        p_simplify_nodes_upstream(mod, CompilerConfig())
        self.assertTrue(any(n.op == "PHI" and n.uid == 3 for n in b3.nodes))

    def test_optimize_basic_block_joins_uses_consensus_phi_slot(self) -> None:
        """p_optimize_basic_block_joins keeps all PHIs in succ aligned to the same pred slot."""
        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[
            LIRNode(uid=1, op="CONST", ty="i32", imm_text="10 (0xa)"),
            LIRNode(uid=2, op="ICMP", ty="b32", args=[1, 1]),
        ])
        b1 = LIRBlock(bb_id=1, succs=[3, 4], nodes=[
            LIRNode(uid=3, op="CONST", ty="i32", imm_text="20 (0x14)"),
            LIRNode(uid=4, op="ICMP", ty="b32", args=[3, 1]),
        ])
        b3 = LIRBlock(bb_id=3, succs=[5], nodes=[LIRNode(uid=10, op="ST_BUF", ty="i32", args=[3, 3])])
        b4 = LIRBlock(bb_id=4, succs=[5], nodes=[LIRNode(uid=11, op="ST_BUF", ty="i32", args=[3, 3])])
        b5 = LIRBlock(bb_id=5, succs=[6], nodes=[])
        b2 = LIRBlock(bb_id=2, succs=[6], nodes=[
            LIRNode(uid=5, op="CONST", ty="i32", imm_text="30 (0x1e)"),
            LIRNode(uid=9, op="ST_BUF", ty="i32", args=[5, 5]),
        ])
        b6 = LIRBlock(bb_id=6, succs=[], nodes=[
            # Slot 0 comes from b5 (via b1/b3/b4), slot 1 comes from b2 (%5)
            LIRNode(uid=6, op="PHI", ty="i32", args=[3, 5]),
            LIRNode(uid=7, op="PHI", ty="i32", args=[1, 5]),
            LIRNode(uid=8, op="ST_BUF", ty="i32", args=[6, 7]),
        ])
        fn = LIRFunction(name="main", blocks=[b6, b2, b5, b4, b3, b1, b0])
        mod = LIRModule(functions=[fn])
        changed = p_optimize_basic_block_joins(mod, CompilerConfig())
        self.assertTrue(changed)
        phi7 = next(n for n in b6.nodes if n.uid == 7)
        # Slot 0 (%1) must be replicated for b3 & b4, NOT slot 1 (%5)
        self.assertEqual(phi7.args.count(1), 2)
        self.assertEqual(phi7.args.count(5), 1)



    def test_constant_fold_blocks_marks_duplicate_phi_st2(self) -> None:
        """constant_fold_blocks replaces uses of PHI(x, x) and marks it [st=2]."""
        from mali_r54p3_cmpbe.passes.algebraic import p_constant_fold_blocks
        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="i32", args=[]),
            LIRNode(uid=2, op="ICMP", ty="b32", args=[1, 1]),
        ])
        b1 = LIRBlock(bb_id=1, succs=[3], nodes=[])
        b2 = LIRBlock(bb_id=2, succs=[3], nodes=[])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[
            LIRNode(uid=3, op="PHI", ty="i32", args=[1, 1]),
            LIRNode(uid=4, op="ST_BUF", ty="i32", args=[3, 3]),
        ])
        fn = LIRFunction(name="main", blocks=[b3, b2, b1, b0])
        mod = LIRModule(functions=[fn])
        changed = p_constant_fold_blocks(mod, CompilerConfig())
        self.assertTrue(changed)
        self.assertEqual(b3.nodes[0].st, 2)
        self.assertEqual(b3.nodes[1].args, [1, 1])

    def test_optimize_basic_block_sequences_preserves_self_loop_backedge(self) -> None:
        """p_optimize_basic_block_sequences redirects chain_head self-loop to new_id."""
        from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_sequences
        b0 = LIRBlock(bb_id=0, succs=[1], nodes=[LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")])
        b1 = LIRBlock(bb_id=1, succs=[2], nodes=[LIRNode(uid=2, op="PHI", ty="i32", args=[1, 3])])
        b2 = LIRBlock(bb_id=2, succs=[3, 1], nodes=[
            LIRNode(uid=3, op="IADD", ty="i32", args=[2, 1]),
            LIRNode(uid=4, op="ICMP", ty="b32", args=[3, 1]),
        ])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[LIRNode(uid=5, op="ST_BUF", ty="i32", args=[3, 3])])
        fn = LIRFunction(name="main", blocks=[b3, b2, b1, b0], next_bb_id=4)
        mod = LIRModule(functions=[fn])
        changed = p_optimize_basic_block_sequences(mod, CompilerConfig())
        self.assertTrue(changed)
        # Merged loop block (id=4) must retain self-loop [3, 4] and NOT merge b0 into it
        loop_bb = fn.block_by_id(4)
        self.assertIsNotNone(loop_bb)
        self.assertEqual(loop_bb.succs, [3, 4])
        self.assertIsNotNone(fn.block_by_id(0))

    def test_imul_imul_const_reassociation_and_ineg_isub(self) -> None:
        """simplify_nodes folds IMUL(IMUL(x, 32), 16) -> IMUL(x, 512) and INEG(ISUB(5, x)) -> IADD(x, -5)."""
        b = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="i32", args=[]),
            LIRNode(uid=2, op="CONST", ty="i32", imm_text="32 (0x20)"),
            LIRNode(uid=3, op="IMUL", ty="i32", args=[1, 2]),
            LIRNode(uid=4, op="CONST", ty="i32", imm_text="16 (0x10)"),
            LIRNode(uid=5, op="IMUL", ty="i32", args=[3, 4]),
            LIRNode(uid=6, op="CONST", ty="i32", imm_text="5 (0x5)"),
            LIRNode(uid=7, op="op_15", ty="i32", args=[6, 1]),
            LIRNode(uid=8, op="FMUL", ty="i32", args=[7]),
            LIRNode(uid=9, op="ST_BUF", ty="i32", args=[5, 8]),
        ])
        fn = LIRFunction(name="main", blocks=[b])
        mod = LIRModule(functions=[fn])
        changed = p_simplify_nodes_upstream(mod, CompilerConfig())
        self.assertTrue(changed)
        self.assertTrue(any(n.op == "CONST" and n.imm_text == "512 (0x200)" for n in b.nodes))
        self.assertTrue(any(n.op == "IADD" and 1 in n.args for n in b.nodes))


if __name__ == "__main__":
    unittest.main()
