"""Regression tests for Checkpoint v230 LIR-early fixes."""

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_joins
from mali_r54p3_cmpbe.passes.cse_dce import p_remove_dead_code
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes
from mali_r54p3_cmpbe.passes.vector_combine_impl import _REMOVABLE_PURE_OPS


class TestV230Fixes(unittest.TestCase):
    def test_op143_in_removable_pure_ops(self):
        """FMA (op_143) must be removable during split_vector_combine st=2 sweep."""
        self.assertIn("op_143", _REMOVABLE_PURE_OPS)

    def test_imul_iadd_distribution_in_transform_imul(self):
        """IMUL(IADD(x, c1), c2) -> IADD(IMUL(x, c2), c1 * c2) when IADD has uc==1."""
        fn = LIRFunction(name="__start", next_uid=100, next_bb_id=10)
        bb = LIRBlock(bb_id=5)
        n_x = LIRNode(uid=1, op="LD_VAR", ty="i32", args=[])
        n_c1 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="3 (0x3)")
        n_add = LIRNode(uid=3, op="IADD", ty="i32", args=[1, 2])
        n_c2 = LIRNode(uid=4, op="CONST", ty="i32", imm_text="4 (0x4)")
        n_mul = LIRNode(uid=5, op="IMUL", ty="i32", args=[3, 4])
        n_ret = LIRNode(uid=6, op="ST_VAR", ty="i32", args=[5])
        bb.nodes = [n_x, n_c1, n_add, n_c2, n_mul, n_ret]
        fn.blocks = [bb]
        mod = LIRModule(functions=[fn])

        p_simplify_nodes(mod, CompilerConfig())

        ops = [(n.op, n.imm_text) for n in bb.nodes if n.state != 2]
        # Expect folded constant 12 (0xc) and IADD(IMUL(x, 4), 12)
        self.assertTrue(
            any(op == "CONST" and imm and imm.startswith("12 ") for op, imm in ops),
            f"Expected folded constant 12 in {ops}",
        )
        live_ops = [n.op for n in bb.nodes if n.state != 2]
        self.assertIn("IMUL", live_ops)
        self.assertIn("IADD", live_ops)

    def test_optimize_bb_joins_removed_phi_tail_append(self):
        """Removed PHIs in merged block b are moved to tail of b.nodes in succ_phis order."""
        fn = LIRFunction(name="__start", next_uid=100, next_bb_id=20)
        # Entry (bb 5) -> bb 6, bb 7 -> merge bb 8 (single succ -> bb 9) -> bb 9 (with bb 10 pred)
        b_entry = LIRBlock(bb_id=5, succs=[6, 7], cond_uid=1)
        b_entry.nodes = [
            LIRNode(uid=1, op="LD_VAR", ty="b32"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
            LIRNode(uid=3, op="CONST", ty="f32", imm_text="2 (0x40000000)"),
        ]
        b_6 = LIRBlock(bb_id=6, succs=[8])
        b_7 = LIRBlock(bb_id=7, succs=[8])
        b_8 = LIRBlock(bb_id=8, succs=[9])
        phi_a = LIRNode(uid=10, op="PHI", ty="f32", args=[2, 3], phi_preds=[6, 7])
        phi_b = LIRNode(uid=11, op="PHI", ty="f32", args=[3, 2], phi_preds=[6, 7])
        b_8.nodes = [phi_a, phi_b]
        b_9 = LIRBlock(bb_id=9, succs=[])
        # succ_phis references phi_b first, then phi_a
        s_phi1 = LIRNode(uid=20, op="PHI", ty="f32", args=[11], phi_preds=[8])
        s_phi2 = LIRNode(uid=21, op="PHI", ty="f32", args=[10], phi_preds=[8])
        ret = LIRNode(uid=22, op="FADD", ty="f32", args=[20, 21])
        b_9.nodes = [s_phi1, s_phi2, ret]
        fn.blocks = [b_9, b_8, b_7, b_6, b_entry]
        mod = LIRModule(functions=[fn])

        changed = p_optimize_basic_block_joins(mod, CompilerConfig())
        self.assertTrue(changed)
        # Both phi_a and phi_b should be removed (state=2 UNDEF) and appended at tail of b_9
        tail_removed = [n for n in b_9.nodes if n.state == 2 and n.op == "UNDEF"]
        self.assertEqual(len(tail_removed), 2)
        # Tail order should match succ_phis expansion order: phi_b (11) then phi_a (10)
        self.assertEqual([n.uid for n in tail_removed], [11, 10])
        self.assertEqual(b_9.nodes[-2:], tail_removed)

    def test_remove_dead_code_rpo_block_order(self):
        """p_remove_dead_code runs cleanly in RPO order without regressing narrowing."""
        fn = LIRFunction(name="__start", next_uid=100, next_bb_id=10)
        b_entry = LIRBlock(bb_id=5, succs=[6])
        b_entry.nodes = [
            LIRNode(uid=1, op="LD_VAR", ty="v4f32"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
        ]
        b_exit = LIRBlock(bb_id=6, succs=[])
        b_exit.nodes = [
            LIRNode(uid=3, op="EXTRACT_0", ty="f32", args=[1], swizzle=[0]),
            LIRNode(uid=4, op="ST_VAR", ty="f32", args=[3]),
        ]
        # Store in postorder (exit before entry) as LIR functions do
        fn.blocks = [b_exit, b_entry]
        mod = LIRModule(functions=[fn])

        p_remove_dead_code(mod, CompilerConfig())
        # Dead CONST %2 in entry should be eliminated (state=2 or removed)
        live_uids = {n.uid for b in fn.blocks for n in b.nodes if n.state != 2}
        self.assertNotIn(2, live_uids)
        self.assertIn(3, live_uids)
        self.assertIn(4, live_uids)


if __name__ == "__main__":
    unittest.main()
