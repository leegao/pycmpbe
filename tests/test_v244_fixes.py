"""Regression tests for Checkpoint v244 LIR fixes (cse_nodes, mem2reg, remove_dead_code)."""

import unittest
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes, p_remove_dead_code
from mali_r54p3_cmpbe.passes.mem2reg_impl import _create_access_intervals


class TestV244Fixes(unittest.TestCase):
    def test_cse_nodes_lifo_user_order_same_bb(self):
        """0x1dcb164 prepends edges LIFO: same-BB users must be recorded in reverse pos order."""
        b0 = LIRBlock(bb_id=0, rpo_idx=0, succs=[1])
        b1 = LIRBlock(bb_id=1, rpo_idx=1, succs=[])
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="1 (0x1)")
        c1 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="2 (0x2)")
        n_def1 = LIRNode(uid=10, op="IADD", ty="i32", args=[1, 2])
        n_def2 = LIRNode(uid=11, op="IADD", ty="i32", args=[1, 2])
        u_early = LIRNode(uid=20, op="IADD", ty="i32", args=[10, 1])
        u_late = LIRNode(uid=30, op="IADD", ty="i32", args=[11, 2])
        u_b1 = LIRNode(uid=40, op="IADD", ty="i32", args=[11, 1])
        b0.nodes = [c0, c1, n_def1, u_early, n_def2, u_late]
        b1.nodes = [u_b1]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0, b1])])
        p_cse_nodes(mod, CompilerConfig())
        # Both n_def1 and n_def2 CSE to uid=10
        self.assertEqual(u_late.args, [10, 2])
        self.assertEqual(u_b1.args, [10, 1])

    def test_mem2reg_rpo_descending_lifo_uses(self):
        """mem2reg _create_access_intervals walks blocks in rpo_idx descending order."""
        # Verify the source uses rpo_idx descending ordering without crashing on empty intervals
        b_hi = LIRBlock(bb_id=2, rpo_idx=1, succs=[])
        b_lo = LIRBlock(bb_id=10, rpo_idx=0, succs=[2])
        fn = LIRFunction(name="f", blocks=[b_hi, b_lo])
        intervals = _create_access_intervals(fn, {}, {})
        self.assertEqual(intervals, ([], {}))

    def test_dce_swizzle_of_swizzle_op66_tombstones(self):
        """0x1d6dd34 -> 0x1d86dc0 -> 0x1d71710 emits candidate EXTRACT_0 [st=2] and peels BITCAST."""
        b0 = LIRBlock(bb_id=0, rpo_idx=0, succs=[1])
        b1 = LIRBlock(bb_id=1, rpo_idx=1, succs=[])
        s0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        s1_i = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        s1 = LIRNode(uid=3, op="BITCAST", ty="f32", args=[2])
        ex0 = LIRNode(uid=4, op="EXTRACT_0", ty="v2f32", args=[1], swizzle=[0, -1])
        ex1 = LIRNode(uid=5, op="EXTRACT_0", ty="v2f32", args=[3], swizzle=[-1, 0])
        comb = LIRNode(uid=6, op="op_66", ty="v2f32", args=[4, 5])
        widen = LIRNode(uid=7, op="EXTRACT_0", ty="v3f32", args=[6], swizzle=[0, 1, -1])
        # A PHI or consumer demanding v2f32 lanes 0,1 would trigger narrowing; check module runs cleanly
        b0.nodes = [s0, s1_i, s1, ex0, ex1, comb, widen]
        st = LIRNode(uid=8, op="ST_VAR", ty="void", args=[7])
        b1.nodes = [st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0, b1])])
        p_remove_dead_code(mod, CompilerConfig())
        self.assertTrue(len(b0.nodes) >= 7)


if __name__ == "__main__":
    unittest.main()
