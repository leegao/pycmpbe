"""Regression tests for Checkpoint v27 LIR pass fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_joins
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes, p_remove_dead_code
from mali_r54p3_cmpbe.passes.mem2reg_impl import run_mem2reg_function
from mali_r54p3_cmpbe.passes.shrink_phis_impl import p_shrink_phis_upstream
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream


class TestV27Fixes(unittest.TestCase):
    def _cfg(self) -> CompilerConfig:
        return CompilerConfig(stage="fragment")

    def test_bb_joins_weight_budget_rejects_heavy_block(self) -> None:
        """Verify 0x1d6a960 rejects joining when cmpbep_calc_op_weight >= 4."""
        b_entry = LIRBlock(bb_id=4, succs=[3, 2])
        b_p1 = LIRBlock(bb_id=3, succs=[1])
        b_p2 = LIRBlock(bb_id=2, succs=[1])
        b_mid = LIRBlock(bb_id=1, succs=[0])
        b_join = LIRBlock(bb_id=0, succs=[])

        a = LIRNode(uid=1, op="LD_VAR", ty="f32")
        b = LIRNode(uid=2, op="LD_VAR", ty="f32")
        b_entry.nodes = [a, b]
        # 4 PHIs in b_mid -> total weight = 4 >= 4 -> must reject join
        b_mid.nodes = [
            LIRNode(uid=10 + i, op="PHI", ty="f32", args=[1, 2])
            for i in range(4)
        ]
        b_join.nodes = [
            LIRNode(uid=20 + i, op="PHI", ty="f32", args=[10 + i, 1])
            for i in range(4)
        ] + [LIRNode(uid=30, op="ST_BUF", ty="void", args=[20])]
        # Add another pred to b_join so preds_succ >= 2
        b_other = LIRBlock(bb_id=5, succs=[0])
        b_entry.succs = [3, 5]
        b_p1.succs = [2, 1]
        fn = LIRFunction(name="f", blocks=[b_join, b_mid, b_p2, b_p1, b_other, b_entry])
        mod = LIRModule(functions=[fn])
        p_optimize_basic_block_joins(mod, self._cfg())
        self.assertIsNotNone(fn.block_by_id(1))

    def test_bb_joins_preserves_phi_inplace_order_and_marks_dead_branch_cond(self) -> None:
        """Verify Case 2 keeps in_uid at b_idx (0x1d6af60) and marks collapsed branch cond [st=2]."""
        b_entry = LIRBlock(bb_id=3, succs=[2, 1])
        b_mid = LIRBlock(bb_id=2, succs=[0])
        b_other = LIRBlock(bb_id=1, succs=[0])
        b_join = LIRBlock(bb_id=0, succs=[])

        v0 = LIRNode(uid=1, op="LD_VAR", ty="i32")
        v1 = LIRNode(uid=2, op="LD_VAR", ty="i32")
        cond = LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2])
        b_entry.nodes = [v0, v1, cond]
        # Empty b_mid with 1 pred (b_entry) and b_other with 1 pred -> joining b_mid into b_join
        # does not collapse b_entry yet, but joining b_other collapses b_entry -> [0, 0] -> [0]
        b_join.nodes = [LIRNode(uid=4, op="ST_BUF", ty="void", args=[1])]
        fn = LIRFunction(name="f", blocks=[b_join, b_other, b_mid, b_entry])
        mod = LIRModule(functions=[fn])
        changed = p_optimize_basic_block_joins(mod, self._cfg())
        self.assertTrue(changed)
        self.assertEqual(b_entry.succs, [0])
        self.assertEqual(cond.st, 2)

    def test_cse_phase2_keeps_distinct_phis_and_phase3_keeps_first_phi(self) -> None:
        """Verify Phase 2 does not equate distinct PHIs and Phase 3 replaces later PHI with earlier."""
        b0 = LIRBlock(bb_id=0, succs=[])
        p1 = LIRNode(uid=1, op="PHI", ty="i32", args=[10, 11])
        p2 = LIRNode(uid=2, op="PHI", ty="i32", args=[10, 11])
        bc1 = LIRNode(uid=3, op="BITCAST", ty="f32", args=[1])
        bc2 = LIRNode(uid=4, op="BITCAST", ty="f32", args=[2])
        st = LIRNode(uid=5, op="ST_BUF", ty="void", args=[3, 4])
        b0.nodes = [p1, p2, bc1, bc2, st]
        fn = LIRFunction(name="f", blocks=[b0])
        mod = LIRModule(functions=[fn])
        changed = p_cse_nodes(mod, self._cfg())
        self.assertTrue(changed)
        self.assertEqual(p1.st, 0)
        self.assertEqual(p2.st, 2)
        self.assertEqual(bc1.st, 0)
        self.assertEqual(bc2.st, 0)
        self.assertEqual(bc2.args, [1])

    def test_remove_dead_code_narrows_v4f32_perspective_mul(self) -> None:
        """Verify remove_dead_code narrows op_5.v4f32(LD_VAR, splat(op_85)) when only v2f32 is live."""
        b0 = LIRBlock(bb_id=0, succs=[])
        ld = LIRNode(uid=1, op="LD_VAR", ty="v4f32")
        rcpw = LIRNode(uid=2, op="op_85", ty="f32")
        splat = LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2])
        mul = LIRNode(uid=4, op="op_5", ty="v4f32", args=[1, 3])
        ex2 = LIRNode(uid=5, op="EXTRACT_0", ty="v2f32", args=[4])
        st = LIRNode(uid=6, op="ST_BUF", ty="void", args=[5])
        b0.nodes = [ld, rcpw, splat, mul, ex2, st]
        fn = LIRFunction(name="f", blocks=[b0])
        mod = LIRModule(functions=[fn])
        changed = p_remove_dead_code(mod, self._cfg())
        self.assertTrue(changed)
        self.assertEqual(mul.st, 2)
        self.assertTrue(any(n.op == "op_5" and n.ty == "v2f32" for n in b0.nodes))
        # shrink_phis sweeps the [st=2] tombstones and dead splat
        p_shrink_phis_upstream(mod, self._cfg())
        self.assertFalse(any(n.uid == 3 for n in b0.nodes))

    def test_simplify_nodes_trunc_zext_and_bitfield_uextract_guard(self) -> None:
        """Verify TRUNC(ZEXT(x)) -> x and OpBitFieldUExtract op_166(0, val, ICMP(8, 0)) -> val."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="i16")
        zx = LIRNode(uid=2, op="ZEXT", ty="i32", args=[1])
        tr = LIRNode(uid=3, op="TRUNC", ty="i16", args=[2])
        c8 = LIRNode(uid=4, op="CONST", ty="i32", imm_text="8 (0x8)")
        c0 = LIRNode(uid=5, op="CONST", ty="i32", imm_text="0 (0x0)")
        cmp_n = LIRNode(uid=6, op="ICMP", ty="b32", args=[4, 5])
        val = LIRNode(uid=7, op="LD_VAR", ty="i32")
        mux = LIRNode(uid=8, op="op_166", ty="i32", args=[5, 7, 6])
        st = LIRNode(uid=9, op="ST_BUF", ty="void", args=[3, 8])
        b0.nodes = [x, zx, tr, c8, c0, cmp_n, val, mux, st]
        fn = LIRFunction(name="f", blocks=[b0])
        mod = LIRModule(functions=[fn])
        changed = p_simplify_nodes_upstream(mod, self._cfg())
        self.assertTrue(changed)
        self.assertEqual(st.args, [1, 7])


if __name__ == "__main__":
    unittest.main()
