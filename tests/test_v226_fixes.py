"""Regression tests for Checkpoint v226 LIR-early fixes (mem2reg, optimize_basic_block_joins, remove_dead_code)."""
import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import (
    _calc_op_weight,
    p_optimize_basic_block_joins,
)
from mali_r54p3_cmpbe.passes.cse_dce import p_remove_dead_code
from mali_r54p3_cmpbe.passes.mem2reg_impl import _is_memory_cdep_op, run_mem2reg_function


class TestCheckpointV226LIREarlyFixes(unittest.TestCase):
    def test_mem2reg_op226_not_memory_cdep_barrier(self):
        """op_226 (0xE2) is a read-only load and must not act as a MEMCPY cdep barrier."""
        self.assertFalse(_is_memory_cdep_op("op_226"))
        self.assertTrue(_is_memory_cdep_op("op_223"))
        self.assertTrue(_is_memory_cdep_op("ST_BUF"))
        self.assertTrue(_is_memory_cdep_op("LD_BUF"))

    def test_mem2reg_memcpy_lifo_component_and_cdep_placement(self):
        """MEMCPY lowering places LD_BUF/ST_BUF past op_226 before the next true cdep op."""
        entry = LIRBlock(
            bb_id=2,
            nodes=[
                LIRNode(uid=1, op="op_196", ty="p5.ptr64"),
                LIRNode(uid=2, op="op_196", ty="p5.ptr64"),
                LIRNode(uid=3, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
                LIRNode(uid=4, op="ST_BUF", ty="f32", args=[1, 3]),
                LIRNode(uid=5, op="CONST", ty="i64", imm_text="4 (0x4)"),
                LIRNode(uid=6, op="op_223", ty="t8", args=[2, 1, 5]),
                LIRNode(uid=7, op="op_226", ty="i32", args=[]),
                LIRNode(uid=8, op="LD_BUF", ty="f32", args=[2]),
                LIRNode(uid=9, op="ST_OUT", ty="f32", args=[8, 7]),
            ],
            succs=[],
        )
        fn = LIRFunction(name="main", blocks=[entry])
        changed = run_mem2reg_function(fn)
        self.assertTrue(changed)
        ops = [n.op for n in entry.nodes]
        self.assertNotIn("op_223", ops)
        self.assertNotIn("op_196", ops)
        self.assertIn("op_226", ops)

    def test_bb_joins_calc_op_weight_extract0_not_zero(self):
        """BITCAST(EXTRACT_0) carries weight 3 (not 0), matching sym.cmpbep_calc_op_weight."""
        ext = LIRNode(uid=10, op="EXTRACT_0", ty="f32", args=[1])
        bc1 = LIRNode(uid=11, op="BITCAST", ty="i32", args=[10])
        bc2 = LIRNode(uid=12, op="BITCAST", ty="i32", args=[10])
        nm = {10: ext, 11: bc1, 12: bc2}
        def_bb = {1: 1, 10: 1, 11: 2, 12: 2}
        visited: set[int] = set()
        w = _calc_op_weight(bc1, 2, nm, def_bb, visited) + _calc_op_weight(bc2, 2, nm, def_bb, visited)
        self.assertEqual(w, 6)

    def test_bb_joins_preserves_shared_branch_cond_for_empty_succ(self):
        """Collapsing a 2-succ block must not mark FCMP [st=2] if immediate 2-succ succ borrows it."""
        b_entry = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)"),
                LIRNode(uid=2, op="FCMP", ty="b32", args=[1, 1]),
            ],
            succs=[3, 2],
        )
        b_empty = LIRBlock(bb_id=2, nodes=[], succs=[3])
        b_succ = LIRBlock(bb_id=3, nodes=[], succs=[4, 5])
        b_t = LIRBlock(bb_id=4, nodes=[LIRNode(uid=3, op="ST_OUT", ty="f32", args=[1])], succs=[])
        b_f = LIRBlock(bb_id=5, nodes=[LIRNode(uid=4, op="ST_OUT", ty="f32", args=[1])], succs=[])
        fn = LIRFunction(name="main", blocks=[b_f, b_t, b_succ, b_empty, b_entry])
        mod = LIRModule(functions=[fn])
        p_optimize_basic_block_joins(mod, CompilerConfig())
        fcmp = next(n for n in b_entry.nodes if n.uid == 2)
        self.assertEqual(fcmp.st, 0)

    def test_dce_preserves_dominated_borrowed_branch_cond(self):
        """remove_dead_code keeps zero-use AND.b32 live when dominating an empty 2-succ block."""
        b_entry = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)"),
                LIRNode(uid=2, op="FCMP", ty="b32", args=[1, 1]),
                LIRNode(uid=3, op="AND", ty="b32", args=[2, 2]),
                LIRNode(uid=4, op="op_126", ty="b32", args=[2]),
            ],
            succs=[2, 3],
        )
        b_mid = LIRBlock(bb_id=2, nodes=[], succs=[3, 4])
        b_t = LIRBlock(bb_id=3, nodes=[LIRNode(uid=5, op="ST_OUT", ty="f32", args=[1])], succs=[])
        b_f = LIRBlock(bb_id=4, nodes=[LIRNode(uid=6, op="ST_OUT", ty="f32", args=[1])], succs=[])
        fn = LIRFunction(name="main", blocks=[b_f, b_t, b_mid, b_entry])
        mod = LIRModule(functions=[fn])
        p_remove_dead_code(mod, CompilerConfig())
        uids = {n.uid for n in b_entry.nodes}
        self.assertIn(3, uids)
        self.assertIn(4, uids)


if __name__ == "__main__":
    unittest.main()
