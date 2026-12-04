"""Unit tests for Checkpoint v21 fixes (simplify_nodes subpasses + 0x1d6a960 bb_joins)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_joins


class TestV21Fixes(unittest.TestCase):
    def _cfg(self) -> CompilerConfig:
        return CompilerConfig(enable_unsafe_math_optimizations=True)

    def test_fmul_pos_zero_keeps_existing_const_position(self) -> None:
        """Verify op_5(+0.0, x) replaces with existing const_n without sinking it past other ops."""
        b0 = LIRBlock(bb_id=0, succs=[])
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        x = LIRNode(uid=2, op="LD_VAR", ty="f32", args=[])
        mul = LIRNode(uid=3, op="op_5", ty="f32", args=[1, 2])
        y = LIRNode(uid=4, op="LD_VAR", ty="f32", args=[])
        add = LIRNode(uid=5, op="op_145", ty="f32", args=[3, 4])
        st = LIRNode(uid=6, op="ST_BUF", ty="void", args=[5])
        b0.nodes = [c0, x, mul, y, add, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        ops = [n.op for n in b0.nodes]
        self.assertEqual(ops, ["CONST", "LD_VAR", "LD_VAR", "op_145", "ST_BUF"])
        self.assertIn(1, add.args)

    def test_bb_joins_multi_pred_pure_phi_block(self) -> None:
        """Verify 0x1d6a960 joins multi-pred PHI-only block into multi-pred successor."""
        b_entry = LIRBlock(bb_id=4, succs=[3, 2])
        b_left = LIRBlock(bb_id=3, succs=[1])
        b_right = LIRBlock(bb_id=2, succs=[1])
        b_mid = LIRBlock(bb_id=1, succs=[0])
        b_other = LIRBlock(bb_id=5, succs=[0])
        b_join = LIRBlock(bb_id=0, succs=[])

        v_l = LIRNode(uid=1, op="CONST", ty="i32", imm_text="1 (0x1)")
        v_r = LIRNode(uid=2, op="CONST", ty="i32", imm_text="2 (0x2)")
        v_o = LIRNode(uid=3, op="CONST", ty="i32", imm_text="3 (0x3)")
        phi_mid = LIRNode(uid=4, op="PHI", ty="i32", args=[1, 2])
        phi_join = LIRNode(uid=5, op="PHI", ty="i32", args=[4, 3])
        st = LIRNode(uid=6, op="ST_BUF", ty="void", args=[5])

        b_entry.nodes = [v_o]
        b_left.nodes = [v_l]
        b_right.nodes = [v_r]
        b_mid.nodes = [phi_mid]
        b_join.nodes = [phi_join, st]
        fn = LIRFunction(name="f", blocks=[b_join, b_mid, b_other, b_right, b_left, b_entry])
        mod = LIRModule(functions=[fn])

        changed = p_optimize_basic_block_joins(mod, self._cfg())
        self.assertTrue(changed)
        self.assertIsNone(fn.block_by_id(1))
        self.assertEqual(phi_join.args, [3, 2, 1])
        self.assertEqual(phi_mid.op, "UNDEF")
        self.assertEqual(phi_mid.st, 2)

    def test_bb_joins_skips_frcp_diamond_speculation(self) -> None:
        """Verify op_9 (FRCP) is not speculated across a diamond arm."""
        b_entry = LIRBlock(bb_id=3, succs=[2, 1])
        b_arm = LIRBlock(bb_id=2, succs=[0])
        b_alt = LIRBlock(bb_id=1, succs=[0])
        b_join = LIRBlock(bb_id=0, succs=[])

        x = LIRNode(uid=1, op="LD_VAR", ty="f32", args=[])
        rcp = LIRNode(uid=2, op="op_9", ty="f32", args=[1])
        c1 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        phi = LIRNode(uid=4, op="PHI", ty="f32", args=[2, 3])
        st = LIRNode(uid=5, op="ST_BUF", ty="void", args=[4])
        b_entry.nodes = [x]
        b_arm.nodes = [rcp]
        b_alt.nodes = [c1]
        b_join.nodes = [phi, st]
        fn = LIRFunction(name="f", blocks=[b_join, b_alt, b_arm, b_entry])
        mod = LIRModule(functions=[fn])

        p_optimize_basic_block_joins(mod, self._cfg())
        b_arm_after = fn.block_by_id(2)
        self.assertIsNotNone(b_arm_after)
        self.assertTrue(any(n.op == "op_9" for n in b_arm_after.nodes))

    def test_transform_frcp_fsqrt_and_fpow_half(self) -> None:
        """Verify FRCP(FSQRT(x)) -> FRSQ(x) and FRCP(FPOW(x, 0.5)) -> FRSQ(x)."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="f32", args=[])
        sq = LIRNode(uid=2, op="op_123", ty="f32", args=[1])
        r1 = LIRNode(uid=3, op="op_9", ty="f32", args=[2])
        half = LIRNode(uid=4, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)")
        pw = LIRNode(uid=5, op="op_120", ty="f32", args=[1, 4])
        r2 = LIRNode(uid=6, op="op_9", ty="f32", args=[5])
        add = LIRNode(uid=7, op="FADD", ty="f32", args=[3, 6])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[7])
        b0.nodes = [x, sq, r1, half, pw, r2, add, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(r1.op, "op_121")
        self.assertEqual(r1.args, [1])
        self.assertEqual(r2.op, "op_121")
        self.assertEqual(r2.args, [1])

    def test_transform_bitwise_not_const_and_icmp(self) -> None:
        """Verify op_126(CONST) -> ~CONST and op_126(ICMP) -> inverted ICMP."""
        b0 = LIRBlock(bb_id=0, succs=[])
        c = LIRNode(uid=1, op="CONST", ty="b32", imm_text="0 (0x0)")
        nc = LIRNode(uid=2, op="op_126", ty="b32", args=[1])
        x = LIRNode(uid=3, op="LD_VAR", ty="i32", args=[])
        y = LIRNode(uid=4, op="LD_VAR", ty="i32", args=[])
        cmp_n = LIRNode(uid=5, op="ICMP", ty="b32", args=[3, 4], tags={"pred:OpSLessThan"})
        ncmp = LIRNode(uid=6, op="op_126", ty="b32", args=[5])
        orr = LIRNode(uid=7, op="op_127", ty="b32", args=[2, 6])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[7])
        b0.nodes = [c, nc, x, y, cmp_n, ncmp, orr, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(nc.op, "CONST")
        self.assertEqual(nc.imm_text, "4294967295 (0xffffffff)")
        self.assertEqual(ncmp.op, "ICMP")
        self.assertIn("pred:OpSGreaterThanEqual", ncmp.tags)

    def test_simplify_fabs_fcmp_or_fcmp_zero(self) -> None:
        """Verify OR(FCMP(FABS(x), c, <=), FCMP(x, 0.0, >=)) -> FCMP(x, -c, >=)."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="f32", args=[])
        ax = LIRNode(uid=2, op="op_142", ty="f32", args=[1])
        c2 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        cmp1 = LIRNode(uid=4, op="FCMP", ty="b32", args=[2, 3], tags={"pred:OpFOrdLessThanEqual"})
        z = LIRNode(uid=5, op="CONST", ty="f32", imm_text="0 (0x0)")
        cmp2 = LIRNode(uid=6, op="FCMP", ty="b32", args=[1, 5], tags={"pred:OpFOrdGreaterThanEqual"})
        orr = LIRNode(uid=7, op="op_127", ty="b32", args=[4, cmp2.uid])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[7])
        b0.nodes = [x, ax, c2, cmp1, z, cmp2, orr, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(orr.op, "FCMP")
        self.assertIn("pred:OpFOrdGreaterThanEqual", orr.tags)
        c_node = mod.functions[0].node_map()[orr.args[1]][1]
        self.assertEqual(c_node.imm_text, "-2 (0xc0000000)")

    def test_cmp_to_bool_const_and_remove_negate_before_cmp(self) -> None:
        """Verify ICMP(x, x) -> const and FCMP(FNEG(x), 0.0, <) -> FCMP(x, 0.0, >)."""
        b0 = LIRBlock(bb_id=0, succs=[])
        ix = LIRNode(uid=1, op="LD_VAR", ty="i32", args=[])
        self_cmp = LIRNode(uid=2, op="ICMP", ty="b32", args=[1, 1], tags={"pred:OpIEqual"})
        fx = LIRNode(uid=3, op="LD_VAR", ty="f32", args=[])
        neg = LIRNode(uid=4, op="op_8", ty="f32", args=[3])
        z = LIRNode(uid=5, op="CONST", ty="f32", imm_text="0 (0x0)")
        fcmp = LIRNode(uid=6, op="FCMP", ty="b32", args=[4, 5], tags={"pred:OpFOrdLessThan"})
        and_n = LIRNode(uid=7, op="AND", ty="b32", args=[2, 6])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[7])
        b0.nodes = [ix, self_cmp, fx, neg, z, fcmp, and_n, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(self_cmp.op, "CONST")
        self.assertEqual(self_cmp.imm_text, "4294967295 (0xffffffff)")
        self.assertEqual(fcmp.op, "FCMP")
        self.assertEqual(fcmp.args[0], 3)
        self.assertIn("pred:OpFOrdGreaterThan", fcmp.tags)

    def test_nested_fclamp_merges_bounds(self) -> None:
        """Verify FCLAMP(FCLAMP(x, 0.0, 2.0), 0.5, 1.5) -> FCLAMP(x, 0.5, 1.5)."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="f32", args=[])
        lo1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        hi1 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        c1 = LIRNode(uid=4, op="op_144", ty="f32", args=[1, 2, 3])
        lo2 = LIRNode(uid=5, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)")
        hi2 = LIRNode(uid=6, op="CONST", ty="f32", imm_text="1.5 (0x3fc00000)")
        c2 = LIRNode(uid=7, op="op_144", ty="f32", args=[4, 5, 6])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[7])
        b0.nodes = [x, lo1, hi1, c1, lo2, hi2, c2, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(c2.op, "op_144")
        self.assertEqual(c2.args[0], 1)
        nmap = mod.functions[0].node_map()
        self.assertEqual(nmap[c2.args[1]][1].imm_text, "0.5 (0x3f000000)")
        self.assertEqual(nmap[c2.args[2]][1].imm_text, "1.5 (0x3fc00000)")


if __name__ == "__main__":
    unittest.main()
