"""Unit tests for Checkpoint v20 upstream-faithful LIR fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_joins
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes


class TestV20Fixes(unittest.TestCase):
    def _cfg(self) -> CompilerConfig:
        return CompilerConfig(stage="frag")

    def test_single_pass_extract_before_fdiv_and_bb_tail_placement(self) -> None:
        """Verify 0x1d86e40 single-pass order: EXTRACT->EXTRACT_0 lands before FDIV prior to FDIV expansion."""
        b0 = LIRBlock(bb_id=0, succs=[1])
        b1 = LIRBlock(bb_id=1, succs=[])
        v = LIRNode(uid=1, op="LD_VAR", ty="v4f32", args=[])
        c0 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        ex = LIRNode(uid=3, op="EXTRACT", ty="f32", args=[1, 2])
        d = LIRNode(uid=4, op="LD_BUF_BASE", ty="f32", args=[])
        fdiv = LIRNode(uid=5, op="op_4", ty="f32", args=[3, 4])
        c25 = LIRNode(uid=6, op="CONST", ty="f32", imm_text="0.25 (0x3e800000)")
        mul = LIRNode(uid=7, op="op_5", ty="f32", args=[5, 6])
        # Cross-BB EXTRACT with no same-BB user should move to BB tail (0x1da5b0c)
        c1 = LIRNode(uid=8, op="CONST", ty="i32", imm_text="1 (0x1)")
        ex_cross = LIRNode(uid=9, op="EXTRACT", ty="f32", args=[1, 8])
        b0.nodes = [v, c0, ex, d, fdiv, c25, c1, ex_cross, mul]
        b1.nodes = [LIRNode(uid=10, op="op_8", ty="f32", args=[9])]
        fn = LIRFunction(name="f", blocks=[b1, b0])
        mod = LIRModule(functions=[fn])

        p_simplify_nodes(mod, self._cfg())
        ops = [n.op for n in b0.nodes]
        # ex became EXTRACT_0 right after d (before fdiv expanded), while fdiv expanded to op_9+op_5 before mul
        self.assertLess(ops.index("EXTRACT_0"), ops.index("op_9"))
        # ex_cross has no same-BB user so it sits at the end of b0 (after mul)
        self.assertEqual(b0.nodes[-1].uid, ex_cross.uid)

    def test_canonicalize_fcmp_const_lhs_and_pred_swap(self) -> None:
        """Verify 0x1d6eb20 FCMP(CONST, x) -> FCMP(x, CONST) with inverted predicate tag."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="f32", args=[])
        c = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        cmp_n = LIRNode(uid=3, op="FCMP", ty="b32", args=[2, 1], tags={"pred:OpFOrdLessThan"})
        b0.nodes = [x, c, cmp_n]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(cmp_n.args, [1, 2])
        self.assertIn("pred:OpFOrdGreaterThan", cmp_n.tags)

    def test_transform_shift_consecutive_lsr(self) -> None:
        """Verify 0x1d70070 LSR(LSR(x, 2), 2) -> LSR(x, 4)."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_BUF", ty="i32", args=[])
        c2a = LIRNode(uid=2, op="CONST", ty="i32", imm_text="2 (0x2)")
        s1 = LIRNode(uid=3, op="op_164", ty="i32", args=[1, 2])
        c2b = LIRNode(uid=4, op="CONST", ty="i32", imm_text="2 (0x2)")
        s2 = LIRNode(uid=5, op="op_164", ty="i32", args=[3, 4])
        c16 = LIRNode(uid=6, op="CONST", ty="i32", imm_text="16 (0x10)")
        mul = LIRNode(uid=7, op="IMUL", ty="i32", args=[5, 6])
        b0.nodes = [x, c2a, s1, c2b, s2, c16, mul]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(s2.args[0], 1)
        c_node = next(n for n in b0.nodes if n.uid == s2.args[1])
        self.assertEqual(c_node.imm_text, "4 (0x4)")

    def test_expand_fsub_const_to_fadd_neg_const(self) -> None:
        """Verify 0x1d87920 FSUB(x, 16.0) -> FADD(x, -16.0)."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="f32", args=[])
        c16 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="16 (0x41800000)")
        fsub = LIRNode(uid=3, op="op_10", ty="f32", args=[1, 2])
        b0.nodes = [x, c16, fsub]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(fsub.op, "FADD")
        neg_c = next(n for n in b0.nodes if n.uid == fsub.args[1])
        self.assertEqual(neg_c.imm_text, "-16 (0xc1800000)")

    def test_transform_phi_equal_consts_and_bitcast_const(self) -> None:
        """Verify 0x1d7cdc0 equal-CONST PHI folding + 0x1d42550 BITCAST.f32(CONST.i32 0)."""
        b_entry = LIRBlock(bb_id=2, succs=[1, 0])
        b_mid = LIRBlock(bb_id=1, succs=[0])
        b_join = LIRBlock(bb_id=0, succs=[])
        c_a = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        c_b = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        phi = LIRNode(uid=3, op="PHI", ty="i32", args=[1, 2])
        bc = LIRNode(uid=4, op="BITCAST", ty="f32", args=[3])
        use = LIRNode(uid=5, op="op_8", ty="f32", args=[4])
        b_entry.nodes = [c_a]
        b_mid.nodes = [c_b]
        b_join.nodes = [phi, bc, use]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b_join, b_mid, b_entry])])

        p_simplify_nodes(mod, self._cfg())
        self.assertEqual(bc.op, "CONST")
        self.assertEqual(bc.ty, "f32")
        self.assertEqual(bc.imm_text, "0 (0x0)")

    def test_aggregate_child_rebuilds_scalar_bitcast_before_swizzle(self) -> None:
        """Verify 0x1d7d534 rebuilds scalar BITCAST immediately before its EXTRACT_0 in op_66."""
        b0 = LIRBlock(bb_id=0, succs=[])
        i_val = LIRNode(uid=1, op="LD_BUF", ty="i32", args=[])
        bc = LIRNode(uid=2, op="BITCAST", ty="f32", args=[1])
        a = LIRNode(uid=3, op="LD_VAR", ty="f32", args=[])
        e0 = LIRNode(uid=4, op="EXTRACT_0", ty="v2f32", args=[3], swizzle=[0, -1])
        u = LIRNode(uid=5, op="UNDEF", ty="v2f32")
        c0 = LIRNode(uid=6, op="op_66", ty="v2f32", args=[4, 5], combine_mask=[0, 1])
        e1 = LIRNode(uid=7, op="EXTRACT_0", ty="v2f32", args=[2], swizzle=[-1, 0])
        c1 = LIRNode(uid=8, op="op_66", ty="v2f32", args=[7, 6], combine_mask=[1, 0])
        st = LIRNode(uid=9, op="ST_BUF", ty="void", args=[8])
        b0.nodes = [i_val, bc, a, e0, u, c0, e1, c1, st]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_simplify_nodes(mod, self._cfg())
        ops = [n.op for n in b0.nodes]
        # BITCAST should now sit right before its EXTRACT_0 (after LD_VAR a and e0's replacement)
        self.assertGreater(ops.index("BITCAST"), ops.index("LD_VAR"))

    def test_cse_nodes_tex_coord_extract0_padding(self) -> None:
        """Verify cse_nodes annotates texture-coord EXTRACT_0.v4f32(v2f32) and CSEs duplicate coord packs."""
        b0 = LIRBlock(bb_id=0, succs=[])
        s0 = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32")
        s1 = LIRNode(uid=2, op="SYMBOL", ty="p1.ptr32")
        uv = LIRNode(uid=3, op="LD_VAR", ty="v2f32", args=[])
        c0a = LIRNode(uid=4, op="CONST", ty="v2f32", imm_text="0 (0x0)")
        cond = LIRNode(uid=5, op="op_149", ty="v2b32", args=[3])
        m1 = LIRNode(uid=6, op="op_166", ty="v2f32", args=[4, 3, 5])
        pad1 = LIRNode(uid=7, op="EXTRACT_0", ty="v4f32", args=[6])
        lod = LIRNode(uid=8, op="CONST", ty="f32", imm_text="0 (0x0)")
        off = LIRNode(uid=9, op="CONST", ty="v3i16", imm_text="0 (0x0)")
        t1 = LIRNode(uid=10, op="op_192", ty="v4f32", args=[1, 2, 7, 8, 9, 8])
        c0b = LIRNode(uid=11, op="CONST", ty="v2f32", imm_text="0 (0x0)")
        m2 = LIRNode(uid=12, op="op_166", ty="v2f32", args=[11, 3, 5])
        pad2 = LIRNode(uid=13, op="EXTRACT_0", ty="v4f32", args=[12])
        t2 = LIRNode(uid=14, op="op_191", ty="v4f32", args=[1, 2, 13, 8, 9, 8])
        b0.nodes = [s0, s1, uv, c0a, cond, m1, pad1, lod, off, t1, c0b, m2, pad2, t2]
        mod = LIRModule(functions=[LIRFunction(name="f", blocks=[b0])])

        p_cse_nodes(mod, self._cfg())
        # One of pad1/pad2 must be tombstoned (st=2) and both tex ops share the same coord uid
        self.assertEqual(t1.args[2], t2.args[2])
        self.assertTrue(pad1.st == 2 or pad2.st == 2)

    def test_optimize_basic_block_joins_phi_guard_and_dedup(self) -> None:
        """Verify p_optimize_basic_block_joins skips collapsing into PHI block and deduplicates non-PHI succs."""
        # Case 1: target has NO PHI -> collapse empty trampoline & deduplicate succs
        b_src = LIRBlock(bb_id=2, succs=[1, 0])
        b_empty = LIRBlock(bb_id=1, succs=[0])
        b_dst = LIRBlock(bb_id=0, succs=[])
        mod1 = LIRModule(functions=[LIRFunction(name="f", blocks=[b_dst, b_empty, b_src])])
        p_optimize_basic_block_joins(mod1, self._cfg())
        self.assertEqual(b_src.succs, [0])

        # Case 2: target HAS PHI -> do NOT collapse empty trampoline into duplicate edge
        b_src2 = LIRBlock(bb_id=2, succs=[1, 0])
        b_empty2 = LIRBlock(bb_id=1, succs=[0])
        b_dst2 = LIRBlock(bb_id=0, succs=[], nodes=[LIRNode(uid=1, op="PHI", ty="i32", args=[10, 20])])
        mod2 = LIRModule(functions=[LIRFunction(name="f", blocks=[b_dst2, b_empty2, b_src2])])
        p_optimize_basic_block_joins(mod2, self._cfg())
        self.assertEqual(b_src2.succs, [1, 0])


if __name__ == "__main__":
    unittest.main()
