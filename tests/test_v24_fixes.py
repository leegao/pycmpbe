"""Unit tests for Checkpoint v24 fixes (coalesce_fifo_attributes, conditional_select,
optimize_precision, BITCAST/SWIZZLE/FPTRUNC constant folding, normalize_before_llvm).
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.conditional_select_impl import (
    _calc_op_weight,
    _can_speculate_arm,
    run_conditional_select,
)
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import cmpbep_constant_fold_node
from mali_r54p3_cmpbe.passes.variants_meta import (
    p_coalesce_fifo_attributes,
    p_normalize_before_llvm,
    p_optimize_precision,
    p_program_metadata_pass,
)
from mali_r54p3_cmpbe.passes.vector_combine_impl import cmpbep_constant_fold_vector_combine


class TestV24Fixes(unittest.TestCase):
    def test_coalesce_fifo_attributes_point_size_and_sweep(self) -> None:
        """Verify PointSize op_216.f32 store rewrites to 16-byte FIFO pack + op_236.v4i32."""
        sym = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32", tags={"pos_fifo:PointSize"})
        val = LIRNode(uid=2, op="CONST", ty="f32", imm_text="16 (0x41800000)")
        st = LIRNode(uid=3, op="op_216", ty="f32", args=[1, 2])
        entry = LIRBlock(bb_id=0, nodes=[sym, val, st])
        fn = LIRFunction(name="main", blocks=[entry], next_uid=10)
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(stage="vertex")

        self.assertTrue(p_coalesce_fifo_attributes(mod, cfg))
        # Entry block should have coalesced SYMBOL, old sym & store marked st=2
        self.assertEqual(sym.st, 2)
        self.assertEqual(st.st, 2)
        ops = [n.op for n in entry.nodes if n.st != 2]
        self.assertIn("op_40", ops)
        self.assertIn("BITCAST", ops)
        self.assertIn("EXTRACT_0", ops)
        self.assertIn("op_66", ops)
        self.assertIn("op_236", ops)

        # program_metadata_pass sweeps st=2 tombstones
        p_program_metadata_pass(mod, cfg)
        self.assertTrue(all(n.st != 2 for n in entry.nodes))

    def test_conditional_select_diamond_and_weight_budget(self) -> None:
        """Verify diamond if-conversion hoists arms, emits MUX, and deletes dead blocks."""
        # Weight table checks (0x1da8630)
        n1 = LIRNode(uid=1, op="op_8", ty="f32", args=[10])
        n2 = LIRNode(uid=2, op="FADD", ty="f32", args=[10, 11])
        n3 = LIRNode(uid=3, op="op_143", ty="f32", args=[10, 11, 12])
        n4 = LIRNode(uid=4, op="FADD", ty="f32", args=[1, 11])
        dummy_bb = LIRBlock(bb_id=99, nodes=[n1, n2, n3, n4])
        bbm = {1: n1, 2: n2, 3: n3, 4: n4}
        # 0x1da8630 only consults 0x40e4d7 when unwrapping [0x20..0x32]; direct op_8 (1-arg) is 3, FADD is 2, op_143 (3-arg) is 1
        self.assertEqual(_calc_op_weight(1, dummy_bb, bbm, set()), 3)
        self.assertEqual(_calc_op_weight(2, dummy_bb, bbm, set()), 2)
        self.assertEqual(_calc_op_weight(3, dummy_bb, bbm, set()), 1)
        self.assertEqual(_calc_op_weight(4, dummy_bb, bbm, set()), 5)

        # Diamond: bb0 (cond) -> [bb1 (c1), bb2 (c2)] -> bb3 (PHI)
        cond = LIRNode(uid=1, op="FCMP", ty="b32", args=[])
        c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        c2 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="0 (0x0)")
        phi = LIRNode(uid=4, op="PHI", ty="f32", args=[2, 3])
        use = LIRNode(uid=5, op="op_8", ty="f32", args=[4])

        bb0 = LIRBlock(bb_id=0, nodes=[cond], succs=[1, 2])
        bb1 = LIRBlock(bb_id=1, nodes=[c1], succs=[3])
        bb2 = LIRBlock(bb_id=2, nodes=[c2], succs=[3])
        bb3 = LIRBlock(bb_id=3, nodes=[phi, use], succs=[])

        fn = LIRFunction(name="main", blocks=[bb0, bb1, bb2, bb3], next_uid=10)
        cfg = CompilerConfig(stage="vertex")
        self.assertTrue(run_conditional_select(LIRModule(functions=[fn]), cfg))
        # Collapsed into a single block with op_166 MUX
        self.assertEqual(len(fn.blocks), 1)
        self.assertTrue(any(n.op == "op_166" for n in fn.blocks[0].nodes))
        self.assertFalse(any(n.op == "PHI" for n in fn.blocks[0].nodes))

    def test_conditional_select_forbids_subgroup_and_side_effects(self) -> None:
        """Verify subgroup ops (op_99/op_100) and memory loads/stores block speculation."""
        sg = LIRNode(uid=1, op="op_99", ty="i32", args=[])
        ld = LIRNode(uid=2, op="LD_BUF", ty="i32", args=[])
        st = LIRNode(uid=3, op="ST_BUF", ty="i32", args=[])
        bb_sg = LIRBlock(bb_id=1, nodes=[sg])
        bb_ld = LIRBlock(bb_id=2, nodes=[ld])
        bb_st = LIRBlock(bb_id=3, nodes=[st])
        preds = {1: [0], 2: [0], 3: [0]}
        self.assertFalse(_can_speculate_arm(bb_sg, 20, preds))
        self.assertFalse(_can_speculate_arm(bb_ld, 20, preds))
        self.assertFalse(_can_speculate_arm(bb_st, 20, preds))

    def test_optimize_precision_narrows_exact_f16_store_and_folds_fptrunc(self) -> None:
        """Verify optimize_precision narrows f16-exact op_216.f32 and skips non-exact f32."""
        sym1 = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32")
        c_exact = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        st1 = LIRNode(uid=3, op="op_216", ty="f32", args=[1, 2])
        sym2 = LIRNode(uid=4, op="SYMBOL", ty="p1.ptr32")
        c_inexact = LIRNode(uid=5, op="CONST", ty="f32", imm_text="0.1 (0x3dcccccd)")
        st2 = LIRNode(uid=6, op="op_216", ty="f32", args=[4, 5])
        c16 = LIRNode(uid=7, op="CONST", ty="f32", imm_text="16 (0x41800000)")
        trunc = LIRNode(uid=8, op="op_40", ty="f16", args=[7])

        bb = LIRBlock(bb_id=0, nodes=[sym1, c_exact, st1, sym2, c_inexact, st2, c16, trunc])
        fn = LIRFunction(name="main", blocks=[bb], next_uid=20)
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(stage="vertex")

        self.assertTrue(p_optimize_precision(mod, cfg))
        # Exact 1.0 store narrowed to op_216.f16 with CONST.f16 0x3c00
        stores = [n for n in bb.nodes if n.op == "op_216"]
        self.assertEqual(sorted(s.ty for s in stores), ["f16", "f32"])
        # op_40.f16(16.0) folded to CONST.f16 19456 (0x4c00)
        self.assertEqual(trunc.op, "CONST")
        self.assertEqual(trunc.imm_text, "19456 (0x4c00)")

    def test_bitcast_swizzle_vector_combine_constant_fold_chain(self) -> None:
        """Verify 4-step PointSize FIFO constant fold: f16 -> v2i8 -> v16i8 -> op_66 -> v4i32."""
        z = LIRNode(uid=1, op="CONST", ty="v16i8", imm_text="0 (0x0)")
        h = LIRNode(uid=2, op="CONST", ty="f16", imm_text="19456 (0x4c00)", const_lanes=[0x4C00])
        bc1 = LIRNode(uid=3, op="BITCAST", ty="v2i8", args=[2])
        ext = LIRNode(uid=4, op="EXTRACT_0", ty="v16i8", args=[3], swizzle=[0, 1] + [-1] * 14)
        comb = LIRNode(uid=5, op="op_66", ty="v16i8", args=[4, 1], combine_mask=[0, 0] + [1] * 14)
        bc2 = LIRNode(uid=6, op="BITCAST", ty="v4i32", args=[5])
        bb = LIRBlock(bb_id=0, nodes=[z, h, bc1, ext, comb, bc2])
        fn = LIRFunction(name="main", blocks=[bb], next_uid=10)

        self.assertTrue(cmpbep_constant_fold_node(fn, bb, bc1, fn.node_map()))
        self.assertEqual(bc1.const_lanes, [0x00, 0x4C])
        self.assertTrue(cmpbep_constant_fold_node(fn, bb, ext, fn.node_map()))
        self.assertEqual(ext.const_lanes[:4], [0x00, 0x4C, 0, 0])
        self.assertTrue(cmpbep_constant_fold_vector_combine(fn, bb, comb, fn.node_map()))
        self.assertTrue(cmpbep_constant_fold_node(fn, bb, bc2, fn.node_map()))
        self.assertEqual(bc2.op, "CONST")
        self.assertEqual(bc2.ty, "v4i32")
        self.assertEqual(bc2.imm_text, "19456 (0x4c00)")
        self.assertEqual(bc2.const_lanes, [0x4C00, 0, 0, 0])

    def test_normalize_before_llvm_undef_to_zero_preserves_token(self) -> None:
        """Verify normalize_before_llvm replaces numeric UNDEF with 0 and preserves UNDEF.t8."""
        u_vec = LIRNode(uid=1, op="UNDEF", ty="v4f32")
        u_tok = LIRNode(uid=2, op="UNDEF", ty="t8")
        c_one = LIRNode(uid=3, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        comb = LIRNode(uid=4, op="op_66", ty="v4f32", args=[3, 1], combine_mask=[0, 1, 1, 1])
        use = LIRNode(uid=5, op="op_73", ty="i16", args=[2])
        bb = LIRBlock(bb_id=0, nodes=[u_vec, u_tok, c_one, comb, use])
        fn = LIRFunction(name="main", blocks=[bb], next_uid=10)
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(stage="vertex")

        self.assertTrue(p_normalize_before_llvm(mod, cfg))
        self.assertEqual(u_tok.op, "UNDEF")
        self.assertEqual(comb.op, "CONST")
        self.assertEqual(comb.imm_text, "1 (0x3f800000)")


if __name__ == "__main__":
    unittest.main()
