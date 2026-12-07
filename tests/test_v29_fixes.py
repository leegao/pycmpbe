"""Regression tests for Checkpoint v29 RE-verified LIR & trace_shape fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_constant_fold_blocks
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    move_constant_param_commutative_binop,
    p_simplify_nodes_upstream,
    transform_fmul,
)
from mali_r54p3_cmpbe.passes.vector_combine_impl import transform_vector_combine_upstream
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV29Fixes(unittest.TestCase):
    def test_move_const_param_commutative_op_127_and_128(self) -> None:
        """0x1d7d2a0: op_127 (OR) and op_128 (XOR) canonicalize CONST to RHS."""
        c = LIRNode(uid=1, op="CONST", ty="i32", imm_text="8 (0x8)")
        x = LIRNode(uid=2, op="LD_BUF", ty="i32", args=[])
        n_or = LIRNode(uid=3, op="op_127", ty="i32", args=[1, 2])
        n_xor = LIRNode(uid=4, op="op_128", ty="i32", args=[1, 2])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[c, x, n_or, n_xor])
        fn = LIRFunction(blocks=[bb])
        nmap = fn.node_map()

        self.assertTrue(move_constant_param_commutative_binop(n_or, nmap))
        self.assertEqual(n_or.args, [2, 1])
        self.assertTrue(move_constant_param_commutative_binop(n_xor, nmap))
        self.assertEqual(n_xor.args, [2, 1])

    def test_transform_fmul_preserves_same_fneg_operand(self) -> None:
        """0x1d76850: FMUL(FNEG(x), FNEG(x)) with shared FNEG (use_count==2) is not stripped."""
        x = LIRNode(uid=1, op="LD_BUF", ty="f32", args=[])
        neg = LIRNode(uid=2, op="op_8", ty="f32", args=[1])
        mul = LIRNode(uid=3, op="op_5", ty="f32", args=[2, 2])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[x, neg, mul])
        fn = LIRFunction(blocks=[bb])

        self.assertFalse(transform_fmul(fn, bb, mul, fn.node_map(), CompilerConfig()))
        self.assertEqual(mul.args, [2, 2])

    def test_swizzle_of_const_formats_first_valid_lane(self) -> None:
        """0x1d517d0: EXTRACT_0.v4f32(CONST 1.0) with swizzle [-1,-1,-1,0] formats as 1 (0x3f800000)."""
        c1 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        swz = LIRNode(uid=2, op="EXTRACT_0", ty="v4f32", args=[1], swizzle=[-1, -1, -1, 0])
        use = LIRNode(uid=3, op="ST_BUF", ty="v4f32", args=[2])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[c1, swz, use])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        self.assertTrue(p_simplify_nodes_upstream(mod, CompilerConfig()))
        self.assertEqual(swz.op, "CONST")
        self.assertEqual(swz.imm_text, "1 (0x3f800000)")
        # 0x1d517d0 (0x1d52064-0x1d52080): undef swizzle lanes (< 0) fill with src[first_valid_idx]
        self.assertEqual(swz.const_lanes, [0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000])

    def test_constant_fold_blocks_preserves_unused_and_b32(self) -> None:
        """0x1d3abf0: constant_fold_function does not sweep unused AND.b32 when no branch folds."""
        a = LIRNode(uid=1, op="FCMP", ty="b32", args=[])
        b = LIRNode(uid=2, op="FCMP", ty="b32", args=[])
        and_n = LIRNode(uid=3, op="AND", ty="b32", args=[1, 2])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[a, b, and_n])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_constant_fold_blocks(mod, CompilerConfig())
        self.assertIn(and_n, bb.nodes)

    def test_aggregate_child_and_swizzle_rebuilds_scalar_sitofp(self) -> None:
        """0x1d7d500: transform_vector_combine rebuilds scalar op_48 (SITOFP) before its EXTRACT_0."""
        i_val = LIRNode(uid=1, op="LD_BUF", ty="i32", args=[])
        conv = LIRNode(uid=2, op="op_48", ty="f32", args=[1])
        other = LIRNode(uid=3, op="LD_BUF", ty="f32", args=[])
        filler = LIRNode(uid=4, op="FADD", ty="f32", args=[3, 3])
        e0 = LIRNode(uid=5, op="EXTRACT_0", ty="v2f32", args=[4], swizzle=[0, -1])
        e1 = LIRNode(uid=6, op="EXTRACT_0", ty="v2f32", args=[2], swizzle=[-1, 0])
        c0 = LIRNode(uid=7, op="op_66", ty="v2f32", args=[5, 6], combine_mask=[0, 1])
        # Wrap in a second combine so already_canonical is False and rebuild triggers
        c1 = LIRNode(uid=8, op="op_66", ty="v2f32", args=[7, 6], combine_mask=[0, 1])
        st = LIRNode(uid=9, op="ST_BUF", ty="v2f32", args=[8])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[i_val, conv, other, filler, e0, e1, c0, c1, st])
        fn = LIRFunction(blocks=[bb])

        self.assertTrue(transform_vector_combine_upstream(fn, bb, c1, fn.node_map()))
        ops = [n.op for n in bb.nodes]
        # Rebuilt op_48 must appear after filler and immediately before its EXTRACT_0
        self.assertIn("op_48", ops)
        self.assertGreater(ops.index("op_48"), ops.index("FADD"))

    def test_trace_shape_dummy_module_pass_registered(self) -> None:
        """trace_shape.py registers DummyModulePass (0x1f5aa30) and key Mali subpasses."""
        spec = KNOWN_PASS_SHAPES["DummyModulePass"]
        self.assertEqual(spec.oracle_entry_rva, "0x1f5aa30")
        self.assertIn("Mali::MaliMemDeps::run", spec.expected_helpers)
        self.assertIn("Mali::MaliInvariantContractPass::run", spec.expected_helpers)


if __name__ == "__main__":
    unittest.main()
