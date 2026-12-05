"""Regression tests for Checkpoint v30 RE-verified LIR & trace_shape fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    p_simplify_nodes_upstream,
    transform_fcmp,
)
from mali_r54p3_cmpbe.passes.vector_combine_impl import seed_vector_payloads
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV30Fixes(unittest.TestCase):
    def test_constant_fold_itrunc_ssat_and_sclamp_packed_v3i16(self) -> None:
        """0x1d4d500 + 0x1d5e550: op_45(v2i32) -> EXTRACT_0.v3i16 -> op_130(v3i16) folds to packed CONST."""
        c_in = LIRNode(uid=1, op="CONST", ty="v2i32", imm_text="1 (0x1)")  # [1, 0]
        trunc = LIRNode(uid=2, op="op_45", ty="v2i16", args=[1])
        swz = LIRNode(uid=3, op="EXTRACT_0", ty="v3i16", args=[2])  # padded [0, 1, 0] -> [1, 0, 1]
        c_lo = LIRNode(uid=4, op="CONST", ty="v3i16", imm_text="281444911480824 (0xfff8fff8fff8)")
        c_hi = LIRNode(uid=5, op="CONST", ty="v3i16", imm_text="30065229831 (0x700070007)")
        sclamp = LIRNode(uid=6, op="op_130", ty="v3i16", args=[3, 4, 5])
        st = LIRNode(uid=7, op="ST_BUF", ty="v3i16", args=[6])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[c_in, trunc, swz, c_lo, c_hi, sclamp, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        self.assertTrue(p_simplify_nodes_upstream(mod, CompilerConfig()))
        self.assertEqual(sclamp.op, "CONST")
        self.assertEqual(sclamp.imm_text, "4294967297 (0x100000001)")

    def test_transform_fcmp_sinks_rewritten_branch_cond_to_tail(self) -> None:
        """0x1d7aa70: FCMP(FADD(x, -0.5), 0.5) sinks [CONST 1.0, FCMP] to BB tail when used as branch cond."""
        x = LIRNode(uid=1, op="LD_BUF", ty="f32", args=[])
        c_neg = LIRNode(uid=2, op="CONST", ty="f32", imm_text="-0.5 (0xbf000000)")
        add = LIRNode(uid=3, op="FADD", ty="f32", args=[1, 2])
        c_pos = LIRNode(uid=4, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)")
        fcmp = LIRNode(uid=5, op="FCMP", ty="b32", args=[3, 4])
        other = LIRNode(uid=6, op="FADD", ty="f32", args=[1, 1])
        bb = LIRBlock(bb_id=1, succs=[2, 3], nodes=[x, c_neg, add, c_pos, fcmp, other])
        fn = LIRFunction(blocks=[bb])

        self.assertTrue(transform_fcmp(fn, bb, fcmp, fn.node_map(), CompilerConfig()))
        self.assertEqual(bb.nodes[-1].uid, fcmp.uid)
        self.assertEqual(bb.nodes[-2].op, "CONST")
        self.assertEqual(bb.nodes[-2].imm_text, "1 (0x3f800000)")

    def test_and_op39_0xff_not_rewritten_to_trunc_zext(self) -> None:
        """AND.i32(op_39(x), 0xff) is preserved rather than rewritten to TRUNC.i8 + ZEXT.i32."""
        f = LIRNode(uid=1, op="LD_BUF", ty="f32", args=[])
        u = LIRNode(uid=2, op="op_39", ty="i32", args=[1])
        c = LIRNode(uid=3, op="CONST", ty="i32", imm_text="255 (0xff)")
        a = LIRNode(uid=4, op="AND", ty="i32", args=[2, 3])
        st = LIRNode(uid=5, op="ST_BUF", ty="i32", args=[4])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[f, u, c, a, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_simplify_nodes_upstream(mod, CompilerConfig())
        self.assertEqual(a.op, "AND")

    def test_seed_vector_payloads_ld_buf_base_arg1_not_identity(self) -> None:
        """EXTRACT_0.v2i16(LD_BUF_BASE.v2i16) used as arg[1] of op_66 is NOT marked identity."""
        ld0 = LIRNode(uid=1, op="LD_BUF_BASE", ty="v2i16", args=[])
        e0 = LIRNode(uid=2, op="EXTRACT_0", ty="v2i16", args=[1])
        ld1 = LIRNode(uid=3, op="LD_BUF_BASE", ty="v2i16", args=[])
        e1 = LIRNode(uid=4, op="EXTRACT_0", ty="v2i16", args=[3])
        comb = LIRNode(uid=5, op="op_66", ty="v2i16", args=[2, 4])
        bb = LIRBlock(bb_id=1, succs=[], nodes=[ld0, e0, ld1, e1, comb])
        fn = LIRFunction(blocks=[bb])

        seed_vector_payloads(fn)
        self.assertEqual(e0.swizzle, [0, 1])
        self.assertIsNone(e1.swizzle)

    def test_trace_shape_v30_simplify_nodes_subpasses_registered(self) -> None:
        """Verify v30 simplify_nodes subpasses are registered in trace_shape.py."""
        helpers = KNOWN_PASS_SHAPES["simplify_nodes"].expected_helpers
        for sym in (
            "cmpbep_constant_fold_ITRUNC_SSAT",
            "cmpbep_constant_fold_SCLAMP",
            "cmpbep_constant_fold_FNEG",
            "cmpbep_constant_fold_FADD",
            "cmpbep_constant_fold_ICMP",
            "is_normalize",
            "create_constant_helper",
        ):
            self.assertIn(sym, helpers)


if __name__ == "__main__":
    unittest.main()
