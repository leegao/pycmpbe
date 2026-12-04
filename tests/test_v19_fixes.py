"""Checkpoint v19 unit tests: vector swizzle/combine payloads, constant folding, transform_fcmp, and CSE."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream
from mali_r54p3_cmpbe.passes.vector_combine_impl import (
    cmpbep_get_concrete_node_at_index,
    get_const_lane_bits,
)


class TestV19Fixes(unittest.TestCase):
    def test_vector_combine_all_const_fold(self) -> None:
        c0 = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        c1 = LIRNode(uid=2, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        c2 = LIRNode(uid=3, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        c3 = LIRNode(uid=4, op="CONST", ty="v4f32", imm_text="0 (0x0)")
        comb = LIRNode(uid=5, op="op_66", ty="v4f32", args=[1, 2, 3, 4])
        st = LIRNode(uid=6, op="ST_BUF", ty="v4f32", args=[5, 5])
        bb = LIRBlock(bb_id=1, nodes=[c0, c1, c2, c3, comb, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_simplify_nodes_upstream(mod, CompilerConfig())
        ops = [n.op for n in bb.nodes]
        self.assertEqual(ops, ["CONST", "ST_BUF"])
        folded = bb.nodes[0]
        self.assertEqual(folded.ty, "v4f32")
        self.assertEqual(folded.const_lanes, [0x3F800000, 0x3F800000, 0x3F800000, 0x0])
        self.assertEqual(get_const_lane_bits(folded, 3), 0x0)

    def test_optimize_swizzle_of_combine_fragcoord_dce(self) -> None:
        c_idx = LIRNode(uid=1, op="CONST", ty="i32", imm_text="3 (0x3)")
        xy0 = LIRNode(uid=2, op="op_82", ty="v2i16")
        xy1 = LIRNode(uid=3, op="op_49", ty="v2f32", args=[2])
        fz = LIRNode(uid=4, op="op_85", ty="f32")
        fw = LIRNode(uid=5, op="op_85", ty="f32")
        e0 = LIRNode(uid=6, op="EXTRACT_0", ty="v4f32", args=[3])
        e1 = LIRNode(uid=7, op="EXTRACT_0", ty="v4f32", args=[4])
        e2 = LIRNode(uid=8, op="EXTRACT_0", ty="v4f32", args=[5])
        fc = LIRNode(uid=9, op="op_66", ty="v4f32", args=[6, 7, 8])
        ext = LIRNode(uid=10, op="EXTRACT", ty="f32", args=[9, 1])
        st = LIRNode(uid=11, op="ST_BUF", ty="f32", args=[10, 10])
        bb = LIRBlock(bb_id=1, nodes=[c_idx, xy0, xy1, fz, fw, e0, e1, e2, fc, ext, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_simplify_nodes_upstream(mod, CompilerConfig())
        # FragCoord.xy, fz, op_66, and EXTRACT should all be eliminated; ST_BUF uses fw directly
        self.assertEqual([n.uid for n in bb.nodes], [5, 11])
        self.assertEqual(bb.nodes[1].args, [5, 5])

    def test_aggregate_child_elides_identity_swizzle(self) -> None:
        src_v4 = LIRNode(uid=1, op="LD_VAR", ty="v4f32")
        s1 = LIRNode(uid=2, op="LD_BUF_BASE", ty="f32")
        s2 = LIRNode(uid=3, op="LD_BUF_BASE", ty="f32")
        s3 = LIRNode(uid=4, op="LD_BUF_BASE", ty="f32")
        e0 = LIRNode(uid=5, op="EXTRACT_0", ty="v4f32", args=[1], swizzle=[0, -1, -1, -1])
        e1 = LIRNode(uid=6, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[-1, 0, -1, -1])
        e2 = LIRNode(uid=7, op="EXTRACT_0", ty="v4f32", args=[3], swizzle=[-1, -1, 0, -1])
        e3 = LIRNode(uid=8, op="EXTRACT_0", ty="v4f32", args=[4], swizzle=[-1, -1, -1, 0])
        comb = LIRNode(uid=9, op="op_66", ty="v4f32", args=[5, 6, 7, 8], combine_mask=[0, 1, 2, 3])
        st = LIRNode(uid=10, op="ST_BUF", ty="v4f32", args=[9, 9])
        bb = LIRBlock(bb_id=1, nodes=[src_v4, s1, s2, s3, e0, e1, e2, e3, comb, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_simplify_nodes_upstream(mod, CompilerConfig())
        # e0 should be elided so comb.args[0] == src_v4.uid directly
        self.assertEqual(comb.args[0], 1)
        self.assertNotIn(5, [n.uid for n in bb.nodes])

    def test_cmpbep_get_concrete_node_preserves_undef_node(self) -> None:
        undef = LIRNode(uid=1, op="UNDEF", ty="v4f32")
        s0 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        e0 = LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[0, -1, -1, -1])
        comb = LIRNode(uid=4, op="op_66", ty="v4f32", args=[3, 1], combine_mask=[0, 1, 1, 1])
        bb = LIRBlock(bb_id=1, nodes=[undef, s0, e0, comb])
        fn = LIRFunction(blocks=[bb])
        cnode, clane, exact = cmpbep_get_concrete_node_at_index(comb, 3, fn.node_map())
        self.assertTrue(exact)
        self.assertIs(cnode, undef)
        self.assertEqual(clane, 3)

    def test_constant_fold_f32_fmul_and_fneg(self) -> None:
        c1 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        c2 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)")
        mul = LIRNode(uid=3, op="op_5", ty="f32", args=[1, 2])
        neg = LIRNode(uid=4, op="op_8", ty="f32", args=[3])
        st = LIRNode(uid=5, op="ST_BUF", ty="f32", args=[4, 4])
        bb = LIRBlock(bb_id=1, nodes=[c1, c2, mul, neg, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_simplify_nodes_upstream(mod, CompilerConfig())
        self.assertEqual([n.op for n in bb.nodes], ["CONST", "ST_BUF"])
        self.assertEqual(bb.nodes[0].imm_text, "-0.5 (0xbf000000)")

    def test_transform_fcmp_fadd_const_folding(self) -> None:
        x = LIRNode(uid=1, op="LD_BUF_BASE", ty="f32")
        cm05 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="-0.5 (0xbf000000)")
        add = LIRNode(uid=3, op="FADD", ty="f32", args=[1, 2])
        cp05 = LIRNode(uid=4, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)")
        cmp_n = LIRNode(uid=5, op="FCMP", ty="b32", args=[3, 4])
        st = LIRNode(uid=6, op="ST_BUF", ty="b32", args=[5, 5])
        bb = LIRBlock(bb_id=1, nodes=[x, cm05, add, cp05, cmp_n, st])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_simplify_nodes_upstream(mod, CompilerConfig(enable_unsafe_math_optimizations=True))
        self.assertEqual([n.op for n in bb.nodes], ["LD_BUF_BASE", "CONST", "FCMP", "ST_BUF"])
        self.assertEqual(bb.nodes[1].imm_text, "1 (0x3f800000)")
        self.assertEqual(cmp_n.args[0], 1)

    def test_cse_op52_distinct_ubos_not_merged(self) -> None:
        u0 = LIRNode(uid=1, op="op_52", ty="p10.ptr32")
        u1 = LIRNode(uid=2, op="op_52", ty="p10.ptr32")
        off = LIRNode(uid=3, op="CONST", ty="i32", imm_text="32 (0x20)")
        stride = LIRNode(uid=4, op="CONST", ty="i32", imm_text="4 (0x4)")
        ld0 = LIRNode(uid=5, op="LD_BUF_BASE", ty="f32", args=[1, 3, 4])
        ld1 = LIRNode(uid=6, op="LD_BUF_BASE", ty="f32", args=[2, 3, 4])
        add = LIRNode(uid=7, op="FADD", ty="f32", args=[5, 6])
        bb = LIRBlock(bb_id=1, nodes=[u0, u1, off, stride, ld0, ld1, add])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_cse_nodes(mod, CompilerConfig())
        self.assertEqual(ld0.st, 0)
        self.assertEqual(ld1.st, 0)
        self.assertEqual(add.args, [5, 6])

    def test_cse_perspective_frag_w_swizzle_match(self) -> None:
        sym = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32")
        mode = LIRNode(uid=2, op="CONST", ty="i32", imm_text="80 (0x50)")
        v0 = LIRNode(uid=3, op="LD_VAR", ty="v4f32", args=[1, 2])
        w0 = LIRNode(uid=4, op="op_85", ty="f32")
        e0 = LIRNode(uid=5, op="EXTRACT_0", ty="v4f32", args=[4])
        m0 = LIRNode(uid=6, op="op_5", ty="v4f32", args=[3, 5])
        w1 = LIRNode(uid=7, op="op_85", ty="f32")
        e1 = LIRNode(uid=8, op="EXTRACT_0", ty="v4f32", args=[7])
        m1 = LIRNode(uid=9, op="op_5", ty="v4f32", args=[3, 8])
        add = LIRNode(uid=10, op="FADD", ty="v4f32", args=[6, 9])
        bb = LIRBlock(bb_id=1, nodes=[sym, mode, v0, w0, e0, m0, w1, e1, m1, add])
        mod = LIRModule(functions=[LIRFunction(blocks=[bb])])

        p_cse_nodes(mod, CompilerConfig())
        # e1 should be CSE'd with e0 (st=2), and m1 with m0
        self.assertEqual(e1.st, 2)
        self.assertEqual(m1.st, 2)
        self.assertEqual(add.args, [6, 6])


if __name__ == "__main__":
    unittest.main()
