"""Regression tests for pycmpbe Checkpoint v234 fixes (libGLES_mali.so grounded)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.conditional_select_impl import run_conditional_select
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    transform_fcmp,
    transform_mux,
)
from mali_r54p3_cmpbe.passes.vector_combine_impl import (
    seed_vector_payloads,
    transform_vector_combine_upstream,
)


def _cfg() -> CompilerConfig:
    return CompilerConfig()


class TestV234SimplifyNodes(unittest.TestCase):
    def test_transform_fcmp_narrows_fpext_and_exact_f16_const(self) -> None:
        """FCMP.b32(op_32(x:f16), exact_f16_const) -> op_33.b32(FCMP.b16(x, c:f16)) (0x1d7b190)."""
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        x = LIRNode(uid=0, op="LD_BUF", ty="f16", args=[])
        w = LIRNode(uid=1, op="op_32", ty="f32", args=[0])
        c = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        cmp_n = LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2], imm_text="lt")
        use = LIRNode(uid=4, op="op_126", ty="b32", args=[3])
        bb.nodes = [x, w, c, cmp_n, use]
        fn.blocks = [bb]
        fn._next_uid = 5

        changed = transform_fcmp(fn, bb, cmp_n, fn.node_map(), _cfg())
        self.assertTrue(changed)
        ops = [(n.op, n.ty) for n in bb.nodes]
        self.assertIn(("FCMP", "b16"), ops)
        self.assertIn(("op_33", "b32"), ops)
        self.assertIn(("CONST", "f16"), ops)

    def test_transform_mux_factors_fadd_delta_vs_base(self) -> None:
        """op_166(FADD(f, delta), f, cond) -> FADD(f, op_166(delta, 0, cond)) (0x1d79158)."""
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        f_node = LIRNode(uid=0, op="LD_BUF", ty="f32", args=[])
        delta = LIRNode(uid=1, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        add_n = LIRNode(uid=2, op="FADD", ty="f32", args=[0, 1])
        cond = LIRNode(uid=3, op="LD_BUF", ty="b32", args=[])
        mux = LIRNode(uid=4, op="op_166", ty="f32", args=[2, 0, 3])
        use = LIRNode(uid=5, op="ST_BUF", ty="f32", args=[4])
        bb.nodes = [f_node, delta, add_n, cond, mux, use]
        fn.blocks = [bb]
        fn._next_uid = 6

        changed = transform_mux(fn, mux, fn.node_map())
        self.assertTrue(changed)
        fadd_nodes = [n for n in bb.nodes if n.op == "FADD"]
        mux_nodes = [n for n in bb.nodes if n.op == "op_166"]
        self.assertEqual(len(fadd_nodes), 1)
        self.assertEqual(len(mux_nodes), 1)
        self.assertIn(mux_nodes[0].uid, fadd_nodes[0].args)
        self.assertIn(f_node.uid, fadd_nodes[0].args)

    def test_vector_combine_peels_narrowing_fptrunc_over_swizzle(self) -> None:
        """op_66(EXTRACT_0.v2f16(op_40.f16(EXTRACT_0.f32(v4f32))), other) -> op_40.v4f16(v4f32) (0x1d9e084+0x1d7d534)."""
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        tex = LIRNode(uid=0, op="op_193", ty="v4f32", args=[])
        ex_sc = LIRNode(uid=1, op="EXTRACT_0", ty="f32", args=[0], swizzle=[3])
        tr = LIRNode(uid=2, op="op_40", ty="f16", args=[1])
        ex_v2 = LIRNode(uid=3, op="EXTRACT_0", ty="v2f16", args=[2], swizzle=[0, -1])
        other = LIRNode(uid=4, op="BITCAST", ty="v2f16", args=[0])
        comb = LIRNode(uid=5, op="op_66", ty="v2f16", args=[3, 4], combine_mask=[0, 1])
        use = LIRNode(uid=6, op="BITCAST", ty="i32", args=[5])
        bb.nodes = [tex, ex_sc, tr, ex_v2, other, comb, use]
        fn.blocks = [bb]
        fn._next_uid = 7

        changed = transform_vector_combine_upstream(fn, bb, comb, fn.node_map())
        self.assertTrue(changed)
        op40_nodes = [n for n in bb.nodes if n.op == "op_40"]
        self.assertEqual(len(op40_nodes), 1)
        self.assertEqual(op40_nodes[0].ty, "v4f16")
        self.assertEqual(op40_nodes[0].args, [tex.uid])
        # Old scalar EXTRACT_0.f32 should be dead-eliminated
        self.assertFalse(any(n.uid == ex_sc.uid for n in bb.nodes))

    def test_seed_vector_payloads_infers_partial_swizzle_combine_mask(self) -> None:
        """2-arg op_66(EXTRACT_0(swz=[3,-1]), same_ty) infers combine_mask=[0, 1]."""
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        src = LIRNode(uid=0, op="LD_BUF", ty="v4f16", args=[])
        ex = LIRNode(uid=1, op="EXTRACT_0", ty="v2f16", args=[0], swizzle=[3, -1])
        other = LIRNode(uid=2, op="BITCAST", ty="v2f16", args=[0])
        comb = LIRNode(uid=3, op="op_66", ty="v2f16", args=[1, 2])
        bb.nodes = [src, ex, other, comb]
        fn.blocks = [bb]
        seed_vector_payloads(fn)
        self.assertEqual(comb.combine_mask, [0, 1])


class TestV234ConditionalSelect(unittest.TestCase):
    def test_shortcircuit_branch_merges_bit_equal_const_phi_args(self) -> None:
        """Short-circuit && fold allows distinct but bit-equal CONST PHI args (0x1d39300..0x1d39368)."""
        fn = LIRFunction(name="main")
        b_entry = LIRBlock(bb_id=0, succs=[1])
        b_pred = LIRBlock(bb_id=1, succs=[4, 2])
        b_mid = LIRBlock(bb_id=2, succs=[4, 3])
        b_body = LIRBlock(bb_id=3, succs=[4])
        b_join = LIRBlock(bb_id=4, succs=[])

        c1 = LIRNode(uid=0, op="ICMP", ty="b32", args=[])
        z1 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        b_pred.nodes = [c1, z1]
        b_pred.cond_uid = c1.uid

        c2 = LIRNode(uid=2, op="ICMP", ty="b32", args=[])
        z2 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="0 (0x0)")
        b_mid.nodes = [c2, z2]
        b_mid.cond_uid = c2.uid

        bv = LIRNode(uid=4, op="LD_BUF", ty="f32", args=[])
        b_body.nodes = [bv]

        phi = LIRNode(uid=5, op="PHI", ty="f32", args=[1, 3, 4], phi_preds=[1, 2, 3])
        st = LIRNode(uid=6, op="ST_BUF", ty="f32", args=[5])
        b_join.nodes = [phi, st]

        fn.blocks = [b_entry, b_pred, b_mid, b_body, b_join]
        fn._next_uid = 7
        mod = LIRModule(functions=[fn])

        changed = run_conditional_select(mod, _cfg())
        self.assertTrue(changed)
        # b_mid (id=2) should be merged into b_pred (id=1) with AND.b32
        self.assertIsNone(fn.block_by_id(2))
        self.assertTrue(any(n.op == "AND" and n.ty == "b32" for n in b_pred.nodes))
        # z2 should be tombstoned (st=2)
        self.assertEqual(z2.st, 2)


    def test_shortcircuit_branch_rejects_non_const_identical_phi_args(self) -> None:
        """0x1d39300..0x1d39314 rejects short-circuit fold when matching PHI args are non-CONST."""
        fn = LIRFunction(name="main")
        b_entry = LIRBlock(bb_id=0, succs=[1])
        b_pred = LIRBlock(bb_id=1, succs=[4, 2])
        b_mid = LIRBlock(bb_id=2, succs=[4, 3])
        b_body = LIRBlock(bb_id=3, succs=[4])
        b_join = LIRBlock(bb_id=4, succs=[])

        v0 = LIRNode(uid=0, op="LD_BUF", ty="i32", args=[])
        b_entry.nodes = [v0]
        c1 = LIRNode(uid=1, op="ICMP", ty="b32", args=[])
        b_pred.nodes = [c1]
        b_pred.cond_uid = c1.uid
        c2 = LIRNode(uid=2, op="ICMP", ty="b32", args=[])
        b_mid.nodes = [c2]
        b_mid.cond_uid = c2.uid
        bv = LIRNode(uid=3, op="LD_BUF", ty="i32", args=[])
        b_body.nodes = [bv]

        phi = LIRNode(uid=4, op="PHI", ty="i32", args=[0, 0, 3], phi_preds=[1, 2, 3])
        st = LIRNode(uid=5, op="ST_BUF", ty="i32", args=[4])
        b_join.nodes = [phi, st]

        fn.blocks = [b_entry, b_pred, b_mid, b_body, b_join]
        fn._next_uid = 6
        mod = LIRModule(functions=[fn])

        changed = run_conditional_select(mod, _cfg())
        self.assertFalse(changed)
        self.assertIsNotNone(fn.block_by_id(2))

if __name__ == "__main__":
    unittest.main()
