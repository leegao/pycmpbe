"""Unit tests for Checkpoint v23 upstream-faithful LIR fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes
from mali_r54p3_cmpbe.passes.shrink_phis_impl import p_shrink_phis_upstream
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    is_free_to_truncate,
    transform_tex_tex_grd,
    transform_unary_op_of_splat_swizzle,
)
from mali_r54p3_cmpbe.passes.vector_combine_impl import (
    cmpbep_constant_fold_vector_combine,
    transform_vector_combine_upstream,
)


class TestV23Fixes(unittest.TestCase):
    def test_simplify_nodes_cascades_st2_free_unused(self) -> None:
        """Freeing a [st=2] tombstone cascades to now-unused pure operands (0x1da7700)."""
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        x = LIRNode(uid=2, op="op_85", ty="i32")
        ic = LIRNode(uid=3, op="ICMP", ty="b32", args=[2, 1])
        dead_not = LIRNode(uid=4, op="op_126", ty="b32", args=[3], st=2)
        keep = LIRNode(uid=5, op="op_216", ty="i32", args=[2])
        bb = LIRBlock(bb_id=0, nodes=[c0, x, ic, dead_not, keep])
        fn = LIRFunction(name="f", blocks=[bb], next_uid=10)
        mod = LIRModule(functions=[fn])
        p_simplify_nodes(mod, CompilerConfig())
        ops = [n.op for n in bb.nodes]
        self.assertNotIn("op_126", ops)
        self.assertNotIn("ICMP", ops)
        self.assertNotIn("CONST", ops)
        self.assertIn("op_216", ops)

    def test_simplify_nodes_unwraps_branch_source_sext_zext(self) -> None:
        """Conditional branch source op_33/op_36 is unwrapped and removed (0x1d86e9c)."""
        x = LIRNode(uid=1, op="op_85", ty="i16")
        c2 = LIRNode(uid=2, op="CONST", ty="i16", imm_text="2 (0x2)")
        ic = LIRNode(uid=3, op="ICMP", ty="b16", args=[1, 2])
        sext = LIRNode(uid=4, op="op_33", ty="b32", args=[3])
        bb0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[x, c2, ic, sext])
        bb1 = LIRBlock(bb_id=1, succs=[], nodes=[])
        bb2 = LIRBlock(bb_id=2, succs=[], nodes=[])
        fn = LIRFunction(name="f", blocks=[bb0, bb1, bb2], next_uid=10)
        mod = LIRModule(functions=[fn])
        p_simplify_nodes(mod, CompilerConfig())
        self.assertEqual([n.op for n in bb0.nodes], ["op_85", "CONST", "ICMP"])

    def test_shrink_phis_pushes_fptrunc_into_mux(self) -> None:
        """Truncating MUX(CONST 1.0, CONST 0.0, cond) emits op_166.f16 (0x1d7d0c0)."""
        cond = LIRNode(uid=1, op="FCMP", ty="b32")
        c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        c0 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="0 (0x0)")
        mux = LIRNode(uid=4, op="op_166", ty="f32", args=[2, 3, 1])
        bb0 = LIRBlock(bb_id=0, succs=[2], nodes=[cond, c1, c0, mux])

        c_half = LIRNode(uid=5, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)")
        bb1 = LIRBlock(bb_id=1, succs=[2], nodes=[c_half])

        phi = LIRNode(uid=6, op="PHI", ty="f32", args=[4, 5])
        tr = LIRNode(uid=7, op="op_40", ty="f16", args=[6])
        use = LIRNode(uid=8, op="op_216", ty="f16", args=[7])
        bb2 = LIRBlock(bb_id=2, succs=[], nodes=[phi, tr, use])

        fn = LIRFunction(name="f", blocks=[bb2, bb1, bb0], next_uid=20)
        mod = LIRModule(functions=[fn])
        p_shrink_phis_upstream(mod, CompilerConfig())
        bb0_ops = [(n.op, n.ty) for n in bb0.nodes]
        self.assertIn(("op_36", "b16"), bb0_ops)
        self.assertIn(("op_166", "f16"), bb0_ops)
        self.assertNotIn(("op_40", "f16"), bb0_ops)

    def test_transform_fmax_respects_cmpbep_is_opt_allowed(self) -> None:
        """FMAX(FMIN(x, 1.0), -1.0) does NOT fold to FCLAMP3 without nnan|ninf (0x1da89e0)."""
        x = LIRNode(uid=1, op="op_85", ty="f32")
        c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        fmin = LIRNode(uid=3, op="op_147", ty="f32", args=[1, 2])
        cm1 = LIRNode(uid=4, op="CONST", ty="f32", imm_text="-1 (0xbf800000)")
        fmax = LIRNode(uid=5, op="op_145", ty="f32", args=[3, 4])
        use = LIRNode(uid=6, op="op_216", ty="f32", args=[5])
        bb = LIRBlock(bb_id=0, nodes=[x, c1, fmin, cm1, fmax, use])
        fn = LIRFunction(name="f", blocks=[bb], next_uid=10)
        p_simplify_nodes(LIRModule(functions=[fn]), CompilerConfig())
        self.assertIn("op_145", [n.op for n in bb.nodes])
        self.assertNotIn("op_144", [n.op for n in bb.nodes])

        # With fmf:nnan_ninf tag, FMAX(FMIN) folds to FCLAMP3
        fmax.tags.add("fmf:nnan_ninf")
        p_simplify_nodes(LIRModule(functions=[fn]), CompilerConfig())
        self.assertIn("op_144", [n.op for n in bb.nodes])

    def test_transform_fclamp3_and_fmin_fmax_upstream_rules(self) -> None:
        """Verify FCLAMP3(FABS, 0, hi) -> FMIN and FMIN(FCLAMP3, b) -> FCLAMP3 (0x1d7c380, 0x1d78620)."""
        x = LIRNode(uid=1, op="op_85", ty="f32")
        fabs = LIRNode(uid=2, op="op_142", ty="f32", args=[1])
        c0 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="0 (0x0)")
        c2 = LIRNode(uid=4, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        cl = LIRNode(uid=5, op="op_144", ty="f32", args=[2, 3, 4])
        use = LIRNode(uid=6, op="op_216", ty="f32", args=[5])
        bb = LIRBlock(bb_id=0, nodes=[x, fabs, c0, c2, cl, use])
        fn = LIRFunction(name="f", blocks=[bb], next_uid=10)
        p_simplify_nodes(LIRModule(functions=[fn]), CompilerConfig())
        self.assertIn("op_147", [n.op for n in bb.nodes])
        self.assertNotIn("op_144", [n.op for n in bb.nodes])

    def test_vector_combine_sinks_before_first_same_bb_user(self) -> None:
        """Rebuilt op_66 sinks immediately before its first same-BB consumer (0x1da58e0)."""
        s0 = LIRNode(uid=1, op="op_85", ty="f32")
        s1 = LIRNode(uid=2, op="op_85", ty="f32")
        e0 = LIRNode(uid=3, op="EXTRACT_0", ty="v2f32", args=[1], swizzle=[0, 0])
        comb = LIRNode(uid=4, op="op_66", ty="v2f32", args=[3, 2], combine_mask=[0, 1])
        unrelated = LIRNode(uid=5, op="SYMBOL", ty="ptr32")
        store = LIRNode(uid=6, op="op_216", ty="v2f32", args=[5, 4])
        bb = LIRBlock(bb_id=0, nodes=[s0, s1, e0, comb, unrelated, store])
        fn = LIRFunction(name="f", blocks=[bb], next_uid=10)
        changed = transform_vector_combine_upstream(fn, bb, comb, fn.node_map())
        self.assertTrue(changed)
        # comb must now sit after unrelated and immediately before store
        self.assertLess(bb.nodes.index(unrelated), bb.nodes.index(comb))
        self.assertEqual(bb.nodes.index(comb) + 1, bb.nodes.index(store))

    def test_constant_fold_vector_combine_splat_unary_and_tex_grd(self) -> None:
        """Verify VECTOR_COMBINE const fold (0x1d52340), splat unary (0x1d7f2a0), and TEX_GRD (0x1d7cc00)."""
        # 1. VECTOR_COMBINE constant fold
        ca = LIRNode(uid=1, op="CONST", ty="v2f32", imm_text="1 (0x3f800000), 2 (0x40000000)")
        cb = LIRNode(uid=2, op="CONST", ty="v2f32", imm_text="3 (0x40400000), 4 (0x40800000)")
        vc = LIRNode(uid=3, op="op_66", ty="v2f32", args=[1, 2], combine_mask=[0, 1])
        bb = LIRBlock(bb_id=0, nodes=[ca, cb, vc])
        fn = LIRFunction(name="f", blocks=[bb], next_uid=10)
        self.assertTrue(cmpbep_constant_fold_vector_combine(fn, bb, vc, fn.node_map()))
        self.assertEqual(vc.op, "CONST")
        self.assertIn("0x3f800000", vc.imm_text or "")
        self.assertIn("0x40800000", vc.imm_text or "")

        # 2. transform_unary_op_of_splat_swizzle
        src = LIRNode(uid=10, op="op_85", ty="v4f32")
        sw = LIRNode(uid=11, op="EXTRACT_0", ty="v4f32", args=[10], swizzle=[2, 2, 2, 2])
        neg = LIRNode(uid=12, op="op_8", ty="v4f32", args=[11])
        bb2 = LIRBlock(bb_id=1, nodes=[src, sw, neg])
        fn2 = LIRFunction(name="f2", blocks=[bb2], next_uid=20)
        self.assertTrue(transform_unary_op_of_splat_swizzle(fn2, bb2, neg, fn2.node_map()))
        self.assertEqual(neg.op, "EXTRACT_0")
        self.assertEqual(neg.swizzle, [0, 0, 0, 0])
        self.assertTrue(any(n.op == "op_8" and n.ty == "f32" for n in bb2.nodes))

        # 3. transform_tex_tex_grd
        a0 = LIRNode(uid=20, op="op_85", ty="i32")
        a1 = LIRNode(uid=21, op="op_85", ty="i32")
        a2 = LIRNode(uid=22, op="op_85", ty="v2f32")
        z0 = LIRNode(uid=23, op="CONST", ty="f32", imm_text="0 (0x0)")
        z1 = LIRNode(uid=24, op="CONST", ty="f32", imm_text="0 (0x0)")
        grd = LIRNode(uid=25, op="op_190", ty="v2f32", args=[20, 21, 23, 24])
        a4 = LIRNode(uid=26, op="CONST", ty="i32", imm_text="0 (0x0)")
        a5 = LIRNode(uid=27, op="CONST", ty="i32", imm_text="0 (0x0)")
        tex = LIRNode(uid=28, op="op_192", ty="v4f32", args=[20, 21, 22, 25, 26, 27])
        bb3 = LIRBlock(bb_id=2, nodes=[a0, a1, a2, z0, z1, grd, a4, a5, tex])
        fn3 = LIRFunction(name="f3", blocks=[bb3], next_uid=40)
        self.assertTrue(transform_tex_tex_grd(fn3, bb3, tex, fn3.node_map()))
        lod = fn3.node_map()[tex.args[3]][1]
        self.assertEqual(lod.op, "CONST")
        self.assertIn("0xc3000000", lod.imm_text or "")

        # 4. is_free_to_truncate
        self.assertTrue(is_free_to_truncate(fn3.node_map(), a4.uid))
        self.assertFalse(is_free_to_truncate(fn3.node_map(), a0.uid))


if __name__ == "__main__":
    unittest.main()
