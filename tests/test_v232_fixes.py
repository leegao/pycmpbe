"""Unit tests for Checkpoint v232 Late-LIR fixes (30/30 exact through vectorizer)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import (
    CdepTracker,
    cdep_tracker_add,
    do_nodes_depend_on_each_other,
)
from mali_r54p3_cmpbe.registry import PASS_REGISTRY

p_conditional_select = PASS_REGISTRY['conditional_select']
p_simplify_nodes = PASS_REGISTRY['simplify_nodes']
p_optimize_precision = PASS_REGISTRY['optimize_precision']


def _make_mod(fn: LIRFunction) -> LIRModule:
    return LIRModule(functions=[fn])


class TestV232Fixes(unittest.TestCase):
    """Targeted regression tests for every Checkpoint v232 Late-LIR fix."""

    def test_bucket_a_simplify_nodes_strips_cond_uid_cast_and_unlinks(self) -> None:
        """p_simplify_nodes strips op_33/op_36 on b.cond_uid at RPO block entry (0x1d86e90)."""
        n_a = LIRNode(uid=1, op="CONST", ty="i32", imm_text="1")
        n_b = LIRNode(uid=2, op="CONST", ty="i32", imm_text="2")
        n_cmp = LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2], tags={"eq"})
        n_cast = LIRNode(uid=4, op="op_36", ty="b16", args=[3])
        n_ret = LIRNode(uid=5, op="CONST", ty="i32", imm_text="0")
        b0 = LIRBlock(bb_id=0, nodes=[n_a, n_b, n_cmp, n_cast], succs=[1, 2], cond_uid=4)
        b1 = LIRBlock(bb_id=1, nodes=[n_ret], succs=[])
        b2 = LIRBlock(bb_id=2, nodes=[], succs=[])
        fn = LIRFunction(name="f", blocks=[b0, b1, b2])
        p_simplify_nodes(_make_mod(fn), CompilerConfig())
        self.assertEqual(b0.cond_uid, 3)
        self.assertNotIn(4, [n.uid for n in b0.nodes])

    def test_bucket_b_cdep_tracker_transitive_reduction_and_ld_var(self) -> None:
        """LD_VAR is not a memory op; op_191 only depends on DISCARD, not another op_191."""
        ld_var = LIRNode(uid=1, op="LD_VAR", ty="v2f32")
        tex1 = LIRNode(uid=2, op="op_191", ty="v4f32", args=[1])
        tex2 = LIRNode(uid=3, op="op_191", ty="v4f32", args=[1])
        disc = LIRNode(uid=4, op="DISCARD", ty="void")
        uid_map = {n.uid: n for n in (ld_var, tex1, tex2, disc)}

        # Two implicit-derivative tex ops do NOT depend on each other (0x1d5f5d0..0x1d5f630)
        self.assertFalse(do_nodes_depend_on_each_other(tex1, tex2, uid_map))
        self.assertTrue(do_nodes_depend_on_each_other(tex1, disc, uid_map))
        self.assertFalse(do_nodes_depend_on_each_other(disc, tex1, uid_map))

        tracker = CdepTracker()
        for n in (ld_var, tex1, tex2, disc):
            cdep_tracker_add(tracker, n, uid_map)
        # LD_VAR is untracked; both tex1 and tex2 have direct cdep edges to DISCARD
        self.assertEqual(ld_var.cdep_uses, [])
        self.assertEqual(tex1.cdep_uses, [4])
        self.assertEqual(tex2.cdep_uses, [4])
        self.assertEqual(set(disc.cdep_srcs), {2, 3})

    def test_bucket_b_cdep_op207_depends_on_discard(self) -> None:
        """op_207 (image/surface op in 0xc5..0xf6) is tracked as volatile/barrier."""
        img = LIRNode(uid=10, op="op_207", ty="v4f32")
        disc = LIRNode(uid=11, op="DISCARD", ty="void")
        uid_map = {10: img, 11: disc}
        self.assertTrue(do_nodes_depend_on_each_other(img, disc, uid_map))
        tracker = CdepTracker()
        cdep_tracker_add(tracker, img, uid_map)
        cdep_tracker_add(tracker, disc, uid_map)
        self.assertEqual(img.cdep_uses, [11])
        self.assertEqual(disc.cdep_srcs, [10])

    def test_bucket_c_conditional_select_per_slot_phi_weight(self) -> None:
        """Per-slot PHI weight accumulation allows merge when slot0=2, slot1=18 (<20 each)."""
        cond = LIRNode(uid=1, op="ICMP", ty="b32")
        ext_a = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1.0")
        ext_b = LIRNode(uid=3, op="CONST", ty="f32", imm_text="2.0")
        ext_i = LIRNode(uid=4, op="CONST", ty="i32", imm_text="0")
        ext_s = LIRNode(uid=5, op="CONST", ty="i16", imm_text="0")
        head = LIRBlock(bb_id=0, nodes=[ext_a, ext_b, ext_i, ext_s, cond], succs=[1, 2], cond_uid=1)

        # Arm bb=1 has total weight 20 (9 + 9 + 1 + 1), split across slot0 (1+1=2) and slot1 (9+9=18)
        c1 = LIRNode(uid=10, op="CONST", ty="f32", imm_text="3.14159")
        m1 = LIRNode(uid=11, op="op_5", ty="f32", args=[2, 10])
        u1 = LIRNode(uid=12, op="op_114", ty="f32", args=[11])
        bc1 = LIRNode(uid=13, op="BITCAST", ty="i32", args=[12])
        c2 = LIRNode(uid=14, op="CONST", ty="f32", imm_text="3.14159")
        m2 = LIRNode(uid=15, op="op_5", ty="f32", args=[3, 14])
        u2 = LIRNode(uid=16, op="op_114", ty="f32", args=[15])
        bc2 = LIRNode(uid=17, op="BITCAST", ty="i32", args=[16])
        k1 = LIRNode(uid=18, op="CONST", ty="i16", imm_text="1")
        k2 = LIRNode(uid=19, op="CONST", ty="i16", imm_text="2")
        arm = LIRBlock(bb_id=1, nodes=[c1, m1, u1, bc1, c2, m2, u2, bc2, k1, k2], succs=[2])

        p0 = LIRNode(uid=20, op="PHI", ty="i16", args=[18, 5], phi_preds=[1, 0])
        p1 = LIRNode(uid=21, op="PHI", ty="i16", args=[19, 5], phi_preds=[1, 0])
        p2 = LIRNode(uid=22, op="PHI", ty="i32", args=[4, 13], phi_preds=[0, 1])
        p3 = LIRNode(uid=23, op="PHI", ty="i32", args=[4, 17], phi_preds=[0, 1])
        join = LIRBlock(bb_id=2, nodes=[p0, p1, p2, p3], succs=[])

        fn = LIRFunction(name="f", blocks=[head, arm, join])
        changed = p_conditional_select(_make_mod(fn), CompilerConfig())
        self.assertTrue(changed)
        self.assertEqual([b.bb_id for b in fn.blocks], [2])

    def test_optimize_precision_fptrunc_select_narrowing(self) -> None:
        """p_optimize_precision pushes op_40.f16 through op_166.f32 when arms are free to truncate."""
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1.0 (0x3f800000)")
        c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0.0 (0x0)")
        cond = LIRNode(uid=3, op="ICMP", ty="b32")
        mux = LIRNode(uid=4, op="op_166", ty="f32", args=[1, 2, 3], tags={"no_fmf"})
        trunc = LIRNode(uid=5, op="op_40", ty="f16", args=[4])
        use = LIRNode(uid=6, op="ST_TILE", ty="void", args=[5])
        bb = LIRBlock(bb_id=0, nodes=[c0, c1, cond, mux, trunc, use], succs=[])
        fn = LIRFunction(name="f", blocks=[bb])
        changed = p_optimize_precision(_make_mod(fn), CompilerConfig())
        self.assertTrue(changed)
        ops = [n.op for n in bb.nodes if n.st != 2]
        self.assertIn("op_36", ops)
        f16_muxes = [n for n in bb.nodes if n.op == "op_166" and n.ty == "f16" and n.st != 2]
        self.assertEqual(len(f16_muxes), 1)

    def test_transform_mux_negated_pair_to_fmul(self) -> None:
        """transform_mux rewrites op_166.f32(op_8(x), x, cond) -> op_5.f32(x, op_166(-1, 1, cond))."""
        x = LIRNode(uid=1, op="LD_VAR", ty="f32")
        nx = LIRNode(uid=2, op="op_8", ty="f32", args=[1])
        cond = LIRNode(uid=3, op="ICMP", ty="b32")
        mux = LIRNode(uid=4, op="op_166", ty="f32", args=[2, 1, 3])
        use = LIRNode(uid=5, op="ST_TILE", ty="void", args=[4])
        bb = LIRBlock(bb_id=0, nodes=[x, nx, cond, mux, use], succs=[])
        fn = LIRFunction(name="f", blocks=[bb])
        changed = p_simplify_nodes(_make_mod(fn), CompilerConfig())
        self.assertTrue(changed)
        live = [n for n in bb.nodes if n.st != 2]
        fmuls = [n for n in live if n.op == "op_5" and n.ty == "f32"]
        self.assertEqual(len(fmuls), 1)
        self.assertEqual(fmuls[0].args[0], 1)


if __name__ == "__main__":
    unittest.main()
