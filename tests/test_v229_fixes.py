import unittest

from mali_r54p3_cmpbe.cli import mask_oracle_const_padding
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes


def _make_mod(blocks: list[LIRBlock]) -> LIRModule:
    fn = LIRFunction(name="main", blocks=blocks)
    return LIRModule(functions=[fn])


class TestV229Fixes(unittest.TestCase):
    def test_remove_dead_pure_tree_respects_cond_uid(self):
        # Dead ICMP/CONST at end of 2-succ block should be removed when cond_uid is elsewhere.
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        x = LIRNode(uid=2, op="SYMBOL", ty="i32")
        cond = LIRNode(uid=3, op="ICMP", ty="b32", args=[2, 1], tags={"pred:ne"})
        dead_c = LIRNode(uid=4, op="CONST", ty="i32", imm_text="0 (0x0)")
        dead_cmp = LIRNode(uid=5, op="ICMP", ty="b32", args=[2, 4], tags={"pred:eq"})
        st2_use = LIRNode(uid=6, op="op_126", ty="b32", args=[5], st=2)
        b0 = LIRBlock(bb_id=10, nodes=[c0, x, cond, dead_c, dead_cmp, st2_use], succs=[20, 30], cond_uid=3)
        b1 = LIRBlock(bb_id=20, nodes=[], succs=[])
        b2 = LIRBlock(bb_id=30, nodes=[], succs=[])
        mod = _make_mod([b0, b1, b2])
        p_simplify_nodes(mod, CompilerConfig())
        uids = {n.uid for n in mod.functions[0].blocks[0].nodes}
        self.assertIn(3, uids)
        self.assertNotIn(5, uids)
        self.assertNotIn(4, uids)

    def test_fclamp_fmin_collapses_to_const_when_lo_eq_hi(self):
        # FCLAMP(FMIN(0.0, x), 0.0, 1.0) -> FCLAMP(x, 0.0, 0.0) -> CONST 0.0
        x = LIRNode(uid=1, op="SYMBOL", ty="f32")
        z1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        fmin = LIRNode(uid=3, op="op_147", ty="f32", args=[2, 1])
        z2 = LIRNode(uid=4, op="CONST", ty="f32", imm_text="0 (0x0)")
        one = LIRNode(uid=5, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        clamp = LIRNode(uid=6, op="op_144", ty="f32", args=[3, 4, 5])
        use = LIRNode(uid=7, op="BITCAST", ty="i32", args=[6])
        b0 = LIRBlock(bb_id=1, nodes=[x, z1, fmin, z2, one, clamp, use], succs=[])
        mod = _make_mod([b0])
        p_simplify_nodes(mod, CompilerConfig())
        ops = [n.op for n in mod.functions[0].blocks[0].nodes]
        self.assertNotIn("op_144", ops)
        self.assertNotIn("op_147", ops)

    def test_fmax_fmax_and_fmin_fmin_collapse(self):
        x = LIRNode(uid=1, op="SYMBOL", ty="f32")
        c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        m1 = LIRNode(uid=3, op="op_145", ty="f32", args=[2, 1])
        c2 = LIRNode(uid=4, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        m2 = LIRNode(uid=5, op="op_145", ty="f32", args=[4, 3])
        use = LIRNode(uid=6, op="ST_BUF", ty="void", args=[5])
        b0 = LIRBlock(bb_id=1, nodes=[x, c1, m1, c2, m2, use], succs=[])
        mod = _make_mod([b0])
        p_simplify_nodes(mod, CompilerConfig())
        fmaxs = [n for n in mod.functions[0].blocks[0].nodes if n.op == "op_145"]
        self.assertEqual(len(fmaxs), 1)
        nmap = mod.functions[0].node_map()
        self.assertEqual(nmap[fmaxs[0].args[1]][1].imm_text, "1 (0x3f800000)")

    def test_umax_zero_identity_and_and_reassoc(self):
        x = LIRNode(uid=1, op="SYMBOL", ty="i32")
        z = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        umax = LIRNode(uid=3, op="op_134", ty="i32", args=[1, 2])
        m1 = LIRNode(uid=4, op="CONST", ty="i32", imm_text="1073741823 (0x3fffffff)")
        a1 = LIRNode(uid=5, op="AND", ty="i32", args=[3, 4])
        m2 = LIRNode(uid=6, op="CONST", ty="i32", imm_text="3 (0x3)")
        a2 = LIRNode(uid=7, op="AND", ty="i32", args=[5, 6])
        use = LIRNode(uid=8, op="BITCAST", ty="f32", args=[7])
        b0 = LIRBlock(bb_id=1, nodes=[x, z, umax, m1, a1, m2, a2, use], succs=[])
        mod = _make_mod([b0])
        p_simplify_nodes(mod, CompilerConfig())
        ops = [n.op for n in mod.functions[0].blocks[0].nodes]
        self.assertNotIn("op_134", ops)
        self.assertEqual(ops.count("AND"), 1)

    def test_trunc_zext_const_fold_and_phi_bitwise_zero(self):
        # TRUNC.i16(CONST.i32 0) -> CONST.i16 0; PHI.f32(+0.0, -0.0) must NOT fold.
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        tr = LIRNode(uid=2, op="TRUNC", ty="i16", args=[1])
        zx = LIRNode(uid=3, op="ZEXT", ty="i32", args=[2])
        pz = LIRNode(uid=4, op="CONST", ty="f32", imm_text="0 (0x0)")
        nz = LIRNode(uid=5, op="CONST", ty="f32", imm_text="-0 (0x80000000)")
        phi = LIRNode(uid=6, op="PHI", ty="f32", args=[4, 5])
        u1 = LIRNode(uid=7, op="BITCAST", ty="f32", args=[3])
        u2 = LIRNode(uid=8, op="BITCAST", ty="i32", args=[6])
        b0 = LIRBlock(bb_id=1, nodes=[c0, tr, zx, pz, nz, phi, u1, u2], succs=[])
        mod = _make_mod([b0])
        p_simplify_nodes(mod, CompilerConfig())
        ops = [n.op for n in mod.functions[0].blocks[0].nodes]
        self.assertNotIn("TRUNC", ops)
        self.assertNotIn("ZEXT", ops)
        self.assertIn("PHI", ops)

    def test_f16_push_through_op66_const_and_padding_mask(self):
        x = LIRNode(uid=1, op="SYMBOL", ty="v2f16")
        ext = LIRNode(uid=2, op="op_32", ty="v2f32", args=[1])
        c1 = LIRNode(uid=3, op="CONST", ty="v2f32", imm_text="1 (0x3f800000)")
        vc = LIRNode(uid=4, op="op_66", ty="v2f32", args=[2, 3])
        tr = LIRNode(uid=5, op="op_40", ty="v2f16", args=[4])
        use = LIRNode(uid=6, op="ST_BUF", ty="void", args=[5])
        b0 = LIRBlock(bb_id=1, nodes=[x, ext, c1, vc, tr, use], succs=[])
        mod = _make_mod([b0])
        p_simplify_nodes(mod, CompilerConfig())
        ops = [n.op for n in mod.functions[0].blocks[0].nodes]
        self.assertNotIn("op_32", ops)
        self.assertNotIn("op_40", ops)
        self.assertIn("op_66", ops)
        masked = mask_oracle_const_padding("    %1 = CONST.v2f16 35366386688 (0x83c003c00)")
        self.assertEqual(masked, "    %1 = CONST.v2f16 1006648320 (0x3c003c00)")

    def test_shl_to_imul_does_not_distribute_in_same_pass_but_does_in_next(self):
        x = LIRNode(uid=1, op="SYMBOL", ty="i32")
        c1 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="1 (0x1)")
        add1 = LIRNode(uid=3, op="IADD", ty="i32", args=[1, 2])
        c2 = LIRNode(uid=4, op="CONST", ty="i32", imm_text="2 (0x2)")
        shl = LIRNode(uid=5, op="SHL", ty="i32", args=[3, 4])
        c3 = LIRNode(uid=6, op="CONST", ty="i32", imm_text="19456 (0x4c00)")
        add2 = LIRNode(uid=7, op="IADD", ty="i32", args=[5, 6])
        use = LIRNode(uid=8, op="BITCAST", ty="f32", args=[7])
        b0 = LIRBlock(bb_id=1, nodes=[x, c1, add1, c2, shl, c3, add2, use], succs=[])
        mod = _make_mod([b0])
        # occ=1: SHL -> IMUL, does NOT fold into 19460
        p_simplify_nodes(mod, CompilerConfig())
        imms1 = [n.imm_text for n in mod.functions[0].blocks[0].nodes if n.op == "CONST"]
        self.assertIn("19456 (0x4c00)", imms1)
        # occ=2: native IMUL now folds 1*4 + 19456 = 19460
        p_simplify_nodes(mod, CompilerConfig())
        imms2 = [n.imm_text for n in mod.functions[0].blocks[0].nodes if n.op == "CONST"]
        self.assertIn("19460 (0x4c04)", imms2)


if __name__ == "__main__":
    unittest.main()
