"""Regression tests for Checkpoint v228 LIR simplify_nodes fixes."""

import unittest

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRNode
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes


class TestV228SimplifyNodesFixes(unittest.TestCase):
    def test_and_0xff_i32_not_narrowed_upstream(self):
        """Upstream transform_bitwise_and (0x1d73d90..0x1d73dc8) only narrows
        half-width masks: i32 & 0xffff -> ZEXT(TRUNC.i16) and i16 & 0xff -> ZEXT(TRUNC.i8).
        i32 & 0xff must remain AND.i32.
        """
        b = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_BUF_BASE", ty="i32", args=[])
        c255 = LIRNode(uid=2, op="CONST", ty="i32", args=[], imm_text="255 (0xff)")
        and_i32 = LIRNode(uid=3, op="AND", ty="i32", args=[1, 2])
        use = LIRNode(uid=4, op="op_49", ty="f32", args=[3])
        b.nodes = [x, c255, and_i32, use]
        fn = LIRFunction(name="test_and_i32_0xff", blocks=[b], next_uid=10)

        p_simplify_nodes(fn)
        ops = [n.op for n in b.nodes]
        self.assertIn("AND", ops)
        self.assertNotIn("TRUNC", ops)
        self.assertNotIn("ZEXT", ops)

    def test_and_0xff_i16_narrowed_to_trunc_zext(self):
        """i16 & 0xff narrows to TRUNC.i8 + ZEXT.i16 per 0x1d73dac..0x1d73dc8."""
        b = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_BUF_BASE", ty="i16", args=[])
        c255 = LIRNode(uid=2, op="CONST", ty="i16", args=[], imm_text="255 (0xff)")
        and_i16 = LIRNode(uid=3, op="AND", ty="i16", args=[1, 2])
        use = LIRNode(uid=4, op="op_49", ty="f32", args=[3])
        b.nodes = [x, c255, and_i16, use]
        fn = LIRFunction(name="test_and_i16_0xff", blocks=[b], next_uid=10)

        p_simplify_nodes(fn)
        ops = [(n.op, n.ty) for n in b.nodes]
        self.assertIn(("TRUNC", "i8"), ops)
        self.assertIn(("ZEXT", "i16"), ops)
        self.assertNotIn("AND", [o for o, _ in ops])

    def test_fptosi_of_fceil_and_ffloor_unwrapped(self):
        """Upstream cmpbe_optimize_node (0x1d70418..0x1d70504) folds
        op_38(op_152(x)) -> op_38(x) [f2i_rnd:up] and
        op_38(op_158(x)) -> op_38(x) [f2i_rnd:down] when rnd == RTZ.
        """
        b = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_BUF_BASE", ty="f32", args=[])
        ceil_n = LIRNode(uid=2, op="op_152", ty="f32", args=[1])
        cvt_up = LIRNode(uid=3, op="op_38", ty="i32", args=[2])
        floor_n = LIRNode(uid=4, op="op_158", ty="f32", args=[1])
        cvt_dn = LIRNode(uid=5, op="op_39", ty="i32", args=[4])
        sink = LIRNode(uid=6, op="IADD", ty="i32", args=[3, 5])
        b.nodes = [x, ceil_n, cvt_up, floor_n, cvt_dn, sink]
        fn = LIRFunction(name="test_f2i_rnd", blocks=[b], next_uid=10)

        p_simplify_nodes(fn)
        nmap = {n.uid: n for n in b.nodes}
        self.assertNotIn(2, nmap)
        self.assertNotIn(4, nmap)
        self.assertEqual(nmap[3].args, [1])
        self.assertIn("f2i_rnd:up", nmap[3].extra)
        self.assertEqual(nmap[5].args, [1])
        self.assertIn("f2i_rnd:down", nmap[5].extra)

    def test_sitofp_of_fptosi_with_f2i_rnd_not_folded_to_op173(self):
        """Upstream 0x1d6ecc4 guards op_48(op_38) -> op_173 on rnd == 2 (RTZ)."""
        b = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_BUF_BASE", ty="f32", args=[])
        cvt = LIRNode(uid=2, op="op_38", ty="i32", args=[1], extra="f2i_rnd:down")
        back = LIRNode(uid=3, op="op_48", ty="f32", args=[2])
        b.nodes = [x, cvt, back]
        fn = LIRFunction(name="test_f2i_rnd_guard", blocks=[b], next_uid=10)

        p_simplify_nodes(fn)
        ops = [n.op for n in b.nodes]
        self.assertIn("op_48", ops)
        self.assertNotIn("op_173", ops)

    def test_phi_equivalent_const_with_const_lanes_folds(self):
        """PHI of equivalent CONSTs (one with const_lanes=[0], one with None) folds."""
        b0 = LIRBlock(bb_id=0, succs=[2])
        b1 = LIRBlock(bb_id=1, succs=[2])
        b2 = LIRBlock(bb_id=2, succs=[])
        c0 = LIRNode(uid=1, op="CONST", ty="i32", args=[], imm_text="0 (0x0)", const_lanes=[0])
        c1 = LIRNode(uid=2, op="CONST", ty="i32", args=[], imm_text="0 (0x0)", const_lanes=None)
        b0.nodes = [c0]
        b1.nodes = [c1]
        phi = LIRNode(uid=3, op="PHI", ty="i32", args=[1, 2])
        use = LIRNode(uid=4, op="IADD", ty="i32", args=[3, 3])
        b2.nodes = [phi, use]
        fn = LIRFunction(name="test_phi_const_lanes", blocks=[b0, b1, b2], next_uid=10)

        p_simplify_nodes(fn)
        self.assertEqual(phi.op, "CONST")


if __name__ == "__main__":
    unittest.main()
