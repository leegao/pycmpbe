"""Unit tests for Checkpoint v227 LIR-early fixes (cse_nodes + simplify_nodes)."""
import unittest
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import (
    transform_icmp,
    transform_imul,
    transform_mux,
    transform_shift,
)


class TestV227CseNodes(unittest.TestCase):
    def test_undef_nodes_never_cse_deduped(self):
        """Distinct UNDEF nodes must return False in node_cse_equal (upstream 0xc5..0xd1)."""
        fn = LIRFunction(name="test_undef_cse")
        b = LIRBlock(bb_id=0)
        u1 = LIRNode(uid=1, op="UNDEF", ty="f32")
        u2 = LIRNode(uid=2, op="UNDEF", ty="f32")
        c1 = LIRNode(uid=3, op="op_66", ty="v2f32", args=[1, 2])
        b.nodes = [u1, u2, c1]
        fn.blocks = [b]
        p_cse_nodes(LIRModule(functions=[fn]), None)
        undefs = [n for n in b.nodes if n.op == "UNDEF"]
        self.assertEqual(len(undefs), 2)
        self.assertEqual(c1.args, [1, 2])


class TestV227SimplifyNodes(unittest.TestCase):
    def test_icmp_zext_rejects_signed_cse_pred(self):
        """ICMP(ZEXT.i32(x:i16), 32768) with cse_pred:OpSLessThan must NOT narrow to i16."""
        fn = LIRFunction(name="test_icmp_zext_signed")
        b = LIRBlock(bb_id=0)
        x = LIRNode(uid=1, op="LD_BUF", ty="i16")
        z = LIRNode(uid=2, op="ZEXT", ty="i32", args=[1])
        c = LIRNode(uid=3, op="CONST", ty="i32", imm_text="32768 (0x8000)")
        cmp_n = LIRNode(uid=4, op="ICMP", ty="b32", args=[2, 3], tags={"cse_pred:OpSLessThan"})
        b.nodes = [x, z, c, cmp_n]
        fn.blocks = [b]
        changed = transform_icmp(fn, b, cmp_n, fn.node_map())
        self.assertFalse(changed)
        self.assertEqual(cmp_n.op, "ICMP")
        self.assertEqual(cmp_n.ty, "b32")

    def test_shl_lshr_same_const_folds_to_and_mask(self):
        """SHL(LSHR(x, 5), 5) -> AND(x, 0xffffffe0)."""
        fn = LIRFunction(name="test_shl_lshr")
        b = LIRBlock(bb_id=0)
        x = LIRNode(uid=1, op="LD_BUF", ty="i32")
        c5 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="5 (0x5)")
        shr = LIRNode(uid=3, op="op_164", ty="i32", args=[1, 2])
        shl = LIRNode(uid=4, op="SHL", ty="i32", args=[3, 2])
        b.nodes = [x, c5, shr, shl]
        fn.blocks = [b]
        changed = transform_shift(fn, b, shl, fn.node_map())
        self.assertTrue(changed)
        self.assertEqual(shl.op, "AND")
        mask_n = fn.node_map()[shl.args[1]][1]
        self.assertIn("0xffffffe0", mask_n.imm_text)

    def test_imul_zext_i16_65536_folds_to_op41(self):
        """IMUL.i32(ZEXT.i32(x:i16), 65536) -> op_41.i32(x)."""
        fn = LIRFunction(name="test_imul_zext")
        b = LIRBlock(bb_id=0)
        x = LIRNode(uid=1, op="LD_BUF", ty="i16")
        z = LIRNode(uid=2, op="ZEXT", ty="i32", args=[1])
        c = LIRNode(uid=3, op="CONST", ty="i32", imm_text="65536 (0x10000)")
        mul = LIRNode(uid=4, op="IMUL", ty="i32", args=[2, 3])
        b.nodes = [x, z, c, mul]
        fn.blocks = [b]
        changed = transform_imul(fn, b, mul, fn.node_map())
        self.assertTrue(changed)
        self.assertEqual(mul.op, "op_41")
        self.assertEqual(mul.args, [1])

    def test_mux_fcmp_folds_to_fmin(self):
        """op_166.f32(a, b, FCMP(a < b)) -> op_147.f32(a, b) (FMIN)."""
        fn = LIRFunction(name="test_mux_fmin")
        b = LIRBlock(bb_id=0)
        a = LIRNode(uid=1, op="LD_BUF", ty="f32")
        bv = LIRNode(uid=2, op="LD_BUF", ty="f32")
        cmp_n = LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2], tags={"pred:OpFOrdLessThan"})
        mux = LIRNode(uid=4, op="op_166", ty="f32", args=[1, 2, 3])
        b.nodes = [a, bv, cmp_n, mux]
        fn.blocks = [b]
        changed = transform_mux(fn, mux, fn.node_map())
        self.assertTrue(changed)
        self.assertEqual(mux.op, "op_147")
        self.assertEqual(mux.args, [1, 2])


if __name__ == "__main__":
    unittest.main()


class TestV227ExtraFixes(unittest.TestCase):
    def test_fmul_fclamp_01_pos_inf_folds_to_select_inf_nan(self):
        """FMUL(FCLAMP(x, 0.0, 1.0), +inf) -> SELECT(+inf, nan, FCMP(x > 0.0))."""
        from mali_r54p3_cmpbe.passes.simplify_nodes_impl import transform_fmul
        from mali_r54p3_cmpbe.config import CompilerConfig

        fn = LIRFunction(name="test_fmul_inf")
        b = LIRBlock(bb_id=0)
        x = LIRNode(uid=1, op="LD_BUF", ty="f32")
        c0 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        c1 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        cl = LIRNode(uid=4, op="op_144", ty="f32", args=[1, 2, 3])
        cinf = LIRNode(uid=5, op="CONST", ty="f32", imm_text="inf (0x7f800000)")
        mul = LIRNode(uid=6, op="op_5", ty="f32", args=[4, 5])
        b.nodes = [x, c0, c1, cl, cinf, mul]
        fn.blocks = [b]
        changed = transform_fmul(fn, b, mul, fn.node_map(), CompilerConfig())
        self.assertTrue(changed)
        self.assertEqual(mul.op, "op_166")
        nm = fn.node_map()
        self.assertEqual(nm[mul.args[0]][1].imm_text, "inf (0x7f800000)")
        self.assertEqual(nm[mul.args[1]][1].imm_text, "nan (0x7fc00000)")
        self.assertEqual(nm[mul.args[2]][1].op, "FCMP")

    def test_dce_op5_v4f32_all_four_lanes_live_not_narrowed(self):
        """op_5.v4f32(LD_VAR, EXTRACT_0(op_85)) with all 4 lanes live must stay v4f32."""
        from mali_r54p3_cmpbe.passes.cse_dce import p_remove_dead_code

        fn = LIRFunction(name="test_dce_op5_all4")
        b = LIRBlock(bb_id=0)
        ld = LIRNode(uid=1, op="LD_VAR", ty="v4f32")
        w = LIRNode(uid=2, op="op_85", ty="f32")
        splat = LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[0, 0, 0, 0])
        mul = LIRNode(uid=4, op="op_5", ty="v4f32", args=[1, 3])
        e01 = LIRNode(uid=5, op="EXTRACT_0", ty="v2f32", args=[4], swizzle=[0, 1])
        e02 = LIRNode(uid=6, op="EXTRACT_0", ty="v2f32", args=[4], swizzle=[0, 2])
        e03 = LIRNode(uid=7, op="EXTRACT_0", ty="v2f32", args=[4], swizzle=[0, 3])
        st0 = LIRNode(uid=8, op="ST_BUF", ty="v2f32", args=[1, 5])
        st1 = LIRNode(uid=9, op="ST_BUF", ty="v2f32", args=[1, 6])
        st2 = LIRNode(uid=10, op="ST_BUF", ty="v2f32", args=[1, 7])
        b.nodes = [ld, w, splat, mul, e01, e02, e03, st0, st1, st2]
        fn.blocks = [b]
        p_remove_dead_code(LIRModule(functions=[fn]), None)
        self.assertEqual(mul.st, 0)
        self.assertEqual(mul.ty, "v4f32")
