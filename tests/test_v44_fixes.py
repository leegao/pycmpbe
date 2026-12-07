import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.lir2llvm.spirv_match import LirIOSig, SpvIOSig, _greedy_bipartite_match
from mali_r54p3_cmpbe.lir2llvm.types import lir_const_lane_to_llvm, lir_const_to_llvm


class TestV44Fixes(unittest.TestCase):
    def test_const_lane_extraction_and_bool_consts(self):
        v4f = LIRNode(uid=1, op="CONST", ty="v4f32", const_lanes=[0, 0, 0, 0x3F800000])
        self.assertEqual(lir_const_lane_to_llvm(v4f, 0), "0.000000e+00")
        self.assertEqual(lir_const_lane_to_llvm(v4f, 3), "1.000000e+00")

        v4i = LIRNode(uid=2, op="CONST", ty="v4i32", const_lanes=[19456, 0, 0, 0])
        self.assertEqual(lir_const_to_llvm(v4i), "<i32 19456, i32 0, i32 0, i32 0>")
        self.assertEqual(lir_const_lane_to_llvm(v4i, 0), "19456")

        b_false = LIRNode(uid=3, op="CONST", ty="b32", imm_text="0 (0x0)")
        b_true = LIRNode(uid=4, op="CONST", ty="b32", imm_text="1 (0x1)")
        self.assertEqual(lir_const_to_llvm(b_false), "false")
        self.assertEqual(lir_const_to_llvm(b_true), "true")

    def test_op44_hi_half_lowering(self):
        b0 = LIRBlock(bb_id=0, nodes=[
            LIRNode(uid=1, op="CONST", ty="i32", imm_text="65536 (0x10000)"),
            LIRNode(uid=2, op="op_44", ty="i16", args=[1]),
            LIRNode(uid=3, op="ZEXT", ty="i32", args=[2]),
            LIRNode(uid=4, op="RET", ty="t8", args=[]),
        ], succs=[])
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn])
        res = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower()
        self.assertIn("ashr i32 65536, 16", res.ir_text)
        self.assertIn("trunc i32 %2 to i16", res.ir_text)

    def test_phi_uses_reversed_phi_preds(self):
        b0 = LIRBlock(bb_id=0, nodes=[
            LIRNode(uid=1, op="CONST", ty="i32", imm_text="10 (0xa)"),
        ], succs=[1, 2])
        b1 = LIRBlock(bb_id=1, nodes=[
            LIRNode(uid=2, op="CONST", ty="i32", imm_text="20 (0x14)"),
        ], succs=[3])
        b2 = LIRBlock(bb_id=2, nodes=[
            LIRNode(uid=3, op="CONST", ty="i32", imm_text="30 (0x1e)"),
        ], succs=[3])
        b3 = LIRBlock(bb_id=3, nodes=[
            LIRNode(uid=4, op="PHI", ty="i32", args=[1, 2, 3], phi_preds=[0, 1, 2]),
            LIRNode(uid=5, op="RET", ty="t8", args=[]),
        ], succs=[])
        fn = LIRFunction(name="__start", blocks=[b0, b1, b2, b3])
        mod = LIRModule(functions=[fn])
        res = Lir2LlvmLowerer(mod, CompilerConfig(stage="vertex")).lower()
        self.assertRegex(res.ir_text, r"phi i32 \[ 30, %\d+ \], \[ 20, %\d+ \], \[ 10, %1 \]")

    def test_greedy_bipartite_match_uncrosses_inversions(self):
        l1 = LirIOSig(sym=LIRNode(uid=10, op="SYMBOL", ty="p1.ptr32"), order_idx=2, lanes={0, 1, 2, 3}, first_use_pos=41)
        l2 = LirIOSig(sym=LIRNode(uid=11, op="SYMBOL", ty="p1.ptr32"), order_idx=3, lanes={0, 1, 2, 3}, first_use_pos=44)
        s1 = SpvIOSig(vid=35, decl_idx=1, storage_class="Input", location=2, lanes={0, 1, 2, 3}, first_use_pos=932)
        s2 = SpvIOSig(vid=37, decl_idx=2, storage_class="Input", location=3, lanes={0, 1, 2, 3}, first_use_pos=1684)
        matched = _greedy_bipartite_match([l1, l2], [s1, s2], is_output=False)
        self.assertEqual(matched[10].vid, 35)
        self.assertEqual(matched[11].vid, 37)


if __name__ == "__main__":
    unittest.main()
