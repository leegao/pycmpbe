"""Unit tests for Checkpoint v17 fixes (shrink_phis, simplify_nodes, MaliLoadStoreVectorizer)."""
import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes
from mali_r54p3_cmpbe.passes.mem_ssa import p_shrink_phis


class V17ShrinkPhisTests(unittest.TestCase):
    def test_shrink_i32_phi_with_icmp_emits_zext_and_drops_dead_const(self):
        b1 = LIRBlock(bb_id=1, succs=[3], nodes=[
            LIRNode(uid=10, op="CONST", ty="i32", imm_text="0 (0x0)"),
        ])
        b2 = LIRBlock(bb_id=2, succs=[3], nodes=[
            LIRNode(uid=11, op="CONST", ty="i32", imm_text="1 (0x1)"),
        ])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[
            LIRNode(uid=12, op="PHI", ty="i32", args=[10, 11]),
            LIRNode(uid=13, op="CONST", ty="i32", imm_text="1 (0x1)"),
            LIRNode(uid=14, op="ICMP", ty="b32", args=[12, 13]),
        ])
        fn = LIRFunction(blocks=[b1, b2, b3], next_uid=100, next_bb_id=10)
        mod = LIRModule(functions=[fn])
        self.assertTrue(p_shrink_phis(mod, CompilerConfig()))
        dump = fn.canonical_dump()
        self.assertIn("PHI.i16", dump)
        self.assertIn("ZEXT.i32", dump)
        self.assertIn("CONST.i16 0 (0x0)", dump)
        self.assertNotIn("CONST.i32 0 (0x0)", dump)


class V17SimplifyNodesTests(unittest.TestCase):
    def test_flatten_chained_op66_and_fold_extract0_const(self):
        b0 = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="UNDEF", ty="v4f32"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
            LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2]),
            LIRNode(uid=4, op="op_66", ty="v4f32", args=[3, 1]),
            LIRNode(uid=5, op="LD_VAR", ty="f32", args=[]),
            LIRNode(uid=6, op="EXTRACT_0", ty="v4f32", args=[5]),
            LIRNode(uid=7, op="op_66", ty="v4f32", args=[6, 4]),
            LIRNode(uid=8, op="op_30", ty="v4f32", args=[7]),
        ])
        fn = LIRFunction(blocks=[b0], next_uid=100, next_bb_id=5)
        mod = LIRModule(functions=[fn])
        self.assertTrue(p_simplify_nodes(mod, CompilerConfig()))
        dump = fn.canonical_dump()
        self.assertIn("CONST.v4f32 1 (0x3f800000)", dump)
        self.assertIn("op_66.v4f32 %", dump)
        self.assertNotIn("UNDEF.v4f32", dump)


class V17LoadStoreVectorizerTests(unittest.TestCase):
    def test_lsv_materializes_i8_bitcast_and_mali_ic_sweeps_it(self):
        ir_in = """define void @__start() {
0:
  %1 = alloca [64 x i8], align 16
  %2 = bitcast [64 x i8]* %1 to <4 x float>*
  store <4 x float> zeroinitializer, <4 x float>* %2, align 16
  %3 = getelementptr inbounds [64 x i8], [64 x i8]* %1, i64 0, i64 16
  %4 = bitcast i8* %3 to <4 x float>*
  store <4 x float> zeroinitializer, <4 x float>* %4, align 16
  ret void
}
"""
        ir_lsv, ch_lsv = run_mali_load_store_vectorizer(ir_in)
        self.assertTrue(ch_lsv)
        self.assertIn("bitcast [64 x i8]* %1 to i8*", ir_lsv)
        ir_ic, ch_ic = run_mali_ic(ir_lsv)
        self.assertTrue(ch_ic)
        self.assertNotIn("bitcast [64 x i8]* %1 to i8*", ir_ic)


if __name__ == "__main__":
    unittest.main()
