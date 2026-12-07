import unittest

from mali_r54p3_cmpbe.cli import OraclePassDump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.lir2llvm.types import format_llvm_float


class TestV45Fixes(unittest.TestCase):
    def test_format_llvm_float_six_sig_figs(self):
        self.assertEqual(format_llvm_float(0.5), "5.000000e-01")
        self.assertEqual(format_llvm_float(0.03125), "3.125000e-02")
        self.assertEqual(format_llvm_float(0.5234375), "0x3FE0C00000000000")

    def test_cse_pred_fcmp_and_icmp_lowering(self):
        b0 = LIRBlock(bb_id=0, nodes=[
            LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)"),
            LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)"),
            LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 1], tags={"cse_pred:OpFOrdNotEqual_0"}),
            LIRNode(uid=4, op="FCMP", ty="b32", args=[1, 1], tags={"cse_pred:OpFOrdNotEqual_1"}),
            LIRNode(uid=5, op="ICMP", ty="b32", args=[2, 2], tags={"cse_pred:OpSLessThan"}),
            LIRNode(uid=6, op="RET", ty="t8", args=[]),
        ], succs=[])
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn])
        res = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower()
        self.assertIn("fcmp nsz contract malinnan olt float", res.ir_text)
        self.assertIn("fcmp nsz contract malinnan ogt float", res.ir_text)
        self.assertIn("icmp slt i32", res.ir_text)

    def test_op191_const_offsets(self):
        b0 = LIRBlock(bb_id=0, nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="p3.ptr32"),
            LIRNode(uid=2, op="SYMBOL", ty="p4.ptr32"),
            LIRNode(uid=3, op="CONST", ty="v2f32", imm_text="0 (0x0)"),
            LIRNode(uid=4, op="CONST", ty="f32", imm_text="0 (0x0)"),
            LIRNode(uid=5, op="CONST", ty="v3i16", imm_text="65536 (0x10000)", const_lanes=[0, 1, 0]),
            LIRNode(uid=6, op="op_191", ty="v4f32", args=[1, 2, 3, 4, 5, 4]),
            LIRNode(uid=7, op="RET", ty="t8", args=[]),
        ], succs=[])
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn])
        res = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower()
        self.assertIn("i64 75034880, i32 5, i32 0, i32 256", res.ir_text)

    def test_legacy_oracle_pass_dump_defaults(self):
        d = {"pass_name": "DummyModulePass", "occurrence": 1, "body": ""}
        obj = OraclePassDump(**{"pass_num": 0, "num_bbs": 0, "num_nodes": 0, **d})
        self.assertEqual(obj.pass_name, "DummyModulePass")
        self.assertEqual(obj.pass_num, 0)


if __name__ == "__main__":
    unittest.main()
