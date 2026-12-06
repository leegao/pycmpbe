"""Regression tests for Checkpoint v39 DummyModulePass and gap_finder fixes."""
from __future__ import annotations

import os
import tempfile
import unittest

from mali_r54p3_cmpbe.cli import OraclePassDump, OracleRunResult, normalize_llvm_body
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.lir2llvm.types import lir_const_to_llvm
from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache


class TestV39Fixes(unittest.TestCase):
    def test_const_lanes_v4f32(self) -> None:
        n = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="0 (0x0)", const_lanes=[0, 0, 0, 0x3F800000])
        self.assertEqual(
            lir_const_to_llvm(n),
            "<float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>",
        )
        nz = LIRNode(uid=2, op="CONST", ty="v4f32", imm_text="0 (0x0)", const_lanes=[0, 0, 0, 0])
        self.assertEqual(lir_const_to_llvm(nz), "zeroinitializer")

    def test_extract_swizzle_and_vector_isnan_select(self) -> None:
        fn = LIRFunction(name="main")
        b = LIRBlock(bb_id=0)
        sym = LIRNode(uid=1, op="SYMBOL", ty="ptr32")
        ld = LIRNode(uid=2, op="op_214", ty="v4f32", args=[1])
        ex = LIRNode(uid=3, op="EXTRACT_0", ty="f32", args=[2], swizzle=[3])
        c2 = LIRNode(uid=4, op="CONST", ty="v2f32", imm_text="0.5 (0x3f000000)")
        cz = LIRNode(uid=5, op="CONST", ty="v2f32", imm_text="0 (0x0)")
        nan = LIRNode(uid=6, op="op_149", ty="v2b32", args=[4])
        sel = LIRNode(uid=7, op="op_166", ty="v2f32", args=[5, 4, 6])
        b.nodes = [sym, ld, ex, c2, cz, nan, sel]
        fn.blocks = [b]
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(stage="vertex")
        res = Lir2LlvmLowerer(mod, cfg).lower()
        ll = "\n".join(normalize_llvm_body(res.ir_text))
        self.assertIn("extractelement <4 x float>", ll)
        self.assertIn(", i32 3", ll)
        self.assertIn("call <2 x i1> @llvm.bifrost.isnan.v2i1.v2f32", ll)
        self.assertIn("select nsz contract malinnan <2 x i1>", ll)

    def test_op169_op133_op249_and_alloca_sizing(self) -> None:
        fn = LIRFunction(name="main")
        b = LIRBlock(bb_id=0)
        alloca_n = LIRNode(uid=1, op="op_196", ty="p5.ptr64")
        off_c = LIRNode(uid=2, op="CONST", ty="i32", imm_text="504 (0x1f8)")
        ptr_add = LIRNode(uid=3, op="IADD", ty="p5.ptr64", args=[1, 2])
        wg = LIRNode(uid=4, op="op_249", ty="v3i32")
        wg0 = LIRNode(uid=5, op="EXTRACT_0", ty="i32", args=[4], swizzle=[0])
        c0 = LIRNode(uid=6, op="CONST", ty="i32", imm_text="0 (0x0)")
        chi = LIRNode(uid=7, op="CONST", ty="i32", imm_text="65535 (0xffff)")
        uc = LIRNode(uid=8, op="op_133", ty="i32", args=[5, 6, 7])
        cf = LIRNode(uid=9, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        rnd = LIRNode(uid=10, op="op_169", ty="f32", args=[9])
        b.nodes = [alloca_n, off_c, ptr_add, wg, wg0, c0, chi, uc, cf, rnd]
        fn.blocks = [b]
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(stage="compute")
        res = Lir2LlvmLowerer(mod, cfg).lower()
        ll = "\n".join(normalize_llvm_body(res.ir_text))
        self.assertIn("alloca [512 x i8], align 16", ll)
        self.assertIn("call i32 @llvm.bifrost.get.workgroup.id(i32 0)", ll)
        self.assertIn("icmp ugt i32", ll)
        self.assertIn("icmp ult i32", ll)
        self.assertIn("call nsz contract malinnan float @llvm.bifrost.fround.even.f32", ll)

    def test_oracle_dump_cache_roundtrips_newpm_dumps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spv = os.path.join(td, "dummy.spv")
            with open(spv, "wb") as f:
                f.write(b"\x03\x02\x23\x07")
            cache = OracleDumpCache(td, oracle_bin=spv)
            key_path = cache._key_path(spv, "all", "MaliSplitSelects")
            import json
            with open(key_path, "w", encoding="utf-8") as f:
                json.dump({
                    "returncode": 0,
                    "pass_dumps": [],
                    "llvm_ir": "define void @__start() { ret void }",
                    "newpm_dumps": [{"pass_num": 1, "pass_name": "mali-simplifycfg", "num_bbs": 1, "num_nodes": 1, "body": "ok", "occurrence": 1}],
                }, f)
            loaded = cache.get_or_run(spv, stage="fragment", emit="all", stop_at="MaliSplitSelects")
            self.assertEqual(len(loaded.newpm_dumps), 1)
            self.assertEqual(loaded.newpm_dumps[0].pass_name, "mali-simplifycfg")



    def test_format_llvm_float_double_roundtrip(self):
        from mali_r54p3_cmpbe.lir2llvm.types import format_llvm_float
        self.assertEqual(format_llvm_float(0.5), "5.000000e-01")
        self.assertEqual(format_llvm_float(3.90625e-3), "3.906250e-03")
        self.assertEqual(format_llvm_float(-0.01), "0xBF847AE140000000")

    def test_op152_ceil_and_op233_front_facing(self):
        from mali_r54p3_cmpbe.config import CompilerConfig
        from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
        from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer

        bb = LIRBlock(bb_id=2, nodes=[
            LIRNode(uid=1, op="CONST", ty="f32", imm_text="1.5 (0x3fc00000)"),
            LIRNode(uid=2, op="op_152", ty="f32", args=[1]),
            LIRNode(uid=3, op="SYMBOL", ty="p1.ptr32"),
            LIRNode(uid=4, op="CONST", ty="i32", imm_text="0 (0x0)"),
            LIRNode(uid=5, op="op_233", ty="b32", args=[3, 4]),
            LIRNode(uid=6, op="RET", ty="void"),
        ])
        mod = LIRModule(functions=[LIRFunction(name="__start", blocks=[bb])])
        ir = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower().ir_text
        self.assertIn("@llvm.ceil.f32(float 1.500000e+00)", ir)
        self.assertIn("@llvm.bifrost.get.primitive.flags()", ir)
        self.assertNotIn("get.attribute.index", ir)

    def test_op52_ds_binding_sorts_suni_metadata(self):
        from mali_r54p3_cmpbe.config import CompilerConfig
        from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
        from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer

        bb = LIRBlock(bb_id=2, nodes=[
            LIRNode(uid=10, op="op_52", ty="p10.ptr32"),
            LIRNode(uid=11, op="op_52", ty="p10.ptr32"),
            LIRNode(uid=12, op="RET", ty="void"),
        ])
        mod = LIRModule(
            functions=[LIRFunction(name="__start", blocks=[bb])],
            metadata={"ubo_var_count": 2, "op52_ds_binding": {10: (0, 3), 11: (0, 1)}},
        )
        ir = Lir2LlvmLowerer(mod, CompilerConfig(stage="fragment")).lower().ir_text
        # uid=11 has smaller binding (0,1) -> !2; uid=10 has (0,3) -> !3
        self.assertIn("%2 = call i32 @llvm.bifrost.get.buffer.of(metadata !3, i32 1)", ir)
        self.assertIn("%3 = call i32 @llvm.bifrost.get.buffer.of(metadata !2, i32 1)", ir)

if __name__ == "__main__":
    unittest.main()
