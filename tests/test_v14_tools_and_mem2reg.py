"""Checkpoint v14 unit tests: re_lift, gap_finder, and upstream interval-based mem2reg."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.mem2reg_impl import _AccessInterval, _update_ai_type
from mali_r54p3_cmpbe.passes.mem_ssa import p_mem2reg
from mali_r54p3_cmpbe.tools.gap_finder import (
    CorpusTriageReport,
    TriageResult,
    classify_diff_signature,
    format_triage_markdown,
)
from mali_r54p3_cmpbe.tools.re_lift import ElfImage, _ensure_re_env_on_path, harvest_trace_symbols


class TestV14ReLiftAndGapFinder(unittest.TestCase):
    def test_harvest_trace_symbols_ndjson_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            nd = os.path.join(td, "timeline_flat.ndjson")
            with open(nd, "w", encoding="utf-8") as f:
                f.write(json.dumps({"kind": "func", "rva": "0x1d88f90", "name": "tls2alloca.llvm.1234"}) + "\n")
            txt = os.path.join(td, "sample_trace.txt")
            with open(txt, "w", encoding="utf-8") as f:
                f.write("  [GAP  ] update_ai_type [0x1d68bc0] (calls=64)\n")
            syms = harvest_trace_symbols([nd, txt])
            self.assertEqual(syms[0x1D88F90], "tls2alloca")
            self.assertEqual(syms[0x1D68BC0], "update_ai_type")

    def test_disasm_tls2alloca_when_ddk_present(self) -> None:
        ddk = "third_party/prebuilts/ddk/libGLES_mali.so"
        if not os.path.isfile(ddk):
            self.skipTest("libGLES_mali.so not extracted")
        _ensure_re_env_on_path()
        try:
            import capstone  # noqa: F401
            import elftools  # noqa: F401
        except ImportError:
            self.skipTest("pyelftools/capstone not installed (pip install pyelftools capstone)")
        img = ElfImage(ddk)
        res = img.disasm_function(0x1D88F90, sym_map={0x1D88F90: "tls2alloca", 0x1DA1F10: "cmpbe_build_alloca"}, max_insns=220)
        self.assertEqual(res.symbol, "tls2alloca")
        self.assertGreater(len(res.lines), 100)
        self.assertTrue(any(cn == "cmpbe_build_alloca" for _, cn in res.callees))

    def test_gap_finder_signatures_and_markdown(self) -> None:
        self.assertEqual(
            classify_diff_signature("  %1 = FADD.f32 %468, %2", "  %1 = FADD.f32 %469, %2"),
            "ssa-id-shift(FADD.f32)",
        )
        self.assertEqual(
            classify_diff_signature("  %0 = PHI.f32 %1, %2", "  %0 = PHI.i32 %1, %2"),
            "op-mismatch(PHI.f32 vs PHI.i32)",
        )
        rep = CorpusTriageReport(
            corpus="unit",
            elapsed_sec=0.5,
            results=[
                TriageResult(shader="a.spv", path="a.spv", stage="compute", exact=True),
                TriageResult(shader="b.spv", path="b.spv", stage="vertex", exact=False, first_pass="mem2reg", first_occ=1, diff_signature="ssa-id-shift(FADD.f32)"),
            ],
        )
        md = format_triage_markdown(rep)
        self.assertIn("1/2 (50.0%)", md)
        self.assertIn("`mem2reg` (occ=1)", md)


class TestV14IntervalMem2Reg(unittest.TestCase):
    def test_update_ai_type_priority_table(self) -> None:
        ai = _AccessInterval(lo=0, hi=3, ty="b32")
        _update_ai_type(ai, "f32", 0)
        self.assertEqual(ai.ty, "f32")
        _update_ai_type(ai, "i32", 0)
        self.assertEqual(ai.ty, "i32")

        ai_vec = _AccessInterval(lo=0, hi=15, ty="v4f32")
        _update_ai_type(ai_vec, "f32", 4)
        self.assertEqual(ai_vec.ty, "v4f32")

    def test_multiblock_partial_vector_store_and_hoist(self) -> None:
        # Entry block allocates p5 slot, stores lane 0 (f32) and lane 1 (f32 at off=4),
        # then successor block loads full v4f32.
        b0 = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=0, op="op_196", ty="p5.ptr64"),
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="1.0 (0x3f800000)"),
                LIRNode(uid=2, op="ST_BUF", ty="f32", args=[0, 1]),
                LIRNode(uid=3, op="CONST", ty="i64", imm_text="4 (0x4)"),
                LIRNode(uid=4, op="IADD", ty="p5.ptr64", args=[0, 3]),
                LIRNode(uid=5, op="CONST", ty="f32", imm_text="2.0 (0x40000000)"),
                LIRNode(uid=6, op="ST_BUF", ty="f32", args=[4, 5]),
            ],
            succs=[1],
        )
        b1 = LIRBlock(
            bb_id=1,
            nodes=[
                LIRNode(uid=7, op="LD_BUF", ty="v4f32", args=[0]),
                LIRNode(uid=8, op="ST_OUT", ty="v4f32", args=[7]),
            ],
            succs=[],
        )
        fn = LIRFunction(name="__start", blocks=[b0, b1], next_uid=9, next_bb_id=2)
        mod = LIRModule(functions=[fn])

        changed = p_mem2reg(mod, CompilerConfig(language="spirv", stage="vertex"))
        self.assertTrue(changed)
        all_ops = [n.op for b in fn.blocks for n in b.nodes]
        self.assertNotIn("op_196", all_ops)
        self.assertNotIn("ST_BUF", all_ops)
        self.assertNotIn("LD_BUF", all_ops)
        self.assertIn("EXTRACT_0", all_ops)
        self.assertIn("op_66", all_ops)
        # ST_OUT in b1 must reference the final op_66.v4f32
        op66_uids = [n.uid for n in b0.nodes if n.op == "op_66"]
        self.assertEqual(len(op66_uids), 2)
        self.assertEqual(b1.nodes[0].args[0], op66_uids[-1])

    def test_alloca_to_alloca_memcpy_promotion(self) -> None:
        b0 = LIRBlock(
            bb_id=0,
            nodes=[
                LIRNode(uid=0, op="op_196", ty="p5.ptr64"),
                LIRNode(uid=1, op="op_196", ty="p5.ptr64"),
                LIRNode(uid=2, op="CONST", ty="f32", imm_text="3.0 (0x40400000)"),
                LIRNode(uid=3, op="ST_BUF", ty="f32", args=[0, 2]),
                LIRNode(uid=4, op="CONST", ty="i64", imm_text="4 (0x4)"),
                LIRNode(uid=5, op="op_223", ty="t8", args=[1, 0, 4]),
                LIRNode(uid=6, op="LD_BUF", ty="f32", args=[1]),
                LIRNode(uid=7, op="ST_OUT", ty="f32", args=[6]),
            ],
            succs=[],
        )
        fn = LIRFunction(name="__start", blocks=[b0], next_uid=8, next_bb_id=1)
        mod = LIRModule(functions=[fn])

        changed = p_mem2reg(mod, CompilerConfig(language="spirv", stage="vertex"))
        self.assertTrue(changed)
        all_ops = [n.op for n in b0.nodes]
        self.assertNotIn("op_196", all_ops)
        self.assertNotIn("op_223", all_ops)
        st_out = next(n for n in b0.nodes if n.op == "ST_OUT")
        self.assertEqual(st_out.args[0], 2)


if __name__ == "__main__":
    unittest.main()
