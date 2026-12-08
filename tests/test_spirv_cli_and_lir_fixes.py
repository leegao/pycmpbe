"""Unit tests for SPIR-V auto-parser, flag-compatible CLI, waterfall diff, and LIR pass fixes."""
from __future__ import annotations

import glob
import io
import os
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout

from mali_r54p3_cmpbe.cli import (
    UnsupportedPassError,
    extract_all_oracle_pass_dumps,
    format_list_passes,
    format_side_by_side_diff,
    main as cli_main,
    validate_requested_pipeline,
)
from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.passes.algebraic import p_constant_fold_blocks, p_simplify_nodes
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_joins
from mali_r54p3_cmpbe.passes.mem_ssa import p_mem2reg, p_tls2alloca
from mali_r54p3_cmpbe.schedules import PassSnapshot, run_full_lir_pipeline
from mali_r54p3_cmpbe.spirv.parser import (
    SPIRV_MAGIC,
    SpirvParseError,
    load_grammar,
    parse_spirv_bytes,
    parse_spirv_file,
)


class TestSpirvAutoParser(unittest.TestCase):
    def test_grammar_loads_all_categories(self):
        g = load_grammar()
        self.assertGreaterEqual(len(g.instructions_by_opcode), 800)
        self.assertIn("OpEntryPoint", g.instructions_by_name)
        self.assertIn("Decoration", g.operand_kinds)
        self.assertIn("ImageOperands", g.operand_kinds)
        self.assertIn("PairLiteralIntegerIdRef", g.operand_kinds)

    def test_parse_all_probe_binaries(self):
        probes = sorted(glob.glob(os.path.join("shaders", "probes", "*.spv")))
        if not probes:
            self.skipTest("shaders/probes not present")
        for p in probes:
            mod = parse_spirv_file(p)
            self.assertGreater(len(mod.instructions), 5)
            self.assertIsNotNone(mod.detect_stage())
            self.assertIsNotNone(mod.detect_entry_point())
            self.assertIn("; SPIR-V", mod.format_disasm())

    def test_reject_invalid_magic_and_truncated_stream(self):
        with self.assertRaises(SpirvParseError):
            parse_spirv_bytes(b"\x00\x00\x00\x00" * 5)
        with self.assertRaises(SpirvParseError):
            parse_spirv_bytes(b"\x03\x02\x23\x07\x00")

    def test_big_endian_header_detection(self):
        # Minimal big-endian SPIR-V module with a single OpNop (wc=1, op=0)
        words = [SPIRV_MAGIC, 0x00010500, 0, 1, 0, (1 << 16) | 0]
        raw = struct.pack(">6I", *words)
        mod = parse_spirv_bytes(raw)
        self.assertEqual(mod.endian, ">")
        self.assertEqual(mod.version_str, "1.5")
        self.assertEqual(len(mod.instructions), 1)
        self.assertEqual(mod.instructions[0].opname, "OpNop")


class TestCliGatingAndWaterfall(unittest.TestCase):
    def test_list_passes_contains_all_stages(self):
        txt = format_list_passes()
        for header in ("[LIR]", "[LIR2LLVM]", "[NewPM(Module)]", "[NewPM(Function)]", "[Valhall-MIR]"):
            self.assertIn(header, txt)
        self.assertIn("alloca2const", txt)
        self.assertIn("ValhallFinalize", txt)

    def test_validate_requested_pipeline_gating(self):
        # Implemented LIR & LIR2LLVM passes succeed
        validate_requested_pipeline("lir-full", "alloca2const")
        validate_requested_pipeline("llvm-ir", "DummyModulePass")
        # Unimplemented backend pass fails cleanly
        with self.assertRaises(UnsupportedPassError):
            validate_requested_pipeline("lir-full", "ValhallFinalize")
        with self.assertRaises(UnsupportedPassError):
            validate_requested_pipeline("lir-full", "MaliCodeGenPrepare")
        # Default isa emit without stop-at fails cleanly
        with self.assertRaises(UnsupportedPassError):
            validate_requested_pipeline("isa", None)
        # Unknown pass name raises ValueError
        with self.assertRaises(ValueError):
            validate_requested_pipeline("lir-full", "not_a_real_pass")

    def test_cli_main_list_passes_and_gating_exit_code(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli_main(["--list-passes"])
        self.assertEqual(rc, 0)
        self.assertIn("alloca2const", out.getvalue())

        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli_main(["--spirv", "shaders/probes/probe_01_frag_fadd.spv", "--stop-at", "ValhallFinalize"])
        self.assertEqual(rc, 2)
        self.assertIn("Valhall-MIR", err.getvalue())

    def test_side_by_side_diff_and_oracle_parser(self):
        diff = format_side_by_side_diff("Py", "a\nb\nc", "Or", "a\nX\nc")
        self.assertIn("Py", diff)
        self.assertIn("Or", diff)
        self.assertIn("|", diff)

        sample = (
            "=== [CMPBE LIR PASS #01: legalize_cfg] BBs=1 LIRNodes=1 TopOpcodes={} ===\n"
            "  bb.0 (id=2):\n"
            "    %0 = CONST.i32 1 (0x1)\n"
            "=== [STAGE: lir2llvm / DummyModulePass Entry] LLVM Module IR (12 bytes) ===\n"
            "define void @f()\n"
        )
        dumps, ll = extract_all_oracle_pass_dumps(sample)
        self.assertEqual(len(dumps), 1)
        self.assertEqual(dumps[0].pass_name, "legalize_cfg")
        self.assertEqual(ll, "define void @f()")


class TestLirPassFixes(unittest.TestCase):
    def test_tls2alloca_converts_indexed_p5_symbol(self):
        dump = (
            "  bb.0 (id=4):\n"
            "    %0 = CONST.i64 4 (0x4)\n"
            "    %1 = IADD.p5.ptr64 %3, %0\n"
            "    %2 = ST_BUF.i32 %1, %0\n"
            "  bb.1 (id=2, succs=[bb.0]):\n"
            "    %3 = SYMBOL.p5.ptr64\n"
            "    %4 = SYMBOL.ptr32\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        self.assertTrue(p_tls2alloca(mod, cfg))
        out = mod.entry.canonical_dump()
        self.assertIn("SYMBOL.p5.ptr64 [st=2]", out)
        self.assertIn("op_196.p5.ptr64", out)

    def test_mem2reg_sweeps_dead_pure_nodes(self):
        dump = (
            "  bb.0 (id=2):\n"
            "    %0 = CONST.i32 1 (0x1)\n"
            "    %1 = CONST.i32 2 (0x2)\n"
            "    %2 = IADD.i32 %0, %1\n"
            "    %3 = SYMBOL.p11.ptr32\n"
            "    %4 = ST_BUF.i32 %3, %0\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        self.assertTrue(p_mem2reg(mod, cfg))
        out = mod.entry.canonical_dump()
        self.assertNotIn("IADD.i32", out)
        self.assertNotIn("CONST.i32 2", out)
        self.assertIn("ST_BUF.i32", out)

    def test_simplify_nodes_vector_st_buf_bitcast_and_nested_extract_and_fmul_const(self):
        dump = (
            "  bb.0 (id=2):\n"
            "    %0 = SYMBOL.p11.ptr32\n"
            "    %1 = LD_BUF.v4i8 %0\n"
            "    %2 = BITCAST.i32 %1\n"
            "    %3 = ST_BUF.i32 %0, %2\n"
            "    %4 = EXTRACT_0.v4f32 %0\n"
            "    %5 = EXTRACT_0.f32 %4\n"
            "    %6 = CONST.f32 1 (0x3f800000)\n"
            "    %7 = op_4.f32 %6, %5\n"
            "    %8 = ST_BUF.f32 %0, %7\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        self.assertTrue(p_simplify_nodes(mod, cfg))
        out = mod.entry.canonical_dump()
        self.assertIn("ST_BUF.v4i8", out)
        self.assertNotIn("BITCAST.i32", out)
        self.assertNotIn("EXTRACT_0.v4f32", out)
        # FMUL (op_5) with CONST 1.0 folds away even when the other operand is op_9 (FRCP)
        self.assertIn("op_9.f32", out)
        self.assertNotIn("op_5.f32", out)

    def test_bb_joins_hoists_pure_diamond_arm(self):
        dump = (
            "  bb.0 (id=7, succs=[bb.1, bb.2]):\n"
            "    %0 = CONST.f32 0 (0x0)\n"
            "    %1 = CONST.f32 1 (0x3f800000)\n"
            "    %2 = FCMP.b32 %0, %1\n"
            "  bb.1 (id=6, succs=[bb.3]):\n"
            "    %3 = FADD.f32 %0, %1\n"
            "  bb.2 (id=5, succs=[bb.3]):\n"
            "    %4 = DISCARD.t8 %2\n"
            "  bb.3 (id=3):\n"
            "    %5 = PHI.f32 %0, %3\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="fragment")
        self.assertTrue(p_optimize_basic_block_joins(mod, cfg))
        self.assertEqual(len(mod.entry.blocks), 3)
        self.assertIn("FADD.f32", mod.entry.canonical_dump())

    def test_pipeline_stop_at_and_trace_snapshots(self):
        dump = (
            "  bb.0 (id=2):\n"
            "    %0 = CONST.i32 1 (0x1)\n"
            "    %1 = SYMBOL.p11.ptr32\n"
            "    %2 = ST_BUF.i32 %1, %0\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        trace: list[PassSnapshot] = []
        run_full_lir_pipeline(mod, cfg, stop_at="alloca2const", trace=trace)
        self.assertEqual(mod.passes_executed[-1], "alloca2const")
        self.assertEqual(len(trace), len(mod.passes_executed))


if __name__ == "__main__":
    unittest.main()
