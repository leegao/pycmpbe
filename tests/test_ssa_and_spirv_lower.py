"""Unit tests for Cytron multi-store SSA mem2reg, direct SPIR-V->LIR frontend, and lir2llvm opcodes."""
from __future__ import annotations

import json
import os
import unittest

from mali_r54p3_cmpbe import (
    CompilerConfig,
    Lir2LlvmLowerer,
    normalize_llvm_body,
    parse_oracle_lir_dump,
    run_full_lir_pipeline,
)
from mali_r54p3_cmpbe.passes.mem_ssa import p_mem2reg
from mali_r54p3_cmpbe.spirv.lower import lower_spirv_file_to_lir

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "probes_snapshot.json")


class TestMultiStoreSsaMem2Reg(unittest.TestCase):
    def test_diamond_two_store_phi_insertion_and_renaming(self):
        dump = (
            "  bb.0 (id=2, succs=[bb.1, bb.2]):\n"
            "    %0 = SYMBOL.p5.ptr64\n"
            "    %1 = CONST.i32 10 (0xa)\n"
            "    %2 = CONST.i32 20 (0x14)\n"
            "    %3 = ICMP.b32 %1, %2\n"
            "  bb.1 (id=3, succs=[bb.3]):\n"
            "    %4 = ST_BUF.i32 %0, %1\n"
            "  bb.2 (id=4, succs=[bb.3]):\n"
            "    %5 = ST_BUF.i32 %0, %2\n"
            "  bb.3 (id=5):\n"
            "    %6 = LD_BUF.i32 %0\n"
            "    %7 = SYMBOL.p7.ptr64\n"
            "    %8 = ST_BUF.i32 %7, %6\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        self.assertTrue(p_mem2reg(mod, cfg))
        out = mod.entry.canonical_dump()
        self.assertNotIn("SYMBOL.p5.ptr64", out)
        self.assertNotIn("LD_BUF.i32", out)
        self.assertIn("PHI.i32", out)
        self.assertIn("ST_BUF.i32", out)


class TestDirectSpirvToLirFrontend(unittest.TestCase):
    def test_end_to_end_spirv_to_lir_to_llvm_without_oracle(self):
        if not os.path.exists(os.path.join("shaders", "probes", "probe_01_frag_fadd.spv")):
            self.skipTest("shaders/probes not present")
        with open(FIXTURE_PATH, "r", encoding="utf-8") as fp:
            snap = json.load(fp)
        for bn in ("probe_01_frag_fadd.spv", "probe_03_frag_fdiv_rcp.spv", "probe_09_frag_mrt_2rt.spv"):
            with self.subTest(probe=bn):
                rec = snap[bn]
                mod = lower_spirv_file_to_lir(os.path.join("shaders", "probes", bn))
                # Bit-exact match at #01 legalize_cfg
                self.assertEqual(mod.entry.canonical_dump().strip(), rec["legalize_dumps"][0].strip())
                # Bit-exact match after full LIR pipeline + lir2llvm
                cfg = CompilerConfig(language="spirv", stage=rec["stage"])
                run_full_lir_pipeline(mod, cfg)
                self.assertEqual(mod.entry.canonical_dump().strip(), rec["vec_dump"].strip())
                py_ll = normalize_llvm_body(Lir2LlvmLowerer(mod, cfg).lower().ir_text)
                ref_ll = normalize_llvm_body(rec["llvm_ir"])
                self.assertEqual(py_ll, ref_ll)


class TestLir2LlvmNewOpcodes(unittest.TestCase):
    def test_bitops_casts_and_sequential_p11_bindings(self):
        dump = (
            "  bb.0 (id=2):\n"
            "    %0 = SYMBOL.p11.ptr32\n"
            "    %1 = SYMBOL.p11.ptr32\n"
            "    %2 = BITCAST.i32 %0\n"
            "    %3 = BITCAST.i32 %1\n"
            "    %4 = CONST.i32 4 (0x4)\n"
            "    %5 = CONST.i32 32 (0x20)\n"
            "    %6 = IMUL.i32 %2, %5\n"
            "    %7 = CONST.i32 8 (0x8)\n"
            "    %8 = IADD.i32 %6, %7\n"
            "    %9 = CONST.i32 62 (0x3e)\n"
            "    %10 = LD_BUF_BASE.p7.ptr64 %4, %8, %9\n"
            "    %11 = IMUL.i32 %3, %5\n"
            "    %12 = IADD.i32 %11, %7\n"
            "    %13 = LD_BUF_BASE.p7.ptr64 %4, %12, %9\n"
            "    %14 = LD_BUF.i32 %10\n"
            "    %15 = op_128.i32 %14, %4\n"
            "    %16 = op_164.i32 %15, %4\n"
            "    %17 = op_150.i32 %16, %4\n"
            "    %18 = op_48.f32 %17\n"
            "    %19 = op_38.i32 %18\n"
            "    %20 = ST_BUF.i32 %13, %19\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        lowered = Lir2LlvmLowerer(mod, cfg).lower()
        self.assertIn("xor i32", lowered.ir_text)
        self.assertIn("lshr i32", lowered.ir_text)
        self.assertIn("ashr i32", lowered.ir_text)
        self.assertIn("@llvm.bifrost.sitofp.te.f32.i32(i32", lowered.ir_text)
        self.assertIn("@llvm.bifrost.fptosi.tz.i32.f32(float", lowered.ir_text)
        # Binding 0 -> offset 8, Binding 1 -> offset 40
        self.assertIn("ld.uniform.p1i8(i32 4, i32 8, i32 62)", lowered.ir_text)
        self.assertIn("ld.uniform.p1i8(i32 4, i32 40, i32 62)", lowered.ir_text)
        self.assertEqual(lowered.llvm_module.verify(), [])


if __name__ == "__main__":
    unittest.main()
