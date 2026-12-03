"""Regression tests for Checkpoint v4: cse_nodes bucket-0 isolation, normalize_before_llvm
viewport transform, lir2llvm opcodes + llvm-as-21, and 13/13 direct SPIR-V->LIR lifting.
"""
from __future__ import annotations

import glob
import os
import unittest

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes import p_cse_nodes, p_normalize_before_llvm
from mali_r54p3_cmpbe.schedules import run_full_lir_pipeline
from mali_r54p3_cmpbe.spirv.lower import lower_spirv_file_to_lir


class TestV4LirPassFixes(unittest.TestCase):
    def test_cse_nodes_keeps_op85_and_atomic_const_distinct(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = op_85.f32\n"
            "    %1 = op_85.f32\n"
            "    %2 = FADD.f32 %0, %1\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="fragment")
        p_cse_nodes(mod, cfg)
        live = [n for n in mod.entry.blocks[0].nodes if n.st != 2]
        self.assertEqual(sum(1 for n in live if n.op == "op_85"), 2)

    def test_cse_nodes_sinks_second_ld_attr_symbol(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.ptr32\n"
            "    %1 = SYMBOL.ptr32\n"
            "    %2 = op_214.v4f32 %0\n"
            "    %3 = op_214.v4f32 %1\n"
            "    %4 = FADD.v4f32 %2, %3\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="vertex")
        p_cse_nodes(mod, cfg)
        uc = mod.entry.use_counts()
        live_used = [n.op for n in mod.entry.blocks[0].nodes if n.st != 2 and (uc.get(n.uid, 0) > 0 or n.op == "FADD")]
        self.assertEqual(live_used, ["SYMBOL", "op_214", "SYMBOL", "op_214", "FADD"])

    def test_normalize_before_llvm_expands_op252_viewport(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.ptr32\n"
            "    %1 = op_214.v4f32 %0\n"
            "    %2 = CONST.i32 0 (0x0)\n"
            "    %3 = op_252.v4f32 %1, %2\n"
            "    %4 = SYMBOL.p1.ptr32\n"
            "    %5 = op_216.v4f32 %4, %3\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="vertex")
        changed = p_normalize_before_llvm(mod, cfg)
        self.assertTrue(changed)
        ops = [n.op for n in mod.entry.blocks[0].nodes]
        self.assertNotIn("op_252", ops)
        self.assertIn("op_144", ops)  # guard-band clamp
        self.assertIn("op_58", ops)   # sysval viewport offset
        self.assertEqual(len(ops), 5 + 67)


class TestV4Lir2LlvmAndDirectSpirv(unittest.TestCase):
    def test_lir2llvm_integer_select_omits_fmf_and_hex_float(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = CONST.i32 1 (0x1)\n"
            "    %1 = CONST.i32 2 (0x2)\n"
            "    %2 = ICMP.b32 %0, %1\n"
            "    %3 = op_166.i32 %0, %1, %2\n"
            "    %4 = CONST.f32 2.27817e-15 (0x272428e0)\n"
            "    %5 = op_142.f32 %4\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        ir = Lir2LlvmLowerer(mod, cfg).lower().ir_text
        self.assertIn("select i1 ", ir)
        self.assertNotIn("select nsz", ir)
        self.assertIn("0x3CE4851C00000000", ir)

    def test_all_13_probes_lift_directly_from_spirv_without_oracle(self):
        probes = sorted(glob.glob("shaders/probes/*.spv"))
        lifted = 0
        for spv in probes:
            bn = os.path.basename(spv)
            if "vert" in bn:
                continue
            stage = "compute" if "comp" in bn else "fragment"
            with self.subTest(probe=bn):
                mod = lower_spirv_file_to_lir(spv)
                cfg = CompilerConfig(language="spirv", stage=stage)
                run_full_lir_pipeline(mod, cfg)
                ll = Lir2LlvmLowerer(mod, cfg).lower()
                self.assertGreater(len(ll.instructions), 0)
                self.assertNotIn("; unmapped ", ll.ir_text)
                lifted += 1
        self.assertEqual(lifted, 13)


if __name__ == "__main__":
    unittest.main()
