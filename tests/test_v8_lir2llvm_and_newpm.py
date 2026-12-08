"""Checkpoint v8 regression tests: live SSBO bindings, viewport lane tags, uflat LD_VAR,
SPIR-V payload tags, Layer 5 MaliIC (0x2325970), and mali-simplifycfg (0x1f62380).
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer, annotate_lir_from_spirv
from mali_r54p3_cmpbe.llvm_passes import run_mali_ic, run_mali_simplifycfg
from mali_r54p3_cmpbe.passes import p_cse_nodes, p_normalize_before_llvm
from mali_r54p3_cmpbe.spirv.lower import lower_spirv_file_to_lir
from mali_r54p3_cmpbe.spirv.parser import parse_spirv_file


class TestV8Lir2LlvmAndPayloads(unittest.TestCase):
    def test_viewport_normalize_tags_extract_lanes(self):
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
        p_normalize_before_llvm(mod, cfg)
        tagged = [
            next(t for t in n.tags if t.startswith("lane:"))
            for n in mod.entry.blocks[0].nodes
            if n.op == "EXTRACT_0" and any(t.startswith("lane:") for t in n.tags)
        ]
        self.assertEqual(tagged[:4], ["lane:3", "lane:2", "lane:1", "lane:0"])

    def test_integer_flat_ld_var_emits_uflat(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p1.ptr32\n"
            "    %1 = CONST.i32 24 (0x18)\n"
            "    %2 = LD_VAR.i32 %0, %1\n"
        )
        mod = parse_oracle_lir_dump(dump)
        ir = Lir2LlvmLowerer(mod, CompilerConfig(language="spirv", stage="fragment")).lower().ir_text
        self.assertIn("@llvm.bifrost.ld.var.uflat.i32", ir)

    def test_live_ssbo_binding_attribution_for_atomic_only_binding1(self):
        spv = parse_spirv_file("shaders/synthesized/cs_atom1_return.spv")
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p11.ptr32\n"
            "    %1 = BITCAST.i32 %0\n"
            "    %2 = CONST.i32 32 (0x20)\n"
            "    %3 = IMUL.i32 %1, %2\n"
            "    %4 = CONST.i32 8 (0x8)\n"
            "    %5 = IADD.i32 %3, %4\n"
            "    %6 = CONST.i32 4 (0x4)\n"
            "    %7 = CONST.i32 62 (0x3e)\n"
            "    %8 = LD_BUF_BASE.p7.ptr64 %6, %5, %7\n"
            "    %9 = CONST.i32 1 (0x1)\n"
            "    %10 = ATOMIC.i32 %8, %9\n"
        )
        mod = parse_oracle_lir_dump(dump)
        annotate_lir_from_spirv(mod, spv)
        self.assertEqual(mod.metadata.get("p11_uid_binding"), {0: 1})

    def test_spirv_lower_preserves_payload_tags_for_cse(self):
        mod = lower_spirv_file_to_lir("shaders/probes/probe_08_frag_dpdx_deriv.spv")
        derivs = [n for b in mod.entry.blocks for n in b.nodes if n.op == "op_188"]
        self.assertEqual(len(derivs), 2)
        self.assertIn("deriv:x", derivs[0].tags)
        self.assertIn("deriv:y", derivs[1].tags)
        # Distinct deriv tags must not be merged by cse_nodes
        p_cse_nodes(mod, CompilerConfig(language="spirv", stage="fragment"))
        live_derivs = [n for b in mod.entry.blocks for n in b.nodes if n.op == "op_188" and n.st != 2]
        self.assertEqual(len(live_derivs), 2)


class TestV8Layer5NewPmPasses(unittest.TestCase):
    def test_mali_ic_index_canonicalization_and_insert_forwarding_and_cse(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.sample.centroid.id()\n"
            "  %2 = call i32 @llvm.bifrost.get.sample.centroid.id()\n"
            "  %3 = insertelement <4 x float> undef, float 1.0, i32 0\n"
            "  %4 = extractelement <4 x float> %3, i32 0\n"
            "  %5 = add i32 %2, 0\n"
            "  call void @__sink(<4 x float> %3)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("insertelement <4 x float> undef, float 1.0, i64 0", out)
        # Duplicate centroid call and extract-of-insert and add-0 should all be simplified away
        self.assertEqual(out.count("@llvm.bifrost.get.sample.centroid.id()"), 1)
        self.assertNotIn("extractelement", out)
        self.assertNotIn("add i32", out)

    def test_mali_simplifycfg_merges_unconditional_chain(self):
        ir = (
            "define void @__start() {\n"
            "  br label %1\n"
            "1:\n"
            "  %2 = call i16 @llvm.bifrost.get.cumulative.coverage()\n"
            "  br label %3\n"
            "3:\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertNotIn("br label", out)
        self.assertIn("%1 = call i16 @llvm.bifrost.get.cumulative.coverage()", out)


if __name__ == "__main__":
    unittest.main()
