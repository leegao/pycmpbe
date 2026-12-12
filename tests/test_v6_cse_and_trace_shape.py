"""Checkpoint v6 regression tests: reverse-engineered cse_nodes (0x1d604d0) and trace-shape analyzer."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.passes import p_cse_nodes
from mali_r54p3_cmpbe.verify.trace_shape import (
    analyze_trace,
    canonicalize_symbol,
    format_trace_shape_report,
    load_trace_dir,
    parse_trace_flat_txt,
    parse_trace_ndjson,
)


class TestCseNodesReverseEngineered(unittest.TestCase):
    def test_insert_after_head_and_recursive_list_move_up_before(self):
        """Verify Bucket-0 insert-after-head order and recursive child hoisting
        matching libGLES_mali.so 0x1d61950 + 0x1da58e0 + 0x1d9dae0."""
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p11.ptr32\n"
            "    %1 = BITCAST.i32 %0\n"
            "    %2 = CONST.i32 4 (0x4)\n"
            "    %3 = CONST.i32 32 (0x20)\n"
            "    %4 = IMUL.i32 %1, %3\n"
            "    %5 = CONST.i32 8 (0x8)\n"
            "    %6 = IADD.i32 %4, %5\n"
            "    %7 = CONST.i32 62 (0x3e)\n"
            "    %8 = LD_BUF_BASE.p7.ptr64 %2, %6, %7\n"
            "    %9 = LD_BUF.i32 %8\n"
            "    %10 = CONST.i32 4 (0x4)\n"
            "    %11 = CONST.i32 32 (0x20)\n"
            "    %12 = IMUL.i32 %1, %11\n"
            "    %13 = CONST.i32 8 (0x8)\n"
            "    %14 = IADD.i32 %12, %13\n"
            "    %15 = CONST.i32 62 (0x3e)\n"
            "    %16 = LD_BUF_BASE.p7.ptr64 %10, %14, %15\n"
            "    %17 = LD_BUF.i32 %16\n"
            "    %18 = IADD.i32 %9, %17\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="compute")
        changed = p_cse_nodes(mod, cfg)
        self.assertTrue(changed)
        live_ld_base = [n for n in mod.entry.blocks[0].nodes if n.op == "LD_BUF_BASE" and n.st != 2]
        dead_ld_base = [n for n in mod.entry.blocks[0].nodes if n.op == "LD_BUF_BASE" and n.st == 2]
        self.assertEqual(len(live_ld_base), 1)
        self.assertEqual(len(dead_ld_base), 1)
        # Verify topological validity: every live consumer appears after all its operands.
        pos = {n.uid: i for i, n in enumerate(mod.entry.blocks[0].nodes)}
        for n in mod.entry.blocks[0].nodes:
            if n.st == 2:
                continue
            for a in n.args:
                self.assertLess(pos[a], pos[n.uid], f"Operand {a} appears after consumer {n.uid}")

    def test_phase1_ld_var_clone_and_bucket8_revival(self):
        """Phase 1 clones LD_VAR into entry_bb; Phase 2 Bucket 8 revives the first
        LD_VAR (head) and tombstones its clone while keeping the 2nd LD_VAR's clone."""
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p1.ptr32\n"
            "    %1 = SYMBOL.p1.ptr32\n"
            "    %2 = CONST.i32 80 (0x50)\n"
            "    %3 = LD_VAR.v4f32 %0, %2\n"
            "    %4 = CONST.i32 80 (0x50)\n"
            "    %5 = LD_VAR.v4f32 %1, %4\n"
            "    %6 = FADD.v4f32 %3, %5\n"
        )
        mod = parse_oracle_lir_dump(dump)
        p_cse_nodes(mod, CompilerConfig(language="spirv", stage="fragment"))
        nodes = mod.entry.blocks[0].nodes
        ld_vars = [n for n in nodes if n.op == "LD_VAR"]
        # 4 LD_VAR nodes total: original 2 + Phase-1 cloned 2; exactly 2 live and 2 [st=2].
        self.assertEqual(len(ld_vars), 4)
        self.assertEqual([n.st for n in ld_vars], [0, 2, 2, 0])
        # First LD_VAR revived, second LD_VAR replaced by its hoisted clone.
        fadd = [n for n in nodes if n.op == "FADD"][0]
        self.assertEqual(fadd.args[0], ld_vars[0].uid)
        self.assertEqual(fadd.args[1], ld_vars[3].uid)

    def test_opaque_payload_ops_not_falsely_merged(self):
        """Ops with hidden payloads omitted from text LIR (op_188 deriv, FCMP, ICMP,
        EXTRACT_0, op_85) must not be CSE-merged."""
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = op_85.f32\n"
            "    %1 = op_85.f32\n"
            "    %2 = op_188.f32 %0\n"
            "    %3 = op_188.f32 %0\n"
            "    %4 = FCMP.b32 %2, %3\n"
            "    %5 = FCMP.b32 %2, %3\n"
            "    %6 = AND.b32 %4, %5\n"
        )
        mod = parse_oracle_lir_dump(dump)
        p_cse_nodes(mod, CompilerConfig(language="spirv", stage="fragment"))
        live = [n for n in mod.entry.blocks[0].nodes if n.st != 2]
        self.assertEqual(sum(1 for n in live if n.op == "op_85"), 2)
        self.assertEqual(sum(1 for n in live if n.op == "op_188"), 2)
        self.assertEqual(sum(1 for n in live if n.op == "FCMP"), 2)

    def test_commutative_cse_and_phi_cse(self):
        dump = (
            "  bb.0 (id=5, succs=[bb.1]):\n"
            "    %0 = LD_GLOBAL_ID.v3i32\n"
            "    %1 = EXTRACT_0.i32 %0\n"
            "    %2 = CONST.i32 7 (0x7)\n"
            "    %3 = IADD.i32 %1, %2\n"
            "    %4 = IADD.i32 %2, %1\n"
            "    %5 = IMUL.i32 %3, %4\n"
            "  bb.1 (id=6):\n"
            "    %6 = PHI.i32 %5\n"
            "    %7 = PHI.i32 %5\n"
            "    %8 = IADD.i32 %6, %7\n"
        )
        mod = parse_oracle_lir_dump(dump)
        changed = p_cse_nodes(mod, CompilerConfig(language="spirv", stage="compute"))
        self.assertTrue(changed)
        live_adds = [n for n in mod.entry.blocks[0].nodes if n.op == "IADD" and n.st != 2]
        self.assertEqual(len(live_adds), 1)
        live_phis = [n for n in mod.entry.blocks[1].nodes if n.op == "PHI" and n.st != 2]
        self.assertEqual(len(live_phis), 1)


class TestTraceShapeAnalyzer(unittest.TestCase):
    def test_canonicalize_symbol(self):
        self.assertEqual(canonicalize_symbol("cse_nodes.llvm.17857683460233301778"), "cse_nodes")
        self.assertEqual(canonicalize_symbol("cmpbep_build_node [folded +21]"), "cmpbep_build_node")

    def test_parse_ndjson_and_match_known_and_unknown_passes(self):
        records = [
            {"kind": "pass", "pass_seq": 1, "layer": "SPIR2LIR", "name": "SPIR2LIR::unimplemented_dummy_pass", "status": "RAN", "dur_us": 100.0},
            {"kind": "func", "pass_seq": 1, "depth": 1, "layer": "SPIR2LIR", "rva": "0x1c9ecb0", "name": "spirv_compile_shader", "calls": 1, "incl_us": 90.0, "excl_us": 10.0},
            {"kind": "pass", "pass_seq": 42, "layer": "CMPBE-LIR", "name": "cse_nodes", "status": "STOPPED", "dur_us": 200.0, "bbs_before": 1, "bbs_after": 1, "insts_before": 51, "insts_after": 51},
            {"kind": "func", "pass_seq": 42, "depth": 1, "layer": "CMPBE-LIR", "rva": "0x1d604d0", "name": "cse_nodes.llvm.17857683460233301778", "calls": 1, "incl_us": 150.0, "excl_us": 50.0},
            {"kind": "func", "pass_seq": 42, "depth": 2, "layer": "CMPBE-LIR", "rva": "0x1d61950", "name": "add_address_expression_rec", "calls": 3, "incl_us": 10.0, "excl_us": 2.0},
            {"kind": "func", "pass_seq": 42, "depth": 2, "layer": "CMPBE-LIR", "rva": "0x1d9dae0", "name": "list_move_up_before", "calls": 8, "incl_us": 5.0, "excl_us": 5.0},
            {"kind": "func", "pass_seq": 42, "depth": 2, "layer": "CMPBE-LIR", "rva": "0x1e19db0", "name": "cutils_uintdict_init", "calls": 6, "incl_us": 1.0, "excl_us": 1.0},
        ]
        with tempfile.TemporaryDirectory() as td:
            ndjson_path = os.path.join(td, "timeline_flat.ndjson")
            with open(ndjson_path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            entries = load_trace_dir(td)
            self.assertEqual(len(entries), 2)
            matches = analyze_trace(entries)
            self.assertEqual(matches[0].status, "UNIMPLEMENTED")
            self.assertEqual(matches[0].pass_name, "SPIR2LIR::unimplemented_dummy_pass")
            self.assertEqual(matches[1].status, "MATCHED")
            self.assertEqual(matches[1].pass_name, "cse_nodes")
            self.assertEqual(len(matches[1].unmodeled_helpers), 0)
            self.assertEqual(len(matches[1].plumbing_helpers), 1)
            report = format_trace_shape_report(matches, verbose=True)
            self.assertIn("[UNIMPLEMENTED]", report)
            self.assertIn("[MATCHED      ]", report)
            self.assertIn("spirv_compile_shader [0x1c9ecb0]", report)
            self.assertIn("add_address_expression_rec", report)

    def test_parse_flat_txt_format(self):
        sample = (
            "# mali-trace Flat Timeline | shader=cs_fadd.spv\n"
            "----------------------------------------------\n"
            "#42    CMPBE-LIR    cse_nodes   1   339.6   86.6  BB=1->1 N=51->51\n"
            "  ├─   [subpass]      cse_nodes.llvm.17857683460233301778   1   224.5   173.2\n"
            "  │    ├─                  add_address_expression_rec   3   7.4   0.6\n"
            "  │    └─                  unknown_custom_helper   2   1.1   1.1\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "timeline_flat.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write(sample)
            entries = parse_trace_flat_txt(p)
            self.assertEqual(len(entries), 1)
            matches = analyze_trace(entries)
            self.assertEqual(matches[0].status, "PARTIAL")
            self.assertEqual(matches[0].unmodeled_helpers[0][0], "unknown_custom_helper")


if __name__ == "__main__":
    unittest.main()
