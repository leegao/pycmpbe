"""Checkpoint v7 regression tests: multi-block cse_nodes, simplify/constant_fold fixes,
oracle CONST masking, SPIR-V metadata annotation, trace_shape robustness, and audit tool.
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.cli import StageComparison, WaterfallReport, mask_oracle_const_padding
from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer, annotate_lir_from_spirv
from mali_r54p3_cmpbe.passes import p_constant_fold_blocks, p_cse_nodes, p_simplify_nodes
from mali_r54p3_cmpbe.spirv.parser import parse_spirv_file
from mali_r54p3_cmpbe.verify.audit import (
    GOLDEN_SHADERS,
    AuditEntry,
    AuditResult,
    collect_shaders,
    render_audit_markdown,
)
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES, run_tracing_oracle


class TestV7LirAndLoweringFixes(unittest.TestCase):
    def test_mask_oracle_const_padding(self):
        raw = (
            "    %13 = CONST.b16 34360393728 (0x8000a0000)\n"
            "    %36 = CONST.i32 4294967312 (0x100000010)\n"
            "    %99 = CONST.i64 4294967312 (0x100000010)\n"
        )
        masked = mask_oracle_const_padding(raw)
        self.assertIn("%13 = CONST.b16 0 (0x0)", masked)
        self.assertIn("%36 = CONST.i32 16 (0x10)", masked)
        # 64-bit constants must NOT be truncated
        self.assertIn("%99 = CONST.i64 4294967312 (0x100000010)", masked)

    def test_simplify_nodes_nested_extract0_identity_fold(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = op_85.f32\n"
            "    %1 = EXTRACT_0.v2f32 %0\n"
            "    %2 = EXTRACT_0.f32 %1\n"
            "    %3 = FADD.f32 %2, %0\n"
        )
        mod = parse_oracle_lir_dump(dump)
        changed = p_simplify_nodes(mod, CompilerConfig(language="spirv", stage="compute"))
        self.assertTrue(changed)
        ops = [n.op for n in mod.entry.blocks[0].nodes]
        self.assertEqual(ops, ["op_85", "FADD"])

    def test_constant_fold_blocks_preserves_new_st2_tombstones(self):
        dump = (
            "  bb.0 (id=7, succs=[bb.2, bb.1]):\n"
            "    %0 = UNDEF.v4f32\n"
            "    %1 = op_85.v4f32\n"
            "    %2 = CONST.b16 0 (0x0)\n"
            "  bb.1 (id=5, succs=[bb.2]):\n"
            "    %3 = CONST.b16 65535 (0xffff) [st=2]\n"
            "  bb.2 (id=3):\n"
            "    %4 = PHI.v4f32 %0, %1\n"
            "    %5 = FADD.v4f32 %4, %1\n"
        )
        mod = parse_oracle_lir_dump(dump)
        changed = p_constant_fold_blocks(mod, CompilerConfig(language="spirv", stage="fragment"))
        self.assertTrue(changed)
        # Newly-tombstoned UNDEF, CONST.b16, and PHI must stay [st=2] until the next pass.
        st2_ops = sorted(n.op for b in mod.entry.blocks for n in b.nodes if n.st == 2)
        self.assertEqual(st2_ops, ["CONST", "PHI", "UNDEF"])

    def test_cse_nodes_multiblock_p9_idom_and_sub_neg(self):
        dump = (
            "  bb.0 (id=1, succs=[bb.1]):\n"
            "    %0 = SYMBOL.p9.ptr64\n"
            "    %1 = LD_BUF.i32 %0\n"
            "    %2 = LD_GLOBAL_ID.v3i32\n"
            "    %3 = EXTRACT_0.i32 %2\n"
            "    %4 = ISUB.i32 %1, %3\n"
            "    %5 = ISUB.i32 %3, %1\n"
            "    %6 = IADD.i32 %4, %5\n"
            "  bb.1 (id=2):\n"
            "    %7 = LD_BUF.i32 %0\n"
            "    %8 = IADD.i32 %6, %7\n"
        )
        mod = parse_oracle_lir_dump(dump)
        changed = p_cse_nodes(mod, CompilerConfig(language="spirv", stage="compute"))
        self.assertTrue(changed)
        # bb.1's duplicate p9 LD_BUF should be replaced by bb.0's %1
        bb1_ld = [n for n in mod.entry.blocks[1].nodes if n.op == "LD_BUF"]
        self.assertEqual(bb1_ld[0].st, 2)
        # bb.0's negated subtraction should introduce op_8 (NEG)
        self.assertTrue(any(n.op == "op_8" for n in mod.entry.blocks[0].nodes))

    def test_annotate_lir_from_spirv_fcmp_and_workgroup(self):
        spv = parse_spirv_file("shaders/synthesized/cs_fcmp_and.spv")
        mod = parse_oracle_lir_dump("  bb.0 (id=1):\n    %0 = CONST.f32 0 (0x0)\n")
        annotate_lir_from_spirv(mod, spv)
        self.assertEqual(mod.metadata.get("fcmp_preds"), ["olt", "oeq"])

        spv_bar = parse_spirv_file("shaders/synthesized/cs_barrier.spv")
        mod_bar = parse_oracle_lir_dump("  bb.0 (id=1):\n    %0 = SYMBOL.p6.ptr64\n")
        annotate_lir_from_spirv(mod_bar, spv_bar)
        self.assertEqual(mod_bar.metadata.get("workgroup_var"), ("@_43", 128))


class TestV7TraceShapeAndAuditTool(unittest.TestCase):
    def test_known_pass_shapes_expanded(self):
        for pname in ("cse_nodes", "simplify_nodes", "conditional_select", "constant_fold_blocks", "normalize_before_llvm"):
            self.assertIn(pname, KNOWN_PASS_SHAPES)
            self.assertGreaterEqual(len(KNOWN_PASS_SHAPES[pname].expected_helpers), 4)

    def test_run_tracing_oracle_missing_binary_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            run_tracing_oracle("shaders/synthesized/cs_fadd.spv", tracing_oracle_bin="/nonexistent/oracle")

    def test_audit_golden_mode_and_markdown_omits_exact_shaders(self):
        golden = collect_shaders("golden")
        self.assertGreaterEqual(len(golden), 20)
        self.assertLessEqual(len(golden), len(GOLDEN_SHADERS))

        exact_rep = WaterfallReport(
            shader="exact.spv",
            stage="compute",
            comparisons=[StageComparison("LIR #21: cse_nodes (occ=1)", "cse_nodes", 1, "LIR", True, "a", "a")],
            first_divergence=None,
        )
        diff_comp = StageComparison("LIR2LLVM: DummyModulePass", "DummyModulePass", 1, "LLVM-IR", False, "x", "y")
        diff_rep = WaterfallReport(
            shader="diverging.spv",
            stage="compute",
            comparisons=[
                StageComparison("LIR #21: cse_nodes (occ=1)", "cse_nodes", 1, "LIR", True, "a", "a"),
                diff_comp,
            ],
            first_divergence=diff_comp,
        )
        res = AuditResult(
            mode="golden",
            elapsed_sec=1.2,
            entries=[
                AuditEntry("synthesized/", "p/exact.spv", "exact.spv", report=exact_rep),
                AuditEntry("synthesized/", "p/diverging.spv", "diverging.spv", report=diff_rep),
            ],
        )
        md = render_audit_markdown(res)
        self.assertIn("1/2 (50.0%)", md)
        self.assertIn("2/2 (100.0%)", md)
        self.assertIn("diverging.spv", md)
        self.assertNotIn("### `synthesized/exact.spv`", md)


if __name__ == "__main__":
    unittest.main()
