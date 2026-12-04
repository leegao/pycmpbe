"""Unit tests for Checkpoint v18 shrink_phis, simplify_nodes, and CFG/trace-shape alignment."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.cli import mask_oracle_const_padding
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.algebraic import p_simplify_nodes
from mali_r54p3_cmpbe.passes.cfg_legalize import common_dominator, compute_dominance_information
from mali_r54p3_cmpbe.passes.shrink_phis_impl import p_shrink_phis_upstream
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV18ShrinkPhisFixes(unittest.TestCase):
    def test_mask_oracle_const_padding_masks_f16(self) -> None:
        raw = "    %1367 = CONST.f16 17211341824 (0x401e03c00)\n"
        masked = mask_oracle_const_padding(raw)
        self.assertEqual(masked, "    %1367 = CONST.f16 15360 (0x3c00)\n")

    def test_shrink_phis_head_insertion_and_unwrapped_widen_cleanup(self) -> None:
        # Two chained f32 PHIs fed by exact f16 constants; shrinking the second
        # unwraps the first's op_32.f32 widen and sweeps it cleanly.
        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[
            LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
        ])
        b1 = LIRBlock(bb_id=1, succs=[2], nodes=[
            LIRNode(uid=3, op="PHI", ty="f32", args=[1, 2]),
        ])
        b2 = LIRBlock(bb_id=2, succs=[], nodes=[
            LIRNode(uid=4, op="PHI", ty="f32", args=[1, 3]),
            LIRNode(uid=5, op="op_143", ty="f32", args=[4, 1, 2]),
        ])
        fn = LIRFunction(blocks=[b0, b1, b2])
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(language="spirv", stage="fragment")
        self.assertTrue(p_shrink_phis_upstream(mod, cfg))
        # b1's op_32.f32 widen should have been unwrapped by b2 and swept.
        b1_ops = [n.op for n in b1.nodes]
        self.assertEqual(b1_ops, ["PHI"])
        self.assertEqual(b1.nodes[0].ty, "f16")
        # b2's PHI is shrunk to f16 with a single op_32.f32 widen before op_143.
        self.assertEqual(b2.nodes[0].op, "PHI")
        self.assertEqual(b2.nodes[0].ty, "f16")

    def test_shrink_phis_const_i32_neg1_does_not_conflict_with_f32_phi(self) -> None:
        # Mirrors f990cb4f: CONST.i32 0xffffffff (-1) behind BITCAST.f32 does not
        # constrain in_base to 'i' and allows f32 PHI shrinking.
        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[
            LIRNode(uid=1, op="CONST", ty="i32", imm_text="4294967295 (0xffffffff)"),
            LIRNode(uid=2, op="BITCAST", ty="f32", args=[1]),
            LIRNode(uid=3, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
        ])
        b1 = LIRBlock(bb_id=1, succs=[2], nodes=[])
        b2 = LIRBlock(bb_id=2, succs=[], nodes=[
            LIRNode(uid=4, op="PHI", ty="f32", args=[2, 3]),
            LIRNode(uid=5, op="op_143", ty="f32", args=[4, 3, 3]),
        ])
        fn = LIRFunction(blocks=[b0, b1, b2])
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(language="spirv", stage="vertex")
        self.assertTrue(p_shrink_phis_upstream(mod, cfg))
        self.assertEqual(b2.nodes[0].op, "PHI")
        self.assertEqual(b2.nodes[0].ty, "f16")


class TestV18SimplifyNodesFixes(unittest.TestCase):
    def test_fadd_neg_zero_folds_unconditionally(self) -> None:
        b0 = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="f32"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="-0 (0x80000000)"),
            LIRNode(uid=3, op="FADD", ty="f32", args=[1, 2]),
            LIRNode(uid=4, op="ST_BUF", ty="f32", args=[1, 3]),
        ])
        mod = LIRModule(functions=[LIRFunction(blocks=[b0])])
        cfg = CompilerConfig(language="spirv", stage="fragment", enable_unsafe_math_optimizations=False)
        self.assertTrue(p_simplify_nodes(mod, cfg))
        ops = [n.op for n in b0.nodes]
        self.assertNotIn("FADD", ops)
        self.assertNotIn("CONST", ops)
        self.assertEqual(b0.nodes[-1].args, [1, 1])

    def test_ineg_expand_and_iadd_sub_fold(self) -> None:
        b0 = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="i32"),
            LIRNode(uid=2, op="SYMBOL", ty="i32"),
            LIRNode(uid=3, op="FMUL", ty="i32", args=[2]),
            LIRNode(uid=4, op="IADD", ty="i32", args=[1, 3]),
            LIRNode(uid=5, op="ST_BUF", ty="i32", args=[1, 4]),
        ])
        mod = LIRModule(functions=[LIRFunction(blocks=[b0])])
        cfg = CompilerConfig(language="spirv", stage="fragment")
        self.assertTrue(p_simplify_nodes(mod, cfg))
        ops = [n.op for n in b0.nodes]
        self.assertNotIn("FMUL", ops)
        self.assertNotIn("IADD", ops)
        self.assertIn("op_15", ops)

    def test_transform_clamped_fround_pushes_fmax_inside_op169(self) -> None:
        b0 = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="f32"),
            LIRNode(uid=2, op="op_169", ty="f32", args=[1]),
            LIRNode(uid=3, op="CONST", ty="f32", imm_text="0 (0x0)"),
            LIRNode(uid=4, op="op_145", ty="f32", args=[2, 3]),
            LIRNode(uid=5, op="ST_BUF", ty="f32", args=[1, 4]),
        ])
        mod = LIRModule(functions=[LIRFunction(blocks=[b0])])
        cfg = CompilerConfig(language="spirv", stage="fragment")
        self.assertTrue(p_simplify_nodes(mod, cfg))
        ops = [n.op for n in b0.nodes]
        self.assertEqual(ops, ["SYMBOL", "CONST", "op_145", "op_169", "ST_BUF"])

    def test_constant_fold_fclamp_op144(self) -> None:
        b0 = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="ptr32"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
            LIRNode(uid=3, op="CONST", ty="f32", imm_text="16 (0x41800000)"),
            LIRNode(uid=4, op="CONST", ty="f32", imm_text="1024 (0x44800000)"),
            LIRNode(uid=5, op="op_144", ty="f32", args=[2, 3, 4]),
            LIRNode(uid=6, op="ST_BUF", ty="f32", args=[1, 5]),
        ])
        mod = LIRModule(functions=[LIRFunction(blocks=[b0])])
        cfg = CompilerConfig(language="spirv", stage="vertex")
        self.assertTrue(p_simplify_nodes(mod, cfg))
        self.assertEqual(b0.nodes[1].op, "CONST")
        self.assertEqual(b0.nodes[1].imm_text, "16 (0x41800000)")

    def test_transform_vector_combine_deduplicates_same_source_extract0(self) -> None:
        b0 = LIRBlock(bb_id=0, succs=[], nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="f32"),
            LIRNode(uid=2, op="SYMBOL", ty="f32"),
            LIRNode(uid=3, op="UNDEF", ty="v4f32"),
            LIRNode(uid=4, op="EXTRACT_0", ty="v4f32", args=[1]),
            LIRNode(uid=5, op="op_66", ty="v4f32", args=[4, 3]),
            LIRNode(uid=6, op="EXTRACT_0", ty="v4f32", args=[1]),
            LIRNode(uid=7, op="op_66", ty="v4f32", args=[6, 5]),
            LIRNode(uid=8, op="EXTRACT_0", ty="v4f32", args=[2]),
            LIRNode(uid=9, op="op_66", ty="v4f32", args=[8, 7]),
            LIRNode(uid=10, op="ST_BUF", ty="v4f32", args=[1, 9]),
        ])
        mod = LIRModule(functions=[LIRFunction(blocks=[b0])])
        cfg = CompilerConfig(language="spirv", stage="fragment")
        self.assertTrue(p_simplify_nodes(mod, cfg))
        comb = next(n for n in b0.nodes if n.op == "op_66")
        self.assertEqual(len(comb.args), 2)
        self.assertEqual(sum(1 for n in b0.nodes if n.op == "EXTRACT_0"), 2)


class TestV18CfgAndTraceShapeAlignment(unittest.TestCase):
    def test_common_dominator_diamond(self) -> None:
        b0 = LIRBlock(bb_id=0, succs=[1, 2])
        b1 = LIRBlock(bb_id=1, succs=[3])
        b2 = LIRBlock(bb_id=2, succs=[3])
        b3 = LIRBlock(bb_id=3, succs=[])
        dinfo = compute_dominance_information(LIRFunction(blocks=[b0, b1, b2, b3]))
        self.assertEqual(common_dominator(dinfo, 1, 2), 0)
        self.assertEqual(common_dominator(dinfo, 1, 3), 0)

    def test_known_pass_shapes_registered_for_v18_helpers(self) -> None:
        self.assertIn("cmpbep_common_dominator", KNOWN_PASS_SHAPES["legalize_cfg"].expected_helpers)
        self.assertIn("cmpbep_cfg_fixup_phi_nodes_on_block_split", KNOWN_PASS_SHAPES["split_blocks"].expected_helpers)
        self.assertIn("cmpbep_cdep_tracker_add", KNOWN_PASS_SHAPES["split_blocks"].expected_helpers)
        self.assertIn("can_shrink_phi", KNOWN_PASS_SHAPES["shrink_phis"].expected_helpers)
        self.assertIn("transform_clamped_fround", KNOWN_PASS_SHAPES["simplify_nodes"].expected_helpers)
        self.assertIn("transform_vector_combine", KNOWN_PASS_SHAPES["simplify_nodes"].expected_helpers)


if __name__ == "__main__":
    unittest.main()
