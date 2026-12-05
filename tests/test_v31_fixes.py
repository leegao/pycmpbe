"""Regression tests for Checkpoint v31 fixes.

Covers:
1. Per-BB 1:1 SPIR-V OpLabel <-> legalize_cfg BB payload recovery in
   `annotate_lir_from_spirv` (ICMP/FCMP predicates including `OpFOrdNotEqual`
   two-half expansion, plus scalar `OpCompositeExtract` lane swizzles).
2. `p_cse_nodes` (`node_cse_equal` 0x1d9eaa0) CSEing identical-predicate
   `ICMP`/`FCMP` nodes while preserving distinct-predicate comparisons
   (including the two halves of `OpFOrdNotEqual`).
3. `transform_vector_combine_upstream` (`0x1d71710` + `0x1d7d500` + `0x1d9dae0`)
   eliding identity `EXTRACT_0.v4f32(op_191.v4f32)` once scalar extracts carry
   their SPIR-V lane indices.
4. `transform_vector_combine_upstream` reverse-arg `list_move_up_before`
   placement when `n` has a same-BB non-PHI consumer vs forward creation order
   when `n` has only cross-BB PHI consumers.
"""
from __future__ import annotations

import types
import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import annotate_lir_from_spirv
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes
from mali_r54p3_cmpbe.passes.vector_combine_impl import transform_vector_combine_upstream
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


def _op(val):
    return types.SimpleNamespace(value=val, extra_operands=[])


def _ins(opname: str, result_id=None, operands=None):
    return types.SimpleNamespace(
        opname=opname,
        result_id=result_id,
        operands=[_op(v) for v in (operands or [])],
    )


class TestV31Fixes(unittest.TestCase):
    def test_per_bb_icmp_fcmp_predicate_tagging_and_cse(self) -> None:
        """Per-BB 1:1 tagging distinguishes FCMP predicates (incl. OpFOrdNotEqual halves) for CSE."""
        # Build a synthetic single-function SPIR-V module with 1 OpLabel containing:
        # - 2 OpFOrdGreaterThan against 0.5 (should CSE)
        # - 1 OpFOrdGreaterThanEqual against 0.5 (must NOT CSE with GreaterThan)
        # - 1 OpFOrdNotEqual (expands to 2 FCMPs with identical operands: must NOT CSE with each other)
        # - 2 OpIEqual against 0 (should CSE)
        spv_mod = types.SimpleNamespace(
            instructions=[
                _ins("OpFunction", 1, [2, 1, 0, 3]),
                _ins("OpLabel", 10, []),
                _ins("OpFOrdGreaterThan", 11, [4, 11, 20, 21]),
                _ins("OpFOrdGreaterThanEqual", 12, [4, 12, 20, 21]),
                _ins("OpFOrdGreaterThan", 13, [4, 13, 20, 21]),
                _ins("OpFOrdNotEqual", 14, [4, 14, 20, 21]),
                _ins("OpIEqual", 15, [4, 15, 30, 31]),
                _ins("OpIEqual", 16, [4, 16, 30, 31]),
                _ins("OpReturn"),
                _ins("OpFunctionEnd"),
            ]
        )
        b_entry = LIRBlock(bb_id=2, succs=[4], nodes=[
            LIRNode(uid=1, op="SYMBOL", ty="p9.ptr32"),
            LIRNode(uid=2, op="CONST", ty="f32", imm_text="0.5 (0x3f000000)"),
            LIRNode(uid=3, op="CONST", ty="i32", imm_text="0 (0x0)"),
            LIRNode(uid=4, op="LD_BUF_BASE", ty="f32", args=[1, 3, 3]),
            LIRNode(uid=5, op="LD_BUF_BASE", ty="i32", args=[1, 3, 3]),
        ])
        b_exit = LIRBlock(bb_id=3, succs=[], nodes=[])
        b_body = LIRBlock(bb_id=4, succs=[3], nodes=[
            LIRNode(uid=10, op="FCMP", ty="b32", args=[4, 2]),  # OpFOrdGreaterThan
            LIRNode(uid=11, op="FCMP", ty="b32", args=[4, 2]),  # OpFOrdGreaterThanEqual
            LIRNode(uid=12, op="FCMP", ty="b32", args=[4, 2]),  # OpFOrdGreaterThan (dup of %10)
            LIRNode(uid=13, op="FCMP", ty="b32", args=[4, 2]),  # OpFOrdNotEqual_0
            LIRNode(uid=14, op="FCMP", ty="b32", args=[4, 2]),  # OpFOrdNotEqual_1
            LIRNode(uid=15, op="ICMP", ty="b32", args=[5, 3]),  # OpIEqual
            LIRNode(uid=16, op="ICMP", ty="b32", args=[5, 3]),  # OpIEqual (dup of %15)
            LIRNode(uid=17, op="op_127", ty="b32", args=[10, 12]),
            LIRNode(uid=18, op="op_127", ty="b32", args=[11, 13]),
            LIRNode(uid=19, op="op_127", ty="b32", args=[14, 15]),
            LIRNode(uid=20, op="op_127", ty="b32", args=[16, 17]),
        ])
        fn = LIRFunction(name="main", blocks=[b_body, b_exit, b_entry])
        mod = LIRModule(functions=[fn])

        annotate_lir_from_spirv(mod, spv_mod)
        nmap = fn.node_map()
        self.assertIn("cse_pred:OpFOrdGreaterThan", nmap[10][1].tags)
        self.assertIn("cse_pred:OpFOrdGreaterThanEqual", nmap[11][1].tags)
        self.assertIn("cse_pred:OpFOrdGreaterThan", nmap[12][1].tags)
        self.assertIn("cse_pred:OpFOrdNotEqual_0", nmap[13][1].tags)
        self.assertIn("cse_pred:OpFOrdNotEqual_1", nmap[14][1].tags)
        self.assertIn("cse_pred:OpIEqual", nmap[15][1].tags)
        self.assertIn("cse_pred:OpIEqual", nmap[16][1].tags)

        p_cse_nodes(mod, CompilerConfig())
        # Exactly one of each duplicate pair ({%10, %12} and {%15, %16}) is CSE'd (st=2)
        # per r54p3 _insert_after_head singly-linked bucket traversal order.
        self.assertEqual((nmap[10][1].st == 2) + (nmap[12][1].st == 2), 1)
        self.assertEqual((nmap[15][1].st == 2) + (nmap[16][1].st == 2), 1)
        # %11 (GreaterThanEqual), %13 (NotEqual_0), %14 (NotEqual_1) must remain live.
        self.assertEqual(nmap[11][1].st, 0)
        self.assertEqual(nmap[13][1].st, 0)
        self.assertEqual(nmap[14][1].st, 0)

    def test_per_bb_scalar_extract_swizzle_elides_identity_tex_combine(self) -> None:
        """Per-BB OpCompositeExtract lane tagging lets op_66 elide EXTRACT_0.v4f32(op_191)."""
        spv_mod = types.SimpleNamespace(
            instructions=[
                _ins("OpTypeFloat", 2, [2, 32]),
                _ins("OpTypeVector", 3, [3, 2, 4]),
                _ins("OpFunction", 1, [2, 1, 0, 4]),
                _ins("OpLabel", 10, []),
                _ins("OpImageSampleImplicitLod", 20, [3, 20, 5, 6]),
                _ins("OpCompositeExtract", 21, [2, 21, 20, 0]),
                _ins("OpCompositeExtract", 22, [2, 22, 20, 1]),
                _ins("OpCompositeExtract", 23, [2, 23, 20, 2]),
                _ins("OpReturn"),
                _ins("OpFunctionEnd"),
            ]
        )
        b_entry = LIRBlock(bb_id=2, succs=[4], nodes=[])
        b_exit = LIRBlock(bb_id=3, succs=[], nodes=[])
        b_body = LIRBlock(bb_id=4, succs=[3], nodes=[
            LIRNode(uid=1, op="op_191", ty="v4f32", args=[]),
            LIRNode(uid=2, op="EXTRACT_0", ty="f32", args=[1]),
            LIRNode(uid=3, op="EXTRACT_0", ty="f32", args=[1]),
            LIRNode(uid=4, op="EXTRACT_0", ty="f32", args=[1]),
            LIRNode(uid=5, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
            LIRNode(uid=6, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[0, -1, -1, -1]),
            LIRNode(uid=7, op="EXTRACT_0", ty="v4f32", args=[3], swizzle=[-1, 0, -1, -1]),
            LIRNode(uid=8, op="EXTRACT_0", ty="v4f32", args=[4], swizzle=[-1, -1, 0, -1]),
            LIRNode(uid=9, op="EXTRACT_0", ty="v4f32", args=[5], swizzle=[-1, -1, -1, 0]),
            LIRNode(uid=10, op="op_66", ty="v4f32", args=[6, 7, 8, 9], combine_mask=[0, 1, 2, 3]),
            LIRNode(uid=11, op="ST_BUF", ty="v4f32", args=[1, 10]),
        ])
        fn = LIRFunction(name="main", blocks=[b_body, b_exit, b_entry])
        mod = LIRModule(functions=[fn])

        annotate_lir_from_spirv(mod, spv_mod)
        nmap = fn.node_map()
        self.assertEqual(nmap[2][1].swizzle, [0])
        self.assertEqual(nmap[3][1].swizzle, [1])
        self.assertEqual(nmap[4][1].swizzle, [2])

        changed = transform_vector_combine_upstream(fn, b_body, nmap[10][1], nmap)
        self.assertTrue(changed)
        # arg[0] must be %1 (op_191.v4f32) directly with NO intermediate EXTRACT_0.v4f32 %1
        self.assertEqual(nmap[10][1].args[0], 1)

    def test_vector_combine_reverse_arg_hoist_before_same_bb_consumer(self) -> None:
        """When op_66 has a same-BB non-PHI consumer, list_move_up_before hoists args in reverse order."""
        b = LIRBlock(bb_id=7, succs=[], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="i32", args=[]),
            LIRNode(uid=2, op="op_48", ty="f32", args=[1]),
            LIRNode(uid=3, op="EXTRACT_0", ty="v3f32", args=[2], swizzle=[-1, -1, 0]),
            LIRNode(uid=4, op="LD_VAR", ty="v4f32", args=[]),
            LIRNode(uid=5, op="EXTRACT_0", ty="v3f32", args=[4], swizzle=[2, -1, -1]),
            LIRNode(uid=6, op="EXTRACT_0", ty="v3f32", args=[4], swizzle=[-1, 3, -1]),
            LIRNode(uid=7, op="op_66", ty="v3f32", args=[5, 6, 3], combine_mask=[0, 1, 2]),
            LIRNode(uid=8, op="op_149", ty="v3b32", args=[7]),
        ])
        fn = LIRFunction(name="main", blocks=[b])
        nmap = fn.node_map()
        changed = transform_vector_combine_upstream(fn, b, nmap[7][1], nmap)
        self.assertTrue(changed)

        # Expected order right before %8 (op_149): [rebuilt op_48, EXTRACT_0(op_48), EXTRACT_0(LD_VAR), op_66]
        ops_before_consumer = [nd.op for nd in b.nodes[2:6]]
        self.assertEqual(ops_before_consumer, ["op_48", "EXTRACT_0", "EXTRACT_0", "op_66"])
        op66 = b.nodes[5]
        # arg[0] of op_66 is EXTRACT_0(LD_VAR) (b.nodes[4]), arg[1] is EXTRACT_0(op_48) (b.nodes[3])
        self.assertEqual(op66.args, [b.nodes[4].uid, b.nodes[3].uid])

    def test_vector_combine_forward_order_without_same_bb_consumer(self) -> None:
        """When op_66 has only cross-BB PHI consumers, newly created children stay in forward order."""
        b0 = LIRBlock(bb_id=6, succs=[3], nodes=[
            LIRNode(uid=1, op="LD_BUF_BASE", ty="f32", args=[]),
            LIRNode(uid=2, op="LD_BUF_BASE", ty="f32", args=[]),
            LIRNode(uid=3, op="EXTRACT_0", ty="v2f32", args=[1], swizzle=[0, -1]),
            LIRNode(uid=4, op="EXTRACT_0", ty="v2f32", args=[2], swizzle=[-1, 0]),
            LIRNode(uid=5, op="UNDEF", ty="v2f32"),
            LIRNode(uid=6, op="op_66", ty="v2f32", args=[3, 5], combine_mask=[0, 1]),
            LIRNode(uid=7, op="op_66", ty="v2f32", args=[4, 6], combine_mask=[1, 0]),
        ])
        b1 = LIRBlock(bb_id=3, succs=[], nodes=[
            LIRNode(uid=8, op="PHI", ty="v2f32", args=[7]),
        ])
        fn = LIRFunction(name="main", blocks=[b0, b1])
        nmap = fn.node_map()
        changed = transform_vector_combine_upstream(fn, b0, nmap[7][1], nmap)
        self.assertTrue(changed)
        op66 = b0.nodes[-1]
        self.assertEqual(op66.op, "op_66")
        # Forward order: child 0 (EXTRACT_0 %1) emitted before child 1 (EXTRACT_0 %2)
        self.assertEqual(op66.args, [b0.nodes[-3].uid, b0.nodes[-2].uid])

    def test_trace_shape_cse_and_simplify_subpasses_registered(self) -> None:
        """Verify trace_shape.py registers node_cse_equal and transform_vector_combine helpers."""
        self.assertIn("node_cse_equal", KNOWN_PASS_SHAPES["cse_nodes"].expected_helpers)
        self.assertIn("cmpbep_node_replace", KNOWN_PASS_SHAPES["simplify_nodes"].expected_helpers)


if __name__ == "__main__":
    unittest.main()
