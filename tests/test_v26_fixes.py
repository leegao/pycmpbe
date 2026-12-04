"""Checkpoint v26 regression and unit tests.

Covers:
  - ifconv_loops: build_loop_tree (0x1d9b020), set_depth_and_loop_rec (0x1d9c6c0),
    get_inner_loops_from_tree (0x1d9bff0), create_identity_swizzle (0x1da32e0),
    find_pred_fcmp (0x1d81e20)
  - variants_meta: cmpbep_look_through_broadcast (0x1da6ef0),
    cmpbe_get_tpge_from_address_expr (0x1d9d620), can_reduce_load_or_tex_precision (0x1d6bf50)
  - conditional_select_impl: CdepTracker (0x1d5f320..0x1d5ff70) and swizzle_scalar_to_vec (0x1da3cd0)
  - algebraic.constant_fold_function: boolean-only constant-0 branch folding and
    non-tail 2-successor boolean branch-condition preservation
  - lir2llvm.lowerer: scalar-bool -> vector-bool splat zeroinitializer emission
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes.algebraic import constant_fold_function
from mali_r54p3_cmpbe.passes.conditional_select_impl import CdepTracker, swizzle_scalar_to_vec
from mali_r54p3_cmpbe.passes.ifconv_loops import (
    build_loop_tree,
    create_identity_swizzle,
    find_pred_fcmp,
    get_inner_loops_from_tree,
)
from mali_r54p3_cmpbe.passes.variants_meta import (
    can_reduce_load_or_tex_precision,
    cmpbe_get_tpge_from_address_expr,
    cmpbep_look_through_broadcast,
)


class TestV26Fixes(unittest.TestCase):
    def test_build_loop_tree_and_inner_loops(self) -> None:
        # CFG: 0 -> 1 -> 2 -> 1 (inner loop), 2 -> 3 (exit)
        bb0 = LIRBlock(bb_id=0, succs=[1], nodes=[])
        bb1 = LIRBlock(bb_id=1, succs=[2], nodes=[])
        bb2 = LIRBlock(bb_id=2, succs=[1, 3], nodes=[])
        bb3 = LIRBlock(bb_id=3, succs=[], nodes=[])
        fn = LIRFunction(name="main", blocks=[bb3, bb2, bb1, bb0])
        root, bb_to_loop = build_loop_tree(fn)
        inner = get_inner_loops_from_tree(root)
        self.assertEqual(len(inner), 1)
        self.assertEqual(inner[0].header, 1)
        self.assertEqual(inner[0].blocks, {1, 2})
        self.assertEqual(inner[0].depth, 1)
        self.assertIn(1, bb_to_loop)
        self.assertIn(2, bb_to_loop)
        self.assertNotIn(0, bb_to_loop)

    def test_find_pred_fcmp_and_identity_swizzle(self) -> None:
        self.assertEqual(create_identity_swizzle(4), [0, 1, 2, 3])
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)"),
                LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
                LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2]),
                LIRNode(uid=4, op="FCMP", ty="b32", args=[2, 2]),
                LIRNode(uid=5, op="op_166", ty="b32", args=[3, 4, 4]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        hit = find_pred_fcmp(fn.node_map(), 5, 1)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.uid, 3)

    def test_noperspective_helpers_and_precision_check(self) -> None:
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32"),
                LIRNode(uid=2, op="IADD", ty="p1.ptr32", args=[1]),
                LIRNode(uid=3, op="op_101", ty="p1.ptr32", args=[2]),
                LIRNode(uid=4, op="LD_VAR", ty="v4f32", args=[3]),
            ],
        )
        fn = LIRFunction(name="main", blocks=[bb])
        nmap = fn.node_map()
        self.assertEqual(cmpbep_look_through_broadcast(nmap, 3), 2)
        sym = cmpbe_get_tpge_from_address_expr(nmap, 3)
        self.assertIsNotNone(sym)
        self.assertEqual(sym.uid, 1)
        self.assertTrue(can_reduce_load_or_tex_precision(bb.nodes[3]))

    def test_cdep_tracker_and_swizzle_scalar_to_vec(self) -> None:
        fn = LIRFunction(name="main", blocks=[LIRBlock(bb_id=0, succs=[], nodes=[])])
        st = LIRNode(uid=1, op="ST_BUF", ty="f32", args=[])
        ld = LIRNode(uid=2, op="LD_BUF", ty="f32", args=[])
        tracker = CdepTracker()
        tracker.add(st)
        self.assertTrue(tracker.check_cdep_preds_for_dependencies(ld))
        swz = swizzle_scalar_to_vec(fn, 10, "v4b32")
        self.assertEqual(swz.op, "EXTRACT_0")
        self.assertEqual(swz.swizzle, [0, 0, 0, 0])
        self.assertIn("splat", swz.tags)

    def test_constant_fold_preserves_midblock_bool_and_ignores_i32_zero(self) -> None:
        bb0 = LIRBlock(
            bb_id=0,
            succs=[1, 2],
            nodes=[
                LIRNode(uid=1, op="CONST", ty="b32", imm_text="4294967295 (0xffffffff)"),
                LIRNode(uid=2, op="AND", ty="b32", args=[1, 1]),
                LIRNode(uid=3, op="CONST", ty="i32", imm_text="0 (0x0)"),
            ],
        )
        bb1 = LIRBlock(bb_id=1, succs=[], nodes=[LIRNode(uid=4, op="IADD", ty="i32", args=[3, 3])])
        bb2 = LIRBlock(bb_id=2, succs=[], nodes=[])
        fn = LIRFunction(name="main", blocks=[bb2, bb1, bb0])
        constant_fold_function(fn)
        # bb0 must NOT fold away bb2 just because bb0.nodes[-1] is CONST.i32 0
        self.assertEqual(bb0.succs, [1, 2])
        # Mid-block 0-use AND.b32 branch condition must NOT be deleted
        self.assertIn(2, [n.uid for n in bb0.nodes])

    def test_lir2llvm_scalar_bool_to_vec_bool_splat_zeroinitializer(self) -> None:
        bb = LIRBlock(
            bb_id=0,
            succs=[],
            nodes=[
                LIRNode(uid=1, op="CONST", ty="i32", imm_text="1 (0x1)"),
                LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)"),
                LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2]),
                LIRNode(uid=4, op="EXTRACT_0", ty="v4b32", args=[3]),
            ],
        )
        mod = LIRModule(functions=[LIRFunction(name="main", blocks=[bb])])
        cfg = CompilerConfig(stage="vertex")
        ir = Lir2LlvmLowerer(mod, cfg).lower().ir_text
        self.assertIn("shufflevector <1 x i1>", ir)
        self.assertIn("<4 x i32> zeroinitializer", ir)


if __name__ == "__main__":
    unittest.main()
