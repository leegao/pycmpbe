"""Regression tests for Checkpoint v236 fixes (cse_nodes & DummyModulePass)."""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes.cse_dce import _cse_function


def _make_single_block_fn(nodes: list[LIRNode]) -> LIRFunction:
    bb = LIRBlock(bb_id=0, nodes=nodes)
    fn = LIRFunction(name="main", blocks=[bb])
    fn._next_uid = max((n.uid for n in nodes), default=0) + 1
    return fn


def _lower_ir(mod: LIRModule, stage: str = "fragment") -> str:
    return Lir2LlvmLowerer(mod, CompilerConfig(stage=stage)).lower().ir_text


class TestV236Fixes(unittest.TestCase):
    def test_cse_op66_distinct_combine_masks_not_merged(self) -> None:
        """node_cse_equal (0x1d9ecc4) compares +0x90..+0xa8 payload including op_66 combine_mask."""
        n_a = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="0 (0x0)")
        n_b = LIRNode(uid=2, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        c1 = LIRNode(uid=3, op="op_66", ty="v4f32", args=[1, 2], combine_mask=[0, 1, 1, 1])
        c2 = LIRNode(uid=4, op="op_66", ty="v4f32", args=[1, 2], combine_mask=[0, 0, 0, 1])
        s = LIRNode(uid=5, op="FADD", ty="v4f32", args=[3, 4])
        fn = _make_single_block_fn([n_a, n_b, c1, c2, s])
        _cse_function(fn)
        self.assertEqual(c1.st, 0)
        self.assertEqual(c2.st, 0)
        self.assertEqual(s.args, [3, 4])

    def test_cse_op66_identical_combine_masks_merged(self) -> None:
        """Identical op_66 combine_mask nodes in the same block are still CSE'd."""
        n_a = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="0 (0x0)")
        n_b = LIRNode(uid=2, op="CONST", ty="v4f32", imm_text="1 (0x3f800000)")
        c1 = LIRNode(uid=3, op="op_66", ty="v4f32", args=[1, 2], combine_mask=[0, 1, 1, 1])
        c2 = LIRNode(uid=4, op="op_66", ty="v4f32", args=[1, 2], combine_mask=[0, 1, 1, 1])
        s = LIRNode(uid=5, op="FADD", ty="v4f32", args=[3, 4])
        fn = _make_single_block_fn([n_a, n_b, c1, c2, s])
        _cse_function(fn)
        self.assertEqual(c2.st, 2)
        self.assertEqual(s.args, [3, 3])

    def test_cse_extract0_identical_swizzle_still_merged(self) -> None:
        """Ensuring op_66 elif does not break EXTRACT_0 swizzle matching."""
        v = LIRNode(uid=1, op="SYMBOL", ty="v4f32")
        e1 = LIRNode(uid=2, op="EXTRACT_0", ty="v2f32", args=[1], swizzle=[0, 1])
        e2 = LIRNode(uid=3, op="EXTRACT_0", ty="v2f32", args=[1], swizzle=[0, 1])
        s = LIRNode(uid=4, op="FADD", ty="v2f32", args=[2, 3])
        fn = _make_single_block_fn([v, e1, e2, s])
        _cse_function(fn)
        self.assertEqual(e2.st, 2)
        self.assertEqual(s.args, [2, 2])

    def test_op66_3arg_const_reserves_unknown_lane(self) -> None:
        """3-arg op_66(CONST, EXTRACT_0(lane2), unknown) leaves lane 3 undef in step 1 and fills it in step 2."""
        c0 = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="0 (0x0)")
        sc = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        e2 = LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2], swizzle=[-1, -1, 0, -1])
        v3 = LIRNode(uid=4, op="CONST", ty="v4f32", imm_text="2 (0x40000000)")
        comb = LIRNode(uid=5, op="op_66", ty="v4f32", args=[1, 3, 4])
        fn = _make_single_block_fn([c0, sc, e2, v3, comb])
        mod = LIRModule(functions=[fn])
        ll = _lower_ir(mod, stage="vertex")
        self.assertIn("<i32 0, i32 1, i32 6, i32 undef>", ll)
        self.assertIn("<i32 0, i32 1, i32 2, i32 7>", ll)

    def test_fmod_floor_and_fneg_fmf(self) -> None:
        """Lowered OpFMod (FADD(x, op_8(op_5(y, op_158(q))))) emits floor without FMF and fneg with arith FMF."""
        x = LIRNode(uid=1, op="CONST", ty="f32", imm_text="3 (0x40400000)")
        y = LIRNode(uid=2, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        q = LIRNode(uid=3, op="op_5", ty="f32", args=[1, 2])
        fl = LIRNode(uid=4, op="op_158", ty="f32", args=[3])
        p = LIRNode(uid=5, op="op_5", ty="f32", args=[2, 4])
        ng = LIRNode(uid=6, op="op_8", ty="f32", args=[5], tags={"no_fmf"})
        add = LIRNode(uid=7, op="FADD", ty="f32", args=[1, 6])
        fn = _make_single_block_fn([x, y, q, fl, p, ng, add])
        mod = LIRModule(functions=[fn], metadata={"has_no_contraction": True})
        ll = _lower_ir(mod, stage="fragment")
        self.assertIn("= call float @llvm.floor.f32(", ll)
        self.assertIn("= fneg nsz malinnan float ", ll)

    def test_multi_op85_builtin_frag_w_all_center(self) -> None:
        """All op_85 nodes tagged builtin:frag_w under has_no_contraction emit ld.var.sys.center.f32."""
        n1 = LIRNode(uid=1, op="op_85", ty="f32", tags={"builtin:frag_w"})
        n2 = LIRNode(uid=2, op="op_85", ty="f32", tags={"builtin:frag_w"})
        fn = _make_single_block_fn([n1, n2])
        mod = LIRModule(functions=[fn], metadata={"has_no_contraction": True})
        ll = _lower_ir(mod, stage="fragment")
        self.assertEqual(ll.count("call float @llvm.bifrost.ld.var.sys.center.f32(i64 65536)"), 2)
        self.assertNotIn("get.sample.centroid.id", ll)

    def test_dynamic_alloca_uses_private_array_bytes(self) -> None:
        """Dynamically indexed op_196.p5.ptr64 uses private_array_bytes metadata for alloca size."""
        a = LIRNode(uid=1, op="op_196", ty="p5.ptr64")
        idx = LIRNode(uid=2, op="SYMBOL", ty="i64")
        stride = LIRNode(uid=3, op="CONST", ty="i64", imm_text="4 (0x4)")
        dyn = LIRNode(uid=4, op="IMUL", ty="i64", args=[2, 3])
        ptr = LIRNode(uid=5, op="IADD", ty="p5.ptr64", args=[1, 4])
        ld = LIRNode(uid=6, op="LD_BUF", ty="i32", args=[5])
        fn = _make_single_block_fn([a, idx, stride, dyn, ptr, ld])
        mod = LIRModule(functions=[fn], metadata={"private_array_bytes": [80]})
        ll = _lower_ir(mod, stage="fragment")
        self.assertIn("alloca [80 x i8], align 16", ll)
        self.assertIn("bitcast [80 x i8]*", ll)


if __name__ == "__main__":
    unittest.main()
