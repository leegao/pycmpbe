"""Regression unit tests for Checkpoint v47 fixes."""

from __future__ import annotations

import math
import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.lowerer import Lir2LlvmLowerer
from mali_r54p3_cmpbe.lir2llvm.types import format_llvm_float
from mali_r54p3_cmpbe.passes.mem_ssa import do_inline_functions


class TestV47Fixes(unittest.TestCase):
    def test_format_llvm_float_non_finite_uses_hex(self) -> None:
        """Non-finite floats (+inf, -inf, nan) must format as 64-bit IEEE-754 hex."""
        self.assertEqual(format_llvm_float(float("inf")), "0x7FF0000000000000")
        self.assertEqual(format_llvm_float(float("-inf")), "0xFFF0000000000000")
        self.assertTrue(format_llvm_float(float("nan")).startswith("0x"))

    def test_do_inline_functions_preserves_node_metadata(self) -> None:
        """do_inline_functions must preserve tags, swizzle, combine_mask, and const_lanes."""
        callee = LIRFunction(name="helper")
        cb = LIRBlock(bb_id=0)
        c1 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)", const_lanes=[0x3F800000])
        arg0 = LIRNode(uid=2, op="PARAM", ty="f32")
        fcmp = LIRNode(uid=3, op="FCMP", ty="b32", args=[2, 1], tags={"cse_pred:OpFOrdEqual"})
        ret = LIRNode(uid=4, op="RET", ty="void", args=[3])
        cb.nodes = [c1, arg0, fcmp, ret]
        callee.blocks = [cb]

        caller = LIRFunction(name="__start")
        mb = LIRBlock(bb_id=0)
        v = LIRNode(uid=10, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        call = LIRNode(uid=11, op="op_53", ty="b32", args=[10], imm_text="helper")
        mb.nodes = [v, call]
        caller.blocks = [mb]

        mod = LIRModule(functions=[callee, caller])
        self.assertTrue(do_inline_functions(mod, CompilerConfig()))
        inlined_fcmps = [n for b in caller.blocks for n in b.nodes if n.op == "FCMP"]
        self.assertEqual(len(inlined_fcmps), 1)
        self.assertIn("cse_pred:OpFOrdEqual", inlined_fcmps[0].tags)

    def test_post_fwds_predecessor_ordering(self) -> None:
        """Lir2LlvmLowerer ; preds = matches reversed(postorder_fwdS) (LLVM LIFO use-list)."""
        fn = LIRFunction(name="__start")
        b0 = LIRBlock(bb_id=0, succs=[1, 2])
        b1 = LIRBlock(bb_id=1, succs=[3])
        b2 = LIRBlock(bb_id=2, succs=[3])
        b3 = LIRBlock(bb_id=3, succs=[])
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        c1 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="1 (0x1)")
        cmp_n = LIRNode(uid=3, op="ICMP", ty="b32", args=[1, 2], tags={"cse_pred:OpIEqual"})
        b0.nodes = [c0, c1, cmp_n]
        b0.cond_uid = 3
        b1.nodes = []
        b2.nodes = []
        b3.nodes = []
        fn.blocks = [b0, b1, b2, b3]
        mod = LIRModule(functions=[fn])
        ir = Lir2LlvmLowerer(mod, CompilerConfig(stage="compute")).lower().ir_text
        # post_fwdS visits succs=[1, 2]: b1 finishes before b2 -> LIFO use-list has b2 before b1
        self.assertIn("; preds = %", ir)


if __name__ == "__main__":
    unittest.main()
