"""Regression tests for Checkpoint v247 fixes.

Covers:
1. MaliIC(1) op-mismatch(call vs select): forward-RPO multi-use
   select(C, bitcast A, bitcast B) folding before simplify_complementary_selects.
2. MaliIC(2) op-mismatch(fpext vs select): chained select(C, ConstFP, fpext(half X))
   narrowing + LLVM 15 getComplexity operand swap on fmul/fadd.
3. MaliIC(1) op-mismatch(sext vs and): icmp eq/ne (select C, xor(sext X, -1), -1), 0,
   llvm.maxnum(fneg X, X) -> llvm.fabs(X), and redundant outer select FMF clearing.
4. MaliIC(1) ssa-id-shift(fmul): complexity-3 RHS operand swap for
   fmul(bitcast(multi-use select), CallInst).
5. DummyModulePass(1) spirv_match: orig_sym_uid preservation across cse_nodes SYMBOL hoisting.
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cse_dce import cse_nodes
from mali_r54p3_cmpbe.pyllvm.native_newpm import run_newpm_cpp


class TestV247Fixes(unittest.TestCase):
    def test_mali_ic_pre_bitcast_select_before_complementary_select(self) -> None:
        """select(C, bitcast A, bitcast B) folds before complementary-select rewrites
        bump a bitcast arm's use count from 1 to >=2."""
        ir = """\
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "bifrost-arm-unknown"

define void @__start(i1 %cond, float %a, float %b, i32* %out1, i32* %out2) {
entry:
  %bc_a = bitcast float %a to i32
  %bc_b = bitcast float %b to i32
  %s1 = select i1 %cond, i32 %bc_a, i32 %bc_b
  %s2 = select i1 %cond, i32 %s1, i32 %bc_b
  store i32 %s1, i32* %out1, align 4
  store i32 %s2, i32* %out2, align 4
  ret void
}
"""
        out = run_newpm_cpp(ir, stop_at="MaliIC", stop_occ=1)
        self.assertIn("select i1 %cond, float %a, float %b", out)

    def test_mali_ic_fpext_select_const_narrowing(self) -> None:
        """Chained select(C, ConstFP, fpext(half X)) narrows to fpext(select(C, half ConstFP, X))
        when ConstFP converts losslessly to half."""
        ir = """\
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "bifrost-arm-unknown"

define float @__start(i1 %c1, i1 %c2, half %x, float %y) {
entry:
  %ext = fpext half %x to float
  %s1 = select nnan nsz arcp afn i1 %c1, float 0.000000e+00, float %ext
  %s2 = select nnan nsz arcp afn i1 %c2, float 1.000000e+00, float %s1
  %m = fmul nnan nsz arcp afn float %s2, %y
  ret float %m
}
"""
        out = run_newpm_cpp(ir, stop_at="MaliIC", stop_occ=2)
        self.assertIn("select nnan nsz arcp afn i1 %c1, half 0xH0000, half %x", out)
        self.assertIn("fpext half", out)

    def test_mali_ic_maxnum_fneg_to_fabs_and_icmp_select_sext(self) -> None:
        """llvm.maxnum(fneg X, X) folds to llvm.fabs(X), and
        icmp eq (select C, xor(sext X, -1), -1), 0 eliminates sext i1."""
        ir = """\
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "bifrost-arm-unknown"

declare float @llvm.maxnum.f32(float, float)

define float @__start(float %x, i1 %c, i1 %b, float %a, float %d) {
entry:
  %neg = fneg nnan nsz arcp afn float %x
  %mx = call nnan nsz arcp afn float @llvm.maxnum.f32(float %neg, float %x)
  %sx = sext i1 %b to i32
  %nx = xor i32 %sx, -1
  %sel = select i1 %c, i32 %nx, i32 -1
  %cmp = icmp eq i32 %sel, 0
  %res = select nnan nsz arcp afn i1 %cmp, float %mx, float %d
  ret float %res
}
"""
        out = run_newpm_cpp(ir, stop_at="MaliIC", stop_occ=1)
        self.assertIn("@llvm.fabs.f32", out)
        self.assertNotIn("sext i1", out)

    def test_mali_ic_fmul_bitcast_multi_use_select_call_rhs_swap(self) -> None:
        """fmul(bitcast(multi-use select), CallInst) swaps complexity-3 RHS to LHS."""
        ir = """\
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "bifrost-arm-unknown"

declare float @llvm.sqrt.f32(float)

define void @__start(i1 %c, i32 %a, i32 %b, float %x, float* %out1, i32* %out2) {
entry:
  %s = select i1 %c, i32 %a, i32 %b
  %bc = bitcast i32 %s to float
  %sq = call nnan nsz arcp afn float @llvm.sqrt.f32(float %x)
  %m = fmul nnan nsz arcp afn float %bc, %sq
  store float %m, float* %out1, align 4
  store i32 %s, i32* %out2, align 4
  ret void
}
"""
        out = run_newpm_cpp(ir, stop_at="MaliIC", stop_occ=1)
        self.assertIn("fmul nnan nsz arcp afn float %sq, %bc", out)

    def test_cse_nodes_preserves_orig_sym_uid_on_hoisted_symbol(self) -> None:
        """cse_nodes records orig_sym_uid:<uid> when cloning hoisted SYMBOL nodes."""
        b0 = LIRBlock(0, nodes=[
            LIRNode(uid=1, op="CONST", ty="i32", args=[], const_int=0),
            LIRNode(uid=2, op="BRANCH", ty="void", args=[1]),
        ])
        b1 = LIRBlock(1, nodes=[
            LIRNode(uid=10, op="SYMBOL", ty="p1.ptr32", args=[]),
            LIRNode(uid=11, op="LD_VAR", ty="f32", args=[10]),
            LIRNode(uid=12, op="JUMP", ty="void", args=[]),
        ])
        b2 = LIRBlock(2, nodes=[
            LIRNode(uid=20, op="SYMBOL", ty="p1.ptr32", args=[]),
            LIRNode(uid=21, op="LD_VAR", ty="f32", args=[20]),
            LIRNode(uid=22, op="JUMP", ty="void", args=[]),
        ])
        b3 = LIRBlock(3, nodes=[
            LIRNode(uid=30, op="PHI", ty="f32", args=[11, 21]),
            LIRNode(uid=31, op="RET", ty="void", args=[30]),
        ])
        b0.succs = [1, 2]
        b1.preds = [0]
        b1.succs = [3]
        b2.preds = [0]
        b2.succs = [3]
        b3.preds = [1, 2]
        fn = LIRFunction(name="__start", blocks=[b0, b1, b2, b3])
        mod = LIRModule(functions=[fn], metadata={"sym_identity": {10: "in0", 20: "in0"}})
        cse_nodes(mod)
        hoisted_syms = [
            n for n in b0.nodes if n.op == "SYMBOL" and any(t.startswith("orig_sym_uid:") for t in n.tags)
        ]
        self.assertTrue(hoisted_syms, "Expected hoisted SYMBOL with orig_sym_uid tag in entry block")
        self.assertIn("orig_sym_uid:10", hoisted_syms[0].tags)


if __name__ == "__main__":
    unittest.main()
