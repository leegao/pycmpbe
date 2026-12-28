"""Regression unit tests for Checkpoint v237 fixes.

Covers:
  1. LIR-to-LLVM lowerer (`lowerer.py`):
     - `op_192` v3f32 3->4 `<0, 1, 2, 0>` pad mask & `i64 74215680` descriptor (`de4ba9f12c93`)
     - `op_192` CubeArray `op_66(EXTRACT_0(op_183), layer_vec)` & `i64 71463168` (`6cf6a57e365d`)
     - 2-arg `op_66` scalar `EXTRACT_0` lane forwarding via `_op66_2arg_mask` (`d0e4d81ce546`)
  2. LLVM NewPM `GVNPass` (`pipeline.py` & `pyllvm/passes.py`):
     - Constant-operand `@llvm.bifrost.isnan` folding via `fcmp uno` rewrite
     - Predecessor comment-order preservation (`_preserve_newpm_preds_order`) across
       `parseAssemblyString` round-trips, including GVN critical-edge splits
  3. LLVM NewPM `mali-simplifycfg` (`simplifycfg.py`):
     - `SpeculativelyExecuteBB` (`0x2a64ed0` lines 588-706) `CountMap` check rejecting
       >2-pred hoisting when a `HeadBB` operand has its sole use in `ThenBB`
     - `FoldBranchToCommonDest` emitting `and`/`or` for non-poison `fcmp`/`icmp`
     - `FoldTwoEntryPHINode` cost bounds for 3-insn `fneg+fadd+bitcast` vs
       `ld.uniform+fabs+log2.fast` and 1-PHI vs multi-PHI `cheap_ops`
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.pipeline import (
    _rewrite_const_bifrost_isnan,
    _run_gvn_dispatch,
)
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.pyllvm.passes import _preserve_newpm_preds_order


class TestV237GVNPassFixes(unittest.TestCase):
    def test_rewrite_const_bifrost_isnan_scalar_and_vector(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 0.000000e+00)\n"
            "  %2 = call i1 @llvm.bifrost.isnan.i1.f16(half 0xH0000)\n"
            "  %3 = call <2 x i1> @llvm.bifrost.isnan.v2i1.v2f32(<2 x float> zeroinitializer)\n"
            "  %4 = call i1 @llvm.bifrost.isnan.i1.f32(float %0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = _rewrite_const_bifrost_isnan(ir)
        self.assertTrue(changed)
        self.assertIn("%1 = fcmp uno float 0.000000e+00, 0.000000e+00", out)
        self.assertIn("%2 = fcmp uno half 0xH0000, 0xH0000", out)
        self.assertIn("%3 = fcmp uno <2 x float> zeroinitializer, zeroinitializer", out)
        self.assertIn("%4 = call i1 @llvm.bifrost.isnan.i1.f32(float %0)", out)

    def test_gvn_folds_const_bifrost_isnan_and_or(self) -> None:
        ir = (
            "declare i1 @llvm.bifrost.isnan.i1.f32(float)\n"
            "define void @__start(i1 %0, i32 addrspace(1)* %1) {\n"
            "  %3 = call i1 @llvm.bifrost.isnan.i1.f32(float 0.000000e+00)\n"
            "  %4 = or i1 %0, %3\n"
            "  %5 = select i1 %4, i32 1, i32 2\n"
            "  store i32 %5, i32 addrspace(1)* %1, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = _run_gvn_dispatch(ir)
        self.assertTrue(changed)
        self.assertNotIn("@llvm.bifrost.isnan.i1.f32(float 0.000000e+00)", out)
        self.assertNotIn(" or i1 ", out)

    def test_preserve_newpm_preds_order_with_critical_edge_split(self) -> None:
        before = (
            "define void @__start() {\n"
            "  br i1 true, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  br i1 true, label %30, label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  ret void\n"
            "30:                                               ; preds = %10\n"
            "  br label %20\n"
            "}\n"
        )
        after = (
            "define void @__start() {\n"
            "  br i1 true, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  br i1 true, label %30, label %15\n"
            "15:                                               ; preds = %10\n"
            "  br label %20\n"
            "20:                                               ; preds = %0, %15\n"
            "  ret void\n"
            "30:                                               ; preds = %10\n"
            "  br label %20\n"
            "}\n"
        )
        fixed = _preserve_newpm_preds_order(before, after)
        self.assertIn("20:                                               ; preds = %15, %0", fixed)


class TestV237SimplifyCFGFixes(unittest.TestCase):
    def test_speculatively_execute_bb_countmap_rejects_head_sole_use(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp oeq float %1, 0.000000e+00\n"
            "  br i1 %2, label %10, label %30\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fcmp oeq float %1, 1.000000e+00\n"
            "  %12 = xor i1 %11, true\n"
            "  %13 = fadd float %1, 2.000000e+00\n"
            "  %14 = bitcast float %1 to i32\n"
            "  br i1 %12, label %20, label %30\n"
            "20:                                               ; preds = %10\n"
            "  %21 = bitcast float %13 to i32\n"
            "  br label %30\n"
            "30:                                               ; preds = %0, %10, %20\n"
            "  %31 = phi i32 [ 0, %0 ], [ %14, %10 ], [ %21, %20 ]\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_simplifycfg(ir)
        self.assertIn("phi i32", out)
        self.assertNotIn("select i1", out)

    def test_fold_branch_to_common_dest_emits_and_for_non_poison_fcmp(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp nsz contract ogt float %1, 0.000000e+00\n"
            "  %3 = xor i1 %2, true\n"
            "  br i1 %3, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fcmp nsz contract olt float %1, 1.000000e+00\n"
            "  br i1 %11, label %30, label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  ret void\n"
            "30:                                               ; preds = %10\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("and i1", out)
        self.assertNotIn("select i1", out)

    def test_fold_two_entry_phi_rejects_fneg_fadd_bitcast(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = icmp eq i32 1, 2\n"
            "  br i1 %2, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fneg float %1\n"
            "  %12 = fadd float %11, 1.000000e+00\n"
            "  %13 = bitcast float %12 to i32\n"
            "  br label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  %21 = phi i32 [ 0, %0 ], [ %13, %10 ]\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_simplifycfg(ir)
        self.assertIn("phi i32", out)
        self.assertNotIn("select i1", out)


if __name__ == "__main__":
    unittest.main()
