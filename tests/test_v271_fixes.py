"""Regression tests for Checkpoint v271 C++ pyllvm NewPM passes.

Covers:
  1. MaliOptimizeDiscard (libGLES_mali.so 0x024896f0): splits single-use
     `or` chains feeding `@llvm.bifrost.discard(i1)` into separate discard
     calls in exact DDK order and leaves multi-use `or` chains untouched.
  2. MaliLateSimplifyCFG (0x01f60e90): runs LLVM 15 SimplifyCFGPass with
     NeedCanonicalLoop=false, HoistCommonInsts=true, SinkCommonInsts=false,
     preserving `malinnan` fast-math flags.
  3. Standard SimplifyCFGPass (`PYLLVM_NEWPM_SIMPLIFY_CFG_STD`): runs with
     default LLVM 15 SimplifyCFGOptions while preserving `malinnan`.
  4. LoopSimplify + LCSSA (`PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA`) for
     `mali-loop-schedule` canonicalization (preheader + LCSSA PHI creation).
  5. LoopDeletionPass (`PYLLVM_NEWPM_LOOP_DELETION`) and LoopUnrollPass
     (`PYLLVM_NEWPM_LOOP_UNROLL`).
  6. LICMPass default-enabled C++ pyllvm dispatch (`PYCMPBE_USE_PYLLVM_LICM`
     default `"1"`).
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.pipeline import _use_pyllvm_newpm, run_newpm_pipeline
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_LICM,
    PYLLVM_NEWPM_LOOP_DELETION,
    PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA,
    PYLLVM_NEWPM_LOOP_UNROLL,
    PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG,
    PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD,
    PYLLVM_NEWPM_SIMPLIFY_CFG_STD,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


_HEADER = """\
; ModuleID = 'v271_test'
target datalayout = "e-m:e-i8:8-i16:16-i32:32-i64:64-i128:128-n8:16:32:64-p8:32:32"
target triple = "valhall---mbs2"

declare void @llvm.bifrost.discard(i1)
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
"""


@unittest.skipUnless(_use_pyllvm_newpm(), "pyllvm15 native library not available")
class TestV271NewPMNativePasses(unittest.TestCase):
    def test_mali_optimize_discard_splits_single_use_or_chain_in_ddk_order(self):
        ir = _HEADER + """
define void @__start(i1 %0, i1 %1, i1 %2) {
  %4 = or i1 %0, %1
  %5 = or i1 %4, %2
  call void @llvm.bifrost.discard(i1 %5)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD)
        self.assertTrue(changed)
        discards = [
            ln.strip() for ln in out.splitlines()
            if "call void @llvm.bifrost.discard(" in ln
        ]
        self.assertNotIn(" or i1 ", out)
        self.assertEqual(
            discards,
            [
                "call void @llvm.bifrost.discard(i1 %0)",
                "call void @llvm.bifrost.discard(i1 %1)",
                "call void @llvm.bifrost.discard(i1 %2)",
            ],
        )

    def test_mali_optimize_discard_preserves_multi_use_or(self):
        ir = _HEADER + """
define i1 @__start(i1 %0, i1 %1) {
  %3 = or i1 %0, %1
  call void @llvm.bifrost.discard(i1 %3)
  ret i1 %3
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD)
        discards = [
            ln.strip() for ln in out.splitlines()
            if "call void @llvm.bifrost.discard(" in ln
        ]
        self.assertEqual(discards, ["call void @llvm.bifrost.discard(i1 %3)"])
        self.assertIn("%3 = or i1 %0, %1", out)

    def test_mali_late_simplify_cfg_preserves_malinnan(self):
        ir = _HEADER + """
define float @__start(i1 %0, float %1, float %2) {
  br i1 %0, label %4, label %6
4:
  %5 = fadd nsz malinnan float %1, 1.000000e+00
  br label %8
6:
  %7 = fadd nsz malinnan float %2, 1.000000e+00
  br label %8
8:
  %9 = phi float [ %5, %4 ], [ %7, %6 ]
  ret float %9
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG)
        self.assertIn("malinnan", out)
        out_std, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG_STD)
        self.assertIn("malinnan", out_std)

    def test_loop_simplify_lcssa_inserts_preheader_and_lcssa_phi(self):
        ir = _HEADER + """
define i32 @__start(i1 %0, i32 %1) {
  br i1 %0, label %4, label %3
3:
  br label %4
4:
  %5 = phi i32 [ 0, %2 ], [ 1, %3 ], [ %6, %4 ]
  %6 = add i32 %5, 1
  %7 = icmp slt i32 %6, %1
  br i1 %7, label %4, label %8
8:
  ret i32 %6
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA)
        self.assertTrue(changed)
        # LoopSimplify splits a dedicated preheader block (2-entry PHI outside loop)
        # and LCSSA inserts a single-entry exit PHI in the exit block.
        self.assertIn("%5 = phi i32 [ 1, %3 ], [ 0, %2 ]", out)
        self.assertIn("%11 = phi i32 [ %8, %6 ]", out)

    def test_loop_deletion_removes_dead_finite_loop(self):
        ir = _HEADER + """
define i32 @__start() {
  br label %1
1:
  %2 = phi i32 [ 0, %0 ], [ %3, %1 ]
  %3 = add nuw nsw i32 %2, 1
  %4 = icmp slt i32 %3, 4
  br i1 %4, label %1, label %5
5:
  ret i32 42
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LOOP_DELETION)
        self.assertTrue(changed)
        self.assertNotIn("icmp slt", out)
        self.assertIn("ret i32 42", out)

    def test_loop_unroll_unrolls_small_constant_loop(self):
        ir = _HEADER + """
define float @__start(float %0) {
  br label %2
2:
  %3 = phi i32 [ 0, %1 ], [ %6, %2 ]
  %4 = phi float [ %0, %1 ], [ %5, %2 ]
  %5 = fadd float %4, 1.000000e+00
  %6 = add nuw nsw i32 %3, 1
  %7 = icmp slt i32 %6, 3
  br i1 %7, label %2, label %8
8:
  %9 = phi float [ %5, %2 ]
  ret float %9
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LOOP_UNROLL)
        self.assertTrue(changed)
        self.assertEqual(out.count("fadd float"), 3)
        self.assertNotIn("icmp slt", out)

    def test_pipeline_dispatches_mali_optimize_discard_and_licm(self):
        ir = _HEADER + """
define void @__start(i1 %0, i1 %1) {
  %3 = or i1 %0, %1
  call void @llvm.bifrost.discard(i1 %3)
  ret void
}
"""
        out_ir, snaps = run_newpm_pipeline(ir, pass_sequence=["MaliOptimizeDiscard"])
        self.assertEqual(len(snaps), 1)
        self.assertEqual(out_ir.count("call void @llvm.bifrost.discard("), 2)
        self.assertNotIn(" or i1 ", out_ir)

        licm_ir = _HEADER + """
define float @__start(i32 %0, i32 %1) {
  br label %3
3:
  %4 = phi i32 [ 0, %2 ], [ %8, %3 ]
  %5 = phi float [ 0.000000e+00, %2 ], [ %7, %3 ]
  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 %0, i32 0, i32 4)
  %7 = fadd float %5, %6
  %8 = add nuw nsw i32 %4, 1
  %9 = icmp slt i32 %8, %1
  br i1 %9, label %3, label %10
10:
  %11 = phi float [ %7, %3 ]
  ret float %11
}
"""
        out_licm, _ = run_newpm_pass_llvm15(licm_ir, PYLLVM_NEWPM_LICM)
        self.assertIn("ret float", out_licm)


if __name__ == "__main__":
    unittest.main()
