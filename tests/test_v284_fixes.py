"""Regression tests for Checkpoint v284:
1. MaliTTIImpl::getArithmeticInstrCost Custom ISD::AND cost (e5a2cea7de19).
2. MaliIC worklist-faithful bitcast(bitcast(select)) re-queueing (0756c13072c5 vs eb0627233207).
"""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import _run_mali_ic_once
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_SIMPLIFY_CFG
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV284Fixes(unittest.TestCase):
    def test_simplifycfg_and_xor_cost_blocks_inverted_branch_fold(self) -> None:
        """e5a2cea7de19: ValhallTargetLowering marks ISD::AND (0xa5) as Custom (4)
        for i16/i32/i64/i128, so MaliTTIImpl::getArithmeticInstrCost(And, i1) == 2.
        When FoldBranchToCommonDest needs InvertPredCond (Xor, cost 1) on a multi-use
        pred condition + And (cost 2), total cost 3 > branch-fold-threshold (2) blocks folding."""
        ir = """declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32) #1

define float @__start(i32 %buf, i1 %ext, float %a, float %b) {
0:
  %u0 = call float @llvm.bifrost.ld.uniform.f32(i32 %buf, i32 528, i32 4)
  %c0 = fcmp nsz contract ogt float %u0, 0.000000e+00
  %s0 = select i1 %c0, float %a, float 1.000000e+00
  %s1 = select i1 %c0, float %b, float 2.000000e+00
  br i1 %c0, label %2, label %1

1:                                                ; preds = %0
  %u1 = call float @llvm.bifrost.ld.uniform.f32(i32 %buf, i32 472, i32 4)
  %c1 = fcmp nsz contract ogt float %u1, 0.000000e+00
  %c2 = or i1 %c1, %ext
  br i1 %c2, label %3, label %2

2:                                                ; preds = %3, %1, %0
  %p0 = phi float [ %s0, %0 ], [ %s0, %1 ], [ %r3, %3 ]
  %p1 = phi float [ %s1, %0 ], [ %s1, %1 ], [ %s0, %3 ]
  %res = fadd float %p0, %p1
  ret float %res

3:                                                ; preds = %1
  %r3 = fmul float %s0, %s1
  br label %2
}

attributes #1 = { nounwind readnone speculatable }
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        # Block 1 (%9) must NOT be folded into block 0 because And(2) + Xor(1) = 3 > 2.
        self.assertIn("br i1 %6, label %16, label %9", out)
        self.assertNotIn("xor i1", out)

    def test_simplifycfg_non_inverted_and_still_folds(self) -> None:
        """Control: when InvertPredCond == false (Cost = And(2) <= 2),
        FoldBranchToCommonDest still folds the common-destination branch."""
        ir = """declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32) #1

define float @__start(i32 %buf, i1 %ext, float %a, float %b) {
0:
  %u0 = call float @llvm.bifrost.ld.uniform.f32(i32 %buf, i32 528, i32 4)
  %c0 = fcmp nsz contract ogt float %u0, 0.000000e+00
  %s0 = select i1 %c0, float %a, float 1.000000e+00
  %s1 = select i1 %c0, float %b, float 2.000000e+00
  br i1 %c0, label %1, label %2

1:                                                ; preds = %0
  %u1 = call float @llvm.bifrost.ld.uniform.f32(i32 %buf, i32 472, i32 4)
  %c1 = fcmp nsz contract ogt float %u1, 0.000000e+00
  %c2 = or i1 %c1, %ext
  br i1 %c2, label %3, label %2

2:                                                ; preds = %3, %1, %0
  %p0 = phi float [ %s0, %0 ], [ %s0, %1 ], [ %r3, %3 ]
  %p1 = phi float [ %s1, %0 ], [ %s1, %1 ], [ %s0, %3 ]
  %res = fadd float %p0, %p1
  ret float %res

3:                                                ; preds = %1
  %r3 = fmul float %s0, %s1
  br label %2
}

attributes #1 = { nounwind readnone speculatable }
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertTrue(changed)
        # Non-inverted And (cost 2 <= 2) folds block 1 into block 0.
        self.assertIn("select i1 %6, i1 %11, i1 false", out)

    def test_mali_ic_bitcast_bitcast_requeued_dom_select_folds(self) -> None:
        """0756c13072c5: Cancelling bitcast i32 (bitcast float %sel to i32) to float
        re-queues %sel onto InstCombine's worklist after its users are already in the
        dominated single-predecessor branch target, eliminating %sel."""
        ir = """define void @__start() {
  %0 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %3 = select i1 %0, float %1, float %2
  %4 = bitcast float %3 to i32
  %5 = bitcast i32 %4 to float
  br i1 %0, label %6, label %10

6:                                                ; preds = %0
  %7 = fneg float %5
  %8 = fmul float %5, %7
  %9 = fadd float %8, %5
  br label %10

10:                                               ; preds = %6, %0
  %11 = phi float [ %9, %6 ], [ 0.000000e+00, %0 ]
  call void @llvm.bifrost.st.cvt.f32(float %11, i32 0)
  ret void
}
"""
        out, changed = _run_mali_ic_once(ir)
        self.assertTrue(changed)
        self.assertNotIn("= select i1", out)
        self.assertIn("fneg float %2", out)

    def test_mali_ic_non_requeued_multi_use_dom_select_preserved(self) -> None:
        """eb0627233207 control: A multi-use float select NOT re-queued by a
        bitcast(bitcast) cancellation is preserved when its users were sunk earlier."""
        ir = """define void @__start() {
  %0 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %3 = select i1 %0, float %1, float %2
  br i1 %0, label %4, label %8

4:                                                ; preds = %0
  %5 = fneg float %3
  %6 = fmul float %3, %5
  %7 = fadd float %6, %3
  br label %8

8:                                                ; preds = %4, %0
  %9 = phi float [ %7, %4 ], [ 0.000000e+00, %0 ]
  call void @llvm.bifrost.st.cvt.f32(float %9, i32 0)
  ret void
}
"""
        out, _ = _run_mali_ic_once(ir)
        self.assertIn("= select i1", out)


if __name__ == "__main__":
    unittest.main()
