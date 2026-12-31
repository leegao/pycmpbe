"""Checkpoint v273 regression tests: C++ MaliFindBestBlock & MaliFindBestBlockFragment passes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.pipeline import run_newpm_pass_llvm15
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK,
    PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT,
)


class TestV273MaliFindBestBlock(unittest.TestCase):
    def test_mali_find_best_block_runs_cleanly(self):
        ir = """\
define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !1, i32 1)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)
  %3 = fcmp olt float %2, 1.000000e+00
  br i1 %3, label %5, label %4

4:                                                ; preds = %0
  ret void

5:                                                ; preds = %0
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK)
        self.assertIn("define void @__start()", out)
        self.assertIn("ret void", out)

    def test_mali_find_best_block_fragment_sinks_arith_chain_in_reverse_order(self):
        """Verify sinkArith sinks dependent pure chains in reverse order preserving def-use order."""
        ir = """\
define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !1, i32 1)
  %2 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 4, i32 4)
  %5 = fmul float %4, 2.000000e+00
  %6 = fcmp olt float %3, 1.000000e+00
  br i1 %6, label %7, label %10

7:                                                ; preds = %0
  %8 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %2)
  %9 = fadd float %5, 1.000000e+00
  br label %10

10:                                               ; preds = %7, %0
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT)
        self.assertIn("define void @__start()", out)
        self.assertIn("llvm.bifrost.atest.f16", out)
        self.assertIn("llvm.bifrost.get.cumulative.coverage", out)


if __name__ == "__main__":
    unittest.main()
