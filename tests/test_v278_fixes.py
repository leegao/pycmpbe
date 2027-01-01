"""Unit tests for Checkpoint v278 NewPM C++ migrations and Sweep-1000 fixes:

1. MaliLoadStoreVectorizerPass (mali_lsv.h):
   - Newly created @llvm.bifrost.ld.uniform.v*f32 declarations carry
     readnone/nounwind/willreturn so they never act as barriers blocking
     subsequent addrspace(1) load vectorization (14/14 Sweep-1000 LSV closure).
   - !invariant.load, !alias.scope, !noalias, and !tbaa metadata propagate
     onto vectorized addrspace(1) loads when matching across lanes.
2. MaliFindBestBlockFragment (mali_find_best_block.h):
   - @llvm.bifrost.get.cumulative.coverage() is treated as non-memory-accessing
     inside MaliFindBestBlock so sinkArith sinks it past discard into its use
     block (9/9 Sweep-1000 FBBF closure), while remaining #3 in
     newpm_module_bridge.cpp so InstCombine/GVN/DSE never mis-DCE it.
3. JumpThreadingPass (newpm_runner.cpp):
   - MaliJumpThreadingWrapperPass(/*T=*/1) matches libGLES_mali.so driver init
     0x1c7c2dc (*0x3181040 = 1), refusing to duplicate a 2-bitcast block
     (15/17 Sweep-1000 JT closure) while still threading empty PHI-only blocks.
4. Four newly migrated C++ NewPM passes (enums 40..43):
   - MaliPREPass (PYLLVM_NEWPM_MALI_PRE = 40)
   - MaliIndexAllocationPass (PYLLVM_NEWPM_MALI_INDEX_ALLOCATION = 41)
   - MaliPerFragmentPass (PYLLVM_NEWPM_MALI_PER_FRAGMENT = 42)
   - MaliAlphaInfoPass (PYLLVM_NEWPM_MALI_ALPHA_INFO = 43)
"""

from __future__ import annotations

import re
import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_JUMP_THREADING,
    PYLLVM_NEWPM_LOAD_STORE_VECTORIZER,
    PYLLVM_NEWPM_MALI_ALPHA_INFO,
    PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT,
    PYLLVM_NEWPM_MALI_INDEX_ALLOCATION,
    PYLLVM_NEWPM_MALI_PER_FRAGMENT,
    PYLLVM_NEWPM_MALI_PRE,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV278LSVUniformBarrierAndMetadata(unittest.TestCase):
    def test_uniform_vec_does_not_block_as1_load_vec_and_preserves_metadata(self) -> None:
        ir = """\
; Function Attrs: willreturn
define void @__start() #0 {
  %1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 104, i32 62)
  %2 = getelementptr i8, i8 addrspace(1)* %1, i64 164
  %3 = bitcast i8 addrspace(1)* %2 to float addrspace(1)*
  %4 = load float, float addrspace(1)* %3, align 4, !invariant.load !1
  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 48, i32 4)
  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 52, i32 4)
  %7 = fadd float %5, %6
  %8 = getelementptr i8, i8 addrspace(1)* %1, i64 168
  %9 = bitcast i8 addrspace(1)* %8 to float addrspace(1)*
  %10 = load float, float addrspace(1)* %9, align 4, !invariant.load !1
  %11 = getelementptr i8, i8 addrspace(1)* %1, i64 160
  %12 = bitcast i8 addrspace(1)* %11 to float addrspace(1)*
  %13 = load float, float addrspace(1)* %12, align 4, !invariant.load !1
  %14 = fadd float %4, %10
  %15 = fadd float %14, %13
  %16 = fadd float %15, %7
  %17 = bitcast i8 addrspace(1)* %1 to float addrspace(1)*
  store float %16, float addrspace(1)* %17, align 4
  ret void
}

!1 = !{}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LOAD_STORE_VECTORIZER)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.ld.uniform.v2f32", out)
        self.assertIn("load <3 x float>, <3 x float> addrspace(1)*", out)
        self.assertIn("!invariant.load !1", out)


class TestV278FindBestBlockCumulativeCoverage(unittest.TestCase):
    def test_cumulative_coverage_sinks_past_discard_into_use_block(self) -> None:
        ir = """\
; Function Attrs: willreturn
define void @__start() #0 {
  %1 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp oeq float %2, 0.000000e+00
  call void @llvm.bifrost.discard(i1 %3)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %5 = fcmp ogt float %4, 0.000000e+00
  br i1 %5, label %6, label %8

6:                                                ; preds = %0
  %7 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  br label %8

8:                                                ; preds = %0, %6
  %9 = phi float [ 1.000000e+00, %0 ], [ %7, %6 ]
  %10 = call i16 @llvm.bifrost.atest.i16(i16 %1, float %9, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(
            ir, PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT
        )
        self.assertTrue(changed)
        # get.cumulative.coverage must sink into the merge block (after `; preds = %0, %6`)
        m = re.search(r"; preds = %0, %\d+", out)
        self.assertIsNotNone(m)
        merge_pos = m.start()
        cov_pos = out.index("@llvm.bifrost.get.cumulative.coverage()")
        self.assertGreater(cov_pos, merge_pos)


class TestV278JumpThreadingThresholdOne(unittest.TestCase):
    def test_does_not_duplicate_two_bitcast_block(self) -> None:
        ir = """\
; Function Attrs: willreturn
define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %5

3:                                                ; preds = %0
  %4 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  br label %6

5:                                                ; preds = %0
  br label %6

6:                                                ; preds = %5, %3
  %7 = phi i32 [ %4, %3 ], [ 0, %5 ]
  %8 = phi i1 [ true, %3 ], [ false, %5 ]
  %9 = bitcast i32 %7 to float
  %10 = bitcast float %9 to i32
  br i1 %8, label %11, label %14

11:                                               ; preds = %6
  %12 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %13 = bitcast i8 addrspace(1)* %12 to i32 addrspace(1)*
  store i32 %10, i32 addrspace(1)* %13, align 4
  ret void

14:                                               ; preds = %6
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_JUMP_THREADING)
        # With BBDupThreshold = 1, the 2-bitcast block must NOT be duplicated.
        self.assertEqual(out.count("bitcast i32"), 1)


class TestV278MigratedCppPasses(unittest.TestCase):
    def test_mali_pre_hoists_fadd_nsz_of_phi(self) -> None:
        ir = """\
; Function Attrs: willreturn
define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %5

3:                                                ; preds = %0
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  br label %5

5:                                                ; preds = %3, %0
  %6 = phi float [ %4, %3 ], [ 0.000000e+00, %0 ]
  %7 = fadd nsz float %1, %6
  %8 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %9 = bitcast i8 addrspace(1)* %8 to float addrspace(1)*
  store float %7, float addrspace(1)* %9, align 4
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_PRE)
        self.assertTrue(changed)
        # Hoisted fadd must appear in block 3 before the merge block (`; preds = %3, %0`).
        merge_pos = out.index("; preds = %3, %0")
        fadd_pos = out.index("fadd nsz float")
        self.assertLess(fadd_pos, merge_pos)
        self.assertEqual(out.count("= phi float"), 2)

    def test_mali_index_allocation_replaces_attr_index_and_folds_add(self) -> None:
        ir = """\
; Function Attrs: willreturn
define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)
  %2 = call i32 @llvm.bifrost.get.attribute.index(metadata !3)
  %3 = add nuw nsw i32 %2, 1
  %4 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 %1, i32 %3)
  ret void
}

!2 = !{!"sinp", i32 1, i32 0, i32 5}
!3 = !{!"sinp", i32 1, i32 1}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_INDEX_ALLOCATION)
        self.assertTrue(changed)
        self.assertNotIn("get.attribute.index", out)
        self.assertNotIn("add nuw nsw i32", out)
        # !2 has fixed_loc=5; !3 is packed at slot 0 -> 0 + 1 = 1
        self.assertIn("i32 5, i32 1)", out)

    def test_mali_per_fragment_and_alpha_info_preserve_ir(self) -> None:
        ir = """\
; Function Attrs: willreturn
define void @__start() #0 {
  %1 = call i16 @llvm.bifrost.get.cumulative.coverage()
  call void @llvm.bifrost.blend.v4f32(i32 0, <4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, i16 %1)
  ret void
}
"""
        out_pf, ch_pf = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_PER_FRAGMENT)
        self.assertFalse(ch_pf)
        self.assertEqual(out_pf, ir)

        out_ai, ch_ai = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_ALPHA_INFO)
        self.assertFalse(ch_ai)
        self.assertEqual(out_ai, ir)


if __name__ == "__main__":
    unittest.main()
