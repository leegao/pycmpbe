"""Unit tests for Checkpoint v60 fixes (MaliIC, SimplifyCFG, IndexAlloc, JumpThreading, LSV)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_jump_threading
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


class TestCheckpointV60Fixes(unittest.TestCase):
    def test_mali_ic_no_hoist_non_duplicate_ld_var_extracts(self) -> None:
        """Mali::MaliInstCombiner::visitExtractElementInst (0x227c820) only hoists lanes with count >= 2."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.sample.centroid.id()
  %2 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)
  %3 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 %1, i32 %2)
  %4 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  br i1 %4, label %5, label %7

5:                                                ; preds = %0
  %6 = extractelement <4 x float> %3, i32 0
  call void @llvm.bifrost.st.tile.f32(float %6)
  br label %9

7:                                                ; preds = %0
  %8 = extractelement <4 x float> %3, i32 1
  call void @llvm.bifrost.st.tile.f32(float %8)
  br label %9

9:                                                ; preds = %7, %5
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        entry_part = out.split("5:")[0]
        self.assertNotIn("extractelement", entry_part)

    def test_mali_ic_no_sink_multi_user_extractelement(self) -> None:
        """TryToSinkInstruction respects getUniqueUndroppableUser() (distinct users == 1)."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.sample.centroid.id()
  %2 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)
  %3 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 %1, i32 %2)
  %4 = extractelement <4 x float> %3, i32 1
  %5 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  br i1 %5, label %6, label %9

6:                                                ; preds = %0
  %7 = call i1 @llvm.bifrost.isnan.i1.f32(float %4)
  %8 = select i1 %7, float 0.000000e+00, float %4
  call void @llvm.bifrost.st.tile.f32(float %8)
  br label %9

9:                                                ; preds = %6, %0
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        entry_part = out.split("6:")[0]
        self.assertIn("extractelement <4 x float> %3, i64 1", entry_part)

    def test_mali_ic_fold_phi_multi_bitcast_lifo(self) -> None:
        """2e deferred LIFO insertion preserves all bitcasts when multiple PHIs fold in one block."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = bitcast float %2 to i32
  %5 = bitcast float %3 to i32
  br i1 %1, label %6, label %11

6:                                                ; preds = %0
  %7 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  %8 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %9 = bitcast float %7 to i32
  %10 = bitcast float %8 to i32
  br label %11

11:                                               ; preds = %6, %0
  %12 = phi i32 [ %9, %6 ], [ %4, %0 ]
  %13 = phi i32 [ %10, %6 ], [ %5, %0 ]
  call void @llvm.bifrost.st.i32(i32 %12)
  call void @llvm.bifrost.st.i32(i32 %13)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("= phi float "), 2)
        self.assertEqual(out.count("= bitcast float "), 2)

    def test_mali_ic_fold_select_ext_const_and_or_select(self) -> None:
        """2g folds or(select(c, false, x), c) -> or(c, x) and select(c, 0, zext i1 x) -> and+zext."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 4, i32 4)
  %3 = zext i1 %1 to i32
  %4 = xor i1 %1, true
  %5 = select i1 %2, i1 false, i1 %4
  %6 = or i1 %5, %2
  %7 = select i1 %2, i32 0, i32 %3
  call void @llvm.bifrost.st.i1(i1 %6)
  call void @llvm.bifrost.st.i32(i32 %7)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= or i1 %2, %3", out)
        self.assertIn("= and i1 %1, ", out)
        self.assertNotIn("select i1 %2, i32 0", out)

    def test_mali_ic_fold_select_op_op_bitcast(self) -> None:
        """2h folds select(c, bitcast float a to i32, bitcast float b to i32) -> bitcast(select float)."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = bitcast float %2 to i32
  %5 = bitcast float %3 to i32
  %6 = select i1 %1, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  call void @llvm.bifrost.st.i32(i32 %6)
  call void @llvm.bifrost.st.f32(float %7)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= select i1 %1, float %2, float %3", out)
        self.assertEqual(out.count("bitcast"), 1)

    def test_mali_ic_phi_incoming_order_canonicalization(self) -> None:
        """InstCombinerImpl::visitPHINode aligns incoming block order of PHIs in a BB to FirstPHI."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  br i1 %1, label %2, label %3

2:                                                ; preds = %0
  br label %4

3:                                                ; preds = %0
  br label %4

4:                                                ; preds = %3, %2
  %5 = phi i32 [ 1, %3 ], [ 2, %2 ]
  %6 = phi i32 [ 4, %2 ], [ 3, %3 ]
  call void @llvm.bifrost.st.i32(i32 %5)
  call void @llvm.bifrost.st.i32(i32 %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("%6 = phi i32 [ 3, %3 ], [ 4, %2 ]", out)

    def test_mali_ic_and_sext_i1_one_to_zext(self) -> None:
        """and i32 (sext i1 %x to i32), 1 -> zext i1 %x to i32."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = sext i1 %1 to i32
  %3 = and i32 %2, 1
  call void @llvm.bifrost.st.i32(i32 %3)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= zext i1 %1 to i32", out)
        self.assertNotIn("sext", out)

    def test_simplifycfg_empty_block_indirect_other_arm(self) -> None:
        """TryToSimplifyUncondBranchFromEmptyBlock folds 0-PHI empty block even when other arm is indirect."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  br i1 %1, label %2, label %3

2:                                                ; preds = %0
  br label %5

3:                                                ; preds = %0
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  br label %5

5:                                                ; preds = %2, %3
  %6 = phi float [ %4, %3 ], [ 0.000000e+00, %2 ]
  call void @llvm.bifrost.st.f32(float %6)
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertNotIn("2: ; preds", out)

    def test_jump_threading_process_implied_condition_diamond(self) -> None:
        """JumpThreadingPass::processImpliedCondition threads back-to-back identical-condition diamonds."""
        ir = """define void @__start() #0 {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  br i1 %1, label %3, label %9

3:                                                ; preds = %0, %9
  %4 = phi float [ %10, %9 ], [ %2, %0 ]
  br i1 %1, label %5, label %7

5:                                                ; preds = %3, %7
  %6 = phi float [ %8, %7 ], [ %2, %3 ]
  call void @llvm.bifrost.st.f32(float %4)
  call void @llvm.bifrost.st.f32(float %6)
  ret void

7:                                                ; preds = %3
  %8 = fadd float %2, 1.000000e+00
  br label %5

9:                                                ; preds = %0
  %10 = fmul float %2, 2.000000e+00
  br label %3
}
"""
        out, changed = run_jump_threading(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("br i1 "), 1)

    def test_lsv_dedup_same_offset_ld_uniform(self) -> None:
        """MaliVectorizer::mergeLS deduplicates identical same-offset ld.uniform.f32 in one block."""
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 48, i32 4)
  %2 = fadd float %1, 1.000000e+00
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 48, i32 4)
  %4 = fmul float %2, %3
  call void @llvm.bifrost.st.f32(float %4)
  ret void
}
"""
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("@llvm.bifrost.ld.uniform.f32"), 1)


if __name__ == "__main__":
    unittest.main()
