import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import (
    _compute_sink_release_positions,
    run_mali_ic,
)


class TestV266Fixes(unittest.TestCase):
    """Unit tests for Checkpoint v266 MaliIC(1) parity fixes."""

    def test_dead_phi_cycle_swept_to_poison(self):
        """LLVM 15 InstCombinePHI.cpp::isDeadPHICycle (libGLES_mali.so 0x0231b7f0):
        A multi-PHI cycle whose only uses are internal single-use PHIs is dead
        and replaced with poison/erased.
        """
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br label %3

3:                                                ; preds = %0, %6
  %4 = phi i32 [ 0, %0 ], [ %7, %6 ]
  %5 = phi float [ 0.000000e+00, %0 ], [ %8, %6 ]
  br i1 %2, label %6, label %9

6:                                                ; preds = %3
  %7 = phi i32 [ %4, %3 ]
  %8 = fadd float %5, %1
  br label %3

9:                                                ; preds = %3
  call void @llvm.bifrost.st.uniform.f32(float %5, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("phi i32", out)

    def test_multi_use_dead_phi_web_preserved(self):
        """Multi-use dead PHI webs (e.g. a0238c08a4dc) must NOT be deleted by
        isDeadPHICycle because LLVM 15 only follows hasOneUse() edges.
        """
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br label %3

3:                                                ; preds = %0, %6
  %4 = phi i32 [ 0, %0 ], [ %7, %6 ]
  %5 = phi i32 [ 0, %0 ], [ %4, %6 ]
  br i1 %2, label %6, label %9

6:                                                ; preds = %3
  %7 = add i32 %4, %5
  br label %3

9:                                                ; preds = %3
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        # %4 has 2 uses (%5 and %7), so single-use isDeadPHICycle does not fold it.
        self.assertIn("phi i32", out)

    def test_sext_select_multi_use_arm_not_folded(self):
        """MaliInstCombiner::foldSelectOpOp (libGLES_mali.so 0x0227d910) requires
        BOTH sext arms to be single-use before hoisting select above sext.
        """
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp ogt float %1, 0.000000e+00
  %4 = fcmp ogt float %2, 0.000000e+00
  %5 = sext i1 %3 to i32
  %6 = sext i1 %4 to i32
  %7 = select i1 %3, i32 %5, i32 %6
  %8 = add i32 %5, %7
  call void @llvm.bifrost.st.uniform.i32(i32 %8, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        # %5 is multi-use (%7 and %8), so foldSelectOpOp must not hoist select i1 above sext.
        self.assertIn("sext i1", out)

    def test_sink_release_positions_operand_verified_bitcast_alignment(self):
        """_compute_sink_release_positions must not misalign deleted multi-use
        bitcasts to surviving single-use bitcasts in the same block (8c5d06e7d68d,
        6e94d979babc) or misalign fmul across deleted select chains (7bded6da4567).
        """
        pre_lines = [
            "10: ; preds = %0, %20",
            "  %11 = phi i32 [ %21, %20 ], [ %1, %0 ]",
            "  %12 = phi i32 [ %22, %20 ], [ %2, %0 ]",
            "  %13 = bitcast i32 %12 to float",
            "  %14 = bitcast i32 %11 to float",
            "  %15 = fmul float %13, %13",
            "  br i1 %3, label %16, label %20",
            "16: ; preds = %10",
            "  %17 = fmul float %14, 2.000000e+00",
            "  %18 = fmul float %13, 3.000000e+00",
            "  ret void",
        ]
        # After MALI_IC_PRE: %12 became phi float (so %13 bitcast deleted),
        # while %11 stayed phi i32 (so %14 bitcast survived as %103).
        org_lines = [
            "10: ; preds = %0, %20",
            "  %101 = phi i32 [ %21, %20 ], [ %1, %0 ]",
            "  %102 = phi float [ %22, %20 ], [ %2, %0 ]",
            "  %103 = bitcast i32 %101 to float",
            "  %104 = fmul float %102, %102",
            "  br i1 %3, label %16, label %20",
            "16: ; preds = %10",
            "  %105 = fmul float %103, 2.000000e+00",
            "  %106 = fmul float %102, 3.000000e+00",
            "  ret void",
        ]
        orig_pos, rel_pos = _compute_sink_release_positions(
            org_lines, org_lines, pre_orig_lines=pre_lines
        )
        # %103 (surviving bitcast of %101) had 1 use in pre_ir (%14 -> %17),
        # so it must NOT inherit a bogus release_pos from deleted multi-use %13.
        self.assertNotIn("%103", rel_pos)
        self.assertEqual(orig_pos.get("%103"), 2)


if __name__ == "__main__":
    unittest.main()
