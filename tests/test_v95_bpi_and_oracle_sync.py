"""Checkpoint v95 regression tests: updated oracle sync, BranchProbabilityInfo,
MaliCodeGenPrepare cross-block i1 slot shifts, ld.attr scalarization slot shifts,
and mali_r54p3_cmpbe.tools.diff_isel CLI helpers.
"""
from __future__ import annotations

import os
import unittest

from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import MOD_SLOT1, MOD_WAIT01
from mali_r54p3_cmpbe.tools.diff_isel import resolve_shader_path


class TestV95BPIAndOracleSync(unittest.TestCase):
    def test_valhall_finalize_slot1_wait01_constants(self) -> None:
        """Updated oracle r54p3 emits .slot1 (308) and .wait01 (359) rather than .slot2/.wait02."""
        self.assertEqual(MOD_SLOT1, 308)
        self.assertEqual(MOD_WAIT01, 359)

    def test_bpi_loop_backedge_and_bit_test_exclusion(self) -> None:
        """calcLoopBranchHeuristics (0x7c000000/0x04000000) and bit-test exclusion (0x40000000/0x40000000)."""
        llvm_ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = and i32 %1, 4
  %3 = icmp eq i32 %2, 0
  br i1 %3, label %4, label %8

4:                                                ; preds = %0, %4
  %5 = phi i32 [ 0, %0 ], [ %6, %4 ]
  %6 = add i32 %5, 1
  %7 = icmp slt i32 %6, 10
  br i1 %7, label %4, label %8

8:                                                ; preds = %4, %0
  ret void
}
"""
        _, snaps = run_mir_pipeline(
            llvm_ir,
            pass_sequence=["ValhallDAGToDAGISel"],
            stop_at="ValhallDAGToDAGISel",
        )
        mir = snaps[0].mir_text
        # Bit-test (x & 4) == 0 is excluded from calcZeroHeuristics -> 50%/50%
        self.assertIn("%bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)", mir)
        # Natural loop backedge -> 96.88% / 3.12%
        self.assertIn("%bb.1(0x7c000000), %bb.2(0x04000000); %bb.1(96.88%), %bb.2(3.12%)", mir)

    def test_mali_cgp_cross_block_i1_promotion_weight_and_slot_shift(self) -> None:
        """Cross-block i1 `or i1` gets promoted to i32 by MaliCodeGenPrepare (+2 def BB, +1 use BB) and 62.50%/37.50%."""
        llvm_ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = icmp eq i32 %1, 0
  %3 = icmp eq i32 %1, 1
  %4 = or i1 %2, %3
  br label %5

5:                                                ; preds = %0
  br i1 %4, label %6, label %7

6:                                                ; preds = %5
  ret void

7:                                                ; preds = %5
  ret void
}
"""
        _, snaps = run_mir_pipeline(
            llvm_ir,
            pass_sequence=["ValhallDAGToDAGISel"],
            stop_at="ValhallDAGToDAGISel",
        )
        mir = snaps[0].mir_text
        # Def BB0 adds +2 slots -> bb.1 is %ir-block.7; non-PHI use in BB1 adds +1 -> bb.2 is %ir-block.9
        self.assertIn("bb.1 (%ir-block.7):", mir)
        self.assertIn("bb.2 (%ir-block.9):", mir)
        self.assertIn("%bb.2(0x50000000), %bb.3(0x30000000); %bb.2(62.50%), %bb.3(37.50%)", mir)

    def test_diff_isel_resolve_shader_path(self) -> None:
        """diff_isel.resolve_shader_path resolves both prefix and explicit path."""
        p = resolve_shader_path("d0625ed6", "shaders/sweep-200")
        if os.path.isdir("shaders/sweep-200"):
            self.assertIsNotNone(p)
            self.assertTrue(p.endswith(".spv"))
            self.assertEqual(resolve_shader_path(p, "shaders/sweep-200"), p)


if __name__ == "__main__":
    unittest.main()
