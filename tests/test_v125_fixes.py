"""Checkpoint v125 regression tests: two-step PHIElimination, TwoAddress tied-defs,
MachineScheduler VARYING_MODE_UPDATE barrier, IndVarSimplify exit-value placement,
and RegisterCoalescer gp192regs / subreg coalescing."""

import glob
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_phi_elimination,
    run_two_address_instruction_pass,
    run_register_coalescer,
)


class TestV125Fixes(unittest.TestCase):
    def test_two_step_phi_elimination_and_hwm(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 1, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  %2:gpregs = PHI %0:gpregs, %bb.0
  %3:gpregs = PHI %1:gpregs, %bb.0
  C_EOS
# End machine code for function __start."""
        out, changed = run_phi_elimination(mir, min_next_vreg=100)
        self.assertTrue(changed)
        self.assertIn("%100:gpregs = COPY %0:gpregs", out)
        self.assertIn("%101:gpregs = COPY %1:gpregs", out)
        # Reverse PHI order at bb.1 begin
        idx_3 = out.index("%3:gpregs = COPY %101:gpregs")
        idx_2 = out.index("%2:gpregs = COPY %100:gpregs")
        self.assertLess(idx_3, idx_2)

    def test_two_address_tied_def_rewrite(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = ATEST_XXHX %0:gpregs(tied-def 0), 0, 0
  C_EOS
# End machine code for function __start."""
        out, changed = run_two_address_instruction_pass(mir)
        self.assertTrue(changed)
        self.assertIn("%1:gpregs = COPY %0:gpregs", out)
        self.assertIn("ATEST_XXHX %1:gpregs(tied-def 0)", out)

    def test_d272acbc_exact_through_valhall_unspiller(self) -> None:
        spv = glob.glob("shaders/sweep-200/d272acbc*.spv")[0]
        res = compare_waterfall(spv, stop_at="ValhallUnspiller")
        self.assertTrue(res.comparisons[-1].matched, f"d272acbc diverged at {res.comparisons[-1].stage_label}")

    def test_d3563552_exact_through_valhall_unspiller(self) -> None:
        spv = glob.glob("shaders/sweep-200/d3563552*.spv")[0]
        res = compare_waterfall(spv, stop_at="ValhallUnspiller")
        self.assertTrue(res.comparisons[-1].matched, f"d3563552 diverged at {res.comparisons[-1].stage_label}")

    def test_d0fb34a5_exact_through_live_intervals(self) -> None:
        spv = glob.glob("shaders/sweep-200/d0fb34a5*.spv")[0]
        res = compare_waterfall(spv, stop_at="LiveIntervals")
        diffs = [c.stage_label for c in res.comparisons if not c.matched]
        self.assertEqual(diffs, [], f"d0fb34a5 diverged before LiveIntervals: {diffs[:3]}")

    def test_d0e74f88_exact_through_live_intervals(self) -> None:
        spv = glob.glob("shaders/sweep-200/d0e74f88*.spv")[0]
        res = compare_waterfall(spv, stop_at="LiveIntervals")
        diffs = [c.stage_label for c in res.comparisons if not c.matched]
        self.assertEqual(diffs, [], f"d0e74f88 diverged before LiveIntervals: {diffs[:3]}")


if __name__ == "__main__":
    unittest.main()
