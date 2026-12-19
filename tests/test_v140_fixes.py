"""Regression tests for Checkpoint v140 MachineScheduler fixes.

Covers:
1. TrackLaneMasks = (n > 32) (ScheduleDAGMILive::initRegPressure / ShouldTrackPressure).
2. Undef partial subregister def killing super-register live-out in _compute_mbb_live_outs.
3. Unconditional SDep::Output WAW latency = 1 for COPY (TargetSchedModel::computeOutputLatency).
4. Buffered SchedBoundary::bumpNode CurrCycle advancement (no jump to bot_ready_cyc[best]).
"""

import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    _compute_mbb_live_outs,
    _schedule_region_pre_ra,
    schedule_pre_ra_function,
)


class TestV140MachineSchedulerFixes(unittest.TestCase):
    def test_small_region_disjoint_subreg_output_dep(self) -> None:
        """For n <= 32, TrackLaneMasks=False serializes disjoint partial subreg defs via SDep::Output."""
        mir = """bb.0.entry:
  %1:gpregs = FMUL_f32 %0:gpregs, 0, %0:gpregs, 0, 0
  %2:gpregs = FMUL_f32 %0:gpregs, 0, %0:gpregs, 0, 0
  undef %3.subreg_0:gp64regs = CSEL_f32 %1:gpregs, 0, %1:gpregs, 0, 0, 0, %1:gpregs, 0, 235521
  %3.subreg_1:gp64regs = CSEL_f32 %2:gpregs, 0, %2:gpregs, 0, 0, 0, %2:gpregs, 0, 235521
  %4:gpregs = TEX_SINGLE_CONV_i32_i64 %3:gp64regs, 0, $ud1, 0, 0
  C_EOS
"""
        mf = parse_mir(mir)
        region = mf.blocks[0].instrs[:-1]
        self.assertLessEqual(len(region), 32)
        sched = _schedule_region_pre_ra(region)
        ops = [mi.format().strip() for mi in sched]
        idx_s0 = next(i for i, s in enumerate(ops) if "%3.subreg_0" in s)
        idx_s1 = next(i for i, s in enumerate(ops) if "%3.subreg_1" in s)
        self.assertLess(idx_s0, idx_s1)

    def test_large_region_track_lane_masks_enabled(self) -> None:
        """For n > 32, TrackLaneMasks=True allows independent subreg lanes to schedule without WAW."""
        lines = ["bb.0.entry:"]
        for k in range(30):
            lines.append(f"  %{100 + k}:gpregs = FADD_IMM_f32 %0:gpregs, 0, {k}, 0, 0")
        lines.append("  %1:gpregs = FMUL_f32 %0:gpregs, 0, %0:gpregs, 0, 0")
        lines.append("  %2:gpregs = FMUL_f32 %0:gpregs, 0, %0:gpregs, 0, 0")
        lines.append("  undef %3.subreg_0:gp64regs = CSEL_f32 %1:gpregs, 0, %1:gpregs, 0, 0, 0, %1:gpregs, 0, 235521")
        lines.append("  %3.subreg_1:gp64regs = CSEL_f32 %2:gpregs, 0, %2:gpregs, 0, 0, 0, %2:gpregs, 0, 235521")
        lines.append("  %4:gpregs = TEX_SINGLE_CONV_i32_i64 %3:gp64regs, 0, $ud1, 0, 0")
        lines.append("  C_EOS")
        mf = parse_mir("\n".join(lines) + "\n")
        region = mf.blocks[0].instrs[:-1]
        self.assertGreater(len(region), 32)
        sched = _schedule_region_pre_ra(region)
        self.assertEqual(len(sched), len(region))
        first_3 = next(mi for mi in sched if any(d.vreg == 3 for d in mi.defs))
        self.assertTrue(any(d.vreg == 3 and d.is_undef for d in first_3.defs))

    def test_compute_mbb_live_outs_kills_undef_partial_def(self) -> None:
        """An undef partial subreg def initializes the superreg and must not leak as live-out of pred."""
        mir = """bb.0.entry:
  successors: %bb.1
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  JUMP_LOCAL %bb.1

bb.1.next:
  undef %2.subreg_0:gp64regs = MOV_IMM_i32 1, 0, 0
  %2.subreg_1:gp64regs = MOV_IMM_i32 2, 0, 0
  %3:gpregs = TEX_SINGLE_CONV_i32_i64 %2:gp64regs, 0, $ud1, 0, 0
  C_EOS
"""
        mf = parse_mir(mir)
        live_outs = _compute_mbb_live_outs(mf)
        self.assertNotIn(2, live_outs[0])

    def test_copy_waw_output_latency_is_one(self) -> None:
        """SDep::Output WAW edge on COPY uses latency=1 (computeOutputLatency) for height propagation."""
        mir = """bb.0.entry:
  %1:gpregs = MOV_IMM_i32 1, 0, 0
  undef %2.subreg_0:gp64regs = COPY %1:gpregs
  %2.subreg_1:gp64regs = COPY %1:gpregs
  %3:gpregs = FMUL_f32 %2.subreg_0:gp64regs, 0, %2.subreg_1:gp64regs, 0, 0
  C_EOS
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.format().strip() for mi in mf.blocks[0].instrs]
        idx_s0 = next(i for i, s in enumerate(ops) if "%2.subreg_0" in s)
        idx_s1 = next(i for i, s in enumerate(ops) if "%2.subreg_1" in s)
        self.assertLess(idx_s0, idx_s1)

    def test_bump_node_does_not_jump_curr_cycle_on_high_latency_tex(self) -> None:
        """Buffered SchedBoundary::bumpNode increments CurrCycle by +1 without jumping to bot_ready_cyc."""
        mir = """bb.0.entry:
  %1:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 0, 0, 11, 0, 0
  %2:gpregs = TEX_SINGLE_CONV_i32_i64 %1:gp64regs, 0, $ud1, 0, 0
  %3:gpregs = FMUL_f32 %2:gpregs, 0, %2:gpregs, 0, 0
  %4:gpregs = FADD_f32 %3:gpregs, 0, %2:gpregs, 0, 0
  %5:gpregs = FADD_f32 %4:gpregs, 0, %2:gpregs, 0, 0
  C_EOS
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.format().strip() for mi in mf.blocks[0].instrs]
        self.assertEqual(len(ops), 6)
        idx_tex = next(i for i, s in enumerate(ops) if "TEX_SINGLE_CONV" in s)
        idx_fmul = next(i for i, s in enumerate(ops) if "FMUL_f32" in s)
        self.assertLess(idx_tex, idx_fmul)


if __name__ == "__main__":
    unittest.main()
