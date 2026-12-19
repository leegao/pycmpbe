"""Regression tests for Checkpoint v142 Valhall pre-RA MachineScheduler fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    _is_fragment_mf,
    _sched_edge_latency,
    _subreg_lane_mask,
    schedule_pre_ra_function,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir


class TestV142MachineSchedulerFixes(unittest.TestCase):
    def test_halfreg_lane_mask_decoding(self) -> None:
        self.assertEqual(_subreg_lane_mask("halfreg_0"), 0x1)
        self.assertEqual(_subreg_lane_mask("halfreg_1"), 0x2)
        self.assertEqual(_subreg_lane_mask("halfreg_2"), 0x4)
        self.assertEqual(_subreg_lane_mask("halfreg_3"), 0x8)
        self.assertEqual(_subreg_lane_mask("subreg_0"), 0x3)
        self.assertEqual(_subreg_lane_mask("subreg_1"), 0xC)

    def test_load_latency_stage_gating(self) -> None:
        mir_frag = """bb.0:
  %0:gp64regs = COPY $d0
  %1:gpregs = LOAD_i32 %0:gp64regs, 0, 0, 0, 0
  BLEND_FRAG_TERM_XXXH_v4f32 %1:gpregs, 0, $blenddescriptor0, 0, %bb.1, 0, $h120
"""
        mf_frag = parse_mir(mir_frag)
        self.assertTrue(_is_fragment_mf(mf_frag))
        load_mi = mf_frag.blocks[0].instrs[1]
        self.assertEqual(_sched_edge_latency(load_mi, True, is_fragment=True), 1)
        self.assertEqual(_sched_edge_latency(load_mi, True, is_fragment=False), 5)

        mir_comp = """bb.0:
  %0:gp64regs = COPY $d0
  %1:gpregs = LOAD_i32 %0:gp64regs, 0, 0, 0, 0
  STORE_i32 %1:gpregs, 0, %0:gp64regs, 0, 0, 0, 0
  C_EOS
"""
        mf_comp = parse_mir(mir_comp)
        self.assertFalse(_is_fragment_mf(mf_comp))

    def test_copy_constrain_defers_src_def_after_dst_war_use(self) -> None:
        mir = """bb.0:
  liveins: $r0, $r1, $r2, $r3, $r4
  %10:gpregs = COPY $r0
  %11:gpregs = COPY $r1
  %12:gpregs = COPY $r2
  %13:gpregs = COPY $r3
  %20:gpregs = COPY $r4
  %1:gpregs = FADD_f32 %10:gpregs, 0, %11:gpregs, 0, 0
  %2:gpregs = FMUL_f32 %12:gpregs, 0, %13:gpregs, 0, 0
  %3:gpregs = FADD_f32 %20:gpregs, 0, %2:gpregs, 0, 0
  %4:gpregs = FMUL_f32 %3:gpregs, 0, %10:gpregs, 0, 0
  %20:gpregs = COPY %1:gpregs
  C_EOS implicit %4:gpregs, implicit %20:gpregs
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [m.format().strip() for m in mf.blocks[0].instrs]
        idx_use = next(i for i, s in enumerate(ops) if "%3:gpregs =" in s)
        idx_def = next(i for i, s in enumerate(ops) if "%1:gpregs =" in s)
        idx_cpy = next(i for i, s in enumerate(ops) if "%20:gpregs = COPY %1:gpregs" in s)
        # CopyConstrain::apply adds WAR-use (%3) -> src-def (%1) order edge
        # so %1 is scheduled after %3 and before the COPY.
        self.assertLess(idx_use, idx_def)
        self.assertLess(idx_def, idx_cpy)

    def test_release_pred_propagates_bot_ready_cycle(self) -> None:
        mir = """bb.0:
  %1:gp64regs = COPY $d0
  %2:gpregs = TEX_SINGLE_CONV_i32_i64 %1:gp64regs, 0, $ud0, 0, 0
  %3:gpregs = FADD_f32 %2:gpregs, 0, %2:gpregs, 0, 0
  %4:gpregs = FMUL_f32 %10:gpregs, 0, %11:gpregs, 0, 0
  %5:gpregs = FADD_f32 %3:gpregs, 0, %4:gpregs, 0, 0
  BRANCH %5:gpregs, 0, %bb.1, 0, 0
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [m.format().strip() for m in mf.blocks[0].instrs]
        idx_tex = next(i for i, s in enumerate(ops) if "TEX_SINGLE_CONV" in s)
        idx_fmul = next(i for i, s in enumerate(ops) if "%4:gpregs =" in s)
        # TEX_SINGLE_CONV has latency 5; BotReadyCycle propagation schedules it before %4.
        self.assertLess(idx_tex, idx_fmul)


if __name__ == "__main__":
    unittest.main()
