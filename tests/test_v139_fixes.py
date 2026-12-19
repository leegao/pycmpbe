"""Regression tests for Checkpoint v139: undef-root partial-def SDep::Output chaining."""

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir


class TestV139Fixes(unittest.TestCase):
    def test_undef_root_partial_def_copy_chain_height_without_stall(self) -> None:
        """Non-undef partial defs sharing an undef root chain with height lat=1 and no stall.

        Mirrors d9e7468e bb.0:
          FCMP_f32 (exit use, h=1)
          undef %44.subreg_0 = MOV_IMM_i32 0
          %44.subreg_1 = COPY %44.subreg_0   (h=2 via sub1->sub2->sub3)
          %44.subreg_2 = COPY %44.subreg_0   (h=1 via sub2->sub3, no stall)
          %44.subreg_3 = COPY %44.subreg_0   (h=0)
          BRANCH %33
        Bottom-up order should be [sub3, sub2, FCMP, sub1, MOV_IMM], placing
        FCMP_f32 between subreg_1 and subreg_2 in program order.
        """
        mir = """bb.0:
  %2:gpregs = LD_PKA_i32 $ur0, 0, $ur0, 0, 0
  %30:gpregs = LD_PKA_i32 $ur1, 0, $ur0, 0, 0
  %33:gpregs = nnan nsz contract FCMP_f32 %2:gpregs, 0, %30:gpregs, 0, 117137410
  undef %44.subreg_0:gp128regs = MOV_IMM_i32 0, 0, 0
  %44.subreg_1:gp128regs = COPY %44.subreg_0:gp128regs
  %44.subreg_2:gp128regs = COPY %44.subreg_0:gp128regs
  %44.subreg_3:gp128regs = COPY %44.subreg_0:gp128regs
  BRANCH %33:gpregs, 0, %bb.1, 0, 0

bb.1:
  C_EOS
"""
        mf = parse_mir(mir)
        self.assertEqual(len(mf.blocks), 2)
        schedule_pre_ra_function(mf)
        lines = [m.format().strip() for m in mf.blocks[0].instrs]
        idx_sub1 = next(i for i, s in enumerate(lines) if "%44.subreg_1" in s)
        idx_fcmp = next(i for i, s in enumerate(lines) if "FCMP_f32" in s)
        idx_sub2 = next(i for i, s in enumerate(lines) if "%44.subreg_2" in s)
        idx_sub3 = next(i for i, s in enumerate(lines) if "%44.subreg_3" in s)
        self.assertLess(idx_sub1, idx_fcmp, lines)
        self.assertLess(idx_fcmp, idx_sub2, lines)
        self.assertLess(idx_sub2, idx_sub3, lines)


if __name__ == "__main__":
    unittest.main()
