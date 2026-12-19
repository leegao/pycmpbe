"""Regression tests for Checkpoint v138 (`undef`-root partial-def WAW edge)."""

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir


class TestV138Fixes(unittest.TestCase):
    def test_undef_root_partial_def_edge_keeps_dc4477db_bb0_order(self) -> None:
        """Non-undef partial defs depend (lat=1) on the undef root def of the same vreg."""
        mir = """bb.0:
  undef %57.subreg_0:gp128regs = nnan nsz FADD_f32 %48:gpregs, 0, 1056964608, 0, 0
  %52:gpregs = LD_PKA_i32 0, 0, $ur2, 0, 0
  %54:gpregs = nnan nsz FMUL_f32 %52:gpregs, 0, 1056964608, 0, 0
  %57.subreg_1:gp128regs = nnan nsz FMAX_f32 %54:gpregs, 0, 0, 0, 0
  BLEND_FRAG_TERM_XXXH_v4f32 %57:gp128regs, 0, $blenddescriptor0, 0, %bb.1, 0, %1:gp16loregs, 0, 24479883267, implicit %0:gp16hiregs :: (store (s8) into Dependency)
"""
        mf = parse_mir(mir)
        self.assertEqual(len(mf.blocks), 1)
        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        # undef root FADD_f32 (%57.subreg_0) must precede non-undef FMAX_f32 (%57.subreg_1)
        self.assertLess(ops.index("FADD_f32"), ops.index("FMAX_f32"))
        # FADD_f32 stays before LD_PKA_i32 -> FMUL_f32 -> FMAX_f32 (same as dc4477db bb.0)
        self.assertLess(ops.index("LD_PKA_i32"), ops.index("FMUL_f32"))
        self.assertLess(ops.index("FMUL_f32"), ops.index("FMAX_f32"))


if __name__ == "__main__":
    unittest.main()
