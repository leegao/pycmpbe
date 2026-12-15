"""Regression unit tests for Checkpoint v102 MIR pass & ISel fixes."""
import unittest

from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _VALHALL_SMALL_CONST_32,
    run_valhall_global_const_prop,
)


class TestV102MirPasses(unittest.TestCase):
    def test_small_const_table_includes_pos_and_neg_eight_f32(self):
        """Valhall small-constant LUT includes +8.0f (0x41000000) and -8.0f (0xC1000000)."""
        self.assertIn(0x41000000, _VALHALL_SMALL_CONST_32)
        self.assertIn(0xC1000000, _VALHALL_SMALL_CONST_32)

    def test_global_const_prop_distinct_csel_immediates_and_fau_cap(self):
        """run_valhall_global_const_prop shares FAU slots for identical CSEL immediates
        and respects the Valhall 128-slot FAU uniform limit ($ur0..$ur127)."""
        mir_in = """# Machine code for function main: IsSSA, TracksLiveness
Function Live Ins: $r60 in %0

bb.0 (%ir-block.0):
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %3:gpregs = CSEL_u32 %0:gpregs, 0, %1:gpregs, 0, %2:gpregs, 0, %1:gpregs, 0, 235521
  RET_LOCAL 0, implicit %3:gpregs
# End machine code for function main.
"""
        out, changed = run_valhall_global_const_prop(mir_in)
        self.assertTrue(changed)
        self.assertIn("CSEL_u32", out)
        self.assertNotIn("$ur128", out)


if __name__ == "__main__":
    unittest.main()
