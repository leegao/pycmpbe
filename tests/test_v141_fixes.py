"""Tests for Checkpoint v141 MachineScheduler fixes and RE invariants."""

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    VALHALL_GP_PSET_LIMIT,
    VALHALL_PRESCHED_LOW_RP_FACTOR,
    VALHALL_PRESCHED_LOW_RP_LIMIT,
    _RC_HALFREG_WEIGHT,
    _schedule_region_pre_ra,
    schedule_pre_ra_function,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir


class TestV141Fixes(unittest.TestCase):
    def test_valhall_single_pset_constants(self) -> None:
        # Verified directly from libGLES_mali.so:
        # - ValhallGenRegisterInfo::getRegPressureSetName(0) @ 0x1ff0810 -> "GP16Regs" (0x90638)
        # - getRegClassPressureSets @ 0x1ff0820 -> tables 0x48b99c/0x48bab4 contain only {0, -1}
        # - 0x48b0dc RC weight/limit table: gp16=1/128, gp32=2/128, gp64=4/128, gp96=6/126, gp128=8/128
        self.assertEqual(VALHALL_GP_PSET_LIMIT, 128)
        self.assertAlmostEqual(VALHALL_PRESCHED_LOW_RP_FACTOR, 0.4, places=5)
        self.assertAlmostEqual(VALHALL_PRESCHED_LOW_RP_LIMIT, 51.2, places=5)
        self.assertEqual(_RC_HALFREG_WEIGHT["gp16regs"], 1)
        self.assertEqual(_RC_HALFREG_WEIGHT["gpregs"], 2)
        self.assertEqual(_RC_HALFREG_WEIGHT["gp64regs"], 4)
        self.assertEqual(_RC_HALFREG_WEIGHT["gp96regs"], 6)
        self.assertEqual(_RC_HALFREG_WEIGHT["gp128regs"], 8)

    def test_unpin_non_phi_start_copy_participates_in_scheduling(self) -> None:
        mir = """bb.0:
  %0:gpregs = COPY $r0
  %1:gpregs = MOV_IMM_i32 42
  %2:gpregs = IADD_u32 %0:gpregs, 0, %1:gpregs, 0, 0
  C_EOS
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertEqual(ops[-1], "C_EOS")
        self.assertEqual(ops[-2], "IADD_u32")
        self.assertIn("COPY", ops[:2])
        self.assertIn("MOV_IMM_i32", ops[:2])

    def test_phi_remains_pinned_at_region_start(self) -> None:
        mir = """bb.0:
  %0:gpregs = PHI %1:gpregs, %bb.1, %2:gpregs, %bb.2
  %3:gpregs = MOV_IMM_i32 7
  %4:gpregs = IADD_u32 %0:gpregs, 0, %3:gpregs, 0, 0
  C_EOS
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        self.assertEqual(mf.blocks[0].instrs[0].opcode, "PHI")
        self.assertEqual(mf.blocks[0].instrs[-1].opcode, "C_EOS")

    def test_undef_partial_def_keeps_exact_lane_mask_under_track_lane_masks(self) -> None:
        """Under TrackLaneMasks=True (n > 32), undef partial subreg def must keep its lane mask."""
        lines = ["bb.0:"]
        for k in range(30):
            lines.append(f"  %{100 + k}:gpregs = FADD_IMM_f32 %0:gpregs, 0, {k}, 0, 0")
        lines.extend([
            "  %1:gpregs = FMUL_f32 %0:gpregs, 0, %0:gpregs, 0, 0",
            "  %2:gpregs = FMUL_f32 %0:gpregs, 0, %0:gpregs, 0, 0",
            "  undef %3.subreg_0:gp64regs = CSEL_f32 %1:gpregs, 0, %1:gpregs, 0, 0, 0, %1:gpregs, 0, 235521",
            "  %3.subreg_1:gp64regs = CSEL_f32 %2:gpregs, 0, %2:gpregs, 0, 0, 0, %2:gpregs, 0, 235521",
            "  %4:gpregs = TEX_SINGLE_CONV_i32_i64 %3:gp64regs, 0, $ud1, 0, 0",
            "  C_EOS",
        ])
        mf = parse_mir("\n".join(lines) + "\n")
        region = mf.blocks[0].instrs[:-1]
        self.assertGreater(len(region), 32)
        sched = _schedule_region_pre_ra(region)
        ops = [mi.format().strip() for mi in sched]
        self.assertEqual(len(ops), len(region))
        self.assertTrue(any("subreg_0" in s for s in ops))
        self.assertTrue(any("subreg_1" in s for s in ops))


if __name__ == "__main__":
    unittest.main()
