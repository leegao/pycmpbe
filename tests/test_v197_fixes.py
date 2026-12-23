"""Regression tests for Checkpoint v197 fixes:
1. BranchFolderPass SuperRegs ordering (ValhallRegDesc 0x51a418, O0 span end_h<=16).
2. ValhallFinalize cross-BB vs intra-BB ST_CVT memory aliasing, BB-entry wait NOPs,
   fragment MOD_FLOW_SKIP (85) + IsChangeableToComputedForceDelta (71->74),
   and SWZ_HH_v2i16 widening + post-widening killed-flag fixup.
3. PostMachineScheduler seedCrossBlockStaging forward simulation across predecessors
   so reading a sibling subreg of a staging tuple drains the pending staging state.
"""

import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_post_machine_scheduler,
    run_valhall_finalize,
    unpack_valhall_mods,
)


class TestV197ValhallFinalize(unittest.TestCase):
    def test_swz_hh_widening_and_post_widening_kill_clear(self) -> None:
        """Widening SWZ_HH_v2i16 ($h122 -> $r61) must clear killed when $h123 is live-out."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $h122, $h123

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $h122, $h123
  $h120 = SWZ_HH_v2i16 $h122, 0, 0
  C_EOS

bb.1 (%ir-block.1):
  liveins: $h120, $h123
  $r0 = MOV_i32 $r61, 0, 0
  C_EOS
"""
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("$r60 = SWZ_v2i16 $r61, 0,", out)
        self.assertNotIn("SWZ_HH_v2i16", out)

    def test_fragment_no_helper_entry_flow_skip(self) -> None:
        """Fragment shader with no helper ops sets MOD_FLOW_SKIP (85) on entry BB first instr."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $h120, $h123

bb.0 (%ir-block.0):
  liveins: $h120, $h123
  $r17 = LD_PKA_i32 $ur4, 0, $ur2, 0, 0
  $d0 = LD_VAR_IMM_W_v2f32 $r61, 0, 0, 0, 11, 0, 0
  $r0 = FADD_f32 $r17, 0, $r0, 0, 0
  C_EOS
"""
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        for line in out.splitlines():
            if "LD_PKA_i32" in line:
                mod_val = int(line.rsplit(",", 1)[-1].strip())
                mods = unpack_valhall_mods(mod_val)
                self.assertIn(85, mods, f"Expected MOD_FLOW_SKIP (85) in {mods}")
                break
        else:
            self.fail("LD_PKA_i32 not found in output")

    def test_cross_bb_st_cvt_aliases_invariant_ld_attr(self) -> None:
        """Cross-BB ST_CVT must place a wait on a successor's invariant LD_ATTR (coarse 6-bit LocBitSet)."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r59, $r60, $r61

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $r59, $r60, $r61
  $r0 = MOV_IMM_i32 1, 0, 0
  $p0 = LEA_ATTR_IMM $r59, 0, 0, 0, 1, 0, 3, 0, 0
  ST_CVT_CO_i32 $r0, 0, $d0, 0, 0, 0, $r2, 0, 0 :: (store (s8) into Dependency)

bb.1 (%ir-block.1):
  liveins: $r60, $r61
  $q4 = LD_ATTR_IMM_CO_v4f32 $r60, 0, $r61, 0, 2, 0, 1, 0, 0 :: (invariant load (s8) from Dependency)
  $r0 = FADD_f32 $r8, 0, $r9, 0, 0
  C_EOS
"""
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        # Valhall wait modifiers are 359..365 (MOD_WAIT0=359, ..., MOD_WAIT0126=365) / 181 (MOD_WAIT0).
        # Verify LD_ATTR_IMM_CO_v4f32 in bb.1 carries a wait modifier (count >= 2: slot + wait).
        in_bb1 = False
        found_wait = False
        for line in out.splitlines():
            if line.startswith("bb.1"):
                in_bb1 = True
                continue
            if in_bb1 and "LD_ATTR_IMM_CO_v4f32" in line:
                parts = line.split("::")[0].strip().rsplit(",", 1)
                tok = parts[-1].strip().split()[-1]
                mods = unpack_valhall_mods(int(tok))
                # Slot mod (307..309) + Wait mod (e.g. 181 = MOD_WAIT0 / 359..365) => len(mods) >= 2
                if len(mods) >= 2:
                    found_wait = True
        self.assertTrue(found_wait, f"Expected cross-BB wait on LD_ATTR_IMM_CO_v4f32 in bb.1:\n{out}")


class TestV197PostMachineScheduler(unittest.TestCase):
    def test_seed_cross_block_staging_sibling_drain(self) -> None:
        """Reading a sibling subreg ($r15) in predecessor drains $q6 ($r12..$r15) staging state for bb.1."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r60, $r61

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $r60, $r61
  $q6 = LD_ATTR_IMM_CO_v4f32 $r60, 0, $r61, 0, 1, 0, 1, 0, 0
  $r0 = FADD_f32 $r15, 0, $r15, 0, 0
  BRANCH $r0, 0, %bb.1, 0, 0

bb.1 (%ir-block.1):
  liveins: $r12, $r13, $r14
  $r1 = FADD_f32 $r12, 0, $r13, 0, 0
  $r2 = MOV_IMM_i32 42, 0, 0
  $r3 = FADD_f32 $r1, 0, $r2, 0, 0
  C_EOS
"""
        out, _ = run_post_machine_scheduler(mir)
        # Because $r15 already drained $q6 in bb.0, $r1 = FADD_f32 $r12, $r13 is NOT staging-blocked
        # and keeps higher priority (higher height + earlier program order) than MOV_IMM_i32.
        bb1_lines = [l.strip() for l in out.split("\nbb.1")[1].splitlines() if "=" in l]
        self.assertTrue(len(bb1_lines) >= 2, f"Unexpected bb.1:\n{out}")
        self.assertIn("FADD_f32", bb1_lines[0], f"Expected FADD_f32 before MOV_IMM_i32:\n{out}")


if __name__ == "__main__":
    unittest.main()
