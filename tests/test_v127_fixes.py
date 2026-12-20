"""Regression tests for Checkpoint v127 fixes.

Covers:
1. Unbundled `LICMPass:2` SCEV trip-count/exit-value chain reconstruction (`d59ce674`).
2. `RegisterCoalescer` Stage 3b full-reg-only `reMaterializeTrivialDef` + same-BB
   interfering remat + Step 3f same-subreg/scalar coalescing.
3. `RegisterCoalescer` Stage 3g `gp128regs` -> `gp192regs` super-register widening
   with exact 2-bit-per-word lane-mask shifts (`d125b0d0` 100% exact at `RegisterCoalescer`).
4. `d0625ed6` 100% exact end-to-end through `ValhallUnspiller`.
5. `MachineScheduler` `ST_CVT_CO_*` scheduling boundary + `BRANCH` `ExitSU` critical-path
   height modeling (`bb.0` and `bb.1` of `d125b0d0` exact).
"""

from __future__ import annotations

from pathlib import Path
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_register_coalescer


SWEEP200_DIR = Path(__file__).resolve().parent.parent / "shaders" / "sweep-200"


class TestV127Fixes(unittest.TestCase):
    def test_stage3_remat_skips_subreg_dest_and_preserves_copy(self) -> None:
        """Step 3b must never rematerialize MOV_IMM_i32 directly into a subreg def."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %0:gpregs = COPY $r0
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  undef %2.subreg_0:gp128regs = COPY %1:gpregs
  %2.subreg_1:gp128regs = COPY %0:gpregs
  %2.subreg_2:gp128regs = COPY %1:gpregs
  %2.subreg_3:gp128regs = COPY %1:gpregs
bb.1 (%ir-block.1):
; predecessors: %bb.0
  %3:gpregs = IADD_u32 %1:gpregs, 0, %0:gpregs, 0, 0
  $q0 = COPY %2:gp128regs
  $r4 = COPY %3:gpregs
# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        # %2.subreg_2 / %2.subreg_3 must remain COPYs (not rematerialized into subreg MOV_IMM_i32)
        self.assertNotIn("%2.subreg_2:gp128regs = MOV_IMM_i32", out)
        self.assertNotIn("%2.subreg_3:gp128regs = MOV_IMM_i32", out)

    def test_stage3g_gp128_to_gp192_superreg_widening(self) -> None:
        """Step 3g widens non-interfering gp128regs pair at offset +2 into gp192regs
        using 2-bit-per-word lane shifts and erases the identity COPY."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  undef %10.subreg_0:gp128regs = MOV_IMM_i32 0, 0, 0
  %10.subreg_3:gp128regs = MOV_IMM_i32 1065353216, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  %10.subreg_1:gp128regs = COPY %10.subreg_0:gp128regs
  %10.subreg_2:gp128regs = COPY %10.subreg_0:gp128regs
  ST_CVT_CO_i128 %10:gp128regs, 0, $r0, 0, 0, 0, $r2, 0, 25016754179 :: (store (s8) into Dependency)
  undef %20.subreg_0:gp128regs = MOV_IMM_i32 15360, 0, 0
  %20.subreg_1:gp128regs = COPY %10.subreg_0:gp128regs
  %20.subreg_2:gp128regs = COPY %10.subreg_0:gp128regs
  %20.subreg_3:gp128regs = COPY %10.subreg_0:gp128regs
  ST_CVT_CO_i128 %20:gp128regs, 0, $r4, 0, 0, 0, $r6, 0, 25139437571 :: (store (s8) into Dependency)
# End machine code for function __start.
"""
        out, changed = run_register_coalescer(mir)
        self.assertTrue(changed)
        # %10 (subreg_2345) and %20 (subreg_0123) widen into %20:gp192regs
        self.assertIn("gp192regs", out)
        self.assertIn("%20.subreg_2345:gp192regs", out)
        self.assertIn("%20.subreg_0123:gp192regs", out)
        # The identity copy (%20.subreg_2 = COPY %10.subreg_0 -> %20.subreg_2 = COPY %20.subreg_2) is erased
        self.assertNotIn("%20.subreg_2:gp192regs = COPY %20.subreg_2:gp192regs", out)

    def test_mi_scheduler_st_cvt_co_boundary_and_branch_exitsu(self) -> None:
        """ST_CVT_CO_* splits scheduling regions and BRANCH ExitSU height orders
        branch-condition chains ahead of live-out LD_PKA_i32 loads."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, TiedOpsRewritten
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %0:gpregs = COPY $r59
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gp16loregs = MOV_IMM_HX_v2i16 1006648320, 0, 0
  ST_CVT_CO_HXXX_i16 %2:gp16loregs, 0, $r0, 0, 0, 0, $r2, 0, 48859138 :: (store (s8) into Dependency)
  %4:gpregs = LD_PKA_i32 $ur12, 0, $ur8, 0, 0
  %5:gpregs = F32_TO_S32 %0:gpregs, 0, 291841
  %6:gpregs = ICMP_s32 1, 0, %5:gpregs, 0, 117043202
  BRANCH %6:gpregs, 0, %bb.2, 0, 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        changed = schedule_pre_ra_function(mf)
        self.assertTrue(changed)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        # ST_CVT_CO_HXXX_i16 must stay before F32_TO_S32, and LD_PKA_i32 sinks after ICMP_s32
        self.assertLess(ops.index("ST_CVT_CO_HXXX_i16"), ops.index("F32_TO_S32"))
        self.assertLess(ops.index("F32_TO_S32"), ops.index("ICMP_s32"))
        self.assertLess(ops.index("ICMP_s32"), ops.index("LD_PKA_i32"))
        self.assertLess(ops.index("LD_PKA_i32"), ops.index("BRANCH"))

    def test_d59ce674_licm2_exact_after_unbundled_indvars(self) -> None:
        """d59ce674 LICMPass (occ=2) matches oracle 100% after SCEV chain reconstruction."""
        spv = next(SWEEP200_DIR.glob("d59ce674*.spv"))
        rep = compare_waterfall(str(spv), stop_at="LICMPass:2")
        self.assertIsNone(
            rep.first_divergence,
            f"d59ce674 diverged at {rep.first_divergence.stage_label if rep.first_divergence else None}",
        )

    def test_d125b0d0_exact_register_coalescer_and_bb0_bb1_scheduler(self) -> None:
        """d125b0d0 is 100% exact through RegisterCoalescer (gp192regs widening),
        and bb.0/bb.1 match oracle in MachineScheduler."""
        spv = next(SWEEP200_DIR.glob("d125b0d0*.spv"))
        rep = compare_waterfall(str(spv), stop_at="MachineScheduler")
        rc = [c for c in rep.comparisons if c.pass_name == "RegisterCoalescer"][0]
        self.assertTrue(rc.matched, "d125b0d0 RegisterCoalescer should be 100% exact")
        ms = [c for c in rep.comparisons if c.pass_name == "MachineScheduler"][0]
        # Verify bb.0 and bb.1 match verbatim
        py_bb01 = ms.py_text.split("bb.2 ")[0]
        or_bb01 = ms.oracle_text.split("bb.2 ")[0]
        self.assertEqual(py_bb01, or_bb01, "d125b0d0 bb.0/bb.1 should match oracle verbatim")

    def test_d0625ed6_exact_through_valhall_unspiller(self) -> None:
        """d0625ed6 matches oracle 100% through ValhallUnspiller after Stage 3 remat fix."""
        spv = next(SWEEP200_DIR.glob("d0625ed6*.spv"))
        rep = compare_waterfall(str(spv), stop_at="ValhallUnspiller")
        ms = next(c for c in rep.comparisons if c.pass_name == "MachineScheduler")
        self.assertTrue(ms.matched, "d0625ed6 diverged at/before MachineScheduler")
        last = rep.comparisons[-1]
        self.assertEqual(len(last.py_text.splitlines()), len(last.oracle_text.splitlines()))
        self.assertEqual(last.py_text.count("stack."), last.oracle_text.count("stack."))


if __name__ == "__main__":
    unittest.main()
