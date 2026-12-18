"""Unit tests for Checkpoint v119 ValhallPreRAScheduler & ValhallUnspiller fixes.

Covers:
  1. `post_ra_passes.py`: `gp16regs` odd-half sub-word allocation (`$h{2*r+1}`) sharing
     a 32-bit register with a `.halfreg_0`-only `gpregs` vreg (closes `dd1a6ee7` bb.0).
  2. `post_ra_passes.py`: `PSEUDO_CALL_*` `implicit-def` call-clobber intervals,
     `REG_SEQUENCE` hint call-clobber guard, and backward super-register `liveins`
     owner propagation across MRT blend-call blocks (`d845dfb3` bb.1-bb.3).
  3. `mi_scheduler.py`: post-PHI merge-block scheduling advancing past leading PHIs
     and scheduling higher-height roots ahead of lower-height roots (`d0625ed6` bb.2).
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    _rewrite_virt_regs_on_mf,
    _run_greedy_ra_core,
    run_valhall_unspiller,
)


class TestV119Fixes(unittest.TestCase):
    def test_gp16regs_odd_half_subword_allocation(self) -> None:
        """A gp16regs vreg shares the odd half ($h{2r+1}) of a .halfreg_0-only gpregs vreg."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = LD_PKA_i8 $ur0, 0, $ur1, 0, 0
  %1:gpregs = MOV_IMM_i32 1, 0, 0
  %2:gpregs = MOV_IMM_i32 2, 0, 0
  %3:gp16regs = MOV_IMM_i16 3, 0, 0
  %4:gpregs = S8_TO_S32_XH %0.halfreg_0:gpregs, 0, 0
  $r0 = COPY %4:gpregs
  $r1 = COPY %1:gpregs
  $r2 = COPY %2:gpregs
  C_EOS 0
# End machine code for function __start.
"""
        # Test greedy RA directly without pre-RA scheduling, which otherwise sinks the
        # dead MOV_IMM_i16 below S8_TO_S32_XH after %0 has already been killed.
        mf = parse_mir(mir)
        vreg_to_phys, spilled_vregs, reg_seqs, coalesced_reg_seqs, implicit_defs = _run_greedy_ra_core(
            mf, run_phi_elim=True, run_sched=False
        )
        _rewrite_virt_regs_on_mf(
            mf,
            vreg_to_phys,
            spilled_vregs,
            reg_seqs,
            coalesced_reg_seqs,
            implicit_defs,
            add_novregs=True,
        )
        out = format_mir(mf)
        # %0 is only used via .halfreg_0, so %3 (gp16regs) can share the odd half $h1
        self.assertIn("renamable $h1 = MOV_IMM_i16", out)

    def test_mrt_call_clobber_forces_callee_saved_q24_and_liveins(self) -> None:
        """A gp128regs REG_SEQUENCE live across PSEUDO_CALL_BLEND_IND_i32 must use $q24, not $q0."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h120 in %0, $h123 in %1
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $h120, $h123
  %0:gp16hiregs = COPY $h120
  %1:gp16hiregs = COPY $h123
  %2:gpregs = MOV_IMM_i32 1, 0, 0
  %3:gpregs = MOV_IMM_i32 2, 0, 0
  %4:gpregs = MOV_IMM_i32 3, 0, 0
  %5:gpregs = MOV_IMM_i32 4, 0, 0
  %6:gp128regs = REG_SEQUENCE %2:gpregs, %subreg.subreg_0, %3:gpregs, %subreg.subreg_1, %4:gpregs, %subreg.subreg_2, %5:gpregs, %subreg.subreg_3
  %7:gpregs = MOV_IMM_i32 5, 0, 0
  %8:gpregs = MOV_IMM_i32 6, 0, 0
  %9:gpregs = MOV_IMM_i32 7, 0, 0
  %10:gpregs = MOV_IMM_i32 8, 0, 0
  %11:gp128regs = REG_SEQUENCE %7:gpregs, %subreg.subreg_0, %8:gpregs, %subreg.subreg_1, %9:gpregs, %subreg.subreg_2, %10:gpregs, %subreg.subreg_3
  BLEND_FRAG_TERM_XXXH_v4f32 %11:gp128regs, 0, $blenddescriptor0, 0, %bb.2, 0, %0:gp16hiregs, 0, 52256770, implicit %1:gp16hiregs :: (store (s8) into Dependency)
bb.1 (%ir-block.0, address-taken):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  $q0 = COPY %11:gp128regs
  $h120 = COPY %0:gp16hiregs
  $h123 = COPY %1:gp16hiregs
  PSEUDO_CALL_BLEND_IND_i32 $blenddescriptor0w1, 0, 0, implicit-def $r54, implicit-def $d26, implicit-def $r0, implicit-def $r1, implicit-def $r2, implicit-def $r3, implicit-def $r4, implicit-def $r5, implicit-def $r6, implicit-def $r7, implicit-def $r8, implicit-def $r9, implicit-def $r10, implicit-def $r11, implicit-def $r12, implicit-def $r13, implicit-def $r14, implicit-def $r15, implicit $q0, implicit $h120, implicit $h123
bb.2 (%ir-block.0, address-taken):
; predecessors: %bb.0, %bb.1
  successors: %bb.3(0x80000000); %bb.3(100.00%)
  BLEND_FRAG_TERM_XXXH_v4f32 %6:gp128regs, 0, $blenddescriptor1, 0, %bb.3, 0, %0:gp16hiregs, 0, 24479883267, implicit %1:gp16hiregs :: (store (s8) into Dependency)
bb.3 (%ir-block.0, address-taken):
; predecessors: %bb.2
  $q0 = COPY %6:gp128regs
  $h120 = COPY %0:gp16hiregs
  $h123 = COPY %1:gp16hiregs
  PSEUDO_CALL_BLEND_IND_NORET_i32 $blenddescriptor1w1, 0, 0, implicit-def $r54, implicit-def $d26, implicit-def $r0, implicit-def $r1, implicit-def $r2, implicit-def $r3, implicit-def $r4, implicit-def $r5, implicit-def $r6, implicit-def $r7, implicit-def $r8, implicit-def $r9, implicit-def $r10, implicit-def $r11, implicit-def $r12, implicit-def $r13, implicit-def $r14, implicit-def $r15, implicit $q0, implicit $h120, implicit $h123
# End machine code for function __start.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        self.assertIn("$q24:0x00000000000000FF", out)
        self.assertIn("BLEND_FRAG_TERM_XXXH_v4f32 renamable $q24", out)
        self.assertIn("$q0 = COPY killed renamable $q24", out)

    def test_post_phi_merge_block_schedules_higher_height_root_first(self) -> None:
        """In a post-PHI blend merge block, schedule_pre_ra_function advances past PHIs."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  %2:gpregs = PHI %0:gpregs, %bb.0
  %3:gpregs = MOV_IMM_i32 3, 0, 0
  %4:gpregs = CSEL_u32 %2:gpregs, 0, %3:gpregs, 0, 0, 0, %2:gpregs, 0, 0
  %5:gpregs = FADD_f32 %2:gpregs, 0, %1:gpregs, 0, 0
  %6:gpregs = FMUL_f32 %5:gpregs, 0, %5:gpregs, 0, 0
  %7:gpregs = FMUL_f32 %6:gpregs, 0, %6:gpregs, 0, 0
  %8:gpregs = FMUL_f32 %7:gpregs, 0, %7:gpregs, 0, 0
  BLEND_FRAG_TERM_XXXH_v4f32 %8:gpregs, 0, $blenddescriptor0, 0, %bb.1, 0, %4:gpregs, 0, 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        changed = schedule_pre_ra_function(mf)
        self.assertTrue(changed)
        ops = [m.opcode for m in mf.blocks[1].instrs]
        # PHI stays pinned at index 0; FADD_f32 (height >= 3) is scheduled before CSEL_u32
        self.assertEqual(ops[0], "PHI")
        self.assertLess(ops.index("FADD_f32"), ops.index("CSEL_u32"))


if __name__ == "__main__":
    unittest.main()
