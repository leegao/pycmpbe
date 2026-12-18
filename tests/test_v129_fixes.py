"""Regression tests for Checkpoint v129 RegisterCoalescer fixes.

Grounded in `libGLES_mali.so`:
  - `RegisterCoalescer::joinCopy` (`0x2823270`): joinVirtRegs before fallback to
    `reMaterializeTrivialDef` (`0x2826880` at `0x28246ac`).
  - `RegisterCoalescer::reMaterializeTrivialDef` (`0x2826880`):
    * `definesFullReg(DefMI, SrcReg)` (rejects subreg-defined sources).
    * `CopyMI->getOperand(0).getSubReg() && !CopyMI->getOperand(0).isUndef()`
      returns false (only undef subreg dsts may rematerialize).
    * Cross-BB remat guard preserving same-BB sibling PHI copies.
  - Exact backward lane-liveness `undef` recomputation (`_rc_recompute_subreg_undefs`).
  - Reverse-direction multi-lane sub-slice coalescing (`dw in (2,3,4), sw > dw`).
  - Stage 1 cross-BB entry physreg-to-subreg COPY coalescing.
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_register_coalescer


class TestV129RegisterCoalescerFixes(unittest.TestCase):
    def test_remat_inline_respects_undef_subreg_guard(self) -> None:
        """0x2826880 lines 274-278: remat allowed on undef subreg dst, rejected on non-undef subreg dst."""
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gp128regs = LD_PKA_i128 0, 0, $ur8, 0, 0
  %9:gpregs = IADD_u32 %1:gpregs, 0, %2.subreg_0:gp128regs, 0, 0
  JUMP_LOCAL %bb.1

bb.1 (%ir-block.1):
; predecessors: %bb.0
  undef %5.subreg_0:gp128regs = COPY %1:gpregs
  %5.subreg_1:gp128regs = COPY %1:gpregs
  %3:gpregs = IADD_u32 %5.subreg_0:gp128regs, 0, %5.subreg_1:gp128regs, 0, 0
  %4:gpregs = IADD_u32 %1:gpregs, 0, %9:gpregs, 0, 0
  %6:gpregs = IADD_u32 %2.subreg_0:gp128regs, 0, %4:gpregs, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        # Either %1 coalesces into %5.subreg_0 (leaving %5.subreg_1 = COPY %5.subreg_0)
        # or %5.subreg_0 rematerializes MOV_IMM_i32 while non-undef %5.subreg_1 MUST stay COPY.
        self.assertIn("undef %5.subreg_0:gp128regs = MOV_IMM_i32 0, 0, 0", out)
        self.assertNotIn("%5.subreg_1:gp128regs = MOV_IMM_i32", out)

    def test_remat_rejects_same_bb_sibling_copy(self) -> None:
        """Same-BB copies of a multi-use MOV_IMM_i32 must not eagerly rematerialize."""
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  %1:gpregs = MOV_IMM_i32 1065353216, 0, 0
  undef %2.subreg_0:gp64regs = COPY %1:gpregs
  %3:gpregs = FADD_f32 %1:gpregs, 0, %2.subreg_0:gp64regs, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        mov_count = sum(1 for l in out.splitlines() if "MOV_IMM_i32 1065353216" in l)
        self.assertEqual(mov_count, 1, out)

    def test_subreg_undef_recompute_respects_full_reg_def(self) -> None:
        """Full-reg def before a partial subreg overwrite must NOT get marked undef."""
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  %10:gp128regs = LD_PKA_i128 0, 0, $ur8, 0, 0
  %11:gpregs = MOV_IMM_i32 0, 0, 0
  %10.subreg_3:gp128regs = COPY %11:gpregs
  %12:gpregs = FADD_f32 %10.subreg_0:gp128regs, 0, %10.subreg_3:gp128regs, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        for l in out.splitlines():
            if "%10.subreg_3" in l:
                self.assertNotIn("undef %10.subreg_3", l, out)

    def test_reverse_multilane_subslice_coalesce(self) -> None:
        """Step 3c reverse multi-lane sub-slice: %dst.subreg_0/1:gp64regs = COPY %src.subreg_2/3:gp128regs."""
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  %10:gp128regs = LD_PKA_i128 0, 0, $ur8, 0, 0
  undef %20.subreg_0:gp64regs = COPY %10.subreg_2:gp128regs
  %20.subreg_1:gp64regs = COPY %10.subreg_3:gp128regs
  %21:gp64regs = TEX_SINGLE_CONV_i64_i64 %20:gp64regs, 0, $ud1, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        self.assertIn("%10.subreg_23:gp128regs", out)

    def test_stage1_cross_bb_entry_physreg_copy(self) -> None:
        """Stage 1 allows coalescing entry-block %v = COPY $phys into cross-BB undef %dst.sub = COPY %v."""
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  liveins: $r60
  %1:gpregs = COPY $r60
  JUMP_LOCAL %bb.1

bb.1 (%ir-block.1):
; predecessors: %bb.0
  undef %2.subreg_0:gp64regs = COPY %1:gpregs
  %2.subreg_1:gp64regs = MOV_IMM_i32 0, 0, 0
  %3:gp64regs = TEX_SINGLE_CONV_i64_i64 %2:gp64regs, 0, $ud1, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        self.assertIn("undef %2.subreg_0:gp64regs = COPY $r60", out)
        self.assertNotIn("COPY %1:gpregs", out)


if __name__ == "__main__":
    unittest.main()
