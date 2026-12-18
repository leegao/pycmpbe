"""Unit tests for Checkpoint v130 RegisterCoalescer and MachineScheduler fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_register_coalescer


class TestV130RegisterCoalescerFixes(unittest.TestCase):
    def test_physreg_imm_sequence_remat(self) -> None:
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  %0:gp128regs = IMM_SEQUENCE_i128 0, 0, 0, 0
  JUMP_LOCAL -1, 0, %bb.1, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  $q0 = COPY %0:gp128regs
  C_EOS 0

# End machine code for function __start.
"""
        out, changed = run_register_coalescer(mir)
        self.assertTrue(changed)
        self.assertIn("$q0 = IMM_SEQUENCE_i128 0, 0, 0, 0", out)
        self.assertNotIn("COPY %0", out)

    def test_multidef_scalar_flip_keeps_larger_src(self) -> None:
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000)
  %0:gpregs = COPY $r0
  BRANCH %0:gpregs, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.3(0x80000000)
  %10:gpregs = MOV_IMM_i32 1, 0, 0
  JUMP_LOCAL -1, 0, %bb.3, 0, 0

bb.2 (%ir-block.2):
; predecessors: %bb.0
  successors: %bb.3(0x40000000), %bb.6(0x40000000)
  %10:gpregs = MOV_IMM_i32 2, 0, 0
  BRANCH %0:gpregs, 0, %bb.6, 0, 0

bb.6 (%ir-block.6):
; predecessors: %bb.2
  successors: %bb.3(0x80000000)
  %10:gpregs = MOV_IMM_i32 4, 0, 0

bb.3 (%ir-block.3):
; predecessors: %bb.1, %bb.2, %bb.6
  successors: %bb.4(0x40000000), %bb.5(0x40000000)
  %11:gpregs = COPY %10:gpregs
  BRANCH %0:gpregs, 0, %bb.5, 0, 0

bb.4 (%ir-block.4):
; predecessors: %bb.3
  successors: %bb.5(0x80000000)
  %11:gpregs = MOV_IMM_i32 3, 0, 0

bb.5 (%ir-block.5):
; predecessors: %bb.3, %bb.4
  $r0 = COPY %11:gpregs
  C_EOS 0

# End machine code for function __start.
"""
        out, changed = run_register_coalescer(mir)
        self.assertTrue(changed)
        self.assertNotIn("%11:gpregs = COPY %10:gpregs", out)
        self.assertIn("$r0 = COPY %10:gpregs", out)

    def test_stage2c_respects_def_interference(self) -> None:
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  %1:gpregs = MOV_IMM_i32 1, 0, 0
  %2:gpregs = MOV_IMM_i32 2, 0, 0
  undef %3.subreg_0:gp64regs = COPY %1:gpregs
  %1:gpregs = MOV_IMM_i32 9, 0, 0
  %3.subreg_1:gp64regs = COPY %1:gpregs
  $d0 = COPY %3:gp64regs
  C_EOS 0

# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        self.assertIn("MOV_IMM_i32 1", out)
        self.assertIn("MOV_IMM_i32 9", out)

    def test_halfreg_stage3d_coalesce(self) -> None:
        mir = """\
# Machine code for function __start: TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = LD_PKA_i32 0, 0, $ur0, 0, 0
  %1:gp16loregs = COPY %0.halfreg_0:gpregs
  $h0 = COPY %1:gp16loregs
  C_EOS 0

# End machine code for function __start.
"""
        out, changed = run_register_coalescer(mir)
        self.assertTrue(changed)
        self.assertNotIn("%1:gp16loregs = COPY", out)


if __name__ == "__main__":
    unittest.main()


class TestV130MachineSchedulerFixes(unittest.TestCase):
    """Regression tests for Checkpoint v130 MachineScheduler upgrades."""

    def test_check_early_decoded_opcodes(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.mi_scheduler import _is_check_early

        # Always early regardless of EnableTexEarly
        self.assertTrue(_is_check_early("DISCARD_f32", False))
        self.assertTrue(_is_check_early("FAU_STORE_i32", False))
        # Tex-early gated on EnableTexEarly = !TexSchedEnabled
        for op in ("ATEST", "ATEST_XXHX", "PSEUDO_ATEST", "PSEUDO_ATEST_XHX", "ZS_EMIT"):
            self.assertTrue(_is_check_early(op, True), f"{op} should be early when EnableTexEarly=True")
            self.assertFalse(_is_check_early(op, False), f"{op} should not be early when EnableTexEarly=False")
        self.assertFalse(_is_check_early("FMA_f32", True))

    def test_compute_mbb_live_outs_propagates_across_blocks(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.mi_scheduler import _compute_mbb_live_outs
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir

        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
  BRANCH %0:gpregs, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  %2:gpregs = IADD_u32 %0:gpregs, 0, 1, 0, 0

bb.2 (%ir-block.2):
; predecessors: %bb.0, %bb.1
  $r0 = COPY %1:gpregs
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        live_outs = _compute_mbb_live_outs(mf)
        self.assertIn(0, live_outs[0])
        self.assertIn(1, live_outs[0])
        self.assertIn(1, live_outs[1])
        self.assertNotIn(0, live_outs[1])
        self.assertEqual(live_outs[2], set())

    def test_discard_path_beats_independent_livein_copy(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir

        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  %1:gpregs = COPY $r59
  %2:gpregs = COPY $r0
  DISCARD_f32 %2:gpregs, 0, 0, 0, 0 :: (store (s8) into Dependency)
  %3:gpregs = FADD_f32 %1:gpregs, 0, 1065353216, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        # DISCARD_f32 and its feeder (%2 = COPY $r0) must precede independent %1 = COPY $r59
        self.assertLess(ops.index("DISCARD_f32"), ops.index("FADD_f32"))
        self.assertEqual(mf.blocks[0].instrs[0].defs[0].vreg, 2)
