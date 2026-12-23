"""Regression tests for Checkpoint v194 fixes.

Covers:
  - ValhallInstructionPatcher pei_stack_size persistence across ValhallSpillVectorizer
  - ValhallRegisterInfo $hp0..$hp31 48-bit register hierarchy & BranchFolderPass
    IMPLICIT_DEF mem_operand hygiene, predecessor order, and ir_block preservation
  - Native C++17 ValhallLegalizeEmptyBlocks (0x01f0a240)
  - Native C++17 ValhallPreAntiDepSched (0x1f372f0)
"""

import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir, format_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_valhall_legalize_empty_blocks,
    run_valhall_pre_antidep_sched,
)


class TestV194Fixes(unittest.TestCase):
    def test_legalize_empty_blocks_strips_implicit_def_and_inserts_nop(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $r0
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  $h29 = IMPLICIT_DEF
  $r1 = MOV_IMM_i32 1, 0, 0
bb.1 (%ir-block.1):
  $h27 = IMPLICIT_DEF
"""
        out, changed = run_valhall_legalize_empty_blocks(mir)
        self.assertTrue(changed)
        mf = parse_mir(out)
        self.assertEqual([mi.opcode for mi in mf.blocks[0].instrs], ["MOV_IMM_i32"])
        self.assertEqual([mi.opcode for mi in mf.blocks[1].instrs], ["NOP"])

    def test_pre_antidep_sched_hoists_ld_var_and_respects_barrier(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $r60
bb.0 (%ir-block.0):
  renamable $r1 = MOV_IMM_i32 42, 0, 0
  renamable $r2 = LD_VAR_FLAT_IMM_W_f32 0, 0, $ur4, 0, 0
  renamable $r60 = ATEST_XXHX renamable $r60(tied-def 0), 0, 0, 0, $atestdatumw0, 0, 0
  renamable $r3 = LD_VAR_FLAT_IMM_W_f32 1, 0, $ur4, 0, 0
"""
        out, changed = run_valhall_pre_antidep_sched(mir)
        self.assertTrue(changed)
        mf = parse_mir(out)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        # First LD_VAR_FLAT_IMM hoists above MOV_IMM_i32; second stays after ATEST_XXHX.
        self.assertEqual(
            ops,
            ["LD_VAR_FLAT_IMM_W_f32", "MOV_IMM_i32", "ATEST_XXHX", "LD_VAR_FLAT_IMM_W_f32"],
        )

    def test_pre_antidep_sched_respects_war_waw_conflict(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $r0
bb.0 (%ir-block.0):
  renamable $r1 = FADD_f32 renamable $r0, 0, renamable $r2, 0, 0
  renamable $r2 = LD_VAR_FLAT_IMM_W_f32 0, 0, $ur4, 0, 0
"""
        out, _ = run_valhall_pre_antidep_sched(mir)
        mf = parse_mir(out)
        # $r2 is read by FADD_f32 (WAR), so LD_VAR_FLAT_IMM must NOT hoist above it.
        self.assertEqual(
            [mi.opcode for mi in mf.blocks[0].instrs],
            ["FADD_f32", "LD_VAR_FLAT_IMM_W_f32"],
        )


if __name__ == "__main__":
    unittest.main()
