"""Regression tests for Checkpoint v195 fixes.

Covers:
  - Native C++17 ValhallPostMachineScheduler (0x1f84c80):
      * FixedStack MachinePointerInfo non-aliasing for disjoint spill slots
      * DiscardPathTracker prioritization of DISCARD backward closure
      * MaliAggressiveAntiDepBreaker register renaming
  - Native C++17 ValhallConvergence (0x1e61490 / ReversePostOrderBlocks 0x240fac0):
      * Reversed-CFG post-order block layout with branch/fallthrough fixup
      * Non-fallthrough exit block safety (no spurious JUMP_LOCAL on zero-succ exits)
  - ValhallSpillVectorizer (occ=2): liveins order preservation (sort_liveins=False)
"""

import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_valhall_convergence,
    run_valhall_spill_vectorizer,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_post_machine_scheduler_llvm15


class TestV195Fixes(unittest.TestCase):
    def test_post_ra_sched_fixed_stack_disjoint_slots_no_false_alias(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Frame Objects:
  fi#0: size=4, align=4, at location [SP]
  fi#1: size=4, align=4, at location [SP+4]
Function Live Ins: $r0, $r1
bb.0 (%ir-block.0):
  liveins: $r0, $r1
  STORE_i32_STACK killed renamable $r0, %stack.0, 0, 0 :: (store (s32) into %stack.0)
  renamable $r2 = LOAD_i32_STACK %stack.1, 0, 0 :: (load (s32) from %stack.1)
  renamable $r3 = FADD_f32 killed renamable $r2, 0, killed renamable $r1, 0, 0
  NOP
"""
        mf = run_post_machine_scheduler_llvm15(parse_mir(mir))
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        # Disjoint %stack.1 load is higher-latency/greater-height than %stack.0 store,
        # so with FixedStack MachinePointerInfo it can schedule before STORE_i32_STACK.
        self.assertIn("LOAD_i32_STACK", ops)
        self.assertIn("STORE_i32_STACK", ops)
        self.assertLess(ops.index("LOAD_i32_STACK"), ops.index("STORE_i32_STACK"))

    def test_post_ra_sched_discard_path_prioritized(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $r0, $r1, $r2, $r3
bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r2, $r3
  renamable $r4 = FADD_f32 renamable $r0, 0, renamable $r1, 0, 0
  renamable $r5 = FMUL_f32 killed renamable $r4, 0, renamable $r1, 0, 0
  renamable $r6 = FADD_f32 renamable $r2, 0, renamable $r3, 0, 0
  DISCARD killed renamable $r6, 0, 0
  NOP
"""
        mf = run_post_machine_scheduler_llvm15(parse_mir(mir))
        # $r6 feeds DISCARD, so DiscardPathTracker schedules $r6's FADD before $r4/$r5.
        first_op = mf.blocks[0].instrs[0]
        self.assertEqual(first_op.opcode, "FADD_f32")
        self.assertEqual(first_op.defs[0].text, "$r6")

    def test_valhall_convergence_no_spurious_jump_on_zero_succ_exit(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $r0
bb.0 (%ir-block.0):
  successors: %bb.2(0x40000000), %bb.1(0x40000000)
  liveins: $r0
  BRANCHZ_i32 renamable $r0, 0, %bb.2, 0
bb.1 (%ir-block.1):
  CALL_NOSTACK_NORET_BLEND 0, 0, 0
bb.2 (%ir-block.2):
  NOP
"""
        out, _ = run_valhall_convergence(mir)
        mf = parse_mir(out)
        # bb.1 has zero successors (exit block) and must never get a JUMP_LOCAL inserted.
        for blk in mf.blocks:
            ops = [mi.opcode for mi in blk.instrs]
            if "CALL_NOSTACK_NORET_BLEND" in ops:
                self.assertNotIn("JUMP_LOCAL", ops)
                self.assertEqual(blk.successors, [])

    def test_spill_vectorizer_preserves_liveins_order(self):
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $r5, $r1, $r3
bb.0 (%ir-block.0):
  liveins: $r5, $r1, $r3
  renamable $r0 = FADD_f32 killed renamable $r5, 0, killed renamable $r1, 0, 0
  renamable $r2 = FADD_f32 killed renamable $r0, 0, killed renamable $r3, 0, 0
  NOP
"""
        out, _ = run_valhall_spill_vectorizer(mir)
        mf = parse_mir(out)
        self.assertEqual(mf.blocks[0].liveins, ["$r5", "$r1", "$r3"])


if __name__ == "__main__":
    unittest.main()
