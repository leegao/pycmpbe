"""Regression tests for Checkpoint v191 pyllvm post-RA pass migrations."""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_expand_post_ra,
    run_machine_copy_propagation,
    run_pei,
    run_post_ra_machine_sinking,
)


class TestV191PostRAPyLLVMPasses(unittest.TestCase):
    """Verify upstream LLVM 15 post-RA passes wired via pyllvm."""

    def test_pei_stack_grows_up_and_orders_by_descending_alignment(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Frame Objects:
  fi#0: size=4, align=4, at location [SP]
  fi#1: size=4, align=4, at location [SP]
  fi#2: size=16, align=16, at location [SP]
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  STORE_i32 $r59, 0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)
  RET 0, 0
# End machine code for function __start.
"""
        out, changed = run_pei(mir)
        self.assertTrue(changed)
        # align=16 placed first at [SP], then align=4 at [SP+16] and [SP+20]
        self.assertIn("fi#2: size=16, align=16, at location [SP]", out)
        self.assertIn("fi#0: size=4, align=4, at location [SP+16]", out)
        self.assertIn("fi#1: size=4, align=4, at location [SP+20]", out)
        # Frame index resolution is deferred to MaliFIElimination
        self.assertIn("%stack.0", out)

    def test_expand_post_ra_copy_phys_reg_gp32_gp16_and_quad(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Function Live Ins: $r1, $h120, $q24

bb.0 (%ir-block.0):
  liveins: $r1, $h120, $q24
  renamable $r2 = COPY renamable $r1
  renamable $h122 = COPY $h120
  $q0 = COPY killed renamable $q24
  RET 0, 0
# End machine code for function __start.
"""
        out, changed = run_expand_post_ra(mir)
        self.assertTrue(changed)
        self.assertNotIn("= COPY ", out)
        self.assertIn("$r2 = MOV_i32 $r1, 0, 0", out)
        self.assertIn("$h122 = SWZ_HH_v2i16 $h120, 0, 0", out)
        # Quad copy expands high-to-low with implicit-def $q0 (RE 0x1efb420)
        q_lines = [ln.strip() for ln in out.splitlines() if "implicit-def $q0" in ln]
        self.assertEqual(len(q_lines), 4)
        self.assertTrue(q_lines[0].startswith("$r3 = MOV_i32 killed $r51, 0, 0"))
        self.assertTrue(q_lines[1].startswith("$r2 = MOV_i32 killed $r50, 0, 0"))
        self.assertTrue(q_lines[2].startswith("$r1 = MOV_i32 killed $r49, 0, 0"))
        self.assertTrue(q_lines[3].startswith("$r0 = MOV_i32 killed $r48, 0, 0"))

    def test_machine_copy_propagation_forwards_into_valhall_ops(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Function Live Ins: $r6, $r42

bb.0 (%ir-block.0):
  liveins: $r6, $r42
  renamable $r2 = COPY $r6
  renamable $r47 = nnan nsz FMA_f32 killed renamable $r2, 0, 1056964608, 0, killed renamable $r42, 0, 0
  RET 0, 0
# End machine code for function __start.
"""
        out, changed = run_machine_copy_propagation(mir)
        self.assertTrue(changed)
        # Forwarded $r6 directly into FMA_f32 operand 1
        self.assertIn("FMA_f32 $r6, 0, 1056964608, 0,", out)

    def test_post_ra_machine_sinking_sinks_copy_to_single_use_succ(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Function Live Ins: $r1, $r2

bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $r1, $r2
  renamable $r3 = COPY renamable $r2
  BRANCH renamable $r1, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  liveins: $r3
  renamable $r4 = MOV_i32 killed renamable $r3, 0, 0
  RET 0, 0

bb.2 (%ir-block.2):
; predecessors: %bb.0
  RET 0, 0
# End machine code for function __start.
"""
        out, changed = run_post_ra_machine_sinking(mir)
        self.assertTrue(changed)
        bb1_section = out.split("bb.1 (%ir-block.1):")[1].split("bb.2")[0]
        self.assertIn("renamable $r3 = COPY renamable $r2", bb1_section)


if __name__ == "__main__":
    unittest.main()
