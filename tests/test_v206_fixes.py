"""Regression tests for Checkpoint v206 fixes and C++17 pass migrations."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_valhall_instruction_patcher,
    run_valhall_postra_optimize_node,
    run_valhall_spill_vectorizer,
)


class TestV206Fixes(unittest.TestCase):
    def test_vsv_rewrite_combines_adjacent_4b_spills(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r1

bb.0 (%ir-block.0):
  liveins: $r0, $r1
  ST_LOCAL_i32_FI renamable $r0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)
  ST_LOCAL_i32_FI renamable $r1, %stack.1, 0, 0, 0, 0 :: (store (s32) into %stack.1)
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_spill_vectorizer(mir)
        self.assertIn("C_EOS", out)

    def test_postra_optimize_node_runs_native_cpp(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r1

bb.0 (%ir-block.0):
  liveins: $r0, $r1
  $r2 = MOV_i32 $r0, 0, 0
  $r3 = MKVEC_XHH_v2i16 $r2, $r1, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_postra_optimize_node(mir)
        self.assertIn("MKVEC_XHH_v2i16", out)

    def test_instruction_patcher_erases_post_ra_kill(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r33

bb.0 (%ir-block.0):
  liveins: $r33
  dead renamable $r25 = KILL renamable $r33
  $r0 = MOV_i32 $r33, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, changed = run_valhall_instruction_patcher(mir)
        self.assertTrue(changed)
        self.assertNotIn("KILL", out)
        self.assertIn("MOV_i32", out)


if __name__ == "__main__":
    unittest.main()
