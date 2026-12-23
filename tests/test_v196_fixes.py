"""Unit & regression tests for Checkpoint v196:
1. CMakeLists.txt completeness guard (prevents undefined symbol regressions like
   _ZN6pyllvm36createValhallLegalizeEmptyBlocksPassEv).
2. Native C++17 MaliFIElimination pass (PYLLVM_PASS_MALI_FI_ELIMINATION = 29).
3. Native C++17 ValhallFinalize pass (PYLLVM_PASS_VALHALL_FINALIZE = 30):
   3-slot greedy scoreboard allocation, exact per-producer wait removal,
   MOD_FLOW_END / MOD_FLOW_RECONVERGE, i128 7+-modifier round-trip, and killed flags.
"""

from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_mali_fi_elimination,
    run_valhall_finalize,
    unpack_valhall_mods,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV196CMakeCompleteness(unittest.TestCase):
    def test_all_pyllvm_cpp_sources_in_cmakelists(self) -> None:
        cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        cpp_dir = REPO_ROOT / "mali_r54p3_cmpbe" / "pyllvm" / "cpp"
        cpp_files = sorted(p.name for p in cpp_dir.glob("*.cpp"))
        self.assertGreater(len(cpp_files), 10)
        missing = [name for name in cpp_files if name not in cmake_text]
        self.assertEqual(
            missing,
            [],
            f"C++ sources missing from CMakeLists.txt: {missing}",
        )
        self.assertIn(
            "-Wl,--no-undefined",
            cmake_text,
            "CMakeLists.txt must link libpyllvm15.so with -Wl,--no-undefined",
        )


class TestV196MaliFIElimination(unittest.TestCase):
    def test_stack_store_and_load_lowered_to_threadlocalpointer(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Frame Objects:
  fi#0: size=16, align=16, at location [SP]
  fi#1: size=4, align=4, at location [SP+16]
Function Live Ins: $r59, $q0
bb.0 (%ir-block.0):
  liveins: $r59, $q0
  STORE_i128 renamable $q0, 0, %stack.0, 0, 0, 0, 0 :: (store (s128) into %stack.0)
  renamable $r0 = LOAD_i32 %stack.1, 0, 0, 0 :: (load (s32) from %stack.1)
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_mali_fi_elimination(mir)
        self.assertTrue(changed)
        self.assertIn("STORE_i128 renamable $q0, 0, $threadlocalpointer, 0, 0, 0, 0", out)
        self.assertIn("LOAD_i32 $threadlocalpointer, 0, 16, 0", out)


class TestV196ValhallFinalize(unittest.TestCase):
    def test_three_slot_allocation_and_same_instr_def_use_kill(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r59, $r60, $r61
bb.0 (%ir-block.0):
  liveins: $r59, $r60, $r61
  renamable $r0 = LD_PKA_i32 $ur9, 0, $ur13, 0, 0
  renamable $r1 = LD_PKA_i32 $ur10, 0, $ur13, 0, 0
  renamable $r2 = IADD_u32 renamable $r61, 0, renamable $r0, 0, 0
  renamable $r2 = IADD_u32 renamable $r2, 0, renamable $r1, 0, 0
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        self.assertNotIn("C_EOS", out)
        self.assertIn("IADD_u32 killed renamable $r2", out)
        mf = parse_mir(out)
        last_mi = mf.blocks[0].instrs[-1]
        last_mods = unpack_valhall_mods(last_mi.uses[-1].imm)
        self.assertIn(91, last_mods)

    def test_d03a8d73_full_pipeline_bit_exact(self) -> None:
        matches = glob.glob(str(REPO_ROOT / "shaders/sweep-200/d03a8d73*.spv"))
        if not matches:
            self.skipTest("sweep-200 d03a8d73.spv not present")
        from mali_r54p3_cmpbe.verify.audit import compare_waterfall

        res = compare_waterfall(matches[0], stop_at=None)
        self.assertTrue(
            res.is_exact,
            f"Expected 100% exact full pipeline on d03a8d73, diverged at {res.first_divergence.stage_label if res.first_divergence else '?'}",
        )


if __name__ == "__main__":
    unittest.main()
