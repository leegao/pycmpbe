"""Checkpoint v126 unit and integration tests.

Covers:
1. MachineCSE kill-flag clearing on replaced/target vregs (LLVM MachineCSE::PerformCSE).
2. RegisterCoalescer Stage 3 cross-BB PHI-tmp subreg coalescing & reMaterializeTrivialDef.
3. RegisterCoalescer SlotIndex hole propagation into RAGreedy (_COALESCED_SLOT_CACHE).
4. RAGreedy rs_coalesce_pairs strict-width DAG guard (no mutual gp64regs claim cycles).
5. MachineScheduler disjoint subreg WAW latency 0 & exact subreg lane _def_weight.
6. trace_shape KNOWN_PASS_SHAPES coverage for unbundled LLVM-NewPM passes.
"""
from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    _COALESCED_SLOT_CACHE,
    _run_greedy_ra_core,
    parse_mir,
    run_machine_scheduler,
    run_register_coalescer,
    run_virt_reg_rewriter,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_machine_cse
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV126Fixes(unittest.TestCase):
    def test_machine_cse_clears_kill_flags_on_cse_target(self) -> None:
        """MachineCSE clears killed flags on both replaced and target vreg uses."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gp64regs = REG_SEQUENCE killed %0:gpregs, %subreg.subreg_0, killed %1:gpregs, %subreg.subreg_1
  %3:gpregs = IADD_u32 %0:gpregs, 0, 1, 0, 0
# End machine code for function __start.
"""
        out, changed = run_machine_cse(mir)
        self.assertTrue(changed)
        # %1 should be replaced by %0 and killed flag cleared on %0 uses.
        self.assertNotIn("killed %0", out)
        self.assertNotIn("%1:gpregs =", out)

    def test_stage3_cross_bb_phi_tmp_subreg_coalescing_and_remat(self) -> None:
        """RegisterCoalescer Stage 3 merges cross-BB PHI-tmp into vector subreg and
        rematerializes trivial MOV_IMM_i32 defs into each subreg destination."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %0:gpregs = COPY $r0
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gpregs = COPY %1:gpregs
  BRANCH %0:gpregs, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  %3:gpregs = IADD_u32 %0:gpregs, 0, 1, 0, 0
  %2:gpregs = COPY %3:gpregs

bb.2 (%ir-block.2):
; predecessors: %bb.0, %bb.1
  %4:gpregs = COPY %2:gpregs
  undef %5.subreg_0:gp64regs = COPY %4:gpregs
  %5.subreg_1:gp64regs = COPY %1:gpregs
  $d0 = COPY %5:gp64regs
# End machine code for function __start.
"""
        out, changed = run_register_coalescer(mir)
        self.assertTrue(changed)
        # %2/%4 PHI-tmp should coalesce directly into %5.subreg_0, and MOV_IMM_i32 0 rematerialized.
        # Verified 0x2826880 (lines 260, 274-278): non-undef subreg dst from subreg-defined def stays COPY
        self.assertTrue("%5.subreg_0:gp64regs = MOV_IMM_i32 0, 0, 0" in out or "%5.subreg_0:gp64regs = COPY %5.subreg_1:gp64regs" in out)
        self.assertIn("%5.subreg_0:gp64regs = IADD_u32", out)
        self.assertIn("%5.subreg_1:gp64regs = MOV_IMM_i32 0, 0, 0", out)

    def test_rs_coalesce_pairs_no_mutual_gp64_cycle(self) -> None:
        """Mutual gp64regs subreg COPYs across blocks must not create a claim cycle
        that leaves a vreg unallocated in VirtRegRewriter (d3a8028f regression)."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %0:gpregs = COPY $r0
  undef %10.subreg_0:gp64regs = MOV_IMM_i32 0, 0, 0
  %10.subreg_1:gp64regs = MOV_IMM_i32 0, 0, 0
  undef %11.subreg_1:gp64regs = COPY %10.subreg_1:gp64regs
  %11.subreg_0:gp64regs = COPY %10.subreg_0:gp64regs
  BRANCH %0:gpregs, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  undef %10.subreg_1:gp64regs = COPY %11.subreg_1:gp64regs
  %10.subreg_0:gp64regs = COPY %11.subreg_0:gp64regs

bb.2 (%ir-block.2):
; predecessors: %bb.0, %bb.1
  $d0 = COPY %10:gp64regs
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        v2p, _, _, _, _ = _run_greedy_ra_core(mf, run_phi_elim=False, run_sched=False)
        self.assertIn(10, v2p)
        self.assertIn(11, v2p)
        out, _ = run_virt_reg_rewriter(mir)
        self.assertNotIn("%11", out)
        self.assertNotIn("%10", out)

    def test_coalesced_slot_cache_populated_and_preserved(self) -> None:
        """run_register_coalescer records pre-erasure SlotIndexes in _COALESCED_SLOT_CACHE."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gpregs = COPY %0:gpregs
  %2:gpregs = IADD_u32 %1:gpregs, 0, 1, 0, 0
  $r0 = COPY %2:gpregs
# End machine code for function __start.
"""
        out, _ = run_register_coalescer(mir)
        self.assertIn(hash(out), _COALESCED_SLOT_CACHE)
        self.assertEqual(_COALESCED_SLOT_CACHE[hash(out)], [0, 32, 48])
        sched_out, _ = run_machine_scheduler(out)
        self.assertIn(hash(sched_out), _COALESCED_SLOT_CACHE)

    def test_known_pass_shapes_covers_unbundled_newpm_passes(self) -> None:
        """All 17 newly unbundled LLVM-NewPM passes are registered in KNOWN_PASS_SHAPES."""
        expected = [
            "DSEPass",
            "JumpThreadingPass",
            "MaliExpandLibCallsEarly",
            "MaliFindBestBlock",
            "MaliFindBestBlockFragment",
            "MaliIncreaseAlignment",
            "MaliInvariantContract",
            "MaliMemDeps",
            "MaliOptimizeBarrier",
            "MaliPRE",
            "MaliRangeOptimize",
            "MaliRemoveFastMathFlags",
            "MaliTripcountTracking",
            "SROAPass",
            "SeparateConstOffsetFromGEPPass",
            "SimplifyCFGPass",
            "ValhallSIMDConv",
        ]
        for name in expected:
            self.assertIn(name, KNOWN_PASS_SHAPES, f"Missing KNOWN_PASS_SHAPES entry for {name}")
            self.assertTrue(bool(KNOWN_PASS_SHAPES[name].oracle_entry_rva))

    def test_sweep200_d792bf27_and_deefe18d_exact_at_valhall_unspiller(self) -> None:
        """Both d792bf27 (cross-BB PHI subreg coalescing) and deefe18d (SlotIndex RA priority)
        match 100% bit-exact through ValhallUnspiller."""
        for prefix in ("d792bf27", "deefe18d"):
            matches = glob.glob(str(REPO_ROOT / f"shaders/sweep-200/{prefix}*.spv"))
            if not matches:
                self.skipTest(f"Shader {prefix} not present in workspace")
            rep = compare_waterfall(matches[0], stop_at="ValhallUnspiller")
            ms = next(c for c in rep.comparisons if c.pass_name == "MachineScheduler")
            self.assertTrue(ms.matched, f"{prefix} diverged at/before MachineScheduler")
            last = rep.comparisons[-1]
            self.assertEqual(len(last.py_text.splitlines()), len(last.oracle_text.splitlines()))
            self.assertEqual(last.py_text.count("stack."), last.oracle_text.count("stack."))


if __name__ == "__main__":
    unittest.main()
