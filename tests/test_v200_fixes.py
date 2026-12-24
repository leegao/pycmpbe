"""Regression tests for Checkpoint v200 fixes:
1. PostMachineScheduler 3-tier DiscardPathTracker (libGLES_mali.so 0x1f877fc,
   0x24251c0/0x24252a0, 0x1f86bf0..0x1f86e70):
   - Separate trackers for DISCARD (+0x380), ATEST (+0x3b0, gated by
     winner->getDepth() <= CurrCycle), and ZS_EMIT (+0x3e0).
   - Ancestor-cone DFS ordering (sub_024251c0/sub_024252a0) in DiscardPathTracker.
   - +0x3b0 ATEST latency scaling: msg-passing latency 25 * 0.6f = 15 cycles,
     SFU latency 1 cycle (vs 2).
2. Mali-G615 Subtarget+0x128 == 1 verified: delayFlushes + compareRecentDefOfUses
   precede compareHeight (60/100 vs 4/100 standalone PostMachineScheduler exact).
"""

import glob
import hashlib
import json
import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_post_machine_scheduler


class TestV200PostMachineScheduler(unittest.TestCase):
    def test_discard_path_prioritized_over_atest_path(self) -> None:
        """+0x380 DISCARD tracker runs before +0x3b0 ATEST tracker."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r1, $r2, $r3, $h120, $h123

bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r2, $r3, $h120, $h123
  $r4 = FADD_f32 $r0, 0, $r1, 0, 0
  $r5 = FMUL_f32 $r2, 0, $r3, 0, 0
  $h123 = ATEST_W_HHX $h123, 0, $h120, 0, $r4, 0, 0
  DISCARD_X $r5, 0, 0
  C_EOS
"""
        out, _ = run_post_machine_scheduler(mir)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        idx_fmul = next((i for i, ln in enumerate(lines) if "FMUL_f32" in ln), -1)
        idx_fadd = next((i for i, ln in enumerate(lines) if "FADD_f32" in ln), -1)
        self.assertGreaterEqual(idx_fmul, 0)
        self.assertGreaterEqual(idx_fadd, 0)
        self.assertLess(
            idx_fmul,
            idx_fadd,
            f"Expected DISCARD ancestor (FMUL_f32) before ATEST ancestor (FADD_f32):\n{out}",
        )

    def test_atest_depth_gating_allows_ready_non_atest_when_stalled(self) -> None:
        """+0x3b0 ATEST tracker is gated by winner->getDepth() <= CurrCycle.
        When the ATEST ancestor is blocked by a high-latency load (depth > CurrCycle),
        an independent ready instruction should schedule before the stalled ATEST chain."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r2, $r3, $r61, $h120, $h123

bb.0 (%ir-block.0):
  liveins: $r2, $r3, $r61, $h120, $h123
  $r8 = LD_VAR_IMM_W_f32 $r61, 0, 0, 0, 11, 0, 49423674608644
  $r12 = FADD_f32 $r8, 0, $r2, 0, 0
  $h123 = ATEST_W_HHX $h123, 0, $h120, 0, $r12, 0, 0
  $r13 = FMUL_f32 $r2, 0, $r3, 0, 0
  $r14 = FADD_f32 $r13, 0, $r2, 0, 0
  C_EOS
"""
        out, _ = run_post_machine_scheduler(mir)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        idx_ld = next((i for i, ln in enumerate(lines) if "LD_VAR_IMM" in ln), -1)
        idx_fmul = next((i for i, ln in enumerate(lines) if "FMUL_f32" in ln), -1)
        idx_fadd_atest = next(
            (i for i, ln in enumerate(lines) if "$r12 = FADD_f32" in ln), -1
        )
        self.assertGreaterEqual(idx_ld, 0)
        self.assertGreaterEqual(idx_fmul, 0)
        self.assertGreaterEqual(idx_fadd_atest, 0)
        # LD_VAR issues first (ATEST ancestor at cycle 0), then ready FMUL_f32
        # schedules before $r12 = FADD_f32 (whose depth is 15 > CurrCycle).
        self.assertLess(idx_ld, idx_fmul, f"Expected LD_VAR before FMUL:\n{out}")
        self.assertLess(
            idx_fmul,
            idx_fadd_atest,
            f"Expected ready FMUL_f32 before depth-stalled ATEST consumer $r12 = FADD_f32:\n{out}",
        )

    def test_v200_promoted_post_ra_shaders_exact(self) -> None:
        """Sweep-200 shaders promoted to exact PostMachineScheduler by v200 3-tier DiscardPathTracker."""
        sids = ["d0625ed6", "d70ff3ab"]
        checked = 0
        for sid in sids:
            spvs = glob.glob(f"shaders/sweep-200/{sid}*.spv")
            if not spvs:
                continue
            with open(spvs[0], "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()[:16]
            caches = glob.glob(f"../artifacts/oracle_cache/{h}*_all_ValhallFinalize.json")
            if not caches:
                continue
            with open(caches[0]) as f:
                d = json.load(f)
            mir = d.get("mir_dumps", [])
            for i, item in enumerate(mir):
                if item.get("pass_name") == "PostMachineScheduler" and i > 0:
                    out, _ = run_post_machine_scheduler(mir[i - 1]["body"])
                    self.assertEqual(
                        out,
                        item["body"],
                        f"PostMachineScheduler mismatch on {sid}",
                    )
                    checked += 1
                    break
        if checked == 0:
            self.skipTest("Warm oracle cache not present in this checkout")


if __name__ == "__main__":
    unittest.main()
