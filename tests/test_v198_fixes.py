"""Regression tests for Checkpoint v198 fixes:
1. PostMachineScheduler CrossLaneAncestorsTracker (libGLES_mali.so 0x1f85920 / 0x1f87c90):
   In fragment shaders, data ancestors feeding convergent/cross-lane ops (e.g., TEX_*_CONV*)
   are tracked backwards along SDep::Data edges during initialize() and prioritized ahead
   of compareMessagePassing() during compareCandidates().
"""

import glob
import hashlib
import json
import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_post_machine_scheduler


class TestV198CrossLaneAncestorsTracker(unittest.TestCase):
    def test_cross_lane_ancestor_prioritized_over_ld_pka_in_fragment(self) -> None:
        """Fragment shader schedules data ancestor of TEX_SINGLE_CONV before unrelated LD_PKA."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r61, $ud2

bb.0 (%ir-block.0):
  liveins: $r61, $ud2
  $r2 = MOV_IMM_i32 7, 0, 0
  $r3 = FADD_f32 $r2, 0, $r61, 0, 0
  $d2 = LD_VAR_IMM_W_v2f32 $r61, 0, 0, 0, 11, 0, 0
  $r10 = LD_PKA_i32 $ur4, 0, $ur0, 0, 0
  $r11 = FADD_f32 $r3, 0, $r4, 0, 0
  $q4 = TEX_SINGLE_CONV_i128_i64 $d2, 0, $ud2, 0, 0
  $r0 = FADD_f32 $r10, 0, $r11, 0, 0
  C_EOS
"""
        out, changed = run_post_machine_scheduler(mir)
        self.assertTrue(changed)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        idx_ld_var = next((i for i, ln in enumerate(lines) if "LD_VAR_IMM_W_v2f32" in ln), -1)
        idx_ld_pka = next((i for i, ln in enumerate(lines) if "LD_PKA_i32" in ln), -1)
        idx_tex = next((i for i, ln in enumerate(lines) if "TEX_SINGLE_CONV_i128_i64" in ln), -1)
        self.assertGreaterEqual(idx_ld_var, 0)
        self.assertGreaterEqual(idx_ld_pka, 0)
        self.assertGreaterEqual(idx_tex, 0)
        self.assertLess(
            idx_ld_var,
            idx_ld_pka,
            f"Expected cross-lane ancestor LD_VAR_IMM_W_v2f32 before LD_PKA_i32:\n{out}",
        )

    def test_v198_promoted_post_ra_shaders_exact(self) -> None:
        """Four sweep-200 shaders fixed by CrossLaneAncestorsTracker match oracle PostMachineScheduler."""
        sids = ["d0e74f88", "d1a9e5ba", "d9c159dc", "db64c9f0"]
        checked = 0
        for sid in sids:
            spvs = glob.glob(f"**/{sid}*.spv", recursive=True)
            if not spvs:
                continue
            h = hashlib.sha256(open(spvs[0], "rb").read()).hexdigest()[:16]
            caches = glob.glob(f"../artifacts/oracle_cache/{h}_*_all_ValhallFinalize.json")
            if not caches:
                continue
            data = json.load(open(caches[0]))
            mirs = data["mir_dumps"]
            pms_idx = next((i for i, m in enumerate(mirs) if m["pass_name"] == "PostMachineScheduler"), None)
            if pms_idx is None:
                continue
            out, _ = run_post_machine_scheduler(mirs[pms_idx - 1]["body"])
            self.assertEqual(
                out.strip(),
                mirs[pms_idx]["body"].strip(),
                f"{sid} diverged in PostMachineScheduler",
            )
            checked += 1
        self.assertGreaterEqual(checked, 4)


if __name__ == "__main__":
    unittest.main()
