"""Regression tests for Checkpoint v199 fixes:
1. ValhallFinalize (libGLES_mali.so 0x1e837a0 / 0x1e7d7e0):
   - Entry NOP 361473 (MOD_WAIT_ALL) before BLEND_FRAG_TERM_ at MBB.begin()
   - ATEST prefix match + Step 7 helper-invocation termination (MOD_FLOW_SKIP=85,
     MOD_TEX_LOD_COMPUTED_FORCE_DELTA=74, std::next(ATEST) placement)
   - widenRegs rules for AND_HHH_v4i8, ICMP_HHH_v4*8, S8_TO_S32_XH, S16_TO_F32_XH,
     LD_VAR_SPECIAL_W_XH_*
2. PostMachineScheduler (libGLES_mali.so 0x1f8c3b0 / 0x1f8bdc0 / 0x1f879b4 / 0x1efebc0):
   - OBFlushState + getOpdBuffFlushes (155-opcode clauseTy==1 64-bit integer ALU set)
   - Post-CrossLane discard-mod gating (+0x428/+0x429, avoidDelayingDiscardModOver +
     StagingRegisterTracker::needsWaitBefore)
"""

import glob
import hashlib
import json
import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_post_machine_scheduler,
    run_valhall_finalize,
)


class TestV199PostMachineScheduler(unittest.TestCase):
    def test_delay_flushes_avoids_clause_ty1_switch(self) -> None:
        """Prefer clauseTy==0 (U16_TO_F32_XH) over clauseTy==1 (SHADD_XXRX_u64) after clauseTy==0."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r1, $h4

bb.0 (%ir-block.0):
  liveins: $r0, $r1, $h4
  $r2 = FADD_f32 $r0, 0, $r1, 0, 0
  $d4 = SHADD_XXRX_u64 $d0, 0, $r1, 0, 0
  $r5 = U16_TO_F32_XH $h4, 0, 0
  $r6 = FADD_f32 $r2, 0, $r5, 0, 0
  C_EOS
"""
        out, _ = run_post_machine_scheduler(mir)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        idx_u16 = next((i for i, ln in enumerate(lines) if "U16_TO_F32_XH" in ln), -1)
        idx_shadd = next((i for i, ln in enumerate(lines) if "SHADD_XXRX_u64" in ln), -1)
        self.assertGreaterEqual(idx_u16, 0)
        self.assertGreaterEqual(idx_shadd, 0)
        self.assertLess(
            idx_u16,
            idx_shadd,
            f"Expected clauseTy==0 U16_TO_F32_XH before clauseTy==1 SHADD_XXRX_u64:\n{out}",
        )

    def test_v199_promoted_post_ra_shaders_exact(self) -> None:
        """Sweep-200 shaders fixed by OBFlushState and post-CrossLane gating match oracle."""
        sids = ["dc13b28b", "dd1a6ee7", "ddc42611"]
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


class TestV199ValhallFinalize(unittest.TestCase):
    def test_entry_nop_before_blend_frag_term(self) -> None:
        """ValhallFinalize inserts NOP 361473 (MOD_WAIT_ALL) before BLEND_FRAG_TERM_ at MBB.begin() when an in-flight message-passing op enters the block."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $q0, $r11, $r60, $r61, $h123

bb.0 (%ir-block.0):
  successors: %bb.2(0x40000000), %bb.1(0x40000000)
  liveins: $q0, $r11, $r60, $r61, $h123
  $r8 = LD_VAR_IMM_W_f32 $r61, 0, 0, 0, 11, 0, 49423674608644
  BRANCH $r11, 0, %bb.2, 0, 275457

bb.1 (%ir-block.1):
  successors: %bb.2(0x80000000)
  liveins: $q0, $r60, $r61, $h123
  $r9 = LD_VAR_IMM_W_f32 $r61, 0, 1, 0, 11, 0, 49423674608644

bb.2 (%ir-block.2):
  successors: %bb.3(0x80000000)
  liveins: $q0, $r60, $h123
  BLEND_FRAG_TERM_v4f32 $q0, 0, $blenddescriptor0, 0, %bb.3, 0, $r60, 0, 42218238599172, implicit $h123

bb.3 (%ir-block.3, address-taken):
  C_EOS
"""
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("NOP 361473", out)


if __name__ == "__main__":
    unittest.main()
