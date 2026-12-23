"""Checkpoint v192 regression tests: C++17 ValhallInstructionPatcher,
ValhallSpillVectorizer, BranchFolderPass LaneBitmask/liveins, and
post-RA TailDuplicateBase in libpyllvm15.so.
"""
import os
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.verify.oracle import compare_waterfall

SWEEP_DIR = Path(__file__).resolve().parent.parent / "shaders" / "sweep-200"
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts" / "oracle_cache"


def _find_spv(prefix: str) -> Path:
    matches = list(SWEEP_DIR.glob(f"{prefix}*.spv"))
    if not matches:
        raise FileNotFoundError(f"No shader matching {prefix}* in {SWEEP_DIR}")
    return matches[0]


@unittest.skipUnless(CACHE_DIR.is_dir() and SWEEP_DIR.is_dir(), "Requires sweep-200 & oracle cache")
class TestV192Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MALI_ORACLE_CACHE_DIR", str(CACHE_DIR))

    def _assert_pass_exact(self, prefix: str, stop_at: str):
        spv = _find_spv(prefix)
        rep = compare_waterfall(spv, stop_at=stop_at)
        target = [c for c in rep.comparisons if c.pass_name == stop_at]
        self.assertTrue(target, f"{stop_at} not found in waterfall for {prefix}")
        for c in target:
            self.assertTrue(c.matched, f"{prefix} diverged at {stop_at}")

    def test_vip_ld_var_vmu_multi_bb(self):
        """ValhallInstructionPatcher: VARYING_MODE_UPDATE + LD_VAR_IMM_W_* patching."""
        self._assert_pass_exact("d0e74f88", "ValhallInstructionPatcher")

    def test_vip_mov_superreg_strip(self):
        """ValhallInstructionPatcher: strip super-reg implicit-def on MOV_i32."""
        self._assert_pass_exact("d021cfe3", "ValhallInstructionPatcher")

    def test_vip_blend_call_lowering(self):
        """ValhallInstructionPatcher: PSEUDO_CALL_BLEND_IND_* + emitStackInit."""
        self._assert_pass_exact("d2b3a318", "ValhallInstructionPatcher")

    def test_vip_store_hxx_i16_force_modifier(self):
        """ValhallInstructionPatcher: setForceModifier on FI STORE_HXX_i16."""
        self._assert_pass_exact("d8dc896d", "ValhallInstructionPatcher")

    def test_vsv_gap_packing_layout(self):
        """ValhallSpillVectorizer: first-fit padding-gap frame offset layout."""
        self._assert_pass_exact("d3e7ef59", "ValhallSpillVectorizer")

    def test_vsv_4way_out_of_order_load_grouping(self):
        """ValhallSpillVectorizer: 4-way LOAD_i128 coalescing across >16 insns."""
        self._assert_pass_exact("d125b0d0", "ValhallSpillVectorizer")

    def test_vsv_store_min_pos_anchor(self):
        """ValhallSpillVectorizer: anchor vectorized STORE_i64 at earliest store."""
        self._assert_pass_exact("d5acb972", "ValhallSpillVectorizer")
        self._assert_pass_exact("dbac9033", "ValhallSpillVectorizer")


if __name__ == "__main__":
    unittest.main()
