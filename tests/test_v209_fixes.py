"""Regression tests for Checkpoint v209 fixes.

Covers:
  1. ValhallFinalize split-load/store cluster (df40b355, d7f24494):
     - Explicit-only producer DefUnits (matching ValhallClauseDepAnalysis
       0x1e53600 -> 0x1e5e260 getAsyncDestReg) while retaining implicit-def
       in consumer RedefUnits.
     - AAResultsWrapperPass + intra-BB getSimpleAddrRange() NoAlias
       disambiguation for IADD_*_u64 / IADD_IMM_* pointer offsets.
  2. PostMachineScheduler cross-block staging lane mask (d98ec91c):
     - seedCrossBlockStaging respects LI.LaneMask via MCRegUnitMaskIterator
       (matching ScheduleDAGMIValhall::enterRegion 0x1f8ede0 lines 154-170)
       so dead subregisters of partially live super-registers (e.g. $q20:0x3F
       excluding $r43) do not spuriously seed active staging registers.
"""

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_sweep_shader(prefix: str) -> str:
    matches = sorted(glob.glob(str(REPO_ROOT / "shaders" / "sweep-200" / f"{prefix}*.spv")))
    if not matches:
        raise FileNotFoundError(f"No sweep-200 shader matching {prefix}")
    return matches[0]


class TestV209Fixes(unittest.TestCase):
    def test_df40b355_valhall_finalize_split_load_exact(self):
        res = compare_waterfall(_find_sweep_shader("df40b355"), stop_at=None)
        self.assertTrue(
            res.is_exact,
            f"df40b355 diverged at {res.first_divergence.pass_name if res.first_divergence else 'unknown'}",
        )

    def test_d7f24494_valhall_finalize_split_store_exact(self):
        res = compare_waterfall(_find_sweep_shader("d7f24494"), stop_at=None)
        self.assertTrue(
            res.is_exact,
            f"d7f24494 diverged at {res.first_divergence.pass_name if res.first_divergence else 'unknown'}",
        )

    def test_d98ec91c_cross_block_staging_lane_mask_exact(self):
        res = compare_waterfall(_find_sweep_shader("d98ec91c"), stop_at=None)
        self.assertTrue(
            res.is_exact,
            f"d98ec91c diverged at {res.first_divergence.pass_name if res.first_divergence else 'unknown'}",
        )


if __name__ == "__main__":
    unittest.main()
