"""Regression tests for Checkpoint v210 fixes (96/100 sweep-200 Shard 0 exact, 0 post-RA diffs)."""
from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall


def _find_sweep200(prefix: str) -> Path:
    matches = sorted(glob.glob(f"shaders/sweep-200/{prefix}*.spv"))
    if not matches:
        raise FileNotFoundError(f"No sweep-200 shader matching {prefix}")
    return Path(matches[0])


class TestV210Fixes(unittest.TestCase):
    def _assert_full_exact(self, prefix: str) -> None:
        spv = _find_sweep200(prefix)
        res = compare_waterfall(spv, stop_at=None)
        fd = res.first_divergence
        self.assertTrue(
            res.is_exact,
            f"{prefix} diverged at {fd.stage_label if fd else 'unknown'}",
        )

    def test_strike1_antidep_blend_fallback_ddb2a4a0(self) -> None:
        """MaliAggressiveAntiDepBreaker blend-fallback live-out renaming."""
        self._assert_full_exact("ddb2a4a0")

    def test_strike2_dependency_psv_d52c8ad5(self) -> None:
        """ValhallDependencyPseudoSourceValue TargetCustom MMO aliasing."""
        self._assert_full_exact("d52c8ad5")

    def test_strike2_dependency_psv_d2195b26(self) -> None:
        """ValhallDependencyPseudoSourceValue + ValhallFinalize mayMemAlias."""
        self._assert_full_exact("d2195b26")

    def test_strike3_uniform_subregs_branchfolder_dcf46035(self) -> None:
        """Uniform/special SubRegs/SuperRegs SparseSet order in BranchFolderPass."""
        self._assert_full_exact("dcf46035")

    def test_strike3_uniform_subregs_branchfolder_dbac9033(self) -> None:
        """Uniform/special SubRegs/SuperRegs SparseSet order in BranchFolderPass."""
        self._assert_full_exact("dbac9033")

    def test_strike3_uniform_subregs_branchfolder_d8e271e1(self) -> None:
        """Uniform/special SubRegs/SuperRegs SparseSet order in BranchFolderPass."""
        self._assert_full_exact("d8e271e1")

    def test_strike3_blend_frag_term_slot_d8dc896d(self) -> None:
        """Uniform/special SubRegs + BLEND_FRAG_TERM_ non-fixed slot/kill/LR."""
        self._assert_full_exact("d8dc896d")

    def test_strike3_staging_try_emplace_dd194021(self) -> None:
        """StagingRegisterTracker::addStagingReg try_emplace (no pred overwrite)."""
        self._assert_full_exact("dd194021")


if __name__ == "__main__":
    unittest.main()
