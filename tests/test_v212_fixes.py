"""Regression tests for Checkpoint v212 fixes (mem2reg global sweep/barrier order, ValhallFinalize ATEST/BLEND_FRAG_TERM, lir2llvm simg/IO matching)."""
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


class TestV212Fixes(unittest.TestCase):
    def _assert_full_exact(self, prefix: str) -> None:
        spv = _find_sweep200(prefix)
        res = compare_waterfall(spv, stop_at=None)
        fd = res.first_divergence
        self.assertTrue(
            res.is_exact,
            f"{prefix} diverged at {fd.stage_label if fd else 'unknown'}",
        )

    def test_shard1_finalize_atest_discard_barrier_f0ab0201(self) -> None:
        """ValhallFinalize treats ATEST (with hasAnyDiscard) as all-slot LR barrier."""
        self._assert_full_exact("f0ab0201")

    def test_shard1_finalize_blend_frag_term_wait_f011f60b(self) -> None:
        """ValhallFinalize marks BLEND_FRAG_TERM_ -> CALL_NOSTACK_NORET_BLEND segment EndIsWait=true."""
        self._assert_full_exact("f011f60b")

    def test_mem2reg_component_order_f42c882a(self) -> None:
        """mem2reg _lower_memcpy_edges preserves component ptrset order for op_223 barriers."""
        self._assert_full_exact("f42c882a")

    def test_mem2reg_component_order_ff46e536(self) -> None:
        """mem2reg _lower_memcpy_edges + pre_dead_uids protection on ff46e536."""
        self._assert_full_exact("ff46e536")

    def test_cs_ld_var_io_matching_no_regression(self) -> None:
        """lir2llvm IO matching preserves cs_ld_var and cs_ld_var_flat exact parity."""
        for name in ("cs_ld_var.spv", "cs_ld_var_flat.spv"):
            spv = Path("shaders/synthesized") / name
            res = compare_waterfall(spv, stop_at="DummyModulePass")
            fd = res.first_divergence
            self.assertTrue(
                res.is_exact,
                f"{name} diverged at {fd.stage_label if fd else 'unknown'}",
            )


if __name__ == "__main__":
    unittest.main()
