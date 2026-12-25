"""Regression tests for Checkpoint v211 fixes (Shard 1 post-RA closures + 4 native C++17 post-RA passes)."""
from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.pipeline import (
    VALHALL_MIR_PASS_REGISTRY,
    _noop_mir_pass,
)
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_valhall_expand_viewport_transform,
    run_valhall_fixed_waits,
    run_valhall_single_back_edge,
    run_valhall_static_instr_count,
)


def _find_sweep200(prefix: str) -> Path:
    matches = sorted(glob.glob(f"shaders/sweep-200/{prefix}*.spv"))
    if not matches:
        raise FileNotFoundError(f"No sweep-200 shader matching {prefix}")
    return Path(matches[0])


_SAMPLE_POST_RA_MIR = """---
name:            main
body:             |
  bb.0 (%ir-block.0):
    $r0 = MOV_IMM_i32 1, 0, 0
    $r1 = IADD_u32 $r0, 0, $r0, 0, 0
    NOP 87041
...
"""


class TestV211Fixes(unittest.TestCase):
    def _assert_full_exact(self, prefix: str) -> None:
        spv = _find_sweep200(prefix)
        res = compare_waterfall(spv, stop_at=None)
        fd = res.first_divergence
        self.assertTrue(
            res.is_exact,
            f"{prefix} diverged at {fd.stage_label if fd else 'unknown'}",
        )

    def test_shard1_post_ra_sched_clause_ty1_f42c882a(self) -> None:
        """ValhallPostRASched DefCycleMap_ gated by !isClauseTy1Instr."""
        self._assert_full_exact("f42c882a")

    def test_shard1_post_ra_sched_mem_disjoint_ff46e536(self) -> None:
        """MMO mem_size propagation + same-MBB constant/strided disjointness."""
        self._assert_full_exact("ff46e536")

    def test_shard1_finalize_flow_skip_f97218f0(self) -> None:
        """ValhallFinalize FLOW_SKIP CutDef/LastCrossLane/predNeededHelpers."""
        self._assert_full_exact("f97218f0")

    def test_shard1_finalize_modular_residue_alias_f9b49991(self) -> None:
        """ValhallFinalize mayMemAlias power-of-2 stride modular-residue disjointness."""
        self._assert_full_exact("f9b49991")

    def test_four_small_post_ra_passes_registered_native(self) -> None:
        """All 4 small post-RA passes are wired to native C++17 passes (not _noop_mir_pass)."""
        for name in (
            "ValhallSingleBackEdge",
            "ValhallExpandViewportTransform",
            "ValhallFixedWaits",
            "ValhallStaticInstrCount",
        ):
            self.assertIn(name, VALHALL_MIR_PASS_REGISTRY)
            self.assertIsNot(VALHALL_MIR_PASS_REGISTRY[name], _noop_mir_pass)

    def test_four_small_post_ra_passes_execute_cleanly(self) -> None:
        """Native C++17 small post-RA passes execute cleanly and preserve structured MIR."""
        from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir
        canonical = format_mir(parse_mir(_SAMPLE_POST_RA_MIR))
        for fn in (
            run_valhall_single_back_edge,
            run_valhall_expand_viewport_transform,
            run_valhall_fixed_waits,
            run_valhall_static_instr_count,
        ):
            out, changed = fn(canonical)
            self.assertFalse(changed)
            self.assertIn("MOV_IMM_i32", out)
            self.assertIn("NOP 87041", out)


if __name__ == "__main__":
    unittest.main()
