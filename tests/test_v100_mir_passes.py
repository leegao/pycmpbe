"""Checkpoint v100 unit & regression tests for pre-RA MIR passes, ISel, and trace_shape specs."""

import glob
import unittest

from mali_r54p3_cmpbe import cli
from mali_r54p3_cmpbe.verify import trace_shape


class TestV100MirPassesAndISel(unittest.TestCase):
    """Verify v100 fixes across M0 (trace_shape), M1 (AllocateFAU), M2 (TexCombine), M3 (SmallConst/GCP), M4 (ISel)."""

    def _assert_all_match(self, prefix: str, stop_at: str = "ValhallGlobalConstProp") -> None:
        paths = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
        self.assertTrue(paths, f"Missing sweep-200 shader {prefix}")
        rep = cli.compare_waterfall(paths[0], stop_at=stop_at)
        mismatches = [c.stage_label for c in rep.comparisons if not c.matched]
        self.assertEqual(mismatches, [], f"Expected ALL_MATCH through {stop_at} on {prefix}, got {mismatches}")

    def test_m0_trace_shape_mir_specs_populated(self) -> None:
        """All 8 pre-RA MIR passes have rich PassShapeSpec entries in trace_shape.py."""
        expected_passes = [
            "ValhallMachineOptimizeNode",
            "ValhallAllocateFAU",
            "ValhallOptimizeRegSequence",
            "ValhallPropagateOutputModifiers",
            "ValhallPropagateInputModifiers",
            "ValhallPeepholeOptimizer",
            "ValhallSmallConstantPropagation",
            "ValhallGlobalConstProp",
        ]
        for name in expected_passes:
            spec = trace_shape.KNOWN_PASS_SHAPES.get(name)
            self.assertIsNotNone(spec, f"Missing PassShapeSpec for {name}")
            self.assertGreaterEqual(len(spec.expected_helpers), 4, f"Too few expected_helpers for {name}")

    def test_m1_allocate_fau_machine_sinking(self) -> None:
        """MachineSinking post-dom / loop-depth / PHI-edge dominance + pure TEX/LOAD sinking."""
        self._assert_all_match("d1295a47", stop_at="ValhallSmallConstantPropagation")
        for prefix in ("d5e06941", "ddc42611", "d18fb1bc"):
            self._assert_all_match(prefix)

    def test_m2_tex_combine_dual_pass(self) -> None:
        """Barrier-segmented two-pass ValhallTexCombine (.skip relaxation on Pass 2)."""
        for prefix in ("d7cb0570", "d1a9e5ba"):
            self._assert_all_match(prefix)

    def test_m3_small_const_and_gcp_rules(self) -> None:
        """31-entry small-const table, AND_XHX_i32 widening guard, CSEL_s32 FAU guard, $sample pair fold."""
        for prefix in ("d7b05c5b", "d338ddaf", "d425b9ec", "d99fb7cc"):
            self._assert_all_match(prefix)

    def test_m4_isel_fexp2_cse_and_cgp_sink_cmp(self) -> None:
        """PSEUDO_FEXP2_MUL_FAST multi-use CSE (d4ff409e) and CodeGenPrepare::sinkCmpExpression (d63d1e5f)."""
        self._assert_all_match("d4ff409e", stop_at="ValhallSmallConstantPropagation")
        self._assert_all_match("d63d1e5f")


if __name__ == "__main__":
    unittest.main()
