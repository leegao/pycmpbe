"""Regression unit tests for Checkpoint v103 ISel & trace_shape fixes."""
import difflib
from pathlib import Path
import unittest

import mali_r54p3_cmpbe.mir_passes.isel as isel_mod
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV103MirISel(unittest.TestCase):
    def test_valhall_update_mode_registered_in_trace_shape(self):
        """ValhallUpdateMode (0x1fc6310) and v103 helpers are registered in KNOWN_PASS_SHAPES."""
        self.assertIn("ValhallUpdateMode", KNOWN_PASS_SHAPES)
        spec = KNOWN_PASS_SHAPES["ValhallUpdateMode"]
        self.assertEqual(spec.oracle_entry_rva, "0x1fc6310")
        self.assertIn("ValhallUpdateMode::runOnMachineFunction", spec.expected_helpers)

        gcp = KNOWN_PASS_SHAPES["ValhallGlobalConstProp"]
        self.assertIn("Valhall::NewFAUAllocation::joinImpl", gcp.expected_helpers)
        self.assertIn(
            "Valhall::NewFAUAllocation::tryReuseForPageJoin<...>",
            gcp.expected_helpers,
        )

        mali_ic = KNOWN_PASS_SHAPES["MaliIC"]
        self.assertIn("Mali::MaliInstCombiner::allowBitwidthIncrease", mali_ic.expected_helpers)
        self.assertIn("InstCombinerImpl::foldOrOfICmps", mali_ic.expected_helpers)

    def test_tex_modifier_constants_present(self):
        """TEX_GATHER_NOCONV (.skip=45111967008772) and TEX_SINGLE_NOCONV (88093280259) are modeled."""
        src = Path(isel_mod.__file__).read_text()
        self.assertIn("45111967008772", src)
        self.assertIn("88093280259", src)
        self.assertIn("_is_known_zero_or_one_i32", src)
        self.assertIn("_can_cheaply_negate_f32", src)

    def test_v103_exact_isel_shaders_with_oracle_cache(self):
        """Verify all 7 shaders fixed in v103 remain exact (and d7d2e24f <= 14 lines) when cache is present."""
        cache_dir = Path(__file__).resolve().parents[2] / "artifacts" / "oracle_cache"
        if not cache_dir.is_dir():
            self.skipTest("Warm oracle cache not present")

        from mali_r54p3_cmpbe.tools.diff_isel import eval_isel, resolve_shader_path
        from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache

        cache = OracleDumpCache(str(cache_dir))
        sweep_dir = str(Path(__file__).resolve().parents[1] / "shaders" / "sweep-200")

        exact_shaders = [
            "da91e6b0",
            "d2557752",
            "d5ded472",
            "dc598756",
            "d7b05c5b",
            "d3b66d87",
            "d8e271e1",
        ]
        for prefix in exact_shaders:
            spv = resolve_shader_path(prefix, sweep_dir)
            if not spv:
                continue
            py_m, or_m, _ = eval_isel(spv, cache)
            self.assertIsNotNone(py_m)
            self.assertEqual(
                py_m,
                or_m,
                f"{prefix} regressed from exact ISel parity",
            )

        spv = resolve_shader_path("d7d2e24f", sweep_dir)
        if spv:
            py_m, or_m, _ = eval_isel(spv, cache)
            diff_lines = sum(
                1
                for ln in difflib.unified_diff(
                    or_m.splitlines(), py_m.splitlines(), n=0
                )
                if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
            )
            self.assertLessEqual(
                diff_lines,
                14,
                f"d7d2e24f regressed to {diff_lines} diff lines",
            )


if __name__ == "__main__":
    unittest.main()
