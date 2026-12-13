import os
import unittest

from mali_r54p3_cmpbe.verify.audit import compare_waterfall


class TestV89MirAndSweep(unittest.TestCase):
    def _assert_full_waterfall_exact(self, spv_path: str):
        self.assertTrue(os.path.exists(spv_path), f"Missing shader: {spv_path}")
        res = compare_waterfall(spv_path)
        mismatches = [c.stage_label for c in res.comparisons if not c.matched]
        self.assertEqual(
            mismatches,
            [],
            f"{spv_path} diverged at {mismatches[:3]} ({len(res.comparisons) - len(mismatches)}/{len(res.comparisons)})",
        )

    def test_d3563552_full_96_stages_exact(self):
        self._assert_full_waterfall_exact(
            "shaders/sweep-200/d356355266a545d06f86aff704214234ba6cf163e9568b5fe56237930d6825ab.spv"
        )

    def test_cs_wmask_valhall_finalize_exact(self):
        self._assert_full_waterfall_exact("shaders/synthesized/cs_wmask.spv")

    def test_cs_barrier_valhall_finalize_exact(self):
        self._assert_full_waterfall_exact("shaders/synthesized/cs_barrier.spv")

    def test_cs_fcmp_and_valhall_finalize_exact(self):
        self._assert_full_waterfall_exact("shaders/synthesized/cs_fcmp_and.spv")

    def test_cs_tex_single_through_post_ra_exact(self):
        res = compare_waterfall("shaders/synthesized/cs_tex_single.spv")
        matched = sum(1 for c in res.comparisons if c.matched)
        self.assertGreaterEqual(
            matched,
            87,
            f"Expected >= 87/88 stages exact, got {matched}/{len(res.comparisons)}",
        )


if __name__ == "__main__":
    unittest.main()
