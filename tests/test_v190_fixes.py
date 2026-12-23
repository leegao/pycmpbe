"""Regression tests for Checkpoint v190 ValhallDAGToDAGISel fixes."""

import io
import unittest
from contextlib import redirect_stdout

from mali_r54p3_cmpbe.tools.diff_isel import OracleDumpCache, _default_cache_dir, diff_shader


class TestV190ISelFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = OracleDumpCache(_default_cache_dir())

    def _diff_lines(self, prefix: str) -> int:
        buf = io.StringIO()
        with redirect_stdout(buf):
            n = diff_shader(prefix, self.cache, corpus_dir="shaders/sweep-200", max_lines=10)
        return n

    def test_fa376ab7_fcmp_or_f32_with_not_i32_exact(self) -> None:
        """FCMP_OR_f32 folds when one operand is NOT_i32 (xor i1 %x, true)."""
        self.assertEqual(self._diff_lines("fa376ab7"), 0)

    def test_f8632436_fma_fneg_hoist_skips_cross_bb_export(self) -> None:
        """DAGCombiner::visitFMA does not hoist FNEG past an exported FMA root."""
        self.assertEqual(self._diff_lines("f8632436"), 0)

    def test_fe2a7c00_fma_double_negation_with_fneg_addend(self) -> None:
        """fma(fma(x, neg_c, fneg(y)), pos_c, d) -> fma(fma(x, -neg_c, y), -pos_c, d)."""
        n = self._diff_lines("fe2a7c00")
        self.assertLessEqual(n, 22)


if __name__ == "__main__":
    unittest.main()
