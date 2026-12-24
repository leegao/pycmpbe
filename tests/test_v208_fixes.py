import glob
import unittest
from pathlib import Path
from mali_r54p3_cmpbe.cli import compare_waterfall


class TestV208Fixes(unittest.TestCase):
    """Regression tests for Checkpoint v208 PostMachineScheduler, MaliFIElimination & ValhallFinalize fixes."""

    def _assert_sweep200_exact(self, prefix: str, stop_at: str | None = None):
        matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
        if not matches:
            self.skipTest(f"sweep-200 shader {prefix} not present")
        rep = compare_waterfall(matches[0], stop_at=stop_at)
        diffs = [c.stage_label for c in rep.comparisons if c.py_text != c.oracle_text]
        self.assertEqual(diffs, [], f"{prefix} diverged at {diffs[:3]}")

    def test_pipe3_table_count_and_entries(self):
        inc = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_pipe3_opcodes.inc").read_text()
        entries = [line.strip().strip('",') for line in inc.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(entries), 508)
        self.assertEqual(entries, sorted(entries))
        self.assertIn("CUBE_SSEL", entries)
        self.assertNotIn("CUBEFACE2_f32", entries)
        self.assertIn("AND_i32", entries)
        self.assertIn("CLPER", entries)

    def test_v208_pipe3_cube_regressions_closed(self):
        for pfx in ("d114e15c", "d0e74f88", "d7cb0570"):
            self._assert_sweep200_exact(pfx)

    def test_v208_valhall_finalize_db67dc3b_closed(self):
        self._assert_sweep200_exact("db67dc3b")

    def test_v208_per_def_livecount_closed(self):
        for pfx in ("d78867ed", "d1c1ab8d"):
            self._assert_sweep200_exact(pfx)

    def test_v208_wide_staging_and_blend_entry_wait_closed(self):
        self._assert_sweep200_exact("ddd2441f")

    def test_v208_get_merge_cost_max_in_flight_tiebreak_closed(self):
        for pfx in ("d338ddaf", "dcd9a220"):
            self._assert_sweep200_exact(pfx)

    def test_v208_pseudo_load_store_sched_and_fi_split_mmo_exact(self):
        for pfx in ("df40b355", "d7f24494"):
            self._assert_sweep200_exact(pfx, stop_at="MaliFIElimination")


if __name__ == "__main__":
    unittest.main()
