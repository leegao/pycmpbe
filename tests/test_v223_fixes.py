"""Regression tests for Checkpoint v223 MaliIC (occ=1) fixes."""

import glob
import json
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


def _load_cached(prefix: str) -> dict | None:
    files = glob.glob(
        f"/working_dir/c_5a4cfd0a94299d21/artifacts/mali_ic_cache/{prefix}*.json"
    )
    if not files:
        return None
    with open(files[0]) as f:
        return json.load(f)


class TestV223MaliICFixes(unittest.TestCase):
    def test_ac3484a7f0df_exact_select_to_or_i32(self):
        d = _load_cached("ac3484a7f0df")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])

    def test_6d990427b069_exact_unbc_phi_and_blank_lines(self):
        d = _load_cached("6d990427b069")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])

    def test_deb3a08e5588_exact_icmp_ne_xor_sext(self):
        d = _load_cached("deb3a08e5588")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])

    def test_a867b2083a60_fcmp_complexity_and_fmax_gate(self):
        d = _load_cached("a867b2083a60")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertIn("%556 = and i1 %551, %555", out)
        self.assertNotIn("fcmp nsz contract malinnan oge", out)

    def test_icmp_eq_and_pow2_select_m1_0_with_xor_unit(self):
        ir = """define i32 @t(i32 %0, i1 %1) {
  %2 = and i32 %0, 8
  %3 = icmp eq i32 %2, 8
  %4 = select i1 %3, i32 -1, i32 0
  %5 = xor i1 %3, true
  %6 = or i1 %5, %1
  %7 = zext i1 %6 to i32
  %8 = add i32 %4, %7
  ret i32 %8
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed or out != ir)
        self.assertIn("icmp eq i32", out)
        self.assertIn("sext i1", out)
        self.assertIn("xor i1", out)


if __name__ == "__main__":
    unittest.main()
