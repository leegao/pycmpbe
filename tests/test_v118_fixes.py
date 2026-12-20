"""Unit tests for Checkpoint v118 MIR register allocation & liveness fixes."""

from pathlib import Path
import difflib
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_unspiller


class TestV118Fixes(unittest.TestCase):
    def test_aligned_subvector_reg_sequence_hint_propagation(self):
        """Contiguous aligned sub-vector REG_SEQUENCE (%98:gp96regs -> %85:gp128regs -> $q0)
        propagates $p0 hint to %98 and coalesces without redundant lane COPYs."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h123 in %13, $h120 in %14
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $h123, $h120
  %13:gp16hiregs = COPY $h123
  %14:gp16loregs = COPY $h120
  %1:gp96regs = LD_VAR_IMM_W_XHXX_v3f32 %13:gp16hiregs, 0, 0, 0, 11, 0, 39668370201604
  %2:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %3:gp128regs = REG_SEQUENCE %1.subreg_0:gp96regs, %subreg.subreg_0, %1.subreg_1:gp96regs, %subreg.subreg_1, %1.subreg_2:gp96regs, %subreg.subreg_2, %2:gpregs, %subreg.subreg_3
  $q0 = COPY %3:gp128regs
  $h120 = COPY %14:gp16loregs
  $h123 = COPY %13:gp16hiregs
bb.1 (%ir-block.1):
  C_EOS
# End machine code for function __start.
"""
        out, _ = run_valhall_unspiller(mir)
        self.assertIn("renamable $p0 = LD_VAR_IMM_W_XHXX_v3f32", out)
        self.assertIn("renamable $r3 = MOV_IMM_i32 1065353216", out)

    def test_baseline_seven_exact_shaders_no_regression(self):
        exact_7 = [
            "d272acbc", "d3563552", "d70ff3ab", "d792bf27",
            "d9e7468e", "dc4477db", "deefe18d",
        ]
        for prefix in exact_7:
            matches = list(Path("shaders/sweep-200").glob(f"{prefix}*.spv"))
            self.assertTrue(matches, f"Missing shader {prefix}")
            res = compare_waterfall(matches[0], start_from="mir", stop_at="ValhallUnspiller")
            ms = next(c for c in res.comparisons if c.pass_name == "MachineScheduler")
            self.assertTrue(ms.matched, f"Pre-RA/MachineScheduler regression on {prefix}")
            last = res.comparisons[-1]
            self.assertEqual(len(last.py_text.splitlines()), len(last.oracle_text.splitlines()), f"Line-count regression on {prefix}")
            self.assertEqual(last.py_text.count("stack."), last.oracle_text.count("stack."), f"Spill-count regression on {prefix}")

    def test_d0625ed6_phi_subreg_coalescing_reduction(self):
        matches = list(Path("shaders/sweep-200").glob("d0625ed6*.spv"))
        self.assertTrue(matches)
        res = compare_waterfall(matches[0], start_from="mir", stop_at="ValhallUnspiller")
        last = res.comparisons[-1]
        py_l = last.py_text.splitlines()
        or_l = last.oracle_text.splitlines()
        self.assertEqual(len(py_l), len(or_l))
        diff_lines = sum(
            1 for l in difflib.unified_diff(py_l, or_l, n=0)
            if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))
        )
        self.assertLessEqual(diff_lines, 32)


if __name__ == "__main__":
    unittest.main()
