"""Checkpoint v88 unit tests: O-1 default MIR waterfall, O-2 fast gap_finder,
T0 trace_shape NewPM coverage, N1 pre-RA/post-RA MI scheduler & ValhallFinalize,
and O-3 sweep-200 ISel generalizations.
"""

from __future__ import annotations

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV88SchedulerAndISel(unittest.TestCase):
    def test_o1_waterfall_defaults_to_mir_valhall_finalize(self) -> None:
        rep = compare_waterfall(Path("shaders/probes/probe_01_frag_fadd.spv"))
        self.assertTrue(rep.all_matched, "probe_01_frag_fadd should be exact through ValhallFinalize")
        self.assertGreater(len(rep.comparisons), 80)
        self.assertIn("ValhallFinalize", rep.comparisons[-1].stage_label)

    def test_t0_newpm_trace_shape_entries_present(self) -> None:
        for pass_name in (
            "GVNPass",
            "MaliPilotShader",
            "MaliIDVSVariants",
            "MaliDeadVectorElementRemoval",
            "MaliIndexAllocation",
        ):
            self.assertIn(pass_name, KNOWN_PASS_SHAPES)

    def test_n1_golden_valhall_finalize_exact_set(self) -> None:
        """All 10 golden shaders reaching bit-exact ValhallFinalize in v88."""
        shaders = [
            "shaders/probes/probe_01_frag_fadd.spv",
            "shaders/probes/probe_07_frag_discard.spv",
            "shaders/probes/probe_10_comp_atomic.spv",
            "shaders/probes/probe_14_frag_atest.spv",
            "shaders/synthesized/cs_fadd.spv",
            "shaders/synthesized/cs_ld_pka.spv",
            "shaders/synthesized/cs_f16_to_f32.spv",
            "shaders/synthesized/cs_atest.spv",
            "shaders/synthesized/cs_discard.spv",
            "shaders/synthesized/cs_atom1_return.spv",
        ]
        for rel in shaders:
            rep = compare_waterfall(Path(rel), stop_at="ValhallFinalize", start_from="mir")
            first_diff = next((c.stage_label for c in rep.comparisons if not c.matched), None)
            self.assertTrue(rep.all_matched, f"{rel} diverged at {first_diff}")

    def test_o3_sweep200_d3563552_exact_through_allocate_fau(self) -> None:
        """Real-world sweep-200 shader matches oracle bit-exact through MIR #04 ValhallAllocateFAU."""
        matches = glob.glob("shaders/sweep-200/d3563552*.spv")
        self.assertTrue(matches, "d3563552 sweep-200 shader missing")
        rep = compare_waterfall(Path(matches[0]), stop_at="ValhallAllocateFAU", start_from="mir")
        first_diff = next((c.stage_label for c in rep.comparisons if not c.matched), None)
        self.assertTrue(rep.all_matched, f"d3563552 diverged at {first_diff}")


if __name__ == "__main__":
    unittest.main()
