"""Unit tests for Checkpoint v93 ISel, BURRSort scheduler, and pre-RA pass fixes."""
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_valhall_propagate_output_modifiers


class TestV93ISelAndScheduler(unittest.TestCase):
    """Regression tests for v93 ValhallDAGToDAGISel, BURRSort, and ValhallPropagateOutputModifiers."""

    def _find_sweep(self, prefix: str) -> Path:
        matches = sorted(Path("shaders/sweep-200").glob(f"{prefix}*.spv"))
        self.assertTrue(matches, f"Missing sweep-200 shader {prefix}")
        return matches[0]

    def test_d70ff3ab_strict_exact_through_global_const_prop(self) -> None:
        """BURRSort ComputeDepth gating + unfolded PSEUDO_FCLAMP_0_1_f32 makes d70ff3ab 100% exact."""
        rep = compare_waterfall(self._find_sweep("d70ff3ab"), stop_at="ValhallGlobalConstProp")
        for c in rep.comparisons:
            self.assertEqual(c.py_text, c.oracle_text, f"Diverged at {c.stage_label}")

    def test_d792bf27_isel_exact_with_branch_helper_lanes_and_fmin_clamp(self) -> None:
        """Branch-following helper-lane analysis + minnum(maxnum(x,0),C) commute + 71856384 TEX flags."""
        rep = compare_waterfall(self._find_sweep("d792bf27"), stop_at="ValhallDAGToDAGISel")
        mir = [c for c in rep.comparisons if "ValhallDAGToDAGISel" in c.stage_label][0]
        self.assertEqual(mir.py_text, mir.oracle_text)

    def test_d125b0d0_bb0_bb1_exact_after_burrsort_copytoreg(self) -> None:
        """BURRSort CopyToReg (excluding EXTRACT_SUBREG) + forward _flush_bb_exports."""
        rep = compare_waterfall(self._find_sweep("d125b0d0"), stop_at="ValhallDAGToDAGISel")
        mir = [c for c in rep.comparisons if "ValhallDAGToDAGISel" in c.stage_label][0]
        py_bb0 = mir.py_text.split("bb.2 ")[0]
        or_bb0 = mir.oracle_text.split("bb.2 ")[0]
        self.assertEqual(py_bb0, or_bb0)

    def test_d2ed37df_isel_exact_cubemap_and_fcmp_flags(self) -> None:
        """PSEUDO_CUBEMAP gp64regs + explicit-LOD gp96regs + i8/ceil/FCMP flags make d2ed37df ISel exact."""
        rep = compare_waterfall(self._find_sweep("d2ed37df"), stop_at="ValhallDAGToDAGISel")
        mir = [c for c in rep.comparisons if "ValhallDAGToDAGISel" in c.stage_label][0]
        self.assertEqual(mir.py_text, mir.oracle_text)

    def test_d37b0c0c_isel_exact_sethi_ullman_and_latency_burr_sort(self) -> None:
        """CalcNodeSethiUllmanNumber (0x2545dd0) + pure-data closestSucc + SUnit::Latency closes LD_ATTR_IMM_CO_*."""
        rep = compare_waterfall(self._find_sweep("d37b0c0c"), stop_at="ValhallDAGToDAGISel")
        mir = [c for c in rep.comparisons if "ValhallDAGToDAGISel" in c.stage_label][0]
        self.assertEqual(mir.py_text, mir.oracle_text)

    def test_da937411_isel_exact_fsub_canon_and_tex_grad_skip(self) -> None:
        """fsub(C, x) -> FADD(FNEG(x), C) + TEX_GRADIENT_CONV_i64_i64 .skip makes da937411 ISel exact."""
        rep = compare_waterfall(self._find_sweep("da937411"), stop_at="ValhallDAGToDAGISel")
        mir = [c for c in rep.comparisons if "ValhallDAGToDAGISel" in c.stage_label][0]
        self.assertEqual(mir.py_text, mir.oracle_text)

    def test_ddf8f19c_isel_exact_tex_helper_lanes_with_branch_ld_var(self) -> None:
        """Textures feeding discard/branch to ld.var preserve helper lanes (.skip=0) across all 4 TEX ops."""
        rep = compare_waterfall(self._find_sweep("ddf8f19c"), stop_at="ValhallDAGToDAGISel")
        mir = [c for c in rep.comparisons if "ValhallDAGToDAGISel" in c.stage_label][0]
        self.assertEqual(mir.py_text, mir.oracle_text)

    def test_unfolded_pseudo_fclamp_0_1_lowers_to_fadd_negzero(self) -> None:
        """Unfolded PSEUDO_FCLAMP_0_1_f32 lowers to FADD_f32 %x, 0, 2147483648, 0, 67585."""
        mir_in = (
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 1065353216, 0, 0\n"
            "  %1:gpregs = PSEUDO_FCLAMP_0_1_f32 %0:gpregs\n"
        )
        mir_out, changed = run_valhall_propagate_output_modifiers(mir_in)
        self.assertTrue(changed)
        self.assertIn("FADD_f32 %0:gpregs, 0, 2147483648, 0, 67585", mir_out)


if __name__ == "__main__":
    unittest.main()
