"""Unit tests for Checkpoint v80 fixes: trace_shape MaliIC closure, MaliIC fixes, and gap_finder MIR stop-at."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import (
    _compute_sink_release_positions,
    _sink_single_bb_uses,
    run_mali_ic,
)
from mali_r54p3_cmpbe.tools.gap_finder import MIR_END_ALIASES
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV80Fixes(unittest.TestCase):
    def test_mali_ic_trace_shape_has_v80_helpers(self) -> None:
        shape = KNOWN_PASS_SHAPES["MaliIC"]
        for sym in (
            "InstCombinerImpl::foldIntegerTypedPHI",
            "Mali::MaliInstCombiner::SimplifySelectsFeedingBinaryOp",
            "sub_000d5d44",
            "sub_000d632c",
            "sub_000d674c",
            "sub_000d74e4",
        ):
            self.assertIn(sym, shape.expected_helpers)

    def test_dual_select_fmul_identity_fold(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.test.cond()
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %5 = select i1 %1, float %2, float 1.000000e+00
  %6 = select i1 %1, float %3, float %4
  %7 = fmul nsz malinnan float %5, %6
  call void @llvm.bifrost.st.var.f32(float %7)
  ret void
}"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %2, %3", out)
        self.assertIn("select nsz malinnan i1 %1", out)

    def test_constant_fold_bitcast_float_to_i32(self) -> None:
        ir = """define void @__start() {
  %1 = bitcast float 1.000000e+00 to i32
  call void @llvm.bifrost.st.var.i32(i32 %1)
  ret void
}"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("i32 1065353216", out)

    def test_rpo_release_position_sink_ordering(self) -> None:
        orig = [
            "  %5 = extractelement <4 x float> %2, i64 0",
            "  %6 = extractelement <4 x float> %3, i64 0",
            "  %7 = bitcast float %6 to i32",
            "  %8 = fadd nsz malinnan float %4, %6",
            "  %9 = bitcast float %8 to i32",
            "  %10 = select i1 %1, i32 0, i32 %9",
            "  %11 = call nsz malinnan float @llvm.fma.f32(float %5, float %8, float %4)",
            "  %12 = select i1 %1, i32 0, i32 %7",
            "  br i1 %1, label %14, label %13",
            "13: ; preds = %0",
            "  call void @llvm.bifrost.st.var.f32(float %11)",
            "  br label %14",
            "14: ; preds = %0, %13",
            "  ret void",
        ]
        # After DCE erases %10/%9 (before %11) and %12/%7 (after %11):
        cur = [
            "  %5 = extractelement <4 x float> %2, i64 0",
            "  %6 = extractelement <4 x float> %3, i64 0",
            "  %8 = fadd nsz malinnan float %4, %6",
            "  %11 = call nsz malinnan float @llvm.fma.f32(float %5, float %8, float %4)",
            "  br i1 %1, label %14, label %13",
            "13: ; preds = %0",
            "  call void @llvm.bifrost.st.var.f32(float %11)",
            "  br label %14",
            "14: ; preds = %0, %13",
            "  ret void",
        ]
        orig_pos, rel_pos = _compute_sink_release_positions(orig, cur)
        self.assertGreater(rel_pos["%6"], orig_pos["%11"])
        sunk, changed = _sink_single_bb_uses(cur, orig_pos=orig_pos, release_pos=rel_pos)
        self.assertTrue(changed)
        joined = "\n".join(sunk)
        # %6 is released at line 7 (after %11 at line 6), so %6 sinks LAST and lands above %5
        self.assertLess(joined.find("%6 = extractelement"), joined.find("%5 = extractelement"))

    def test_gap_finder_mir_end_aliases(self) -> None:
        self.assertIn("mir-end", MIR_END_ALIASES)
        self.assertIn("ValhallFinalize", MIR_END_ALIASES)
        self.assertIn("all", MIR_END_ALIASES)


if __name__ == "__main__":
    unittest.main()
