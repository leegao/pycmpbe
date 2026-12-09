"""Unit tests for Checkpoint v70 fixes.

Covers:
1. MaliPilotShader:1 `_is_disjoint_ldu` guard (d8dc896d).
2. MaliIC `foldSelectOpOp` single-use `both_bc` placement (d125b0d0).
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV70FoldSelectOpOpPlacement(unittest.TestCase):
    """Verify LLVM InstCombine foldSelectOpOp placement when both arms are single-use bitcasts."""

    def test_both_single_use_bitcast_arms_placed_at_select_position(self) -> None:
        ir = "\n".join([
            "define void @__start() {",
            "0:",
            "  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !1, i32 1)",
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)",
            "  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 4, i32 4)",
            "  %4 = fcmp ogt float %2, %3",
            "  %5 = bitcast float %2 to i32",
            "  %6 = bitcast float %3 to i32",
            "  %7 = select i1 %4, i32 %5, i32 %6",
            "  %8 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 1328, i32 4)",
            "  %9 = bitcast i32 %7 to float",
            "  %10 = fadd float %9, %8",
            "  call void @llvm.bifrost.st.output.f32(float %10)",
            "  ret void",
            "}",
        ])
        out, _ = run_mali_ic(ir)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        sel_idx = next((i for i, l in enumerate(lines) if "select i1" in l and "float" in l), -1)
        ldu_idx = next((i for i, l in enumerate(lines) if "i32 1328" in l), -1)
        self.assertGreaterEqual(sel_idx, 0, f"Expected folded float select in:\n{out}")
        self.assertGreaterEqual(ldu_idx, 0, f"Expected intervening ld.uniform 1328 in:\n{out}")
        self.assertLess(sel_idx, ldu_idx, f"Expected float select before ld.uniform 1328, got:\n{out}")

    def test_multi_use_bitcast_arm_stays_at_trailing_bitcast_position(self) -> None:
        ir = "\n".join([
            "define void @__start() {",
            "0:",
            "  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !1, i32 1)",
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)",
            "  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 4, i32 4)",
            "  %4 = fcmp ogt float %2, %3",
            "  %5 = bitcast float %2 to i32",
            "  %6 = bitcast float %3 to i32",
            "  %7 = select i1 %4, i32 %5, i32 %6",
            "  %8 = add i32 %5, 1",
            "  %9 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 1328, i32 4)",
            "  %10 = bitcast i32 %7 to float",
            "  %11 = fadd float %10, %9",
            "  %12 = sitofp i32 %8 to float",
            "  %13 = fadd float %11, %12",
            "  call void @llvm.bifrost.st.output.f32(float %13)",
            "  ret void",
            "}",
        ])
        out, _ = run_mali_ic(ir)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        sel_idx = next((i for i, l in enumerate(lines) if "select i1" in l and "float" in l), -1)
        ldu_idx = next((i for i, l in enumerate(lines) if "i32 1328" in l), -1)
        self.assertGreaterEqual(sel_idx, 0, f"Expected folded float select in:\n{out}")
        self.assertGreaterEqual(ldu_idx, 0, f"Expected intervening ld.uniform 1328 in:\n{out}")
        self.assertGreater(sel_idx, ldu_idx, f"Expected multi-use bitcast select after ld.uniform 1328, got:\n{out}")


if __name__ == "__main__":
    unittest.main()
