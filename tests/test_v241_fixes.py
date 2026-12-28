"""Regression tests for Checkpoint v241 fixes.

Covers:
1. MaliTTIImpl (0x0242c210) in libpyllvm15.so: pure speculatable @llvm.bifrost.*
   intrinsics have TCC_Basic cost and #4 speculatable in PYLLVM_NEWPM_SIMPLIFY_CFG.
2. C++ PYLLVM_NEWPM_MALI_IC foldOrOfFCmps / foldAndOfFCmps:
   or (fcmp olt X, Y), (fcmp ogt X, Y) -> fcmp one X, Y
   and (fcmp oge X, Y), (fcmp ole X, Y) -> fcmp oeq X, Y
3. MaliIC bitcast(select(bitcast, bitcast)) placement:
   multi-use bitcast arm places select at the trailing bitcast site (d5ded472,
   dd6b215a, df0bf542) while preserving same-condition nested select folding
   (d4834f07, d8db1eae, d9a46f3e, dc598756).
4. MaliIC branch-on-not(or) freely-invertible guard:
   br i1 (xor (or A, B), true) does not duplicate `or A, B` when an operand is
   not freely invertible (d3a8028f).
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_SIMPLIFY_CFG,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV241Fixes(unittest.TestCase):
    def test_mali_tti_simplifycfg_speculates_bifrost_uniform_log2(self):
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp ogt float %2, 0.000000e+00\n"
            "  br i1 %3, label %4, label %7\n"
            "\n"
            "4:                                                ; preds = %0\n"
            "  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 4, i32 4)\n"
            "  %6 = call float @llvm.bifrost.log2.fast.f32(float %5)\n"
            "  br label %7\n"
            "\n"
            "7:                                                ; preds = %4, %0\n"
            "  %8 = phi float [ %6, %4 ], [ 0.000000e+00, %0 ]\n"
            "  call void @llvm.bifrost.st.blend.f32(float %8, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertTrue(changed)
        self.assertIn("select i1", out)
        self.assertNotIn("phi float", out)

    def test_cpp_mali_ic_fold_or_of_fcmps(self):
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00\n"
            "  %4 = fcmp nsz contract malinnan olt float %2, 0.000000e+00\n"
            "  %5 = or i1 %4, %3\n"
            "  %6 = select i1 %5, float 1.000000e+00, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.blend.f32(float %6, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("fcmp", out)
        self.assertIn("one float", out)
        self.assertNotIn(" or i1 ", out)

    def test_cpp_mali_ic_fold_and_of_fcmps(self):
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp oge float %2, 0.000000e+00\n"
            "  %4 = fcmp ole float %2, 0.000000e+00\n"
            "  %5 = and i1 %4, %3\n"
            "  %6 = select i1 %5, float 1.000000e+00, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.blend.f32(float %6, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("oeq float", out)
        self.assertNotIn(" and i1 ", out)

    def test_mali_ic_bitcast_select_multi_use_arm_places_at_bitcast_site(self):
        # Shared bitcast %5 has 2 uses (%6 and %8); %9 = bitcast %8 is separated
        # from %8 by %10 = ld.uniform. The folded select must be placed AFTER %10
        # (at the bitcast site), not hoisted above %10.
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 4, i32 4)\n"
            "  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 8, i32 4)\n"
            "  %5 = fcmp ogt float %2, 0.000000e+00\n"
            "  %6 = bitcast float %2 to i32\n"
            "  %7 = bitcast float %3 to i32\n"
            "  %8 = select i1 %5, i32 %6, i32 %7\n"
            "  %9 = bitcast float %4 to i32\n"
            "  %10 = select i1 %5, i32 %7, i32 %9\n"
            "  %11 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 12, i32 4)\n"
            "  %12 = bitcast i32 %10 to float\n"
            "  %13 = fadd float %11, %12\n"
            "  call void @llvm.bifrost.st.blend.f32(float %13, i32 0, i32 0, i32 0)\n"
            "  %14 = bitcast i32 %8 to float\n"
            "  call void @llvm.bifrost.st.blend.f32(float %14, i32 0, i32 0, i32 1)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        idx_u12 = next(i for i, l in enumerate(lines) if "i32 12, i32 4" in l)
        sel_indices = [i for i, l in enumerate(lines) if "= select i1 " in l and "float" in l]
        self.assertTrue(len(sel_indices) >= 1)
        # At least the %12 select must stay after the ld.uniform(12)
        self.assertTrue(any(si > idx_u12 for si in sel_indices), f"select hoisted before ld.uniform(12):\n{out}")

    def test_mali_ic_br_not_or_non_invertible_no_duplicate_or(self):
        # %5 = or i1 %4, %3 where %3 = call @llvm.bifrost.isnan (not freely invertible),
        # %6 = or i1 %7, %5, %8 = xor i1 %6, true, br i1 %8.
        # Must NOT emit a duplicate `or i1` instruction.
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = call i1 @llvm.bifrost.isnan.i1.f32(float %2)\n"
            "  %4 = fcmp one float %2, 0.000000e+00\n"
            "  %5 = or i1 %4, %3\n"
            "  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 4, i32 4)\n"
            "  %7 = fcmp ole float %6, %2\n"
            "  %8 = or i1 %7, %5\n"
            "  %9 = select i1 %8, i32 1, i32 0\n"
            "  %10 = xor i1 %8, true\n"
            "  br i1 %10, label %11, label %12\n"
            "\n"
            "11:                                               ; preds = %0\n"
            "  ret void\n"
            "\n"
            "12:                                               ; preds = %0\n"
            "  %13 = call float @llvm.bifrost.sitofp.te.f32.i32(i32 %9)\n"
            "  call void @llvm.bifrost.st.blend.f32(float %13, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        or_lines = [l.strip() for l in out.splitlines() if " = or i1 " in l]
        # Exactly 2 `or i1` instructions (%5 and %8), never 3 (no duplicate)
        self.assertEqual(len(or_lines), 2, f"Expected 2 `or i1` instructions, got {len(or_lines)}:\n{out}")


if __name__ == "__main__":
    unittest.main()
