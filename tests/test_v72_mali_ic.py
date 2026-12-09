"""Unit tests for Checkpoint v72 MaliIC general folds and dominance fixes."""

import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


def _wrap(body: str) -> str:
    return (
        "define void @__start() {\n"
        "0:\n"
        "  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
        "  %b = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
        "  %x = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)\n"
        "  %c0 = icmp ne i32 %x, 0\n"
        f"{body}\n"
        "  ret void\n"
        "}\n"
    )


class TestV72MaliIC(unittest.TestCase):
    def test_demorgan_not_operand_first(self) -> None:
        ir = _wrap(
            "  %1 = fcmp ogt float %a, 5.000000e-01\n"
            "  %2 = xor i1 %1, true\n"
            "  %3 = icmp eq i32 %x, 8\n"
            "  %4 = xor i1 %3, true\n"
            "  %5 = or i1 %4, %2\n"
            "  %6 = xor i1 %5, true\n"
            "  %7 = select i1 %1, float %a, float %b\n"
            "  %8 = select i1 %6, float %7, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.output.f32(float %8, i32 0)"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("and i1 %", out)
        self.assertNotIn("xor i1", out)

    def test_select_to_phi_dominance_guard(self) -> None:
        ir = (
            "define void @__start() {\n"
            "0:\n"
            "  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %b = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %x = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)\n"
            "  %c0 = icmp ne i32 %x, 0\n"
            "  br i1 %c0, label %20, label %10\n"
            "10:\n"
            "  %11 = fadd float %a, %b\n"
            "  br label %20\n"
            "20:\n"
            "  %21 = phi float [ %11, %10 ], [ %a, %0 ]\n"
            "  %22 = fmul float %a, 5.000000e-01\n"
            "  %23 = select i1 %c0, float %22, float %21\n"
            "  call void @llvm.bifrost.st.output.f32(float %23, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("= select i1", out)
        self.assertNotIn("phi float [ %22,", out)

    def test_zext_i1_mul_shl_lshr_folds(self) -> None:
        ir = _wrap(
            "  %1 = zext i1 %c0 to i32\n"
            "  %2 = mul i32 %1, %x\n"
            "  %3 = shl i32 %1, 16\n"
            "  %4 = lshr i32 %1, 16\n"
            "  %5 = trunc i32 %4 to i16\n"
            "  %6 = zext i16 %5 to i32\n"
            "  %7 = or i32 %3, %6\n"
            "  %8 = add i32 %2, %7\n"
            "  call void @llvm.bifrost.st.output.i32(i32 %8, i32 0)"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %", out)
        # Condition is canonicalized to `icmp eq` (not %c0), so the
        # select arms are swapped relative to the input form.
        self.assertIn("i32 0, i32 65536", out)
        self.assertNotIn("lshr i32", out)
        self.assertNotIn("trunc i32", out)

    def test_bitcast_select_relaxed_single_use_arm(self) -> None:
        ir = _wrap(
            "  %1 = bitcast float %a to i32\n"
            "  %2 = bitcast float %b to i32\n"
            "  %3 = select i1 %c0, i32 %1, i32 %2\n"
            "  %4 = bitcast i32 %3 to float\n"
            "  %5 = add i32 %1, %x\n"
            "  %6 = fadd float %4, %a\n"
            "  call void @llvm.bifrost.st.output.f32(float %6, i32 0)\n"
            "  call void @llvm.bifrost.st.output.i32(i32 %5, i32 1)"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %", out)
        self.assertIn("float %", out)

    def test_fold_select_value_equivalence_multi_use_same_arm(self) -> None:
        ir = _wrap(
            "  %1 = select i1 %c0, float %a, float %b\n"
            "  %2 = fmul float %1, 2.000000e+00\n"
            "  %3 = select i1 %c0, float %2, float %b\n"
            "  %4 = select i1 %c0, float %2, float 0.000000e+00\n"
            "  %5 = fadd float %3, %4\n"
            "  call void @llvm.bifrost.st.output.f32(float %5, i32 0)"
        )
        out, _ = run_mali_ic(ir)
        # fmul operand is %a (renumbered to %2; %1 is the block label):
        # under %c0 the select is value-equivalent to %a, and both fmul
        # uses are in %c0-true arms, so the select operand folds away.
        self.assertIn("fmul float %2, 2.000000e+00", out)


if __name__ == "__main__":
    unittest.main()
