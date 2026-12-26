"""Unit and parity regression tests for Checkpoint v216 (LLVM 15 NewPM Runner & MaliIC)."""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_ABI_VERSION,
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_PRE,
    PYLLVM_NEWPM_ROUNDTRIP,
    load_lib,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV216NewPMRunner(unittest.TestCase):
    """Tests for the LLVM 15 NewPM C++ bridge (`newpm_runner.cpp`) and MaliIC fixes."""

    def test_abi_version_unchanged(self) -> None:
        lib = load_lib()
        self.assertEqual(int(lib.pyllvm_abi_version()), PYLLVM_ABI_VERSION)
        self.assertEqual(PYLLVM_ABI_VERSION, 4)

    def test_roundtrip_preserves_malinnan_and_preds(self) -> None:
        ir = """\
define void @main(float %0, float %1, i1 %2) {
  br i1 %2, label %4, label %6

4:                                                ; preds = %3
  %5 = fadd nsz contract malinnan float %0, %1
  br label %8

6:                                                ; preds = %3
  %7 = fmul nsz malinnan float %0, %1
  br label %8

8:                                                ; preds = %6, %4
  %9 = phi float [ %5, %4 ], [ %7, %6 ]
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_ROUNDTRIP)
        self.assertIn("fadd nsz contract malinnan float", out)
        self.assertIn("fmul nsz malinnan float", out)
        self.assertIn("; preds = %6, %4", out)

    def test_mali_ic_pre_fmul_complexity_swap_with_call(self) -> None:
        ir = """\
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)

define float @main(i1 %0, i32 %1, i32 %2) {
  %4 = select i1 %0, i32 %1, i32 %2
  %5 = bitcast i32 %4 to float
  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %7 = fmul nsz malinnan float %5, %6
  ret float %7
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %6, %5", out)

    def test_mali_ic_pre_multiuse_fold_select_op_op_and_phi_guard(self) -> None:
        ir_fold = """\
define float @main(i1 %0, float %1, float %2) {
  %4 = bitcast float %1 to i32
  %5 = bitcast float %2 to i32
  %6 = select i1 %0, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  %8 = add i32 %6, 1
  %9 = bitcast i32 %8 to float
  %10 = fadd float %7, %9
  ret float %10
}
"""
        out, changed = run_newpm_pass_llvm15(ir_fold, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, float %1, float %2", out)
        self.assertIn("bitcast float", out)

        # When a non-bitcast user is a same-cond select feeding a PHINode, do NOT fold.
        ir_guard = """\
define i32 @main(i1 %0, float %1, float %2, float %3, i1 %4) {
  %6 = bitcast float %1 to i32
  %7 = bitcast float %2 to i32
  %8 = bitcast float %3 to i32
  %9 = select i1 %0, i32 %6, i32 %7
  %10 = select i1 %0, i32 %9, i32 %8
  %11 = add i32 %9, 1
  br i1 %4, label %12, label %13

12:                                               ; preds = %5
  br label %13

13:                                               ; preds = %12, %5
  %14 = phi i32 [ %10, %12 ], [ %11, %5 ]
  ret i32 %14
}
"""
        out_g, _ = run_newpm_pass_llvm15(ir_guard, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertIn("select i1 %0, i32 %6, i32 %7", out_g)

    def test_mali_ic_native_phi_poison_hoist_no_pingpong(self) -> None:
        ir = """\
define i32 @main(i1 %0, i32 %1) {
  br i1 %0, label %3, label %5

3:                                                ; preds = %2
  %4 = bitcast i32 %1 to float
  br label %5

5:                                                ; preds = %3, %2
  %6 = phi float [ %4, %3 ], [ poison, %2 ]
  %7 = bitcast float %6 to i32
  ret i32 %7
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("phi i32 [ %1, %3 ], [ poison, %2 ]", out)
        self.assertNotIn("bitcast", out)

    def test_mali_ic_native_fold_fptrunc_fpext_into_select(self) -> None:
        ir = """\
define float @main(i1 %0, half %1) {
  %3 = select i1 %0, half %1, half 0xH3C00
  %4 = fpext half %3 to float
  ret float %4
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("fpext half %1 to float", out)
        self.assertIn("select i1 %0, float", out)
        self.assertIn("1.000000e+00", out)

    def test_mali_ic_native_demorgan_preserves_operand_order(self) -> None:
        ir = """\
define i1 @main(i32 %0, i32 %1, i32 %2) {
  %4 = icmp eq i32 %0, 0
  %5 = icmp eq i32 %1, 0
  %6 = xor i1 %5, true
  %7 = or i1 %4, %6
  %8 = xor i1 %7, true
  ret i1 %8
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        # LHS (%4 -> inverted to icmp ne) stays LHS; RHS (unwrapped %5) stays RHS.
        self.assertIn("icmp ne i32 %0, 0", out)
        self.assertIn("and i1 %4, %5", out)


class TestV216MaliICPythonFixes(unittest.TestCase):
    """Tests for v216 Python-side MaliIC parity fixes."""

    def test_subnormal_i32_const_not_converted_to_f32(self) -> None:
        # Subnormal float bit patterns (e.g. 65535) in i32 select arms must NOT be
        # converted to float selects (which would emit subnormal hex literals).
        ir_sub = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_c()\n"
            "  %2 = call float @get_x()\n"
            "  %3 = bitcast float %2 to i32\n"
            "  %4 = select i1 %1, i32 %3, i32 65535\n"
            "  %5 = bitcast i32 %4 to float\n"
            "  call void @use_i32(i32 %4)\n"
            "  call void @use_f32(float %5)\n"
            "  ret void\n"
            "}\n"
        )
        out_sub, _ = run_mali_ic(ir_sub)
        self.assertIn("select i1 %1, i32", out_sub)
        self.assertIn("65535", out_sub)

        # Normal float bit patterns (1065353216 = 1.0f) still fold cleanly to float select.
        ir_norm = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_c()\n"
            "  %2 = call float @get_x()\n"
            "  %3 = bitcast float %2 to i32\n"
            "  %4 = select i1 %1, i32 %3, i32 1065353216\n"
            "  %5 = bitcast i32 %4 to float\n"
            "  call void @use_f32(float %5)\n"
            "  ret void\n"
            "}\n"
        )
        out_norm, _ = run_mali_ic(ir_norm)
        self.assertIn("select i1 %1, float %2, float 1.000000e+00", out_norm)

    def test_cluster_b_abs_of_bit0_select(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @get_x()\n"
            "  %2 = and i32 %1, 1\n"
            "  %3 = icmp ne i32 %2, 0\n"
            "  %4 = select i1 %3, i32 -1, i32 0\n"
            "  %5 = call i32 @llvm.abs.i32(i32 %4, i1 false)\n"
            "  call void @use_i32(i32 %5)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("and i32 %1, 1", out)
        self.assertNotIn("llvm.abs.i32", out)

    def test_freely_invertible_multiuse_cmp_complexity_no_spurious_or_swap(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @get_x()\n"
            "  %2 = call float @get_f()\n"
            "  %3 = and i32 %1, 4\n"
            "  %4 = icmp eq i32 %3, 4\n"
            "  %5 = select i1 %4, i32 -1, i32 0\n"
            "  %6 = fcmp nsz contract malinnan ogt float %2, 5.000000e-01\n"
            "  %7 = xor i1 %6, true\n"
            "  %8 = xor i1 %4, true\n"
            "  %9 = or i1 %8, %7\n"
            "  call void @use_i1(i1 %9)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        # Both %4 (inverted icmp) and %6 (inverted fcmp) have complexity 3, so `or i1`
        # must keep the icmp operand on LHS and fcmp operand on RHS.
        self.assertIn("icmp eq i32 %3, 0", out)
        self.assertIn("fcmp nsz contract malinnan ule float %2, 5.000000e-01", out)
        self.assertIn("or i1 %4, %5", out)


if __name__ == "__main__":
    unittest.main()
