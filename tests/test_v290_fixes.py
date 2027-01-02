"""Checkpoint v290 unit tests: Phase 4B MaliIC Batches 4 & 5 C++ ports."""

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def _run_native(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC)


def _run_pre(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC_PRE)


class TestV290MaliICBatch4And5(unittest.TestCase):
    """Verify Batch 4 and Batch 5 MaliIC folds in mali_ic_native.cpp."""

    def test_freely_invert_icmp_with_dead_not(self) -> None:
        """Pass 0 (0x22608a0): icmp + dead not + br -> invert icmp and swap br targets."""
        ir = """define i32 @f(i32 %0, i32 %1) {
  %3 = icmp slt i32 %0, 5
  %4 = xor i1 %3, true
  br i1 %3, label %5, label %6

5:
  ret i32 %0

6:
  ret i32 %1
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp sge i32 %0, 5", out)
        self.assertNotIn("xor i1", out)
        self.assertIn("br i1 %3, label %5, label %4", out)

    def test_bifrost_fptosi_trunc_and_shl_lshr_tz(self) -> None:
        """Batch 4: fptosi.tz(trunc(x)) -> fptosi.tz(x) and shl(lshr(x, k), k) -> and."""
        ir = """declare float @llvm.trunc.f32(float)
declare i32 @llvm.bifrost.fptosi.tz.i32.f32(float)

define i32 @f(float %0, i32 %1) {
  %3 = call float @llvm.trunc.f32(float %0)
  %4 = call i32 @llvm.bifrost.fptosi.tz.i32.f32(float %3)
  %5 = lshr i32 %1, 4
  %6 = shl i32 %5, 4
  %7 = and i32 %6, 15
  %8 = add i32 %4, %7
  ret i32 %8
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("call i32 @llvm.bifrost.fptosi.tz.i32.f32(float %0)", out)
        self.assertNotIn("call float @llvm.trunc.f32", out)
        self.assertIn("ret i32 %3", out)

    def test_add_add_zero_does_not_infer_nuw_nsw(self) -> None:
        """Batch 4 regression guard (8d4f82e4566f): add (add X, 1024), 0 must not infer nuw nsw."""
        ir = """define i32 @f(i32 %0) {
  %2 = and i32 %0, 496
  %3 = add i32 %2, 1024
  %4 = add i32 %3, 0
  ret i32 %4
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("%3 = add i32 %2, 1024", out)
        self.assertNotIn("add nuw nsw i32 %2, 1024", out)

    def test_h0b_icmp_sext_i1_and_abs_neg(self) -> None:
        """Batch 4: (h0b) icmp eq (sext i1 %c), 0 -> not %c; (h1a) abs(0 - x) -> abs(x)."""
        ir = """declare i32 @llvm.abs.i32(i32, i1)

define i32 @f(i1 %0, i32 %1) {
  %3 = sext i1 %0 to i32
  %4 = icmp eq i32 %3, 0
  %5 = sub i32 0, %1
  %6 = call i32 @llvm.abs.i32(i32 %5, i1 false)
  %7 = select i1 %4, i32 %6, i32 7
  ret i32 %7
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("call i32 @llvm.abs.i32(i32 %1, i1 false)", out)
        self.assertIn("select i1 %0, i32 7, i32 %3", out)
        self.assertNotIn("icmp eq", out)

    def test_h1e2_fma_one_to_fadd(self) -> None:
        """Batch 5 (h1e2): llvm.fma(x, 1.0, y) -> fadd x, y preserving FMF."""
        ir = """declare float @llvm.fma.f32(float, float, float)

define float @f(float %0, float %1) {
  %3 = call nsz float @llvm.fma.f32(float %0, float 1.000000e+00, float %1)
  ret float %3
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("fadd nsz float %0, %1", out)
        self.assertNotIn("call nsz float @llvm.fma.f32", out)

    def test_h1e4_mul_nuw_zext16_and_trunc_ashr16(self) -> None:
        """Batch 5 (h1e4): zext i16 * zext i16 -> mul nuw; trunc(ashr 16) -> lshr 16."""
        ir = """define i32 @f(i16 %0, i16 %1, i32 %2) {
  %4 = zext i16 %0 to i32
  %5 = zext i16 %1 to i32
  %6 = mul i32 %4, %5
  %7 = ashr i32 %2, 16
  %8 = trunc i32 %7 to i16
  %9 = zext i16 %8 to i32
  %10 = add i32 %6, %9
  ret i32 %10
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("mul nuw i32 %4, %5", out)
        self.assertIn("lshr i32 %2, 16", out)

    def test_h1g_zext_mul_blend_to_select(self) -> None:
        """Batch 5 (h1g): add(mul(zext i1 c, A), mul(1 - zext i1 c, B)) -> select c, A, B."""
        ir = """define i32 @f(i1 %0, i32 %1, i32 %2) {
  %4 = zext i1 %0 to i32
  %5 = sub i32 1, %4
  %6 = mul i32 %4, %1
  %7 = mul i32 %5, %2
  %8 = add i32 %6, %7
  ret i32 %8
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, i32 %1, i32 %2", out)

    def test_h1z_xor_and_sext_icmp_zero(self) -> None:
        """Batch 5 (h1z): icmp eq (xor (and A, sext C), sext C), 0 -> or !C, (A == -1)."""
        ir = """define i1 @f(i32 %0, i32 %1) {
  %3 = icmp slt i32 %0, 5
  %4 = sext i1 %3 to i32
  %5 = and i32 %1, %4
  %6 = xor i32 %5, %4
  %7 = icmp eq i32 %6, 0
  ret i1 %7
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp sge i32 %0, 5", out)
        self.assertIn("icmp eq i32 %1, -1", out)
        self.assertIn("or i1", out)

    def test_h1h_hoist_duplicate_bifrost_ld_var_extracts(self) -> None:
        """Batch 5 (h1h, 0x227d0d0): hoist duplicate extractelement of bifrost.ld.var."""
        ir = """declare <4 x float> @llvm.bifrost.ld.var.v4f32(i32)

define float @f(i32 %0) {
  %2 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i32 %0)
  %3 = extractelement <4 x float> %2, i64 0
  %4 = extractelement <4 x float> %2, i64 1
  %5 = extractelement <4 x float> %2, i64 0
  %6 = fadd float %3, %4
  %7 = fadd float %6, %5
  ret float %7
}
"""
        out, changed = _run_pre(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("extractelement <4 x float> %2, i64 0"), 1)
        self.assertEqual(out.count("extractelement <4 x float> %2, i64 1"), 1)


if __name__ == "__main__":
    unittest.main()
