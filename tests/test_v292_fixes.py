"""Checkpoint v292 unit tests: Phase 4B MaliIC Batch 7A & 7B C++ ports and edge-case guards."""

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def _run_native(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC)


def _run_pre(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC_PRE)


class TestV292MaliICBatch7(unittest.TestCase):
    """Verify Batch 7A & 7B MaliIC C++ ports in mali_ic_native.cpp."""

    def test_h0a_fneg_fmul_and_insertelement_idx(self) -> None:
        """Batch 7A (h0a)+(h0a2): fneg(fmul X, Y) hoist, fcmp(fneg, fneg), insertelement i32->i64."""
        ir = """define <4 x float> @f(float %0, float %1, <4 x float> %2) {
  %4 = fmul nsz float %0, %1
  %5 = fneg nsz float %4
  %6 = insertelement <4 x float> %2, float %5, i32 2
  ret <4 x float> %6
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("insertelement <4 x float> %2, float", out)
        self.assertIn("i64 2", out)

    def test_h1b0_sink_not_into_and_br(self) -> None:
        """Batch 7A (h1b0): br i1 (and (xor A, true), B) -> sink not when B is freely invertible."""
        ir = """define i32 @f(i32 %0, i32 %1, i1 %2) {
  %4 = xor i1 %2, true
  %5 = icmp eq i32 %0, %1
  %6 = and i1 %4, %5
  br i1 %6, label %7, label %8

7:
  ret i32 %0

8:
  ret i32 %1
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp ne i32 %0, %1", out)
        self.assertIn("or i1", out)

    def test_h1b_xor_not_cmp_and_demorgan(self) -> None:
        """Batch 7A (h1b): xor(fcmp/icmp, true) inversion and De Morgan."""
        ir = """define i1 @f(float %0, float %1, i32 %2, i32 %3) {
  %5 = fcmp olt float %0, %1
  %6 = icmp eq i32 %2, %3
  %7 = and i1 %5, %6
  %8 = xor i1 %7, true
  ret i1 %8
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp uge float %0, %1", out)
        self.assertIn("icmp ne i32 %2, %3", out)
        self.assertIn("or i1", out)
        self.assertNotIn("xor i1", out)

    def test_h1c_select_icmp_pow2_and_bit(self) -> None:
        """Batch 7A (h1c): select (icmp ne (and X, 4), 0), -1, 0 -> ashr(shl(X, 29), 31)."""
        ir = """define i32 @f(i32 %0) {
  %2 = and i32 %0, 4
  %3 = icmp ne i32 %2, 0
  %4 = select i1 %3, i32 -1, i32 0
  ret i32 %4
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("shl i32 %0, 29", out)
        self.assertIn("ashr i32", out)
        self.assertNotIn("select ", out)

    def test_h1c3_known_bits_shl_add_nsw_nuw(self) -> None:
        """Batch 7A (h1c3): KnownBits infers nuw/nsw on shl and add from masked/zexted inputs."""
        ir = """define i32 @f(i32 %0) {
  %2 = lshr i32 %0, 24
  %3 = shl i32 %2, 4
  %4 = add i32 %3, 16
  ret i32 %4
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("shl nuw nsw i32", out)
        self.assertIn("add nuw nsw i32", out)

    def test_h1d_abs_shl31_ashr31_and_sub1_abs_sext(self) -> None:
        """Batch 7A (h1d): sub 0, ashr(shl(X, 31), 31) -> and X, 1; sub 1, abs(sext i1 C) -> zext(!C)."""
        ir1 = """define i32 @f(i32 %0) {
  %2 = shl i32 %0, 31
  %3 = ashr i32 %2, 31
  %4 = sub i32 0, %3
  ret i32 %4
}
"""
        out1, ch1 = _run_native(ir1)
        self.assertTrue(ch1)
        self.assertIn("and i32 %0, 1", out1)
        ir2 = """declare i32 @llvm.abs.i32(i32, i1 immarg)
define i32 @g(i1 %0) {
  %2 = sext i1 %0 to i32
  %3 = call i32 @llvm.abs.i32(i32 %2, i1 false)
  %4 = sub i32 1, %3
  ret i32 %4
}
"""
        out2, ch2 = _run_native(ir2)
        self.assertTrue(ch2)
        self.assertIn("xor i1 %0, true", out2)
        self.assertIn("zext i1", out2)
        self.assertNotIn("call i32 @llvm.abs.i32", out2)

    def test_h2_bit_test_and_combine(self) -> None:
        """Batch 7B (h2): and i1 (icmp eq (and X, 1), 0), (icmp ne (and X, 2), 0) -> icmp eq (and X, 3), 2."""
        ir = """define i1 @f(i32 %0) {
  %2 = and i32 %0, 1
  %3 = icmp eq i32 %2, 0
  %4 = and i32 %0, 2
  %5 = icmp ne i32 %4, 0
  %6 = and i1 %3, %5
  ret i1 %6
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("and i32 %0, 3", out)
        self.assertIn("icmp eq i32", out)
        self.assertIn(", 2", out)

    def test_h2_select_icmp_ne_inversion(self) -> None:
        """Batch 7B (h2): select (icmp ne X, C), A, B -> select (icmp eq X, C), B, A."""
        ir = """define i32 @f(i32 %0, i32 %1, i32 %2) {
  %4 = icmp ne i32 %0, 7
  %5 = select i1 %4, i32 %1, i32 %2
  ret i32 %5
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32 %0, 7", out)
        self.assertIn("select i1 %4, i32 %2, i32 %1", out)

    def test_4b_canonicalize_icmp_predicate_const(self) -> None:
        """Batch 7B (4b): canonicalizeICmpPredicate (ult 1, uge 1, sle, sge, ule, uge)."""
        ir = """define i1 @f(i32 %0, i32 %1, i32 %2, i32 %3) {
  %5 = icmp ult i32 %0, 1
  %6 = icmp sle i32 %1, 10
  %7 = icmp sge i32 %2, 5
  %8 = icmp ule i32 %3, 20
  %9 = and i1 %5, %6
  %10 = and i1 %7, %8
  %11 = or i1 %9, %10
  ret i1 %11
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32 %0, 0", out)
        self.assertIn("icmp slt i32 %1, 11", out)
        self.assertIn("icmp sgt i32 %2, 4", out)
        self.assertIn("icmp ult i32 %3, 21", out)

    def test_5_fold_icmp_shr_constant(self) -> None:
        """Batch 7B (5): foldICmpShrConstant eq/ne (lshr X, k), 0 and non-zero C."""
        ir = """define i1 @f(i32 %0, i32 %1) {
  %3 = lshr i32 %0, 3
  %4 = icmp eq i32 %3, 0
  %5 = lshr i32 %1, 2
  %6 = icmp eq i32 %5, 5
  %7 = and i1 %4, %6
  ret i1 %7
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp ult i32 %0, 8", out)
        self.assertIn("and i32 %1, -4", out)
        self.assertIn("icmp eq i32", out)
        self.assertIn(", 20", out)

    def test_h3_demorgans_laws_and_3way_reassoc(self) -> None:
        """Batch 7B (h3): matchDeMorgansLaws on and/or of two negated booleans."""
        ir = """define i32 @f(i1 %0, i1 %1, i32 %2, i32 %3) {
  %5 = xor i1 %0, true
  %6 = xor i1 %1, true
  %7 = and i1 %5, %6
  %8 = select i1 %7, i32 %2, i32 %3
  ret i32 %8
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("or i1 %0, %1", out)
        self.assertIn("select i1", out)
        self.assertIn("i32 %3, i32 %2", out)

    def test_pass_3a4b_fold_select_binop_op_op(self) -> None:
        """Batch 7B (Pass 3a4b): select C, (fmul A, Y), (fmul B, Y) -> fmul (select C, A, B), Y."""
        ir = """define float @f(i1 %0, float %1, float %2, float %3) {
  %5 = fmul nsz float %1, %3
  %6 = fmul nsz float %2, %3
  %7 = select i1 %0, float %5, float %6
  ret float %7
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, float %1, float %2", out)
        self.assertIn("fmul nsz float", out)
        self.assertEqual(out.count("fmul "), 1)


if __name__ == "__main__":
    unittest.main()
