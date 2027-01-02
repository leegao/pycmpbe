"""Checkpoint v293 unit tests: Phase 4B MaliIC Batch 8A ((h)) & 8B (native sinking) C++ ports."""

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def _run_native(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC)


def _run_native(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC)


class TestV293MaliICBatch8(unittest.TestCase):
    """Verify Batch 8A ((h) v53 folds) and Batch 8B (native sinking + mid pass) in mali_ic_native.cpp."""

    def test_h_icmp_and_pow2_eq_to_ne(self) -> None:
        """Batch 8A (h): icmp eq (and X, pow2), pow2 -> icmp ne (and X, pow2), 0."""
        ir = """define i1 @f(i32 %0) {
  %2 = and i32 %0, 8
  %3 = icmp eq i32 %2, 8
  ret i1 %3
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp ne i32 %2, 0", out)
        self.assertNotIn("icmp eq i32 %2, 8", out)

    def test_h_commute_const_rhs(self) -> None:
        """Batch 8A (h): canonicalize commutative ops with constant on RHS."""
        ir = """define i32 @f(i32 %0) {
  %2 = add i32 42, %0
  ret i32 %2
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("add i32 %0, 42", out)

    def test_h_fp_identities_fmul_one_and_fadd_nsz_zero(self) -> None:
        """Batch 8A (h): fmul X, 1.0 -> X and fadd nsz X, 0.0 -> X."""
        ir = """define float @f(float %0) {
  %2 = fmul float %0, 1.000000e+00
  %3 = fadd nsz float %2, 0.000000e+00
  ret float %3
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("ret float %0", out)
        self.assertNotIn("fmul ", out)
        self.assertNotIn("fadd ", out)

    def test_h_select_fmul_into_select(self) -> None:
        """Batch 8A (h): fmul (select C, K1, K2), K3 -> select C, K1*K3, K2*K3."""
        ir = """define float @f(i1 %0) {
  %2 = select i1 %0, float 2.000000e+00, float 4.000000e+00
  %3 = fmul float %2, 3.000000e+00
  ret float %3
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, float 6.000000e+00, float 1.200000e+01", out)
        self.assertNotIn("fmul ", out)

    def test_h_known_bits_and_redundant_mask(self) -> None:
        """Batch 8A (h): KnownBits drops redundant mask bits on and(lshr(X, 24), 65535) -> lshr(X, 24)."""
        ir = """define i32 @f(i32 %0) {
  %2 = lshr i32 %0, 24
  %3 = and i32 %2, 65535
  ret i32 %3
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("ret i32 %2", out)
        self.assertNotIn("and i32", out)

    def test_mid_single_bb_sink_into_successor(self) -> None:
        """Batch 8B: native sink_single_bb_uses moves single-BB-used pure op into target BB."""
        ir = """define i32 @f(i1 %0, i32 %1, i32 %2) {
  %4 = add i32 %1, %2
  br i1 %0, label %5, label %7

5:
  %6 = mul i32 %4, 3
  ret i32 %6

7:
  ret i32 %1
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        idx_bb = out.index("4:")
        idx_add = out.index("add i32 %1, %2")
        idx_mul = out.index("mul i32")
        self.assertGreater(idx_add, idx_bb)
        self.assertLess(idx_add, idx_mul)

    def test_mid_sink_respects_store_barrier(self) -> None:
        """Batch 8B: native sink does not sink a load across a store into a successor BB."""
        ir = """define i32 @f(i1 %0, ptr %1, i32 %2) {
  %4 = load i32, ptr %1, align 4
  store i32 %2, ptr %1, align 4
  br i1 %0, label %5, label %6

5:
  ret i32 %4

6:
  ret i32 %2
}
"""
        out, _ = _run_native(ir)
        idx_load = out.index("load i32")
        idx_store = out.index("store i32")
        self.assertLess(idx_load, idx_store)

    def test_mid_pre_sink_xor_br_and_select(self) -> None:
        """Batch 8B: fold_pre_sink_xor_br_sel flips br and select on (xor C, true)."""
        ir = """define i32 @f(i1 %0, i1 %1, i32 %2, i32 %3) {
  %5 = xor i1 %0, true
  %6 = xor i1 %1, true
  %7 = select i1 %6, i32 %2, i32 %3
  br i1 %5, label %8, label %9

8:
  ret i32 %7

9:
  ret i32 %3
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %1, i32 %3, i32 %2", out)
        self.assertIn("br i1 %0, label %", out)
        self.assertNotIn("xor i1", out)

    def test_mid_cross_bb_fcmp_oeq_xor_sink(self) -> None:
        """Batch 8B: cross-BB xor(fcmp oeq, true) is inverted to fcmp une and sunk to consumer BB."""
        ir = """define i32 @f(i1 %0, float %1, float %2, i32 %3, i32 %4) {
  %6 = fcmp oeq float %1, %2
  %7 = xor i1 %6, true
  br i1 %0, label %8, label %10

8:
  %9 = select i1 %7, i32 %3, i32 %4
  ret i32 %9

10:
  ret i32 %4
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp une float %1, %2", out)
        self.assertNotIn("xor i1", out)
        self.assertGreater(out.index("fcmp une float %1, %2"), out.index("6:"))

    def test_signmask_ashr_xor_not_stolen_by_shuf_reassoc(self) -> None:
        """Regression guard (d700eecf8920): and(xor(ashr(V, 31), -1), Y) folds to select."""
        ir = """define i32 @f(i32 %0, i32 %1) {
  %3 = ashr i32 %0, 31
  %4 = xor i32 %3, -1
  %5 = and i32 %4, %1
  ret i32 %5
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp slt i32 %0, 0", out)
        self.assertIn("select i1 %3, i32 0, i32 %1", out)
        self.assertNotIn("ashr ", out)


if __name__ == "__main__":
    unittest.main()
