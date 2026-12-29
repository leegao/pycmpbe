"""Unit tests for Checkpoint v255 MaliIC parity fixes (Batches 7–9)."""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV255MaliICFixes(unittest.TestCase):
    """Regression tests for v255 MaliIC fixes in mali_ic_native.cpp and mali_ic.py."""

    def test_select_not_preserves_fast_math_flags(self) -> None:
        """Batch 7a: `select contract malinnan i1 (xor C, true), A, B` preserves FMF."""
        ir = """\
define float @f(i1 %c, float %a, float %b) {
0:
  %n = xor i1 %c, true
  %s = select contract malinnan i1 %n, float %a, float %b
  ret float %s
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("select contract malinnan i1 %0, float %2, float %1", out)

    def test_shl_sext_i1_gets_nsw(self) -> None:
        """Batch 7c: `shl i32 (sext i1 %c to i32), 16` sets `nsw`."""
        ir = """\
define i32 @f(i1 %c) {
0:
  %sx = sext i1 %c to i32
  %sh = shl i32 %sx, 16
  ret i32 %sh
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("shl nsw i32", out)

    def test_fold_select_op_op_requires_both_binop_arms_single_use(self) -> None:
        """Batch 7b: Pass 3a4b must not fold BinaryOperator select when one arm has >1 use."""
        ir = """\
define float @f(i1 %c, float %a, float %b, float %k) {
0:
  %m1 = fmul nsz malinnan float %a, %k
  %m2 = fmul nsz malinnan float %b, %k
  %s = select i1 %c, float %m1, float %m2
  %r = fadd nsz malinnan float %s, %m1
  ret float %r
}
"""
        out, _ = run_mali_ic(ir)
        # %m1 has 2 uses (%s and %r), so both fmul instructions must remain separate.
        self.assertEqual(out.count("= fmul "), 2)

    def test_simplify_complementary_select_folds_select_same_arms(self) -> None:
        """Batch 9: `select !c, X, (select c, X, Y)` folds directly to X in pre-pass."""
        ir = """\
define float @f(i1 %c, float %x, float %y) {
0:
  %nc = xor i1 %c, true
  %bx = bitcast float %x to i32
  %by = bitcast float %y to i32
  %s1 = select i1 %c, i32 %bx, i32 %by
  %s2 = select i1 %nc, i32 %bx, i32 %s1
  %r = bitcast i32 %s2 to float
  ret float %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("select ", out)
        self.assertIn("ret float %1", out)

    def test_select_constfp_arm_order_canonicalized(self) -> None:
        """Batch 7d: `select C, ST(constfp), SF(constfp)` orders ST before SF."""
        ir = """\
define float @f(i1 %c1, i1 %c2, i1 %c3) {
0:
  %sf = select i1 %c2, float -1.000000e+00, float 0.000000e+00
  %bfs = bitcast float %sf to i32
  %st = select i1 %c1, float 0x3FE5555560000000, float 0xBFD5555560000000
  %bts = bitcast float %st to i32
  %sel = select i1 %c3, i32 %bts, i32 %bfs
  %r = bitcast i32 %sel to float
  ret float %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        pos_st = out.find("0x3FE5555560000000")
        pos_sf = out.find("-1.000000e+00")
        self.assertGreater(pos_st, 0)
        self.assertGreater(pos_sf, 0)
        self.assertLess(pos_st, pos_sf)


if __name__ == "__main__":
    unittest.main()
