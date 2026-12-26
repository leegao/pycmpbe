"""Regression tests for Checkpoint v221 MaliIC fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV221Fixes(unittest.TestCase):
    """Verify Checkpoint v221 native C++ and Python MaliIC fixes."""

    def test_fold_select_value_equiv_binop_multiuse_inner(self):
        """1-hop foldSelectValueEquivalence replaces multi-use inner select inside single-use binop."""
        ir = """\
define float @__start(i1 %c, float %a, float %b, float %x, float %d) {
0:
  %1 = select i1 %c, float %a, float %b
  %2 = fmul nsz malinnan float %1, %x
  %3 = select i1 %c, float %2, float %d
  %4 = fadd nsz malinnan float %1, %3
  ret float %4
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fmul nsz malinnan float %a, %x", out)

    def test_fold_fmul_select_one_zero_single_use_binop(self):
        """fmul nsz nnan (single-use binop), (select C, 1.0, 0.0) folds to select C, binop, 0.0."""
        ir = """\
define float @__start(i1 %c, float %a, float %b) {
0:
  %1 = fadd nsz malinnan float %a, %b
  %2 = select i1 %c, float 1.000000e+00, float 0.000000e+00
  %3 = fmul nsz malinnan float %1, %2
  ret float %3
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("fmul ", out)
        self.assertIn("select", out)
        self.assertIn("0.000000e+00", out)

    def test_fmul_complexity_swap_extractelement_vs_nonfoldable_select(self):
        """BitCast(Select(bitcast, int-arith)) stays complexity 2 and swaps past ExtractElement."""
        ir = """\
define float @__start(i1 %c, float %a, i32 %x, i32 %y, <4 x float> %v) {
0:
  %1 = bitcast float %a to i32
  %2 = add i32 %x, %y
  %3 = select i1 %c, i32 %1, i32 %2
  %4 = bitcast i32 %3 to float
  %5 = extractelement <4 x float> %v, i32 2
  %6 = fmul nsz malinnan float %4, %5
  ret float %6
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        fmul_lines = [l.strip() for l in out.splitlines() if "= fmul " in l]
        self.assertEqual(len(fmul_lines), 1)
        ext_reg = [l.split("=")[0].strip() for l in out.splitlines() if "= extractelement " in l][0]
        self.assertIn(f"float {ext_reg}, ", fmul_lines[0])

    def test_same_bb_fcmp_une_multiuse_does_not_sink(self):
        """Multi-use fcmp une formed from same-BB fcmp oeq + xor must stay in its defining block."""
        ir = """\
define float @__start(i1 %cond, float %x, float %a, float %b) {
0:
  %1 = fcmp nsz malinnan oeq float %x, 1.000000e+00
  %2 = xor i1 %1, true
  br i1 %cond, label %3, label %7

3:                                                ; preds = %0
  %4 = select i1 %2, float %a, float %b
  %5 = select i1 %2, float %b, float %a
  %6 = fadd nsz malinnan float %4, %5
  ret float %6

7:                                                ; preds = %0
  ret float %a
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        idx_une = out.find("fcmp nsz malinnan une")
        idx_bb = out.find("\n2:")
        if idx_bb == -1:
            idx_bb = out.find("\n3:")
        self.assertNotEqual(idx_une, -1)
        self.assertNotEqual(idx_bb, -1)
        self.assertLess(idx_une, idx_bb)

    def test_cross_bb_fcmp_oeq_xor_sinks_into_single_pred_succ(self):
        """Single-use fcmp oeq whose xor lives in a single-pred successor sinks as fcmp une."""
        ir = """\
define float @__start(i1 %cond, float %x, float %a, float %b) {
0:
  %1 = fcmp nsz malinnan oeq float %x, 1.000000e+00
  br i1 %cond, label %2, label %7

2:                                                ; preds = %0
  %3 = xor i1 %1, true
  %4 = select i1 %3, float %a, float %b
  %5 = select i1 %3, float %b, float %a
  %6 = fadd nsz malinnan float %4, %5
  ret float %6

7:                                                ; preds = %0
  ret float %a
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        idx_une = out.find("fcmp nsz malinnan une")
        idx_bb = out.find("\n1:")
        if idx_bb == -1:
            idx_bb = out.find("\n2:")
        self.assertNotEqual(idx_une, -1)
        self.assertNotEqual(idx_bb, -1)
        self.assertGreater(idx_une, idx_bb)


if __name__ == "__main__":
    unittest.main()
