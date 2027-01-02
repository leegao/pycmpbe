"""Checkpoint v291 unit tests: Phase 4B MaliIC Batch 6 C++ ports and edge-case guards."""

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import (
    _preserve_newpm_preds_order,
    run_newpm_pass_llvm15,
)


def _run_native(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC)


def _run_pre(ir_text: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_IC_PRE)


class TestV291MaliICBatch6(unittest.TestCase):
    """Verify Batch 6 MaliIC C++ ports in mali_ic_native.cpp and passes.py."""

    def test_simplify_bool_identities(self) -> None:
        """Batch 6: simplify_bool_identities double-not, complement, and select identities."""
        ir = """define i1 @f(i1 %0, i1 %1) {
  %3 = xor i1 %0, true
  %4 = xor i1 %3, true
  %5 = and i1 %0, %3
  %6 = or i1 %4, %5
  ret i1 %6
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        # xor(xor(%0, true), true) -> %0; and(%0, !%0) -> false; or(%0, false) -> %0
        self.assertIn("ret i1 %0", out)

    def test_fold_select_value_equivalence_1hop(self) -> None:
        """Batch 6: 1-hop foldSelectValueEquivalence replaces inner same-cond select."""
        ir = """define float @f(i1 %0, float %1, float %2, float %3, float %4) {
  %6 = select i1 %0, float %1, float %2
  %7 = fmul nsz float %6, %3
  %8 = select i1 %0, float %7, float %4
  ret float %8
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        # %7's operand %6 simplifies to %1 since %7 is only used in the true arm of select %0
        self.assertIn("fmul nsz float %1, %3", out)

    def test_fold_select_multiuse_bitcast_op_op(self) -> None:
        """Batch 6: fold_select_multiuse_bitcast_op_op pulls bitcast out of multi-use select."""
        ir = """define float @f(i1 %0, float %1, float %2) {
  %4 = bitcast float %1 to i32
  %5 = bitcast float %2 to i32
  %6 = select i1 %0, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  %8 = bitcast i32 %6 to float
  %9 = fadd nsz float %7, %8
  ret float %9
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, float %1, float %2", out)
        self.assertNotIn("select i1 %0, i32", out)

    def test_fold_select_bitcast_zero_zext_unwrap(self) -> None:
        """Batch 6 (8c5d06e7d68d): select i1 C, 0.0, (bitcast (zext i1 X)) -> bitcast(zext(!C & X))."""
        ir = """define float @f(i1 %0, i1 %1) {
  %3 = zext i1 %1 to i32
  %4 = bitcast i32 %3 to float
  %5 = select i1 %0, float 0.000000e+00, float %4
  ret float %5
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertNotIn("select i1 %0, float 0.000000e+00", out)
        self.assertIn("bitcast i32", out)
        self.assertIn("to float", out)

    def test_fold_select_bitcast_const_fp_arm(self) -> None:
        """Batch 6: bitcast(select i1 C, (bitcast i32->float), ConstFP) -> select i32, ConstInt."""
        ir = """define i32 @f(i1 %0, i32 %1) {
  %3 = bitcast i32 %1 to float
  %4 = select i1 %0, float %3, float 1.000000e+00
  %5 = bitcast float %4 to i32
  ret i32 %5
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, i32 %1, i32 1065353216", out)
        self.assertNotIn("bitcast", out)

    def test_fold_dom_branch_selects_single_vs_multi_use(self) -> None:
        """Batch 6 (eb0627233207): single-use dom-branch select folds; non-requeued multi-use does not."""
        ir_single = """define float @f_single(i1 %0, float %1, float %2) {
  %4 = select i1 %0, float %1, float %2
  br i1 %0, label %5, label %7

5:
  %6 = fadd nsz float %4, 1.000000e+00
  ret float %6

7:
  ret float %2
}
"""
        out_s, ch_s = _run_native(ir_single)
        self.assertTrue(ch_s)
        self.assertNotIn("select i1", out_s)
        self.assertIn("fadd nsz float %1, 1.000000e+00", out_s)

        ir_multi = """define float @f_multi(i1 %0, float %1, float %2) {
  %4 = select i1 %0, float %1, float %2
  br i1 %0, label %5, label %8

5:
  %6 = fadd nsz float %4, 1.000000e+00
  %7 = fmul nsz float %4, %6
  ret float %7

8:
  ret float %2
}
"""
        out_m, _ = _run_native(ir_multi)
        # Non-requeued multi-use select without a shared-arm sibling must stay intact
        self.assertIn("select i1 %0, float %1, float %2", out_m)

    def test_fold_select_to_phi_preserves_pred_order(self) -> None:
        """Batch 6: fold_select_to_phi converts merge-block select to PHI using FirstPhi->blocks() order."""
        ir = """define float @f(i1 %0, float %1, float %2, float %3) {
entry:
  br i1 %0, label %bb_t, label %bb_m

bb_t:
  %t = fadd nsz float %1, 1.000000e+00
  br label %bb_m

bb_m:
  %p = phi float [ %t, %bb_t ], [ %2, %entry ]
  %s = select i1 %0, float %1, float %3
  %r = fadd nsz float %p, %s
  ret float %r
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertNotIn("select i1", out)
        # New PHI inserted at BB.front() with predecessor order [%bb_t, %entry] matching %p
        self.assertIn("phi float [ %1, %5 ], [ %3, %4 ]", out)

    def test_preserve_newpm_preds_order_gating(self) -> None:
        """Batch 6: align_new_phis=False leaves existing PHI order untouched (MaliScalarizer guard)."""
        before = """define float @f(i1 %0, float %1, float %2) {
  br i1 %0, label %4, label %5

4:
  br label %5

5:                                                ; preds = %0, %4
  %6 = phi float [ %2, %0 ], [ %1, %4 ]
  ret float %6
}
"""
        after = """define float @f(i1 %0, float %1, float %2) {
  br i1 %0, label %4, label %5

4:
  br label %5

5:                                                ; preds = %4, %0
  %6 = phi float [ %1, %4 ], [ %2, %0 ]
  ret float %6
}
"""
        # With align_new_phis=False, preds comment is restored to %0, %4 but PHI incoming order is NOT rewritten
        res_off = _preserve_newpm_preds_order(before, after, align_new_phis=False)
        self.assertIn("; preds = %0, %4", res_off)
        self.assertIn("phi float [ %1, %4 ], [ %2, %0 ]", res_off)


if __name__ == "__main__":
    unittest.main()
