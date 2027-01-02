"""Unit tests for Checkpoint v287 native C++ MaliIC fixes."""
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV287MaliICFixes(unittest.TestCase):
    def test_fold_op_into_phi_rejects_multi_nonconst_edges(self):
        """2d4746f76993b518: InstCombinerImpl::foldOpIntoPhi (0x22612c0) rejects
        folding fpext into a phi with >1 non-constant incoming edge even when
        the same select Value* appears on multiple incoming edges."""
        ir = """define float @__start(i1 %c, i1 %b1, i1 %b2) {
  %sel = select i1 %c, half 0xH3C00, half 0xH0000
  br i1 %b1, label %3, label %1

1:                                                ; preds = %0
  br i1 %b2, label %2, label %3

2:                                                ; preds = %1
  br label %3

3:                                                ; preds = %2, %1, %0
  %p = phi half [ 0xH3C00, %0 ], [ %sel, %1 ], [ %sel, %2 ]
  %ext = fpext half %p to float
  %use = fadd float %ext, 1.000000e+00
  ret float %use
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi half", out)
        self.assertIn("fpext half", out)

    def test_single_live_use_demorgan_xor_or_not(self):
        """f57bf65cc9482d75: LLVM 14 InstCombinerImpl::visitXor / foldNot De Morgan
        replaces not(or(Other, not(A))) -> and(A, not(Other)) at the xor site
        when the inner or has only 1 live user (ignoring dead pure users)."""
        ir = """define i32 @__start(i32 %x, float %y, i32 %v1, i32 %v2) {
  %and = and i32 %x, 8
  %cmp1 = icmp eq i32 %and, 0
  %keep1 = select i1 %cmp1, i32 0, i32 -1
  %cmp2 = fcmp ogt float %y, 5.000000e-01
  %keep2 = select i1 %cmp2, i32 -1, i32 0
  %not2 = xor i1 %cmp2, true
  %orv = or i1 %cmp1, %not2
  %dead = sext i1 %orv to i32
  br label %1

1:                                                ; preds = %0
  %nx = xor i1 %orv, true
  %s = select i1 %nx, i32 %v1, i32 %v2
  %sum = add i32 %s, %keep1
  %sum2 = add i32 %sum, %keep2
  ret i32 %sum2
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("and i1", out)
        self.assertNotIn(" = or i1", out)

    def test_fold_select_op_op_cross_bb_multi_pred_effective_single_use(self):
        """5eda9d794bccae69 vs 6eab684c94ac1d74: foldSelectOpOp folds a single-use
        select(bc1, bc2) whose sole user is a cross-BB bitcast in a multi-pred block
        when both bitcast arms are single-use by the time InstCombine reaches the
        select, and leaves it unfolded when an arm still has a later user."""
        ir = """define float @__start(i1 %c, i1 %br1, float %a, float %b, float %d) {
  %bc_a = bitcast float %a to i32
  %bc_b = bitcast float %b to i32
  %s1 = select i1 %c, i32 %bc_a, i32 %bc_b
  %u1 = bitcast i32 %s1 to float
  br i1 %br1, label %1, label %2

1:                                                ; preds = %0
  %bc_d = bitcast float %d to i32
  %s2 = select i1 %c, i32 %bc_d, i32 %bc_a
  br label %2

2:                                                ; preds = %1, %0
  %p = phi float [ %u1, %0 ], [ %u1, %1 ]
  %u2 = bitcast i32 %s2 to float
  %r = fadd float %p, %u2
  ret float %r
}
"""
        out, _ = run_mali_ic(ir)
        # Split into basic blocks: block 1 (index 1) must contain the folded float select
        # rather than recreating it in block 2 (index 2).
        blocks = [b for b in out.split("\n\n") if b.strip()]
        self.assertGreaterEqual(len(blocks), 3, out)
        self.assertIn("select i1", blocks[1])
        self.assertNotIn("select i1", blocks[2])


if __name__ == "__main__":
    unittest.main()
