"""Checkpoint v261 MaliIC(1) parity unit tests."""
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV261MaliICFixes(unittest.TestCase):
    def test_fold_icmp_select_constant_single_use_vs_multi_use(self):
        """LLVM 15 foldICmpSelectConstant folds single-use select(C, sext(A), 0)
        feeding xor(-1)+icmp ne 0, but preserves multi-use select (`1a60ff3e6f7f`)."""
        ir_single = """define float @f_single(i1 %c, i1 %a, float %x) {
entry:
  %se = select i1 %a, i32 -1, i32 0
  %sel = select i1 %c, i32 %se, i32 0
  %inv = xor i32 %sel, -1
  %cmp = icmp ne i32 %inv, 0
  %r = select i1 %cmp, float 0.000000e+00, float %x
  ret float %r
}
"""
        out_s, changed_s = run_mali_ic(ir_single)
        self.assertTrue(changed_s)
        self.assertNotIn("sext i1", out_s)
        self.assertIn(" = and i1 ", out_s)

        ir_multi = """define i32 @f_multi(i1 %c, i1 %a, i1 %d, float %x) {
entry:
  %se = select i1 %a, i32 -1, i32 0
  %sel = select i1 %c, i32 %se, i32 0
  %inv = xor i32 %sel, -1
  %cmp = icmp ne i32 %inv, 0
  %r = select i1 %cmp, float 0.000000e+00, float %x
  %rb = bitcast float %r to i32
  %use2 = select i1 %d, i32 %se, i32 %sel
  %sum = add i32 %rb, %use2
  ret i32 %sum
}
"""
        out_m, _ = run_mali_ic(ir_multi)
        self.assertIn("sext i1", out_m)

    def test_fsub_select_fneg_folded_to_fadd(self):
        """LLVM 15 visitFSub -> getNegatedExpression on SelectInst (`2a694b6fd4b7`)."""
        ir = """define float @f(i1 %c, float %x, float %y) {
entry:
  %ny = fneg nsz contract float %y
  %s = select i1 %c, float %ny, float %y
  %r = fsub nsz float %x, %s
  ret float %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn(" = fsub ", out)
        self.assertIn(" = fadd ", out)

    def test_abs_of_neg_sext_i1_and_sub_nsw(self):
        """llvm.abs.i32(sub 0, sext i1) -> llvm.abs.i32(sext i1) + sub nsw (`c3d0fbe8edc8`)."""
        ir = """declare i32 @llvm.abs.i32(i32, i1 immarg)

define i32 @f(i32 %x, i32 %other) {
entry:
  %cmp = icmp sgt i32 %x, 0
  %se = select i1 %cmp, i32 -1, i32 0
  %neg = sub i32 0, %se
  %ab = call i32 @llvm.abs.i32(i32 %neg, i1 false)
  %d = sub i32 1, %ab
  %keep = add i32 %se, %other
  %r = add i32 %d, %keep
  ret i32 %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.abs.i32(", out)
        self.assertIn("sub nsw i32 1,", out)

    def test_arm_guarded_self_mul_select_eliminated(self):
        """Multi-use fmul(sel, sel) whose every user is guarded on C==false
        replaces sel with its false arm (`09ff37a9f59b`)."""
        ir = """define float @f(i1 %c, float %a, float %b, float %k) {
entry:
  %s = select i1 %c, float %a, float %b
  %sq = fmul nsz float %s, %s
  %s1 = select i1 %c, float 5.000000e-01, float %sq
  br i1 %c, label %exit, label %false_blk

false_blk:
  %m = fmul nsz float %k, %sq
  br label %exit

exit:
  %p = phi float [ %s1, %entry ], [ %m, %false_blk ]
  ret float %p
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("select i1 %c, float %a, float %b", out)

    def test_simplify_and_with_same_cond_select(self):
        """SimplifyAndInst: and i1 C, (select i1 C, T, F) -> and i1 C, T."""
        ir = """define i1 @f(i1 %c, i1 %t, i1 %f) {
entry:
  %s = select i1 %c, i1 %t, i1 %f
  %r = and i1 %c, %s
  ret i1 %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn(" = select ", out)
        self.assertIn(" = and i1 ", out)


if __name__ == "__main__":
    unittest.main()
