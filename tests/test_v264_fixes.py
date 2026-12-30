"""Unit tests for Checkpoint v264 MaliIC parity fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV264Fixes(unittest.TestCase):
    def test_shr_of_redundant_or_folds_away_or(self):
        """Fix 4 (78b0e9f08ce9): lshr/ashr whose demanded bits do not intersect an
        or/xor constant mask drops the redundant bitwise op."""
        ir = """define i32 @f(i32 %x) {
  %o = or i32 %x, 3
  %s = lshr i32 %o, 2
  ret i32 %s
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("= or i32", out)
        self.assertIn("lshr i32 %0, 2", out)

    def test_shr_of_redundant_xor_folds_away_xor(self):
        """Fix 4: lshr whose demanded bits do not intersect xor mask drops xor."""
        ir = """define i32 @f(i32 %x) {
  %o = xor i32 %x, 7
  %s = lshr i32 %o, 3
  ret i32 %s
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("= xor i32", out)
        self.assertIn("lshr i32 %0, 3", out)

    def test_shr_of_overlapping_or_preserved(self):
        """Fix 4 guard: when demanded bits intersect the mask, the or must stay."""
        ir = """define i32 @f(i32 %x) {
  %o = or i32 %x, 4
  %s = lshr i32 %o, 2
  ret i32 %s
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertIn("= or i32", out)

    def test_icmp_of_const_triangle_phi_simplifies_to_cond(self):
        """Fix 5 (0b961156ffbd): icmp on a 2-incoming constant PHI in a triangle CFG
        folds directly to the branch condition."""
        ir = """define i1 @f(i1 %cond) {
entry:
  br i1 %cond, label %mid, label %merge

mid:
  br label %merge

merge:
  %p = phi i32 [ 1, %mid ], [ 0, %entry ]
  %c = icmp ne i32 %p, 0
  ret i1 %c
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertNotIn("= phi i32", out)
        self.assertNotIn("= icmp ", out)
        self.assertIn("ret i1 %0", out)

    def test_icmp_of_const_triangle_phi_inverted_cond(self):
        """Fix 5: inverted polarity produces xor i1 %cond, true."""
        ir = """define i1 @f(i1 %cond) {
entry:
  br i1 %cond, label %mid, label %merge

mid:
  br label %merge

merge:
  %p = phi i32 [ 1, %mid ], [ 0, %entry ]
  %c = icmp eq i32 %p, 0
  ret i1 %c
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertNotIn("= phi i32", out)
        self.assertIn("xor i1 %0, true", out)

    def test_fmul_select_one_zero_allows_multiuse_extractelement(self):
        """Fix 6 (92171c0e5d97): fmul nsz nnan (select c, 1.0, 0.0), (extractelement v, idx)
        folds to select c, extractelement, 0.0 even when extractelement is multi-use."""
        ir = """define float @f(i1 %c, <4 x float> %v, float* %p) {
  %e = extractelement <4 x float> %v, i64 0
  store float %e, float* %p
  %s = select i1 %c, float 1.000000e+00, float 0.000000e+00
  %m = fmul nsz nnan float %s, %e
  ret float %m
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("= fmul ", out)
        self.assertIn("i1 %0, float %4, float 0.000000e+00", out)

    def test_select_bool_0_1_canonicalizes_to_zext_before_dom_branch(self):
        """Fix 8 (8c5d06e7d68d): select i1 c, i32 0, i32 1 converts to zext(xor c, true)
        instead of folding against a dominating branch."""
        ir = """define i32 @f(i1 %c) {
entry:
  %s = select i1 %c, i32 0, i32 1
  br i1 %c, label %t, label %f

t:
  %a = add i32 %s, 10
  ret i32 %a

f:
  %b = add i32 %s, 20
  ret i32 %b
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("xor i1 %0, true", out)
        self.assertIn("zext i1", out)
        self.assertNotIn("= select i1", out)

    def test_select_of_triangle_phis_folds_to_phi(self):
        """Fix 9 (e1c4d95f4300/fa414cbd9256): select i1 cond, phi_t, phi_f on a
        triangle merge governed by cond resolves directly to a PHI."""
        ir = """define float @f(i1 %cond, float %a, float %b, float %c, float %d) {
entry:
  br i1 %cond, label %mid, label %merge

mid:
  br label %merge

merge:
  %pt = phi float [ %a, %mid ], [ %b, %entry ]
  %pf = phi float [ %c, %mid ], [ %d, %entry ]
  %s = select i1 %cond, float %pt, float %pf
  ret float %s
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("= select i1", out)
        self.assertIn("phi float [ %1, %6 ], [ %4, %5 ]", out)

    def test_fmul_multiuse_select_pos_neg_one_sign_flip(self):
        """Fix 10 (6d99fb38b68f): fmul with multi-use select(c, 1.0, -1.0) rewrites
        to xor(select(c, 0, -2147483648), bitcast(x)) without erasing the live select."""
        ir = """define float @f(i1 %c, float %x, float %y, float* %p) {
  %s = select i1 %c, float -1.000000e+00, float 1.000000e+00
  %m1 = fmul nsz float %s, %x
  %m2 = fmul nsz float %s, %y
  store float %m1, float* %p
  ret float %m2
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("= fmul ", out)
        self.assertIn("xor i32", out)

    def test_select_bitcast_binop_equiv_preserves_multiuse_nested_select_arm(self):
        """Fix 1 + b98607cdfaa861ed guard: do not fire fold_select_bitcast_binop_equiv_pre
        when the bitcast is multi-use and the inner select's other arm is a nested select."""
        ir = """define float @f(i1 %c, float %a, i32 %x, i32 %y, float* %p) {
  %nested = select i1 %c, i32 %x, i32 %y
  %ba = bitcast float %a to i32
  %s = select i1 %c, i32 %ba, i32 %nested
  %bf = bitcast i32 %s to float
  store float %bf, float* %p
  %add = fadd nsz float %bf, -1.000000e+00
  %out = select i1 %c, float %add, float 0.000000e+00
  ret float %out
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        # %add must still consume the bitcast %bf rather than bypassing to %a
        self.assertNotIn("fadd nsz float %1, -1.000000e+00", out)

    def test_pre3b_nested_same_cond_select_sweeps_dead_inner(self):
        """Fix 3 (5a4ed41d2145/b0114c64d846): collapsing same-condition nested select
        before Pass 3b sweeps the dead inner select cleanly."""
        ir = """define float @f(i1 %c, float %a, float %b, float %d) {
entry:
  %s1 = select i1 %c, float %a, float %b
  %s2 = select i1 %c, float %s1, float %d
  ret float %s2
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("= select i1"), 1)
        self.assertIn("select i1 %0, float %1, float %3", out)


if __name__ == "__main__":
    unittest.main()
