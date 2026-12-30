"""Unit tests for Checkpoint v263 MaliIC parity fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV263Fixes(unittest.TestCase):
    def test_icmp_zext_sext_i1_folds_to_bool(self):
        ir = """define i1 @f(i1 %x) {
  %z = zext i1 %x to i16
  %c = icmp eq i16 %z, 1
  ret i1 %c
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("zext i1", out)
        self.assertIn("ret i1 %0", out)

    def test_icmp_zext_i1_eq_zero_inverts_bool(self):
        ir = """define i1 @f(i1 %x) {
  %z = zext i1 %x to i32
  %c = icmp eq i32 %z, 0
  ret i1 %c
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("zext i1", out)
        self.assertIn("xor i1 %0, true", out)

    def test_forward_demorgan_multiuse_or_of_nots(self):
        ir = """define i1 @f(i1 %a, i1 %b, i1* %p) {
  %na = xor i1 %a, true
  %nb = xor i1 %b, true
  %o = or i1 %na, %nb
  store i1 %o, i1* %p
  %no = xor i1 %o, true
  ret i1 %no
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("and i1 %0, %1", out)
        self.assertNotIn("= or i1", out)

    def test_forward_demorgan_foldnot_multiuse_or_with_cmp(self):
        ir = """define i1 @f(float %x, float %y, i1 %a, i1* %p) {
  %cmp = fcmp ogt float %x, %y
  %na = xor i1 %a, true
  %o = or i1 %cmp, %na
  store i1 %o, i1* %p
  %no = xor i1 %o, true
  ret i1 %no
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("and i1", out)

    def test_select_value_equiv_capped_at_one_hop(self):
        """Upstream LLVM 15 foldSelectValueEquivalence inspects 1 hop only."""
        ir = """define i32 @f(i1 %c, i32 %a, i32 %b, i32 %y, i32 %z) {
  %s1 = select i1 %c, i32 %a, i32 %b
  %t1 = and i32 %s1, 252
  %t2 = or i32 %y, %t1
  %s2 = select i1 %c, i32 %t2, i32 %z
  ret i32 %s2
}
"""
        out, _ = run_mali_ic(ir)
        self.assertGreaterEqual(out.count("= select i1"), 2)

    def test_phi_bitcast_f2i_pre_block_order_independent(self):
        """d7d2b692f110/4855380f8bba: fold bitcast float (phi float [bitcast i32, ...]) to i32
        even when a predecessor block appears later in the IR."""
        ir = """define i32 @f(i1 %c, i32 %a, i32 %b) {
entry:
  %fa = bitcast i32 %a to float
  br i1 %c, label %merge, label %late

merge:
  %p = phi float [ %fa, %entry ], [ %fb, %late ]
  %r = bitcast float %p to i32
  ret i32 %r

late:
  %fb = bitcast i32 %b to float
  br label %merge
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("= phi i32", out)
        self.assertNotIn("bitcast", out)

    def test_multiuse_bitcast_arms_not_folded_on_non_fcmp_select(self):
        """c2bc7015b3ad: select i1 %non_fcmp, i32 (multi-use bitcast), i32 (multi-use bitcast)
        must NOT fold in run_mali_ic_pre."""
        ir = """define float @f(i1 %c1, i1 %c2, float %a, float %b, i32* %p, i32* %q) {
  %ba = bitcast float %a to i32
  %bb = bitcast float %b to i32
  %s1 = select i1 %c1, i32 %ba, i32 %bb
  %s2 = select i1 %c2, i32 %ba, i32 %bb
  store i32 %s1, i32* %p
  store i32 %s2, i32* %q
  %r = bitcast i32 %s1 to float
  ret float %r
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertIn("= select i1 %0, i32", out)
        self.assertNotIn("= select i1 %0, float", out)

    def test_select_bitcast_binop_equiv_pre_folds_non_binop_arm(self):
        """615b3888c502: fmul consuming bitcast(select(C, bitcast A, bitcast B)) feeding
        select(C, fmul, other) substitutes A directly when A is not a BinaryOperator."""
        ir = """define float @f(i1 %c, float %k, float %a, float %b, float %other) {
  %ba = bitcast float %a to i32
  %bb = bitcast float %b to i32
  %si = select i1 %c, i32 %ba, i32 %bb
  %sf = bitcast i32 %si to float
  %m = fmul float %k, %sf
  %res = select i1 %c, float %m, float %other
  ret float %res
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("fmul float %1, %2", out)
        self.assertNotIn("bitcast", out)

    def test_single_use_same_cond_select_of_bitcasts_preserved_against_raw_i32(self):
        """8cfea3fae99b: select C, (select C, bitcast A, bitcast B), raw_i32 must fold
        the inner select to bitcast(select float) before outer select-of-select runs."""
        ir = """define i32 @f(i1 %c, float %a, float %b, i32 %raw) {
  %ba = bitcast float %a to i32
  %bb = bitcast float %b to i32
  %s1 = select i1 %c, i32 %ba, i32 %bb
  %s2 = select i1 %c, i32 %s1, i32 %raw
  ret i32 %s2
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("= select i1 %0, float %1, float %2", out)
        self.assertIn("= bitcast float", out)


if __name__ == "__main__":
    unittest.main()
