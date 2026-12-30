"""Checkpoint v260 MaliIC(1) parity unit tests."""
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV260MaliICFixes(unittest.TestCase):
    def test_multiuse_and_not_freely_invert_cloned(self):
        """LLVM 15 InstCombinerImpl::foldNot on multi-use and/or of single-use cmps."""
        ir = """define float @f(float %a, float %b, float %x, float %y) {
entry:
  %c1 = fcmp ogt float %a, 0.000000e+00
  %c2 = fcmp olt float %b, 1.000000e+00
  %both = and i1 %c1, %c2
  %not_both = xor i1 %both, true
  %s1 = select i1 %both, float %x, float %y
  %s2 = select i1 %not_both, float %x, float %y
  %r = fadd float %s1, %s2
  ret float %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("xor i1", out)

    def test_nested_same_cond_select_collapsed(self):
        """select C, A, (select C, B, D) -> select C, A, D."""
        ir = """define float @f(i1 %c, float %a, float %b, float %d) {
entry:
  %s1 = select i1 %c, float %b, float %d
  %s2 = select i1 %c, float %a, float %s1
  ret float %s2
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count(" = select "), 1)

    def test_convergent_texture_conv_not_sunk(self):
        """Convergent @llvm.bifrost.texture.conv.* must not sink into conditional blocks."""
        ir = """declare <4 x float> @llvm.bifrost.texture.conv.v4f32.f32(float, float, i64, i32, i32, ...)

define float @f(i1 %c, float %u, float %v) {
entry:
  %tex = call <4 x float> (float, float, i64, i32, i32, ...) @llvm.bifrost.texture.conv.v4f32.f32(float %u, float %v, i64 0, i32 0, i32 0)
  br i1 %c, label %then, label %exit

then:
  %e = extractelement <4 x float> %tex, i64 0
  br label %exit

exit:
  %p = phi float [ %e, %then ], [ 0.000000e+00, %entry ]
  ret float %p
}
"""
        out, _ = run_mali_ic(ir)
        entry_blk = out.split("then:")[0]
        self.assertIn("@llvm.bifrost.texture.conv.v4f32.f32", entry_blk)

    def test_reassociate_and_demorgan_not(self):
        """and (and A, !B), !C -> and A, !(or B, C) (LLVM 15 visitAnd)."""
        ir = """define i1 @f(i1 %a, i1 %b, i1 %c) {
entry:
  %nb = xor i1 %b, true
  %ab = and i1 %a, %nb
  %nc = xor i1 %c, true
  %res = and i1 %ab, %nc
  ret i1 %res
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn(" = or i1 ", out)

    def test_dominating_cond_const_phi_folded(self):
        """Dominating conditional branch 2-arm constant PHI folds to select/boolean ops."""
        ir = """define i1 @f(i32 %n, i1 %k1, i1 %k2) {
entry:
  %cmp = icmp sgt i32 %n, 3
  br i1 %cmp, label %path_t, label %merge

path_t:
  br label %merge

merge:
  %p = phi i32 [ -1, %entry ], [ 0, %path_t ]
  %s1 = select i1 %k1, i32 0, i32 %p
  %x1 = xor i32 %s1, -1
  %s2 = select i1 %k2, i32 -1, i32 0
  %a1 = and i32 %s2, %x1
  %r = icmp ne i32 %a1, 0
  ret i1 %r
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn(" = phi i32 ", out)
        self.assertIn(" = or i1 ", out)
        self.assertIn(" = and i1 ", out)


if __name__ == "__main__":
    unittest.main()
