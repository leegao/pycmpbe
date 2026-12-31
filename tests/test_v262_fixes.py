"""Regression tests for Checkpoint v262 MaliIC native parity fixes (Fix 23a-d, Fix 24a-b)."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV262Fixes(unittest.TestCase):
    def test_fix23a_pow2_bit_extract_sext_no_shortcut(self):
        """Fix 23a: `and %x, (1 << k)` with k > 0 must NOT bypass shl+ashr."""
        ir = """\
define i32 @test_pow2_bit_extract(i32 %x) {
  %a = and i32 %x, 2
  %s = shl i32 %a, 30
  %r = ashr i32 %s, 30
  %u = add i32 %r, %a
  ret i32 %u
}
"""
        out, _ = run_mali_ic(ir)
        self.assertRegex(out, r"shl(?:\s+nuw)?\s+i32")
        self.assertIn("ashr exact i32", out)
        self.assertNotIn("sext i1", out)

    def test_fix24a_fpext_const_select_vertex_vs_fragment(self):
        """Fix 24a: DDK 0x226ee60 (stage != 2) folds fpext(select half C1, C2) on vertex, keeps on fragment."""
        vert_ir = """\
define float @test_vert(i32 %x) {
  %v = call i32 @llvm.bifrost.get.vertex.index()
  %a = add i32 %v, %x
  %m = and i32 %a, 2
  %c = icmp ne i32 %m, 0
  %nc = xor i1 %c, true
  %s1 = select i1 %c, half 0xH3800, half 0xH0000
  %s2 = select i1 %nc, half 0xHB800, half %s1
  %e = fpext half %s2 to float
  ret float %e
}
"""
        v_out, _ = run_mali_ic(vert_ir)
        self.assertNotIn("fpext half", v_out)
        self.assertIn("select i1", v_out)
        self.assertIn("float -5.000000e-01, float 5.000000e-01", v_out)

        frag_ir = """\
define float @test_frag(i32 %x) {
  %sid = call i32 @llvm.bifrost.get.sample.centroid.id()
  %a = add i32 %sid, %x
  %m = and i32 %a, 1
  %c = icmp ne i32 %m, 0
  %nc = xor i1 %c, true
  %s1 = select i1 %c, half 0xH4000, half 0xH0000
  %s2 = select i1 %nc, half 0xHC000, half %s1
  %e = fpext half %s2 to float
  ret float %e
}
"""
        f_out, _ = run_mali_ic(frag_ir)
        self.assertIn("fpext half", f_out)
        self.assertIn("half 0xHC000, half 0xH4000", f_out)

    def test_fix24b_fneg_fmul_constfp_inplace(self):
        """Fix 24b: fneg (fmul X, ConstantFP C) folds to fmul X, -C at fneg position with FMF."""
        ir = """\
define float @test_fneg_fmul_c(float %a, float %b) {
  %m1 = fmul nsz malinnan float %a, %b
  %m2 = fmul nsz malinnan float %m1, 1.000000e+01
  %n = fneg nsz contract malinnan float %m2
  ret float %n
}
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("fneg ", out)
        self.assertIn("fmul nsz contract malinnan float", out)
        self.assertIn("-1.000000e+01", out)

    def test_fix23d_xor_phi_loop_latch_preserved(self):
        """Fix 23d: xor i1 %phi, true in loop latch feeding non-const select is not folded into phi."""
        ir = """\
define float @test_loop_latch(i1 %init, float %a, float %b) {
entry:
  br label %loop

loop:
  %p = phi i1 [ %init, %entry ], [ %next, %loop ]
  %inv = xor i1 %p, true
  %s = select i1 %inv, float %a, float %b
  %next = fcmp ogt float %s, 0.000000e+00
  br i1 %next, label %loop, label %exit

exit:
  ret float %s
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi i1", out)
        self.assertIn("select i1", out)


if __name__ == "__main__":
    unittest.main()
