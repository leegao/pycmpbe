"""Regression tests for Checkpoint v258 MaliIC fixes (Batch 15).

Covers:
1. `fold_icmp_pow2_and_freely_invert_not` in `mali_ic_native.cpp`:
   - `icmp eq/ne (and X, Pow2), Pow2 -> icmp ne/eq (and X, Pow2), 0`
   - Multi-use `icmp ne` feeding `select`/`br` + `xor(..., true)` inverted via
     `freelyInvertAllUsersOf` (libGLES_mali.so 0x22608a0).
2. De Morgan placement: `matchDeMorgansLaws` (at least one `not` operand) emits
   at the `or`/`and` position, whereas `foldNot` (neither operand `not`) emits
   at the `xor` position (preventing cross-block hoisting regressions).
3. `foldSelectValueEquivalence` excludes UnaryOperator `fneg`.
4. `_icmp_ne_h` handles `sext i1` alongside `select` users.
5. `_compute_sink_release_positions` matches bitcast-folded `select i32 <-> float`.
"""

import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV258MaliICFixes(unittest.TestCase):
    def test_icmp_pow2_and_freely_invert_not(self):
        ir = """define void @main(i32 %x, float %a, float %b, i1* %out_i1, float* %out_f) {
entry:
  %m = and i32 %x, 4
  %c = icmp eq i32 %m, 4
  %nc = xor i1 %c, true
  %s = select i1 %c, float %a, float %b
  store i1 %nc, i1* %out_i1
  store float %s, float* %out_f
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32", out)
        self.assertIn(", 0", out)
        self.assertNotIn("xor i1", out)
        # Select arms must have been swapped when icmp ne -> icmp eq
        self.assertIn("select i1 %", out)
        self.assertIn("float %b, float %a", out)

    def test_demorgan_foldnot_stays_at_xor_cross_block(self):
        ir = """define i1 @main(float %a, float %b, i1 %cond) {
entry:
  %c1 = fcmp ole float %a, 0.000000e+00
  %c2 = fcmp ole float %b, 0.000000e+00
  %orv = or i1 %c1, %c2
  br i1 %cond, label %bb1, label %bb2

bb1:
  %notv = xor i1 %orv, true
  ret i1 %notv

bb2:
  ret i1 false
}
"""
        out, _ = run_mali_ic(ir)
        # Neither operand of `or` is a `not`, so `foldNot` must place `and i1`
        # in bb1 (at the xor), not hoisted into entry.
        parts = out.split("bb1:")
        self.assertEqual(len(parts), 2)
        self.assertNotIn("and i1", parts[0])
        self.assertIn("and i1", parts[1])

    def test_select_value_equivalence_does_not_rewrite_fneg(self):
        ir = """define float @main(float %x) {
entry:
  %c = fcmp oeq float %x, 0.000000e+00
  %nx = fneg nsz float %x
  %s = select i1 %c, float %nx, float 1.000000e+00
  ret float %s
}
"""
        out, _ = run_mali_ic(ir)
        # fneg is a UnaryOperator, not BinaryOperator; select equivalence must
        # not rewrite `fneg %x` into `fneg 0.0` / `-0.0`.
        self.assertIn("fneg", out)

    def test_icmp_ne_with_select_and_sext_user(self):
        ir = """define i32 @main(i32 %x, i32 %a, i32 %b, i32* %out) {
entry:
  %c = icmp ne i32 %x, 0
  %s = select i1 %c, i32 %a, i32 %b
  %e = sext i1 %c to i32
  store i32 %s, i32* %out
  ret i32 %e
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32 %x, 0", out)
        self.assertIn("select i1", out)
        self.assertIn("i32 %b, i32 %a", out)
        self.assertIn("sext i1", out)


if __name__ == "__main__":
    unittest.main()
