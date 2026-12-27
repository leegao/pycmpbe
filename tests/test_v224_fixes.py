"""Regression tests for Checkpoint v224 MaliIC (occ=1) fixes.

Covers:
1. LLVM 15 `foldOpIntoPhi` `isPotentiallyReachable` (Limit=32) replacing the
   v79 `_depends_on_same_cond_fsel` heuristic for `bitcast float (phi float) to i32`.
2. LLVM 15 `matchDeMorgansLaws` operand ordering (`m_Not` operand placed first
   over freely-invertible `fcmp`/`icmp`) and dead-use-aware `fcmp` inversion.
3. `PYLLVM_NEWPM_MALI_IC_PRE` `simplify_complementary_selects` bitcast-transparent
   complementary select fold (scoped to single-use outer select + same-block inner
   select) and `fmul` complexity canonicalization for `LPhi`/`LSel` vs `CallInst`.
"""

import glob
import json
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


def _load_cached(prefix: str) -> dict | None:
    files = glob.glob(
        f"/working_dir/c_5a4cfd0a94299d21/artifacts/mali_ic_cache/{prefix}*.json"
    )
    if not files:
        return None
    with open(files[0]) as f:
        return json.load(f)


class TestV224MaliICFixes(unittest.TestCase):
    def test_demorgan_m_not_operand_first(self):
        """!(or (fcmp olt a, b), (xor %p, true)) -> and i1 %p, %inv_fcmp."""
        ir = """\
define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz malinnan ogt float %3, 0.000000e+00
  %5 = select i1 %4, i32 1, i32 0
  call void @llvm.bifrost.st.var.i32(i32 %5, i32 0)
  %6 = fcmp nsz malinnan olt float %1, %2
  %7 = xor i1 %4, true
  %8 = or i1 %6, %7
  %9 = xor i1 %8, true
  %10 = zext i1 %9 to i32
  call void @llvm.bifrost.st.var.i32(i32 %10, i32 4)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz malinnan uge float %1, %2", out)
        # m_Not operand (%4) must be placed before inverted fcmp (%6).
        self.assertIn("and i1 %4, %6", out)

    def test_complementary_select_through_bitcast_constfp(self):
        """select !X, A, (bitcast (select X, 1.0, dead)) -> select X, 1.0, A when same-block & single-use."""
        ir = """\
define float @test_csel(float %x, float %y, float %dead) {
  %c = fcmp nsz malinnan oeq float %x, 0.000000e+00
  %nc = xor i1 %c, true
  %s1 = select i1 %c, float 1.000000e+00, float %dead
  %b1 = bitcast float %s1 to i32
  %by = bitcast float %y to i32
  %s2 = select i1 %nc, i32 %by, i32 %b1
  %f2 = bitcast i32 %s2 to float
  ret float %f2
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        body = out.split("{", 1)[1]
        self.assertNotIn("%dead", body)
        self.assertNotIn("xor i1", body)
        self.assertIn("select i1 %c, i32 1065353216, i32 %by", body)

    def test_fold_op_into_phi_reachable_limit32_small_acyclic_folds(self):
        """Acyclic diamond (<32 blocks): bitcast float (phi float) to i32 folds to phi i32."""
        ir = """\
define i32 @test_phi_fold(i1 %c, float %a, float %b) {
entry:
  br i1 %c, label %t, label %f

t:
  %t1 = fadd float %a, 1.000000e+00
  br label %merge

f:
  br label %merge

merge:
  %p = phi float [ %t1, %t ], [ 0.000000e+00, %f ]
  %bc = bitcast float %p to i32
  ret i32 %bc
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi i32", out)

    def test_fold_op_into_phi_loop_backedge_stays_phi_float(self):
        """Backedge makes predecessor reachable from phi block -> must NOT fold to phi i32."""
        ir = """\
define i32 @test_phi_loop(i1 %c, float %a) {
entry:
  br label %loop

loop:
  %p = phi float [ 0.000000e+00, %entry ], [ %next, %latch ]
  %bc = bitcast float %p to i32
  br i1 %c, label %latch, label %exit

latch:
  %next = fadd float %p, %a
  br label %loop

exit:
  ret i32 %bc
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi float", out)
        self.assertNotIn("phi i32", out)

    def test_77abc8e03889_exact_demorgan_order(self):
        d = _load_cached("77abc8e03889")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])

    def test_9ed72f7358bc_exact_phi_i32_reachable_false(self):
        d = _load_cached("9ed72f7358bc")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])

    def test_82b4019f4d08_exact_phi_float_reachable_true(self):
        d = _load_cached("82b4019f4d08")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])

    def test_ddda3bedc907_exact_complementary_select_bitcast(self):
        d = _load_cached("ddda3bedc907")
        if d is None:
            self.skipTest("mali_ic_cache not present")
        out, _ = run_mali_ic(d["pre_ir"])
        self.assertEqual(out, d["post_ir"])


if __name__ == "__main__":
    unittest.main()
