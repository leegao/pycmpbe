"""Regression tests for Checkpoint v254 MaliIC parity fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


def _wrap_fn(body: str) -> str:
    return (
        "define void @__start(i32 %a, i32 %b, float %fa, float %fb, i1 %c1, i1 %c2) {\n"
        f"{body}\n"
        "  ret void\n"
        "}\n"
    )


class TestV254MaliICFixes(unittest.TestCase):
    def test_zext_icmp_eq_and1_zero_to_xor(self):
        ir = _wrap_fn(
            "  %and = and i32 %a, 1\n"
            "  %cmp = icmp eq i32 %and, 0\n"
            "  %z = zext i1 %cmp to i32\n"
            "  call void @use_i32(i32 %z)"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("xor i32", out)
        self.assertNotIn("zext i1", out)

    def test_or_of_icmp_and_ne_zero_combines_masks(self):
        ir = _wrap_fn(
            "  %a1 = and i32 %a, 64\n"
            "  %c_1 = icmp ne i32 %a1, 0\n"
            "  %a2 = and i32 %a, 32\n"
            "  %c_2 = icmp ne i32 %a2, 0\n"
            "  %o = or i1 %c_1, %c_2\n"
            "  call void @use_i1(i1 %o)"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("and i32 %0, 96", out)
        self.assertNotIn("or i1", out)

    def test_lshr_of_single_use_and_folds_mask(self):
        ir = _wrap_fn(
            "  %m = and i32 %a, -1431655766\n"
            "  %s = lshr i32 %m, 1\n"
            "  call void @use_i32(i32 %s)"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("lshr i32 %0, 1", out)
        self.assertIn("1431655765", out)

    def test_select_of_select_with_common_false_arm(self):
        ir = _wrap_fn(
            "  %x = xor i32 %a, -1\n"
            "  %ic = icmp ne i32 %x, 0\n"
            "  %s1 = select nsz malinnan i1 %ic, float %fa, float %fb\n"
            "  %s2 = select i1 %c1, float %s1, float %fa\n"
            "  call void @use_f32(float %s2)"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("icmp eq i32 %0, -1", out)
        self.assertIn("and i1 %4,", out)

    def test_complementary_select_preserves_fcmp_predicate(self):
        ir = _wrap_fn(
            "  %fc = fcmp nsz contract malinnan oeq float %fa, 1.000000e+00\n"
            "  %nfc = xor i1 %fc, true\n"
            "  %s1 = select i1 %fc, i32 1065353216, i32 %a\n"
            "  %s2 = select i1 %nfc, i32 %b, i32 %s1\n"
            "  call void @use_i32(i32 %s2)"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("fcmp nsz contract malinnan oeq float %2, 1.000000e+00", out)
        self.assertNotIn(" une ", out)

    def test_fmul_select_one_zero_post_requires_one_use_other(self):
        ir = _wrap_fn(
            "  %v = call nsz contract malinnan float @llvm.bifrost.exp2.fast.f32(float %fa)\n"
            "  %s = select nsz contract malinnan i1 %c1, float 1.000000e+00, float 0.000000e+00\n"
            "  %m = fmul nsz malinnan float %v, %s\n"
            "  call void @use_f32(float %m)"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("select nsz malinnan i1 %4, float %7, float 0.000000e+00", out)
        self.assertNotIn("fmul ", out)

    def test_fold_op_into_phi_fmul_non_zero_constant_cross_block(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_cond()\n"
            "  %2 = call float @get_x()\n"
            "  br i1 %1, label %3, label %5\n\n"
            "3:\n"
            "  %4 = fadd nsz malinnan float %2, 0xBFE3333340000000\n"
            "  br label %5\n\n"
            "5:\n"
            "  %6 = phi float [ 0xBFE3333340000000, %0 ], [ %4, %3 ]\n"
            "  br label %7\n\n"
            "7:\n"
            "  %8 = fmul nsz malinnan float %6, 1.000000e+02\n"
            "  call void @use_f32(float %8)\n"
            "  ret void\n"
            "}\n"
        )
        out = run_mali_ic(ir)[0]
        self.assertIn("0xC04E000020000000", out)



    def test_batch5b_sub_and_complement(self):
        """sub X, (and X, C) -> and X, ~C (08fcf1b5)."""
        ir = """define i32 @f(i32 %0) {
  %2 = and i32 %0, -32
  %3 = sub i32 %0, %2
  %4 = and i32 %3, 31
  ret i32 %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("sub i32", out)
        self.assertIn("and i32 %0, 31", out)

    def test_batch5b_sub_sub_to_sub_add(self):
        """sub (single-use sub A, B), C -> sub A, (add B, C) (78b0e9f0, aca326d3)."""
        ir = """define i32 @f(i32 %0, i32 %1, i32 %2) {
  %4 = sub i32 %0, %1
  %5 = sub i32 %4, %2
  ret i32 %5
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("add i32 %1, %2", out)
        self.assertIn("sub i32 %0,", out)

    def test_batch5b_and_icmp_eq_zero_with_not_select(self):
        """and (icmp eq X, 0), (icmp eq Y, 0) + select(xor, A, B) -> icmp eq (or X, Y), 0 + swapped select (a435f1b2)."""
        ir = """define float @f(i32 %0, i32 %1, float %2, float %3) {
  %5 = icmp ne i32 %0, 0
  %6 = xor i1 %5, true
  %7 = icmp ne i32 %1, 0
  %8 = xor i1 %7, true
  %9 = and i1 %8, %6
  %10 = xor i1 %9, true
  %11 = select i1 %10, float %2, float %3
  ret float %11
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("or i32", out)
        self.assertIn("icmp eq i32", out)
        self.assertNotIn("icmp ne i32", out)
        self.assertIn("select i1 %", out)

    def test_batch6_fcmp_olt_max_split_requires_downstream_fcmp(self):
        """_fc_olt_h2 must NOT split max select into fcmp ogt when select does not feed fcmp (836e29c7, e01109e9)."""
        ir = """define float @f(float %0, float %1) {
  %3 = fcmp nsz contract malinnan olt float %0, %1
  %4 = select i1 %3, float %1, float %0
  %5 = select i1 %3, float 1.000000e+00, float 0.000000e+00
  %6 = fadd nsz malinnan float %4, %5
  ret float %6
}
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("fcmp nsz contract malinnan ogt", out)

    def test_batch6_h1f_fsub_select_fneg_requires_contract(self):
        """h1f must NOT rewrite pre-existing fsub C, (select cond, fneg X, X) when fneg lacks contract (d328e1ae MaliIC(2))."""
        ir = """define float @f(i1 %0, float %1) {
  %3 = fneg nsz malinnan float %1
  %4 = select i1 %0, float %3, float %1
  %5 = fsub nsz malinnan float 5.000000e-01, %4
  ret float %5
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fsub nsz malinnan float 5.000000e-01", out)
        self.assertNotIn("select malinnan i1", out)


if __name__ == "__main__":
    unittest.main()
