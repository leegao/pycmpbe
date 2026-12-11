import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import _fold_dom_branch_selects, run_mali_ic
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV77Fixes(unittest.TestCase):
    def test_t0_trace_shape_helpers_mapped(self):
        rdc = KNOWN_PASS_SHAPES["remove_dead_code"].expected_helpers
        self.assertIn("transform_bitwise_cast", rdc)
        self.assertIn("cmpbep_cfg_find_edge", rdc)

        gvn = KNOWN_PASS_SHAPES["GVNPass"].expected_helpers
        for helper in (
            "GetLinearExpression",
            "CastedValue::evaluateWith",
            "LinearExpression::LinearExpression",
            "LinearExpression::mul",
            "LinearExpression::operator=",
            "LinearExpression::~LinearExpression",
            "getInvertibleOperands",
            "getAllocationSize",
            "collectMDInDomain",
            "matchAccessTags",
            "CanPHITrans",
            "SortNonLocalDepInfoCache",
            "tryToConvertLoadOfPtrSelect",
        ):
            self.assertIn(helper, gvn)

    def test_freely_invert_all_users_does_not_invert_branch_inst(self):
        # Regression test for d3a8028f: upstream canFreelyInvertAllUsersOf does not
        # invert BranchInst users of icmp eq when xor i1 %cmp, true feeds a phi.
        ir = """define void @__start() {
  %1 = call i32 @get_x()
  %2 = icmp eq i32 %1, 0
  %3 = xor i1 %2, true
  br i1 %2, label %5, label %4
4: ; preds = %0
  call void @side_effect()
  br label %5
5: ; preds = %4, %0
  %6 = phi i1 [ %3, %0 ], [ false, %4 ]
  call void @use_i1(i1 %6)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp eq i32 %1, 0", out)
        self.assertIn("xor i1 %2, true", out)
        self.assertIn("br i1 %2, label %5, label %4", out)

    def test_pass_3a4_does_not_unwrap_bitcast_before_binop(self):
        # Regression test for ddd2441f: foldSelectValueEquivalence should not look
        # 2 levels deep through bitcast(fmul(select(...))).
        ir = """define void @__start() {
  %1 = call i1 @get_c()
  %2 = call float @get_a()
  %3 = call float @get_b()
  %4 = select i1 %1, float %2, float 0.000000e+00
  %5 = fmul float %4, %3
  %6 = bitcast float %5 to i32
  %7 = select i1 %1, i32 %6, i32 0
  call void @use_i32(i32 %7)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %1, float %2, float 0.000000e+00", out)

    def test_fold_dom_branch_selects_multi_use_fallthrough_only(self):
        # Multi-use select immediately before br i1 on same-block cond, all uses in
        # fallthrough block -> should fold (d1c1ab8d / ddd2441f pattern).
        lines_ok = [
            "  %1 = icmp ne i32 %x, 0",
            "  %2 = select i1 %1, float %a, float %b",
            "  br i1 %1, label %3, label %4",
            "3: ; preds = %0",
            "  %5 = fadd float %2, 1.000000e+00",
            "  %6 = fmul float %2, 2.000000e+00",
            "  call void @use2(float %5, float %6)",
            "  ret void",
            "4: ; preds = %0",
            "  ret void",
        ]
        out_ok, changed_ok = _fold_dom_branch_selects(lines_ok)
        self.assertTrue(changed_ok)
        joined_ok = "\n".join(out_ok)
        self.assertIn("fadd float %a, 1.000000e+00", joined_ok)
        self.assertIn("fmul float %a, 2.000000e+00", joined_ok)

        # Multi-use select whose uses are in the non-fallthrough block -> must NOT fold
        # (prevents regressions on d977c205 / df0bf542).
        lines_skip = [
            "  %1 = icmp ne i32 %x, 0",
            "  %2 = select i1 %1, float %a, float %b",
            "  br i1 %1, label %4, label %3",
            "3: ; preds = %0",
            "  ret void",
            "4: ; preds = %0",
            "  %5 = fadd float %2, 1.000000e+00",
            "  %6 = fmul float %2, 2.000000e+00",
            "  call void @use2(float %5, float %6)",
            "  ret void",
        ]
        _, changed_skip = _fold_dom_branch_selects(lines_skip)
        self.assertFalse(changed_skip)

    def test_fold_bitcast_select_float_to_i32_single_bitcast_arm(self):
        # Regression test for da91e6b0: bitcast float (select i1 %c, float (bitcast i32 %x), float %y) to i32
        # should fold into select i1 %c, i32 %x, i32 (bitcast float %y to i32).
        ir = """define void @__start() {
  %1 = call i1 @get_c()
  %2 = call i32 @get_x()
  %3 = call float @get_y()
  %4 = bitcast i32 %2 to float
  %5 = select i1 %1, float %4, float %3
  %6 = bitcast float %5 to i32
  call void @use_i32(i32 %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("bitcast float %3 to i32", out)
        self.assertNotIn("bitcast i32 %2 to float", out)
        self.assertRegex(out, r"select i1 %1, i32 %2, i32 %[a-zA-Z0-9_.]+")


if __name__ == "__main__":
    unittest.main()
