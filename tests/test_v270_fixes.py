"""Unit tests for Checkpoint v270 MaliIC fixes."""

import re
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def _canon(ir: str) -> str:
    out, _ = run_newpm_pass_llvm15(ir, 0)
    return out


class TestV270Fixes(unittest.TestCase):
    def test_h1h_ld_var_extractelement_lane_order(self):
        """h1h hoisting emits extractelement in first-use order 2, 1, 0."""
        ir = """\
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare <4 x float> @llvm.bifrost.ld.var.v4f32(i32, i32, i32, i32, i32)
declare void @sink_f(float)

define void @__start() {
  %1 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i32 0, i32 0, i32 0, i32 0, i32 0)
  %2 = extractelement <4 x float> %1, i32 2
  %3 = fadd nsz malinnan float %2, 1.000000e+00
  %4 = extractelement <4 x float> %1, i32 1
  %5 = fadd nsz malinnan float %4, 2.000000e+00
  %6 = extractelement <4 x float> %1, i32 0
  %7 = fadd nsz malinnan float %6, 3.000000e+00
  %8 = fadd nsz malinnan float %3, %5
  %9 = fadd nsz malinnan float %8, %7
  call void @sink_f(float %9)
  ret void
}
"""
        got, _ = run_mali_ic(ir)
        got = _canon(got)
        lanes = [int(m.group(1)) for m in re.finditer(r"extractelement <4 x float> %\d+, i(?:32|64) (\d+)", got)]
        self.assertEqual(lanes, [2, 1, 0])

    def test_multiuse_load_bitcast_fmul_commutation(self):
        """L = bitcast(multi-use load i32) commutes past R = bitcast(foldable phi i32) in fmul."""
        ir = """\
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare i1 @cond()
declare float @get_f()
declare i32 addrspace(1)* @get_p()
declare void @sink_f(float)
declare void @sink_i(i32)

define void @__start() {
  %1 = call i1 @cond()
  %2 = call float @get_f()
  %3 = call float @get_f()
  %4 = call i32 addrspace(1)* @get_p()
  br i1 %1, label %5, label %7

5:
  %6 = bitcast float %2 to i32
  br label %9

7:
  %8 = bitcast float %3 to i32
  br label %9

9:
  %10 = phi i32 [ %6, %5 ], [ %8, %7 ]
  %11 = bitcast i32 %10 to float
  br label %12

12:
  %13 = load i32, i32 addrspace(1)* %4, align 4
  %14 = bitcast i32 %13 to float
  %15 = fmul nsz malinnan float %14, %11
  call void @sink_f(float %15)
  call void @sink_i(i32 %13)
  ret void
}
"""
        got, _ = run_mali_ic(ir)
        got = _canon(got)
        m_phi = re.search(r"(%\d+) = phi float", got)
        m_bc = re.search(r"(%\d+) = bitcast i32 %\d+ to float", got)
        self.assertIsNotNone(m_phi)
        self.assertIsNotNone(m_bc)
        self.assertIn(f"fmul nsz malinnan float {m_phi.group(1)}, {m_bc.group(1)}", got)

    def test_post_native_loop_and_undeferred_s2p_runs_cleanly(self):
        """Post-native fixed-point loop flushes deferred select-to-phi blocks after native PHI promotion."""
        ir = """\
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare i1 @cond()
declare float @get_f()
declare void @sink_f(float)

define void @__start() {
  %1 = call i1 @cond()
  %2 = call float @get_f()
  %3 = call float @get_f()
  br i1 %1, label %4, label %6

4:
  %5 = bitcast float %2 to i32
  br label %8

6:
  %7 = bitcast float %3 to i32
  br label %8

8:
  %9 = phi i32 [ %5, %4 ], [ %7, %6 ]
  %10 = bitcast i32 %9 to float
  %11 = select i1 %1, float %10, float 0.000000e+00
  call void @sink_f(float %11)
  ret void
}
"""
        got, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        got = _canon(got)
        self.assertIn("phi float", got)
        self.assertNotIn("bitcast i32", got)

    def test_known_bits_umin_clamp_shl_and_lshr_zero(self):
        """KnownBits eliminates redundant umin clamp, narrows and-mask, and folds lshr(and X, 3), 2 -> 0."""
        ir = """\
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare i32 @get_i()
declare void @sink_i(i32)

define void @__start() {
  %1 = call i32 @get_i()
  %2 = icmp ult i32 %1, 127
  %3 = select i1 %2, i32 %1, i32 127
  %4 = and i32 %3, 3
  %5 = lshr i32 %4, 2
  %6 = shl i32 %5, 4
  %7 = shl i32 %4, 2
  %8 = add i32 %6, %7
  %9 = lshr i32 %3, 2
  %10 = icmp ult i32 %9, 31
  %11 = select i1 %10, i32 %9, i32 31
  %12 = shl i32 %11, 4
  %13 = add i32 %8, %12
  call void @sink_i(i32 %13)
  ret void
}
"""
        got, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        got = _canon(got)
        # lshr(and X, 3), 2 -> 0 eliminates the redundant lshr/shl/add, leaving `shl nuw nsw %x, 2` + `and ..., 12`
        self.assertIn("and i32", got)
        self.assertIn(", 12", got)
        # Redundant umin clamp on lshr(umin(x, 127), 2) <= 31 is eliminated
        self.assertNotIn("icmp ult i32 %9, 31", got)
        # shl (lshr (umin(x, 127), 2), 4) folds to shl nuw nsw ..., 2 + and ..., 496
        self.assertIn(", 496", got)

    def test_complementary_select_preserves_original_fcmp_predicate(self):
        """simplify_complementary_selects uses NotC (swapped arms) so `fcmp oeq 0.0` is not inverted to `une`."""
        ir = """\
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare float @get_f()
declare void @sink_f(float)

define void @__start() {
  %1 = call float @get_f()
  %2 = call float @get_f()
  %3 = fcmp nsz malinnan oeq float %1, 0.000000e+00
  %4 = xor i1 %3, true
  %5 = select i1 %3, float 1.000000e+00, float 0.000000e+00
  %6 = bitcast float %2 to i32
  %7 = bitcast float %5 to i32
  %8 = select i1 %4, i32 %6, i32 %7
  %9 = bitcast i32 %8 to float
  call void @sink_f(float %9)
  ret void
}
"""
        got, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        got = _canon(got)
        self.assertIn("fcmp nsz malinnan oeq float", got)
        self.assertNotIn("fcmp nsz malinnan une float", got)
        self.assertIn("select i1 %", got)

    def test_fold_bitcast_select_does_not_block_combine_load_to_new_type(self):
        """fold_bitcast_select_both_free skips 1-use load i32 arm so combineLoadToNewType folds load i32 -> load float."""
        ir = """\
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare i8 addrspace(1)* @get_p()
declare i1 @cond()
declare void @sink_i(i32)
declare void @sink_f(float)

define void @__start() {
  %1 = call i8 addrspace(1)* @get_p()
  %2 = bitcast i8 addrspace(1)* %1 to i32 addrspace(1)*
  %3 = load i32, i32 addrspace(1)* %2, align 4
  %4 = bitcast i32 %3 to float
  %5 = call i1 @cond()
  %6 = select i1 %5, float 0.000000e+00, float %4
  %7 = bitcast float %6 to i32
  call void @sink_f(float %4)
  call void @sink_i(i32 %7)
  ret void
}
"""
        got, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        got = _canon(got)
        self.assertIn("load float, float addrspace(1)*", got)
        self.assertNotIn("load i32, i32 addrspace(1)*", got)


if __name__ == "__main__":
    unittest.main()
