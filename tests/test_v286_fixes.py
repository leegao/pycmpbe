"""Regression tests for Checkpoint v286 native C++ MaliIC fixes."""

import re
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV286MaliICFixes(unittest.TestCase):
    """Targeted unit tests for v286 MaliIC(1) worklist-order and bitcast-PHI fixes."""

    def test_fadd_bitcast_phi_downstream_phi_user_rpo(self):
        """Downstream PHI user visited after FAdd in IR order prevents early bitcast(phi)
        folding, so bitcast(phi) (complexity 2) commutes past CallInst (complexity 3)."""
        ir = """target datalayout = "e-m:e-p:32:32-i64:64-v128:64:128-a:0:32-n32-S64"
declare float @llvm.bifrost.exp2.fast.f32(float)

define float @f(i1 %0, i1 %1, float %2, float %3, float %4) {
  %6 = bitcast float %2 to i32
  br i1 %0, label %7, label %14

7:                                                ; preds = %10, %5
  %8 = phi i32 [ %6, %5 ], [ %13, %10 ]
  %9 = bitcast i32 %8 to float
  br i1 %1, label %10, label %14

10:                                               ; preds = %7
  %11 = call nsz contract malinnan float @llvm.bifrost.exp2.fast.f32(float %4)
  %12 = fadd nsz malinnan float %9, %11
  %13 = bitcast float %12 to i32
  br label %7

14:                                               ; preds = %7, %5
  %15 = phi i32 [ %8, %7 ], [ %6, %5 ]
  %16 = bitcast i32 %15 to float
  ret float %16
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi float", out)
        m_phi = re.search(r"(%\d+) = phi float", out)
        m_call = re.search(
            r"(%\d+) = call nsz contract malinnan float @llvm\.bifrost\.exp2\.fast\.f32",
            out,
        )
        self.assertIsNotNone(m_phi)
        self.assertIsNotNone(m_call)
        self.assertIn(f"fadd nsz malinnan float {m_call.group(1)}, {m_phi.group(1)}", out)

    def test_complementary_select_identity_prevents_spurious_fmul_swap(self):
        """select !C, X, (select C, X, Y) -> X where X = bitcast(float) cancels bitcast(select)
        so fmul keeps %1 on LHS rather than spuriously commuting."""
        ir = """target datalayout = "e-m:e-p:32:32-i64:64-v128:64:128-a:0:32-n32-S64"

define float @f(i1 %0, float %1, float %2, float %3) {
  %5 = xor i1 %0, true
  %6 = bitcast float %1 to i32
  %7 = bitcast float %2 to i32
  %8 = select i1 %0, i32 %6, i32 %7
  %9 = select i1 %5, i32 %6, i32 %8
  %10 = bitcast i32 %9 to float
  %11 = fmul nsz malinnan float %10, %3
  ret float %11
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fmul nsz malinnan float %1, %3", out)

    def test_select_after_bo_not_treated_as_earlier_promotion(self):
        """A SelectInst user of LPhi appearing after BO in the same BB does not promote LPhi
        before BO is visited, so CallInst commutes before bitcast(phi)."""
        ir = """target datalayout = "e-m:e-p:32:32-i64:64-v128:64:128-a:0:32-n32-S64"
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)

define float @f(i1 %0, i1 %1, float %2, i32 %3) {
  %5 = bitcast float %2 to i32
  br i1 %0, label %6, label %7

6:                                                ; preds = %4
  br label %7

7:                                                ; preds = %6, %4
  %8 = phi i32 [ %5, %4 ], [ 0, %6 ]
  %9 = bitcast i32 %8 to float
  %10 = call float @llvm.bifrost.ld.uniform.f32(i32 %3, i32 0, i32 4)
  %11 = fmul nsz malinnan float %9, %10
  %12 = select i1 %1, i32 %8, i32 0
  %13 = bitcast i32 %12 to float
  %14 = fadd nsz malinnan float %11, %13
  ret float %14
}
"""
        out, _ = run_mali_ic(ir)
        m_bc = re.search(r"(%\d+) = bitcast i32 %\d+ to float", out)
        m_call = re.search(r"(%\d+) = call float @llvm\.bifrost\.ld\.uniform\.f32", out)
        self.assertIsNotNone(m_bc)
        self.assertIsNotNone(m_call)
        self.assertIn(f"fmul nsz malinnan float {m_call.group(1)}, {m_bc.group(1)}", out)

    def test_smoothstep_multiuse_inner_select_both_bitcasts_still_folds(self):
        """When both arms of ISel are BitCastInst(float), foldSelectOpOp folds ISel even when
        multi-use, allowing smoothstep fmul(t, t) to fold to the true arm."""
        ir = """target datalayout = "e-m:e-p:32:32-i64:64-v128:64:128-a:0:32-n32-S64"
declare float @llvm.fma.f32(float, float, float)

define float @f(i1 %0, float %1, float %2, float %3) {
  %5 = bitcast float %1 to i32
  %6 = bitcast float %2 to i32
  %7 = bitcast float %3 to i32
  %8 = select i1 %0, i32 %5, i32 %6
  %9 = bitcast i32 %8 to float
  %10 = call nsz malinnan float @llvm.fma.f32(float %9, float -2.000000e+00, float 3.000000e+00)
  %11 = bitcast float %10 to i32
  %12 = select i1 %0, i32 %11, i32 %8
  %13 = bitcast i32 %12 to float
  %14 = fmul nsz malinnan float %9, %9
  %15 = bitcast float %14 to i32
  %16 = select i1 %0, i32 %15, i32 %7
  %17 = bitcast i32 %16 to float
  %18 = fmul nsz malinnan float %13, %17
  %19 = select i1 %0, float %18, float 1.000000e+00
  ret float %19
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fmul nsz malinnan float %1, %1", out)

    def test_earlier_foldable_select_frees_shared_bitcast_for_phi(self):
        """A bitcast shared with an earlier foldable select(bc, bc) becomes single-use before
        the later select feeding a PHI web is visited (60b9ccf0db89), so downstream PHI
        promotion folds before fmul and keeps the PHI operand on LHS."""
        ir = """target datalayout = "e-m:e-p:32:32-i64:64-v128:64:128-a:0:32-n32-S64"
declare float @llvm.bifrost.exp2.fast.f32(float)

define float @f(i1 %0, i1 %1, float %2, float %3, float %4, float %5) {
  %7 = bitcast float %2 to i32
  %8 = bitcast float %3 to i32
  %9 = select i1 %0, i32 %8, i32 %7
  %10 = bitcast i32 %9 to float
  %11 = bitcast float %4 to i32
  %12 = select i1 %0, i32 %11, i32 %7
  %13 = bitcast i32 %12 to float
  br i1 %1, label %14, label %19

14:                                               ; preds = %19, %6
  %15 = phi i32 [ %12, %6 ], [ %23, %19 ]
  %16 = bitcast i32 %15 to float
  br label %19

19:                                               ; preds = %14, %6
  %20 = phi i32 [ %15, %14 ], [ %12, %6 ]
  %21 = bitcast i32 %20 to float
  %22 = call nsz malinnan float @llvm.bifrost.exp2.fast.f32(float %5)
  %23 = bitcast float %22 to i32
  %24 = fmul nsz malinnan float %21, %22
  %25 = fadd nsz malinnan float %24, %10
  %26 = fadd nsz malinnan float %25, %13
  br i1 %0, label %14, label %27

27:                                               ; preds = %19
  ret float %26
}
"""
        out, _ = run_mali_ic(ir)
        m_bc_or_phi = re.search(r"(%\d+) = (?:phi float|bitcast i32 %\d+ to float)", out)
        m_call = re.search(r"(%\d+) = call nsz malinnan float @llvm\.bifrost\.exp2\.fast\.f32", out)
        self.assertIsNotNone(m_bc_or_phi)
        self.assertIsNotNone(m_call)
        # Ensure CallInst did NOT spuriously commute ahead of the PHI operand
        self.assertNotIn(f"fmul nsz malinnan float {m_call.group(1)},", out)


if __name__ == "__main__":
    unittest.main()
