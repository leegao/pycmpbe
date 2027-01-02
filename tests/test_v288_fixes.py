"""Unit tests for Checkpoint v288 fixes:
1. Mali::ValhallPromotePrecision (libGLES_mali.so 0x01f967b0) C++ reimplementation
   and unhooked placement before MaliIC(2) in pipeline.py.
2. Phase 4B C++ pyllvm MaliIC ports in mali_ic_native.cpp:
   - shrink_demanded_and_masks (ShrinkDemandedConstant 0x22931d0)
   - fold_sub_and_neg_mul (visitSub/visitMul/visitAdd negation & sub-of-sub folds)
   - fold_phi_arg_const_binop (foldPHIArgBinOpIntoPHI)
   - canonicalize_phi_incoming_order (visitPHINode 0x231b7f0)
   - getOrEnforceKnownAlignment (alloca scalar alignment without addrspace(3) over-promotion)
"""
import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestValhallPromotePrecisionV288(unittest.TestCase):
    def test_select_fcmp_float_and_phi_fpext_promoted(self):
        """Matches 528676637583: select(fcmp float, half, half) -> phi half -> fpext -> fneg."""
        ir = """\
define float @__start(float %0, i1 %1) {
  br i1 %1, label %3, label %6

3:                                                ; preds = %2
  %4 = fcmp ogt float %0, 0.000000e+00
  %5 = select i1 %4, half 0xH3C00, half 0xH0000
  br label %7

6:                                                ; preds = %2
  br label %7

7:                                                ; preds = %6, %3
  %8 = phi half [ %5, %3 ], [ 0xH3C00, %6 ]
  %9 = fpext half %8 to float
  %10 = fneg float %9
  ret float %10
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION)
        self.assertTrue(changed)
        self.assertIn("select i1 %4, float 1.000000e+00, float 0.000000e+00", out)
        self.assertIn("phi float [ %5, %3 ], [ 1.000000e+00, %6 ]", out)
        self.assertNotIn("fpext half", out)
        self.assertNotIn("fptrunc float", out)

    def test_phi_all_users_insertelement_not_promoted(self):
        """allUsersAreInsertElementInst prevents promoting a half PHI feeding insertelement."""
        ir = """\
define <2 x half> @__start(half %0, half %1, i1 %2) {
  br i1 %2, label %4, label %5

4:                                                ; preds = %3
  br label %6

5:                                                ; preds = %3
  br label %6

6:                                                ; preds = %5, %4
  %7 = phi half [ %0, %4 ], [ %1, %5 ]
  %8 = insertelement <2 x half> undef, half %7, i32 0
  ret <2 x half> %8
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION)
        self.assertIn("phi half [ %0, %4 ], [ %1, %5 ]", out)
        self.assertNotIn("phi float", out)

    def test_fpext_free_fadd_user_not_promoted(self):
        """ValhallTTIImpl::hasWideningInputModifier makes fpext free for fadd."""
        ir = """\
define float @__start(half %0, half %1, float %2) {
  %4 = fadd half %0, %1
  %5 = fpext half %4 to float
  %6 = fadd float %5, %2
  ret float %6
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION)
        self.assertIn("fadd half %0, %1", out)
        self.assertIn("fpext half %4 to float", out)


class TestPhase4BMaliICNativePortsV288(unittest.TestCase):
    def test_shrink_demanded_and_masks(self):
        ir = """\
define i32 @__start(i16 %0) {
  %2 = zext i16 %0 to i32
  %3 = and i32 %2, -2
  ret i32 %3
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("and i32 %2, 65534", out)

    def test_fold_sub_and_neg_mul(self):
        ir = """\
define i32 @__start(i32 %0, i32 %1, i32 %2) {
  %4 = sub i32 0, %1
  %5 = mul i32 %0, %4
  %6 = sub i32 10, %5
  %7 = sub i32 %6, %2
  ret i32 %7
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("mul i32 %0, %1", out)
        self.assertIn("sub i32 0,", out)
        self.assertIn("add i32", out)
        self.assertIn("sub i32 10,", out)

    def test_fold_phi_arg_const_binop(self):
        ir = """\
define float @__start(float %0, float %1, i1 %2) {
  br i1 %2, label %4, label %6

4:                                                ; preds = %3
  %5 = fmul nsz float %0, 2.000000e+00
  br label %8

6:                                                ; preds = %3
  %7 = fmul nsz float %1, 2.000000e+00
  br label %8

8:                                                ; preds = %6, %4
  %9 = phi float [ %5, %4 ], [ %7, %6 ]
  ret float %9
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("phi float [ %0, %4 ], [ %1, %5 ]", out)
        self.assertIn("fmul nsz float %7, 2.000000e+00", out)

    def test_canonicalize_phi_incoming_order(self):
        ir = """\
define float @__start(float %0, float %1, i1 %2) {
  br i1 %2, label %4, label %5

4:                                                ; preds = %3
  br label %6

5:                                                ; preds = %3
  br label %6

6:                                                ; preds = %5, %4
  %7 = phi float [ %0, %4 ], [ %1, %5 ]
  %8 = phi float [ %1, %5 ], [ %0, %4 ]
  %9 = fadd float %7, %8
  ret float %9
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("%7 = phi float [ %0, %4 ], [ %1, %5 ]", out)
        self.assertIn("%8 = phi float [ %0, %4 ], [ %1, %5 ]", out)

    def test_alloca_alignment_enforced_but_not_addrspace3_global(self):
        ir = """\
@_shared = internal addrspace(3) global [64 x i8] undef, align 16

define float @__start(float %0) {
  %2 = alloca [16 x i8], align 16
  %3 = bitcast [16 x i8]* %2 to float*
  store float %0, float* %3, align 4
  %4 = load float, float* %3, align 4
  %5 = bitcast [64 x i8] addrspace(3)* @_shared to float addrspace(3)*
  store float %4, float addrspace(3)* %5, align 4
  ret float %4
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("store float %0, float* %3, align 16", out)
        self.assertIn("load float, float* %3, align 16", out)
        self.assertIn("[64 x i8] addrspace(3)* @_shared to float addrspace(3)*), align 4", out)


if __name__ == "__main__":
    unittest.main()
