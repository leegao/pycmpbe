"""Unit tests for Checkpoint v282 fixes (MaliIC(1) dominating-branch select-equivalence parity)."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV282MaliICDomBranchSelectEquiv(unittest.TestCase):
    """Verify MaliIC(1) dominating-branch select-value-equivalence parity (4ad31901, d0625ed6)."""

    def test_outer_used_directly_in_succ_keeps_multiuse_inner_select(self):
        """When Outer = select C, BO, D is used directly in the single-pred successor
        (no same-block BitCastInst user), LLVM 15 TryToSinkInstruction sinks Outer before
        foldSelectValueEquivalence runs, so BO keeps its multi-use inner select operand."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %4 = select i1 %3, float %1, float 0.000000e+00
  %5 = fadd nsz malinnan float %4, -1.000000e+00
  %6 = select i1 %3, float %5, float 0.000000e+00
  br i1 %3, label %7, label %10

7:                                                ; preds = %0
  %8 = fmul nsz malinnan float %6, %4
  %9 = fadd nsz malinnan float %8, %2
  br label %10

10:                                               ; preds = %7, %0
  %11 = phi float [ %9, %7 ], [ %2, %0 ]
  call void @llvm.bifrost.st.cvt.f32.p1f32(float %11, float addrspace(1)* null, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # Outer (%6) is folded to %5 (fadd), which sinks into the successor,
        # while %5 retains the multi-use inner select rather than substituting %1 directly.
        self.assertIn("select i1 %3, float %1, float 0.000000e+00", out)
        self.assertNotIn("fadd nsz malinnan float %1, -1.000000e+00", out)

    def test_outer_with_same_block_bitcast_folds_inner_select_in_binop(self):
        """When Outer has a same-block BitCastInst user back to BO's type,
        TryToSinkInstruction cannot sink Outer, so foldSelectValueEquivalence runs
        and replaces the inner select inside BO with its chosen arm."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %4 = select i1 %3, float %1, float 0.000000e+00
  %5 = fadd nsz malinnan float %4, -1.000000e+00
  %6 = bitcast float %5 to i32
  %7 = select i1 %3, i32 %6, i32 0
  %8 = bitcast i32 %7 to float
  %9 = fmul nsz malinnan float %8, %4
  %10 = fadd nsz malinnan float %9, %2
  call void @llvm.bifrost.st.cvt.f32.p1f32(float %10, float addrspace(1)* null, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # BO (%5) should fold inner select %4 -> %1.
        self.assertIn("fadd nsz malinnan float %1, -1.000000e+00", out)

    def test_other_arm_bitcast_of_inner_does_not_prematurely_push_bitcast(self):
        """When Outer = select C, (bitcast BO(Inner)), (bitcast Inner) has a same-block
        bitcast back to float, fold_select_value_equiv_binop in PRE must not fold Inner
        inside BO before bitcast(select) collapses Outer (8a59cf49, ac60bcce)."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = select i1 %2, float %1, float 0.000000e+00
  %4 = bitcast float %3 to i32
  %5 = fmul nsz malinnan float %3, 5.000000e+00
  %6 = bitcast float %5 to i32
  %7 = select i1 %2, i32 %6, i32 %4
  %8 = bitcast i32 %7 to float
  %9 = select i1 %2, float %8, float 0.000000e+00
  call void @llvm.bifrost.st.cvt.f32.p1f32(float %9, float addrspace(1)* null, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # Clean collapse to float without stray `bitcast float ... to i32` / `select i32`.
        self.assertNotIn("select i1 %2, i32", out)
        self.assertIn("fmul nsz malinnan float %1, 5.000000e+00", out)


if __name__ == "__main__":
    unittest.main()
