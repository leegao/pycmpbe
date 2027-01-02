"""Unit tests for Checkpoint v289 Phase 4B Batch 2 & Batch 3 C++ MaliIC ports."""
import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC, PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def _run_native(ir: str) -> tuple[str, bool]:
    return run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)


class TestPhase4BMaliICNativePortsV289(unittest.TestCase):
    def test_pow2_mul_to_shl_and_add_and_nsw(self):
        ir = """define i32 @__start(i32 %0) {
  %2 = and i32 %0, 255
  %3 = mul i32 %2, 16
  %4 = add i32 %2, 3
  %5 = add i32 %3, %4
  ret i32 %5
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("shl nuw nsw i32 %2, 4", out)
        self.assertIn("add nuw nsw i32 %2, 3", out)
        self.assertNotIn("mul i32", out)

    def test_lshr_of_shl_nuw_and_nested_zext(self):
        ir = """define i64 @__start(i32 %0, i8 %1) {
  %3 = shl nuw nsw i32 %0, 6
  %4 = lshr i32 %3, 2
  %5 = add i32 %4, 5
  %6 = lshr i32 %5, 4
  %7 = zext i8 %1 to i16
  %8 = zext i16 %7 to i64
  %9 = zext i32 %6 to i64
  %10 = add i64 %8, %9
  ret i64 %10
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("zext i8 %1 to i64", out)
        self.assertNotIn("zext i16", out)
        self.assertNotIn("lshr i32", out)

    def test_combine_load_to_new_type_and_addrspace3_gep_i64(self):
        ir = """@_buf = external addrspace(3) global [64 x i8]

define float @__start(i8 addrspace(1)* %0) {
  %2 = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
  %3 = load i32, i32 addrspace(1)* %2, align 4
  %4 = bitcast i32 %3 to float
  %5 = load float, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([64 x i8], [64 x i8] addrspace(3)* @_buf, i32 0, i64 8) to float addrspace(3)*), align 4
  %6 = fadd float %4, %5
  ret float %6
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("load float, float addrspace(1)*", out)
        self.assertIn("i64 0, i64 8", out)
        self.assertNotIn("i32 0, i64 8", out)

    def test_fneg_fadd_fsub_and_select_bool_to_zext(self):
        ir = """define i32 @__start(float %0, float %1) {
  %3 = fneg nsz float %1
  %4 = fadd nsz float %0, %3
  %5 = fcmp olt float %4, 0.000000e+00
  %6 = select i1 %5, i32 0, i32 1
  ret i32 %6
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("fsub nsz float %0, %1", out)
        self.assertIn("fcmp uge float", out)
        self.assertIn("zext i1", out)
        self.assertNotIn("select i1", out)

    def test_funnel_shift_rotate_and_not_and_reassoc(self):
        ir = """define i32 @__start(i32 %0, i32 %1) {
  %3 = shl i32 %0, 7
  %4 = lshr i32 %0, 25
  %5 = or i32 %3, %4
  %6 = xor i32 %1, -1
  %7 = and i32 %6, 255
  %8 = add i32 %5, %7
  ret i32 %8
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("@llvm.fshl.i32(i32 %0, i32 %0, i32 7)", out)
        self.assertIn("and i32 %1, 255", out)
        self.assertIn("xor i32", out)

    def test_not_and_skips_i1(self):
        ir = """define i1 @__start(i1 %0, i1 %1) {
  %3 = xor i1 %0, true
  %4 = and i1 %3, %1
  ret i1 %4
}
"""
        out, _ = _run_native(ir)
        self.assertIn("xor i1 %0, true", out)
        self.assertIn("and i1", out)

    def test_narrow_load_i32_to_i16_single_use_adjacent_and(self):
        ir = """define i32 @__start(i8 addrspace(1)* %0) {
  %2 = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
  %3 = load i32, i32 addrspace(1)* %2, align 4
  %4 = and i32 %3, 255
  ret i32 %4
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("load i16, i16 addrspace(1)*", out)
        self.assertIn("align 2", out)
        self.assertIn("and i16", out)
        self.assertIn("zext i16", out)

    def test_move_add_after_minmax_and_fold_op_into_select(self):
        ir = """define i32 @__start(i32 %0, i1 %1) {
  %3 = add nsw i32 %0, 4
  %4 = icmp sgt i32 %3, 10
  %5 = select i1 %4, i32 %3, i32 10
  %6 = select i1 %1, i32 %0, i32 5
  %7 = add i32 %6, 3
  %8 = add i32 %5, %7
  ret i32 %8
}
"""
        out, changed = _run_native(ir)
        self.assertTrue(changed)
        self.assertIn("icmp sgt i32 %0, 6", out)
        self.assertIn("select i1 %1, i32", out)
        self.assertIn(", i32 8", out)


if __name__ == "__main__":
    unittest.main()
