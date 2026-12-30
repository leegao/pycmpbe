"""Unit tests for Checkpoint v257 MaliIC parity fixes (Batch 14)."""

import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV257Fixes(unittest.TestCase):
    def test_multi_use_bitcast_select_const_not_pushed_to_float(self):
        """08fcf1b5ebe1: Do not push bitcast i32->float into `select C, ConstInt, %var`
        when %var is a multi-use `bitcast float->i32` (keeps oracle's i32 select)."""
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = bitcast float %1 to i32
  %4 = select i1 %2, i32 -1082130432, i32 %3
  %5 = bitcast i32 %4 to float
  %6 = xor i32 %3, -2147483648
  %7 = bitcast i32 %6 to float
  %8 = fadd nsz malinnan float %5, %7
  call void @llvm.bifrost.st.uniform.f32(float %8)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %", out)
        self.assertIn("i32 -1082130432", out)

    def test_fold_select_value_equiv_binop_requires_single_use(self):
        """8ff30d717eb5: Multi-use BinOp(select C, ...) must not fold the inner
        select even when all uses feed the same arm of outer selects on C."""
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %5 = select i1 %4, float 1.000000e+00, float %2
  %6 = fmul nsz malinnan float %3, %5
  %7 = select i1 %4, float %1, float %6
  %8 = select i1 %4, float 0.000000e+00, float %6
  %9 = fadd nsz malinnan float %7, %8
  call void @llvm.bifrost.st.uniform.f32(float %9)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        # Inner select on 1.0 should be preserved when %6 has two select uses.
        self.assertIn("select i1 %", out)
        self.assertIn("float 1.000000e+00", out)

    def test_fminoge_dual_minnum_args_vs_single_arg(self):
        """afecf2d5904a vs 836e29c7efdc: Emit fcmp oge + select when both args of
        @llvm.minnum.f32 are xor(olt)-selects, but keep olt/ogt when only one is."""
        ir_dual = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 12, i32 4)
  %5 = bitcast float %1 to i32
  %6 = fcmp nsz contract malinnan olt float %1, %2
  %7 = select i1 %6, float %2, float 0.000000e+00
  %8 = bitcast float %7 to i32
  %9 = xor i1 %6, true
  %10 = select i1 %9, i32 %5, i32 %8
  %11 = bitcast i32 %10 to float
  %12 = fcmp nsz contract malinnan olt float %3, %11
  %13 = xor i1 %12, true
  %14 = bitcast float %3 to i32
  %15 = select i1 %12, i32 %14, i32 %4
  %16 = select i1 %13, i32 %10, i32 %15
  %17 = bitcast i32 %16 to float
  %18 = bitcast float %2 to i32
  %19 = select i1 %9, i32 %18, i32 %5
  %20 = bitcast i32 %19 to float
  %21 = call float @llvm.minnum.f32(float %17, float %20)
  %22 = fneg nsz contract malinnan float %20
  %23 = fadd nsz malinnan float %17, %22
  %24 = select i1 %13, i32 %14, i32 %10
  %25 = bitcast i32 %24 to float
  %26 = select i1 %12, float 2.000000e+00, float 3.000000e+00
  %27 = fadd nsz malinnan float %21, %23
  %28 = fadd nsz malinnan float %27, %25
  %29 = fadd nsz malinnan float %28, %26
  call void @llvm.bifrost.st.uniform.f32(float %29)
  ret void
}
"""
        out_dual, _ = run_mali_ic(ir_dual)
        self.assertEqual(out_dual.count(" oge float "), 2)

        ir_single = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 12, i32 4)
  %5 = bitcast float %1 to i32
  %6 = fcmp nsz contract malinnan olt float %1, %2
  %7 = xor i1 %6, true
  %8 = bitcast float %2 to i32
  %9 = select i1 %6, i32 %8, i32 %4
  %10 = select i1 %7, i32 %5, i32 %9
  %11 = bitcast i32 %10 to float
  %12 = fcmp nsz contract malinnan olt float %3, %11
  %13 = xor i1 %12, true
  %14 = select i1 %12, float %3, float 0.000000e+00
  %15 = bitcast float %14 to i32
  %16 = select i1 %13, i32 %10, i32 %15
  %17 = bitcast i32 %16 to float
  %18 = select i1 %7, i32 %8, i32 %5
  %19 = bitcast i32 %18 to float
  %20 = call float @llvm.minnum.f32(float %17, float %19)
  %21 = fneg nsz contract malinnan float %19
  %22 = fadd nsz malinnan float %17, %21
  %23 = select i1 %12, float 2.000000e+00, float 3.000000e+00
  %24 = fadd nsz malinnan float %20, %22
  %25 = fadd nsz malinnan float %24, %23
  call void @llvm.bifrost.st.uniform.f32(float %25)
  ret void
}
"""
        out_single, _ = run_mali_ic(ir_single)
        self.assertEqual(out_single.count(" oge float "), 0)


if __name__ == "__main__":
    unittest.main()
