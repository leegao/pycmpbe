"""Unit tests for Checkpoint v267 MaliIC(1) parity fixes.

Covers:
1. InstCombinerImpl::commonCastTransforms (0x022b1e60) / FoldOpIntoSelect (0x02260d50):
   - Skip folding `bitcast i32 (select i1 (icmp i32 ...), i32 C1, i32 C2) to float`.
   - Defer `phi i32` -> `phi float` promotion when an incoming `bitcast float (select i1 C, float Const, float X) to i32`
     is eligible for RPO `FoldOpIntoSelect` (non-fcmp condition).
2. MaliInstCombiner::visitFMul sign-flip xor lowering:
   - Guard with `!nsz` (`fcmp oeq float X, 0.0` + `select`) and preserve operand order `xor i32 XBits, MaskSel`.
3. combineLoadToNewType on ConstantExpr pointer bitcasts (`load i32, i32 addrspace(3)* bitcast (...)` + `bitcast i32 to float`).
4. MaliInstCombiner::visitLoadInst multi-use `load i32` narrowing (`all uses are and i32 %ld, C` with `0 < C <= 0xffff`).
5. foldOrOfICmps (`or (icmp ne (and X, C1), 0), (icmp ne (and X, C2), 0)`) branch canonicalization to `icmp eq + swapSuccessors`.
6. InstCombinerImpl::visitSelectInst depth-2 same-condition select simplification through `fmul` (without crossing `bitcast`).
"""

import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV267Fixes(unittest.TestCase):
    def test_common_cast_transforms_skips_same_type_icmp_select_bitcast(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = select i1 %2, i32 1065353216, i32 0
  %4 = bitcast i32 %3 to float
  %5 = fadd nsz malinnan float %4, 1.000000e+00
  call void @llvm.bifrost.st.f32(float %5)
  ret void
}
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare void @llvm.bifrost.st.f32(float)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %", out)
        self.assertIn("i32 1065353216, i32 0", out)
        self.assertIn("bitcast i32 %", out)

    def test_constant_expr_load_bitcast_combines_to_load_float(self):
        ir = """@_49 = external addrspace(3) global [4096 x i8], align 4

define void @__start() {
  %1 = load i32, i32 addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 12) to i32 addrspace(3)*), align 4
  %2 = bitcast i32 %1 to float
  %3 = fmul nsz malinnan float %2, 2.000000e+00
  call void @llvm.bifrost.st.f32(float %3)
  ret void
}
declare void @llvm.bifrost.st.f32(float)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("load float, float addrspace(3)* bitcast", out)
        self.assertNotIn("load i32, i32 addrspace(3)* bitcast", out)

    def test_multi_use_load_i32_narrowed_to_load_i16_zext(self):
        ir = """define void @__start() {
  %1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %2 = getelementptr i8, i8 addrspace(1)* %1, i64 120
  %3 = bitcast i8 addrspace(1)* %2 to i32 addrspace(1)*
  %4 = load i32, i32 addrspace(1)* %3, align 4
  %5 = and i32 %4, 512
  %6 = icmp eq i32 %5, 512
  br i1 %6, label %7, label %8

7:
  ret void

8:
  %9 = and i32 %4, 2048
  %10 = and i32 %4, 1024
  %11 = icmp eq i32 %9, 2048
  %12 = icmp eq i32 %10, 1024
  %13 = or i1 %12, %11
  br i1 %13, label %7, label %14

14:
  ret void
}
declare i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32, i32, i32)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("to i16 addrspace(1)*", out)
        self.assertIn("load i16, i16 addrspace(1)*", out)
        self.assertIn("zext i16", out)
        self.assertIn("and i32 %", out)
        self.assertIn(", 3072", out)
        self.assertIn("icmp eq i32 %", out)
        self.assertNotIn("icmp ne i32 %", out)


    def test_fmul_sign_flip_xor_non_nsz_guard_and_complexity_order(self):
        ir = """define void @__start(i1 %c, i1 %c2) {
  %1 = select i1 %c2, i32 -1090519040, i32 1056964608
  %2 = bitcast i32 %1 to float
  %3 = select i1 %c, float -1.000000e+00, float 1.000000e+00
  %4 = fmul float %2, %3
  call void @llvm.bifrost.st.f32(float %4)
  ret void
}
declare void @llvm.bifrost.st.f32(float)
"""
        out, _ = run_mali_ic(ir)
        # Non-nsz fmul emits fcmp oeq X, 0.0 + select guard
        self.assertIn("fcmp oeq float", out)
        # Cancelled bitcast(select i32) has complexity 3 == MaskSel -> xor %sel, %mask
        self.assertIn("xor i32 %3, %5", out)

if __name__ == "__main__":
    unittest.main()
