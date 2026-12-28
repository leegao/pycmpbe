"""Regression tests for Checkpoint v242 fixes.

Covers:
1. C++ PYLLVM_NEWPM_MALI_IC `fold_fptrunc_fpext_into_select`:
   Do not fold `fpext half (select i1 C, half K1, half K2) to float` when the
   `fpext` has multiple uses (dd6b215a MaliIC:2), while preserving folding for
   single-use `fpext` (d2557752, df118580).
2. C++ `fold_select_value_equiv_binop` & `_fold_dom_branch_selects`:
   Do not rewrite a multi-use inner `select` operand inside `fadd` when the
   outer select is eliminated under a dominating branch (d0625ed6 MaliIC:1).
3. `isel.py` `_export_value_if_needed`:
   Rebind a non-adjacent same-BB producer's def to a later cross-BB `bitcast`
   export vreg and alias the original export via BB-exit `COPY` (292274af,
   50e2e4d5, 6e94d979).
4. `isel.py` `or i1` selection:
   Fold single-use `fcmp` with `icmp` into `FCMP_OR_f32` (1f70a736), while
   keeping `FCMP_f32` + `ICMP_OR_u32` when `fcmp` has multiple uses (1c85dc52).
5. `ValhallSmallConstantPropagation`:
   Fold Valhall FAU inline constants (e.g. `1065353216` = 1.0f, `0`) into
   `CSEL_v2u16` operands (292274af, 50e2e4d5).
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.mir_passes.isel import ValhallDAGToDAGISel, parse_llvm_function
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_valhall_small_constant_propagation
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def run_valhall_isel(ir: str) -> str:
    return ValhallDAGToDAGISel(parse_llvm_function(ir)).lower().format()


class TestV242Fixes(unittest.TestCase):
    def test_mali_ic_multi_use_fpext_of_two_const_half_select_not_folded(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz malinnan ogt float %1, 0.000000e+00
  %3 = select i1 %2, half 0xHBC00, half 0xH0000
  %4 = fpext half %3 to float
  %5 = select i1 %2, float %4, float %1
  %6 = select i1 %2, float %1, float %4
  %7 = fadd nsz malinnan float %5, %6
  call void @llvm.bifrost.st.var.f32(float %7, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertIn("fpext half", out)

    def test_mali_ic_dom_branch_select_preserves_multi_use_inner_select(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %3 = select i1 %2, float %1, float 0.000000e+00
  %4 = call nsz contract malinnan float @llvm.bifrost.log2.fast.f32(float %3)
  %5 = select i1 %2, float %4, float 0.000000e+00
  %6 = fadd nsz malinnan float %5, -1.000000e+00
  %7 = select i1 %2, float %6, float 0.000000e+00
  br i1 %2, label %10, label %8

8:                                                ; preds = %0
  %9 = call float @llvm.maxnum.f32(float %5, float 0.000000e+00)
  br label %12

10:                                               ; preds = %0
  %11 = fmul float %7, 2.560000e+02
  br label %12

12:                                               ; preds = %10, %8
  %13 = phi float [ %9, %8 ], [ %11, %10 ]
  call void @llvm.bifrost.st.var.f32(float %13, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        lines = [l.strip() for l in out.splitlines()]
        log2_reg = next(l.split(" = ")[0] for l in lines if "log2.fast" in l)
        sel_reg = next(
            l.split(" = ")[0]
            for l in lines
            if "select i1" in l and f"float {log2_reg}, float 0.000000e+00" in l
        )
        fadd_line = next(l for l in lines if "fadd nsz malinnan float" in l and "-1.000000e+00" in l)
        self.assertIn(f"float {sel_reg}, -1.000000e+00", fadd_line)

    def test_isel_non_adjacent_bitcast_reexport_binds_producer_to_later_export(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fmul nsz malinnan float %1, %2
  %4 = fmul nsz malinnan float %2, %2
  %5 = bitcast float %4 to i32
  %6 = bitcast float %3 to i32
  br label %7

7:                                                ; preds = %0
  %8 = phi float [ %3, %0 ]
  %9 = phi i32 [ %5, %0 ]
  %10 = phi i32 [ %6, %0 ]
  %11 = bitcast i32 %10 to float
  %12 = fadd nsz malinnan float %8, %11
  %13 = bitcast i32 %9 to float
  %14 = fadd nsz malinnan float %12, %13
  %20 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %21 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %20, i32 0, i32 10, i32 3)
  %22 = extractelement <3 x i32> %21, i64 0
  %23 = extractelement <3 x i32> %21, i64 1
  %24 = insertelement <2 x i32> undef, i32 %22, i64 0
  %25 = insertelement <2 x i32> %24, i32 %23, i64 1
  %26 = bitcast <2 x i32> %25 to i64
  %27 = extractelement <3 x i32> %21, i64 2
  %28 = fptrunc float %14 to half
  call void @llvm.bifrost.st.cvt.f16.p9f16(half %28, half addrspace(9)* %26, i32 %27)
  ret void
}
"""
        mir = run_valhall_isel(ir)
        bb0 = mir.split("\nbb.1")[0]
        copy_lines = [l.strip() for l in bb0.splitlines() if "= COPY %" in l]
        self.assertTrue(len(copy_lines) >= 1, f"Expected BB-exit COPY in bb.0:\n{bb0}")
        found_rebind = any(
            int(cl.split(":")[0].lstrip("%")) < int(cl.split("COPY %")[1].split(":")[0])
            for cl in copy_lines
        )
        self.assertTrue(found_rebind, f"Expected earlier export = COPY later export in:\n{bb0}")

    def test_isel_or_icmp_fcmp_selects_fcmp_or_when_single_use_and_icmp_or_when_multi_use(self):
        ir_single = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = icmp ne i32 %2, 0
  %4 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %5 = or i1 %3, %4
  %6 = select i1 %5, float %1, float 0.000000e+00
  %20 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %21 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %20, i32 0, i32 10, i32 3)
  %22 = extractelement <3 x i32> %21, i64 0
  %23 = extractelement <3 x i32> %21, i64 1
  %24 = insertelement <2 x i32> undef, i32 %22, i64 0
  %25 = insertelement <2 x i32> %24, i32 %23, i64 1
  %26 = bitcast <2 x i32> %25 to i64
  %27 = extractelement <3 x i32> %21, i64 2
  %28 = fptrunc float %6 to half
  call void @llvm.bifrost.st.cvt.f16.p9f16(half %28, half addrspace(9)* %26, i32 %27)
  ret void
}
"""
        mir_single = run_valhall_isel(ir_single)
        self.assertIn("FCMP_OR_f32", mir_single)
        self.assertNotIn("ICMP_OR_u32", mir_single)

        ir_multi = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00
  %5 = icmp ne i32 %2, 0
  %6 = or i1 %4, %5
  %7 = icmp ne i32 %3, 0
  %8 = or i1 %4, %7
  %9 = select i1 %6, float %1, float 0.000000e+00
  %10 = select i1 %8, float %9, float 1.000000e+00
  %20 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %21 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %20, i32 0, i32 10, i32 3)
  %22 = extractelement <3 x i32> %21, i64 0
  %23 = extractelement <3 x i32> %21, i64 1
  %24 = insertelement <2 x i32> undef, i32 %22, i64 0
  %25 = insertelement <2 x i32> %24, i32 %23, i64 1
  %26 = bitcast <2 x i32> %25 to i64
  %27 = extractelement <3 x i32> %21, i64 2
  %28 = fptrunc float %10 to half
  call void @llvm.bifrost.st.cvt.f16.p9f16(half %28, half addrspace(9)* %26, i32 %27)
  ret void
}
"""
        mir_multi = run_valhall_isel(ir_multi)
        self.assertIn("ICMP_OR_u32", mir_multi)
        self.assertNotIn("FCMP_OR_f32", mir_multi)

    def test_small_constant_propagation_folds_fau_const_into_csel_v2u16(self):
        mir = """# Machine code for function __start: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = LD_PKA_i32 0, 0, 0, 0, 0
  %1:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %2:gpregs = CSEL_v2u16 %0:gpregs, 0, 0, 0, %0:gpregs, 0, %1:gpregs, 0, 235521
  ST_CVT_f32 %2:gpregs, 0, %0:gpregs, 0, 0
  RET_LOCAL 0

# End machine code for function __start.
"""
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("CSEL_v2u16 %0:gpregs, 0, 0, 0, %0:gpregs, 0, 1065353216, 0, 235521", out)
        self.assertNotIn("MOV_IMM_i32 1065353216", out)


if __name__ == "__main__":
    unittest.main()
