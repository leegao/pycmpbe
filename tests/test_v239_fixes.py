"""Unit tests for Checkpoint v239 fixes:
1. GVNPass (libpyllvm15.so):
   - Preserve real `!alias.scope` / `!noalias` metadata definitions (with
     `!__pyllvm_id_<N>` anchor remapping) so LLVM 15 `ScopedNoAliasAA` works.
   - Register `MaliAddrSpaceAA` so hardware-disjoint Mali Valhall address spaces
     (e.g., `addrspace(1)` global vs `addrspace(3)` workgroup shared) return
     `NoAlias` even when `!alias.scope` metadata is absent (`d7d2b692`).
2. MaliPRE (`run_mali_pre`):
   - Do not hoist `add i32 %phi, C` from a conditional block inside a loop by
     splitting the loop backedge (`4a7ab81b`).
3. MaliOptimizeNode (`run_mali_optimize_node`):
   - Fold `call float @llvm.bifrost.{ui,si}tofp.te.f32.i32(i32 ({z,s}ext i16 %x to i32))`
     into `{ui,si}tofp i16 %x to float` (`162b2621`, `36ad5b22`).
4. MaliIC (`libpyllvm15.so` `PYLLVM_NEWPM_MALI_IC_PRE` / `PYLLVM_NEWPM_MALI_IC`):
   - `arm_is_bc_or_const`: accept `Constant` arms at depth 0 so `fmul` does not
     falsely swap operands (`d3b3de2c`).
   - `reassociate_const_or`: do not reassociate `or Op0, (or X, C)` when `Op0`
     is already a `BinaryOperator` (`f42c882a`).
   - `fold_fptrunc_fpext_into_select`: fold 2-constant `half` selects into
     `float` selects (`d2557752`, `df118580`).
   - `fold_branch_demorgan_pre`: De Morgan on `and (xor %phi, true), (fcmp ...)`
     feeding a branch preserves operand order (`d18fb1bc`, `ddc42611`).
   - `fold_xor_select_into_phi`: skip inverting `phi i1` when `xor %phi, true`
     feeds solely a `select` condition (`d78314fe`).
   - `canonicalizeSelectOfICmp`: canonicalize single-use `icmp ugt/ne X, 0`
     feeding `select C, Y` to `icmp eq X, 0` + swapped arms (`d1c1ab8d`, `df40b355`).
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_mali_pre
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_GVN,
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_PRE,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV239Fixes(unittest.TestCase):
    def test_gvn_forwards_addrspace3_across_addrspace1_store_via_mali_aa(self) -> None:
        # No !alias.scope metadata: MaliAddrSpaceAA alone must prove addrspace(1)
        # store does not alias addrspace(3) load.
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  store i32 %1, i32 addrspace(3)* bitcast (i8 addrspace(3)* "
            "getelementptr inbounds ([64 x i8], [64 x i8] addrspace(3)* @_53, i32 0, i64 4) "
            "to i32 addrspace(3)*), align 4\n"
            "  store i32 42, i32 addrspace(1)* null, align 4\n"
            "  %2 = load i32, i32 addrspace(3)* bitcast (i8 addrspace(3)* "
            "getelementptr inbounds ([64 x i8], [64 x i8] addrspace(3)* @_53, i32 0, i64 4) "
            "to i32 addrspace(3)*), align 4\n"
            "  %3 = add i32 %2, 1\n"
            "  store i32 %3, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_GVN)
        self.assertTrue(changed)
        self.assertNotIn("load i32, i32 addrspace(3)*", out)

    def test_gvn_preserves_alias_scope_metadata_ids(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  store i32 %1, i32 addrspace(3)* null, align 4, !alias.scope !10, !noalias !12\n"
            "  store i32 7, i32 addrspace(1)* null, align 4, !alias.scope !12, !noalias !10\n"
            "  %2 = load i32, i32 addrspace(3)* null, align 4, !alias.scope !10, !noalias !12\n"
            "  %3 = add i32 %2, 1\n"
            "  store i32 %3, i32 addrspace(1)* null, align 4, !alias.scope !12, !noalias !10\n"
            "  ret void\n"
            "}\n"
            "!10 = !{!11}\n"
            "!11 = distinct !{!11, !13}\n"
            "!12 = !{!14}\n"
            "!13 = distinct !{!13}\n"
            "!14 = distinct !{!14, !13}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_GVN)
        self.assertTrue(changed)
        self.assertNotIn("load i32, i32 addrspace(3)*", out)
        self.assertIn("!alias.scope !10", out)
        self.assertIn("!noalias !12", out)

    def test_mali_pre_does_not_split_loop_backedge_for_conditional_add(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)\n"
            "  br label %10\n"
            "10:                                               ; preds = %0, %30\n"
            "  %11 = phi i32 [ 0, %0 ], [ %31, %30 ]\n"
            "  br i1 %1, label %20, label %30\n"
            "20:                                               ; preds = %10\n"
            "  %21 = add i32 %11, -1\n"
            "  br label %30\n"
            "30:                                               ; preds = %10, %20\n"
            "  %31 = phi i32 [ %11, %10 ], [ %21, %20 ]\n"
            "  %32 = icmp slt i32 %31, 10\n"
            "  br i1 %32, label %10, label %40\n"
            "40:                                               ; preds = %30\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_pre(ir)
        self.assertFalse(changed)
        self.assertIn("add i32 %11, -1", out)

    def test_mali_optimize_node_folds_zext_sext_i16_to_float(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = trunc i32 %1 to i16\n"
            "  %3 = zext i16 %2 to i32\n"
            "  %4 = call float @llvm.bifrost.uitofp.te.f32.i32(i32 %3)\n"
            "  %5 = sext i16 %2 to i32\n"
            "  %6 = call float @llvm.bifrost.sitofp.te.f32.i32(i32 %5)\n"
            "  %7 = fadd float %4, %6\n"
            "  store float %7, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_optimize_node(ir)
        self.assertTrue(changed)
        self.assertIn("uitofp i16 %2 to float", out)
        self.assertIn("sitofp i16 %2 to float", out)
        self.assertIn("zext i16 %2 to i32", out)
        self.assertIn("sext i16 %2 to i32", out)

    def test_mali_ic_pre_does_not_swap_fmul_with_const_zero_select(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp nsz malinnan oeq float %1, 1.000000e+00\n"
            "  %4 = fmul nsz malinnan float %1, %1\n"
            "  %5 = bitcast float %4 to i32\n"
            "  %6 = select i1 %3, i32 %5, i32 0\n"
            "  %7 = bitcast i32 %6 to float\n"
            "  %8 = fmul nsz malinnan float %7, %2\n"
            "  store float %8, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertIn("fmul nsz malinnan float %7, %2", out)

    def test_mali_ic_native_does_not_reassociate_or_with_binop_lhs(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)\n"
            "  %3 = or i32 %1, %2\n"
            "  %4 = and i32 %1, 224\n"
            "  %5 = or i32 %4, 8\n"
            "  %6 = or i32 %3, %5\n"
            "  store i32 %6, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertIn("or i32 %4, 8", out)
        self.assertIn("or i32 %3, %5", out)

    def test_mali_ic_native_folds_two_const_half_select_fpext(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = icmp eq i32 %1, 0\n"
            "  %3 = select i1 %2, half 0xHBC00, half 0xH0000\n"
            "  %4 = fpext half %3 to float\n"
            "  store float %4, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("select i1 %2, float -1.000000e+00, float 0.000000e+00", out)
        self.assertNotIn("fpext", out)

    def test_mali_ic_pre_branch_demorgan_preserves_operand_order(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  br label %2\n"
            "2:                                                ; preds = %0, %2\n"
            "  %3 = phi i1 [ false, %0 ], [ %3, %2 ]\n"
            "  %4 = xor i1 %3, true\n"
            "  %5 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00\n"
            "  %6 = and i1 %4, %5\n"
            "  br i1 %6, label %7, label %2\n"
            "7:                                                ; preds = %2\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz contract malinnan ule float %1, 0.000000e+00", out)
        self.assertIn("or i1 %3, %", out)

    def test_mali_ic_pre_does_not_invert_phi_for_single_select_xor(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp ogt float %1, 0.000000e+00\n"
            "  br i1 %2, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fcmp une float %1, 2.000000e+00\n"
            "  br label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  %21 = phi i1 [ false, %0 ], [ %11, %10 ]\n"
            "  %22 = xor i1 %21, true\n"
            "  %23 = select i1 %22, float 1.000000e+00, float %1\n"
            "  store float %23, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("phi i1 [ false, %0 ]", out)
        self.assertIn("fcmp une float %1, 2.000000e+00", out)
        self.assertIn("select i1 %", out)

    def test_mali_ic_pre_canonicalizes_icmp_ugt_zero_select_to_eq(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = and i32 %1, 128\n"
            "  %4 = icmp ugt i32 %3, 0\n"
            "  %5 = select i1 %4, float 1.000000e+00, float %2\n"
            "  store float %5, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32 %3, 0", out)
        self.assertIn("select i1 %4, float %2, float 1.000000e+00", out)


if __name__ == "__main__":
    unittest.main()
