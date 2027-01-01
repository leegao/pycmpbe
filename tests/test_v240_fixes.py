"""Unit tests for Checkpoint v240 fixes:
1. Phase 1 upstream LLVM 15 pyllvm passes & intrinsic attributes (newpm_runner.cpp, pipeline.py):
   - `@llvm.bifrost.get.cumulative.coverage` and `@llvm.bifrost.get.attribute.index`
     are excluded from `#1` (`readnone`) so upstream LLVM 15 passes do not
     erroneously CSE/hoist/DCE them.
   - `PYLLVM_NEWPM_DSE` and `PYLLVM_NEWPM_SROA` run cleanly via `libpyllvm15.so`.
   - `PYLLVM_NEWPM_INDVAR_SIMPLIFY` runs with `WidenIndVars=false` so Mali `i32`
     loop induction variables are not widened to `i64`.
   - `PYLLVM_NEWPM_LICM` enables `UseMemorySSA=true` and hoists loop-invariant
     instructions without aborting.
2. ValhallDAGToDAGISel `nnan` MIR cluster (`mir_passes/isel.py`):
   - Removing the bogus unconditional `visitFMA` hoist keeps `fma(x, C, fneg(z))`
     un-negated when consumed by `fmul` / `frecip` / `fma` (closing 8/8
     `sweep-200` final-stage diffs).
   - `_is_neutral_const_fp` in `_can_cheaply_negate_f32` still allows `fadd`
     (`visitFADD` -> `getNegatedExpression`) to fold `fadd(a, fma(x, C, fneg(z)))`
     (covered by `tests/test_sweep1000_isel.py`).
3. MaliIC C++ pyllvm (`newpm_runner.cpp`):
   - `foldICmpShlConstant`: `icmp ult/uge/sge/slt (shl iN %x, C), SignBit/0`
     folds to `and iN %x, (1 << (N-1-C))` + `icmp eq/ne ..., 0` (`da91e6b0`).
   - `foldSelectOfSelect` true-arm with pre-existing `xor i1 %c, true` folds
     `select %not_c, (select %c2, %x, %y), %y` -> `select (and %c2, %not_c), %x, %y`
     (`d1c1ab8d`, `df40b355`).
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.isel import ValhallDAGToDAGISel, parse_llvm_function
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_DSE,
    PYLLVM_NEWPM_GVN,
    PYLLVM_NEWPM_INDVAR_SIMPLIFY,
    PYLLVM_NEWPM_LICM,
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_PRE,
    PYLLVM_NEWPM_SROA,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV240Fixes(unittest.TestCase):
    def test_bifrost_coverage_and_attr_index_not_cse_or_dced(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.cumulative.coverage()\n"
            "  %2 = call i32 @llvm.bifrost.get.cumulative.coverage()\n"
            "  %3 = call i32 @llvm.bifrost.get.attribute.index(i32 0)\n"
            "  %4 = add i32 %1, %2\n"
            "  %5 = add i32 %4, %3\n"
            "  store i32 %5, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_GVN)
        # Oracle declares get.cumulative.coverage as `nounwind readnone` (no speculatable), so GVN CSEs duplicates
        self.assertEqual(out.count("@llvm.bifrost.get.cumulative.coverage()"), 1)
        self.assertIn("@llvm.bifrost.get.attribute.index(i32 0)", out)

    def test_pyllvm_dse_and_sroa(self) -> None:
        dse_ir = (
            "define void @__start() {\n"
            "  store i32 1, i32 addrspace(1)* null, align 4\n"
            "  store i32 2, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out_dse, changed_dse = run_newpm_pass_llvm15(dse_ir, PYLLVM_NEWPM_DSE)
        self.assertTrue(changed_dse)
        self.assertNotIn("store i32 1", out_dse)
        self.assertIn("store i32 2", out_dse)

        sroa_ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = alloca i32, align 4\n"
            "  store i32 %1, i32* %2, align 4\n"
            "  %3 = load i32, i32* %2, align 4\n"
            "  store i32 %3, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out_sroa, changed_sroa = run_newpm_pass_llvm15(sroa_ir, PYLLVM_NEWPM_SROA)
        self.assertTrue(changed_sroa)
        self.assertNotIn("alloca i32", out_sroa)

    def test_pyllvm_indvar_simplify_no_widen_iv(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = icmp sgt i32 %1, 0\n"
            "  br i1 %2, label %3, label %9\n"
            "3:                                                ; preds = %0, %3\n"
            "  %4 = phi i32 [ 0, %0 ], [ %7, %3 ]\n"
            "  %5 = sext i32 %4 to i64\n"
            "  %6 = getelementptr inbounds i32, i32 addrspace(1)* null, i64 %5\n"
            "  store i32 %4, i32 addrspace(1)* %6, align 4\n"
            "  %7 = add nuw nsw i32 %4, 1\n"
            "  %8 = icmp slt i32 %7, %1\n"
            "  br i1 %8, label %3, label %9\n"
            "9:                                                ; preds = %3, %0\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_INDVAR_SIMPLIFY)
        # WidenIndVars=false must keep the loop IV as i32, not widen to i64.
        self.assertIn("phi i32", out)
        self.assertNotIn("phi i64", out)

    def test_pyllvm_licm_with_memoryssa_hoists_invariant(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)\n"
            "  br label %3\n"
            "3:                                                ; preds = %0, %3\n"
            "  %4 = phi i32 [ 0, %0 ], [ %7, %3 ]\n"
            "  %5 = add i32 %1, %2\n"
            "  %6 = add i32 %5, %4\n"
            "  store i32 %6, i32 addrspace(1)* null, align 4\n"
            "  %7 = add nuw nsw i32 %4, 1\n"
            "  %8 = icmp slt i32 %7, 16\n"
            "  br i1 %8, label %3, label %9\n"
            "9:                                                ; preds = %3\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LICM)
        self.assertTrue(changed)
        # %5 = add i32 %1, %2 must be hoisted before block 3.
        loop_pos = out.find("phi i32")
        inv_pos = out.find("add i32 %1, %2")
        self.assertGreater(inv_pos, 0)
        self.assertLess(inv_pos, loop_pos)

    def test_isel_fma_neg_not_hoisted_for_fmul_user(self) -> None:
        ir = (
            "define void @__start() {\n"
            "0:\n"
            "  %1 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 0, i32 0)\n"
            "  %2 = extractelement <4 x float> %1, i64 0\n"
            "  %3 = extractelement <4 x float> %1, i64 1\n"
            "  %4 = extractelement <4 x float> %1, i64 2\n"
            "  %5 = fneg nsz contract malinnan float %3\n"
            "  %6 = call nsz malinnan float @llvm.fma.f32(float %2, float 2.000000e+00, float %5)\n"
            "  %7 = fmul nsz malinnan float %6, %4\n"
            "  %8 = call i32 @llvm.bifrost.get.internal.vertex.id()\n"
            "  %9 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %8, i32 0, i32 10, i32 3)\n"
            "  %10 = extractelement <3 x i32> %9, i64 0\n"
            "  %11 = extractelement <3 x i32> %9, i64 1\n"
            "  %12 = insertelement <2 x i32> undef, i32 %10, i64 0\n"
            "  %13 = insertelement <2 x i32> %12, i32 %11, i64 1\n"
            "  %14 = bitcast <2 x i32> %13 to i64\n"
            "  %15 = extractelement <3 x i32> %9, i64 2\n"
            "  %16 = fptrunc float %7 to half\n"
            "  call void @llvm.bifrost.st.cvt.f16.p9f16(half %16, half addrspace(9)* %14, i32 %15)\n"
            "  ret void\n"
            "}\n"
        )
        mf = ValhallDAGToDAGISel(parse_llvm_function(ir)).lower()
        instrs = mf.blocks[0].instrs
        ops = [mi.opcode for mi in instrs]
        self.assertIn("FMA_f32", ops)
        # Without the bogus visitFMA hoist, FMA keeps +2.0 (1073741824) and
        # does NOT hoist FNEG_f32 after FMA_f32 with -2.0 (-1073741824).
        mov_imms = [mi.uses[0].imm for mi in instrs if mi.opcode == "MOV_IMM_i32"]
        self.assertIn(1073741824, mov_imms)
        self.assertNotIn(-1073741824, mov_imms)

    def test_mali_ic_fold_icmp_shl_constant_signbit(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = shl i32 %1, 30\n"
            "  %3 = icmp ult i32 %2, -2147483648\n"
            "  %4 = zext i1 %3 to i32\n"
            "  store i32 %4, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("and i32 %1, 2", out)
        self.assertIn("icmp eq i32", out)
        self.assertNotIn("shl i32", out)

        ir_sge = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = shl i32 %1, 30\n"
            "  %3 = icmp sge i32 %2, 0\n"
            "  %4 = zext i1 %3 to i32\n"
            "  store i32 %4, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out_sge, changed_sge = run_newpm_pass_llvm15(ir_sge, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed_sge)
        self.assertIn("and i32 %1, 2", out_sge)
        self.assertIn("icmp eq i32", out_sge)

    def test_mali_ic_pre_fold_select_of_select_true_arm_not_cond(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0, i32 4)\n"
            "  %2 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 4, i32 4)\n"
            "  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)\n"
            "  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)\n"
            "  %5 = xor i1 %1, true\n"
            "  %6 = select i1 %2, float %3, float %4\n"
            "  %7 = select i1 %5, float %6, float %4\n"
            "  store float %7, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("and i1 %2, %5", out)
        self.assertEqual(out.count("select i1"), 1)


if __name__ == "__main__":
    unittest.main()
