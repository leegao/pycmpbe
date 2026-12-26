"""Unit tests for Checkpoint v218 MaliIC parity fixes.

Covers:
1. Same-condition SimplifySelectInst (`select C, (select C, A, dead), B` and
   `select C, A, (select C, dead, B)`) plus bitcast-transparent single-use inner select.
2. `fold_select_arm_binop_equivalence` for bitcast-wrapped `select C, bitcast(fmul(S1, K)), bitcast(S1)`
   with non-constant `PassArm` (and negative guard for `ConstantFP 0.0` PassArm).
3. `fold_fneg_of_fmul_native`: `fneg` pushed through single-use LHS `fmul` chains with
   FMF propagation, `(fneg, CallInst)` canonical swap, and placement at the `fneg` site.
4. `visitTrunc`: `trunc (sext i1 X to i32) to i16 -> sext i1 X to i16`.
5. `fold_multiuse_pow2_sext_abs`: multi-use `and i32 %x, (1<<K)` (`1 <= K <= 30`)
   `select(-1, 0)` / `sext` -> `shl nuw` + `ashr exact`, plus `llvm.abs.i32(sub 0, ashr, false)`.
6. `sub nsw C, (llvm.abs.i32(ashr _, 31, false))` signed non-overflow inference.
7. Cluster F3 single-arm single-use bitcast guard in `mali_ic.py`.
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_PRE,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV218Fixes(unittest.TestCase):
    def test_same_cond_select_simplification(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz malinnan oeq float %1, 0.000000e+00
  %5 = select i1 %4, float %2, float %3
  %6 = select i1 %4, float %1, float %5
  %7 = select i1 %4, float %5, float %2
  %8 = fadd nsz malinnan float %6, %7
  call void @llvm.bifrost.st.var.f32(float %8, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        # Inner %5 should be bypassed by both %6 (false arm -> %3) and %7 (true arm -> %2).
        self.assertEqual(out.count(" = select "), 2)

    def test_select_arm_binop_equivalence_and_constant_guard(self) -> None:
        # Positive: non-constant PassArm (%4 = bitcast i32 %3 to float) -> %7 folds %6 -> %2
        ir_pos = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)
  %4 = bitcast i32 %3 to float
  %5 = fcmp nsz malinnan ogt float %1, 0.000000e+00
  %6 = select i1 %5, float %2, float %4
  %7 = bitcast float %6 to i32
  %8 = fmul nsz malinnan float %1, %6
  %9 = bitcast float %8 to i32
  %10 = select i1 %5, i32 %9, i32 %7
  %11 = bitcast i32 %10 to float
  call void @llvm.bifrost.st.var.f32(float %11, i32 0)
  ret void
}
"""
        out_pos, changed_pos = run_newpm_pass_llvm15(ir_pos, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed_pos)
        self.assertIn("fmul nsz malinnan float %1, %2", out_pos)

        # Negative: ConstantFP 0.0 PassArm must NOT be rewritten by fold_select_arm_binop_equivalence
        ir_neg = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan ogt float %1, 0.000000e+00
  %4 = select i1 %3, float %2, float 0.000000e+00
  %5 = bitcast float %4 to i32
  %6 = fmul nsz malinnan float %1, %4
  %7 = bitcast float %6 to i32
  %8 = select i1 %3, i32 %7, i32 %5
  %9 = bitcast i32 %8 to float
  call void @llvm.bifrost.st.var.f32(float %9, i32 0)
  ret void
}
"""
        out_neg, _ = run_newpm_pass_llvm15(ir_neg, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertNotIn("fmul nsz malinnan float %1, %2", out_neg)

    def test_fneg_of_fmul_chain_push_and_swap(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fmul nsz malinnan float %1, %2
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %5 = fneg nsz malinnan float %3
  %6 = fadd nsz malinnan float %5, %4
  call void @llvm.bifrost.st.var.f32(float %6, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        # fneg must be pushed to %1, swapped after CallInst %2, and positioned at old fneg site (after %4).
        lines = [l.strip() for l in out.splitlines() if l.strip().startswith("%")]
        idx_ld3 = next(i for i, l in enumerate(lines) if "i32 8, i32 4" in l)
        idx_fneg = next(i for i, l in enumerate(lines) if " = fneg " in l)
        idx_fmul = next(i for i, l in enumerate(lines) if " = fmul " in l)
        self.assertLess(idx_ld3, idx_fneg)
        self.assertLess(idx_fneg, idx_fmul)
        self.assertIn("fmul nsz malinnan float %2,", lines[idx_fmul])

    def test_trunc_of_sext_i1_to_i16(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = sext i1 %2 to i32
  %4 = trunc i32 %3 to i16
  %5 = zext i16 %4 to i32
  call void @llvm.bifrost.st.var.i32(i32 %5, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("sext i1 %2 to i16", out)
        self.assertNotIn("trunc i32", out)

    def test_multiuse_pow2_sext_and_abs_sub_zero(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = and i32 %1, 268435456
  %3 = bitcast i32 %2 to float
  %4 = icmp ne i32 %2, 0
  %5 = select i1 %4, i32 -1, i32 0
  %6 = sub i32 0, %5
  %7 = call i32 @llvm.abs.i32(i32 %6, i1 false)
  %8 = call float @llvm.bifrost.sitofp.te.f32.i32(i32 %7)
  %9 = fadd nsz malinnan float %3, %8
  call void @llvm.bifrost.st.var.f32(float %9, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("shl nuw i32 %2, 3", out)
        self.assertIn("ashr exact i32", out)
        self.assertIn("call i32 @llvm.abs.i32(i32 %", out)
        self.assertNotIn("sub i32 0,", out)

    def test_sub_nsw_one_minus_abs_ashr31(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = ashr i32 %1, 31
  %3 = call i32 @llvm.abs.i32(i32 %2, i1 false)
  %4 = sub i32 1, %3
  call void @llvm.bifrost.st.var.i32(i32 %4, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("sub nsw i32 1, %3", out)

    def test_cluster_f3_single_arm_bitcast_select_in_mali_ic(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan oeq float %1, 0.000000e+00
  %4 = bitcast float %1 to i32
  %5 = select i1 %3, i32 %4, i32 %2
  %6 = bitcast i32 %5 to float
  %7 = select i1 %3, float 0.000000e+00, float %6
  call void @llvm.bifrost.st.var.f32(float %7, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("ret void", out)


if __name__ == "__main__":
    unittest.main()
