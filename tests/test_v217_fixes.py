"""Regression tests for Checkpoint v217:
- Phase P1 NewPM cutover (DCEPass, ADCEPass, EarlyCSEPass, GVNPass) via libpyllvm15.so
- MaliIC (occ=1) parity fixes: complementary select simplification, select-of-select
  folding, fneg visitFAdd/visitFSub canonicalization, fneg dominator-hop & fcmp une
  sinking, De Morgan operand order, and maxnum fcmp-one deferral.
"""

from __future__ import annotations

import os
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.pipeline import _use_pyllvm_newpm
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_ADCE,
    PYLLVM_NEWPM_DCE,
    PYLLVM_NEWPM_EARLY_CSE,
    PYLLVM_NEWPM_GVN,
    PYLLVM_NEWPM_MALI_IC_PRE,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestPhaseP1NewPMCutover(unittest.TestCase):
    """Verify libpyllvm15.so NewPM passes preserve Mali pure-intrinsic semantics."""

    def test_env_toggle_defaults_on_and_supports_opt_out(self) -> None:
        old = os.environ.pop("PYCMPBE_USE_PYLLVM_NEWPM", None)
        try:
            self.assertTrue(_use_pyllvm_newpm())
            os.environ["PYCMPBE_USE_PYLLVM_NEWPM"] = "0"
            self.assertFalse(_use_pyllvm_newpm())
            os.environ["PYCMPBE_USE_PYLLVM_NEWPM"] = "1"
            self.assertTrue(_use_pyllvm_newpm())
        finally:
            if old is None:
                os.environ.pop("PYCMPBE_USE_PYLLVM_NEWPM", None)
            else:
                os.environ["PYCMPBE_USE_PYLLVM_NEWPM"] = old

    def test_dce_removes_dead_bifrost_readnone_uniform_load(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %2 = fadd float %1, 1.000000e+00
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_DCE)
        self.assertTrue(changed)
        self.assertNotIn("ld.uniform.f32", out)

    def test_adce_removes_dead_bifrost_math_chain(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %2 = call nsz malinnan float @llvm.bifrost.recip.fast.f32(float %1)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_ADCE)
        self.assertTrue(changed)
        self.assertNotIn("recip.fast.f32", out)

    def test_early_cse_deduplicates_readnone_bifrost_uniform_loads(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %3 = fadd float %1, %2
  call void @llvm.bifrost.st.varying.f32(float %3, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_EARLY_CSE)
        self.assertTrue(changed)
        self.assertEqual(out.count("ld.uniform.f32"), 1)

    def test_gvn_does_not_split_critical_edges_with_pre_disabled(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %5

3:                                                ; preds = %0
  %4 = fadd float %1, 1.000000e+00
  br label %5

5:                                                ; preds = %3, %0
  %6 = phi float [ %4, %3 ], [ %1, %0 ]
  call void @llvm.bifrost.st.varying.f32(float %6, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_GVN)
        self.assertNotIn("crit_edge", out)
        self.assertEqual(out.count("br "), 2)


class TestMaliICV217Fixes(unittest.TestCase):
    """Verify Checkpoint v217 MaliIC rules and regression guards."""

    def test_complementary_select_false_arm_polarity_and_single_use_icmp_invert(self) -> None:
        # Case 1: select C, A, (select !C, B, dead) -> select C, A, B (must pick B, not dead)
        ir_case1 = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 20, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 24, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 28, i32 4)
  %5 = fcmp nsz malinnan oeq float %1, 1.000000e+00
  %6 = xor i1 %5, true
  %7 = select i1 %6, float %3, float %4
  %8 = select i1 %5, float %2, float %7
  call void @llvm.bifrost.st.varying.f32(float %8, i32 0, i32 0, i32 0)
  ret void
}
"""
        out1, changed1 = run_newpm_pass_llvm15(ir_case1, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed1)
        self.assertIn("select i1 %5, float %2, float %3", out1)

        # Case 2: select !X, -0.5, (select X, 0.5, 0.0) where !X has 1 use -> preserves !X
        # so visitXor inverts icmp ne -> icmp eq.
        ir_case2 = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 16, i32 0)
  %2 = and i32 %1, 1
  %3 = icmp ne i32 %2, 0
  %4 = xor i1 %3, true
  %5 = select i1 %3, float 5.000000e-01, float 0.000000e+00
  %6 = select i1 %4, float -5.000000e-01, float %5
  call void @llvm.bifrost.st.varying.f32(float %6, i32 0, i32 0, i32 0)
  ret void
}
"""
        out2, _ = run_mali_ic(ir_case2)
        self.assertIn("icmp eq i32", out2)
        self.assertIn("-5.000000e-01, float 5.000000e-01", out2)

    def test_select_of_select_power_of_two_icmp_ult(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 16, i32 0)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 20, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 24, i32 4)
  %4 = icmp eq i32 %1, 0
  %5 = icmp eq i32 %1, 1
  %6 = select i1 %4, float %2, float %3
  %7 = select i1 %5, float %2, float %6
  call void @llvm.bifrost.st.varying.f32(float %7, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        self.assertIn("icmp ult i32 %1, 2", out)

    def test_fadd_prefers_lhs_fneg_over_rhs_fneg(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 20, i32 4)
  %3 = fneg nsz malinnan float %1
  %4 = fneg nsz malinnan float %2
  %5 = fadd nsz malinnan float %3, %4
  %6 = fmul nsz malinnan float %5, %3
  %7 = fmul nsz malinnan float %6, %4
  call void @llvm.bifrost.st.varying.f32(float %7, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fsub nsz malinnan float %4, %1", out)


if __name__ == "__main__":
    unittest.main()
