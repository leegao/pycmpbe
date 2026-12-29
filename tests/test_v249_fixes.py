"""Regression tests for Checkpoint v249 fixes.

Covers:
1. Phase 1 pyllvm modularization & ABI/memory safety:
   - newpm_runner.cpp split into newpm_module_bridge.cpp, mali_aa_tti.cpp,
     mali_ic_native.cpp, and newpm_runner.cpp with compile-time NDEBUG+RTTI guard.
   - Named function arguments/instructions stripped before ctx.setDiscardValueNames(true)
     to prevent LLVM 15 ~Function() / ~ValueSymbolTable() double-free.
   - JumpThreadingPass opt-in dispatch via PYCMPBE_USE_PYLLVM_JT=1 (4/4 sweep-1000 exact;
     default=0 preserves 0 regressions on sweep-200 d8e271e1 and avoids freeze i1 on d78314fe).
2. MaliIC(1) op-mismatch(select vs fpext) (8/8 closed):
   - fold_select_fpext_const gated on PYLLVM_NEWPM_MALI_IC_POST_PILOT (after_pilot=True),
     preventing premature narrowing at MaliIC(1) while preserving MaliIC(2) parity.
3. MaliIC(1) ssa-id-shift(fmul) (21/35 closed):
   - SWAP(fsub, call): fold_fneg_of_fmul_native does not commute CallInst past
     fneg(fadd(x, fneg(y))) / fneg(fsub(x, y)) since fneg folds to complexity-3 fsub.
   - SWAP(phi, call): run_mali_ic_pre mirrors LLVM 15 foldOpIntoPhi for
     BitCastInst(PHINode) when >=1 arm simplifies and <=1 non-simplifying arm exists.
"""

from __future__ import annotations

import os
import re
import unittest
from unittest import mock

from mali_r54p3_cmpbe.llvm_passes.pipeline import _run_jump_threading_dispatch
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_POST_PILOT,
    PYLLVM_NEWPM_MALI_IC_PRE,
    PYLLVM_NEWPM_ROUNDTRIP,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV249Fixes(unittest.TestCase):
    def test_newpm_runner_named_args_no_double_free(self) -> None:
        """Stripping value names before ctx.setDiscardValueNames(true) prevents
        LLVM 15 ValueSymbolTable double-free on IR with named Arguments."""
        ir = """define void @__start(i1 %c1, float %x) {
entry:
  %v = select i1 %c1, float %x, float 0.000000e+00
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_ROUNDTRIP)
        self.assertIn("select i1 %0, float %1, float 0.000000e+00", out)

    def test_mali_ic_select_fpext_gated_on_post_pilot(self) -> None:
        """26da0466: select(c, -1.0, fpext half) stays un-narrowed at MaliIC(1)
        and narrows at MaliIC(2) (after MaliPilotShader)."""
        ir = """define void @__start(i1 %c1, i1 %c2, half %a, half %b) {
0:
  %s0 = select i1 %c1, half %a, half %b
  %ext = fpext half %s0 to float
  %s1 = select i1 %c2, float -1.000000e+00, float %ext
  call void @llvm.bifrost.st.var.f32(float %s1)
  ret void
}
"""
        out_pre_pilot, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertIn("select i1 %1, float -1.000000e+00, float", out_pre_pilot)

        out_post_pilot, changed = run_newpm_pass_llvm15(
            ir, PYLLVM_NEWPM_MALI_IC_POST_PILOT
        )
        self.assertTrue(changed)
        self.assertIn("select i1 %1, half 0xHBC00, half", out_post_pilot)

    def test_mali_ic_pre_fneg_fmul_fadd_fneg_preserves_fsub_lhs(self) -> None:
        """0344a11fd96161b0: fneg(fmul(fadd(x, fneg(y)), recip.fast)) must keep
        the negated fadd (which folds to complexity-3 fsub) on the LHS of fmul."""
        ir = """define void @__start(float %x, float %y, float %z) {
0:
  %neg_y = fneg nsz malinnan float %y
  %sum = fadd nsz malinnan float %x, %neg_y
  %rcp = call nsz malinnan float @llvm.bifrost.recip.fast.f32(float %z)
  %mul = fmul nsz malinnan float %sum, %rcp
  %neg_mul = fneg nsz contract malinnan float %mul
  call void @llvm.bifrost.st.var.f32(float %neg_mul)
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(changed)
        # %6 = call recip.fast, %7 = fneg %5, %8 = fmul %7, %6 (fneg/fsub on LHS, call on RHS)
        self.assertIn("= fmul nsz contract malinnan float %7, %6", out)

    def test_mali_ic_pre_phi_bitcast_one_non_simple_arm_no_swap(self) -> None:
        """0393a238: bitcast(phi [bitcast float, select in 2-succ pred]) folds in
        foldOpIntoPhi on first visit, so fmul(bitcast(phi), ld.uniform) keeps phi on LHS."""
        ir = """define void @__start(i1 %cond, i1 %brcond, float %a, i32 %b, i32 %c, i32 %buf) {
0:
  br i1 %brcond, label %1, label %2

1:
  %bc_a = bitcast float %a to i32
  br label %3

2:
  %sel = select i1 %cond, i32 %b, i32 %c
  br i1 %cond, label %3, label %4

3:
  %p = phi i32 [ %bc_a, %1 ], [ %sel, %2 ]
  %pf = bitcast i32 %p to float
  %u = call float @llvm.bifrost.ld.uniform.f32(i32 %buf, i32 2240, i32 4)
  %m = fmul nsz malinnan float %pf, %u
  call void @llvm.bifrost.st.var.f32(float %m)
  ret void

4:
  ret void
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        # %pf must remain LHS before %u (ld.uniform)
        m = re.search(r"fmul nsz malinnan float %(\d+), %(\d+)", out)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertLess(int(m.group(1)), int(m.group(2)))

    def test_jump_threading_dispatch_opt_in_pyllvm(self) -> None:
        """JumpThreadingPass opt-in pyllvm dispatch threads a constant condition."""
        ir = """define i32 @__start(i1 %cond) {
0:
  br i1 %cond, label %1, label %2

1:
  br label %3

2:
  br label %3

3:
  %p = phi i1 [ true, %1 ], [ false, %2 ]
  br i1 %p, label %4, label %5

4:
  ret i32 10

5:
  ret i32 20
}
"""
        with mock.patch.dict(os.environ, {"PYCMPBE_USE_PYLLVM_JT": "1"}):
            out, changed = _run_jump_threading_dispatch(ir)
        self.assertTrue(changed)
        self.assertNotIn("= phi i1", out)


if __name__ == "__main__":
    unittest.main()
