"""Regression tests for Checkpoint v250 fixes.

Covers:
1. ValhallInstrInfo::copyPhysReg 64-bit special-register splitting
   ($workgrouplocalpointer -> $d3 splits into w1/w0 32-bit MOV_i32s so
   MachineVerifier never sees a gp64reg def on MOV_i32; d7d2b692f1100b1f).
2. JumpThreadingPass BBDupThreshold = 1 (libGLES_mali.so @ 0x1c7c2dc) and
   default-on PYCMPBE_USE_PYLLVM_JT (d8e271e1): threads empty PHI-only blocks
   (cost <= 1) without duplicating 2-bitcast blocks (cost > 1).
3. ValhallDAGToDAGISel `freeze` identity lowering (d78314fe).
4. MaliTTIImpl::getUserCost `llvm.fabs.*` = TCC_Free (0): folds
   ld.uniform(0) + fabs(0) + log2.fast(4) = 4 <= 4 in mali-simplifycfg
   (d021cfe3, d7b05c5b, d7da6b6c).
5. MaliIC pre-swap guard when fmul(bitcast(multi-use select C), Op1) feeds a
   same-condition outer select C (da91e6b0, dd194021).
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_JUMP_THREADING,
    PYLLVM_NEWPM_MALI_IC_PRE,
    PYLLVM_NEWPM_SIMPLIFY_CFG,
)
from mali_r54p3_cmpbe.pyllvm.passes import (
    run_newpm_pass_llvm15,
    run_valhall_instruction_patcher_llvm15,
)


class TestV250Fixes(unittest.TestCase):
    def test_copy_phys_reg_splits_special64_workgrouplocalpointer(self) -> None:
        mir = (
            "# Machine code for function __start: NoVRegs, TracksLiveness\n\n"
            "bb.0 (%ir-block.0):\n"
            "  liveins: $r0\n"
            "  $d3 = COPY $workgrouplocalpointer\n"
            "  $r17 = MOV_i32 $r0, 0, 0\n"
            "  C_EOS\n\n"
            "# End machine code for function __start.\n"
        )
        mf = parse_mir(mir)
        out_mf = run_valhall_instruction_patcher_llvm15(mf)
        out_text = format_mir(out_mf)
        self.assertNotIn("$d3 = MOV_i32", out_text)
        self.assertIn("$r7 = MOV_i32 $workgrouplocalpointerw1", out_text)
        self.assertIn("$r6 = MOV_i32 $workgrouplocalpointerw0", out_text)

    def test_jump_threading_bbdup_threshold_1_does_not_duplicate_two_bitcasts(self) -> None:
        # Block %bb2 has 2 non-pointer bitcasts (cost 2 > BBDupThreshold=1), so
        # JumpThreadingPass(1) must NOT duplicate %bb2 along %bb0 -> %bb2.
        ir = (
            "define float @__start(i1 %c, i32 %a, i32 %b, i32 %x, i32 %y) {\n"
            "entry:\n"
            "  br i1 %c, label %bb2, label %bb1\n\n"
            "bb1:\n"
            "  %u = add i32 %a, 1\n"
            "  %v = add i32 %b, 2\n"
            "  br label %bb2\n\n"
            "bb2:\n"
            "  %p1 = phi i32 [ %u, %bb1 ], [ %x, %entry ]\n"
            "  %p2 = phi i32 [ %v, %bb1 ], [ %y, %entry ]\n"
            "  %f1 = bitcast i32 %p1 to float\n"
            "  %f2 = bitcast i32 %p2 to float\n"
            "  br i1 %c, label %then, label %else\n\n"
            "then:\n"
            "  %s1 = fadd float %f1, %f2\n"
            "  ret float %s1\n\n"
            "else:\n"
            "  %s2 = fsub float %f1, %f2\n"
            "  ret float %s2\n"
            "}\n"
        )
        out_ir, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_JUMP_THREADING)
        self.assertEqual(out_ir.count("phi i32"), 2, f"Unexpected threading:\n{out_ir}")
        self.assertEqual(out_ir.count("bitcast i32"), 2, f"Unexpected duplication:\n{out_ir}")

    def test_mali_simplifycfg_folds_uniform_fabs_log2_fast(self) -> None:
        # d7b05c5b / d7da6b6c / d021cfe3: ld.uniform(0) + fabs(0) + log2.fast(4) = 4 <= 4
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan oeq float %2, 0.000000e+00\n"
            "  %4 = xor i1 %3, true\n"
            "  br i1 %4, label %5, label %9\n\n"
            "5:                                                ; preds = %0\n"
            "  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 3132, i32 4)\n"
            "  %7 = call nsz contract malinnan float @llvm.fabs.f32(float %6)\n"
            "  %8 = call nsz contract malinnan float @llvm.bifrost.log2.fast.f32(float %7)\n"
            "  br label %9\n\n"
            "9:                                                ; preds = %5, %0\n"
            "  %10 = phi float [ 0.000000e+00, %0 ], [ %8, %5 ]\n"
            "  %11 = bitcast float %10 to i32\n"
            "  call void @llvm.bifrost.st.blend.i32(i32 %11, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out_ir, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertTrue(changed)
        self.assertNotIn("phi float", out_ir)
        self.assertIn("select i1", out_ir)

    def test_mali_ic_pre_does_not_swap_fmul_feeding_same_cond_select(self) -> None:
        # da91e6b0 / dd194021: fmul (bitcast (multi-use select C)), Op1 feeding
        # outer select C must NOT be pre-swapped before foldSelectValueEquivalence.
        ir = (
            "define i32 @__start(i1 %c, float %a, i32 %b, float %k, i32 %other) {\n"
            "  %bc_a = bitcast float %a to i32\n"
            "  %sel1 = select i1 %c, i32 %bc_a, i32 %b\n"
            "  %u_extra = add i32 %sel1, 1\n"
            "  %f1 = bitcast i32 %sel1 to float\n"
            "  %mul = fmul nsz float %f1, %k\n"
            "  %bc_m = bitcast float %mul to i32\n"
            "  %sel2 = select i1 %c, i32 %bc_m, i32 %other\n"
            "  %res = add i32 %sel2, %u_extra\n"
            "  ret i32 %res\n"
            "}\n"
        )
        out_ir, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertIn("fmul nsz float %9, %3", out_ir)

    def test_isel_handles_freeze_as_identity(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = freeze float %1\n"
            "  %3 = fadd nsz float %2, 1.000000e+00\n"
            "  %4 = fcmp nsz ogt float %3, 0.000000e+00\n"
            "  br i1 %4, label %5, label %6\n"
            "5:\n"
            "  ret void\n"
            "6:\n"
            "  ret void\n"
            "}\n"
        )
        mir_text, _ = run_valhall_dag_to_dag_isel(ir)
        self.assertIn("# Machine code for function __start:", mir_text)
        self.assertIn("FADD_f32", mir_text)


if __name__ == "__main__":
    unittest.main()
