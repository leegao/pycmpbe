"""Unit tests for Checkpoint v110 fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_dce_pass
from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.pipeline import run_mir_pipeline
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_allocate_fau,
    run_valhall_propagate_input_modifiers,
    run_valhall_propagate_output_modifiers,
    run_valhall_tex_combine,
)


class TestV110Fixes(unittest.TestCase):
    def test_dce_treats_llvm_abs_as_pure(self) -> None:
        ir = """define void @__start() {
  %x = call i32 @llvm.bifrost.get.global.id(i32 0)
  %1 = call i32 @llvm.abs.i32(i32 %x, i1 false)
  store i32 %x, i32 addrspace(1)* null, align 4
  ret void
}
"""
        out, changed = run_dce_pass(ir)
        self.assertTrue(changed)
        self.assertNotIn("@llvm.abs.i32", out)

    def test_compute_only_machine_cse_gating(self) -> None:
        """MachineCSE runs after ValhallTruncateImmediates iff isComputeConfig() (no ValhallConstCSE)."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $r57 in %33, $r58 in %38

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $r57, $r58
  %38:gpregs = COPY $r58
  %33:gpregs = COPY $r57
  %34:gpregs = MOV_IMM_i32 67108864, 0, 0
  %35:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = LD_PKA_i32 killed %35:gpregs, 0, killed %34:gpregs, 0, 0
  JUMP_LOCAL -1, 0, %bb.1, 0, 0

bb.1 (%ir-block.6):
; predecessors: %bb.0
  %39:gpregs = MOV_IMM_i32 67108864, 0, 0
  %40:gpregs = MOV_IMM_i32 4, 0, 0
  %41:gpregs = LD_PKA_i32 killed %40:gpregs, 0, killed %39:gpregs, 0, 0
  $r0 = COPY %1:gpregs
  $r1 = COPY %41:gpregs
  C_EOS
"""
        out_compute, _ = run_valhall_tex_combine(mir, is_compute=True)
        self.assertNotIn("%39:gpregs = MOV_IMM_i32 67108864", out_compute)
        self.assertIn("%41:gpregs = LD_PKA_i32 %40:gpregs, 0, %34:gpregs", out_compute)

        out_gfx, _ = run_valhall_tex_combine(mir, is_compute=False)
        self.assertIn("%39:gpregs = MOV_IMM_i32 67108864", out_gfx)

        out_pipe, _ = run_mir_pipeline(mir, pass_sequence=["ValhallTexCombine"])
        self.assertNotIn("%39:gpregs = MOV_IMM_i32 67108864", out_pipe)

    def test_static_alloca_frame_index_store_and_dynamic_gep(self) -> None:
        """Static alloca folds constant-offset stores to %stack.0 and lowers dynamic GEPs via PSEUDO_FI_i64."""
        llvm_ir = """define void @__start() {
  %1 = alloca [512 x i8], align 16
  %2 = call i32 @llvm.bifrost.get.workgroup.id(i32 0)
  %3 = bitcast [512 x i8]* %1 to <3 x float>*
  %4 = insertelement <3 x float> undef, float 1.000000e+00, i32 0
  %5 = insertelement <3 x float> %4, float 2.000000e+00, i32 1
  %6 = insertelement <3 x float> %5, float 3.000000e+00, i32 2
  store <3 x float> %6, <3 x float>* %3, align 16
  %7 = getelementptr inbounds [512 x i8], [512 x i8]* %1, i64 0, i64 16
  %8 = bitcast i8* %7 to <3 x float>*
  store <3 x float> %6, <3 x float>* %8, align 16
  %9 = zext i32 %2 to i64
  %10 = getelementptr inbounds [512 x i8], [512 x i8]* %1, i64 0, i64 %9
  %11 = bitcast i8* %10 to float*
  %12 = load float, float* %11, align 8
  store float %12, float* %11, align 4
  ret void
}
"""
        mir, _ = run_valhall_dag_to_dag_isel(llvm_ir)
        self.assertIn("fi#0: size=512, align=16, at location [SP]", mir)
        self.assertIn("STORE_i96", mir)
        self.assertIn("%stack.0, 0, 0, 0, 0", mir)
        self.assertIn("%stack.0, 0, 16, 0, 0", mir)
        self.assertIn("PSEUDO_FI_i64 %stack.0", mir)
        self.assertIn("IADD_XXR_u64", mir)
        self.assertIn("IADD_u64 $threadlocalpointer", mir)

    def test_propagate_output_modifiers_fneg_clamp(self) -> None:
        """ValhallPropagateOutputModifiers folds CLAMP_0_1 onto single-use FNEG_f32."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness

bb.0:
  %0:gpregs = COPY $r0
  %1:gpregs = FNEG_f32 %0:gpregs, 0, 0
  %2:gpregs = PSEUDO_FCLAMP_0_1_f32 %1:gpregs
  $r0 = COPY %2:gpregs
"""
        out, changed = run_valhall_propagate_output_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("PSEUDO_FCLAMP_0_1_f32", out)
        self.assertIn("FNEG_f32 %0:gpregs, 0, 67585", out)

    def test_propagate_input_modifiers_multi_use_u16_to_u32(self) -> None:
        """ValhallPropagateInputModifiers folds multi-use U16_TO_U32_XH into IMUL_XHH_u32."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness

bb.0:
  %1:gpregs = COPY $r0
  %2:gpregs = COPY $r1
  %46:gpregs = MOV_IMM_i32 16, 0, 0
  %252:gpregs = U16_TO_U32_XH %1.halfreg_0:gpregs, 0, 0
  %254:gpregs = U16_TO_U32_XH %2.halfreg_0:gpregs, 0, 0
  %255:gpregs = nuw IMUL_u32 %254:gpregs, 0, %252:gpregs, 0, 0
  %266:gpregs = RSHIFT_i32 %2:gpregs, 0, %46:gpregs, 0, 0
  %267:gpregs = IMUL_u32 %266:gpregs, 0, %252:gpregs, 0, 0
  $r0 = COPY %255:gpregs
  $r1 = COPY %267:gpregs
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("U16_TO_U32_XH", out)
        self.assertIn("IMUL_XHH_u32 %2.halfreg_0:gpregs, 0, %1.halfreg_0:gpregs", out)
        self.assertIn("IMUL_XHH_u32 %2.halfreg_1:gpregs, 0, %1.halfreg_0:gpregs", out)

    def test_machine_sink_loop_induction_and_critical_edge_mov_imm(self) -> None:
        """MachineSink sinks loop-header-PHI increment to latch and splits 50/50 PHI MOV_IMM critical edge."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness

bb.0:
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 1, 0, 0
  %2:gpregs = MOV_IMM_i32 10, 0, 0

bb.1:
; predecessors: %bb.0, %bb.3
  successors: %bb.2(0x40000000), %bb.3(0x40000000); %bb.2(50.00%), %bb.3(50.00%)
  %10:gpregs = PHI %0:gpregs, %bb.0, %11:gpregs, %bb.3
  %11:gpregs = nuw nsw IADD_u32 %10:gpregs, 0, %1:gpregs, 0, 0
  %20:gpregs = MOV_IMM_i32 42, 0, 0
  BRANCH %10:gpregs, 0, %bb.3, 0, 0

bb.2:
; predecessors: %bb.1
  successors: %bb.3(0x80000000); %bb.3(100.00%)
  %21:gpregs = MOV_IMM_i32 99, 0, 0

bb.3:
; predecessors: %bb.1, %bb.2
  successors: %bb.1(0x7c000000), %bb.4(0x04000000); %bb.1(96.88%), %bb.4(3.12%)
  %22:gpregs = PHI %20:gpregs, %bb.1, %21:gpregs, %bb.2
  %30:gpregs = ICMP_u32 %11:gpregs, 0, %2:gpregs, 0, 0
  BRANCH %30:gpregs, 0, %bb.1, 0, 0

bb.4:
; predecessors: %bb.3
  $r0 = COPY %22:gpregs
"""
        out, changed = run_valhall_allocate_fau(mir)
        self.assertTrue(changed)
        # Critical edge bb.1 -> bb.3 split into bb.5 holding %20 = MOV_IMM_i32 42
        self.assertIn("bb.5:", out)
        # Loop induction increment %11 sunk from bb.1 into post-dominating latch bb.3
        bb3_section = out.split("bb.3:")[1].split("bb.4:")[0]
        self.assertIn("%11:gpregs = nuw nsw IADD_u32", bb3_section)


if __name__ == "__main__":
    unittest.main()
