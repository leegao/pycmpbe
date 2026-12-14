"""Regression tests for Checkpoint v94 ValhallDAGToDAGISel & DAG Scheduler parity fixes."""

import unittest
from pathlib import Path

from mali_r54p3_cmpbe.mir_passes.dag_scheduler import _sched_latency
from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineInstr, MachineOperand


class TestValhallISelAndSchedulerV94(unittest.TestCase):
    """Unit tests covering Checkpoint v94 ISel and BURR DAG scheduler fixes."""

    def test_shl_by_1_lowers_to_iadd_self(self):
        ll = """
define void @main() {
entry:
  %a = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %s = shl i32 %a, 1
  call void @llvm.bifrost.st.cvt.i32(i32 %s, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(ll)
        self.assertIn("IADD_u32", mir_text)
        self.assertNotIn("IMUL_u32", mir_text)

    def test_shl_by_2_still_lowers_to_imul(self):
        ll = """
define void @main() {
entry:
  %a = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %s = shl i32 %a, 2
  call void @llvm.bifrost.st.cvt.i32(i32 %s, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(ll)
        self.assertIn("IMUL_u32", mir_text)
        self.assertIn("MOV_IMM_i32 4, 0, 0", mir_text)

    def test_fcmp_une_nnan_uses_117151746_cc_imm(self):
        ll = """
define void @main() {
entry:
  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 0)
  %c = fcmp nnan nsz une float %a, 1.000000e+00
  %z = zext i1 %c to i32
  call void @llvm.bifrost.st.cvt.i32(i32 %z, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(ll)
        self.assertIn("FCMP_f32", mir_text)
        self.assertIn("117151746", mir_text)
        self.assertNotIn("117110786", mir_text)

    def test_minnum_maxnum_clamp_m1_1_fuses_to_pseudo(self):
        ll = """
define void @main() {
entry:
  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 0)
  %m1 = call nnan nsz float @llvm.maxnum.f32(float %a, float 0.000000e+00)
  %m2 = call nnan nsz float @llvm.minnum.f32(float %m1, float 1.000000e+00)
  call void @llvm.bifrost.st.cvt.f32(float %m2, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(ll)
        self.assertIn("FCLAMP", mir_text)

    def test_sched_latency_pseudo_and_copy_zero(self):
        for op in ("COPY", "REG_SEQUENCE", "IMPLICIT_DEF", "PSEUDO_FRECIP_FAST_f32", "PSEUDO_FCLAMP_0_1_f32"):
            mi = MachineInstr(opcode=op, defs=[], uses=[])
            self.assertEqual(_sched_latency(mi), 0, f"Expected latency 0 for {op}")
        for op in ("FADD_f32", "FMUL_f32", "FMA_f32", "LD_PKA_i128", "MOV_IMM_i32"):
            mi = MachineInstr(opcode=op, defs=[], uses=[])
            self.assertEqual(_sched_latency(mi), 1, f"Expected latency 1 for {op}")


if __name__ == "__main__":
    unittest.main()
