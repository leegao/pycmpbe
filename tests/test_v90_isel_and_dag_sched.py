"""Checkpoint v90 unit & regression tests for ValhallDAGScheduler + ValhallDAGToDAGISel."""

from __future__ import annotations

import os
import unittest

from mali_r54p3_cmpbe.mir_passes.dag_scheduler import (
    schedule_and_renumber_function,
    schedule_mbb_bottom_up,
    valhall_dag_scheduler_priority,
)
from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
)


def _vreg(n: int, *, is_def: bool = False, is_kill: bool = False) -> MachineOperand:
    return MachineOperand(
        kind="vreg",
        vreg=n,
        is_def=is_def,
        is_kill=is_kill,
    )


def _imm(val: int) -> MachineOperand:
    return MachineOperand(kind="imm", imm=val)


class TestValhallDAGSchedulerPriority(unittest.TestCase):
    """Verify exact ValhallDAGScheduler_Priority (0x1f72910) opcode mapping."""

    def test_high_priority_ops(self) -> None:
        for op in (
            "PSEUDO_ATEST",
            "ATEST",
            "DISCARD_f32",
            "DISCARD_HH_f32",
            "ZS_EMIT",
            "ZS_EMIT_HXHH",
        ):
            self.assertEqual(valhall_dag_scheduler_priority(op), 1, op)

    def test_low_priority_ops(self) -> None:
        for op in ("PSEUDO_BLEND", "PSEUDO_BLEND_0", "PSEUDO_UBLEND_0"):
            self.assertEqual(valhall_dag_scheduler_priority(op), -1, op)

    def test_default_priority_ops(self) -> None:
        for op in ("FADD_f32", "MOV_IMM_i32", "LD_VAR_IMM_W_v4f32", "STORE_i32"):
            self.assertEqual(valhall_dag_scheduler_priority(op), 0, op)


class TestBottomUpDAGScheduler(unittest.TestCase):
    """Verify ScheduleDAGRRList::ListScheduleBottomUp + BURRSort behavior."""

    def test_blend_sinks_below_independent_compute(self) -> None:
        """PSEUDO_BLEND (prio=-1) is popped first bottom-up, so it sinks after independent compute (prio=0)."""
        mbb = MachineBasicBlock(mbb_id=0, ir_block="%ir-block.entry")
        mi_c0 = MachineInstr(opcode="MOV_IMM_i32", defs=[_vreg(0, is_def=True)], uses=[_imm(1)])
        mi_blend = MachineInstr(opcode="PSEUDO_BLEND_0", defs=[], uses=[_vreg(0)])
        mi_c1 = MachineInstr(opcode="MOV_IMM_i32", defs=[_vreg(1, is_def=True)], uses=[_imm(2)])
        mi_add = MachineInstr(opcode="FADD_f32", defs=[_vreg(2, is_def=True)], uses=[_vreg(1), _vreg(1)])
        mi_end = MachineInstr(opcode="END_SHADER", defs=[], uses=[])
        mbb.instrs = [mi_c0, mi_blend, mi_c1, mi_add, mi_end]

        scheduled = schedule_mbb_bottom_up(mbb)
        ops = [mi.opcode for mi in scheduled]
        self.assertLess(ops.index("FADD_f32"), ops.index("PSEUDO_BLEND_0"))
        self.assertEqual(ops[-1], "END_SHADER")

    def test_memory_chain_preserves_load_before_store(self) -> None:
        """Non-invariant LOAD_i32 must remain ordered before a following STORE_i32."""
        mbb = MachineBasicBlock(mbb_id=0, ir_block="%ir-block.entry")
        mi_addr = MachineInstr(opcode="MOV_IMM_i32", defs=[_vreg(0, is_def=True)], uses=[_imm(0)])
        mi_load = MachineInstr(opcode="LOAD_i32", defs=[_vreg(1, is_def=True)], uses=[_vreg(0)])
        mi_val = MachineInstr(opcode="MOV_IMM_i32", defs=[_vreg(2, is_def=True)], uses=[_imm(42)])
        mi_store = MachineInstr(opcode="STORE_i32", defs=[], uses=[_vreg(0), _vreg(2)])
        mi_use = MachineInstr(opcode="FADD_f32", defs=[_vreg(3, is_def=True)], uses=[_vreg(1), _vreg(1)])
        mi_end = MachineInstr(opcode="END_SHADER", defs=[], uses=[])
        mbb.instrs = [mi_addr, mi_load, mi_val, mi_store, mi_use, mi_end]

        scheduled = schedule_mbb_bottom_up(mbb)
        ops = [mi.opcode for mi in scheduled]
        self.assertLess(ops.index("LOAD_i32"), ops.index("STORE_i32"))

    def test_renumber_sequential_vregs(self) -> None:
        """schedule_and_renumber_function assigns sequential vregs starting at 0."""
        mbb = MachineBasicBlock(mbb_id=0, ir_block="%ir-block.entry")
        mi_a = MachineInstr(opcode="MOV_IMM_i32", defs=[_vreg(10, is_def=True)], uses=[_imm(1)])
        mi_b = MachineInstr(opcode="MOV_IMM_i32", defs=[_vreg(20, is_def=True)], uses=[_imm(2)])
        mi_add = MachineInstr(
            opcode="FADD_f32",
            defs=[_vreg(30, is_def=True)],
            uses=[_vreg(10), _vreg(20)],
        )
        mi_end = MachineInstr(opcode="END_SHADER", defs=[], uses=[])
        mbb.instrs = [mi_a, mi_b, mi_add, mi_end]

        mf = MachineFunction(name="test_renumber")
        mf.vreg_classes = {10: "gpregs", 20: "gpregs", 30: "gpregs"}
        mf.blocks = [mbb]
        schedule_and_renumber_function(mf, fixed_vregs=set())

        def_ids = [mi.defs[0].vreg for mi in mbb.instrs if mi.defs]
        self.assertEqual(def_ids, [0, 1, 2])


class TestValhallISelV90Fixes(unittest.TestCase):
    """Verify general ISel fixes introduced in Checkpoint v90."""

    def test_fsub_emits_fadd_not_fake_fsub(self) -> None:
        llvm_ir = """
define void @main() {
entry:
  %0 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 0)
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 0)
  %2 = fsub float %0, %1
  %3 = fsub float %2, 1.000000e+00
  call void @llvm.bifrost.st.cvt.f32(float %3, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(llvm_ir)
        self.assertNotIn("FSUB_f32", mir_text)
        self.assertIn("FADD_f32", mir_text)

    def test_exp2_mul_fast_fuses_to_pseudo(self) -> None:
        llvm_ir = """
define void @main() {
entry:
  %0 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 0)
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 0)
  %2 = call float @llvm.bifrost.exp2.fast.f32(float %0)
  %3 = fmul float %2, %1
  call void @llvm.bifrost.st.cvt.f32(float %3, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(llvm_ir)
        self.assertIn("PSEUDO_FEXP2_MUL_FAST", mir_text)

    def test_constant_vector_literal_lowers_to_reg_sequence(self) -> None:
        llvm_ir = """
define void @main() {
entry:
  call void @llvm.bifrost.st.cvt.v4f32(<4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(llvm_ir)
        self.assertIn("REG_SEQUENCE", mir_text)

    def test_lea_attr_f16_lowers_cleanly(self) -> None:
        llvm_ir = """
define void @main() {
entry:
  %0 = call <2 x i32> @llvm.bifrost.lea.attr.f16(i32 0, i32 0, i32 0, i32 0)
  ret void
}
"""
        mir_text, _ = run_valhall_dag_to_dag_isel(llvm_ir)
        self.assertIn("bb.0 (%ir-block.entry):", mir_text)

    def test_sweep200_d425b9ec_schedule_prefix_matches_oracle(self) -> None:
        """Smoke check that d425b9ec2df4 matches oracle on first 22 scheduled ISel instructions."""
        spv = "shaders/sweep-200/d425b9ec2df4bf20a682e9ff6151734b8715fdf0c74216e854d020dc5b4fa63b.spv"
        if not os.path.exists(spv):
            self.skipTest("sweep-200 corpus not present")
        from mali_r54p3_cmpbe.cli import run_oracle

        ora_llvm = run_oracle(spv, emit="llvm-full", stop_at="MaliSplitSelects")
        mir_text, _ = run_valhall_dag_to_dag_isel(ora_llvm.newpm_dumps[-1].body)
        ora_mir = run_oracle(spv, emit="mir-full", stop_at="ValhallDAGToDAGISel")
        py_ins = [
            l for l in mir_text.splitlines()
            if l.startswith("  ")
            and not l.startswith("  liveins:")
            and not l.startswith("  successors:")
            and not l.startswith("  predecessors:")
        ]
        ora_ins = [
            l for l in [
                d for d in ora_mir.mir_dumps if d.pass_name == "ValhallDAGToDAGISel"
            ][0].body.splitlines()
            if l.startswith("  ")
            and not l.startswith("  liveins:")
            and not l.startswith("  successors:")
            and not l.startswith("  predecessors:")
        ]
        self.assertGreaterEqual(len(py_ins), 22)
        self.assertEqual(py_ins[:22], ora_ins[:22])


if __name__ == "__main__":
    unittest.main()
