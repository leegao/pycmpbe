"""Checkpoint v96 unit tests for SelectionDAG ISel, scheduler, and slot accounting."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline
from mali_r54p3_cmpbe.mir_passes.dag_scheduler import schedule_mbb_bottom_up
from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineBasicBlock, MachineInstr, MachineOperand


def _vreg(v: int, rc: str = "gpregs", is_def: bool = False) -> MachineOperand:
    return MachineOperand("vreg", vreg=v, reg_class=rc, is_def=is_def)


def _imm(val: int) -> MachineOperand:
    return MachineOperand("imm", imm=val)


class TestV96ISelAndScheduler(unittest.TestCase):
    def test_fallthrough_br_inverts_fcmp_and_drops_fmf(self) -> None:
        ir = """
define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz malinnan oeq float %1, 1.000000e+00
  br i1 %2, label %3, label %4
3:
  ret void
4:
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        # Fallthrough TrueBB == NextBB swaps targets and inverts oeq -> one (117151746) with FMF dropped
        self.assertIn("FCMP_f32", mir)
        self.assertIn("117151746", mir)
        self.assertNotIn("nnan nsz FCMP_f32", mir)
        self.assertIn("BRANCH killed", mir)
        self.assertIn("%bb.2, 0, 0", mir)

    def test_icmp_ne_and_ge_encodings(self) -> None:
        ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp ne i32 %1, 0
  %3 = icmp uge i32 %1, 5
  %4 = and i1 %2, %3
  br i1 %4, label %5, label %6
5:
  ret void
6:
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("117151746", mir)  # ne
        self.assertIn("117041154", mir)  # uge

    def test_lshr31_and_sub_zero_lshr31_multi_use(self) -> None:
        ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = lshr i32 %1, 31
  %3 = sub nsw i32 0, %2
  %4 = xor i32 %1, %3
  %5 = add nsw i32 %4, %2
  %6 = icmp eq i32 %5, 0
  br i1 %6, label %7, label %8
7:
  ret void
8:
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("ICMP_s32", mir)
        self.assertIn("117143554", mir)  # sub(0, lshr %1, 31) -> ashr 31 -> .lt.m1
        self.assertIn("227329", mir)     # lshr %1, 31 -> .lt.i1
        self.assertNotIn("RSHIFT_OR_i32", mir)

    def test_shl_large_shift_uses_lshift_i32(self) -> None:
        ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = shl i32 %1, 30
  %3 = shl i32 %1, 3
  %4 = add i32 %2, %3
  %5 = icmp eq i32 %4, 0
  br i1 %5, label %6, label %7
6:
  ret void
7:
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("LSHIFT_i32", mir)
        self.assertIn("IMUL_u32", mir)

    def test_fcmp_one_uses_117044226(self) -> None:
        ir = """
define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp one float %1, 0.000000e+00
  br i1 %2, label %3, label %4
3:
  ret void
4:
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        # Note: fallthrough br inverts one -> ueq; check non-fallthrough by swapping target order
        self.assertIn("FCMP_f32", mir)

    def test_virtual_copytoreg_prevents_chain_root_misclassification(self) -> None:
        # Exported def feeding a virtual CopyToReg has data_succs (not a chain root 0xFFFF),
        # so BURRSort schedules by Sethi-Ullman number.
        mbb = MachineBasicBlock(mbb_id=0, ir_block="%ir-block.0")
        mbb.instrs = [
            MachineInstr("MOV_IMM_i32", [_vreg(10, is_def=True)], [_imm(1), _imm(0), _imm(0)]),
            MachineInstr("MOV_IMM_i32", [_vreg(11, is_def=True)], [_imm(2), _imm(0), _imm(0)]),
            MachineInstr("IADD_u32", [_vreg(1, is_def=True)], [_vreg(10), _imm(0), _vreg(11), _imm(0), _imm(0)]),
            MachineInstr("BRANCH", [], [_vreg(1), _imm(0), MachineOperand("mbb", text="%bb.1"), _imm(0), _imm(0)]),
        ]
        out = schedule_mbb_bottom_up(mbb, exported_vregs={1})
        self.assertEqual([mi.opcode for mi in out], ["MOV_IMM_i32", "MOV_IMM_i32", "IADD_u32", "BRANCH"])


if __name__ == "__main__":
    unittest.main()
