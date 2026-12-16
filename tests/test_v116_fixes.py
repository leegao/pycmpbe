"""Regression tests for Checkpoint v116 MIR pass fixes.

Covers:
1. ValhallBreakLiveRange (0x1e50980): per-MBB TEX-consuming REG_SEQUENCE live-range
   breaking via chained `%prev_rs.subreg_N` rewriting, external-use exclusion,
   and non-TEX exclusion.
2. ValhallCreateImmSequence: cross-MBB exclusive-use all-immediate REG_SEQUENCE
   folding into IMM_SEQUENCE_i64 with dead MOV_IMM_i32 pruning, and preservation
   of same-MBB MOV_IMM_i32s.
3. ValhallUnspiller / RAGreedy:
   - Valhall 32-register hardware bank allocation order ($r0..$r15 -> $r48..$r59 -> $r16..$r47).
   - Upward-exposed super-register livein lane-mask calculation in _populate_non_entry_liveins.
4. Pre-RA MI Scheduler: LD_PKA_* excluded from height >= 4 ALU boost.
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
)
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    _populate_non_entry_liveins,
    run_valhall_break_live_range,
    run_valhall_create_imm_sequence,
    run_valhall_unspiller,
)


def _vreg(v: int, rc: str = "gpregs", *, is_def: bool = False, subreg: str = "") -> MachineOperand:
    if is_def:
        return MachineOperand(kind="vreg", text=f"%{v}:{rc}", vreg=v, reg_class=rc)
    txt = f"%{v}.{subreg}" if subreg else f"%{v}"
    return MachineOperand(kind="vreg", text=txt, vreg=v, subreg=subreg)


def _imm(val: int) -> MachineOperand:
    return MachineOperand(kind="imm", text=str(val))


def _phys(name: str, *, is_implicit_def: bool = False) -> MachineOperand:
    return MachineOperand(kind="physreg", text=name, is_implicit_def=is_implicit_def)


class TestValhallBreakLiveRangeV116(unittest.TestCase):
    """Tests for ValhallBreakLiveRange (0x1e50980)."""

    def test_chains_shared_vreg_across_two_tex_reg_sequences(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
  %2:gpregs = MOV_IMM_i32 3, 0, 0
  %3:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %1, %subreg.subreg_1
  %4:gp64regs = TEX_SINGLE_CONV_i64_i64 %3, 0
  %5:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %2, %subreg.subreg_1
  %6:gp64regs = TEX_SINGLE_CONV_i64_i64 %5, 0
# End machine code for function __start."""
        out, changed = run_valhall_break_live_range(mir)
        self.assertTrue(changed)
        # Second REG_SEQUENCE must chain %0 through %3.subreg_0
        self.assertIn("%5:gp64regs = REG_SEQUENCE %3.subreg_0:gp64regs, %subreg.subreg_0", out)

    def test_skips_non_tex_reg_sequence(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
  %2:gpregs = MOV_IMM_i32 3, 0, 0
  %3:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %1, %subreg.subreg_1
  ST_CVT_CO_i64 %3, 0
  %4:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %2, %subreg.subreg_1
  ST_CVT_CO_i64 %4, 0
# End machine code for function __start."""
        out, changed = run_valhall_break_live_range(mir)
        self.assertFalse(changed)
        self.assertNotIn("%3.subreg_0", out)

    def test_skips_vreg_with_external_use(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
  %2:gpregs = MOV_IMM_i32 3, 0, 0
  %3:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %1, %subreg.subreg_1
  %4:gp64regs = TEX_SINGLE_CONV_i64_i64 %3, 0
  %5:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %2, %subreg.subreg_1
  %6:gp64regs = TEX_SINGLE_CONV_i64_i64 %5, 0
  %7:gpregs = FADD_f32 %0, 0, 0, 0
# End machine code for function __start."""
        out, changed = run_valhall_break_live_range(mir)
        self.assertFalse(changed)
        self.assertNotIn("%3.subreg_0", out)


class TestValhallCreateImmSequenceV116(unittest.TestCase):
    """Tests for ValhallCreateImmSequence."""

    def test_folds_cross_mbb_exclusive_mov_imm_reg_sequence(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %0:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %1:gpregs = MOV_IMM_i32 0, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  %2:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %1, %subreg.subreg_1
  %3:gp64regs = TEX_SINGLE_CONV_i64_i64 %2, 0
# End machine code for function __start."""
        out, changed = run_valhall_create_imm_sequence(mir)
        self.assertTrue(changed)
        self.assertIn("IMM_SEQUENCE_i64 1065353216, %subreg.subreg_0, 0, %subreg.subreg_1", out)
        self.assertNotIn("MOV_IMM_i32", out)

    def test_preserves_same_mbb_mov_imm_reg_sequence(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
  %2:gp64regs = REG_SEQUENCE %0, %subreg.subreg_0, %1, %subreg.subreg_1
# End machine code for function __start."""
        out, changed = run_valhall_create_imm_sequence(mir)
        self.assertFalse(changed)
        self.assertNotIn("IMM_SEQUENCE", out)
        self.assertIn("REG_SEQUENCE", out)


class TestValhallUnspillerAndSchedulerV116(unittest.TestCase):
    """Tests for Valhall 32-reg bank order, livein lane masks, and LD_PKA scheduling."""

    def test_upward_exposed_super_reg_liveins_excludes_redefined_lane(self) -> None:
        mf = MachineFunction(name="__start")
        bb0 = MachineBasicBlock(mbb_id=0, successors=["%bb.1(0x80000000)"])
        bb0.instrs = [
            MachineInstr("MOV_IMM_i32", [_phys("$r0")], [_imm(0)]),
            MachineInstr("MOV_IMM_i32", [_phys("$r1")], [_imm(0)]),
            MachineInstr("MOV_IMM_i32", [_phys("$r2")], [_imm(0)]),
            MachineInstr("MOV_IMM_i32", [_phys("$r3")], [_imm(1)]),
        ]
        bb1 = MachineBasicBlock(mbb_id=1, predecessors=["%bb.0"])
        bb1.instrs = [
            MachineInstr("CSEL_u32", [_phys("$r3")], [_phys("$r3"), _imm(0), _imm(0)]),
            MachineInstr("BLEND_FRAG_TERM_XXXH_v4f32", [], [_phys("$q0")]),
        ]
        mf.blocks = [bb0, bb1]

        _populate_non_entry_liveins(mf)
        self.assertIn("$q0:0x000000000000003F", bb1.liveins)
        self.assertIn("$r3", bb1.liveins)
        self.assertNotIn("$q0:0x00000000000000FF", bb1.liveins)

    def test_valhall_32reg_bank_order_prefers_r48_over_r16(self) -> None:
        lines = [
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "bb.0 (%ir-block.0):",
        ]
        for i in range(18):
            lines.append(f"  %{i}:gpregs = MOV_IMM_i32 {i}, 0, 0")
        for i in range(18):
            lines.append(f"  %{100 + i}:gpregs = FADD_f32 %{i}, 0, 0, 0")
        lines.append("# End machine code for function __start.")
        out, changed = run_valhall_unspiller("\n".join(lines))
        self.assertTrue(changed)
        self.assertIn("$r48 =", out)
        self.assertIn("$r49 =", out)
        self.assertNotIn("$r16 =", out)
        self.assertNotIn("$r17 =", out)

    def test_pre_ra_scheduler_does_not_hoist_ld_pka_over_fma(self) -> None:
        mf = MachineFunction(name="__start")
        mf.vreg_classes = {0: "gpregs", 1: "gpregs", 2: "gpregs", 3: "gp64regs", 4: "gpregs"}
        bb0 = MachineBasicBlock(mbb_id=0)
        bb0.instrs = [
            MachineInstr("MOV_IMM_i32", [_vreg(0, "gpregs", is_def=True)], [_imm(1), _imm(0), _imm(0)]),
            MachineInstr("FMA_f32", [_vreg(1, "gpregs", is_def=True)], [_vreg(0), _imm(0), _imm(1), _imm(0)]),
            MachineInstr("FRCP_f32", [_vreg(2, "gpregs", is_def=True)], [_vreg(1), _imm(0), _imm(0)]),
            MachineInstr("LD_PKA_i64", [_vreg(3, "gp64regs", is_def=True)], [_phys("$ur6"), _imm(0), _phys("$ur0")]),
            MachineInstr("FADD_f32", [_vreg(4, "gpregs", is_def=True)], [_vreg(2), _imm(0), _vreg(3, subreg="subreg_0"), _imm(0)]),
        ]
        mf.blocks = [bb0]

        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in bb0.instrs]
        self.assertLess(ops.index("FMA_f32"), ops.index("LD_PKA_i64"))


if __name__ == "__main__":
    unittest.main()
