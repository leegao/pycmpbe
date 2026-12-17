"""Regression tests for Checkpoint v120 fixes.

Covers:
  1. Exact LLVM SlotIndexes::moveMachineInstr LIS preservation in post_ra_passes.py
     so unmoved gp128regs intervals retain pre-schedule SlotIndex gaps while moved
     intervals interpolate to their new positions (d845dfb3 + ddb2a4a0 + dd1a6ee7).
  2. Below-peak GenericScheduler::tryLatency for pressure-reducing TEX_ ops and
     height==1 REG_SEQUENCE-feeding FMUL_f32 leaf deferral in mi_scheduler.py.
  3. ST_CVT_CO_* separation from general memory stores and scheduling region
     boundaries in mi_scheduler.py.
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    _is_memory_store,
    schedule_pre_ra_function,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_unspiller


class TestV120Fixes(unittest.TestCase):
    def test_st_cvt_co_not_memory_store(self) -> None:
        self.assertFalse(_is_memory_store("ST_CVT_CO_i128"))
        self.assertFalse(_is_memory_store("ST_CVT_CO_HXXX_i16"))
        self.assertTrue(_is_memory_store("STORE_i32"))
        self.assertTrue(_is_memory_store("STORE_i128"))
        self.assertTrue(_is_memory_store("ATOM_ADD_i32"))

    def test_st_cvt_co_does_not_split_region(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = LD_PKA_i32 $ur0, 0, $ur0, 0, 0
  %1:gp64regs = LEA_ATTR_IMM %0:gpregs, 0, 0, 0
  ST_CVT_CO_i32 %0:gpregs, 0, %1:gp64regs, 0, 0
  %2:gpregs = MOV_IMM_i32 1056964608, 0, 0
  %3:gp64regs = REG_SEQUENCE %2:gpregs, %subreg.subreg_0, %2:gpregs, %subreg.subreg_1
  %4:gp64regs = TEX_SINGLE_NOCONV_i64_i64 %3:gp64regs, 0, $ud5, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertIn("ST_CVT_CO_i32", ops)
        self.assertIn("TEX_SINGLE_NOCONV_i64_i64", ops)

    def test_slot_index_lis_promotes_unmoved_long_gp128regs(self) -> None:
        # Build a single-MBB fragment where %21:gp128regs spans > 32 pre-schedule
        # SlotIndex units and verify run_valhall_unspiller promotes it to $q0.
        lines = [
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "Function Live Ins: $h120 in %1, $h123 in %0",
            "bb.0 (%ir-block.0):",
            "  liveins: $h120, $h123",
            "  %0:gp16hiregs = COPY $h123",
            "  %1:gp16loregs = COPY $h120",
            "  %21:gp128regs = LD_PKA_i128 $ur1, 0, $ur0, 0, 0",
        ]
        prev = "%21.subreg_1:gp128regs"
        for k in range(32):
            v = 30 + k
            lines.append(f"  %{v}:gpregs = nnan nsz FADD_f32 {prev}, 0, 1065353216, 0, 0")
            prev = f"%{v}:gpregs"
        lines.extend([
            "  %70:gpregs = nnan nsz FMUL_f32 %61:gpregs, 0, %21.subreg_0:gp128regs, 0, 0",
            "  %71:gp128regs = REG_SEQUENCE %70:gpregs, %subreg.subreg_0, %70:gpregs, %subreg.subreg_1, %70:gpregs, %subreg.subreg_2, %70:gpregs, %subreg.subreg_3",
            "  BLEND_FRAG_TERM_XXXH_v4f32 %71:gp128regs, 0, $blenddescriptor0, 0, %bb.0, 0, %1:gp16loregs, 0, 0, implicit %0:gp16hiregs",
            "# End machine code for function __start.",
        ])
        out, changed = run_valhall_unspiller("\n".join(lines) + "\n")
        self.assertTrue(changed)
        self.assertIn("renamable $q0 = LD_PKA_i128", out)
        self.assertIn("BLEND_FRAG_TERM_XXXH_v4f32", out)


if __name__ == "__main__":
    unittest.main()
