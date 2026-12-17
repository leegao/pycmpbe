"""Regression tests for Checkpoint v121 pre-RA scheduler and trace_shape fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import _schedule_region_pre_ra
from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineInstr, MachineOperand
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


def _mi(
    opcode: str,
    defs: list[tuple[str, str]] | None = None,
    uses: list[tuple[str, str]] | None = None,
    mem: str = "",
) -> MachineInstr:
    return MachineInstr(
        opcode=opcode,
        defs=[
            MachineOperand(
                kind="vreg" if t.startswith("%") else "physreg",
                text=t,
                reg_class=rc,
            )
            for t, rc in (defs or [])
        ],
        uses=[
            MachineOperand(
                kind="vreg" if t.startswith("%") else ("physreg" if t.startswith("$") else "imm"),
                text=t,
                reg_class=rc,
            )
            for t, rc in (uses or [])
        ],
        mem_operands=mem,
    )


class TestV121Fixes(unittest.TestCase):
    def test_store_precedes_atest_in_pre_ra_dag(self) -> None:
        """ATEST must not hoist above an earlier STORE_* in the same basic block."""
        st = _mi(
            "STORE_i32",
            uses=[("%1", "gp32regs"), ("%2", "gp64regs")],
            mem=":: (store (s32) into %ir.p, addrspace 1)",
        )
        alu = _mi("FADD_f32", defs=[("%3", "gp32regs")], uses=[("%4", "gp32regs"), ("%5", "gp32regs")])
        atest = _mi("ATEST_XXHX", uses=[("%3", "gp32regs")])
        out = _schedule_region_pre_ra([st, alu, atest])
        ops = [m.opcode for m in out]
        self.assertLess(ops.index("STORE_i32"), ops.index("ATEST_XXHX"))

    def test_post_atest_ld_var_not_sunk_after_pending_dep_cleared(self) -> None:
        """Once all ATEST/DISCARD ops are scheduled, remaining LD_VAR_* ops should not receive stale dep_boost=-1."""
        atest = _mi("ATEST_XXHX", uses=[("%1", "gp32regs")])
        ld_var = _mi("LD_VAR_IMM_f32_v1", defs=[("%2", "gp32regs")])
        alu = _mi("FADD_f32", defs=[("%3", "gp32regs")], uses=[("%4", "gp32regs"), ("%5", "gp32regs")])
        out = _schedule_region_pre_ra([atest, ld_var, alu])
        ops = [m.opcode for m in out]
        self.assertEqual(ops[0], "ATEST_XXHX")
        self.assertLess(ops.index("LD_VAR_IMM_f32_v1"), ops.index("FADD_f32"))

    def test_live_in_vregs_prevent_false_low_pressure_in_non_entry_block(self) -> None:
        """Non-entry blocks with >= 7 live-in vregs must not falsely trigger live_regs < 7 customTryCandidate."""
        ld_root = _mi("LD_VAR_IMM_f32_v1", defs=[("%20", "gp32regs")], uses=[("%10", "gp32regs"), ("%11", "gp32regs")])
        u1 = _mi("FMUL_f32", defs=[("%21", "gp32regs")], uses=[("%12", "gp32regs"), ("%13", "gp32regs")])
        u2 = _mi("FADD_f32", defs=[("%22", "gp32regs")], uses=[("%21", "gp32regs"), ("%14", "gp32regs")])
        tex = _mi(
            "TEX_SINGLE_NOCONV_f32_v4",
            defs=[("%23", "gp128regs")],
            uses=[("%22", "gp32regs"), ("%15", "gp32regs"), ("%16", "gp32regs"), ("%17", "gp32regs")],
        )
        out = _schedule_region_pre_ra([ld_root, u1, u2, tex], has_blend_term=True)
        self.assertEqual(out[0].opcode, "LD_VAR_IMM_f32_v1")

    def test_trace_shape_specs_cover_v121_helpers(self) -> None:
        """PassShapeSpecs should include MachineScheduler, PostMachineScheduler, and ValhallUnspiller helpers."""
        ms_helpers = KNOWN_PASS_SHAPES["MachineScheduler"].expected_helpers
        self.assertIn("MachineScheduler::createMachineScheduler", ms_helpers)
        self.assertIn("Valhall::ValhallPreRASchedulingStrategy::finishSchedule", ms_helpers)

        pms_helpers = KNOWN_PASS_SHAPES["PostMachineScheduler"].expected_helpers
        self.assertIn("PostMachineScheduler::runOnMachineFunction", pms_helpers)
        self.assertIn("Valhall::createValhallPostMachineScheduler", pms_helpers)

        vu_helpers = KNOWN_PASS_SHAPES["ValhallUnspiller"].expected_helpers
        self.assertIn("ValhallUnspiller::getRegisterUsage", vu_helpers)
        self.assertIn("ValhallUnspiller::adjustToMatchingRegMode", vu_helpers)
        self.assertIn("ValhallUnspiller::tryAllocateReg", vu_helpers)


if __name__ == "__main__":
    unittest.main()
