import unittest

from mali_r54p3_cmpbe.llvm import (
    LLVM15Runtime,
    get_mir_pass,
    list_mir_passes,
)
from mali_r54p3_cmpbe.mir import (
    MachineInstr,
    MachineOperand,
    MachineSchedulerFFIAdapter,
    clip_lane_mask,
    full_lane_mask,
    operand_lane_mask,
)


class TestLLVMMIRModules(unittest.TestCase):
    def test_llvm15_headers_discovered_and_version_15(self):
        rt = LLVM15Runtime()
        self.assertTrue(rt.has_headers)
        self.assertIsNotNone(rt.config)
        self.assertEqual(rt.config.version_major, 15)
        self.assertTrue(rt.has_header("llvm/CodeGen/MachineScheduler.h"))
        self.assertTrue(rt.has_header("llvm/CodeGen/RegisterPressure.h"))

    def test_mir_pass_catalog_headers_exist(self):
        rt = LLVM15Runtime()
        passes = list_mir_passes()
        self.assertGreaterEqual(len(passes), 5)
        ms = get_mir_pass("MachineScheduler")
        self.assertIsNotNone(ms)
        self.assertEqual(ms.stage, "pre_ra")
        for desc in passes:
            self.assertTrue(
                rt.has_header(desc.llvm_header),
                f"Missing header {desc.llvm_header} for {desc.name}",
            )

    def test_clipped_lane_masks(self):
        self.assertEqual(full_lane_mask("gp16regs"), 0x1)
        self.assertEqual(full_lane_mask("gpregs"), 0x3)
        self.assertEqual(full_lane_mask("gp64regs"), 0xF)
        self.assertEqual(full_lane_mask("gp128regs"), 0xFF)
        self.assertEqual(clip_lane_mask(0xFFFF, "gpregs"), 0x3)

        op_full = MachineOperand(kind="vreg", vreg=1, reg_class="gpregs", is_def=True)
        op_sub = MachineOperand(
            kind="vreg", vreg=2, reg_class="gp128regs", subreg="subreg_2", is_def=True
        )
        self.assertEqual(operand_lane_mask(op_full), 0x3)
        self.assertEqual(operand_lane_mask(op_sub), 0x30)

    def test_scheduler_ffi_adapter_roundtrip(self):
        adapter = MachineSchedulerFFIAdapter()
        instrs = [
            MachineInstr(opcode="MOV_IMM_i32"),
            MachineInstr(opcode="FADD_f32"),
            MachineInstr(opcode="FMA_f32"),
        ]
        outcome = adapter.schedule_region(instrs, pset_limit_fn=lambda _p: 126)
        self.assertEqual(outcome.order, [0, 1, 2])
        self.assertEqual(outcome.pset_limit, 126)
        self.assertEqual(len(outcome.instrs), 3)
        self.assertEqual(outcome.backend, "llvm-15")


if __name__ == "__main__":
    unittest.main()
