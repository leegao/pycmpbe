"""Unit tests for Checkpoint v184 MIR, ISel, and RAGreedy parity fixes."""
import unittest

from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _VALHALL_SMALL_CONST_32,
    run_valhall_global_const_prop,
    run_valhall_propagate_input_modifiers,
    run_valhall_tex_combine,
    run_valhall_update_mode,
)


class TestCheckpointV184Fixes(unittest.TestCase):
    def test_small_const_32_includes_neg_quarter(self) -> None:
        # -0.25f = 0xBE800000 is encoded as an inline Valhall small constant.
        self.assertIn(0xBE800000, _VALHALL_SMALL_CONST_32)

    def test_propagate_input_modifiers_fabs_all_or_nothing(self) -> None:
        # libGLES_mali.so 0x1e95bf0 aborts without committing if any use of
        # FABS_f32 cannot absorb the abs modifier (e.g. COPY/PHI/REG_SEQUENCE).
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gpregs = FABS_f32 %0:gpregs, 0, 0
  %2:gpregs = FMUL_f32 %1:gpregs, 0, %0:gpregs, 0, 0
  %3:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %2:gpregs, %subreg.subreg_1
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertFalse(changed)
        self.assertIn("FABS_f32", out)

    def test_update_mode_ignores_tex_gradient_in_tex_user_bits(self) -> None:
        # ValhallUpdateMode::getTotalBitsFromTexUsers (0x1fc8a70) only counts
        # TEX_SINGLE/TEX_DUAL (base opcode 0xd8/0xd9), excluding TEX_GRADIENT_*.
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gp16hiregs = COPY $h123
  %1:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 0, 0, 11, 0, 39668370194436
  %2:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 1, 0, 11, 0, 39668370194436
  %3:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 2, 0, 11, 0, 39668370194436
  %4:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 3, 0, 11, 0, 39668370194436
  %5:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 4, 0, 11, 0, 39668370194436
  %6:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 5, 0, 11, 0, 39668370194436
  %7:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 6, 0, 11, 0, 39668370194436
  %8:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 7, 0, 11, 0, 39668370194436
  %9:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 8, 0, 11, 0, 39668370194436
  %10:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 9, 0, 11, 0, 39668370194436
  %11:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 10, 0, 11, 0, 39668370194436
  %12:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 11, 0, 11, 0, 39668370194436
  %13:gp128regs = TEX_GRADIENT_NOCONV_i128_i64 %1:gp64regs, 0, $ud0, 0, 0
  %14:gpregs = LD_VAR_SPECIAL_W_f32 %0:gp16hiregs, 0, 0, 0, 0
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_update_mode(mir)
        self.assertTrue(changed)
        # 12 * 64 = 768 < 819.2 (TEX_GRADIENT 128b excluded) -> LD_VAR_IMM_W stays before SPECIAL
        self.assertLess(out.index("LD_VAR_IMM_W_XHXX_v2f32"), out.index("LD_VAR_SPECIAL_W_f32"))

    def test_tex_combine_skips_dual_fusion_above_27_tex(self) -> None:
        # max-tex-before-disabling-fusion default = 27 (0x1b at 0x24d341c).
        lines = [
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "bb.0 (%ir-block.0):",
            "  %0:gp64regs = COPY $d0",
        ]
        for i in range(28):
            lines.append(
                f"  %{i + 1}:gp128regs = TEX_SINGLE_NOCONV_i128_i64 %0:gp64regs, 0, $ud{i % 4}, 0, 172056578"
            )
        lines.extend(["  C_EOS", "# End machine code for function __start."])
        out, changed = run_valhall_tex_combine("\n".join(lines) + "\n")
        self.assertFalse(changed)
        self.assertNotIn("TEX_DUAL", out)

    def test_global_const_prop_evicts_unused_bank0_partner_slot(self) -> None:
        # When an LD_PKA partner crosses from bank 0 ($ur63) to bank 1 ($ur64/$ur65)
        # and has no bank-0 uses left, $ur63 is freed for subsequent bank-0 constants.
        lines = [
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "bb.0 (%ir-block.0):",
            "  %0:gpregs = MOV_IMM_i32 67108864, 0, 0",
        ]
        # Fill $ur1..$ur62 with 62 LD_PKA offsets paired with %0 ($ur0)
        for i in range(1, 63):
            lines.append(f"  %{i}:gpregs = MOV_IMM_i32 {i * 4}, 0, 0")
            lines.append(f"  %{100 + i}:gpregs = LD_PKA_i32 %{i}:gpregs, 0, %0:gpregs, 0, 0")
        # Next pair: %200 (would take $ur63) + %201 (crosses into $ur64 -> clones %200 to $ur65)
        lines.append("  %200:gpregs = MOV_IMM_i32 1040187396, 0, 0")
        lines.append("  %201:gpregs = MOV_IMM_i32 9999, 0, 0")
        lines.append("  %202:gp64regs = LD_PKA_i64 %201:gpregs, 0, %200:gpregs, 0, 0")
        # Following bank-0 LD_PKA paired with %0 ($ur0) should reuse freed $ur63
        lines.append("  %203:gpregs = MOV_IMM_i32 8888, 0, 0")
        lines.append("  %204:gpregs = LD_PKA_i32 %203:gpregs, 0, %0:gpregs, 0, 0")
        lines.extend(["  C_EOS", "# End machine code for function __start."])
        out, changed = run_valhall_global_const_prop("\n".join(lines) + "\n")
        self.assertTrue(changed)
        self.assertIn("%204:gpregs = LD_PKA_i32 $ur63, 0, $ur0, 0, 0", out)


if __name__ == "__main__":
    unittest.main()
