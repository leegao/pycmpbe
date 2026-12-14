"""Checkpoint v101 regression tests for Valhall pre-RA MIR passes.

Covers:
- ValhallUpdateMode (`0x1fc6310`) barycentric equivalence group ordering and barrier epochs
- ValhallSmallConstantPropagation (`LEA_ATTR` and `LSHIFT_XHX_i32` folding)
- ValhallGlobalConstProp (`0x1e8a4b0`): 64-reg bank isolation, non-evicting pair clone,
  CSEL max-2-FAU limit, Pass-1/Pass-2 partial-fold ordering & sinking, and STORE_ exclusion
- ValhallPropagateOutputModifiers (`0x1ea36a0`): backward FNEG_f32 through multi-use FMUL_f32
- ValhallPropagateInputModifiers (`0x1e95630`): IMUL_XHH_u32, RSHIFT_i32-by-16 high halfreg,
  LSHIFT_XHX_i32, and U8_TO_F32_XH
"""

import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_global_const_prop,
    run_valhall_propagate_input_modifiers,
    run_valhall_propagate_output_modifiers,
    run_valhall_small_constant_propagation,
)

SWEEP_DIR = Path(__file__).resolve().parent.parent / "shaders" / "sweep-200"


def _find_sweep(prefix: str) -> Path | None:
    matches = sorted(SWEEP_DIR.glob(f"{prefix}*.spv"))
    return matches[0] if matches else None


class TestV101MirPassesUnit(unittest.TestCase):
    """Focused unit tests for each lifted v101 compiler rule."""

    def test_small_const_prop_folds_lea_attr_and_lshift_xhx(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 16, 0, 0
  %2:gp96regs = LEA_ATTR %3:gpregs, 0, %0:gpregs, 0, %4:gpregs, 0, 0
  %5:gpregs = nuw LSHIFT_XHX_i32 %6:gp16regs, 0, %1:gpregs, 0, 0
  STORE_i32 %5:gpregs, 0, %2.subreg_0:gp96regs, 0, 0, 0, 0
  C_EOS
"""
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertIn("LEA_ATTR %3:gpregs, 0, 0, 0, %4:gpregs, 0, 0", out)
        self.assertIn("LSHIFT_XHX_i32 %6:gp16regs, 0, 16, 0, 0", out)

    def test_global_const_prop_csel_max_two_fau_and_store_exclusion(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1089146433, 0, 0
  %1:gpregs = CSEL_u32 %2:gpregs, 0, 0, 0, %0:gpregs, 0, 1065353216, 0, 94209
  %3:gpregs = MOV_IMM_i32 1, 0, 0
  STORE_i32 %3:gpregs, 0, %4:gp64regs, 0, 0, 0, 0
  C_EOS
"""
        out, _ = run_valhall_global_const_prop(mir)
        self.assertIn("%0:gpregs = MOV_IMM_i32 1089146433, 0, 0", out)
        self.assertIn("CSEL_u32 %2:gpregs, 0, 0, 0, %0:gpregs, 0, 1065353216, 0, 94209", out)
        self.assertIn("%3:gpregs = MOV_IMM_i32 1, 0, 0", out)
        self.assertIn("STORE_i32 %3:gpregs, 0, %4:gp64regs", out)

    def test_output_modifiers_backward_fneg_through_multi_use_fmul(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %10:gpregs = nnan nsz FMUL_f32 %1:gpregs, 0, %2:gpregs, 0, 0
  %11:gpregs = nnan nsz contract FNEG_f32 %10:gpregs, 0, 0
  %12:gpregs = PSEUDO_FCLAMP_0_1_f32 %11:gpregs
  %13:gpregs = nnan nsz FMA_f32 %10:gpregs, 0, %3:gpregs, 0, %4:gpregs, 0, 0
  C_EOS
"""
        out, changed = run_valhall_propagate_output_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("FNEG_f32", out)
        self.assertIn("FMUL_f32 %1:gpregs, 236545, %2:gpregs, 0, 0", out)
        self.assertIn("FADD_f32 %10:gpregs, 0, 2147483648, 0, 67585", out)
        self.assertIn("FMA_f32 %10:gpregs, 236545, %3:gpregs, 0, %4:gpregs, 0, 0", out)

    def test_input_modifiers_u16_rshift16_lshift_and_u8_to_f32(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %24:gpregs = MOV_IMM_i32 16, 0, 0
  %49:gpregs = U16_TO_U32_XH %41.halfreg_4:gp96regs, 0, 0
  %50:gpregs = nuw IMUL_XHX_u32 %44.halfreg_0:gpregs, 0, %49:gpregs, 0, 0
  %62:gpregs = RSHIFT_i32 %41.subreg_2:gp96regs, 0, %24:gpregs, 0, 0
  %64:gp16regs = IMUL_HHH_v2u16 %44.halfreg_0:gpregs, 0, %62.halfreg_0:gpregs, 0, 0
  %66:gp16regs = IMPLICIT_DEF
  %65:gpregs = REG_SEQUENCE %64:gp16regs, %subreg.halfreg_0, %66:gp16regs, %subreg.halfreg_1
  %68:gpregs = nuw LSHIFT_i32 %65:gpregs, 0, %24:gpregs, 0, 0
  %70:gpregs = RSHIFT_i32 %44:gpregs, 0, %24:gpregs, 0, 0
  %71:gpregs = IMUL_u32 %70:gpregs, 0, %41.subreg_2:gp96regs, 0, 0
  %226:gpregs = U8_TO_U32_XH %220.halfreg_0:gpregs, 0, 0
  %227:gpregs = U32_TO_F32 %226:gpregs, 0, 0
  C_EOS
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertIn("IMUL_XHH_u32 %44.halfreg_0:gpregs, 0, %41.halfreg_4:gp96regs, 0, 0", out)
        self.assertIn("IMUL_HHH_v2u16 %44.halfreg_0:gpregs, 0, %41.halfreg_5:gp96regs, 0, 0", out)
        self.assertIn("LSHIFT_XHX_i32 %64:gp16regs, 0, %24:gpregs, 0, 0", out)
        self.assertIn("IMUL_XHX_u32 %44.halfreg_1:gpregs, 0, %41.subreg_2:gp96regs, 0, 0", out)
        self.assertIn("U8_TO_F32_XH %220.halfreg_0:gpregs, 0, 0", out)


class TestV101SweepExactParity(unittest.TestCase):
    """End-to-end waterfall bit-parity checks through ValhallGlobalConstProp."""

    def test_v101_closed_shaders_exact(self) -> None:
        closed = [
            "d1295a47",  # ValhallGlobalConstProp bank-1 dup + pair-clone + external-use slot
            "d2195b26",  # ValhallUpdateMode + CSEL max-2-FAU
            "d7f24494",  # ValhallGlobalConstProp Pass-2 partial-fold + sinking
            "d114e15c",  # ValhallPropagateOutputModifiers backward FNEG
            "d78867ed",  # ValhallPropagateInputModifiers + LSHIFT_XHX + STORE_ exclusion
            "d0e74f88",  # ValhallUpdateMode + LEA_ATTR small-const
        ]
        for prefix in closed:
            spv = _find_sweep(prefix)
            if spv is None:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            with self.subTest(shader=prefix):
                rep = compare_waterfall(str(spv), stop_at="ValhallGlobalConstProp")
                first_diff = next((c for c in rep.comparisons if not c.matched), None)
                self.assertIsNone(
                    first_diff,
                    f"{prefix} diverged at {first_diff.pass_name if first_diff else ''}",
                )


if __name__ == "__main__":
    unittest.main()
