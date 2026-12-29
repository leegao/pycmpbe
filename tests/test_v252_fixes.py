"""Unit tests for Checkpoint v252 fixes.

Covers:
1. ValhallPropagateInputModifiers: `FABS_f32` -> `FRSQ_f32` (abs mod 7169) (`6c28748c`, `fec86596`).
2. ValhallPropagateInputModifiers: `FNEG_f32` -> `FRCP_f32` / `DISCARD_f32` (neg mod 236545) (`272853fd`, `13f0464e`).
3. ValhallPropagateInputModifiers: `U16_TO_U32_XH` -> `IADD_u32` slot 1 -> `IADD_XXH_u32` (`22111d7a`).
4. ValhallSmallConstantPropagation: `FMUL_RSCALE_f32` inline constant folding (`84cfbdb8`).
5. ValhallSmallConstantPropagation: `0xC0490FDB` (-pi) in `FMA_f32` and `0xC2480000` (-50.0f) in `FMAX_f32`/`FADD_f32` (`822f6450`, `c90dc5b5`).
6. ValhallSmallConstantPropagation: `CSEL_u32` skips folding small int (1..32) with unfoldable `STORE_i32` use while still folding `0x3F800000` (`3c13bd27`, `e7744e5f`).
7. ValhallDAGToDAGISel: `CSEL_HHHHH_v2u16` CSEs `MOV_IMM_HX_v2i16` per MBB via `("f16_splat", splat)` (`41235372`, `b56d16b7`).
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_propagate_input_modifiers,
    run_valhall_small_constant_propagation,
)


class TestV252Fixes(unittest.TestCase):
    def test_propagate_input_modifiers_fabs_frsq(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gpregs = nnan nsz contract FABS_f32 %0:gpregs, 0, 0
  %2:gpregs = nnan nsz contract FRSQ_f32 %1:gpregs, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("FABS_f32", out)
        self.assertIn("FRSQ_f32 %0:gpregs, 7169, 0", out)

    def test_propagate_input_modifiers_fneg_frcp_and_discard(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = nnan nsz contract FNEG_f32 %0:gpregs, 0, 0
  %3:gpregs = nnan nsz FRCP_f32 %2:gpregs, 0, 0
  DISCARD_f32 %1:gpregs, 0, %2:gpregs, 0, 227329
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("FNEG_f32", out)
        self.assertIn("FRCP_f32 %0:gpregs, 236545, 0", out)
        self.assertIn("DISCARD_f32 %1:gpregs, 0, %0:gpregs, 236545, 227329", out)

    def test_propagate_input_modifiers_iadd_xxh_u32(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gp16regs = COPY $h120
  %1:gpregs = COPY $r0
  %2:gpregs = U16_TO_U32_XH %0:gp16regs, 0, 0
  %3:gpregs = IADD_u32 %1:gpregs, 0, %2:gpregs, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("U16_TO_U32_XH", out)
        self.assertIn("IADD_XXH_u32 %1:gpregs, 0, %0:gp16regs, 0, 0", out)

    def test_small_const_prop_fmul_rscale_and_neg_fp_consts(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = MOV_IMM_i32 1112014848, 0, 0
  %3:gpregs = nnan nsz contract FMUL_RSCALE_f32 %0:gpregs, 0, %2:gpregs, 0, %1:gpregs, 0, 0
  %4:gpregs = MOV_IMM_i32 3226013659, 0, 0
  %5:gpregs = nnan nsz FMA_f32 %0:gpregs, 0, %1:gpregs, 0, %4:gpregs, 0, 0
  %6:gpregs = MOV_IMM_i32 3259498496, 0, 0
  %7:gpregs = FMAX_f32 %0:gpregs, 0, %6:gpregs, 0, 0
  %8:gp64regs = COPY $d1
  STORE_i32 %3:gpregs, 0, %8:gp64regs, 0, 0, 0, 0
  STORE_i32 %5:gpregs, 0, %8:gp64regs, 0, 0, 0, 0
  STORE_i32 %7:gpregs, 0, %8:gp64regs, 0, 0, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("FMUL_RSCALE_f32 %0:gpregs, 0, 1112014848, 0, %1:gpregs, 0, 0", out)
        self.assertIn("FMA_f32 %0:gpregs, 0, %1:gpregs, 0, 3226013659, 0, 0", out)
        self.assertIn("FMAX_f32 %0:gpregs, 0, 3259498496, 0, 0", out)

    def test_small_const_prop_csel_unfoldable_small_int_vs_one_f32(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gp64regs = COPY $d1
  %3:gpregs = MOV_IMM_i32 1, 0, 0
  STORE_i32 %3:gpregs, 0, %2:gp64regs, 0, 0, 0, 0
  %4:gpregs = CSEL_u32 %0:gpregs, 0, 0, 0, %1:gpregs, 0, %3:gpregs, 0, 94209
  %5:gpregs = MOV_IMM_i32 1065353216, 0, 0
  STORE_i32 %5:gpregs, 0, %2:gp64regs, 0, 0, 0, 0
  %6:gpregs = CSEL_u32 %0:gpregs, 0, 0, 0, %1:gpregs, 0, %5:gpregs, 0, 94209
  STORE_i32 %4:gpregs, 0, %2:gp64regs, 0, 0, 0, 0
  STORE_i32 %6:gpregs, 0, %2:gp64regs, 0, 0, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        # Small int 1 used by STORE_i32 stays as %3:gpregs; 1.0f (0x3F800000) still folds.
        self.assertIn("CSEL_u32 %0:gpregs, 0, 0, 0, %1:gpregs, 0, %3:gpregs, 0, 94209", out)
        self.assertIn("CSEL_u32 %0:gpregs, 0, 0, 0, %1:gpregs, 0, 1065353216, 0, 94209", out)

    def test_isel_csel_hhhhh_cse_mov_imm_hx(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 1
  %3 = icmp eq i32 %1, 2
  %4 = select i1 %2, half 0xH3C00, half 0xH0000
  %5 = select i1 %3, half 0xH3C00, half %4
  %6 = fpext half %5 to float
  %7 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %8 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %7)
  call void @llvm.bifrost.blend.v4f32(float %6, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00, i32 0, i16 %8, i32 0)
  ret void
}
"""
        mir, changed = run_valhall_dag_to_dag_isel(ir)
        self.assertTrue(changed)
        self.assertEqual(mir.count("MOV_IMM_HX_v2i16 1006648320, 0, 0"), 1)
        self.assertEqual(mir.count("CSEL_HHHHH_v2u16"), 2)


if __name__ == "__main__":
    unittest.main()
