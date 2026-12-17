"""Checkpoint v92 regression tests: ValhallDAGToDAGISel KnownBits/PendingLoads/st.ucvt + Pre-RA FAU/SmallConstProp/GlobalConstProp + T0 trace_shape."""

import glob
import subprocess
import sys
import unittest

from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_allocate_fau,
    run_valhall_global_const_prop,
    run_valhall_small_constant_propagation,
)
from mali_r54p3_cmpbe.verify import trace_shape as ts


def _find_sweep_shader(prefix: str) -> str:
    matches = sorted(glob.glob(f"shaders/sweep-200/{prefix}*.spv"))
    if not matches:
        raise FileNotFoundError(f"No sweep-200 shader matching {prefix}*")
    return matches[0]


class TestV92ISelAndPreRA(unittest.TestCase):
    """Verify v92 fixes for ISel (KnownBits, st.ucvt, PendingLoads), Pre-RA MIR passes, and T0 trace_shape."""

    def _assert_waterfall_exact_through_gcp(self, prefix: str) -> None:
        spv = _find_sweep_shader(prefix)
        proc = subprocess.run(
            [sys.executable, "-m", "mali_r54p3_cmpbe.cli", "--waterfall", "--stop-at", "ValhallGlobalConstProp", spv],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"{spv} failed waterfall through ValhallGlobalConstProp (rc={proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-400:]}",
        )

    def test_ddb2a4a0_exact_through_valhall_global_const_prop(self) -> None:
        """ddb2a4a0 (real-world fragment shader) matches oracle bit-for-bit through ValhallGlobalConstProp."""
        self._assert_waterfall_exact_through_gcp("ddb2a4a0")

    def test_d03a8d73_exact_through_valhall_global_const_prop(self) -> None:
        """d03a8d73 (510-line real-world vertex shader) matches oracle bit-for-bit through ValhallGlobalConstProp."""
        self._assert_waterfall_exact_through_gcp("d03a8d73")

    def test_d272acbc_exact_through_valhall_global_const_prop(self) -> None:
        """d272acbc (real-world vertex shader) matches oracle bit-for-bit through ValhallGlobalConstProp."""
        self._assert_waterfall_exact_through_gcp("d272acbc")

    def test_deefe18d_exact_through_valhall_global_const_prop(self) -> None:
        """deefe18d (real-world vertex shader) matches oracle bit-for-bit through ValhallGlobalConstProp."""
        self._assert_waterfall_exact_through_gcp("deefe18d")

    def test_t0_zero_partials_unimplemented_through_valhall_isel(self) -> None:
        """T0 gate: 0 partial/unimplemented passes in LIR, LIR2LLVM, LLVM-NewPM, and ValhallDAGToDAGISel."""
        for prefix in ("d272acbc", "d03a8d73", "ddb2a4a0", "d0fb34a5"):
            spv = _find_sweep_shader(prefix)
            entries = ts.run_tracing_oracle(spv)
            matches = ts.analyze_trace(entries)
            bad = [
                (m.layer, m.pass_name, m.status, len(m.unmodeled_helpers))
                for m in matches
                if (m.layer in ("LIR", "LIR2LLVM", "LLVM-NewPM") or m.pass_name == "ValhallDAGToDAGISel")
                and m.status.lower() in ("partial", "unimplemented")
            ]
            self.assertEqual(bad, [], f"{prefix} has partial/unimplemented passes in T0 scope: {bad}")

    def test_small_const_prop_32768_and_ld_pka_zero_and_0_to_32(self) -> None:
        """ValhallSmallConstantPropagation folds 0..32, 32768, and LD_PKA offset 0."""
        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 20, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 32768, 0, 0\n"
            "  %2:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "  %3:gpregs = MOV_IMM_i32 67108864, 0, 0\n"
            "  %4:gpregs = IADD_u32 %3:gpregs, 0, %0:gpregs, 0, 0\n"
            "  %5:gpregs = AND_i32 %4:gpregs, 0, %1:gpregs, 0, 0\n"
            "  %6:gp128regs = LD_PKA_i128 %2:gpregs, 0, %3:gpregs, 0, 0\n"
            "  STORE_i32 %5:gpregs, 0, %6:gp128regs, 0, 0, 0, 0 :: (store (s32))\n"
            "  C_EOS\n"
            "\n# End machine code for function __start.\n"
        )
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertIn("IADD_u32 %3:gpregs, 0, 20, 0, 0", out)
        self.assertNotIn("IADD_IMM_i32", out)
        self.assertIn("AND_i32 32768, 0, %4:gpregs, 0, 0", out)
        self.assertIn("LD_PKA_i128 0, 0, %3:gpregs, 0, 0", out)

    def test_global_const_prop_msg_pass_weights_and_hole_filling(self) -> None:
        """ValhallGlobalConstProp prioritizes TEX (w=2) over 1-use LD_PKA (w=1) over ALU (w=0) and fills odd $ur holes."""
        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 536936453, 0, 0\n"
            "  %2:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1\n"
            "  %3:gp128regs = TEX_SINGLE_CONV_i128_i64 %2:gp64regs, 0, %2:gp64regs, 0, 0\n"
            "  %4:gpregs = MOV_IMM_i32 67108864, 0, 0\n"
            "  %5:gpregs = MOV_IMM_i32 48, 0, 0\n"
            "  %6:gp128regs = LD_PKA_i128 %5:gpregs, 0, %4:gpregs, 0, 0\n"
            "  %7:gpregs = MOV_IMM_i32 32, 0, 0\n"
            "  %8:gp128regs = LD_PKA_i128 %7:gpregs, 0, %4:gpregs, 0, 0\n"
            "  %9:gp128regs = LD_PKA_i128 0, 0, %4:gpregs, 0, 0\n"
            "  C_EOS\n"
            "\n# End machine code for function __start.\n"
        )
        out, changed = run_valhall_global_const_prop(mir)
        self.assertTrue(changed)
        self.assertIn("$ud1", out)
        self.assertIn("LD_PKA_i128 $ur1, 0, $ur0, 0, 0", out)
        self.assertIn("LD_PKA_i128 $ur4, 0, $ur0, 0, 0", out)

    def test_allocate_fau_fresh_vregs(self) -> None:
        """ValhallAllocateFAU allocates fresh vregs in ascending $urN slot order."""
        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = ALLOCATE_FAU_i32 4, 20, 4\n"
            "  %1:gpregs = ALLOCATE_FAU_i32 4, 12, 4\n"
            "  %2:gpregs = FADD_f32 %0:gpregs, 0, %1:gpregs, 0, 0\n"
            "  C_EOS\n"
            "\n# End machine code for function __start.\n"
        )
        out, changed = run_valhall_allocate_fau(mir)
        self.assertTrue(changed)
        self.assertIn("%3:gpregs = MOV_i32 $ur0, 0, 0", out)
        self.assertIn("%4:gpregs = MOV_i32 $ur1, 0, 0", out)


if __name__ == "__main__":
    unittest.main()
