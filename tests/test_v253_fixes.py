"""Unit tests for Checkpoint v253 fixes:
- DummyModulePass: op_166 (-1.0, 1.0) FMF strip gated by 'no_fmf' tag (6d99fb38 vs cd5fb50f)
- ValhallSmallConstantPropagation:
  - FMUL_RSCALE_f32 folds direct 32-bit FAU floats (1.0f, 2.0f) but NOT fp16-widened floats (0.25f, 4.0f, 8.0f)
  - IADD_u32 folds all 32-bit FAU table unsigned byte lanes (e.g. 204 / 0xCC from 0x3DCCCCCD)
  - AND_i32 -> AND_v2i16 for v2u8->v2u16 byte pairs from a single FAU constant (e.g. 0x00800000)
  - CSEL_f32 dead MOV_IMM_i32 keep-alive restricted to cval==0 and preserved in-place without reordering
- ValhallFinalize:
  - _reg_h_range covers all Valhall wide GP tuples ($sep, $t, $s=12 halfregs, $o, $hp) so killed flags stay accurate
  - SWZ_HH_v2i16 -> SWZ_v2i16 places H10 swap (130) on src_mod and dst half on instr_mod
  - F32_TO_F16_HX -> V2F32_TO_V2F16 (preserving killed on duplicated src0) and FMUL_XXH_f32 -> FMUL_f32
"""

import unittest

from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_valhall_small_constant_propagation
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_valhall_finalize,
    unpack_valhall_mods,
)


def _wrap_mir(body_lines: list[str], *, no_vregs: bool = False, liveins: str = "$r0, $r1") -> str:
    props = "isSSA: false, noVRegs: true" if no_vregs else "isSSA: true, noVRegs: false"
    header = [
        "---",
        "name:            __start",
        f"tracksRegLiveness: true",
        f"body:             |",
        "  bb.0:",
    ]
    if no_vregs:
        header = [
            "# *** IR Dump After ValhallClauseDepAnalysis (ValhallClauseDepAnalysis) ***:",
            "# Machine code for function __start: IsSSA, TracksLiveness, NoVRegs",
            "bb.0:",
            f"  liveins: {liveins}",
        ]
    else:
        header = [
            "# *** IR Dump After DeadMachineInstructionElim (dead-mi-elimination) ***:",
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "bb.0:",
        ]
    return "\n".join(header + ["  " + l for l in body_lines] + ["# End machine code for function __start."]) + "\n"


class TestV253SmallConstantProp(unittest.TestCase):
    def test_fmul_rscale_rejects_fp16_widened_floats_but_folds_direct_fau(self):
        mir = _wrap_mir([
            "%1:gpregs = MOV_IMM_i32 1048576000, 0, 0",   # 0.25f (fp16 widened -> must NOT fold)
            "%2:gpregs = MOV_IMM_i32 1082130432, 0, 0",   # 4.0f (fp16 widened -> must NOT fold)
            "%3:gpregs = MOV_IMM_i32 1065353216, 0, 0",   # 1.0f (direct 32-bit FAU -> MUST fold)
            "%4:gpregs = MOV_IMM_i32 24, 0, 0",
            "%5:gpregs = nnan nsz contract FMUL_RSCALE_f32 %0:gpregs, 0, %1:gpregs, 0, %4:gpregs, 0, 0",
            "%6:gpregs = nnan nsz contract FMUL_RSCALE_f32 %5:gpregs, 0, %2:gpregs, 0, %4:gpregs, 0, 0",
            "%7:gpregs = nnan nsz contract FMUL_RSCALE_f32 %6:gpregs, 0, %3:gpregs, 0, %4:gpregs, 0, 0",
            "RET %7:gpregs",
        ])
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("MOV_IMM_i32 1048576000", out)
        self.assertIn("MOV_IMM_i32 1082130432", out)
        self.assertNotIn("MOV_IMM_i32 1065353216", out)
        self.assertIn("FMUL_RSCALE_f32 %0:gpregs, 0, %1:gpregs", out)
        self.assertIn("FMUL_RSCALE_f32 %5:gpregs, 0, %2:gpregs", out)
        self.assertIn("FMUL_RSCALE_f32 %6:gpregs, 0, 1065353216", out)

    def test_iadd_u32_folds_fau_byte_204(self):
        mir = _wrap_mir([
            "%1:gpregs = MOV_IMM_i32 204, 0, 0",
            "%2:gpregs = IADD_u32 %0:gpregs, 0, %1:gpregs, 0, 0",
            "RET %2:gpregs",
        ])
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("IADD_u32 %0:gpregs, 0, 204, 0, 0", out)
        self.assertNotIn("IADD_IMM_i32", out)

    def test_and_i32_to_and_v2i16_for_0x00800000(self):
        mir = _wrap_mir([
            "%1:gpregs = MOV_IMM_i32 8388608, 0, 0",
            "%2:gpregs = AND_i32 %0:gpregs, 0, %1:gpregs, 0, 0",
            "RET %2:gpregs",
        ])
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("AND_v2i16 8388608, 0, %0:gpregs, 0, 0", out)
        self.assertNotIn("MOV_IMM_i32 8388608", out)

    def test_csel_keep_alive_only_zero_and_preserves_order(self):
        mir = _wrap_mir([
            "%1:gpregs = MOV_IMM_i32 1065353216, 0, 0",
            "%2:gpregs = MOV_IMM_i32 0, 0, 0",
            "%3:gpregs = MOV_IMM_i32 464, 0, 0",
            "%4:gpregs = CSEL_f32 %0:gpregs, 0, %1:gpregs, 0, %1:gpregs, 0, %3:gpregs, 0, 94209",
            "%5:gpregs = CSEL_f32 %0:gpregs, 0, %2:gpregs, 0, %4:gpregs, 0, %2:gpregs, 0, 227329",
            "RET %5:gpregs",
        ])
        out, changed = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(changed)
        # 1.0f (%1) must be erased; 0 (%2) kept alive BEFORE %3 (464)
        self.assertNotIn("MOV_IMM_i32 1065353216", out)
        self.assertIn("MOV_IMM_i32 0, 0, 0", out)
        self.assertLess(out.index("MOV_IMM_i32 0, 0, 0"), out.index("MOV_IMM_i32 464, 0, 0"))


class TestV253ValhallFinalize(unittest.TestCase):
    def test_swz_hh_v2i16_lane_swap_and_dst_mod(self):
        mir = _wrap_mir([
            "$h122 = SWZ_HH_v2i16 $h123, 0, 0",
            "$h121 = SWZ_HH_v2i16 $h120, 0, 0",
            "C_EOS",
        ], no_vregs=True, liveins="$h123, $h120")
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        # h122 (even -> H0 = 129025) from h123 (odd -> H10 swap 130 = 133121 on src)
        self.assertIn("$r61 = SWZ_v2i16", out)
        self.assertIn("133121, 129025", out)
        # h121 (odd -> H1 = 129) from h120 (even -> H10 swap 130 = 133121 on src)
        self.assertIn("$r60 = SWZ_v2i16", out)

    def test_f32_to_f16_hx_and_fmul_xxh_f32(self):
        mir = _wrap_mir([
            "renamable $h12 = F32_TO_F16_HX renamable $r47, 0, 0",
            "renamable $r56 = nnan nsz FMUL_XXH_f32 renamable $r18, 0, renamable $h12, 0, 0",
            "C_EOS",
        ], no_vregs=True, liveins="$r47, $r18")
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        self.assertIn("$r6 = V2F32_TO_V2F16 killed $r47, 0, killed $r47, 0, 129025", out)
        self.assertIn("FMUL_f32", out)
        self.assertIn("$r6, 129025", out)
        self.assertNotIn("F32_TO_F16_HX", out)
        self.assertNotIn("FMUL_XXH_f32", out)

    def test_sep_def_preserves_killed_on_widened_iadd_u64(self):
        mir = _wrap_mir([
            "renamable $d0 = IADD_XXR_u64 $d28, 0, $r54, 0, 0",
            "renamable $sep24 = TEX_DUAL_CONV_i224_i64 $d31, 0, $ud2, 0, 0",
            "renamable $r6 = nnan nsz FMUL_f32 renamable $r54, 0, renamable $r7, 0, 0",
            "C_EOS",
        ], no_vregs=True, liveins="$d28, $r54, $d31, $r7")
        out, changed = run_valhall_finalize(mir, bundled=False)
        self.assertTrue(changed)
        # $sep24 overwrites $r48..$r54, so $d27 ($r54/$r55) is killed at IADD_u64
        self.assertIn("IADD_u64 killed $d28, 0, killed $d27", out)


if __name__ == "__main__":
    unittest.main()
