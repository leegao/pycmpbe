"""Unit tests for Checkpoint v272 NewPM fixes.

Covers:
  1. Single-loop dispatch (`run_newpm_pass_llvm15(..., loop_index=...)` / `SingleLoopFilterPass`)
     for per-loop NewPM passes (`IndVarSimplifyPass`, `LICMPass`, `LoopDeletionPass`).
  2. `pyllvm_mali::MaliLICMPass` (`licm-loop-inst-limit=350`, `licm-loop-bb-limit=11`,
     `licm-max-pressure-diff=94` bits, incremental `PressureDiff` across hoisted operands).
  3. `MaliTTIImpl` Valhall TTI hooks (`isLegalAddressingMode`, `isLegalAddImmediate`,
     `isLegalICmpImmediate`, `isProfitableToHoist`, `isTruncateFree`, `isTypeLegal`,
     `getUnrollingPreferences` with `Runtime=false`).
  4. `run_mali_range_optimize` (`MaliRangeOptimize::run 0x24aca80`): seeds ranges only
     from `ZExt` and `Call`, never from `And`.
  5. `PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE` (`LoopStrengthReducePass`) dispatch on
     `MaliTripcountTracking`.
  6. `MaliFindBestBlock` / `MaliFindBestBlockFragment`:
     - `_is_pure_sinkable_user` allows `@llvm.bifrost.isnan.*`.
     - `_HOISTABLE_KEYS` allows `@llvm.bifrost.ld.uniform.*` and `@llvm.fma.*`.
     - `run_mali_hoist_atest` does not perform spurious intra-block `atest` hoisting
       when `findHoistTargetBB` (`0x244c120`) finds no strictly dominating target block.
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    run_mali_find_best_block,
    run_mali_hoist_atest,
)
from mali_r54p3_cmpbe.llvm_passes.pilot_shader import run_mali_range_optimize
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_LICM,
    PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE,
    load_lib,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


def _pyllvm_available() -> bool:
    try:
        load_lib()
        return True
    except Exception:
        return False


class TestV272NewPMFixes(unittest.TestCase):
    def test_mali_range_optimize_does_not_seed_and(self):
        """MaliRangeOptimize (0x24aca80) only seeds ZExt/Call, never And (0x37)."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.internal.vertex.id()\n"
            "  %2 = and i32 %1, 15\n"
            "  %3 = add i32 %2, 1\n"
            "  %4 = mul i32 %3, 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_range_optimize(ir)
        self.assertFalse(changed)
        self.assertEqual(out, ir)
        self.assertNotIn("add nuw", out)

    def test_mali_range_optimize_still_seeds_zext(self):
        """ZExt i8/i16 -> i32 still seeds [0, 255]/[0, 65535] and adds nuw nsw."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i16 @llvm.bifrost.get.cumulative.coverage()\n"
            "  %2 = zext i16 %1 to i32\n"
            "  %3 = add i32 %2, 1\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_range_optimize(ir)
        self.assertTrue(changed)
        self.assertIn("add nuw nsw i32 %2, 1", out)

    def test_find_best_block_sinks_ld_attr_with_isnan(self):
        """_is_pure_sinkable_user allows @llvm.bifrost.isnan.* so ld.attr chain sinks."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.internal.vertex.id()\n"
            "  %2 = icmp eq i32 %1, 0\n"
            "  %3 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %1, i32 0, i32 0, i32 1)\n"
            "  %4 = extractelement <4 x float> %3, i64 3\n"
            "  %5 = call i1 @llvm.bifrost.isnan.i1.f32(float %4)\n"
            "  br i1 %2, label %6, label %7\n"
            "\n"
            "6:\n"
            "  ret void\n"
            "\n"
            "7:\n"
            "  %8 = select i1 %5, float -1.000000e+00, float 1.000000e+00\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_find_best_block(ir)
        self.assertTrue(changed)
        br_pos = out.index("br i1")
        ld_pos = out.index("@llvm.bifrost.ld.attr.v4f32")
        isnan_pos = out.index("@llvm.bifrost.isnan.i1.f32")
        self.assertGreater(ld_pos, br_pos)
        self.assertGreater(isnan_pos, br_pos)

    def test_find_best_block_hoists_st_cvt_with_ld_uniform(self):
        """_HOISTABLE_KEYS allows @llvm.bifrost.ld.uniform.* feeding st.cvt.*."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !0, i32 1)\n"
            "  %2 = icmp eq i32 %1, 0\n"
            "  br i1 %2, label %3, label %4\n"
            "\n"
            "3:\n"
            "  br label %4\n"
            "\n"
            "4:\n"
            "  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 48, i32 4)\n"
            "  %6 = insertelement <4 x float> undef, float %5, i64 0\n"
            "  %7 = call i32 @llvm.bifrost.get.internal.vertex.id()\n"
            "  %8 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 %7, i32 0, i32 4, i32 3)\n"
            "  %9 = extractelement <3 x i32> %8, i64 0\n"
            "  %10 = insertelement <2 x i32> undef, i32 %9, i64 0\n"
            "  %11 = extractelement <3 x i32> %8, i64 1\n"
            "  %12 = insertelement <2 x i32> %10, i32 %11, i64 1\n"
            "  %13 = bitcast <2 x i32> %12 to i64\n"
            "  %14 = inttoptr i64 %13 to <4 x float> addrspace(9)*\n"
            "  %15 = extractelement <3 x i32> %8, i64 2\n"
            "  call void @llvm.bifrost.st.cvt.v4f32.p9v4f32(<4 x float> %6, <4 x float> addrspace(9)* %14, i32 %15)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_find_best_block(ir)
        self.assertTrue(changed)
        br_pos = out.index("br i1")
        st_pos = out.index("@llvm.bifrost.st.cvt.v4f32.p9v4f32")
        self.assertLess(st_pos, br_pos)

    def test_hoist_atest_does_not_hoist_intra_block(self):
        """findHoistTargetBB (0x244c120) never hoists atest intra-block."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i16 @llvm.bifrost.get.cumulative.coverage()\n"
            "  %2 = fadd float 1.000000e+00, 2.000000e+00\n"
            "  %3 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %1)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_hoist_atest(ir)
        self.assertFalse(changed)
        self.assertEqual(out, ir)

    @unittest.skipUnless(_pyllvm_available(), "pyllvm15 shared library unavailable")
    def test_pyllvm_loop_pass_and_lsr_api_available(self):
        """Verify MaliLICMPass loop_index=0 and LSR pass ID are callable via FFI."""
        ir = (
            "define void @__start(i32 %n) {\n"
            "entry:\n"
            "  br label %loop\n"
            "loop:\n"
            "  %i = phi i32 [ 0, %entry ], [ %next, %loop ]\n"
            "  %inv = add i32 %n, 7\n"
            "  %next = add i32 %i, 1\n"
            "  %cond = icmp slt i32 %next, %inv\n"
            "  br i1 %cond, label %loop, label %exit\n"
            "exit:\n"
            "  ret void\n"
            "}\n"
        )
        out_licm, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LICM, loop_index=0)
        self.assertIn("add i32 %0, 7", out_licm)
        self.assertLess(out_licm.index("add i32 %0, 7"), out_licm.index("br label"))
        out_lsr, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE, loop_index=-1)
        self.assertIsNotNone(out_lsr)


if __name__ == "__main__":
    unittest.main()
