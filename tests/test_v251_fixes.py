"""Unit tests for Checkpoint v251 fixes.

Covers:
1. MaliIC `_replace_ssa` in-place mutation + `_simplify_bool_identities` live index scan
   (eliminates dangling SSA reference bug on chained `and i1 %x, true` -> `or i1 %y, false`).
2. ValhallDAGToDAGISel `sext i1 -> i16` via `.halfreg_0` copy (`c294a403`).
3. ValhallDAGToDAGISel `@llvm.bifrost.delta.{x,y}.coarse.f32` -> `CLPER_NO_SE` + `FNEG_f32` + `FADD_f32`,
   plus `CLPER_NO_SE` small-constant folding in `ValhallSmallConstantPropagation` (`d39c07f0`).
4. ValhallDAGToDAGISel `FCMP_AND_f32` gp16 guard + `REG_SEQUENCE` widening in `AND_i32` +
   `ValhallPropagateInputModifiers` `REG_SEQUENCE -> AND_XHX_i32` folding (`1c340163`).
5. MaliFindBestBlockFragment `sinkArith` when `atest` does not hoist (`Blocks.size() == 2`)
   and pure `get.buffer.of` / `ld.var` / `texture.conv` sinking (`35cd2f91`, `42001247`).
6. ValhallFinalize `ForceWaitAll` guard before `BLEND_FRAG_TERM_` when predecessors are all
   blend/call/atest with no non-blend async ops in flight (`59a67003`).
7. ValhallGlobalConstProp Pass-1-before-Pass-2 priority on `CSEL_*` with 1 inline imm (`0a44cb95`).
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_mali_hoist_atest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import _simplify_bool_identities
from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_finalize
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_global_const_prop,
    run_valhall_propagate_input_modifiers,
    run_valhall_small_constant_propagation,
)


class TestV251Fixes(unittest.TestCase):
    def test_mali_ic_bool_chain_no_dangling_ssa(self) -> None:
        lines = [
            "  %1 = icmp eq i32 %0, 0",
            "  %2 = and i1 %1, true",
            "  %3 = or i1 %2, false",
            "  br i1 %3, label %4, label %5",
        ]
        out, changed = _simplify_bool_identities(lines)
        self.assertTrue(changed)
        joined = "\n".join(out)
        self.assertIn("br i1 %1, label %4, label %5", joined)
        self.assertNotIn("%2", joined)
        self.assertNotIn("%3", joined)

    def test_isel_sext_i1_to_i16(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp ne i32 %1, 0
  %3 = sext i1 %2 to i16
  %4 = zext i16 %3 to i32
  %5 = bitcast i32 %4 to float
  %6 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %7 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %6)
  call void @llvm.bifrost.blend.v4f32(float %5, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00, i32 0, i16 %7, i32 0)
  ret void
}
"""
        mir, changed = run_valhall_dag_to_dag_isel(ir)
        self.assertTrue(changed)
        self.assertIn(".halfreg_0:gpregs", mir)
        self.assertIn("U16_TO_U32_XH", mir)

    def test_isel_delta_coarse_and_small_const_prop(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call nsz contract malinnan float @llvm.bifrost.delta.x.coarse.f32(float %1)
  %3 = call nsz contract malinnan float @llvm.bifrost.delta.y.coarse.f32(float %2)
  %4 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %5 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %4)
  call void @llvm.bifrost.blend.v4f32(float %3, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00, i32 0, i16 %5, i32 0)
  ret void
}
"""
        mir, changed = run_valhall_dag_to_dag_isel(ir)
        self.assertTrue(changed)
        self.assertEqual(mir.count("CLPER_NO_SE"), 4)
        self.assertIn("MOV_IMM_i32 1, 0, 0", mir)
        self.assertIn("MOV_IMM_i32 2, 0, 0", mir)
        self.assertIn("MOV_IMM_i32 0, 0, 0", mir)
        mir_scp, scp_ch = run_valhall_small_constant_propagation(mir, bundled=False)
        self.assertTrue(scp_ch)
        self.assertIn("CLPER_NO_SE", mir_scp)
        self.assertIn(", 0, 1, 0, 330753", mir_scp)
        self.assertIn(", 0, 2, 0, 330753", mir_scp)
        self.assertIn(", 0, 0, 0, 330753", mir_scp)

    def test_propagate_input_modifiers_reg_sequence_and_xhx(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gp16loregs = COPY $h120
  %1:gpregs = COPY $r0
  %2:gp16regs = IMPLICIT_DEF
  %3:gpregs = REG_SEQUENCE %0:gp16loregs, %subreg.halfreg_0, %2:gp16regs, %subreg.halfreg_1
  %4:gpregs = AND_i32 %1:gpregs, 0, %3:gpregs, 0, 0
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertIn("AND_XHX_i32 %0:gp16loregs, 0, %1:gpregs, 0, 0", out)
        self.assertNotIn("REG_SEQUENCE", out)

    def test_find_best_block_fragment_sink_arith_without_hoist(self) -> None:
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.get.buffer.of(metadata !1, i32 1)
  %2 = call i32 @llvm.bifrost.get.buffer.of(metadata !2, i32 1)
  %3 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)
  %5 = fcmp ogt float %4, 0.000000e+00
  br i1 %5, label %6, label %7

6:                                                ; preds = %0
  ret void

7:                                                ; preds = %0
  %8 = call float @llvm.bifrost.ld.uniform.f32(i32 %2, i32 4, i32 4)
  %9 = fptrunc float %8 to half
  %10 = call i16 @llvm.bifrost.atest.f16(half %9, i16 %3)
  ret void
}
"""
        out, changed = run_mali_hoist_atest(ir)
        self.assertTrue(changed)
        # !2 is only used in block 7 and should be sunk past the branch into block 7
        entry_part = out.split("br i1")[0]
        self.assertIn("metadata !1", entry_part)
        self.assertNotIn("metadata !2", entry_part)
        self.assertIn("metadata !2", out.split("br i1")[1])

    def test_valhall_finalize_no_spurious_wait_all_after_blend(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness, NoVRegs
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $q0, $r60, $h123
  BLEND_FRAG_TERM_v4f32 killed renamable $q0, 0, $blenddescriptor3, 0, %bb.2, 0, $r60, 0, 82461941763, implicit renamable $h123 :: (store (s8) into Dependency)
bb.1 (%ir-block.0):
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  liveins: $r60, $r54
  CALL_NOSTACK $blenddescriptor3w1, 0, 0, implicit killed $r54
bb.2 (%ir-block.0):
  liveins: $r60, $h123
  $r0 = MOV_IMM_i32 0, 0, 0
  $r1 = MOV_IMM_i32 0, 0, 0
  $r2 = MOV_IMM_i32 0, 0, 0
  $r3 = MOV_IMM_i32 0, 0, 0
  BLEND_FRAG_TERM_v4f32 killed renamable $q0, 0, $blenddescriptor5, 0, %bb.2, 0, $r60, 0, 82461941763, implicit renamable $h123 :: (store (s8) into Dependency)
# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        self.assertIn("$r3 = MOV_IMM_i32 0, 0, 0", out)
        self.assertNotIn("MOV_IMM_i32 0, 0, 361473", out)

    def test_global_const_prop_pass1_beats_pass2_on_csel(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = COPY $r0
  %1:gp64regs = COPY $d1
  %2:gpregs = MOV_IMM_i32 1, 0, 0
  STORE_i32 %2:gpregs, 0, %1:gp64regs, 0, 0, 0, 0
  %3:gpregs = MOV_IMM_i32 3212836864, 0, 0
  %4:gpregs = CSEL_u32 %0:gpregs, 0, %2:gpregs, 0, 0, 0, %3:gpregs, 0, 94209
  C_EOS 0
# End machine code for function __start.
"""
        out, changed = run_valhall_global_const_prop(mir)
        self.assertTrue(changed)
        # %3 (Pass 1, fully foldable) should be promoted to $ur0 and erased; %2 stays in CSEL_u32
        self.assertNotIn("MOV_IMM_i32 3212836864", out)
        self.assertIn("CSEL_u32 %0:gpregs, 0, %2:gpregs, 0, 0, 0, $ur0, 0, 94209", out)


if __name__ == "__main__":
    unittest.main()
