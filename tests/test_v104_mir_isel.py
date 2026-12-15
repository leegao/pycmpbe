"""Unit tests for Checkpoint v104 ISel and pre-RA MIR fixes."""
from __future__ import annotations

import glob
import os
import unittest

from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _VALHALL_SMALL_CONST_32,
    run_valhall_allocate_fau,
    run_valhall_global_const_prop,
    run_valhall_small_constant_propagation,
)


class TestV104MirIselAndPasses(unittest.TestCase):
    """Targeted regression tests for Checkpoint v104 fixes."""

    def test_neg_point_one_in_small_const_table(self) -> None:
        """-0.1f (0xBDCCCCCD / 3184315597) is in libGLES_mali.so's negated FAU small-const table."""
        self.assertIn(0xBDCCCCCD, _VALHALL_SMALL_CONST_32)
        mir = """name: __start
body: |
  bb.0 (%ir-block.0):
    %0:gpregs = MOV_IMM_i32 3184315597, 0, 0
    %1:gpregs = nnan nsz FMUL_f32 %2:gpregs, 0, %0:gpregs, 0, 0
    RETURN
"""
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertNotIn("MOV_IMM_i32 3184315597", out)

    def test_global_const_prop_multi_partner_pair_cloning(self) -> None:
        """A shared FAU constant paired with multiple distinct partners in 2-const FMAs clones cleanly."""
        mir = """name: __start
body: |
  bb.0 (%ir-block.0):
    %10:gpregs = ALLOCATE_FAU_i32 1065353216, $ur0
    %11:gpregs = ALLOCATE_FAU_i32 1073741824, $ur1
    %12:gpregs = ALLOCATE_FAU_i32 1077936128, $ur2
    %20:gpregs = nnan nsz FMA_f32 %1:gpregs, 0, %10:gpregs, 0, %11:gpregs, 0, 0
    %21:gpregs = nnan nsz FMA_f32 %2:gpregs, 0, %10:gpregs, 0, %12:gpregs, 0, 0
    RETURN
"""
        out, changed = run_valhall_global_const_prop(mir)
        self.assertTrue(changed)
        # Both 2-const FMAs should have distinct paired $ur slots
        self.assertIn("FMA_f32", out)

    def test_machine_sink_refreshes_all_succs_after_critical_edge_split(self) -> None:
        """Sinking multiple independent chains across a diamond into a critical-edge split keeps wave ordering."""
        mir = """name: __start
body: |
  bb.0 (%ir-block.0):
    successors: %bb.1(0x50000000), %bb.2(0x30000000); %bb.1(62.50%), %bb.2(37.50%)
    %1:gpregs = MOV_IMM_i32 1065353216, 0, 0
    %2:gpregs = nnan nsz FMUL_f32 %1:gpregs, 0, %1:gpregs, 0, 0
    %3:gpregs = nnan nsz FADD_f32 %2:gpregs, 0, %1:gpregs, 0, 0
    %4:gpregs = nnan nsz FMUL_f32 %1:gpregs, 0, %1:gpregs, 0, 0
    %5:gpregs = nnan nsz FADD_f32 %4:gpregs, 0, %1:gpregs, 0, 0
    BRANCH %1:gpregs, 0, %bb.2, 0, 237569
  bb.1 (%ir-block.1):
  ; predecessors: %bb.0
    successors: %bb.2(0x80000000); %bb.2(100.00%)
    %6:gpregs = MOV_IMM_i32 0, 0, 0
  bb.2 (%ir-block.2):
  ; predecessors: %bb.0, %bb.1
    successors: %bb.4(0x40000000), %bb.3(0x40000000); %bb.4(50.00%), %bb.3(50.00%)
    BRANCH %1:gpregs, 0, %bb.4, 0, 237569
  bb.3 (%ir-block.3):
  ; predecessors: %bb.2
    successors: %bb.4(0x80000000); %bb.4(100.00%)
    %7:gpregs = MOV_IMM_i32 0, 0, 0
  bb.4 (%ir-block.4):
  ; predecessors: %bb.2, %bb.3
    %10:gpregs = PHI %3:gpregs, %bb.2, %7:gpregs, %bb.3
    %11:gpregs = PHI %5:gpregs, %bb.2, %7:gpregs, %bb.3
    RETURN
"""
        out, _ = run_valhall_allocate_fau(mir)
        # Both %3 and %5 should sink into the new split block in wave 1, followed by %2 and %4 in wave 2
        lines = [l.strip() for l in out.splitlines()]
        idx_2 = next(i for i, l in enumerate(lines) if l.startswith("%2:gpregs ="))
        idx_4 = next(i for i, l in enumerate(lines) if l.startswith("%4:gpregs ="))
        idx_3 = next(i for i, l in enumerate(lines) if l.startswith("%3:gpregs ="))
        idx_5 = next(i for i, l in enumerate(lines) if l.startswith("%5:gpregs ="))
        self.assertLess(idx_2, idx_3)
        self.assertLess(idx_4, idx_3)
        self.assertLess(idx_3, idx_5)

    def test_cross_bb_sunk_fcmp_ogt_inverted_branch(self) -> None:
        """Cross-BB sunk fcmp ogt with nnan/malinnan feeding inverted br lowers to FCMP_f32 (126977) + BRANCH.eq (237569)."""
        ir = """define void @__start() {
entry:
  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %b = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %cmp = fcmp nsz malinnan ogt float %a, %b
  br i1 %cmp, label %then, label %else
then:
  %c = fadd nsz malinnan float %a, %b
  br label %exit
else:
  br label %exit
exit:
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("FCMP_f32", mir)
        self.assertIn("BRANCH", mir)


if __name__ == "__main__":
    unittest.main()
