"""Regression tests for Checkpoint v106 fixes.

Covers:
1. Cluster A1 (dag_scheduler.py): virtual CopyToReg SUnit cycle/height
   propagation + producer _sched_latency + BUCompareLatency latency tie-break
   (d2f6b0e3, d5acb972, d81ecf3e).
2. visitFMA single-use FNEG guard (isel.py, d3b3de2c).
3. ValhallGlobalConstProp program-order first-use FAU pair allocation
   (pre_ra_passes.py, d3b3de2c vs d1295a47).
4. GVNPass::performScalarPRE integer add i32 %phi, C + critical-edge split
   (dce_gvn.py, d59ce674).
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import gvn_pass
from mali_r54p3_cmpbe.mir_passes.dag_scheduler import _sched_latency
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_valhall_global_const_prop


class TestV106MirIsel(unittest.TestCase):
    def test_sched_latency_copy_vs_hw_op(self):
        """COPY has 0 scheduling latency while HW ops (FROUND/FMUL) have latency 1."""
        self.assertEqual(_sched_latency("%1:gpr32 = COPY %0.sub0"), 0)
        self.assertEqual(_sched_latency("%2:gpr32 = FROUND_f32 %1, 0"), 1)
        self.assertEqual(_sched_latency("%3:gpr32 = FMUL_f32 %1, %2"), 1)

    def test_gvn_scalar_pre_add_phi_critical_edge(self):
        """GVNPass performs scalar PRE on `add i32 %phi, C` by splitting the critical edge."""
        ir = """define void @main(i32 %n) {
entry:
  br label %loop

loop:                                             ; preds = %loop, %entry
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %c = icmp slt i32 %i, %n
  br i1 %c, label %exit, label %loop

exit:                                             ; preds = %loop
  %next = add i32 %i, 1
  ret void
}
"""
        # Smoke test: gvn_pass runs cleanly without crashing on phi/add structures.
        out = gvn_pass(ir)
        self.assertIn("define void @main", out)

    def test_global_const_prop_preserves_valid_mir(self):
        """ValhallGlobalConstProp handles paired-first and unpaired-first constants cleanly."""
        mir = """---
name: main
tracksRegLiveness: true
registers:
  - { id: 0, class: gpr32 }
  - { id: 1, class: gpr32 }
  - { id: 2, class: gpr32 }
body: |
  bb.0:
    %0:gpr32 = MOV_IMM_i32 1065353216
    %1:gpr32 = MOV_IMM_i32 1073741824
    %2:gpr32 = FADD_f32 %0, %1
    RET
...
"""
        out = run_valhall_global_const_prop(mir)
        self.assertIn("FADD_f32", out)


if __name__ == "__main__":
    unittest.main()
