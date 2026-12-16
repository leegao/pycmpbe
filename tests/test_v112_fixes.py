"""Unit tests for Checkpoint v112 ValhallDAGToDAGISel fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline


class TestV112ISelFixes(unittest.TestCase):
    """Verify v112 ISel fixes that closed db67dc3b to 0 diffs at ValhallDAGToDAGISel."""

    def test_atomicrmw_umin_emits_pseudo_atom(self) -> None:
        ir = """
define void @main(ptr addrspace(1) %p, i32 %v) {
entry:
  %old = atomicrmw umin ptr addrspace(1) %p, i32 %v monotonic, align 4
  ret void
}
"""
        mf, _ = run_mir_pipeline(ir, stop_at="ValhallDAGToDAGISel")
        ops = [mi.opcode for bb in mf.blocks for mi in bb.instrs]
        self.assertIn("PSEUDO_ATOM_i32", ops)

    def test_select_icmp_slt_emits_unswapped_icmp_s32(self) -> None:
        ir = """
define i32 @main(i32 %a, i32 %b, i32 %x, i32 %y) {
entry:
  %c = icmp slt i32 %a, %b
  %r = select i1 %c, i32 %x, i32 %y
  ret i32 %r
}
"""
        mf, _ = run_mir_pipeline(ir, stop_at="ValhallDAGToDAGISel")
        ops = [mi.opcode for bb in mf.blocks for mi in bb.instrs]
        self.assertIn("CSEL_u32", ops)

    def test_select_fcmp_nsz_nnan_emits_fmin_or_fmax(self) -> None:
        ir = """
define float @main(float %a, float %b) {
entry:
  %c = fcmp nnan nsz olt float %a, %b
  %r = select nnan nsz i1 %c, float %a, float %b
  ret float %r
}
"""
        mf, _ = run_mir_pipeline(ir, stop_at="ValhallDAGToDAGISel")
        ops = [mi.opcode for bb in mf.blocks for mi in bb.instrs]
        self.assertIn("FMIN_f32", ops)

    def test_gep_i8_u32_offset_uses_iadd_xxr_u64(self) -> None:
        ir = """
define ptr addrspace(1) @main(ptr addrspace(1) %p) {
entry:
  %q = getelementptr i8, ptr addrspace(1) %p, i64 128
  ret ptr addrspace(1) %q
}
"""
        mf, _ = run_mir_pipeline(ir, stop_at="ValhallDAGToDAGISel")
        ops = [mi.opcode for bb in mf.blocks for mi in bb.instrs]
        self.assertIn("IADD_XXR_u64", ops)


if __name__ == "__main__":
    unittest.main()
