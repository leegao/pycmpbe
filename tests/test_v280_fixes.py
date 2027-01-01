"""Unit tests for Checkpoint v280 NewPM fixes:

1. MaliJumpThreadingWrapperPass Oracle getJumpThreadDuplicationCost (0x02959ef8):
   - Vector @llvm.* intrinsic (+1) + constant-index extractelement (+0) has
     Oracle duplication cost 1 <= BBDupThreshold (1), so JumpThreading threads
     the block even though upstream LLVM 15 scores the block > 1.
   - Blocks whose Oracle duplication cost exceeds BBDupThreshold (1) are still
     guarded via temporary noduplicate barriers and NOT duplicated.
2. MaliIC _fold_dom_branch_selects transitive single-use BinaryOperator chain:
   - Walks through single-use binop chains (e.g. de4ba9f12c93: select -> fsub ->
     fsub -> inner select) so foldSelectValueEquivalence simplifies the inner
     select with the same dominating branch condition.
   - Does NOT mutate an intermediate binop that has multiple live users.
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import _fold_dom_branch_selects
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


# PYLLVM_NEWPM_JUMP_THREADING = 8 (from pyllvm_c_api.h)
_PYLLVM_NEWPM_JUMP_THREADING = 8


class TestV280JumpThreadingOracleCost(unittest.TestCase):
    def test_vector_intrinsic_plus_const_extract_threads_at_threshold_1(self):
        # Block %merge has:
        #   %v = call <2 x i1> @llvm.bifrost.dummy.v2i1(i32 %p) -> Oracle +1 (vector intrinsic)
        #   %c = extractelement <2 x i1> %v, i32 0              -> Oracle +0 (const-idx extract)
        #   br i1 %c, label %t, label %f                        -> Oracle +0 (terminator)
        # Total Oracle cost = 1 <= 1, whereas LLVM 15 TTI scores > 1.
        # Note: use an icmp on a phi fed by a const-extract of a vector intrinsic
        # so JumpThreading has a known constant branch on one predecessor edge.
        ir = """\
declare <2 x i32> @llvm.bifrost.dummy.v2i32(i32) nounwind readnone
declare void @llvm.bifrost.sink(i32) nounwind

define void @__start(i1 %cond, i32 %x) {
entry:
  br i1 %cond, label %left, label %right

left:
  br label %merge

right:
  br label %merge

merge:
  %p = phi i1 [ true, %left ], [ %cond, %right ]
  %v = call <2 x i32> @llvm.bifrost.dummy.v2i32(i32 %x)
  %e = extractelement <2 x i32> %v, i32 0
  br i1 %p, label %then, label %else

then:
  call void @llvm.bifrost.sink(i32 %e)
  ret void

else:
  ret void
}
"""
        out_ir, _ = run_newpm_pass_llvm15(ir, _PYLLVM_NEWPM_JUMP_THREADING)
        # Temporary noduplicate marker must never leak into output IR.
        self.assertNotIn("__pyllvm_jt_nodup", out_ir)
        # %left -> %merge -> %then should be threaded directly (duplicating %v and %e).
        self.assertEqual(out_ir.count("@llvm.bifrost.dummy.v2i32"), 2)

    def test_two_non_zero_inst_block_not_threaded_above_threshold_1(self):
        # Block %merge has 2 scalar arithmetic ops (Oracle cost = 2 > 1), so it
        # must NOT be duplicated even when %p is constant on %left.
        ir = """\
declare void @llvm.bifrost.sink(i32) nounwind

define void @__start(i1 %cond, i32 %x) {
entry:
  br i1 %cond, label %left, label %right

left:
  br label %merge

right:
  br label %merge

merge:
  %p = phi i1 [ true, %left ], [ %cond, %right ]
  %a = add i32 %x, 1
  %b = mul i32 %a, 3
  br i1 %p, label %then, label %else

then:
  call void @llvm.bifrost.sink(i32 %b)
  ret void

else:
  ret void
}
"""
        out_ir, _ = run_newpm_pass_llvm15(ir, _PYLLVM_NEWPM_JUMP_THREADING)
        self.assertNotIn("__pyllvm_jt_nodup", out_ir)
        self.assertEqual(out_ir.count("mul i32"), 1)


class TestV280MaliICTransitiveBinopDomSelect(unittest.TestCase):
    def test_transitive_single_use_binop_chain_folds_inner_select(self):
        # Mirrors de4ba9f12c93 MaliIC(2):
        #   %703 = select i1 %701, float %702, float %674
        #   %721 = fsub nsz malinnan float %703, %52      (single-use by %727)
        #   %727 = fsub nsz malinnan float %721, %706     (single-use by %730)
        #   %730 = select i1 %701, float %727, float %693 (only used in %762)
        #   br i1 %701, label %762, label %129
        lines = [
            "  %703 = select i1 %701, float %702, float %674",
            "  %721 = fsub nsz malinnan float %703, %52",
            "  %727 = fsub nsz malinnan float %721, %706",
            "  %730 = select i1 %701, float %727, float %693",
            "  br i1 %701, label %762, label %129",
            "762: ; preds = %0",
            "  %763 = fmul nsz malinnan float %688, %730",
            "  br label %129",
            "129: ; preds = %0, %762",
            "  ret void",
        ]
        out, changed = _fold_dom_branch_selects(lines)
        self.assertTrue(changed)
        joined = "\n".join(out)
        self.assertIn("%721 = fsub nsz malinnan float %702, %52", joined)
        self.assertIn("%763 = fmul nsz malinnan float %688, %727", joined)

    def test_multi_use_intermediate_binop_not_mutated(self):
        # If %721 has a second live user (%900) outside the dominated path,
        # %721 must NOT be mutated from %703 to %702.
        lines = [
            "  %703 = select i1 %701, float %702, float %674",
            "  %721 = fsub nsz malinnan float %703, %52",
            "  %900 = fadd float %721, 1.000000e+00",
            "  %727 = fsub nsz malinnan float %721, %706",
            "  %730 = select i1 %701, float %727, float %693",
            "  br i1 %701, label %762, label %129",
            "762: ; preds = %0",
            "  %763 = fmul nsz malinnan float %688, %730",
            "  br label %129",
            "129: ; preds = %0, %762",
            "  ret void",
        ]
        out, changed = _fold_dom_branch_selects(lines)
        self.assertTrue(changed)
        joined = "\n".join(out)
        self.assertIn("%721 = fsub nsz malinnan float %703, %52", joined)


if __name__ == "__main__":
    unittest.main()
