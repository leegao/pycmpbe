"""Unit tests for Checkpoint v274 NewPM fixes:

1. @llvm.bifrost.cubemap attribute (#2: nounwind readnone) in newpm_module_bridge.cpp
   enabling MaliFindBestBlockFragment sinking (31/32 shaders).
2. !invariant.load metadata on @llvm.bifrost.get.sample.position.array loads and
   isInvariantSamplePosLoad in mali_find_best_block.h (f1304b64f619, 32/32).
3. Mali::MaliIndVarSimplify (0x02464910) native C++ pass (PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY):
   - Transform 3: scaled induction variable (shl) hoisting into loop PHI
   - Transform 4: redundant counter PHI merge with scaled exit bound
   - Transform 5: count-down-to-zero rewrite (sub nuw nsw 1; icmp ne 0)
   - Negative guard: no rewrite when IV has non-reducible uses or non-unit step
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY
from mali_r54p3_cmpbe.pyllvm.passes import (
    run_newpm_find_best_block_fragment,
    run_newpm_pass,
)


class TestV274MaliFindBestBlockFragmentFixes(unittest.TestCase):
    def test_cubemap_intrinsic_gets_readnone_and_sinks(self) -> None:
        ir = """\
target datalayout = "e-p:32:32:32-p1:64:64:64-p2:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"

declare <3 x float> @llvm.bifrost.cubemap(float, float, float)

define void @main(float %x, float %y, float %z, i1 %cond, float addrspace(1)* %out) {
entry:
  %cm = call <3 x float> @llvm.bifrost.cubemap(float %x, float %y, float %z)
  br i1 %cond, label %then, label %exit

then:
  %e0 = extractelement <3 x float> %cm, i32 0
  store float %e0, float addrspace(1)* %out, align 4
  br label %exit

exit:
  ret void
}
"""
        out = run_newpm_find_best_block_fragment(ir)
        # cubemap must be marked readnone and sunk into %then.
        self.assertIn("readnone", out)
        then_idx = out.index("then:")
        cm_idx = out.index("call <3 x float> @llvm.bifrost.cubemap")
        self.assertGreater(cm_idx, then_idx)

    def test_invariant_sample_position_load_sinks_across_store(self) -> None:
        ir = """\
target datalayout = "e-p:32:32:32-p1:64:64:64-p2:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"

declare <2 x i16> addrspace(1)* @llvm.bifrost.get.sample.position.array() #0

define void @main(i1 %cond, i16 addrspace(1)* %out) {
entry:
  %arr = call <2 x i16> addrspace(1)* @llvm.bifrost.get.sample.position.array()
  %pos = load <2 x i16>, <2 x i16> addrspace(1)* %arr, align 4, !invariant.load !0
  store i16 0, i16 addrspace(1)* %out, align 2
  br i1 %cond, label %then, label %exit

then:
  %e0 = extractelement <2 x i16> %pos, i32 0
  store i16 %e0, i16 addrspace(1)* %out, align 2
  br label %exit

exit:
  ret void
}

attributes #0 = { nounwind readnone }
!0 = !{}
"""
        out = run_newpm_find_best_block_fragment(ir)
        then_idx = out.index("then:")
        load_idx = out.index("load <2 x i16>")
        self.assertGreater(load_idx, then_idx)


class TestV274MaliIndVarSimplify(unittest.TestCase):
    def test_transform5_count_down_to_zero(self) -> None:
        ir = """\
target datalayout = "e-p:32:32:32-p1:64:64:64-p2:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64"

define float @main(float %acc0, i32 %n) {
entry:
  %cmp0 = icmp sgt i32 %n, 0
  br i1 %cmp0, label %loop.preheader, label %exit

loop.preheader:
  br label %loop

loop:
  %i = phi i32 [ 0, %loop.preheader ], [ %i.next, %loop ]
  %acc = phi float [ %acc0, %loop.preheader ], [ %acc.next, %loop ]
  %acc.next = fadd float %acc, 1.000000e+00
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp ne i32 %i.next, %n
  br i1 %cond, label %loop, label %exit.loopexit

exit.loopexit:
  br label %exit

exit:
  %res = phi float [ %acc0, %entry ], [ %acc.next, %exit.loopexit ]
  ret float %res
}
"""
        out = run_newpm_pass(ir, PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY)
        self.assertIn("sub nuw nsw i32", out)
        self.assertIn("icmp ne i32", out)
        self.assertIn(", 0", out)

    def test_transform3_and_4_scaled_iv_and_merge(self) -> None:
        ir = """\
target datalayout = "e-p:32:32:32-p1:64:64:64-p2:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64"

define i32 @main(i32 %n, i32 addrspace(1)* %ptr) {
entry:
  %cmp0 = icmp sgt i32 %n, 0
  br i1 %cmp0, label %loop.preheader, label %exit

loop.preheader:
  br label %loop

loop:
  %i = phi i32 [ 0, %loop.preheader ], [ %i.next, %loop ]
  %sum = phi i32 [ 0, %loop.preheader ], [ %sum.next, %loop ]
  %scaled = shl i32 %i, 2
  %gep = getelementptr i32, i32 addrspace(1)* %ptr, i32 %scaled
  %v = load i32, i32 addrspace(1)* %gep, align 4
  %sum.next = add i32 %sum, %v
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp ne i32 %i.next, %n
  br i1 %cond, label %loop, label %exit.loopexit

exit.loopexit:
  br label %exit

exit:
  %res = phi i32 [ 0, %entry ], [ %sum.next, %exit.loopexit ]
  ret i32 %res
}
"""
        out = run_newpm_pass(ir, PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY)
        # Scaled IV should replace shl inside the loop with a step-4 PHI and scaled bound.
        self.assertIn("add i32", out)
        self.assertIn(", 4", out)
        self.assertNotIn("shl i32 %i, 2", out)

    def test_no_rewrite_when_iv_value_used_directly(self) -> None:
        ir = """\
target datalayout = "e-p:32:32:32-p1:64:64:64-p2:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64"

define i32 @main(i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc.next, %loop ]
  %acc.next = add i32 %acc, %i
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp ne i32 %i.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret i32 %acc.next
}
"""
        out = run_newpm_pass(ir, PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY)
        # %i is directly used by %acc.next, so count-down-to-zero must NOT fire.
        self.assertNotIn("sub nuw nsw", out)


if __name__ == "__main__":
    unittest.main()
