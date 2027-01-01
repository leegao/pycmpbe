"""Regression tests for Checkpoint v276 pyllvm NewPM migrations and fixes."""
import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_JUMP_THREADING,
    PYLLVM_NEWPM_LOAD_STORE_VECTORIZER,
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT,
    PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS,
    PYLLVM_NEWPM_SEPARATE_CONST_OFFSET_FROM_GEP,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV276PyLLVMMigrations(unittest.TestCase):
    def test_mali_lsv_uniform_and_as1_loads(self):
        ir = """define void @__start(i8 addrspace(1)* %p) {
entry:
  %u0 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 16, i32 4)
  %u1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 20, i32 4)
  %u2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 24, i32 4)
  %g0 = getelementptr i8, i8 addrspace(1)* %p, i64 96
  %b0 = bitcast i8 addrspace(1)* %g0 to float addrspace(1)*
  %l0 = load float, float addrspace(1)* %b0, align 4
  %g2 = getelementptr i8, i8 addrspace(1)* %p, i64 104
  %b2 = bitcast i8 addrspace(1)* %g2 to float addrspace(1)*
  %l2 = load float, float addrspace(1)* %b2, align 4
  %s0 = fadd float %u0, %u1
  %s1 = fadd float %s0, %u2
  %s2 = fadd float %l0, %l2
  %s3 = fadd float %s1, %s2
  store float %s3, float addrspace(1)* %b0, align 4
  ret void
}
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
"""
        out, ch = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_LOAD_STORE_VECTORIZER)
        self.assertTrue(ch)
        self.assertIn("@llvm.bifrost.ld.uniform.v3f32(i32 0, i32 16, i32 4)", out)
        self.assertIn("load <3 x float>", out)

    def test_mali_sink_eos_intrinsics_cpp(self):
        ir = """define void @__start(i1 %c, <4 x float> %v, i64 %d, i16 %cov) {
entry:
  br i1 %c, label %a, label %b
a:
  call void @llvm.bifrost.blend.v4f32(<4 x float> %v, i64 %d, i16 %cov)
  br label %exit
b:
  br label %exit
exit:
  ret void
}
declare void @llvm.bifrost.blend.v4f32(<4 x float>, i64, i16)
"""
        out, ch = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS)
        self.assertIn("@llvm.bifrost.blend.v4f32", out)

    def test_mali_invariant_contract_cpp(self):
        ir = """define void @__start(float %a, float %b, float %c, float addrspace(1)* %out) {
entry:
  %m = fmul contract float %a, %b
  %r = fadd contract float %m, %c
  store float %r, float addrspace(1)* %out, align 4
  ret void
}
"""
        out, ch = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT)
        self.assertIsInstance(ch, bool)
        self.assertIn("fmul", out)

    def test_separate_const_offset_from_gep_cpp(self):
        ir = """define i32 @__start(i32 addrspace(1)* %p, i64 %idx) {
entry:
  %idx2 = add i64 %idx, 4
  %g = getelementptr i32, i32 addrspace(1)* %p, i64 %idx2
  %v = load i32, i32 addrspace(1)* %g, align 4
  ret i32 %v
}
"""
        out, ch = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SEPARATE_CONST_OFFSET_FROM_GEP)
        self.assertIsInstance(ch, bool)
        self.assertIn("load i32", out)

    def test_mali_ic_store_vector_alignment_and_lshr_xor(self):
        ir = """@_g = internal addrspace(3) global [4096 x i8] undef, align 4
define i32 @__start(<3 x float> %v, i32 %x, i32 %y) {
entry:
  store <3 x float> %v, <3 x float> addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @_g to <3 x float> addrspace(3)*), align 4
  %a = and i32 %x, 15
  %b = and i32 %y, 15
  %xr = xor i32 %a, %b
  %sh = lshr i32 %xr, 8
  ret i32 %sh
}
"""
        out, ch = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(ch)
        self.assertIn("align 16", out)
        self.assertIn("ret i32 0", out)

    def test_jump_threading_default_threshold(self):
        ir = """define i32 @__start(i1 %c, i32 %x) {
entry:
  br i1 %c, label %t, label %f
t:
  %a = add i32 %x, 1
  br label %m
f:
  %b = add i32 %x, 2
  br label %m
m:
  %p = phi i1 [ true, %t ], [ false, %f ]
  %v = phi i32 [ %a, %t ], [ %b, %f ]
  br i1 %p, label %end1, label %end2
end1:
  ret i32 %v
end2:
  ret i32 0
}
"""
        out, ch = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_JUMP_THREADING)
        self.assertTrue(ch)
        self.assertIn("ret i32", out)


if __name__ == "__main__":
    unittest.main()
