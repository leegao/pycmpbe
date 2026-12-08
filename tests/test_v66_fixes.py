"""Unit tests for Checkpoint v66 fixes (MaliUA atest hoisting, sink-eos, SimplifyCFG, MaliIC Wave 16)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_mali_hoist_atest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.pipeline import _run_mali_sink_eos_intrinsics
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


class TestV66Fixes(unittest.TestCase):
    def test_hoist_atest_after_discard_to_dominating_entry(self) -> None:
        ir = """define void @__start() {
  %1 = call i16 @llvm.bifrost.ld.coverage()
  %2 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  call void @llvm.bifrost.discard(i1 %2)
  br i1 %2, label %4, label %3
3: ; preds = %0
  br label %4
4: ; preds = %0, %3
  %5 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %1)
  %6 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)
  call void @llvm.bifrost.blend.v4f32(<4 x float> zeroinitializer, i64 %6, i16 %5)
  ret void
}
"""
        out, changed = run_mali_hoist_atest(ir)
        self.assertTrue(changed)
        # atest must appear after discard and before br i1 in entry block
        self.assertLess(out.index("@llvm.bifrost.discard"), out.index("@llvm.bifrost.atest.f16"))
        self.assertLess(out.index("@llvm.bifrost.atest.f16"), out.index("br i1"))

    def test_sink_eos_intrinsics_non_final_exit_block(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  br i1 %1, label %2, label %8
2: ; preds = %0
  %3 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 1)
  call void @llvm.bifrost.blend.v4f32(<4 x float> zeroinitializer, i64 %3, i16 0)
  %4 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 3)
  call void @llvm.bifrost.blend.v4f32(<4 x float> zeroinitializer, i64 %4, i16 0)
  ret void
8: ; preds = %0
  ret void
}
"""
        out, changed = _run_mali_sink_eos_intrinsics(ir)
        self.assertTrue(changed)
        # Both descriptor calls must precede the first blend call in block 2
        last_desc = out.rfind("@llvm.bifrost.get.internal.blend.descriptor")
        first_blend = out.find("@llvm.bifrost.blend.v4f32")
        self.assertLess(last_desc, first_blend)

    def test_simplifycfg_allow_speculate_false_skips_spec_exec(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  br i1 %1, label %2, label %3
2: ; preds = %0
  %4 = fadd nsz malinnan float 1.000000e+00, 2.000000e+00
  br label %3
3: ; preds = %0, %2
  %5 = phi float [ %4, %2 ], [ 0.000000e+00, %0 ]
  call void @__sink(float %5)
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir, allow_speculate=False)
        self.assertFalse(changed)
        self.assertIn("phi float", out)

    def test_mali_ic_fneg_fadd_const_to_fsub(self) -> None:
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fadd nsz malinnan float %1, -5.000000e-01
  %3 = fneg nsz contract malinnan float %2
  call void @__sink(float %3)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fsub nsz contract malinnan float 5.000000e-01, %1", out)
        self.assertNotIn("fadd", out)

    def test_mali_ic_demorgan_xor_placement_at_outer_xor_site(self) -> None:
        ir = """define void @__start() {
  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)
  %2 = call i1 @llvm.bifrost.isnan.i1.f32(float 2.000000e+00)
  %3 = xor i1 %1, true
  %4 = xor i1 %2, true
  %5 = or i1 %3, %4
  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %7 = xor i1 %5, true
  call void @__sink(i1 %7, float %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # De Morgan `and i1` must be emitted AFTER ld.uniform (at the outer xor site %7)
        self.assertLess(out.index("@llvm.bifrost.ld.uniform.f32"), out.index("and i1"))

    def test_mali_ic_combine_load_default_aspace_and_known_alignment(self) -> None:
        ir = """define void @__start() {
  %1 = alloca [512 x i8], align 16
  %2 = call i32 @llvm.bifrost.get.workgroup.id(i32 0)
  %3 = shl i32 %2, 4
  %4 = add i32 %3, 8
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds [512 x i8], [512 x i8]* %1, i64 0, i64 %5
  %7 = bitcast i8* %6 to i32*
  %8 = load i32, i32* %7, align 4
  %9 = bitcast i32 %8 to float
  call void @__sink(float %9)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("bitcast i8*", out)
        self.assertIn("to float*", out)
        self.assertIn("load float, float*", out)
        self.assertIn("align 8", out)


if __name__ == "__main__":
    unittest.main()
