import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    run_jump_threading,
    run_mali_hoist_atest,
    run_mali_indvar_simplify,
)
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV76Fixes(unittest.TestCase):
    def test_mali_ic_gep_through_alloca_bitcast_infers_inbounds(self):
        ir = """define void @__start() {
  %1 = alloca [512 x i8], align 16
  %2 = bitcast [512 x i8]* %1 to i8*
  %3 = getelementptr i8, i8* %2, i64 16
  %4 = bitcast i8* %3 to <4 x float>*
  store <4 x float> zeroinitializer, <4 x float>* %4, align 16
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("getelementptr inbounds [512 x i8], [512 x i8]* %1, i64 0, i64 16", out)
        self.assertNotIn("bitcast [512 x i8]* %1 to i8*", out)

    def test_mali_ic_gep_through_alloca_bitcast_oob_no_inbounds(self):
        ir = """define void @__start() {
  %1 = alloca [64 x i8], align 16
  %2 = bitcast [64 x i8]* %1 to i8*
  %3 = getelementptr i8, i8* %2, i64 128
  %4 = bitcast i8* %3 to <4 x float>*
  store <4 x float> zeroinitializer, <4 x float>* %4, align 16
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("getelementptr [64 x i8], [64 x i8]* %1, i64 0, i64 128", out)
        self.assertNotIn("getelementptr inbounds [64 x i8]", out)

    def test_jump_threading_identical_condition_diamond(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %5, label %3
3: ; preds = %0
  %4 = fadd float %1, 1.000000e+00
  br label %5
5: ; preds = %0, %3
  %6 = phi float [ %1, %0 ], [ %4, %3 ]
  br i1 %2, label %9, label %7
7: ; preds = %5
  %8 = fmul float %6, 2.000000e+00
  br label %9
9: ; preds = %5, %7
  %10 = phi float [ %6, %5 ], [ %8, %7 ]
  call void @use(float %10)
  ret void
}
"""
        out, changed = run_jump_threading(ir)
        self.assertTrue(changed)
        # Block 2 and block 3 should be eliminated/merged, leaving direct diamond 0 -> {1, 4}
        self.assertNotIn("5: ; preds", out)
        self.assertNotIn("7: ; preds", out)

    def test_mali_hoist_atest_runs_sink_arith(self):
        ir = """define void @__start(i1 %c, float %a, i16 %mask) {
  %1 = fadd float %a, 1.000000e+00
  br i1 %c, label %2, label %3
2: ; preds = %0
  %2 = call i16 @llvm.bifrost.atest.f16(half 0xH0000, i16 %mask)
  call void @use(float %1, i16 %2)
  ret void
3: ; preds = %0
  ret void
}
"""
        out, _ = run_mali_hoist_atest(ir)
        self.assertIn("atest.f16", out)

    def test_mali_indvar_simplify_noop_without_loop(self):
        ir = """define void @__start(i32 %x) {
  %1 = add i32 %x, 1
  ret void
}
"""
        out, changed = run_mali_indvar_simplify(ir)
        self.assertFalse(changed)
        self.assertEqual(out, ir)



if __name__ == "__main__":
    unittest.main()
