"""Checkpoint v85 regression tests: MaliIC FoldOpIntoSelect/select-to-and & LoopUnrollPass peeling/sinking."""
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_loop_unroll_and_indvars


class TestV85MaliICAndLoopUnroll(unittest.TestCase):
    def test_fold_op_into_select_bitcast_i32_to_float(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  %3 = bitcast float %1 to i32
  %4 = select i1 %2, i32 1065353216, i32 %3
  %5 = bitcast i32 %4 to float
  call void @use(float %5)
  ret void
}
"""
        out, chg = run_mali_ic(ir)
        self.assertTrue(chg)
        self.assertIn("select i1 %2, float 1.000000e+00, float %1", out)

    def test_select_to_and_respects_malinnan_vs_nnan(self):
        ir_ok = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz malinnan ogt float %1, 0.000000e+00
  %3 = fcmp nsz malinnan olt float %1, 1.000000e+00
  %4 = select i1 %2, i1 %3, i1 false
  call void @use_i1(i1 %4)
  ret void
}
"""
        out_ok, chg_ok = run_mali_ic(ir_ok)
        self.assertTrue(chg_ok)
        self.assertIn("and i1 %2, %3", out_ok)

        ir_poison = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz ogt float %1, 0.000000e+00
  %3 = fcmp nnan olt float %1, 1.000000e+00
  %4 = select i1 %2, i1 %3, i1 false
  call void @use_i1(i1 %4)
  ret void
}
"""
        out_p, _ = run_mali_ic(ir_poison)
        self.assertNotIn("and i1 %2, %3", out_p)

    def test_loop_unroll_single_reverse_sinking_pass(self):
        # Single reverse pass with ii -= 2 when sunk skips the immediate predecessor
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fadd float %1, 1.000000e+00
  %3 = fmul float %2, 2.000000e+00
  br label %4
4: ; preds = %0, %4
  %5 = phi i32 [ 0, %0 ], [ %6, %4 ]
  %6 = add nuw nsw i32 %5, 1
  %7 = icmp ne i32 %6, 4
  br i1 %7, label %4, label %8
8: ; preds = %4
  call void @use(float %3)
  ret void
}
"""
        out, chg = run_loop_unroll_and_indvars(ir)
        self.assertTrue(chg)
        # %3 sunk into exit block, %2 stayed in preheader (skipped by ii -= 2)
        self.assertIn("fadd float %1, 1.000000e+00", out.split("4:")[0])
        self.assertIn("fmul float %2, 2.000000e+00", out.split("7:")[1] if "7:" in out else out.split("8:")[1])


if __name__ == "__main__":
    unittest.main()


class TestV85SimplifyCFGAndJumpThreading(unittest.TestCase):
    def test_simplifycfg_cond_br_trailing_metadata_and_transitive_phi(self):
        from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg

        ir = """define void @__start() {
  br i1 true, label %1, label %2, !llvm.loop !1

1:                                                ; preds = %0
  br label %3

2:                                                ; preds = %0
  br label %3

3:                                                ; preds = %1, %2
  %4 = phi i32 [ 7, %1 ], [ 9, %2 ]
  ret void
}
"""
        out, changed = run_mali_simplifycfg(ir, allow_hoist=False)
        self.assertTrue(changed)
        self.assertNotIn("br i1 true", out)
        self.assertNotIn("phi i32", out)

    def test_simplifycfg_allow_hoist_false_preserves_common_leading_inst(self):
        from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg

        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp ogt float %1, 0.000000e+00
  br i1 %2, label %3, label %6

3:                                                ; preds = %0
  %4 = fmul float %1, 5.000000e-01
  %5 = fadd float %4, 1.000000e+00
  br label %9

6:                                                ; preds = %0
  %7 = fmul float %1, 5.000000e-01
  %8 = fadd float %7, 2.000000e+00
  br label %9

9:                                                ; preds = %3, %6
  %10 = phi float [ %5, %3 ], [ %8, %6 ]
  ret void
}
"""
        out_no_hoist, _ = run_mali_simplifycfg(ir, allow_hoist=False)
        # With allow_hoist=False, fmul stays inside the two branches (not hoisted before br)
        before_br = out_no_hoist.split("br i1")[0]
        self.assertNotIn("fmul float", before_br)

    def test_jump_threading_partial_known_phi_and_merge_only_pred(self):
        from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_jump_threading

        ir = """define void @__start() {
  %1 = call i1 @cond0()
  %2 = call i1 @cond1()
  %3 = call i1 @cond2()
  br i1 %1, label %6, label %4

4:                                                ; preds = %0
  %5 = xor i1 %2, true
  br label %10

6:                                                ; preds = %0
  %7 = fadd float 1.000000e+00, 2.000000e+00
  br i1 %3, label %10, label %8

8:                                                ; preds = %6
  %9 = fadd float %7, 3.000000e+00
  br label %10

10:                                               ; preds = %8, %6, %4
  %11 = phi i1 [ %5, %4 ], [ false, %6 ], [ false, %8 ]
  %12 = phi float [ 0.000000e+00, %4 ], [ %7, %6 ], [ %9, %8 ]
  %13 = phi float [ 0.000000e+00, %4 ], [ %7, %6 ], [ %7, %8 ]
  br i1 %11, label %14, label %16

14:                                               ; preds = %10
  %15 = fadd float %12, 4.000000e+00
  br label %16

16:                                               ; preds = %14, %10
  %17 = phi float [ %12, %10 ], [ %15, %14 ]
  %18 = phi float [ %13, %10 ], [ %15, %14 ]
  ret void
}
"""
        out, changed = run_jump_threading(ir)
        self.assertTrue(changed)
        # Blocks 6 and 8 should thread directly to join block, leaving 4 merged into 10
        self.assertNotIn("phi i1", out)
        # Join block should now have 4 predecessors
        self.assertEqual(out.count("phi float"), 2)

    def test_trace_shape_v85_t0_registry_and_plumbing(self):
        from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES, _is_plumbing

        self.assertIn("narrow_tl_wl", KNOWN_PASS_SHAPES)
        self.assertTrue(_is_plumbing("AssemblyWriter::printFunction"))
        self.assertTrue(_is_plumbing("SPIR_Parser::parse"))
        self.assertTrue(_is_plumbing("vulkan::begin_input::~begin_input"))
        self.assertIn("MaliVectorizer::areLoadsMergeable", KNOWN_PASS_SHAPES["MaliLoadStoreVectorizer"].expected_helpers)
        self.assertIn("MaliIndexAllocationImpl::run", KNOWN_PASS_SHAPES["MaliIndexAllocation"].expected_helpers)
