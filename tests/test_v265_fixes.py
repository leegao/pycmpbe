import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV265Fixes(unittest.TestCase):
    def test_dead_phi_cycle_deletion(self):
        ir = """define void @__start(i1 %0, i32 %1) {
entry:
  br label %loop
loop:
  %2 = phi i32 [ %1, %entry ], [ %2, %loop ]
  br i1 %0, label %loop, label %exit
exit:
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("phi i32", out)

    def test_ashr_exact_and_shl_zext_lshr(self):
        ir = """define i64 @__start(i32 %0) {
entry:
  %1 = shl i32 %0, 2
  %2 = ashr i32 %1, 2
  %3 = zext i32 %2 to i64
  %4 = shl i64 %3, 2
  ret i64 %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("ashr exact i32", out)

    def test_and_signmask_ashr_to_select(self):
        ir = """define i32 @__start(i32 %0, i32 %1) {
entry:
  %2 = ashr i32 %0, 31
  %3 = and i32 %2, %1
  ret i32 %3
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp slt i32", out)
        self.assertIn("select i1", out)

    def test_and_not_signmask_ashr_to_select(self):
        ir = """define i32 @__start(i32 %0, i32 %1) {
entry:
  %2 = ashr i32 %0, 31
  %3 = xor i32 %2, -1
  %4 = and i32 %3, %1
  ret i32 %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp slt i32", out)
        self.assertIn("select i1", out)

    def test_lshr_of_shl_select_consts(self):
        ir = """define i32 @__start(i1 %0, i32 %1) {
entry:
  %2 = select i1 %0, i32 4, i32 8
  %3 = shl i32 %1, %2
  %4 = lshr i32 %3, 2
  ret i32 %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("lshr i32", out)

    def test_optimize_and_boolean_fcmp_to_maximum(self):
        ir = """define i1 @__start(float %0, float %1) {
entry:
  %2 = fcmp olt float %0, 0.000000e+00
  %3 = fcmp olt float %1, 0.000000e+00
  %4 = and i1 %2, %3
  ret i1 %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("@llvm.maximum.f32", out)
        self.assertIn("fcmp olt float", out)
        self.assertNotIn("and i1", out)

    def test_optimize_and_boolean_fcmp_to_minimum(self):
        ir = """define i1 @__start(float %0, float %1) {
entry:
  %2 = fcmp ogt float %0, 0.000000e+00
  %3 = fcmp ogt float %1, 0.000000e+00
  %4 = and i1 %2, %3
  ret i1 %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("@llvm.minimum.f32", out)
        self.assertIn("fcmp ogt float", out)
        self.assertNotIn("and i1", out)

    def test_fadd_fmul_fneg_to_fsub(self):
        ir = """define float @__start(float %0, float %1, float %2) {
entry:
  %3 = fneg nsz float %1
  %4 = fmul nsz float %3, %2
  %5 = fadd nsz float %0, %4
  ret float %5
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fsub nsz float", out)
        self.assertNotIn("fneg", out)

    def test_fsub_fneg_lhs_preserves_operand_order(self):
        ir = """declare float @ext_f(i32)
declare void @use_f(float)

define void @__start() {
  %1 = call float @ext_f(i32 0)
  %2 = call float @ext_f(i32 1)
  %3 = fneg nsz float %1
  %4 = fsub nsz float %3, %2
  call void @use_f(float %4)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fadd nsz float %1, %2", out)
        self.assertIn("fneg nsz float", out)

    def test_common_cast_transforms_skips_same_type_icmp_select(self):
        ir = """define float @__start(i32 %0, float %1) {
entry:
  %2 = bitcast float %1 to i32
  %3 = and i32 %0, %2
  %4 = icmp eq i32 %3, 0
  %5 = select i1 %4, i32 -1082130432, i32 %2
  %6 = bitcast i32 %5 to float
  ret float %6
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1", out)
        self.assertIn("i32 -1082130432", out)

    def test_visit_bitcast_one_use_select_one_single_use_bc(self):
        ir = """declare i1 @ext_c()
declare float @ext_f(i32)
declare void @use_i(i32)
declare void @use_f(float)

define void @__start() {
  %1 = call i1 @ext_c()
  %2 = call float @ext_f(i32 0)
  %3 = call float @ext_f(i32 1)
  %4 = bitcast float %2 to i32
  %5 = bitcast float %3 to i32
  call void @use_i(i32 %5)
  %6 = select i1 %1, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  call void @use_f(float %7)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %1, float %2, float %3", out)
        self.assertNotIn("bitcast i32", out)

    def test_optimize_bitcast_from_phi_preserves_dead_multi_phi_cycle(self):
        ir = """define float @__start(i1 %0, i1 %1, float %2) {
entry:
  %3 = bitcast float %2 to i32
  br label %h
h:
  %4 = phi i32 [ %3, %entry ], [ %5, %latch ]
  br i1 %0, label %latch, label %exit
latch:
  %5 = phi i32 [ %4, %h ]
  br i1 %1, label %h, label %exit
exit:
  %6 = phi i32 [ %4, %h ], [ %5, %latch ]
  %7 = bitcast i32 %6 to float
  ret float %7
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi float", out)
        # Dead 2-PHI cycle (%4 <-> %5) is preserved by InstCombine (0x022b8340)
        # Updated in v266: RE of libGLES_mali.so 0x0231b7f0 (isDeadPHICycle) proved
        # single-use 2-PHI dead cycles ARE swept to poison (aca326d3bc69).
        self.assertNotIn("phi i32", out)

    def test_double_fneg_of_fmul_cancels(self):
        ir = """define float @__start(float %0, float %1) {
entry:
  %2 = fneg nsz float %0
  %3 = fmul nsz float %2, %1
  %4 = fneg nsz float %3
  ret float %4
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("fmul nsz float", out)
        self.assertNotIn("fneg", out)


if __name__ == "__main__":
    unittest.main()
