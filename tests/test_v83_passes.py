import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV83Passes(unittest.TestCase):
    def test_trace_shape_v83_passes_implemented(self):
        for name in (
            "SPIR2LIR::convert_module",
            "mali-loop-schedule",
            "LoopUnrollPass",
            "mali-expand-lib-calls",
            "MaliUniformAllocation",
            "MaliSplitSelects",
        ):
            spec = KNOWN_PASS_SHAPES.get(name)
            self.assertIsNotNone(spec, f"Expected spec for {name}")
            self.assertTrue(spec.py_symbol, f"Expected py_symbol for {name}")

    def test_mali_ic_pre_2h_nested_select_simplifies_multi_use(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %4 = select i1 %2, float 1.000000e+00, float 2.000000e+00
  %5 = select i1 %2, float %4, float %3
  call void @use_f(float %4)
  call void @use_f(float %5)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %2, float 1.000000e+00, float %3", out)

    def test_mali_ic_h1b_xor_select_absorption_multi_use_fcmp(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp oeq float %1, %2
  %4 = xor i1 %3, true
  %5 = select i1 %4, float 1.000000e+00, float 2.000000e+00
  call void @use_f(float %5)
  call void @use_i1(i1 %3)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("xor i1", out)
        self.assertIn("fcmp oeq float %1, %2", out)
        self.assertIn("select i1 %3, float 2.000000e+00, float 1.000000e+00", out)


if __name__ == "__main__":
    unittest.main()
