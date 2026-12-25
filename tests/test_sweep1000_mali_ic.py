"""Unit tests for general MaliIC fixes from sweep-1000 triage."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import _sweep_newly_dead


class TestSweep1000MaliICFixes(unittest.TestCase):
    def test_sweep_newly_dead_deletes_ld_var_sys(self) -> None:
        """@llvm.bifrost.ld.var.sys.* is pure/readonly and deleted when it becomes dead."""
        lines = [
            "  %1 = call i32 @llvm.bifrost.get.sample.centroid.id()",
            "  %2 = call float @llvm.bifrost.ld.var.sys.f32(i64 65538, i32 %1)",
            "  %3 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)",
            "  ret void",
        ]
        out = _sweep_newly_dead(lines, initially_live={"%1", "%2", "%3"})
        self.assertFalse(any("ld.var.sys" in ln for ln in out))
        self.assertTrue(any("get.attribute.index" in ln for ln in out))

    def test_bitcast_cancel_no_dangling_fsel(self) -> None:
        """bitcast i32 -> float on a synthesized %_fsel_ must not emit dangling %_fsel_ refs."""
        from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan ogt float %1, %2
  %4 = bitcast float %1 to i32
  %5 = bitcast float %2 to i32
  %6 = select i1 %3, i32 %4, i32 %5
  %7 = bitcast i32 %6 to float
  %8 = call nsz malinnan float @llvm.bifrost.exp2.fast.f32(float %7)
  %9 = select i1 %3, float %7, float %8
  ret void
}"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("%_fsel_", out)

    def test_fold_binop_into_select_requires_constant(self) -> None:
        """foldBinOpIntoSelect (0x2262400) does not fold fmul into select for non-constant operand."""
        from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
        ir = """define void @__start() {
0:
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan ogt float %1, %2
  %4 = select i1 %3, float %1, float 0.000000e+00
  %5 = fmul nsz malinnan float %2, %4
  %6 = fmul nsz malinnan float %5, 5.000000e-01
  call void @sink(float %6)
  ret void
}"""
        out, _ = run_mali_ic(ir)
        # %4 must remain a select feeding fmul with non-constant %2 (not pushed into %4)
        self.assertIn("= select i1", out)
        self.assertIn("= fmul nsz malinnan float %2, %", out)


if __name__ == "__main__":
    unittest.main()
