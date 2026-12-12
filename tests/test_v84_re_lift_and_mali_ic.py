"""Unit tests for Checkpoint v84: radare2 decompilation in re_lift and MaliIC fixes."""

import os
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.tools.re_lift import (
    DecompileResult,
    decompile_functions_r2,
    find_radare2_env,
)


class TestV84ReLiftRadare2(unittest.TestCase):
    def test_find_radare2_env_discovers_re_env(self):
        r2_bin, env = find_radare2_env()
        self.assertIsNotNone(r2_bin)
        self.assertTrue(os.path.isfile(r2_bin))
        self.assertIn("LD_LIBRARY_PATH", env)

    def test_decompile_functions_r2_pdg_smoke(self):
        so_path = os.path.abspath("third_party/prebuilts/ddk/libGLES_mali.so")
        if not os.path.isfile(so_path):
            self.skipTest("libGLES_mali.so not present")
        res = decompile_functions_r2(
            so_path,
            [0x2286AD0],
            mode="pdg",
            max_lines=60,
            timeout_s=30,
        )
        self.assertIn(0x2286AD0, res)
        entry = res[0x2286AD0]
        self.assertIsInstance(entry, DecompileResult)
        self.assertEqual(entry.backend, "pdg")
        self.assertTrue(entry.code and len(entry.code.splitlines()) > 3)


class TestV84MaliIC(unittest.TestCase):
    def test_fneg_fneg_cancels_in_pass1(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fneg nsz malinnan float %1
  %3 = fneg nsz malinnan float %2
  %4 = fadd nsz malinnan float %3, 1.000000e+00
  call void @llvm.bifrost.st.var.f32(float %4, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("fneg", out)
        self.assertIn("fadd nsz malinnan float %1, 1.000000e+00", out)

    def test_fold_select_value_equivalence_bitcast_i32_const(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp sgt i32 %1, 0
  %3 = select i1 %2, i32 1065353216, i32 %1
  %4 = bitcast i32 %3 to float
  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %6 = select i1 %2, float %4, float %5
  call void @llvm.bifrost.st.var.f32(float %6, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %2, float 1.000000e+00, float %3", out)

    def test_pre2h_skips_bitcast_of_float_select(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = bitcast i32 %1 to float
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %5 = select i1 %2, float %4, float %3
  %6 = bitcast float %5 to i32
  %7 = fmul nsz malinnan float %5, 2.000000e+00
  %8 = bitcast float %7 to i32
  %9 = select i1 %2, i32 %8, i32 %6
  %10 = bitcast i32 %9 to float
  call void @llvm.bifrost.st.var.f32(float %10, i32 0, i32 0, i32 0)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %2, float", out)


if __name__ == "__main__":
    unittest.main()

class TestV84MaliICNewRules(unittest.TestCase):
    def test_visit_fsub_sub_nsz(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fsub nsz malinnan float %2, %3
  %5 = fsub nsz malinnan float %1, %4
  store float %5, float addrspace(1)* null, align 4
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fsub nsz malinnan float %3, %2", out)
        self.assertIn("fadd nsz malinnan float %1,", out)

    def test_fold_select_op_op_binop(self):
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz olt float %1, 0.000000e+00
  %5 = fmul nsz malinnan float %1, %3
  %6 = fmul nsz malinnan float %2, %3
  %7 = select i1 %4, float %5, float %6
  store float %7, float addrspace(1)* null, align 4
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("fmul "), 1)

