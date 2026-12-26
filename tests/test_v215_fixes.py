"""Checkpoint v215 regression tests for MaliIC (InstCombiner) parity fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV215Fixes(unittest.TestCase):
    def test_select_i32_to_float_pops_stale_map_entry(self):
        """Rewriting select i32 -> select float + bitcast must not strand %_fsel_ defs."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_c()\n"
            "  %2 = call float @get_x()\n"
            "  %3 = bitcast float %2 to i32\n"
            "  %4 = select i1 %1, i32 %3, i32 0\n"
            "  %5 = bitcast i32 %4 to float\n"
            "  call void @use_i32(i32 %4)\n"
            "  call void @use_f32(float %5)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertNotIn("%_fsel_", out)

    def test_dead_ld_var_sys_eliminated(self):
        """Unused @llvm.bifrost.ld.var.sys.* calls are swept by MaliIC DCE."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.var.sys.i32(i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertNotIn("ld.var.sys", out)

    def test_fold_op_into_select_fmul_const_arms(self):
        """FoldOpIntoSelect (0x2260d50) folds fmul(select [fmf] c, C1, C2), C3 -> select c, C1*C3, C2*C3."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_c()\n"
            "  %2 = select nsz malinnan i1 %1, float 2.000000e+00, float 4.000000e+00\n"
            "  %3 = fmul nsz malinnan float %2, 5.000000e-01\n"
            "  call void @use_f32(float %3)\n"
            "  ret void\n"
            "}\n"
        )
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertIn("select i1 %1, float 1.000000e+00, float 2.000000e+00", out)
        self.assertNotIn("fmul", out)

    def test_fold_binop_into_select_requires_constant_rhs(self):
        """foldBinOpIntoSelectOrPhi (0x2262400) must not fold fmul(select c, X, 0.0), %Y for non-const %Y."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_c()\n"
            "  %2 = call float @get_x()\n"
            "  %3 = call float @get_y()\n"
            "  %4 = select i1 %1, float %2, float 0.000000e+00\n"
            "  %5 = fmul nsz malinnan float %4, %3\n"
            "  call void @use_f32(float %5)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("select i1 %1, float %2, float 0.000000e+00", out)
        self.assertIn("fmul nsz malinnan float", out)

    def test_fold_op_into_select_zext_const_arms(self):
        """FoldOpIntoSelect (0x2260d50) folds zext i16 (select c, 0, 1) to i32 -> select c, 0, 1."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i1 @get_c()\n"
            "  %2 = select i1 %1, i16 0, i16 1\n"
            "  %3 = zext i16 %2 to i32\n"
            "  call void @use_i32(i32 %3)\n"
            "  ret void\n"
            "}\n"
        )
        out, ch = run_mali_ic(ir)
        self.assertTrue(ch)
        self.assertNotIn("zext i16", out)

    def test_fmf_non_const_select_preserves_fmf(self):
        """Non-constant FMF select (da91e6b05b31) keeps its FMF flags intact."""
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @get_x()\n"
            "  %2 = mul i32 %1, 1073741824\n"
            "  %3 = lshr i32 %2, 31\n"
            "  %4 = icmp ne i32 %3, 0\n"
            "  %5 = call float @get_y()\n"
            "  %6 = select nsz malinnan i1 %4, float -1.000000e+00, float %5\n"
            "  call void @use_f32(float %6)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("select nsz malinnan i1", out)
        self.assertIn("and i32 %1, 2", out)


if __name__ == "__main__":
    unittest.main()
