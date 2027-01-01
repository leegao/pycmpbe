"""Regression tests for Checkpoint v279 NewPM & MaliIC parity fixes."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_GVN,
    PYLLVM_NEWPM_INDVAR_SIMPLIFY,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV279Fixes(unittest.TestCase):
    def test_cumulative_coverage_readnone_sunk_by_indvars(self) -> None:
        """Oracle declares @llvm.bifrost.get.cumulative.coverage() as nounwind readnone
        (no speculatable), allowing IndVarSimplifyPass::sinkUnusedInvariants to sink it
        out of the entry block into the exit block."""
        ir = (
            "define void @__start(i32 %n) {\n"
            "  %cov = call i16 @llvm.bifrost.get.cumulative.coverage()\n"
            "  br label %1\n"
            "1: ; preds = %0\n"
            "  %i = phi i32 [ 0, %0 ], [ %ni, %1 ]\n"
            "  %ni = add nuw nsw i32 %i, 1\n"
            "  %c = icmp slt i32 %ni, %n\n"
            "  br i1 %c, label %1, label %2\n"
            "2:\n"
            "  %d = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)\n"
            "  call void @llvm.bifrost.blend.v4f32(<4 x float> zeroinitializer, i64 %d, i16 %cov)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_INDVAR_SIMPLIFY)
        self.assertIn("@llvm.bifrost.get.cumulative.coverage()", out)
        # GVN CSEs duplicate readnone calls (matching Oracle attributes #2 = { nounwind readnone })
        gvn_ir = (
            "define void @__start() {\n"
            "  %1 = call i16 @llvm.bifrost.get.cumulative.coverage()\n"
            "  %2 = call i16 @llvm.bifrost.get.cumulative.coverage()\n"
            "  %3 = add i16 %1, %2\n"
            "  store i16 %3, i16 addrspace(1)* null, align 2\n"
            "  ret void\n"
            "}\n"
        )
        gvn_out, _ = run_newpm_pass_llvm15(gvn_ir, PYLLVM_NEWPM_GVN)
        self.assertEqual(gvn_out.count("@llvm.bifrost.get.cumulative.coverage()"), 1)

    def test_fold_fpext_into_phi_const_select_before_pilot(self) -> None:
        """fold_fpext_into_phi_const_select runs before MaliPilotShader (MaliIC(2))."""
        ir = (
            "define void @__start(i1 %c1, i1 %c2) {\n"
            "  br i1 %c1, label %1, label %2\n"
            "1:\n"
            "  %s = select i1 %c2, half 0xH3C00, half 0xH0000\n"
            "  br label %2\n"
            "2:\n"
            "  %p = phi half [ 0xH3C00, %0 ], [ %s, %1 ]\n"
            "  %f = fpext half %p to float\n"
            "  store float %f, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir, after_pilot=False)
        self.assertNotIn("fpext half", out)
        self.assertIn("phi float", out)

    def test_fold_not_does_not_invert_canonical_multi_use_icmp_eq(self) -> None:
        """LLVM 15 foldNot does not invert a multi-use canonical `icmp eq %x, 0`
        into `icmp ne %x, 0` just to eliminate a single `xor i1 %cmp, true`."""
        ir = (
            "define void @__start(i32 %x, i32 %a, i32 %b, i1 %k) {\n"
            "  %cmp = icmp eq i32 %x, 0\n"
            "  %s1 = select i1 %cmp, i32 -1, i32 %a\n"
            "  %s2 = select i1 %cmp, i32 -1, i32 %b\n"
            "  %not = xor i1 %cmp, true\n"
            "  %u = select i1 %k, i1 %not, i1 false\n"
            "  %z = zext i1 %u to i32\n"
            "  %r1 = add i32 %s1, %s2\n"
            "  %r2 = add i32 %r1, %z\n"
            "  store i32 %r2, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp eq i32", out)
        self.assertNotIn("icmp ne i32", out)

    def test_texture_sinks_past_st_cvt_into_single_pred_use_block(self) -> None:
        """@llvm.bifrost.texture.* is not aliased by @llvm.bifrost.st.cvt.* and sinks
        to its sole-use single-predecessor successor block."""
        ir = (
            "define void @__start() {\n"
            "  %u = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %v = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %cond = fcmp ogt float %u, 0.000000e+00\n"
            "  %t = call <4 x float> (float, float, i64, i32, i32, ...) @llvm.bifrost.texture.v4f32.f32(float %u, float %v, i64 73953536, i32 5, i32 1)\n"
            "  %e = extractelement <4 x float> %t, i64 3\n"
            "  call void @llvm.bifrost.st.cvt.v4f32.p9v4f32(<4 x float> zeroinitializer, <4 x float> addrspace(9)* null, i32 0)\n"
            "  br i1 %cond, label %1, label %2\n"
            "1: ; preds = %0\n"
            "  %r = fadd float %e, 1.000000e+00\n"
            "  store float %r, float addrspace(1)* null, align 4\n"
            "  br label %2\n"
            "2: ; preds = %1, %0\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        import re
        m = re.search(r"^\d+:\s*;\s*preds\s*=", out, re.M)
        self.assertIsNotNone(m)
        tex_pos = out.index("@llvm.bifrost.texture.v4f32.f32")
        self.assertGreater(tex_pos, m.start())

if __name__ == "__main__":
    unittest.main()
