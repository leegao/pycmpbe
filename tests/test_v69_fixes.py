"""Unit tests for Checkpoint v69 fixes (MaliIC, GVNPass, KnownBits, ShrinkDemandedConstant)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV69Fixes(unittest.TestCase):
    def test_simplify_fma_fmul_by_one_unconditional(self) -> None:
        """SimplifyFMAFMul (0x2b58aa0): fmul X, 1.0 -> X without nnan/recip."""
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fmul float %1, 1.000000e+00\n"
            "  %3 = fmul float 1.000000e+00, %2\n"
            "  call void @llvm.bifrost.st.cvt.f32.p9f32(float %3, float addrspace(9)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("fmul ", out)

    def test_visit_sub_negator_ashr_shl_31(self) -> None:
        """Negator::Negate / visitSub: sub 0, ashr(shl(%x, 31), 31) -> and %x, 1."""
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.get.vertex.index()\n"
            "  %2 = shl i32 %1, 31\n"
            "  %3 = ashr i32 %2, 31\n"
            "  %4 = sub i32 0, %3\n"
            "  call void @llvm.bifrost.st.cvt.i32.p9i32(i32 %4, i32 addrspace(9)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("and i32 %1, 1", out)
        self.assertNotIn("ashr ", out)

    def test_select_value_equivalence_1hop_binop(self) -> None:
        """Pass 3a4: select C, binop(select C, A, B), F -> select C, binop(A), F."""
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp olt float %1, %2\n"
            "  %4 = select i1 %3, float %1, float %2\n"
            "  %5 = fadd float %4, 2.000000e+00\n"
            "  %6 = select i1 %3, float %5, float %2\n"
            "  call void @llvm.bifrost.st.cvt.f32.p9f32(float %6, float addrspace(9)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fadd float %1, 2.000000e+00", out)

    def test_h1c3_recursive_known_bits_and_disjoint_guard(self) -> None:
        """(h1c3): overlapping add gets nuw nsw; disjoint add (shl %x, 4 + 4) stays plain add."""
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.get.vertex.index()\n"
            "  %2 = lshr i32 %1, 20\n"
            "  %3 = shl i32 %2, 4\n"
            "  %4 = add i32 %3, 4\n"
            "  %5 = add i32 %3, 696\n"
            "  %6 = and i32 %5, -16\n"
            "  call void @llvm.bifrost.st.cvt.i32.p9i32(i32 %4, i32 addrspace(9)* null, i32 %6)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("shl nuw nsw i32 %2, 4", out)
        # 4 is disjoint from (x << 4): must remain plain `add i32`
        self.assertIn("= add i32 %3, 4", out)
        # 696 overlaps upper bits of (x << 4): gets `add nuw nsw`
        self.assertIn("= add nuw nsw i32 %3, 696", out)
        # ShrinkDemandedConstant (0x22931d0) narrows -16 using KnownZero bits of %5
        self.assertNotIn(", -16", out)

    def test_gvn_commutative_binop_canonicalization(self) -> None:
        """GVNPass::ValueTable::createExpr: `and i1 %a, %b` and `and i1 %b, %a` value-number identically."""
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp ogt float %1, 0.000000e+00\n"
            "  %4 = fcmp olt float %2, 1.000000e+00\n"
            "  %5 = and i1 %3, %4\n"
            "  %6 = and i1 %4, %3\n"
            "  %7 = select i1 %5, float %1, float %2\n"
            "  %8 = select i1 %6, float %7, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.cvt.f32.p9f32(float %8, float addrspace(9)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("and i1 "), 1)

    def test_pass_3a4_skips_dead_outer_select(self) -> None:
        """Pass 3a4 must not rewrite binops driven by a dead outer select."""
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %3 = fcmp olt float %1, %2\n"
            "  %4 = select i1 %3, float %1, float %2\n"
            "  %5 = fadd float %4, 2.000000e+00\n"
            "  %6 = select i1 %3, float %5, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.cvt.f32.p9f32(float %5, float addrspace(9)* null, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        # %6 is dead, so %5 must still reference the select %4 rather than %1
        self.assertIn("fadd float %4, 2.000000e+00", out)


if __name__ == "__main__":
    unittest.main()
