"""Unit tests for Checkpoint v53 fixes (P0 LIR trace_shape + M8.4 GVNPass & MaliIC)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


def _wrap_ll(body: str) -> str:
    return f"define void @__start() {{\n{body.strip()}\n}}\n"


class TestV53TraceShape(unittest.TestCase):
    def test_remove_dead_code_all_8_helpers_registered(self) -> None:
        spec = KNOWN_PASS_SHAPES["remove_dead_code"]
        expected = [
            "cmpbe_simplify_node",
            "cmpbep_expand_node",
            "cmpbep_constant_fold_node",
            "cmpbe_optimize_node",
            "cmpbep_optimize_swizzle",
            "optimize_swizzle_of_swizzle",
            "cmpbep_combine_swizzles",
            "list_move_up_before",
        ]
        for sym in expected:
            self.assertIn(sym, spec.expected_helpers, f"Missing {sym} in remove_dead_code spec")


class TestV53GVNCriticalEdgeSplit(unittest.TestCase):
    def test_split_dead_critical_edge_inserts_poison_phi(self) -> None:
        ir = _wrap_ll("""
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  br i1 true, label %10, label %3
3:                                                ; preds = %10, %0
  %4 = phi i32 [ %1, %0 ], [ %11, %10 ]
  call void @llvm.bifrost.st.uniform.i32(i32 %4)
  ret void
10:                                               ; preds = %0
  %11 = add i32 %1, %2
  br label %3
""")
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertIn("[ poison, %", out)
        self.assertIn("br label %", out)


class TestV53MaliIC(unittest.TestCase):
    def test_canonicalize_const_arg0_intrinsic_and_binop(self) -> None:
        ir = _wrap_ll("""
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.maximum.f32(float 1.000000e+00, float %1)
  %3 = fmul float 5.000000e-01, %2
  call void @llvm.bifrost.st.f32(float %3)
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.maximum.f32(float %1, float 1.000000e+00)", out)
        self.assertIn("fmul float %2, 5.000000e-01", out)

    def test_multi_use_fneg_folded_into_fsub(self) -> None:
        ir = _wrap_ll("""
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fneg nsz contract malinnan float %1
  %5 = fadd nsz malinnan float %2, %4
  %6 = fadd nsz malinnan float %4, %3
  %7 = fadd nsz malinnan float %5, %6
  call void @llvm.bifrost.st.f32(float %7)
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("fneg", out)
        self.assertIn("fsub nsz malinnan float %2, %1", out)
        self.assertIn("fsub nsz malinnan float %3, %1", out)

    def test_knownbits_shl_add_lshr_and_fold(self) -> None:
        ir = _wrap_ll("""
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = mul i32 %1, 48
  %3 = lshr i32 %2, 2
  %4 = add i32 %3, 1
  %5 = lshr i32 %4, 2
  %6 = shl i32 %5, 4
  %7 = shl i32 %4, 2
  %8 = and i32 %7, 12
  %9 = add i32 %6, %8
  call void @llvm.bifrost.st.i32(i32 %9)
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("add i32 %2, 4", out)
        self.assertIn("and i32 %3, -16", out)
        self.assertIn("add i32 %4, 4", out)
        self.assertNotIn("lshr", out)
        self.assertNotIn("shl", out)

    def test_select_chain_fold_and_dominating_branch_sink(self) -> None:
        ir = _wrap_ll("""
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp slt i32 %1, 1
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %4 = select i1 %2, float %3, float 0.000000e+00
  %5 = fmul nsz malinnan float %4, 5.000000e+00
  %6 = select i1 %2, float %5, float %4
  %7 = select i1 %2, float %6, float 0.000000e+00
  br i1 %2, label %8, label %10
8:                                                ; preds = %0
  %9 = fadd nsz malinnan float %7, 1.000000e+00
  call void @llvm.bifrost.st.f32(float %9)
  ret void
10:                                               ; preds = %0
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("select", out)
        self.assertIn("fmul nsz malinnan float %4, 5.000000e+00", out)

    def test_bitcast_phi_fold(self) -> None:
        ir = _wrap_ll("""
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  br i1 %1, label %4, label %6
4:                                                ; preds = %0
  %5 = bitcast float %2 to i32
  br label %8
6:                                                ; preds = %0
  %7 = bitcast float %3 to i32
  br label %8
8:                                                ; preds = %6, %4
  %9 = phi i32 [ %5, %4 ], [ %7, %6 ]
  %10 = bitcast i32 %9 to float
  call void @llvm.bifrost.st.f32(float %10)
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ %3, %2 ], [ %5, %4 ]", out)
        self.assertNotIn("bitcast", out)

    def test_and_of_icmps_and_xor_fcmp_and_bit_extract(self) -> None:
        ir = _wrap_ll("""
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = and i32 %1, 1
  %3 = icmp ne i32 %2, 0
  %4 = xor i1 %3, true
  %5 = and i32 %1, 2
  %6 = icmp ne i32 %5, 0
  %7 = and i1 %4, %6
  %8 = and i32 %1, 268435456
  %9 = icmp sgt i32 %8, 0
  %10 = select i1 %9, i32 -1, i32 0
  %11 = sub i32 0, %10
  %12 = call i32 @llvm.abs.i32(i32 %11, i1 false)
  %13 = select i1 %7, i32 %12, i32 0
  call void @llvm.bifrost.st.i32(i32 %13)
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("and i32 %1, 3", out)
        self.assertIn("icmp eq i32 %2, 2", out)
        self.assertIn("shl i32 %1, 3", out)
        self.assertIn("ashr i32 %4, 31", out)
        self.assertNotIn("sub i32 0", out)

    def test_xor_fcmp_inversion_and_hoist_fneg_above_fmul(self) -> None:
        ir = _wrap_ll("""
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fcmp nsz malinnan ogt float %1, 0.000000e+00
  %4 = xor i1 %3, true
  %5 = fmul nsz malinnan float %1, %2
  %6 = fneg nsz malinnan float %5
  %7 = select i1 %4, float 0.000000e+00, float %6
  call void @llvm.bifrost.st.f32(float %7)
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fcmp nsz malinnan ule float %1, 0.000000e+00", out)
        self.assertIn("fneg nsz malinnan float %1", out)
        self.assertNotIn("xor i1", out)

    def test_fold_icmp_with_select(self) -> None:
        ir = _wrap_ll("""
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp slt i32 %1, 1
  %3 = select i1 %2, i16 0, i16 1
  %4 = icmp ne i16 %3, 0
  br i1 %4, label %5, label %6
5:                                                ; preds = %0
  ret void
6:                                                ; preds = %0
  ret void
""")
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp sgt i32 %1, 0", out)
        self.assertIn("br i1 %2, label %3, label %4", out)
        self.assertNotIn("select", out)


if __name__ == "__main__":
    unittest.main()
