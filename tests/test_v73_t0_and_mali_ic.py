"""Unit tests for Checkpoint v73 (T0 pre-MaliIC:1 closure + T1 GVN/MaliIC fixes)."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.ir import LIRNode
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import are_equivalent_constants


def _wrap_ir(body: str) -> str:
    return (
        'target datalayout = "e-p:64:64:64"\n'
        "define void @__start() {\n"
        f"{body}\n"
        "}\n"
    )


class TestV73Fixes(unittest.TestCase):
    def test_are_equivalent_constants_fp32_rules(self) -> None:
        def _c(val: int, ty: str) -> LIRNode:
            return LIRNode(uid=1, op="CONST", ty=ty, const_lanes=[val])
        self.assertTrue(are_equivalent_constants(_c(0x00000000, "f32"), _c(0x80000000, "f32"), reject_zero_fp=False))
        self.assertFalse(are_equivalent_constants(_c(0x00000000, "f32"), _c(0x80000000, "f32"), reject_zero_fp=True))
        self.assertTrue(are_equivalent_constants(_c(0x7FC00000, "f32"), _c(0x7FC00001, "f32"), reject_zero_fp=False))
        self.assertTrue(are_equivalent_constants(_c(42, "i32"), _c(42, "i32")))
        self.assertFalse(are_equivalent_constants(_c(0, "i32"), _c(0x80000000, "i32")))

    def test_gvn_select_ignores_fmf_and_intersects_leader_flags(self) -> None:
        ir = _wrap_ir(
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp nsz contract malinnan oge float %1, 0.000000e+00\n"
            "  %3 = select i1 %2, float 1.000000e+00, float 0.000000e+00\n"
            "  %4 = select nsz contract malinnan i1 %2, float 1.000000e+00, float 0.000000e+00\n"
            "  %5 = fadd nsz malinnan float %3, %4\n"
            "  call void @llvm.bifrost.st.cvt.f32.p9f32(float %5, float addrspace(9)* null, i32 0)\n"
            "  ret void"
        )
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("= select "), 1)
        self.assertIn("= select i1 %2, float 1.000000e+00, float 0.000000e+00", out)

    def test_mali_ic_fpext_select_gated_by_after_pilot(self) -> None:
        ir = _wrap_ir(
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = icmp eq i32 %1, 0\n"
            "  %3 = select i1 %2, half 0xHBC00, half 0xH0000\n"
            "  %4 = fpext half %3 to float\n"
            "  %5 = fadd nsz malinnan float %4, 1.000000e+00\n"
            "  call void @llvm.bifrost.st.cvt.f32.p9f32(float %5, float addrspace(9)* null, i32 0)\n"
            "  ret void"
        )
        out_before, _ = run_mali_ic(ir, after_pilot=False)
        out_after, _ = run_mali_ic(ir, after_pilot=True)
        self.assertNotIn("fpext half", out_before)
        self.assertIn("fpext half", out_after)

    def test_mali_ic_shl_lshr_placement_at_single_use_lshr(self) -> None:
        ir = _wrap_ir(
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = lshr i32 %1, 4\n"
            "  %3 = add i32 %1, 7\n"
            "  %4 = shl i32 %2, 4\n"
            "  %5 = add i32 %4, %3\n"
            "  call void @llvm.bifrost.st.cvt.i32.p9i32(i32 %5, i32 addrspace(9)* null, i32 0)\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("%")]
        and_idx = next(i for i, ln in enumerate(lines) if "and i32" in ln and "-16" in ln)
        add7_idx = next(i for i, ln in enumerate(lines) if "add i32" in ln and ", 7" in ln)
        self.assertLess(and_idx, add7_idx)

    def test_mali_ic_freely_invert_all_users_of_icmp(self) -> None:
        ir = _wrap_ir(
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = icmp sge i32 %1, 0\n"
            "  %3 = select i1 %2, i32 10, i32 20\n"
            "  %4 = xor i1 %2, true\n"
            "  br i1 %4, label %5, label %6\n"
            "5:\n"
            "  call void @llvm.bifrost.st.cvt.i32.p9i32(i32 %3, i32 addrspace(9)* null, i32 0)\n"
            "  ret void\n"
            "6:\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp slt i32", out)
        self.assertNotIn("xor i1", out)


if __name__ == "__main__":
    unittest.main()
