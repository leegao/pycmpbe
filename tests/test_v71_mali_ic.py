import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


def _run_ic(body: str) -> str:
    ir = (
        "define void @__start() {\n"
        "0:\n"
        f"{body}\n"
        "  ret void\n"
        "}\n"
    )
    out, _ = run_mali_ic(ir)
    return out


class TestV71MaliIC(unittest.TestCase):
    def test_and_add_known_low_zeros_drops_use_for_b3_reassoc(self):
        ir = "\n".join([
            "  %1 = call i32 @llvm.bifrost.get.uniform.buffer.offset.i32(i32 0)",
            "  %2 = shl i32 %1, 4",
            "  %3 = add i32 %2, 16",
            "  %4 = and i32 %3, -16",
            "  %5 = add i32 %3, 8",
            "  call void @llvm.bifrost.st.uniform.i32(i32 %4, i32 %5)",
        ])
        out = _run_ic(ir)
        self.assertNotIn("and i32", out)
        self.assertIn("add i32", out)

    def test_bool_identity_or_x_not_x_and_select_true_false(self):
        ir = "\n".join([
            "  %1 = call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)",
            "  %2 = xor i1 %1, true",
            "  %3 = or i1 %1, %2",
            "  %4 = select i1 %1, i1 true, i1 false",
            "  %5 = select i1 %1, i1 false, i1 true",
            "  call void @llvm.bifrost.discard(i1 %3)",
            "  call void @llvm.bifrost.discard(i1 %4)",
            "  call void @llvm.bifrost.discard(i1 %5)",
        ])
        out = _run_ic(ir)
        self.assertNotIn("select i1", out)
        self.assertIn("discard(i1 true)", out)

    def test_sub_zero_select_bit0_preserves_original_and(self):
        ir = "\n".join([
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 112, i32 4)",
            "  %2 = bitcast float %1 to i32",
            "  %3 = and i32 %2, 1",
            "  %4 = icmp sgt i32 %3, 0",
            "  %5 = select i1 %4, i32 -1, i32 0",
            "  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 116, i32 4)",
            "  %7 = sub i32 0, %5",
            "  call void @llvm.bifrost.st.uniform.i32(i32 %7, i32 %2)",
        ])
        out = _run_ic(ir)
        self.assertNotIn("sub i32 0", out)
        self.assertNotIn("ashr i32", out)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        and_idx = next(i for i, l in enumerate(lines) if "and i32" in l and ", 1" in l)
        ld2_idx = next(i for i, l in enumerate(lines) if "i32 116, i32 4" in l)
        self.assertLess(and_idx, ld2_idx)

    def test_freely_invert_icmp_ne_with_selects_and_br(self):
        ir = (
            "define void @__start() {\n"
            "0:\n"
            "  %1 = call i32 @llvm.bifrost.fptoui.tz.i32.f32(float 1.000000e+00)\n"
            "  %2 = and i32 %1, 128\n"
            "  %3 = icmp ne i32 %2, 0\n"
            "  %4 = select i1 %3, i32 %1, i32 0\n"
            "  br i1 %3, label %5, label %6\n"
            "5:                                                ; preds = %0\n"
            "  call void @llvm.bifrost.st.uniform.i32(i32 %4, i32 1)\n"
            "  br label %6\n"
            "6:                                                ; preds = %5, %0\n"
            "  call void @llvm.bifrost.st.uniform.i32(i32 %4, i32 2)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp eq i32", out)
        self.assertIn("select i1", out)
        self.assertIn(", i32 0, i32", out)

    def test_fold_select_to_phi_in_phi_block(self):
        ir = (
            "define void @__start() {\n"
            "0:\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)\n"
            "  %2 = fcmp ogt float %1, 0.000000e+00\n"
            "  br i1 %2, label %3, label %4\n"
            "3:                                                ; preds = %0\n"
            "  %3a = fadd float %1, 1.000000e+00\n"
            "  br label %4\n"
            "4:                                                ; preds = %3, %0\n"
            "  %5 = phi float [ %3a, %3 ], [ %1, %0 ]\n"
            "  %6 = select i1 %2, float %5, float 0.000000e+00\n"
            "  call void @llvm.bifrost.st.uniform.f32(float %5)\n"
            "  call void @llvm.bifrost.st.uniform.f32(float %6)\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertNotIn("select i1", out)
        self.assertEqual(out.count("= phi float"), 2)


if __name__ == "__main__":
    unittest.main()
