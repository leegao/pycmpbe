import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import build_arg_parser, compile_spirv_to_lir_and_llvm
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg


def _wrap_fn(body: str) -> str:
    return f"define void @__start() {{\n{body}\n}}\n"


class TestV50Fixes(unittest.TestCase):
    def test_cli_wide_flag(self):
        args = build_arg_parser().parse_args(["--spirv", "a.spv", "--waterfall", "--wide"])
        self.assertTrue(args.wide)
        self.assertTrue(args.waterfall)

    def test_ddafd990_and_de5a8b33_direct_mul_fneg_disambiguation(self):
        spv1 = sorted(Path("shaders/sweep-200").glob("ddafd990*.spv"))[0]
        ll1 = compile_spirv_to_lir_and_llvm(spv1, stop_at="DummyModulePass").llvm_ir
        self.assertLess(
            ll1.find("get.attribute.index(metadata !10)"),
            ll1.find("get.attribute.index(metadata !8)"),
        )
        spv2 = sorted(Path("shaders/sweep-200").glob("de5a8b33*.spv"))[0]
        ll2 = compile_spirv_to_lir_and_llvm(spv2, stop_at="DummyModulePass").llvm_ir
        self.assertLess(
            ll2.find("get.attribute.index(metadata !6)"),
            ll2.find("get.attribute.index(metadata !5)"),
        )

    def test_simplifycfg_speculatively_execute_bitcast_and_lifo_preds(self):
        ir = _wrap_fn(
            "  %1 = call i1 @llvm.bifrost.cf.provably.uniform()\n"
            "  br i1 %1, label %2, label %5\n"
            "2: ; preds = %0\n"
            "  %3 = icmp eq i32 1, 2\n"
            "  br i1 %3, label %4, label %5\n"
            "4: ; preds = %2\n"
            "  %6 = bitcast float 1.000000e+00 to i32\n"
            "  br label %5\n"
            "5: ; preds = %0, %2, %4\n"
            "  %7 = phi i32 [ 10, %0 ], [ %6, %4 ], [ 20, %2 ]\n"
            "  ret void"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %3, i32 %4, i32 20", out)
        self.assertIn("; preds = %2, %0", out)
        self.assertIn("phi i32 [ 10, %0 ], [ %5, %2 ]", out)

    def test_simplifycfg_empty_phi_block_merge(self):
        ir = _wrap_fn(
            "  %1 = icmp eq i32 0, 1\n"
            "  br i1 %1, label %5, label %2\n"
            "2: ; preds = %0\n"
            "  %3 = icmp eq i32 1, 2\n"
            "  br i1 %3, label %6, label %4\n"
            "4: ; preds = %2\n"
            "  br label %7\n"
            "5: ; preds = %0\n"
            "  br label %8\n"
            "6: ; preds = %2\n"
            "  br label %7\n"
            "7: ; preds = %6, %4\n"
            "  %9 = phi i32 [ 1, %4 ], [ 2, %6 ]\n"
            "  br label %8\n"
            "8: ; preds = %5, %7\n"
            "  %10 = phi i32 [ 3, %5 ], [ %9, %7 ]\n"
            "  ret void"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("phi i32 [ 3, %0 ], [ 1, %4 ], [ 2, %5 ]", out)

    def test_scalarizer_isnan_v2i1_v2f32_and_const_vec_shuffle(self):
        ir = _wrap_fn(
            "  %1 = insertelement <2 x float> undef, float 1.000000e+00, i32 0\n"
            "  %2 = insertelement <2 x float> %1, float 2.000000e+00, i32 1\n"
            "  %3 = call <2 x i1> @llvm.bifrost.isnan.v2i1.v2f32(<2 x float> %2)\n"
            "  %4 = extractelement <2 x i1> %3, i32 0\n"
            "  %5 = extractelement <2 x i1> %3, i32 1\n"
            "  %6 = select i1 %4, float 0.000000e+00, float 1.000000e+00\n"
            "  %7 = select i1 %5, float 0.000000e+00, float 2.000000e+00\n"
            "  ret void"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertIn("call i1 @llvm.bifrost.isnan.i1.f32(float 1.000000e+00)", out)
        self.assertIn("call i1 @llvm.bifrost.isnan.i1.f32(float 2.000000e+00)", out)
        self.assertNotIn("insertelement", out)

    def test_scalarizer_vec_phi_and_lifo_gather_order(self):
        ir = _wrap_fn(
            "  %1 = icmp eq i32 0, 1\n"
            "  br i1 %1, label %2, label %3\n"
            "2: ; preds = %0\n"
            "  %4 = insertelement <2 x float> undef, float 1.000000e+00, i32 0\n"
            "  %5 = insertelement <2 x float> %4, float 2.000000e+00, i32 1\n"
            "  br label %6\n"
            "3: ; preds = %0\n"
            "  %7 = insertelement <2 x float> undef, float 3.000000e+00, i32 0\n"
            "  %8 = insertelement <2 x float> %7, float 4.000000e+00, i32 1\n"
            "  br label %6\n"
            "6: ; preds = %2, %3\n"
            "  %9 = phi <2 x float> [ %5, %2 ], [ %8, %3 ]\n"
            "  %10 = extractelement <2 x float> %9, i32 0\n"
            "  ret void"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ 1.000000e+00, %2 ], [ 3.000000e+00, %3 ]", out)
        self.assertIn("phi float [ 2.000000e+00, %2 ], [ 4.000000e+00, %3 ]", out)
        self.assertNotIn("insertelement", out)


if __name__ == "__main__":
    unittest.main()
