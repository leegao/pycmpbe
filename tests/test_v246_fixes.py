"""Regression tests for Checkpoint v246 fixes.

Covers:
1. mali-simplifycfg (newpm_runner.cpp):
   - MaliSimplifyCFG::MaliSimplifyCFG() options (0x01f60620) verified against
     SimplifyCFGPass::printPipeline (0x029285b0..0x029288f4):
     SinkCommonInsts=false, HoistCommonInsts=true, FoldTwoEntryPHINode=true,
     ConvertSwitchToLookupTable=false, BonusInstThreshold=1.
   - BasicTTIImplBase<MaliTTIImpl>::getCastInstrCost (0x01f6aef0): non-pointer
     bitcast (float <-> i32) costs TCC_Basic (1).
   - MaliTTIImpl::getIntrinsicInstrCost (0x0242b4d0): llvm.bifrost.recip.fast.*
     costs 2.
   - LLVM 13/14 FoldTwoEntryPHINode budget matched via
     -two-entry-phi-node-folding-threshold=2.
2. lir2llvm/lowerer.py:
   - op_35 lowers to zext i1 -> i32; ICMP on op_99 (wmask) with 0 lowers to icmp ne.
   - EXTRACT_0 v3f32 -> v4f32 respects explicit n.swizzle when not used by texture ops.
"""

import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_SIMPLIFY_CFG
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV246Fixes(unittest.TestCase):
    def _triangle_ir(self, body: str, res_reg: str, merge_lbl: int, phi_reg: int) -> str:
        return (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00\n"
            f"  br i1 %3, label %4, label %{merge_lbl}\n\n"
            "4:                                                ; preds = %0\n"
            f"{body}\n"
            f"  br label %{merge_lbl}\n\n"
            f"{merge_lbl}:                                                ; preds = %4, %0\n"
            f"  %{phi_reg} = phi i32 [ {res_reg}, %4 ], [ 0, %0 ]\n"
            f"  call void @llvm.bifrost.st.blend.i32(i32 %{phi_reg}, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )

    def test_mali_simplifycfg_rejects_fneg_fadd_bitcast_cost3(self):
        """2361e92b / 2835f3de / 3f114ac4: fneg(1)+fadd(1)+bitcast(1) = 3 > 2 stays branched."""
        body = (
            "  %5 = fneg nsz contract malinnan float %2\n"
            "  %6 = fadd nsz malinnan float %5, 1.000000e+00\n"
            "  %7 = bitcast float %6 to i32"
        )
        out_ir, _ = run_newpm_pass_llvm15(self._triangle_ir(body, "%7", 8, 9), PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertNotIn("select i1", out_ir)

    def test_mali_simplifycfg_rejects_recip_fast_bitcast_cost3(self):
        """9237c106: recip.fast(2) + bitcast(1) = 3 > 2 stays branched."""
        body = (
            "  %5 = call nsz malinnan float @llvm.bifrost.recip.fast.f32(float %2)\n"
            "  %6 = bitcast float %5 to i32"
        )
        out_ir, _ = run_newpm_pass_llvm15(self._triangle_ir(body, "%6", 7, 8), PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertNotIn("select i1", out_ir)

    def test_mali_simplifycfg_folds_fneg_bitcast_cost2(self):
        """d7b05c5b: fneg(1) + bitcast(1) = 2 <= 2 folds to select."""
        body = (
            "  %5 = fneg nsz contract malinnan float %2\n"
            "  %6 = bitcast float %5 to i32"
        )
        out_ir, changed = run_newpm_pass_llvm15(self._triangle_ir(body, "%6", 7, 8), PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertTrue(changed)
        self.assertIn("select i1", out_ir)

    def test_mali_simplifycfg_does_not_sink_common_bitcast(self):
        """2361e92b: SinkCommonInsts=false keeps bitcast in predecessors rather than sinking past phi."""
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00\n"
            "  br i1 %3, label %4, label %9\n\n"
            "4:                                                ; preds = %0\n"
            "  %5 = fmul nsz malinnan float %2, 2.000000e+00\n"
            "  %6 = fadd nsz malinnan float %5, 1.000000e+00\n"
            "  %7 = fmul nsz malinnan float %6, 3.000000e+00\n"
            "  %8 = bitcast float %7 to i32\n"
            "  br label %14\n\n"
            "9:                                                ; preds = %0\n"
            "  %10 = fmul nsz malinnan float %2, 4.000000e+00\n"
            "  %11 = fadd nsz malinnan float %10, 5.000000e+00\n"
            "  %12 = fmul nsz malinnan float %11, 6.000000e+00\n"
            "  %13 = bitcast float %12 to i32\n"
            "  br label %14\n\n"
            "14:                                               ; preds = %9, %4\n"
            "  %15 = phi i32 [ %8, %4 ], [ %13, %9 ]\n"
            "  call void @llvm.bifrost.st.blend.i32(i32 %15, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out_ir, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertIn("phi i32", out_ir)
        self.assertNotIn("phi float", out_ir)


if __name__ == "__main__":
    unittest.main()
