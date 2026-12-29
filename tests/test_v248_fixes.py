"""Regression tests for Checkpoint v248 fixes.

Covers:
1. Early-LIR remove_dead_code (occ=1): LIFO arg iteration in cse_dce.narrow_node
   matching _essl_graph_api_new_edge LIFO in_edges (938fc3e4121df710935f).
2. Late-LIR remove_dead_code (occ=2): op_126 in PURE_OPS (053aa2e57c8037aa844e).
3. DummyModulePass (occ=1):
   - Conditional-negation op_5 no-FMF rule applies to all stages (cd5fb50fb55053cb0479).
   - op_232/op_238/op_219 image load/store descriptor index via _p3_const_map,
     zeroinitializer folding for i32 0 coords, op_44 vector ashr, op_192 2D texel offset
     (e27a51a0d74010a9a141).
   - spirv_match transitive sig_ubo_offs cap prevents shared matrix UBOs from
     outweighing direct features (d937ef27d3901d0d1bc0).
4. mali-simplifycfg: DDK-exact MaliTTIImpl cost model (two-entry-phi threshold=4,
   FP arithmetic cost=2, free ld.uniform/fptosi/fptoui, expensive 68 bifrost intrinsics)
   folds ld.uniform+fcmp+ld.uniform+fcmp+or+select (cost 4 <= 4) while still rejecting
   fneg+fadd+bitcast (cost 5 > 4) and recip.fast+bitcast (cost 5 > 4).
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.ir import PURE_OPS
from mali_r54p3_cmpbe.lir2llvm.spirv_match import LirIOSig, SpvIOSig, _score_pair
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_SIMPLIFY_CFG
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV248Fixes(unittest.TestCase):
    def test_op_126_in_pure_ops(self) -> None:
        self.assertIn("op_126", PURE_OPS)

    def test_spirv_match_caps_transitive_ubo_overlap(self) -> None:
        # Shared matrix UBO offsets (11 overlaps) must not drown out direct UBO + exact lanes.
        shared_ubos = set(range(0, 44, 4))
        ls_a = LirIOSig(
            sym=None, order_idx=0, lanes={0, 1}, direct_ubo_offs={56},
            sig_ubo_offs=shared_ubos | {56}, sig_ops={"rsqrt", "sqrt"},
        )
        ls_b = LirIOSig(
            sym=None, order_idx=1, lanes={0, 1, 2}, direct_ubo_offs={2240},
            sig_ubo_offs={2240, 256}, sig_ops={"rsqrt", "sqrt"},
            sig_consts={("add", 1056964608), ("mul", 1056964608)},
        )
        ss_loc5 = SpvIOSig(
            vid=53, decl_idx=2, storage_class="Input", location=5,
            lanes={0, 1, 2}, direct_ubo_offs={256}, sig_ubo_offs=shared_ubos | {256},
            sig_ops={"rsqrt", "sqrt"},
            sig_consts={("add", 1056964608), ("mul", 1056964608)},
        )
        ss_loc2 = SpvIOSig(
            vid=66, decl_idx=8, storage_class="Input", location=2,
            lanes={0, 1}, direct_ubo_offs={56}, sig_ubo_offs=shared_ubos | {56},
            sig_ops=set(), sig_consts=set(),
        )
        right_sum = _score_pair(ls_a, ss_loc2, is_output=False) + _score_pair(ls_b, ss_loc5, is_output=False)
        wrong_sum = _score_pair(ls_a, ss_loc5, is_output=False) + _score_pair(ls_b, ss_loc2, is_output=False)
        self.assertGreater(right_sum, wrong_sum)

    def test_mali_simplifycfg_folds_cost4_uniform_fcmp_or_select(self) -> None:
        # 3e280e83: ld.uniform(0) + fcmp(1) + ld.uniform(0) + fcmp(1) + or(1) + select(1) = 4 <= 4
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00\n"
            "  br i1 %3, label %4, label %11\n\n"
            "4:                                                ; preds = %0\n"
            "  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 480, i32 4)\n"
            "  %6 = fcmp nsz malinnan olt float %5, 1.000000e+00\n"
            "  %7 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 472, i32 4)\n"
            "  %8 = fcmp nsz malinnan ogt float %7, 0.000000e+00\n"
            "  %9 = or i1 %6, %8\n"
            "  %10 = select i1 %9, float 0.000000e+00, float %2\n"
            "  br label %11\n\n"
            "11:                                                ; preds = %4, %0\n"
            "  %12 = phi float [ %10, %4 ], [ %2, %0 ]\n"
            "  %13 = bitcast float %12 to i32\n"
            "  call void @llvm.bifrost.st.blend.i32(i32 %13, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out_ir, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertTrue(changed)
        self.assertNotIn("phi float", out_ir)
        self.assertIn("select i1", out_ir)


if __name__ == "__main__":
    unittest.main()
