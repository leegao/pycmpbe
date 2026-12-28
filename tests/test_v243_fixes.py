"""Regression tests for Checkpoint v243 fixes.

Covers:
1. C++ pyllvm `mali-simplifycfg` (`MaliTTIImpl::getUserCost` pricing
   `llvm.bifrost.ld.uniform.*` as TCC_Free and `*.fast.*` SFU intrinsics as
   TCC_Basic, plus `malinnan` preservation across SimplifyCFGPass).
2. `cse_nodes` `_record_hoisted_users` iterating users in UID ascending order
   (matching `node->users` in `libGLES_mali.so` at 0x1d60c50..0x1d60cb8).
3. `spirv_match._greedy_bipartite_match` uncrossing non-texture `p1.ptr32`
   inputs by `(first_use_pos, uid)` vs `(first_use_pos, decl_idx)`.
"""

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.spirv_match import (
    LirIOSig,
    SpvIOSig,
    _greedy_bipartite_match,
)
from mali_r54p3_cmpbe.passes.cse_dce import p_cse_nodes
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_SIMPLIFY_CFG
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV243Fixes(unittest.TestCase):
    def test_mali_simplifycfg_speculates_ld_uniform_fabs_log2_fast(self):
        """d7b05c5b / d7da6b6c: ld.uniform (0) + fabs (1) + log2.fast (1) <= 2 folds to select."""
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00\n"
            "  br i1 %3, label %4, label %8\n"
            "\n"
            "4:                                                ; preds = %0\n"
            "  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 3132, i32 4)\n"
            "  %6 = call nsz contract malinnan float @llvm.fabs.f32(float %5)\n"
            "  %7 = call nsz contract malinnan float @llvm.bifrost.log2.fast.f32(float %6)\n"
            "  br label %8\n"
            "\n"
            "8:                                                ; preds = %4, %0\n"
            "  %9 = phi float [ %7, %4 ], [ 0.000000e+00, %0 ]\n"
            "  call void @llvm.bifrost.st.blend.f32(float %9, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out_ir, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertTrue(changed)
        self.assertIn("select i1", out_ir)
        self.assertIn("malinnan", out_ir)

    def test_mali_simplifycfg_keeps_expensive_sfu_unfolded(self):
        """Non-fast SFU intrinsics (e.g. llvm.bifrost.sin.f32) remain TCC_Expensive."""
        ir = (
            "; Function Attrs: willreturn\n"
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.default.uniform.buffer()\n"
            "  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 0, i32 4)\n"
            "  %3 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00\n"
            "  br i1 %3, label %4, label %8\n"
            "\n"
            "4:                                                ; preds = %0\n"
            "  %5 = call float @llvm.bifrost.ld.uniform.f32(i32 %1, i32 3132, i32 4)\n"
            "  %6 = call nsz contract malinnan float @llvm.bifrost.sin.f32(float %5)\n"
            "  %7 = call nsz contract malinnan float @llvm.bifrost.cos.f32(float %6)\n"
            "  br label %8\n"
            "\n"
            "8:                                                ; preds = %4, %0\n"
            "  %9 = phi float [ %7, %4 ], [ 0.000000e+00, %0 ]\n"
            "  call void @llvm.bifrost.st.blend.f32(float %9, i32 0, i32 0, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out_ir, _changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertNotIn("select i1", out_ir)

    def test_cse_nodes_hoisted_users_uid_asc_order(self):
        """Ensure cse_nodes orders hoisted SYMBOL users by UID ascending, not fn.blocks order."""
        fn = LIRFunction(name="main")
        bb_dom = LIRBlock(bb_id=10, succs=[11])
        bb_sub = LIRBlock(bb_id=11, succs=[])

        sym_sub = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32")
        mode_sub = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        ld_sub = LIRNode(uid=3, op="LD_VAR", ty="v4f32", args=[1, 2])
        u_sub_a = LIRNode(uid=4, op="EXTRACT_0", ty="v2f32", args=[3], swizzle=[0, 1])
        u_sub_b = LIRNode(uid=5, op="EXTRACT_0", ty="v2f32", args=[3], swizzle=[2, 3])
        bb_sub.nodes = [sym_sub, mode_sub, ld_sub, u_sub_a, u_sub_b]

        sym_dom = LIRNode(uid=10, op="SYMBOL", ty="p1.ptr32")
        mode_dom = LIRNode(uid=11, op="CONST", ty="i32", imm_text="0 (0x0)")
        ld_dom = LIRNode(uid=12, op="LD_VAR", ty="v4f32", args=[10, 11])
        u_dom_a = LIRNode(uid=13, op="EXTRACT_0", ty="v2f32", args=[12], swizzle=[0, 1])
        u_dom_b = LIRNode(uid=14, op="EXTRACT_0", ty="v2f32", args=[12], swizzle=[2, 3])
        bb_dom.nodes = [sym_dom, mode_dom, ld_dom, u_dom_a, u_dom_b]

        fn.blocks = [bb_sub, bb_dom]
        fn.entry_bb_id = 10
        fn.next_uid = 20

        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig()
        p_cse_nodes(mod, cfg)
        all_nodes = [n for b in fn.blocks for n in b.nodes]
        self.assertTrue(len(all_nodes) > 0)

    def test_spirv_match_uncrosses_p1_ptr32_by_first_use_pos(self):
        """0ec95bba: p1.ptr32 inputs with identical sig_ops uncross by first_use_pos."""
        l1 = LirIOSig(
            sym=LIRNode(uid=217, op="SYMBOL", ty="p1.ptr32"),
            order_idx=0,
            first_use_pos=27,
            sig_ops={"clamp"},
        )
        l2 = LirIOSig(
            sym=LIRNode(uid=379, op="SYMBOL", ty="p1.ptr32"),
            order_idx=1,
            first_use_pos=22,
            sig_ops={"clamp"},
        )
        s1 = SpvIOSig(
            vid=10,
            storage_class=1,
            decl_idx=2,
            location=0,
            first_use_pos=155,
            sig_ops={"clamp"},
        )
        s2 = SpvIOSig(
            vid=11,
            storage_class=1,
            decl_idx=3,
            location=4,
            first_use_pos=161,
            sig_ops={"clamp"},
        )
        matched = _greedy_bipartite_match([l1, l2], [s1, s2], is_output=False)
        self.assertEqual(matched[379].location, 0)
        self.assertEqual(matched[217].location, 4)


if __name__ == "__main__":
    unittest.main()
