"""Unit tests for Checkpoint v238 fixes:
1. LIR cse_nodes: compares full const_lanes on vector CONST nodes
   (sym.cmpbep_phi_nodes_are_equal 0x1d9fc00 -> sym.node_cse_equal).
2. DummyModulePass: vNf16 vector constant formatting in lir_const_to_llvm /
   lir_const_lane_to_llvm.
3. mali-simplifycfg: malinnan treated as a poison-generating fast-math flag in
   FoldBranchToCommonDest (emitting select i1 instead of and/or i1).
4. MaliScalarizer: fptrunc <4 x float> to <4 x half> emits two Valhall packed
   <2 x half> insertelement pairs right after the 4 scalar fptruncs.
5. MaliPRE: fadd nsz %phi, <float const> scalar PRE across 0.0-edge PHI, and
   select i1 %cond, C, %phi scalar PRE across a const-edge PHI.
6. GVNPass (libpyllvm15.so): readnone attributes on @llvm.bifrost.sqrt.fast.f32
   and internal addrspace(3) globals enable store-to-load forwarding across
   math intrinsics.
7. MaliIC: guard against None deleted lines in xor-not branch-inversion prepass.
"""

from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRNode
from mali_r54p3_cmpbe.lir2llvm.types import lir_const_to_llvm
from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_mali_pre
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.passes.cse_dce import _cse_function
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_GVN
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV238Fixes(unittest.TestCase):
    def test_cse_nodes_distinguishes_vector_const_lanes(self) -> None:
        # Two v4f32 CONST nodes with identical imm_text="0" (lane 0) but different
        # upper lanes, feeding two PHIs in a merge block. CSE must NOT merge the
        # two distinct PHIs, while a third PHI with identical const_lanes MUST merge.
        zero_v4 = LIRNode(
            uid=1, op="CONST", ty="v4f32", imm_text="0", const_lanes=[0, 0, 0, 0]
        )
        nonzero_v4 = LIRNode(
            uid=2,
            op="CONST",
            ty="v4f32",
            imm_text="0",
            const_lanes=[0, 0x3FC00000, 0, 0x3F800000],
        )
        dup_nonzero_v4 = LIRNode(
            uid=3,
            op="CONST",
            ty="v4f32",
            imm_text="0",
            const_lanes=[0, 0x3FC00000, 0, 0x3F800000],
        )
        cond = LIRNode(uid=4, op="CONST", ty="b", imm_text="1")
        bb0 = LIRBlock(
            bb_id=0,
            nodes=[zero_v4, nonzero_v4, dup_nonzero_v4, cond],
            succs=[1, 2],
            cond_uid=4,
        )
        bb1 = LIRBlock(bb_id=1, nodes=[], succs=[2])
        phi_a = LIRNode(uid=10, op="PHI", ty="v4f32", args=[1, 2], phi_preds=[0, 1])
        phi_b = LIRNode(uid=11, op="PHI", ty="v4f32", args=[2, 2], phi_preds=[0, 1])
        phi_b_dup = LIRNode(uid=12, op="PHI", ty="v4f32", args=[3, 2], phi_preds=[0, 1])
        use = LIRNode(uid=13, op="ADD", ty="v4f32", args=[10, 11])
        use_dup = LIRNode(uid=14, op="ADD", ty="v4f32", args=[11, 12])
        bb2 = LIRBlock(bb_id=2, nodes=[phi_a, phi_b, phi_b_dup, use, use_dup])
        fn = LIRFunction(name="main", blocks=[bb0, bb1, bb2])
        _cse_function(fn)
        # phi_a (uses all-zero uid=1) and phi_b (uses nonzero uid=2) must NOT merge.
        self.assertEqual(use.args, [10, 11])
        # phi_b_dup (uses dup_nonzero uid=3, same lanes as uid=2) MUST merge to phi_b (11).
        self.assertEqual(use_dup.args, [11, 11])

    def test_lir_const_to_llvm_v2f16_vector(self) -> None:
        node = LIRNode(
            uid=10,
            op="CONST",
            ty="v2f16",
            imm_text="1006648320",  # 0x3C003C00 -> <half 0xH3C00, half 0xH3C00>
        )
        out = lir_const_to_llvm(node)
        self.assertEqual(out, "<half 0xH3C00, half 0xH3C00>")

    def test_fold_branch_to_common_dest_select_for_malinnan_fcmp(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp nsz contract malinnan ogt float %1, 0.000000e+00\n"
            "  br i1 %2, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fcmp nsz contract malinnan olt float %1, 5.000000e-01\n"
            "  br i1 %11, label %30, label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  ret void\n"
            "30:                                               ; preds = %10\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("select i1", out)
        self.assertNotIn("and i1", out)

    def test_mali_scalarizer_fptrunc_v4f32_to_v4f16_emits_v2f16_pairs(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call <4 x float> @llvm.bifrost.ld.uniform.v4f32(i32 0, i32 0, i32 0)\n"
            "  %2 = fptrunc <4 x float> %1 to <4 x half>\n"
            "  %3 = extractelement <4 x half> %2, i32 0\n"
            "  %4 = extractelement <4 x half> %2, i32 1\n"
            "  %5 = extractelement <4 x half> %2, i32 2\n"
            "  %6 = extractelement <4 x half> %2, i32 3\n"
            "  call void @llvm.bifrost.st.var.f16(half %3, i32 0)\n"
            "  call void @llvm.bifrost.st.var.f16(half %4, i32 1)\n"
            "  call void @llvm.bifrost.st.var.f16(half %5, i32 2)\n"
            "  call void @llvm.bifrost.st.var.f16(half %6, i32 3)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertEqual(out.count("fptrunc float"), 4)
        self.assertEqual(out.count("insertelement <2 x half> undef,"), 2)
        self.assertEqual(out.count("insertelement <2 x half> %"), 2)

    def test_mali_pre_hoists_fadd_nsz_phi_const(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp nsz contract ogt float %1, 0.000000e+00\n"
            "  br i1 %2, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fmul nsz malinnan float %1, 2.000000e+00\n"
            "  br label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  %21 = phi float [ 0.000000e+00, %0 ], [ %11, %10 ]\n"
            "  %22 = fadd nsz malinnan float %21, 0xBFE3333340000000\n"
            "  %23 = fmul nsz malinnan float %22, 1.000000e+02\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_pre(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ 0xBFE3333340000000, %0 ]", out)

    def test_mali_pre_hoists_select_across_const_edge_phi(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  %2 = fcmp nsz contract ogt float %1, 0.000000e+00\n"
            "  %3 = fcmp nsz contract olt float %1, 5.000000e+00\n"
            "  br i1 %2, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = fmul nsz malinnan float %1, 2.000000e+00\n"
            "  br label %20\n"
            "20:                                               ; preds = %0, %10\n"
            "  %21 = phi float [ 0.000000e+00, %0 ], [ %11, %10 ]\n"
            "  %22 = select i1 %3, float 0.000000e+00, float %21\n"
            "  store float %22, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_pre(ir)
        self.assertTrue(changed)
        self.assertIn("phi float [ 0.000000e+00, %0 ]", out)
        # select should be hoisted into the non-const predecessor before the merge phi
        self.assertLess(out.index("select i1"), out.index("phi float"))

    def test_gvn_forwards_addrspace3_across_bifrost_sqrt(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)\n"
            "  store float %1, float addrspace(3)* bitcast (i8 addrspace(3)* "
            "getelementptr inbounds ([64 x i8], [64 x i8] addrspace(3)* @_53, i32 0, i64 4) "
            "to float addrspace(3)*), align 4\n"
            "  %2 = call nsz malinnan float @llvm.bifrost.sqrt.fast.f32(float %1)\n"
            "  %3 = load float, float addrspace(3)* bitcast (i8 addrspace(3)* "
            "getelementptr inbounds ([64 x i8], [64 x i8] addrspace(3)* @_53, i32 0, i64 4) "
            "to float addrspace(3)*), align 4\n"
            "  %4 = fadd float %2, %3\n"
            "  store float %4, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_GVN)
        self.assertTrue(changed)
        self.assertNotIn("load float, float addrspace(3)*", out)

    def test_mali_ic_multiple_dead_xor_not_no_crash(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)\n"
            "  %2 = icmp eq i32 %1, 0\n"
            "  %3 = xor i1 %2, true\n"
            "  br i1 %2, label %10, label %20\n"
            "10:                                               ; preds = %0\n"
            "  %11 = icmp ne i32 %1, 1\n"
            "  %12 = xor i1 %11, true\n"
            "  br i1 %11, label %20, label %30\n"
            "20:                                               ; preds = %0, %10\n"
            "  ret void\n"
            "30:                                               ; preds = %10\n"
            "  ret void\n"
            "}\n"
        )
        out, _ = run_mali_ic(ir)
        self.assertIn("define void @__start()", out)


if __name__ == "__main__":
    unittest.main()
