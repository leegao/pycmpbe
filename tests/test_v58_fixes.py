"""Unit tests for Checkpoint v58 reverse-engineered compiler parity fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.cli import IMPLEMENTED_NEWPM_PASSES
from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import run_mali_uniform_allocation
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestCheckpointV58Fixes(unittest.TestCase):
    def test_find_best_block_trysink_transitive_closure_and_reverse_order(self) -> None:
        """Mali::FindBestBlock::trySink (0x244e0a0) sinks ld.attr + same-block pure users
        together in reverse candidate order, preserving program order in BestBB."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = call i32 @llvm.bifrost.get.instance.index()
  %3 = icmp eq i32 %1, 0
  %4 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %1, i32 %2, i32 6, i32 1)
  %5 = extractelement <4 x float> %4, i64 0
  %6 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %1, i32 %2, i32 8, i32 1)
  br i1 %3, label %9, label %7
7:                                                ; preds = %0
  %8 = extractelement <4 x float> %6, i64 0
  %10 = fadd nsz malinnan float %5, %8
  br label %9
9:                                                ; preds = %7, %0
  ret void
}
"""
        out, changed = run_mali_uniform_allocation(ir)
        self.assertTrue(changed)
        # Both ld.attr 6 (+ its extractelement) and ld.attr 8 sink into block %7,
        # with ld.attr 6 + extractelement appearing BEFORE ld.attr 8.
        idx_attr6 = out.find("ld.attr.v4f32(i32 %1, i32 %2, i32 6, i32 1)")
        idx_ext6 = out.find("extractelement <4 x float>", idx_attr6)
        idx_attr8 = out.find("ld.attr.v4f32(i32 %1, i32 %2, i32 8, i32 1)")
        idx_br = out.find("br i1 %3")
        self.assertGreater(idx_attr6, idx_br)
        self.assertLess(idx_attr6, idx_ext6)
        self.assertLess(idx_ext6, idx_attr8)

    def test_find_best_block_phi_all_incoming_ncd_blocks_sinking(self) -> None:
        """trySink computes NCD over all incoming blocks of a PHINode, preventing
        incorrect sinking when a PHI merges another branch anchored at entry."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = call i32 @llvm.bifrost.get.instance.index()
  %3 = icmp eq i32 %1, 0
  %4 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %1, i32 %2, i32 3, i32 1)
  %5 = extractelement <4 x float> %4, i64 0
  br i1 %3, label %7, label %6
6:                                                ; preds = %0
  br label %7
7:                                                ; preds = %6, %0
  %8 = phi float [ %5, %6 ], [ 0.000000e+00, %0 ]
  ret void
}
"""
        out, _ = run_mali_uniform_allocation(ir)
        # ld.attr 3 must remain in entry block before br i1 %3
        self.assertLess(out.find("ld.attr.v4f32"), out.find("br i1 %3"))

    def test_uniform_allocation_dynamic_offset_slot2(self) -> None:
        """Dynamic-offset ld.uniform.i32 with flags=0 binds to slot 2, while
        constant-offset ld.uniform.f32 binds to slot 0."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.do.not.pilot.i32(i32 88)
  %2 = call i32 @llvm.bifrost.get.buffer.of(metadata !24, i32 1)
  %3 = call i32 @llvm.bifrost.ld.uniform.i32(i32 %2, i32 %1, i32 0)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 %2, i32 16, i32 4)
  ret void
}
"""
        out, changed = run_mali_uniform_allocation(ir)
        self.assertTrue(changed)
        self.assertIn("ld.uniform.i32(i32 2, i32 %1, i32 0)", out)
        self.assertIn("ld.uniform.f32(i32 0, i32 16, i32 4)", out)

    def test_lsv_addrspace1_contiguous_float_loads(self) -> None:
        """MaliLoadStoreVectorizer merges contiguous addrspace(1) GEP+bitcast+load float
        chains into <3 x float> load with descending-lane extractelements."""
        ir = """define void @__start() #0 {
  %1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 104, i32 62)
  %2 = getelementptr i8, i8 addrspace(1)* %1, i64 160
  %3 = bitcast i8 addrspace(1)* %2 to float addrspace(1)*
  %4 = load float, float addrspace(1)* %3, align 4, !invariant.load !1
  %5 = getelementptr i8, i8 addrspace(1)* %1, i64 164
  %6 = bitcast i8 addrspace(1)* %5 to float addrspace(1)*
  %7 = load float, float addrspace(1)* %6, align 4, !invariant.load !1
  %8 = getelementptr i8, i8 addrspace(1)* %1, i64 168
  %9 = bitcast i8 addrspace(1)* %8 to float addrspace(1)*
  %10 = load float, float addrspace(1)* %9, align 4, !invariant.load !1
  %11 = fadd nsz malinnan float %4, %7
  %12 = fadd nsz malinnan float %11, %10
  ret void
}
"""
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertIn("bitcast i8 addrspace(1)* %2 to <3 x float> addrspace(1)*", out)
        self.assertIn("load <3 x float>, <3 x float> addrspace(1)* %3, align 4", out)
        self.assertIn("extractelement <3 x float> %4, i64 2", out)
        self.assertIn("extractelement <3 x float> %4, i64 1", out)
        self.assertIn("extractelement <3 x float> %4, i64 0", out)

    def test_gvn_as3_cross_type_store_to_load_forwarding(self) -> None:
        """GVNPass::processLoad forwards store float to addrspace(3) @_53 into
        load i32 + bitcast i32->float by materializing bitcast float->i32 at store block end."""
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  store float %1, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i32 0, i64 4) to float addrspace(3)*), align 4
  br label %2
2:                                                ; preds = %0
  %3 = load i32, i32 addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_53, i32 0, i64 4) to i32 addrspace(3)*), align 4
  %4 = bitcast i32 %3 to float
  %5 = fadd nsz malinnan float %4, 1.000000e+00
  ret void
}
"""
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertIn("bitcast float %1 to i32", out)
        self.assertNotIn("load i32", out)
        self.assertIn("fadd nsz malinnan float %1, 1.000000e+00", out)

    def test_gvn_thread_cmp_over_phi_sext_i1(self) -> None:
        """GVN ThreadCmpOverPHI simplifies icmp ne (phi [sext i1 %X], [sext i1 %X]), 0 -> %X."""
        ir = """define void @__start() #0 {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  br i1 %2, label %3, label %5
3:                                                ; preds = %0
  %4 = sext i1 %2 to i32
  br label %7
5:                                                ; preds = %0
  %6 = sext i1 %2 to i32
  br label %7
7:                                                ; preds = %5, %3
  %8 = phi i32 [ %4, %3 ], [ %6, %5 ]
  %9 = icmp ne i32 %8, 0
  %10 = select i1 %9, float 1.000000e+00, float 0.000000e+00
  ret void
}
"""
        out, changed = run_gvn_pass(ir)
        self.assertTrue(changed)
        self.assertIn("select i1 %2, float 1.000000e+00, float 0.000000e+00", out)

    def test_mali_ic_fneg_of_fsub_nsz(self) -> None:
        """InstCombinerImpl::visitFNeg folds single-use fneg nsz (fsub nsz A, B) -> fsub nsz B, A
        and dead-code-eliminates the original fsub."""
        ir = """define void @__start() #0 {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fsub nsz malinnan float %1, %2
  %5 = fneg nsz malinnan float %4
  %6 = fadd nsz malinnan float %5, %3
  call void @llvm.bifrost.blend.f32(float %6)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("fsub nsz malinnan float %2, %1", out)
        self.assertNotIn("fsub nsz malinnan float %1, %2", out)
        self.assertIn("fadd nsz malinnan float %4, %3", out)

    def test_mali_split_selects_in_implemented_newpm_passes(self) -> None:
        """MaliSplitSelects (final NewPM pass) is enabled in IMPLEMENTED_NEWPM_PASSES."""
        self.assertIn("MaliSplitSelects", IMPLEMENTED_NEWPM_PASSES)
        self.assertIn("MaliUniformAllocation", IMPLEMENTED_NEWPM_PASSES)
        self.assertIn("MaliLoadStoreVectorizer", IMPLEMENTED_NEWPM_PASSES)


if __name__ == "__main__":
    unittest.main()
