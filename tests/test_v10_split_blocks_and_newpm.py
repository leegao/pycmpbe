"""Checkpoint v10 unit tests: split_blocks RPO order + PHI fixup and NewPM LLVM-IR passes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_dce_pass, run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.pipeline import run_newpm_pipeline
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.passes.cfg_legalize import fixup_phi_nodes_on_block_split, p_split_blocks


class TestSplitBlocksRPOAndPhiFixup(unittest.TestCase):
    def test_split_blocks_iterates_in_rpo_order_entry_first(self) -> None:
        """When two blocks exceed max_nodes_in_bb, entry block must split before successor (0x1d97f00)."""
        fn = LIRFunction(name="__start", next_bb_id=10, next_uid=1)
        entry_bb = LIRBlock(bb_id=2, succs=[3])
        body_bb = LIRBlock(bb_id=3, succs=[4])
        exit_bb = LIRBlock(bb_id=4, succs=[])

        for _ in range(1030):
            entry_bb.nodes.append(LIRNode(uid=fn.alloc_uid(), op="op_196", ty="p5.ptr64", args=[]))
        for _ in range(1030):
            body_bb.nodes.append(LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty="f32", args=[]))
        exit_bb.nodes.append(LIRNode(uid=fn.alloc_uid(), op="RET", ty="void", args=[]))

        # Store in reverse-creation order (exit, body, entry) matching oracle dumps
        fn.blocks = [exit_bb, body_bb, entry_bb]
        mod = LIRModule(functions=[fn])

        changed = p_split_blocks(mod, CompilerConfig())
        self.assertTrue(changed)

        # Entry block (id=2) must be split FIRST (getting lower new bb_ids 10..12),
        # and body_bb (id=3) split SECOND (getting higher new bb_ids 13..15, prepended at head).
        entry_first_succ = fn.block_by_id(2).succs[0]
        body_first_succ = fn.block_by_id(3).succs[0]
        self.assertLess(entry_first_succ, body_first_succ)
        # Highest bb_id chunk (from body_bb) is prepended at fn.blocks[0]
        self.assertGreater(fn.blocks[0].bb_id, entry_first_succ)

    def test_fixup_phi_nodes_on_block_split(self) -> None:
        """Successor PHI incoming block refs from old_bb are rebound to new_tail_bb (0x1d971a0)."""
        fn = LIRFunction(name="__start", next_bb_id=10, next_uid=1)
        old_bb = LIRBlock(bb_id=2, succs=[5])
        tail_bb = LIRBlock(bb_id=12, succs=[5])
        succ_bb = LIRBlock(bb_id=5, succs=[])
        phi = LIRNode(
            uid=fn.alloc_uid(),
            op="PHI",
            ty="f32",
            args=[1, 2],
            tags={"phi_pred_bbs": [2, 7]},
        )
        succ_bb.nodes.append(phi)
        fn.blocks = [tail_bb, succ_bb, old_bb]

        updated = fixup_phi_nodes_on_block_split(fn, old_bb, tail_bb)
        self.assertEqual(updated, 1)
        self.assertEqual(phi.tags["phi_pred_bbs"], [12, 7])


class TestNewPMPasses(unittest.TestCase):
    def test_simplifycfg_rewrites_phi_predecessors_and_preds_comments(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  br label %1\n"
            "1: ; preds = %0\n"
            "  %2 = call i1 @llvm.bifrost.cf.provably.uniform()\n"
            "  br i1 %2, label %5, label %3\n"
            "3: ; preds = %1\n"
            "  %4 = icmp eq i32 1, 1\n"
            "  br label %5\n"
            "5: ; preds = %1, %3\n"
            "  %6 = phi i1 [ %2, %1 ], [ %4, %3 ]\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("phi i1 [ %1, %0 ], [ %3, %2 ]", out)
        self.assertIn("; preds = %0, %2", out)

    def test_scalarizer_prunes_dead_insertelements_and_handles_shufflevector(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.global.id(i32 0)\n"
            "  %2 = insertelement <3 x i32> undef, i32 %1, i32 0\n"
            "  %3 = call i32 @llvm.bifrost.get.global.id(i32 1)\n"
            "  %4 = insertelement <3 x i32> %2, i32 %3, i32 1\n"
            "  %5 = trunc i32 %1 to i16\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_scalarizer(ir)
        self.assertTrue(changed)
        self.assertNotIn("insertelement", out)
        self.assertIn("%3 = trunc i32 %1 to i16", out)

    def test_dce_and_gvn_instruction_simplify(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.global.id(i32 0)\n"
            "  %2 = call i32 @llvm.bifrost.get.global.id(i32 1)\n"
            "  %3 = mul i32 1, %1\n"
            "  %4 = add i32 0, %3\n"
            "  store i32 %4, i32 addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        ir1, ch1 = run_dce_pass(ir)
        self.assertTrue(ch1)
        self.assertNotIn("get.global.id(i32 1)", ir1)
        ir2, ch2 = run_gvn_pass(ir1)
        self.assertTrue(ch2)
        self.assertNotIn("mul i32 1", ir2)
        self.assertNotIn("add i32 0", ir2)
        self.assertIn("store i32 %1", ir2)

    def test_mali_ic_pow2_mul_and_load_bitcast(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.global.id(i32 0)\n"
            "  %2 = zext i32 %1 to i64\n"
            "  %3 = mul i64 %2, 4\n"
            "  %4 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 8, i32 62)\n"
            "  %5 = getelementptr i8, i8 addrspace(1)* %4, i64 %3\n"
            "  %6 = bitcast i8 addrspace(1)* %5 to i32 addrspace(1)*\n"
            "  %7 = load i32, i32 addrspace(1)* %6, align 4\n"
            "  %8 = bitcast i32 %7 to float\n"
            "  store float %8, float addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("shl nuw nsw i64 %2, 2", out)
        self.assertIn("bitcast i8 addrspace(1)* %5 to float addrspace(1)*", out)
        self.assertIn("load float, float addrspace(1)* %6, align 4", out)

    def test_newpm_pipeline_captures_snapshots(self) -> None:
        ir = "define void @__start() {\n  ret void\n}\n"
        _, snaps = run_newpm_pipeline(ir, pass_sequence=["mali-simplifycfg", "MaliScalarizer", "DCEPass"])
        self.assertEqual([s.pass_name for s in snaps], ["mali-simplifycfg", "MaliScalarizer", "DCEPass"])


if __name__ == "__main__":
    unittest.main()
