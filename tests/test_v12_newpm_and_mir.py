"""Checkpoint v12 unit tests covering:
  - mali-simplifycfg PHI-only branch jump threading (FoldBranchToCommonDest)
  - MaliIC Pass 7 rules (<1 x T> shuffle-chain folding, and(xor -1, C) -> xor(and C, C),
    shl(and) -> and(shl), subgroup.broadcast.any constant-add hoisting, GEP-of-GEP folding,
    i32->i64 GEP index widening, narrow i16 load, fcmp/fadd operand canonicalization, xor lz)
  - LIR optimize_memcpy preserving op_223 (no bogus MEMCPY mis-expansion)
  - Layer 6 Valhall MIR dump parser (extract_all_oracle_mir_dumps) and pipeline scaffold
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.cli import extract_all_oracle_mir_dumps
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.mir_passes import DEFAULT_VALHALL_MIR_PASS_ORDER, run_mir_pipeline
from mali_r54p3_cmpbe.passes.mem_ssa import p_optimize_memcpy


def _wrap_fn(body: str) -> str:
    return f"define void @__start() #0 {{\n{body}\n}}\n"


class TestV12NewPMAndMIR(unittest.TestCase):
    def test_simplifycfg_phi_only_jump_threading(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i1 @llvm.bifrost.cf.provably.uniform()\n"
            "  br i1 %1, label %4, label %2\n"
            "2: ; preds = %0\n"
            "  %3 = icmp eq i32 0, 1\n"
            "  br label %4\n"
            "4: ; preds = %0, %2\n"
            "  %5 = phi i1 [ true, %0 ], [ %3, %2 ]\n"
            "  br i1 %5, label %7, label %6\n"
            "6: ; preds = %4\n"
            "  ret void\n"
            "7: ; preds = %4\n"
            "  ret void"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertNotIn("phi i1", out)
        self.assertIn("br i1 %1, label %5, label %2", out)
        self.assertIn("br i1 %3, label %5, label %4", out)

    def test_mali_ic_vec1_shuffle_chain_and_not_and_broadcast_hoist(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i16 @foo()\n"
            "  %2 = shl i16 %1, 4\n"
            "  %3 = insertelement <1 x i16> undef, i16 %2, i64 0\n"
            "  %4 = shufflevector <1 x i16> %3, <1 x i16> undef, <2 x i32> <i32 0, i32 undef>\n"
            "  %5 = insertelement <1 x i16> undef, i16 %1, i64 0\n"
            "  %6 = shufflevector <1 x i16> %5, <1 x i16> undef, <2 x i32> <i32 undef, i32 0>\n"
            "  %7 = shufflevector <2 x i16> %4, <2 x i16> %6, <2 x i32> <i32 0, i32 3>\n"
            "  %8 = bitcast <2 x i16> %7 to <4 x i8>\n"
            "  %9 = xor <4 x i8> %8, <i8 -1, i8 -1, i8 -1, i8 -1>\n"
            "  %10 = and <4 x i8> %9, <i8 3, i8 3, i8 3, i8 3>\n"
            "  %11 = call i32 @bar()\n"
            "  %12 = add i32 4, %11\n"
            "  %13 = call i32 @llvm.bifrost.subgroup.broadcast.any.i32(i32 %12)\n"
            "  call void @use(<4 x i8> %10, i32 %13)\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("insertelement <2 x i16> undef, i16 %2, i64 0", out)
        self.assertIn("insertelement <2 x i16> %3, i16 %1, i64 1", out)
        self.assertIn("and <4 x i8> %5, <i8 3, i8 3, i8 3, i8 3>", out)
        self.assertIn("xor <4 x i8> %6, <i8 3, i8 3, i8 3, i8 3>", out)
        self.assertIn("call i32 @llvm.bifrost.subgroup.broadcast.any.i32(i32 %", out)
        self.assertIn("add i32 %", out)

    def test_mali_ic_gep_folding_and_narrow_load_i16(self) -> None:
        ir = _wrap_fn(
            "  %1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 8, i32 62)\n"
            "  %2 = bitcast i8 addrspace(1)* %1 to i32 addrspace(1)*\n"
            "  %3 = load i32, i32 addrspace(1)* %2, align 4\n"
            "  %4 = and i32 %3, 15\n"
            "  %5 = zext i32 %4 to i64\n"
            "  %6 = getelementptr inbounds i8, i8 addrspace(2)* getelementptr inbounds ([64 x i8], [64 x i8] addrspace(2)* @g, i32 0, i32 0), i64 %5\n"
            "  ret void"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("load i16, i16 addrspace(1)* %2, align 2", out)
        self.assertIn("and i16 %3, 15", out)
        self.assertIn("zext i16 %4 to i64", out)
        self.assertIn("getelementptr inbounds [64 x i8], [64 x i8] addrspace(2)* @g, i64 0, i64 %5", out)

    def test_optimize_memcpy_preserves_op223(self) -> None:
        fn = LIRFunction(name="f0", blocks=[LIRBlock(bb_id=0, nodes=[
            LIRNode(uid=1, op="op_223", ty="i32", args=[10, 20]),
        ])])
        mod = LIRModule(functions=[fn])
        changed = p_optimize_memcpy(mod, CompilerConfig(stage="fragment"))
        self.assertFalse(changed)
        self.assertEqual(len(fn.blocks[0].nodes), 1)
        self.assertEqual(fn.blocks[0].nodes[0].op, "op_223")

    def test_extract_all_oracle_mir_dumps_and_pipeline(self) -> None:
        sample = (
            "=== [PASS: ValhallDAGToDAGISel] Valhall MachineFunction MIR (120 bytes, changed=1) ===\n"
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0:\n"
            "  %0:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "  %2:gpregs = FADD_f32 %0:gpregs, 0, %1:gpregs, 0, 0\n"
            "  C_EOS implicit %2:gpregs\n"
            "=== [PASS: ValhallFinalize] Valhall MachineFunction MIR (140 bytes, changed=0) ===\n"
            "# Machine code for function __start: NoVRegs\n"
            "bb.0:\n"
            "  FADD_f32_e r0, r1\n"
            "=== [STAGE: MBS2 Deserialized C Struct] ===\n"
        )
        dumps = extract_all_oracle_mir_dumps(sample)
        self.assertEqual(len(dumps), 2)
        self.assertEqual(dumps[0].pass_name, "ValhallDAGToDAGISel")
        self.assertTrue(dumps[0].changed)
        self.assertEqual(dumps[1].pass_name, "ValhallFinalize")
        self.assertFalse(dumps[1].changed)

        out_mir, snaps = run_mir_pipeline(dumps[0].body, stop_at="ValhallTexCombine")
        self.assertGreaterEqual(len(snaps), 2)
        self.assertEqual(snaps[-1].pass_name, "ValhallTexCombine")
        self.assertEqual(snaps[0].pass_name, "ValhallDAGToDAGISel")
        self.assertIn("ValhallFinalize", DEFAULT_VALHALL_MIR_PASS_ORDER)


if __name__ == "__main__":
    unittest.main()
