"""Checkpoint v13 unit tests: upstream tls2alloca, MaliInvariantContract, MaliIC, and trace_shape bleed."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.llvm_passes.invariant_contract import run_mali_invariant_contract
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.passes.mem_ssa import p_tls2alloca
from mali_r54p3_cmpbe.verify.trace_shape import (
    TraceCallNode,
    TracePassEntry,
    analyze_trace,
    format_trace_shape_report,
)


class TestV13Tls2Alloca(unittest.TestCase):
    def test_allocas_placed_in_entry_block_and_deduplicated(self) -> None:
        # Entry block is placed last in fn.blocks (just like d1295a47 where bb.123 id=2 is entry).
        b_use = LIRBlock(
            bb_id=5,
            nodes=[
                LIRNode(uid=10, op="SYMBOL", ty="p5.ptr64", imm_text="tls_a"),
                LIRNode(uid=11, op="SYMBOL", ty="p5.ptr64", imm_text="tls_a"),
                LIRNode(uid=12, op="CONST", ty="f32", imm_text="1.0 (0x3f800000)"),
                LIRNode(uid=13, op="ST_BUF", ty="f32", args=[10, 12]),
                LIRNode(uid=14, op="LD_BUF", ty="f32", args=[11]),
            ],
            succs=[],
        )
        b_entry = LIRBlock(bb_id=2, nodes=[], succs=[5])
        fn = LIRFunction(name="__start", blocks=[b_use, b_entry], next_uid=15, next_bb_id=6)
        mod = LIRModule(functions=[fn])

        changed = p_tls2alloca(mod, CompilerConfig(language="spirv", stage="vertex"))
        self.assertTrue(changed)
        # Single deduplicated alloca placed in entry block (bb_id=2), NOT in b_use (bb_id=5).
        self.assertEqual(len(b_entry.nodes), 1)
        self.assertEqual(b_entry.nodes[0].op, "op_196")
        self.assertEqual(b_entry.nodes[0].ty, "p5.ptr64")
        alloca_uid = b_entry.nodes[0].uid
        # Both SYMBOL nodes remain in b_use as [st=2] tombstones and their uses point to alloca_uid.
        self.assertEqual(b_use.nodes[0].st, 2)
        self.assertEqual(b_use.nodes[1].st, 2)
        self.assertEqual(b_use.nodes[3].args[0], alloca_uid)
        self.assertEqual(b_use.nodes[4].args[0], alloca_uid)


class TestV13NewPmPasses(unittest.TestCase):
    def test_mali_invariant_contract_fuses_fma_and_strips_contract(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = fmul nsz contract malinnan float %a, %b\n"
            "  %2 = fadd nsz contract malinnan float %1, %c\n"
            "  call void @llvm.bifrost.st.cvt.f32.p10f32(float %2, float addrspace(10)* %p, i32 0)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_invariant_contract(ir)
        self.assertTrue(changed)
        self.assertNotIn("contract", out)
        self.assertIn("call nsz malinnan float @llvm.fma.f32(float %a, float %b, float %c)", out)
        # Dead fadd remains for MaliIC to sweep (matching oracle snapshot after MaliTexGatherOptimize).
        self.assertIn("= fadd nsz malinnan float", out)

    def test_mali_ic_distributes_shl_over_add_and_folds_constants(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.global.id(i32 0)\n"
            "  %2 = trunc i32 %1 to i16\n"
            "  %3 = zext i16 %2 to i32\n"
            "  %4 = and i32 %3, 3\n"
            "  %5 = add i32 5, %4\n"
            "  %6 = mul i32 %5, 32\n"
            "  %7 = add i32 %6, 8\n"
            "  %8 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 %7, i32 62)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("= shl nuw nsw i32 %3, 5", out)
        self.assertIn("= and i32 %4, 96", out)
        self.assertIn("= add nuw nsw i32 %5, 168", out)

    def test_mali_ic_scalarizes_4lane_combine_shufflevector(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = load <4 x i8>, <4 x i8> addrspace(1)* %p0, align 4\n"
            "  %2 = load <4 x i8>, <4 x i8> addrspace(1)* %p1, align 4\n"
            "  %3 = shufflevector <4 x i8> %2, <4 x i8> undef, <4 x i32> <i32 undef, i32 0, i32 undef, i32 0>\n"
            "  %4 = shufflevector <4 x i8> %1, <4 x i8> undef, <4 x i32> <i32 0, i32 undef, i32 0, i32 undef>\n"
            "  %5 = shufflevector <4 x i8> %4, <4 x i8> %3, <4 x i32> <i32 0, i32 5, i32 2, i32 7>\n"
            "  store <4 x i8> %5, <4 x i8> addrspace(1)* %dst, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("shufflevector", out)
        self.assertEqual(out.count("extractelement <4 x i8>"), 2)
        self.assertEqual(out.count("insertelement <4 x i8>"), 4)

    def test_mali_ic_sinks_single_pred_load_chain(self) -> None:
        ir = (
            "define void @__start() {\n"
            "  %1 = load i32, i32 addrspace(1)* %p0, align 4\n"
            "  %2 = icmp ult i32 %a, %b\n"
            "  br i1 %2, label %4, label %3\n"
            "3: ; preds = %0, %4\n"
            "  ret void\n"
            "4: ; preds = %0\n"
            "  store i32 %1, i32 addrspace(1)* %dst, align 4\n"
            "  br label %3\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # Load must now appear after label 3:/4: (inside the single-pred block)
        before_br, after_br = out.split("br i1 ", 1)
        self.assertNotIn("= load i32", before_br)
        self.assertIn("= load i32", after_br)


class TestV13TraceShapeBleedFilter(unittest.TestCase):
    def test_depth1_folded_sibling_bleed_excluded_from_gaps(self) -> None:
        entry = TracePassEntry(
            pass_seq=52,
            layer="CMPBE-LIR",
            pass_name="narrow_tl_wl",
            dur_us=5.92,
            calls=[
                TraceCallNode(
                    name="narrow_tl_wl.llvm.9220270565177657445",
                    canonical_name="narrow_tl_wl",
                    rva="0x1d69a50",
                    depth=1,
                    calls=1,
                    folded_calls=0,
                    incl_us=0.89,
                    excl_us=0.60,
                ),
                TraceCallNode(
                    name="computeKnownBitsFromAssume",
                    canonical_name="computeKnownBitsFromAssume",
                    rva="0x2c0e090",
                    depth=1,
                    calls=85,
                    folded_calls=85,
                    incl_us=10.96,
                    excl_us=10.96,
                ),
            ],
        )
        matches = analyze_trace([entry])
        self.assertEqual(len(matches), 1)
        m = matches[0]
        self.assertEqual(m.status, "MATCHED")
        self.assertEqual(m.unmodeled_helpers, [])
        self.assertEqual(len(m.tracer_bleed_helpers), 1)
        self.assertEqual(m.tracer_bleed_helpers[0][0], "computeKnownBitsFromAssume")
        report = format_trace_shape_report(matches)
        self.assertIn("[BLEED]", report)
        self.assertNotIn("[GAP  ]", report)


if __name__ == "__main__":
    unittest.main()
