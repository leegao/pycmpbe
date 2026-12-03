"""Unit tests for Checkpoint v15 fixes across LIR and NewPM."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.llvm_passes.index_alloc import run_mali_index_allocation
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.pilot_shader import run_mali_pilot_shader
from mali_r54p3_cmpbe.passes.cfg_legalize import p_split_blocks
from mali_r54p3_cmpbe.passes.mem2reg_impl import _is_memory_cdep_op, run_mem2reg_function
from mali_r54p3_cmpbe.passes.mem_ssa import p_optimize_memcpy


class TestV15LirFixes(unittest.TestCase):
    def test_split_blocks_syncs_module_bb_ids(self) -> None:
        cfg = CompilerConfig(stage="fragment")
        fn0 = LIRFunction(name="fn0")
        b0 = LIRBlock(bb_id=0)
        b0.nodes = [LIRNode(uid=0, op="RETURN", ty="", args=[])]
        fn0.blocks = [b0]
        fn1 = LIRFunction(name="fn1")
        b1 = LIRBlock(bb_id=1)
        b1.nodes = [LIRNode(uid=1, op="RETURN", ty="", args=[])]
        fn1.blocks = [b1]
        mod = LIRModule(functions=[fn0, fn1])
        p_split_blocks(mod, cfg)
        self.assertGreaterEqual(fn0.next_bb_id, 2)
        self.assertGreaterEqual(fn1.next_bb_id, 2)

    def test_optimize_memcpy_eliminates_alloca_copy_before_call(self) -> None:
        cfg = CompilerConfig(stage="fragment")
        fn = LIRFunction(name="main")
        b = LIRBlock(bb_id=0)
        src = LIRNode(uid=0, op="op_196", ty="p5.ptr64", args=[])
        dst = LIRNode(uid=1, op="op_196", ty="p5.ptr64", args=[])
        sz = LIRNode(uid=2, op="CONST", ty="i32", args=[], imm_text="16 (0x10)")
        cp = LIRNode(uid=3, op="op_223", ty="", args=[1, 0, 2])
        call = LIRNode(uid=4, op="op_53", ty="v4f32", args=[1])
        ret = LIRNode(uid=5, op="RETURN", ty="", args=[4])
        b.nodes = [src, dst, sz, cp, call, ret]
        fn.blocks = [b]
        mod = LIRModule(functions=[fn])
        self.assertTrue(p_optimize_memcpy(mod, cfg))
        self.assertEqual(call.args[0], 0)
        self.assertEqual(cp.st, 2)
        self.assertEqual(dst.st, 2)

    def test_mem2reg_memcpy_integer_interval_type_and_cdep_op(self) -> None:
        self.assertTrue(_is_memory_cdep_op("LD_BUF"))
        self.assertTrue(_is_memory_cdep_op("op_223"))
        self.assertFalse(_is_memory_cdep_op("FADD"))
        fn = LIRFunction(name="__start", next_uid=8, next_bb_id=1)
        b = LIRBlock(bb_id=0)
        src = LIRNode(uid=0, op="op_196", ty="p5.ptr64", args=[])
        dst = LIRNode(uid=1, op="op_196", ty="p5.ptr64", args=[])
        c_val = LIRNode(uid=2, op="CONST", ty="i32", args=[], imm_text="7 (0x7)")
        st0 = LIRNode(uid=3, op="ST_BUF", ty="i32", args=[0, 2])
        sz = LIRNode(uid=4, op="CONST", ty="i64", args=[], imm_text="4 (0x4)")
        cp = LIRNode(uid=5, op="op_223", ty="t8", args=[1, 0, 4])
        ld = LIRNode(uid=6, op="LD_BUF", ty="f32", args=[1])
        st_out = LIRNode(uid=7, op="ST_OUT", ty="f32", args=[6])
        b.nodes = [src, dst, c_val, st0, sz, cp, ld, st_out]
        fn.blocks = [b]
        self.assertTrue(run_mem2reg_function(fn))
        self.assertTrue(any(n.op == "BITCAST" and n.ty == "f32" for n in b.nodes if n.st != 2))


class TestV15NewPmFixes(unittest.TestCase):
    def test_mali_ic_add_nuw_nsw_on_masked_lhs_and_rhs(self) -> None:
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.get.vertex.index()\n"
            "  %2 = and i32 %1, 3\n"
            "  %3 = add i32 2, %2\n"
            "  %4 = add i32 %2, 4\n"
            "  %5 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %3, i32 %4, i32 0, i32 1)\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("add nuw nsw i32 %2, 2", out)
        self.assertIn("add nuw nsw i32 %2, 4", out)

    def test_mali_pilot_shader_fau_promotion(self) -> None:
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.get.uniform.buffer.offset.i32(metadata !2)\n"
            "  %2 = call i32 @llvm.bifrost.default.uniform.buffer(metadata !2)\n"
            "  %3 = add i32 %1, 16\n"
            "  %4 = call <4 x float> @llvm.bifrost.ld.uniform.fau.v4f32(i32 %2, i32 %3, i32 4, metadata !2)\n"
            "  %5 = extractelement <4 x float> %4, i64 0\n"
            "  %6 = extractelement <4 x float> %4, i64 2\n"
            "  %7 = fadd float %5, %6\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_pilot_shader(ir)
        self.assertTrue(changed)
        self.assertIn("@llvm.bifrost.allocate.fau.f32(i32 4, i32 12, i32 4)", out)
        self.assertIn("@llvm.bifrost.allocate.fau.f32(i32 4, i32 16, i32 4)", out)
        self.assertNotIn("ld.uniform.fau", out)

    def test_mali_index_allocation_sinp_fixed_loc_and_sout_packing_and_fold(self) -> None:
        ir = (
            "define void @__start() #0 {\n"
            "  %1 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)\n"
            "  %2 = call i32 @llvm.bifrost.get.attribute.index(metadata !3)\n"
            "  %3 = call i32 @llvm.bifrost.get.attribute.index(metadata !4)\n"
            "  %4 = call i32 @llvm.bifrost.get.attribute.index(metadata !5)\n"
            "  %5 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 0, i32 0, i32 %1, i32 1)\n"
            "  %6 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 0, i32 0, i32 %2, i32 3)\n"
            "  %7 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 0, i32 0, i32 %3, i32 3)\n"
            "  %8 = add i32 %4, 1\n"
            "  %9 = call <3 x i32> @llvm.bifrost.lea.attr.f32(i32 0, i32 0, i32 %8, i32 3)\n"
            "  ret void\n"
            "}\n\n"
            "!symb.sinp = !{!2}\n"
            '!2 = !{!"sinp", i32 1, i32 0, i32 7}\n'
            "!symb.sout = !{!3, !4, !5}\n"
            '!3 = !{!"sout", i32 1, i32 0}\n'
            '!4 = !{!"sout", i32 1, i32 1}\n'
            '!5 = !{!"sout", i32 4, i32 2}\n'
        )
        out, changed = run_mali_index_allocation(ir)
        self.assertTrue(changed)
        self.assertIn("ld.attr.v4f32(i32 0, i32 0, i32 7, i32 1)", out)
        self.assertIn("lea.attr.f32(i32 0, i32 0, i32 5, i32 3)", out)
        self.assertIn("lea.attr.f32(i32 0, i32 0, i32 4, i32 3)", out)
        self.assertIn("lea.attr.f32(i32 0, i32 0, i32 1, i32 3)", out)


if __name__ == "__main__":
    unittest.main()
