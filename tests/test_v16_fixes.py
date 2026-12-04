"""Unit tests for Checkpoint v16 fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.mem2reg_impl import run_mem2reg_function
from mali_r54p3_cmpbe.passes.mem_ssa import p_inline_functions


class TestV16LirFixes(unittest.TestCase):
    def test_inline_functions_multiple_calls_and_params(self) -> None:
        cfg = CompilerConfig(stage="fragment")
        callee = LIRFunction(name="helper", next_uid=10, next_bb_id=1)
        cb = LIRBlock(bb_id=0)
        p0 = LIRNode(uid=0, op="op_56", ty="f32", args=[], imm_text="idx=0")
        p1 = LIRNode(uid=1, op="op_56", ty="f32", args=[], imm_text="idx=1")
        add = LIRNode(uid=2, op="FADD", ty="f32", args=[0, 1])
        ret = LIRNode(uid=3, op="op_30", ty="f32", args=[2])
        cb.nodes = [p0, p1, add, ret]
        callee.blocks = [cb]

        caller = LIRFunction(name="__start", next_uid=20, next_bb_id=1)
        mb = LIRBlock(bb_id=0)
        fn_ref = LIRNode(uid=0, op="FUNC", ty="", args=[], imm_text="helper")
        a0 = LIRNode(uid=1, op="CONST", ty="f32", args=[], imm_text="1 (0x3f800000)")
        a1 = LIRNode(uid=2, op="CONST", ty="f32", args=[], imm_text="2 (0x40000000)")
        c0 = LIRNode(uid=3, op="op_53", ty="f32", args=[1, 2])
        r0 = LIRNode(uid=4, op="op_57", ty="f32", args=[3])
        c1 = LIRNode(uid=5, op="op_53", ty="f32", args=[4, 2])
        r1 = LIRNode(uid=6, op="op_57", ty="f32", args=[5])
        out = LIRNode(uid=7, op="ST_OUT", ty="f32", args=[6])
        mb.nodes = [fn_ref, a0, a1, c0, r0, c1, r1, out]
        caller.blocks = [mb]

        mod = LIRModule(functions=[callee, caller])
        self.assertTrue(p_inline_functions(mod, cfg))
        live = [n for blk in caller.blocks for n in blk.nodes if n.st != 2]
        self.assertFalse(any(n.op == "op_53" for n in live))
        fadds = [n for n in live if n.op == "FADD"]
        self.assertEqual(len(fadds), 2)
        arg_sets = [tuple(f.args) for f in fadds]
        self.assertIn((1, 2), arg_sets)
        other_fadd = next(f for f in fadds if tuple(f.args) == (1, 2))
        self.assertIn((other_fadd.uid, 2), arg_sets)

    def test_mem2reg_partial_store_of_phi_preserves_scalar_type(self) -> None:
        fn = LIRFunction(name="__start", next_uid=30, next_bb_id=4)
        entry = LIRBlock(bb_id=0, succs=[1, 2])
        b1 = LIRBlock(bb_id=1, succs=[3])
        b2 = LIRBlock(bb_id=2, succs=[3])
        b3 = LIRBlock(bb_id=3, succs=[])

        s_scalar = LIRNode(uid=0, op="op_196", ty="p5.ptr64", args=[])
        s_vec = LIRNode(uid=1, op="op_196", ty="p5.ptr64", args=[])
        cond = LIRNode(uid=2, op="CONST", ty="b32", args=[], imm_text="1 (0x1)")
        entry.nodes = [s_scalar, s_vec, cond]

        c1 = LIRNode(uid=3, op="CONST", ty="f32", args=[], imm_text="1 (0x3f800000)")
        st1 = LIRNode(uid=4, op="ST_BUF", ty="f32", args=[0, 3])
        b1.nodes = [c1, st1]

        c2 = LIRNode(uid=5, op="CONST", ty="f32", args=[], imm_text="2 (0x40000000)")
        st2 = LIRNode(uid=6, op="ST_BUF", ty="f32", args=[0, 5])
        b2.nodes = [c2, st2]

        ld_s = LIRNode(uid=7, op="LD_BUF", ty="f32", args=[0])
        st_v0 = LIRNode(uid=8, op="ST_BUF", ty="f32", args=[1, 7])
        off4 = LIRNode(uid=9, op="CONST", ty="i64", args=[], imm_text="4 (0x4)")
        gep4 = LIRNode(uid=10, op="IADD", ty="p5.ptr64", args=[1, 9])
        c3 = LIRNode(uid=11, op="CONST", ty="f32", args=[], imm_text="3 (0x40400000)")
        st_v1 = LIRNode(uid=12, op="ST_BUF", ty="f32", args=[10, 11])
        ld_v = LIRNode(uid=13, op="LD_BUF", ty="v4f32", args=[1])
        st_out = LIRNode(uid=14, op="ST_OUT", ty="v4f32", args=[13])
        b3.nodes = [ld_s, st_v0, off4, gep4, c3, st_v1, ld_v, st_out]

        fn.blocks = [b3, b2, b1, entry]
        self.assertTrue(run_mem2reg_function(fn))
        extracts = [n for n in b3.nodes if n.op == "EXTRACT_0" and n.ty == "v4f32"]
        self.assertEqual(len(extracts), 2)
        phis = [n for n in b3.nodes if n.op == "PHI" and n.ty == "f32"]
        self.assertEqual(len(phis), 1)
        self.assertEqual(extracts[0].args, [phis[0].uid])

    def test_mem2reg_rpo_alloca_order_places_entry_phis_after_later_blocks(self) -> None:
        fn = LIRFunction(name="__start", next_uid=20, next_bb_id=4)
        entry = LIRBlock(bb_id=3, succs=[2, 1])
        b2 = LIRBlock(bb_id=2, succs=[0])
        b1 = LIRBlock(bb_id=1, succs=[0])
        join = LIRBlock(bb_id=0, succs=[])

        s_entry = LIRNode(uid=0, op="op_196", ty="p5.ptr64", args=[])
        cond = LIRNode(uid=1, op="CONST", ty="b32", args=[], imm_text="1 (0x1)")
        entry.nodes = [s_entry, cond]

        s_b2 = LIRNode(uid=2, op="op_196", ty="p5.ptr64", args=[])
        c_e1 = LIRNode(uid=3, op="CONST", ty="i32", args=[], imm_text="10 (0xa)")
        st_e1 = LIRNode(uid=4, op="ST_BUF", ty="i32", args=[0, 3])
        c_b2 = LIRNode(uid=5, op="CONST", ty="f32", args=[], imm_text="1 (0x3f800000)")
        st_b2 = LIRNode(uid=6, op="ST_BUF", ty="f32", args=[2, 5])
        b2.nodes = [s_b2, c_b2, st_b2, c_e1, st_e1]

        c_e2 = LIRNode(uid=7, op="CONST", ty="i32", args=[], imm_text="20 (0x14)")
        st_e2 = LIRNode(uid=8, op="ST_BUF", ty="i32", args=[0, 7])
        b1.nodes = [c_e2, st_e2]

        ld_e = LIRNode(uid=9, op="LD_BUF", ty="i32", args=[0])
        ld_b2 = LIRNode(uid=10, op="LD_BUF", ty="f32", args=[2])
        st_out0 = LIRNode(uid=11, op="ST_OUT", ty="i32", args=[9])
        st_out1 = LIRNode(uid=12, op="ST_OUT", ty="f32", args=[10])
        join.nodes = [ld_e, ld_b2, st_out0, st_out1]

        fn.blocks = [join, b1, b2, entry]
        self.assertTrue(run_mem2reg_function(fn))
        phis = [n for n in join.nodes if n.op == "PHI"]
        self.assertEqual([p.ty for p in phis], ["f32", "i32"])


class ShrinkPhisTests(unittest.TestCase):
    def test_shrink_f32_phi_with_const_and_bitcast_cycle(self):
        from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
        from mali_r54p3_cmpbe.passes.mem_ssa import p_shrink_phis
        from mali_r54p3_cmpbe.config import CompilerConfig

        b0 = LIRBlock(bb_id=0, succs=[1, 2], nodes=[])
        b1 = LIRBlock(bb_id=1, succs=[3], nodes=[
            LIRNode(uid=10, op="CONST", ty="f32", imm_text="1 (0x3f800000)"),
        ])
        b2 = LIRBlock(bb_id=2, succs=[3], nodes=[
            LIRNode(uid=11, op="CONST", ty="f32", imm_text="-1 (0xbf800000)"),
        ])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[
            LIRNode(uid=12, op="PHI", ty="f32", args=[10, 11]),
            LIRNode(uid=13, op="BITCAST", ty="i32", args=[12]),
            LIRNode(uid=14, op="BITCAST", ty="f32", args=[13]),
            LIRNode(uid=15, op="op_143", ty="f32", args=[14, 14, 14]),
        ])
        fn = LIRFunction(blocks=[b0, b1, b2, b3], next_uid=100, next_bb_id=10)
        mod = LIRModule(functions=[fn])
        changed = p_shrink_phis(mod, CompilerConfig())
        self.assertTrue(changed)
        dump = fn.canonical_dump()
        self.assertIn("PHI.f16", dump)
        self.assertIn("CONST.f16 15360 (0x3c00)", dump)
        self.assertIn("CONST.f16 48128 (0xbc00)", dump)
        self.assertIn("op_32.f32", dump)

    def test_shrink_i32_phi_rejects_out_of_range_const(self):
        from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
        from mali_r54p3_cmpbe.passes.mem_ssa import p_shrink_phis
        from mali_r54p3_cmpbe.config import CompilerConfig

        b1 = LIRBlock(bb_id=1, succs=[3], nodes=[
            LIRNode(uid=10, op="CONST", ty="i32", imm_text="70000 (0x11170)"),
        ])
        b2 = LIRBlock(bb_id=2, succs=[3], nodes=[
            LIRNode(uid=11, op="CONST", ty="i32", imm_text="1 (0x1)"),
        ])
        b3 = LIRBlock(bb_id=3, succs=[], nodes=[
            LIRNode(uid=12, op="PHI", ty="i32", args=[10, 11]),
            LIRNode(uid=13, op="op_30", ty="i32", args=[12]),
        ])
        fn = LIRFunction(blocks=[b1, b2, b3], next_uid=100, next_bb_id=10)
        mod = LIRModule(functions=[fn])
        changed = p_shrink_phis(mod, CompilerConfig())
        self.assertFalse(changed)
        self.assertIn("PHI.i32", fn.canonical_dump())
