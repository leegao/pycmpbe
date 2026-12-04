"""Regression tests for Checkpoint v28 LIR and LIR2LLVM fixes."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes.cse_dce import p_remove_dead_code
from mali_r54p3_cmpbe.passes.mem2reg_impl import _sweep_dead_pure_nodes
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream


class TestV28Fixes(unittest.TestCase):
    def _cfg(self, stage: str = "fragment") -> CompilerConfig:
        return CompilerConfig(stage=stage)

    def test_mem2reg_and_dce_preserve_non_trailing_branch_cond(self) -> None:
        """Verify 2-succ block branch condition AND.b32 is preserved even when followed by pure ops."""
        b0 = LIRBlock(bb_id=2, succs=[1, 0])
        b1 = LIRBlock(bb_id=1, succs=[0])
        b2 = LIRBlock(bb_id=0, succs=[])
        v0 = LIRNode(uid=1, op="LD_VAR", ty="b32")
        v1 = LIRNode(uid=2, op="LD_VAR", ty="b32")
        cond = LIRNode(uid=3, op="AND", ty="b32", args=[1, 2])
        tail_pure = LIRNode(uid=4, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        st = LIRNode(uid=5, op="ST_BUF", ty="void", args=[4])
        b0.nodes = [v0, v1, cond, tail_pure]
        b2.nodes = [st]
        fn = LIRFunction(name="f", blocks=[b2, b1, b0])
        mod = LIRModule(functions=[fn])
        _sweep_dead_pure_nodes(fn)
        self.assertTrue(any(n.uid == 3 for n in b0.nodes))
        p_remove_dead_code(mod, self._cfg())
        self.assertTrue(any(n.uid == 3 for n in b0.nodes))

    def test_remove_dead_code_narrows_v4f32_to_v3f32(self) -> None:
        """Verify op_5.v4f32(LD_VAR, splat(op_85)) narrows to v3f32 when 3 scalar lanes are demanded."""
        b0 = LIRBlock(bb_id=0, succs=[])
        ld = LIRNode(uid=1, op="LD_VAR", ty="v4f32")
        rcpw = LIRNode(uid=2, op="op_85", ty="f32")
        splat = LIRNode(uid=3, op="EXTRACT_0", ty="v4f32", args=[2])
        mul = LIRNode(uid=4, op="op_5", ty="v4f32", args=[1, 3])
        e0 = LIRNode(uid=5, op="EXTRACT_0", ty="f32", args=[4])
        e1 = LIRNode(uid=6, op="EXTRACT_0", ty="f32", args=[4])
        e2 = LIRNode(uid=7, op="EXTRACT_0", ty="f32", args=[4])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[5, 6, 7])
        b0.nodes = [ld, rcpw, splat, mul, e0, e1, e2, st]
        fn = LIRFunction(name="f", blocks=[b0])
        mod = LIRModule(functions=[fn])
        changed = p_remove_dead_code(mod, self._cfg())
        self.assertTrue(changed)
        self.assertEqual(mul.st, 2)
        self.assertTrue(any(n.op == "op_5" and n.ty == "v3f32" for n in b0.nodes))

    def test_simplify_nodes_fptoui_ffloor_fmax_and_flog2_const(self) -> None:
        """Verify FPTOUI(FFLOOR(FMAX(x, 0.0))) -> FPTOUI(FMAX(x, 0.0)) and op_119(0.0) -> -inf."""
        b0 = LIRBlock(bb_id=0, succs=[])
        x = LIRNode(uid=1, op="LD_VAR", ty="f32")
        c0 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        mx = LIRNode(uid=3, op="op_145", ty="f32", args=[1, 2])
        fl = LIRNode(uid=4, op="op_158", ty="f32", args=[3])
        ui = LIRNode(uid=5, op="op_39", ty="i32", args=[4])
        c0b = LIRNode(uid=6, op="CONST", ty="f32", imm_text="0 (0x0)")
        lg = LIRNode(uid=7, op="op_119", ty="f32", args=[6])
        st = LIRNode(uid=8, op="ST_BUF", ty="void", args=[5, 7])
        b0.nodes = [x, c0, mx, fl, ui, c0b, lg, st]
        fn = LIRFunction(name="f", blocks=[b0])
        mod = LIRModule(functions=[fn])
        changed = p_simplify_nodes_upstream(mod, self._cfg())
        self.assertTrue(changed)
        self.assertEqual(ui.args, [3])
        self.assertEqual(lg.op, "CONST")

    def test_lir2llvm_no_contraction_and_ubo_get_buffer_of(self) -> None:
        """Verify NoContraction strips contract from fmul/fadd/fma and multi-UBO op_52 emits get.buffer.of."""
        b0 = LIRBlock(bb_id=0, succs=[])
        u0 = LIRNode(uid=1, op="op_52", ty="p10.ptr32")
        u1 = LIRNode(uid=2, op="op_52", ty="p10.ptr32")
        c4 = LIRNode(uid=3, op="CONST", ty="i32", imm_text="4 (0x4)")
        c0 = LIRNode(uid=4, op="CONST", ty="i32", imm_text="0 (0x0)")
        ld0 = LIRNode(uid=5, op="LD_BUF_BASE", ty="f32", args=[1, c0.uid, c4.uid])
        ld1 = LIRNode(uid=6, op="LD_BUF_BASE", ty="f32", args=[2, c0.uid, c4.uid])
        mul = LIRNode(uid=7, op="op_5", ty="f32", args=[5, 6])
        st = LIRNode(uid=8, op="ST_BUF", ty="f32", args=[1, 7])
        b0.nodes = [u0, u1, c4, c0, ld0, ld1, mul, st]
        fn = LIRFunction(name="__start", blocks=[b0])
        mod = LIRModule(functions=[fn], metadata={"has_no_contraction": True, "ubo_var_count": 2})
        ir = Lir2LlvmLowerer(mod, self._cfg("vertex")).lower().ir_text
        self.assertIn("@llvm.bifrost.get.buffer.of", ir)
        self.assertIn("fmul nsz malinnan float", ir)
        self.assertNotIn("fmul nsz contract malinnan float", ir)


if __name__ == "__main__":
    unittest.main()
