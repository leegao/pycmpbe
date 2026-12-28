"""Regression tests for Checkpoint v233 fixes (cse_nodes:1 & shrink_phis:2)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes import p_cse_nodes, p_shrink_phis


class TestV233Fixes(unittest.TestCase):
    def test_cse_nodes_deduplicates_identical_type_undefs(self) -> None:
        """sym.node_cse_equal (0x1d9ecc4): UNDEF (0x37) falls through to default -> CSE-equal when types match."""
        fn = LIRFunction(name="main")
        c0 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        u1 = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty="f32")
        u2 = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty="f32")
        u3 = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty="i32")
        add1 = LIRNode(uid=fn.alloc_uid(), op="FADD", ty="f32", args=[c0.uid, u1.uid])
        add2 = LIRNode(uid=fn.alloc_uid(), op="FADD", ty="f32", args=[c0.uid, u2.uid])
        bc = LIRNode(uid=fn.alloc_uid(), op="BITCAST", ty="f32", args=[u3.uid])
        st1 = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty="f32", args=[add1.uid])
        st2 = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty="f32", args=[add2.uid])
        st3 = LIRNode(uid=fn.alloc_uid(), op="ST_BUF", ty="f32", args=[bc.uid])
        bb = LIRBlock(bb_id=1, nodes=[c0, u1, u2, u3, add1, add2, bc, st1, st2, st3], succs=[])
        fn.blocks = [bb]
        mod = LIRModule(functions=[fn])

        changed = p_cse_nodes(mod, CompilerConfig())
        self.assertTrue(changed)
        # add2 should be CSE'd to add1 since u1 and u2 are both UNDEF.f32
        self.assertEqual(st2.args, [add1.uid])
        self.assertEqual(bc.args, [u3.uid])

    def test_shrink_phis_does_not_push_int_trunc_into_op166(self) -> None:
        """sym.shrink_phis (0x1d86240): only FPTRUNC (op_40, out_base=='f') pushes into op_166, not integer TRUNC."""
        fn = LIRFunction(name="main")
        c0 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="0 (0x0)")
        c1 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="1 (0x1)")
        cond = LIRNode(uid=fn.alloc_uid(), op="ICMP", ty="b32", args=[c0.uid, c1.uid])
        entry = LIRBlock(bb_id=2, nodes=[c0, c1, cond], succs=[1])

        phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty="i32", args=[c0.uid, -1], phi_preds=[2, 1])
        sel = LIRNode(uid=fn.alloc_uid(), op="op_166", ty="i32", args=[c1.uid, phi.uid, cond.uid])
        phi.args[1] = sel.uid
        tr = LIRNode(uid=fn.alloc_uid(), op="TRUNC", ty="i16", args=[phi.uid])
        loop = LIRBlock(bb_id=1, nodes=[phi, sel, tr], succs=[1, 0])
        exit_bb = LIRBlock(bb_id=0, nodes=[], succs=[])

        fn.blocks = [exit_bb, loop, entry]
        mod = LIRModule(functions=[fn])
        p_shrink_phis(mod, CompilerConfig())
        self.assertEqual(sel.ty, "i32")


if __name__ == "__main__":
    unittest.main()
