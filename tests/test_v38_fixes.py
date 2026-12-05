"""Regression tests for Checkpoint v38 fixes (M7.1, M7.2, M8)."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mali_r54p3_cmpbe.cli import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import (
    CdepTracker,
    cdep_tracker_add,
    clone_control_dependent_op,
    do_addresses_interfere,
    move_before_with_deps,
)
from mali_r54p3_cmpbe.passes.conditional_select_impl import run_conditional_select
from mali_r54p3_cmpbe.passes.variants_meta import p_optimize_precision


class TestV38Fixes(unittest.TestCase):
    def test_m71_compute_stage_max_weight_8(self) -> None:
        """Compute shaders use max_weight=8 (0x1d38e8c..0x1d38e9c), skipping w>=8 triangles."""
        def _build_mod() -> LIRModule:
            fn = LIRFunction(name="__start", next_uid=100)
            c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
            c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
            cmp_n = LIRNode(uid=3, op="FCMP", ty="b32", args=[c0.uid, c1.uid])
            head = LIRBlock(bb_id=0, nodes=[c0, c1, cmp_n], succs=[2, 1], cond_uid=cmp_n.uid)
            # True arm: op_9 (w=2) -> op_5 (w=2) -> BITCAST (w=3? total=8 >= 8)
            k = LIRNode(uid=4, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
            op9 = LIRNode(uid=5, op="op_9", ty="f32", args=[c0.uid])
            op5 = LIRNode(uid=6, op="op_5", ty="f32", args=[op9.uid, k.uid])
            bc = LIRNode(uid=7, op="BITCAST", ty="i32", args=[op5.uid])
            true_bb = LIRBlock(bb_id=1, nodes=[k, op9, op5, bc], succs=[2])
            phi = LIRNode(uid=8, op="PHI", ty="i32", args=[bc.uid, c0.uid], phi_preds=[1, 0])
            join = LIRBlock(bb_id=2, nodes=[phi], succs=[])
            fn.blocks = [head, true_bb, join]
            return LIRModule(functions=[fn])

        mod_compute = _build_mod()
        run_conditional_select(mod_compute, CompilerConfig(stage="compute"))
        # Weight is 8 >= 8, so compute must NOT if-convert
        self.assertEqual(len(mod_compute.functions[0].blocks), 3)

        mod_frag = _build_mod()
        run_conditional_select(mod_frag, CompilerConfig(stage="fragment"))
        # Weight is 8 < 20, so fragment SHOULD if-convert
        self.assertEqual(len(mod_frag.functions[0].blocks), 1)

    def test_m72_cdep_address_space_disjointness(self) -> None:
        """Pointer bases in distinct address spaces (p1 vs p7/p10) must not alias."""
        sym_p1 = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32")
        buf_p10 = LIRNode(uid=2, op="op_52", ty="p10.ptr32")
        nmap = {1: sym_p1, 2: buf_p10}
        self.assertFalse(do_addresses_interfere(1, 2, nmap))

    def test_m72_clone_control_dependent_op_hoists_before_cdep_use(self) -> None:
        """clone_control_dependent_op copies cdep_uses and hoists narrowed op_216 before op_236."""
        fn = LIRFunction(name="__start", next_uid=200)
        sym1 = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32")
        sym2 = LIRNode(uid=2, op="SYMBOL", ty="p1.ptr32", tags={"pos_fifo:coalesced"})
        c_f32 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        st_old = LIRNode(uid=4, op="op_216", ty="f32", args=[sym1.uid, c_f32.uid])
        v_pack = LIRNode(uid=5, op="CONST", ty="v4i32", imm_text="0 (0x0)")
        st_fifo = LIRNode(uid=6, op="op_236", ty="v4i32", args=[sym2.uid, v_pack.uid])

        bb = LIRBlock(bb_id=0, nodes=[sym1, sym2, c_f32, st_old, v_pack, st_fifo], succs=[])
        tr = CdepTracker()
        uid_map = {n.uid: n for n in bb.nodes}
        for n in bb.nodes:
            cdep_tracker_add(tr, n, uid_map)
        self.assertIn(st_fifo.uid, st_old.cdep_uses)

        fn.blocks = [bb]
        c_f16 = LIRNode(uid=7, op="CONST", ty="f16", imm_text="15360 (0x3c00)")
        st_new = LIRNode(uid=8, op="op_216", ty="f16", args=[sym1.uid, c_f16.uid])
        bb.nodes.extend([c_f16, st_new])
        clone_control_dependent_op(fn, bb, st_old, st_new)
        ops = [n.op for n in bb.nodes]
        self.assertLess(ops.index("op_216"), ops.index("op_236"))


if __name__ == "__main__":
    unittest.main()
