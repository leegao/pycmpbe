"""Regression tests for Checkpoint v245 fixes (M4 LIR 100% + DummyModulePass 23/23)."""

import unittest
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm.spirv_match import LirIOSig, SpvIOSig, _greedy_bipartite_match
from mali_r54p3_cmpbe.passes.conditional_select_impl import run_conditional_select
from mali_r54p3_cmpbe.passes.cse_dce import clear_all_liveness, mark_all_liveness
from mali_r54p3_cmpbe.passes.variants_meta import p_vectorizer


class TestV245Fixes(unittest.TestCase):
    def test_dce_scalar_pure_alu_not_liveness_root(self):
        """Scalar pure ALU ops (e.g., op_143.f32) must not act as DCE liveness roots."""
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        dead_fma = LIRNode(uid=2, op="op_143", ty="f32", args=[1, 1, 1])
        ret = LIRNode(uid=3, op="RET", ty="void", args=[])
        bb = LIRBlock(bb_id=0, rpo_idx=0, nodes=[c0, dead_fma, ret])
        fn = LIRFunction(name="main", blocks=[bb])
        live = clear_all_liveness(fn)
        mark_all_liveness(fn, live)
        self.assertEqual(live.get(2, 0), 0)

    def test_conditional_select_preserves_cond_used_by_tombstone(self):
        """conditional_select must not delete head.cond_uid if still referenced by a tombstoned node."""
        c0 = LIRNode(uid=1, op="CONST", ty="i32", imm_text="0 (0x0)")
        cond = LIRNode(uid=2, op="op_33", ty="b32", args=[1, 1])
        tomb = LIRNode(uid=3, op="MUX", ty="i32", args=[2, 1, 1], st=2)
        br = LIRNode(uid=4, op="BR_COND", ty="void", args=[2])
        bb0 = LIRBlock(bb_id=0, rpo_idx=0, nodes=[c0, cond, tomb, br], succs=[1, 2])
        bb1 = LIRBlock(bb_id=1, rpo_idx=1, nodes=[LIRNode(uid=5, op="BR", ty="void")], succs=[2])
        bb2 = LIRBlock(bb_id=2, rpo_idx=2, nodes=[LIRNode(uid=6, op="RET", ty="void")])
        fn = LIRFunction(name="main", blocks=[bb0, bb1, bb2])
        mod = LIRModule(functions=[fn])
        run_conditional_select(mod, CompilerConfig())
        all_uids = {n.uid for b in fn.blocks for n in b.nodes}
        self.assertIn(2, all_uids)

    def test_vectorizer_pass_runs_cleanly_on_simple_module(self):
        """p_vectorizer must handle widening ops and return cleanly without crashing."""
        c0 = LIRNode(uid=1, op="CONST", ty="i16", imm_text="0 (0x0)")
        w0 = LIRNode(uid=2, op="op_47", ty="i32", args=[1])
        ret = LIRNode(uid=3, op="RET", ty="void", args=[])
        bb = LIRBlock(bb_id=0, rpo_idx=0, nodes=[c0, w0, ret])
        fn = LIRFunction(name="main", blocks=[bb])
        mod = LIRModule(functions=[fn])
        p_vectorizer(mod, CompilerConfig())
        self.assertEqual(len(fn.blocks), 1)

    def test_spirv_match_both_tex_orders_by_min_tex_sym_uid(self):
        """Tied texture-coord inputs must uncross by reached texture symbol UID (ddb2a4a0/50b9460f)."""
        l1 = LirIOSig(sym=LIRNode(uid=6533, op="SYMBOL", ty="p1.ptr32"), order_idx=0, lanes={0, 1}, first_use_pos=93, first_use_bb=0, min_tex_sym_uid=4918)
        l2 = LirIOSig(sym=LIRNode(uid=6536, op="SYMBOL", ty="p1.ptr32"), order_idx=1, lanes={0, 1}, first_use_pos=61, first_use_bb=0, min_tex_sym_uid=4909)
        s1 = SpvIOSig(vid=60, decl_idx=1, storage_class="Input", lanes={0, 1}, sig_ops={"tex"}, first_use_pos=1546)
        s2 = SpvIOSig(vid=66, decl_idx=4, storage_class="Input", lanes={0, 1}, sig_ops={"tex"}, first_use_pos=1617)
        matched = _greedy_bipartite_match([l1, l2], [s1, s2], is_output=False)
        self.assertEqual(matched[6536].decl_idx, 1)
        self.assertEqual(matched[6533].decl_idx, 4)

    def test_spirv_match_same_bb_local_tie_uses_sym_uid(self):
        """Tied fragment p1.ptr32 inputs in same BB within <=10 instructions tie-break by sym.uid (0f747e84/cf3e21f3)."""
        l1 = LirIOSig(sym=LIRNode(uid=580, op="SYMBOL", ty="p1.ptr32"), order_idx=0, lanes={0, 1, 2, 3}, first_use_pos=90, first_use_bb=0)
        l2 = LirIOSig(sym=LIRNode(uid=581, op="SYMBOL", ty="p1.ptr32"), order_idx=1, lanes={0, 1, 2, 3}, first_use_pos=86, first_use_bb=0)
        s1 = SpvIOSig(vid=44, decl_idx=4, storage_class="Input", lanes={0, 1, 2, 3}, first_use_pos=362)
        s2 = SpvIOSig(vid=46, decl_idx=5, storage_class="Input", lanes={0, 1, 2, 3}, first_use_pos=365)
        matched = _greedy_bipartite_match([l1, l2], [s1, s2], is_output=False)
        self.assertEqual(matched[580].decl_idx, 4)
        self.assertEqual(matched[581].decl_idx, 5)

    def test_spirv_match_same_bb_tie_skips_vertex_ptr32(self):
        """Vertex ptr32 inputs in same BB within <=10 instructions must still uncross by first_use_pos (d98e1f47)."""
        l1 = LirIOSig(sym=LIRNode(uid=4281, op="SYMBOL", ty="ptr32"), order_idx=0, lanes={0, 1}, first_use_pos=751, first_use_bb=75)
        l2 = LirIOSig(sym=LIRNode(uid=4283, op="SYMBOL", ty="ptr32"), order_idx=1, lanes={0, 1}, first_use_pos=757, first_use_bb=75)
        s1 = SpvIOSig(vid=10, decl_idx=1, storage_class="Input", lanes={0, 1}, first_use_pos=200)
        s2 = SpvIOSig(vid=12, decl_idx=2, storage_class="Input", lanes={0, 1}, first_use_pos=100)
        matched = _greedy_bipartite_match([l1, l2], [s1, s2], is_output=False)
        # s2 has smaller first_use_pos (100 < 200), so it pairs with l1 (751 < 757)
        self.assertEqual(matched[4281].decl_idx, 2)
        self.assertEqual(matched[4283].decl_idx, 1)


if __name__ == "__main__":
    unittest.main()
