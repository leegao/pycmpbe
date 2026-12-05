"""Unit tests for Checkpoint v36 general LIR fixes."""
import unittest

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.passes.cfg_legalize import p_optimize_basic_block_sequences
from mali_r54p3_cmpbe.passes.conditional_select_impl import run_conditional_select


class TestV36Fixes(unittest.TestCase):
    def test_codec_populates_cond_uid_and_replace_all_uses_updates_it(self) -> None:
        """2-succ block at legalize_cfg records its unique non-store unused bool as cond_uid."""
        dump = """
  bb.0 (id=10, succs=[bb.1, bb.2]):
    %1 = CONST.f32 0 (0x0)
    %2 = FCMP.b32 %0, %1
    %3 = ST_BUF.b32 %9, %2
    %4 = LD_BUF.b32 %9
  bb.1 (id=11, succs=[]):
  bb.2 (id=12, succs=[]):
"""
        mod = parse_oracle_lir_dump(dump)
        fn = mod.functions[0]
        bb0 = fn.block_by_id(10)
        assert bb0 is not None
        self.assertEqual(bb0.cond_uid, 4)

        fn.replace_all_uses(4, 2)
        self.assertEqual(bb0.cond_uid, 2)

    def test_conditional_select_uses_cond_uid_on_multi_bool_block(self) -> None:
        """When later passes place extra unused bools in a 2-succ block, cond_uid picks the true branch source."""
        v_in = LIRNode(uid=1, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        c0 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="0 (0x0)")
        true_cond = LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2])
        trailing_icmp = LIRNode(uid=4, op="ICMP", ty="b32", args=[1, 2])
        head = LIRBlock(bb_id=0, nodes=[v_in, c0, true_cond, trailing_icmp], succs=[2, 1], cond_uid=3)

        c_arm = LIRNode(uid=5, op="CONST", ty="f32", imm_text="2 (0x40000000)")
        arm = LIRBlock(bb_id=1, nodes=[c_arm], succs=[2])

        phi = LIRNode(uid=6, op="PHI", ty="f32", args=[1, 5])
        use = LIRNode(uid=7, op="op_8", ty="f32", args=[6])
        join = LIRBlock(bb_id=2, nodes=[phi, use], succs=[])

        fn = LIRFunction(name="main", blocks=[head, join, arm], next_uid=20)
        self.assertTrue(run_conditional_select(LIRModule(functions=[fn]), CompilerConfig(stage="fragment")))
        mux = next(n for b in fn.blocks for n in b.nodes if n.op == "op_166")
        self.assertEqual(mux.args[2], 3)

    def test_optimize_basic_block_sequences_preserves_cond_uid(self) -> None:
        """Merging a linear BB sequence preserves the tail block's cond_uid."""
        c0 = LIRNode(uid=1, op="CONST", ty="f32", imm_text="0 (0x0)")
        c1 = LIRNode(uid=2, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        cond = LIRNode(uid=3, op="FCMP", ty="b32", args=[1, 2])
        b0 = LIRBlock(bb_id=0, nodes=[c0], succs=[1])
        b1 = LIRBlock(bb_id=1, nodes=[c1, cond], succs=[2, 3], cond_uid=3)
        b2 = LIRBlock(bb_id=2, nodes=[], succs=[])
        b3 = LIRBlock(bb_id=3, nodes=[], succs=[])
        fn = LIRFunction(name="main", blocks=[b0, b1, b2, b3], next_bb_id=4, next_uid=10)
        self.assertTrue(p_optimize_basic_block_sequences(LIRModule(functions=[fn]), CompilerConfig()))
        merged = fn.blocks[0]
        self.assertEqual(merged.cond_uid, 3)


if __name__ == "__main__":
    unittest.main()
