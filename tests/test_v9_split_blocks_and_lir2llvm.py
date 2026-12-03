"""Checkpoint v9 regression tests: exact split_blocks (0x1d88cb0), CdepTracker alias
analysis (0x1d5f320..0x1d60230), 4-phase DCE liveness (0x1d82b20), remove_undefined_stores
(0x1d85ea0), trace_shape canonicalization, and LIR2LLVM v9 parity fixes.
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer
from mali_r54p3_cmpbe.passes import (
    p_normalize_before_llvm,
    p_remove_dead_code,
    p_remove_undefs,
    p_split_blocks,
)
from mali_r54p3_cmpbe.passes.cfg_legalize import (
    DEFAULT_MAX_NODES_IN_BB,
    CdepTracker,
    cdep_tracker_add,
    do_addresses_interfere,
    split_large_block,
)
from mali_r54p3_cmpbe.verify.trace_shape import _is_plumbing, canonicalize_symbol


class TestV9LirSubpasses(unittest.TestCase):
    def test_split_large_block_exact_halving_and_off_by_one(self):
        # 1,351 non-PHI nodes matches sweep-200 d021cfe3:
        # chunk_size = 1351 >> 1 = 675 -> CFG chain bb(0) -> b1(674) -> b2(675) -> b3(2).
        bb = LIRBlock(bb_id=5)
        for i in range(1351):
            bb.nodes.append(LIRNode(uid=i, op="CONST", ty="i32", imm_text=f"{i} ({hex(i)})"))
        fn = LIRFunction(name="main", blocks=[bb], next_uid=1351, next_bb_id=6)
        _ = LIRModule(functions=[fn])

        changed = split_large_block(fn, bb, DEFAULT_MAX_NODES_IN_BB)
        self.assertTrue(changed)
        # cmpbe_build_bb prepends new blocks: [b3(2), b2(675), b1(674), bb(0)]
        self.assertEqual(len(fn.blocks), 4)
        by_id = {b.bb_id: b for b in fn.blocks}
        chain_counts = []
        cur = bb
        while True:
            chain_counts.append(len(cur.nodes))
            if not cur.succs:
                break
            cur = by_id[cur.succs[0]]
        self.assertEqual(chain_counts, [0, 674, 675, 2])

        # Verify PHI nodes stay in the original block.
        bb_phi = LIRBlock(bb_id=10)
        bb_phi.nodes.append(LIRNode(uid=0, op="PHI", ty="i32", args=[]))
        for i in range(1025):
            bb_phi.nodes.append(LIRNode(uid=i + 1, op="CONST", ty="i32", imm_text=f"{i} ({hex(i)})"))
        fn_phi = LIRFunction(name="phi_fn", blocks=[bb_phi], next_uid=1026, next_bb_id=11)
        self.assertTrue(split_large_block(fn_phi, bb_phi, DEFAULT_MAX_NODES_IN_BB))
        self.assertEqual([n.op for n in bb_phi.nodes], ["PHI"])

    def test_split_large_block_at_threshold_noop(self):
        bb = LIRBlock(bb_id=5)
        for i in range(DEFAULT_MAX_NODES_IN_BB):
            bb.nodes.append(LIRNode(uid=i, op="CONST", ty="i32", imm_text=f"{i} ({hex(i)})"))
        fn = LIRFunction(name="main", blocks=[bb], next_uid=DEFAULT_MAX_NODES_IN_BB)
        mod = LIRModule(functions=[fn])
        p_split_blocks(mod, CompilerConfig(language="spirv", stage="compute"))
        self.assertEqual(len(fn.blocks), 1)

    def test_cdep_tracker_address_interference(self):
        base = LIRNode(uid=1, op="SYMBOL", ty="p7.ptr64")
        c0 = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        c4 = LIRNode(uid=3, op="CONST", ty="i32", imm_text="4 (0x4)")
        dyn = LIRNode(uid=4, op="SYMBOL", ty="i32")
        a0 = LIRNode(uid=5, op="IADD", ty="p7.ptr64", args=[1, 2])
        a4 = LIRNode(uid=6, op="IADD", ty="p7.ptr64", args=[1, 3])
        a0_dup = LIRNode(uid=7, op="IADD", ty="p7.ptr64", args=[1, 2])
        a_dyn = LIRNode(uid=8, op="IADD", ty="p7.ptr64", args=[1, 4])
        uid_to_node = {
            n.uid: n for n in (base, c0, c4, dyn, a0, a4, a0_dup, a_dyn)
        }
        # Distinct constant offsets from the same base do not interfere.
        self.assertFalse(do_addresses_interfere(5, 6, uid_to_node))
        # Identical base and constant offset interfere.
        self.assertTrue(do_addresses_interfere(5, 7, uid_to_node))
        # Dynamic offset conservatively interferes with any offset on same base.
        self.assertTrue(do_addresses_interfere(5, 8, uid_to_node))

        tracker = CdepTracker()
        val = LIRNode(uid=9, op="CONST", ty="i32", imm_text="99 (0x63)")
        store = LIRNode(uid=10, op="ST_BUF", ty="void", args=[6, 9])
        uid_to_node[9] = val; uid_to_node[10] = store
        for n in (base, c4, a4, val, store):
            cdep_tracker_add(tracker, n, uid_to_node)
        self.assertGreaterEqual(len(tracker.tracked), 1)

    def test_remove_dead_code_four_phase_liveness(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p7.ptr64\n"
            "    %1 = CONST.i32 1 (0x1)\n"
            "    %2 = CONST.i32 2 (0x2)\n"
            "    %3 = IADD.i32 %1, %2\n"
            "    %4 = CONST.i32 42 (0x2a)\n"
            "    %5 = ST_BUF.void %0, %4\n"
        )
        mod = parse_oracle_lir_dump(dump)
        p_remove_dead_code(mod, CompilerConfig(language="spirv", stage="compute"))
        live_uids = [n.uid for n in mod.entry.blocks[0].nodes if n.st != 2]
        self.assertIn(0, live_uids)
        self.assertIn(4, live_uids)
        self.assertIn(5, live_uids)
        self.assertNotIn(3, live_uids)

    def test_remove_undefined_stores(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p7.ptr64\n"
            "    %1 = UNDEF.i32\n"
            "    %2 = ST_BUF.void %0, %1\n"
        )
        mod = parse_oracle_lir_dump(dump)
        p_remove_undefs(mod, CompilerConfig(language="spirv", stage="compute"))
        ops = [n.op for n in mod.entry.blocks[0].nodes if n.st != 2]
        self.assertNotIn("ST_BUF", ops)

    def test_trace_shape_truncated_llvm_suffix_and_plumbing(self):
        self.assertEqual(
            canonicalize_symbol("split_vector_combines.llvm.1045238..."),
            "split_vector_combines",
        )
        self.assertTrue(_is_plumbing("cmpbep_attr_get_default_value_uint64"))
        self.assertTrue(_is_plumbing("_essl_dict_lookup"))
        self.assertFalse(_is_plumbing("split_blocks"))


class TestV9Lir2LlvmFixes(unittest.TestCase):
    def test_op146_maximum_vs_op145_maxnum(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = CONST.f32 1.0\n"
            "    %1 = CONST.f32 2.0\n"
            "    %2 = op_145.f32 %0, %1\n"
            "    %3 = op_146.f32 %0, %1\n"
        )
        mod = parse_oracle_lir_dump(dump)
        ir = Lir2LlvmLowerer(
            mod, CompilerConfig(language="spirv", stage="compute")
        ).lower().ir_text
        self.assertIn("@llvm.maxnum.f32", ir)
        self.assertIn("@llvm.maximum.f32", ir)

    def test_op233_uflat_and_op234_uattr(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.p1.ptr32\n"
            "    %1 = CONST.i32 0 (0x0)\n"
            "    %2 = op_233.i32 %0, %1\n"
            "    %3 = op_234.i32 %0, %1\n"
        )
        mod = parse_oracle_lir_dump(dump)
        ir = Lir2LlvmLowerer(
            mod, CompilerConfig(language="spirv", stage="fragment")
        ).lower().ir_text
        self.assertIn("@llvm.bifrost.ld.var.uflat.i32", ir)
        self.assertIn("@llvm.bifrost.ld.uattr.i32", ir)

    def test_op55_const_fold_vs_dynamic(self):
        const_dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.ptr32\n"
            "    %1 = CONST.i32 16 (0x10)\n"
            "    %2 = op_55.ptr32 %0, %1\n"
        )
        mod_c = parse_oracle_lir_dump(const_dump)
        ir_c = Lir2LlvmLowerer(
            mod_c, CompilerConfig(language="spirv", stage="compute")
        ).lower().ir_text
        self.assertNotIn("mul i32", ir_c)
        self.assertIn("add i32", ir_c)

        dyn_dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.ptr32\n"
            "    %1 = SYMBOL.i32\n"
            "    %2 = op_55.ptr32 %0, %1\n"
        )
        mod_d = parse_oracle_lir_dump(dyn_dump)
        ir_d = Lir2LlvmLowerer(
            mod_d, CompilerConfig(language="spirv", stage="compute")
        ).lower().ir_text
        self.assertIn("mul i32", ir_d)

    def test_entry_alloca_hoisted_before_br(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = op_196.p5.ptr64\n"
            "    -> bb.1\n"
            "  bb.1 (id=6):\n"
            "    %1 = CONST.i32 0 (0x0)\n"
        )
        mod = parse_oracle_lir_dump(dump)
        ir = Lir2LlvmLowerer(
            mod, CompilerConfig(language="spirv", stage="compute")
        ).lower().ir_text
        alloca_pos = ir.find("alloca [64 x i8]")
        br_pos = ir.find("br label")
        self.assertNotEqual(alloca_pos, -1)
        self.assertNotEqual(br_pos, -1)
        self.assertLess(alloca_pos, br_pos)

    def test_viewport_splat_zeroinitializer(self):
        dump = (
            "  bb.0 (id=5):\n"
            "    %0 = SYMBOL.ptr32\n"
            "    %1 = op_214.v4f32 %0\n"
            "    %2 = CONST.i32 0 (0x0)\n"
            "    %3 = op_252.v4f32 %1, %2\n"
            "    %4 = SYMBOL.p1.ptr32\n"
            "    %5 = op_216.v4f32 %4, %3\n"
        )
        mod = parse_oracle_lir_dump(dump)
        cfg = CompilerConfig(language="spirv", stage="vertex")
        p_normalize_before_llvm(mod, cfg)
        splat_nodes = [
            n for n in mod.entry.blocks[0].nodes if "splat" in n.tags
        ]
        self.assertGreaterEqual(len(splat_nodes), 1)
        ir = Lir2LlvmLowerer(mod, cfg).lower().ir_text
        self.assertIn("zeroinitializer", ir)


if __name__ == "__main__":
    unittest.main()
