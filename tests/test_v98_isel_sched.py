"""Regression tests for Checkpoint v98 ValhallDAGToDAGISel, BURR scheduler, and trace_shape fixes."""
import os
import unittest

from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline
from mali_r54p3_cmpbe.mir_passes.dag_scheduler import _is_chain_op, _is_pending_load_op
from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineInstr
from mali_r54p3_cmpbe.tools.diff_isel import eval_isel, resolve_shader_path
from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache
from mali_r54p3_cmpbe.verify.trace_shape import _VALHALL_ISEL_HELPER_EXACT

CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "oracle_cache"))
CORPUS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "shaders", "sweep-200"))


class TestV98UnitChecks(unittest.TestCase):
    def test_pending_load_not_chain_barrier(self):
        """Non-invariant LOAD_* is classified as PendingLoad, not a strict chain op."""
        mi = MachineInstr(opcode="LOAD_i32", defs=[], uses=[])
        self.assertTrue(_is_pending_load_op(mi))
        self.assertFalse(_is_chain_op(mi))

    def test_trace_shape_v98_dagcombiner_helpers_mapped(self):
        """All 3 DAGCombiner helpers from df0559aa are mapped in trace_shape."""
        for sym in (
            "foldSelectOfConstantsUsingSra",
            "getCombineLoadStoreParts",
            "widenCtPop",
        ):
            self.assertIn(sym, _VALHALL_ISEL_HELPER_EXACT)

    def test_select_power_of_two_shift(self):
        """DAGCombiner::visitSELECT lowers select %c, (1<<k), 0 via LSHIFT_i32."""
        ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = select i1 %2, i32 8, i32 0
  call void @llvm.bifrost.st.cvt.i32(i32 %3, i32 0, i32 0, i32 0)
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("LSHIFT_i32", mir)
        self.assertIn("MOV_IMM_i32 3", mir)

    def test_select_slt_zero_mask(self):
        """DAGCombiner::visitSELECT lowers select (icmp slt %x, 0), %T, 0 via ICMP_s32 + AND_i32."""
        ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = icmp slt i32 %1, 0
  %4 = select i1 %3, i32 %2, i32 0
  call void @llvm.bifrost.st.cvt.i32(i32 %4, i32 0, i32 0, i32 0)
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("ICMP_s32", mir)
        self.assertIn("117143554", mir)
        self.assertIn("AND_i32", mir)

    def test_lea_attr_idx_ge_16_uses_lea_attr(self):
        """llvm.bifrost.lea.attr.* with attr_idx >= 16 emits LEA_ATTR instead of LEA_ATTR_IMM."""
        ir = """
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call ptr addrspace(1) @llvm.bifrost.lea.attr.p1(i32 %1, i32 0, i32 20, i32 0)
  %3 = load i32, ptr addrspace(1) %2, align 4
  call void @llvm.bifrost.st.cvt.i32(i32 %3, i32 0, i32 0, i32 0)
  ret void
}
"""
        _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
        mir = snaps[0].mir_text
        self.assertIn("LEA_ATTR ", mir)
        self.assertNotIn("LEA_ATTR_IMM", mir)


@unittest.skipUnless(os.path.isdir(CACHE_DIR) and os.path.isdir(CORPUS_DIR), "Requires warm oracle cache and sweep-200 corpus")
class TestV98ISelAndSched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = OracleDumpCache(CACHE_DIR)

    def _assert_exact_isel(self, prefix: str):
        spv = resolve_shader_path(prefix, CORPUS_DIR)
        self.assertIsNotNone(spv, f"Shader {prefix} not found")
        py_m, or_m, _ = eval_isel(spv, cache=self.cache)
        self.assertEqual(py_m, or_m, f"ISel mismatch on {prefix}")

    def test_newly_exact_isel_batch_1(self):
        for prefix in ("d338ddaf", "d5e06941", "d8db1eae", "d021cfe3", "d9a46f3e", "d0fb34a5"):
            self._assert_exact_isel(prefix)

    def test_newly_exact_isel_batch_2(self):
        for prefix in ("dd194021", "df0559aa", "d2195b26", "d7b05c5b", "d90c47d7", "dd3c9bd4"):
            self._assert_exact_isel(prefix)

    def test_newly_exact_isel_batch_3(self):
        for prefix in ("df0bf542", "d3e7ef59", "d4834f07", "d7f24494", "d1295a47"):
            self._assert_exact_isel(prefix)


if __name__ == "__main__":
    unittest.main()
