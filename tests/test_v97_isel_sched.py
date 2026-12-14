"""Regression tests for Checkpoint v97 ValhallDAGToDAGISel & BURR scheduler fixes."""
import os
import unittest

from mali_r54p3_cmpbe.tools.diff_isel import eval_isel, resolve_shader_path
from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache

CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "oracle_cache"))
CORPUS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "shaders", "sweep-200"))


@unittest.skipUnless(os.path.isdir(CACHE_DIR) and os.path.isdir(CORPUS_DIR), "Requires warm oracle cache and sweep-200 corpus")
class TestV97ISelAndSched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = OracleDumpCache(CACHE_DIR)

    def _assert_exact_isel(self, prefix: str):
        spv = resolve_shader_path(prefix, CORPUS_DIR)
        self.assertIsNotNone(spv, f"Shader {prefix} not found")
        py_m, or_m, _ = eval_isel(spv, cache=self.cache)
        self.assertEqual(py_m, or_m, f"ISel mismatch on {prefix}")

    def test_insertelement_const_vec_slot_accounting(self):
        self._assert_exact_isel("d125b0d0")
        self._assert_exact_isel("ddafd990")

    def test_virtual_branch_before_copy_to_reg(self):
        self._assert_exact_isel("d7da6b6c")

    def test_do_not_pilot_slot_erasure(self):
        self._assert_exact_isel("da01e63c")

    def test_phi_i1_gp16regs_and_tex_2d_array(self):
        self._assert_exact_isel("d18fb1bc")
        self._assert_exact_isel("ddc42611")

    def test_simplify_setcc_all_sign_bits_and_phi_const_c2r(self):
        self._assert_exact_isel("d59ce674")

    def test_and255_u8_to_u32_and_shl_mul_demanded_bits(self):
        self._assert_exact_isel("d78867ed")

    def test_sqrt_fast_fclamp_known_zero_select_and_tex_branch_helpers(self):
        self._assert_exact_isel("dcd9a220")

    def test_visit_fma_fneg_push_or_i1_inv_branch_and_phi_rpo(self):
        self._assert_exact_isel("da706756")

    def test_copy_to_reg_before_branch_height(self):
        self._assert_exact_isel("d9ad37f4")
        self._assert_exact_isel("d5f5ba79")

    def test_llvm_abs_i1_iabs_hh_v4s8(self):
        spv = resolve_shader_path("d338ddaf", CORPUS_DIR)
        py_m, or_m, _ = eval_isel(spv, cache=self.cache)
        self.assertIn("IABS_HH_v4s8", py_m)
        self.assertEqual(py_m.count("IABS_HH_v4s8"), or_m.count("IABS_HH_v4s8"))


if __name__ == "__main__":
    unittest.main()
