import unittest
from pathlib import Path
from mali_r54p3_cmpbe.cli import compile_spirv_to_lir_and_llvm
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRNode
from mali_r54p3_cmpbe.lir2llvm.spirv_match import SpvIOSig, LirIOSig, _score_pair


class TestV49Fixes(unittest.TestCase):
    def test_front_facing_score_pair(self):
        sym = LIRNode(uid=1, op="SYMBOL", ty="p1.ptr32", args=[])
        ls_ff = LirIOSig(sym=sym, order_idx=0, is_front_facing=True)
        ls_var = LirIOSig(sym=sym, order_idx=1, is_front_facing=False)
        ss_ff = SpvIOSig(vid=10, decl_idx=4, storage_class="Input", builtin="FrontFacing")
        ss_var = SpvIOSig(vid=11, decl_idx=5, storage_class="Input", location=4)
        self.assertGreater(_score_pair(ls_ff, ss_ff, is_output=False), 9000)
        self.assertLess(_score_pair(ls_ff, ss_var, is_output=False), -50000)
        self.assertLess(_score_pair(ls_var, ss_ff, is_output=False), -50000)

    def test_da01e63c_instance_index_and_dnp_suni(self):
        spv = sorted(Path("shaders/sweep-200").glob("da01e63c*.spv"))[0]
        res = compile_spirv_to_lir_and_llvm(spv, stop_at="DummyModulePass")
        ll = res.llvm_ir
        self.assertIn("@llvm.bifrost.get.instance.index()", ll)
        self.assertIn("@llvm.bifrost.ld.uniform.i32(i32 2, i32 80, i32 0)", ll)
        self.assertNotIn("@llvm.bifrost.ld.uniform.i32(i32 2, i32 76, i32 0)", ll)
        self.assertEqual(ll.count("get.buffer.of(metadata !24, i32 1)"), 2)

    def test_ddd2441f_front_facing_attr_indices(self):
        spv = sorted(Path("shaders/sweep-200").glob("ddd2441f*.spv"))[0]
        res = compile_spirv_to_lir_and_llvm(spv, stop_at="DummyModulePass")
        ll = res.llvm_ir
        self.assertIn("get.attribute.index(metadata !7)", ll)
        self.assertIn("get.attribute.index(metadata !8)", ll)

    def test_d5acb972_vertex_attr_phi_ubo_disambiguation(self):
        spv = sorted(Path("shaders/sweep-200").glob("d5acb972*.spv"))[0]
        res = compile_spirv_to_lir_and_llvm(spv, stop_at="DummyModulePass")
        ll = res.llvm_ir
        idx7 = ll.find("get.attribute.index(metadata !7)")
        idx4 = ll.find("get.attribute.index(metadata !4)")
        self.assertNotEqual(idx7, -1)
        self.assertNotEqual(idx4, -1)
        self.assertLess(idx7, idx4)


if __name__ == "__main__":
    unittest.main()
