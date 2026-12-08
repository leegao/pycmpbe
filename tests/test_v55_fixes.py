import unittest

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.passes.simplify_nodes_impl import p_simplify_nodes_upstream
from mali_r54p3_cmpbe.passes.variants_meta import p_normalize_before_llvm


class TestV55Fixes(unittest.TestCase):
    def test_transform_fmul_op9_times_one_folds(self):
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        sym = LIRNode(uid=1, op="SYMBOL", ty="p11.ptr32")
        ld = LIRNode(uid=2, op="LD_BUF", ty="f32", args=[1])
        c1 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        div = LIRNode(uid=4, op="op_4", ty="f32", args=[3, 2])
        st = LIRNode(uid=5, op="ST_BUF", ty="f32", args=[1, 4])
        bb.nodes = [sym, ld, c1, div, st]
        fn.blocks = [bb]
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(language="spirv", stage="compute", enable_unsafe_math_optimizations=True)
        self.assertTrue(p_simplify_nodes_upstream(mod, cfg))
        out = fn.canonical_dump()
        self.assertIn("op_9.f32", out)
        self.assertNotIn("op_5.f32", out)

    def test_transform_clamped_fround_simplifies_inner_fmax(self):
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        sym = LIRNode(uid=1, op="SYMBOL", ty="p11.ptr32")
        ld = LIRNode(uid=2, op="LD_BUF", ty="f32", args=[1])
        c0 = LIRNode(uid=3, op="CONST", ty="f32", imm_text="0 (0x0)")
        c1 = LIRNode(uid=4, op="CONST", ty="f32", imm_text="1 (0x3f800000)")
        clamp = LIRNode(uid=5, op="op_144", ty="f32", args=[2, 3, 4])
        rnd = LIRNode(uid=6, op="op_169", ty="f32", args=[5])
        c0b = LIRNode(uid=7, op="CONST", ty="f32", imm_text="0 (0x0)")
        fmax = LIRNode(uid=8, op="op_145", ty="f32", args=[6, 7])
        st = LIRNode(uid=9, op="ST_BUF", ty="f32", args=[1, 8])
        bb.nodes = [sym, ld, c0, c1, clamp, rnd, c0b, fmax, st]
        fn.blocks = [bb]
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(language="spirv", stage="compute", enable_unsafe_math_optimizations=True)
        self.assertTrue(p_simplify_nodes_upstream(mod, cfg))
        out = fn.canonical_dump()
        self.assertNotIn("op_145.f32", out)
        self.assertIn("op_169.f32", out)

    def test_normalize_before_llvm_viewport_z_uses_one(self):
        fn = LIRFunction(name="main")
        bb = LIRBlock(bb_id=0)
        vec = LIRNode(uid=1, op="CONST", ty="v4f32", imm_text="0 (0x0)")
        vp = LIRNode(uid=2, op="CONST", ty="i32", imm_text="0 (0x0)")
        vpt = LIRNode(uid=3, op="op_252", ty="v4f32", args=[1, 2])
        bb.nodes = [vec, vp, vpt]
        fn.blocks = [bb]
        mod = LIRModule(functions=[fn])
        cfg = CompilerConfig(language="spirv", stage="vertex")
        p_normalize_before_llvm(mod, cfg)
        out = fn.canonical_dump()
        self.assertIn("CONST.f32 1 (0x3f800000)", out)
        self.assertIn("CONST.f32 -1 (0xbf800000)", out)
        self.assertNotIn("0x41800000", out)

    def test_mali_ic_direct_4lane_shufflevector(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = load <4 x i8>, <4 x i8> addrspace(1)* null, align 4\n"
            "  %2 = load <4 x i8>, <4 x i8> addrspace(1)* null, align 4\n"
            "  %3 = shufflevector <4 x i8> %1, <4 x i8> %2, <4 x i32> <i32 0, i32 5, i32 2, i32 7>\n"
            "  store <4 x i8> %3, <4 x i8> addrspace(1)* null, align 4\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("shufflevector", out)
        self.assertIn("extractelement <4 x i8> %1, i64 0", out)
        self.assertIn("insertelement <4 x i8> undef", out)

    def test_simplifycfg_chained_icmp_eq_to_switch(self):
        ir = (
            "define void @__start() {\n"
            "  %1 = call i32 @llvm.bifrost.get.vertex.index()\n"
            "  %2 = icmp eq i32 %1, 2\n"
            "  br i1 %2, label %5, label %3\n"
            "3: ; preds = %0\n"
            "  %4 = icmp eq i32 %1, 3\n"
            "  br i1 %4, label %6, label %7\n"
            "5: ; preds = %0\n"
            "  ret void\n"
            "6: ; preds = %3\n"
            "  ret void\n"
            "7: ; preds = %3\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_mali_simplifycfg(ir)
        self.assertTrue(changed)
        self.assertIn("switch i32 %1, label %", out)
        self.assertIn("i32 2, label %", out)
        self.assertIn("i32 3, label %", out)


if __name__ == "__main__":
    unittest.main()
