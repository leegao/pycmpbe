import unittest

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_LOAD_STORE_VECTORIZER,
    PYLLVM_NEWPM_SIMPLIFY_CFG,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV281Fixes(unittest.TestCase):
    """Regression tests for Checkpoint v281 NewPM / pyllvm C++ fixes."""

    def test_lsv_mixed_float_i32_as3_stores_and_const_global_loads(self):
        """MaliLoadStoreVectorizer vectorizes mixed float/i32 AS(3) stores and AS(3) const-global loads."""
        ir = """@_49 = internal addrspace(3) global [4096 x i8] undef, align 4

define void @__start(float %a, float %b, float %c, i32 %d) {
entry:
  store float %a, float addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @_49 to float addrspace(3)*), align 4
  store float %b, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 4) to float addrspace(3)*), align 4
  store float %c, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 8) to float addrspace(3)*), align 4
  store i32 %d, i32 addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 12) to i32 addrspace(3)*), align 4
  %l0 = load float, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 16) to float addrspace(3)*), align 4
  %l1 = load float, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 20) to float addrspace(3)*), align 4
  %sum = fadd float %l0, %l1
  store float %sum, float addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 32) to float addrspace(3)*), align 4
  ret void
}
"""
        out = run_newpm_pass(ir, PYLLVM_NEWPM_LOAD_STORE_VECTORIZER)
        self.assertIn("store <4 x i32>", out)
        self.assertIn("bitcast float", out)
        self.assertIn("load <2 x float>", out)

    def test_mali_ic_vector_load_get_or_enforce_known_alignment(self):
        """MaliIC upgrades align 4 -> align 16 on vector loads from internal AS(3) global."""
        ir = """@_49 = internal addrspace(3) global [4096 x i8] undef, align 4

define float @__start(<4 x i32> %v) {
entry:
  store <4 x i32> %v, <4 x i32> addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @_49 to <4 x i32> addrspace(3)*), align 4
  %l = load <2 x float>, <2 x float> addrspace(3)* bitcast (i8 addrspace(3)* getelementptr inbounds ([4096 x i8], [4096 x i8] addrspace(3)* @_49, i64 0, i64 16) to <2 x float> addrspace(3)*), align 4
  %e0 = extractelement <2 x float> %l, i64 0
  ret float %e0
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("store <4 x i32>", out)
        self.assertIn("align 16", out)
        self.assertIn("load <2 x float>", out)
        load_lines = [l for l in out.splitlines() if "load <2 x float>" in l]
        self.assertEqual(len(load_lines), 1)
        self.assertIn("align 16", load_lines[0])

    def test_simplifycfg_oracle_phi_node_folding_threshold_10(self):
        """mali-simplifycfg applies ARM DDK driver init PHINodeFoldingThreshold=10 (0x01c7c324)."""
        ir = """define float @__start(i1 %cond, float %a, float %b, float %c) {
entry:
  br i1 %cond, label %then, label %merge
then:
  %m1 = fmul nsz float %a, 2.000000e+00
  %m2 = fmul nsz float %m1, %b
  br label %merge
merge:
  %p0 = phi float [ %c, %entry ], [ %m2, %then ]
  ret float %p0
}
"""
        out = run_newpm_pass(ir, PYLLVM_NEWPM_SIMPLIFY_CFG)
        self.assertIn("select i1", out)
        self.assertNotIn("phi float", out)

    def test_mali_ic_no_non_llvm15_multi_hop_fneg_or_multi_use_bitcast_sink(self):
        """MaliIC does not apply ad-hoc multi-hop fneg or multi-use bitcast-to-select sinking."""
        ir = """define float @__start(i1 %c1, i1 %c2, i32 %x, float %a, float %b) {
entry:
  %neg = sub nsw i32 0, %x
  %bc = bitcast i32 %neg to float
  br i1 %c1, label %then, label %exit
then:
  %s1 = select i1 %c2, float %a, float %bc
  %s2 = select i1 %c2, float %b, float %bc
  %r = fadd float %s1, %s2
  ret float %r
exit:
  ret float 0.000000e+00
}
"""
        out, _ = run_mali_ic(ir)
        # %bc must remain in entry block (before `br i1`), not sunk into `then`
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        bc_idx = next(i for i, l in enumerate(lines) if "bitcast i32" in l and "to float" in l)
        br_idx = next(i for i, l in enumerate(lines) if l.startswith("br i1"))
        self.assertLess(bc_idx, br_idx)


if __name__ == "__main__":
    unittest.main()
