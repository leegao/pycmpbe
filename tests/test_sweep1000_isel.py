"""Unit tests for general ValhallDAGToDAGISel fixes from sweep-1000 triage."""

import unittest

from mali_r54p3_cmpbe.mir_passes.isel import ValhallDAGToDAGISel, parse_llvm_function


class TestSweep1000ISelFixes(unittest.TestCase):
    def test_fma_const_fneg_addend_hoists_fneg(self) -> None:
        """DAGCombiner::visitFMA: fma(x, C, fneg(c)) -> fneg(fma(x, -C, c))."""
        ir = """define void @__start() {
0:
  %1 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 0, i32 0)
  %2 = extractelement <4 x float> %1, i64 0
  %3 = extractelement <4 x float> %1, i64 1
  %4 = fmul nsz malinnan float %2, %3
  %5 = fneg nsz contract malinnan float %3
  %6 = call nsz malinnan float @llvm.fma.f32(float %4, float 2.000000e+00, float %5)
  %7 = fadd nsz malinnan float %2, %6
  %8 = call i32 @llvm.bifrost.get.internal.vertex.id()
  %9 = call <3 x i32> @llvm.bifrost.lea.attr.f16(i32 %8, i32 0, i32 10, i32 3)
  %10 = extractelement <3 x i32> %9, i64 0
  %11 = extractelement <3 x i32> %9, i64 1
  %12 = insertelement <2 x i32> undef, i32 %10, i64 0
  %13 = insertelement <2 x i32> %12, i32 %11, i64 1
  %14 = bitcast <2 x i32> %13 to i64
  %15 = extractelement <3 x i32> %9, i64 2
  %16 = fptrunc float %7 to half
  call void @llvm.bifrost.st.cvt.f16.p9f16(half %16, half addrspace(9)* %14, i32 %15)
  ret void
}"""
        fn = parse_llvm_function(ir)
        mf = ValhallDAGToDAGISel(fn).lower()
        instrs = mf.blocks[0].instrs
        ops = [mi.opcode for mi in instrs]
        self.assertIn("FMA_f32", ops)
        self.assertIn("FNEG_f32", ops)
        fma_idx = ops.index("FMA_f32")
        fneg_idx = ops.index("FNEG_f32")
        # FNEG must follow FMA (hoisted out of addend)
        self.assertGreater(fneg_idx, fma_idx)
        # Constant multiplier must be negated to -2.0f (-1073741824)
        mov_imms = [mi.uses[0].imm for mi in instrs if mi.opcode == "MOV_IMM_i32"]
        self.assertIn(-1073741824, mov_imms)

    def test_select_and_br_shared_icmp_slt_emits_both_forms(self) -> None:
        """Shared same-BB icmp slt emits unswapped (117143554) for CSEL and swapped (117043202) for BRANCH."""
        ir = """define void @__start() {
0:
  %1 = call i32 @llvm.bifrost.get.vertex.index()
  %2 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %1, i32 0, i32 0, i32 1)
  %3 = extractelement <4 x float> %2, i64 3
  %4 = call i32 @llvm.bifrost.fptosi.tz.i32.f32(float %3)
  %5 = icmp slt i32 %4, 1
  %6 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 484, i32 4)
  %7 = fmul nsz malinnan float %6, 5.000000e+00
  %8 = select i1 %5, float %7, float 0.000000e+00
  br i1 %5, label %20, label %15
15:
  %16 = fadd float %8, %3
  %17 = fptrunc float %16 to half
  call void @llvm.bifrost.st.cvt.f16.p9f16(half %17, half addrspace(9)* %1, i32 0)
  br label %20
20:
  ret void
}"""
        fn = parse_llvm_function(ir)
        mf = ValhallDAGToDAGISel(fn).lower()
        instrs = mf.blocks[0].instrs
        icmps = [mi for mi in instrs if mi.opcode == "ICMP_s32"]
        self.assertEqual(len(icmps), 2)
        # First ICMP (for CSEL) is unswapped slt (117143554)
        self.assertEqual(icmps[0].uses[4].imm, 117143554)
        # Second ICMP (for BRANCH) is swapped sgt (117043202)
        self.assertEqual(icmps[1].uses[4].imm, 117043202)
        self.assertEqual(icmps[0].uses[0].vreg, icmps[1].uses[2].vreg)
        self.assertEqual(icmps[0].uses[2].vreg, icmps[1].uses[0].vreg)
        csel = next(mi for mi in instrs if mi.opcode == "CSEL_v2u16")
        br = next(mi for mi in instrs if mi.opcode == "BRANCH")
        self.assertEqual(csel.uses[0].vreg, icmps[0].defs[0].vreg)
        self.assertEqual(br.uses[0].vreg, icmps[1].defs[0].vreg)


if __name__ == "__main__":
    unittest.main()
