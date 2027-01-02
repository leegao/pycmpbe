"""Regression tests for Checkpoint v295 (Phase 5 — ValhallDAGToDAGISel parity & Sweep-1000 error elimination)."""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline


def _run_isel(ir: str) -> str:
    _, snaps = run_mir_pipeline(ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
    return snaps[0].mir_text


class TestCheckpointV295Fixes(unittest.TestCase):
    """Covers all 8/8 Sweep-1000 actionable error fixes and ValhallDAGToDAGISel cluster fixes."""

    def test_addrspace3_const_expr_load_store(self) -> None:
        """Constant-expression bitcast/GEP load and store in addrspace(3) lower via $workgrouplocalpointer."""
        ir = """@_49 = internal addrspace(3) global [64 x i32] undef, align 4
define void @__start() {
  %1 = load i32, i32 addrspace(3)* bitcast ([64 x i32] addrspace(3)* @_49 to i32 addrspace(3)*), align 4
  store i32 %1, i32 addrspace(3)* getelementptr inbounds ([64 x i32], [64 x i32] addrspace(3)* @_49, i32 0, i32 4), align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("LOAD_i32 $workgrouplocalpointer", mir)
        self.assertIn("STORE_i32", mir)
        self.assertIn("$workgrouplocalpointer, 0, 4", mir)

    def test_zext_i1_to_i16_and_icmp_zero_fold(self) -> None:
        """icmp eq i16 (zext i1 (fcmp) to i16), 0 folds directly to inverted FCMP_f32."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = fcmp nsz malinnan oeq float %1, 0.000000e+00
  %3 = zext i1 %2 to i16
  %4 = icmp eq i16 %3, 0
  %5 = select i1 %4, float 1.000000e+00, float %1
  %6 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)
  %7 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %8 = insertelement <4 x float> undef, float %5, i64 0
  call void @llvm.bifrost.blend.v4f32(<4 x float> %8, i64 %6, i16 %7)
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("FCMP_f32", mir)
        self.assertNotIn("ICMP_u32", mir)

    def test_fcmp_half_and_v2f16_insertelement_const(self) -> None:
        """fcmp half lowers to FCMP_HHH_v2f16; constant <2 x half> insertelement uses MOV_IMM_HX_v2i16."""
        ir = """define void @__start() {
  %1 = call half @llvm.bifrost.ld.uniform.f16(i32 0, i32 0, i32 4)
  %2 = fcmp nsz malinnan ogt half %1, 0xH3C00
  %3 = select i1 %2, half %1, half 0xH0000
  %4 = insertelement <2 x half> undef, half %3, i64 0
  %5 = insertelement <2 x half> %4, half 0xH3C00, i64 1
  %6 = bitcast <2 x half> %5 to i32
  %7 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %8 = bitcast i8 addrspace(1)* %7 to i32 addrspace(1)*
  store i32 %6, i32 addrspace(1)* %8, align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("FCMP_HHH_v2f16", mir)
        self.assertIn("MOV_IMM_HX_v2i16", mir)

    def test_i16_add_sub_mul_v2u16(self) -> None:
        """Scalar i16 add/sub/mul lower to IADD/ISUB/IMUL_HHH_v2u16 with splatted MOV_IMM_HX_v2i16."""
        ir = """define void @__start() {
  %1 = call i16 @llvm.bifrost.ld.uniform.i16(i32 0, i32 0, i32 4)
  %2 = add i16 %1, 3
  %3 = sub i16 %2, 1
  %4 = mul i16 %3, 5
  %5 = zext i16 %4 to i32
  %6 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %7 = bitcast i8 addrspace(1)* %6 to i32 addrspace(1)*
  store i32 %5, i32 addrspace(1)* %7, align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("IADD_HHH_v2u16", mir)
        self.assertIn("ISUB_HHH_v2u16", mir)
        self.assertIn("IMUL_HHH_v2u16", mir)

    def test_bifrost_z_emit_pseudo(self) -> None:
        """@llvm.bifrost.z.emit lowers to PSEUDO_Z_EMIT returning gp16loregs."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %3 = call i16 @llvm.bifrost.z.emit(float %1, i16 %2)
  %4 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)
  %5 = insertelement <4 x float> undef, float %1, i64 0
  call void @llvm.bifrost.blend.v4f32(<4 x float> %5, i64 %4, i16 %3)
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("PSEUDO_Z_EMIT", mir)

    def test_select_i1_mux_v4i8(self) -> None:
        """select i1 %c, i1 %t, i1 %f lowers to MUX_HHHH_v4i8 + S8_TO_S32_XH."""
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 1
  %3 = icmp eq i32 %1, 2
  %4 = icmp eq i32 %1, 3
  %5 = select i1 %2, i1 %3, i1 %4
  %6 = zext i1 %5 to i32
  %7 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %8 = bitcast i8 addrspace(1)* %7 to i32 addrspace(1)*
  store i32 %6, i32 addrspace(1)* %8, align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("MUX_HHHH_v4i8", mir)
        self.assertIn("S8_TO_S32_XH", mir)

    def test_tex_zero_lod_fetch_and_const_offset(self) -> None:
        """75133184/68706560 zero-LOD fold to gp64regs; 75034880 const offset packs into desc_hi."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call <4 x float> (float, float, i64, i32, i32, ...) @llvm.bifrost.texture.conv.v4f32.f32(float %1, float %2, i64 75133184, i32 5, i32 1, float 0.000000e+00)
  %4 = call <4 x float> (float, float, i64, i32, i32, ...) @llvm.bifrost.texture.conv.v4f32.f32(float %1, float %2, i64 75034880, i32 5, i32 2, i32 257)
  %5 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 8, i32 4)
  %6 = call <4 x float> (i32, i32, i64, i32, i32, ...) @llvm.bifrost.texture.v4f32.i32(i32 %5, i32 %5, i64 68706560, i32 5, i32 3, i32 0)
  %7 = extractelement <4 x float> %3, i64 0
  %8 = extractelement <4 x float> %4, i64 0
  %9 = extractelement <4 x float> %6, i64 0
  %10 = fadd float %7, %8
  %11 = fadd float %10, %9
  %12 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)
  %13 = call i16 @llvm.bifrost.get.cumulative.coverage()
  %14 = insertelement <4 x float> undef, float %11, i64 0
  call void @llvm.bifrost.blend.v4f32(<4 x float> %14, i64 %12, i16 %13)
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("TEX_SINGLE_CONV_i128_i64", mir)
        self.assertIn("TEX_FETCH_NOCONV_i128_i64", mir)
        self.assertIn("172056578", mir)
        self.assertIn("MOV_IMM_i32 17, 0, 0", mir)

    def test_tex_gather_no_skip_without_helper_consumer(self) -> None:
        """TEX_GATHER_NOCONV omits .skip (88109309955) when shader has no helper-lane consumer."""
        ir = """define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call <4 x float> (float, float, i64, i32, i32, ...) @llvm.bifrost.texture.v4f32.f32(float %1, float %2, i64 71852288, i32 5, i32 1, float 0.000000e+00)
  %4 = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 0)
  %5 = call i16 @llvm.bifrost.get.cumulative.coverage()
  call void @llvm.bifrost.blend.v4f32(<4 x float> %3, i64 %4, i16 %5)
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("TEX_GATHER_NOCONV_i128_i64", mir)
        self.assertIn("88109309955", mir)

    def test_ld_pka_i16_narrowing_v2i16(self) -> None:
        """ld.uniform.v2i16 narrows to LD_PKA_i16 when only lane 0 is demanded."""
        ir = """define void @__start() {
  %1 = call <2 x i16> @llvm.bifrost.ld.uniform.v2i16(i32 4, i32 36, i32 62)
  %2 = extractelement <2 x i16> %1, i64 0
  %3 = zext i16 %2 to i32
  %4 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %5 = bitcast i8 addrspace(1)* %4 to i32 addrspace(1)*
  store i32 %3, i32 addrspace(1)* %5, align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("LD_PKA_i16", mir)
        self.assertNotIn("LD_PKA_i32", mir)

    def test_icmp_and_shl1_rshift_and_fold(self) -> None:
        """icmp eq (and (shl 1, (and Y, 31)), X), 0 folds to RSHIFT_AND_i32 X, Y, 1."""
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = and i32 %1, 31
  %4 = shl i32 1, %3
  %5 = and i32 %4, %2
  %6 = icmp eq i32 %5, 0
  %7 = select i1 %6, i32 10, i32 20
  %8 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %9 = bitcast i8 addrspace(1)* %8 to i32 addrspace(1)*
  store i32 %7, i32 addrspace(1)* %9, align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("RSHIFT_AND_i32", mir)
        self.assertNotIn("LSHIFT_OR_i32", mir)

    def test_ld_var_flat_fptosi_up_shl1_nuw_ashr1_hadd_sub0_slt0(self) -> None:
        """Batch-2 SelectionDAG fixes: LD_VAR_FLAT v4f32, fptosi.up, shl nuw 1, ashr 1 -> HADD_s32, sub 0 slt 0."""
        ir = """define void @__start() {
  %1 = call <4 x float> @llvm.bifrost.ld.var.flat.v4f32(i64 0, i32 8)
  %2 = extractelement <4 x float> %1, i64 3
  %3 = call i32 @llvm.bifrost.fptosi.up.i32.f32(float %2)
  %4 = shl nuw i32 %3, 1
  %5 = ashr i32 %4, 1
  %6 = icmp slt i32 %5, 0
  %7 = sext i1 %6 to i32
  %8 = sub nsw i32 0, %7
  %9 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 4, i32 0, i32 62)
  %10 = bitcast i8 addrspace(1)* %9 to i32 addrspace(1)*
  store i32 %8, i32 addrspace(1)* %10, align 4
  ret void
}
"""
        mir = _run_isel(ir)
        self.assertIn("LD_VAR_FLAT_IMM_W_v4f32 8, 0, 11, 0, 52256770", mir)
        self.assertIn("F32_TO_S32", mir)
        self.assertIn("290817", mir)
        self.assertIn("nuw IADD_u32", mir)
        self.assertIn("HADD_s32", mir)
        self.assertIn("227329", mir)


if __name__ == "__main__":
    unittest.main()
