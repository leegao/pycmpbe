"""Checkpoint v99 pre-RA MIR pass regression tests."""

import unittest

from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_allocate_fau,
    run_valhall_const_cse,
    run_valhall_global_const_prop,
    run_valhall_machine_optimize_node,
    run_valhall_peephole_optimizer,
    run_valhall_propagate_input_modifiers,
    run_valhall_propagate_output_modifiers,
    run_valhall_small_constant_propagation,
    run_valhall_tex_combine,
)


def _wrap(body: str) -> str:
    return (
        "# Machine code for function main: IsSSA, TracksLiveness\n\n"
        "bb.0 (%ir-block.0):\n"
        + body
        + "\n# End machine code for function main.\n"
    )


class TestV99MirPreRaPasses(unittest.TestCase):
    def test_tex_combine_fsincos_peephole_insert_subreg(self):
        mir = _wrap(
            "  %0:gpregs = COPY $r0\n"
            "  %1:gp64regs = PSEUDO_FSINCOS_GLES %0:gpregs\n"
            "  %2:gpregs = COPY %1.subreg_0:gp64regs\n"
            "  %3:gpregs = COPY %1.subreg_1:gp64regs\n"
            "  %4:gpregs = FADD_f32 %2:gpregs, 0, %3:gpregs, 0, 0\n"
            "  ST_CVT_CO_i32 %4:gpregs, 0, %0:gpregs, 0, 0, 0, %0:gpregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_tex_combine(mir)
        self.assertTrue(changed)
        self.assertNotIn("PSEUDO_FSINCOS_GLES", out)
        self.assertIn("FSIN_TABLE_u6", out)
        self.assertNotIn("INSERT_SUBREG", out)

    def test_mon_subreg_composition_and_icmp_zero_fold(self):
        mir = _wrap(
            "  %0:gp128regs = IMPLICIT_DEF\n"
            "  %1:gpregs = COPY %0.subreg_2:gp128regs\n"
            "  %2:gpregs = IADD_XHX_u32 %1.halfreg_0:gpregs, 0, %1:gpregs, 0, 0\n"
            "  %3:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "  %4:gpregs = ICMP_u32 %2:gpregs, 0, %3:gpregs, 0, 117151746\n"
            "  %5:gpregs = ICMP_AND_u32 %2:gpregs, 0, %3:gpregs, 0, %4:gpregs, 0, 117151746\n"
            "  ST_CVT_CO_i32 %5:gpregs, 0, %2:gpregs, 0, 0, 0, %2:gpregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_machine_optimize_node(mir)
        self.assertTrue(changed)
        self.assertIn("%0.halfreg_4:gp128regs", out)

    def test_const_cse_dom_tree_dedup(self):
        mir = (
            "# Machine code for function main: IsSSA, TracksLiveness\n\n"
            "bb.0 (%ir-block.0):\n"
            "  successors: %bb.1(0x80000000); %bb.1(100.00%)\n"
            "  %0:gpregs = MOV_IMM_i32 1065353216, 0, 0\n"
            "  %1:gpregs = FADD_f32 %0:gpregs, 0, %0:gpregs, 0, 0\n\n"
            "bb.1 (%ir-block.1):\n"
            "; predecessors: %bb.0\n"
            "  %2:gpregs = MOV_IMM_i32 1065353216, 0, 0\n"
            "  %3:gpregs = FADD_f32 %1:gpregs, 0, %2:gpregs, 0, 0\n"
            "  ST_CVT_CO_i32 %3:gpregs, 0, %1:gpregs, 0, 0, 0, %1:gpregs, 0, 0\n"
            "  RET_VAL\n"
            "# End machine code for function main.\n"
        )
        out, changed = run_valhall_const_cse(mir)
        self.assertTrue(changed)
        self.assertEqual(out.count("MOV_IMM_i32 1065353216"), 1)

    def test_propagate_output_modifiers_clamp_0_inf(self):
        mir = _wrap(
            "  %0:gpregs = COPY $r0\n"
            "  %1:gpregs = FADD_f32 %0:gpregs, 0, %0:gpregs, 0, 0\n"
            "  %2:gpregs = PSEUDO_FCLAMP_0_inf_f32 %1:gpregs\n"
            "  %3:gpregs = FMUL_f32 %2:gpregs, 0, %0:gpregs, 0, 0\n"
            "  ST_CVT_CO_i32 %3:gpregs, 0, %0:gpregs, 0, 0, 0, %0:gpregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_propagate_output_modifiers(mir)
        self.assertTrue(changed)
        self.assertNotIn("PSEUDO_FCLAMP_0_inf_f32", out)
        self.assertIn("68609", out)

    def test_propagate_input_modifiers_fneg_fabs(self):
        mir = _wrap(
            "  %0:gpregs = COPY $r0\n"
            "  %1:gpregs = FABS_f32 %0:gpregs, 0, 0\n"
            "  %2:gpregs = FNEG_f32 %1:gpregs, 0, 0\n"
            "  %3:gpregs = FADD_f32 %2:gpregs, 0, %0:gpregs, 0, 0\n"
            "  ST_CVT_CO_i32 %3:gpregs, 0, %0:gpregs, 0, 0, 0, %0:gpregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_propagate_input_modifiers(mir)
        self.assertTrue(changed)
        self.assertIn("3906562", out)

    def test_peephole_multi_use_csel_fusion(self):
        mir = _wrap(
            "  %0:gpregs = COPY $r0\n"
            "  %1:gpregs = COPY $r1\n"
            "  %2:gpregs = ICMP_u32 %0:gpregs, 0, %1:gpregs, 0, 117151746\n"
            "  %3:gpregs = CSEL_v2u16 %2:gpregs, 0, 0, 0, %0:gpregs, 0, %1:gpregs, 0, 235521\n"
            "  %4:gpregs = CSEL_v2u16 %2:gpregs, 0, 0, 0, %1:gpregs, 0, %0:gpregs, 0, 235521\n"
            "  %5:gpregs = IADD_u32 %3:gpregs, 0, %4:gpregs, 0, 0\n"
            "  ST_CVT_CO_i32 %5:gpregs, 0, %0:gpregs, 0, 0, 0, %0:gpregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_peephole_optimizer(mir)
        self.assertTrue(changed)
        self.assertNotIn("ICMP_u32", out)

    def test_small_const_prop_iadd_xhx_u32_and_fadd_imm(self):
        mir = _wrap(
            "  %0:gpregs = COPY $r0\n"
            "  %1:gpregs = MOV_IMM_i32 1, 0, 0\n"
            "  %2:gpregs = IADD_XHX_u32 %0.halfreg_1:gpregs, 0, %1:gpregs, 0, 0\n"
            "  %3:gpregs = MOV_IMM_i32 3192704205, 0, 0\n"
            "  %4:gpregs = FADD_f32 %2:gpregs, 0, %3:gpregs, 0, 0\n"
            "  ST_CVT_CO_i32 %4:gpregs, 0, %0:gpregs, 0, 0, 0, %0:gpregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertIn("IADD_XHX_u32 %0.halfreg_1:gpregs, 0, 1, 0, 0", out)
        self.assertIn("FADD_IMM_f32 %2:gpregs, 0, 3192704205, 0, 0", out)

    def test_global_const_prop_half_imm_and_store_guard(self):
        mir = _wrap(
            "  %0:gpregs = COPY $r0\n"
            "  %1:gp16loregs = MOV_IMM_HX_v2i16 3233857728, 0, 0\n"
            "  %2:gp16loregs = AND_HHH_v4i8 %0.halfreg_0:gpregs, 0, %1:gp16loregs, 0, 0\n"
            "  %3:gp16loregs = MOV_IMM_HX_v2i16 1006648320, 0, 0\n"
            "  ST_CVT_CO_HXXX_i16 %3:gp16loregs, 0, %0:gpregs, 0, 0, 0, %2:gp16loregs, 0, 0\n"
            "  RET_VAL\n"
        )
        out, changed = run_valhall_global_const_prop(mir)
        self.assertTrue(changed)
        self.assertIn("$uh0", out)
        self.assertIn("MOV_IMM_HX_v2i16 1006648320", out)


if __name__ == "__main__":
    unittest.main()
