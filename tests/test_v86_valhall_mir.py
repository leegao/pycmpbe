"""Checkpoint v86 unit tests: Layer 6 Valhall MIR IR, ISel, Pre-RA passes, and MIR waterfall/cache."""
from __future__ import annotations

import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import (
    ALL_KNOWN_PASSES,
    IMPLEMENTED_MIR_PASSES,
    normalize_mir_body,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir
from mali_r54p3_cmpbe.mir_passes.pipeline import run_mir_pipeline
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_global_const_prop,
    run_valhall_machine_optimize_node,
    run_valhall_propagate_input_modifiers,
    run_valhall_propagate_output_modifiers,
    run_valhall_small_constant_propagation,
    run_valhall_tex_combine,
)
from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache, triage_shader_lir


_SAMPLE_MIR = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $r60 in %0

bb.0 (%ir-block.0):
  liveins: $r60
  %0:gpregs = COPY $r60
  %1:gpregs = MOV_IMM_i32 1040187396, 0, 0
  %2:gpregs = MOV_IMM_i32 8, 0, 0
  %3:gp64regs = LD_PKA_i64 killed %2:gpregs, 0, %1:gpregs, 0, 0
  %4:gp16even32regs = COPY %0.halfreg_0:gpregs
  %5:gpregs = U16_TO_U32_XH %4:gp16even32regs, 0, 0
  %6:gpregs = MOV_IMM_i32 16, 0, 0
  %7:gpregs = nuw nsw IMUL_u32 killed %5:gpregs, 0, killed %6:gpregs, 0, 0
  %8:gpregs = MOV_IMM_i32 4, 0, 0
  %9:gpregs = IADD_u32 killed %7:gpregs, 0, killed %8:gpregs, 0, 0
  %10:gp64regs = IADD_XXR_u64 %3:gp64regs, 0, killed %9:gpregs, 0, 0
  %11:gpregs = LOAD_i32 killed %10:gp64regs, 0, 0, 0, 0 :: (load (s32) from %ir.13, addrspace 1)
  STORE_i32 killed %11:gpregs, 0, killed %3:gp64regs, 0, 0, 0, 0 :: (store (s32) into %ir.20, addrspace 1)
  C_EOS

# End machine code for function __start.
"""


class TestValhallMirV86(unittest.TestCase):
    def test_mir_ir_lossless_roundtrip(self) -> None:
        mf = parse_mir(_SAMPLE_MIR)
        self.assertEqual(mf.name, "__start")
        self.assertEqual(mf.live_ins, [("$r60", 0)])
        self.assertEqual(len(mf.blocks), 1)
        out = format_mir(mf)
        self.assertEqual(normalize_mir_body(out), normalize_mir_body(_SAMPLE_MIR))

    def test_implemented_mir_passes_registered(self) -> None:
        self.assertIn("ValhallDAGToDAGISel", IMPLEMENTED_MIR_PASSES)
        self.assertIn("ValhallGlobalConstProp", IMPLEMENTED_MIR_PASSES)
        for p in IMPLEMENTED_MIR_PASSES:
            self.assertIn(p, ALL_KNOWN_PASSES)

    def test_pre_ra_pass_chain_transforms(self) -> None:
        mir1, changed1 = run_valhall_tex_combine(_SAMPLE_MIR)
        self.assertTrue(changed1)
        self.assertNotIn("killed ", mir1)

        mir2, changed2 = run_valhall_machine_optimize_node(mir1)
        self.assertTrue(changed2)
        self.assertIn("%0.halfreg_0:gploregs", mir2)

        mir3, changed3 = run_valhall_propagate_input_modifiers(mir2)
        self.assertTrue(changed3)
        self.assertIn("IMUL_XHX_u32 %0.halfreg_0:gploregs", mir3)

        mir4, changed4 = run_valhall_small_constant_propagation(mir3)
        self.assertTrue(changed4)
        self.assertIn("IMUL_XHX_u32 %0.halfreg_0:gploregs, 0, 16, 0, 0", mir4)
        self.assertIn("IADD_u32 %7:gpregs, 0, 4, 0, 0", mir4)

        mir5, changed5 = run_valhall_global_const_prop(mir4)
        self.assertTrue(changed5)
        self.assertIn("LD_PKA_i64 $ur1, 0, $ur0, 0, 0", mir5)

    def test_propagate_output_modifiers_cmp_u1(self) -> None:
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %1:gpregs = COPY $r60
  %2:gpregs = ICMP_u32 %1:gpregs, 0, %1:gpregs, 0, 117043202
  %3:gpregs = MOV_IMM_i32 1, 0, 0
  %4:gpregs = AND_i32 %2:gpregs, 0, %3:gpregs, 0, 0
  STORE_i32 %4:gpregs, 0, %1:gp64regs, 0, 0, 0, 0 :: (store (s32) into %ir.1, addrspace 1)
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_propagate_output_modifiers(mir)
        self.assertTrue(changed)
        self.assertIn("ICMP_u32 %1:gpregs, 0, %1:gpregs, 0, 126977", out)
        self.assertNotIn("AND_i32", out)

    def test_golden_mir_end_to_end_exact(self) -> None:
        cache_dir = Path("../artifacts/oracle_cache")
        if not cache_dir.is_dir():
            self.skipTest("Oracle cache directory not present")
        cache = OracleDumpCache(cache_dir)
        for spv_rel in (
            "shaders/synthesized/cs_fadd.spv",
            "shaders/synthesized/cs_barrier.spv",
            "shaders/synthesized/cs_fcmp_and.spv",
            "shaders/synthesized/cs_atest.spv",
            "shaders/synthesized/cs_tex_single.spv",
            "shaders/samples/probe_07_frag_discard.spv",
        ):
            spv = Path(spv_rel)
            if not spv.is_file():
                continue
            r = triage_shader_lir(spv, stop_at="ValhallGlobalConstProp", cache=cache)
            self.assertTrue(r.exact, f"{spv.name} diverged at {r.first_pass} (err={r.error})")

    def test_normalize_mir_body_strips_invariant_and_metadata(self) -> None:
        a = "  %1:gpregs = LOAD_i32 %0:gp64regs :: (invariant load (s32) from %ir.1, !alias.scope !9, !noalias !12, !tbaa !5, addrspace 1)\n"
        b = "  %1:gpregs = LOAD_i32 %0:gp64regs :: (load (s32) from %ir.1, addrspace 1)\n"
        self.assertEqual(normalize_mir_body(a), normalize_mir_body(b))


if __name__ == "__main__":
    unittest.main()
