"""Checkpoint v87 regression tests for Layer 6 Valhall MIR (M1 transcendentals, M2 vertex/tex/CFG, M3 post-GCP -> ValhallFinalize)."""
from __future__ import annotations

from pathlib import Path
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    MOD_FLOW_END,
    MOD_SLOT0,
    MOD_WAIT0,
    pack_valhall_mods,
    unpack_valhall_mods,
)


class TestV87ValhallMIR(unittest.TestCase):
    """Verify Checkpoint v87 Valhall MIR parity from ValhallDAGToDAGISel through ValhallFinalize."""

    def test_valhall_9bit_modifier_codec_roundtrip(self) -> None:
        self.assertEqual(unpack_valhall_mods(314369), [MOD_SLOT0])
        self.assertEqual(unpack_valhall_mods(362497), [MOD_WAIT0])
        self.assertEqual(unpack_valhall_mods(185912322), [MOD_SLOT0, MOD_WAIT0])
        self.assertEqual(unpack_valhall_mods(161049602), [MOD_FLOW_END, MOD_SLOT0])
        self.assertEqual(pack_valhall_mods([MOD_SLOT0, MOD_WAIT0]), 185912322)
        self.assertEqual(pack_valhall_mods([MOD_FLOW_END, MOD_SLOT0]), 161049602)
        # Signed 64-bit wraparound for 6-modifier LD_VAR_IMM_W_v4f32
        mods6 = [344, 99, 320, 288, MOD_SLOT0, MOD_WAIT0]
        self.assertEqual(pack_valhall_mods(mods6), -5670907056163561466)
        self.assertEqual(unpack_valhall_mods(-5670907056163561466), mods6)

    def test_m1_transcendentals_exact_through_gcp(self) -> None:
        for name in (
            "cs_fsin.spv",
            "cs_fcos.spv",
            "cs_flog2.spv",
            "cs_fexp2_fast.spv",
            "cs_frecip_fast.spv",
            "cs_frsqrt_fast.spv",
        ):
            spv = Path("shaders/synthesized") / name
            if not spv.exists():
                continue
            rep = compare_waterfall(spv, stop_at="ValhallGlobalConstProp")
            mirs = [c for c in rep.comparisons if c.layer.lower() == "mir"]
            self.assertTrue(mirs, f"Expected MIR stages for {name}")
            gcp = next((c for c in mirs if c.pass_name == "ValhallGlobalConstProp"), None)
            self.assertIsNotNone(gcp, f"Missing ValhallGlobalConstProp for {name}")
            self.assertTrue(gcp.matched, f"{name} diverged at ValhallGlobalConstProp")

    def test_m2_vertex_texgrad_branch_exact_through_gcp(self) -> None:
        for rel in (
            "shaders/synthesized/cs_ld_attr_imm.spv",
            "shaders/synthesized/cs_lea_attr_imm.spv",
            "shaders/synthesized/cs_tex_gradient.spv",
            "shaders/synthesized/cs_branch.spv",
            "shaders/synthesized/cs_icmp_and.spv",
            "shaders/synthesized/cs_csel.spv",
        ):
            rep = compare_waterfall(Path(rel), stop_at="ValhallGlobalConstProp")
            mirs = [c for c in rep.comparisons if c.layer.lower() == "mir"]
            gcp = next((c for c in mirs if c.pass_name == "ValhallGlobalConstProp"), None)
            self.assertIsNotNone(gcp, f"Missing ValhallGlobalConstProp for {rel}")
            self.assertTrue(gcp.matched, f"{rel} diverged at ValhallGlobalConstProp")

    def test_m3_end_of_mir_valhall_finalize_exact(self) -> None:
        for rel in (
            "shaders/probes/probe_01_frag_fadd.spv",
            "shaders/probes/probe_02_frag_fma_fold.spv",
            "shaders/probes/probe_03_frag_fdiv_rcp.spv",
            "shaders/probes/probe_07_frag_discard.spv",
            "shaders/probes/probe_10_comp_bitops.spv",
            "shaders/probes/probe_14_comp_dead_code_cse.spv",
        ):
            rep = compare_waterfall(Path(rel), stop_at="ValhallFinalize")
            mirs = [c for c in rep.comparisons if c.layer.lower() == "mir"]
            self.assertTrue(mirs, f"Expected MIR stages for {rel}")
            for c in mirs:
                self.assertTrue(
                    c.matched,
                    f"{rel} diverged at {c.stage_label} ({c.pass_name})",
                )


if __name__ == "__main__":
    unittest.main()
