"""Offline unit and differential regression suite for mali_r54p3_cmpbe."""
from __future__ import annotations

import json
import os
import unittest

from mali_r54p3_cmpbe import (
    CompilerConfig,
    GLES_EARLY_TABLE,
    GLES_LATE_TABLE,
    Lir2LlvmLowerer,
    PASS_REGISTRY,
    SPIRV_EARLY_TABLE,
    SPIRV_LATE_TABLE,
    normalize_llvm_body,
    parse_oracle_lir_dump,
    run_full_lir_pipeline,
)

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "probes_snapshot.json")


class TestConfigAndRegistry(unittest.TestCase):
    def test_registry_and_schedule_counts(self):
        self.assertEqual(len(PASS_REGISTRY), 55)
        self.assertEqual(len(SPIRV_EARLY_TABLE), 37)
        self.assertEqual(len(SPIRV_LATE_TABLE), 27)
        self.assertEqual(len(GLES_EARLY_TABLE), 37)
        self.assertEqual(len(GLES_LATE_TABLE), 20)

    def test_5_tier_env_precedence(self):
        cfg = CompilerConfig.from_precedence(
            platform_kv={"DFC_ENABLE_ROBUSTNESS": "0"},
            debug_kv={"DFC_ENABLE_ROBUSTNESS": "1"},
            env_kv={"MALI_DFC_ENABLE_ROBUSTNESS": "0", "MALI_DFC_ALLOW_RELAXED_PRECISION": "false"},
        )
        self.assertFalse(cfg.enable_robustness)
        self.assertTrue(cfg.force_fp32)
        self.assertFalse(cfg.allow_fp16())

    def test_cmpbe_v2_options_abi(self):
        cfg = CompilerConfig()
        self.assertFalse(cfg.set_cmpbe_option(13, 1))  # deprecated ID 13 no-op
        self.assertTrue(cfg.set_cmpbe_option(6, 1))    # ROBUSTNESS2
        self.assertTrue(cfg.has_robustness())
        self.assertTrue(cfg.set_cmpbe_option(1, 0))    # OPTIMIZATION_LEVEL = -O0
        self.assertEqual(cfg.optimization_level, 0)

    def test_non_default_opt_level_and_unsafe_math(self):
        with open(FIXTURE_PATH) as fp:
            snap = json.load(fp)
        # -O0 skips opt>=1/2 passes (runs 24 mandatory passes)
        mod0 = parse_oracle_lir_dump(snap["probe_03_frag_fdiv_rcp.spv"]["legalize_dumps"][0])
        cfg0 = CompilerConfig(language="spirv", stage="fragment")
        cfg0.set_cmpbe_option(1, 0)
        run_full_lir_pipeline(mod0, cfg0)
        self.assertEqual(len(mod0.passes_executed), 25)

        # DFC_ALLOW_UNSAFE_MATH_OPTIMIZATIONS=0 preserves op_4 FDIV
        mod_safe = parse_oracle_lir_dump(snap["probe_03_frag_fdiv_rcp.spv"]["legalize_dumps"][0])
        cfg_safe = CompilerConfig.from_precedence(env_kv={"MALI_DFC_ALLOW_UNSAFE_MATH_OPTIMIZATIONS": "0"})
        cfg_safe.stage = "fragment"
        run_full_lir_pipeline(mod_safe, cfg_safe)
        self.assertIn("op_4.v4f32", mod_safe.entry.canonical_dump())
        self.assertNotIn("op_9.v4f32", mod_safe.entry.canonical_dump())

    def test_gles_schedule_and_variant_flags(self):
        with open(FIXTURE_PATH) as fp:
            snap = json.load(fp)
        mod = parse_oracle_lir_dump(snap["probe_01_frag_fadd.spv"]["legalize_dumps"][0])
        cfg = CompilerConfig(language="gles", stage="vertex", no_index_buffer=True, has_external_sampler=True)
        run_full_lir_pipeline(mod, cfg)
        self.assertEqual(mod.variant_flags, 0x2400)


class TestProbesExactParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURE_PATH) as fp:
            cls.snap = json.load(fp)

    def test_all_13_probes_exact_bit_lir_and_exact_llvm(self):
        self.assertEqual(len(self.snap), 13)
        for bn, rec in sorted(self.snap.items()):
            with self.subTest(probe=bn):
                cfg = CompilerConfig(language="spirv", stage=rec["stage"])
                lds = rec["legalize_dumps"]
                mod = parse_oracle_lir_dump(lds[0], name="fn_0" if len(lds) > 1 else "__start")
                for idx, extra in enumerate(lds[1:], 1):
                    mod.functions.append(
                        parse_oracle_lir_dump(extra, name="__start" if idx == len(lds) - 1 else f"fn_{idx}").functions[0]
                    )
                run_full_lir_pipeline(mod, cfg)
                self.assertEqual(mod.entry.canonical_dump().strip(), rec["vec_dump"].strip(),
                                 f"LIR mismatch on {bn}")

                py_ll = normalize_llvm_body(Lir2LlvmLowerer(mod, cfg).lower().ir_text)
                ref_ll = normalize_llvm_body(rec["llvm_ir"])
                self.assertEqual(py_ll, ref_ll, f"lir2llvm mismatch on {bn}")


if __name__ == "__main__":
    unittest.main()
