"""Layer 0: Mali r54p3 CompilerConfig (88-byte cmpbe_v2_options ABI + 5-tier env)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CompilerConfig:
    """Bit-exact model of r54p3 cmpbe_v2_options (88B) + DFC/CMPBE/GLES knobs."""
    # Target & frontend context
    gpu_id: int = 0x001C0000            # Mali-G715/G615 default in r54p3 oracle
    language: str = "spirv"             # "spirv" | "gles"
    stage: str = "fragment"             # vertex|fragment|compute|geometry|tess_ctrl|tess_eval

    # All 21 active cmpbe_v2_set_option_value IDs (1..22, ID 13 is no-op)
    optimization_level: int = 2         # [1] +0x24 u32 (0..3)
    enable_fau: bool = True             # [2] +0x2c
    const_in_fau: bool = True           # [3] +0x2d
    enable_fau_reallocation: bool = True # [4] +0x2e
    enable_robustness: bool = False     # [5] +0x2f
    enable_robustness2: bool = False    # [6] +0x30
    enable_null_descriptor: bool = False # [7] +0x31
    force_one_view: bool = False        # [8] +0x32
    essl_on_spirv: bool = False         # [9] +0x33
    workgroup_offset: bool = False      # [10] +0x34
    internal_shader: bool = False       # [11] +0x35
    disable_lto_skip_variants: bool = False # [12] +0x36
    aggressive_unrolling: bool = True   # [14] +0x28
    aggressive_antidepbreaker: bool = True # [15] +0x29
    force_disable_allow_merging_workgroups: bool = False # [16] +0x2b
    full_register_mode: bool = False    # [17] +0x2a
    enable_image_sampler_indirection: bool = False # [18] +0x37
    force_fp32: bool = False            # [19] +0x38
    enable_spill_vectorization: bool = True # [20] +0x39
    enable_aggressive_rematerialization: bool = True # [21] +0x3a
    enable_unsafe_math_optimizations: bool = True # [22] +0x3b

    # Key DFC / CMPBE / GLES environment & config-file knobs
    dfc_allow_relaxed_precision: bool = True
    dfc_allow_pilots: bool = True
    dfc_allow_subpass_fusion: bool = True
    dfc_allow_forward_pixel_kill: bool = True
    cmpbe_disable_forced_invariant_positions: bool = False
    cmpbe_dump_ir: bool = False
    gles_disable_idvs: bool = False
    gles_disable_crc: bool = False

    # Pipeline / Vulkan / GLES feature predicates
    shading_multiple_views: bool = False
    has_yuv_conversion: bool = False
    has_subsampled_image: bool = False
    has_noperspective: bool = False
    has_inline_blend_shader: bool = False
    has_dynamic_offset_buffers: bool = False
    has_late_coverage: bool = False
    has_ray_tracing: bool = False
    has_structured_buffers: bool = False
    has_fast_ld_tile: bool = False
    has_srgb_workaround: bool = False
    has_external_sampler: bool = False
    has_sampler_transform: bool = False
    no_index_buffer: bool = False
    enable_per_stage_caching: bool = False
    enable_early_dce_pred: bool = False

    def has_robustness(self) -> bool:
        """Exact mirror of cmpbe_has_robustness (0x1ca1900)."""
        return self.enable_robustness or self.enable_robustness2 or self.enable_null_descriptor

    def allow_fp16(self) -> bool:
        return (not self.force_fp32) and self.dfc_allow_relaxed_precision

    def set_cmpbe_option(self, opt_id: int, value: int) -> bool:
        """Exact mirror of cmpbe_v2_set_option_value (0x1ca23d0)."""
        b = bool(value)
        mapping = {
            1: ("optimization_level", int(value)),
            2: ("enable_fau", b),
            3: ("const_in_fau", b),
            4: ("enable_fau_reallocation", b),
            5: ("enable_robustness", b),
            6: ("enable_robustness2", b),
            7: ("enable_null_descriptor", b),
            8: ("force_one_view", b),
            9: ("essl_on_spirv", b),
            10: ("workgroup_offset", b),
            11: ("internal_shader", b),
            12: ("disable_lto_skip_variants", b),
            14: ("aggressive_unrolling", b),
            15: ("aggressive_antidepbreaker", b),
            16: ("force_disable_allow_merging_workgroups", b),
            17: ("full_register_mode", b),
            18: ("enable_image_sampler_indirection", b),
            19: ("force_fp32", b),
            20: ("enable_spill_vectorization", b),
            21: ("enable_aggressive_rematerialization", b),
            22: ("enable_unsafe_math_optimizations", b),
        }
        if opt_id == 13 or opt_id not in mapping:
            return False
        attr, val = mapping[opt_id]
        setattr(self, attr, val)
        return True

    @staticmethod
    def _parse_bool(s: str) -> Optional[bool]:
        low = s.strip().lower()
        if low in ("1", "y", "on", "yes", "true"):
            return True
        if low in ("0", "n", "off", "no", "false"):
            return False
        return None

    def apply_kv_layer(self, kv: dict[str, str]) -> None:
        """Apply one config layer (platform_file < debug_file < app_file < system_env)."""
        for raw_k, raw_v in kv.items():
            k = raw_k.strip().upper()
            if k.startswith("MALI_DFC_"):
                k = k[5:]
            bv = self._parse_bool(raw_v)
            if k == "DFC_ENABLE_ROBUSTNESS" and bv is not None:
                self.enable_robustness = bv
            elif k == "DFC_ALLOW_UNSAFE_MATH_OPTIMIZATIONS" and bv is not None:
                self.enable_unsafe_math_optimizations = bv
            elif k == "DFC_ALLOW_RELAXED_PRECISION" and bv is not None:
                self.dfc_allow_relaxed_precision = bv
                if not bv:
                    self.force_fp32 = True
            elif k == "DFC_ALLOW_FAU_REALLOCATION" and bv is not None:
                self.enable_fau_reallocation = bv
            elif k == "DFC_ALLOW_SPILL_VECTORIZATION" and bv is not None:
                self.enable_spill_vectorization = bv
            elif k == "DFC_ALLOW_AGGRESSIVE_REMATERIALIZATION" and bv is not None:
                self.enable_aggressive_rematerialization = bv
            elif k == "DFC_ALLOW_PILOTS" and bv is not None:
                self.dfc_allow_pilots = bv
            elif k == "DFC_ALLOW_SUBPASS_FUSION" and bv is not None:
                self.dfc_allow_subpass_fusion = bv
            elif k == "DFC_ALLOW_FORWARD_PIXEL_KILL" and bv is not None:
                self.dfc_allow_forward_pixel_kill = bv
            elif k == "CMPBE_DISABLE_FORCED_INVARIANT_POSITIONS" and bv is not None:
                self.cmpbe_disable_forced_invariant_positions = bv
            elif k == "CMPBE_DUMP_IR" and bv is not None:
                self.cmpbe_dump_ir = bv
            elif k == "GLES_DISABLE_IDVS" and bv is not None:
                self.gles_disable_idvs = bv
            elif k == "GLES_DISABLE_CRC" and bv is not None:
                self.gles_disable_crc = bv

    @classmethod
    def from_precedence(
        cls,
        platform_kv: Optional[dict[str, str]] = None,
        debug_kv: Optional[dict[str, str]] = None,
        app_kv: Optional[dict[str, str]] = None,
        env_kv: Optional[dict[str, str]] = None,
        **kwargs,
    ) -> "CompilerConfig":
        """Implements 5-tier ENV_SOURCE_* precedence from libGLES_mali.so."""
        cfg = cls(**kwargs)
        for layer in (platform_kv, debug_kv, app_kv, env_kv):
            if layer:
                cfg.apply_kv_layer(layer)
        return cfg


