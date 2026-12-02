"""Layer 2: All 4 Schedule Tables (SPIRV/GLES Early & Late) & Pipeline Runner."""
from __future__ import annotations

from typing import Callable, Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule
from mali_r54p3_cmpbe.registry import PASS_REGISTRY


Pred = Optional[Callable[[CompilerConfig], bool]]

SPIRV_EARLY_TABLE: list[tuple[str, int, Pred]] = [
    ("legalize_cfg", 0, None),
    ("split_blocks", 0, None),
    ("remove_dead_code", 2, lambda c: c.enable_early_dce_pred),
    ("optimize_memcpy", 2, None),
    ("inline_functions", 0, None),
    ("tls2alloca", 0, None),
    ("optimize_basic_block_sequences", 0, lambda c: False),
    ("mem2reg", 0, None),
    ("transform_for_multiview", 0, lambda c: c.shading_multiple_views and not c.force_one_view),
    ("shrink_phis", 2, None),
    ("pre_expand_optimize", 0, None),
    ("simplify_nodes", 0, None),
    ("yuv_conversion", 0, lambda c: c.has_yuv_conversion),
    ("subsampled_image_tex_expand", 0, lambda c: c.has_subsampled_image),
    ("split_vector_combine", 0, None),
    ("narrow_tl_wl", 0, None),
    ("alloca2const", 0, None),
    ("constant_fold_blocks", 0, None),
    ("optimize_basic_block_sequences", 2, None),
    ("optimize_basic_block_joins", 2, None),
    ("forward_tls_const", 1, None),
    ("loop_unroll", 2, None),
    ("constant_fold_blocks", 2, None),
    ("optimize_basic_block_sequences", 1, None),
    ("optimize_basic_block_joins", 0, None),
    ("cse_nodes", 1, None),
    ("simplify_nodes", 1, None),
    ("mem2reg", 1, None),
    ("remove_dead_code", 0, None),
    ("shrink_phis", 2, None),
    ("narrow_tl_wl", 0, None),
    ("simplify_nodes", 1, None),
    ("reassociate_nodes", 1, None),
    ("varying_precision", 0, lambda c: c.stage == "fragment"),
    ("remove_undefs", 1, None),
    ("geometry_static_vertex_count", 0, lambda c: c.stage == "geometry"),
    ("coalesce_fifo_attributes", 0, lambda c: c.stage in ("vertex", "fragment")),
]

SPIRV_LATE_TABLE: list[tuple[str, int, Pred]] = [
    ("rewrite_position_fifo_outputs_for_sb", 0, lambda c: c.stage == "vertex" and not c.gles_disable_idvs),
    ("rewrite_for_structured_buffers", 0, lambda c: c.has_structured_buffers),
    ("remove_per_vertex_passthroughs", 0, lambda c: c.stage in ("vertex", "geometry", "tess_ctrl", "tess_eval")),
    ("cmpbep_noperspective_interpolation", 0, lambda c: c.stage == "fragment" and c.has_noperspective),
    ("program_metadata_pass", 0, None),
    ("spirv_inline_blend_shader", 0, lambda c: c.stage == "fragment" and c.has_inline_blend_shader),
    ("inline_functions", 0, None),
    ("conditional_select", 0, None),
    ("constant_fold_blocks", 2, None),
    ("range_analysis", 2, None),
    ("optimize_precision", 1, None),
    ("remove_dead_code", 0, None),
    ("dynamic_offset_buffer_expand", 0, lambda c: c.has_dynamic_offset_buffers),
    ("shrink_phis", 2, None),
    ("simplify_nodes", 0, None),
    ("reassociate_nodes", 0, None),
    ("late_coverage", 2, lambda c: c.stage == "fragment" and c.has_late_coverage),
    ("coalesce_ray_tracing_builtin", 0, lambda c: c.has_ray_tracing),
    ("specialize_ray_tracing", 0, lambda c: c.has_ray_tracing),
    ("loop_unroll", 2, lambda c: c.has_ray_tracing),
    ("optimize_basic_block_sequences", 2, lambda c: c.has_ray_tracing),
    ("optimize_basic_block_joins", 2, lambda c: c.has_ray_tracing),
    ("normalize_before_llvm", 0, None),
    ("spirv_addr_alloc", 0, None),
    ("texture_index_masking", 0, lambda c: c.has_robustness()),
    ("vectorizer", 2, None),
    ("spirv_per_stage_caching", 0, lambda c: c.enable_per_stage_caching),
]

GLES_EARLY_TABLE: list[tuple[str, int, Pred]] = [
    ("legalize_cfg", 0, None),
    ("fast_ld_tile", 1, lambda c: c.has_fast_ld_tile),
    ("split_blocks", 0, None),
    ("optimize_memcpy", 2, None),
    ("inline_functions", 0, None),
    ("tls2alloca", 0, None),
    ("mem2reg", 0, None),
    ("transform_for_multiview", 0, lambda c: c.shading_multiple_views and not c.force_one_view),
    ("mix_fast_path", 2, None),
    ("shrink_phis", 2, None),
    ("pre_expand_optimize", 0, None),
    ("simplify_nodes", 0, None),
    ("workgroup2alloca", 2, lambda c: c.stage == "compute"),
    ("split_vector_combine", 0, None),
    ("narrow_tl_wl", 0, None),
    ("alloca2const", 1, None),
    ("constant_fold_blocks", 1, None),
    ("optimize_basic_block_sequences", 2, None),
    ("optimize_basic_block_joins", 2, None),
    ("forward_tls_const", 1, None),
    ("loop_unroll", 2, None),
    ("constant_fold_blocks", 2, None),
    ("optimize_basic_block_sequences", 1, None),
    ("optimize_basic_block_joins", 0, None),
    ("cse_nodes", 1, None),
    ("simplify_nodes", 1, None),
    ("geometry_static_vertex_count", 0, lambda c: c.stage == "geometry"),
    ("simplify_nodes", 1, None),
    ("mem2reg", 1, None),
    ("remove_dead_code", 0, None),
    ("shrink_phis", 2, None),
    ("simplify_nodes", 1, None),
    ("reassociate_nodes", 1, None),
    ("varying_precision", 0, lambda c: c.stage == "fragment"),
    ("remove_undefs", 1, None),
    ("cmpbep_sampler_srgb_workaround", 0, lambda c: c.has_srgb_workaround),
    ("coalesce_fifo_attributes", 0, lambda c: c.stage in ("vertex", "fragment")),
]

GLES_LATE_TABLE: list[tuple[str, int, Pred]] = [
    ("fast_external_sampler_transform_variant", 2, lambda c: c.has_external_sampler),
    ("no_index_buffer_variant", 0, lambda c: c.stage == "vertex" and c.no_index_buffer),
    ("conditional_select", 0, None),
    ("rewrite_position_fifo_outputs_for_sb", 0, lambda c: c.stage == "vertex" and not c.gles_disable_idvs),
    ("rewrite_for_structured_buffers", 0, lambda c: c.has_structured_buffers),
    ("remove_per_vertex_passthroughs", 0, lambda c: c.stage in ("vertex", "geometry", "tess_ctrl", "tess_eval")),
    ("optimize_precision", 0, None),
    ("rewrite_sampler_transform_variant", 2, lambda c: c.has_sampler_transform),
    ("range_analysis", 2, None),
    ("remove_dead_code", 0, None),
    ("shrink_phis", 2, None),
    ("simplify_nodes", 0, None),
    ("reassociate_nodes", 0, None),
    ("remove_redundant_st_tile", 1, lambda c: c.stage == "fragment"),
    ("normalize_before_llvm", 0, None),
    ("texture_index_masking", 0, lambda c: c.has_robustness()),
    ("program_metadata_pass", 0, None),
    ("gles_addr_alloc", 0, None),
    ("gles_addr_alloc_late", 0, None),
    ("vectorizer", 2, None),
]


def run_pass_table(mod: LIRModule, cfg: CompilerConfig, table: list[tuple[str, int, Pred]]) -> LIRModule:
    for pass_name, min_opt, pred in table:
        if cfg.optimization_level < min_opt:
            continue
        if pred is not None and not pred(cfg):
            continue
        desc = PASS_REGISTRY[pass_name]
        desc.impl(mod, cfg)
        mod.passes_executed.append(pass_name)
    return mod


def run_full_lir_pipeline(mod: LIRModule, cfg: CompilerConfig) -> LIRModule:
    if cfg.language == "gles":
        run_pass_table(mod, cfg, GLES_EARLY_TABLE)
        run_pass_table(mod, cfg, GLES_LATE_TABLE)
    else:
        run_pass_table(mod, cfg, SPIRV_EARLY_TABLE)
        run_pass_table(mod, cfg, SPIRV_LATE_TABLE)
    return mod


