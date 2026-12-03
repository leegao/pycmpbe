"""Layer 2: 55-Pass Registry matching libGLES_mali.so r54p3 (.data.rel.ro)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule
from mali_r54p3_cmpbe.passes import *  # noqa: F401,F403


@dataclass
class PassDescriptor:
    name: str
    fn_va: int
    kind: int           # 0 = module, 1 = function
    variant_flag: int
    impl: Callable[[LIRModule, CompilerConfig], bool]


# ---- Stage 1 ----


# Complete 55-pass registry matching libGLES_mali.so r54p3 (.data.rel.ro)
PASS_REGISTRY: dict[str, PassDescriptor] = {
    "legalize_cfg": PassDescriptor("legalize_cfg", 0x1d640b0, 1, 0, p_legalize_cfg),
    "split_blocks": PassDescriptor("split_blocks", 0x1d88cb0, 1, 0, p_split_blocks),
    "optimize_memcpy": PassDescriptor("optimize_memcpy", 0x1d6b390, 0, 0, p_optimize_memcpy),
    "inline_functions": PassDescriptor("inline_functions", 0x1d63a00, 0, 0, p_inline_functions),
    "tls2alloca": PassDescriptor("tls2alloca", 0x1d88f90, 0, 0, p_tls2alloca),
    "mem2reg": PassDescriptor("mem2reg", 0x1d658f0, 1, 0, p_mem2reg),
    "shrink_phis": PassDescriptor("shrink_phis", 0x1d86240, 1, 0, p_shrink_phis),
    "pre_expand_optimize": PassDescriptor("pre_expand_optimize", 0x1d80880, 1, 0, p_pre_expand_optimize),
    "simplify_nodes": PassDescriptor("simplify_nodes", 0x1d86e40, 1, 0, p_simplify_nodes),
    "split_vector_combine": PassDescriptor("split_vector_combine", 0x1d8a310, 1, 0, p_split_vector_combine),
    "narrow_tl_wl": PassDescriptor("narrow_tl_wl", 0x1d69a50, 1, 0, p_narrow_tl_wl),
    "alloca2const": PassDescriptor("alloca2const", 0x1d36590, 1, 0, p_alloca2const),
    "constant_fold_blocks": PassDescriptor("constant_fold_blocks", 0x1d3b0b0, 1, 0, p_constant_fold_blocks),
    "optimize_basic_block_sequences": PassDescriptor("optimize_basic_block_sequences", 0x1d6a530, 1, 0, p_optimize_basic_block_sequences),
    "optimize_basic_block_joins": PassDescriptor("optimize_basic_block_joins", 0x1d6a960, 1, 0, p_optimize_basic_block_joins),
    "forward_tls_const": PassDescriptor("forward_tls_const", 0x1d61a30, 1, 0, p_forward_tls_const),
    "loop_unroll": PassDescriptor("loop_unroll", 0x1d64270, 1, 0, p_loop_unroll),
    "cse_nodes": PassDescriptor("cse_nodes", 0x1d604d0, 1, 0, p_cse_nodes),
    "remove_dead_code": PassDescriptor("remove_dead_code", 0x1d82b20, 1, 0, p_remove_dead_code),
    "reassociate_nodes": PassDescriptor("reassociate_nodes", 0x1d82560, 1, 0, p_reassociate_nodes),
    "remove_undefs": PassDescriptor("remove_undefs", 0x1d85ea0, 1, 0, p_remove_undefs),
    "conditional_select": PassDescriptor("conditional_select", 0x1d38e30, 1, 0, p_conditional_select),
    "range_analysis": PassDescriptor("range_analysis", 0x1d81810, 1, 0, p_range_analysis),
    "optimize_precision": PassDescriptor("optimize_precision", 0x1d6c2f0, 1, 0, p_optimize_precision),
    "varying_precision": PassDescriptor("varying_precision", 0x1d8c100, 1, 0, p_varying_precision),
    "mix_fast_path": PassDescriptor("mix_fast_path", 0x1d69180, 1, 0, p_mix_fast_path),
    "normalize_before_llvm": PassDescriptor("normalize_before_llvm", 0x1c9c940, 1, 0, p_normalize_before_llvm),
    "spirv_addr_alloc": PassDescriptor("spirv_addr_alloc", 0x1d93790, 0, 0, p_spirv_addr_alloc),
    "gles_addr_alloc": PassDescriptor("gles_addr_alloc", 0x1c805d0, 0, 0, p_noop),
    "gles_addr_alloc_late": PassDescriptor("gles_addr_alloc_late", 0x1dce230, 0, 0, p_noop),
    "vectorizer": PassDescriptor("vectorizer", 0x1d8c780, 1, 0, p_vectorizer),
    "program_metadata_pass": PassDescriptor("program_metadata_pass", 0x1d81440, 0, 0, p_program_metadata_pass),
    "spirv_per_stage_caching": PassDescriptor("spirv_per_stage_caching", 0x1d942c0, 0, 0, p_noop),
    "coalesce_fifo_attributes": PassDescriptor("coalesce_fifo_attributes", 0x1dccd10, 1, 0, p_coalesce_fifo_attributes),
    "cmpbep_noperspective_interpolation": PassDescriptor("cmpbep_noperspective_interpolation", 0x1d93010, 1, 0, p_noperspective_interpolation),
    "transform_for_multiview": PassDescriptor("transform_for_multiview", 0x1d89220, 1, 0, p_noop),
    "geometry_static_vertex_count": PassDescriptor("geometry_static_vertex_count", 0x1d62490, 0, 0, p_noop),
    "remove_per_vertex_passthroughs": PassDescriptor("remove_per_vertex_passthroughs", 0x1d85990, 1, 0, p_noop),
    "fast_ld_tile": PassDescriptor("fast_ld_tile", 0x1dcdc10, 1, 0, p_noop),
    "remove_redundant_st_tile": PassDescriptor("remove_redundant_st_tile", 0x1d85a00, 1, 0, p_noop),
    "spirv_inline_blend_shader": PassDescriptor("spirv_inline_blend_shader", 0x1dd3240, 0, 0, p_noop),
    "late_coverage": PassDescriptor("late_coverage", 0x1dd3680, 1, 0, p_noop),
    "yuv_conversion": PassDescriptor("yuv_conversion", 0x1dd38d0, 1, 0, p_noop),
    "subsampled_image_tex_expand": PassDescriptor("subsampled_image_tex_expand", 0x1dcb9b0, 1, 0, p_noop),
    "texture_index_masking": PassDescriptor("texture_index_masking", 0x1dce6a0, 1, 0, p_texture_index_masking),
    "dynamic_offset_buffer_expand": PassDescriptor("dynamic_offset_buffer_expand", 0x1dd2d40, 1, 0, p_noop),
    "rewrite_position_fifo_outputs_for_sb": PassDescriptor("rewrite_position_fifo_outputs_for_sb", 0x1dcfda0, 0, 0, p_noop),
    "rewrite_for_structured_buffers": PassDescriptor("rewrite_for_structured_buffers", 0x1dcfdf0, 1, 0, p_noop),
    "workgroup2alloca": PassDescriptor("workgroup2alloca", 0x1d8daf0, 1, 0, p_noop),
    "coalesce_ray_tracing_builtin": PassDescriptor("coalesce_ray_tracing_builtin", 0x1dcdab0, 1, 0, p_noop),
    "specialize_ray_tracing": PassDescriptor("specialize_ray_tracing", 0x1dcfef0, 1, 0, p_noop),
    "fast_external_sampler_transform_variant": PassDescriptor("fast_external_sampler_transform_variant", 0x1c80710, 1, 0x2000, p_variant_stub(0x2000)),
    "rewrite_sampler_transform_variant": PassDescriptor("rewrite_sampler_transform_variant", 0x1d86000, 1, 0x40, p_variant_stub(0x40)),
    "no_index_buffer_variant": PassDescriptor("no_index_buffer_variant", 0x1d6a2d0, 1, 0x400, p_variant_stub(0x400)),
    "cmpbep_sampler_srgb_workaround": PassDescriptor("cmpbep_sampler_srgb_workaround", 0x1d860f0, 1, 0, p_noop),
}
assert len(PASS_REGISTRY) == 55


