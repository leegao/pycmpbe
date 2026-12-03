"""CMPBE LIR pass implementations organized by compiler stage."""
from mali_r54p3_cmpbe.passes.algebraic import (
    p_constant_fold_blocks,
    p_pre_expand_optimize,
    p_reassociate_nodes,
    p_simplify_nodes,
    p_split_vector_combine,
)
from mali_r54p3_cmpbe.passes.cfg_legalize import (
    p_legalize_cfg,
    p_optimize_basic_block_joins,
    p_optimize_basic_block_sequences,
    p_split_blocks,
)
from mali_r54p3_cmpbe.passes.cse_dce import (
    p_cse_nodes,
    p_remove_dead_code,
    p_remove_undefs,
)
from mali_r54p3_cmpbe.passes.ifconv_loops import (
    p_conditional_select,
    p_loop_unroll,
    p_range_analysis,
)
from mali_r54p3_cmpbe.passes.mem_ssa import (
    p_alloca2const,
    p_forward_tls_const,
    p_inline_functions,
    p_mem2reg,
    p_narrow_tl_wl,
    p_optimize_memcpy,
    p_shrink_phis,
    p_tls2alloca,
)
from mali_r54p3_cmpbe.passes.variants_meta import (
    p_mix_fast_path,
    p_noop,
    p_normalize_before_llvm,
    p_optimize_precision,
    p_program_metadata_pass,
    p_vectorizer,
    p_noperspective_interpolation,
    p_coalesce_fifo_attributes,
    p_spirv_addr_alloc,
    p_texture_index_masking,
    p_variant_stub,
    p_varying_precision,
)

__all__ = [
    "p_alloca2const", "p_conditional_select", "p_constant_fold_blocks",
    "p_cse_nodes", "p_forward_tls_const", "p_inline_functions",
    "p_legalize_cfg", "p_loop_unroll", "p_mem2reg", "p_mix_fast_path",
    "p_narrow_tl_wl", "p_noop", "p_normalize_before_llvm", "p_optimize_basic_block_joins",
    "p_optimize_basic_block_sequences", "p_optimize_memcpy",
    "p_optimize_precision", "p_pre_expand_optimize", "p_program_metadata_pass",
    "p_vectorizer",
    "p_noperspective_interpolation",
    "p_coalesce_fifo_attributes",
    "p_spirv_addr_alloc",
    "p_range_analysis", "p_reassociate_nodes", "p_remove_dead_code",
    "p_remove_undefs", "p_shrink_phis", "p_simplify_nodes",
    "p_split_blocks", "p_split_vector_combine", "p_texture_index_masking",
    "p_tls2alloca", "p_variant_stub", "p_varying_precision",
]
