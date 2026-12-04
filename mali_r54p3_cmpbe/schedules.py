"""Layer 2: All 4 Schedule Tables (SPIRV/GLES Early & Late) & Pipeline Runner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule
from mali_r54p3_cmpbe.registry import PASS_REGISTRY


Pred = Optional[Callable[[CompilerConfig], bool]]


@dataclass
class PassSnapshot:
    """Captured LIR state immediately after executing one pass in a schedule."""
    index: int
    pass_name: str
    occurrence: int
    dump: str
    num_bbs: int
    num_nodes: int
    changed: bool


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
    ("cmpbep_noperspective_interpolation", 0, lambda c: c.stage == "fragment"),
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


def _parse_stop_spec(stop_at: Optional[str]) -> tuple[Optional[str], int]:
    """Parse 'pass_name' or 'pass_name:N' into (pass_name, target_occurrence)."""
    if not stop_at:
        return None, 1
    if ":" in stop_at:
        name, occ = stop_at.rsplit(":", 1)
        if occ.isdigit():
            return name, int(occ)
    return stop_at, 1


def run_pass_table(
    mod: LIRModule,
    cfg: CompilerConfig,
    table: list[tuple[str, int, Pred]],
    *,
    stop_at: Optional[str] = None,
    start_after: Optional[str] = None,
    start_state: Optional[list[bool]] = None,
    enable_passes: Optional[set[str]] = None,
    disable_passes: Optional[set[str]] = None,
    trace: Optional[list[PassSnapshot]] = None,
    occurrence_counts: Optional[dict[str, int]] = None,
) -> tuple[LIRModule, bool]:
    """Run a pass schedule table with optional start-after, stop-at, pass filtering, and snapshot tracing.

    Returns (mod, stopped_early).
    """
    stop_name, stop_occ = _parse_stop_spec(stop_at)
    start_name, start_occ = _parse_stop_spec(start_after)
    if start_state is None:
        start_state = [start_name is None]
    en = enable_passes or set()
    dis = disable_passes or set()
    occ_map = occurrence_counts if occurrence_counts is not None else {}

    for pass_name, min_opt, pred in table:
        if pass_name in dis:
            continue
        if pass_name not in en:
            if cfg.optimization_level < min_opt:
                continue
            if pred is not None and not pred(cfg):
                continue
        occ = occ_map.get(pass_name, 0) + 1
        occ_map[pass_name] = occ
        if not start_state[0]:
            if pass_name == start_name and occ == start_occ:
                start_state[0] = True
            continue
        desc = PASS_REGISTRY[pass_name]
        changed = bool(desc.impl(mod, cfg))
        mod.passes_executed.append(pass_name)

        if trace is not None:
            entry_fn = mod.entry
            dump = entry_fn.canonical_dump() if entry_fn else ""
            num_bbs = len(entry_fn.blocks) if entry_fn else 0
            num_nodes = sum(len(b.nodes) for b in entry_fn.blocks) if entry_fn else 0
            trace.append(
                PassSnapshot(
                    index=len(mod.passes_executed),
                    pass_name=pass_name,
                    occurrence=occ,
                    dump=dump,
                    num_bbs=num_bbs,
                    num_nodes=num_nodes,
                    changed=changed,
                )
            )

        if stop_name is not None and pass_name == stop_name and occ == stop_occ:
            return mod, True
    return mod, False


def run_full_lir_pipeline(
    mod: LIRModule,
    cfg: CompilerConfig,
    *,
    stop_at: Optional[str] = None,
    start_after: Optional[str] = None,
    enable_passes: Optional[set[str]] = None,
    disable_passes: Optional[set[str]] = None,
    only_passes: Optional[list[str]] = None,
    trace: Optional[list[PassSnapshot]] = None,
) -> LIRModule:
    """Execute the complete early+late LIR pass pipeline (or a filtered subset)."""
    occ_map: dict[str, int] = {}
    start_state = [start_after is None]
    if only_passes is not None:
        custom_table: list[tuple[str, int, Pred]] = [(p, 0, None) for p in only_passes]
        run_pass_table(
            mod, cfg, custom_table,
            stop_at=stop_at,
            start_after=start_after,
            start_state=start_state,
            enable_passes=enable_passes,
            disable_passes=disable_passes,
            trace=trace,
            occurrence_counts=occ_map,
        )
        return mod

    early, late = (GLES_EARLY_TABLE, GLES_LATE_TABLE) if cfg.language == "gles" else (SPIRV_EARLY_TABLE, SPIRV_LATE_TABLE)
    _, stopped = run_pass_table(
        mod, cfg, early,
        stop_at=stop_at,
        start_after=start_after,
        start_state=start_state,
        enable_passes=enable_passes,
        disable_passes=disable_passes,
        trace=trace,
        occurrence_counts=occ_map,
    )
    if not stopped:
        run_pass_table(
            mod, cfg, late,
            stop_at=stop_at,
            start_after=start_after,
            start_state=start_state,
            enable_passes=enable_passes,
            disable_passes=disable_passes,
            trace=trace,
            occurrence_counts=occ_map,
        )
    return mod
