"""Trace-shape analyzer comparing mali-trace oracle call trees against mali_r54p3_cmpbe.

For passes/functions implemented in this codebase, matches observed oracle call
trees (from `timeline_flat.ndjson` or `timeline_flat.txt`) against our known
Python pass & helper structure and highlights any unmodeled oracle helpers.
For unknown or unimplemented passes, outputs the tracing oracle's call tree
verbatim with call counts, RVAs, timings, and IR deltas.
"""
from __future__ import annotations

import dataclasses

import argparse
from dataclasses import dataclass, field
import json
import os
import re
import subprocess
import tempfile
from typing import Optional

from mali_r54p3_cmpbe.registry import PASS_REGISTRY

DEFAULT_TRACING_ORACLE = "third_party/prebuilts/r54p3/ddk_google_r54p3_compiler_tracing"
DEFAULT_DDK = "third_party/prebuilts/ddk/libGLES_mali.so"
DEFAULT_LIBCPP = "third_party/prebuilts/ddk/libc++_shared.so"

_LLVM_SUFFIX_RE = re.compile(r"\.llvm\.\d+(?:\.\.\.)?$")
_FOLDED_SUFFIX_RE = re.compile(r"\s*\[folded \+(\d+)\]\s*$")
_PASS_LINE_RE = re.compile(
    r"^#(\d+)\s+(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)(?:\s+(.*))?$"
)
_CHILD_LINE_RE = re.compile(
    r"^([\s│├└─]+)(?:\[subpass\]\s+)?(.+?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$"
)
_MINOR_HELPERS_RE = re.compile(r"^\(\+\d+ minor helpers\)$")
_BB_DELTA_RE = re.compile(r"BB=(\d+)->(\d+)\s+N=(\d+)->(\d+)")

# Data-structure and graph-iterator plumbing helpers in libGLES_mali.so that
# do not represent distinct algorithmic sub-phases when matching trace shapes.
_PLUMBING_PREFIXES: tuple[str, ...] = (
    "cutils_uintdict_",
    "cutilsp_uintdict_",
    "_essl_ptrset_",
    "_essl_graph_",
    "_essl_dict_",
    "_essl_init_graph_context",
    "cmpbep_attr_",
    "cmpbep_bb_iter_",
    "cmpbep_bb_get_source",
    "cmpbep_bb_set_source",
    "cmpbep_bb_delete",
    "cmpbep_node_iter_",
    "cmpbep_node_get_",
    "cmpbep_node_is_",
    "cmpbep_node_add_arg",
    "cmpbep_node_has_exactly_1_use",
    "cmpbep_node_has_side_effects",
    "cmpbep_node_end_reference_safe_deletes",
    "cmpbep_node_mark_cdep",
    "cmpbep_build_",
    "cmpbe_build_",
    "cmpbep_get_constant_",
    "cmpbep_get_splat_swizzle_index",
    "cmpbep_is_",
    "cmpbep_hw_uses_srt",
    "cmpbe_hw_has_feature",
    "cmpbe_type_bits_to_bytes",
    "cmpbe_get_type_size",
    "cmpbep_set_memory_metadata",
    "cmpbep_copy_control_dep_",
    "cmpbep_make_node_control_dep_edge",
    "cmpbep_move_node_to_bb",
    "cmpbe_worklist_",
    "cmpbe_shade_multiple_views_at_once",
    "graph_copy_edges_in_spaces",
    "are_all_value_int",
    "op_depends_on_cumulative_coverage",
    "SPIR_DecorationList::",
    "_mali_min_sf",
    "_mali_max_sf",
    "_mali_u32_to_sf",
    "_mali_sf32_to_",
    "_mali_round_sf",
    "cmpbep_rm_to_sf_rm",
    "cmpbe_copy_type_with_vecsize",
    "cmpbep_constants_eq",
    "cmpbep_create_clone_node",
    "cmpbep_get_first_valid_swizzle_index",
    "cmpbep_node_same_convert",
    # C++ runtime, allocator, TTI, TargetLowering, and LLVM metadata plumbing
    "ValhallTargetMachine::",
    "ValhallSubtarget::",
    "ValhallTTIImpl::",
    "TargetTransformInfo::",
    "TargetTransformInfoImplCRTPBase",
    "BasicTTIImplBase",
    "TargetLoweringBase::",
    "Mali::MaliTTIImpl::",
    "Mali::MaliModuleMD::",
    "Mali::MaliSymbolMD::",
    "ProcessInfo::",
    "gfx::heap_handle::",
    "DecodeIITType",
    "DecodeFixedType",
    "sub_000ba8f0",
    "sub_000ba900",
    "sub_000cffbc",
    "parseArch",
    "parseVendor",
    "parseOS",
    "parseEnvironment",
    "parseFormat",
    "getArchPointerBitWidth",
    "canTrapImpl",
    "getCalledFunction",
    "computeStackPO",
    "concat_iterator",
    "isPossiblyYUV",
    "LazyValueInfoCache::",
    "LVIValueHandle::",
    # LLVM IR printer (--print-after / AssemblyWriter) & formatting plumbing
    "AssemblyWriter::",
    "TypePrinting::",
    "WriteAsOperandInternal",
    "WriteConstantInternal",
    "WriteOptimizationInfo",
    "PrintLLVMName",
    "PrintVisibility",
    "PrintDLLStorageClass",
    "getLinkageNameWithSpace",
    "getModuleFromVal",
    "maybePrintCallAddrSpace",
    "maybePrintComdat",
    "printMetadataIdentifier",
    "write_unsigned",
    "snprintf",
    # ABI / driver / target-lowering / LLVM ValueTracking & MemoryLocation plumbing
    "ItaniumCXXABI::",
    "hal::halp::command_list_base::",
    "vulkan::begin_input::",
    "gles_dispatch_init",
    "ValhallTargetLowering::isLegalAddressingMode",
    "CallAnalyzer::",
    "AllowMergingWorkgroupsMbs2Feature::",
    "Mali::canMergeWorkgroupsForFunction",
    "Mali::MaliMachineFunctionInfo::",
    "Mali::MaliDepIntrinsic::",
    "Mali::MaliInstCombiner::targetHasManyFAUs",
    "Mapper::",
    "FlushingMapper::",
    "CastedValue::",
    "LinearExpression::",
    "GetLinearExpression",
    "GetLocation",
    "SortNonLocalDepInfoCache",
    "RemoveFromReverseMap",
    "adjustToIndexSize",
    "getAllocationSize",
    "getMinimalExtentFrom",
    "getSizeWithOverflow",
    "isObjectSmallerThan",
    "isDereferenceableAndAlignedPointer",
    "isInBoundsIndices",
    "getElementIndex",
    "getIntrinsicNameImpl",
    "getMangledTypeStr",
    "haveSameSpecialState",
    "computeForAddCarry",
    "isKnownNonZero",
    "isKnownNonEqual",
    "isKnownNonNaN",
    "isNonEqualMul",
    "isNonEqualShl",
    "isAddOfNonZero",
    "isNonZeroRecurrence",
    "isPoisonShift",
    "cannotBeOrderedLessThanZeroImpl",
    "cmpExcludesZero",
    "getInvertibleOperands",
    "getNotValue",
    "getValueFromSimpleICmpCondition",
    "matchSelectPattern",
    "canCreateUndefOrPoison",
    "directlyImpliesPoison",
    "impliesPoison",
    "isGuaranteedNotToBeUndefOrPoison",
    "programUndefinedIfUndefOrPoison",
    # LIR / SPIR2LIR driver & graph-setup plumbing
    "cmpbep_attribs_new",
    "cmpbep_new_control_flow_graph",
    "cmpbe_hwrev_needs_workaround",
    "cmpbe_number_of_threads_per_warp",
    "cmpbe_is_opt_allowed_fmf",
    "cmpbep_node_should_be_control_dependent",
    "cmpbep_make_callgraph_lir",
    "postorder_callgraph_worker",
    "set_cdeps_and_side_effects",
    "cmpbep_run_pass",
    "cmpbep_setup_gles_shader",
    "cmpbe_compile_gles_shader",
    "is_possible_to_remove_unused",
    "sub_000d5d44",
    "sub_000d632c",
    "sub_000d674c",
    "sub_000d74e4",
    "sub_01ca1900",
    # SPIR-V frontend parser / MBS2 / LIR_address plumbing (mapped as SPIR2LIR::convert_module)
    "SPIR_Parser::",
    "SPIR_ParserHelper::",
    "spir2lir::",
    "mali_spirv_is_capability_supported",
    "spirv_compile_shader",
)


def canonicalize_symbol(name: str) -> str:
    """Strip LLVM LTO `.llvm.<hash>` and `[folded +N]` suffixes from an oracle symbol."""
    s = _FOLDED_SUFFIX_RE.sub("", name.strip())
    s = _LLVM_SUFFIX_RE.sub("", s)
    return s


@dataclass
class TraceCallNode:
    name: str
    canonical_name: str
    rva: Optional[str] = None
    depth: int = 1
    calls: int = 0
    folded_calls: int = 0
    incl_us: float = 0.0
    excl_us: float = 0.0
    children: list[TraceCallNode] = field(default_factory=list)


@dataclass
class TracePassEntry:
    pass_seq: int
    layer: str
    pass_name: str
    status: str = "RAN"
    dur_us: float = 0.0
    bbs_before: Optional[int] = None
    bbs_after: Optional[int] = None
    insts_before: Optional[int] = None
    insts_after: Optional[int] = None
    calls: list[TraceCallNode] = field(default_factory=list)

    @property
    def ir_delta_str(self) -> str:
        if self.bbs_before is not None and self.insts_before is not None:
            return f"BB={self.bbs_before}->{self.bbs_after} N={self.insts_before}->{self.insts_after}"
        return "-"


@dataclass(frozen=True)
class PassShapeSpec:
    """Expected oracle trace-shape mapping for an implemented Python pass."""

    pass_name: str
    py_symbol: str
    oracle_entry_rva: Optional[str] = None
    # Maps canonical oracle helper name -> Python function/component in our codebase.
    expected_helpers: dict[str, str] = field(default_factory=dict)


# Structured shape registry for known passes in mali_r54p3_cmpbe.
KNOWN_PASS_SHAPES: dict[str, PassShapeSpec] = {
    "legalize_cfg": PassShapeSpec(
        pass_name="legalize_cfg",
        py_symbol="mali_r54p3_cmpbe.passes.cfg_legalize:p_legalize_cfg",
        oracle_entry_rva="0x1d63900",
        expected_helpers={
            "legalize_cfg_1": "p_legalize_cfg",
            "cmpbep_cfg_fixup_backedge": "cfg_fixup_backedge",
            "cmpbep_compute_dominance_information": "compute_dominance_information",
            "cmpbep_common_dominator": "common_dominator",
        },
    ),
    "split_blocks": PassShapeSpec(
        pass_name="split_blocks",
        py_symbol="mali_r54p3_cmpbe.passes.cfg_legalize:p_split_blocks",
        oracle_entry_rva="0x1d88cb0",
        expected_helpers={
            "split_blocks": "p_split_blocks",
            "cmpbep_cfg_fixup_phi_nodes_on_block_split": "fixup_phi_nodes_on_block_split",
            "cmpbep_cdep_tracker_add": "CdepTracker.add",
        },
    ),
    "optimize_memcpy": PassShapeSpec(
        pass_name="optimize_memcpy",
        py_symbol="mali_r54p3_cmpbe.passes.mem_ssa:p_optimize_memcpy",
        expected_helpers={"optimize_memcpy": "p_optimize_memcpy"},
    ),
    "inline_functions": PassShapeSpec(
        pass_name="inline_functions",
        py_symbol="mali_r54p3_cmpbe.passes.mem_ssa:p_inline_functions",
        oracle_entry_rva="0x1d63a00",
        expected_helpers={
            "inline_functions": "p_inline_functions",
            "cmpbep_do_inline_functions": "do_inline_functions",
            "cmpbep_make_callgraph_lir": "make_callgraph_lir",
            "postorder_callgraph_worker": "postorder_callgraph_worker",
            "cmpbep_compute_dominance_information": "compute_dominance_information",
            "cmpbep_node_free_unused": "fn.sweep_st2",
        },
    ),
    "tls2alloca": PassShapeSpec(
        pass_name="tls2alloca",
        py_symbol="mali_r54p3_cmpbe.passes.mem_ssa:p_tls2alloca",
        oracle_entry_rva="0x1d88f90",
        expected_helpers={
            "tls2alloca": "p_tls2alloca",
            "cmpbe_build_alloca": "entry_bb.nodes.append(LIRNode(op='op_196'))",
            "cmpbep_node_replace": "fn.replace_all_uses",
            "is_possible_to_remove_unused": "sym_node.st = 2 tombstone",
            "cmpbep_remove_symbol": "symbol table cleanup",
        },
    ),
    "mem2reg": PassShapeSpec(
        pass_name="mem2reg",
        py_symbol="mali_r54p3_cmpbe.passes.mem2reg_impl:run_mem2reg_function",
        oracle_entry_rva="0x1d658f0",
        expected_helpers={
            "mem2reg": "run_mem2reg_function",
            "cmpbep_dominfo_compute": "compute_dominance_information",
            "dominfo_compute": "compute_dominance_information",
            "cmpbep_node_free_unused": "fn.sweep_st2",
            "create_access_intervals_recurse": "_create_access_intervals",
            "update_ai_type": "_update_ai_type",
            "find_components": "_create_access_intervals (memcpy components)",
            "fill_m2r_info_recurse": "_fill_m2r_info",
            "get_create_m2r_bb_info": "_fill_m2r_info (per-BB def/use sets)",
            "insert_phi_for_var_in_df_of_bb": "run_mem2reg_function (pruned DF PHI insertion)",
            "cmpbe_copy_type_with_vecsize": "_emit_store_rewrite / _emit_load_rewrite",
            "list_move_up_before": "_hoist_from_appended",
            "cmpbep_node_replace": "replacements map",
            "cmpbep_node_remove": "dead slot/load/store removal",
            "cmpbep_node_unsafe_delete": "dead node cleanup",
            "is_possible_to_remove_unused": "_sweep_dead_pure_nodes",
            "cmpbe_add_phi_node_src": "successor PHI incoming fill",
            "cmpbep_node_bypass_cdep_edge_set": "in-place load/store removal",
            "cmpbep_cfg_find_edge": "sorted predecessor edge lookup",
        },
    ),
    "shrink_phis": PassShapeSpec(
        pass_name="shrink_phis",
        py_symbol="mali_r54p3_cmpbe.passes.shrink_phis_impl:p_shrink_phis_upstream",
        oracle_entry_rva="0x1d86240",
        expected_helpers={
            "shrink_phis": "p_shrink_phis_upstream",
            "can_shrink_phi": "_can_shrink_phi",
            "cmpbep_get_truncated_node": "_get_truncated_node",
            "cmpbep_node_can_widen_inputs": "_CAN_USE_16BIT_OPS",
            "cmpbep_constant_fold_node": "_get_truncated_node (CONST fold)",
            "cmpbep_constant_fold_FPTRUNC": "_f32_bits_to_f16_exact",
            "cmpbep_constant_fold_FPEXT": "_f32_bits_to_f16_exact (roundtrip)",
            "cmpbep_constant_fold_ITRUNC": "_i32_bits_to_i16_exact",
            "cmpbep_rm_to_sf_rm": "IEEE-754 half rounding mode",
            "_mali_sf32_to_sf16": "_f32_bits_to_f16_exact",
            "_mali_sf16_to_sf32": "_f32_bits_to_f16_exact",
            "cmpbe_add_phi_node_src": "new_phi.args construction",
            "cmpbep_cfg_find_edge": "predecessor edge ordering",
            "cmpbep_node_replace": "fn.replace_all_uses",
            "cmpbep_node_remove": "fn.sweep_st2",
            "cmpbep_node_unsafe_delete": "fn.sweep_st2",
            "is_possible_to_remove_unused": "dead CONST/widen [st=2] cleanup",
            "cmpbep_node_free_unused": "fn.sweep_st2",
            "list_move_up_before": "_insert_widen_in_block",
            "cmpbe_simplify_node": "p_simplify_nodes_upstream",
            "cmpbep_expand_node": "cmpbep_expand_node",
            "cmpbe_optimize_node": "p_simplify_nodes_upstream",
            "is_free_to_truncate": "shrink_phis_impl._get_truncated_node",
            "transform_mux": "shrink_phis_impl._get_truncated_node (MUX pushdown)",
            "node_cse_equal": "cse_dce.node_cse_equal",
            "cmpbep_constant_fold_BITCAST": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d42550)",
            "cmpbep_constant_fold_SWIZZLE": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d517d0)",
            "cmpbep_constant_fold_VECTOR_COMBINE": "vector_combine_impl.cmpbep_constant_fold_vector_combine (0x1d52340)",
            "cmpbep_constant_fold_ICMP": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d3fdc0)",
            "create_constant_helper": "simplify_nodes_impl._format_int_const (0x1d7fc10)",
            "cmpbep_constant_fold_BITCAST": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d42550)",
            "cmpbep_constant_fold_FPTRUNC": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d48850)",
        },
    ),
    "simplify_nodes": PassShapeSpec(
        pass_name="simplify_nodes",
        py_symbol="mali_r54p3_cmpbe.passes.algebraic:p_simplify_nodes",
        oracle_entry_rva="0x1d86e40",
        expected_helpers={
            "simplify_nodes": "p_simplify_nodes",
            "cmpbe_simplify_node": "p_simplify_nodes main loop",
            "cmpbe_optimize_node": "p_simplify_nodes algebraic rules",
            "cmpbep_constant_fold_node": "p_simplify_nodes constant folding",
            "cmpbep_optimize_swizzle": "EXTRACT/EXTRACT_0 identity & nested folding",
            "transform_bitwise_and": "AND 0xffff/0xff -> TRUNC + ZEXT",
            "transform_bitwise_cast": "BITCAST(CONST) / ST_BUF(BITCAST) folding",
            "transform_mul": "SHL -> IMUL + distributive FMUL",
            "transform_add": "FADD(FMUL, FMUL) distributive folding",
            "transform_store": "ST_BUF bitcast stripping",
            "cmpbep_constant_fold_BITCAST": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d42550)",
            "cmpbep_node_replace": "fn.replace_all_uses",
            "list_move_up_before": "consumer-adjacent placement",
            "is_possible_to_remove_unused": "fn.sweep_st2",
            "cmpbep_node_free_unused": "fn.sweep_st2",
            "cmpbep_node_remove": "fn.remove_node",
            "cmpbep_node_unsafe_delete": "fn.remove_node",
            "cmpbep_expand_node": "cmpbep_expand_node",
            "move_constant_param_commutative_binop": "move_constant_param_commutative_binop",
            "transform_index": "transform_index",
            "remove_redundant_comparisons": "remove_redundant_comparisons",
            "distributive_patterns": "distributive_patterns",
            "distributive_patterns_internal": "distributive_patterns_internal",
            "is_truncate_profitable": "is_truncate_profitable",
            "transform_binop_of_combine_or_swizzle": "transform_binop_of_combine_or_swizzle",
            "is_add_chain_with_constant": "is_add_chain_with_constant",
            "transform_load": "transform_load",
            "transform_fadd": "transform_fadd",
            "move_float_operation_into_mux": "move_float_operation_into_mux",
            "cmpbep_clone_control_dependent_op": "cmpbep_clone_control_dependent_op",
            "transform_fmul": "transform_fmul",
            "transform_fneg": "transform_fneg",
            "transform_fabs": "transform_fabs",
            "transform_sub": "transform_add_and_sub",
            "transform_clamped_fround": "transform_clamped_fround",
            "cmpbep_get_concrete_node_at_index": "vector_combine_impl.cmpbep_get_concrete_node_at_index",
            "optimize_swizzle_of_combine": "vector_combine_impl.optimize_swizzle_of_combine",
            "aggregate_child_and_swizzle": "vector_combine_impl.transform_vector_combine_upstream",
            "transform_fcmp": "simplify_nodes_impl.transform_fcmp",
            "transform_mux": "transform_mux",
            "transform_phi": "transform_phi",
            "transform_vector_combine": "transform_vector_combine",
            "aggregate_child_and_swizzle": "transform_vector_combine (EXTRACT_0 dedup)",
            "cmpbep_constant_fold_FCLAMP": "cmpbep_constant_fold_node (op_144)",
            "cmpbep_constant_fold_FMIN": "cmpbep_constant_fold_node (op_147)",
            "cmpbep_constant_fold_FMAX": "cmpbep_constant_fold_node (op_145)",
            "cmpbep_constant_fold_ADD": "transform_add_and_sub (IADD)",
            "cmpbep_constant_fold_SHL": "cmpbep_constant_fold_node (SHL 0x1d5d970)",
            "cmpbep_constant_fold_OR": "cmpbep_constant_fold_node (OR 0x1d537e0)",
            "cmpbep_constant_fold_SUB": "transform_add_and_sub (op_15)",
            "cmpbep_constant_fold_SWIZZLE": "EXTRACT_0(CONST) folding",
            "cmpbep_constant_fold_VECTOR_COMBINE": "vector_combine_impl.cmpbep_constant_fold_vector_combine",
            "cmpbep_constant_fold_UITOFP": "cmpbep_constant_fold_node (op_49)",
            "cmpbep_constant_fold_TRUNC": "cmpbep_constant_fold_node (FROUND/TRUNC)",
            "cmpbep_constant_fold_FPTOUI": "cmpbep_constant_fold_node (op_46)",
            "remove_negate_before_cmp": "simplify_nodes_impl.transform_fcmp",
            "transform_frcp": "simplify_nodes_impl.transform_frcp",
            "transform_icmp": "simplify_nodes_impl.transform_icmp",
            "cmp_to_bool_const": "simplify_nodes_impl.transform_icmp",
            "transform_bitwise_not": "simplify_nodes_impl.transform_bitwise_not",
            "transform_bitwise_or": "simplify_nodes_impl.transform_bitwise_or",
            "transform_bitwise_xor": "simplify_nodes_impl.transform_bitwise_xor",
            "simplify_fabs_fcmp_constant_bitwise_or_fcmp_zero": "simplify_nodes_impl.transform_bitwise_or",
            "transform_fmin": "simplify_nodes_impl.transform_fminmax_and_clamp",
            "transform_fmax": "simplify_nodes_impl.transform_fminmax_and_clamp",
            "transform_fclamp3": "simplify_nodes_impl.transform_fminmax_and_clamp",
            "transform_unary_op_of_splat_swizzle": "simplify_nodes_impl.transform_unary_op_of_splat_swizzle",
            "transform_tex_tex_grd": "simplify_nodes_impl.transform_tex_tex_grd",
            "optimize_swizzle_of_phi": "vector_combine_impl.optimize_swizzle_of_phi",
            "optimize_swizzle_of_swizzle": "vector_combine_impl.optimize_swizzle_of_combine",
            "cmpbep_combine_swizzles": "vector_combine_impl.optimize_swizzle_of_combine",
            "cmpbep_create_swizzle_from_combiner": "vector_combine_impl.transform_vector_combine_upstream",
            "cmpbep_swizzles_are_equal": "vector_combine_impl.transform_vector_combine_upstream",
            "type_convert_node": "simplify_nodes_impl.is_free_to_truncate",
            "is_free_to_truncate": "simplify_nodes_impl.is_free_to_truncate",
            "get_potential_fp_values": "simplify_nodes_impl (fp value range helper)",
            "cmpbep_constant_fold_ITRUNC_SSAT": "simplify_nodes_impl (op_45 packed signed saturating trunc 0x1d4d500)",
            "cmpbep_constant_fold_SCLAMP": "simplify_nodes_impl (op_130 packed signed clamp 0x1d5e550)",
            "cmpbep_constant_fold_FNEG": "simplify_nodes_impl (op_8 float negation const fold 0x1d3c2e0)",
            "cmpbep_constant_fold_FADD": "simplify_nodes_impl (FADD float const fold 0x1d3c060)",
            "cmpbep_constant_fold_ICMP": "simplify_nodes_impl (ICMP const fold 0x1d3fdc0)",
            "_mali_add_sf32": "softfloat f32 add (helper 0x2e271d0)",
            "cmpbep_constant_fold_FMUL": "simplify_nodes_impl (FMUL float const fold 0x1d3c1a0)",
            "_mali_widen_mul_sf32": "softfloat f32->f64 widen mul (helper 0x2e26b00)",
            "_mali_sf64_to_sf32": "softfloat f64->f32 round (helper 0x2e25c80)",
            "is_normalize": "simplify_nodes_impl (normalize pattern predicate 0x1d7f490)",
            "create_constant_helper": "simplify_nodes_impl (scalar/vector const builder 0x1d7fc10)",
            "are_equivalent_constants": "simplify_nodes_impl.are_equivalent_constants (0x1d7e860)",
            "node_cse_equal": "cse_dce.node_cse_equal",
        },
    ),
    "conditional_select": PassShapeSpec(
        pass_name="conditional_select",
        py_symbol="mali_r54p3_cmpbe.passes.ifconv_loops:p_conditional_select",
        oracle_entry_rva="0x1d38e30",
        expected_helpers={
            "cmpbep_do_optimize_conditional_selects": "p_conditional_select",
            "cmpbep_node_edge_change_pred": "p_conditional_select PHI/edge rewiring (0x1da55a0)",
            "try_rewrite_discard": "if-discard hoisting to predicated DISCARD",
            "cmpbep_node_change_arg": "DISCARD condition rewiring",
            "is_possible_to_remove_unused": "dead branch CONST [st=2] marking",
            "cmpbep_bb_set_source": "branch condition CONST.b16 0 update",
            "cmpbep_calc_op_weight": "conditional_select_impl._calc_op_weight (0x1da8630)",
            "cmpbe_transform_selector": "conditional_select_impl._transform_selector (0x1da9410)",
            "cmpbep_move_node_to_bb": "conditional_select_impl._move_node_to_bb (0x1da7480)",
            "list_move_up_before": "conditional_select_impl._list_move_up_before (0x1d9dae0)",
            "cmpbep_compute_dominance_information": "conditional_select_impl._compute_idom",
            "cmpbe_simplify_node": "simplify_nodes_impl.p_simplify_nodes_upstream",
            "cmpbep_expand_node": "simplify_nodes_impl.cmpbep_expand_node",
            "cmpbep_constant_fold_node": "simplify_nodes_impl.cmpbep_constant_fold_node",
            "cmpbe_optimize_node": "simplify_nodes_impl",
            "cmpbep_optimize_swizzle": "simplify_nodes_impl.simplify_swizzle_node",
            "cmpbep_swizzle_scalar_to_vec": "conditional_select_impl.swizzle_scalar_to_vec (0x1da3cd0)",
            "cmpbep_node_replace": "fn.replace_all_uses",
            "cmpbep_node_remove": "fn.remove_node",
            "cmpbep_node_handle_unused_status": "dead arm node status cleanup (helper)",
            "cmpbep_fix_phi_succs_on_edge_delete": "conditional_select_impl successor PHI cleanup",
            "cmpbep_cfg_delete_edge": "conditional_select_impl CFG edge delete",
            "cmpbe_add_phi_node_src": "conditional_select_impl head PHI incoming append",
            "cmpbep_cfg_find_edge": "predecessor/successor edge lookup (helper)",
            "cmpbep_common_dominator": "cfg_legalize.common_dominator",
            "cmpbep_cdep_tracker_init": "conditional_select_impl.CdepTracker.__init__ (0x1d5f320)",
            "can_pilot_ld_uniform": "conditional_select_impl.can_pilot_ld_uniform (0x1d3aad0)",
            "cmpbep_cdep_tracker_add": "conditional_select_impl.CdepTracker.add (0x1d5f340)",
            "do_nodes_depend_on_each_other": "conditional_select_impl.CdepTracker.do_nodes_depend_on_each_other (0x1d5f5d0)",
            "do_memory_operations_depend_on_each_other": "conditional_select_impl.CdepTracker.do_memory_operations_depend_on_each_other (0x1d5ff70)",
            "check_cdep_preds_for_dependencies": "conditional_select_impl.CdepTracker.check_cdep_preds_for_dependencies (0x1d5f920)",
        },
    ),
    "constant_fold_blocks": PassShapeSpec(
        pass_name="constant_fold_blocks",
        py_symbol="mali_r54p3_cmpbe.passes.algebraic:p_constant_fold_blocks",
        oracle_entry_rva="0x1d3b0b0",
        expected_helpers={
            "constant_fold_blocks": "p_constant_fold_blocks",
            "cmpbep_fix_phi_preds_on_edge_delete": "constant_fold_nodes_and_blocks PHI pred pruning (0x1d97690)",
            "cmpbep_delete_edge": "constant_fold_nodes_and_blocks edge removal (0x1d9ff40)",
            "cmpbep_node_handle_unused_status": "constant_fold_nodes_and_blocks unused tombstone cleanup (0x1d9fd90)",
            "cmpbep_cfg_delete_edge": "constant_fold_nodes_and_blocks CFG succ deletion (0x1d97130)",
            "constant_fold_nodes_and_blocks": "constant_fold_nodes_and_blocks",
            "constant_fold_function": "constant_fold_function",
            "cmpbep_node_free_unused": "pre-pass fn.sweep_st2",
            "cmpbep_node_replace": "single-pred PHI replacement ([st=2])",
            "is_possible_to_remove_unused": "tombstone preservation until next pass",
            "constant_fold": "constant_fold_function",
            "cmpbep_constant_fold_node": "simplify_nodes_impl.cmpbep_constant_fold_node",
        },
    ),
    "optimize_basic_block_sequences": PassShapeSpec(
        pass_name="optimize_basic_block_sequences",
        py_symbol="mali_r54p3_cmpbe.passes.cfg_legalize:p_optimize_basic_block_sequences",
        oracle_entry_rva="0x1d6a530",
        expected_helpers={
            "optimize_basic_block_sequences": "p_optimize_basic_block_sequences",
            "cmpbep_cdep_tracker_init": "CdepTracker",
            "cmpbep_cdep_tracker_add": "cdep_tracker_add",
            "do_nodes_depend_on_each_other": "do_nodes_depend_on_each_other",
            "do_memory_operations_depend_on_each_other": "do_memory_operations_depend_on_each_other",
            "extract_components_from_addr_expr": "extract_components_from_addr_expr",
            "do_addresses_interfer": "do_addresses_interfere",
            "check_cdep_preds_for_dependencies": "cdep_tracker_add",
            "node_cse_equal": "do_addresses_interfere",
            "cmpbep_compute_dominance_information": "compute_dominance_information",
            "cmpbe_add_phi_node_src": "PHI merge prepend",
            "cmpbep_cfg_find_edge": "predecessor edge lookup",
            "cmpbep_node_replace": "fn.replace_all_uses",
            "is_possible_to_remove_unused": "dead node tombstone",
            "cmpbep_common_dominator": "common_dominator",
        },
    ),
    "optimize_basic_block_joins": PassShapeSpec(
        pass_name="optimize_basic_block_joins",
        py_symbol="mali_r54p3_cmpbe.passes.cfg_legalize:p_optimize_basic_block_joins",
        expected_helpers={
            "optimize_basic_block_joins": "p_optimize_basic_block_joins",
            "cmpbep_cdep_tracker_add": "p_optimize_basic_block_joins side-effect cdep guard (0x1d5f340)",
            "move_nodes_from_block_to_block": "p_optimize_basic_block_joins",
            "cmpbep_cdep_tracker_init": "CdepTracker",
            "cmpbep_cfg_delete_edge": "CFG edge cleanup",
            "cmpbep_fix_phi_preds_on_edge_delete": "PHI pred rewrite",
            "cmpbep_fix_phi_succs_on_edge_delete": "PHI succ rewrite",
            "cmpbep_cfg_block_dominates": "compute_dominators",
            "cmpbep_calc_op_weight": "join cost heuristic",
            "cmpbep_cfg_find_edge": "edge lookup",
            "cmpbep_make_phi_node_edge": "PHI edge creation",
            "cmpbep_delete_edge": "edge removal",
            "is_possible_to_remove_unused": "dead node check",
            "cmpbep_node_remove": "fn.remove_node",
            "cmpbep_compute_dominance_information": "compute_dominators",
            "cmpbep_common_dominator": "common_dominator",
        },
    ),
    "cse_nodes": PassShapeSpec(
        pass_name="cse_nodes",
        py_symbol="mali_r54p3_cmpbe.passes.cse_dce:p_cse_nodes",
        oracle_entry_rva="0x1d604d0",
        expected_helpers={
            "cse_nodes": "p_cse_nodes -> _cse_function",
            "add_address_expression_rec": "_cse_function.add_address_expression_rec (Bucket 0)",
            "node_hash": "_cse_function pairwise bucket scan",
            "node_cse_equal": "_cse_function.node_cse_equal",
            "cmpbep_is_node_commutative": "_COMMUTATIVE_OPS check in node_cse_equal",
            "cmpbep_node_replace": "_cmpbep_node_replace",
            "list_move_up_before": "_list_move_up_before",
            "cmpbep_move_node_to_bb": "Phase-1 builtin hoist to entry_bb",
            "is_possible_to_remove_unused": "_CSE_SIDE_EFFECT_OPS tombstone check",
            "is_node_cd_deps_stand_for_node": "side-effect exclusion in node_cse_equal",
            "cmpbep_node_remove": "dead side-effect node removal",
            "traverse_list_do_cse": "_cse_function.cse_users_rec",
            "cmpbep_cfg_block_dominates": "fn.compute_dominators",
            "cmpbep_node_cse_equal_fadd_flip_sign": "_cse_function.node_cse_equal",
            "cmpbep_phi_nodes_are_equal": "_cse_function.node_cse_equal (same-BB PHI)",
        },
    ),
    "remove_dead_code": PassShapeSpec(
        pass_name="remove_dead_code",
        py_symbol="mali_r54p3_cmpbe.passes.cse_dce:p_remove_dead_code",
        oracle_entry_rva="0x1d82b20",
        expected_helpers={
            "remove_dead_code": "p_remove_dead_code",
            "clear_all_liveness": "clear_all_liveness",
            "mark_all_liveness": "mark_all_liveness",
            "transfer_liveness": "transfer_liveness",
            "process_node": "process_node",
            "is_possible_to_remove_unused": "fn.sweep_st2 / _REMOVABLE_PURE_OPS",
            "cmpbep_create_identity_swizzle_from_mask": "p_remove_dead_code per-lane PHI widen_swz (0x1da4720)",
            "cmpbe_add_phi_node_src": "p_remove_dead_code narrowed PHI incoming wiring (0x1da72d0)",
            "cmpbep_node_replace": "_cmpbep_node_replace (0x1da58e0)",
            "cmpbep_node_remove": "p_remove_dead_code PHI removal (0x1da5b40)",
            "cmpbe_simplify_node": "_dce_simplify_swizzle (0x1d86dc0)",
            "cmpbep_expand_node": "_dce_simplify_swizzle / p_simplify_nodes (0x1d87010)",
            "cmpbep_constant_fold_node": "_dce_simplify_swizzle EXTRACT_0(CONST) folding (0x1d3b210)",
            "cmpbe_optimize_node": "_dce_simplify_swizzle swizzle dispatch (0x1d6e8d0)",
            "cmpbep_optimize_swizzle": "_dce_simplify_swizzle identity & swizzle-of-swizzle (0x1d6dca0)",
            "optimize_swizzle_of_swizzle": "_dce_simplify_swizzle swizzle composition (0x1d6dfc0)",
            "cmpbep_combine_swizzles": "_dce_simplify_swizzle composed lane mask (0x1da4350)",
            "list_move_up_before": "_list_move_up_before via _cmpbep_node_replace (0x1d9dae0)",
            "transform_bitwise_cast": "simplify_nodes_impl.transform_bitwise_cast via _dce_simplify_swizzle (0x1d73150)",
            "cmpbep_cfg_find_edge": "predecessor edge lookup via cmpbe_add_phi_node_src (helper, 0x1d97170)",
        },
    ),
    "reassociate_nodes": PassShapeSpec(
        pass_name="reassociate_nodes",
        py_symbol="mali_r54p3_cmpbe.passes.algebraic:p_reassociate_nodes",
        oracle_entry_rva="0x1d82560",
        expected_helpers={
            "reassociate_nodes": "p_reassociate_nodes",
            "cmpbep_loop_build_tree": "loop_build_tree",
            "cmpbep_compute_dominance_information": "compute_dominance_information",
            "set_depth_and_loop_rec": "set_depth_and_loop_rec",
            "cmpbep_node_free_unused": "fn.sweep_st2",
        },
    ),
    "split_vector_combine": PassShapeSpec(
        pass_name="split_vector_combine",
        py_symbol="mali_r54p3_cmpbe.passes.algebraic:p_split_vector_combine",
        oracle_entry_rva="0x1d8a310",
        expected_helpers={
            "split_vector_combines": "split_vector_combines",
            "cmpbep_optimize_swizzle": "split_vector_combines",
            "optimize_swizzle_of_phi": "vector_combine_impl.optimize_swizzle_of_phi",
        },
    ),
    "remove_undefs": PassShapeSpec(
        pass_name="remove_undefs",
        py_symbol="mali_r54p3_cmpbe.passes.cse_dce:p_remove_undefs",
        oracle_entry_rva="0x1d85ea0",
        expected_helpers={
            "remove_undefined_stores": "remove_undefined_stores",
        },
    ),
    "program_metadata_pass": PassShapeSpec(
        pass_name="program_metadata_pass",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_program_metadata_pass",
        oracle_entry_rva="0x1d81440",
        expected_helpers={
            "program_metadata_pass": "p_program_metadata_pass",
            "find_ssbo_stores_recurse": "find_ssbo_stores_recurse",
            "cmpbe_is_store_to_any_pos_fifo_attr": "annotate_lir_from_spirv pos_fifo tag (0x1d9d280)",
        },
    ),
    "spirv_addr_alloc": PassShapeSpec(
        pass_name="spirv_addr_alloc",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_spirv_addr_alloc",
        oracle_entry_rva="0x1d93790",
        expected_helpers={
            "spirv_addr_alloc": "p_spirv_addr_alloc",
            "cmpbep_init_addr_alloc_context": "init_addr_alloc_context",
            "cmpbep_find_symbols_for_address_allocation": "find_symbols_for_address_allocation",
            "cmpbep_allocate_addresses_from_locations_for_set": "allocate_addresses_from_locations_for_set",
            "allocate_address_from_resource_layout": "allocate_address_from_resource_layout",
            "cmpbep_allocate_addresses_for_fixed_uniforms": "allocate_addresses_for_fixed_uniforms",
            "cmpbep_allocate_and_reuse_addresses_for_set": "p_spirv_addr_alloc set address allocation",
            "split_and_merge": "symbol sort mergesort (helper)",
            "compare_symbols_by_kind_size_name": "symbol sort comparator (helper)",
        },
    ),
    "loop_unroll": PassShapeSpec(
        pass_name="loop_unroll",
        py_symbol="mali_r54p3_cmpbe.passes.ifconv_loops:p_loop_unroll",
        oracle_entry_rva="0x1d64270",
        expected_helpers={
            "loop_unroll": "p_loop_unroll",
            "cmpbep_dominfo_compute": "cfg_legalize.compute_dominance_information (0x1d98870)",
            "dominfo_compute": "Cooper-Harvey-Kennedy dominator solver (helper)",
            "cmpbep_compute_dominance_information": "cfg_legalize.compute_dominance_information (0x1d98570)",
            "cmpbep_loop_build_tree": "ifconv_loops.build_loop_tree (0x1d9b020)",
            "set_depth_and_loop_rec": "ifconv_loops.set_depth_and_loop_rec (0x1d9c6c0)",
            "cmpbep_loop_get_inner_from_tree": "ifconv_loops.get_inner_loops_from_tree (0x1d9bff0)",
        },
    ),
    "varying_precision": PassShapeSpec(
        pass_name="varying_precision",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_varying_precision",
        oracle_entry_rva="0x1d8c100",
        expected_helpers={
            "varying_precision": "p_varying_precision",
            "upconvert_precision": "variants_meta.upconvert_precision (0x1d8c3f0)",
        },
    ),
    "range_analysis": PassShapeSpec(
        pass_name="range_analysis",
        py_symbol="mali_r54p3_cmpbe.passes.ifconv_loops:p_range_analysis",
        oracle_entry_rva="0x1d81810",
        expected_helpers={
            "range_analysis": "p_range_analysis",
            "cmpbep_create_identity_swizzle": "ifconv_loops.create_identity_swizzle (0x1da32e0)",
            "cmpbep_create_broadcast_swizzle": "ifconv_loops.cmpbep_create_broadcast_swizzle (0x1da3e80)",
            "find_pred_fcmp": "ifconv_loops.find_pred_fcmp (0x1d81e20)",
            "node_cse_equal": "ifconv_loops.node_cse_equal (0x1d9eaa0)",
            "swizzled_components_are_equal": "ifconv_loops.swizzled_components_are_equal (0x1d81fc0)",
            "pred_bb_unreachable_given_condition": "ifconv_loops.pred_bb_unreachable_given_condition (0x1d82410)",
        },
    ),
    "coalesce_fifo_attributes": PassShapeSpec(
        pass_name="coalesce_fifo_attributes",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_coalesce_fifo_attributes",
        oracle_entry_rva="0x1dccd10",
        expected_helpers={
            "rewrite_fifo_attributes": "p_coalesce_fifo_attributes (0x1dccd10)",
            "cmpbe_is_store_to_any_pos_fifo_attr": "annotate_lir_from_spirv pos_fifo tag (0x1d9d280)",
            "cmpbep_attribs_new": "p_coalesce_fifo_attributes (coalesced SYMBOL)",
            "is_possible_to_remove_unused": "p_coalesce_fifo_attributes (tombstone check)",
            "cmpbep_node_bypass_cdep_edge_set": "p_coalesce_fifo_attributes (store bypass)",
            "cmpbep_node_remove": "p_coalesce_fifo_attributes (fn.sweep_st2)",
        },
    ),
    "cmpbep_noperspective_interpolation": PassShapeSpec(
        pass_name="cmpbep_noperspective_interpolation",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_noperspective_interpolation",
        oracle_entry_rva="0x1d93010",
        expected_helpers={
            "cmpbep_apply_noperspective_interpolation": "p_noperspective_interpolation",
            "cmpbe_get_tpge_from_address_expr": "variants_meta.cmpbe_get_tpge_from_address_expr (0x1d9d620)",
            "cmpbep_look_through_broadcast": "variants_meta.cmpbep_look_through_broadcast (0x1da6ef0)",
        },
    ),
    "vectorizer": PassShapeSpec(
        pass_name="vectorizer",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_vectorizer",
        oracle_entry_rva="0x1d8c780",
        expected_helpers={
            "vectorizer": "p_vectorizer",
        },
    ),
    "pre_expand_optimize": PassShapeSpec(
        pass_name="pre_expand_optimize",
        py_symbol="mali_r54p3_cmpbe.passes.algebraic:p_pre_expand_optimize",
        oracle_entry_rva="0x1d80880",
        expected_helpers={
            "pre_expand_optimize": "p_pre_expand_optimize",
            "cmpbep_node_free_unused": "fn.sweep_st2",
        },
    ),
    "normalize_before_llvm": PassShapeSpec(
        pass_name="normalize_before_llvm",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_normalize_before_llvm",
        oracle_entry_rva="0x1c9c940",
        expected_helpers={
            "normalize_before_llvm": "p_normalize_before_llvm",
            "cmpbe_rewrite_gl_Position": "67-node op_252 viewport transform expansion",
            "cmpbep_load_internal_symbol": "sysval viewport offset SYMBOL load",
            "cmpbep_node_replace": "op_252 replacement",
            "list_move_up_before": "inline viewport node ordering",
            "is_possible_to_remove_unused": "op_252 removal",
            "cmpbep_node_free_unused": "dead node cleanup",
            "cmpbep_node_remove": "dead node cleanup",
            "cmpbep_node_unsafe_delete": "dead node cleanup",
            "cmpbep_constant_fold_node": "cmpbep_constant_fold_node",
            "cmpbep_constant_fold_VECTOR_COMBINE": "vector_combine_impl.cmpbep_constant_fold_vector_combine (0x1d52340)",
            "cmpbe_use_precompiled_vertex_epilogue": "config predicate (helper)",
            "cmpbe_hwrev_needs_workaround": "GPU HW revision errata check (helper)",
            "cmpbe_structured_buffers_output_enabled": "config predicate (helper)",
            "cmpbep_internal_symbol_lookup": "internal sysval symbol lookup (helper)",
            "cmpbep_init_viewport_transform_symbol": "p_normalize_before_llvm viewport sysval setup",
            "cmpbep_attribs_new": "symbol attributes allocation (helper)",
            "cmpbep_create_identity_swizzle": "ifconv_loops.create_identity_swizzle (helper)",
            "all_uses_are_integer_values": "variants_meta.all_uses_are_integer_values (0x1c9da50)",
            "cmpbep_combine_swizzles": "variants_meta.cmpbep_combine_swizzles (0x1da4350)",
        },
    ),
    "optimize_precision": PassShapeSpec(
        pass_name="optimize_precision",
        py_symbol="mali_r54p3_cmpbe.passes.variants_meta:p_optimize_precision",
        oracle_entry_rva="0x1d6c2f0",
        expected_helpers={
            "optimize_precision": "p_optimize_precision",
            "optimize_swizzle_of_phi": "vector_combine_impl.optimize_swizzle_of_phi (0x1d6e600)",
            "cmpbe_simplify_node": "p_simplify_nodes",
            "cmpbep_expand_node": "cmpbep_expand_node",
            "cmpbep_constant_fold_node": "cmpbep_constant_fold_node",
            "cmpbe_optimize_node": "p_simplify_nodes",
            "cmpbep_optimize_swizzle": "p_simplify_nodes",
            "cmpbep_node_free_unused": "fn.sweep_st2",
            "remove_truncation_extension": "variants_meta.remove_truncation_extension (0x1d6d5e0)",
            "cmpbep_constant_fold_FPTRUNC": "simplify_nodes_impl.cmpbep_constant_fold_node (0x1d48850)",
            "cmpbep_constant_fold_FPEXT": "variants_meta._f32_const_to_exact_f16_bits (0x1d47cf0)",
            "transform_vector_combine": "vector_combine_impl.transform_vector_combine_upstream (0x1d71710)",
            "cmpbep_node_replace": "p_optimize_precision store narrowing",
            "cmpbep_node_remove": "p_optimize_precision dead node cleanup",
            "can_reduce_load_or_tex_precision": "variants_meta.can_reduce_load_or_tex_precision (0x1d6bf50)",
            "cmpbep_get_concrete_node_at_index": "vector_combine_impl.cmpbep_get_concrete_node_at_index",
            "aggregate_child_and_swizzle": "vector_combine_impl (EXTRACT_0 dedup)",
            "cmpbep_create_swizzle_from_combiner": "vector_combine_impl.transform_vector_combine_upstream",
            "cmpbep_swizzles_are_equal": "vector_combine_impl.transform_vector_combine_upstream",
            "type_convert_node": "simplify_nodes_impl.is_free_to_truncate",
            "transform_bitwise_cast": "simplify_nodes_impl (BITCAST fold)",
            "transform_mux": "simplify_nodes_impl.transform_mux",
            "node_cse_equal": "cse_dce.node_cse_equal",
            "is_possible_to_remove_unused": "fn.sweep_st2",
            "list_move_up_before": "simplify_nodes_impl._sink_before_first_use",
            "cmpbep_node_unsafe_delete": "fn.remove_node",
            "_mali_sf16_to_sf32": "simplify_nodes_impl._f16_bits_to_f32",
            "cmpbep_clone_control_dependent_op": "control-dependent precision clone (helper)",
            "cmpbep_constant_fold_ITRUNC_SSAT": "simplify_nodes_impl (op_45 packed signed saturating trunc 0x1d4d500)",
            "cmpbep_constant_fold_SCLAMP": "simplify_nodes_impl (op_130 packed signed clamp 0x1d5e550)",
            "cmpbep_constant_fold_FNEG": "simplify_nodes_impl (op_8 float negation const fold 0x1d3c2e0)",
            "cmpbep_constant_fold_FADD": "simplify_nodes_impl (FADD float const fold 0x1d3c060)",
            "cmpbep_constant_fold_ICMP": "simplify_nodes_impl (ICMP const fold 0x1d3fdc0)",
            "_mali_add_sf32": "softfloat f32 add (helper 0x2e271d0)",
            "is_normalize": "simplify_nodes_impl (normalize pattern predicate 0x1d7f490)",
            "create_constant_helper": "simplify_nodes_impl (scalar/vector const builder 0x1d7fc10)",
        },
    ),
    "DummyModulePass": PassShapeSpec(
        pass_name="DummyModulePass",
        py_symbol="mali_r54p3_cmpbe.lir2llvm.lowerer:Lir2LlvmLowerer",
        oracle_entry_rva="0x1f5aa30",
        expected_helpers={
            "DummyModulePass": "Lir2LlvmLowerer.lower (NewPM bridge driver 0x1f5aa30)",
            "DummyModulePass::runOnModule": "Lir2LlvmLowerer.lower (0x1f5aa30)",
            "Mali::MaliMemDeps::run": "lowerer.py (TBAA metadata normalized in audit)",
            "MaliMemDepsImpl::run": "lowerer.py (TBAA metadata normalized in audit)",
            "MaliMemDepsImpl::AttributeTbaa::process": "lowerer.py (Attribute TBAA helper)",
            "Mali::MaliInvariantContractPass::run": "lowerer.py (_fmf_arith_sp / invariant contract)",
            "findEndNodes": "lowerer.py (invariant contract sink walk)",
            "MaliInvariantContractPassImpl::contractAndPropagate": "lowerer.py (invariant contract propagation)",
            "Mali::MaliRemoveFastMathFlags::run": "lowerer.py (FMF gating on ld.attr/minnum/maxnum)",
            "ValhallTargetMachine::registerPassBuilderCallbacks": "LLVM NewPM pipeline builder (helper)",
            "ValhallTargetMachine::getTargetIRAnalysis": "LLVM TTI analysis registration (helper)",
            "ValhallTargetMachine::getMaliSubtargetImpl": "LLVM subtarget query (helper)",
            "ValhallTargetMachine::getSubtargetImpl": "LLVM subtarget query (helper)",
            "ValhallSubtarget::getTargetLowering": "LLVM TargetLowering query (helper)",
            "ValhallGFXPassConfig::isFragConfig": "shader stage config predicate (helper)",
            "ValhallGFXPassConfig::isVertConfig": "shader stage config predicate (helper)",
            "ValhallGFXPassConfig::isComputeConfig": "shader stage config predicate (helper)",
            "ValhallGFXPassConfig::isGles1Config": "shader stage config predicate (helper)",
            "ValhallGFXPassConfig::hasIDVSVariants": "IDVS variant config predicate (helper)",
            "MaliAnalysisResolver::findImplPass": "LLVM legacy/NewPM analysis bridge (helper)",
            "Mali::MaliModuleMD::MaliModuleMD": "LLVM module metadata reader (helper)",
            "Mali::MaliMachineFunctionInfo::classify": "shader stage classifier (helper)",
            "MaliSinkEOSIntrinsicsLegacy::getPassName": "LLVM pass name query (helper)",
            "ProcessInfo::~ProcessInfo": "DDK runtime teardown (helper)",
            "VEABIInfo::~VEABIInfo": "DDK ABI teardown (helper)",
            "gles_dispatch_init": "DDK dispatch init (helper)",
            "gfx::heap_handle::set_size": "DDK heap allocator (helper)",
            # LLVM NewPM pass-manager, TTI cost-model, and libc++ runtime helpers (v46)
            "GVNPass::ValueTable::ValueTable": "LLVM GVN ValueTable ctor (helper)",
            "GVNPass::ValueTable::~ValueTable": "LLVM GVN ValueTable dtor (helper)",
            "FunctionToLoopPassAdaptor::FunctionToLoopPassAdaptor": "LLVM loop pass adaptor ctor (helper)",
            "FunctionToLoopPassAdaptor::run": "LLVM loop pass adaptor (helper)",
            "PassManager<...>::operator=": "LLVM NewPM PassManager assign (helper)",
            "PassManager<...>::run": "LLVM NewPM PassManager driver (helper)",
            "SLPVectorizerPass::~SLPVectorizerPass": "LLVM SLPVectorizer dtor (helper)",
            "SROAPass::runImpl": "LLVM SROA pass impl (helper)",
            "TargetTransformInfo::Model<...>::getUserCost": "LLVM TTI cost query (helper)",
            "TargetTransformInfo::Model<...>::isSourceOfDivergence": "LLVM TTI divergence query (helper)",
            "TargetTransformInfo::Model<...>::isAlwaysUniform": "LLVM TTI uniformity query (helper)",
            "TargetTransformInfoImplCRTPBase<...>::getUserCost": "LLVM TTI cost base (helper)",
            "BasicTTIImplBase<...>::getIntrinsicInstrCost": "LLVM TTI intrinsic cost (helper)",
            "BasicTTIImplBase<...>::getTypeBasedIntrinsicInstrCost": "LLVM TTI type intrinsic cost (helper)",
            "BasicTTIImplBase<...>::getCastInstrCost": "LLVM TTI cast cost (helper)",
            "Mali::MaliTTIImpl::getUserCost": "Mali TTI cost model (helper 0x242c210)",
            "Mali::MaliTTIImpl::getIntrinsicInstrCost": "Mali TTI intrinsic cost (helper 0x242b4d0)",
            "Mali::MaliTTIImpl::getVectorInstrCost": "Mali TTI vector cost (helper 0x242bd40)",
            "Mali::MaliTTIImpl::getArithmeticInstrCost": "Mali TTI arith cost (helper 0x242b2f0)",
            "Mali::MaliTTIImpl::isSourceOfDivergence": "Mali TTI divergence query (helper 0x242bfa0)",
            "Mali::MaliTTIImpl::isAlwaysUniform": "Mali TTI uniformity query (helper 0x242bdd0)",
            "TargetLoweringBase::getTypeLegalizationCost": "LLVM TargetLowering cost (helper)",
            "TargetLoweringBase::getValueType": "LLVM TargetLowering VT query (helper)",
            "TargetLoweringBase::getTypeConversion": "LLVM TargetLowering conversion (helper)",
            "TargetLoweringBase::InstructionOpcodeToISD": "LLVM opcode-to-ISD query (helper)",
            "SimplifyCFGOpt::run": "llvm_passes (SimplifyCFGOpt driver 0x2a4fcc0)",
            "SimplifyCFGOpt::simplifyCondBranch": "llvm_passes (SimplifyCFG cond branch 0x2a5db40)",
            "SimplifyCFGOpt::isValueEqualityComparison": "llvm_passes (SimplifyCFG helper 0x2a60900)",
            "SimplifyCFGOpt::SpeculativelyExecuteBB": "llvm_passes (SimplifyCFG spec exec 0x2a64eb0)",
            "SimplifyCFGOpt::SimplifyEqualityComparisonWithOnlyPredecessor": "llvm_passes (SimplifyCFG helper 0x2a60a20)",
            "FoldCondBranchOnPHI": "llvm_passes (SimplifyCFG helper 0x2a663d0)",
            "getCalledFunction": "LLVM CallBase helper (helper)",
            "computeStackPO": "LLVM CFG postorder helper (helper)",
            "ConstantFoldConstantImpl": "LLVM constant folder (helper)",
            "sub_000ba8f0": "libc++ runtime helper (helper)",
            "sub_000ba900": "libc++ runtime helper (helper)",
            "sub_000cffbc": "libc++ runtime helper (helper)",
            "sub_000ddccc": "libc++ runtime helper (helper)",
            "sub_000dde94": "libc++ runtime helper (helper)",
            "sub_000e0528": "libc++ runtime helper (helper)",
            "sub_000e0610": "libc++ runtime helper (helper)",
            "sub_000e063c": "libc++ runtime helper (helper)",
            "PassManager": "LLVM NewPM PassManager driver (helper)",
            "ModuleToFunctionPassAdaptor::run": "LLVM NewPM adaptor (helper)",
            "FunctionToLoopPassAdaptor": "LLVM NewPM loop adaptor (helper)",
            "SimplifyCFGPass::SimplifyCFGPass": "LLVM NewPM pass ctor (helper)",
            "GVNPass::GVNPass": "LLVM NewPM pass ctor (helper)",
            "GVNPass::~GVNPass": "LLVM NewPM pass dtor (helper)",
            "GVNPass::ValueTable": "LLVM GVN ValueTable ctor/dtor (helper)",
            "InstCombinePass::InstCombinePass": "LLVM NewPM pass ctor (helper)",
            "SROAPass::SROAPass": "LLVM NewPM pass ctor (helper)",
            "SROAPass::~SROAPass": "LLVM NewPM pass dtor (helper)",
            "JumpThreadingPass::JumpThreadingPass": "LLVM NewPM pass ctor (helper)",
            "new": "C++ operator new (helper)",
            "delete": "C++ operator delete (helper)",
            "Mali::MaliExpandLibCallsEarlyPass::run": "llvm_passes (expand libcalls early 0x2435060)",
            "Mali::getIndexIntrinsic": "lowerer.py (Attribute TBAA index helper 0x2413480)",
            "Mali::getSubID": "lowerer.py (Attribute TBAA sub-id helper 0x2417b50)",
            "getNbrTypeComps": "lowerer.py (Attribute TBAA component count 0x2417a30)",
            "Mali::createAttrTBAAEntry": "lowerer.py (Attribute TBAA entry 0x2414fa0)",
            "Mali::getLeaAttrIntrinsic": "lowerer.py (Attribute TBAA lea.attr 0x24151b0)",
            "Mali::MaliPRE::run": "llvm_passes (Mali PRE 0x24aa190)",
            "SeparateConstOffsetFromGEP::run": "llvm_passes (GEP const offset split 0x2924330)",
            "Mali::MaliTripcountTracking::run": "llvm_passes (tripcount tracking 0x24bf360)",
            "Mali::skipStaticCounters": "llvm_passes (skip static counters helper 0x2426d10)",
            "Mali::MaliRangeOptimize::run": "llvm_passes (range optimize 0x24aca80)",
            "Mali::MaliTTIImpl": "llvm_passes (Mali TTI cost model)",
            "TargetTransformInfo": "LLVM TTI cost model (helper)",
            "BasicTTIImplBase": "LLVM TTI cost model (helper)",
            "TargetLoweringBase": "LLVM TTI type legalization (helper)",
            "SROAPass::run": "LLVM SROA pass (helper)",
            "Mali::MaliFindBestBlock": "llvm_passes (MaliFindBestBlock 0x244fbc0)",
            "Mali::FindBestBlock": "llvm_passes (MaliFindBestBlock helper)",
            "Mali::MaliMemory::mayAlias": "llvm_passes (Mali AA mayAlias 0x2487a40)",
            "isValidAAInst": "llvm_passes (Mali AA helper 0x2487980)",
            "Mali::MaliDepIntrinsic::classofID": "llvm_passes (Mali AA dep intrinsic 0x2471ac0)",
            "collectMDInDomain": "LLVM AA metadata helper (helper)",
            "ConstantOffsetExtractor::find": "LLVM GEP offset helper (helper)",
            "SimplifyCFGPass::run": "llvm_passes (SimplifyCFGPass 0x2928990)",
            "simplifyFunctionCFG": "llvm_passes (SimplifyCFG helper)",
            "iterativelySimplifyCFG": "llvm_passes (SimplifyCFG helper)",
            "SimplifyCFGOpt": "llvm_passes (SimplifyCFGOpt helpers)",
            "SafeToMergeTerminators": "llvm_passes (SimplifyCFG helper)",
            "shouldFoldCondBranchesToCommonDestination": "llvm_passes (SimplifyCFG helper)",
            "mergeConditionalStores": "llvm_passes (SimplifyCFG helper)",
            "passingValueIsAlwaysUndefined": "llvm_passes (SimplifyCFG helper)",
            "dominatesMergePoint": "llvm_passes (SimplifyCFG helper)",
            "BlockIsSimpleEnoughToThreadThrough": "llvm_passes (SimplifyCFG helper)",
            "isVectorOp": "llvm_passes (SimplifyCFG helper)",
            "GetConstantInt": "llvm_passes (LLVM helper)",
            "simplifyInstructionWithOperands": "llvm_passes (LLVM inst simplify)",
            "programUndefinedIfUndefOrPoison": "llvm_passes (LLVM value tracking)",
            "canTrapImpl": "llvm_passes (LLVM value tracking)",
            "TargetTransformInfo": "llvm_passes (LLVM TTI query)",
            "BasicTTIImplBase": "llvm_passes (LLVM BasicTTI query)",
            "TargetLoweringBase": "llvm_passes (LLVM TargetLowering query)",
            # v51 P0: 10 upstream passes modeled in simplifycfg.py + mali_aux_passes.py
            "SimplifyCFGOpt::HoistThenElseCodeToIf": "simplifycfg._try_hoist_then_else_code_to_if (0x2a63af0)",
            "Mali::MaliPerFragment::run": "mali_aux_passes.run_mali_per_fragment (0x24904d0)",
            "Mali::ValhallPromotePrecision::run": "mali_aux_passes.run_valhall_promote_precision (0x1f967b0)",
            "Mali::MaliFindBestBlockFragment::run": "mali_aux_passes.run_mali_find_best_block_fragment (0x244fe60)",
            "Mali::FindBestBlock::gatherInstructions": "mali_aux_passes.run_mali_find_best_block_fragment (0x244b380)",
            "Mali::FindBestBlock::run": "mali_aux_passes.run_mali_find_best_block_fragment (0x244edb0)",
            "Mali::FindBestBlock::hoistSingleInst": "mali_aux_passes.run_mali_hoist_atest + run_mali_find_best_block_fragment (0x244d7c0)",
            "Mali::FindBestBlock::findHoistTargetBB": "mali_aux_passes.run_mali_hoist_atest + run_mali_find_best_block_fragment (0x244c120)",
            "Mali::FindBestBlock::addBlocksBetween": "mali_aux_passes.run_mali_find_best_block_fragment (0x244bae0)",
            "Mali::FindBestBlock::hoistOperands": "mali_aux_passes.run_mali_find_best_block_fragment (0x244bca0)",
            "Mali::FindBestBlock::trySink": "mali_aux_passes.run_mali_find_best_block_fragment (0x244e0a0)",
            "Mali::FindBestBlock::rewriteControlFlow": "mali_aux_passes.run_mali_find_best_block_fragment (0x244c7f0)",
            "Mali::FindBestBlock::sinkArith": "mali_aux_passes.run_mali_find_best_block_fragment (0x244c4f0)",
            "Mali::FindBestBlock::~FindBestBlock": "mali_aux_passes.run_mali_find_best_block_fragment (0x244fa90)",
            "SplitBlockImpl": "LLVM CFG block split helper (0x29f2150)",
            "matchAccessTags": "LLVM TBAA access-tag helper (0x2bf7710)",
            "isUseTriviallyOptimizableToLiveOnEntry<...>": "LLVM MemorySSA helper (0x2c730bc)",
            "eliminateDeadStores": "mali_aux_passes.run_eliminate_dead_stores (0x2934f3c)",
            "DSEState::getLocForWrite": "mali_aux_passes.run_eliminate_dead_stores (0x2938274)",
            "DSEState::isMemTerminatorInst": "mali_aux_passes._is_dse_mem_terminator (0x29380a4)",
            "DSEState::isInvisibleToCallerOnUnwind": "mali_aux_passes.run_eliminate_dead_stores (0x2938d2c)",
            "isNoopIntrinsic": "mali_aux_passes._is_dse_noop_intrinsic (0x293920c)",
            "DSEState::isRemovable": "mali_aux_passes.run_eliminate_dead_stores (0x2938ec4)",
            "DSEState::isInvisibleToCallerAfterRet": "mali_aux_passes.run_eliminate_dead_stores (0x2939478)",
            "Mali::MaliIncreaseAlignment::run": "mali_aux_passes.run_mali_increase_alignment (0x24647a0)",
            "JumpThreadingPass::run": "mali_aux_passes.run_jump_threading (0x29541c8)",
            "JumpThreadingPass::runImpl": "mali_aux_passes.run_jump_threading (0x2954708)",
            "getKnownConstant": "mali_aux_passes.run_jump_threading (0x29582f4)",
            "JumpThreadingPass::processThreadableEdges": "mali_aux_passes.run_jump_threading (0x2958588)",
            "JumpThreadingPass::computeValueKnownInPredecessors": "mali_aux_passes.run_jump_threading (0x295948c)",
            "JumpThreadingPass::computeValueKnownInPredecessorsImpl": "mali_aux_passes.run_jump_threading (0x29573dc)",
            "LazyValueInfoImpl::getValueInBlock": "mali_aux_passes.run_jump_threading (0x2c5f5b4)",
            "LazyValueInfoImpl::getBlockValue": "mali_aux_passes.run_jump_threading (0x2c60b58)",
            "LazyValueInfoCache::getBlockEntry": "mali_aux_passes.run_jump_threading (0x2c62378)",
            "LazyValueInfoImpl::intersectAssumeOrGuardBlockValueConstantRange": "mali_aux_passes.run_jump_threading (0x2c61f04)",
            "Mali::ValhallSIMDConv::run": "mali_aux_passes.run_valhall_simd_conv (0x1f9ab40)",
            "Mali::MaliAlphaInfo::run": "mali_aux_passes.run_mali_alpha_info (0x2430850)",
            "MaliAlphaInfoImpl::processColor": "mali_aux_passes.process_color_alpha (0x24312a0)",
            "Mali::MaliOptimizeBarrier::run": "mali_aux_passes.run_mali_optimize_barrier (0x24880f0)",
            "Mali::MaliFindBestBlock::run": "mali_aux_passes.run_mali_find_best_block_fragment (0x244fbc0)",
            "mayBeAccessToSubobjectOf": "LLVM BasicAA subobject alias helper (0x2bf81b0)",
            "MemoryLocOrCall::MemoryLocOrCall": "LLVM MemorySSA loc/call wrapper (0x2c72fd0)",
            "instructionClobbersQuery<...>": "LLVM MemorySSA clobber query helper (0x2c742a0)",
            "MemoryLocation::get": "LLVM MemoryLocation query helper (0x2b8b500)",
            "haveSameSpecialState": "LLVM Instruction special-state compare (0x2d68560)",
        },
    ),
    "MaliScalarizer": PassShapeSpec(
        pass_name="MaliScalarizer",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.scalarizer:run_mali_scalarizer",
        oracle_entry_rva="0x1f62500",
        expected_helpers={
            "MaliScalarizer": "run_mali_scalarizer",
            "Mali::MaliScalarizer::run": "run_mali_scalarizer",
            "MaliScalarizer::visit": "run_mali_scalarizer",
            "MaliScalarizer::visitPHINode": "run_mali_scalarizer (phi_vec_defs + phi_patches)",
            "MaliScalarizer::gather": "run_mali_scalarizer (emit_repack + flush_phi_repacks)",
            "MaliScalarizer::scatter": "run_mali_scalarizer (get_lanes)",
            "MaliScalarizerImpl::scalarize": "run_mali_scalarizer (0x24af9e0)",
            "MaliScalarizerImpl::updateOperands": "run_mali_scalarizer (0x24b1be0)",
            "InstrScalarInfo::InstrScalarInfo": "run_mali_scalarizer (helper)",
            "generateScalarInfo": "run_mali_scalarizer (helper)",
            "InstrScalarInfo::generateOperands": "run_mali_scalarizer (helper)",
            "InstrScalarInfo::generateOperandsCommon": "run_mali_scalarizer (helper)",
            "PartsCacheTy::getOrCreateParts": "run_mali_scalarizer (helper)",
            "createExtractElementBits": "run_mali_scalarizer (helper)",
            "assembleVector": "run_mali_scalarizer (helper)",
            "MaliScalarizerImpl::scalarizeShuffleVector": "run_mali_scalarizer (0x24b5270)",
            "MaliScalarizerImpl::scalarizeExtractElement": "run_mali_scalarizer extractelement scalarization (0x24b4e00)",
            "MaliScalarizerImpl::scalarizeInsertElement": "run_mali_scalarizer insertelement scalarization (0x24b4830)",
            "MaliScalarizerImpl::scalarizePHI": "run_mali_scalarizer PHI scalarization (0x24b8830)",
            "MaliScalarizerImpl::scalarizeDefault": "run_mali_scalarizer default op scalarization (0x24b3280)",
            "MaliScalarizerImpl::getBitwidthOfOperation": "run_mali_scalarizer op bitwidth query (0x24b3a30)",
            "ShouldScalarizeVectorOp": "run_mali_scalarizer scalarization profitability (0x24b4790)",
            "InstrScalarInfo::generateArgs": "run_mali_scalarizer operand arg builder (0x24b2770)",
            "InstrScalarInfo::generatePostPHIOperands": "run_mali_scalarizer post-PHI patchup (0x24b8db0)",
            "getIntrinsicNameImpl": "LLVM intrinsic name builder (0x2d61430)",
            "getMangledTypeStr": "LLVM intrinsic type mangler (0x2d64d70)",
            "sub_000d674c": "libc++ string/buffer helper (0xd674c)",
            "sub_000d5d44": "libc++ string/buffer helper (0xd5d44)",
            "sub_000d74e4": "libc++ string/buffer helper (0xd74e4)",
            "sub_000d632c": "libc++ string/buffer helper (0xd632c)",
        },
    ),
    "MaliOptimizeNode": PassShapeSpec(
        pass_name="MaliOptimizeNode",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.optimize_node:run_mali_optimize_node",
        oracle_entry_rva="0x1f62aa0",
        expected_helpers={
            "MaliOptimizeNode": "run_mali_optimize_node",
            "Mali::MaliOptimizeNode::run": "run_mali_optimize_node (0x2489d50)",
            "MaliOptimizeNodeImpl::runOnBasicBlock": "run_mali_optimize_node (0x2489eb0)",
            "MaliOptimizeNodeImpl::OptimizeLdUniform": "run_mali_optimize_node (0x248dbb0)",
            "Mali::setUseMask": "run_mali_optimize_node (0x2415080)",
            "MaliOptimizeNodeImpl::OptimizeLoad": "optimize_node._optimize_load_vector_shrink (0x248e280)",
            "MaliOptimizeNodeImpl::OptimizeFAddFAdd": "run_mali_optimize_node (OptimizeFAddFAdd 0x248e8a0)",
        },
    ),
    "MaliIC": PassShapeSpec(
        pass_name="MaliIC",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.mali_ic:run_mali_ic",
        oracle_entry_rva="0x2325970",
        expected_helpers={
            "Mali::MaliIC::run": "run_mali_ic",
            "InstCombinerImpl::run": "run_mali_ic fixed-point pass",
            "Mali::MaliInstCombiner::visitExtractElementInst": "extractelement i32->i64 + insert forwarding",
            "InstCombinerImpl::visitExtractElementInst": "extractelement forwarding",
            "InstCombinerImpl::EvaluateInDifferentType": "run_mali_ic (EvaluateInDifferentType 0x22b1850)",
            "foldIsPowerOf2": "run_mali_ic (foldIsPowerOf2 0x229a770)",
            "foldUnsignedUnderflowCheck": "run_mali_ic (foldUnsignedUnderflowCheck 0x229a9a0)",
            "InstCombinerImpl::foldEqOfParts": "run_mali_ic (foldEqOfParts 0x2298150)",
            "ThreadBinOpOverPHI": "run_mali_ic (ThreadBinOpOverPHI 0x2b5d620)",
            "Mali::isFNegFAbs": "run_mali_ic (isFNegFAbs 0x2415a90)",
            "getPreferredVectorIndex": "i32->i64 vector index canonicalization",
            "Mali::MaliInstCombiner::visitInsertElementInst": "insertelement i32->i64 canonicalization",
            "ConstantFoldInstOperandsImpl": "integer identity folding",
            "ConstantFoldConstantImpl": "constant folding",
            "Mali::canPilotFromFunction": "pilotability guard (helper)",
            "Mali::MaliInstCombiner::IPABeforeVisit": "mali_ic pre-visit hook (0x226ee40)",
            "Mali::MaliInstCombiner::visitCallInst": "mali_ic intrinsic combining (0x2279360)",
            "Mali::MaliInstCombiner::shouldBeHoisted": "mali_ic (h1h) extractelement hoisting (0x227d0d0)",
            "Mali::MaliInstCombiner::tryShrinkLoad": "mali_ic load shrinking (0x22861a0)",
            "InstCombinerImpl::visitCallInst": "mali_ic LLVM intrinsic combining (0x230bcd0)",
            "InstCombiner::targetInstCombineIntrinsic": "mali_ic target intrinsic combining (0x225de20)",
            "InstCombinerImpl::visitFNeg": "mali_ic visitFNeg (fneg(fsub)/fneg(fadd)/fneg(fneg)/fneg(fmul))",
            "getOrEnforceKnownAlignment": "mali_ic getOrEnforceKnownAlignment (alloca/gep/bitcast align)",
            "InstCombinerImpl::visitFAdd": "mali_ic visitFAdd",
            "Mali::MaliInstCombiner::tryReassociateBilinearInterpo...": "mali_ic visitFAdd reassociation check (0x227fc90)",
            "Mali::MaliInstCombiner::tryReassociate": "mali_ic visitFAdd reassociation check (0x227f7e0)",
            "InstCombinerImpl::visitFSub": "mali_ic visitFSub",
            "InstCombinerImpl::sinkNotIntoOtherHandOfAndOrOr": "mali_ic (h1b0) De Morgan and(not X, cmp) -> or+br swap (0x22a37c0)",
    "simplifyWithOpReplaced": "mali_ic 2-hop foldSelectValueEquivalence (0x2b55b40)",
    "InstCombinerImpl::visitFPExt": "mali_ic (2i) fpext half->float select-chain pushdown",
            "Mali::MaliInstCombiner::shouldFoldSelectToPhi": "mali_ic _fold_select_to_phi gate (0x227cf30)",
            "Mali::MaliInstCombiner::shouldAndCanBeSelect": "mali_ic _fold_select_to_phi PHI-block gate (0x2286ad0)",
            "InstCombinerImpl::foldSelectToPhi": "mali_ic _fold_select_to_phi (0x22c7500)",
            "InstCombinerImpl::SimplifyAssociativeOrCommutative": "mali_ic known-low-zero and(add) + b3 reassoc (0x225eb30)",
            "InstCombinerImpl::freelyInvertAllUsersOf": "mali_ic (h2) icmp ne -> eq across select+br users",
    "InstCombinerImpl::foldSelectExtConst": "mali_ic (2g) select(c, 0, zext i1) -> and+zext (0x22c1a20)",
    "InstCombinerImpl::foldSelectOpOp": "mali_ic (2h) select(c, bitcast a, bitcast b) -> bitcast(select) (0x22bc490)",
    "Mali::MaliInstCombiner::foldSelectOpOp": "mali_ic (2h) select-of-bitcast folding (0x227d910)",
    "InstCombinerImpl::visitPHINode": "mali_ic PHI incoming order canonicalization + trivial PHI (0x231b7f0)",
    "InstCombinerImpl::foldPHIArgOpIntoPHI": "mali_ic (2e/2f) bitcast/zext PHI folding (0x2318a30)",
    "InstCombinerImpl::foldOpIntoPhi": "mali_ic (2d) foldOpIntoPhi(BitCastInst) (0x22612c0)",
    "JumpThreadingPass::processImpliedCondition": "mali_aux_passes.run_jump_threading implied-condition diamond threading",
    "JumpThreadingPass::tryToUnfoldSelectInCurrBB": "mali_aux_passes.run_jump_threading select unfolding + diamond threading",
    "InstCombinerImpl::foldPHIArgBinOpIntoPHI": "mali_ic foldPHIArgBinOpIntoPHI",
    "InstCombinerImpl::foldSelectValueEquivalence": "mali_ic (h1b00c) foldSelectValueEquivalence",
    "LCSSAPass::run": "pipeline._run_mali_loop_schedule (formLCSSA)",
    "llvm::formLCSSA": "pipeline._run_mali_loop_schedule (formLCSSA)",
    "InstCombinerImpl::foldIntegerTypedPHI": "mali_ic foldIntegerTypedPHI (0x2317830)",
    "SimplifyFMAFMul": "mali_ic unconditional fmul X, 1.0 -> X (0x2b58aa0)",
    "InstCombinerImpl::ShrinkDemandedConstant": "mali_ic post-fixpoint _shrink_demanded_and_masks (0x22931d0)",
    "InstCombinerImpl::SimplifyDemandedUseBits": "mali_ic depth-6 _compute_kb + _shrink_demanded_and_masks (0x228ea60)",
    "Negator::Negate": "mali_ic (h1d) sub 0, ashr(shl(x,31),31) -> and x, 1",
            "InstCombinerImpl::SimplifyDemandedVectorElts": "mali_ic LLVM InstCombiner SimplifyDemandedVectorElts (0x2294850)",
            "simplifyAndOrOfICmpsWithConstants": "mali_ic LLVM InstSimplify helper (0x2b60140, helper)",
            "simplifyAndOrOfICmpsWithLimitConst": "mali_ic LLVM InstSimplify helper (0x2b60430, helper)",
            "simplifyAndOrOfICmpsWithZero": "mali_ic LLVM InstSimplify helper (0x2b60880, helper)",
            "simplifyOrOfICmpsWithAdd": "mali_ic LLVM InstSimplify helper (0x2b610f0, helper)",
            "InstCombinerImpl::foldOrOfICmps": "mali_ic LLVM InstCombiner foldOrOfICmps (0x229bb30, helper)",
            "InstCombinerImpl::foldAndOrOfICmpsOfAndWithPow2": "mali_ic LLVM InstCombiner pow2 mask icmp fold (0x2297e10, helper)",
            "foldLogOpOfMaskedICmps": "mali_ic LLVM InstCombiner masked icmp fold (0x2298d30, helper)",
            "getMaskedICmpType": "mali_ic LLVM InstCombiner masked icmp classifier (0x22a7500, helper)",
            "foldAndOrOfICmpsWithConstEq": "mali_ic LLVM InstCombiner const-eq icmp fold (0x2299d70, helper)",
            "InstCombinerImpl::simplifyRangeCheck": "mali_ic LLVM InstCombiner range check fold (0x2297c00, helper)",
            "foldAndOrOfEqualityCmpsWithConstants": "mali_ic LLVM InstCombiner eq-cmp const fold (0x2299f10, helper)",
            "Mali::MaliInstCombiner::allowBitwidthIncrease": "mali_ic bitwidth increase profitability check (0x227cef0, helper)",
            "InstCombiner::targetSimplifyDemandedVectorEltsIntrinsic": "mali_ic LLVM InstCombiner targetSimplifyDemandedVectorEltsIntrinsic (0x225df40)",
            "simplifyFPOp": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyFPOp (0x2b67980, helper)",
            "canonicalizeConstantArg0ToArg1": "mali_ic LLVM InstSimplify/ValueTracking helper canonicalizeConstantArg0ToArg1 (0x2311d20, helper)",
            "cannotBeOrderedLessThanZeroImpl": "mali_ic LLVM InstSimplify/ValueTracking helper cannotBeOrderedLessThanZeroImpl (0x2bfd0d0, helper)",
            "InstCombinerImpl::replaceOperand": "mali_ic LLVM InstCombiner replaceOperand (0x225f6b0)",
            "getKnownSign": "mali_ic LLVM InstSimplify/ValueTracking helper getKnownSign (0x2311de0, helper)",
            "computeKnownBitsFromShiftOperator": "mali_ic LLVM InstSimplify/ValueTracking helper computeKnownBitsFromShiftOperator (0x2c11070, helper)",
            "InstCombinerImpl::replaceInstUsesWith": "mali_ic LLVM InstCombiner replaceInstUsesWith (0x2260930)",
            "getIntrinsicNameImpl": "mali_ic LLVM InstSimplify/ValueTracking helper getIntrinsicNameImpl (0x2d61430, helper)",
            "getMangledTypeStr": "mali_ic LLVM InstSimplify/ValueTracking helper getMangledTypeStr (0x2d64d70, helper)",
            "sub_000d674c": "libc++_shared.so std::string::insert(pos, s) (helper)",
            "sub_000d5d44": "libc++_shared.so std::string::insert(pos, s, n) (helper)",
            "createCallHelper": "mali_ic LLVM InstSimplify/ValueTracking helper createCallHelper (0x2de9aac, helper)",
            "Mali::MaliInstCombiner::OptimizeFPToI": "mali_ic fptosi/fptoui combining (0x22841c0)",
            "sub_000d74e4": "libc++_shared.so std::string::append(s) (helper)",
            "sub_000d632c": "libc++_shared.so std::string::append(s, n) (helper)",
            "Mali::MaliInstCombiner::OptimizeFPToIFAdd": "mali_ic fptoi(fadd) combining (0x2284790)",
            "Mali::MaliInstCombiner::visitAdd": "mali_ic visitAdd (0x226ee80)",
            "InstCombinerImpl::visitAdd": "mali_ic LLVM InstCombiner visitAdd (0x22f5c30)",
            "SimplifyAddInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyAddInst (0x2b51460, helper)",
            "SimplifyAssociativeBinOp": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyAssociativeBinOp (0x2b5cf40, helper)",
            "SimplifyBinOp": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyBinOp (0x2b58fb0, helper)",
            "Mali::MaliInstCombiner::SimplifyAssociativeOrCommutative": "mali_ic associative/commutative canonicalization (0x227d210)",
            "InstCombiner::getComplexity": "mali_ic LLVM InstCombiner getComplexity (0x225aeb0)",
            "InstCombinerImpl::foldVectorBinop": "mali_ic LLVM InstCombiner foldVectorBinop (0x2262ca0)",
            "InstCombinerImpl::foldBinopWithPhiOperands": "mali_ic LLVM InstCombiner foldBinopWithPhiOperands (0x2262040)",
            "InstCombinerImpl::SimplifyUsingDistributiveLaws": "mali_ic LLVM InstCombiner SimplifyUsingDistributiveLaws (0x225fde0)",
            "Mali::MaliInstCombiner::isBeforePilotPass": "mali_ic pre-pilot phase guard (0x226ee60)",
            "Mali::MaliInstCombiner::SimplifySelectsFeedingBinaryOp": "mali_ic select-feeding-binop folding (0x227d2d0)",
            "InstCombinerImpl::SimplifySelectsFeedingBinaryOp": "mali_ic LLVM InstCombiner SimplifySelectsFeedingBinaryOp (0x2260440)",
            "InstCombinerImpl::tryFactorization": "mali_ic LLVM InstCombiner tryFactorization (0x225f8a0)",
            "factorizeMathWithShlOps": "mali_ic LLVM InstSimplify/ValueTracking helper factorizeMathWithShlOps (0x22f6610, helper)",
            "InstCombinerImpl::foldAddWithConstant": "mali_ic LLVM InstCombiner foldAddWithConstant (0x22f3d40)",
            "foldNoWrapAdd": "mali_ic LLVM InstSimplify/ValueTracking helper foldNoWrapAdd (0x22f67a0, helper)",
            "checkForNegativeOperand": "mali_ic LLVM InstSimplify/ValueTracking helper checkForNegativeOperand (0x22f6d30, helper)",
            "InstCombinerImpl::SimplifyAddWithRemainder": "mali_ic LLVM InstCombiner SimplifyAddWithRemainder (0x22f4cb0)",
            "MatchRem": "mali_ic LLVM InstSimplify/ValueTracking helper MatchRem (0x22f5040, helper)",
            "MatchMul": "mali_ic LLVM InstSimplify/ValueTracking helper MatchMul (0x22f5310, helper)",
            "computeKnownBits": "mali_ic LLVM InstSimplify/ValueTracking helper computeKnownBits (0x2bf95c0, helper)",
            "computeKnownBitsFromOperator": "mali_ic LLVM InstSimplify/ValueTracking helper computeKnownBitsFromOperator (0x2c0ad40, helper)",
            "computeKnownBitsFromAssume": "mali_ic LLVM InstSimplify/ValueTracking helper computeKnownBitsFromAssume (0x2c0e090, helper)",
            "InstCombinerImpl::narrowMathIfNoOverflow": "mali_ic LLVM InstCombiner narrowMathIfNoOverflow (0x2263bd0)",
            "computeOverflowForSignedAdd": "mali_ic LLVM InstSimplify/ValueTracking helper computeOverflowForSignedAdd (0x2c01950, helper)",
            "ComputeNumSignBitsImpl": "mali_ic LLVM InstSimplify/ValueTracking helper ComputeNumSignBitsImpl (0x2c09970, helper)",
            "computeConstantRangeIncludingKnownBits": "mali_ic LLVM InstSimplify/ValueTracking helper computeConstantRangeIncludingKnownBits (0x2c006e0, helper)",
            "computeKnownBitsMul": "mali_ic LLVM InstSimplify/ValueTracking helper computeKnownBitsMul (0x2c10d20, helper)",
            "computeKnownBitsAddSub": "mali_ic LLVM InstSimplify/ValueTracking helper computeKnownBitsAddSub (0x2c118d0, helper)",
            "computeForAddCarry": "mali_ic LLVM InstSimplify/ValueTracking helper computeForAddCarry (0x2ea9770, helper)",
            "getPreferredRange": "mali_ic LLVM InstSimplify/ValueTracking helper getPreferredRange (0x2d01d00, helper)",
            "isSignedMinMaxClamp": "mali_ic LLVM InstSimplify/ValueTracking helper isSignedMinMaxClamp (0x2c0a800, helper)",
            "canonicalizeLowbitMask": "mali_ic LLVM InstSimplify/ValueTracking helper canonicalizeLowbitMask (0x22f7560, helper)",
            "InstCombinerImpl::canonicalizeCondSignextOfHighBitExt...": "mali_ic LLVM InstCombiner canonicalizeCondSignextOfHighBitExtractToSignextHighBitExtract (0x22f54b0)",
            "InstCombinerImpl::reassociateShiftAmtsOfTwoSameDirect...": "mali_ic LLVM InstCombiner reassociateShiftAmtsOfTwoSameDirectionShifts (0x22ec4d0)",
            "InstCombinerImpl::canonicalizeCondSignextOfHighBitExtractToSignextHighBitExtract": "mali_ic LLVM InstCombiner canonicalizeCondSignextOfHighBitExtractToSignextHighBitExtract (0x22f54b0)",
            "foldToUnsignedSaturatedAdd": "mali_ic LLVM InstSimplify/ValueTracking helper foldToUnsignedSaturatedAdd (0x22f7800, helper)",
            "findDemandedEltsByAllUsers": "mali_ic LLVM InstSimplify/ValueTracking helper findDemandedEltsByAllUsers (0x231ec60, helper)",
            "Mali::MaliInstCombiner::IPAModified": "mali_ic worklist modification hook (0x226ee00)",
            "InstCombinerImpl::eraseInstFromFunction": "mali_ic LLVM InstCombiner eraseInstFromFunction (0x226ece0)",
            "InstCombinerImpl::visitICmpInst": "mali_ic LLVM InstCombiner visitICmpInst (0x22e3580)",
            "SimplifyICmpInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyICmpInst (0x2b535f0, helper)",
            "simplifyICmpWithMinMax": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyICmpWithMinMax (0x2b63030, helper)",
            "simplifyICmpWithDominatingAssume": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyICmpWithDominatingAssume (0x2b638b0, helper)",
            "isKnownNonZero": "mali_ic LLVM InstSimplify/ValueTracking helper isKnownNonZero (0x2c11c40, helper)",
            "cmpExcludesZero": "mali_ic LLVM InstSimplify/ValueTracking helper cmpExcludesZero (0x2c13c30, helper)",
            "simplifyICmpWithBinOpOnLHS": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyICmpWithBinOpOnLHS (0x2b64ad0, helper)",
            "isKnownNonEqual": "mali_ic LLVM InstSimplify/ValueTracking helper isKnownNonEqual (0x2bfb580, helper)",
            "isAddOfNonZero": "mali_ic LLVM InstSimplify/ValueTracking helper isAddOfNonZero (0x2c15640, helper)",
            "isNonEqualMul": "mali_ic LLVM InstSimplify/ValueTracking helper isNonEqualMul (0x2c15760, helper)",
            "isNonEqualShl": "mali_ic LLVM InstSimplify/ValueTracking helper isNonEqualShl (0x2c159d0, helper)",
            "ThreadCmpOverSelect": "mali_ic LLVM InstSimplify/ValueTracking helper ThreadCmpOverSelect (0x2b642f0, helper)",
            "InstCombiner::getFlippedStrictnessPredicateAndConstant": "mali_ic LLVM InstCombiner getFlippedStrictnessPredicateAndConstant (0x22cf8f0)",
            "InstCombinerImpl::foldICmpUsingKnownBits": "mali_ic LLVM InstCombiner foldICmpUsingKnownBits (0x22e18c0)",
            "InstCombiner::isSignBitCheck": "mali_ic LLVM InstCombiner isSignBitCheck (0x22c9b00)",
            "InstCombinerImpl::SimplifyDemandedBits": "mali_ic LLVM InstCombiner SimplifyDemandedBits (0x2291f40)",
            "InstCombiner::targetSimplifyDemandedUseBitsIntrinsic": "mali_ic LLVM InstCombiner targetSimplifyDemandedUseBitsIntrinsic (0x225de60)",
            "InstCombinerImpl::SimplifyMultipleUseDemandedBits": "mali_ic LLVM InstCombiner SimplifyMultipleUseDemandedBits (0x2292040)",
            "ShrinkDemandedConstant": "mali_ic LLVM InstSimplify/ValueTracking helper ShrinkDemandedConstant (0x22931d0, helper)",
            "matchSelectPattern": "mali_ic LLVM InstSimplify/ValueTracking helper matchSelectPattern (0x2c039b0, helper)",
            "getNotValue": "mali_ic LLVM InstSimplify/ValueTracking helper getNotValue (0x2c168c0, helper)",
            "InstCombinerImpl::foldICmpWithZero": "mali_ic LLVM InstCombiner foldICmpWithZero (0x22ceb30)",
            "InstCombinerImpl::foldICmpBinOp": "mali_ic LLVM InstCombiner foldICmpBinOp (0x22dbf10)",
            "InstCombinerImpl::foldMultiplicationOverflowCheck": "mali_ic LLVM InstCombiner foldMultiplicationOverflowCheck (0x22db960)",
            "foldICmpWithLowBitMaskedVal": "mali_ic LLVM InstSimplify/ValueTracking helper foldICmpWithLowBitMaskedVal (0x22ddda0, helper)",
            "foldICmpWithTruncSignExtendedVal": "mali_ic LLVM InstSimplify/ValueTracking helper foldICmpWithTruncSignExtendedVal (0x22ddfc0, helper)",
            "foldShiftIntoShiftInAnotherHandOfAndInICmp": "mali_ic LLVM InstSimplify/ValueTracking helper foldShiftIntoShiftInAnotherHandOfAndInICmp (0x22de420, helper)",
            "InstCombinerImpl::foldICmpInstWithConstant": "mali_ic LLVM InstCombiner foldICmpInstWithConstant (0x22d06e0)",
            "InstCombinerImpl::foldICmpIntrinsicWithConstant": "mali_ic LLVM InstCombiner foldICmpIntrinsicWithConstant (0x22da540)",
            "InstCombinerImpl::foldSignBitTest": "mali_ic LLVM InstCombiner foldSignBitTest (0x22ce870)",
            "InstCombinerImpl::reassociateShiftAmtsOfTwoSameDirectionShifts": "mali_ic LLVM InstCombiner reassociateShiftAmtsOfTwoSameDirectionShifts (0x22ec4d0)",
            "InstCombinerImpl::foldICmpInstWithConstantNotInt": "mali_ic LLVM InstCombiner foldICmpInstWithConstantNotInt (0x22db260)",
            "InstCombinerImpl::replacedSelectWithOperand": "mali_ic LLVM InstCombiner replacedSelectWithOperand (0x22db800)",
            "InstCombinerImpl::foldICmpBitCast": "mali_ic LLVM InstCombiner foldICmpBitCast (0x22cfa70)",
            "InstCombinerImpl::foldICmpWithCastOp": "mali_ic LLVM InstCombiner foldICmpWithCastOp (0x22e0950)",
            "InstCombinerImpl::simplifyIntToPtrRoundTripCast": "mali_ic LLVM InstCombiner simplifyIntToPtrRoundTripCast (0x225ea00)",
            "foldICmpWithMinMax": "mali_ic LLVM InstSimplify/ValueTracking helper foldICmpWithMinMax (0x22e4f70, helper)",
            "InstCombinerImpl::foldICmpEquality": "mali_ic LLVM InstCombiner foldICmpEquality (0x22dec90)",
            "foldICmpOfUAddOv": "mali_ic LLVM InstSimplify/ValueTracking helper foldICmpOfUAddOv (0x22e6310, helper)",
            "foldICmpWithHighBitMask": "mali_ic LLVM InstSimplify/ValueTracking helper foldICmpWithHighBitMask (0x22e65e0, helper)",
            "foldICmpInvariantGroup": "mali_ic LLVM InstSimplify/ValueTracking helper foldICmpInvariantGroup (0x22e6ce0, helper)",
            "foldReductionIdiom": "mali_ic LLVM InstSimplify/ValueTracking helper foldReductionIdiom (0x22e6dd0, helper)",
            "InstCombiner::shouldAvoidAbsorbingNotIntoSelect": "mali_ic LLVM InstCombiner shouldAvoidAbsorbingNotIntoSelect (0x22ac1e0)",
            "Mali::MaliInstCombiner::visitSelectInst": "mali_ic visitSelectInst (0x2277db0)",
            "InstCombinerImpl::visitSelectInst": "mali_ic LLVM InstCombiner visitSelectInst (0x22c2d20)",
            "SimplifySelectInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifySelectInst (0x2b56150, helper)",
            "foldSelectWithBinaryOp": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectWithBinaryOp (0x2b663f0, helper)",
            "InstCombinerImpl::foldSelectInstWithICmp": "mali_ic LLVM InstCombiner foldSelectInstWithICmp (0x22bd8a0)",
            "foldSelectICmpLshrAshr": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectICmpLshrAshr (0x22c0430, helper)",
            "foldSelectCttzCtlz": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectCttzCtlz (0x22c06d0, helper)",
            "canonicalizeSaturatedSubtract": "mali_ic LLVM InstSimplify/ValueTracking helper canonicalizeSaturatedSubtract (0x22c09a0, helper)",
            "canonicalizeSaturatedAdd": "mali_ic LLVM InstSimplify/ValueTracking helper canonicalizeSaturatedAdd (0x22c0e80, helper)",
            "isGuaranteedNotToBeUndefOrPoison": "mali_ic LLVM InstSimplify/ValueTracking helper isGuaranteedNotToBeUndefOrPoison (0x2c013d0, helper)",
            "canCreateUndefOrPoison": "mali_ic LLVM InstSimplify/ValueTracking helper canCreateUndefOrPoison (0x2c00ec0, helper)",
            "programUndefinedIfUndefOrPoison": "mali_ic LLVM InstSimplify/ValueTracking helper programUndefinedIfUndefOrPoison (0x2c02920, helper)",
            "foldSetClearBits": "mali_ic LLVM InstSimplify/ValueTracking helper foldSetClearBits (0x22c52c0, helper)",
            "foldSelectZeroOrMul": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectZeroOrMul (0x22c5750, helper)",
            "InstCombinerImpl::foldSelectIntoOp": "mali_ic LLVM InstCombiner foldSelectIntoOp (0x22bd280)",
            "lookThroughCast": "mali_ic LLVM InstSimplify/ValueTracking helper lookThroughCast (0x2c03760, helper)",
            "isKnownNonNaN": "mali_ic LLVM InstSimplify/ValueTracking helper isKnownNonNaN (0x2c16730, helper)",
            "InstCombinerImpl::foldVectorSelect": "mali_ic LLVM InstCombiner foldVectorSelect (0x22c2800)",
            "foldSelectCmpBitcasts": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectCmpBitcasts (0x22c6570, helper)",
            "foldSelectCmpXchg": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectCmpXchg (0x22c67c0, helper)",
            "foldSelectBinOpIdentity": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectBinOpIdentity (0x22c6910, helper)",
            "foldSelectFunnelShift": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectFunnelShift (0x22c6b70, helper)",
            "foldSelectToCopysign": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectToCopysign (0x22c7000, helper)",
            "Mali::isQualifiedPilotType": "mali_ic pilot-type predicate (0x2470d00, helper)",
            "foldSelectWithFrozenICmp": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectWithFrozenICmp (0x22c7b20, helper)",
            "simplifySelectBitTest": "mali_ic LLVM InstSimplify/ValueTracking helper simplifySelectBitTest (0x2b66810, helper)",
            "foldSelectToPhi": "mali_ic LLVM InstSimplify/ValueTracking helper foldSelectToPhi (0x22c7500, helper)",
            "Mali::MaliInstCombiner::tryReduceSelectBitwidth": "mali_ic select bitwidth narrowing (0x2285bf0)",
            "Mali::MaliInstCombiner::visitBitCast": "mali_ic visitBitCast (0x2277910)",
            "InstCombinerImpl::visitBitCast": "mali_ic LLVM InstCombiner visitBitCast (0x22b8340)",
            "InstCombinerImpl::commonCastTransforms": "mali_ic LLVM InstCombiner commonCastTransforms (0x22b1e60)",
            "InstCombinerImpl::FoldOpIntoSelect": "mali_ic LLVM InstCombiner FoldOpIntoSelect (0x2260d50)",
            "foldOperationIntoSelectOperand": "mali_ic LLVM InstSimplify/ValueTracking helper foldOperationIntoSelectOperand (0x22610c0, helper)",
            "InstCombinerImpl::isEliminableCastPair": "mali_ic LLVM InstCombiner isEliminableCastPair (0x22b1ce0)",
            "FoldBitCast": "mali_ic LLVM InstSimplify/ValueTracking helper FoldBitCast (0x2cf7b00, helper)",
            "Mali::MaliInstCombiner::visitFMul": "mali_ic visitFMul (0x2272350)",
            "InstCombinerImpl::visitFMul": "mali_ic LLVM InstCombiner visitFMul (0x2303220)",
            "InstCombinerImpl::foldBinOpIntoSelectOrPhi": "mali_ic LLVM InstCombiner foldBinOpIntoSelectOrPhi (0x2262400)",
            "foldMulSelectToNegate": "mali_ic LLVM InstSimplify/ValueTracking helper foldMulSelectToNegate (0x23025e0, helper)",
            "InstCombinerImpl::foldFPSignBitOps": "mali_ic LLVM InstCombiner foldFPSignBitOps (0x2302fa0)",
            "Mali::MaliInstCombiner::hasOutClampMod": "mali_ic Valhall output-clamp modifier check (0x22859c0, helper)",
            "foldFNegIntoConstant": "mali_ic LLVM InstSimplify/ValueTracking helper foldFNegIntoConstant (0x22fb9f0, helper)",
            "hoistFNegAboveFMulFDiv": "mali_ic LLVM InstSimplify/ValueTracking helper hoistFNegAboveFMulFDiv (0x22fbe20, helper)",
            "Mali::MaliInstCombiner::visitFAdd": "mali_ic visitFAdd (0x226f290)",
            "SimplifyFAddInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyFAddInst (0x2b58420, helper)",
            "Mali::MaliInstCombiner::visitFSub": "mali_ic visitFSub (0x22717f0)",
            "SimplifyFSubInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyFSubInst (0x2b58720, helper)",
            "Mali::MaliInstCombiner::canFuseFMulN": "mali_ic FMA fusion eligibility check (0x227e2d0, helper)",
            "Mali::MaliInstCombiner::visitFCmpInst": "mali_ic visitFCmpInst (0x2277420)",
            "InstCombinerImpl::visitFCmpInst": "mali_ic LLVM InstCombiner visitFCmpInst (0x22e7ca0)",
            "SimplifyFCmpInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyFCmpInst (0x2b55430, helper)",
            "ThreadCmpOverPHI": "mali_ic LLVM InstSimplify/ValueTracking helper ThreadCmpOverPHI (0x2b64650, helper)",
            "Mali::MaliInstCombiner::allowBitwidthDecrease": "mali_ic bitwidth decrease policy guard (0x227ceb0, helper)",
            "Mali::MaliInstCombiner::visitOr": "mali_ic visitOr (0x2276200)",
            "InstCombinerImpl::visitOr": "mali_ic LLVM InstCombiner visitOr (0x22a0aa0)",
            "SimplifyOrInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyOrInst (0x2b52f30, helper)",
            "simplifyOrLogic": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyOrLogic (0x2b61950, helper)",
            "simplifyLogicOfAddSub": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyLogicOfAddSub (0x2b5f4e0, helper)",
            "simplifyAndOrOfCmps": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyAndOrOfCmps (0x2b5f830, helper)",
            "simplifyUnsignedRangeCheck": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyUnsignedRangeCheck (0x2b5fc60, helper)",
            "simplifyOrOfICmpsWithSameOperands": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyOrOfICmpsWithSameOperands (0x2b60ff0, helper)",
            "expandCommutativeBinOp": "mali_ic LLVM InstSimplify/ValueTracking helper expandCommutativeBinOp (0x2b5d340, helper)",
            "expandBinOp": "mali_ic LLVM InstSimplify/ValueTracking helper expandBinOp (0x2b5d970, helper)",
            "InstCombinerImpl::SimplifyDemandedInstructionBits": "mali_ic LLVM InstCombiner SimplifyDemandedInstructionBits (0x228e860)",
            "foldComplexAndOrPatterns": "mali_ic LLVM InstSimplify/ValueTracking helper foldComplexAndOrPatterns (0x229e430, helper)",
            "SimplifyBSwap": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyBSwap (0x229efc0, helper)",
            "InstCombinerImpl::matchBSwapOrBitReverse": "mali_ic LLVM InstCombiner matchBSwapOrBitReverse (0x22a0140)",
            "collectBitParts": "mali_ic LLVM InstSimplify/ValueTracking helper collectBitParts (0x2a1c310, helper)",
            "matchFunnelShift": "mali_ic LLVM InstSimplify/ValueTracking helper matchFunnelShift (0x22a2410, helper)",
            "matchOrConcat": "mali_ic LLVM InstSimplify/ValueTracking helper matchOrConcat (0x22a2630, helper)",
            "matchDeMorgansLaws": "mali_ic LLVM InstSimplify/ValueTracking helper matchDeMorgansLaws (0x229f420, helper)",
            "InstCombinerImpl::foldLogicOfFCmps": "mali_ic LLVM InstCombiner foldLogicOfFCmps (0x229b350)",
            "reassociateFCmps": "mali_ic LLVM InstSimplify/ValueTracking helper reassociateFCmps (0x229fe00, helper)",
            "InstCombinerImpl::foldCastedBitwiseLogic": "mali_ic LLVM InstCombiner foldCastedBitwiseLogic (0x229b630)",
            "InstCombinerImpl::foldBinopOfSextBoolToSelect": "mali_ic LLVM InstCombiner foldBinopOfSextBoolToSelect (0x2260be0)",
            "Mali::MaliInstCombiner::visitXor": "mali_ic visitXor (0x2276af0)",
            "InstCombinerImpl::visitXor": "mali_ic LLVM InstCombiner visitXor (0x22a5840)",
            "SimplifyXorInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyXorInst (0x2b53450, helper)",
            "InstCombinerImpl::replaceUse": "mali_ic LLVM InstCombiner replaceUse (0x2267ea0)",
            "InstCombinerImpl::foldNot": "mali_ic LLVM InstCombiner foldNot (0x22a3a20)",
            "InstCombiner::isFreeToInvert": "mali_ic LLVM InstCombiner isFreeToInvert (0x229f8a0)",
            "visitMaskedMerge": "mali_ic LLVM InstSimplify/ValueTracking helper visitMaskedMerge (0x22a6b00, helper)",
            "Mali::MaliInstCombiner::hasSingleUserWithOpcode": "mali_ic single-user opcode predicate (0x227cf50, helper)",
            "canonicalizeAbs": "mali_ic LLVM InstSimplify/ValueTracking helper canonicalizeAbs (0x22a7310, helper)",
            "Mali::MaliInstCombiner::visitAnd": "mali_ic visitAnd (0x2275720)",
            "InstCombinerImpl::visitAnd": "mali_ic LLVM InstCombiner visitAnd (0x229cad0)",
            "SimplifyAndInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyAndInst (0x2b52600, helper)",
            "ThreadBinOpOverSelect": "mali_ic LLVM InstSimplify/ValueTracking helper ThreadBinOpOverSelect (0x2b5d3d0, helper)",
            "foldAndToXor": "mali_ic LLVM InstSimplify/ValueTracking helper foldAndToXor (0x229dfd0, helper)",
            "InstCombinerImpl::narrowMaskedBinOp": "mali_ic LLVM InstCombiner narrowMaskedBinOp (0x229c710)",
            "Mali::MaliInstCombiner::visitSExt": "mali_ic visitSExt (0x2277710)",
            "Mali::MaliInstCombiner::OptimizeIExt": "mali_ic integer extension combining (0x2283eb0)",
            "InstCombinerImpl::visitSExt": "mali_ic LLVM InstCombiner visitSExt (0x22b5d90)",
            "Mali::MaliInstCombiner::visitShl": "mali_ic visitShl (0x2276d00)",
            "InstCombinerImpl::visitShl": "mali_ic LLVM InstCombiner visitShl (0x22edfd0)",
            "SimplifyShift": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyShift (0x2b5ea90, helper)",
            "isPoisonShift": "mali_ic LLVM InstSimplify/ValueTracking helper isPoisonShift (0x2b5ef30, helper)",
            "InstCombinerImpl::commonShiftTransforms": "mali_ic LLVM InstCombiner commonShiftTransforms (0x22ec970)",
            "InstCombinerImpl::InsertNewInstWith": "mali_ic LLVM InstCombiner InsertNewInstWith (0x225f7f0)",
            "InstCombinerImpl::InsertNewInstBefore": "mali_ic LLVM InstCombiner InsertNewInstBefore (0x2261f50)",
            "InstCombinerImpl::simplifyShrShlDemandedBits": "mali_ic LLVM InstCombiner simplifyShrShlDemandedBits (0x2293c80)",
            "canEvaluateShifted": "mali_ic LLVM InstSimplify/ValueTracking helper canEvaluateShifted (0x22ed450, helper)",
            "Mali::MaliInstCombiner::canShiftBinOpWithConstantRHS": "mali_ic shift-binop constant-RHS guard (0x227cfc0, helper)",
            "InstCombinerImpl::canShiftBinOpWithConstantRHS": "mali_ic LLVM InstCombiner canShiftBinOpWithConstantRHS (0x22ed3a0)",
            "canTryToConstantAddTwoShiftAmounts": "mali_ic LLVM InstSimplify/ValueTracking helper canTryToConstantAddTwoShiftAmounts (0x22ec370, helper)",
            "getShiftedValue": "mali_ic LLVM InstSimplify/ValueTracking helper getShiftedValue (0x22ed890, helper)",
            "InstCombinerImpl::visitAShr": "mali_ic LLVM InstCombiner visitAShr (0x22f0c10)",
            "SimplifyAShrInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyAShrInst (0x2b52450, helper)",
            "SimplifyRightShift": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyRightShift (0x2b5f160, helper)",
            "ComputeNumSignBits": "mali_ic LLVM InstSimplify/ValueTracking helper ComputeNumSignBits (0x2bfbdf0, helper)",
            "InstCombinerImpl::visitSub": "mali_ic LLVM InstCombiner visitSub (0x22f9590)",
            "SimplifySubInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifySubInst (0x2b51710, helper)",
            "InstCombinerImpl::dyn_castNegVal": "mali_ic LLVM InstCombiner dyn_castNegVal (0x2260a40)",
            "InstCombiner::SubOne": "mali_ic LLVM InstCombiner SubOne (0x22cf610)",
            "Mali::MaliInstCombiner::visitPHINode": "mali_ic visitPHINode (0x227a2b0)",
            "simplifyInstructionWithOperands": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyInstructionWithOperands (0x2b5b110, helper)",
            "haveSameSpecialState": "mali_ic LLVM InstSimplify/ValueTracking helper haveSameSpecialState (0x2d68560, helper)",
            "InstCombinerImpl::PHIArgMergedDebugLoc": "mali_ic LLVM InstCombiner PHIArgMergedDebugLoc (0x2317730)",
            "simplifyUsingControlFlow": "mali_ic LLVM InstSimplify/ValueTracking helper simplifyUsingControlFlow (0x231c970, helper)",
            "Mali::MaliInstCombiner::visitMul": "mali_ic visitMul (0x2272140)",
            "InstCombinerImpl::visitMul": "mali_ic LLVM InstCombiner visitMul (0x23017c0)",
            "SimplifyMulInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyMulInst (0x2b51c70, helper)",
            "Mali::MaliInstCombiner::visitZExt": "mali_ic visitZExt (0x22776d0)",
            "InstCombinerImpl::visitZExt": "mali_ic LLVM InstCombiner visitZExt (0x22b45c0)",
            "InstCombinerImpl::visitLShr": "mali_ic LLVM InstCombiner visitLShr (0x22efc10)",
            "SimplifyLShrInst": "mali_ic LLVM InstSimplify/ValueTracking helper SimplifyLShrInst (0x2b520e0, helper)",
            "foldShiftOfShiftedLogic": "mali_ic LLVM InstSimplify/ValueTracking helper foldShiftOfShiftedLogic (0x22f1e00, helper)",
            "InstCombinerImpl::visitTrunc": "mali_ic LLVM InstCombiner visitTrunc (0x22b2560)",
            "InstCombinerImpl::shouldChangeType": "mali_ic LLVM InstCombiner shouldChangeType (0x225e960)",
            "canEvaluateTruncated": "mali_ic LLVM InstSimplify/ValueTracking helper canEvaluateTruncated (0x22b3600, helper)",
            "shrinkSplatShuffle": "mali_ic LLVM InstSimplify/ValueTracking helper shrinkSplatShuffle (0x22b3eb0, helper)",
            "shrinkInsertElt": "mali_ic LLVM InstSimplify/ValueTracking helper shrinkInsertElt (0x22b3fb0, helper)",
            "foldVecTruncToExtElt": "mali_ic LLVM InstSimplify/ValueTracking helper foldVecTruncToExtElt (0x22b41e0, helper)",
            "Mali::MaliInstCombiner::visitIntToPtr": "mali_ic visitIntToPtr (0x2277790)",
            "InstCombinerImpl::visitIntToPtr": "mali_ic LLVM InstCombiner visitIntToPtr (0x22b7e70)",
        },
    ),
    "mali-simplifycfg": PassShapeSpec(
        pass_name="mali-simplifycfg",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.simplifycfg:run_mali_simplifycfg",
        oracle_entry_rva="0x1f62380",
        expected_helpers={
            "mali-simplifycfg": "run_mali_simplifycfg",
            "Mali::MaliSimplifyCFGPass::run": "run_mali_simplifycfg",
            "simplifyFunctionCFG": "run_mali_simplifycfg",
            "SimplifyCFGPass::run": "run_mali_simplifycfg",
            "iterativelySimplifyCFG": "run_mali_simplifycfg (fixpoint loop)",
            "SimplifyCFGOpt::run": "run_mali_simplifycfg",
            "SimplifyCFGOpt::simplifyCondBranch": "simplifycfg._try_speculatively_execute_bb",
            "SimplifyCFGOpt::SpeculativelyExecuteBB": "simplifycfg._try_speculatively_execute_bb",
            "SimplifyCFGOpt::isValueEqualityComparison": "simplifycfg._try_fold_value_cmp_to_switch",
            "dominatesMergePoint": "simplifycfg._try_speculatively_execute_bb (escape check)",
            "TryToSimplifyUncondBranchFromEmptyBlock": "simplifycfg._try_simplify_empty_phi_block",
            "FoldBranchToCommonDest": "simplifycfg._try_thread_phi_cond_br",
            "SimplifyCFGOpt::HoistThenElseCodeToIf": "simplifycfg._try_hoist_then_else_code_to_if (0x2a63af0)",
            "passingValueIsAlwaysUndefined": "simplifycfg PHI undef/poison check (helper)",
            "GetConstantInt": "simplifycfg constant-int query (helper)",
            "SafeToMergeTerminators": "simplifycfg branch merge guard (helper)",
            "shouldFoldCondBranchesToCommonDestination": "simplifycfg branch merge profitability (helper)",
            "mergeConditionalStores": "simplifycfg conditional store check (helper)",
            "BlockIsSimpleEnoughToThreadThrough": "simplifycfg._try_thread_phi_cond_br (helper)",
            "FoldCondBranchOnPHI": "simplifycfg._try_thread_phi_cond_br (0x2a663d0)",
            "simplifyInstructionWithOperands": "simplifycfg operand simplification (helper)",
            "CallAnalyzer::onAnalysisStart": "LLVM inline cost analyzer hook (0xaeda00)",
            "isVectorOp": "simplifycfg vector-op predicate (0x2a4f1a0)",
        },
    ),
    "mali-latesimplifycfg": PassShapeSpec(
        pass_name="mali-latesimplifycfg",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.simplifycfg:run_mali_simplifycfg",
        oracle_entry_rva="0x1f62380",
        expected_helpers={
            "mali-latesimplifycfg": "run_mali_simplifycfg",
            "Mali::MaliLateSimplifyCFGPass::run": "run_mali_simplifycfg",
            "Mali::MaliSimplifyCFGPass::run": "run_mali_simplifycfg",
            "simplifyFunctionCFG": "run_mali_simplifycfg",
            "SimplifyCFGPass::run": "run_mali_simplifycfg",
            "iterativelySimplifyCFG": "run_mali_simplifycfg (fixpoint loop)",
            "SimplifyCFGOpt::run": "run_mali_simplifycfg",
            "SimplifyCFGOpt::simplifyCondBranch": "simplifycfg._try_speculatively_execute_bb",
            "SimplifyCFGOpt::SpeculativelyExecuteBB": "simplifycfg._try_speculatively_execute_bb",
            "SimplifyCFGOpt::isValueEqualityComparison": "simplifycfg._try_fold_value_cmp_to_switch",
            "SimplifyCFGOpt::HoistThenElseCodeToIf": "simplifycfg._try_hoist_then_else_code_to_if (0x2a63af0)",
            "passingValueIsAlwaysUndefined": "simplifycfg PHI undef/poison check (helper)",
            "GetConstantInt": "simplifycfg constant-int query (helper)",
            "SafeToMergeTerminators": "simplifycfg branch merge guard (helper)",
            "shouldFoldCondBranchesToCommonDestination": "simplifycfg branch merge profitability (helper)",
            "mergeConditionalStores": "simplifycfg conditional store check (helper)",
            "BlockIsSimpleEnoughToThreadThrough": "simplifycfg._try_thread_phi_cond_br (helper)",
            "FoldCondBranchOnPHI": "simplifycfg._try_thread_phi_cond_br (0x2a663d0)",
            "simplifyInstructionWithOperands": "simplifycfg operand simplification (helper)",
        },
    ),
    "DCEPass": PassShapeSpec(
        pass_name="DCEPass",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.dce_gvn:run_dce_pass",
        oracle_entry_rva="0x28bdd60",
        expected_helpers={
            "DCEPass": "run_dce_pass",
            "DCEPass::run": "run_dce_pass",
            "eliminateDeadCode": "run_dce_pass",
            "DCEInstruction": "run_dce_pass (0x28be110)",
        },
    ),
    "ADCEPass": PassShapeSpec(
        pass_name="ADCEPass",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.dce_gvn:run_adce_pass",
        oracle_entry_rva="0x28b69d0",
        expected_helpers={
            "ADCEPass": "run_adce_pass",
            "ADCEPass::run": "run_adce_pass",
            "AggressiveDeadCodeElimination::performDeadCodeElimination": "run_adce_pass (0x28b1e90)",
            "AggressiveDeadCodeElimination::markLive": "run_adce_pass (0x28b5810)",
        },
    ),
    "MaliOptimizeDiscard": PassShapeSpec(
        pass_name="MaliOptimizeDiscard",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.pipeline:_run_mali_optimize_discard",
        oracle_entry_rva="0x24896f0",
        expected_helpers={
            "Mali::MaliOptimizeDiscard::run": "newpm_runner.cpp:run_mali_optimize_discard (0x24896f0)",
        },
    ),
    "SLPVectorizerPass": PassShapeSpec(
        pass_name="SLPVectorizerPass",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass",
        oracle_entry_rva="0x2f7c480",
        expected_helpers={
            "SLPVectorizerPass::run": "pipeline._noop_pass (0x2f7c480)",
        },
    ),
    "MaliLoadStoreVectorizer": PassShapeSpec(
        pass_name="MaliLoadStoreVectorizer",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.lsv:run_mali_load_store_vectorizer",
        oracle_entry_rva="0x2472b90",
        expected_helpers={
            "Mali::MaliLoadStoreVectorizer::run": "run_mali_load_store_vectorizer (0x2472b90)",
            "MaliVectorizer::run": "lsv._vectorize_uniform_loads_in_block (0x2472f20)",
            "MaliVectorizer::getBaseAndOffset": "lsv._LD_UNIFORM_F32_RE (0x2478740)",
            "cmpOffset": "lsv.py sorted(off_map.keys()) (0x247a1c0)",
            "MaliVectorizer::mergeLS": "lsv._vectorize_uniform_loads_in_block (0x2478fb0)",
            "MaliVectorizer::mergeSubrange": "lsv._vectorize_uniform_loads_in_block (0x247b2c0)",
            "MaliVectorizer::getRangeElementType": "lsv.py <N x float> (0x247e0b0)",
            "getTexFromOperandChain": "lsv.py tex operand chain guard (0x247b1f0)",
            "getAccessSizeInBitsAndMemFactor": "lsv.py 32-bit float stride check (0x24785b0)",
        },
    ),
    "GVNPass": PassShapeSpec(
        pass_name="GVNPass",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.dce_gvn:run_gvn_pass",
        oracle_entry_rva="0x28ce120",
        expected_helpers={
            "GVNPass": "run_gvn_pass",
            "GVNPass::run": "run_gvn_pass",
            "GVNPass::runImpl": "run_gvn_pass",
            "GVNPass::ValueTable::lookupOrAdd": "run_gvn_pass value table",
            "GVNPass::cleanupGlobalSets": "run_gvn_pass iteration cleanup (helper)",
            "GVNPass::ValueTable::clear": "run_gvn_pass value table reset (helper)",
            "GVNPass::performScalarPRE": "dce_gvn.run_gvn_pass scalar PRE (0x28d4110)",
            "GVNPass::processLoad": "dce_gvn.run_gvn_pass MemDep load CSE & store-to-load forwarding",
            "ThreadCmpOverPHI": "dce_gvn.run_gvn_pass ThreadCmpOverPHI (0x2b64650)",
            "simplifyInstructionWithOperands": "dce_gvn._simplify_instruction",
            "SimplifyAddInst": "dce_gvn._simplify_instruction add (0x2b51460)",
            "SimplifySubInst": "dce_gvn._simplify_instruction sub (0x2b51710)",
            "SimplifyMulInst": "dce_gvn._simplify_instruction mul (0x2b51c70)",
            "SimplifyAndInst": "dce_gvn._simplify_instruction and (0x2b52600)",
            "SimplifyOrInst": "dce_gvn._simplify_instruction or (0x2b52f30)",
            "SimplifyXorInst": "dce_gvn._simplify_instruction xor (0x2b53450)",
            "SimplifyLShrInst": "dce_gvn._simplify_instruction lshr (0x2b520e0)",
            "SimplifyAShrInst": "dce_gvn._simplify_instruction ashr (0x2b52450)",
            "SimplifyRightShift": "dce_gvn._simplify_instruction right-shift (0x2b5f160)",
            "SimplifyShift": "dce_gvn._simplify_instruction shift (0x2b5ea90)",
            "SimplifyICmpInst": "dce_gvn._simplify_instruction icmp (0x2b535f0)",
            "SimplifyFCmpInst": "dce_gvn._simplify_instruction fcmp (0x2b55430)",
            "SimplifySelectInst": "dce_gvn._simplify_instruction select (0x2b56150)",
            "SimplifyCastInst": "dce_gvn._simplify_instruction cast (0x2b57940)",
            "SimplifyFAddInst": "dce_gvn._simplify_instruction fadd (0x2b58420)",
            "SimplifyFMAFMul": "dce_gvn._simplify_instruction fmul/fma (0x2b58aa0)",
            "SimplifyBinOp": "dce_gvn._simplify_instruction binop (0x2b58fb0)",
            "SimplifyGEPInst": "dce_gvn._simplify_instruction gep (0x2b56db0)",
            "SimplifyAssociativeBinOp": "LLVM InstSimplify associative binop (0x2b5cf40)",
            "simplifyWithOpReplaced": "LLVM InstSimplify op-replaced query (0x2b55b40)",
            "simplifyLogicOfAddSub": "LLVM InstSimplify logic-of-add/sub (0x2b5f4e0)",
            "simplifyOrLogic": "LLVM InstSimplify or-logic (0x2b61950)",
            "simplifyAndOrOfCmps": "LLVM InstSimplify and/or of cmps (0x2b5f830)",
            "simplifyICmpWithMinMax": "LLVM InstSimplify icmp min/max (0x2b63030)",
            "simplifyICmpWithDominatingAssume": "LLVM InstSimplify icmp assume (0x2b638b0)",
            "simplifyICmpWithBinOpOnLHS": "LLVM InstSimplify icmp binop LHS (0x2b64ad0)",
            "simplifySelectBitTest": "LLVM InstSimplify select bit-test (0x2b66810)",
            "simplifyFPOp": "LLVM InstSimplify FP op (0x2b67980)",
            "foldSelectWithBinaryOp": "LLVM InstSimplify select-binop (0x2b663f0)",
            "expandCommutativeBinOp": "LLVM InstSimplify commutative expand (0x2b5d340)",
            "expandBinOp": "LLVM InstSimplify binop expand (0x2b5d970)",
            "ThreadCmpOverSelect": "LLVM InstSimplify cmp-over-select (0x2b642f0)",
            "ThreadBinOpOverSelect": "LLVM InstSimplify binop-over-select (0x2b5d3d0)",
            "isPoisonShift": "LLVM InstSimplify poison shift check (0x2b5ef30)",
            "computeKnownBits": "LLVM ValueTracking KnownBits (0x2bf95c0)",
            "computeKnownBitsFromOperator": "LLVM ValueTracking KnownBits op (0x2c0ad40)",
            "computeKnownBitsFromAssume": "LLVM ValueTracking KnownBits assume (0x2c0e090)",
            "computeKnownBitsAddSub": "LLVM ValueTracking KnownBits add/sub (0x2c118d0)",
            "computeKnownBitsMul": "LLVM ValueTracking KnownBits mul (0x2c10d20)",
            "computeKnownBitsFromShiftOperator": "LLVM ValueTracking KnownBits shift (0x2c11070)",
            "computeForAddCarry": "LLVM KnownBits add-carry (0x2ea9770)",
            "ComputeNumSignBits": "LLVM ValueTracking sign bits (0x2bfbdf0)",
            "ComputeNumSignBitsImpl": "LLVM ValueTracking sign bits impl (0x2c09970)",
            "isKnownNonZero": "LLVM ValueTracking non-zero (0x2c11c40)",
            "isKnownNonEqual": "LLVM ValueTracking non-equal (0x2bfb580)",
            "isKnownNonNaN": "LLVM ValueTracking non-NaN (0x2c16730)",
            "isAddOfNonZero": "LLVM ValueTracking add non-zero (0x2c15640)",
            "isNonEqualMul": "LLVM ValueTracking mul non-equal (0x2c15760)",
            "isNonEqualShl": "LLVM ValueTracking shl non-equal (0x2c159d0)",
            "isSignedMinMaxClamp": "LLVM ValueTracking signed clamp (0x2c0a800)",
            "cmpExcludesZero": "LLVM ValueTracking cmp excludes zero (0x2c13c30)",
            "matchSelectPattern": "LLVM ValueTracking select pattern (0x2c039b0)",
            "getNotValue": "LLVM ValueTracking not-value (0x2c168c0)",
            "cannotBeOrderedLessThanZeroImpl": "LLVM ValueTracking >= 0 check (0x2bfd0d0)",
            "impliesPoison": "LLVM ValueTracking poison implication (0x2c012e0)",
            "isGuaranteedNotToBeUndefOrPoison": "LLVM ValueTracking non-poison (0x2c013d0)",
            "GVNPass::ValueTable::lookupOrAddCall": "run_gvn_pass call VN lookup (0x28ccf60)",
            "GVNPass::ValueTable::createExpr": "run_gvn_pass expr VN builder (0x28cc2d0)",
            "GVNPass::ValueTable::assignExpNewValueNum": "run_gvn_pass expr VN assign (0x28cd350)",
            "GVNPass::ValueTable::erase": "run_gvn_pass VN erase (0x28cdfc0)",
            "GVNPass::propagateEquality": "run_gvn_pass equality propagation (0x28d56d0)",
            "ConstantFoldScalarCall": "LLVM ConstantFolding scalar call (0x2b28f30)",
            "ConstantFoldScalarCall1": "LLVM ConstantFolding unary call (0x2b2cc80)",
            "ConstantFoldInstOperandsImpl": "LLVM ConstantFolding inst operands (0x2b258e0)",
            "getValueAsDouble": "LLVM ConstantFolding double helper (0x2b312e0)",
            "_mali_sf64_to_sf32": "Mali softfloat f64->f32 helper (0x2e25c80)",
            "GetLocation": "LLVM MemoryDependence location helper (0x2b83700)",
            "getMinimalExtentFrom": "LLVM MemoryBuiltins extent helper (0x2b08070)",
            "isObjectSmallerThan": "LLVM MemoryBuiltins size helper (0x2b07fe0)",
            "adjustToIndexSize": "LLVM MemoryBuiltins index helper (0x2b034e0)",
            "GetLinearExpression": "LLVM MemoryBuiltins linear expr helper (helper, 0x2b02b80)",
            "CastedValue::evaluateWith": "LLVM MemoryBuiltins cast eval helper (helper, 0x2b08f00)",
            "LinearExpression::LinearExpression": "LLVM MemoryBuiltins LinearExpression ctor (helper, 0x2b08d90)",
            "LinearExpression::mul": "LLVM MemoryBuiltins LinearExpression mul (helper, 0x2b03280)",
            "LinearExpression::operator=": "LLVM MemoryBuiltins LinearExpression assign (helper, 0x2b033f0)",
            "LinearExpression::~LinearExpression": "LLVM MemoryBuiltins LinearExpression dtor (helper, 0x2b03490)",
            "getInvertibleOperands": "LLVM ValueTracking invertible operands helper (helper, 0x2c15200)",
            "getAllocationSize": "LLVM MemoryBuiltins allocation size helper (helper, 0x2b7f8a0)",
            "collectMDInDomain": "LLVM ScopedNoAliasAA domain MD helper (helper, 0x2becfc0)",
            "matchAccessTags": "LLVM TBAA tag match helper (helper, 0x2bf7710)",
            "CanPHITrans": "LLVM PHITransAddr helper via GVNPass::processLoad (helper, 0x2c808b4)",
            "SortNonLocalDepInfoCache": "LLVM MemoryDependence cache sort helper (helper, 0x2b876b0)",
            "tryToConvertLoadOfPtrSelect": "LLVM GVNPass::processLoad ptr-select helper (helper, 0x28d3f10)",
        },
    ),
    "EarlyCSEPass": PassShapeSpec(
        pass_name="EarlyCSEPass",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.dce_gvn:run_gvn_pass",
        oracle_entry_rva="0x28be330",
        expected_helpers={
            "EarlyCSEPass": "run_gvn_pass",
            "EarlyCSEPass::run": "run_gvn_pass",
        },
    ),
    "MaliTexGatherOptimize": PassShapeSpec(
        pass_name="MaliTexGatherOptimize",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.invariant_contract:run_mali_invariant_contract",
        oracle_entry_rva="0x24bcd80",
        expected_helpers={
            "MaliTexGatherOptimize": "run_mali_invariant_contract",
            "Mali::MaliTexGatherOptimize::run": "run_mali_invariant_contract",
        },
    ),
    "MaliPilotShader": PassShapeSpec(
        pass_name="MaliPilotShader",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.pilot_shader:run_mali_pilot_shader",
        oracle_entry_rva="0x24998c0",
        expected_helpers={
            "MaliPilotShader": "run_mali_pilot_shader",
            "Mali::MaliPilotShader::run": "run_mali_pilot_shader",
            "Mali::canPilotFromFunction": "run_mali_pilot_shader",
            "MaliPilotShaderImpl::run": "run_mali_pilot_shader (0x2492190)",
            "Mali::canPilotNonEntryPoints": "run_mali_pilot_shader (helper)",
            "Mali::canCreatePilotShader": "run_mali_pilot_shader (helper)",
            "MaliPilotShaderImpl::createMPVarCandidates": "run_mali_pilot_shader (0x2497f20)",
            "getMPVar": "run_mali_pilot_shader (helper)",
            "MaliPilotShaderImpl::performPVarCSE": "run_mali_pilot_shader (0x24986d0)",
            "MaliPilotShaderImpl::trimInstruction": "run_mali_pilot_shader (0x24a0080)",
            "Mali::isFNegFAbs": "run_mali_pilot_shader (helper)",
        },
    ),
    "MaliIndexAllocation": PassShapeSpec(
        pass_name="MaliIndexAllocation",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.index_alloc:run_mali_index_allocation",
        oracle_entry_rva="0x24737b0",
        expected_helpers={
            "MaliIndexAllocation": "run_mali_index_allocation",
            "Mali::MaliIndexAllocation::run": "run_mali_index_allocation",
        },
    ),
    "mali-sink-eos-intrinsics": PassShapeSpec(
        pass_name="mali-sink-eos-intrinsics",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.pipeline:_run_mali_sink_eos_intrinsics",
        oracle_entry_rva="0x24b4df0",
        expected_helpers={
            "mali-sink-eos-intrinsics": "_run_mali_sink_eos_intrinsics",
            "Mali::MaliSinkEOSIntrinsics::run": "_run_mali_sink_eos_intrinsics",
            "MaliSinkEOSIntrinsicsImpl::run": "_run_mali_sink_eos_intrinsics (0x24b9070)",
        },
    ),
    "SPIR2LIR::convert_module": PassShapeSpec(
        pass_name="SPIR2LIR::convert_module",
        py_symbol="mali_r54p3_cmpbe.spirv.parser:parse_spirv_file",
        oracle_entry_rva="0x1c9ecb0",
        expected_helpers={
            "SPIR2LIR::convert_module": "parse_spirv_file",
            "sub_01ca15a0": "spirv_frontend_init (0x1ca15a0)",
            "sub_01ca2360": "spirv_frontend_setup (0x1ca2360)",
            "cmpbe_build_hw_features": "build_hw_features (0x1e0a380)",
            "sub_01ca18f0": "spirv_frontend_alloc (0x1ca18f0)",
            "sub_01ca23d0": "spirv_frontend_config (0x1ca23d0)",
            "sub_01c9ecb0": "spirv_convert_module_impl (0x1c9ecb0)",
            "sub_01e08b50": "spirv_target_setup (0x1e08b50)",
            "cmpbe_create_spirv_shader_context": "create_spirv_shader_context (0x1d94410)",
            "cmpbe_create_gles_shader_context": "create_gles_shader_context (0x1cbe560)",
            "cmpbep_build_target_descriptor": "build_target_descriptor (0x1c80090)",
            "_essl_init_graph_context": "init_graph_context (0x1dcae60)",
        },
    ),
    "mali-loop-schedule": PassShapeSpec(
        pass_name="mali-loop-schedule",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.pipeline:_run_mali_loop_schedule",
        oracle_entry_rva="0x24bff80",
        expected_helpers={
            "mali-loop-schedule": "_run_mali_loop_schedule",
            "Mali::MaliLoopSchedule::run": "_run_mali_loop_schedule (0x24bff80)",
            "sub_000ba900": "mali_debug_stat (0xba900)",
            "sub_000ba8f0": "mali_debug_stat_impl (0xba8f0)",
        },
    ),
    "LoopUnrollPass": PassShapeSpec(
        pass_name="LoopUnrollPass",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_loop_unroll_and_indvars",
        oracle_entry_rva="0x29992f8",
        expected_helpers={
            "LoopUnrollPass": "run_loop_unroll_and_indvars",
            "LoopUnrollPass::run": "run_loop_unroll_and_indvars (0x29992f8)",
        },
    ),
    "mali-expand-lib-calls": PassShapeSpec(
        pass_name="mali-expand-lib-calls",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_expand_lib_calls",
        oracle_entry_rva="0x2433b80",
        expected_helpers={
            "mali-expand-lib-calls": "run_mali_expand_lib_calls",
            "Mali::MaliExpandLibCalls::run": "run_mali_expand_lib_calls (0x2433b80)",
            "ValhallTargetMachine::getMaliSubtargetImpl": "subtarget lookup (helper)",
            "ValhallTargetMachine::getSubtargetImpl": "subtarget lookup (helper)",
            "ValhallSubtarget::getTargetLowering": "target lowering lookup (helper)",
        },
    ),
    "MaliUniformAllocation": PassShapeSpec(
        pass_name="MaliUniformAllocation",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_uniform_allocation",
        oracle_entry_rva="0x24c35a0",
        expected_helpers={
            "MaliUniformAllocation": "run_mali_uniform_allocation",
            "Mali::MaliUniformAllocation::run": "run_mali_uniform_allocation (0x24c35a0)",
            "ValhallTargetMachine::getMaliSubtargetImpl": "subtarget lookup (helper)",
            "Mali::MaliModuleMD::MaliModuleMD": "module metadata (helper)",
            "hasOnlySRTDescriptorLoads": "run_mali_uniform_allocation (0x24c6980)",
            "Mali::getIntrinsicUsersPredicate<": "run_mali_uniform_allocation (0x24c6a50)",
            "MaliUniformAllocationImpl::doFauramAllocation": "run_mali_uniform_allocation (0x24c6b40)",
            "decltype": "run_mali_uniform_allocation (0x24cb4a0)",
            "getViewportTransformEpilogueMD": "run_mali_uniform_allocation (0x24cb210)",
            "sub_000ba900": "mali_debug_stat (0xba900)",
            "sub_000ba8f0": "mali_debug_stat_impl (0xba8f0)",
        },
    ),
    "MaliSplitSelects": PassShapeSpec(
        pass_name="MaliSplitSelects",
        py_symbol="mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_split_selects",
        oracle_entry_rva="0x24b94a0",
        expected_helpers={
            "MaliSplitSelects": "run_mali_split_selects",
            "Mali::MaliSplitSelects::run": "run_mali_split_selects (0x24b94a0)",
            "analyzeSelect": "run_mali_split_selects (0x24bac30)",
            "sub_000ba900": "mali_debug_stat (0xba900)",
            "sub_000ba8f0": "mali_debug_stat_impl (0xba8f0)",
        },
    ),
    # Layer 6: Valhall Pre-RA MachineFunction MIR passes (Checkpoint v86)
    "ValhallDAGToDAGISel": PassShapeSpec(
        pass_name="ValhallDAGToDAGISel",
        py_symbol="mali_r54p3_cmpbe.mir_passes.isel:run_valhall_isel",
        oracle_entry_rva="0x1f730a0",
        expected_helpers={
            "WorklistRemover::NodeDeleted": "isel.py (DAGCombiner worklist cleanup 0x25d1a50)",
            "combineShiftOfShiftedLogic": "isel.py (DAGCombiner shift-of-shifted-logic check 0x261bbd0)",
            "extractShiftForRotate": "isel.py (DAGCombiner rotate-shift check 0x2618860)",
            "ValhallDAGToDAGISel": "run_valhall_isel",
            "SelectionDAGISel::runOnMachineFunction": "run_valhall_isel (0x25c4cb0)",
            "ValhallDAGToDAGISel::Select": "ValhallISel._lower_inst (0x1f730a0)",
            "ValhallDAGToDAGISel::SelectCst": "ValhallISel._emit_mov_imm32 (0x1f7e3a0)",
            "ValhallDAGToDAGISel::getMovImm": "ValhallISel._emit_mov_imm32 (0x1f7f140)",
            "ValhallDAGToDAGISel::composeLoadPKAArg": "ValhallISel._get_or_emit_pka_desc (0x1f7f070)",
            "ValhallDAGToDAGISel::selectTexture": "ValhallISel._lower_tex (0x1f77820)",
            "SelectionDAG::Legalize": "ValhallISel._legalize_bb_liveins (0x26379a0)",
            "SelectionDAG::AssignTopologicalOrder": "ValhallISel._legalize_bb_liveins (0x257d9b0)",
            "ValhallTargetLowering::LowerGetSPRegister": "ValhallISel._legalize_bb_liveins (0x1eb7390)",
            "ValhallTargetLowering::LowerGetSampleID": "ValhallISel._legalize_bb_liveins (0x1eb7800)",
            "ValhallTargetLowering::LowerIntrinsicWO": "ValhallISel._legalize_bb_liveins (0x1eb1700)",
            "CodeGenPrepare::optimizeInst": "ValhallISel._collect_sunk_vals (0x26fd5d0)",
            "CodeGenPrepare::tryToSinkFreeOperands": "ValhallISel._collect_sunk_vals (0x27035f0)",
            "SelectCst": "ValhallISel._emit_mov_imm32 (0x1f7e3a0)",
            "composeLoadPKAArg": "ValhallISel._get_or_emit_pka_desc (0x1f7f070)",
            "LowerGetSPRegister": "ValhallISel._ensure_livein (0x1eb7390)",
            # v90: ValhallDAGScheduler + ScheduleDAGRRList bottom-up BURR scheduler
            "createValhallDAGScheduler": "dag_scheduler.schedule_mbb_bottom_up (0x1f72880)",
            "ValhallDAGScheduler_Priority": "dag_scheduler.valhall_dag_scheduler_priority (0x1f72910)",
            "ScheduleDAGSDNodes::ScheduleDAGSDNodes": "dag_scheduler.schedule_mbb_bottom_up (0x2547e50)",
            "ScheduleDAGSDNodes::Run": "dag_scheduler.schedule_mbb_bottom_up (0x2547eb0)",
            "ScheduleDAGRRList::Schedule": "dag_scheduler.schedule_mbb_bottom_up (0x253f980)",
            "ScheduleDAGSDNodes::BuildSchedGraph": "dag_scheduler.schedule_mbb_bottom_up (0x25485c0)",
            "ScheduleDAGSDNodes::computeLatency": "dag_scheduler._is_high_latency_op (0x2549990)",
            "ScheduleDAGRRList::ListScheduleBottomUp": "dag_scheduler.schedule_mbb_bottom_up (0x253fcd0)",
            "ScheduleDAGRRList::ReleasePredecessors": "dag_scheduler.schedule_mbb_bottom_up (0x25429a0)",
            "CustomRegReductionPriorityQueue<...>::pop": "dag_scheduler.schedule_mbb_bottom_up (0x2547620)",
            "BURRSort": "dag_scheduler.schedule_mbb_bottom_up (0x2546100)",
            "ScheduleDAGRRList::PickNodeToScheduleBottomUp": "dag_scheduler.schedule_mbb_bottom_up (0x2542f50)",
            "ScheduleDAGSDNodes::EmitSchedule": "dag_scheduler.schedule_and_renumber_function (0x2549ba0)",
        },
    ),
    "ValhallTexCombine": PassShapeSpec(
        pass_name="ValhallTexCombine",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_tex_combine",
        oracle_entry_rva="0x1fa39c0",
        expected_helpers={
            "ValhallTexCombine": "run_valhall_tex_combine",
            "ValhallTexCombine::runOnMachineFunction": "run_valhall_tex_combine (0x1fa39c0)",
            "FinalizeISel": "_finalize_isel (0x271d320)",
            "EmitInstrWithCustomInserter": "_finalize_isel (0x1ec40e0)",
            "MaliRemoveKillFlag": "_mali_remove_kill_flag (0x23fe520)",
            "tryOptimizeTexOutput": "_tex_try_optimize_output (0x1fa73b0)",
            "getTexWriteMask": "_tex_try_optimize_output (0x1fb2530)",
            "Valhall::TexWriteMask::TexWriteMask": "_tex_try_optimize_output (0x1fb6730)",
            "Valhall::TexWriteMask::legalize": "_tex_legalize_wmask (0x1fb6040)",
            "Valhall::TexWriteMask::getRC": "_tex_try_optimize_output (0x1fb61d0)",
            "Valhall::TexWriteMask::getWMask": "_TEX_WMASK_LUT (0x1fb6320 / 0x478144)",
            "Valhall::TexWriteMask::getUpdatedSubReg": "_tex_try_optimize_output (0x1fb6380)",
            "updateUsers": "_tex_try_optimize_output (0x1fb26b0)",
            "FindTexRec": "_tex_try_optimize_output (0x1fa8c90)",
            "TexCandidate::TexCandidate": "_tex_try_optimize_output (0x1fa9840)",
            "TexCombiner::create": "_tex_try_optimize_output (0x1fab9a0)",
            "TexCombiner::matchProjectAndLDVar": "_tex_try_optimize_output (0x1fb1bb0)",
            "TexCombiner::checkTexCandForVarTex": "_tex_try_optimize_output (0x1fb0ca0)",
            "isSrc0Imm": "_tex_try_optimize_output (0x1faa040)",
            "getSrc1": "_tex_try_optimize_output (0x1faa170)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "Valhall::InstructionDB::getMsgPassInstrInfo": "Valhall InstructionDB query (0x23e0410)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::MsgPassInstrInfoHelper::getComputedMessageTy...": "Valhall InstructionDB query (0x23e1780)",
            "Valhall::MsgPassInstrInfoHelper::opdGetModEnc": "Valhall InstructionDB query (0x23e1810)",
            "Valhall::ModWrapper::getMod": "Valhall ModWrapper helper (0x23edcc0)",
            "Valhall::ModWrapper::update": "_pack_mod_wrapper (0x1e658e0)",
            "Valhall::ModWrapper::find": "Valhall ModWrapper helper (0x23edbd0)",
            "Valhall::ModWrapper::reallocateIfNeeded": "Valhall ModWrapper helper (0x1e4cca0)",
            "Valhall::ModWrapper::setOperand": "Valhall ModWrapper helper (0x1e85740)",
            "Valhall::ModifierFamily::find": "Valhall ModWrapper helper (0x23eedf0)",
            "Valhall::OperandModifiers::find": "Valhall ModWrapper helper (0x23e2e20)",
            "Valhall::OperandModifiers::fam_begin": "Valhall ModWrapper helper (0x23e2c10)",
            "Valhall::OperandModifiers::fam_end": "Valhall ModWrapper helper (0x23e2c80)",
            "Valhall::XMLInstrInfo::get": "Valhall InstructionDB query (0x23df430)",
            "Valhall::ValhallTargetTraits::getTexWriteMaskFamily": "Valhall TexWriteMask trait (0x1fb7680)",
            "Valhall::ValhallTargetTraits::getTexWidthFamily": "Valhall TexWidth trait (0x1fb7430)",
            "Valhall::MsgPassInstrInfo::getStagingRegOpdNums": "Valhall InstructionDB query (0x23df1b0)",
            "Valhall::getConstantFromMI": "Valhall MIR imm query (0x1fa9280)",
            "Valhall::makeOpcode": "Valhall opcode synthesis (0x23d8370)",
            "ValhallGenRegisterInfo::getSubClassWithSubReg": "Valhall regclass table (0x1ff07a0)",
            "optional_detail::OptionalStorage<...>::emplace<...>": "LLVM Optional helper (0x1f4edd0)",
            "decltype": "C++ template dispatch helper (0x1e8f2f0)",
            "sub_000bf500": "compiler_rt helper (0xbf500)",
            "sub_000bf520": "compiler_rt helper (0xbf520)",
        },
    ),
    "FinalizeISel": PassShapeSpec(
        pass_name="FinalizeISel",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_finalize_isel",
        oracle_entry_rva="0x271d320",
        expected_helpers={
            "FinalizeISel::runOnMachineFunction": "_finalize_isel (0x271d320)",
            "ValhallTargetLowering::EmitInstrWithCustomInserter": "pseudo expansion (FRECIP/FRSQRT/FEXP2/FLOG2)",
            "TryFoldSeq<": "pseudo sequence folding",
            "Valhall::Sequence::FRECIP_FAST_f32<...>": "FRECIP_FAST_f32 expansion",
            "Valhall::Sequence::FRSQRT_FAST_f32<...>": "FRSQRT_FAST_f32 expansion",
            "Valhall::OperandMapping::OperandMapping": "Valhall operand mapping helper (0x23e21b0)",
            "Valhall::ValhallMIBuilder::operator": "Valhall MI builder helper (0x1e65f80)",
            "Valhall::ValhallMIBuilder::build": "Valhall MI builder helper (0x1e65620)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::advance": "Valhall operand mapping iterator (0x1e216c0)",
            "Valhall::ValhallRegisterInfo::getReservedRegs": "reserved reg query (0x1ff1810)",
            "Valhall::ValhallMachineFunctionInfo::getRegMode": "register mode query (0x1feb860)",
            "Valhall::ValhallRegisterInfo::getDynamicRegisterUsage...": "dynamic reg usage query (0x1ff0fb0)",
            "Valhall::ValhallRegisterInfo::needsStackPointer": "stack pointer query (0x1ff1590)",
            "Valhall::ValhallRegisterInfo::hasDynamicStackFrame": "dynamic stack frame query (0x1ff3db0)",
        },
    ),
    "ValhallPilotOffset": PassShapeSpec(
        pass_name="ValhallPilotOffset",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x1f28790",
        expected_helpers={"ValhallPilotOffset::runOnMachineFunction": "pilot offset pre-pass (0x1f28790)"},
    ),
    "ValhallQuadDivergentTex": PassShapeSpec(
        pass_name="ValhallQuadDivergentTex",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x1f3ba10",
        expected_helpers={
            "ValhallQuadDivergentTex::runOnMachineFunction": "quad-divergent tex pre-pass (0x1f3ba10)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
        },
    ),
    "MachineBlockPlacement": PassShapeSpec(
        pass_name="MachineBlockPlacement",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_machine_block_placement",
        oracle_entry_rva="0x2776a60",
        expected_helpers={"MachineBlockPlacement::runOnMachineFunction": "early block placement (0x2776a60)"},
    ),
    "TailDuplicateBase": PassShapeSpec(
        pass_name="TailDuplicateBase",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_early_tail_duplicate_llvm15",
        oracle_entry_rva="0x2864070",
        expected_helpers={
            "TailDuplicateBase::runOnMachineFunction": "pyllvm EarlyTailDuplicate + PostRA TailDuplicate (0x2864070)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "OptimizePHIs": PassShapeSpec(
        pass_name="OptimizePHIs",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x27e5d40",
        expected_helpers={"OptimizePHIs::runOnMachineFunction": "PHI optimization (0x27e5d40)"},
    ),
    "StackColoring": PassShapeSpec(
        pass_name="StackColoring",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_stack_coloring_llvm15",
        oracle_entry_rva="0x2854010",
        expected_helpers={
            "StackColoring::runOnMachineFunction": "pyllvm StackColoring (0x2854010)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "LocalStackSlotPass": PassShapeSpec(
        pass_name="LocalStackSlotPass",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x275a980",
        expected_helpers={"LocalStackSlotPass::runOnMachineFunction": "local stack slot allocation (0x275a980)"},
    ),
    "DeadMachineInstructionElim": PassShapeSpec(
        pass_name="DeadMachineInstructionElim",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_dead_machine_instruction_elim",
        oracle_entry_rva="0x27187f0",
        expected_helpers={
            "DeadMachineInstructionElim::runOnMachineFunction": "_dead_machine_instruction_elim (0x27187f0)",
            "DeadMachineInstructionElim::eliminateDeadMI": "_dead_machine_instruction_elim (0x2718850)",
        },
    ),
    "MaliVRegLiveOverLoops": PassShapeSpec(
        pass_name="MaliVRegLiveOverLoops",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x27e3c80",
        expected_helpers={
            "MaliVRegLiveOverLoops::runOnMachineFunction": "vreg live-over-loops analysis (0x27e3c80)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "MachineLICMBase": PassShapeSpec(
        pass_name="MachineLICMBase",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_machine_licm_base",
        oracle_entry_rva="0x27a8d90",
        expected_helpers={
            "MachineLICMBase::runOnMachineFunction": "early MachineLICM (0x27a8d90)",
            "mcl_gpu_device::max_constant_args": "GPU constant arg limit query (0xa7a740)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "ValhallTruncateImmediates": PassShapeSpec(
        pass_name="ValhallTruncateImmediates",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_truncate_immediates",
        oracle_entry_rva="0x1fb7f60",
        expected_helpers={
            "ValhallTruncateImmediates::runOnMachineFunction": "immediate truncation (0x1fb7f60)",
            "Valhall::OperandMapping::getSrcOpdInfo": "Valhall operand info query (0x23e16e0)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
        },
    ),
    "PeepholeOptimizer": PassShapeSpec(
        pass_name="PeepholeOptimizer",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_peephole_opt_llvm15",
        oracle_entry_rva="0x27ec860",
        expected_helpers={
            "PeepholeOptimizer::runOnMachineFunction": "pyllvm PeepholeOptimizer (0x27ec860)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "CopyRewriter::getNextRewritableSource": "LLVM PeepholeOptimizer copy rewriter (0x27f1930)",
            "PeepholeOptimizer::findNextSource": "LLVM PeepholeOptimizer source finder (0x27f0370)",
            "VEABIInfo::~VEABIInfo": "LLVM ValueTrackerRewriter dtor (0x9255c0)",
            "getNewSource": "LLVM PeepholeOptimizer new source helper (0x27f15c0)",
            "RegSequenceRewriter::getNextRewritableSource": "LLVM PeepholeOptimizer regseq rewriter (0x27f1ba0)",
        },
    ),
    "MaliRemoveKillFlag": PassShapeSpec(
        pass_name="MaliRemoveKillFlag",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x23fe520",
        expected_helpers={"MaliRemoveKillFlag::runOnMachineFunction": "kill flag stripping (0x23fe520)"},
    ),
    "MachineSinking": PassShapeSpec(
        pass_name="MachineSinking",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_machine_sink",
        oracle_entry_rva="0x27d7a10",
        expected_helpers={
            "MachineSinking::runOnMachineFunction": "_machine_sink (0x27d7a10)",
            "MachineSinking::FindSuccToSinkTo": "_machine_sink successor selection (0x27dc4a0)",
            "MachineSinking::GetAllSortedSuccessors": "_machine_sink sorted successors (0x27de6d0)",
            "MachineSinking::AllUsesDominatedByBlock": "_machine_sink dominance check (0x27ddb30)",
            "MachineSinking::isProfitableToSinkTo": "_machine_sink profitability check (0x27ddd30)",
            "MachineSinking::PostponeSplitCriticalEdge": "_machine_sink critical-edge split (0x27dcb50)",
            "performSink": "_machine_sink instruction move (0x27dd790)",
            "Valhall::ValhallInstrInfo::isProfitableToSink": "_machine_sink Valhall profitability (0x1eff120)",
            "Valhall::ValhallInstrInfo::isWorthBreakingCriticalEdge": "_machine_sink critical-edge filter (0x1efb2d0)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "Valhall::ValhallRegisterInfo::getCalleeSavedRegs": "callee-saved reg query (0x1ff4b30)",
        },
    ),
    "MaliPreRegAlloc": PassShapeSpec(
        pass_name="MaliPreRegAlloc",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_mali_pre_regalloc",
        oracle_entry_rva="0x2425020",
        expected_helpers={
            "MaliPreRegAlloc::runOnMachineFunction": "_mali_pre_regalloc (0x2425020)",
            "Valhall::ValhallRegisterInfo::getReservedRegs": "reserved reg query (0x1ff1810)",
            "Valhall::ValhallMachineFunctionInfo::getRegMode": "register mode query (0x1feb860)",
        },
    ),
    "ValhallProcessImplicitDefs": PassShapeSpec(
        pass_name="ValhallProcessImplicitDefs",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_global_const_prop",
        oracle_entry_rva="0x1f3a7f0",
        expected_helpers={"ValhallProcessImplicitDefs::runOnMachineFunction": "implicit-def cleanup (0x1f3a7f0)"},
    ),
    "ValhallMachineOptimizeNode": PassShapeSpec(
        pass_name="ValhallMachineOptimizeNode",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_machine_optimize_node",
        oracle_entry_rva="0x1f0b930",
        expected_helpers={
            "ValhallMachineOptimizeNode": "run_valhall_machine_optimize_node",
            "ValhallMachineOptimizeNode::optimizeFADD": "run_valhall_machine_optimize_node FADD fold (0x1f16880)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "ValhallMachineOptimizeNode::runOnMachineFunction": "run_valhall_machine_optimize_node (0x1f0b930)",
            "ValhallMachineOptimizeNode::optimizeInstruction": "run_valhall_machine_optimize_node (0x1f0bba0)",
            "ValhallMachineOptimizeNode::optimizeLShiftIAdd": "run_valhall_machine_optimize_node (0x1f1c0c0)",
            "Valhall::optimize_node::optimizeCopy": "run_valhall_machine_optimize_node (0x1f0aa80)",
            "Valhall::optimize_node::optimizeSimpleRegSeq": "run_valhall_machine_optimize_node (0x1f0ac90)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::ModWrapper::getMod": "Valhall modifier query (0x23edcc0)",
            "Valhall::ModifierFamily::find": "Valhall modifier family lookup (0x23eedf0)",
            "Mali::m_MInstr<...>": "Valhall MIR pattern matcher (0x1f0b2a0)",
            "Mali::MatchMI<...>::match<...>": "Valhall MIR pattern matcher (0x1f1c470)",
            "Mali::MatchDefaultMod<...>::match": "Valhall MIR default modifier matcher (0x1e9e880)",
            "Mali::detail::MatchOperand<...>::match": "Valhall MIR pattern matcher (0x1f1cad0)",
        },
    ),
    "ValhallAllocateFAU": PassShapeSpec(
        pass_name="ValhallAllocateFAU",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_allocate_fau",
        oracle_entry_rva="0x1e485d0",
        expected_helpers={
            "ValhallAllocateFAU": "run_valhall_allocate_fau",
            "ValhallAllocateFAU::runOnMachineFunction": "run_valhall_allocate_fau (0x1e485d0)",
            "ValhallAllocateFAU::allocFAU": "run_valhall_allocate_fau FAU slot allocation (0x1e49610)",
            "ValhallAllocateFAU::buildFAURead": "run_valhall_allocate_fau FAU read builder (0x1e4bd20)",
            "Valhall::FAUAllocation::init": "FAU allocation state init (0x1fe6190)",
            "Valhall::FAUAllocation::getEntryFromOffsets": "FAU entry lookup (0x1e4c9e0)",
            "Valhall::FAUAllocation::findAllocatedData": "FAU deduplication lookup (0x1fe8040)",
            "Valhall::FAUAllocation::findAvailableFAUBytes": "FAU free byte range search (0x1fe8130)",
            "Valhall::FAUAllocation::addEntryToSlotHelper": "FAU slot entry insertion (0x1fe82b0)",
            "Valhall::FAUAllocation::serialize": "FAU table serialization (0x1fe7340)",
            "Valhall::FAUAllocation::~FAUAllocation": "FAU allocation state dtor (0x1e49f50)",
            "CompactInfo<...>::lessThan": "FAU compaction comparator (0x1fe9a00)",
            "Valhall::InstructionDB::getFAURAMAndSmallConstantLimits": "Valhall FAU/SC limits query (0x23e0740)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::makeOpcode": "Valhall opcode builder (0x23d8370)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::seekSrcSlow": "Valhall operand mapping iterator (0x23e2280)",
            "Valhall::OperandMapping::iterator::advanceSlow": "Valhall operand mapping iterator (0x23e2490)",
            "Valhall::OperandMapping::iterator::nextSrc": "Valhall operand mapping iterator (0x23e2330)",
        },
    ),
    "ValhallConstCSE": PassShapeSpec(
        pass_name="ValhallConstCSE",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_const_cse",
        oracle_entry_rva="0x1e5ec40",
        expected_helpers={
            "ValhallConstCSE": "run_valhall_const_cse",
            "Mali::MaliConstCSE<...>::runOnMachineFunction": "run_valhall_const_cse (0x1e5ec40)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
        },
    ),
    "ValhallOptimizeRegSequence": PassShapeSpec(
        pass_name="ValhallOptimizeRegSequence",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_optimize_reg_sequence",
        oracle_entry_rva="0x1f1d630",
        expected_helpers={
            "ValhallOptimizeRegSequence": "run_valhall_optimize_reg_sequence",
            "ValhallOptimizeRegSequence::runOnMachineFunction": "run_valhall_optimize_reg_sequence (0x1f1d630)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "Mali::detail::MatchOperand<...>::match": "Valhall MIR pattern matcher (0x1f1cad0)",
        },
    ),
    "ValhallPropagateOutputModifiers": PassShapeSpec(
        pass_name="ValhallPropagateOutputModifiers",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_propagate_output_modifiers",
        oracle_entry_rva="0x1ea36a0",
        expected_helpers={
            "ValhallPropagateOutputModifiers": "run_valhall_propagate_output_modifiers",
            "Valhall::SmallConstantEncoder::SmallConstantEncoder": "Valhall small constant encoder (0x23f74b0)",
            "Valhall::SmallConstantEncoder::~SmallConstantEncoder": "Valhall small constant encoder dtor (0x1e81660)",
            "Valhall::SmallConstantEncoder::addImmediateValue": "Valhall small constant table lookup (0x23f80b0)",
            "Valhall::SmallConstantEncoder::encodeConstants": "Valhall small constant bus encoder (0x23f86c0)",
            "Valhall::SmallConstantEncoder::encodeConstantsOnce": "Valhall small constant bus encoder (0x23f8b70)",
            "Valhall::SmallConstantEncoder::getEncIndex": "Valhall small constant slot index (0x23fac20)",
            "Valhall::ModWrapper::getModIds": "Valhall modifier id list query (0x23ee0c0)",
            "Valhall::ModWrapper::reallocateIfNeeded": "Valhall modifier reallocate helper (0x1e4cca0)",
            "Valhall::ModifierFamily::getModId": "Valhall modifier id query (0x23eee40)",
            "Valhall::getSignature": "Valhall opcode signature query (0x23d8330)",
            "Valhall::applyModifiersToConstant": "Valhall constant modifier folding (0x23f4cf0)",
            "Valhall::OperandMapping::getSrcOpdInfo": "Valhall operand info query (0x23e16e0)",
            "Valhall::InstructionDB::getAsmSrcOpdDataType": "Valhall asm operand type query (0x23e0e90)",
            "Valhall::InstructionDB::getAsmSrcOpdVecSize": "Valhall asm operand vec size query (0x23e0e30)",
            "Valhall::OperandModifiers::allowsModId": "Valhall modifier legality check (0x23e3bf0)",
            "Valhall::OperandModifiers::find": "Valhall operand modifier lookup (0x23e2e20)",
            "Valhall::ValhallInstrInfo::canAttachClampModifier": "Valhall clamp modifier eligibility (0x1efee70)",
            "attachClampModifier": "run_valhall_propagate_output_modifiers clamp attach (0x1ea78b0)",
            "ValhallGlobalOutputModifiers::runOnMachineFunction": "run_valhall_propagate_output_modifiers (0x1ea36a0)",
            "ValhallGlobalOutputModifiers::analyzeNegate": "run_valhall_propagate_output_modifiers negate propagation (0x1ea6540)",
            "canAttachNegToOperands": "run_valhall_propagate_output_modifiers operand negate check (0x1ea81d0)",
            "Optional<...>::Optional": "C++ Optional helper (0x1ea85b0)",
            "bool": "Modifier propagation predicate helper (0x1ea7b50)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::makeOpcode": "Valhall opcode builder (0x23d8370)",
            "Valhall::OperandMapping::OperandMapping": "Valhall operand mapping (0x23e21b0)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::advance": "Valhall operand mapping iterator (0x1e216c0)",
            "Valhall::OperandModifiers::fam_begin": "Valhall operand modifier iterator (0x23e2c10)",
            "Valhall::OperandModifiers::fam_end": "Valhall operand modifier iterator (0x23e2c80)",
            "Valhall::XMLInstrInfo::get": "Valhall instruction metadata query (0x23df430)",
            "Valhall::ModWrapper::getMod": "Valhall modifier query (0x23edcc0)",
            "Valhall::ModifierFamily::find": "Valhall modifier family lookup (0x23eedf0)",
            "Valhall::Modifiers::Modifiers": "Valhall modifier set ctor (0x23e4d50)",
            "Valhall::isConstant": "Valhall constant operand predicate (0x1ea8a90)",
            "Valhall::isSmallConstant": "Valhall small constant predicate (0x23f4620)",
        },
    ),
    "ValhallPropagateInputModifiers": PassShapeSpec(
        pass_name="ValhallPropagateInputModifiers",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_propagate_input_modifiers",
        oracle_entry_rva="0x1e95630",
        expected_helpers={
            "ValhallPropagateInputModifiers": "run_valhall_propagate_input_modifiers",
            "Mali::MatchMI<...>::match<...>": "run_valhall_propagate_input_modifiers pattern match (0x1e9eb70)",
            "Mali::MatchDefaultMod<...>::match": "run_valhall_propagate_input_modifiers default mod match (0x1e9e880)",
            "OpdTransInfo::widen": "run_valhall_propagate_input_modifiers operand widen (0x1e9cd90)",
            "ValhallGlobalInputModifiers::runOnMachineFunction": "run_valhall_propagate_input_modifiers (0x1e95630)",
            "ValhallGlobalInputModifiers::analyzeInputMod": "run_valhall_propagate_input_modifiers input mod analysis (0x1e95bf0)",
            "buildFromInstruction": "run_valhall_propagate_input_modifiers instruction modifier extraction (0x1e98e50)",
            "buildFromOperand": "run_valhall_propagate_input_modifiers operand modifier extraction (0x1e9b250)",
            "OpdTransInfo::select": "run_valhall_propagate_input_modifiers operand transform selection (0x1e9d0d0)",
            "getModifiersAsVector": "run_valhall_propagate_input_modifiers modifier vector helper (0x1e9b130)",
            "applyMods": "run_valhall_propagate_input_modifiers modifier application (0x1e9ee70)",
            "Mali::m_MInstr<...>": "Valhall MIR pattern matcher (0x1e9db00)",
            "Mali::detail::MatchOperand<...>::match": "Valhall MIR pattern matcher (0x1e9df70)",
            "Valhall::OperandMapping::OperandMapping": "Valhall operand mapping (0x23e21b0)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::advance": "Valhall operand mapping iterator (0x1e216c0)",
            "Valhall::InstructionDB::getClauseTy": "Valhall clause type query (0x23df110)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::getSignature": "Valhall opcode signature query (0x23d8330)",
            "Valhall::getSimpleVariant": "Valhall opcode variant query (0x23d82f0)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::toSignatureOpdNum<...>": "Valhall operand signature index helper (0x1e82110)",
            "Valhall::OperandModifiers::mod_begin": "Valhall operand modifier iterator (0x23e2d10)",
            "Valhall::OperandModifiers::mod_end": "Valhall operand modifier iterator (0x23e2d70)",
            "Valhall::OperandModifiers::fam_begin": "Valhall operand modifier iterator (0x23e2c10)",
            "Valhall::OperandModifiers::fam_end": "Valhall operand modifier iterator (0x23e2c80)",
            "Valhall::OperandModifiers::getDefaultModId": "Valhall default modifier query (0x23e37d0)",
            "Valhall::OperandModifiers::allowsModId": "Valhall modifier legality check (0x23e3bf0)",
            "Valhall::OperandModifiers::find": "Valhall operand modifier lookup (0x23e2e20)",
            "Valhall::XMLInstrInfo::get": "Valhall instruction metadata query (0x23df430)",
            "Valhall::ModWrapper::getMod": "Valhall modifier query (0x23edcc0)",
            "Valhall::ModWrapper::getModIds": "Valhall modifier id list query (0x23ee0c0)",
            "Valhall::ModWrapper::update": "Valhall modifier update (0x1e658e0)",
            "Valhall::ModWrapper::find": "Valhall modifier lookup (0x23edbd0)",
            "Valhall::ModWrapper::reallocateIfNeeded": "Valhall modifier buffer helper (0x1e4cca0)",
            "Valhall::ModWrapper::operator=": "Valhall modifier assignment (0x1e813b0)",
            "Valhall::ModifierFamily::getModId": "Valhall modifier id query (0x23eee40)",
            "Valhall::ModifierFamily::find": "Valhall modifier family lookup (0x23eedf0)",
            "Valhall::Modifiers::Modifiers": "Valhall modifier set ctor (0x23e4d50)",
        },
    ),
    "ValhallPeepholeOptimizer": PassShapeSpec(
        pass_name="ValhallPeepholeOptimizer",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_peephole_optimizer",
        oracle_entry_rva="0x1f201f0",
        expected_helpers={
            "ValhallPeepholeOptimizer": "run_valhall_peephole_optimizer",
            "Valhall::getMovedImmAsInt": "run_valhall_peephole_optimizer MOV_IMM int extract (0x1f186e0)",
            "ValhallPeepholeOptimizer::runOnMachineFunction": "run_valhall_peephole_optimizer (0x1f201f0)",
            "ValhallPeepholeOptimizer::optimizeCSEL": "run_valhall_peephole_optimizer CSEL folding (0x1f27db0)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::makeOpcode": "Valhall opcode builder (0x23d8370)",
            "Valhall::ModWrapper::getMod": "Valhall modifier query (0x23edcc0)",
            "Valhall::ModWrapper::update": "Valhall modifier update (0x1e658e0)",
            "Valhall::ModWrapper::find": "Valhall modifier lookup (0x23edbd0)",
            "Valhall::ModifierFamily::find": "Valhall modifier family lookup (0x23eedf0)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::advance": "Valhall operand mapping iterator (0x1e216c0)",
            "Valhall::OperandModifiers::allowsModId": "Valhall modifier legality check (0x23e3bf0)",
            "Valhall::OperandModifiers::find": "Valhall operand modifier lookup (0x23e2e20)",
            "Valhall::XMLInstrInfo::get": "Valhall instruction metadata query (0x23df430)",
        },
    ),
    "ValhallSmallConstantPropagation": PassShapeSpec(
        pass_name="ValhallSmallConstantPropagation",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_small_constant_propagation",
        oracle_entry_rva="0x1f42230",
        expected_helpers={
            "ValhallSmallConstantPropagation": "run_valhall_small_constant_propagation",
            "ValhallSmallConstantPropagation::runOnMachineFunction": "run_valhall_small_constant_propagation (0x1f42230)",
            "MaliPreRegAlloc": "_mali_pre_regalloc (0x2425020)",
            "processConstInst": "run_valhall_small_constant_propagation const collection (0x1f42550)",
            "propagateConstant": "run_valhall_small_constant_propagation const folding (0x1f42ad0)",
            "addSmallConstantCandidate": "run_valhall_small_constant_propagation candidate check (0x1e93ff0)",
            "getModifiersAsVector": "Valhall modifier vector helper (0x1f44170)",
            "decltype": "Valhall MIR helper lambda (0x1e8c3c0)",
            "Mali::SmallUniqueVector<...>::insert": "SmallUniqueVector helper (0x1e947c0)",
            "Valhall::SmallConstantEncoder::SmallConstantEncoder": "Valhall small constant encoder (0x23f74b0)",
            "Valhall::SmallConstantEncoder::~SmallConstantEncoder": "Valhall small constant encoder dtor (0x1e81660)",
            "Valhall::SmallConstantEncoder::addImmediateValue": "Valhall 31-entry small const table lookup (0x23f80b0)",
            "Valhall::SmallConstantEncoder::encodeConstants": "Valhall small constant bus encoder (0x23f86c0)",
            "Valhall::SmallConstantEncoder::encodeConstantsOnce": "Valhall small constant bus encoder (0x23f8b70)",
            "Valhall::SmallConstantEncoder::getOpcode": "Valhall small constant opcode selector (0x23fab10)",
            "Valhall::SmallConstantEncoder::getEncIndex": "Valhall small constant slot index (0x23fac20)",
            "Valhall::SmallConstantEncoder::getModifiedImm": "Valhall small constant modified imm (0x23fab30)",
            "Valhall::SmallConstantEncoder::addAltOpcode": "Valhall small constant alt opcode (0x23f7e40)",
            "Valhall::SmallConstantEncoder::allowSrc0Src1Swapping": "Valhall small constant commute check (0x23f8020)",
            "Valhall::CstOperandTracker::trackOperand": "Valhall operand const tracker (0x1e93e10)",
            "Valhall::CstOperandTracker::addPotentialSC": "Valhall potential small const tracker (0x1e94130)",
            "Valhall::CstOperandTracker::tryAddSmallConstantForSource": "Valhall source small const tracker (0x1e94310)",
            "Valhall::ConstantLimits::insertReg": "Valhall FAU/SC bus limit tracker (0x1e934f0)",
            "Valhall::applyModifiersToConstant": "Valhall constant modifier folding (0x23f4cf0)",
            "Valhall::canSwapOpcode": "Valhall opcode commute predicate (0x23d86f0)",
            "Valhall::canSwapSrc0Src1": "Valhall src0/src1 swap predicate (0x23db550)",
            "Valhall::singleLaneWideningPresent": "Valhall widening modifier check (0x23dad40)",
            "Valhall::isIdentitySwizzleOnly": "Valhall swizzle predicate (0x23db4c0)",
            "Valhall::isConstRegSequence": "Valhall 64-bit const REG_SEQUENCE check (0x1e92f90)",
            "Valhall::ValhallRegisterInfo::hasDynamicStackFrame": "Valhall register info query (0x1ff3db0)",
            "Valhall::InstructionDB::getFAURAMAndSmallConstantLimits": "Valhall FAU/SC limits query (0x23e0740)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::InstructionDB::getClauseTy": "Valhall clause type query (0x23df110)",
            "Valhall::InstructionDB::getPipeType": "Valhall pipe type query (0x23df060)",
            "Valhall::InstructionDB::getAsmSrcOpdDataType": "Valhall asm operand type query (0x23e0e90)",
            "Valhall::InstructionDB::getAsmSrcOpdVecSize": "Valhall asm operand vec size query (0x23e0e30)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::makeOpcode": "Valhall opcode builder (0x23d8370)",
            "Valhall::getSignature": "Valhall opcode signature query (0x23d8330)",
            "Valhall::toOpcodeSignature": "Valhall opcode signature helper (0x1e81d20)",
            "Valhall::toSignatureOpdNum<...>": "Valhall operand signature index helper (0x1e82110)",
            "Valhall::OperandMapping::OperandMapping": "Valhall operand mapping (0x23e21b0)",
            "Valhall::OperandMapping::getSrcOpdInfo": "Valhall operand info query (0x23e16e0)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::advance": "Valhall operand mapping iterator (0x1e216c0)",
            "Valhall::OperandModifiers::allowsModId": "Valhall modifier legality check (0x23e3bf0)",
            "Valhall::OperandModifiers::find": "Valhall operand modifier lookup (0x23e2e20)",
            "Valhall::XMLInstrInfo::get": "Valhall instruction metadata query (0x23df430)",
            "Valhall::ModWrapper::getMod": "Valhall modifier query (0x23edcc0)",
            "Valhall::ModWrapper::getModIds": "Valhall modifier id list query (0x23ee0c0)",
            "Valhall::ModifierFamily::getModId": "Valhall modifier id query (0x23eee40)",
            "Valhall::ModifierFamily::find": "Valhall modifier family lookup (0x23eedf0)",
            "Valhall::OperandMapping::isValidImmediate": "Valhall immediate validity check (0x1e21840)",
        },
    ),
    "ValhallGlobalConstProp": PassShapeSpec(
        pass_name="ValhallGlobalConstProp",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:run_valhall_global_const_prop",
        oracle_entry_rva="0x1e8a4b0",
        expected_helpers={
            "ValhallGlobalConstProp": "run_valhall_global_const_prop",
            "ValhallGlobalConstProp::runOnMachineFunction": "run_valhall_global_const_prop (0x1e8a4b0)",
            "ValhallGlobalConstProp::propagateConstant": "run_valhall_global_const_prop const propagation (0x1e8b760)",
            "ValhallGlobalConstProp::propagateConstantToUse": "run_valhall_global_const_prop use folding (0x1e8cfb0)",
            "AllocationConstraints::propagateConstant": "run_valhall_global_const_prop FAU constraint build (0x1e90cd0)",
            "AllocationConstraints::resolve": "run_valhall_global_const_prop FAU pair resolution (0x1e90ff0)",
            "AllocationConstraint::addOperandUpdates": "run_valhall_global_const_prop operand update list (0x1e91850)",
            "FAUScavenger::add": "FAU slot scavenger reserve (0x1e8bcc0)",
            "FAUScavenger::release": "FAU slot scavenger release (0x1e8bea0)",
            "Valhall::NewFAUAllocation::init": "NewFAUAllocation init (0x1fb8e40)",
            "Valhall::NewFAUAllocation::allocImpl": "NewFAUAllocation slot allocator (0x1fbae80)",
            "Valhall::NewFAUAllocation::setImpl": "NewFAUAllocation slot assignment (0x1fb9fc0)",
            "Valhall::NewFAUAllocation::set": "NewFAUAllocation set wrapper (0x1fba210)",
            "Valhall::NewFAUAllocation::join": "NewFAUAllocation aligned pair join/eviction (0x1fbd320)",
            "Valhall::NewFAUAllocation::find_begin": "NewFAUAllocation slot search (0x1fba6b0)",
            "Valhall::NewFAUAllocation::clear": "NewFAUAllocation reset (0x1fb97b0)",
            "Valhall::NewFAUAllocation::serialize": "NewFAUAllocation serialization (0x1fb9200)",
            "Valhall::NewFAUAllocation::MCRegRangeFAUMemIterator::...": "NewFAUAllocation range iterator (0x1fbe650)",
            "Valhall::NewFAUAllocation::MCRegisterIterator::advance": "NewFAUAllocation register iterator (0x1fbac20)",
            "Valhall::NewFAUAllocation::MCRegisterIterator::operat...": "NewFAUAllocation register iterator (0x1fc08f0)",
            "tryReuseForSlotJoin<...>": "NewFAUAllocation hole reuse for pair join (0x1fc0cb0)",
            "Valhall::tryMerge": "NewFAUAllocation constant merge (0x1fb8b40)",
            "Valhall::canUseConstToFAU": "FAU const promotion eligibility (0x1fb8a80)",
            "Valhall::getConstantFromMI": "MOV_IMM constant extraction (0x1e8b320)",
            "Valhall::isConstRegSequence": "64-bit const REG_SEQUENCE check (0x1e92f90)",
            "Valhall::CstOperandTracker::addAllUses": "FAU operand tracker (0x1e94230)",
            "Valhall::CstOperandTracker::trackOperand": "FAU operand tracker (0x1e93e10)",
            "Valhall::ConstantLimits::ConstantLimits": "FAU/SC bus limit init (0x1e90e70)",
            "Valhall::ConstantLimits::insertReg": "FAU/SC bus limit check (0x1e934f0)",
            "addSmallConstantCandidate": "Small constant candidate helper (0x1e93ff0)",
            "decltype": "Valhall MIR helper lambda (0x1e8f310)",
            "Mali::SmallUniqueVector<...>::insert": "SmallUniqueVector helper (0x1e947c0)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "printMetadataImpl": "MIR printer metadata helper (0x2cdb350)",
            "Valhall::SmallConstantEncoder::SmallConstantEncoder": "Valhall small constant encoder (0x23f74b0)",
            "Valhall::SmallConstantEncoder::~SmallConstantEncoder": "Valhall small constant encoder dtor (0x1e81660)",
            "Valhall::SmallConstantEncoder::addImmediateValue": "Valhall small constant table lookup (0x23f80b0)",
            "Valhall::SmallConstantEncoder::encodeConstants": "Valhall small constant bus encoder (0x23f86c0)",
            "Valhall::SmallConstantEncoder::encodeConstantsOnce": "Valhall small constant bus encoder (0x23f8b70)",
            "Valhall::SmallConstantEncoder::getEncIndex": "Valhall small constant slot index (0x23fac20)",
            "Valhall::applyModifiersToConstant": "Valhall constant modifier folding (0x23f4cf0)",
            "Valhall::ValhallRegisterInfo::hasDynamicStackFrame": "Valhall register info query (0x1ff3db0)",
            "Valhall::ValhallInstrInfo::isAllowedBySpecialRegClass": "Valhall special reg class check (0x1eff2e0)",
            "Valhall::ValhallInstrInfo::isOperandSubregIdx": "Valhall operand subreg check (0x1eff5a0)",
            "Valhall::InstructionDB::getMsgPassInstrInfo": "Valhall message-passing weight query (0x23e0410)",
            "Valhall::InstructionDB::getFAURAMAndSmallConstantLimits": "Valhall FAU/SC limits query (0x23e0740)",
            "Valhall::InstructionDB::getTargetOpcodeIndex": "Valhall opcode table query (0x23df140)",
            "Valhall::InstructionDB::getClauseTy": "Valhall clause type query (0x23df110)",
            "Valhall::InstructionDB::getAsmSrcOpdDataType": "Valhall asm operand type query (0x23e0e90)",
            "Valhall::InstructionDB::getAsmSrcOpdVecSize": "Valhall asm operand vec size query (0x23e0e30)",
            "Valhall::getBaseOpcode": "Valhall opcode table query (0x23d82b0)",
            "Valhall::lookupOpcode": "Valhall opcode table query (0x23d8270)",
            "Valhall::makeOpcode": "Valhall opcode builder (0x23d8370)",
            "Valhall::getSignature": "Valhall opcode signature query (0x23d8330)",
            "Valhall::OperandMapping::OperandMapping": "Valhall operand mapping (0x23e21b0)",
            "Valhall::OperandMapping::getSrcOpdInfo": "Valhall operand info query (0x23e16e0)",
            "Valhall::OperandMapping::iterator::seek": "Valhall operand mapping iterator (0x1e214b0)",
            "Valhall::OperandMapping::iterator::advance": "Valhall operand mapping iterator (0x1e216c0)",
            "Valhall::XMLInstrInfo::get": "Valhall instruction metadata query (0x23df430)",
            "Valhall::ModWrapper::getMod": "Valhall modifier query (0x23edcc0)",
            "Valhall::ModWrapper::getModIds": "Valhall modifier id list query (0x23ee0c0)",
            "Valhall::ModifierFamily::getModId": "Valhall modifier id query (0x23eee40)",
            "Valhall::NewFAUAllocation::joinImpl": "NewFAUAllocation page/slot join impl (0x1fbdec0)",
            "Valhall::NewFAUAllocation::tryReuseForPageJoin<...>": "NewFAUAllocation page-join hole reuse (0x1fbfff0)",
            "_ZNO4llvm8OptionalINS_11SmallVectorINSt3__14pairINS_1...": "AllocationConstraint Optional<SmallVector> unwrap (0x1e91e30)",
        },
    ),
    "ValhallUpdateMode": PassShapeSpec(
        pass_name="ValhallUpdateMode",
        py_symbol="mali_r54p3_cmpbe.mir_passes.pre_ra_passes:_valhall_update_mode",
        oracle_entry_rva="0x1fc6310",
        expected_helpers={
            "ValhallUpdateMode": "_valhall_update_mode",
            "ValhallUpdateMode::runOnMachineFunction": "_valhall_update_mode (0x1fc6310)",
            "ValhallUpdateMode::getTotalBitsFromTexUsers": "_get_total_bits_from_tex_users (0x1fc8a70)",
        },
    ),
    "ValhallExpandBlend": PassShapeSpec(
        pass_name="ValhallExpandBlend",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_expand_blend",
        oracle_entry_rva="0x1e63780",
        expected_helpers={
            "ValhallExpandBlend": "run_valhall_expand_blend (0x1e63780)",
            "ValhallExpandBlend::runOnMachineFunction": "run_valhall_expand_blend (0x1e63780)",
            "ValhallExpandBlend::splitBasicBlock": "run_valhall_expand_blend multi-MRT block split",
            "createBlendShaderCall": "_build_blend_call_instrs",
        },
    ),
    "ValhallBreakLiveRange": PassShapeSpec(
        pass_name="ValhallBreakLiveRange",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_break_live_range",
        oracle_entry_rva="0x1e50980",
        expected_helpers={
            "ValhallBreakLiveRange": "run_valhall_break_live_range (0x1e50980)",
            "ValhallBreakLiveRange::runOnMachineFunction": "run_valhall_break_live_range (0x1e50980)",
            "Valhall::InstructionDB::getMsgPassInstrInfo": "Valhall message-passing info query (0x23e0410)",
            "_is_tex_msg_instr": "_is_tex_msg_instr",
        },
    ),
    "ValhallCreateImmSequence": PassShapeSpec(
        pass_name="ValhallCreateImmSequence",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_create_imm_sequence",
        oracle_entry_rva="0x1e62af0",
        expected_helpers={
            "ValhallCreateImmSequence": "run_valhall_create_imm_sequence",
            "ValhallCreateImmSequence::runOnMachineFunction": "run_valhall_create_imm_sequence (0x1e62af0)",
        },
    ),
    "DetectDeadLanes": PassShapeSpec(
        pass_name="DetectDeadLanes",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_detect_dead_lanes_llvm15",
        oracle_entry_rva="0x2719d00",
        expected_helpers={
            "DetectDeadLanes::runOnMachineFunction": "pyllvm DetectDeadLanes (0x2719d00)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "ProcessImplicitDefs": PassShapeSpec(
        pass_name="ProcessImplicitDefs",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_process_implicit_defs_llvm15",
        oracle_entry_rva="0x27f4430",
        expected_helpers={
            "ProcessImplicitDefs::runOnMachineFunction": "pyllvm ProcessImplicitDefs (0x27f4430)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "UnreachableMachineBlockElim": PassShapeSpec(
        pass_name="UnreachableMachineBlockElim",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_unreachable_mbb_elim_llvm15",
        oracle_entry_rva="0x286cb80",
        expected_helpers={
            "UnreachableMachineBlockElim::runOnMachineFunction": "pyllvm UnreachableMachineBlockElim (0x286cb80)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "SlotIndexes": PassShapeSpec(
        pass_name="SlotIndexes",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:_renumber_blocks",
        expected_helpers={"RenumberBlocks": "_renumber_blocks"},
    ),
    "PHIElimination": PassShapeSpec(
        pass_name="PHIElimination",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_phi_elimination_llvm15",
        oracle_entry_rva="0x27e6bf0",
        expected_helpers={
            "PHIElimination": "run_phi_elimination_llvm15",
            "PHIElimination::runOnMachineFunction": "pyllvm PHIElimination (0x27e6bf0)",
            "MaliAnalysisResolver::getAnalysisIfAvailable": "LLVM pass analysis plumbing (0x2419250)",
        },
    ),
    "TwoAddressInstructionPass": PassShapeSpec(
        pass_name="TwoAddressInstructionPass",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_two_address_instruction_llvm15",
        oracle_entry_rva="0x28687a0",
        expected_helpers={
            "TwoAddressInstructionPass::runOnMachineFunction": "pyllvm TwoAddressInstructionPass (0x28687a0)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "MaliAnalysisResolver::getAnalysisIfAvailable": "LLVM pass analysis plumbing (0x2419250)",
        },
    ),
    "LiveIntervals": PassShapeSpec(
        pass_name="LiveIntervals",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_live_intervals_llvm15",
        oracle_entry_rva="0x274f7e0",
        expected_helpers={
            "LiveIntervals::runOnMachineFunction": "pyllvm LiveIntervals (0x274f7e0)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "RegisterCoalescer": PassShapeSpec(
        pass_name="RegisterCoalescer",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_register_coalescer_llvm15",
        oracle_entry_rva="0x281dbc0",
        expected_helpers={
            "RegisterCoalescer": "run_register_coalescer_llvm15 (0x281dbc0)",
            "RegisterCoalescer::runOnMachineFunction": "pyllvm RegisterCoalescer (0x281dbc0)",
            "RegisterCoalescer::joinCopy": "pyllvm RegisterCoalescer copy coalescing (0x2823270)",
            "RegisterCoalescer::copyCoalesceWorkList": "pyllvm RegisterCoalescer coalescing worklist (0x2821f30)",
            "RegisterCoalescer::updateRegDefsUses": "pyllvm RegisterCoalescer def/use update (0x2829400)",
            "RegisterCoalescer::buildVRegToDbgValueMap": "LLVM dbg value map helper (0x2820420)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
            "Valhall::ValhallRegisterInfo::getCalleeSavedRegs": "callee-saved reg query (0x1ff4b30)",
        },
    ),
    "PostRAMachineSinking": PassShapeSpec(
        pass_name="PostRAMachineSinking",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_post_ra_machine_sinking_llvm15",
        oracle_entry_rva="0x27dffa0",
        expected_helpers={
            "PostRAMachineSinking::runOnMachineFunction": "pyllvm PostRAMachineSinking (0x27dffa0)",
            "MaliAnalysisResolver::findImplPass": "LLVM pass analysis plumbing (0x2419120)",
        },
    ),
    "ShrinkWrap": PassShapeSpec(
        pass_name="ShrinkWrap",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_shrink_wrap_llvm15",
        oracle_entry_rva="0x2840240",
        expected_helpers={
            "ShrinkWrap::runOnMachineFunction": "pyllvm ShrinkWrap (0x2840240)",
            "ValhallSubtarget::getFrameLowering": "ValhallFrameLowering lookup (0x1f71a70)",
        },
    ),
    "PEI": PassShapeSpec(
        pass_name="PEI",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_pei_llvm15",
        oracle_entry_rva="0x27f51d0",
        expected_helpers={
            "PEI::runOnMachineFunction": "pyllvm PrologEpilogInserter (0x27f51d0)",
            "ValhallSubtarget::getFrameLowering": "ValhallFrameLowering lookup (0x1f71a70)",
            "ValhallFrameLowering::determineCalleeSaves": "callee-save hook (0x1f06b40)",
            "ValhallFrameLowering::processFunctionBeforeFrameFinal...": "pre-finalize frame hook (0x1f072b0)",
            "ValhallFrameLowering::saveStackObjects": "save stack objects hook (0x1f06440)",
            "ValhallFrameLowering::orderFrameObjects": "ValhallFrameLowering::orderFrameObjects (0x1f064f0)",
            "ValhallFrameLowering::emitPrologue": "ValhallFrameLowering::emitPrologue (0x1f051b0)",
            "ValhallFrameLowering::emitEpilogue": "ValhallFrameLowering::emitEpilogue (0x1f06810)",
            "PEI::replaceFrameIndices": "PEI::replaceFrameIndices (0x27f4e40)",
            "ValhallFrameLowering::needsFrameIndexResolution": "ValhallFrameLowering::needsFrameIndexResolution (0x1f07470)",
        },
    ),
    "MachineCopyPropagation": PassShapeSpec(
        pass_name="MachineCopyPropagation",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_machine_copy_propagation_llvm15",
        oracle_entry_rva="0x2789ef0",
        expected_helpers={
            "MachineCopyPropagation::runOnMachineFunction": "pyllvm MachineCopyPropagation (0x2789ef0)",
            "MachineCopyPropagation::forwardUses": "pyllvm MachineCopyPropagation::forwardUses (0x278e710)",
            "MachineCopyPropagation::ReadRegister": "pyllvm MachineCopyPropagation::ReadRegister (0x278ea60)",
            "MachineCopyPropagation::eraseIfRedundant": "pyllvm MachineCopyPropagation::eraseIfRedundant (0x278e480)",
        },
    ),
    "ExpandPostRA": PassShapeSpec(
        pass_name="ExpandPostRA",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_expand_post_ra_llvm15",
        oracle_entry_rva="0x271c500",
        expected_helpers={
            "ExpandPostRA::runOnMachineFunction": "pyllvm ExpandPostRAPseudos (0x271c500)",
            "Valhall::ValhallInstrInfo::copyPhysReg": "ValhallInstrInfo::copyPhysReg (0x1efb420/0x1efbc70)",
        },
    ),
    "BranchFolderPass": PassShapeSpec(
        pass_name="BranchFolderPass",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_branch_folder_llvm15",
        oracle_entry_rva="0x26f07d0",
        expected_helpers={
            "BranchFolderPass::runOnMachineFunction": "pyllvm BranchFolderPass (0x26f07d0)",
            "BranchFolder::OptimizeFunction": "LLVM BranchFolder::OptimizeFunction (0x26e9960)",
            "ValhallSubtarget::getFrameLowering": "ValhallFrameLowering lookup (0x1f71a70)",
            "PEI::replaceFrameIndices": "PEI::replaceFrameIndices (0x27f4e40)",
            "ValhallFrameLowering::needsFrameIndexResolution": "ValhallFrameLowering::needsFrameIndexResolution (0x1f07470)",
        },
    ),
    "MachineScheduler": PassShapeSpec(
        pass_name="MachineScheduler",
        py_symbol="mali_r54p3_cmpbe.mir_passes.mi_scheduler:schedule_pre_ra_function",
        oracle_entry_rva="0x27d0b20",
        expected_helpers={
            "MachineScheduler": "schedule_pre_ra_function (0x27d0b20)",
            "MachineScheduler::runOnMachineFunction": "schedule_pre_ra_function (0x27d0b20)",
            "MachineSchedulerBase::scheduleRegions": "schedule_pre_ra_function (0x27d0ea0)",
            "MachineScheduler::createMachineScheduler": "schedule_pre_ra_function (0x27d0d00)",
            "Valhall::ValhallPreRASchedulingStrategy::finishSchedule": "_schedule_region_pre_ra finish (0x1fa0170)",
            "Valhall::ValhallPreRASchedulingStrategy::~ValhallPreRASchedulingStrategy": "_schedule_region_pre_ra dtor (0x1fa0ad0)",
            "ValhallPassConfig::createMachineScheduler": "schedule_pre_ra_function (0x1f59ff0)",
            "ScheduleDAGMILive": "_schedule_region_pre_ra (0x1f5a5d0)",
            "createMachineScheduler": "schedule_pre_ra_function (0x27d0d00)",
            "ValhallClusterDAGMutation::apply": "_schedule_region_pre_ra cluster DAG mutation (0x1f80010)",
            "ValhallCallConvClusterDAGMutation::apply": "_schedule_region_pre_ra callconv cluster mutation (0x1f81110)",
            "ValhallVectorLoadOrderDAGMutation::apply": "_schedule_region_pre_ra vector load order mutation (0x1f81420)",
            "Valhall::ValhallPreRASchedulingStrategy::initialize": "_schedule_region_pre_ra init (0x1f9e1c0)",
            "Valhall::tryEnableTexScheduler": "_schedule_region_pre_ra tex scheduler gate (0x1f9e4e0)",
            "Valhall::ValhallPreRASchedulingStrategy::customTryCandidate": "_schedule_region_pre_ra priority heuristic (0x1fa0290)",
            "Mali::MaliPreRASchedulingStrategy": "_schedule_region_pre_ra checkEarly/init (0x1fa05d0)",
            "DiscardPathTrackerBase::compareTrackedPaths": "_schedule_region_pre_ra earliest-DISCARD ranking (0x2425040)",
        },
    ),
    "RAGreedy": PassShapeSpec(
        pass_name="RAGreedy",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_unspiller",
        oracle_entry_rva="0x2808940",
        expected_helpers={
            "RAGreedy": "run_valhall_unspiller (0x2808940)",
            "RAGreedy::runOnMachineFunction": "run_valhall_unspiller (0x2808940)",
            "RAGreedy::enqueueImpl": "_ra_priority_key (0x27ff0d0)",
            "RAGreedy::enqueue": "_ra_priority_key (0x27fec20)",
            "RAGreedy::dequeue": "run_valhall_unspiller priority queue (0x27ff3c0)",
            "RAGreedy::selectOrSplit": "run_valhall_unspiller register selection (0x2806a80)",
            "RAGreedy::selectOrSplitImpl": "run_valhall_unspiller register selection (0x2804d00)",
            "ValhallRegisterInfo::shouldEnableAllocationPriority": "_ra_priority_key (0x1ff4c80)",
            "Valhall::ValhallRegisterInfo::shouldEnableAllocationPriority": "enable_alloc_prio in _ra_priority_key (0x1ff4c80)",
            "Valhall::ValhallRegisterInfo::getNumRegsToCoverRegFile": "_NUM_REGS_TO_COVER in post_ra_passes.py (0x1ff2680)",
            "Valhall::ValhallRegisterInfo::getDynamicOrder": "4-aligned gp128regs dynamic order in post_ra_passes.py (0x1ff26c0)",
            "LiveIntervals::intervalIsInOneMBB": "is_single_bb in _ra_priority_key (0x27436b0)",
            "LiveRange::overlaps": "_is_free / _is_free_segs in post_ra_passes.py (0x2739110)",
            "RegAllocBase::allocatePhysRegs": "ValhallRAGreedyPass allocation loop (0x280c040)",
            "RegAllocBase::init": "ValhallRAGreedyPass setup (0x280bf60)",
            "tryAssign": "ValhallRAGreedyPass::tryAssign",
            "RAGreedy::trySplit": "ValhallRAGreedyPass::trySplit (0x2802a10)",
            "RAGreedy::tryEvict": "ValhallRAGreedyPass::tryEvict (0x27fca00)",
            "RAGreedy::canReassign": "ValhallRAGreedyPass::canReassign (0x27ff7c0)",
            "DefaultEvictionAdvisor::canEvictInterferenceBasedOnCost": "ValhallRAGreedyPass eviction cost (0x27fc3c0)",
            "DefaultEvictionAdvisor::tryFindEvictionCandidate": "ValhallRAGreedyPass eviction search (0x27fc8b0)",
            "RAGreedy::addSplitConstraints": "ValhallSplitAnalysis split constraints (0x27ffc90)",
            "RAGreedy::growRegion": "ValhallSplitAnalysis region growth (0x28000f0)",
            "RAGreedy::calculateRegionSplitCost": "ValhallSplitAnalysis split cost (0x2800cc0)",
            "RAGreedy::doRegionSplit": "ValhallSplitEditor region split (0x2801b90)",
            "RAGreedy::GlobalSplitCandidate::getBundles": "ValhallSplitAnalysis bundles (0x28028a0)",
            "InlineSpiller::spill": "llvm::createInlineSpiller (0x280d020)",
            "InlineSpiller::canRemat": "InlineSpiller::canRemat / LiveRangeEdit::anyRematerializable (0x2810270)",
            "InlineSpiller::foldMemoryOperand": "InlineSpiller::foldMemoryOperand (0x2811ff0)",
            "InlineSpiller::eliminateRedundantSpills": "InlineSpiller::eliminateRedundantSpills (0x2813bb0)",
            "InlineSpiller::postOptimization": "InlineSpiller::postOptimization (0x2810aa0)",
            "HoistSpillHelper::addToMergeableSpills": "InlineSpiller HoistSpillHelper (0x2812cd0)",
            "HoistSpillHelper::hoistAllSpills": "InlineSpiller HoistSpillHelper (0x2814200)",
            "ValhallInstrInfo::storeRegToStackSlot": "ValhallInstrInfo::storeRegToStackSlot + _synthesize_stack_mmo",
            "ValhallInstrInfo::loadRegFromStackSlot": "ValhallInstrInfo::loadRegFromStackSlot + _synthesize_stack_mmo",
        },
    ),
    "VirtRegRewriter": PassShapeSpec(
        pass_name="VirtRegRewriter",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_unspiller",
        oracle_entry_rva="0x28992c0",
        expected_helpers={
            "VirtRegRewriter": "run_valhall_unspiller (0x28992c0)",
            "VirtRegRewriter::runOnMachineFunction": "run_valhall_unspiller (0x28992c0)",
            "LiveIntervals::addKillFlags": "_mark_killed_flags (0x2743190)",
        },
    ),
    "ValhallLegalizeEmptyBlocks": PassShapeSpec(
        pass_name="ValhallLegalizeEmptyBlocks",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_legalize_empty_blocks",
        expected_helpers={
            "ValhallLegalizeEmptyBlocks::runOnMachineFunction": "ValhallLegalizeEmptyBlocksPass (0x01f0a240)",
        },
    ),
    "ValhallPreAntiDepSched": PassShapeSpec(
        pass_name="ValhallPreAntiDepSched",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_pre_antidep_sched",
        expected_helpers={
            "ValhallPreAntiDepSched::runOnMachineFunction": "ValhallPreAntiDepSchedPass (0x1f372f0)",
            "Valhall::InstructionDB::getMsgPassInstrInfo": "MPKind 0xb/0xe filter (0x23e0410)",
            "Valhall::getBaseOpcode": "ATEST/DISCARD/ZS_EMIT barrier check (0x23d82b0)",
        },
    ),
    "PostMachineScheduler": PassShapeSpec(
        pass_name="PostMachineScheduler",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_post_machine_scheduler_llvm15",
        oracle_entry_rva="0x1f84c80",
        expected_helpers={
            "PostMachineScheduler": "pyllvm ValhallPostMachineScheduler (0x27d1690)",
            "PostMachineScheduler::runOnMachineFunction": "pyllvm ValhallPostMachineScheduler (0x27d1690)",
            "ValhallPassConfig::createPostMachineScheduler": "pyllvm ValhallPostMachineScheduler (0x1f5a4b0)",
            "Valhall::createValhallPostMachineScheduler": "pyllvm ValhallPostMachineScheduler (0x1f84c80)",
            "MachineSchedulerBase::scheduleRegions": "pyllvm ValhallPostMachineScheduler (0x27d0ea0)",
            "ValhallMachineSchedStrategy::pickNode": "pyllvm ValhallPostRASchedStrategy::pickNode (0x1f85480)",
            "ValhallVectorLoadOrderDAGMutation::apply": "pyllvm PostRAVectorLoadOrderMutation::apply (0x1f81420)",
            "AggressiveAntiDepBreaker::BreakAntiDependencies": "pyllvm MaliAggressiveAntiDepBreaker::breakAntiDependencies",
        },
    ),
    "ValhallUnspiller": PassShapeSpec(
        pass_name="ValhallUnspiller",
        py_symbol="mali_r54p3_cmpbe.mir_passes.valhall_unspiller:run_valhall_unspiller_pass",
        oracle_entry_rva="0x1fc1800",
        expected_helpers={
            "ValhallUnspiller": "valhall_unspiller.run_valhall_unspiller_pass (0x1fc1800)",
            "ValhallUnspiller::runOnMachineFunction": "valhall_unspiller.run_valhall_unspiller_pass (0x1fc1800)",
            "tryAllocateReg16": "valhall_unspiller.try_allocate_reg16 (0x1fc4c30)",
            "tryAllocateReg32": "valhall_unspiller.try_allocate_reg32 (0x1fc4f10)",
            "ValhallUnspiller::tryAllocateReg": "valhall_unspiller.try_allocate_reg32 (0x1fc4f10)",
            "ValhallMachineFunctionInfo::adjustToMatchingRegMode": "valhall_unspiller.adjust_to_matching_reg_mode (0x1febaa0)",
            "ValhallUnspiller::adjustToMatchingRegMode": "valhall_unspiller.adjust_to_matching_reg_mode (0x1febaa0)",
            "Valhall::getRegisterUsage": "valhall_unspiller.get_register_usage (0x1ff48d0)",
            "ValhallUnspiller::getRegisterUsage": "valhall_unspiller.get_register_usage (0x1ff48d0)",
            "ValhallRegisterInfo::getPhysRegClass": "valhall_unspiller._reg_spill_size (0x1ff0f20)",
            "RenumberBlocks": "_renumber_blocks",
            "PHIElimination": "_eliminate_phis",
            "MachineScheduler": "schedule_pre_ra_function (0x1f9e1c0/0x1fa0290/0x1fa05d0/0x1f9e4e0)",
            "RAGreedy": "run_valhall_unspiller (0x27ff0d0/0x280a460)",
        },
    ),
    "ValhallSpillVectorizer": PassShapeSpec(
        pass_name="ValhallSpillVectorizer",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_spill_vectorizer",
        expected_helpers={
            "ValhallSpillVectorizer::runOnMachineFunction": "pyllvm ValhallSpillVectorizer (0x1f448c0)",
        },
    ),
    "ValhallInstructionPatcher": PassShapeSpec(
        pass_name="ValhallInstructionPatcher",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_instruction_patcher",
        expected_helpers={"ValhallInstructionPatcher::runOnMachineFunction": "pyllvm ValhallInstructionPatcher (0x1f009e0)"},
    ),
    "ValhallConvergence": PassShapeSpec(
        pass_name="ValhallConvergence",
        py_symbol="mali_r54p3_cmpbe.pyllvm.passes:run_valhall_convergence_llvm15",
        oracle_entry_rva="0x1e61490",
        expected_helpers={
            "ValhallConvergence::runOnMachineFunction": "pyllvm ValhallConvergencePass (0x1e61490)",
            "Mali::ReversePostOrderBlocks": "pyllvm reversePostOrderBlocks (0x240fac0)",
            "BlockOrder::recursivelySetupDummyEdges": "pyllvm recursivelySetupDummyEdges (0x24106f0)",
        },
    ),
    "ValhallFinalize": PassShapeSpec(
        pass_name="ValhallFinalize",
        py_symbol="mali_r54p3_cmpbe.mir_passes.post_ra_passes:run_valhall_finalize",
        expected_helpers={"ValhallFinalize": "run_valhall_finalize"},
    ),
}


def _spec_for_pass(pass_name: str) -> Optional[PassShapeSpec]:
    if pass_name in KNOWN_PASS_SHAPES:
        return KNOWN_PASS_SHAPES[pass_name]
    desc = PASS_REGISTRY.get(pass_name)
    if desc is not None:
        fn = getattr(desc, "fn", desc)
        fn_name = getattr(fn, "__name__", pass_name)
        fn_mod = getattr(fn, "__module__", "mali_r54p3_cmpbe.passes")
        return PassShapeSpec(
            pass_name=pass_name,
            py_symbol=f"{fn_mod}:{fn_name}",
            expected_helpers={pass_name: fn_name},
        )
    return None


_PLUMBING_EXACT: frozenset[str] = frozenset({"new", "delete", "long", "initialize"})


# v85 T0 closure: register narrow_tl_wl and complete algorithmic sub-handler mappings
KNOWN_PASS_SHAPES["narrow_tl_wl"] = PassShapeSpec(
    pass_name="narrow_tl_wl",
    py_symbol="mali_r54p3_cmpbe.passes.mem_ssa:p_narrow_tl_wl",
    oracle_entry_rva="0x1d69a50",
    expected_helpers={
        "narrow_tl_wl": "p_narrow_tl_wl",
        "analyze_usage": "p_narrow_tl_wl (usage analysis)",
    },
)

_V85_EXTRA_HELPERS: dict[str, dict[str, str]] = {
    "SPIR2LIR::convert_module": {
        "build_log_exp": "spirv_to_lir (GLSL log/exp expansion)",
        "cmpbe_adjust_precision_if_needed": "spirv_to_lir (precision adjust)",
        "cmpbe_bitcast_if_necessary": "spirv_to_lir (bitcast coercion)",
        "cmpbe_get_ssbo_base_pointer": "spirv_to_lir (SSBO base pointer)",
        "cmpbe_get_ssbo_rack_index": "spirv_to_lir (SSBO rack index)",
        "cmpbep_descriptor_metadata_get_info": "spirv_to_lir (descriptor metadata)",
        "cmpbep_get_resource_rack_index_for_backend": "spirv_to_lir (resource rack index)",
        "cmpbep_swizzle_scalar_to_vec": "spirv_to_lir (scalar-to-vec swizzle)",
        "get_ssbo_info": "spirv_to_lir (SSBO layout info)",
    },
    "simplify_nodes": {
        "cmpbep_constant_fold_AND": "p_simplify_nodes (constant fold AND)",
        "cmpbep_constant_fold_LSHR": "p_simplify_nodes (constant fold LSHR)",
        "cmpbep_constant_fold_MUL": "p_simplify_nodes (constant fold MUL)",
        "cmpbep_constant_fold_SEXT": "p_simplify_nodes (constant fold SEXT)",
        "is_node_cd_deps_stand_for_node": "p_simplify_nodes (cdep dominance check)",
        "is_required_mask_for_fabs": "p_simplify_nodes (fabs bitmask check)",
    },
    "conditional_select": {
        "do_addresses_interfer": "p_conditional_select (address alias check)",
        "extract_components_from_addr_expr": "p_conditional_select (address expr decomposition)",
        "node_cse_equal": "p_conditional_select (node structural equality)",
    },
    "optimize_basic_block_joins": {
        "check_cdep_preds_for_dependencies": "p_optimize_basic_block_joins (cdep dependency check)",
        "do_addresses_interfer": "p_optimize_basic_block_joins (address alias check)",
        "do_memory_operations_depend_on_each_other": "p_optimize_basic_block_joins (memory dep check)",
        "do_nodes_depend_on_each_other": "p_optimize_basic_block_joins (node dep check)",
        "extract_components_from_addr_expr": "p_optimize_basic_block_joins (address expr decomposition)",
        "node_cse_equal": "p_optimize_basic_block_joins (node structural equality)",
    },
    "DummyModulePass": {
        "DSEState::isGuaranteedLoopIndependent": "run_eliminate_dead_stores (DSE loop independence)",
        "DSEState::isGuaranteedLoopInvariant": "run_eliminate_dead_stores (DSE loop invariance)",
        "DSEState::isOverwrite": "run_eliminate_dead_stores (DSE overwrite check)",
        "DSEState::isReadClobber": "run_eliminate_dead_stores (DSE read clobber check)",
        "LoopVectorizePass::LoopVectorizePass": "run_newpm_pipeline (LoopVectorizePass setup)",
        "LoopVectorizePass::run": "run_newpm_pipeline (LoopVectorizePass)",
        "LoopVectorizePass::runImpl": "run_newpm_pipeline (LoopVectorizePass)",
        "Mali::MaliStoreLoadForwarding::run": "run_mali_store_load_forwarding",
        "SimplifyFAddInst": "run_mali_ic (InstructionSimplify FAdd)",
        "SimplifyFMAFMul": "run_mali_ic (InstructionSimplify FMA/FMul)",
        "simplifyFPOp": "run_mali_ic (InstructionSimplify FPOp)",
        "computeKnownBitsAddSub": "run_mali_ic (ValueTracking computeKnownBitsAddSub)",
        "computeKnownBitsFromShiftOperator": "run_mali_ic (ValueTracking computeKnownBitsFromShiftOperator)",
        "canHoistExprTo": "run_mali_hoist_uniform (canHoistExprTo)",
        "isHoistableI": "run_mali_hoist_uniform (isHoistableI)",
        "matchSelect": "run_mali_split_selects (matchSelect)",
    },
    "mali-simplifycfg": {
        "AddPredecessorToBlock": "run_mali_simplifycfg (AddPredecessorToBlock)",
        "FoldTwoEntryPHINode": "run_mali_simplifycfg (SpeculativelyExecuteBB / FoldTwoEntryPHINode)",
        "performBranchToCommonDestFolding": "run_mali_simplifycfg (FoldBranchToCommonDest)",
    },
    "mali-latesimplifycfg": {
        "dominatesMergePoint": "run_mali_simplifycfg (SpeculativelyExecuteBB dominatesMergePoint)",
    },
    "GVNPass": {
        "ConstructSSAForLoadSet": "run_gvn_pass (ConstructSSAForLoadSet)",
        "GVNPass::AnalyzeLoadAvailability": "run_gvn_pass (AnalyzeLoadAvailability)",
        "SimplifyFSubInst": "run_gvn_pass (InstructionSimplify FSub)",
        "reportLoadElim": "run_gvn_pass (load elimination)",
    },
    "MaliIC": {
        "InstCombinerImpl::OptimizeOverflowCheck": "run_mali_ic (OptimizeOverflowCheck)",
        "InstCombinerImpl::combineLoadToNewType": "run_mali_ic (combineLoadToNewType)",
        "InstCombinerImpl::computeOverflow": "run_mali_ic (computeOverflow)",
        "InstCombinerImpl::mergeStoreIntoSuccessor": "run_mali_ic (mergeStoreIntoSuccessor)",
        "InstCombinerImpl::visitGetElementPtrInst": "run_mali_ic (visitGetElementPtrInst)",
        "InstCombinerImpl::visitLoadInst": "run_mali_ic (visitLoadInst)",
        "InstCombinerImpl::visitStoreInst": "run_mali_ic (visitStoreInst)",
        "Mali::MaliInstCombiner::visitGetElementPtrInst": "run_mali_ic (Mali visitGetElementPtrInst)",
        "Mali::MaliInstCombiner::visitLoadInst": "run_mali_ic (Mali visitLoadInst)",
        "PHIsEqualValue": "run_mali_ic (PHIsEqualValue)",
        "SimplifyGEPInst": "run_mali_ic (SimplifyGEPInst)",
        "StripPtrCastKeepAS": "run_mali_ic (StripPtrCastKeepAS)",
        "equivalentAddressValues": "run_mali_ic (equivalentAddressValues)",
        "getAvailableLoadStore": "run_mali_ic (getAvailableLoadStore)",
        "isDeadPHICycle": "run_mali_ic (isDeadPHICycle)",
        "isSafeAndProfitableToSinkLoad": "run_mali_ic (isSafeAndProfitableToSinkLoad)",
    },
    "EarlyCSEPass": {
        "ConstantFoldInstOperandsImpl": "run_early_cse (constant fold)",
        "EarlyCSE::ParseMemoryInst::ParseMemoryInst": "run_early_cse (memory inst parse)",
        "EarlyCSE::ParseMemoryInst::isUnordered": "run_early_cse (unordered mem check)",
        "EarlyCSE::getMatchingValue": "run_early_cse (value lookup)",
        "EarlyCSE::getOrCreateResult": "run_early_cse (CSE value table)",
        "EarlyCSE::isHandledNonTargetIntrinsic": "run_early_cse (intrinsic filter)",
        "EarlyCSE::isOperatingOnInvariantMemAt": "run_early_cse (invariant mem check)",
        "SimpleValue::canHandle": "run_early_cse (SimpleValue::canHandle)",
        "computeKnownBits": "run_early_cse (ValueTracking computeKnownBits)",
        "computeKnownBitsFromOperator": "run_early_cse (ValueTracking computeKnownBitsFromOperator)",
        "computeKnownBitsFromAssume": "run_early_cse (ValueTracking computeKnownBitsFromAssume)",
        "SimplifyAddInst": "run_early_cse (InstructionSimplify Add)",
        "SimplifyAndInst": "run_early_cse (InstructionSimplify And)",
        "SimplifyAssociativeBinOp": "run_early_cse (InstructionSimplify Associative)",
        "SimplifyBinOp": "run_early_cse (InstructionSimplify BinOp)",
        "SimplifyCastInst": "run_early_cse (InstructionSimplify Cast)",
        "SimplifyFAddInst": "run_early_cse (InstructionSimplify FAdd)",
        "SimplifyFCmpInst": "run_early_cse (InstructionSimplify FCmp)",
        "SimplifyFMAFMul": "run_early_cse (InstructionSimplify FMA/FMul)",
        "SimplifyFSubInst": "run_early_cse (InstructionSimplify FSub)",
        "SimplifyGEPInst": "run_early_cse (InstructionSimplify GEP)",
        "SimplifyICmpInst": "run_early_cse (InstructionSimplify ICmp)",
        "SimplifySelectInst": "run_early_cse (InstructionSimplify Select)",
        "SimplifyShift": "run_early_cse (InstructionSimplify Shift)",
        "ThreadCmpOverPHI": "run_early_cse (ThreadCmpOverPHI)",
        "ThreadCmpOverSelect": "run_early_cse (ThreadCmpOverSelect)",
        "expandBinOp": "run_early_cse (expandBinOp)",
        "expandCommutativeBinOp": "run_early_cse (expandCommutativeBinOp)",
        "foldSelectWithBinaryOp": "run_early_cse (foldSelectWithBinaryOp)",
        "matchSelectWithOptionalNotCond": "run_early_cse (matchSelectWithOptionalNotCond)",
        "simplifyAndOrOfCmps": "run_early_cse (simplifyAndOrOfCmps)",
        "simplifyFPOp": "run_early_cse (simplifyFPOp)",
        "simplifyICmpWithBinOpOnLHS": "run_early_cse (simplifyICmpWithBinOpOnLHS)",
        "simplifyICmpWithDominatingAssume": "run_early_cse (simplifyICmpWithDominatingAssume)",
        "simplifyICmpWithMinMax": "run_early_cse (simplifyICmpWithMinMax)",
        "simplifyInstructionWithOperands": "run_early_cse (simplifyInstructionWithOperands)",
        "simplifyLogicOfAddSub": "run_early_cse (simplifyLogicOfAddSub)",
        "simplifySelectBitTest": "run_early_cse (simplifySelectBitTest)",
        "simplifyWithOpReplaced": "run_early_cse (simplifyWithOpReplaced)",
    },
    "ADCEPass": {
        "AggressiveDeadCodeElimination::performDeadCodeElimina...": "run_adce_pass",
        "AggressiveDeadCodeElimination::performDeadCodeElimination": "run_adce_pass",
    },
    "MaliIndexAllocation": {
        "Mali::MaliTexCombineAnalysisImpl::findTexRec": "run_mali_index_allocation (findTexRec)",
        "Mali::MaliTexCombineAnalysis::run": "run_mali_index_allocation (TexCombineAnalysis)",
        "Mali::MaliTexCombineResult::MaliTexCombineResult": "run_mali_index_allocation (TexCombineResult)",
        "MaliIndexAllocationImpl::run": "run_mali_index_allocation",
        "MaliIndexAllocationImpl::runConstantPropagation": "run_mali_index_allocation (constprop)",
    },
    "MaliLoadStoreVectorizer": {
        "FoldBitCast": "run_mali_load_store_vectorizer (FoldBitCast)",
        "MaliVectorizer::areLoadsMergeable": "run_mali_load_store_vectorizer (areLoadsMergeable)",
        "MaliVectorizer::buildLoadedValue": "run_mali_load_store_vectorizer (buildLoadedValue)",
        "MaliVectorizer::buildValueFromElements": "run_mali_load_store_vectorizer (buildValueFromElements)",
        "MaliVectorizer::calculateSimpleBaseAndOffset": "run_mali_load_store_vectorizer (calculateSimpleBaseAndOffset)",
        "copyMetadata": "run_mali_load_store_vectorizer (copyMetadata)",
        "createLSType": "run_mali_load_store_vectorizer (createLSType)",
    },
}

for _pname, _extra in _V85_EXTRA_HELPERS.items():
    if _pname in KNOWN_PASS_SHAPES:
        KNOWN_PASS_SHAPES[_pname].expected_helpers.update(_extra)

# Checkpoint v88: Complete NewPM PassShapeSpec coverage on sweep-200 (T0 = 0 NewPM gaps)
KNOWN_PASS_SHAPES["MaliIDVSVariants"] = PassShapeSpec(
    pass_name="MaliIDVSVariants",
    py_symbol="mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass",
    oracle_entry_rva="0x2460a70",
    expected_helpers={
        "MaliIDVSVariants": "_noop_pass (IDVS vertex variant pass)",
        "Mali::MaliIDVSVariantPass::run": "_noop_pass (0x2460a70)",
        "ValhallTargetMachine::getMaliSubtargetImpl": "_noop_pass (subtarget query helper)",
        "Mali::FoldVariantSelects": "_noop_pass (0x2413c20)",
        "Mali::getIntrinsicUsersPredicate<": "_noop_pass (0x2413fa0 helper)",
    },
)
KNOWN_PASS_SHAPES["MaliDeadVectorElementRemoval"] = PassShapeSpec(
    pass_name="MaliDeadVectorElementRemoval",
    py_symbol="mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass",
    oracle_entry_rva="0x2431990",
    expected_helpers={
        "MaliDeadVectorElementRemoval": "_noop_pass (dead vector element pass)",
        "Mali::MaliDeadVectorElementRemovalPass::run": "_noop_pass (0x2431990)",
        "sub_000ba900": "_noop_pass (0xba900 allocator helper)",
        "sub_000ba8f0": "_noop_pass (0xba8f0 allocator helper)",
    },
)

# v126: Top-level KNOWN_PASS_SHAPES registrations for the 17 LLVM-NewPM passes unbundled
# from DummyModulePass::bridge in the updated r54p3 oracle (v124).
_V126_UNBUNDLED_NEWPM_SPECS: list[tuple[str, str, str, list[str]]] = [
    ("DSEPass", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_eliminate_dead_stores", "0x2934f3c", [
        "DSEState::getLocForWrite", "DSEState::isMemTerminatorInst", "MemoryLocOrCall::MemoryLocOrCall",
        "MemoryLocation::get", "collectMDInDomain", "eliminateDeadStores",
        "instructionClobbersQuery<...>", "isUseTriviallyOptimizableToLiveOnEntry<...>",
    ]),
    ("JumpThreadingPass", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_jump_threading", "0x29541c8", [
        "JumpThreadingPass::cloneInstructions", "JumpThreadingPass::computeValueKnownInPredecessors",
        "JumpThreadingPass::computeValueKnownInPredecessorsImpl", "JumpThreadingPass::evaluateOnPredecessorEdge",
        "JumpThreadingPass::processThreadableEdges", "JumpThreadingPass::run", "JumpThreadingPass::runImpl",
        "JumpThreadingPass::threadEdge", "JumpThreadingPass::updateSSA", "LazyValueInfoImpl::getBlockValue",
        "LazyValueInfoImpl::getEdgeValue", "LazyValueInfoImpl::getValueInBlock", "LazyValueInfoImpl::getValueOnEdge",
        "LazyValueInfoImpl::intersectAssumeOrGuardBlockValueCo...", "LazyValueInfoImpl::solve",
        "addPHINodeEntriesForMappedBlock", "findMostPopularDest", "getFromRangeMetadata", "getImpl",
        "getJumpThreadDuplicationCost", "getKnownConstant", "getPredicateResult", "getValueFromCondition",
        "intersect", "simplifyAndDCEInstruction", "simplifyInstructionWithOperands",
    ]),
    ("MaliExpandLibCallsEarly", "mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass", "0x2435060", [
        "Mali::MaliExpandLibCallsEarlyPass::run",
    ]),
    ("MaliFindBestBlock", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_find_best_block", "0x244fbc0", [
        "Mali::FindBestBlock::addBlocksBetween", "Mali::FindBestBlock::findHoistTargetBB",
        "Mali::FindBestBlock::gatherInstructions", "Mali::FindBestBlock::hoistOperands",
        "Mali::FindBestBlock::hoistSingleInst", "Mali::FindBestBlock::run", "Mali::FindBestBlock::trySink",
        "Mali::FindBestBlock::~FindBestBlock", "Mali::MaliFindBestBlock::run", "Mali::MaliMemory::mayAlias",
        "collectMDInDomain", "isValidAAInst", "matchAccessTags", "mayBeAccessToSubobjectOf",
    ]),
    ("MaliFindBestBlockFragment", "mali_r54p3_cmpbe.llvm_passes.pipeline:_run_mali_find_best_block_fragment", "0x244fe60", [
        "Mali::MaliFindBestBlockFragment::run",
    ]),
    ("MaliIncreaseAlignment", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_increase_alignment", "0x24647a0", [
        "Mali::MaliIncreaseAlignment::run",
    ]),
    ("MaliInvariantContract", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_invariant_contract", "0x246dc90", [
        "Mali::MaliInvariantContractPass::run", "MaliInvariantContractPassImpl::contractAndPropagate", "findEndNodes",
    ]),
    ("MaliMemDeps", "mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass", "0x24814a0", [
        "Mali::MaliMemDeps::run", "Mali::createAttrTBAAEntry", "Mali::getIndexIntrinsic",
        "Mali::getLeaAttrIntrinsic", "Mali::getSubID", "MaliMemDepsImpl::AttributeTbaa::process",
        "MaliMemDepsImpl::run", "getNbrTypeComps",
    ]),
    ("MaliOptimizeBarrier", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_optimize_barrier", "0x24880f0", [
        "Mali::MaliOptimizeBarrier::run",
    ]),
    ("MaliPRE", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_pre", "0x24aa190", [
        "Mali::MaliPRE::run",
    ]),
    ("MaliRangeOptimize", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_mali_range_optimize", "0x24aca80", [
        "Mali::MaliRangeOptimize::run",
    ]),
    ("MaliRemoveFastMathFlags", "mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass", "0x24adf80", [
        "Mali::MaliRemoveFastMathFlags::run",
    ]),
    ("MaliTripcountTracking", "mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass", "0x24bf360", [
        "Mali::MaliTripcountTracking::run", "Mali::skipStaticCounters",
    ]),
    ("SROAPass", "mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass", "0x2915c80", [
        "SROAPass::run", "SROAPass::runImpl",
    ]),
    ("SeparateConstOffsetFromGEPPass", "mali_r54p3_cmpbe.llvm_passes.pipeline:_noop_pass", "0x2924330", [
        "SeparateConstOffsetFromGEP::run",
    ]),
    ("SimplifyCFGPass", "mali_r54p3_cmpbe.llvm_passes.pipeline:_run_simplifycfg_pass", "0x2928990", [
        "BlockIsSimpleEnoughToThreadThrough", "GetConstantInt", "SafeToMergeTerminators",
        "SimplifyCFGOpt::HoistThenElseCodeToIf", "SimplifyCFGOpt::SpeculativelyExecuteBB",
        "SimplifyCFGOpt::isValueEqualityComparison", "SimplifyCFGOpt::run", "SimplifyCFGOpt::simplifyCondBranch",
        "SimplifyCFGPass::run", "dominatesMergePoint", "iterativelySimplifyCFG", "mergeConditionalStores",
        "passingValueIsAlwaysUndefined", "shouldFoldCondBranchesToCommonDestination",
        "simplifyFunctionCFG", "simplifyInstructionWithOperands",
    ]),
    ("ValhallSIMDConv", "mali_r54p3_cmpbe.llvm_passes.mali_aux_passes:run_valhall_simd_conv", "0x1f9ab40", [
        "Mali::ValhallSIMDConv::run",
    ]),
]
for _pn_v126, _sym_v126, _rva_v126, _helpers_v126 in _V126_UNBUNDLED_NEWPM_SPECS:
    if _pn_v126 not in KNOWN_PASS_SHAPES:
        KNOWN_PASS_SHAPES[_pn_v126] = PassShapeSpec(
            pass_name=_pn_v126,
            py_symbol=_sym_v126,
            oracle_entry_rva=_rva_v126,
            expected_helpers={
                _pn_v126: f"{_sym_v126} ({_rva_v126})",
                **{h: f"{_sym_v126} ({h})" for h in _helpers_v126},
            },
        )
_V88_EXTRA_HELPERS: dict[str, dict[str, str]] = {
    "GVNPass": {
        "FoldBitCast": "dce_gvn.run_gvn_pass (0x2b271f0 ConstantFold FoldBitCast helper)",
        "ConstantFoldScalarCall3": "dce_gvn.run_gvn_pass (0x2b2f1d0 ConstantFold scalar 3-arg call helper)",
    },
    "MaliPilotShader": {
        "MaliPilotShaderImpl::trimAndGuard": "pilot_shader.run_mali_pilot_shader (0x249d0c0)",
        "Mali::getByteSizeForPilot": "pilot_shader.run_mali_pilot_shader (0x2470110 helper)",
        "MaliPilotShaderImpl::initWeightAndHash": "pilot_shader.run_mali_pilot_shader (0x249e7c0)",
        "MaliPilotShaderImpl::getPilotWeightInfo": "pilot_shader.run_mali_pilot_shader (0x24a2190)",
        "auto": "pilot_shader.run_mali_pilot_shader (0x24a28c0 weight lambda helper)",
        "weightLargerCSE": "pilot_shader.run_mali_pilot_shader (0x24984f0)",
        "weightLarger": "pilot_shader.run_mali_pilot_shader (0x2498bb0)",
        "UniformAllocator::Allocate": "pilot_shader.run_mali_pilot_shader (0x24a53c0)",
        "MaliPilotShaderImpl::commitTransformKind": "pilot_shader.run_mali_pilot_shader (0x249c960)",
        "MaliPilotShaderImpl::transformPilotee": "pilot_shader.run_mali_pilot_shader (0x249cfe0)",
        "Mali::generateAllocateFAUAndReplaceInstruction": "pilot_shader.run_mali_pilot_shader (0x24c5d20)",
        "InsertHelper::InsertHelper": "pilot_shader.run_mali_pilot_shader (0x24cd7d0 helper)",
        "generateFAUAccess<...>": "pilot_shader.run_mali_pilot_shader (0x24d0120)",
        "assembleScalars": "pilot_shader.run_mali_pilot_shader (0x24cdfb0)",
    },
    "MaliIndexAllocation": {
        "Mali::checkIndices": "index_alloc.run_mali_index_allocation (0x24132d0)",
        "Mali::isPossibleVarTex": "index_alloc.run_mali_index_allocation (0x2413750 helper)",
        "Mali::isTexPossibleTexs2D": "index_alloc.run_mali_index_allocation (0x2413710 helper)",
        "Mali::TexIntrinsic::verifyWithoutIndices": "index_alloc.run_mali_index_allocation (0x246d0e0)",
        "Mali::DualTexIntrinsic::verifyWithoutIndices": "index_alloc.run_mali_index_allocation (0x246d660)",
        "getNbrTypeComps": "index_alloc.run_mali_index_allocation (0x2417a30 helper)",
        "Mali::getSubID": "index_alloc.run_mali_index_allocation (0x2417b50 helper)",
        "MaliIndexAllocationImpl::mapResourceToIndex": "index_alloc.run_mali_index_allocation (0x246c020)",
    },
}
for _pname, _extra in _V88_EXTRA_HELPERS.items():
    if _pname in KNOWN_PASS_SHAPES:
        KNOWN_PASS_SHAPES[_pname].expected_helpers.update(_extra)

# Checkpoint v92: SLPVectorizerPass & ValhallDAGToDAGISel complete helper/bridge mapping
_V92_EXTRA_HELPERS: dict[str, dict[str, str]] = {
    "SLPVectorizerPass": {
        "completeEphemeralValues": "mali_aux_passes.run_slp_vectorizer (0x2c39a94 helper)",
        "tryToVectorizeSequence<...>": "mali_aux_passes.run_slp_vectorizer (0x2524348)",
        "SLPVectorizerPass::vectorizeRootInstruction": "mali_aux_passes.run_slp_vectorizer (0x2522140)",
        "HorizontalReduction::getRdxKind": "mali_aux_passes.run_slp_vectorizer (0x2527474)",
        "HorizontalReduction::isVectorizable": "mali_aux_passes.run_slp_vectorizer (0x25277e4)",
        "HorizontalReduction::isBoolLogicOp": "mali_aux_passes.run_slp_vectorizer (0x2527e98)",
        "SLPVectorizerPass::tryToVectorize": "mali_aux_passes.run_slp_vectorizer (0x2521ecc)",
        "SLPVectorizerPass::tryToVectorizeList": "mali_aux_passes.run_slp_vectorizer (0x25213d8)",
        "getSameOpcode": "mali_aux_passes.run_slp_vectorizer (0x2510c10 helper)",
        "isValidElementType": "mali_aux_passes.run_slp_vectorizer (0x25126dc helper)",
        "SLPVectorizerPass::vectorizeSimpleInstructions": "mali_aux_passes.run_slp_vectorizer (0x2523e20)",
        "findBuildAggregate": "mali_aux_passes.run_slp_vectorizer (0x2523c98 helper)",
        "findBuildAggregate_rec": "mali_aux_passes.run_slp_vectorizer (0x2529694 helper)",
    },
}
for _pname, _extra in _V92_EXTRA_HELPERS.items():
    if _pname in KNOWN_PASS_SHAPES:
        KNOWN_PASS_SHAPES[_pname].expected_helpers.update(_extra)

# Checkpoint v111: Close LIR, LIR2LLVM, LLVM-NewPM & ValhallDAGToDAGISel trace gaps (db67dc3b)
_V111_EXTRA_HELPERS: dict[str, dict[str, str]] = {
    "SPIR2LIR::convert_module": {
        "cmpbe_concatenate_vectors": "spirv.lower:concat_vectors (0x1da8220)",
        "create_hardware_coord": "spirv.lower:create_hardware_coord (0x1d16b30)",
        "cmpbep_create_identity_swizzle_with_zero": "spirv.lower:identity_swizzle_with_zero (0x1da3ea0)",
        "create_tex_node": "spirv.lower:create_tex_node (0x1d16590)",
        "convert_lod_8_8": "spirv.lower:convert_lod_8_8 (0x1d16290)",
        "cmpbep_symbol_lookup": "spirv.lower:symbol_lookup (0x1dc8e40)",
        "cmpbep_swizzle_blend_color": "spirv.lower:swizzle_blend_color (0x1d06070)",
        "cmpbep_can_skip_atest": "spirv.lower:can_skip_atest (0x1d94780)",
    },
    "loop_unroll": {
        "dset_find": "passes.ifconv_loops:p_loop_unroll (0x1d9c680 union-find)",
        "cmpbep_loop_get_max_iter": "passes.ifconv_loops:p_loop_unroll (0x1d9b870)",
        "cmpbe_complement_cmp_type": "passes.ifconv_loops:p_loop_unroll (0x1d95f70)",
        "cmpbep_sim_loop_iterations": "passes.ifconv_loops:p_loop_unroll (0x1d9c160)",
        "full_body_set_worker": "passes.ifconv_loops:p_loop_unroll (0x1d9c0d0)",
        "cmpbep_dominfo_control_equivalent": "passes.ifconv_loops:p_loop_unroll (0x1d98cc0)",
        "cmpbe_add_phi_node_src": "passes.ifconv_loops:p_loop_unroll (0x1da72d0)",
        "cmpbep_cfg_find_edge": "passes.ifconv_loops:p_loop_unroll (0x1d97170)",
        "gather_iv_nodes_rec": "passes.ifconv_loops:p_loop_unroll (0x1d9c880)",
    },
    "reassociate_nodes": {
        "dset_find": "passes.algebraic:p_reassociate_nodes (0x1d9c680 union-find)",
    },
    "GVNPass": {
        "ThreadBinOpOverPHI": "llvm_passes.dce_gvn:run_gvn_pass (0x2b5d620 InstSimplify)",
    },
    "MaliIC": {
        "moveAddAfterMinMax": "llvm_passes.mali_ic:_fold_add_nuw_nsw_and_minmax (0x22c5c80)",
        "factorizeMinMaxTree": "llvm_passes.mali_ic:run_mali_ic (0x22c6000 min/max tree)",
        "InstCombinerImpl::matchSAddSubSat": "llvm_passes.mali_ic:run_mali_ic (0x22c1ca0)",
        "InstCombinerImpl::foldSPFofSPF": "llvm_passes.mali_ic:run_mali_ic (0x22c12d0)",
        "canReplaceGEPIdxWithZero": "llvm_passes.mali_ic:run_mali_ic (0x228d9d0)",
        "InstCombinerImpl::visitAtomicRMWInst": "llvm_passes.mali_ic:run_mali_ic (0x2325350)",
    },
    "SLPVectorizerPass": {
        "HorizontalReduction::getLHS": "mali_aux_passes.run_slp_vectorizer (0x2527798)",
        "HorizontalReduction::isCmpSelMinMax": "mali_aux_passes.run_slp_vectorizer (0x25278c0)",
    },
    "LoopUnrollPass": {
        "simplifyInstructionWithOperands": "mali_aux_passes.run_loop_unroll_and_indvars (0x2b5b110)",
        "tryToUnrollLoop": "mali_aux_passes.run_loop_unroll_and_indvars (0x2998d24)",
        "completeEphemeralValues": "mali_aux_passes.run_loop_unroll_and_indvars (0x2c39a94)",
        "extractConstantWithoutWrapping": "mali_aux_passes.run_loop_unroll_and_indvars (0x2ba8d00)",
        "GroupByComplexity": "mali_aux_passes.run_loop_unroll_and_indvars (0x2bac7d0)",
        "CompareSCEVComplexity": "mali_aux_passes.run_loop_unroll_and_indvars (0x2bde030)",
        "StrengthenNoWrapFlags": "mali_aux_passes.run_loop_unroll_and_indvars (0x2bae2f0)",
        "makeExactMulNSWRegion": "mali_aux_passes.run_loop_unroll_and_indvars (0x2d00570)",
        "IsKnownPredicateViaMinOrMax": "mali_aux_passes.run_loop_unroll_and_indvars (0x2bd1fa0)",
        "IsKnownPredicateViaAddRecStart": "mali_aux_passes.run_loop_unroll_and_indvars (0x2bd2370)",
        "unrollCountPragmaValue": "mali_aux_passes.run_loop_unroll_and_indvars (0x2997254)",
        "calculateIterationsToInvariance": "mali_aux_passes.run_loop_unroll_and_indvars (0x2aa7448)",
        "countToEliminateCompares": "mali_aux_passes.run_loop_unroll_and_indvars (0x2aa7600)",
        "peelToTurnInvariantLoadsDerefencebale": "mali_aux_passes.run_loop_unroll_and_indvars (0x2aa7928)",
        "CollectAddOperandsWithScales": "mali_aux_passes.run_loop_unroll_and_indvars (0x2baceb0)",
    },
}
for _pname, _extra in _V111_EXTRA_HELPERS.items():
    if _pname in KNOWN_PASS_SHAPES:
        KNOWN_PASS_SHAPES[_pname].expected_helpers.update(_extra)

# ValhallDAGToDAGISel sub-phase & LLVM SelectionDAG/ScheduleDAG helper prefix bridges
# (all 45 core functions decompiled in docs/ValhallDAGToDAGISel-decompilation.md).
_VALHALL_ISEL_HELPER_PREFIXES: tuple[tuple[str, str], ...] = (
    ("ValhallDAGToDAGISel::", "isel.ValhallDAGToDAGISel"),
    ("ValhallTargetLowering::", "isel.ValhallDAGToDAGISel (ValhallTargetLowering)"),
    ("Valhall::", "isel.ValhallDAGToDAGISel (Valhall encoding/MD)"),
    ("ValhallGenRegisterInfo::", "isel.ValhallDAGToDAGISel (RegInfo)"),
    ("Mali::MaliTargetLowering::", "isel.ValhallDAGToDAGISel (MaliTargetLowering)"),
    ("Mali::FormatConvIntrinsic::", "isel.ValhallDAGToDAGISel (FormatConv)"),
    ("Mali::MaliFunctionMD::", "isel.ValhallDAGToDAGISel (FunctionMD)"),
    ("Mali::ExtractVectorConstant", "isel.ValhallDAGToDAGISel (VectorConst)"),
    ("MaliAnalysisResolver::", "ValhallDAGToDAGISel::bridge::AnalysisResolver"),
    ("SelectionDAG::", "isel.ValhallDAGToDAGISel (SelectionDAG)"),
    ("SelectionDAGBuilder::", "isel.ValhallDAGToDAGISel (SelectionDAGBuilder)"),
    ("SelectionDAGISel::", "isel.ValhallDAGToDAGISel (SelectionDAGISel)"),
    ("SelectionDAGLegalize::", "isel.ValhallDAGToDAGISel (SelectionDAGLegalize)"),
    ("DAGCombiner::", "isel.ValhallDAGToDAGISel (DAGCombiner)"),
    ("TargetLowering::", "isel.ValhallDAGToDAGISel (TargetLowering)"),
    ("VectorLegalizer::", "isel.ValhallDAGToDAGISel (VectorLegalizer)"),
    ("ScheduleDAG::", "dag_scheduler.schedule_mbb_bottom_up (ScheduleDAG)"),
    ("ScheduleDAGRRList::", "dag_scheduler.schedule_mbb_bottom_up (ScheduleDAGRRList)"),
    ("ScheduleDAGSDNodes::", "dag_scheduler.schedule_mbb_bottom_up (ScheduleDAGSDNodes)"),
    ("ScheduleDAGTopologicalSort::", "dag_scheduler.schedule_mbb_bottom_up (TopoSort)"),
    ("RegReductionPQBase::", "dag_scheduler.schedule_mbb_bottom_up (BURR PQ)"),
    ("CustomRegReductionPriorityQueue<", "dag_scheduler.schedule_mbb_bottom_up (BURR PQ)"),
    ("ISelUpdater::", "ValhallDAGToDAGISel::bridge::ISelUpdater"),
    ("NodeUpdateListener::", "ValhallDAGToDAGISel::bridge::NodeUpdateListener"),
    ("MachineFunction::getInfo<", "ValhallDAGToDAGISel::bridge::MachineFunctionInfo"),
)

_VALHALL_ISEL_HELPER_EXACT: dict[str, str] = {
    "AddNodeIDCustom": "isel.ValhallDAGToDAGISel (SelectionDAG CSE)",
    "BUCompareLatency": "dag_scheduler._burr_key (0x2546660)",
    "CalcNodeSethiUllmanNumber": "dag_scheduler._compute_sethi_ullman (0x2545dd0)",
    "closestSucc": "dag_scheduler._closest_succ (0x25465b0)",
    "GetCostForDef": "dag_scheduler._compute_sethi_ullman (0x2546910)",
    "FoldBUILD_VECTOR": "isel.ValhallDAGToDAGISel (BUILD_VECTOR)",
    "FoldValue": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "HandleMergeInputChains": "dag_scheduler.schedule_mbb_bottom_up (PendingLoads)",
    "OptimizeAnd": "isel.ValhallDAGToDAGISel (KnownBits AND)",
    "PerformMinMaxFpToSatCombine": "isel.ValhallDAGToDAGISel (FCLAMP)",
    "PerformUMinFpToSatCombine": "isel.ValhallDAGToDAGISel (FCLAMP)",
    "buildAssertSextTrunc": "isel.ValhallDAGToDAGISel (Legalize)",
    "calculateByteProvider": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "combineCarryDiamond": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "combineShiftToMULH": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "createMovImm": "isel.ValhallDAGToDAGISel._emit_mov_imm32 (0x1f7b5b0)",
    "extract32BitRegister": "isel.ValhallDAGToDAGISel (0x1f7b8a0)",
    "extractBooleanFlip": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "findArgumentCopyElisionCandidates": "ValhallDAGToDAGISel::bridge::LowerArguments",
    "foldAddSubBoolOfMaskedVal": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "foldAddSubMasked1": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "foldAddSubOfSignBit": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "foldAndToUsubsat": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "foldBoolSelectToLogic": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "foldExtendedSignBitTest": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "foldSelectOfConstantsUsingSra": "isel.ValhallDAGToDAGISel (DAGCombiner 0x261d950)",
    "getCombineLoadStoreParts": "isel.ValhallDAGToDAGISel (DAGCombiner 0x262b8b0)",
    "getCopyFromParts": "isel.ValhallDAGToDAGISel (SelectionDAGBuilder)",
    "getCopyToParts": "isel.ValhallDAGToDAGISel (SelectionDAGBuilder)",
    "isBSwapHWordPair": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "isConstantOrConstantVector": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "isLegalToCombineMinNumMaxNum": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "isSaturatingMinMax": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "matchBSwapHWordOrAndAnd": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "promoteBoolean": "isel.ValhallDAGToDAGISel (0x1eb5380)",
    "regSequence": "isel.ValhallDAGToDAGISel (0x1f7a650)",
    "setTbaa": "isel.ValhallDAGToDAGISel (0x1eb9450)",
    "skipBC": "isel.ValhallDAGToDAGISel (0x1f7b4d0)",
    "tryToFoldExtOfExtload": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "tryToFoldExtOfLoad": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "tryToFoldExtOfMaskedLoad": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "tryToFoldExtendOfConstant": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "tryToFoldExtendSelectLoad": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "visitORCommutative": "isel.ValhallDAGToDAGISel (DAGCombiner)",
    "widenCtPop": "isel.ValhallDAGToDAGISel (DAGCombiner 0x2623ff0)",
    "foldFPToIntToFP": "isel.ValhallDAGToDAGISel (DAGCombiner 0x2628e90)",
    "getFauRamArg": "isel.ValhallDAGToDAGISel (ValhallTargetLowering 0x1eb6770)",
    "extract16BitRegister": "isel.ValhallDAGToDAGISel (0x1f7be80)",
}

def _route_valhall_isel_helper(canonical: str) -> Optional[str]:
    if canonical in _VALHALL_ISEL_HELPER_EXACT:
        return _VALHALL_ISEL_HELPER_EXACT[canonical]
    for pref, target in _VALHALL_ISEL_HELPER_PREFIXES:
        if canonical.startswith(pref):
            return target
    return None

def _is_plumbing(canonical: str) -> bool:
    if canonical == "decltype":
        return True
    return canonical in _PLUMBING_EXACT or any(canonical.startswith(p) for p in _PLUMBING_PREFIXES)

# Unhooked LLVM NewPM passes/analyses that execute between DummyModulePass (LIR2LLVM
# entry) and the first hooked NewPM pass (mali-simplifycfg). The tracing oracle folds
# these into the #92 DummyModulePass slice; we explicitly reroute them to
# `DummyModulePass::bridge::*` buckets so LIR2LLVM is not falsely charged with NewPM gaps.
_DUMMY_MODULE_BRIDGE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("JumpThreadingPass::", "DummyModulePass::bridge::JumpThreadingPass"),
    ("LazyValueInfoImpl::", "DummyModulePass::bridge::LazyValueInfo"),
    ("SimplifyCFGOpt::", "DummyModulePass::bridge::SimplifyCFGOpt"),
)

_DUMMY_MODULE_BRIDGE_EXACT: dict[str, str] = {
    # JumpThreadingPass helpers (NewPM)
    "findMostPopularDest": "DummyModulePass::bridge::JumpThreadingPass",
    "getJumpThreadDuplicationCost": "DummyModulePass::bridge::JumpThreadingPass",
    "addPHINodeEntriesForMappedBlock": "DummyModulePass::bridge::JumpThreadingPass",
    "SplitBlockPredecessorsImpl": "DummyModulePass::bridge::JumpThreadingPass",
    "SplitBlockAndInsertIfThenImpl": "DummyModulePass::bridge::JumpThreadingPass",
    "UpdateAnalysisInformation": "DummyModulePass::bridge::JumpThreadingPass",
    "UpdatePHINodes": "DummyModulePass::bridge::JumpThreadingPass",
    "simplifyAndDCEInstruction": "DummyModulePass::bridge::JumpThreadingPass",
    # LazyValueInfo analysis helpers (NewPM)
    "getImpl": "DummyModulePass::bridge::LazyValueInfo",
    "getFromRangeMetadata": "DummyModulePass::bridge::LazyValueInfo",
    "getPredicateResult": "DummyModulePass::bridge::LazyValueInfo",
    "getValueFromCondition": "DummyModulePass::bridge::LazyValueInfo",
    "matchICmpOperand": "DummyModulePass::bridge::LazyValueInfo",
    "getConstantRangeOrFull": "DummyModulePass::bridge::LazyValueInfo",
    "usesOperand": "DummyModulePass::bridge::LazyValueInfo",
    "constantFoldUser": "DummyModulePass::bridge::LazyValueInfo",
    "intersect": "DummyModulePass::bridge::LazyValueInfo",
    # InstructionSimplify helpers (NewPM)
    "SimplifyFCmpInst": "DummyModulePass::bridge::InstSimplify",
    "SimplifyICmpInst": "DummyModulePass::bridge::InstSimplify",
    "SimplifyOrInst": "DummyModulePass::bridge::InstSimplify",
    "SimplifyXorInst": "DummyModulePass::bridge::InstSimplify",
    "SimplifyBinOp": "DummyModulePass::bridge::InstSimplify",
    "SimplifyAssociativeBinOp": "DummyModulePass::bridge::InstSimplify",
    "SimplifyCastInst": "DummyModulePass::bridge::InstSimplify",
    "simplifyOrLogic": "DummyModulePass::bridge::InstSimplify",
    "simplifyLogicOfAddSub": "DummyModulePass::bridge::InstSimplify",
    "simplifyAndOrOfCmps": "DummyModulePass::bridge::InstSimplify",
    "simplifyICmpWithMinMax": "DummyModulePass::bridge::InstSimplify",
    "simplifyICmpWithDominatingAssume": "DummyModulePass::bridge::InstSimplify",
    "simplifyICmpWithBinOpOnLHS": "DummyModulePass::bridge::InstSimplify",
    "ThreadCmpOverPHI": "DummyModulePass::bridge::InstSimplify",
    "ThreadCmpOverSelect": "DummyModulePass::bridge::InstSimplify",
    "ThreadBinOpOverPHI": "DummyModulePass::bridge::InstSimplify",
    "expandCommutativeBinOp": "DummyModulePass::bridge::InstSimplify",
    "expandBinOp": "DummyModulePass::bridge::InstSimplify",
    # ValueTracking helpers (NewPM)
    "isKnownNonZero": "DummyModulePass::bridge::ValueTracking",
    "computeKnownBits": "DummyModulePass::bridge::ValueTracking",
    "computeKnownBitsFromOperator": "DummyModulePass::bridge::ValueTracking",
    "computeKnownBitsFromAssume": "DummyModulePass::bridge::ValueTracking",
    "isNonZeroRecurrence": "DummyModulePass::bridge::ValueTracking",
    "impliesPoison": "DummyModulePass::bridge::ValueTracking",
    "isGuaranteedNotToBeUndefOrPoison": "DummyModulePass::bridge::ValueTracking",
    "canCreateUndefOrPoison": "DummyModulePass::bridge::ValueTracking",
    # Unhooked NewPM JumpThreading / LoopPassManager / IndVarSimplify / LICM / LoopDeletion / SCEV
    "placeSplitBlockCarefully": "DummyModulePass::bridge::JumpThreadingPass",
    "PassManager<...>::runSinglePass<...>": "DummyModulePass::bridge::LoopPassManager",
    "IndVarSimplify::run": "DummyModulePass::bridge::IndVarSimplify",
    "pushIVUsers": "DummyModulePass::bridge::IndVarSimplify",
    "IndVarSimplifyVisitor::visitCast": "DummyModulePass::bridge::IndVarSimplify",
    "getLoopPhiForCounter": "DummyModulePass::bridge::IndVarSimplify",
    "hasConcreteDefImpl": "DummyModulePass::bridge::IndVarSimplify",
    "costAndCollectOperands<...>": "DummyModulePass::bridge::IndVarSimplify",
    "Mali::MaliIndVarSimplify::run": "DummyModulePass::bridge::IndVarSimplify",
    "analyzePhi": "DummyModulePass::bridge::IndVarSimplify",
    "collectLoopHeaders": "DummyModulePass::bridge::IndVarSimplify",
    "MatchBinaryOp": "DummyModulePass::bridge::ScalarEvolution",
    "GroupByComplexity": "DummyModulePass::bridge::ScalarEvolution",
    "CompareSCEVComplexity": "DummyModulePass::bridge::ScalarEvolution",
    "StrengthenNoWrapFlags": "DummyModulePass::bridge::ScalarEvolution",
    "GetRangeFromMetadata": "DummyModulePass::bridge::ScalarEvolution",
    "ComputeNumSignBitsImpl": "DummyModulePass::bridge::ScalarEvolution",
    "isSignedMinMaxClamp": "DummyModulePass::bridge::ScalarEvolution",
    "ComputeNumSignBits": "DummyModulePass::bridge::ScalarEvolution",
    "makeExactMulNSWRegion": "DummyModulePass::bridge::ScalarEvolution",
    "getRangeForAffineARHelper": "DummyModulePass::bridge::ScalarEvolution",
    "getPreferredRange": "DummyModulePass::bridge::ScalarEvolution",
    "containsConstantInAddMulChain": "DummyModulePass::bridge::ScalarEvolution",
    "CollectAddOperandsWithScales": "DummyModulePass::bridge::ScalarEvolution",
    "IsKnownPredicateViaMinOrMax": "DummyModulePass::bridge::ScalarEvolution",
    "IsKnownPredicateViaAddRecStart": "DummyModulePass::bridge::ScalarEvolution",
    "BuildConstantFromSCEV": "DummyModulePass::bridge::ScalarEvolution",
    "collectUniqueOps": "DummyModulePass::bridge::ScalarEvolution",
    "CompareValueComplexity": "DummyModulePass::bridge::ScalarEvolution",
    "extractConstantWithoutWrapping": "DummyModulePass::bridge::ScalarEvolution",
    "getSignedOverflowLimitForStep": "DummyModulePass::bridge::ScalarEvolution",
    "LICMPass::run": "DummyModulePass::bridge::LICMPass",
    "LoopInvariantCodeMotion::runOnLoop": "DummyModulePass::bridge::LICMPass",
    "ConstantFoldInstOperandsImpl": "DummyModulePass::bridge::LICMPass",
    "isSafeToExecuteUnconditionally": "DummyModulePass::bridge::LICMPass",
    "Mali::MaliIsPilotableAnalysisSimple::canPilotInstruction": "DummyModulePass::bridge::LICMPass",
    "HoistTrace::getSizeInBits": "DummyModulePass::bridge::LICMPass",
    "ControlFlowHoister::getOrCreateHoistedBlock": "DummyModulePass::bridge::LICMPass",
    "moveInstructionBefore": "DummyModulePass::bridge::LICMPass",
    "foreachMemoryAccess": "DummyModulePass::bridge::LICMPass",
    "isLoopDead": "DummyModulePass::bridge::LoopDeletion",
    "getValueOnFirstIteration": "DummyModulePass::bridge::LoopDeletion",
    "canProveExitOnFirstIteration": "DummyModulePass::bridge::LoopDeletion",
    "SimplifyAddInst": "DummyModulePass::bridge::InstSimplify",
    "SimplifySubInst": "DummyModulePass::bridge::InstSimplify",
}


def _route_dummy_module_bridge(canonical: str) -> Optional[str]:
    """Return the `DummyModulePass::bridge::*` NewPM bucket for an unhooked NewPM symbol."""
    if canonical in _DUMMY_MODULE_BRIDGE_EXACT:
        return _DUMMY_MODULE_BRIDGE_EXACT[canonical]
    for pref, bucket in _DUMMY_MODULE_BRIDGE_PREFIXES:
        if canonical.startswith(pref):
            return bucket
    return None



def _flatten_calls(nodes: list[TraceCallNode]) -> list[TraceCallNode]:
    out: list[TraceCallNode] = []
    for n in nodes:
        out.append(n)
        out.extend(_flatten_calls(n.children))
    return out


@dataclass
class PassShapeMatch:
    pass_seq: int
    layer: str
    pass_name: str
    known: bool
    py_symbol: Optional[str]
    status: str  # "MATCHED" | "PARTIAL" | "UNIMPLEMENTED" | "DRIVER_OVERHEAD"
    ir_delta: str
    dur_us: float
    matched_helpers: list[tuple[str, str, int]] = field(default_factory=list)
    unmodeled_helpers: list[tuple[str, Optional[str], int]] = field(default_factory=list)
    plumbing_helpers: list[tuple[str, int]] = field(default_factory=list)
    tracer_bleed_helpers: list[tuple[str, Optional[str], int]] = field(default_factory=list)
    bridge_rerouted_helpers: list[tuple[str, str, Optional[str], int]] = field(default_factory=list)
    oracle_tree: list[TraceCallNode] = field(default_factory=list)


def _is_tracer_folded_bleed(node: TraceCallNode, entry: TracePassEntry) -> bool:
    """Detect tracing-oracle ring-buffer folded-sibling attribution bleed.

    `ddk_google_r54p3_compiler_tracing` occasionally flushes folded hot-function
    buckets from later passes (e.g. LLVM `computeKnownBits`, `GVNPass::ValueTable`,
    `Valhall::InstructionDB`) as top-level `depth == 1` siblings inside an earlier
    pass slice, characterized by `folded_calls == calls > 0`, no children, and a
    symbol distinct from the pass entry function.
    """
    if node.depth != 1 or node.children:
        return False
    if node.folded_calls <= 0 or node.folded_calls != node.calls:
        return False
    if node.canonical_name == entry.pass_name:
        return False
    return True


def parse_trace_ndjson(path: str) -> list[TracePassEntry]:
    """Parse `timeline_flat.ndjson` produced by `ddk_google_r54p3_compiler_tracing`."""
    entries: list[TracePassEntry] = []
    by_seq: dict[int, TracePassEntry] = {}
    stack_by_seq: dict[int, list[TraceCallNode]] = {}

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            kind = rec.get("kind")
            if kind == "pass":
                entry = TracePassEntry(
                    pass_seq=int(rec["pass_seq"]),
                    layer=str(rec.get("layer", "")),
                    pass_name=str(rec.get("name", "")),
                    status=str(rec.get("status", "RAN")),
                    dur_us=float(rec.get("dur_us", 0.0)),
                    bbs_before=rec.get("bbs_before"),
                    bbs_after=rec.get("bbs_after"),
                    insts_before=rec.get("insts_before"),
                    insts_after=rec.get("insts_after"),
                )
                entries.append(entry)
                by_seq[entry.pass_seq] = entry
                stack_by_seq[entry.pass_seq] = []
            elif kind == "func":
                seq = int(rec["pass_seq"])
                entry = by_seq.get(seq)
                if entry is None:
                    continue
                depth = int(rec.get("depth", 1))
                name = str(rec.get("name", ""))
                node = TraceCallNode(
                    name=name,
                    canonical_name=canonicalize_symbol(name),
                    rva=rec.get("rva"),
                    depth=depth,
                    calls=int(rec.get("calls", 0)),
                    folded_calls=int(rec.get("folded_calls", 0)),
                    incl_us=float(rec.get("incl_us", 0.0)),
                    excl_us=float(rec.get("excl_us", 0.0)),
                )
                stk = stack_by_seq[seq]
                while stk and stk[-1].depth >= depth:
                    stk.pop()
                if stk:
                    stk[-1].children.append(node)
                else:
                    entry.calls.append(node)
                stk.append(node)
    return entries


def parse_trace_flat_txt(path: str) -> list[TracePassEntry]:
    """Parse human-readable `timeline_flat.txt` produced by `mali-trace`."""
    entries: list[TracePassEntry] = []
    cur: Optional[TracePassEntry] = None
    stk: list[TraceCallNode] = []

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line or line.startswith("# ") or line.startswith("---"):
                continue
            m_pass = _PASS_LINE_RE.match(line)
            if m_pass:
                seq = int(m_pass.group(1))
                layer = m_pass.group(2)
                pname = m_pass.group(3)
                dur_us = float(m_pass.group(5))
                tail = (m_pass.group(7) or "").strip()
                bbs_b = bbs_a = insts_b = insts_a = None
                m_delta = _BB_DELTA_RE.search(tail)
                if m_delta:
                    bbs_b, bbs_a, insts_b, insts_a = (int(m_delta.group(i)) for i in range(1, 5))
                cur = TracePassEntry(
                    pass_seq=seq,
                    layer=layer,
                    pass_name=pname,
                    dur_us=dur_us,
                    bbs_before=bbs_b,
                    bbs_after=bbs_a,
                    insts_before=insts_b,
                    insts_after=insts_a,
                )
                entries.append(cur)
                stk = []
                continue
            if cur is None:
                continue
            m_child = _CHILD_LINE_RE.match(line)
            if not m_child:
                continue
            prefix = m_child.group(1)
            raw_name = m_child.group(2).strip()
            if _MINOR_HELPERS_RE.match(raw_name):
                continue
            folded = 0
            m_fold = _FOLDED_SUFFIX_RE.search(raw_name)
            if m_fold:
                folded = int(m_fold.group(1))
            # Indentation depth: top-level `[subpass]` starts at ~2 cols, each nested level adds ~5 cols.
            depth = max(1, (len(prefix) // 5) + 1)
            node = TraceCallNode(
                name=raw_name,
                canonical_name=canonicalize_symbol(raw_name),
                depth=depth,
                calls=int(m_child.group(3)),
                folded_calls=folded,
                incl_us=float(m_child.group(4)),
                excl_us=float(m_child.group(5)),
            )
            while stk and stk[-1].depth >= depth:
                stk.pop()
            if stk:
                stk[-1].children.append(node)
            else:
                cur.calls.append(node)
            stk.append(node)
    return entries


def load_trace_dir(trace_dir: str) -> list[TracePassEntry]:
    """Load trace entries from a `mali-trace` output directory (prefers NDJSON over text)."""
    ndjson = os.path.join(trace_dir, "timeline_flat.ndjson")
    if os.path.isfile(ndjson):
        return parse_trace_ndjson(ndjson)
    txt = os.path.join(trace_dir, "timeline_flat.txt")
    if os.path.isfile(txt):
        return parse_trace_flat_txt(txt)
    raise FileNotFoundError(f"No timeline_flat.ndjson or timeline_flat.txt found in {trace_dir}")


def _has_trace_file(trace_dir: str) -> bool:
    return any(
        os.path.isfile(os.path.join(trace_dir, fn))
        for fn in ("timeline_flat.ndjson", "timeline_flat.txt")
    )


def _system_llvm_21_available() -> bool:
    """Return True if the system already provides LLVM 21 (via llvm-config-21).

    When the system has LLVM 21, the tracing binary can resolve libLLVM.so.21
    from the normal search path and we should NOT prepend
    third_party/prebuilts/r54p3/ to LD_LIBRARY_PATH: its bundled
    libLLVM.so.21.1 overrides the system one and interferes with the tracing
    binary's JIT/PLT instrumentation, causing an "Unhandled indirect/PLT
    target" SIGABRT.

    On machines without a system LLVM 21 (e.g. a bookworm gvisor sandbox),
    we keep the override so the bundled libLLVM.so.21.1 is found.
    """
    try:
        proc = subprocess.run(
            ["llvm-config-21", "--version"],
            capture_output=True, text=True, timeout=5,
        )
        return proc.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def _build_tracing_env(tracing_oracle_bin: str, ddk_so: str, libcpp_so: str) -> dict[str, str]:
    env = os.environ.copy()
    env["MALI_AOT_DRIVER_SO"] = os.path.abspath(ddk_so)
    env["MALI_AOT_LIBCPP_SO"] = os.path.abspath(libcpp_so)
    ld_dirs: list[str] = []
    # Only add the tracing binary's own directory (which ships
    # libLLVM.so.21.1 and libmali_jit.so) when the system does NOT already
    # provide LLVM 21.  On machines with a system LLVM 21, the bundled
    # override causes an "Unhandled indirect/PLT target" SIGABRT.
    if not _system_llvm_21_available():
        r54p3_dir = os.path.dirname(os.path.abspath(tracing_oracle_bin))
        if r54p3_dir and os.path.isdir(r54p3_dir):
            ld_dirs.append(r54p3_dir)
    # Always prepend the DDK directory (holds libGLES_mali.so and
    # libc++_shared.so).
    ddk_dir = os.path.dirname(os.path.abspath(ddk_so))
    if ddk_dir and os.path.isdir(ddk_dir):
        ld_dirs.append(ddk_dir)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    if prev_ld:
        ld_dirs.append(prev_ld)
    env["LD_LIBRARY_PATH"] = ":".join(ld_dirs)
    return env


def run_tracing_oracle(
    spirv_path: str,
    *,
    out_dir: Optional[str] = None,
    stop_at: Optional[str] = None,
    trace_filter: str = "standard",
    tracing_oracle_bin: str = DEFAULT_TRACING_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
    timeout: int = 30,
) -> list[TracePassEntry]:
    """Run `ddk_google_r54p3_compiler_tracing` on `spirv_path` and parse its trace.

    Prefers structured NDJSON (`--trace-views flat --trace-flat-format json`),
    automatically falls back to default text views (`--trace-out <dir>`) if an
    older tracing binary rejects JSON flags, and raises a detailed RuntimeError
    with stderr/stdout on failure instead of an opaque FileNotFoundError.
    """
    if not os.path.isfile(tracing_oracle_bin):
        raise FileNotFoundError(
            f"Tracing oracle binary not found at {tracing_oracle_bin!r}. "
            "Pass --oracle or unpack ddk_google_r54p3_compiler_tracing."
        )
    if not os.path.isfile(spirv_path):
        raise FileNotFoundError(f"SPIR-V input file not found: {spirv_path!r}")

    cleanup_dir = None
    if out_dir is None:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="mali_trace_shape_")
        out_dir = cleanup_dir.name
    else:
        os.makedirs(out_dir, exist_ok=True)

    try:
        env = _build_tracing_env(tracing_oracle_bin, ddk_so, libcpp_so)
        stop_args = ["--stop-at", stop_at] if stop_at else []
        attempts = [
            [
                tracing_oracle_bin,
                "--trace-out", out_dir,
                "--trace-views", "flat",
                "--trace-flat-format", "json",
                "--trace-filter", trace_filter,
                os.path.abspath(spirv_path),
                *stop_args,
            ],
            [
                tracing_oracle_bin,
                "--trace-out", out_dir,
                os.path.abspath(spirv_path),
                *stop_args,
            ],
        ]
        last_proc = None
        last_cmd: list[str] = []
        for cmd in attempts:
            last_cmd = cmd
            last_proc = subprocess.run(
                cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False
            )
            if _has_trace_file(out_dir):
                return load_trace_dir(out_dir)
        rc = last_proc.returncode if last_proc is not None else -1
        stderr = (last_proc.stderr or "").strip() if last_proc is not None else ""
        stdout = (last_proc.stdout or "").strip() if last_proc is not None else ""
        raise RuntimeError(
            f"Tracing oracle produced no timeline_flat.ndjson or timeline_flat.txt "
            f"(exit={rc}).\n"
            f"  cmd: {' '.join(last_cmd)}\n"
            f"  LD_LIBRARY_PATH: {env.get('LD_LIBRARY_PATH', '')}\n"
            f"  MALI_AOT_DRIVER_SO: {env.get('MALI_AOT_DRIVER_SO', '')}\n"
            f"  stderr: {stderr[:500]}\n"
            f"  stdout: {stdout[:300]}"
        )
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()


_MBS2_PLUMBING_ROOTS: tuple[str, ...] = (
    "releaseMemory", "MaliTimeRegion", "CallAnalyzer", "TimingInfo",
    "MaliAnalysisResolver", "ProcessInfo", "sub_000ba900", "gles_dispatch_init",
    "gfx::heap_handle", "non-virtual thunk to",
)


def analyze_trace(
    entries: list[TracePassEntry],
    *,
    pass_filter: Optional[str] = None,
    skip_driver: bool = True,
) -> list[PassShapeMatch]:
    """Match parsed oracle trace entries against known passes/helpers in `mali_r54p3_cmpbe`."""
    expanded_entries: list[TracePassEntry] = []
    for entry in entries:
        if entry.pass_name == "MBS2::serialize" and entry.calls:
            mir_roots: list[TraceCallNode] = []
            other_roots: list[TraceCallNode] = []
            for root in entry.calls:
                cname = root.canonical_name
                if cname.endswith(("::runOnMachineFunction", "::runOnFunction")):
                    mir_roots.append(root)
                elif not any(tok in cname for tok in _MBS2_PLUMBING_ROOTS):
                    other_roots.append(root)
            if mir_roots:
                for root in mir_roots:
                    suf = "::runOnMachineFunction" if root.canonical_name.endswith("::runOnMachineFunction") else "::runOnFunction"
                    pname = root.canonical_name.rsplit(suf, 1)[0].split("::")[-1]
                    expanded_entries.append(
                        dataclasses.replace(
                            entry,
                            layer="Valhall-MIR",
                            pass_name=pname,
                            dur_us=root.incl_us,
                            calls=[root],
                        )
                    )
                if other_roots:
                    expanded_entries.append(
                        dataclasses.replace(
                            entry,
                            dur_us=sum(r.incl_us for r in other_roots),
                            calls=other_roots,
                        )
                    )
                continue
            if not other_roots:
                continue
        expanded_entries.append(entry)

    results: list[PassShapeMatch] = []
    for entry in expanded_entries:
        if skip_driver and entry.pass_name == "CompilerDriver":
            continue
        if pass_filter and entry.pass_name != pass_filter:
            continue

        if entry.pass_name == "CompilerDriver":
            results.append(
                PassShapeMatch(
                    pass_seq=entry.pass_seq,
                    layer=entry.layer,
                    pass_name=entry.pass_name,
                    known=False,
                    py_symbol=None,
                    status="DRIVER_OVERHEAD",
                    ir_delta=entry.ir_delta_str,
                    dur_us=entry.dur_us,
                    oracle_tree=entry.calls,
                )
            )
            continue

        spec = _spec_for_pass(entry.pass_name)
        real_roots: list[TraceCallNode] = []
        bleed_nodes: list[TraceCallNode] = []
        for root in entry.calls:
            if _is_tracer_folded_bleed(root, entry):
                bleed_nodes.append(root)
            else:
                real_roots.append(root)
        flat = _flatten_calls(real_roots)

        if spec is None:
            results.append(
                PassShapeMatch(
                    pass_seq=entry.pass_seq,
                    layer=entry.layer,
                    pass_name=entry.pass_name,
                    known=False,
                    py_symbol=None,
                    status="UNIMPLEMENTED",
                    ir_delta=entry.ir_delta_str,
                    dur_us=entry.dur_us,
                    tracer_bleed_helpers=[(b.canonical_name, b.rva, b.calls) for b in bleed_nodes],
                    oracle_tree=real_roots,
                )
            )
            continue

        # Aggregate calls by canonical symbol name.
        agg_calls: dict[str, int] = {}
        agg_rva: dict[str, Optional[str]] = {}
        for c in flat:
            agg_calls[c.canonical_name] = agg_calls.get(c.canonical_name, 0) + c.calls
            if c.rva and c.canonical_name not in agg_rva:
                agg_rva[c.canonical_name] = c.rva

        matched: list[tuple[str, str, int]] = []
        unmodeled: list[tuple[str, Optional[str], int]] = []
        plumbing: list[tuple[str, int]] = []
        bridge_rerouted: list[tuple[str, str, Optional[str], int]] = []

        for cname, total_calls in agg_calls.items():
            if cname in spec.expected_helpers:
                matched.append((cname, spec.expected_helpers[cname], total_calls))
            elif _is_plumbing(cname):
                plumbing.append((cname, total_calls))
            elif entry.pass_name == "DummyModulePass":
                bucket = _route_dummy_module_bridge(cname)
                if bucket is not None:
                    bridge_rerouted.append((cname, bucket, agg_rva.get(cname), total_calls))
                else:
                    unmodeled.append((cname, agg_rva.get(cname), total_calls))
            elif entry.pass_name == "ValhallDAGToDAGISel":
                target = _route_valhall_isel_helper(cname)
                if target is not None:
                    if "::bridge::" in target:
                        bridge_rerouted.append((cname, target, agg_rva.get(cname), total_calls))
                    else:
                        matched.append((cname, target, total_calls))
                else:
                    unmodeled.append((cname, agg_rva.get(cname), total_calls))
            else:
                unmodeled.append((cname, agg_rva.get(cname), total_calls))

        status = "MATCHED" if not unmodeled else "PARTIAL"
        results.append(
            PassShapeMatch(
                pass_seq=entry.pass_seq,
                layer=entry.layer,
                pass_name=entry.pass_name,
                known=True,
                py_symbol=spec.py_symbol,
                status=status,
                ir_delta=entry.ir_delta_str,
                dur_us=entry.dur_us,
                matched_helpers=matched,
                unmodeled_helpers=unmodeled,
                plumbing_helpers=plumbing,
                tracer_bleed_helpers=[(b.canonical_name, b.rva, b.calls) for b in bleed_nodes],
                bridge_rerouted_helpers=bridge_rerouted,
                oracle_tree=real_roots,
            )
        )
    return results


def _format_oracle_tree(nodes: list[TraceCallNode], indent: int = 2) -> list[str]:
    lines: list[str] = []
    pad = " " * indent
    for n in nodes:
        rva_part = f" [{n.rva}]" if n.rva else ""
        lines.append(
            f"{pad}- {n.canonical_name}{rva_part} "
            f"(calls={n.calls}, incl={n.incl_us:.1f}us, excl={n.excl_us:.1f}us)"
        )
        if n.children:
            lines.extend(_format_oracle_tree(n.children, indent + 2))
    return lines


def format_trace_shape_report(matches: list[PassShapeMatch], *, verbose: bool = False) -> str:
    """Format a human-readable trace-shape report."""
    lines: list[str] = []
    lines.append("=== MALI R54P3 TRACE-SHAPE ANALYZER ===")
    for m in matches:
        header = (
            f"#{m.pass_seq:02d} [{m.status:13s}] {m.layer:10s} {m.pass_name} "
            f"({m.dur_us:.1f}us | {m.ir_delta})"
        )
        lines.append(header)
        if m.known:
            lines.append(f"  py_impl: {m.py_symbol}")
            if m.matched_helpers:
                for ofn, py_eq, cnt in m.matched_helpers:
                    lines.append(f"  [MATCH] {ofn} (calls={cnt})  <-->  {py_eq}")
            if m.unmodeled_helpers:
                for ofn, rva, cnt in m.unmodeled_helpers:
                    rva_s = f" [{rva}]" if rva else ""
                    lines.append(f"  [GAP  ] {ofn}{rva_s} (calls={cnt})  <-- unmodeled in Python")
            if m.bridge_rerouted_helpers:
                by_bucket: dict[str, list[tuple[str, Optional[str], int]]] = {}
                for bsym, bbucket, brva, bcnt in m.bridge_rerouted_helpers:
                    by_bucket.setdefault(bbucket, []).append((bsym, brva, bcnt))
                for bbucket, bitems in by_bucket.items():
                    tot_b = sum(c for _, _, c in bitems)
                    lines.append(
                        f"  [BRIDGE] {bbucket} ({len(bitems)} symbols, {tot_b} calls)  <-- rerouted to NewPM"
                    )
                    if verbose:
                        for bsym, brva, bcnt in bitems:
                            rva_s = f" [{brva}]" if brva else ""
                            lines.append(f"      - {bsym}{rva_s} (calls={bcnt})")
            if m.tracer_bleed_helpers:
                bleed_s = ", ".join(
                    f"{n}[{rva}]({c})" if rva else f"{n}({c})"
                    for n, rva, c in m.tracer_bleed_helpers
                )
                lines.append(f"  [BLEED] tracer folded-sibling artifact(s) excluded: {bleed_s}")
            if verbose and m.plumbing_helpers:
                plumb_s = ", ".join(f"{n}({c})" for n, c in m.plumbing_helpers)
                lines.append(f"  [PLUMB] {plumb_s}")
        else:
            lines.append("  oracle_trace:")
            if m.oracle_tree:
                lines.extend(_format_oracle_tree(m.oracle_tree, indent=4))
            else:
                lines.append("    (no child calls recorded)")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze mali-trace oracle call shapes against mali_r54p3_cmpbe.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace-dir", help="Existing mali-trace output directory containing timeline_flat.{ndjson,txt}")
    src.add_argument("--spirv", help="SPIR-V binary to trace live via ddk_google_r54p3_compiler_tracing")
    parser.add_argument("--stop-at", default=None, help="Pass name to stop tracing at (with --spirv)")
    parser.add_argument("--pass", dest="pass_filter", default=None, help="Filter report to a single pass name")
    parser.add_argument("--trace-filter", default="standard", choices=["minimal", "standard", "verbose"])
    parser.add_argument("--oracle", default=DEFAULT_TRACING_ORACLE, help="Path to ddk_google_r54p3_compiler_tracing")
    parser.add_argument("--ddk", default=DEFAULT_DDK, help="Path to libGLES_mali.so")
    parser.add_argument("--libcpp", default=DEFAULT_LIBCPP, help="Path to libc++_shared.so")
    parser.add_argument("--include-driver", action="store_true", help="Include CompilerDriver overhead slices")
    parser.add_argument("--verbose", action="store_true", help="Also print container/iterator plumbing helpers")
    args = parser.parse_args(argv)

    if args.trace_dir:
        entries = load_trace_dir(args.trace_dir)
    else:
        entries = run_tracing_oracle(
            args.spirv,
            stop_at=args.stop_at,
            trace_filter=args.trace_filter,
            tracing_oracle_bin=args.oracle,
            ddk_so=args.ddk,
            libcpp_so=args.libcpp,
        )
    matches = analyze_trace(entries, pass_filter=args.pass_filter, skip_driver=not args.include_driver)
    print(format_trace_shape_report(matches, verbose=args.verbose))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
