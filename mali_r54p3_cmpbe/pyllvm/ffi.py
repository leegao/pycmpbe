"""Low-level ctypes binding to libpyllvm15.so (upstream LLVM 15.0.6 CodeGen).

Always assumes LLVM 15 is present and built into ``build/libpyllvm15.so`` (via
CMake) linked against ``third_party/prebuilts/llvm-15/lib/libLLVM-15.so``.
Fails early and loudly if the library is missing or the ABI version mismatches.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

PYLLVM_ABI_VERSION = 4

PYLLVM_PASS_DETECT_DEAD_LANES = 1
PYLLVM_PASS_PROCESS_IMPLICIT_DEFS = 2
PYLLVM_PASS_UNREACHABLE_MBB_ELIM = 3
PYLLVM_PASS_PHI_ELIMINATION = 4
PYLLVM_PASS_TWO_ADDRESS_INSTRUCTION = 5
PYLLVM_PASS_OPTIMIZE_PHIS = 6
PYLLVM_PASS_STACK_COLORING = 7
PYLLVM_PASS_LOCAL_STACK_SLOT = 8
PYLLVM_PASS_DEAD_MI_ELIM = 9
PYLLVM_PASS_MACHINE_LICM = 10
PYLLVM_PASS_MACHINE_CSE = 11
PYLLVM_PASS_MACHINE_SINKING = 12
PYLLVM_PASS_PEEPHOLE_OPT = 13
PYLLVM_PASS_EARLY_TAIL_DUPLICATE = 14
PYLLVM_PASS_MACHINE_BLOCK_PLACEMENT = 15
PYLLVM_PASS_POST_MACHINE_SCHEDULER = 16
PYLLVM_PASS_POST_RA_MACHINE_SINKING = 17
PYLLVM_PASS_SHRINK_WRAP = 18
PYLLVM_PASS_PEI = 19
PYLLVM_PASS_MACHINE_COPY_PROPAGATION = 20
PYLLVM_PASS_EXPAND_POST_RA = 21
PYLLVM_PASS_BRANCH_FOLDER = 22
PYLLVM_PASS_VALHALL_INSTRUCTION_PATCHER = 23
PYLLVM_PASS_POST_RA_TAIL_DUPLICATE = 24
PYLLVM_PASS_VALHALL_SPILL_VECTORIZER = 25
PYLLVM_PASS_VALHALL_LEGALIZE_EMPTY_BLOCKS = 26
PYLLVM_PASS_VALHALL_PRE_ANTIDEP_SCHED = 27
PYLLVM_PASS_VALHALL_CONVERGENCE = 28
PYLLVM_PASS_MALI_FI_ELIMINATION = 29
PYLLVM_PASS_VALHALL_FINALIZE = 30
PYLLVM_PASS_VALHALL_POSTRA_OPTIMIZE_NODE = 31
PYLLVM_PASS_VALHALL_SINGLE_BACK_EDGE = 32
PYLLVM_PASS_VALHALL_EXPAND_VIEWPORT_TRANSFORM = 33
PYLLVM_PASS_VALHALL_FIXED_WAITS = 34
PYLLVM_PASS_VALHALL_STATIC_INSTR_COUNT = 35

PYLLVM_NEWPM_ROUNDTRIP = 0
PYLLVM_NEWPM_MALI_IC = 1
PYLLVM_NEWPM_MALI_IC_PRE = 13
PYLLVM_NEWPM_MALI_IC_POST_PILOT = 14
PYLLVM_NEWPM_DCE = 2
PYLLVM_NEWPM_ADCE = 3
PYLLVM_NEWPM_EARLY_CSE = 4
PYLLVM_NEWPM_GVN = 5
PYLLVM_NEWPM_SIMPLIFY_CFG = 6
PYLLVM_NEWPM_INST_COMBINE = 7
PYLLVM_NEWPM_DSE = 8
PYLLVM_NEWPM_SROA = 9
PYLLVM_NEWPM_JUMP_THREADING = 10
PYLLVM_NEWPM_INDVAR_SIMPLIFY = 11
PYLLVM_NEWPM_LICM = 12
PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD = 15
PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG = 16
PYLLVM_NEWPM_SIMPLIFY_CFG_STD = 17
PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA = 18
PYLLVM_NEWPM_LOOP_DELETION = 19
PYLLVM_NEWPM_LOOP_UNROLL = 20
PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE = 21
PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK = 22
PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT = 23
PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY = 24
PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING = 25
PYLLVM_NEWPM_LOAD_STORE_VECTORIZER = 26
PYLLVM_NEWPM_SEPARATE_CONST_OFFSET_FROM_GEP = 27
PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS = 28
PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT = 29
PYLLVM_NEWPM_MALI_OPTIMIZE_NODE = 30
PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE = 31
PYLLVM_NEWPM_MALI_PILOT_SHADER = 32
PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT = 33
PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION = 34
PYLLVM_NEWPM_SINKING = 35
PYLLVM_NEWPM_VALHALL_SIMD_CONV = 36
PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER = 37
PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION = 38
PYLLVM_NEWPM_MALI_SCALARIZER = 39
PYLLVM_NEWPM_MALI_PRE = 40
PYLLVM_NEWPM_MALI_INDEX_ALLOCATION = 41
PYLLVM_NEWPM_MALI_PER_FRAGMENT = 42
PYLLVM_NEWPM_MALI_ALPHA_INFO = 43
PYLLVM_NEWPM_MALI_IC_MID = 44

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CMAKE_SO_PATH = _REPO_ROOT / "build" / "libpyllvm15.so"
_LEGACY_CPP_SO_PATH = Path(__file__).resolve().parent / "cpp" / "libpyllvm15.so"


def _resolve_default_so_path() -> Path:
    env_override = os.environ.get("PYLLVM_SO_PATH")
    if env_override:
        return Path(env_override)
    if _CMAKE_SO_PATH.exists():
        return _CMAKE_SO_PATH
    if _LEGACY_CPP_SO_PATH.exists():
        return _LEGACY_CPP_SO_PATH
    return _CMAKE_SO_PATH


DEFAULT_SO_PATH = _resolve_default_so_path()

# Status codes
PYLLVM_OK = 0
PYLLVM_ERR_INVALID_INPUT = 1
PYLLVM_ERR_UNKNOWN_REGCLASS = 2
PYLLVM_ERR_UNKNOWN_SUBREG = 3
PYLLVM_ERR_UNKNOWN_PHYSREG = 4
PYLLVM_ERR_INTERNAL = 5
PYLLVM_ERR_VERIFIER = 6

# Operand kinds
PYLLVM_OP_VREG = 0
PYLLVM_OP_PHYSREG = 1
PYLLVM_OP_IMM = 2
PYLLVM_OP_MBB = 3
PYLLVM_OP_RAW = 4
PYLLVM_OP_FI = 5

# Operand flags
PYLLVM_MOF_DEF = 1 << 0
PYLLVM_MOF_IMPLICIT = 1 << 1
PYLLVM_MOF_KILL = 1 << 2
PYLLVM_MOF_DEAD = 1 << 3
PYLLVM_MOF_UNDEF = 1 << 4
PYLLVM_MOF_EARLY_CLOBBER = 1 << 5
PYLLVM_MOF_RENAMABLE = 1 << 6
PYLLVM_MOF_IMPLICIT_DEF = 1 << 7

# Opcode flags
PYLLVM_OPF_MAY_LOAD = 1 << 0
PYLLVM_OPF_MAY_STORE = 1 << 1
PYLLVM_OPF_SIDE_EFFECTS = 1 << 2
PYLLVM_OPF_TERMINATOR = 1 << 3
PYLLVM_OPF_BRANCH = 1 << 4
PYLLVM_OPF_RETURN = 1 << 5
PYLLVM_OPF_BARRIER = 1 << 6
PYLLVM_OPF_CONVERGENT = 1 << 7
PYLLVM_OPF_CHECK_EARLY = 1 << 8
PYLLVM_OPF_TEX_EARLY = 1 << 9
PYLLVM_OPF_DISCARD = 1 << 10
PYLLVM_OPF_IS_COPY = 1 << 11
PYLLVM_OPF_IS_PHI = 1 << 12
PYLLVM_OPF_IS_IMPLICIT_DEF = 1 << 13
PYLLVM_OPF_IS_KILL = 1 << 14
PYLLVM_OPF_IS_REG_SEQ = 1 << 15
PYLLVM_OPF_IS_TEX_OR_LD = 1 << 16
PYLLVM_OPF_IS_MSG_PASS = 1 << 17
PYLLVM_OPF_CALL = 1 << 18
PYLLVM_OPF_INDIRECT_BRANCH = 1 << 19
PYLLVM_OPF_CHEAP_AS_MOVE = 1 << 20
PYLLVM_OPF_REMATERIALIZABLE = 1 << 21
PYLLVM_OPF_TEX_SINGLE = 1 << 22
PYLLVM_OPF_BASE_LOAD = 1 << 23
PYLLVM_OPF_LOAD_I128 = 1 << 24
PYLLVM_OPF_IS_SUBREG_TO_REG = 1 << 25
PYLLVM_OPF_IS_INSERT_SUBREG = 1 << 26
PYLLVM_OPF_IS_EXTRACT_SUBREG = 1 << 27
PYLLVM_OPF_TIED_USE1_TO_DEF0 = 1 << 28


class PyLLVMError(RuntimeError):
    """Raised whenever libpyllvm15.so reports an error or invariant violation."""

    def __init__(self, status: int, message: str):
        super().__init__(f"[pyllvm status={status}] {message}")
        self.status = status
        self.detail = message


class C_PyLLVMOpcodeDesc(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("num_defs", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("latency", ctypes.c_int32),
    ]


class C_PyLLVMVRegDecl(ctypes.Structure):
    _fields_ = [
        ("mir_vreg_id", ctypes.c_uint32),
        ("reg_class", ctypes.c_char_p),
    ]


class C_PyLLVMFrameObject(ctypes.Structure):
    _fields_ = [
        ("frame_index", ctypes.c_int32),
        ("size", ctypes.c_int64),
        ("align", ctypes.c_uint32),
        ("is_spill_slot", ctypes.c_uint32),
        ("is_dead", ctypes.c_uint32),
        ("stack_offset", ctypes.c_int64),
        ("has_stack_offset", ctypes.c_uint32),
    ]


class C_PyLLVMOperand(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("val", ctypes.c_int64),
        ("tied_to", ctypes.c_int32),
        ("use_seq", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("subreg", ctypes.c_char_p),
    ]


class C_PyLLVMInstr(ctypes.Structure):
    _fields_ = [
        ("orig_index", ctypes.c_uint32),
        ("opcode_idx", ctypes.c_uint32),
        ("op_offset", ctypes.c_uint32),
        ("num_operands", ctypes.c_uint32),
        ("mem_addrspace", ctypes.c_uint32),
        ("mem_flags", ctypes.c_uint32),
        ("mem_tbaa_id", ctypes.c_uint32),
        ("mem_alias_scope_id", ctypes.c_uint32),
        ("mem_noalias_id", ctypes.c_uint32),
        ("mi_flags", ctypes.c_uint32),
        ("mem_size", ctypes.c_uint32),
        ("mem_offset", ctypes.c_int64),
    ]


class C_PyLLVMBlock(ctypes.Structure):
    _fields_ = [
        ("mbb_id", ctypes.c_uint32),
        ("instr_offset", ctypes.c_uint32),
        ("num_instrs", ctypes.c_uint32),
        ("succ_offset", ctypes.c_uint32),
        ("num_succs", ctypes.c_uint32),
        ("livein_offset", ctypes.c_uint32),
        ("num_liveins", ctypes.c_uint32),
        ("ir_block", ctypes.c_char_p),
    ]


class C_PyLLVMFunction(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("shader_stage", ctypes.c_uint32),
        ("rp_limit", ctypes.c_uint32),
        ("enable_tex_sched", ctypes.c_uint32),
        ("enable_tex_early", ctypes.c_uint32),
        ("verify", ctypes.c_uint32),
        ("next_vreg_id", ctypes.c_uint32),
        ("opcodes", ctypes.POINTER(C_PyLLVMOpcodeDesc)),
        ("num_opcodes", ctypes.c_uint32),
        ("vregs", ctypes.POINTER(C_PyLLVMVRegDecl)),
        ("num_vregs", ctypes.c_uint32),
        ("operands", ctypes.POINTER(C_PyLLVMOperand)),
        ("num_operands", ctypes.c_uint32),
        ("instrs", ctypes.POINTER(C_PyLLVMInstr)),
        ("num_instrs", ctypes.c_uint32),
        ("blocks", ctypes.POINTER(C_PyLLVMBlock)),
        ("num_blocks", ctypes.c_uint32),
        ("succs", ctypes.POINTER(ctypes.c_uint32)),
        ("num_succs", ctypes.c_uint32),
        ("succ_probs", ctypes.POINTER(ctypes.c_uint32)),
        ("liveins", ctypes.POINTER(ctypes.c_char_p)),
        ("num_liveins", ctypes.c_uint32),
        ("frame_objects", ctypes.POINTER(C_PyLLVMFrameObject)),
        ("num_frame_objects", ctypes.c_uint32),
        ("pei_stack_size", ctypes.c_uint64),
        ("edge_order", ctypes.POINTER(ctypes.c_uint32)),
    ]


class C_PyLLVMBlockResult(ctypes.Structure):
    _fields_ = [
        ("mbb_id", ctypes.c_uint32),
        ("instr_offset", ctypes.c_uint32),
        ("num_instrs", ctypes.c_uint32),
        ("max_gp16_pressure", ctypes.c_uint32),
    ]


class C_PyLLVMSchedResult(ctypes.Structure):
    _fields_ = [
        ("num_blocks", ctypes.c_uint32),
        ("total_instrs", ctypes.c_uint32),
        ("blocks", ctypes.POINTER(C_PyLLVMBlockResult)),
        ("ordered_orig_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("updated_op_flags", ctypes.POINTER(ctypes.c_uint32)),
        ("num_operands", ctypes.c_uint32),
    ]


class C_PyLLVMVRegLiveInfo(ctypes.Structure):
    _fields_ = [
        ("mir_vreg_id", ctypes.c_uint32),
        ("num_segments", ctypes.c_uint32),
        ("num_subranges", ctypes.c_uint32),
        ("combined_lane_mask", ctypes.c_uint64),
        ("start_slot", ctypes.c_uint32),
        ("end_slot", ctypes.c_uint32),
    ]


class C_PyLLVMLiveInfoResult(ctypes.Structure):
    _fields_ = [
        ("num_vregs", ctypes.c_uint32),
        ("vregs", ctypes.POINTER(C_PyLLVMVRegLiveInfo)),
        ("num_blocks", ctypes.c_uint32),
        ("block_max_gp16_pressure", ctypes.POINTER(ctypes.c_uint32)),
    ]


class C_PyLLVMExportOperand(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("val", ctypes.c_int64),
        ("tied_to", ctypes.c_int32),
        ("name", ctypes.c_char_p),
        ("subreg", ctypes.c_char_p),
    ]


class C_PyLLVMExportInstr(ctypes.Structure):
    _fields_ = [
        ("orig_index", ctypes.c_int32),
        ("opcode", ctypes.c_char_p),
        ("op_offset", ctypes.c_uint32),
        ("num_operands", ctypes.c_uint32),
        ("num_defs", ctypes.c_uint32),
        ("mem_addrspace", ctypes.c_uint32),
        ("mem_flags", ctypes.c_uint32),
        ("mi_flags", ctypes.c_uint32),
        ("mem_stack_fi", ctypes.c_int32),
        ("mem_size", ctypes.c_uint32),
        ("mem_align", ctypes.c_uint32),
        ("mem_offset", ctypes.c_int64),
    ]


class C_PyLLVMExportBlock(ctypes.Structure):
    _fields_ = [
        ("mbb_id", ctypes.c_uint32),
        ("orig_mbb_id", ctypes.c_int32),
        ("instr_offset", ctypes.c_uint32),
        ("num_instrs", ctypes.c_uint32),
        ("succ_offset", ctypes.c_uint32),
        ("num_succs", ctypes.c_uint32),
        ("livein_offset", ctypes.c_uint32),
        ("num_liveins", ctypes.c_uint32),
        ("pred_offset", ctypes.c_uint32),
        ("num_preds", ctypes.c_uint32),
        ("ir_block", ctypes.c_char_p),
    ]


class C_PyLLVMMIRResult(ctypes.Structure):
    _fields_ = [
        ("changed", ctypes.c_uint32),
        ("string_arena", ctypes.c_void_p),
        ("frame_objects", ctypes.POINTER(C_PyLLVMFrameObject)),
        ("num_frame_objects", ctypes.c_uint32),
        ("vregs", ctypes.POINTER(C_PyLLVMVRegDecl)),
        ("num_vregs", ctypes.c_uint32),
        ("operands", ctypes.POINTER(C_PyLLVMExportOperand)),
        ("num_operands", ctypes.c_uint32),
        ("instrs", ctypes.POINTER(C_PyLLVMExportInstr)),
        ("num_instrs", ctypes.c_uint32),
        ("blocks", ctypes.POINTER(C_PyLLVMExportBlock)),
        ("num_blocks", ctypes.c_uint32),
        ("succs", ctypes.POINTER(ctypes.c_uint32)),
        ("num_succs", ctypes.c_uint32),
        ("succ_probs", ctypes.POINTER(ctypes.c_uint32)),
        ("liveins", ctypes.POINTER(ctypes.c_char_p)),
        ("num_liveins", ctypes.c_uint32),
        ("preds", ctypes.POINTER(ctypes.c_uint32)),
        ("num_preds", ctypes.c_uint32),
    ]


_LIB: Optional[ctypes.CDLL] = None


def load_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load libpyllvm15.so and verify ABI compatibility; fail loudly if missing."""
    global _LIB
    use_default = so_path is None
    resolved = _resolve_default_so_path() if use_default else so_path
    if _LIB is not None and use_default:
        return _LIB

    if not resolved.exists():
        raise PyLLVMError(
            PYLLVM_ERR_INTERNAL,
            f"libpyllvm15.so not found at {resolved}. "
            f"Build it with `cmake -B build && cmake --build build -j2`.",
        )
    # If a local libxml2.so.2 shim was built (hosts lacking system libxml2.so.2),
    # preload it RTLD_GLOBAL so libLLVM-15.so.1 satisfies DT_NEEDED libxml2.so.2.
    for _shim in (
        Path(resolved).parent / "libxml2.so.2",
        _REPO_ROOT / "third_party" / "prebuilts" / "llvm-15" / "lib" / "libxml2.so.2",
    ):
        if _shim.exists():
            ctypes.CDLL(str(_shim), mode=ctypes.RTLD_GLOBAL)
            break

    lib = ctypes.CDLL(str(resolved))

    lib.pyllvm_abi_version.argtypes = []
    lib.pyllvm_abi_version.restype = ctypes.c_uint32

    lib.pyllvm_llvm_version.argtypes = []
    lib.pyllvm_llvm_version.restype = ctypes.c_char_p

    lib.pyllvm_query_reg_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_query_reg_info.restype = ctypes.c_int

    lib.pyllvm_roundtrip_mir.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMSchedResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_roundtrip_mir.restype = ctypes.c_int

    lib.pyllvm_export_roundtrip_mir.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_export_roundtrip_mir.restype = ctypes.c_int

    lib.pyllvm_run_live_intervals.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMLiveInfoResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_live_intervals.restype = ctypes.c_int

    lib.pyllvm_run_machine_scheduler.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMSchedResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_machine_scheduler.restype = ctypes.c_int

    lib.pyllvm_run_register_coalescer.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_register_coalescer.restype = ctypes.c_int

    lib.pyllvm_run_rename_independent_subregs.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_rename_independent_subregs.restype = ctypes.c_int

    lib.pyllvm_run_regalloc.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_regalloc.restype = ctypes.c_int

    lib.pyllvm_run_codegen_pass.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.c_uint32,
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_codegen_pass.restype = ctypes.c_int

    lib.pyllvm_run_pipeline_35_to_46.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_pipeline_35_to_46.restype = ctypes.c_int

    lib.pyllvm_run_regalloc_with_ra_snapshot.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_regalloc_with_ra_snapshot.restype = ctypes.c_int

    lib.pyllvm_run_pipeline_35_to_46_with_ra_snapshot.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_pipeline_35_to_46_with_ra_snapshot.restype = ctypes.c_int

    lib.pyllvm_run_regalloc_with_snapshots.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_regalloc_with_snapshots.restype = ctypes.c_int

    lib.pyllvm_run_pipeline_35_to_46_with_snapshots.argtypes = [
        ctypes.POINTER(C_PyLLVMFunction),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(C_PyLLVMMIRResult),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_pipeline_35_to_46_with_snapshots.restype = ctypes.c_int

    lib.pyllvm_run_newpm_pass.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_newpm_pass.restype = ctypes.c_int

    lib.pyllvm_run_newpm_loop_pass.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pyllvm_run_newpm_loop_pass.restype = ctypes.c_int

    lib.pyllvm_free_sched_result.argtypes = [ctypes.POINTER(C_PyLLVMSchedResult)]
    lib.pyllvm_free_sched_result.restype = None

    lib.pyllvm_free_live_result.argtypes = [ctypes.POINTER(C_PyLLVMLiveInfoResult)]
    lib.pyllvm_free_live_result.restype = None

    lib.pyllvm_free_mir_result.argtypes = [ctypes.POINTER(C_PyLLVMMIRResult)]
    lib.pyllvm_free_mir_result.restype = None

    lib.pyllvm_free_string.argtypes = [ctypes.c_void_p]
    lib.pyllvm_free_string.restype = None

    abi = int(lib.pyllvm_abi_version())
    if abi != PYLLVM_ABI_VERSION:
        raise PyLLVMError(
            PYLLVM_ERR_INTERNAL,
            f"ABI mismatch: Python expects {PYLLVM_ABI_VERSION}, libpyllvm15.so has {abi}",
        )

    if use_default:
        _LIB = lib
    return lib


def _consume_err(lib: ctypes.CDLL, err_ptr: ctypes.c_void_p) -> str:
    if not err_ptr.value:
        return "unknown pyllvm error"
    try:
        return ctypes.cast(err_ptr, ctypes.c_char_p).value.decode("utf-8", "replace")
    finally:
        lib.pyllvm_free_string(err_ptr)


def llvm_version() -> str:
    lib = load_lib()
    return lib.pyllvm_llvm_version().decode("utf-8")


def query_reg_info(reg_class: str, subreg: str = "") -> tuple[int, int]:
    """Query (halfreg_weight, clipped_lane_mask) directly from LLVM 15 ValhallRegisterInfo."""
    lib = load_lib()
    w = ctypes.c_uint32(0)
    m = ctypes.c_uint64(0)
    err = ctypes.c_void_p(0)
    rc = lib.pyllvm_query_reg_info(
        reg_class.encode("utf-8"),
        subreg.encode("utf-8") if subreg else None,
        ctypes.byref(w),
        ctypes.byref(m),
        ctypes.byref(err),
    )
    if rc != PYLLVM_OK:
        raise PyLLVMError(rc, _consume_err(lib, err))
    return int(w.value), int(m.value)
