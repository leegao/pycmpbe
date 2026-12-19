"""pyllvm: First-principles LLVM 15 CodeGen FFI infrastructure for pycmpbe."""

from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_ABI_VERSION,
    PyLLVMError,
    llvm_version,
    load_lib,
    query_reg_info,
)
from mali_r54p3_cmpbe.pyllvm.passes import (
    LiveIntervalsReport,
    MachineSchedulerReport,
    VRegLiveInfo,
    export_roundtrip_mir_llvm15,
    roundtrip_mir_llvm15,
    run_live_intervals_llvm15,
    run_machine_scheduler_llvm15,
    run_register_coalescer_llvm15,
    run_rename_independent_subregs_llvm15,
    run_regalloc_llvm15,
)

__all__ = [
    "PYLLVM_ABI_VERSION",
    "PyLLVMError",
    "LiveIntervalsReport",
    "MachineSchedulerReport",
    "VRegLiveInfo",
    "llvm_version",
    "load_lib",
    "query_reg_info",
    "roundtrip_mir_llvm15",
    "export_roundtrip_mir_llvm15",
    "run_live_intervals_llvm15",
    "run_machine_scheduler_llvm15",
    "run_register_coalescer_llvm15",
    "run_rename_independent_subregs_llvm15",
    "run_regalloc_llvm15",
]
