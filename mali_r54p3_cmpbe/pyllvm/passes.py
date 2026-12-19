"""High-level LLVM 15 MIR pass runners backed by libpyllvm15.so."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineFunction
from mali_r54p3_cmpbe.pyllvm.ffi import (
    C_PyLLVMLiveInfoResult,
    C_PyLLVMMIRResult,
    C_PyLLVMSchedResult,
    PYLLVM_OK,
    PyLLVMError,
    _consume_err,
    load_lib,
)
from mali_r54p3_cmpbe.pyllvm.mir_adapter import (
    apply_sched_result,
    decode_machine_function,
    encode_machine_function,
)


@dataclass
class VRegLiveInfo:
    mir_vreg_id: int
    num_segments: int
    num_subranges: int
    combined_lane_mask: int
    start_slot: int
    end_slot: int


@dataclass
class LiveIntervalsReport:
    vregs: dict[int, VRegLiveInfo]
    block_max_gp16_pressure: list[int]


@dataclass
class MachineSchedulerReport:
    changed: bool
    block_max_gp16_pressure: list[int]


def roundtrip_mir_llvm15(mf: MachineFunction, *, verify: bool = False) -> bool:
    """Build a real llvm::MachineFunction from ``mf`` and export its order unchanged."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMSchedResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_roundtrip_mir(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        changed, _ = apply_sched_result(mf, encoded, res, update_flags=False)
        return not changed
    finally:
        lib.pyllvm_free_sched_result(ctypes.byref(res))


def export_roundtrip_mir_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Full ABI v2 structural round-trip: import into LLVM 15 MF and export back."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_export_roundtrip_mir(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_live_intervals_llvm15(
    mf: MachineFunction, *, rp_limit: int = 128
) -> LiveIntervalsReport:
    """Run upstream LLVM 15 SlotIndexes + LiveIntervals + RegPressureTracker on ``mf``."""
    lib = load_lib()
    encoded = encode_machine_function(mf, rp_limit=rp_limit)
    res = C_PyLLVMLiveInfoResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_live_intervals(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))

        vregs: dict[int, VRegLiveInfo] = {}
        for i in range(res.num_vregs):
            v = res.vregs[i]
            vregs[int(v.mir_vreg_id)] = VRegLiveInfo(
                mir_vreg_id=int(v.mir_vreg_id),
                num_segments=int(v.num_segments),
                num_subranges=int(v.num_subranges),
                combined_lane_mask=int(v.combined_lane_mask),
                start_slot=int(v.start_slot),
                end_slot=int(v.end_slot),
            )
        block_rp = [int(res.block_max_gp16_pressure[i]) for i in range(res.num_blocks)]
        return LiveIntervalsReport(vregs=vregs, block_max_gp16_pressure=block_rp)
    finally:
        lib.pyllvm_free_live_result(ctypes.byref(res))


def run_machine_scheduler_llvm15(
    mf: MachineFunction,
    *,
    rp_limit: int = 0,
    enable_tex_sched: bool = False,
    enable_tex_early: bool = False,
) -> MachineSchedulerReport:
    """Run upstream LLVM 15 ScheduleDAGMILive + ValhallPreRASchedulingStrategy on ``mf``.

    ``rp_limit=0`` (default) selects dynamic per-region GP16 pressure limits
    (64 for regions with max GP16 pressure < 124, else 128).
    """
    lib = load_lib()
    encoded = encode_machine_function(
        mf,
        rp_limit=rp_limit,
        enable_tex_sched=enable_tex_sched,
        enable_tex_early=enable_tex_early,
    )
    res = C_PyLLVMSchedResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_machine_scheduler(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        changed, block_rp = apply_sched_result(mf, encoded, res, update_flags=True)
        return MachineSchedulerReport(changed=changed, block_max_gp16_pressure=block_rp)
    finally:
        lib.pyllvm_free_sched_result(ctypes.byref(res))


def run_register_coalescer_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 Simple Register Coalescing on ``mf`` and return mutated MF."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_register_coalescer(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_rename_independent_subregs_llvm15(
    mf: MachineFunction, *, verify: bool = False
) -> MachineFunction:
    """Run upstream LLVM 15 RenameIndependentSubregs on ``mf`` and return mutated MF."""
    lib = load_lib()
    encoded = encode_machine_function(mf, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_rename_independent_subregs(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        return decode_machine_function(mf, encoded, res)
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))


def run_regalloc_llvm15(
    mf: MachineFunction, *, verify: bool = False, rp_limit: int = 128
) -> MachineFunction:
    """Run upstream LLVM 15 RAGreedy + VirtRegRewriter + StackSlotColoring on ``mf``."""
    lib = load_lib()
    encoded = encode_machine_function(mf, rp_limit=rp_limit, verify=verify)
    res = C_PyLLVMMIRResult()
    err = ctypes.c_void_p(0)
    try:
        rc = lib.pyllvm_run_regalloc(
            ctypes.byref(encoded.c_func), ctypes.byref(res), ctypes.byref(err)
        )
        if rc != PYLLVM_OK:
            raise PyLLVMError(rc, _consume_err(lib, err))
        mf_out = decode_machine_function(mf, encoded, res)
        props = [prop.strip() for prop in mf_out.properties.split(",") if prop.strip()]
        if "NoVRegs" not in props:
            if "TracksLiveness" in props:
                props.insert(props.index("TracksLiveness") + 1, "NoVRegs")
            else:
                props.append("NoVRegs")
            mf_out.properties = ", ".join(props)
        return mf_out
    finally:
        lib.pyllvm_free_mir_result(ctypes.byref(res))
