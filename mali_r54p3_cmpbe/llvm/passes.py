"""Catalog of LLVM 15 MIR/CodeGen passes targeted by the FFI backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MIRPassDescriptor:
    """Maps a pycmpbe MIR pass name to its upstream LLVM 15 header and class."""

    name: str
    llvm_header: str
    llvm_class: str
    stage: str  # "pre_ra" | "ra" | "post_ra" | "isel"
    ffi_symbol: str = ""
    notes: str = ""


LLVM15_MIR_PASSES: dict[str, MIRPassDescriptor] = {
    "MachineScheduler": MIRPassDescriptor(
        name="MachineScheduler",
        llvm_header="llvm/CodeGen/MachineScheduler.h",
        llvm_class="llvm::ScheduleDAGMILive",
        stage="pre_ra",
        ffi_symbol="llvm15_sched_run",
        notes="Primary FFI target; PSet 0 halfreg pressure with Valhall hooks.",
    ),
    "RegisterPressure": MIRPassDescriptor(
        name="RegisterPressure",
        llvm_header="llvm/CodeGen/RegisterPressure.h",
        llvm_class="llvm::RegPressureTracker",
        stage="pre_ra",
        notes="Tracks upward/downward halfreg pressure and lane masks.",
    ),
    "RegisterCoalescer": MIRPassDescriptor(
        name="RegisterCoalescer",
        llvm_header="llvm/CodeGen/LiveIntervals.h",
        llvm_class="llvm::RegisterCoalescer",
        stage="ra",
        notes="Coalesces COPYs using live intervals before RAGreedy.",
    ),
    "RAGreedy": MIRPassDescriptor(
        name="RAGreedy",
        llvm_header="llvm/CodeGen/LiveRegMatrix.h",
        llvm_class="llvm::RAGreedy",
        stage="ra",
        notes="Greedy register allocator backed by LiveRegMatrix and VirtRegMap.",
    ),
    "VirtRegRewriter": MIRPassDescriptor(
        name="VirtRegRewriter",
        llvm_header="llvm/CodeGen/VirtRegMap.h",
        llvm_class="llvm::VirtRegRewriter",
        stage="ra",
        notes="Rewrites virtual registers to assigned physical registers.",
    ),
    "MachineCSE": MIRPassDescriptor(
        name="MachineCSE",
        llvm_header="llvm/CodeGen/MachineDominators.h",
        llvm_class="llvm::MachineCSE",
        stage="pre_ra",
        notes="Eliminates common subexpressions across MachineBasicBlocks.",
    ),
    "MachineLICM": MIRPassDescriptor(
        name="MachineLICM",
        llvm_header="llvm/CodeGen/MachineLoopInfo.h",
        llvm_class="llvm::MachineLICM",
        stage="pre_ra",
        notes="Hoists loop-invariant MachineInstrs out of loops.",
    ),
    "MIRParser": MIRPassDescriptor(
        name="MIRParser",
        llvm_header="llvm/CodeGen/MIRParser/MIRParser.h",
        llvm_class="llvm::MIRParser",
        stage="isel",
        notes="Parses serialized MIR text into llvm::MachineFunction.",
    ),
    "MIRPrinter": MIRPassDescriptor(
        name="MIRPrinter",
        llvm_header="llvm/CodeGen/MIRPrinter.h",
        llvm_class="llvm::MIRPrinter",
        stage="post_ra",
        notes="Emits llvm::MachineFunction back to MIR text.",
    ),
}


def get_mir_pass(name: str) -> Optional[MIRPassDescriptor]:
    return LLVM15_MIR_PASSES.get(name)


def list_mir_passes(stage: Optional[str] = None) -> list[MIRPassDescriptor]:
    passes = list(LLVM15_MIR_PASSES.values())
    if stage is not None:
        return [p for p in passes if p.stage == stage]
    return passes
