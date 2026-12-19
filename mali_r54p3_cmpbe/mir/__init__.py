"""MIR data model re-exports, Valhall halfreg lane-mask helpers, and FFI pass adapters."""

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
    parse_mir,
)

from .ffi_bridge import MachineSchedulerFFIAdapter, RegionScheduleOutcome
from .lane_masks import (
    VALHALL_RC_HALFREG_WEIGHT,
    VALHALL_RC_NUM_REGS,
    clip_lane_mask,
    full_lane_mask,
    operand_lane_mask,
    reg_class_halfregs,
)

__all__ = [
    "MachineBasicBlock",
    "MachineFunction",
    "MachineInstr",
    "MachineOperand",
    "MachineSchedulerFFIAdapter",
    "RegionScheduleOutcome",
    "VALHALL_RC_HALFREG_WEIGHT",
    "VALHALL_RC_NUM_REGS",
    "clip_lane_mask",
    "full_lane_mask",
    "operand_lane_mask",
    "parse_mir",
    "reg_class_halfregs",
]
