"""Valhall register-class weights and clipped halfreg lane-mask helpers.

All weights and counts are grounded in ``libGLES_mali.so``:
- ``RegClassInfo`` table at ``0x48b0dc`` (stride 8: ``{weight, num_regs}``)
- Single pressure set ``PSet 0`` table at ``0x48bab4`` (``{0, -1}``)

Importantly, full-register operands (empty ``subreg``) are clipped to the
register class's halfreg width (e.g. ``0x3`` for 32-bit ``gpregs``, **not**
``0xFFFF``) to match LLVM 15's ``LaneBitmask`` accounting.
"""

from __future__ import annotations

from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineOperand

# RegClass name -> halfreg weight (16-bit units)
VALHALL_RC_HALFREG_WEIGHT: dict[str, int] = {
    "gp16regs": 1,   # RC[1]
    "gpregs": 2,     # RC[21] (32-bit)
    "gp48regs": 3,   # RC[26]
    "gp64regs": 4,   # RC[29]
    "gp96regs": 6,   # RC[32]
    "gp128regs": 8,  # RC[36]
    "gp160regs": 10, # RC[40]
    "gp192regs": 12,
    "gp224regs": 14,
    "gp256regs": 16,
}

# RegClass name -> physical register count from RegClassInfo @ 0x48b0dc
VALHALL_RC_NUM_REGS: dict[str, int] = {
    "gp16regs": 128,
    "gpregs": 128,
    "gp48regs": 96,
    "gp64regs": 128,
    "gp96regs": 126,
    "gp128regs": 128,
    "gp160regs": 126,
}

# Subregister name -> halfreg lane mask
_SUBREG_LANE_MASKS: dict[str, int] = {
    "subreg_h0": 0x1,
    "subreg_h1": 0x2,
    "subreg_0": 0x3,
    "subreg_1": 0xC,
    "subreg_2": 0x30,
    "subreg_3": 0xC0,
    "subreg_4": 0x300,
    "subreg_5": 0xC00,
    "subreg_6": 0x3000,
    "subreg_7": 0xC000,
    "subreg_0_1": 0xF,
    "subreg_1_2": 0x3C,
    "subreg_2_3": 0xF0,
    "subreg_0_1_2": 0x3F,
    "subreg_1_2_3": 0xFC,
}


def reg_class_halfregs(reg_class: str) -> int:
    """Return halfreg width of ``reg_class`` (defaults to 2 for 32-bit gpregs)."""
    return VALHALL_RC_HALFREG_WEIGHT.get(reg_class, 2)


def full_lane_mask(reg_class: str) -> int:
    """Return the exact full-width halfreg lane mask for ``reg_class``."""
    width = reg_class_halfregs(reg_class)
    return (1 << width) - 1


def clip_lane_mask(mask: int, reg_class: str) -> int:
    """Clip an arbitrary lane bitmask to ``reg_class``'s halfreg width."""
    return mask & full_lane_mask(reg_class)


def operand_lane_mask(op: MachineOperand, vreg_classes: dict[int, str] | None = None) -> int:
    """Return the clipped halfreg lane mask touched by ``op``."""
    rc = op.reg_class
    if not rc and vreg_classes is not None and op.vreg is not None:
        rc = vreg_classes.get(op.vreg, "")
    if not rc:
        rc = "gpregs"
    if op.subreg:
        sub = _SUBREG_LANE_MASKS.get(op.subreg)
        if sub is not None:
            return clip_lane_mask(sub, rc)
    return full_lane_mask(rc)
