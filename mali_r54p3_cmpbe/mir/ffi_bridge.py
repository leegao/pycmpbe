"""FFI bridge adapter connecting ``mali_r54p3_cmpbe.mir`` functions to pyllvm."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
)
from mali_r54p3_cmpbe.pyllvm import (
    llvm_version,
    run_machine_scheduler_llvm15,
)


@dataclass(frozen=True)
class RegionScheduleOutcome:
    """Result of scheduling a single MIR basic-block region through pyllvm."""

    backend: str
    status: int
    order: list[int]
    pset_limit: int
    instrs: list[MachineInstr]


class MachineSchedulerFFIAdapter:
    """Schedules MIR basic blocks or regions via ``pyllvm`` (real LLVM 15)."""

    @property
    def backend_name(self) -> str:
        return "llvm-15"

    def schedule_region(
        self,
        instrs: list[MachineInstr],
        *,
        pset_limit_fn: Optional[Callable[[int], int]] = None,
        enable_full_reg_mode_delta_h: bool = True,
        try_enable_tex_scheduler: bool = False,
    ) -> RegionScheduleOutcome:
        n = len(instrs)
        limit = pset_limit_fn(0) if pset_limit_fn else 128
        if n <= 1:
            return RegionScheduleOutcome(
                backend=self.backend_name,
                status=0,
                order=list(range(n)),
                pset_limit=limit,
                instrs=list(instrs),
            )

        orig_ids = {id(mi): i for i, mi in enumerate(instrs)}
        bb = MachineBasicBlock(mbb_id=0, instrs=list(instrs))
        mf = MachineFunction(name="region", blocks=[bb])
        run_machine_scheduler_llvm15(
            mf,
            rp_limit=limit,
            enable_tex_sched=try_enable_tex_scheduler,
        )
        order = [orig_ids[id(mi)] for mi in bb.instrs]
        return RegionScheduleOutcome(
            backend=self.backend_name,
            status=0,
            order=order,
            pset_limit=limit,
            instrs=list(bb.instrs),
        )

    def schedule_block(
        self,
        mbb: MachineBasicBlock,
        *,
        pset_limit_fn: Optional[Callable[[int], int]] = None,
    ) -> RegionScheduleOutcome:
        return self.schedule_region(mbb.instrs, pset_limit_fn=pset_limit_fn)
