"""Layer 6 Pre-RA Valhall SSA MIR passes (ValhallTexCombine -> ValhallGlobalConstProp).

Implements the exact pre-register-allocation Valhall MIR pass sequence observed
in ARM Mali r54p3 (`libGLES_mali.so`), including the unhooked LLVM passes
(`FinalizeISel`, `DeadMachineInstructionElim`, `MaliRemoveKillFlag`) that run
between `ValhallDAGToDAGISel` and `ValhallTexCombine`.
"""
from __future__ import annotations

import os
import re

from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock, MachineFunction,
    MachineInstr,
    MachineOperand,
    format_mir,
    parse_mir,
)

# ---------------------------------------------------------------------------
# Shared MIR SSA utilities
# ---------------------------------------------------------------------------

_SIDE_EFFECT_OPCODES = frozenset({
    "C_EOS", "STORE_i32", "STORE_i64", "STORE_i128", "ST_CVT_CO_i128",
    "PSEUDO_BLEND_v4f32", "PSEUDO_ATEST_XHX", "DISCARD_f32", "BARRIER",
    "PSEUDO_ATOM1_i32", "BRANCH", "BRANCH_HX", "BRANCH_TRUE", "JUMP_LOCAL",
})


import re as _re
_RAW_VREG_RE = _re.compile(r"^%(\d+)")


def _vreg_use_counts(mf: MachineFunction) -> dict[int, int]:
    counts: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    counts[u.vreg] = counts.get(u.vreg, 0) + 1
                elif u.kind == "raw":
                    m = _RAW_VREG_RE.match(u.text)
                    if m:
                        vid = int(m.group(1))
                        counts[vid] = counts.get(vid, 0) + 1
    return counts


def _dead_machine_instruction_elim(
    mf: MachineFunction, *, keep_vregs: set[int] | frozenset[int] = frozenset()
) -> bool:
    """Iteratively remove pure SSA instructions whose defined vregs have 0 uses."""
    changed = False
    while True:
        uses = _vreg_use_counts(mf)
        step_changed = False
        for bb in mf.blocks:
            new_instrs: list[MachineInstr] = []
            for mi in bb.instrs:
                if (
                    mi.defs
                    and mi.opcode not in _SIDE_EFFECT_OPCODES
                    and not mi.mem_operands
                    and all(
                        d.kind == "vreg"
                        and d.vreg is not None
                        and d.vreg not in keep_vregs
                        and uses.get(d.vreg, 0) == 0
                        for d in mi.defs
                    )
                    and not (mi.opcode == "COPY" and mi.uses and mi.uses[0].kind == "physreg")
                ):
                    step_changed = True
                    changed = True
                    continue
                new_instrs.append(mi)
            bb.instrs = new_instrs
        if not step_changed:
            break
    return changed


def _mali_remove_kill_flag(mf: MachineFunction) -> bool:
    """Lift of `MaliRemoveKillFlag::runOnMachineFunction` (`0x23fe520`)."""
    changed = False
    for bb in mf.blocks:
        for mi in bb.instrs:
            for op in mi.uses:
                if op.is_kill:
                    op.is_kill = False
                    changed = True
    return changed


def _finalize_isel(mf: MachineFunction) -> bool:
    """Lift of `FinalizeISel` (`0x271d320`) + `PeepholeOptimizer` (`0x27ec860`).

    Expands `PSEUDO_MOV_i64` (imm and `$blenddescriptorN`), `PSEUDO_ATOM1_i32`,
    `PSEUDO_ATEST_XHX`, and `PSEUDO_BLEND_v4f32`, and folds `LD_VAR_IMM_W_v4f32`
    consuming a `(IMPLICIT_DEF, halfreg_0, %h123, halfreg_1)` REG_SEQUENCE into
    `LD_VAR_IMM_W_XHXX_v4f32 %h123`.
    """
    changed = False
    uses_map = _vreg_use_counts(mf)
    sincos_lanes: dict[int, tuple[int, int]] = {}


    for bb in mf.blocks:
        new_instrs: list[MachineInstr] = []
        for mi in bb.instrs:
            if (
                mi.opcode == "PSEUDO_MOV_i64"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
            ):
                val64 = mi.uses[0].imm & 0xFFFFFFFFFFFFFFFF
                lo = val64 & 0xFFFFFFFF
                hi = (val64 >> 32) & 0xFFFFFFFF
                existing_imm = {
                    prev.uses[0].imm: prev.defs[0].vreg
                    for prev in new_instrs
                    if prev.opcode == "MOV_IMM_i32" and prev.defs and prev.defs[0].vreg is not None and prev.uses and prev.uses[0].kind == "imm"
                }
                dst = mi.defs[0]
                v_lo = mf.new_vreg("gpregs")
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_IMM_i32",
                        defs=[MachineOperand(kind="vreg", vreg=v_lo, reg_class="gpregs", is_def=True)],
                        uses=[
                            MachineOperand(kind="imm", imm=lo, text=str(lo)),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                v_hi = mf.new_vreg("gpregs")
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_IMM_i32",
                        defs=[MachineOperand(kind="vreg", vreg=v_hi, reg_class="gpregs", is_def=True)],
                        uses=[
                            MachineOperand(kind="imm", imm=hi, text=str(hi)),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="REG_SEQUENCE",
                        defs=[dst.clone()],
                        uses=[
                            MachineOperand(kind="vreg", vreg=v_lo, reg_class="gpregs"),
                            MachineOperand(kind="subreg", text="%subreg.subreg_0"),
                            MachineOperand(kind="vreg", vreg=v_hi, reg_class="gpregs"),
                            MachineOperand(kind="subreg", text="%subreg.subreg_1"),
                        ],
                    )
                )
                changed = True
            elif (
                mi.opcode == "PSEUDO_MOV_i64"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.uses[0].kind == "physreg"
            ):
                bname = mi.uses[0].text
                v_lo = mf.new_vreg("gpregs")
                v_hi = mf.new_vreg("gpregs")
                dst = mi.defs[0]
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_i32",
                        defs=[MachineOperand(kind="vreg", vreg=v_lo, reg_class="gpregs", is_def=True)],
                        uses=[
                            MachineOperand(kind="physreg", text=f"{bname}w0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="MOV_i32",
                        defs=[MachineOperand(kind="vreg", vreg=v_hi, reg_class="gpregs", is_def=True)],
                        uses=[
                            MachineOperand(kind="physreg", text=f"{bname}w1"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="REG_SEQUENCE",
                        defs=[dst.clone()],
                        uses=[
                            MachineOperand(kind="vreg", vreg=v_lo, reg_class="gpregs"),
                            MachineOperand(kind="subreg", text="%subreg.subreg_0"),
                            MachineOperand(kind="vreg", vreg=v_hi, reg_class="gpregs"),
                            MachineOperand(kind="subreg", text="%subreg.subreg_1"),
                        ],
                    )
                )
                changed = True
            elif mi.opcode == "PSEUDO_ATOM1_i32" and mi.defs and mi.defs[0].vreg is not None:
                if uses_map.get(mi.defs[0].vreg, 0) > 0:
                    mi.opcode = "ATOM1_RETURN_i32"
                    changed = True
                new_instrs.append(mi)
            elif mi.opcode == "PSEUDO_ATOM_i32" and mi.defs and mi.defs[0].vreg is not None:
                if uses_map.get(mi.defs[0].vreg, 0) > 0:
                    mi.opcode = "ATOM_RETURN_i32"
                else:
                    mi.opcode = "ATOM_i32"
                    mi.defs = []
                    for u in mi.uses:
                        u.is_kill = False
                changed = True
                new_instrs.append(mi)
            elif mi.opcode == "PSEUDO_ATEST_XHX" and len(mi.defs) == 1 and len(mi.uses) >= 4:
                v_imp = mf.new_vreg("gp16hiregs")
                v_seq = mf.new_vreg("gpregs")
                v_res = mf.new_vreg("gpregs")
                imm_op = mi.uses[0].clone()
                cov_op = mi.uses[2].clone()
                imm_op.is_kill = False
                cov_op.is_kill = False
                new_instrs.append(
                    MachineInstr(
                        opcode="IMPLICIT_DEF",
                        defs=[MachineOperand(kind="vreg", vreg=v_imp, reg_class="gp16hiregs", is_def=True)],
                        uses=[],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="REG_SEQUENCE",
                        defs=[MachineOperand(kind="vreg", vreg=v_seq, reg_class="gpregs", is_def=True)],
                        uses=[
                            cov_op,
                            MachineOperand(kind="subreg", text="%subreg.halfreg_0"),
                            MachineOperand(kind="vreg", vreg=v_imp, reg_class="gp16hiregs"),
                            MachineOperand(kind="subreg", text="%subreg.halfreg_1"),
                        ],
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="ATEST_XXHX",
                        defs=[MachineOperand(kind="vreg", vreg=v_res, reg_class="gpregs", is_def=True)],
                        uses=[
                            MachineOperand(kind="raw", text=f"%{v_seq}:gpregs(tied-def 0)"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            imm_op,
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="physreg", text="$atestdatumw0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                        ],
                        mem_operands=mi.mem_operands,
                    )
                )
                new_instrs.append(
                    MachineInstr(
                        opcode="COPY",
                        defs=[mi.defs[0].clone()],
                        uses=[MachineOperand(kind="vreg", vreg=v_res, reg_class="gpregs", subreg="halfreg_0")],
                    )
                )
                changed = True
            elif mi.opcode == "PSEUDO_BLEND_v4f32" and len(mi.uses) == 4:
                c_op, d_op, cov_op, h123_op = [u.clone() for u in mi.uses]
                for u in (c_op, d_op, cov_op, h123_op):
                    u.is_kill = False
                h123_op.is_implicit = True
                new_instrs.append(
                    MachineInstr(
                        opcode="BLEND_FRAG_XXXH_v4f32",
                        defs=[],
                        uses=[
                            c_op,
                            MachineOperand(kind="imm", imm=0, text="0"),
                            d_op,
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=0, text="0"),
                            cov_op,
                            MachineOperand(kind="imm", imm=0, text="0"),
                            MachineOperand(kind="imm", imm=52256770, text="52256770"),
                            h123_op,
                        ],
                        mem_operands=mi.mem_operands,
                    )
                )
                changed = True
            elif mi.opcode == "PSEUDO_FRECIP_FAST_f32" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                mi.opcode = "FRCP_f32"
                mi.uses[0].is_kill = False
                changed = True
                new_instrs.append(mi)
            elif mi.opcode == "PSEUDO_FRSQRT_FAST_f32" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                mi.opcode = "FRSQ_f32"
                mi.uses[0].is_kill = False
                changed = True
                new_instrs.append(mi)
            elif mi.opcode == "PSEUDO_FSQRT_FAST_f32" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                x_op = mi.uses[0].clone()
                x_op.is_kill = False
                fl = list(mi.flags)
                v_rsq = mf.new_vreg("gpregs")
                new_instrs.extend([
                    MachineInstr("FRSQ_f32", [MachineOperand("vreg", vreg=v_rsq, reg_class="gpregs", is_def=True)], [x_op, MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("FRCP_f32", [mi.defs[0].clone()], [MachineOperand("vreg", vreg=v_rsq, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                ])
                changed = True
            elif mi.opcode == "PSEUDO_CUBEMAP" and len(mi.defs) == 1 and len(mi.uses) >= 3:
                x_op = mi.uses[0].clone()
                y_op = mi.uses[1].clone()
                z_op = mi.uses[2].clone()
                for op in (x_op, y_op, z_op):
                    op.is_kill = False
                im0 = lambda: MachineOperand("imm", imm=0, text="0")
                imv = lambda n: MachineOperand("imm", imm=n, text=str(n))
                vr = lambda v: MachineOperand("vreg", vreg=v, reg_class="gpregs")
                vd = lambda v: MachineOperand("vreg", vreg=v, reg_class="gpregs", is_def=True)
                v_f1 = mf.new_vreg("gpregs")
                v_f2 = mf.new_vreg("gpregs")
                v_rcp = mf.new_vreg("gpregs")
                v_half = mf.new_vreg("gpregs")
                v_sc = mf.new_vreg("gpregs")
                v_ssel = mf.new_vreg("gpregs")
                v_s = mf.new_vreg("gpregs")
                v_tsel = mf.new_vreg("gpregs")
                v_t = mf.new_vreg("gpregs")
                v_mask = mf.new_vreg("gpregs")
                v_mux = mf.new_vreg("gpregs")
                new_instrs.extend([
                    MachineInstr("CUBEFACE1", [vd(v_f1)], [x_op.clone(), im0(), y_op.clone(), im0(), z_op.clone(), im0(), im0()]),
                    MachineInstr("CUBEFACE2", [vd(v_f2)], [x_op.clone(), im0(), y_op.clone(), im0(), z_op.clone(), im0(), im0()]),
                    MachineInstr("FRCP_f32", [vd(v_rcp)], [vr(v_f1), im0(), im0()]),
                    MachineInstr("MOV_IMM_i32", [vd(v_half)], [imv(1056964608), im0(), im0()]),
                    MachineInstr("FMUL_f32", [vd(v_sc)], [vr(v_rcp), im0(), vr(v_half), im0(), im0()]),
                    MachineInstr("CUBE_SSEL", [vd(v_ssel)], [z_op.clone(), im0(), x_op.clone(), im0(), vr(v_f2), im0(), im0()]),
                    MachineInstr("FMA_f32", [vd(v_s)], [vr(v_sc), im0(), vr(v_ssel), im0(), vr(v_half), im0(), imv(67585)]),
                    MachineInstr("CUBE_TSEL", [vd(v_tsel)], [y_op.clone(), im0(), z_op.clone(), im0(), vr(v_f2), im0(), im0()]),
                    MachineInstr("FMA_f32", [vd(v_t)], [vr(v_sc), im0(), vr(v_tsel), im0(), vr(v_half), im0(), imv(67585)]),
                    MachineInstr("MOV_IMM_i32", [vd(v_mask)], [imv(536870911), im0(), im0()]),
                    MachineInstr("MUX_i32", [vd(v_mux)], [vr(v_s), im0(), vr(v_f2), im0(), vr(v_mask), im0(), imv(62465)]),
                    MachineInstr("REG_SEQUENCE", [mi.defs[0].clone()], [vr(v_mux), MachineOperand("subreg", text="%subreg.subreg_0"), vr(v_t), MachineOperand("subreg", text="%subreg.subreg_1")]),
                ])
                changed = True
            elif mi.opcode == "PSEUDO_FEXP2_FAST" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                x_op = mi.uses[0].clone()
                x_op.is_kill = False
                fl = list(mi.flags)
                v24 = mf.new_vreg("gpregs")
                v_ldexp = mf.new_vreg("gpregs")
                v_s32 = mf.new_vreg("gpregs")
                new_instrs.extend([
                    MachineInstr("MOV_IMM_i32", [MachineOperand("vreg", vreg=v24, reg_class="gpregs", is_def=True)], [MachineOperand("imm", imm=24, text="24"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("LDEXP_f32", [MachineOperand("vreg", vreg=v_ldexp, reg_class="gpregs", is_def=True)], [x_op.clone(), MachineOperand("imm", imm=0, text="0"), MachineOperand("vreg", vreg=v24, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("F32_TO_S32", [MachineOperand("vreg", vreg=v_s32, reg_class="gpregs", is_def=True)], [MachineOperand("vreg", vreg=v_ldexp, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("FEXP_f32", [mi.defs[0].clone()], [MachineOperand("vreg", vreg=v_s32, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), x_op.clone(), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                ])
                changed = True
            elif mi.opcode == "PSEUDO_FEXP2_MUL_FAST" and len(mi.defs) == 1 and len(mi.uses) >= 3:
                a_op = mi.uses[0].clone()
                b_op = mi.uses[2].clone()
                a_op.is_kill = False
                b_op.is_kill = False
                fl = list(mi.flags)
                v24 = mf.new_vreg("gpregs")
                v_mul = mf.new_vreg("gpregs")
                v_s32 = mf.new_vreg("gpregs")
                new_instrs.extend([
                    MachineInstr("MOV_IMM_i32", [MachineOperand("vreg", vreg=v24, reg_class="gpregs", is_def=True)], [MachineOperand("imm", imm=24, text="24"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("FMUL_RSCALE_f32", [MachineOperand("vreg", vreg=v_mul, reg_class="gpregs", is_def=True)], [a_op, MachineOperand("imm", imm=0, text="0"), b_op, MachineOperand("imm", imm=0, text="0"), MachineOperand("vreg", vreg=v24, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("F32_TO_S32", [MachineOperand("vreg", vreg=v_s32, reg_class="gpregs", is_def=True)], [MachineOperand("vreg", vreg=v_mul, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("FEXP_f32", [mi.defs[0].clone()], [MachineOperand("vreg", vreg=v_s32, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("vreg", vreg=v_mul, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                ])
                changed = True
            elif mi.opcode == "PSEUDO_FLOG2_FAST" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                x_op = mi.uses[0].clone()
                x_op.is_kill = False
                fl = list(mi.flags)
                v_exp = mf.new_vreg("gpregs")
                v_logd = mf.new_vreg("gpregs")
                v_m1 = mf.new_vreg("gpregs")
                v_lsc = mf.new_vreg("gpregs")
                v_fexp = mf.new_vreg("gpregs")
                new_instrs.extend([
                    MachineInstr("FREXPE_f32", [MachineOperand("vreg", vreg=v_exp, reg_class="gpregs", is_def=True)], [x_op.clone(), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=223233, text="223233")], flags=fl),
                    MachineInstr("FLOGD_f32", [MachineOperand("vreg", vreg=v_logd, reg_class="gpregs", is_def=True)], [x_op.clone(), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("MOV_IMM_i32", [MachineOperand("vreg", vreg=v_m1, reg_class="gpregs", is_def=True)], [MachineOperand("imm", imm=3212836864, text="3212836864"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("FADD_LSCALE_f32", [MachineOperand("vreg", vreg=v_lsc, reg_class="gpregs", is_def=True)], [MachineOperand("vreg", vreg=v_m1, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), x_op.clone(), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("S32_TO_F32", [MachineOperand("vreg", vreg=v_fexp, reg_class="gpregs", is_def=True)], [MachineOperand("vreg", vreg=v_exp, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                    MachineInstr("FMA_f32", [mi.defs[0].clone()], [MachineOperand("vreg", vreg=v_logd, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("vreg", vreg=v_lsc, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("vreg", vreg=v_fexp, reg_class="gpregs"), MachineOperand("imm", imm=0, text="0"), MachineOperand("imm", imm=0, text="0")], flags=fl),
                ])
                changed = True
            elif mi.opcode in ("PSEUDO_FSIN_GLES", "PSEUDO_FCOS_GLES") and len(mi.defs) == 1 and len(mi.uses) >= 1:
                is_sin = mi.opcode == "PSEUDO_FSIN_GLES"
                x_op = mi.uses[0].clone()
                x_op.is_kill = False
                fl = list(mi.flags)
                v_c0 = mf.new_vreg("gpregs")
                v_c1 = mf.new_vreg("gpregs")
                v_k = mf.new_vreg("gpregs")
                v_kf = mf.new_vreg("gpregs")
                v_c2 = mf.new_vreg("gpregs")
                v_r = mf.new_vreg("gpregs")
                v_st = mf.new_vreg("gpregs")
                v_ct = mf.new_vreg("gpregs")
                v_r2 = mf.new_vreg("gpregs")
                v_t1 = mf.new_vreg("gpregs")
                v_t2 = mf.new_vreg("gpregs")
                im0 = lambda: MachineOperand("imm", imm=0, text="0")
                imv = lambda n: MachineOperand("imm", imm=n, text=str(n))
                vr = lambda v: MachineOperand("vreg", vreg=v, reg_class="gpregs")
                vd = lambda v: MachineOperand("vreg", vreg=v, reg_class="gpregs", is_def=True)
                new_instrs.extend([
                    MachineInstr("MOV_IMM_i32", [vd(v_c0)], [imv(1059256707), im0(), im0()], flags=fl),
                    MachineInstr("MOV_IMM_i32", [vd(v_c1)], [imv(1228931072), im0(), im0()], flags=fl),
                    MachineInstr("FMA_f32", [vd(v_k)], [x_op.clone(), im0(), vr(v_c0), im0(), vr(v_c1), im0(), im0()], flags=fl),
                    MachineInstr("FADD_IMM_f32", [vd(v_kf)], [vr(v_k), im0(), imv(3376414720), im0(), im0()], flags=fl),
                    MachineInstr("MOV_IMM_i32", [vd(v_c2)], [imv(3217625051), im0(), im0()], flags=fl),
                    MachineInstr("FMA_f32", [vd(v_r)], [vr(v_kf), im0(), vr(v_c2), im0(), x_op.clone(), im0(), im0()], flags=fl),
                    MachineInstr("FSIN_TABLE_u6", [vd(v_st)], [vr(v_k), im0(), im0()], flags=fl),
                    MachineInstr("FCOS_TABLE_u6", [vd(v_ct)], [vr(v_k), im0(), im0()], flags=fl),
                    MachineInstr("FMUL_RSCALE_f32", [vd(v_r2)], [vr(v_r), im0(), vr(v_r), im0(), imv(-1), im0(), im0()], flags=fl),
                ])
                if is_sin:
                    new_instrs.extend([
                        MachineInstr("FMUL_f32", [vd(v_t1)], [vr(v_r2), im0(), vr(v_st), imv(236545), im0()], flags=fl),
                        MachineInstr("FMA_f32", [vd(v_t2)], [vr(v_r), im0(), vr(v_ct), imv(236545), vr(v_t1), imv(236545), imv(69633)], flags=fl),
                        MachineInstr("FADD_f32", [mi.defs[0].clone()], [vr(v_t2), imv(236545), vr(v_st), im0(), im0()], flags=fl),
                    ])
                else:
                    new_instrs.extend([
                        MachineInstr("FMUL_f32", [vd(v_t1)], [vr(v_r2), im0(), vr(v_ct), imv(236545), im0()], flags=fl),
                        MachineInstr("FMA_f32", [vd(v_t2)], [vr(v_r), im0(), vr(v_st), imv(236545), vr(v_t1), im0(), imv(69633)], flags=fl),
                        MachineInstr("FADD_f32", [mi.defs[0].clone()], [vr(v_t2), im0(), vr(v_ct), im0(), im0()], flags=fl),
                    ])
                changed = True
            elif mi.opcode == "PSEUDO_FSINCOS_GLES" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                x_op = mi.uses[0].clone()
                x_op.is_kill = False
                fl = list(mi.flags)
                im0 = lambda: MachineOperand("imm", imm=0, text="0")
                imv = lambda n: MachineOperand("imm", imm=n, text=str(n))
                vr = lambda v: MachineOperand("vreg", vreg=v, reg_class="gpregs")
                vd = lambda v: MachineOperand("vreg", vreg=v, reg_class="gpregs", is_def=True)
                v_c0 = mf.new_vreg("gpregs")
                v_c1 = mf.new_vreg("gpregs")
                v_k = mf.new_vreg("gpregs")
                v_kf = mf.new_vreg("gpregs")
                v_c2 = mf.new_vreg("gpregs")
                v_r = mf.new_vreg("gpregs")
                v_st = mf.new_vreg("gpregs")
                v_ct = mf.new_vreg("gpregs")
                v_r2 = mf.new_vreg("gpregs")
                v_s1 = mf.new_vreg("gpregs")
                v_s2 = mf.new_vreg("gpregs")
                v_sin = mf.new_vreg("gpregs")
                v_t1 = mf.new_vreg("gpregs")
                v_t2 = mf.new_vreg("gpregs")
                v_cos = mf.new_vreg("gpregs")
                new_instrs.extend([
                    MachineInstr("MOV_IMM_i32", [vd(v_c0)], [imv(1059256707), im0(), im0()], flags=fl),
                    MachineInstr("MOV_IMM_i32", [vd(v_c1)], [imv(1228931072), im0(), im0()], flags=fl),
                    MachineInstr("FMA_f32", [vd(v_k)], [x_op.clone(), im0(), vr(v_c0), im0(), vr(v_c1), im0(), im0()], flags=fl),
                    MachineInstr("FADD_IMM_f32", [vd(v_kf)], [vr(v_k), im0(), imv(3376414720), im0(), im0()], flags=fl),
                    MachineInstr("MOV_IMM_i32", [vd(v_c2)], [imv(3217625051), im0(), im0()], flags=fl),
                    MachineInstr("FMA_f32", [vd(v_r)], [vr(v_kf), im0(), vr(v_c2), im0(), x_op.clone(), im0(), im0()], flags=fl),
                    MachineInstr("FSIN_TABLE_u6", [vd(v_st)], [vr(v_k), im0(), im0()], flags=fl),
                    MachineInstr("FCOS_TABLE_u6", [vd(v_ct)], [vr(v_k), im0(), im0()], flags=fl),
                    MachineInstr("FMUL_RSCALE_f32", [vd(v_r2)], [vr(v_r), im0(), vr(v_r), im0(), imv(-1), im0(), im0()], flags=fl),
                    MachineInstr("FMUL_f32", [vd(v_s1)], [vr(v_r2), im0(), vr(v_st), imv(236545), im0()], flags=fl),
                    MachineInstr("FMA_f32", [vd(v_s2)], [vr(v_r), im0(), vr(v_ct), imv(236545), vr(v_s1), imv(236545), imv(69633)], flags=fl),
                    MachineInstr("FADD_f32", [vd(v_sin)], [vr(v_s2), imv(236545), vr(v_st), im0(), im0()], flags=fl),
                    MachineInstr("FMUL_f32", [vd(v_t1)], [vr(v_r2), im0(), vr(v_ct), imv(236545), im0()], flags=fl),
                    MachineInstr("FMA_f32", [vd(v_t2)], [vr(v_r), im0(), vr(v_st), imv(236545), vr(v_t1), im0(), imv(69633)], flags=fl),
                    MachineInstr("FADD_f32", [vd(v_cos)], [vr(v_t2), im0(), vr(v_ct), im0(), im0()], flags=fl),
                    MachineInstr("IMPLICIT_DEF", [MachineOperand("vreg", vreg=(v_undef := mf.new_vreg("gp64regs")), reg_class="gp64regs", is_def=True)], [], flags=fl),
                    MachineInstr("INSERT_SUBREG", [MachineOperand("vreg", vreg=(v_ins0 := mf.new_vreg("gp64regs")), reg_class="gp64regs", is_def=True)], [MachineOperand("raw", text=f"%{v_undef}:gp64regs(tied-def 0)"), vr(v_sin), MachineOperand("subreg", text="%subreg.subreg_0")], flags=fl),
                    MachineInstr("INSERT_SUBREG", [mi.defs[0].clone()], [MachineOperand("raw", text=f"%{v_ins0}:gp64regs(tied-def 0)"), vr(v_cos), MachineOperand("subreg", text="%subreg.subreg_1")], flags=fl),
                ])
                if mi.defs[0].vreg is not None:
                    sincos_lanes[mi.defs[0].vreg] = (v_sin, v_cos)
                changed = True
            else:
                new_instrs.append(mi)
        bb.instrs = new_instrs
    if sincos_lanes:
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg in sincos_lanes
                    and mi.uses[0].subreg in ("subreg_0", "subreg_1")
                ):
                    v_sin, v_cos = sincos_lanes[mi.uses[0].vreg]
                    tgt = v_sin if mi.uses[0].subreg == "subreg_0" else v_cos
                    mi.uses[0] = MachineOperand("vreg", vreg=tgt, reg_class="gpregs")
    return changed


def _fold_ld_var_imm_w_xhxx(mf: MachineFunction) -> bool:
    """Fold `REG_SEQUENCE %imp, halfreg_0, %hi, halfreg_1` into `LD_VAR_IMM_W_XHXX_*` / `LD_VAR_SPECIAL_W_XH_f32`.

    In ARM Mali r54p3, this swizzle fold executes inside `ValhallTexCombine` (not `FinalizeISel`).
    """
    imp_vregs = {
        mi.defs[0].vreg
        for bb in mf.blocks
        for mi in bb.instrs
        if mi.opcode == "IMPLICIT_DEF" and mi.defs and mi.defs[0].vreg is not None
    }
    hi_regseq: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].vreg in imp_vregs
                and mi.uses[1].text == "%subreg.halfreg_0"
                and mi.uses[3].text == "%subreg.halfreg_1"
            ):
                hi_regseq[mi.defs[0].vreg] = mi.uses[2].clone()
    if not hi_regseq:
        return False
    hi_regseq_copies: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1 and mi.defs[0].vreg is not None
                and len(mi.uses) == 1 and mi.uses[0].kind == "vreg"
                and not mi.uses[0].subreg
                and mi.uses[0].vreg in hi_regseq
            ):
                hi_regseq[mi.defs[0].vreg] = hi_regseq[mi.uses[0].vreg]
                hi_regseq_copies.add(mi.defs[0].vreg)
    changed = False
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode in ("LD_VAR_IMM_W_v4f32", "LD_VAR_IMM_W_v3f32", "LD_VAR_IMM_W_v2f32", "LD_VAR_IMM_W_f32")
                and mi.uses
                and mi.uses[0].vreg in hi_regseq
            ):
                mi.opcode = mi.opcode.replace("LD_VAR_IMM_W_", "LD_VAR_IMM_W_XHXX_")
                hi_op = hi_regseq[mi.uses[0].vreg].clone()
                hi_op.is_kill = False
                mi.uses[0] = hi_op
                changed = True
            elif (
                mi.opcode == "LD_VAR_SPECIAL_W_f32"
                and mi.uses
                and mi.uses[0].vreg in hi_regseq
                and mi.uses[0].vreg not in hi_regseq_copies
            ):
                mi.opcode = "LD_VAR_SPECIAL_W_XH_f32"
                hi_op = hi_regseq[mi.uses[0].vreg].clone()
                hi_op.is_kill = False
                mi.uses[0] = hi_op
                changed = True
    if changed:
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (
                    mi.opcode == "REG_SEQUENCE"
                    and mi.defs
                    and mi.defs[0].vreg in hi_regseq
                    and mi.defs[0].vreg not in hi_regseq_copies
                    and post_uses.get(mi.defs[0].vreg, 0) == 0
                )
                and not (
                    mi.opcode == "COPY"
                    and mi.defs
                    and mi.defs[0].vreg in hi_regseq_copies
                    and post_uses.get(mi.defs[0].vreg, 0) == 0
                )
            ]
    return changed


# ---------------------------------------------------------------------------
# Pre-RA Valhall MIR passes
# ---------------------------------------------------------------------------

# Valhall::TexWriteMask::getWMask (0x1fb6320) lookup table from libGLES_mali.so @ 0x478144
# Maps 4-bit RGBA write mask (1..15) -> 9-bit Valhall ModWrapper modifier ID.
_TEX_WMASK_TO_MOD_ID: dict[int, int] = {
    0b0001: 0x109,  # r
    0b0010: 0x072,  # g
    0b0011: 0x114,  # rg
    0b0100: 0x019,  # b
    0b0101: 0x10B,  # rb
    0b0110: 0x078,  # gb
    0b0111: 0x116,  # rgb
    0b1000: 0x002,  # a
    0b1001: 0x10A,  # ra
    0b1010: 0x073,  # ga
    0b1011: 0x115,  # rga
    0b1100: 0x03A,  # ba
    0b1101: 0x10C,  # rba
    0b1110: 0x079,  # gba
    0b1111: 0x117,  # rgba
}
_TEX_MOD_ID_TO_WMASK: dict[int, int] = {v: k for k, v in _TEX_WMASK_TO_MOD_ID.items()}

_TEX_WIDTH_TO_REGS: dict[str, int] = {"i32": 1, "i64": 2, "i96": 3, "i128": 4}
_TEX_REGS_TO_WIDTH_RC: dict[int, tuple[str, str]] = {
    1: ("i32", "gpregs"),
    2: ("i64", "gp64regs"),
    3: ("i96", "gp96regs"),
    4: ("i128", "gp128regs"),
}


def _unpack_mod_wrapper(text: str) -> list[int]:
    """Decode Valhall ModWrapper packed immediate: bits[0..9]=count, bits[10+9*i..18+9*i]=mod_id."""
    if text.startswith("i128 "):
        val = int(text[5:])
    else:
        val = int(text)
        if val < 0:
            val &= (1 << 64) - 1
    n = val & 0x3FF
    return [(val >> (10 + i * 9)) & 0x1FF for i in range(n)]


def _pack_mod_wrapper(mods: list[int]) -> tuple[Optional[int], str]:
    """Encode Valhall ModWrapper packed immediate -> (imm_int_or_None, text)."""
    n = len(mods)
    val = n
    for i, m in enumerate(mods):
        val |= (m & 0x1FF) << (10 + i * 9)
    if 10 + n * 9 > 64:
        return None, f"i128 {val}"
    if val >= (1 << 63):
        val -= (1 << 64)
    return val, str(val)


def _valhall_truncate_immediates(mf: MachineFunction) -> bool:
    """`ValhallTruncateImmediates` (`0x1fb7f60`): truncate negative 32-bit immediates to u32."""
    changed = False
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode.startswith("MOV_IMM_")
                and mi.uses
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
                and mi.uses[0].imm < 0
            ):
                uval = mi.uses[0].imm & 0xFFFFFFFF
                mi.uses[0] = MachineOperand(kind="imm", imm=uval, text=str(uval))
                changed = True
    return changed


def _parse_succ_probs(bb: MachineBasicBlock) -> list[tuple[int, int]]:
    """Parse successor (mbb_id, weight) pairs from bb.successors."""
    res: list[tuple[int, int]] = []
    seen: set[int] = set()
    for raw in bb.successors:
        # Stop at semicolon comment part if attached (e.g. "%bb.2(0x50000000); %bb.2(62.50%)")
        part = raw.split(";", 1)[0].strip()
        if not part.startswith("%bb."):
            continue
        rest = part[4:]
        if "(" in rest:
            id_s, w_s = rest.split("(", 1)
            w_s = w_s.rstrip(")")
            try:
                w = int(w_s, 0)
            except ValueError:
                w = 1
        else:
            id_s = rest
            w = 1
        if id_s.isdigit():
            mid = int(id_s)
            if mid not in seen:
                seen.add(mid)
                res.append((mid, w))
    return res


def _machine_block_placement(mf: MachineFunction) -> bool:
    """`MachineBlockPlacement` (`0x2776a60`): buildCFGChains + updateTerminators."""
    n = len(mf.blocks)
    if n <= 1:
        return False

    by_id: dict[int, MachineBasicBlock] = {b.mbb_id: b for b in mf.blocks}
    succs: dict[int, list[tuple[int, int]]] = {}
    preds: dict[int, list[int]] = {b.mbb_id: [] for b in mf.blocks}
    for b in mf.blocks:
        sp = _parse_succ_probs(b)
        succs[b.mbb_id] = sp
        for sid, _ in sp:
            if sid in preds and b.mbb_id not in preds[sid]:
                preds[sid].append(b.mbb_id)

    # Record original implicit fallthrough target for every block before reordering.
    orig_ft: dict[int, Optional[int]] = {}
    for i, b in enumerate(mf.blocks):
        nxt = mf.blocks[i + 1].mbb_id if i + 1 < n else None
        succ_ids = [sid for sid, _ in succs[b.mbb_id]]
        if not b.instrs:
            orig_ft[b.mbb_id] = nxt if nxt in succ_ids else None
        elif b.instrs[-1].opcode == "JUMP_LOCAL":
            orig_ft[b.mbb_id] = None
        elif b.instrs[-1].opcode in ("BRANCH", "BRANCH_HX"):
            t_id = int(b.instrs[-1].uses[2].text[4:]) if b.instrs[-1].uses[2].text.startswith("%bb.") else -1
            other = [s for s in succ_ids if s != t_id]
            orig_ft[b.mbb_id] = other[0] if other else (nxt if nxt in succ_ids else None)
        elif b.instrs[-1].opcode in ("C_EOS", "RET", "RETURN"):
            orig_ft[b.mbb_id] = None
        else:
            orig_ft[b.mbb_id] = nxt if nxt in succ_ids else (succ_ids[0] if len(succ_ids) == 1 else None)

    # Precompute reachability to identify loop backedges (p -> s is backedge iff s can reach p).
    def _can_reach(start: int, target: int) -> bool:
        if start == target:
            return True
        vis = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v, _ in succs.get(u, []):
                if v == target:
                    return True
                if v not in vis:
                    vis.add(v)
                    stack.append(v)
        return False

    # Compute dominators to identify true natural-loop backedges (u -> v where v dominates u).
    all_ids = {b.mbb_id for b in mf.blocks}
    entry_id = mf.blocks[0].mbb_id
    mbp_doms: dict[int, set[int]] = {entry_id: {entry_id}}
    for b in mf.blocks[1:]:
        mbp_doms[b.mbb_id] = set(all_ids)
    dom_chg = True
    while dom_chg:
        dom_chg = False
        for b in mf.blocks[1:]:
            bid = b.mbb_id
            ps = [pr for pr in preds.get(bid, []) if pr in mbp_doms]
            nd = (set.intersection(*(mbp_doms[pr] for pr in ps)) | {bid}) if ps else {bid}
            if nd != mbp_doms[bid]:
                mbp_doms[bid] = nd
                dom_chg = True

    backedges: set[tuple[int, int]] = set()
    for b in mf.blocks:
        for sid, _ in succs[b.mbb_id]:
            if sid in mbp_doms.get(b.mbb_id, ()):
                backedges.add((b.mbb_id, sid))

    # Compute forward-DAG block frequencies for LLVM MachineBlockPlacement::hasBetterLayoutPredecessor.
    succ_prob: dict[tuple[int, int], float] = {}
    for b in mf.blocks:
        sp = succs.get(b.mbb_id, [])
        tot_w = sum(w for _, w in sp)
        if tot_w > 0:
            for sid, w in sp:
                succ_prob[(b.mbb_id, sid)] = succ_prob.get((b.mbb_id, sid), 0.0) + (w / tot_w)
        elif sp:
            eq = 1.0 / len(sp)
            for sid, _ in sp:
                succ_prob[(b.mbb_id, sid)] = succ_prob.get((b.mbb_id, sid), 0.0) + eq

    # Compute natural-loop bodies and iterative block frequencies with loop mass conservation
    # (matching LLVM BlockFrequencyInfoImpl: exit flow of a loop equals its entry flow).
    mbp_loops: dict[int, set[int]] = {}
    for latch, hdr in backedges:
        lbody = {hdr, latch}
        stk = [latch] if latch != hdr else []
        while stk:
            cur = stk.pop()
            for pr in preds.get(cur, []):
                if pr not in lbody:
                    lbody.add(pr)
                    stk.append(pr)
        mbp_loops.setdefault(hdr, set()).update(lbody)

    fwd_preds: dict[int, list[int]] = {
        b.mbb_id: [p for p in preds.get(b.mbb_id, []) if (p, b.mbb_id) not in backedges]
        for b in mf.blocks
    }
    # Compute per-loop scale factor (innermost to outermost) so backedge mass stays in loop.
    loop_scale: dict[int, float] = {b.mbb_id: 1.0 for b in mf.blocks}
    for hdr, lbody in sorted(mbp_loops.items(), key=lambda kv: len(kv[1])):
        # Propagate unit mass from hdr inside lbody without crossing backedges to hdr.
        mass: dict[int, float] = {hdr: 1.0}
        l_in = {
            u: sum(1 for pr in fwd_preds.get(u, []) if pr in lbody)
            for u in lbody
        }
        q = [u for u in lbody if l_in[u] == 0]
        back_mass = 0.0
        while q:
            u = q.pop(0)
            mu = mass.get(u, 0.0) * (loop_scale[u] if u != hdr else 1.0)
            for sid, _ in succs.get(u, []):
                if sid == hdr and (u, sid) in backedges:
                    back_mass += mu * succ_prob.get((u, sid), 0.0)
                elif sid in lbody and (u, sid) not in backedges:
                    mass[sid] = mass.get(sid, 0.0) + mu * succ_prob.get((u, sid), 0.0)
                    l_in[sid] -= 1
                    if l_in[sid] == 0:
                        q.append(sid)
        exit_mass = max(1e-4, 1.0 - back_mass)
        loop_scale[hdr] = min(4096.0, 1.0 / exit_mass)

    block_freq: dict[int, float] = {mf.blocks[0].mbb_id: 1.0}
    in_deg = {b.mbb_id: len(fwd_preds[b.mbb_id]) for b in mf.blocks}
    topo_q = [b.mbb_id for b in mf.blocks if in_deg[b.mbb_id] == 0]
    while topo_q:
        u = topo_q.pop(0)
        fu = block_freq.get(u, 0.0) * loop_scale.get(u, 1.0)
        block_freq[u] = fu
        for sid, _ in succs.get(u, []):
            if (u, sid) in backedges:
                continue
            block_freq[sid] = block_freq.get(sid, 0.0) + fu * succ_prob.get((u, sid), 0.0)
            in_deg[sid] -= 1
            if in_deg[sid] == 0:
                topo_q.append(sid)

    def _has_unplaced_forward_pred(cur_id: int, cand_id: int, placed: set[int]) -> bool:
        for p in preds.get(cand_id, []):
            if p != cur_id and p not in placed and (p, cand_id) not in backedges:
                return True
        return False

    def _has_better_layout_pred(cur_id: int, cand_id: int, placed: set[int]) -> bool:
        # LLVM MachineBlockPlacement::hasBetterLayoutPredecessor:
        # allow cur_id -> cand_id to win over unplaced predecessors when cur_id's edge
        # frequency is at least 4x every unplaced forward predecessor (80% HotProb threshold).
        cur_ef = block_freq.get(cur_id, 0.0) * succ_prob.get((cur_id, cand_id), 0.0)
        for p in preds.get(cand_id, []):
            if p != cur_id and p not in placed and (p, cand_id) not in backedges:
                p_ef = block_freq.get(p, 0.0) * succ_prob.get((p, cand_id), 0.0)
                if cur_ef <= 0.0 or cur_ef < 4.0 * p_ef - 1e-12:
                    return True
        return False

    # LLVM MachineBlockPlacement::buildChain greedy layout.
    placed: set[int] = set()
    layout: list[MachineBasicBlock] = []
    worklist: list[int] = []
    in_wl: set[int] = set()

    cur_id: Optional[int] = mf.blocks[0].mbb_id
    while cur_id is not None:
        placed.add(cur_id)
        layout.append(by_id[cur_id])

        # Select best viable successor of cur_id.
        best_succ: Optional[int] = None
        best_weight = -1
        for sid, w in succs.get(cur_id, []):
            if sid in placed or (cur_id, sid) in backedges:
                continue
            if _has_better_layout_pred(cur_id, sid, placed):
                continue
            if w > best_weight:
                best_weight = w
                best_succ = sid

        # Queue remaining unplaced successors onto worklist.
        for sid, _ in succs.get(cur_id, []):
            if sid != best_succ and sid not in placed and sid not in in_wl:
                worklist.append(sid)
                in_wl.add(sid)

        if best_succ is not None:
            cur_id = best_succ
            continue

        # Pop next ready block from worklist (prefer one with all forward preds placed).
        nxt_pick: Optional[int] = None
        for idx, wid in enumerate(worklist):
            if wid in placed:
                continue
            if not _has_unplaced_forward_pred(-1, wid, placed):
                nxt_pick = wid
                worklist.pop(idx)
                break
        if nxt_pick is None:
            while worklist:
                wid = worklist.pop(0)
                if wid not in placed:
                    nxt_pick = wid
                    break
        if nxt_pick is None:
            for b in mf.blocks:
                if b.mbb_id not in placed:
                    nxt_pick = b.mbb_id
                    break
        cur_id = nxt_pick

    changed = [b.mbb_id for b in layout] != [b.mbb_id for b in mf.blocks]
    mf.blocks = layout

    # Update terminators for the new block order.
    for i, b in enumerate(mf.blocks):
        next_id = mf.blocks[i + 1].mbb_id if i + 1 < n else None
        ft_id = orig_ft.get(b.mbb_id)
        if (
            len(b.instrs) >= 2
            and b.instrs[-2].opcode in ("BRANCH", "BRANCH_HX")
            and b.instrs[-1].opcode == "JUMP_LOCAL"
        ):
            br = b.instrs[-2]
            jmp = b.instrs[-1]
            t_id = int(br.uses[2].text[4:]) if br.uses[2].text.startswith("%bb.") else -1
            f_id = int(jmp.uses[2].text[4:]) if jmp.uses[2].text.startswith("%bb.") else -1
            if f_id == next_id:
                b.instrs.pop()
                changed = True
            elif t_id == next_id:
                br.uses[2] = MachineOperand(kind="mbb", text=f"%bb.{f_id}")
                cur_mod = br.uses[4].imm if br.uses[4].imm is not None else 0
                new_mod = 0 if cur_mod == 237569 else 237569
                br.uses[4] = MachineOperand(kind="imm", imm=new_mod, text=str(new_mod))
                b.instrs.pop()
                changed = True
        elif b.instrs and b.instrs[-1].opcode in ("BRANCH", "BRANCH_HX"):
            br = b.instrs[-1]
            t_id = int(br.uses[2].text[4:]) if br.uses[2].text.startswith("%bb.") else -1
            if ft_id is not None:
                if ft_id == next_id:
                    pass
                elif t_id == next_id:
                    br.uses[2] = MachineOperand(kind="mbb", text=f"%bb.{ft_id}")
                    cur_mod = br.uses[4].imm if br.uses[4].imm is not None else 0
                    new_mod = 0 if cur_mod == 237569 else 237569
                    br.uses[4] = MachineOperand(kind="imm", imm=new_mod, text=str(new_mod))
                    changed = True
                else:
                    b.instrs.append(
                        MachineInstr(
                            opcode="JUMP_LOCAL",
                            defs=[],
                            uses=[
                                MachineOperand(kind="imm", imm=-1, text="-1"),
                                MachineOperand(kind="imm", imm=0, text="0"),
                                MachineOperand(kind="mbb", text=f"%bb.{ft_id}"),
                                MachineOperand(kind="imm", imm=0, text="0"),
                                MachineOperand(kind="imm", imm=0, text="0"),
                            ],
                        )
                    )
                    changed = True
        elif b.instrs and b.instrs[-1].opcode == "JUMP_LOCAL":
            jmp = b.instrs[-1]
            t_id = int(jmp.uses[2].text[4:]) if jmp.uses[2].text.startswith("%bb.") else -1
            if t_id == next_id:
                b.instrs.pop()
                changed = True
        elif ft_id is not None and ft_id != next_id:
            b.instrs.append(
                MachineInstr(
                    opcode="JUMP_LOCAL",
                    defs=[],
                    uses=[
                        MachineOperand(kind="imm", imm=-1, text="-1"),
                        MachineOperand(kind="imm", imm=0, text="0"),
                        MachineOperand(kind="mbb", text=f"%bb.{ft_id}"),
                        MachineOperand(kind="imm", imm=0, text="0"),
                        MachineOperand(kind="imm", imm=0, text="0"),
                    ],
                )
            )
            changed = True
    return changed



def _compute_cfg_and_doms(mf: MachineFunction) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, set[int]]]:
    """Compute (preds, succs, doms) keyed by block index (0..N-1) in mf.blocks."""
    n = len(mf.blocks)
    id_to_idx = {bb.mbb_id: i for i, bb in enumerate(mf.blocks)}
    succs: dict[int, list[int]] = {i: [] for i in range(n)}
    preds: dict[int, list[int]] = {i: [] for i in range(n)}
    for i, bb in enumerate(mf.blocks):
        for s_entry in bb.successors:
            if isinstance(s_entry, int):
                s_id = s_entry
            elif isinstance(s_entry, tuple):
                s_id = s_entry[0]
            else:
                m_s = _re.match(r"^%bb\.(\d+)", str(s_entry).strip())
                if not m_s:
                    continue
                s_id = int(m_s.group(1))
            si = id_to_idx.get(s_id)
            if si is not None and si not in succs[i]:
                succs[i].append(si)
                preds[si].append(i)
    if n == 0:
        return preds, succs, {}
    all_nodes = set(range(n))
    doms: dict[int, set[int]] = {0: {0}}
    for i in range(1, n):
        doms[i] = set(all_nodes)
    changed = True
    while changed:
        changed = False
        for i in range(1, n):
            if not preds[i]:
                new_d = {i}
            else:
                new_d = set.intersection(*(doms[p] for p in preds[i])) | {i}
            if new_d != doms[i]:
                doms[i] = new_d
                changed = True
    return preds, succs, doms


def _instr_cse_key(mi: MachineInstr) -> Optional[tuple]:
    """Hashable value-numbering key for pure single-def MIR instructions."""
    if len(mi.defs) != 1 or mi.defs[0].kind != "vreg" or mi.defs[0].vreg is None:
        return None
    op = mi.opcode
    if op in ("PHI", "COPY", "IMPLICIT_DEF", "INLINEASM"):
        return None
    # Only pure ALU/CMP/MOV_IMM/REG_SEQUENCE and uniform LD_PKA_* loads
    is_pure = (
        op in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16", "REG_SEQUENCE", "PSEUDO_FI_i64")
        or op.startswith(("LD_PKA_", "ICMP_", "FCMP_", "IADD_", "ISUB_", "IMUL_", "AND_", "OR_", "XOR_", "LSHIFT_", "RSHIFT_", "FRCP_"))
    )
    if not is_pure:
        return None
    if mi.mem_operands:
        return None
    key_uses = []
    for u in mi.uses:
        if u.kind == "vreg":
            key_uses.append(("v", u.vreg, u.subreg))
        elif u.kind == "imm":
            key_uses.append(("i", u.imm))
        elif u.kind == "subreg":
            key_uses.append(("s", u.subreg))
        elif u.kind == "physreg":
            key_uses.append(("p", u.text))
        elif op == "PSEUDO_FI_i64" and u.text:
            key_uses.append(("fi", u.text))
        else:
            return None
    return (op, mi.defs[0].reg_class, tuple(mi.flags), tuple(key_uses))


def _early_machine_licm(mf: MachineFunction) -> bool:
    """Model `MachineLICMBase::runOnMachineFunction` (`0x27a8d90`) before ValhallTruncateImmediates."""
    if len(mf.blocks) < 2:
        return False
    preds, succs, doms = _compute_cfg_and_doms(mf)
    # Discover natural loops: backedge (latch -> header) where header in doms[latch]
    loops_by_header: dict[int, set[int]] = {}
    for latch, s_list in succs.items():
        for hdr in s_list:
            if hdr in doms.get(latch, ()):
                body = {hdr, latch}
                work = [latch] if latch != hdr else []
                while work:
                    cur = work.pop()
                    for p in preds[cur]:
                        if p not in body:
                            body.add(p)
                            work.append(p)
                loops_by_header.setdefault(hdr, set()).update(body)
    if not loops_by_header:
        return False

    # Compute loop depth per BB
    loop_depth: dict[int, int] = {i: 0 for i in range(len(mf.blocks))}
    for body in loops_by_header.values():
        for b in body:
            loop_depth[b] += 1

    # Process outermost loops first (largest body first)
    ordered_loops = sorted(loops_by_header.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    changed = False

    def _replace_vreg_all(old_v: int, new_v: int) -> None:
        # Mirror LLVM MachineCSE::PerformCSE: MRI->clearKillFlags(Reg) when extending liveness.
        for b in mf.blocks:
            for ins in b.instrs:
                for u in ins.uses:
                    if u.kind == "vreg" and u.vreg == old_v:
                        u.vreg = new_v
                        u.is_kill = False
                    elif u.kind == "vreg" and u.vreg == new_v:
                        u.is_kill = False
                        u.is_kill = False
                    elif u.kind == "vreg" and u.vreg == new_v:
                        u.is_kill = False
                        u.is_kill = False
                    elif u.kind == "vreg" and u.vreg == new_v:
                        u.is_kill = False

    def _imm_val_u32(mi: MachineInstr) -> Optional[int]:
        if mi.opcode == "MOV_IMM_i32" and mi.uses and mi.uses[0].kind == "imm" and mi.uses[0].imm is not None:
            return mi.uses[0].imm & 0xFFFFFFFF
        return None

    for hdr, body in ordered_loops:
        # Find unique preheader outside loop
        ext_preds = [p for p in preds[hdr] if p not in body]
        if len(ext_preds) != 1:
            continue
        pre_idx = ext_preds[0]
        split_pre_orig_idx: Optional[int] = None
        if len(succs[pre_idx]) == 1:
            pre_bb = mf.blocks[pre_idx]
        elif len(succs[pre_idx]) == 2 and hdr == pre_idx + 1:
            # Mirror MachineLICMBase::getCurPreheader -> SplitCriticalEdge for a
            # conditional-branch fallthrough edge into the loop header (e.g. f6c7a36c).
            orig_pre = mf.blocks[pre_idx]
            hdr_bb = mf.blocks[hdr]
            term_ops = [ins for ins in orig_pre.instrs if ins.opcode in ("BRANCH", "BRANCH_HX", "JUMP_LOCAL", "JUMP")]
            hdr_tag = f"%bb.{hdr_bb.mbb_id}"
            if (
                len(term_ops) == 1
                and term_ops[0].opcode in ("BRANCH", "BRANCH_HX")
                and not any(u.kind == "mbb" and u.text == hdr_tag for u in term_ops[0].uses)
            ):
                new_mbb_id = max(b.mbb_id for b in mf.blocks) + 1
                pre_bb = MachineBasicBlock(
                    mbb_id=new_mbb_id,
                    predecessors=[f"%bb.{orig_pre.mbb_id}"],
                    successors=[f"{hdr_tag}(0x80000000); {hdr_tag}(100.00%)"],
                )
                split_pre_orig_idx = pre_idx
            else:
                continue
        else:
            continue

        # Build def_bb map and user map
        def_bb: dict[int, int] = {}
        users_of: dict[int, list[tuple[int, MachineInstr]]] = {}
        for bi, b in enumerate(mf.blocks):
            for ins in b.instrs:
                for d in ins.defs:
                    if d.kind == "vreg" and d.vreg is not None:
                        def_bb[d.vreg] = bi
                for u in ins.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        users_of.setdefault(u.vreg, []).append((bi, ins))

        # Build dominating CSE table for MayCSE (instructions in blocks dominating pre_idx)
        dom_exprs: dict[tuple, int] = {}
        dom_imm_u32: dict[int, int] = {}
        # Prefer closest dominator BB, and FIRST def within that BB
        for di in sorted(doms[pre_idx]):
            bb_seen_k: set[tuple] = set()
            bb_seen_iv: set[int] = set()
            for ins in mf.blocks[di].instrs:
                k = _instr_cse_key(ins)
                if k is not None and k not in bb_seen_k:
                    is_cur_pre = (di == pre_idx and split_pre_orig_idx is None)
                    if is_cur_pre or ins.opcode != "MOV_IMM_i32":
                        dom_exprs[k] = ins.defs[0].vreg
                        bb_seen_k.add(k)
                iv = _imm_val_u32(ins)
                if di == pre_idx and split_pre_orig_idx is None and iv is not None and ins.defs and ins.defs[0].vreg is not None and iv not in bb_seen_iv:
                    dom_imm_u32[iv] = ins.defs[0].vreg
                    bb_seen_iv.add(iv)

        # Iterate blocks in body in layout order (dominator-compatible for structured loops)
        insert_pos = len(pre_bb.instrs)
        while insert_pos > 0 and pre_bb.instrs[insert_pos - 1].opcode in ("BRANCH", "BRANCH_HX", "JUMP_LOCAL", "JUMP"):
            insert_pos -= 1

        # Build dominator-tree DFS pre-order within loop body (matching MachineLICMBase::HoistRegion).
        dom_children: dict[int, list[int]] = {bi: [] for bi in body}
        for bi in body:
            if bi == hdr:
                continue
            strict = (doms[bi] - {bi}) & body
            if strict:
                idom_b = max(strict, key=lambda x: len(doms[x]))
                dom_children[idom_b].append(bi)
        # Order dom-tree children by CFG DFS discovery order from hdr (matching LLVM SemiNCA DomTree).
        cfg_disc: dict[int, int] = {}
        cfg_stk = [hdr]
        while cfg_stk:
            u = cfg_stk.pop()
            if u in cfg_disc:
                continue
            cfg_disc[u] = len(cfg_disc)
            for sv in reversed(succs[u]):
                if sv in body and sv not in cfg_disc:
                    cfg_stk.append(sv)
        for ch_list in dom_children.values():
            ch_list.sort(key=lambda x: (cfg_disc.get(x, 10**9), x))
        dom_order: list[int] = []
        dfs_stk = [hdr]
        while dfs_stk:
            cur_b = dfs_stk.pop()
            dom_order.append(cur_b)
            for ch in reversed(dom_children.get(cur_b, [])):
                dfs_stk.append(ch)
        for bi in sorted(body):
            if bi not in dom_order:
                dom_order.append(bi)

        # Count external vregs used inside the loop body and duplicate MOV_IMM_i32 values.
        loop_live_ins: set[int] = set()
        imm_count_in_body: dict[int, int] = {}
        has_inner_loop = any(loop_depth[bi] > loop_depth[hdr] for bi in body)
        for bi in body:
            for ins in mf.blocks[bi].instrs:
                iv_b = _imm_val_u32(ins)
                if iv_b is not None:
                    imm_count_in_body[iv_b] = imm_count_in_body.get(iv_b, 0) + 1
                for u in ins.uses:
                    if u.kind == "vreg" and u.vreg is not None and def_bb.get(u.vreg, -1) not in body:
                        loop_live_ins.add(u.vreg)

        # Track hoisted 32-bit register units (approximating MachineLICMBase RegPressure vs RegLimit=32).
        _RC_UNITS = {"gpregs": 1, "gp16regs": 1, "gp64regs": 2, "gp96regs": 3, "gp128regs": 4}
        hoisted_vregs: set[int] = set()
        hoisted_reg_units = sum(
            _RC_UNITS.get(ins.defs[0].reg_class, 1)
            for ins in pre_bb.instrs
            if len(ins.defs) == 1 and ins.defs[0].kind == "vreg"
        )

        # Fixed-point hoisting within this loop
        loop_changed = True
        while loop_changed:
            loop_changed = False
            for bi in dom_order:
                bb = mf.blocks[bi]
                new_instrs: list[MachineInstr] = []
                for ins in bb.instrs:
                    if ins.opcode == "IMPLICIT_DEF" and len(ins.defs) == 1 and ins.defs[0].vreg is not None:
                        v_def = ins.defs[0].vreg
                        if loop_depth[bi] > loop_depth[hdr]:
                            for _, u_mi in users_of.get(v_def, []):
                                for uu in u_mi.uses:
                                    if uu.kind == "vreg" and uu.vreg == v_def:
                                        uu.is_kill = False
                            pre_bb.instrs.insert(insert_pos, ins)
                            insert_pos += 1
                            def_bb[v_def] = pre_idx
                            changed = True
                            loop_changed = True
                            continue
                    # Subreg COPY extracting a lane from a vreg hoisted into this preheader
                    if (
                        ins.opcode == "COPY"
                        and len(ins.defs) == 1
                        and ins.defs[0].kind == "vreg"
                        and ins.defs[0].vreg is not None
                        and len(ins.uses) == 1
                        and ins.uses[0].kind == "vreg"
                        and ins.uses[0].vreg in hoisted_vregs
                        and ins.uses[0].subreg
                    ):
                        v_def = ins.defs[0].vreg
                        for u in ins.uses:
                            u.is_kill = False
                        for _, u_mi in users_of.get(v_def, []):
                            for uu in u_mi.uses:
                                if uu.kind == "vreg" and uu.vreg == v_def:
                                    uu.is_kill = False
                        pre_bb.instrs.insert(insert_pos, ins)
                        insert_pos += 1
                        def_bb[v_def] = pre_idx
                        hoisted_vregs.add(v_def)
                        hoisted_reg_units += _RC_UNITS.get(ins.defs[0].reg_class, 1)
                        changed = True
                        loop_changed = True
                        continue
                    k = _instr_cse_key(ins)
                    if k is None:
                        new_instrs.append(ins)
                        continue
                    v_def = ins.defs[0].vreg
                    # Check all vreg uses are defined outside the loop
                    invar = True
                    for u in ins.uses:
                        if u.kind == "vreg" and u.vreg is not None:
                            if def_bb.get(u.vreg, -1) in body:
                                invar = False
                                break
                    if not invar:
                        new_instrs.append(ins)
                        continue

                    us = users_of.get(v_def, [])
                    # Never hoist/CSE a MOV_IMM_i32 whose ONLY uses are PHIs
                    if ins.opcode == "MOV_IMM_i32" and us and all(u_mi.opcode == "PHI" for _, u_mi in us):
                        new_instrs.append(ins)
                        continue

                    def _is_invar_or_imm(uv: int) -> bool:
                        if uv == v_def or def_bb.get(uv, -1) not in body:
                            return True
                        d_bi = def_bb.get(uv)
                        if d_bi is not None:
                            for d_mi in mf.blocks[d_bi].instrs:
                                if d_mi.defs and d_mi.defs[0].vreg == uv:
                                    return d_mi.opcode == "MOV_IMM_i32"
                        return False

                    # MayCSE against preheader dominators
                    cse_v = dom_exprs.get(k)
                    if cse_v is None and ins.opcode == "MOV_IMM_i32":
                        iv = _imm_val_u32(ins)
                        if iv is not None:
                            cse_v = dom_imm_u32.get(iv)
                    if cse_v is not None and cse_v != v_def and not ins.opcode.startswith("LD_"):
                        # Only MayCSE if profitable (LLVM MachineLICMBase::MayCSE skips mayLoad ops):
                        # non-cheap, or used inside loop (not solely in a non-header branch-only tail with no deeper uses)
                        is_cheap = (ins.opcode == "MOV_IMM_i32")
                        in_inner = loop_depth[bi] > loop_depth[hdr]
                        used_in_inner = any(loop_depth[ubi] > loop_depth[hdr] for ubi, _ in us)
                        in_header = (bi == hdr)
                        used_by_invar = False
                        for ubi, umi in us:
                            if ubi in body and _instr_cse_key(umi) is not None:
                                umi_us = users_of.get(umi.defs[0].vreg, [])
                                if umi_us and all(u2.opcode == "PHI" for _, u2 in umi_us):
                                    continue
                                if all(
                                    (uu.kind != "vreg" or _is_invar_or_imm(uu.vreg))
                                    for uu in umi.uses
                                ):
                                    used_by_invar = True
                        has_phi_or_only_regseq = any(umi.opcode == "PHI" for _, umi in us) or (bool(us) and all(umi.opcode == "REG_SEQUENCE" for _, umi in us))
                        iv_cur = _imm_val_u32(ins) if is_cheap else None
                        may_cse_ok = (not is_cheap) or in_header or in_inner or used_in_inner or used_by_invar
                        if is_cheap and not may_cse_ok and not has_phi_or_only_regseq:
                            is_float_non_inline_cse = (
                                iv_cur is not None
                                and iv_cur != 0
                                and bool(us)
                                and all(umi.opcode.startswith(("FMUL_", "FADD_", "FMA_", "FCMP_", "FMIN_", "FMAX_")) for _, umi in us)
                            )
                            # Multi-use, CSEL consumer, float ALU consumer, or non-zero constant (not PHI-only consumer) inside loop
                            if is_float_non_inline_cse or len(us) >= 2 or any(umi.opcode.startswith("CSEL_") for _, umi in us) or (iv_cur is not None and iv_cur != 0 and not all(
                                bool(users_of.get(umi.defs[0].vreg, [])) and all(u2.opcode == "PHI" for _, u2 in users_of.get(umi.defs[0].vreg, []))
                                for _, umi in us if umi.defs and umi.defs[0].vreg is not None
                            )):
                                may_cse_ok = True
                        if may_cse_ok and not (is_cheap and has_phi_or_only_regseq and not in_inner):
                            _replace_vreg_all(v_def, cse_v)
                            # Update users_of for cse_v and clear kill flags (LLVM MachineLICMBase::MayCSE: MRI->clearKillFlags)
                            users_of.setdefault(cse_v, []).extend(us)
                            for _, u_mi in users_of[cse_v]:
                                for uu in u_mi.uses:
                                    if uu.kind == "vreg" and uu.vreg == cse_v:
                                        uu.is_kill = False
                            users_of[v_def] = []
                            changed = True
                            loop_changed = True
                            continue

                    # IsProfitableToHoist into preheader
                    is_cheap = (ins.opcode == "MOV_IMM_i32")
                    in_inner = loop_depth[bi] > loop_depth[hdr]
                    used_in_inner = any(loop_depth[ubi] > loop_depth[hdr] for ubi, _ in us)
                    in_header = (bi == hdr)
                    # Check if all uses are PHIs in same-depth loop blocks (e.g. bb.9 -> bb.10)
                    phi_only = bool(us) and all(umi.opcode == "PHI" for _, umi in us)
                    if phi_only and not in_inner:
                        new_instrs.append(ins)
                        continue
                    profitable = False
                    if ins.opcode == "REG_SEQUENCE":
                        # Copy-like REG_SEQUENCE: only hoist from inner loops
                        profitable = in_inner
                    elif not is_cheap:
                        # Non-cheap invariant (ICMP, LD_PKA, IADD): hoist if not phi-only,
                        # except duplicate mayLoad ops in non-inner blocks when an identical load
                        # is already in the preheader (pressure-capped in LLVM MachineLICMBase).
                        rc_u = _RC_UNITS.get(ins.defs[0].reg_class, 1)
                        over_pressure = (not in_inner and ins.opcode.startswith("LD_") and rc_u >= 3 and hoisted_reg_units >= 32)
                        profitable = not (ins.opcode.startswith("LD_") and cse_v is not None and not in_inner) and not over_pressure
                    elif not any(umi.opcode == "PHI" for _, umi in us):
                        # Cheap MOV_IMM_i32: hoist if in inner loop, or feeds another hoistable invariant instruction
                        feeds_invar = any(
                            ubi in body
                            and _instr_cse_key(umi) is not None
                            and umi.opcode not in ("PHI", "REG_SEQUENCE")
                            and not (bool(users_of.get(umi.defs[0].vreg, [])) and all(u2.opcode == "PHI" for _, u2 in users_of.get(umi.defs[0].vreg, [])))
                            and all(
                                (uu.kind != "vreg" or _is_invar_or_imm(uu.vreg))
                                for uu in umi.uses
                            )
                            for ubi, umi in us
                        )
                        is_latch = (hdr in succs[bi])
                        iv_hoist = _imm_val_u32(ins)
                        is_float_non_inline = (
                            iv_hoist is not None
                            and iv_hoist != 0
                            and bool(us)
                            and all(umi.opcode.startswith(("FMUL_", "FADD_", "FMA_", "FCMP_", "FMIN_", "FMAX_")) for _, umi in us)
                        )
                        is_small_int_inline = (
                            iv_hoist is not None
                            and iv_hoist <= 512
                            and len(us) == 1
                            and us[0][1].opcode in ("IADD_u32", "IADD_s32", "ICMP_u32", "ICMP_s32")
                        )
                        # Under high loop live-in pressure (>24 live-in vregs), LLVM MachineLICM
                        # suppresses hoisting of cheap inlineable small-int MOV_IMM_i32s while
                        # still hoisting non-inlineable float MOV_IMM_i32s.
                        if is_float_non_inline:
                            profitable = True
                        elif is_small_int_inline and not has_inner_loop and not feeds_invar and imm_count_in_body.get(iv_hoist, 0) <= 1 and len(loop_live_ins) > 6:
                            profitable = False
                        elif in_inner or used_in_inner or feeds_invar or in_header or is_latch:
                            profitable = True

                    if profitable:
                        # Clear kill flags on hoisted instruction and on all uses of its hoisted def
                        # (mirrors LLVM MachineLICMBase::Hoist: MRI->clearKillFlags(Reg)).
                        for u in ins.uses:
                            u.is_kill = False
                        for _, u_mi in us:
                            for uu in u_mi.uses:
                                if uu.kind == "vreg" and uu.vreg == v_def:
                                    uu.is_kill = False
                        pre_bb.instrs.insert(insert_pos, ins)
                        insert_pos += 1
                        def_bb[v_def] = pre_idx
                        hoisted_vregs.add(v_def)
                        hoisted_reg_units += _RC_UNITS.get(ins.defs[0].reg_class, 1)
                        dom_exprs[k] = v_def
                        iv = _imm_val_u32(ins)
                        if iv is not None:
                            dom_imm_u32[iv] = v_def
                        changed = True
                        loop_changed = True
                        continue

                    new_instrs.append(ins)
                bb.instrs = new_instrs
        if split_pre_orig_idx is not None and pre_bb.instrs:
            orig_pre = mf.blocks[split_pre_orig_idx]
            hdr_bb = mf.blocks[hdr]
            orig_tag = f"%bb.{orig_pre.mbb_id}"
            hdr_tag = f"%bb.{hdr_bb.mbb_id}"
            new_tag = f"%bb.{pre_bb.mbb_id}"
            orig_pre.successors = [
                re.sub(rf"%bb\.{hdr_bb.mbb_id}\b", new_tag, s)
                for s in orig_pre.successors
            ]
            hdr_bb.predecessors = [p for p in hdr_bb.predecessors if p != orig_tag] + [new_tag]
            for ins in hdr_bb.instrs:
                if ins.opcode != "PHI":
                    break
                for u in ins.uses:
                    if u.kind == "mbb" and u.text == orig_tag:
                        u.text = new_tag
            mf.blocks.insert(split_pre_orig_idx + 1, pre_bb)
            # Re-run with updated block indices so inner/remaining loops are processed cleanly.
            _early_machine_licm(mf)
            return True
    return changed


_MCSE_TERMINATOR_OPS = frozenset({
    "BRANCH", "BRANCHZ", "BRANCHZI", "JUMP", "RET", "END", "RETURN", "NOP_END",
})

_MCSE_PURE_PREFIXES = (
    "LD_PKA_", "ICMP_", "FCMP_", "IADD_", "ISUB_", "IMUL_", "IABS_", "IMIN_", "IMAX_",
    "AND_", "OR_", "XOR_", "LSHIFT_", "RSHIFT_", "MUX_", "CLZ_", "POPCNT_", "RBIT_",
    "MKVEC_", "FMA_", "FADD_", "FMUL_", "FMIN_", "FMAX_", "CSEL_", "FABS_", "FNEG_",
    "FROUND_", "S32_TO_", "U32_TO_", "F32_TO_", "F16_TO_", "S16_TO_", "U16_TO_",
)


def _machine_cse_candidate_key(mi: MachineInstr) -> Optional[tuple]:
    """Hashable value-numbering key for MachineCSE candidates (`0x278655c..0x278691c`)."""
    if len(mi.defs) != 1 or mi.defs[0].kind != "vreg" or mi.defs[0].vreg is None:
        return None
    op = mi.opcode
    if op in ("PHI", "COPY", "IMPLICIT_DEF", "INLINEASM", "REG_SEQUENCE"):
        return None
    is_pure = (
        op in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16", "PSEUDO_FI_i64")
        or op.startswith(_MCSE_PURE_PREFIXES)
    )
    if not is_pure or mi.mem_operands:
        return None
    key_uses = []
    for u in mi.uses:
        if u.kind == "vreg":
            key_uses.append(("v", u.vreg, u.subreg))
        elif u.kind == "imm":
            key_uses.append(("i", u.imm))
        elif u.kind == "subreg":
            key_uses.append(("s", u.subreg))
        elif u.kind == "physreg":
            key_uses.append(("p", u.text))
        elif op == "PSEUDO_FI_i64" and u.text:
            key_uses.append(("fi", u.text))
        else:
            return None
    return (op, mi.defs[0].reg_class, tuple(mi.flags), tuple(key_uses))


def _compute_approx_block_freqs(
    mf: MachineFunction,
    succs: dict[int, list[int]],
    doms: dict[int, set[int]],
) -> dict[int, float]:
    """Compute MachineBlockFrequencyInfo-equivalent block frequencies.

    Parses LLVM `BranchProbability` hex weights `(0x...)` from `bb.successors`
    (ignoring `;` comment fragments) and propagates probability mass in RPO with
    natural-loop backedge scaling so exit mass is conserved across loops.
    """
    n = len(mf.blocks)
    id_to_idx = {bb.mbb_id: i for i, bb in enumerate(mf.blocks)}
    edge_probs: dict[tuple[int, int], float] = {}
    for i, bb in enumerate(mf.blocks):
        s_list = succs[i]
        if not s_list:
            continue
        parsed: dict[int, float] = {}
        for s_entry in bb.successors:
            s_str = str(s_entry).split(";", 1)[0].strip()
            m_id = _re.match(r"^%bb\.(\d+)", s_str)
            if not m_id:
                continue
            si = id_to_idx.get(int(m_id.group(1)))
            if si is None:
                continue
            m_hex = _re.search(r"\(0x([0-9a-fA-F]+)\)", s_str)
            if m_hex:
                parsed[si] = parsed.get(si, 0.0) + int(m_hex.group(1), 16) / float(0x80000000)
        if len(parsed) == len(s_list):
            total = sum(parsed.values())
            scale = (1.0 / total) if total > 0.0 else 1.0
            for si, p in parsed.items():
                edge_probs[(i, si)] = p * scale
        else:
            w = 1.0 / len(s_list)
            for si in s_list:
                edge_probs[(i, si)] = w

    # Identify natural loops and compute per-loop backedge probability mass
    # using standard iterative fixed-point propagation on non-backedge DAG + loop scaling.
    # For small CFGs, iterative linear solve (mass conservation: freq[v] = sum_{u->v} freq[u]*P(u->v))
    # converges directly to exact LLVM BlockFrequencyInfo ratios!
    freq: dict[int, float] = {i: 0.0 for i in range(n)}
    if n == 0:
        return freq
    # Build RPO ignoring backedges
    visited: set[int] = set()
    postorder: list[int] = []

    def _post(u: int) -> None:
        visited.add(u)
        for v in succs[u]:
            if v not in visited and v not in doms.get(u, ()):
                _post(v)
        postorder.append(u)

    _post(0)
    rpo = list(reversed(postorder))
    # Solve exact mass-conservation fixed point f[v] = delta(v,0) + sum_{u->v} f[u]*P(u->v)
    # via Gauss-Seidel in RPO (with analytic self-loop elimination f[u] = f_in / (1 - p_self),
    # applied once per node so exit mass is strictly conserved).
    preds_map: dict[int, list[int]] = {i: [] for i in range(n)}
    for u in range(n):
        for v in succs[u]:
            if v != u:
                preds_map[v].append(u)
    freq[0] = 1.0
    for _ in range(512):
        max_rel = 0.0
        for u in rpo:
            in_mass = 1.0 if u == 0 else 0.0
            for p_u in preds_map[u]:
                in_mass += freq[p_u] * edge_probs.get((p_u, u), 1.0 / max(1, len(succs[p_u])))
            p_self = edge_probs.get((u, u), 0.0) if u in succs[u] else 0.0
            val = (in_mass / (1.0 - p_self)) if (0.0 < p_self < 0.999) else in_mass
            val = min(val, 1e6)
            denom = max(1.0, abs(val), abs(freq[u]))
            rel = abs(val - freq[u]) / denom
            if rel > max_rel:
                max_rel = rel
            freq[u] = val
        if max_rel < 1e-12:
            break
    return freq


def _is_potentially_reachable(src: int, dst: int, succs: dict[int, list[int]]) -> bool:
    """Return True if `dst` is reachable from `src` in the CFG."""
    if src == dst:
        return True
    seen = {src}
    stack = [src]
    while stack:
        u = stack.pop()
        for v in succs.get(u, ()):
            if v == dst:
                return True
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def _machine_cse(mf: MachineFunction) -> bool:
    """Model Mali `MachineCSE::runOnMachineFunction` (`0x27861c0..0x2789070`).

    Phase 1 (`0x2786490..0x2786c84`): Dominator-tree PRE-CSE hoisting to
    `DT->findNearestCommonDominator(BB1, BB2)` guarded by block frequency,
    reachability, non-load safety, and SSA operand dominance.
    Phase 2 (`0x2786ca0..0x2789070`): Standard dominator-scoped `PerformCSE`
    plus dead 0-use `MOV_IMM_i32` pruning in `ProcessBlock`.
    """
    if not mf.blocks:
        return False
    preds, succs, doms = _compute_cfg_and_doms(mf)
    # Build immediate dominator tree children for DFS pre-order
    idom: dict[int, int] = {}
    children: dict[int, list[int]] = {i: [] for i in range(len(mf.blocks))}
    for i in range(1, len(mf.blocks)):
        strict = doms[i] - {i}
        if not strict:
            continue
        d = max(strict, key=lambda x: len(doms[x]))
        idom[i] = d
        children[d].append(i)

    def_bb: dict[int, int] = {}
    users_of: dict[int, list[tuple[int, MachineInstr]]] = {}
    for bi, b in enumerate(mf.blocks):
        for ins in b.instrs:
            for d in ins.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    def_bb[d.vreg] = bi
            for u in ins.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    users_of.setdefault(u.vreg, []).append((bi, ins))

    def _replace_vreg_all(old_v: int, new_v: int) -> None:
        # Mirror LLVM MachineCSE::PerformCSE: MRI->clearKillFlags(Reg) when extending liveness.
        for b in mf.blocks:
            for ins in b.instrs:
                for u in ins.uses:
                    if u.kind == "vreg" and u.vreg == old_v:
                        u.vreg = new_v
                        u.is_kill = False
                    elif u.kind == "vreg" and u.vreg == new_v:
                        u.is_kill = False

    def _clear_kill_flags(vreg: int) -> None:
        for _, umi in users_of.get(vreg, ()):
            for u in umi.uses:
                if u.kind == "vreg" and u.vreg == vreg:
                    u.is_kill = False

    changed = False

    # Phase 1: Dominator-Tree PRE-CSE Hoisting (0x2786490..0x2786c84)
    freq = _compute_approx_block_freqs(mf, succs, doms)
    seen_insts: dict[tuple, tuple[int, MachineInstr]] = {}

    def _pre_cse_dfs(bi: int) -> None:
        nonlocal changed
        bb = mf.blocks[bi]
        for ins in list(bb.instrs):
            k = _machine_cse_candidate_key(ins)
            if k is None:
                continue
            # mayLoad ops (LD_PKA_*) are not hoisted across non-dominating BBs (0x2786af0)
            if ins.opcode.startswith("LD_PKA_"):
                continue
            prev = seen_insts.get(k)
            if prev is None:
                seen_insts[k] = (bi, ins)
                continue
            bb2, _mi2 = prev
            common = doms.get(bi, set()) & doms.get(bb2, set())
            if not common:
                continue
            ncd = max(common, key=lambda x: len(doms[x]))
            if ncd == bb2:
                continue
            # All vreg operands must be defined in blocks dominating NCD (SSA safety)
            ncd_doms = doms.get(ncd, set())
            if any(u.kind == "vreg" and u.subreg for u in ins.uses):
                continue
            if not all(
                def_bb.get(u.vreg) in ncd_doms
                for u in ins.uses
                if u.kind == "vreg" and u.vreg is not None
            ):
                continue
            # Frequency guard (0x2786a30..0x2786aa0): skip if freq(NCD) > freq(BB1) + freq(BB2)
            if freq.get(ncd, 0.0) > freq.get(bi, 0.0) + freq.get(bb2, 0.0) + 1e-9:
                continue
            # Reachability guard (0x2786aa4..0x2786aec)
            if not (_is_potentially_reachable(bb2, bi, succs) or _is_potentially_reachable(bi, bb2, succs)):
                continue
            # Profitability check (0x2786b68..0x2786b8c): Mali calls MRI->cloneVirtualRegister
            # before isProfitableToCSE; cheap MOV_IMM_i32 is rejected by isProfitableToCSE
            # for cross-block hoisting, consuming the vreg ID just like libGLES_mali.so.
            old_v = ins.defs[0].vreg
            rc = ins.defs[0].reg_class or mf.vreg_classes.get(old_v, "gpregs")
            new_v = mf.new_vreg(rc)
            if ins.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16"):
                continue
            cloned_defs = [
                MachineOperand(
                    kind=d.kind, vreg=new_v, reg_class=rc, subreg=d.subreg,
                    is_def=True, is_dead=False, is_undef=d.is_undef,
                    is_implicit=d.is_implicit, text=d.text,
                )
                for d in ins.defs
            ]
            cloned_uses = [
                MachineOperand(
                    kind=u.kind, vreg=u.vreg, reg_class=u.reg_class, subreg=u.subreg,
                    imm=u.imm, text=u.text, is_kill=False, is_undef=u.is_undef,
                    is_implicit=u.is_implicit,
                )
                for u in ins.uses
            ]
            cloned = MachineInstr(
                opcode=ins.opcode,
                defs=cloned_defs,
                uses=cloned_uses,
                flags=list(ins.flags),
                mem_operands=list(ins.mem_operands),
            )
            ncd_bb = mf.blocks[ncd]
            ins_idx = len(ncd_bb.instrs)
            for idx, nmi in enumerate(ncd_bb.instrs):
                if nmi.opcode in _MCSE_TERMINATOR_OPS:
                    ins_idx = idx
                    break
            ncd_bb.instrs.insert(ins_idx, cloned)
            def_bb[new_v] = ncd
            for u in cloned.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    _clear_kill_flags(u.vreg)
                    users_of.setdefault(u.vreg, []).append((ncd, cloned))
            seen_insts[k] = (ncd, cloned)
            changed = True
        # libGLES_mali.so (0x2786490) uses a LIFO SmallVector worklist (insert children, pop_back),
        # which visits DomTree children in reverse order.
        for ch in reversed(children[bi]):
            _pre_cse_dfs(ch)

    _pre_cse_dfs(0)

    # Phase 2: Standard PerformCSE (0x2786ca0..0x2789070)
    def _dfs(bi: int, scoped: dict[tuple, tuple[int, int]]) -> None:
        nonlocal changed
        bb = mf.blocks[bi]
        local_added: list[tuple[tuple, Optional[tuple[int, int]]]] = []
        new_instrs: list[MachineInstr] = []
        for ins in bb.instrs:
            k = _machine_cse_candidate_key(ins)
            if k is None:
                new_instrs.append(ins)
                continue
            v_def = ins.defs[0].vreg
            us = users_of.get(v_def, [])
            if k in scoped:
                cs_v, cs_bb, cs_phi_only = scoped[k]
                if cs_v != v_def:
                    is_cheap = (ins.opcode == "MOV_IMM_i32")
                    has_phi_use = any(umi.opcode == "PHI" for _, umi in us)
                    cs_has_phi_use = cs_phi_only or any(umi.opcode == "PHI" for _, umi in users_of.get(cs_v, []))
                    # MachineCSE::isProfitableToCSE (0x27892a0)
                    profitable = False
                    if not us:
                        profitable = True
                    elif not is_cheap:
                        profitable = True
                    elif not has_phi_use and not cs_has_phi_use:
                        if cs_bb == bi:
                            if us and all(umi.opcode == "REG_SEQUENCE" for _, umi in us):
                                profitable = True
                        elif bi in succs[cs_bb]:
                            # CSBB->isSuccessor(BB) (exact check in 0x27892a0!)
                            profitable = True
                        else:
                            cs_users = users_of.get(cs_v, [])
                            if any(ubi == bi for ubi, _ in cs_users):
                                profitable = True
                    if profitable:
                        _replace_vreg_all(v_def, cs_v)
                        users_of.setdefault(cs_v, []).extend(us)
                        users_of[v_def] = []
                        changed = True
                        continue
            # Record in scoped table (mark PHI-only MOV_IMM_i32 so they don't shadow real defs)
            is_phi_only = bool(ins.opcode == "MOV_IMM_i32" and us and all(umi.opcode == "PHI" for _, umi in us))
            if not is_phi_only or k not in scoped:
                prev = scoped.get(k)
                scoped[k] = (v_def, bi, is_phi_only)
                local_added.append((k, prev))
            new_instrs.append(ins)
        bb.instrs = new_instrs
        for ch in children[bi]:
            _dfs(ch, scoped)
        for k, prev in reversed(local_added):
            if prev is None:
                scoped.pop(k, None)
            else:
                scoped[k] = prev

    _dfs(0, {})
    return changed


def _machine_cse_imm0_regseq(mf: MachineFunction) -> bool:
    """CSE duplicate `MOV_IMM_i32 0, 0, 0` within a BB when all uses of both defs are `REG_SEQUENCE`."""
    changed = False
    for bb in mf.blocks:
        users_by_vreg: dict[int, list[MachineInstr]] = {}
        for b2 in mf.blocks:
            for mi in b2.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        users_by_vreg.setdefault(u.vreg, []).append(mi)
        first_zero: Optional[int] = None
        replace: dict[int, int] = {}
        for mi in bb.instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm == 0
            ):
                v_id = mi.defs[0].vreg
                us = users_by_vreg.get(v_id, [])
                if not us or not all(u_mi.opcode == "REG_SEQUENCE" for u_mi in us):
                    continue
                if first_zero is None:
                    first_zero = v_id
                else:
                    replace[v_id] = first_zero
        if replace:
            targets = set(replace.values())
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in replace:
                        u.vreg = replace[u.vreg]
                        u.is_kill = False
                        changed = True
                    elif u.kind == "vreg" and u.vreg in targets:
                        u.is_kill = False
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "MOV_IMM_i32" and mi.defs and mi.defs[0].vreg in replace)
            ]
    return changed


def _parse_subreg_lanes(subreg: str) -> Optional[list[int]]:
    """Map a Valhall MIR subreg name to the list of 32-bit lane indices it reads, or None if unknown."""
    if not subreg:
        return None
    if subreg.startswith("subreg_"):
        parts = subreg[len("subreg_"):].split("_")
        if all(p.isdigit() for p in parts):
            return [int(p) for p in parts]
    if subreg.startswith("halfreg_"):
        rest = subreg[len("halfreg_"):]
        if rest.isdigit():
            return [int(rest) // 2]
    return None


def _remap_subreg(subreg: str, lane_map: dict[int, int], new_num_regs: int) -> str:
    """`Valhall::TexWriteMask::getUpdatedSubReg` (`0x1fb6380`): remap subreg after narrowing."""
    if subreg.startswith("subreg_"):
        parts = [int(p) for p in subreg[len("subreg_"):].split("_")]
        mapped = [lane_map[p] for p in parts]
        if len(mapped) == 1 and new_num_regs == 1:
            return ""
        return "subreg_" + "_".join(str(x) for x in mapped)
    if subreg.startswith("halfreg_"):
        h = int(subreg[len("halfreg_"):])
        new_lane = lane_map[h // 2]
        return f"halfreg_{new_lane * 2 + (h % 2)}"
    return subreg



# TEX_DUAL primary write-mask ModId table (1..15) dumped from libGLES_mali.so @ 0x478124.
_TEX_DUAL_PRIMARY_WMASK: dict[int, int] = {
    1: 251, 2: 247, 3: 255, 4: 241, 5: 253, 6: 249, 7: 257, 8: 240,
    9: 252, 10: 248, 11: 256, 12: 242, 13: 254, 14: 250, 15: 258,
}
# TEX_DUAL secondary write-mask ModId table (prefix masks 1=r, 3=rg, 7=rgb; 15=rgba omitted).
_TEX_DUAL_SECONDARY_WMASK: dict[int, int] = {
    1: 295, 3: 296, 7: 297,
}
_TEX_DUAL_REGS_TO_WIDTH_RC: dict[int, tuple[str, str]] = {
    2: ("i64", "gp64regs"),
    3: ("i96", "gp96regs"),
    4: ("i128", "gp128regs"),
    5: ("i160", "gp160regs"),
    6: ("i192", "gp192regs"),
    7: ("i224", "gp224regs"),
    8: ("i256", "gp256regs"),
}


def _tex_combine_dual(
    mf: MachineFunction,
    uncombined_out: Optional[list[MachineInstr]] = None,
) -> bool:
    """`ValhallTexCombine` (`0x1fa39c0`): pair two `TEX_SINGLE_CONV_*_i64` sharing coordinates into `TEX_DUAL_CONV_*_i64`.

    Matches Oracle's per-coordinate `MRI.use_instructions(CoordReg)` (LIFO) collection and
    `UncombinedTexs` (`SmallVector<MachineInstr*>`) ordering for subsequent `tryOptimizeTexOutput`.
    """
    changed = False
    # Map MOV_IMM_i32 vreg -> imm, and REG_SEQUENCE(desc_lo, 0) vreg -> desc_lo imm.
    imm32: dict[int, int] = {}
    # Mali cl::opt `max-tex-before-disabling-fusion` (default 27, 0x24d341c / 0x1fa3f28):
    # disable TEX_DUAL fusion when total TEX_* instructions in the function exceed 27.
    _MAX_TEX_BEFORE_DISABLING_FUSION = 27
    total_tex_count = sum(
        1 for bb in mf.blocks for mi in bb.instrs if mi.opcode.startswith("TEX_")
    )
    if total_tex_count > _MAX_TEX_BEFORE_DISABLING_FUSION:
        return False

    desc_lo_map: dict[int, int] = {}
    uses_by_vreg: dict[int, list[tuple[MachineInstr, MachineOperand]]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and mi.uses
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
            ):
                imm32[mi.defs[0].vreg] = mi.uses[0].imm
            elif (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].vreg in imm32
                and mi.uses[2].vreg in imm32
                and imm32[mi.uses[2].vreg] == 0
                and mi.uses[1].text == "%subreg.subreg_0"
                and mi.uses[3].text == "%subreg.subreg_1"
            ):
                desc_lo_map[mi.defs[0].vreg] = imm32[mi.uses[0].vreg]
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    uses_by_vreg.setdefault(u.vreg, []).append((mi, u))

    def _used_lanes_of(tv: int) -> Optional[list[int]]:
        uops = uses_by_vreg.get(tv, [])
        if not uops:
            return None
        lanes: set[int] = set()
        for _, u in uops:
            ls = _parse_subreg_lanes(u.subreg)
            if ls is None:
                return None
            lanes.update(ls)
        return sorted(lanes) if lanes else None

    # `FindTexRec` (0x1fa8c90): for each DISCARD* instruction, walk backward through same-BB
    # SSA defs to record which DISCARD IDs depend on each TEX_SINGLE_CONV. `TexCandidate::operator<`
    # (0x1faa800) sorts candidates lexicographically by this sorted `discard_ids` tuple (`[] < [1]`,
    # `[2] < [3]`) before pairing/emitting onto `UncombinedTexs`.
    def_mi_by_vreg: dict[int, tuple[int, MachineInstr]] = {}
    for b_idx, bb in enumerate(mf.blocks):
        for mi in bb.instrs:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    def_mi_by_vreg[d.vreg] = (b_idx, mi)
    tex_discard_ids: dict[int, list[int]] = {}
    discard_id = 0
    for b_idx, bb in enumerate(mf.blocks):
        for mi in bb.instrs:
            if mi.opcode.startswith("DISCARD"):
                discard_id += 1
                seen_rec: set[int] = set()
                stack = [mi]
                while stack:
                    cur = stack.pop()
                    if id(cur) in seen_rec:
                        continue
                    seen_rec.add(id(cur))
                    if cur.opcode.startswith("TEX_SINGLE_"):
                        tex_discard_ids.setdefault(id(cur), []).append(discard_id)
                    for u in cur.uses:
                        if u.kind == "vreg" and u.vreg is not None and u.vreg in def_mi_by_vreg:
                            ub, umi = def_mi_by_vreg[u.vreg]
                            if ub == b_idx and id(umi) not in seen_rec:
                                stack.append(umi)
    tex_discard_tuple: dict[int, tuple[int, ...]] = {
        k: tuple(sorted(v)) for k, v in tex_discard_ids.items()
    }

    # Pre-index all combinable TEX_SINGLE_CONV per (bb_id, coord_key) and barrier segment ID,
    # matching Oracle ValhallTexCombine (0x1fa39c0): walk MBBs in program order; on each unvisited
    # TEX_SINGLE_CONV, gather all same-coord candidates via MRI.use_instructions(CoordReg) (LIFO),
    # pair compatible same-segment candidates, and push unpaired candidates (plus non-candidate
    # TEX_* instructions) onto `uncombined_out` in that exact visit order for tryOptimizeTexOutput.
    visited_tex: set[int] = set()
    for bb in mf.blocks:
        seg_id = 0
        cand_by_id: dict[int, tuple[int, int, MachineInstr, int, tuple[int, ...], list[int], tuple[int, str]]] = {}
        cands_by_coord: dict[tuple[int, str], list[tuple[int, int, MachineInstr, int, tuple[int, ...], list[int], tuple[int, str]]]] = {}
        for idx_in_bb, mi in enumerate(bb.instrs):
            if mi.opcode.startswith(("PSEUDO_ATEST", "ATEST", "DISCARD", "BLEND_", "ST_", "STORE_", "ATOMIC_", "C_BARRIER", "BRANCH", "JUMP_")):
                seg_id += 1
                continue
            if (
                mi.opcode.startswith("TEX_SINGLE_CONV_i128_")
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 5
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg is not None
                and mi.uses[2].kind == "vreg"
                and mi.uses[2].vreg in desc_lo_map
            ):
                tv = mi.defs[0].vreg
                lanes = _used_lanes_of(tv)
                if lanes is None:
                    continue
                try:
                    mods = tuple(_unpack_mod_wrapper(mi.uses[-1].text))
                except ValueError:
                    continue
                # Must be standard single-conv modifiers ([88, 71, 328] or [306, 88, 71, 328])
                if not (88 in mods and 71 in mods and 328 in mods):
                    continue
                desc_lo = desc_lo_map[mi.uses[2].vreg]
                ckey = (mi.uses[0].vreg, mi.uses[0].subreg or "", mi.opcode.split("_")[-1])
                entry = (idx_in_bb, seg_id, mi, desc_lo, mods, lanes, ckey)
                cand_by_id[id(mi)] = entry
                cands_by_coord.setdefault(ckey, []).append(entry)

        to_remove: set[int] = set()
        insertions: list[tuple[MachineInstr, list[MachineInstr]]] = []  # (anchor_T1, new_instrs)

        for mi in bb.instrs:
            if id(mi) in visited_tex:
                continue
            if id(mi) not in cand_by_id:
                if uncombined_out is not None and mi.opcode.startswith(("TEX_SINGLE_", "TEX_GRADIENT_", "TEX_GATHER_")):
                    uncombined_out.append(mi)
                continue

            ckey = cand_by_id[id(mi)][6]
            group = cands_by_coord[ckey]
            for g in group:
                visited_tex.add(id(g[2]))

            # Pair within each barrier segment of this coordinate group:
            # Pass 1 pairs exact modifier matches (e.g. both `.skip` or both non-`.skip`).
            # Pass 2 pairs remaining unmatched textures ignoring `.skip` (ModId 306).
            paired_ids: set[int] = set()
            pairs: list[tuple[tuple[int, int, MachineInstr, int, tuple[int, ...], list[int], tuple[int, str]], tuple[int, int, MachineInstr, int, tuple[int, ...], list[int], tuple[int, str]]]] = []
            for strict in (True, False):
                for i in range(len(group)):
                    if id(group[i][2]) in paired_ids:
                        continue
                    idx1, s1, t1, d1, m1, l1, _ = group[i]
                    base1 = tuple(m for m in m1 if m != 306)
                    for j in range(i + 1, len(group)):
                        if id(group[j][2]) in paired_ids:
                            continue
                        idx2, s2, t2, d2, m2, l2, _ = group[j]
                        if s1 != s2:
                            continue
                        if strict:
                            if m1 != m2:
                                continue
                        else:
                            if tuple(m for m in m2 if m != 306) != base1:
                                continue
                        paired_ids.add(id(t1))
                        paired_ids.add(id(t2))
                        pairs.append((group[i], group[j]))
                        break

            # Push unpaired candidates onto `uncombined_out` in `std::stable_sort` (`TexCandidate::operator<`,
            # 0x1faa800) order: lexicographically by `tex_discard_tuple`, preserving LIFO order on ties.
            if uncombined_out is not None:
                unpaired = [g for g in reversed(group) if id(g[2]) not in paired_ids]
                unpaired.sort(key=lambda g: tex_discard_tuple.get(id(g[2]), ()))
                for g in unpaired:
                    uncombined_out.append(g[2])

            # Emit pairs in program order of the anchor (first) texture.
            pairs.sort(key=lambda p: p[0][0])
            for (_, _, t1, d1, m1, l1, _), (_, _, mi, desc_lo, mods, lanes, _) in pairs:
                anchor_t = t1
                # ValhallTexCombine (0x1fa47b4 -> 0x1faa250): candidate textures are sorted by
                # key (low bits carry `.skip` = ModId 306), placing non-`.skip` before `.skip`.
                if 306 in m1 and 306 not in mods:
                    t1, d1, m1, l1, mi, desc_lo, mods, lanes = mi, desc_lo, mods, lanes, t1, d1, m1, l1
                # ValhallTexCombine (0x1fa39c0 / 0x1fad440): primary accepts any 4-bit write mask while
                # secondary requires a contiguous prefix 0..max_lane. Swap (primary, secondary)
                # when doing so reduces total output registers (e.g. sparse lane mask in t2).
                regs_fwd = len(l1) + (max(lanes) + 1)
                regs_swp = len(lanes) + (max(l1) + 1)
                if regs_swp < regs_fwd:
                    t1, d1, m1, l1, mi, desc_lo, mods, lanes = mi, desc_lo, mods, lanes, t1, d1, m1, l1
                tv = mi.defs[0].vreg
                wmask1 = 0
                for l in l1:
                    wmask1 |= 1 << l
                n1 = len(l1)
                # Secondary texture write mask must be a contiguous prefix 0..max_l2
                max_l2 = max(lanes)
                n2 = max_l2 + 1
                wmask2_legal = (1 << n2) - 1
                total_regs = n1 + n2
                if total_regs not in _TEX_DUAL_REGS_TO_WIDTH_RC or wmask1 not in _TEX_DUAL_PRIMARY_WMASK:
                    continue

                width_str, dual_rc = _TEX_DUAL_REGS_TO_WIDTH_RC[total_regs]
                # Allocate vregs in exact Oracle ValhallTexCombine order: dual dst first, then d1, d2, regseq.
                v_dual = mf.new_vreg(dual_rc)
                v_d1 = mf.new_vreg("gpregs")
                v_d2 = mf.new_vreg("gpregs")
                v_desc = mf.new_vreg("gp64regs")

                dual_mods: list[int] = [244]
                if 306 in m1 and 306 in mods:
                    dual_mods.append(306)
                extra_mods = [m for m in m1 if m not in (88, 306, 328, 71)]
                dual_mods.append(328)
                dual_mods.extend(extra_mods)
                dual_mods.append(71)
                if wmask1 != 15:
                    dual_mods.append(_TEX_DUAL_PRIMARY_WMASK[wmask1])
                if wmask2_legal != 15:
                    dual_mods.append(_TEX_DUAL_SECONDARY_WMASK[wmask2_legal])
                dual_mods.append(292)
                dual_imm, dual_text = _pack_mod_wrapper(dual_mods)

                mi_d1 = MachineInstr(
                    opcode="MOV_IMM_i32",
                    defs=[MachineOperand(kind="vreg", vreg=v_d1, reg_class="gpregs", is_def=True)],
                    uses=[
                        MachineOperand(kind="imm", imm=d1, text=str(d1)),
                        MachineOperand(kind="imm", imm=0, text="0"),
                        MachineOperand(kind="imm", imm=0, text="0"),
                    ],
                )
                mi_d2 = MachineInstr(
                    opcode="MOV_IMM_i32",
                    defs=[MachineOperand(kind="vreg", vreg=v_d2, reg_class="gpregs", is_def=True)],
                    uses=[
                        MachineOperand(kind="imm", imm=desc_lo, text=str(desc_lo)),
                        MachineOperand(kind="imm", imm=0, text="0"),
                        MachineOperand(kind="imm", imm=0, text="0"),
                    ],
                )
                mi_desc = MachineInstr(
                    opcode="REG_SEQUENCE",
                    defs=[MachineOperand(kind="vreg", vreg=v_desc, reg_class="gp64regs", is_def=True)],
                    uses=[
                        MachineOperand(kind="vreg", vreg=v_d1, reg_class="gpregs"),
                        MachineOperand(kind="subreg", text="%subreg.subreg_0"),
                        MachineOperand(kind="vreg", vreg=v_d2, reg_class="gpregs"),
                        MachineOperand(kind="subreg", text="%subreg.subreg_1"),
                    ],
                )
                coord_op = t1.uses[0].clone()
                coord_op.is_kill = False
                coord_w = t1.opcode.split("_")[-1]
                mi_dual = MachineInstr(
                    opcode=f"TEX_DUAL_CONV_{width_str}_{coord_w}",
                    defs=[MachineOperand(kind="vreg", vreg=v_dual, reg_class=dual_rc, is_def=True)],
                    uses=[
                        coord_op,
                        MachineOperand(kind="imm", imm=0, text="0"),
                        MachineOperand(kind="vreg", vreg=v_desc, reg_class="gp64regs"),
                        MachineOperand(kind="imm", imm=0, text="0"),
                        MachineOperand(kind="imm" if dual_imm is not None else "raw", imm=dual_imm, text=dual_text),
                    ],
                )
                insertions.append((anchor_t, [mi_d1, mi_d2, mi_desc, mi_dual]))
                to_remove.add(id(t1))
                to_remove.add(id(mi))

                # Remap all uses of T1 (0..n1-1) and T2 (n1..n1+n2-1)
                lane_map1 = {old_l: new_l for new_l, old_l in enumerate(l1)}
                for _, u in uses_by_vreg.get(t1.defs[0].vreg, []):
                    u.vreg = v_dual
                    u.reg_class = dual_rc
                    u.subreg = _remap_subreg(u.subreg, lane_map1, total_regs)
                lane_map2 = {old_l: n1 + old_l for old_l in range(n2)}
                for _, u in uses_by_vreg.get(tv, []):
                    u.vreg = v_dual
                    u.reg_class = dual_rc
                    u.subreg = _remap_subreg(u.subreg, lane_map2, total_regs)
                changed = True

        if insertions:
            ins_by_anchor = {id(anchor): seq for anchor, seq in insertions}
            new_instrs: list[MachineInstr] = []
            for mi in bb.instrs:
                if id(mi) in ins_by_anchor:
                    new_instrs.extend(ins_by_anchor[id(mi)])
                if id(mi) in to_remove:
                    continue
                new_instrs.append(mi)
            bb.instrs = new_instrs
    return changed


def _tex_try_optimize_output(
    mf: MachineFunction,
    ordered_texs: Optional[list[MachineInstr]] = None,
) -> bool:
    """`ValhallTexCombine::tryOptimizeTexOutput` (`0x1fa73b0`): narrow TEX_* outputs via TexWriteMask."""
    changed = False
    # Collect all narrowable TEX_* definitions across the function, preserving Oracle's
    # `UncombinedTexs` order when provided by `_tex_combine_dual`.
    tex_defs: dict[int, MachineInstr] = {}
    if ordered_texs:
        for mi in ordered_texs:
            if not (mi.defs and mi.defs[0].vreg is not None and mi.uses):
                continue
            if not mi.opcode.startswith(("TEX_SINGLE_", "TEX_GRADIENT_", "TEX_GATHER_")):
                continue
            parts = mi.opcode.split("_")
            if len(parts) < 5 or parts[-2] not in _TEX_WIDTH_TO_REGS:
                continue
            tex_defs[mi.defs[0].vreg] = mi
    for bb in mf.blocks:
        for mi in bb.instrs:
            if not (mi.defs and mi.defs[0].vreg is not None and mi.uses):
                continue
            if not mi.opcode.startswith(("TEX_SINGLE_", "TEX_GRADIENT_", "TEX_GATHER_")):
                continue
            parts = mi.opcode.split("_")
            if len(parts) < 5 or parts[-2] not in _TEX_WIDTH_TO_REGS:
                continue
            if mi.defs[0].vreg not in tex_defs:
                tex_defs[mi.defs[0].vreg] = mi

    if not tex_defs:
        return False

    uses_by_tex: dict[int, list[tuple[MachineInstr, MachineOperand]]] = {v: [] for v in tex_defs}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg in uses_by_tex:
                    uses_by_tex[u.vreg].append((mi, u))

    for tv, tex_mi in tex_defs.items():
        user_ops = uses_by_tex[tv]
        if not user_ops:
            continue
        parts = tex_mi.opcode.split("_")
        cur_width_str = parts[-2]
        cur_num_regs = _TEX_WIDTH_TO_REGS[cur_width_str]
        if cur_num_regs <= 1:
            continue

        # Every use must specify a known subregister (cannot narrow full-vector uses).
        used_lanes: set[int] = set()
        can_narrow = True
        for _, u in user_ops:
            lanes = _parse_subreg_lanes(u.subreg)
            if lanes is None:
                can_narrow = False
                break
            used_lanes.update(lanes)
        if not can_narrow or not used_lanes:
            continue

        # Decode existing ModWrapper immediate to find any pre-existing WriteMask modifier.
        mod_op = tex_mi.uses[-1]
        if mod_op.kind not in ("imm", "raw"):
            continue
        try:
            mods = _unpack_mod_wrapper(mod_op.text)
        except ValueError:
            continue

        existing_wmask_idx: Optional[int] = None
        existing_wmask = (1 << cur_num_regs) - 1
        for idx, mid in enumerate(mods):
            if mid in _TEX_MOD_ID_TO_WMASK:
                existing_wmask_idx = idx
                existing_wmask = _TEX_MOD_ID_TO_WMASK[mid]
                break

        # Map packed register lane indices -> physical RGBA channel bits in existing_wmask.
        active_channels = [ch for ch in range(4) if (existing_wmask >> ch) & 1]
        if len(active_channels) != cur_num_regs:
            # 16-bit packed texel (e.g. f16 RGBA in gp64regs): skip unless lane mapping matches 32-bit channels.
            continue

        sorted_used = sorted(used_lanes)
        if any(l >= len(active_channels) for l in sorted_used):
            continue
        new_num_regs = len(sorted_used)
        if new_num_regs >= cur_num_regs:
            continue

        new_wmask = 0
        for l in sorted_used:
            new_wmask |= 1 << active_channels[l]
        if new_wmask not in _TEX_WMASK_TO_MOD_ID:
            continue

        new_width_str, new_rc = _TEX_REGS_TO_WIDTH_RC[new_num_regs]
        new_mod_id = _TEX_WMASK_TO_MOD_ID[new_wmask]
        if existing_wmask_idx is not None:
            mods[existing_wmask_idx] = new_mod_id
        else:
            mods.append(new_mod_id)

        new_imm, new_text = _pack_mod_wrapper(mods)
        new_v = mf.new_vreg(new_rc)
        parts[-2] = new_width_str
        tex_mi.opcode = "_".join(parts)
        tex_mi.defs[0] = MachineOperand(kind="vreg", vreg=new_v, reg_class=new_rc, is_def=True)
        tex_mi.uses[-1] = MachineOperand(
            kind="imm" if new_imm is not None else "raw",
            imm=new_imm,
            text=new_text,
        )

        lane_map = {old_l: new_l for new_l, old_l in enumerate(sorted_used)}
        for _, u in user_ops:
            u.vreg = new_v
            u.reg_class = new_rc
            u.subreg = _remap_subreg(u.subreg, lane_map, new_num_regs)
        changed = True
    return changed


def _peephole_insert_subreg_rewriter(mf: MachineFunction) -> bool:
    """`PeepholeOptimizer::InsertSubregRewriter`: fold `COPY %ins.subreg_k` through `INSERT_SUBREG` chains and erase dead `INSERT_SUBREG`/`IMPLICIT_DEF`."""
    changed = False
    ins_map: dict[int, tuple[Optional[int], str, MachineOperand]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "INSERT_SUBREG"
                and mi.defs
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 3
                and mi.uses[1].kind == "vreg"
                and mi.uses[2].kind == "subreg"
                and mi.uses[2].text.startswith("%subreg.")
            ):
                u0_vreg = mi.uses[0].vreg if mi.uses[0].kind == "vreg" else None
                if u0_vreg is None and mi.uses[0].kind == "raw":
                    m_u0 = _RAW_VREG_RE.match(mi.uses[0].text)
                    if m_u0:
                        u0_vreg = int(m_u0.group(1))
                if u0_vreg is not None:
                    ins_map[mi.defs[0].vreg] = (
                        u0_vreg,
                        mi.uses[2].text[len("%subreg."):],
                        mi.uses[1],
                    )
    if not ins_map:
        return False

    def _lookup_lane(vreg: int, subreg: str) -> Optional[MachineOperand]:
        cur: Optional[int] = vreg
        seen: set[int] = set()
        while cur is not None and cur in ins_map and cur not in seen:
            seen.add(cur)
            base_v, ins_sub, val_op = ins_map[cur]
            if ins_sub == subreg:
                return val_op
            cur = base_v
        return None

    touched: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg in ins_map
                and mi.uses[0].subreg
            ):
                src_op = _lookup_lane(mi.uses[0].vreg, mi.uses[0].subreg)
                if src_op is not None and not src_op.subreg:
                    touched.add(mi.uses[0].vreg)
                    rep = src_op.clone()
                    rep.is_kill = False
                    mi.uses[0] = rep
                    changed = True

    if touched or ins_map:
        # Iteratively erase dead INSERT_SUBREG / IMPLICIT_DEF chains (DMIE).
        for _ in range(4):
            post_uses = _vreg_use_counts(mf)
            erased = False
            for bb in mf.blocks:
                kept = []
                for mi in bb.instrs:
                    if (
                        mi.opcode in ("INSERT_SUBREG", "IMPLICIT_DEF")
                        and mi.defs
                        and mi.defs[0].vreg is not None
                        and post_uses.get(mi.defs[0].vreg, 0) == 0
                    ):
                        erased = True
                        changed = True
                        continue
                    kept.append(mi)
                bb.instrs = kept
            if not erased:
                break
    return changed



_MIR_NEXT_VREG: dict[int, int] = {}


def _record_next_vreg(mir_text: str, next_vreg: int) -> None:
    if len(_MIR_NEXT_VREG) > 128:
        _MIR_NEXT_VREG.clear()
    _MIR_NEXT_VREG[hash(mir_text)] = next_vreg


def _restore_next_vreg(mir_text: str, mf: MachineFunction) -> None:
    prev = _MIR_NEXT_VREG.get(hash(mir_text))
    if prev is not None and prev > mf.next_vreg:
        mf.next_vreg = prev


_GRAPHICS_ONLY_OP_PREFIXES: tuple[str, ...] = (
    "LD_VAR_",
    "LD_ATTR_",
    "LEA_ATTR_",
    "BLEND_FRAG_TERM",
    "ST_CVT_",
    "ATEST_",
    "ZS_EMIT",
    "DISCARD",
    "ST_TILE_",
)


def _infer_is_compute_mf(mf: MachineFunction) -> bool:
    """Fallback compute-shader detector when pipeline pass_sequence is unavailable."""
    for bb in mf.blocks:
        for ins in bb.instrs:
            if ins.opcode.startswith(_GRAPHICS_ONLY_OP_PREFIXES):
                return False
    return True


def run_finalize_isel(mir_text: str) -> tuple[str, bool]:
    """`FinalizeISel` (`0x26c7580`): expand Valhall ISel pseudos (`PSEUDO_MOV_i64`, `PSEUDO_BLEND_*`, etc.)."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = _finalize_isel(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_machine_block_placement(mir_text: str) -> tuple[str, bool]:
    """`MachineBlockPlacement` (`0x2776a60`): early pre-RA block layout.

    Delegates to upstream LLVM 15 `MachineBlockPlacement` via pyllvm by default
    (100/100 exact on oracle cache). Set `PYCMPBE_USE_PYLLVM_MBP=0` to fall back
    to the legacy Python implementation.
    """
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    if os.environ.get("PYCMPBE_USE_PYLLVM_MBP", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_machine_block_placement_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_machine_block_placement_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        _record_next_vreg(out, mf_out.next_vreg)
        return out, (out != mir_text)
    changed = _machine_block_placement(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_optimize_phis(mir_text: str) -> tuple[str, bool]:
    """`OptimizePHIs`: delegate to LLVM 15 `OptimizePHIs` via pyllvm."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    from mali_r54p3_cmpbe.pyllvm.passes import run_optimize_phis_llvm15
    verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
    mf_out = run_optimize_phis_llvm15(mf, verify=verify)
    out = format_mir(mf_out)
    _record_next_vreg(out, mf_out.next_vreg)
    return out, (out != mir_text)


def run_stack_coloring(mir_text: str) -> tuple[str, bool]:
    """`StackColoring`: delegate to LLVM 15 `StackColoring` via pyllvm."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    from mali_r54p3_cmpbe.pyllvm.passes import run_stack_coloring_llvm15
    verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
    mf_out = run_stack_coloring_llvm15(mf, verify=verify)
    out = format_mir(mf_out)
    _record_next_vreg(out, mf_out.next_vreg)
    return out, (out != mir_text)


def run_local_stack_slot_pass(mir_text: str) -> tuple[str, bool]:
    """`LocalStackSlotPass`: delegate to LLVM 15 `LocalStackSlotAllocation` via pyllvm."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    from mali_r54p3_cmpbe.pyllvm.passes import run_local_stack_slot_llvm15
    verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
    mf_out = run_local_stack_slot_llvm15(mf, verify=verify)
    out = format_mir(mf_out)
    _record_next_vreg(out, mf_out.next_vreg)
    return out, (out != mir_text)


def run_dead_machine_instruction_elim(mir_text: str) -> tuple[str, bool]:
    """`DeadMachineInstructionElim` (`0x26b7a40`): remove side-effect-free dead virtual-register defs.

    Delegates to LLVM 15 `DeadMachineInstructionElim` via pyllvm by default
    (400/400 exact across all 4 pipeline occurrences on the 100-shader oracle cache).
    Set `PYCMPBE_USE_PYLLVM_DMIE=0` to use the legacy Python fallback.
    """
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    if os.environ.get("PYCMPBE_USE_PYLLVM_DMIE", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_dead_mi_elim_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_dead_mi_elim_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        _record_next_vreg(out, mf_out.next_vreg)
        return out, (out != mir_text)
    changed = _dead_machine_instruction_elim(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_early_tail_duplicate(mir_text: str) -> tuple[str, bool]:
    """`TailDuplicateBase` (pre-RA SSA `EarlyTailDuplicate`): early tail duplication.

    Delegates to LLVM 15 `EarlyTailDuplicate` via pyllvm by default (141/141 on
    oracle cache, 0 errors). Set `PYCMPBE_USE_PYLLVM_TAIL_DUP=0` to disable.
    """
    if os.environ.get("PYCMPBE_USE_PYLLVM_TAIL_DUP", "1") == "0":
        return mir_text, False
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    from mali_r54p3_cmpbe.pyllvm.passes import run_early_tail_duplicate_llvm15
    verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
    mf_out = run_early_tail_duplicate_llvm15(mf, verify=verify)
    out = format_mir(mf_out)
    _record_next_vreg(out, mf_out.next_vreg)
    return out, (out != mir_text)


def run_machine_licm_base(mir_text: str) -> tuple[str, bool]:
    """`MachineLICMBase` (`0x272a610`): early pre-RA loop-invariant code motion.

    Set `PYCMPBE_USE_PYLLVM_LICM=1` to delegate to upstream LLVM 15 `MachineLICM`
    via pyllvm (138/141 on oracle cache; opt-in until Mali's downstream
    `shouldLookAheadForRegPressure` hook at `0x1eff5d0` is ported to pyllvm).
    Default Python implementation scores 100/100 on the ValhallUnspiller cache.
    """
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    if os.environ.get("PYCMPBE_USE_PYLLVM_LICM", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_machine_licm_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_machine_licm_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        _record_next_vreg(out, mf_out.next_vreg)
        return out, (out != mir_text)
    changed = _early_machine_licm(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_valhall_truncate_immediates(mir_text: str) -> tuple[str, bool]:
    """`ValhallTruncateImmediates` (`0x1fc0840`): narrow 16-bit immediate constants."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = _valhall_truncate_immediates(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_machine_cse(mir_text: str) -> tuple[str, bool]:
    """`MachineCSE` (`0x2713a90`): compute-config machine common subexpression elimination."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    c1 = _machine_cse(mf)
    c2 = _machine_cse_imm0_regseq(mf)
    changed = c1 or c2
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_peephole_optimizer(mir_text: str) -> tuple[str, bool]:
    """`PeepholeOptimizer` (`0x28061c0`): INSERT_SUBREG / REG_SEQUENCE peephole rewrites.

    Delegates to LLVM 15 `PeepholeOptimizer` via pyllvm by default (100/100 on
    oracle cache, 24/24 golden). Set `PYCMPBE_USE_PYLLVM_PEEPHOLE=0` to use the
    legacy Python fallback.
    """
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    if os.environ.get("PYCMPBE_USE_PYLLVM_PEEPHOLE", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_peephole_opt_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_peephole_opt_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        _record_next_vreg(out, mf_out.next_vreg)
        return out, (out != mir_text)
    c1 = _machine_cse_imm0_regseq(mf)
    c2 = _peephole_insert_subreg_rewriter(mf)
    changed = c1 or c2
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_mali_remove_kill_flag(mir_text: str) -> tuple[str, bool]:
    """`MaliRemoveKillFlag` (`0x24260e0`): clear pre-RA `killed` operand flags."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = _mali_remove_kill_flag(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_valhall_tex_combine(
    mir_text: str, *, is_compute: Optional[bool] = None, bundled: bool = True
) -> tuple[str, bool]:
    """`ValhallTexCombine` (`0x1fa39c0`): dual-pass texture combine and output optimization.

    When `bundled=True` (legacy direct callers), runs the preceding unhooked pre-RA passes
    inline; when `bundled=False` (1:1 unbundled pipeline), runs only `ValhallTexCombine`.
    """
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    c_pre = False
    if bundled:
        c1 = _dead_machine_instruction_elim(mf)
        c2 = _finalize_isel(mf)
        c3 = _machine_block_placement(mf)
        c3a = _early_machine_licm(mf)
        c4 = _valhall_truncate_immediates(mf)
        run_mcse = _infer_is_compute_mf(mf) if is_compute is None else is_compute
        c3b = (_machine_cse(mf) if run_mcse else False) or _machine_cse_imm0_regseq(mf)
        c4b = _peephole_insert_subreg_rewriter(mf)
        c5 = _mali_remove_kill_flag(mf)
        c_pre = c1 or c2 or c3 or c3a or c3b or c4 or c4b or c5
    c5a = _fold_ld_var_imm_w_xhxx(mf)
    uncombined_texs: list[MachineInstr] = []
    c5b = _tex_combine_dual(mf, uncombined_out=uncombined_texs)
    c6 = _tex_try_optimize_output(mf, ordered_texs=uncombined_texs if uncombined_texs else None)
    changed = c_pre or c5a or c5b or c6
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


_SUB_REGCLASS_MAP: dict[tuple[str, str], Optional[str]] = {
    ("gp16loregs", "gp16regs"): "gp16loregs",
    ("gp16hiregs", "gp16regs"): "gp16hiregs",
    ("gp16even32regs", "gp16regs"): "gp16even32regs",
    ("gploregs", "gpregs"): "gploregs",
    ("gphiregs", "gpregs"): "gphiregs",
    ("gp16regs", "gp16loregs"): None,
    ("gp16regs", "gp16hiregs"): None,
    ("gp16regs", "gp16even32regs"): None,
    ("gpregs", "gploregs"): None,
    ("gpregs", "gphiregs"): None,
}


def _compose_subregs(outer: str, inner: str) -> Optional[str]:
    """Compose two Valhall subregister indices (e.g. `subreg_2` + `halfreg_0` -> `halfreg_4`)."""
    if not inner:
        return outer
    if not outer:
        return inner
    m_out = _re.match(r"^(subreg|halfreg)_(\d+)$", outer)
    m_in = _re.match(r"^(subreg|halfreg)_(\d+)$", inner)
    if not m_out or not m_in:
        return None
    ok, oi = m_out.group(1), int(m_out.group(2))
    ik, ii = m_in.group(1), int(m_in.group(2))
    if ok == "subreg" and ik == "halfreg":
        return f"halfreg_{oi * 2 + ii}"
    if ok == "subreg" and ik == "subreg":
        return f"subreg_{oi + ii}"
    return None


def run_valhall_machine_optimize_node(mir_text: str) -> tuple[str, bool]:
    """`ValhallMachineOptimizeNode` (`0x1f0b930`): fold COPYs/subregs, REG_SEQUENCE lanes, and redundant ICMP_u32 != 0."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = False

    for _ in range(4):
        iter_changed = False

        # 1. Fold COPYs: subregister COPYs, same-class COPYs, and sub-regclass COPYs (e.g. gp16loregs = COPY gp16regs).
        subreg_copies: dict[int, tuple[int, str, Optional[str]]] = {}
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "COPY"
                    and len(mi.defs) == 1
                    and len(mi.uses) == 1
                    and mi.defs[0].kind == "vreg"
                    and mi.uses[0].kind == "vreg"
                    and mi.defs[0].vreg is not None
                    and mi.uses[0].vreg is not None
                ):
                    dst_v = mi.defs[0].vreg
                    src_v = mi.uses[0].vreg
                    dst_rc = mi.defs[0].reg_class or ""
                    src_rc = mi.uses[0].reg_class or ""
                    sub = mi.uses[0].subreg or ""
                    if sub:
                        new_rc = "gploregs" if dst_rc == "gp16even32regs" else None
                        subreg_copies[dst_v] = (src_v, sub, new_rc)
                    elif dst_rc == src_rc:
                        subreg_copies[dst_v] = (src_v, "", None)
                    elif (dst_rc, src_rc) in _SUB_REGCLASS_MAP:
                        subreg_copies[dst_v] = (src_v, "", _SUB_REGCLASS_MAP[(dst_rc, src_rc)])

        if subreg_copies:
            for dst_v, (src_v, subreg, new_rc) in subreg_copies.items():
                if new_rc is not None:
                    mf.set_vreg_class(src_v, new_rc)
                src_rc = mf.vreg_classes.get(src_v, "")
                for bb in mf.blocks:
                    for mi in bb.instrs:
                        for u in mi.uses:
                            if u.kind == "vreg" and u.vreg == dst_v:
                                composed = _compose_subregs(subreg, u.subreg or "")
                                if composed is None:
                                    continue
                                u.vreg = src_v
                                u.subreg = composed
                                u.reg_class = src_rc
                                iter_changed = True
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                new_instrs = []
                for mi in bb.instrs:
                    if mi.opcode == "COPY" and mi.defs and mi.defs[0].vreg in subreg_copies and post_uses.get(mi.defs[0].vreg, 0) == 0:
                        iter_changed = True
                        continue
                    new_instrs.append(mi)
                bb.instrs = new_instrs

        # 2. Forward REG_SEQUENCE subreg uses (`%r.subreg_k` -> lane operand) and erase dead REG_SEQUENCE.
        regseq_lanes: dict[int, dict[str, MachineOperand]] = {}
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg is not None:
                    lanes: dict[str, MachineOperand] = {}
                    for i in range(0, len(mi.uses) - 1, 2):
                        val_op, sub_op = mi.uses[i], mi.uses[i + 1]
                        if val_op.kind == "vreg" and sub_op.kind == "subreg" and sub_op.text.startswith("%subreg."):
                            lanes[sub_op.text[len("%subreg."):]] = val_op
                    if lanes:
                        regseq_lanes[mi.defs[0].vreg] = lanes

        if regseq_lanes:
            for bb in mf.blocks:
                for mi in bb.instrs:
                    for idx, u in enumerate(mi.uses):
                        if u.kind == "vreg" and u.vreg in regseq_lanes and u.subreg:
                            src_op = regseq_lanes[u.vreg].get(u.subreg)
                            if src_op is not None:
                                rep = src_op.clone()
                                rep.is_kill = False
                                mi.uses[idx] = rep
                                iter_changed = True
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                new_instrs = []
                for mi in bb.instrs:
                    if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg is not None and post_uses.get(mi.defs[0].vreg, 0) == 0:
                        iter_changed = True
                        continue
                    new_instrs.append(mi)
                bb.instrs = new_instrs

        # 3. Eliminate redundant `ICMP_u32 %x, 0, %zero, 0, 117151746` (`x != 0`) feeding
        #    FCMP_AND_* / FCMP_OR_* / ICMP_AND_* / ICMP_OR_* boolean accumulator (operand 4).
        zero_vregs: set[int] = set()
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "MOV_IMM_i32"
                    and mi.defs
                    and mi.defs[0].vreg is not None
                    and len(mi.uses) >= 3
                    and mi.uses[0].kind == "imm"
                    and mi.uses[0].imm == 0
                    and mi.uses[1].imm == 0
                    and mi.uses[2].imm == 0
                ):
                    zero_vregs.add(mi.defs[0].vreg)

        icmp_ne0: dict[int, MachineOperand] = {}
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "ICMP_u32"
                    and mi.defs
                    and mi.defs[0].vreg is not None
                    and len(mi.uses) == 5
                    and mi.uses[4].kind == "imm"
                    and mi.uses[4].imm == 117151746
                    and mi.uses[1].imm == 0
                    and mi.uses[3].imm == 0
                ):
                    if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in zero_vregs and mi.uses[0].kind == "vreg":
                        icmp_ne0[mi.defs[0].vreg] = mi.uses[0]
                    elif mi.uses[0].kind == "vreg" and mi.uses[0].vreg in zero_vregs and mi.uses[2].kind == "vreg":
                        icmp_ne0[mi.defs[0].vreg] = mi.uses[2]

        if icmp_ne0:
            for bb in mf.blocks:
                for mi in bb.instrs:
                    if (
                        mi.opcode.startswith(("FCMP_AND_", "FCMP_OR_", "ICMP_AND_", "ICMP_OR_"))
                        and len(mi.uses) >= 6
                        and mi.uses[4].kind == "vreg"
                        and mi.uses[4].vreg in icmp_ne0
                        and not mi.uses[4].subreg
                    ):
                        rep = icmp_ne0[mi.uses[4].vreg].clone()
                        rep.is_kill = False
                        mi.uses[4] = rep
                        iter_changed = True
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                new_instrs = []
                for mi in bb.instrs:
                    if mi.opcode == "ICMP_u32" and mi.defs and mi.defs[0].vreg in icmp_ne0 and post_uses.get(mi.defs[0].vreg, 0) == 0:
                        iter_changed = True
                        continue
                    new_instrs.append(mi)
                bb.instrs = new_instrs

        # 4. Cancel double bitwise negation `NOT_i32(NOT_i32(%x))` -> `%x` and erase dead NOT_i32s.
        not_src: dict[int, MachineOperand] = {}
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "NOT_i32"
                    and mi.defs
                    and mi.defs[0].vreg is not None
                    and len(mi.uses) >= 3
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg is not None
                    and not mi.uses[0].subreg
                    and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                    and mi.uses[2].kind == "imm" and mi.uses[2].imm == 0
                ):
                    not_src[mi.defs[0].vreg] = mi.uses[0]

        double_not: dict[int, MachineOperand] = {
            dst_v: not_src[src_op.vreg]
            for dst_v, src_op in not_src.items()
            if src_op.vreg in not_src
        }
        if double_not:
            for bb in mf.blocks:
                for mi in bb.instrs:
                    for idx, u in enumerate(mi.uses):
                        if u.kind == "vreg" and u.vreg in double_not and not u.subreg:
                            rep = double_not[u.vreg].clone()
                            rep.is_kill = False
                            mi.uses[idx] = rep
                            iter_changed = True
            for _ in range(2):
                post_uses = _vreg_use_counts(mf)
                for bb in mf.blocks:
                    new_instrs = []
                    for mi in bb.instrs:
                        if mi.opcode == "NOT_i32" and mi.defs and mi.defs[0].vreg in not_src and post_uses.get(mi.defs[0].vreg, 0) == 0:
                            iter_changed = True
                            continue
                        new_instrs.append(mi)
                    bb.instrs = new_instrs

        if not iter_changed:
            break
        changed = True

    out = format_mir(mf)
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


_SINK_FORBIDDEN_PREFIXES = (
    "ST_", "STORE_", "LD_TILE", "LD_CVT", "LD_BUFFER", "LD_TEX", "TEX_GRADIENT",
    "DISCARD", "ATEST", "PSEUDO_ATEST", "BLEND", "BRANCH", "JUMP",
    "RET", "CALL", "PHI", "ALLOCATE_FAU", "VARYING_MODE", "BARRIER", "C_BARRIER", "ATOMIC",
)


def _machine_sink(mf: MachineFunction) -> bool:
    """Unhooked `llvm::MachineSinking` before `ValhallAllocateFAU`: sink pure defs into a dominating single-pred successor, splitting critical edges for PHI-only uses."""
    if len(mf.blocks) < 2:
        return False

    def _parse_bb_ids(items: list[str]) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for item in items:
            m = _re.match(r"^%bb\.([0-9]+)", item.split(";", 1)[0].strip())
            if m:
                bid = int(m.group(1))
                if bid not in seen:
                    seen.add(bid)
                    out.append(bid)
        return out

    def _compute_postdom_and_loops(
        bb_ids: list[int],
        idom: dict[int, int],
        preds_map: dict[int, list[int]],
        succs_map: dict[int, list[int]],
    ) -> tuple[dict[int, int], dict[int, int], dict[int, list[int]]]:
        # Dominator-tree children in block order
        dom_children: dict[int, list[int]] = {bid: [] for bid in bb_ids}
        for bid in bb_ids:
            p = idom.get(bid)
            if p is not None and p != bid and p in dom_children:
                dom_children[p].append(bid)

        def _dom_check(a: int, b: int) -> bool:
            cur = b
            seen: set[int] = set()
            while cur not in seen:
                if cur == a:
                    return True
                seen.add(cur)
                nxt = idom.get(cur)
                if nxt is None or nxt == cur:
                    return False
                cur = nxt
            return False

        # Natural loops via back-edges (u -> h where h dominates u)
        loop_bodies: dict[int, set[int]] = {}
        for u in bb_ids:
            for h in succs_map.get(u, []):
                if _dom_check(h, u):
                    body = loop_bodies.setdefault(h, {h})
                    if u not in body:
                        stack = [u]
                        body.add(u)
                        while stack:
                            cur = stack.pop()
                            for p in preds_map.get(cur, []):
                                if p not in body:
                                    body.add(p)
                                    stack.append(p)
        loop_depth: dict[int, int] = {bid: 0 for bid in bb_ids}
        for body in loop_bodies.values():
            for bid in body:
                if bid in loop_depth:
                    loop_depth[bid] += 1

        # Post-dominator tree using Cooper-Harvey-Kennedy on reversed CFG with virtual exit -1
        VEXIT = -1
        rev_preds: dict[int, list[int]] = {bid: list(succs_map.get(bid, [])) for bid in bb_ids}
        exits = [bid for bid in bb_ids if not rev_preds[bid]]
        for bid in exits:
            rev_preds[bid].append(VEXIT)
        rev_succs: dict[int, list[int]] = {VEXIT: list(exits)}
        for bid in bb_ids:
            rev_succs[bid] = list(preds_map.get(bid, []))

        # Postorder from VEXIT on reversed CFG
        visited: set[int] = set()
        postorder: list[int] = []

        def _dfs(n: int) -> None:
            stack_dfs: list[tuple[int, int]] = [(n, 0)]
            visited.add(n)
            while stack_dfs:
                node, idx = stack_dfs[-1]
                nbrs = rev_succs.get(node, [])
                if idx < len(nbrs):
                    stack_dfs[-1] = (node, idx + 1)
                    nxt = nbrs[idx]
                    if nxt not in visited:
                        visited.add(nxt)
                        stack_dfs.append((nxt, 0))
                else:
                    stack_dfs.pop()
                    postorder.append(node)

        _dfs(VEXIT)
        rpo = list(reversed(postorder))
        rpo_idx = {n: i for i, n in enumerate(rpo)}
        ipdom: dict[int, int] = {VEXIT: VEXIT}

        def _intersect(b1: int, b2: int) -> int:
            f1, f2 = b1, b2
            while f1 != f2:
                while rpo_idx[f1] > rpo_idx[f2]:
                    f1 = ipdom[f1]
                while rpo_idx[f2] > rpo_idx[f1]:
                    f2 = ipdom[f2]
            return f1

        p_changed = True
        while p_changed:
            p_changed = False
            for n in rpo:
                if n == VEXIT:
                    continue
                processed = [p for p in rev_preds.get(n, []) if p in ipdom]
                if not processed:
                    continue
                new_id = processed[0]
                for p in processed[1:]:
                    new_id = _intersect(p, new_id)
                if ipdom.get(n) != new_id:
                    ipdom[n] = new_id
                    p_changed = True

        return ipdom, loop_depth, dom_children

    def _rebuild_cfg():
        bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
        bb_ids = [bb.mbb_id for bb in mf.blocks]
        idom, _ = _compute_dom_tree(mf)
        preds_map = {bb.mbb_id: _parse_bb_ids(bb.predecessors) for bb in mf.blocks}
        succs_map = {bb.mbb_id: _parse_bb_ids(bb.successors) for bb in mf.blocks}
        ipdom, loop_depth, dom_children = _compute_postdom_and_loops(bb_ids, idom, preds_map, succs_map)
        return bb_by_id, idom, preds_map, succs_map, ipdom, loop_depth, dom_children

    bb_by_id, idom, preds_map, succs_map, ipdom, loop_depth, dom_children = _rebuild_cfg()

    def _dominates(a: int, b: int) -> bool:
        cur = b
        seen: set[int] = set()
        while cur not in seen:
            if cur == a:
                return True
            seen.add(cur)
            nxt = idom.get(cur)
            if nxt is None or nxt == cur:
                return False
            cur = nxt
        return False

    def _postdominates(a: int, b: int) -> bool:
        cur = b
        seen: set[int] = set()
        while cur not in seen:
            if cur == a:
                return True
            seen.add(cur)
            nxt = ipdom.get(cur)
            if nxt is None or nxt == cur or nxt == -1:
                return False
            cur = nxt
        return False

    def _split_critical_edge(src_bb: MachineBasicBlock, dst_id: int) -> MachineBasicBlock:
        nonlocal bb_by_id, idom, preds_map, succs_map, ipdom, loop_depth, dom_children
        new_id = max(b.mbb_id for b in mf.blocks) + 1
        dst_bb = bb_by_id[dst_id]
        jmp = MachineInstr(
            opcode="JUMP_LOCAL",
            uses=[
                MachineOperand(kind="imm", imm=-1, text="-1"),
                MachineOperand(kind="imm", imm=0, text="0"),
                MachineOperand(kind="mbb", text=f"%bb.{dst_id}"),
                MachineOperand(kind="imm", imm=0, text="0"),
                MachineOperand(kind="imm", imm=0, text="0"),
            ],
        )
        new_bb = MachineBasicBlock(
            mbb_id=new_id,
            predecessors=[f"%bb.{src_bb.mbb_id}"],
            successors=[f"%bb.{dst_id}(0x80000000); %bb.{dst_id}(100.00%)"],
            instrs=[jmp],
        )
        src_pos = mf.blocks.index(src_bb)
        old_fallthrough_id = mf.blocks[src_pos + 1].mbb_id if src_pos + 1 < len(mf.blocks) else None
        mf.blocks.insert(src_pos + 1, new_bb)

        # Update terminator of src_bb: new_bb is now the fallthrough of src_bb
        if src_bb.instrs:
            term = src_bb.instrs[-1]
            if term.opcode in ("BRANCH", "BRANCH_HX") and len(term.uses) >= 5 and term.uses[2].text == f"%bb.{dst_id}":
                if old_fallthrough_id is not None:
                    term.uses[2] = MachineOperand(kind="mbb", text=f"%bb.{old_fallthrough_id}")
                    if term.uses[4].kind == "imm" and term.uses[4].imm is not None:
                        flipped = 0 if term.uses[4].imm == 237569 else 237569
                        term.uses[4] = MachineOperand(kind="imm", imm=flipped, text=str(flipped))
            elif term.opcode == "JUMP_LOCAL" and len(term.uses) >= 3 and term.uses[2].text == f"%bb.{dst_id}":
                src_bb.instrs.pop()

        # Replace %bb.<dst_id> with %bb.<new_id> in src_bb.successors
        pat_dst = _re.compile(rf"%bb\.{dst_id}\b")
        src_bb.successors = [pat_dst.sub(f"%bb.{new_id}", s) for s in src_bb.successors]

        # Remove %bb.<src_bb> and append %bb.<new_id> in dst_bb.predecessors (LLVM SplitCriticalEdge)
        dst_bb.predecessors = [p for p in dst_bb.predecessors if p.strip() != f"%bb.{src_bb.mbb_id}"]
        dst_bb.predecessors.append(f"%bb.{new_id}")
        for pmi in dst_bb.instrs:
            if pmi.opcode != "PHI":
                break
            for i in range(1, len(pmi.uses), 2):
                if pmi.uses[i].kind == "mbb" and pmi.uses[i].text == f"%bb.{src_bb.mbb_id}":
                    pmi.uses[i] = MachineOperand(kind="mbb", text=f"%bb.{new_id}")

        bb_by_id, idom, preds_map, succs_map, ipdom, loop_depth, dom_children = _rebuild_cfg()
        return new_bb

    def _instr_use_vregs(mi: MachineInstr) -> list[int]:
        res: list[int] = []
        for u in mi.uses:
            if u.kind == "vreg" and u.vreg is not None:
                res.append(u.vreg)
            elif u.text.startswith("%"):
                _m = _re.match(r"^%([0-9]+)", u.text)
                if _m:
                    res.append(int(_m.group(1)))
        return res

    # Check if the function has any global/buffer memory store or Dependency store (DISCARD/ATEST).
    fn_has_global_store = any(
        (
            mi.opcode.startswith(("STORE_", "ATOMIC_", "BARRIER", "C_BARRIER"))
            or (mi.mem_operands and ("store" in mi.mem_operands or "volatile" in mi.mem_operands) and "Dependency" not in mi.mem_operands)
        )
        for bb in mf.blocks
        for mi in bb.instrs
    )
    fn_has_dep_store = any(
        (
            mi.opcode.startswith(("DISCARD", "ATEST", "PSEUDO_ATEST", "BLEND"))
            or (mi.mem_operands and "store" in mi.mem_operands and "Dependency" in mi.mem_operands)
        )
        for bb in mf.blocks
        for mi in bb.instrs
    )

    changed = False
    for _ in range(256):
        iter_changed = False
        # Build non-PHI use counts per (vreg, bb_id), PHI incoming edges, and vreg def map
        non_phi_counts: dict[int, dict[int, int]] = {}
        phi_edges: dict[int, set[tuple[int, int]]] = {}
        vreg_def_info: dict[int, tuple[int, str]] = {}
        loop_headers: set[int] = {
            sid for b_id, ss in succs_map.items() for sid in ss if _dominates(sid, b_id)
        }
        for bb in mf.blocks:
            for mi in bb.instrs:
                for dop in mi.defs:
                    if dop.kind == "vreg" and dop.vreg is not None:
                        vreg_def_info[dop.vreg] = (bb.mbb_id, mi.opcode)
                if mi.opcode == "PHI":
                    for i in range(0, len(mi.uses) - 1, 2):
                        u_op, b_op = mi.uses[i], mi.uses[i + 1]
                        if u_op.kind == "vreg" and u_op.vreg is not None and b_op.kind == "mbb" and b_op.text.startswith("%bb."):
                            phi_edges.setdefault(u_op.vreg, set()).add((int(b_op.text[4:]), bb.mbb_id))
                else:
                    for uv in _instr_use_vregs(mi):
                        d = non_phi_counts.setdefault(uv, {})
                        d[bb.mbb_id] = d.get(bb.mbb_id, 0) + 1

        to_split: list[tuple[int, int]] = []
        to_split_set: set[tuple[int, int]] = set()
        for bb in list(mf.blocks):
            succs = succs_map.get(bb.mbb_id, [])
            if not succs:
                continue
            # LLVM MachineSinking::GetAllSortedSuccessors (`0x27de6d0`):
            # CFG successors + dominator-tree children not already in CFG successors,
            # stably sorted by ascending loop depth.
            # Compute approximate MachineBlockFrequencyInfo (`0x27de6d0` sorts by ascending block freq)
            block_freq: dict[int, float] = {mf.blocks[0].mbb_id: 1.0}
            for _bf_bb in mf.blocks:
                bf = block_freq.get(_bf_bb.mbb_id, 0.0)
                if bf <= 0.0:
                    continue
                for s_txt in _bf_bb.successors:
                    m_w = _re.match(r"^%bb\.([0-9]+)\(0x([0-9a-fA-F]+)\)", s_txt.split(";", 1)[0].strip())
                    if m_w:
                        sid = int(m_w.group(1))
                        prob = int(m_w.group(2), 16) / float(0x80000000)
                        if sid != _bf_bb.mbb_id and not _dominates(sid, _bf_bb.mbb_id):
                            block_freq[sid] = block_freq.get(sid, 0.0) + bf * prob
            all_succs = list(succs)
            for dc in dom_children.get(bb.mbb_id, []):
                if dc not in all_succs:
                    all_succs.append(dc)
            all_succs.sort(key=lambda s_id: (round(block_freq.get(s_id, 1.0), 6), loop_depth.get(s_id, 0)))

            to_remove_idx: set[int] = set()
            saw_store = False
            for idx in range(len(bb.instrs) - 1, -1, -1):
                mi = bb.instrs[idx]
                # Track per-BB SawStore during backward scan (LLVM MachineSinking::ProcessBlock).
                if (
                    mi.opcode.startswith(("ST_", "STORE_", "ATOMIC_", "BARRIER", "C_BARRIER", "DISCARD", "ATEST", "PSEUDO_ATEST", "BLEND"))
                    or (mi.mem_operands and ("store" in mi.mem_operands or "volatile" in mi.mem_operands))
                ):
                    saw_store = True
                if len(mi.defs) != 1 or mi.defs[0].kind != "vreg" or mi.defs[0].vreg is None:
                    continue
                if mi.opcode.startswith(_SINK_FORBIDDEN_PREFIXES) or (mi.opcode.startswith("TEX_") and "_CONV_" in mi.opcode):
                    continue
                if mi.opcode.startswith("LD_ATTR"):
                    # LD_ATTR is a Dependency load: safe to sink iff no store follows it in this BB
                    # (matching LLVM MachineSinking SawStore check).
                    if saw_store or (mi.mem_operands and ("store" in mi.mem_operands or "volatile" in mi.mem_operands)):
                        continue
                elif mi.mem_operands:
                    # Pure read-only LOAD_* (non-volatile, non-Dependency) is safe to sink when no global stores exist.
                    is_pure_load = (
                        not fn_has_global_store
                        and mi.opcode.startswith("LOAD_")
                        and "load" in mi.mem_operands
                        and "store" not in mi.mem_operands
                        and "volatile" not in mi.mem_operands
                        and "Dependency" not in mi.mem_operands
                    )
                    if not is_pure_load:
                        continue
                if any(u.kind == "physreg" for u in mi.uses):
                    continue
                v = mi.defs[0].vreg
                np_ubs = set(non_phi_counts.get(v, {}).keys())
                p_edges = phi_edges.get(v, set())
                if bb.mbb_id in np_ubs:
                    continue
                # All effective use blocks: non-PHI blocks + PHI incoming pred blocks
                # (except PHI edges directly from bb -> s, which are satisfied by sinking into s)
                bb_ld = loop_depth.get(bb.mbb_id, 0)
                target_succ = None
                for s in all_succs:
                    if s == bb.mbb_id or s not in bb_by_id:
                        continue
                    # Never sink into a deeper loop
                    s_ld = loop_depth.get(s, 0)
                    if s_ld > bb_ld:
                        continue
                    # Legality: bb must properly dominate s (covers both single-pred CFG succs
                    # and multi-pred dominator-tree children such as diamond merge blocks).
                    if not _dominates(bb.mbb_id, s):
                        continue
                    ok = all(_dominates(s, ub) for ub in np_ubs)
                    if ok:
                        for pred_id, phi_bb_id in p_edges:
                            if not _dominates(s, pred_id):
                                ok = False
                                break
                    if not ok:
                        continue
                    # Profitability (`MachineSinking::isProfitableToSinkTo`, `0x27ddd30`):
                    # Profitable if s does NOT post-dominate bb, OR sinking out of a loop,
                    # OR v has no non-PHI use in s (allows sinking further down the dom tree),
                    # OR inside a loop where every operand is either loop-invariant or a
                    # loop-header PHI (`0x27de098`, e.g. loop induction increment to latch).
                    if _postdominates(s, bb.mbb_id) and bb_ld <= s_ld and s in np_ubs:
                        use_vregs = _instr_use_vregs(mi)
                        in_loop_live_range_ok = (
                            bb_ld > 0
                            and (bool(use_vregs) or mi.opcode == "MOV_IMM_i32")
                            and all(
                                (uv in vreg_def_info)
                                and (
                                    loop_depth.get(vreg_def_info[uv][0], 0) < bb_ld
                                    or (
                                        vreg_def_info[uv][1] == "PHI"
                                        and vreg_def_info[uv][0] in loop_headers
                                    )
                                    or (
                                        vreg_def_info[uv][1] == "MOV_IMM_i32"
                                        and vreg_def_info[uv][0] == bb.mbb_id
                                        and sum(non_phi_counts.get(uv, {}).values()) == 1
                                        and not phi_edges.get(uv)
                                    )
                                )
                                for uv in use_vregs
                            )
                        )
                        if not in_loop_live_range_ok:
                            continue
                    target_succ = s
                    break

                # Case B: `MachineSinking::PostponeSplitCriticalEdge` (`0x27dcb50`):
                # Defer critical-edge splitting until the end of the outer pass iteration so
                # the next iteration sinks all eligible instructions (including `MOV_IMM_i32`)
                # into the new split block in exact bottom-up order.
                if (
                    target_succ is None
                    and len(succs) > 1
                    and not np_ubs
                    and p_edges
                    and mi.opcode not in ("COPY", "IMPLICIT_DEF")
                ):
                    edge_dsts = {phi_bb_id for (pred_id, phi_bb_id) in p_edges if pred_id == bb.mbb_id}
                    if (
                        len(p_edges) == len(edge_dsts)
                        and len(edge_dsts) == 1
                    ):
                        crit_dst = next(iter(edge_dsts))
                        # LLVM MachineSinking::PostponeSplitCriticalEdge (`0x27dcb50`):
                        # Only split a critical edge for cheap materializations (`MOV_IMM_*`)
                        # when the edge is cold (probability < 50%, matching LLVM's
                        # SplitProbabilityThreshold).
                        allow_split = True
                        if mi.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16"):
                            edge_prob = 0.5
                            for s_txt in bb.successors:
                                m_w = _re.match(r"^%bb\.([0-9]+)\(0x([0-9a-fA-F]+)\)", s_txt.split(";", 1)[0].strip())
                                if m_w and int(m_w.group(1)) == crit_dst:
                                    edge_prob = int(m_w.group(2), 16) / float(0x80000000)
                                    break
                            prob_limit = 0.5 if bb_ld > 0 else 0.4
                            if edge_prob > prob_limit:
                                allow_split = False
                        if (
                            allow_split
                            and crit_dst in succs
                            and crit_dst != bb.mbb_id
                            and len(preds_map.get(crit_dst, [])) > 1
                            and (bb.mbb_id, crit_dst) not in to_split_set
                        ):
                            to_split_set.add((bb.mbb_id, crit_dst))
                            to_split.append((bb.mbb_id, crit_dst))

                if target_succ is not None:
                    tgt_bb = bb_by_id[target_succ]
                    ins_pos = 0
                    while ins_pos < len(tgt_bb.instrs) and tgt_bb.instrs[ins_pos].opcode == "PHI":
                        ins_pos += 1
                    tgt_bb.instrs.insert(ins_pos, mi)
                    to_remove_idx.add(idx)
                    for uv in _instr_use_vregs(mi):
                        d = non_phi_counts.setdefault(uv, {})
                        if bb.mbb_id in d:
                            d[bb.mbb_id] -= 1
                            if d[bb.mbb_id] <= 0:
                                del d[bb.mbb_id]
                        d[target_succ] = d.get(target_succ, 0) + 1
                    iter_changed = True
            if to_remove_idx:
                bb.instrs = [m for i, m in enumerate(bb.instrs) if i not in to_remove_idx]
        if to_split:
            for src_id, crit_dst in to_split:
                src_bb = bb_by_id.get(src_id)
                if src_bb is None or crit_dst not in succs_map.get(src_id, []):
                    continue
                if len(preds_map.get(crit_dst, [])) <= 1:
                    continue
                new_bb = _split_critical_edge(src_bb, crit_dst)
                for pv, edges in phi_edges.items():
                    if (src_id, crit_dst) in edges:
                        edges.discard((src_id, crit_dst))
                        edges.add((new_bb.mbb_id, crit_dst))
                iter_changed = True
        if not iter_changed:
            break
        changed = True
    return changed


def run_machine_sinking(mir_text: str) -> tuple[str, bool]:
    """`MachineSinking` (`0x27e07b0`): sink pure instructions into single-use dominated blocks.

    Delegates to LLVM 15 `MachineSinking` via pyllvm by default (100/100 strict
    on oracle cache, 24/24 golden, beating legacy Python's 98/100). Set
    `PYCMPBE_USE_PYLLVM_MSINK=0` to use the legacy Python fallback.
    """
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    if os.environ.get("PYCMPBE_USE_PYLLVM_MSINK", "1") != "0":
        from mali_r54p3_cmpbe.pyllvm.passes import run_machine_sinking_llvm15
        verify = os.environ.get("PYCMPBE_PYLLVM_VERIFY", "1") != "0"
        mf_out = run_machine_sinking_llvm15(mf, verify=verify)
        out = format_mir(mf_out)
        _record_next_vreg(out, mf_out.next_vreg)
        return out, (out != mir_text)
    changed = _machine_sink(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_valhall_allocate_fau(mir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    """`ValhallAllocateFAU` (`0x1e485d0`): assign `$urN` slots to `ALLOCATE_FAU_i32`."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    sunk = _machine_sink(mf) if bundled else False
    fau_defs: dict[int, tuple[int, int, int, MachineInstr]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "ALLOCATE_FAU_i32"
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 3
                and all(u.kind == "imm" and u.imm is not None for u in mi.uses)
            ):
                fau_defs[mi.defs[0].vreg] = (mi.uses[0].imm, mi.uses[1].imm, mi.uses[2].imm, mi)
    if not fau_defs:
        return (format_mir(mf), True) if sunk else (mir_text, False)

    # Pair any two ALLOCATE_FAU_i32 vregs consumed by the same instruction into aligned ($ur2k, $ur2k+1)
    paired_groups: list[tuple[int, int]] = []
    paired_vregs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            used_fau = [u.vreg for u in mi.uses if u.kind == "vreg" and u.vreg in fau_defs]
            if len(used_fau) >= 2:
                v0, v1 = used_fau[0], used_fau[1]
                if v0 not in paired_vregs and v1 not in paired_vregs:
                    # Sort pair by ascending (table, offset)
                    if (fau_defs[v0][0], fau_defs[v0][1]) > (fau_defs[v1][0], fau_defs[v1][1]):
                        v0, v1 = v1, v0
                    paired_groups.append((v0, v1))
                    paired_vregs.add(v0)
                    paired_vregs.add(v1)

    vreg_to_ur: dict[int, str] = {}
    next_ur = 0
    for v0, v1 in paired_groups:
        if next_ur % 2 == 1:
            next_ur += 1
        vreg_to_ur[v0] = f"$ur{next_ur}"
        vreg_to_ur[v1] = f"$ur{next_ur + 1}"
        next_ur += 2

    remaining = [v for v in fau_defs if v not in paired_vregs]
    remaining.sort(key=lambda v: (fau_defs[v][0], fau_defs[v][1]))
    for v in remaining:
        vreg_to_ur[v] = f"$ur{next_ur}"
        next_ur += 1

    # ValhallAllocateFAU allocates a fresh vreg per $urN in ascending slot order
    # and rewrites uses of the old ALLOCATE_FAU_i32 vreg.
    vreg_remap: dict[int, int] = {}
    for v, ur in vreg_to_ur.items():
        new_v = mf.new_vreg("gpregs")
        vreg_remap[v] = new_v
        mi = fau_defs[v][3]
        mi.opcode = "MOV_i32"
        mi.defs[0] = MachineOperand(kind="vreg", vreg=new_v, reg_class="gpregs", is_def=True)
        mi.uses = [
            MachineOperand(kind="physreg", text=ur),
            MachineOperand(kind="imm", imm=0, text="0"),
            MachineOperand(kind="imm", imm=0, text="0"),
        ]
    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg in vreg_remap:
                    u.vreg = vreg_remap[u.vreg]
    return format_mir(mf), True


def _compute_dom_tree(mf: MachineFunction) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Compute immediate dominators and dominator-tree children (Cooper-Harvey-Kennedy)."""
    if not mf.blocks:
        return {}, {}
    bb_ids = [bb.mbb_id for bb in mf.blocks]
    entry = bb_ids[0]
    def _parse_bb_ids(items: list[str]) -> list[int]:
        out: list[int] = []
        seen_ids: set[int] = set()
        for item in items:
            head = item.split(";", 1)[0]
            m = _re.match(r"^%bb\.(\d+)", head.strip())
            if m:
                bid = int(m.group(1))
                if bid not in seen_ids:
                    seen_ids.add(bid)
                    out.append(bid)
        return out
    preds: dict[int, list[int]] = {b.mbb_id: _parse_bb_ids(b.predecessors) for b in mf.blocks}
    succs: dict[int, list[int]] = {b.mbb_id: _parse_bb_ids(b.successors) for b in mf.blocks}
    visited: set[int] = set()
    postorder: list[int] = []
    def _dfs(u: int) -> None:
        visited.add(u)
        for s in succs.get(u, []):
            if s not in visited and s in preds:
                _dfs(s)
        postorder.append(u)
    _dfs(entry)
    rpo = list(reversed(postorder))
    rpo_idx = {b: i for i, b in enumerate(rpo)}
    idom: dict[int, int] = {entry: entry}

    def _intersect(b1: int, b2: int) -> int:
        f1, f2 = b1, b2
        while f1 != f2:
            while rpo_idx[f1] > rpo_idx[f2]:
                f1 = idom[f1]
            while rpo_idx[f2] > rpo_idx[f1]:
                f2 = idom[f2]
        return f1

    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            processed_preds = [p for p in preds.get(b, []) if p in idom]
            if not processed_preds:
                continue
            new_idom = processed_preds[0]
            for p in processed_preds[1:]:
                new_idom = _intersect(p, new_idom)
            if idom.get(b) != new_idom:
                idom[b] = new_idom
                changed = True

    children: dict[int, list[int]] = {b: [] for b in bb_ids}
    for b in rpo[1:]:
        p = idom.get(b)
        if p is not None and p != b:
            children[p].append(b)
    return idom, children


def run_valhall_const_cse(mir_text: str) -> tuple[str, bool]:
    """`ValhallConstCSE` (`0x1e5ec40`): dominator-tree CSE for `MOV_IMM_*` with PHI-local-def guard."""
    mf = parse_mir(mir_text)
    if not mf.blocks:
        return mir_text, False

    bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
    _, dom_children = _compute_dom_tree(mf)

    def_bb: dict[int, int] = {}
    uses_info: dict[int, list[tuple[int, bool]]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.defs and mi.defs[0].vreg is not None:
                def_bb[mi.defs[0].vreg] = bb.mbb_id
            if mi.opcode == "PHI":
                for i in range(0, len(mi.uses) - 1, 2):
                    u_op, b_op = mi.uses[i], mi.uses[i + 1]
                    if u_op.kind == "vreg" and u_op.vreg is not None and b_op.kind == "mbb" and b_op.text.startswith("%bb."):
                        uses_info.setdefault(u_op.vreg, []).append((int(b_op.text[4:]), True))
            else:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        uses_info.setdefault(u.vreg, []).append((bb.mbb_id, False))

    def _can_cse_with(dom_v: int, cur_v: int) -> bool:
        """Exact `MaliConstCSE` (`0x1e5f500`) guard: don't extend a PHI-only local constant across blocks."""
        dom_b = def_bb.get(dom_v)
        d_uses = uses_info.get(dom_v, [])
        has_phi = any(is_phi for _, is_phi in d_uses)
        has_nonlocal = any(ub != dom_b for ub, _ in d_uses)
        if has_phi and not has_nonlocal:
            c_uses = uses_info.get(cur_v, [])
            if any(ub != dom_b for ub, _ in c_uses):
                return False
        return True

    stacks: dict[tuple[str, int, str], list[int]] = {}
    replace: dict[int, int] = {}
    erased_vregs: set[int] = set()

    def _walk_dom(bb_id: int) -> None:
        bb = bb_by_id[bb_id]
        pushed_keys: list[tuple[str, int, str]] = []
        for mi in bb.instrs:
            if (
                mi.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16", "MOV_IMM_i16")
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 3
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
                and mi.uses[1].imm == 0
                and mi.uses[2].imm == 0
            ):
                cur_v = mi.defs[0].vreg
                if not uses_info.get(cur_v):
                    continue
                key = (mi.opcode, mi.uses[0].imm, mi.defs[0].reg_class or "")
                stk = stacks.get(key)
                if stk and _can_cse_with(stk[-1], cur_v):
                    dom_v = stk[-1]
                    replace[cur_v] = dom_v
                    erased_vregs.add(cur_v)
                    uses_info.setdefault(dom_v, []).extend(uses_info.get(cur_v, []))
                else:
                    stacks.setdefault(key, []).append(cur_v)
                    pushed_keys.append(key)
        for child_id in dom_children.get(bb_id, []):
            _walk_dom(child_id)
        for key in reversed(pushed_keys):
            stacks[key].pop()

    _walk_dom(mf.blocks[0].mbb_id)

    if not replace:
        return mir_text, False

    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg in replace:
                    u.vreg = replace[u.vreg]
        bb.instrs = [
            mi for mi in bb.instrs
            if not (mi.defs and mi.defs[0].vreg in erased_vregs)
        ]
    return format_mir(mf), True

def run_valhall_optimize_reg_sequence(mir_text: str) -> tuple[str, bool]:
    """`ValhallOptimizeRegSequence` (`0x1f1d630`)."""
    return mir_text, False


def run_valhall_propagate_output_modifiers(mir_text: str) -> tuple[str, bool]:
    """`ValhallPropagateOutputModifiers` (`0x1ea36a0`): fold `& 1` into FCMP/ICMP result format."""
    mf = parse_mir(mir_text)
    changed = False

    # Collect MOV_IMM_i32 1 and single-use FCMP_AND_f32/FCMP_f32/ICMP_u32 with i1_mask result format
    uses = _vreg_use_counts(mf)
    imm_one: set[int] = set()
    cmp_defs: dict[int, MachineInstr] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm == 1
            ):
                imm_one.add(mi.defs[0].vreg)
            elif (
                mi.opcode in ("FCMP_AND_f32", "FCMP_OR_f32", "FCMP_f32", "ICMP_u32", "ICMP_s32")
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and uses.get(mi.defs[0].vreg, 0) == 1
                and len(mi.uses) >= 1
                and mi.uses[-1].kind == "imm"
                and mi.uses[-1].imm is not None
            ):
                cmp_defs[mi.defs[0].vreg] = mi

    # Valhall cmp flag bit-layout: i1_mask (-1/0) has 0x06F80002; u1 (0/1) clears 0x06F80000 and sets 1
    replace: dict[int, int] = {}
    to_remove: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "AND_i32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 5
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg in cmp_defs
                and mi.uses[2].kind == "vreg"
                and mi.uses[2].vreg in imm_one
            ):
                cmp_mi = cmp_defs[mi.uses[0].vreg]
                flag_val = cmp_mi.uses[-1].imm
                if flag_val is not None and (flag_val & 0x06F80003) == 0x06F80002:
                    new_flag = flag_val - 0x06F80001
                    cmp_mi.uses[-1] = MachineOperand(kind="imm", imm=new_flag, text=str(new_flag))
                    replace[mi.defs[0].vreg] = mi.uses[0].vreg
                    to_remove.add(mi.defs[0].vreg)
                    changed = True

    if changed:
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "AND_i32" and mi.defs and mi.defs[0].vreg in to_remove)
            ]
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in replace:
                        u.vreg = replace[u.vreg]

    _clamp_mod_ids = {
        "PSEUDO_FCLAMP_0_1_f32": 66,
        "PSEUDO_FCLAMP_0_inf_f32": 67,
        "PSEUDO_FCLAMP_m1_1_f32": 68,
    }
    # Propagate FNEG_f32 %src backward into an FMUL_f32 or FMA_f32 producer when its single
    # consumer cannot fold `.neg` forward into an input modifier:
    #   (a) a clamp pseudo (`PSEUDO_FCLAMP_*_f32`), or
    #   (b) an `FADD_f32` whose other operand is a non-FAU `MOV_IMM_i32` (which will lower to
    #       `FADD_IMM_f32` in `ValhallGlobalConstProp` and therefore cannot carry input `.neg`).
    # For `FMUL_f32`, toggling negate (231) on `uses[1]` negates the product; for `FMA_f32`,
    # toggling negate (231) on both `uses[1]` and `uses[5]` negates `a * b + c`. All other FP
    # ALU uses of `%src` are compensated by toggling negate (231) on their `%src` operand.
    _FNEG_COMP_OPS = frozenset({"FMUL_f32", "FADD_f32", "FMA_f32", "FMAX_f32", "FMIN_f32", "FCMP_f32"})
    def_by_v_neg: dict[int, MachineInstr] = {}
    users_by_v_neg: dict[int, list[MachineInstr]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None:
                def_by_v_neg[mi.defs[0].vreg] = mi
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    users_by_v_neg.setdefault(u.vreg, []).append(mi)
    no_fwd_neg_srcs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in _clamp_mod_ids and len(mi.uses) == 1 and mi.uses[0].kind == "vreg" and mi.uses[0].vreg is not None:
                no_fwd_neg_srcs.add(mi.uses[0].vreg)
            elif mi.opcode == "FADD_f32" and len(mi.uses) >= 5:
                # Check if one operand is a vreg and the other is a non-FAU MOV_IMM_i32
                for idx_a, idx_b in ((0, 2), (2, 0)):
                    ua, ub = mi.uses[idx_a], mi.uses[idx_b]
                    if ua.kind == "vreg" and ua.vreg is not None and ub.kind == "vreg" and ub.vreg is not None:
                        b_def = def_by_v_neg.get(ub.vreg)
                        if (
                            b_def is not None
                            and b_def.opcode == "MOV_IMM_i32"
                            and len(b_def.uses) >= 1
                            and b_def.uses[0].kind == "imm"
                            and b_def.uses[0].imm is not None
                            and (b_def.uses[0].imm & 0xFFFFFFFF) not in _VALHALL_SMALL_CONST_32
                        ):
                            no_fwd_neg_srcs.add(ua.vreg)
    if no_fwd_neg_srcs:
        fneg_bw_repl: dict[int, int] = {}
        fneg_bw_dead: set[int] = set()
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "FNEG_f32"
                    and len(mi.defs) == 1 and mi.defs[0].vreg in no_fwd_neg_srcs
                    and len(mi.uses) == 3 and mi.uses[0].kind == "vreg" and mi.uses[0].vreg is not None
                    and not mi.uses[0].subreg
                    and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                    and mi.uses[2].kind == "imm" and mi.uses[2].imm == 0
                ):
                    src_v = mi.uses[0].vreg
                    dst_v = mi.defs[0].vreg
                    if len(users_by_v_neg.get(dst_v, [])) != 1:
                        continue
                    prod = def_by_v_neg.get(src_v)
                    if prod is None:
                        continue
                    if prod.opcode == "FMUL_f32" and len(prod.uses) >= 5:
                        mod_slots = (1,)
                    elif prod.opcode == "FMA_f32" and len(prod.uses) >= 7:
                        mod_slots = (1, 5)
                    else:
                        continue
                    if prod.uses[-1].kind != "imm" or prod.uses[-1].imm != 0:
                        continue
                    other_users = [u_mi for u_mi in users_by_v_neg.get(src_v, []) if u_mi is not mi]
                    if not all(u_mi.opcode in _FNEG_COMP_OPS for u_mi in other_users):
                        continue
                    # Toggle neg (231) on prod's required modifier slot(s)
                    unpacked_slots: list[tuple[int, list[int]]] = []
                    bad_mod = False
                    for slot in mod_slots:
                        try:
                            p_mods = _unpack_mod_wrapper(prod.uses[slot].text)
                        except ValueError:
                            bad_mod = True
                            break
                        if 231 in p_mods:
                            p_mods.remove(231)
                        else:
                            p_mods.append(231)
                        unpacked_slots.append((slot, p_mods))
                    if bad_mod:
                        continue
                    for slot, p_mods in unpacked_slots:
                        p_imm, p_txt = _pack_mod_wrapper(p_mods)
                        prod.uses[slot] = MachineOperand(kind="imm" if p_imm is not None else "raw", imm=p_imm, text=p_txt)
                    # Compensate every other user of src_v by toggling neg (231) on its src_v operand
                    for u_mi in other_users:
                        max_pair = 6 if u_mi.opcode == "FMA_f32" else 4
                        for ui in range(0, min(max_pair, len(u_mi.uses) - 1), 2):
                            if u_mi.uses[ui].kind == "vreg" and u_mi.uses[ui].vreg == src_v:
                                u_mods = _unpack_mod_wrapper(u_mi.uses[ui + 1].text)
                                if 231 in u_mods:
                                    u_mods.remove(231)
                                else:
                                    u_mods.append(231)
                                u_imm, u_txt = _pack_mod_wrapper(u_mods)
                                u_mi.uses[ui + 1] = MachineOperand(kind="imm" if u_imm is not None else "raw", imm=u_imm, text=u_txt)
                    fneg_bw_repl[dst_v] = src_v
                    fneg_bw_dead.add(dst_v)
                    changed = True
        if fneg_bw_dead:
            for bb in mf.blocks:
                bb.instrs = [m for m in bb.instrs if not (m.opcode == "FNEG_f32" and m.defs and m.defs[0].vreg in fneg_bw_dead)]
                for m in bb.instrs:
                    for u in m.uses:
                        if u.kind == "vreg" and u.vreg in fneg_bw_repl:
                            u.vreg = fneg_bw_repl[u.vreg]

    # Fold PSEUDO_FCLAMP_*_f32 %x into single-use FP ALU producer (clamp_0_1=66, clamp_0_inf=67, clamp_m1_1=68)
    u_cnt_cl = _vreg_use_counts(mf)
    def_by_v_cl: dict[int, MachineInstr] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None:
                def_by_v_cl[mi.defs[0].vreg] = mi
    _CLAMPABLE_PRODS = (
        "FMUL_f32", "FADD_f32", "FSUB_f32", "FMA_f32",
        "FMIN_f32", "FMAX_f32", "FADD_IMM_f32", "FMUL_RSCALE_f32",
        "FNEG_f32", "FABS_f32",
    )
    clamp_repl: dict[int, int] = {}
    for bb in mf.blocks:
        clamp_dead: set[int] = set()
        for idx_c, mi in enumerate(bb.instrs):
            if mi.opcode in _clamp_mod_ids and len(mi.defs) == 1 and len(mi.uses) == 1 and not mi.uses[0].subreg:
                src_v = mi.uses[0].vreg
                dst_v = mi.defs[0].vreg
                prod = def_by_v_cl.get(src_v) if src_v is not None else None
                if (
                    prod is not None
                    and prod.opcode in _CLAMPABLE_PRODS
                    and u_cnt_cl.get(src_v, 0) == 1
                    and prod.uses
                    and prod.uses[-1].kind in ("imm", "raw")
                ):
                    try:
                        mods = _unpack_mod_wrapper(prod.uses[-1].text)
                    except ValueError:
                        continue
                    cmod_id = _clamp_mod_ids[mi.opcode]
                    if any(m in (66, 67, 68) for m in mods):
                        continue
                    mods.append(cmod_id)
                    new_imm, new_text = _pack_mod_wrapper(mods)
                    prod.uses[-1] = MachineOperand(kind="imm" if new_imm is not None else "raw", imm=new_imm, text=new_text)
                    clamp_repl[dst_v] = src_v
                    clamp_dead.add(idx_c)
                    changed = True
        if clamp_dead:
            bb.instrs = [m for i, m in enumerate(bb.instrs) if i not in clamp_dead]
    if clamp_repl:
        for bb in mf.blocks:
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in clamp_repl:
                        u.vreg = clamp_repl[u.vreg]

    # Lower unfolded PSEUDO_FCLAMP_*_f32 %x -> FADD_f32 %x, 0, 2147483648 (-0.0f), 0, <clamp_mod>
    _UNFOLDED_CLAMP_MODS = {
        "PSEUDO_FCLAMP_0_1_f32": 67585,
        "PSEUDO_FCLAMP_0_inf_f32": 68609,
        "PSEUDO_FCLAMP_m1_1_f32": 69633,
    }
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in _UNFOLDED_CLAMP_MODS and len(mi.uses) == 1:
                src_op = mi.uses[0].clone()
                clamp_mod = _UNFOLDED_CLAMP_MODS[mi.opcode]
                mi.opcode = "FADD_f32"
                mi.uses = [
                    src_op,
                    MachineOperand(kind="imm", imm=0, text="0"),
                    MachineOperand(kind="imm", imm=2147483648, text="2147483648"),
                    MachineOperand(kind="imm", imm=0, text="0"),
                    MachineOperand(kind="imm", imm=clamp_mod, text=str(clamp_mod)),
                ]
                changed = True

    out = format_mir(mf)
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_valhall_propagate_input_modifiers(mir_text: str) -> tuple[str, bool]:
    """`ValhallPropagateInputModifiers` (`0x1e95630`): fold widening ops (e.g. U16_TO_U32_XH) into ALU users."""
    mf = parse_mir(mir_text)
    changed = False

    # Map vreg -> (src_operand) for single-use U16_TO_U32_XH
    uses = _vreg_use_counts(mf)
    u16_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "U16_TO_U32_XH"
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and uses.get(mi.defs[0].vreg, 0) >= 1
                and len(mi.uses) >= 1
            ):
                u16_defs[mi.defs[0].vreg] = mi.uses[0].clone()

    if u16_defs:
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode == "IMUL_u32" and len(mi.uses) >= 3:
                    if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in u16_defs:
                        mi.opcode = "IMUL_XHX_u32"
                        mi.uses[0] = u16_defs[mi.uses[0].vreg].clone()
                        changed = True
                if mi.opcode == "IMUL_XHX_u32" and len(mi.uses) >= 3:
                    if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in u16_defs:
                        mi.opcode = "IMUL_XHH_u32"
                        mi.uses[2] = u16_defs[mi.uses[2].vreg].clone()
                        changed = True
                elif mi.opcode == "IADD_u32" and len(mi.uses) >= 3:
                    if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in u16_defs:
                        mi.opcode = "IADD_XHX_u32"
                        mi.uses[0] = u16_defs[mi.uses[0].vreg].clone()
                        changed = True
                    elif mi.uses[2].kind == "vreg" and mi.uses[2].vreg in u16_defs:
                        mi.opcode = "IADD_XXH_u32"
                        mi.uses[2] = u16_defs[mi.uses[2].vreg].clone()
                        changed = True
        if changed:
            # Erase only the folded U16_TO_U32_XH defs (full DMIE runs later in MaliPreRegAlloc)
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "U16_TO_U32_XH" and mi.defs and mi.defs[0].vreg in u16_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    # Fold REG_SEQUENCE(%lo:gp16loregs/gp16regs, halfreg_0, IMPLICIT_DEF, halfreg_1) into AND_i32 -> AND_XHX_i32
    imp_def_vregs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode == "IMPLICIT_DEF" and len(mi.defs) == 1 and mi.defs[0].vreg is not None:
                imp_def_vregs.add(mi.defs[0].vreg)
    regseq_lo_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1 and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].kind == "vreg"
                and mi.uses[1].text == "%subreg.halfreg_0"
                and mi.uses[2].kind == "vreg" and mi.uses[2].vreg in imp_def_vregs
                and mi.uses[3].text == "%subreg.halfreg_1"
            ):
                regseq_lo_defs[mi.defs[0].vreg] = mi.uses[0].clone()
    if regseq_lo_defs:
        folded_rs: set[int] = set()
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode == "AND_i32" and len(mi.uses) >= 4:
                    if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in regseq_lo_defs:
                        v0 = mi.uses[0].vreg
                        mi.opcode = "AND_XHX_i32"
                        mi.uses[0] = regseq_lo_defs[v0].clone()
                        folded_rs.add(v0)
                        changed = True
                    elif mi.uses[2].kind == "vreg" and mi.uses[2].vreg in regseq_lo_defs:
                        v2 = mi.uses[2].vreg
                        mi.opcode = "AND_XHX_i32"
                        old_u0, old_m0 = mi.uses[0], mi.uses[1]
                        old_m2 = mi.uses[3]
                        mi.uses[0] = regseq_lo_defs[v2].clone()
                        mi.uses[1] = old_m2
                        mi.uses[2] = old_u0
                        mi.uses[3] = old_m0
                        folded_rs.add(v2)
                        changed = True
        if folded_rs:
            post_rs_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in folded_rs and post_rs_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    # Fold FNEG_f32 %x into FP ALU/compare users (mod_id 231 = neg), then FABS_f32 (mod_id 7 = abs)
    _FP_MOD_CONSUMERS = frozenset({
        "FADD_f32", "FMUL_f32", "FMUL_RSCALE_f32", "FMA_f32", "FMAX_f32", "FMIN_f32",
        "FCMP_f32", "FCMP_AND_f32", "FCMP_OR_f32",
        "FMUL_RSCALE_f32", "FADD_IMM_f32",
        "FRCP_f32", "DISCARD_f32",
    })
    fneg_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "FNEG_f32"
                and len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None
                and len(mi.uses) == 3 and mi.uses[0].kind == "vreg"
                and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                and mi.uses[2].kind == "imm" and mi.uses[2].imm == 0
            ):
                fneg_defs[mi.defs[0].vreg] = mi.uses[0].clone()
    if fneg_defs:
        folded_fneg: set[int] = set()
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode not in _FP_MOD_CONSUMERS:
                    continue
                max_pair = 6 if mi.opcode == "FMA_f32" else (2 if mi.opcode in ("FADD_IMM_f32", "FRCP_f32") else 4)
                for ui in range(0, min(max_pair, len(mi.uses) - 1), 2):
                    u = mi.uses[ui]
                    mod = mi.uses[ui + 1]
                    if u.kind == "vreg" and u.vreg in fneg_defs and mod.kind in ("imm", "raw"):
                        try:
                            mods = _unpack_mod_wrapper(mod.text)
                        except ValueError:
                            continue
                        if 231 in mods:
                            mods.remove(231)
                        else:
                            mods.append(231)
                        new_imm, new_text = _pack_mod_wrapper(mods)
                        folded_fneg.add(u.vreg)
                        mi.uses[ui] = fneg_defs[u.vreg].clone()
                        mi.uses[ui + 1] = MachineOperand(kind="imm" if new_imm is not None else "raw", imm=new_imm, text=new_text)
                        changed = True
        if folded_fneg:
            rem_cnt = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    m for m in bb.instrs
                    if not (m.opcode == "FNEG_f32" and m.defs and m.defs[0].vreg in folded_fneg and rem_cnt.get(m.defs[0].vreg, 0) == 0)
                ]

    # Fold FABS_f32 %src, 0, 0 into float ALU/compare/log/frexp input modifiers (mod_id 7 = abs)
    _FABS_CONSUMERS = _FP_MOD_CONSUMERS | frozenset({"FLOGD_f32", "FADD_LSCALE_f32", "FRCP_f32", "FRSQ_f32"})
    _FABS_SIGN_INVARIANT = frozenset({"FREXPE_f32"})
    fabs_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "FABS_f32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 3
                and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                and mi.uses[2].kind == "imm" and mi.uses[2].imm == 0
            ):
                fabs_defs[mi.defs[0].vreg] = mi.uses[0].clone()

    if fabs_defs:
        # Mali ValhallPropagateInputModifiers (0x1e95bf0) is all-or-nothing across all
        # uses of a modifier-producing def: only fold FABS_f32 when every use can absorb
        # .abs so the FABS_f32 instruction itself can be eliminated.
        foldable_uses: dict[int, int] = {}
        total_uses: dict[int, int] = {}
        for bb in mf.blocks:
            for mi in bb.instrs:
                for idx, u in enumerate(mi.uses):
                    if u.kind != "vreg" or u.vreg not in fabs_defs:
                        continue
                    total_uses[u.vreg] = total_uses.get(u.vreg, 0) + 1
                    if mi.opcode in _FABS_SIGN_INVARIANT:
                        if idx == 0 and len(mi.uses) >= 2:
                            foldable_uses[u.vreg] = foldable_uses.get(u.vreg, 0) + 1
                    elif mi.opcode in _FABS_CONSUMERS:
                        max_pair = 6 if mi.opcode == "FMA_f32" else (2 if mi.opcode in ("FLOGD_f32", "FADD_IMM_f32", "FRCP_f32", "FRSQ_f32") else 4)
                        if idx < min(max_pair, len(mi.uses) - 1) and idx % 2 == 0 and mi.uses[idx + 1].kind in ("imm", "raw"):
                            try:
                                _unpack_mod_wrapper(mi.uses[idx + 1].text)
                                foldable_uses[u.vreg] = foldable_uses.get(u.vreg, 0) + 1
                            except ValueError:
                                pass
        eligible_fabs = {
            v: src for v, src in fabs_defs.items()
            if total_uses.get(v, 0) > 0 and foldable_uses.get(v, 0) == total_uses[v]
        }
        if eligible_fabs:
            for bb in mf.blocks:
                for mi in bb.instrs:
                    if mi.opcode in _FABS_SIGN_INVARIANT:
                        if len(mi.uses) >= 2 and mi.uses[0].kind == "vreg" and mi.uses[0].vreg in eligible_fabs:
                            mi.uses[0] = eligible_fabs[mi.uses[0].vreg].clone()
                            changed = True
                        continue
                    if mi.opcode not in _FABS_CONSUMERS:
                        continue
                    max_pair = 6 if mi.opcode == "FMA_f32" else (2 if mi.opcode in ("FLOGD_f32", "FADD_IMM_f32", "FRCP_f32", "FRSQ_f32") else 4)
                    for idx in range(0, min(max_pair, len(mi.uses) - 1), 2):
                        u = mi.uses[idx]
                        mod = mi.uses[idx + 1]
                        if u.kind == "vreg" and u.vreg in eligible_fabs and mod.kind in ("imm", "raw"):
                            mods = _unpack_mod_wrapper(mod.text)
                            if 7 not in mods:
                                mods.append(7)
                            new_imm, new_text = _pack_mod_wrapper(mods)
                            mi.uses[idx] = eligible_fabs[u.vreg].clone()
                            mi.uses[idx + 1] = MachineOperand(kind="imm" if new_imm is not None else "raw", imm=new_imm, text=new_text)
                            changed = True
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "FABS_f32" and mi.defs and mi.defs[0].vreg in eligible_fabs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    # Fold single-use F16_TO_F32_XH %src:gp16loregs, 0, 0 into FMUL_f32 -> FMUL_XHX_f32 / FMUL_XXH_f32.
    f16_to_f32_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "F16_TO_F32_XH"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 3
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].vreg is not None
                and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                and mi.uses[2].kind == "imm" and mi.uses[2].imm == 0
            ):
                f16_to_f32_defs[mi.defs[0].vreg] = mi.uses[0]
    if f16_to_f32_defs:
        f16_uses = _vreg_use_counts(mf)
        f16_folded = False
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode == "FMUL_f32" and len(mi.uses) == 5:
                    if (
                        mi.uses[0].kind == "vreg"
                        and mi.uses[0].vreg in f16_to_f32_defs
                        and f16_uses.get(mi.uses[0].vreg, 0) == 1
                        and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                    ):
                        mi.opcode = "FMUL_XHX_f32"
                        mi.uses[0] = f16_to_f32_defs[mi.uses[0].vreg].clone()
                        f16_folded = True
                        changed = True
                    elif (
                        mi.uses[2].kind == "vreg"
                        and mi.uses[2].vreg in f16_to_f32_defs
                        and f16_uses.get(mi.uses[2].vreg, 0) == 1
                        and mi.uses[3].kind == "imm" and mi.uses[3].imm == 0
                    ):
                        mi.opcode = "FMUL_XXH_f32"
                        mi.uses[2] = f16_to_f32_defs[mi.uses[2].vreg].clone()
                        f16_folded = True
                        changed = True
        if f16_folded:
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "F16_TO_F32_XH" and mi.defs and mi.defs[0].vreg in f16_to_f32_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

        # Fold AND_i32(REG_SEQUENCE(lo:gp16regs, halfreg_0, IMPLICIT_DEF, halfreg_1), rhs) -> AND_XHX_i32
    imp_defs: set[int] = {
        mi.defs[0].vreg
        for bb in mf.blocks
        for mi in bb.instrs
        if mi.opcode == "IMPLICIT_DEF" and len(mi.defs) == 1 and mi.defs[0].vreg is not None
    }
    regseq_lo16: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].kind == "vreg"
                and mi.uses[0].reg_class == "gp16regs"
                and mi.uses[1].text == "%subreg.halfreg_0"
                and mi.uses[2].kind == "vreg"
                and mi.uses[2].vreg in imp_defs
                and mi.uses[3].text == "%subreg.halfreg_1"
            ):
                regseq_lo16[mi.defs[0].vreg] = mi.uses[0]
    if regseq_lo16:
        rs_uses = _vreg_use_counts(mf)
        rs_folded = False
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode in ("AND_i32", "LSHIFT_i32")
                    and len(mi.uses) == 5
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg in regseq_lo16
                    and rs_uses.get(mi.uses[0].vreg, 0) == 1
                    and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                ):
                    mi.opcode = "AND_XHX_i32" if mi.opcode == "AND_i32" else "LSHIFT_XHX_i32"
                    mi.uses[0] = regseq_lo16[mi.uses[0].vreg].clone()
                    rs_folded = True
                    changed = True
        if rs_folded:
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in regseq_lo16 and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    # Fold single-use RSHIFT_i32 %x, 0, %c16 (shift right by 16) -> high halfreg input modifier
    imm16_vregs: set[int] = {
        mi.defs[0].vreg
        for bb in mf.blocks
        for mi in bb.instrs
        if (
            mi.opcode == "MOV_IMM_i32"
            and len(mi.defs) == 1 and mi.defs[0].vreg is not None
            and len(mi.uses) >= 1 and mi.uses[0].kind == "imm" and mi.uses[0].imm == 16
        )
    }
    rsh16_users: dict[int, list[tuple[MachineInstr, int]]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for ui, u in enumerate(mi.uses):
                if u.kind == "vreg" and u.vreg is not None:
                    rsh16_users.setdefault(u.vreg, []).append((mi, ui))
    def _all_rsh16_uses_foldable(vreg: int) -> bool:
        us = rsh16_users.get(vreg, [])
        if not us:
            return False
        for umi, ui in us:
            u = umi.uses[ui]
            if umi.opcode == "IMUL_HHH_v2u16" and ui in (0, 2) and u.subreg == "halfreg_0":
                continue
            if umi.opcode == "IMUL_u32" and ui == 0 and not u.subreg:
                continue
            return False
        return True
    rsh16_hi: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "RSHIFT_i32"
                and len(mi.defs) == 1 and mi.defs[0].vreg is not None
                and _all_rsh16_uses_foldable(mi.defs[0].vreg)
                and len(mi.uses) == 5
                and mi.uses[0].kind == "vreg" and mi.uses[0].vreg is not None
                and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                and mi.uses[3].kind == "imm" and mi.uses[3].imm == 0
                and mi.uses[4].kind == "imm" and mi.uses[4].imm == 0
                and (
                    (mi.uses[2].kind == "imm" and mi.uses[2].imm == 16)
                    or (mi.uses[2].kind == "vreg" and mi.uses[2].vreg in imm16_vregs)
                )
            ):
                src_op = mi.uses[0]
                if not src_op.subreg:
                    hi_op = src_op.clone()
                    hi_op.subreg = "halfreg_1"
                    rsh16_hi[mi.defs[0].vreg] = hi_op
                elif src_op.subreg.startswith("subreg_") and src_op.subreg[7:].isdigit():
                    s_idx = int(src_op.subreg[7:])
                    hi_op = src_op.clone()
                    hi_op.subreg = f"halfreg_{2 * s_idx + 1}"
                    rsh16_hi[mi.defs[0].vreg] = hi_op
    if rsh16_hi:
        rsh16_folded = False
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode == "IMUL_HHH_v2u16" and len(mi.uses) >= 4:
                    for ui in (0, 2):
                        u = mi.uses[ui]
                        if u.kind == "vreg" and u.vreg in rsh16_hi and u.subreg == "halfreg_0":
                            mi.uses[ui] = rsh16_hi[u.vreg].clone()
                            rsh16_folded = True
                            changed = True
                elif mi.opcode == "IMUL_u32" and len(mi.uses) >= 4:
                    u = mi.uses[0]
                    if u.kind == "vreg" and u.vreg in rsh16_hi and not u.subreg:
                        mi.opcode = "IMUL_XHX_u32"
                        mi.uses[0] = rsh16_hi[u.vreg].clone()
                        if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in u16_defs:
                            mi.opcode = "IMUL_XHH_u32"
                            mi.uses[2] = u16_defs[mi.uses[2].vreg].clone()
                        rsh16_folded = True
                        changed = True
        if rsh16_folded:
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (
                        (mi.opcode == "RSHIFT_i32" and mi.defs and mi.defs[0].vreg in rsh16_hi and post_uses.get(mi.defs[0].vreg, 0) == 0)
                        or (mi.opcode == "U16_TO_U32_XH" and mi.defs and mi.defs[0].vreg in u16_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                    )
                ]

    # Fold single-use U8_TO_U32_XH + U32_TO_F32 -> U8_TO_F32_XH
    u8_uses = _vreg_use_counts(mf)
    u8_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "U8_TO_U32_XH"
                and len(mi.defs) == 1 and mi.defs[0].vreg is not None
                and u8_uses.get(mi.defs[0].vreg, 0) == 1
                and len(mi.uses) >= 1
            ):
                u8_defs[mi.defs[0].vreg] = mi.uses[0].clone()
    if u8_defs:
        u8_folded = False
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode == "U32_TO_F32"
                    and len(mi.uses) == 3
                    and mi.uses[0].kind == "vreg" and mi.uses[0].vreg in u8_defs
                    and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                ):
                    mi.opcode = "U8_TO_F32_XH"
                    mi.uses[0] = u8_defs[mi.uses[0].vreg].clone()
                    u8_folded = True
                    changed = True
        if u8_folded:
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "U8_TO_U32_XH" and mi.defs and mi.defs[0].vreg in u8_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    return format_mir(mf), changed


def run_valhall_peephole_optimizer(mir_text: str) -> tuple[str, bool]:
    """`ValhallPeepholeOptimizer` (`0x1f201f0`): fuse single-use ICMP/FCMP into CSEL_v2u16."""
    mf = parse_mir(mir_text)
    changed = False
    uses = _vreg_use_counts(mf)

    cmp_defs: dict[int, MachineInstr] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode in ("ICMP_u32", "ICMP_s32", "FCMP_f32")
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 5
                and mi.uses[1].kind == "imm" and mi.uses[1].imm == 0
                and mi.uses[3].kind == "imm" and mi.uses[3].imm == 0
                and mi.uses[4].kind == "imm"
                and mi.uses[4].imm is not None
                and (mi.uses[4].imm & 0x06F80003) == 0x06F80002
            ):
                cmp_defs[mi.defs[0].vreg] = mi

    if cmp_defs:
        to_remove: set[int] = set()
        _CMP_TO_CSEL = {
            "ICMP_u32": "CSEL_u32",
            "ICMP_s32": "CSEL_s32",
            "FCMP_f32": "CSEL_f32",
        }
        _CMP_TO_CSEL_HALF = {
            "ICMP_u32": "CSEL_HXXHH_u32",
            "ICMP_s32": "CSEL_HXXHH_s32",
            "FCMP_f32": "CSEL_HXXHH_f32",
        }
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode in ("CSEL_v2u16", "CSEL_HHHHH_v2u16", "CSEL_u32", "CSEL_s32")
                    and len(mi.uses) == 9
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg in cmp_defs
                    and mi.uses[2].kind == "imm"
                    and mi.uses[2].imm == 0
                    and mi.uses[8].kind == "imm"
                    and mi.uses[8].imm in (235521, 94209)
                ):
                    cmp_v = mi.uses[0].vreg
                    cmp_mi = cmp_defs[cmp_v]
                    new_cc = cmp_mi.uses[4].imm - 0x06F80001
                    if mi.opcode == "CSEL_HHHHH_v2u16":
                        mi.opcode = _CMP_TO_CSEL_HALF[cmp_mi.opcode]
                    else:
                        mi.opcode = _CMP_TO_CSEL[cmp_mi.opcode]
                    mi.uses[0] = cmp_mi.uses[0].clone()
                    mi.uses[1] = cmp_mi.uses[1].clone()
                    mi.uses[2] = cmp_mi.uses[2].clone()
                    mi.uses[3] = cmp_mi.uses[3].clone()
                    if mi.uses[8].imm == 94209:
                        # Inverted condition (eq 0): swap true/false select arms
                        mi.uses[4], mi.uses[5], mi.uses[6], mi.uses[7] = (
                            mi.uses[6], mi.uses[7], mi.uses[4], mi.uses[5]
                        )
                    mi.uses[8] = MachineOperand("imm", imm=new_cc, text=str(new_cc))
                    to_remove.add(cmp_v)
                    changed = True
        if to_remove:
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.defs and mi.defs[0].vreg in to_remove and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    return format_mir(mf), changed


# Valhall FAU inline small constants (32-bit and 64-bit) encodable directly in instruction slots
# Derived from Valhall 31-entry FAU small-constant hardware table (`0x3032fe0` in libGLES_mali.so)
# via zero-extended byte/half lanes (.b0-.b3, .h0-.h1) and 32-bit float constants.
# Exact 31-entry Valhall 32-bit FAU small-constant table dumped from libGLES_mali.so @ 0x3032fe0.
_VALHALL_FAU_TABLE_32 = (
    0x00000000, 0x01000000, 0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C,
    0x13121110, 0x17161514, 0x1B1A1918, 0x1F1E1D1C, 0x2E660000, 0x34000000,
    0x38000000, 0x3C000000, 0x3DCCCCCD, 0x3EA2F983, 0x3F317218, 0x3F800000,
    0x40000000, 0x40490FDB, 0x42480000, 0x44000000, 0x477FFF00, 0x48000000,
    0x5C005BF8, 0x70605030, 0x7FFFFFFF, 0x80002000, 0xC0B0A090, 0xFAFCFDFE,
    0xFFFFFFFF,
)
# Direct 32-bit FAU float table entries (and their .neg negations) for instructions without
# fp16 widening (.h0/.h1) source modifiers (e.g. FMUL_RSCALE_f32).
_VALHALL_DIRECT_FAU_F32 = frozenset({
    c for v in (
        0x00000000, 0x2E660000, 0x34000000, 0x38000000, 0x3C000000,
        0x3DCCCCCD, 0x3EA2F983, 0x3F317218, 0x3F800000, 0x40000000,
        0x40490FDB, 0x42480000, 0x44000000, 0x477FFF00, 0x48000000,
    ) for c in (v, (v ^ 0x80000000) & 0xFFFFFFFF)
})
# Zero-extended v2u8 -> v2u16 byte pairs ((b_hi << 16) | b_lo) extractable from a single
# 32-bit FAU constant (e.g. 0x00800000 from 0x3F800000 bytes (0x00, 0x80)) via AND_v2i16.
_VALHALL_SMALL_CONST_V2I16_BYTEPAIRS = frozenset({
    (((v >> (8 * hi)) & 0xFF) << 16) | ((v >> (8 * lo)) & 0xFF)
    for v in _VALHALL_FAU_TABLE_32
    for lo in range(4)
    for hi in range(4)
})
_VALHALL_FAU_UNSIGNED_BYTES = frozenset({
    (v >> sh) & 0xFF for v in _VALHALL_FAU_TABLE_32 for sh in (0, 8, 16, 24)
})

_VALHALL_SMALL_CONST_32 = frozenset({
    *_VALHALL_FAU_UNSIGNED_BYTES,
    256,
    16448, 32768, 65535,
    0x3F800000,  # 1.0f
    0x40000000,  # 2.0f
    0x40800000,  # 4.0f
    0x41000000,  # 8.0f
    0xBF800000,  # -1.0f
    0xC0000000,  # -2.0f
    0xC0800000,  # -4.0f
    0xC1000000,  # -8.0f
    0x3F000000,  # 0.5f
    0xBF000000,  # -0.5f
    0x3E800000,  # 0.25f
    0xBE800000,  # -0.25f
    0x2E660000, 0x34000000, 0x38000000, 0x3C000000,  # 0xff18..0xff1b
    0x3DCCCCCD, 0x3EA2F983, 0x3F317218, 0x40490FDB,  # 0.1f, 1/pi, ln(2), pi (0xff11..0xff14)
    0xBDCCCCCD,  # -0.1f (negated 0xff11 in Valhall FAU small-constant table 0x540610)
    0x42480000, 0x44000000, 0x477FFF00, 0x48000000,  # 50.0f, 512.0f, 65535.0f, 131072.0f (0xff1f, 0xff1d, 0xff16, 0xff1e)
    0x437F0000,  # 255.0f
    0x43800000,  # 256.0f
    0xFFFFFFFF,  # -1
})
# Sign-extended negative byte lanes from kFAFCFDFE (-2,-3,-4,-6) and k255f256f (-8),
# which SmallConstantEncoder::addAltOpcode folds into IADD_s32 instead of IADD_u32.
_VALHALL_SMALL_CONST_S32_SIGNED = frozenset({
    0xFFFFFFFE,  # -2
    0xFFFFFFFD,  # -3
    0xFFFFFFFC,  # -4
    0xFFFFFFFA,  # -6
    0xFFFFFFF8,  # -8
})

_SMALL_CONST_FOLDABLE_OPS = frozenset({
    "IADD_u32", "IADD_s32", "ISUB_u32", "ISUB_s32", "IMUL_u32", "IMUL_s32", "IMUL_XHX_u32",
    "AND_i32", "OR_i32", "XOR_i32", "AND_i64",
    "LSHIFT_AND_i32", "LSHIFT_OR_i32", "RSHIFT_AND_i32", "RSHIFT_OR_i32",
    "FADD_f32", "FMUL_f32", "FMUL_RSCALE_f32", "FMA_f32", "FMAX_f32", "FMIN_f32",
    "FADD_LSCALE_f32", "LSHIFT_i32", "LSHIFT_XHX_i32", "RSHIFT_i32", "ARSHIFT_i32",
    "FCMP_f32", "FCMP_AND_f32", "FCMP_OR_f32",
    "ICMP_s32", "ICMP_u32", "ICMP_AND_s32", "ICMP_AND_u32", "ICMP_OR_s32", "ICMP_OR_u32", "ICMP_OR_HHHH_v2u16", "ICMP_AND_HHHH_v2u16",
    "DISCARD_f32", "ATEST_XXHX",
    "LEA_ATTR", "LEA_ATTR_IMM", "CSEL_f32", "CSEL_u32", "CSEL_s32", "CSEL_v2u16", "CSEL_HXXHH_u32", "CSEL_HXXHH_s32", "CSEL_HXXHH_f32",
    "LD_PKA_i8", "LD_PKA_i16", "LD_PKA_i32", "LD_PKA_i64", "LD_PKA_i96", "LD_PKA_i128",
    "IADD_XHX_u32", "ICMP_HHH_v4u8", "CLPER_NO_SE",
})


def _mali_pre_regalloc_only(mf: MachineFunction) -> bool:
    """`MaliPreRegAlloc` (`0x2425020`): sink single-use entry-block REG_SEQUENCE into dominated target."""
    changed = False
    if len(mf.blocks) > 1:
        b0 = mf.blocks[0]
        def_in_b0 = {mi.defs[0].vreg: mi for mi in b0.instrs if mi.defs and mi.defs[0].vreg is not None}
        use_bbs: dict[int, set[int]] = {}
        for bb in mf.blocks:
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        use_bbs.setdefault(u.vreg, set()).add(bb.mbb_id)
        bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
        sunk_vregs: set[int] = set()
        for mi in list(b0.instrs):
            if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg is not None:
                v = mi.defs[0].vreg
                ub = use_bbs.get(v, set())
                if len(ub) == 1:
                    tgt_id = next(iter(ub))
                    if tgt_id != b0.mbb_id:
                        tgt_bb = bb_by_id[tgt_id]
                        if tgt_bb.predecessors == [f"%bb.{b0.mbb_id}"]:
                            to_sink: list[MachineInstr] = []
                            for u in mi.uses:
                                if u.kind == "vreg" and u.vreg in def_in_b0:
                                    src_mi = def_in_b0[u.vreg]
                                    if src_mi.opcode == "MOV_IMM_i32" and use_bbs.get(u.vreg) == {b0.mbb_id}:
                                        cnt = sum(1 for m in b0.instrs for uu in m.uses if uu.kind == "vreg" and uu.vreg == u.vreg)
                                        if cnt == 1:
                                            to_sink.append(src_mi)
                                            sunk_vregs.add(u.vreg)
                            to_sink.append(mi)
                            sunk_vregs.add(v)
                            for s_mi in reversed(to_sink):
                                tgt_bb.instrs.insert(0, s_mi)
                            changed = True
        if sunk_vregs:
            b0.instrs = [mi for mi in b0.instrs if not (mi.defs and mi.defs[0].vreg in sunk_vregs)]
    return changed


def _mali_pre_regalloc(mf: MachineFunction) -> bool:
    """Legacy bundled `MaliPreRegAlloc` + `ValhallUpdateMode` + `DeadMachineInstructionElim`."""
    c1 = _dead_machine_instruction_elim(mf)
    c2 = _mali_pre_regalloc_only(mf)
    c3 = _valhall_update_mode(mf)
    return c1 or c2 or c3


def run_mali_pre_regalloc(mir_text: str) -> tuple[str, bool]:
    """`MaliPreRegAlloc` (`0x2425020`) standalone pass entrypoint."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = _mali_pre_regalloc_only(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_valhall_update_mode(mir_text: str) -> tuple[str, bool]:
    """`ValhallUpdateMode` (`0x1fc6310`) standalone pass entrypoint."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = _valhall_update_mode(mf)
    out = format_mir(mf) if changed else mir_text
    _record_next_vreg(out, mf.next_vreg)
    return out, changed


def run_valhall_process_implicit_defs(mir_text: str) -> tuple[str, bool]:
    """`ValhallProcessImplicitDefs` (`0x1f396f0`) standalone pass entrypoint."""
    return mir_text, False


_VARYING_HIGH_PRESSURE_BITS = 0.8 * 32.0 * 32.0  # valhall-varying-high-pressure-factor (0.8f) * 32 regs * 32 bits


def _vreg_class_bits(regclass: str | None) -> int:
    """Return bit-width of a Valhall virtual register class (matches TargetRegisterInfo::getRegSizeInBits)."""
    if not regclass:
        return 32
    if "128" in regclass:
        return 128
    if "96" in regclass:
        return 96
    if "64" in regclass:
        return 64
    if "16" in regclass:
        return 16
    return 32


def _get_total_bits_from_tex_users(
    vreg: int,
    uses_by_vreg: dict[int, list[MachineInstr]],
    visited: set[int] | None = None,
) -> int:
    """Lift of `ValhallUpdateMode::getTotalBitsFromTexUsers` (`0x1fc8a70`).

    Sums destination bit-widths of TEX_* users reachable from `vreg` directly or via REG_SEQUENCE.
    """
    if visited is None:
        visited = set()
    if vreg in visited:
        return 0
    visited.add(vreg)
    total = 0
    seen_mi: set[int] = set()
    for mi in uses_by_vreg.get(vreg, ()):
        if id(mi) in seen_mi:
            continue
        seen_mi.add(id(mi))
        if not mi.defs:
            continue
        if mi.opcode == "REG_SEQUENCE" and mi.defs[0].vreg is not None:
            total += _get_total_bits_from_tex_users(mi.defs[0].vreg, uses_by_vreg, visited)
        elif mi.opcode.startswith(("TEX_SINGLE", "TEX_DUAL")):
            total += _vreg_class_bits(mi.defs[0].reg_class)
    return total


def _is_varying_barrier_op(opcode: str) -> bool:
    """Return True for barrier ops that partition varying barrier epochs in `ValhallUpdateMode` (`0x1fc6310`).

    Matches 0x1fc64ec..0x1fc6530: direct opcodes 0xfa/0xfb (PSEUDO_ATEST) and base opcodes
    0x8 (ATEST), 0x28 (DISCARD), and 0x107 (ZS_EMIT). BLEND_* is not a barrier epoch.
    """
    return (
        opcode.startswith("ATEST")
        or opcode.startswith("PSEUDO_ATEST")
        or opcode.startswith("DISCARD")
        or opcode.startswith("ZS_EMIT")
    )


def _valhall_update_mode(mf: MachineFunction) -> bool:
    """Lift of unhooked `ValhallUpdateMode::runOnMachineFunction` (`0x1fc6310`).

    Groups and schedules varying loads per MBB in RPO order, tracking outgoing varying
    position across CFG edges (`getCommonPredsVaryingPosition` `0x1fc7f80`). Computes
    per-varying barrier epochs (via backward DFS from ATEST/BLEND/DISCARD/ZS_EMIT) and
    register pressure (`0.8 * 32 * 32` bits via `getTotalBitsFromTexUsers` `0x1fc8a70`),
    then stable-sorts varyings using the `formBaryCoordEquivalenceGroups` (`0x1fc8c00`)
    comparator.
    """
    if not mf.blocks:
        return False
    changed = False

    uses_by_vreg: dict[int, list[MachineInstr]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None:
                    uses_by_vreg.setdefault(u.vreg, []).append(mi)

    bb_by_id = {bb.mbb_id: bb for bb in mf.blocks}
    succ_map: dict[int, list[int]] = {}
    for bb in mf.blocks:
        succs: list[int] = []
        for s in bb.successors:
            m = re.search(r"%bb\.(\d+)", s)
            if m:
                sid = int(m.group(1))
                if sid in bb_by_id and sid not in succs:
                    succs.append(sid)
        succ_map[bb.mbb_id] = succs

    visited_rpo: set[int] = set()
    postorder: list[int] = []

    def _dfs(bid: int) -> None:
        visited_rpo.add(bid)
        for sid in succ_map.get(bid, ()):
            if sid not in visited_rpo:
                _dfs(sid)
        postorder.append(bid)

    for bb in mf.blocks:
        if bb.mbb_id not in visited_rpo:
            _dfs(bb.mbb_id)
    rpo_blocks = [bb_by_id[bid] for bid in reversed(postorder)]

    out_pos: dict[int, bool] = {}

    for bb in rpo_blocks:
        pred_ids: list[int] = []
        for p in bb.predecessors:
            m = re.search(r"%bb\.(\d+)", p)
            if m:
                pid = int(m.group(1))
                if pid != bb.mbb_id:
                    pred_ids.append(pid)
        pred_pos_valid = bool(pred_ids) and all(out_pos.get(pid, False) for pid in pred_ids)

        if any(mi.opcode == "VARYING_MODE_UPDATE" for mi in bb.instrs):
            pred_pos_valid = True

        # Build same-BB vreg -> def MI map for barrier-epoch backward DFS.
        local_def: dict[int, MachineInstr] = {}
        for mi in bb.instrs:
            for d in mi.defs:
                if d.kind == "vreg" and d.vreg is not None:
                    local_def[d.vreg] = mi

        # Scan BB: collect varyings and tag barrier epochs via backward DFS from barriers.
        ld_var_indices: list[int] = []
        # Each entry: [mi, op_type (1=imm_w, 2=special), epoch (-1 initially)]
        varyings: list[list] = []
        varying_by_mi: dict[int, list] = {}
        visited_barrier_deps: set[int] = set()
        cur_epoch = 0

        for idx, mi in enumerate(bb.instrs):
            if _is_varying_barrier_op(mi.opcode):
                worklist = [mi]
                while worklist:
                    cur = worklist.pop()
                    if id(cur) in visited_barrier_deps:
                        continue
                    visited_barrier_deps.add(id(cur))
                    for u in cur.uses:
                        if u.kind == "vreg" and u.vreg is not None and u.vreg in local_def:
                            def_mi = local_def[u.vreg]
                            if def_mi.opcode in ("PHI", "IMPLICIT_DEF"):
                                continue
                            if id(def_mi) in visited_barrier_deps:
                                continue
                            if id(def_mi) in varying_by_mi:
                                varying_by_mi[id(def_mi)][2] = cur_epoch
                                visited_barrier_deps.add(id(def_mi))
                            else:
                                worklist.append(def_mi)
                cur_epoch += 1
            elif mi.opcode.startswith("LD_VAR_IMM_W_") or mi.opcode.startswith("LD_VAR_SPECIAL_W_"):
                if mi.opcode.startswith("LD_VAR_SPECIAL_W_") and mi.uses and mi.uses[-1].kind == "imm" and 0x70 in _unpack_mod_wrapper(mi.uses[-1].text):
                    continue
                op_type = 2 if mi.opcode.startswith("LD_VAR_SPECIAL_W_") else 1
                entry = [mi, op_type, -1]
                ld_var_indices.append(idx)
                varyings.append(entry)
                varying_by_mi[id(mi)] = entry

        if not ld_var_indices or (not pred_pos_valid and not any(e[1] == 1 for e in varyings)):
            out_pos[bb.mbb_id] = False if ld_var_indices else pred_pos_valid
            continue

        for entry in varyings:
            if entry[2] == -1:
                entry[2] = cur_epoch

        for idx in ld_var_indices:
            mi = bb.instrs[idx]
            if not any(u.kind == "physreg" and u.text == "$hiddenreg" for u in mi.uses):
                if mi.opcode.startswith("LD_VAR_SPECIAL_W_"):
                    mi.uses.append(
                        MachineOperand(kind="physreg", text="$hiddenreg", is_implicit_def=True, is_dead=True)
                    )
                else:
                    mi.uses.append(MachineOperand(kind="physreg", text="$hiddenreg", is_implicit=True))
                changed = True

        first_ld = ld_var_indices[0]
        all_ld = [e[0] for e in varyings]
        epochs = {e[2] for e in varyings}
        has_multiple_epochs = len(epochs) > 1
        has_special = any(e[1] == 2 for e in varyings)

        high_reg_pressure = False
        if not has_multiple_epochs and has_special:
            total_bits = 0
            for mi, op_type, _ in varyings:
                if op_type == 1 and mi.defs:
                    total_bits += _vreg_class_bits(mi.defs[0].reg_class)
                    if mi.defs[0].vreg is not None:
                        total_bits += _get_total_bits_from_tex_users(mi.defs[0].vreg, uses_by_vreg)
            high_reg_pressure = total_bits >= _VARYING_HIGH_PRESSURE_BITS

        def _sort_key(entry: list) -> tuple[int, int]:
            _mi, op_type, ep = entry
            if not pred_pos_valid and (high_reg_pressure or (ep == 0 and has_multiple_epochs)):
                return (ep, -op_type)
            return (ep, op_type)

        varyings.sort(key=_sort_key)

        for idx in reversed(ld_var_indices):
            bb.instrs.pop(idx)

        ld_used_vregs = {
            u.vreg for m in all_ld for u in m.uses
            if u.kind == "vreg" and u.vreg is not None
        }
        h123_idx = next(
            (i for i, m in enumerate(bb.instrs) if m.opcode == "COPY" and m.uses and m.uses[0].kind == "physreg" and m.uses[0].text == "$h123"),
            None,
        )
        h123_vreg = bb.instrs[h123_idx].defs[0].vreg if (h123_idx is not None and bb.instrs[h123_idx].defs) else None
        if bb.mbb_id == 0 and h123_idx is not None and (not ld_used_vregs or ld_used_vregs == {h123_vreg}):
            if h123_idx > 0:
                h123_mi = bb.instrs.pop(h123_idx)
                bb.instrs.insert(0, h123_mi)
            insert_pos = 1
        else:
            min_pos = 0
            for i, m in enumerate(bb.instrs):
                if any(d.kind == "vreg" and d.vreg in ld_used_vregs for d in m.defs):
                    min_pos = i + 1
            insert_pos = min(first_ld, len(bb.instrs))
            if min_pos <= insert_pos:
                while min_pos < len(bb.instrs) and bb.instrs[min_pos].opcode == "PHI":
                    min_pos += 1
                insert_pos = min_pos

        ins_seq: list[MachineInstr] = []
        mode_valid = pred_pos_valid
        for mi, op_type, _ep in varyings:
            if op_type == 1:
                if not mode_valid and (insert_pos == 0 or ins_seq or bb.instrs[insert_pos - 1].opcode != "VARYING_MODE_UPDATE"):
                    ins_seq.append(
                        MachineInstr(
                            opcode="VARYING_MODE_UPDATE",
                            defs=[],
                            uses=[MachineOperand(kind="physreg", text="$hiddenreg", is_implicit_def=True)],
                        )
                    )
                mode_valid = True
                ins_seq.append(mi)
            else:
                mode_valid = False
                ins_seq.append(mi)

        out_pos[bb.mbb_id] = mode_valid

        for offset, h_mi in enumerate(ins_seq):
            bb.instrs.insert(insert_pos + offset, h_mi)
        last_ld = insert_pos + len(ins_seq) - 1
        changed = True
        for i in range(insert_pos):
            mi = bb.instrs[i]
            if mi.opcode == "COPY" and mi.uses and mi.uses[0].kind == "physreg" and mi.uses[0].text == "$h120":
                copy_mi = bb.instrs.pop(i)
                bb.instrs.insert(last_ld, copy_mi)
                changed = True
                break
    return changed

def run_valhall_small_constant_propagation(mir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    """`ValhallSmallConstantPropagation` (`0x1f42230`): fold Valhall inline constants into ALU operands."""
    mf = parse_mir(mir_text)
    _restore_next_vreg(mir_text, mf)
    changed = _mali_pre_regalloc(mf) if bundled else False

    const32: dict[int, int] = {}
    const64: dict[int, int] = {}
    keep_alive_consts: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16")
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
            ):
                const32[mi.defs[0].vreg] = mi.uses[0].imm
            elif (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].vreg in const32
                and mi.uses[2].vreg in const32
                and mi.uses[1].text == "%subreg.subreg_0"
                and mi.uses[3].text == "%subreg.subreg_1"
            ):
                lo = const32[mi.uses[0].vreg] & 0xFFFFFFFF
                hi = const32[mi.uses[2].vreg] & 0xFFFFFFFF
                const64[mi.defs[0].vreg] = lo | (hi << 32)

    unfoldable_uses: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("STORE_i32", "STORE_i64", "STORE_i128", "STORE_i16", "STORE_i8", "ST_CVT_CO_i32", "ST_CVT_CO_i16", "ST_CVT_CO_f32", "REG_SEQUENCE", "PHI"):
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in const32:
                        unfoldable_uses.add(u.vreg)

    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode not in _SMALL_CONST_FOLDABLE_OPS:
                continue
            if mi.opcode == "ICMP_HHH_v4u8" and len(mi.uses) == 5:
                for idx in (0, 2):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        c16 = const32[mi.uses[idx].vreg] & 0xFFFF
                        if c16 in _VALHALL_SMALL_CONST_32:
                            mi.uses[idx] = MachineOperand(kind="imm", imm=c16, text=str(c16))
                            changed = True
                continue
            if mi.opcode == "AND_i64" and len(mi.uses) == 5:
                # Commute `AND_i64 %reg, 0, %const64, 0, 0` -> `AND_i64 <imm>, 0, %reg, 0, 0`
                if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in const64:
                    cval = const64[mi.uses[2].vreg]
                    if cval in _VALHALL_SMALL_CONST_32:
                        reg_op = mi.uses[0].clone()
                        mi.uses[0] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        mi.uses[2] = reg_op
                        changed = True
                continue
            if mi.opcode in ("LSHIFT_AND_i32", "LSHIFT_OR_i32") and len(mi.uses) == 7:
                # Valhall hardware allows at most 1 distinct non-zero FAU small constant per instruction.
                used_fau_c = None
                for idx in (0, 2, 4):
                    if mi.uses[idx].kind == "imm" and mi.uses[idx].imm not in (None, 0):
                        used_fau_c = mi.uses[idx].imm
                        break
                for idx in (2, 4):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        cval = const32[mi.uses[idx].vreg]
                        if cval in _VALHALL_SMALL_CONST_32 and (cval == 0 or used_fau_c is None or used_fau_c == cval):
                            mi.uses[idx] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            if cval != 0:
                                used_fau_c = cval
                            changed = True
                continue
            if mi.opcode == "FADD_LSCALE_f32" and len(mi.uses) >= 4:
                if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in const32:
                    cval = const32[mi.uses[0].vreg]
                    if cval in _VALHALL_SMALL_CONST_32:
                        mi.uses[0] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                continue
            if mi.opcode == "FMUL_RSCALE_f32" and len(mi.uses) >= 4:
                # FMUL_RSCALE_f32 has .neg but no fp16 widening (.h0/.h1) source modifiers,
                # so only direct 32-bit FAU float table entries (and their negations) fold.
                if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in const32:
                    cval = const32[mi.uses[2].vreg]
                    if cval in _VALHALL_DIRECT_FAU_F32:
                        mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                continue
            if mi.opcode == "FMA_f32" and len(mi.uses) == 7:
                for idx in (2, 4):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        cval = const32[mi.uses[idx].vreg]
                        # If operand has .neg (231), fold negation into the FP constant's sign bit
                        fold_val = cval
                        cleared_neg = False
                        try:
                            op_mods = _unpack_mod_wrapper(mi.uses[idx + 1].text)
                        except ValueError:
                            op_mods = []
                        if 231 in op_mods:
                            neg_val = (cval ^ 0x80000000) & 0xFFFFFFFF
                            if neg_val in _VALHALL_SMALL_CONST_32:
                                fold_val = neg_val
                                op_mods.remove(231)
                                cleared_neg = True
                        if fold_val in _VALHALL_SMALL_CONST_32 or (cval == 0xC0490FDB and not cleared_neg):
                            mi.uses[idx] = MachineOperand(kind="imm", imm=fold_val, text=str(fold_val))
                            if cleared_neg:
                                m_imm, m_txt = _pack_mod_wrapper(op_mods)
                                mi.uses[idx + 1] = MachineOperand(kind="imm" if m_imm is not None else "raw", imm=m_imm, text=m_txt)
                            changed = True
                continue
            if mi.opcode.startswith("LD_PKA_") and len(mi.uses) >= 4:
                if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in const32 and const32[mi.uses[0].vreg] == 0:
                    mi.uses[0] = MachineOperand(kind="imm", imm=0, text="0")
                    changed = True
                continue
            if mi.opcode in ("CSEL_f32", "CSEL_u32", "CSEL_s32", "CSEL_v2u16", "CSEL_HXXHH_f32", "CSEL_HXXHH_u32", "CSEL_HXXHH_s32") and len(mi.uses) == 9:
                if mi.opcode == "CSEL_f32":
                    # CSEL_f32 has no fp16 widening (.h0/.h1) or .neg source modifiers,
                    # so only direct 32-bit FAU table entries (0x3032fe0) can be folded.
                    _csel_consts = {
                        0, 0xFFFFFFFF, 0x3F800000, 0x40000000,
                        0x2E660000, 0x34000000, 0x38000000, 0x3C000000,
                        0x3DCCCCCD, 0x3EA2F983, 0x3F317218, 0x40490FDB,
                        0x42480000, 0x44000000, 0x477FFF00, 0x48000000,
                    }
                else:
                    # Integer CSEL_u32 / CSEL_s32: src1 (idx=2) only takes 0; true/false (idx=4,6) take 32-bit FAU small constants.
                    _csel_consts = {0, 0xFFFFFFFF, 0x3F800000, 0x40000000, *range(1, 33)}
                # Valhall hardware allows at most 1 distinct non-zero FAU constant per CSEL (0 is hardware zero)
                used_fau_const = None
                for idx in (0, 2, 4, 6):
                    if mi.uses[idx].kind == "imm" and mi.uses[idx].imm not in (None, 0):
                        used_fau_const = mi.uses[idx].imm
                        break
                replaced_vregs_in_csel: dict[int, int] = {}
                for idx in (2, 4, 6):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        v = mi.uses[idx].vreg
                        cval = const32[v]
                        if mi.opcode != "CSEL_f32" and idx == 2 and cval != 0:
                            continue
                        if mi.opcode != "CSEL_f32" and idx in (4, 6) and (
                            (mi.uses[0].kind == "vreg" and mi.uses[0].vreg == v)
                            or (mi.uses[2].kind == "vreg" and mi.uses[2].vreg == v)
                        ):
                            continue
                        if cval in _csel_consts and (cval == 0 or used_fau_const is None or used_fau_const == cval) and not (mi.opcode in ("CSEL_u32", "CSEL_s32") and 1 <= cval <= 32 and v in unfoldable_uses):
                            mi.uses[idx] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            replaced_vregs_in_csel[v] = replaced_vregs_in_csel.get(v, 0) + 1
                            if cval != 0:
                                used_fau_const = cval
                            changed = True
                for v, cnt in replaced_vregs_in_csel.items():
                    if cnt >= 2 and const32.get(v) == 0:
                        keep_alive_consts.add(v)
                continue
            if len(mi.uses) >= 4:
                # Standard binary op: fold LHS (uses[0]) for non-commutative ops (ICMP, ISUB, FCMP) and RHS (uses[2])
                if (
                    mi.opcode in ("ICMP_s32", "ICMP_u32", "ISUB_u32", "ISUB_s32", "FCMP_f32", "DISCARD_f32")
                    and mi.uses[0].kind == "vreg"
                    and mi.uses[0].vreg in const32
                ):
                    cval0 = const32[mi.uses[0].vreg]
                    if cval0 in _VALHALL_SMALL_CONST_32:
                        mi.uses[0] = MachineOperand(kind="imm", imm=cval0, text=str(cval0))
                        changed = True
                if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in const32:
                    cval = const32[mi.uses[2].vreg]
                    if cval in _VALHALL_SMALL_CONST_32 or (mi.opcode in ("FMAX_f32", "FMIN_f32", "FADD_f32", "FMUL_f32", "FMA_f32") and cval in (0xC0490FDB, 0xC2480000)):
                        if mi.opcode in ("XOR_i32", "AND_i32", "OR_i32") and mi.uses[0].kind == "vreg":
                            if cval == 0xC0000000:
                                continue
                            reg_op = mi.uses[0].clone()
                            mi.uses[0] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            mi.uses[2] = reg_op
                        else:
                            mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                    elif (
                        mi.opcode == "AND_i32"
                        and mi.uses[0].kind == "vreg"
                        and cval in _VALHALL_SMALL_CONST_V2I16_BYTEPAIRS
                    ):
                        reg_op = mi.uses[0].clone()
                        mi.opcode = "AND_v2i16"
                        mi.uses[0] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        mi.uses[2] = reg_op
                        changed = True
                    elif mi.opcode == "IADD_u32" and cval in _VALHALL_SMALL_CONST_S32_SIGNED:
                        mi.opcode = "IADD_s32"
                        mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                    elif mi.opcode == "IADD_u32" and -(1 << 31) <= cval < (1 << 32):
                        mi.opcode = "IADD_IMM_i32"
                        mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                    elif (
                        mi.opcode == "FADD_f32"
                        and len(mi.uses) == 5
                        and mi.uses[1].kind == "imm"
                        and mi.uses[1].imm == 0
                        and mi.uses[3].kind == "imm"
                        and mi.uses[3].imm == 0
                    ):
                        mi.opcode = "FADD_IMM_f32"
                        mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True

    if changed:
        _dead_machine_instruction_elim(mf, keep_vregs=keep_alive_consts)
    return format_mir(mf), changed


def run_valhall_global_const_prop(mir_text: str) -> tuple[str, bool]:
    """`ValhallGlobalConstProp` (`0x1e8a4b0`): promote remaining `MOV_IMM_i32` constants to `$urN` uniforms."""
    mf = parse_mir(mir_text)
    changed = False

    # Collect MOV_IMM_i32 / MOV_IMM_HX_v2i16 definitions with at least one foldable use
    imm_defs: dict[int, int] = {}
    half_imm_vregs: set[int] = set()
    imm_order: list[int] = []
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16")
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
            ):
                if mi.opcode == "MOV_IMM_HX_v2i16" and mi.uses[0].imm == 0:
                    continue
                imm_defs[mi.defs[0].vreg] = mi.uses[0].imm
                if mi.opcode == "MOV_IMM_HX_v2i16":
                    half_imm_vregs.add(mi.defs[0].vreg)
                imm_order.append(mi.defs[0].vreg)

    imm_def_pos = {v: idx for idx, v in enumerate(imm_order)}
    foldable_uses: dict[int, int] = {}
    paired_consts: set[int] = set()
    ld_pka_partner_cvals: dict[int, list[int]] = {}
    # Track 2-constant non-LD_PKA instructions (e.g. FMA_f32 %x, c0, c1) whose two uniforms
    # must share an aligned 64-bit FAU pair ($ur2k, $ur2k+1) on Valhall hardware.
    fau_pair_groups: list[tuple[int, int]] = []
    fau_pair_mi_ids: dict[frozenset[int], set[int]] = {}
    # Precompute message-passing priority score per MOV_IMM vreg so single-FAU tie-breaks
    # match ValhallGlobalConstProp's 2-pass priority order (higher msg score -> Pass 1 -> def order).
    msg_score: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode.startswith("TEX_"):
                mw = 2
            elif mi.opcode.startswith((
                "LD_PKA", "LOAD_", "STORE_", "LD_ATTR", "ST_CVT", "LD_VAR",
                "LEA_ATTR", "BLEND_", "ATEST_", "ATOMIC_", "IMAGE_",
            )):
                mw = 1
            else:
                continue
            seen_m: set[int] = set()
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg in imm_defs and u.vreg not in seen_m:
                    msg_score[u.vreg] = msg_score.get(u.vreg, 0) + mw
                    seen_m.add(u.vreg)

    # Track which imm vregs have at least one unfoldable use (Pass 2) vs fully foldable (Pass 1).
    unfoldable_imm_vregs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("REG_SEQUENCE", "PHI") or mi.opcode.startswith(("ST_", "STORE_", "BLEND_", "ATEST_")):
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in imm_defs:
                        unfoldable_imm_vregs.add(u.vreg)

    # Track CSEL/FMUL_RSCALE instructions restricted to promoting 1 uniform operand.
    csel_single_fau_vregs: dict[int, int] = {}  # id(mi) -> the single allowed vreg to promote
    blocked_fau_vregs: set[int] = set()
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("REG_SEQUENCE", "PHI") or mi.opcode.startswith(("ST_", "STORE_", "BLEND_", "ATEST_")):
                continue
            csel_inline_imms = (
                len({mi.uses[idx].imm for idx in (0, 2, 4, 6) if idx < len(mi.uses) and mi.uses[idx].kind == "imm"})
                if mi.opcode.startswith("CSEL_") else 0
            )
            if csel_inline_imms >= 2:
                # Valhall CSEL can encode at most 2 FAU/inline-constant data operands total.
                continue
            c_in_mi = [u.vreg for u in mi.uses if u.kind == "vreg" and u.vreg in imm_defs]
            if (
                (mi.opcode.startswith("CSEL_") and len(c_in_mi) >= 2 and csel_inline_imms == 1)
                or (mi.opcode == "FMUL_RSCALE_f32" and len(c_in_mi) >= 2)
            ):
                chosen = min(
                    c_in_mi,
                    key=lambda v: (
                        1 if v in unfoldable_imm_vregs else 0,
                        -msg_score.get(v, 0),
                        1 if v in blocked_fau_vregs else 0,
                        imm_def_pos.get(v, 1 << 30),
                    ),
                )
                csel_single_fau_vregs[id(mi)] = chosen
                foldable_uses[chosen] = foldable_uses.get(chosen, 0) + 1
                for other_v in c_in_mi:
                    if other_v != chosen:
                        blocked_fau_vregs.add(other_v)
                continue
            for v in c_in_mi:
                foldable_uses[v] = foldable_uses.get(v, 0) + 1
            if len(c_in_mi) >= 2:
                if mi.opcode.startswith("LD_PKA"):
                    c0, c1 = imm_defs[c_in_mi[0]], imm_defs[c_in_mi[1]]
                    for v in c_in_mi:
                        paired_consts.add(imm_defs[v])
                    if c0 != c1:
                        if c1 not in ld_pka_partner_cvals.setdefault(c0, []):
                            ld_pka_partner_cvals[c0].append(c1)
                        if c0 not in ld_pka_partner_cvals.setdefault(c1, []):
                            ld_pka_partner_cvals[c1].append(c0)
                elif imm_defs[c_in_mi[0]] != imm_defs[c_in_mi[1]]:
                    # Pair in definition order so the earlier-defined constant takes even $ur2k.
                    v0, v1 = c_in_mi[0], c_in_mi[1]
                    c0, c1 = imm_defs[v0], imm_defs[v1]
                    if imm_def_pos.get(v0, 0) <= imm_def_pos.get(v1, 0):
                        fau_pair_groups.append((c0, c1))
                    else:
                        fau_pair_groups.append((c1, c0))
                    fau_pair_mi_ids.setdefault(frozenset((c0, c1)), set()).add(id(mi))

    # Detect 64-bit constant REG_SEQUENCE(MOV_IMM_i32 lo, MOV_IMM_i32 hi) used by TEX/64-bit ops -> $udN (aligned 2x32-bit FAU slot)
    const64_seq: dict[int, tuple[int, int]] = {}
    const64_def_pos: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].vreg in imm_defs
                and mi.uses[2].vreg in imm_defs
                and mi.uses[1].text == "%subreg.subreg_0"
                and mi.uses[3].text == "%subreg.subreg_1"
            ):
                const64_seq[mi.defs[0].vreg] = (imm_defs[mi.uses[0].vreg], imm_defs[mi.uses[2].vreg])
                const64_def_pos[mi.defs[0].vreg] = len(const64_def_pos)

    # Assign $ur0, $ur1, ... prioritizing paired/multi-use constants (FAU slot packing),
    # reserving aligned $udN pairs for 64-bit constant REG_SEQUENCEs when encountered.
    const_to_ur: dict[int, str] = {}
    vreg_to_ur: dict[int, str] = {}
    vreg64_to_ud: dict[int, str] = {}
    # Start allocating $urN after any pre-allocated FAU slots (e.g. from ValhallAllocateFAU)
    max_existing_ur = -1
    mov_ur_defs: dict[int, str] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            for u in mi.uses:
                if u.kind == "physreg" and u.text.startswith("$ur") and u.text[3:].isdigit():
                    max_existing_ur = max(max_existing_ur, int(u.text[3:]))
            if (
                mi.opcode == "MOV_i32"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and mi.uses
                and mi.uses[0].kind == "physreg"
                and mi.uses[0].text.startswith("$ur")
            ):
                mov_ur_defs[mi.defs[0].vreg] = mi.uses[0].text
    # ValhallGlobalConstProp::firstIteration (`0x1e8a4b0`):
    # Collect every foldable constant (32-bit MOV_IMM_i32 and 64-bit constant REG_SEQUENCE),
    # score each by unique use instructions (weight 2 for TEX/message-passing kind 0xb/0xd,
    # weight 1 for other ops), stable_sort descending by score, and allocate FAU slots using
    # first-fit free-slot packing (32-bit fills odd holes like $ur1; 64-bit aligns to $udN).
    base_ur = max_existing_ur + 1 if max_existing_ur >= 0 else 0
    if base_ur % 2 == 1 and base_ur > 0:
        base_ur += 1
    used_ur: set[int] = set(range(base_ur))

    _MAX_FAU_UR = 128  # Valhall hardware FAU uniform bank limit ($ur0..$ur127)

    def _alloc_ur32() -> str | None:
        slot = base_ur
        while slot in used_ur:
            slot += 1
        if slot >= _MAX_FAU_UR:
            return None
        used_ur.add(slot)
        return f"$ur{slot}"

    def _alloc_ud64() -> str | None:
        slot = base_ur if base_ur % 2 == 0 else base_ur + 1
        while slot in used_ur or (slot + 1) in used_ur:
            slot += 2
        if slot + 1 >= _MAX_FAU_UR:
            return None
        used_ur.add(slot)
        used_ur.add(slot + 1)
        return f"$ud{slot // 2}"

    def _alloc_ur_pair() -> tuple[str, str] | None:
        slot = base_ur if base_ur % 2 == 0 else base_ur + 1
        while slot in used_ur or (slot + 1) in used_ur:
            slot += 2
        if slot + 1 >= _MAX_FAU_UR:
            return None
        used_ur.add(slot)
        used_ur.add(slot + 1)
        return f"$ur{slot}", f"$ur{slot + 1}"

    active_vregs = [v for v in imm_order if foldable_uses.get(v, 0) > 0]
    fau_pair_cvals = {c for pair in fau_pair_groups for c in pair}

    # Compute ValhallGlobalConstProp use-weight scores per vreg (TEX ops = weight 2, others = 1).
    vreg_score: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("REG_SEQUENCE", "PHI"):
                continue
            # Valhall::InstructionDB::getMsgPassInstrInfo (`0x23e0410`):
            # TEX (msg kind 0xb/0xd) -> weight 2; other message-passing ops (LD_PKA/LOAD/STORE/LD_ATTR/ST_CVT/LD_VAR/BLEND/ATEST/LEA_ATTR) -> weight 1; ALU -> weight 0.
            if mi.opcode.startswith("TEX_"):
                w = 2
            elif mi.opcode.startswith((
                "LD_PKA", "LOAD_", "STORE_", "LD_ATTR", "ST_CVT", "LD_VAR",
                "LEA_ATTR", "BLEND_", "ATEST_", "ATOMIC_", "IMAGE_",
            )):
                w = 1
            else:
                w = 0
            has_existing_fau = any(
                uu.kind == "physreg" and uu.text.startswith(("$ud", "$ur", "$uh"))
                for uu in mi.uses
            )
            seen_in_mi: set[int] = set()
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None and u.vreg not in seen_in_mi:
                    if u.vreg in imm_defs:
                        vreg_score[u.vreg] = vreg_score.get(u.vreg, 0) + w
                        seen_in_mi.add(u.vreg)
            if not has_existing_fau:
                c64_in_mi = [u.vreg for u in mi.uses if u.kind == "vreg" and u.vreg in const64_seq]
                if c64_in_mi:
                    chosen_c64 = min(c64_in_mi, key=lambda v: const64_def_pos.get(v, 1 << 30))
                    vreg_score[chosen_c64] = vreg_score.get(chosen_c64, 0) + w

    # Map each member of a 2-constant FAU pair to its partner constant so that when the
    # second member is allocated, NewFAUAllocation::join (`0x1fbd320`) either places it in the
    # partner's adjacent 64-bit half-slot (if free) or evicts the first member to a fresh
    # aligned ($ur2k, $ur2k+1) pair (placing second->even, first->odd) and frees the old slot.
    pair_other: dict[int, int] = {}
    pair_partners: dict[int, list[int]] = {}
    for c_a, c_b in fau_pair_groups:
        if c_a not in pair_other:
            pair_other[c_a] = c_b
        if c_b not in pair_other:
            pair_other[c_b] = c_a
        if c_b not in pair_partners.setdefault(c_a, []):
            pair_partners[c_a].append(c_b)
        if c_a not in pair_partners.setdefault(c_b, []):
            pair_partners[c_b].append(c_a)

    # ValhallGlobalConstProp runs two iterations (`0x1e8a4b0`):
    # Pass 1 promotes only fully-foldable constants (every use replaced, MOV_IMM erased);
    # Pass 2 promotes partially-foldable constants (at least one unfoldable use remains).
    total_vreg_uses = _vreg_use_counts(mf)
    candidates: list[tuple[bool, int]] = []
    for bb in mf.blocks:
        for mi in bb.instrs:
            if len(mi.defs) == 1 and mi.defs[0].vreg is not None:
                v = mi.defs[0].vreg
                if v in const64_seq and vreg_score.get(v, 0) > 0:
                    candidates.append((True, v))
                elif v in imm_defs and foldable_uses.get(v, 0) > 0:
                    candidates.append((False, v))
    candidates.sort(key=lambda item: (
        0 if (item[0] or foldable_uses.get(item[1], 0) >= total_vreg_uses.get(item[1], 0)) else 1,
        -vreg_score.get(item[1], 0),
    ))

    # Record the first foldable use MI id per constant value in program order so we know
    # whether a constant's first use is paired (allocates aligned pair directly, e.g. d3b3de2c)
    # or unpaired (allocates single slot first, then pair if adj slot is occupied, e.g. d1295a47).
    cval_first_use_mi: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("REG_SEQUENCE", "PHI"):
                continue
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg in imm_defs:
                    cv = imm_defs[u.vreg]
                    if cv not in cval_first_use_mi:
                        cval_first_use_mi[cv] = id(mi)

    # Count total foldable uses per constant value to distinguish evictable vs shared constants.
    cval_total_uses: dict[int, int] = {}
    for vv, cnt in foldable_uses.items():
        if vv in imm_defs:
            cval_total_uses[imm_defs[vv]] = cval_total_uses.get(imm_defs[vv], 0) + cnt

    const64_to_ud: dict[tuple[int, int], str] = {}
    bank_const_to_ur: dict[tuple[int, int], str] = {}  # (bank, cval) -> "$urN" for 64-reg bank isolation
    pair_clone_ur: dict[tuple[int, int], str] = {}     # (id(mi), cval) -> "$urN" when partner is cloned

    for is_64, v in candidates:
        if is_64:
            pair64 = const64_seq[v]
            if pair64 not in const64_to_ud:
                ud_s = _alloc_ud64()
                if ud_s is None:
                    continue
                const64_to_ud[pair64] = ud_s
            vreg64_to_ud[v] = const64_to_ud[pair64]
        else:
            cval = imm_defs[v]
            if cval not in const_to_ur:
                other = pair_other.get(cval)
                if other is not None and other in const_to_ur and const_to_ur[other].startswith("$ur"):
                    other_slot = int(const_to_ur[other][3:])
                    adj_slot = other_slot ^ 1
                    if adj_slot >= base_ur and adj_slot not in used_ur:
                        used_ur.add(adj_slot)
                        const_to_ur[cval] = f"$ur{adj_slot}"
                    else:
                        pair_mis = fau_pair_mi_ids.get(frozenset((cval, other)), set())
                        other_has_external_uses = cval_total_uses.get(other, 0) > len(pair_mis)
                        if other_has_external_uses:
                            # Partner is also used outside this FAU pair (e.g. LD_PKA at $ur10):
                            # keep partner's original slot and clone it into a fresh aligned pair
                            # ($ur2k = new const, $ur2k+1 = cloned partner) for the paired MIs only.
                            # If cval itself also has non-paired uses, allocate its own single slot
                            # first so non-paired uses do not steal the aligned pair's even slot.
                            # In program-order use processing: if cval's first use is unpaired
                            # (e.g. d1295a47 %1107), it allocates a single slot first and then
                            # allocates a pair if the adjacent half-slot is occupied; if its first
                            # use is already paired (e.g. d3b3de2c %1929), it allocates the aligned
                            # pair directly and subsequent unpaired uses reuse $ur2k.
                            first_use_paired = cval_first_use_mi.get(cval) in pair_mis
                            cval_has_external_uses = cval_total_uses.get(cval, 0) > len(pair_mis)
                            if cval_has_external_uses and not first_use_paired:
                                u_single = _alloc_ur32()
                                if u_single is None:
                                    continue
                                const_to_ur[cval] = u_single
                                single_slot = int(u_single[3:])
                                single_adj = single_slot ^ 1
                                if single_adj >= base_ur and single_adj < _MAX_FAU_UR and single_adj not in used_ur:
                                    used_ur.add(single_adj)
                                    u_cval, u_other = u_single, f"$ur{single_adj}"
                                else:
                                    pair_res = _alloc_ur_pair()
                                    if pair_res is None:
                                        continue
                                    u_cval, u_other = pair_res
                            else:
                                pair_res = _alloc_ur_pair()
                                if pair_res is None:
                                    continue
                                u_cval, u_other = pair_res
                                const_to_ur[cval] = u_cval
                            for mid in pair_mis:
                                pair_clone_ur[(mid, cval)] = u_cval
                                pair_clone_ur[(mid, other)] = u_other
                        else:
                            # NewFAUAllocation::join eviction: free other's old slot, allocate fresh
                            # aligned pair (even -> new const, odd -> moved other const).
                            pair_res = _alloc_ur_pair()
                            if pair_res is None:
                                continue
                            used_ur.discard(other_slot)
                            u_even, u_odd = pair_res
                            const_to_ur[cval] = u_even
                            const_to_ur[other] = u_odd
                            for prev_v, prev_c in imm_defs.items():
                                if prev_c == other and prev_v in vreg_to_ur:
                                    if prev_v in half_imm_vregs:
                                        vreg_to_ur[prev_v] = f"$uh{2 * int(u_odd[3:])}"
                                    else:
                                        vreg_to_ur[prev_v] = u_odd
                    # Handle any additional FAU pair partners of cval that are already allocated
                    # (e.g. a constant paired with two distinct partners across two CSELs).
                    for extra_other in pair_partners.get(cval, ()):
                        if extra_other == other:
                            continue
                        if extra_other not in const_to_ur or not const_to_ur[extra_other].startswith("$ur"):
                            continue
                        extra_mis = fau_pair_mi_ids.get(frozenset((cval, extra_other)), set())
                        if not extra_mis:
                            continue
                        c_slot = int(const_to_ur[cval][3:]) if const_to_ur.get(cval, "").startswith("$ur") else -1
                        e_slot = int(const_to_ur[extra_other][3:])
                        if c_slot >= 0 and (c_slot ^ 1) == e_slot:
                            continue
                        extra_pair = _alloc_ur_pair()
                        if extra_pair is None:
                            continue
                        u_ev, u_od = extra_pair
                        for mid in extra_mis:
                            pair_clone_ur[(mid, cval)] = u_ev
                            pair_clone_ur[(mid, extra_other)] = u_od
                else:
                    ur_str = _alloc_ur32()
                    if ur_str is None:
                        continue
                    const_to_ur[cval] = ur_str
                    slot = int(ur_str[3:])
                    bank = slot // 64
                    bank_const_to_ur[(bank, cval)] = ur_str
                    # Valhall 2-uniform LD_PKA encoding requires both uniforms in the same 64-reg bank
                    # ($ur0..$ur63 vs $ur64..$ur127). When a partner enters a new bank, allocate a
                    # per-bank duplicate of any already-allocated partner from an earlier bank.
                    if bank > 0:
                        for partner_c in ld_pka_partner_cvals.get(cval, ()):
                            if partner_c in const_to_ur and (bank, partner_c) not in bank_const_to_ur:
                                dup_ur = _alloc_ur32()
                                if dup_ur is not None:
                                    bank_const_to_ur[(bank, partner_c)] = dup_ur
                                    # If partner_c's only use is this bank-crossing LD_PKA pair,
                                    # evict its unused bank-0 slot so subsequent bank-0 constants
                                    # (like LD_PKA offsets paired with $ur0) can reuse it.
                                    old_ur = const_to_ur[partner_c]
                                    if old_ur.startswith("$ur") and cval_total_uses.get(partner_c, 0) <= 1:
                                        old_slot = int(old_ur[3:])
                                        used_ur.discard(old_slot)
                                        bank_const_to_ur.pop((old_slot // 64, partner_c), None)
                                        const_to_ur[partner_c] = dup_ur
                                        for prev_v, prev_c in imm_defs.items():
                                            if prev_c == partner_c and prev_v in vreg_to_ur:
                                                vreg_to_ur[prev_v] = (
                                                    f"$uh{2 * int(dup_ur[3:])}"
                                                    if prev_v in half_imm_vregs
                                                    else dup_ur
                                                )
            ur_reg = const_to_ur[cval]
            if ur_reg.startswith("$ur"):
                bank_const_to_ur.setdefault((int(ur_reg[3:]) // 64, cval), ur_reg)
            if v in half_imm_vregs and ur_reg.startswith("$ur"):
                vreg_to_ur[v] = f"$uh{2 * int(ur_reg[3:])}"
            else:
                vreg_to_ur[v] = ur_reg
    for v in active_vregs:
        if v not in vreg_to_ur and imm_defs[v] in const_to_ur:
            ur_reg = const_to_ur[imm_defs[v]]
            if v in half_imm_vregs and ur_reg.startswith("$ur"):
                vreg_to_ur[v] = f"$uh{2 * int(ur_reg[3:])}"
            else:
                vreg_to_ur[v] = ur_reg

    # Fold REG_SEQUENCE(MOV_i32 $blenddescriptorNw0, MOV_i32 $blenddescriptorNw1) -> $blenddescriptorN
    mov_phys: dict[int, str] = {}
    blend_seq: dict[int, str] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode == "MOV_i32" and len(mi.defs) == 1 and mi.defs[0].vreg is not None and mi.uses and mi.uses[0].kind == "physreg":
                mov_phys[mi.defs[0].vreg] = mi.uses[0].text
            elif (
                mi.opcode == "REG_SEQUENCE"
                and len(mi.defs) == 1
                and mi.defs[0].vreg is not None
                and len(mi.uses) == 4
                and mi.uses[0].vreg in mov_phys
                and mi.uses[2].vreg in mov_phys
            ):
                p0, p1 = mov_phys[mi.uses[0].vreg], mov_phys[mi.uses[2].vreg]
                if p0.endswith("w0") and p1 == p0[:-2] + "w1":
                    blend_seq[mi.defs[0].vreg] = p0[:-2]

    if blend_seq:
        for bb in mf.blocks:
            for mi in bb.instrs:
                for idx, u in enumerate(mi.uses):
                    if u.kind == "vreg" and u.vreg in blend_seq:
                        mi.uses[idx] = MachineOperand(kind="physreg", text=blend_seq[u.vreg])
                        changed = True
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in blend_seq and post_uses.get(mi.defs[0].vreg, 0) == 0)
            ]

    if vreg64_to_ud:
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode in ("REG_SEQUENCE", "PHI") or mi.opcode.startswith(("ST_", "STORE_", "BLEND_", "ATEST_")):
                    continue
                if any(uu.kind == "physreg" and uu.text.startswith(("$ud", "$ur", "$uh")) for uu in mi.uses):
                    continue
                c64_idxs = [
                    (idx, u.vreg) for idx, u in enumerate(mi.uses)
                    if u.kind == "vreg" and u.vreg in vreg64_to_ud
                ]
                if c64_idxs:
                    best_idx, best_v = min(c64_idxs, key=lambda pair: const64_def_pos.get(pair[1], 1 << 30))
                    mi.uses[best_idx] = MachineOperand(kind="physreg", text=vreg64_to_ud[best_v])
                    changed = True
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in vreg64_to_ud and post_uses.get(mi.defs[0].vreg, 0) == 0)
            ]

    if mov_ur_defs:
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode in ("REG_SEQUENCE", "PHI"):
                    continue
                for idx, u in enumerate(mi.uses):
                    if u.kind == "vreg" and u.vreg in mov_ur_defs:
                        mi.uses[idx] = MachineOperand(kind="physreg", text=mov_ur_defs[u.vreg])
                        changed = True
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "MOV_i32" and mi.defs and mi.defs[0].vreg in mov_ur_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
            ]

    if vreg_to_ur:
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode in ("REG_SEQUENCE", "PHI") or mi.opcode.startswith(("ST_", "STORE_", "BLEND_", "ATEST_")):
                    continue
                if mi.opcode.startswith("CSEL_") and len({
                    mi.uses[idx].imm for idx in (0, 2, 4, 6) if idx < len(mi.uses) and mi.uses[idx].kind == "imm"
                }) >= 2:
                    continue
                allowed_csel_v = csel_single_fau_vregs.get(id(mi))
                # For 2-uniform LD_PKA, resolve both operands in the highest bank among them.
                pka_bank: int | None = None
                if mi.opcode.startswith("LD_PKA"):
                    banks = [
                        int(vreg_to_ur[u.vreg][3:]) // 64
                        for u in mi.uses
                        if u.kind == "vreg" and u.vreg in vreg_to_ur and vreg_to_ur[u.vreg].startswith("$ur")
                    ]
                    if len(banks) >= 2 and max(banks) > 0:
                        pka_bank = max(banks)
                for idx, u in enumerate(mi.uses):
                    if u.kind == "vreg" and u.vreg in vreg_to_ur:
                        if allowed_csel_v is not None and u.vreg != allowed_csel_v:
                            continue
                        cval = imm_defs.get(u.vreg)
                        if cval is not None and (id(mi), cval) in pair_clone_ur:
                            rep_ur = pair_clone_ur[(id(mi), cval)]
                            if u.vreg in half_imm_vregs and rep_ur.startswith("$ur"):
                                rep_ur = f"$uh{2 * int(rep_ur[3:])}"
                        elif pka_bank is not None and cval is not None and (pka_bank, cval) in bank_const_to_ur:
                            rep_ur = bank_const_to_ur[(pka_bank, cval)]
                        else:
                            rep_ur = vreg_to_ur[u.vreg]
                        mi.uses[idx] = MachineOperand(kind="physreg", text=rep_ur)
                        changed = True
        if changed:
            # Remove only dead MOV_IMM_i32 whose vregs were folded to $urN (preserve unused imm defs from $udN until post-RA)
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16") and mi.defs and mi.defs[0].vreg in vreg_to_ur and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]
            # ValhallGlobalConstProp Pass 2 sinks partially-folded MOV_IMM_i32 to immediately
            # before its first remaining unfoldable use when all remaining uses are in one block.
            for v in list(vreg_to_ur):
                if post_uses.get(v, 0) <= 0:
                    continue
                def_bb_idx = def_mi_idx = None
                use_locs: list[tuple[int, int]] = []
                has_phi_use = False
                for bi, bb in enumerate(mf.blocks):
                    for ii, mi in enumerate(bb.instrs):
                        if mi.opcode in ("MOV_IMM_i32", "MOV_IMM_HX_v2i16") and mi.defs and mi.defs[0].vreg == v:
                            def_bb_idx, def_mi_idx = bi, ii
                        if any(u.kind == "vreg" and u.vreg == v for u in mi.uses):
                            if mi.opcode == "PHI":
                                has_phi_use = True
                            use_locs.append((bi, ii))
                if def_bb_idx is not None and use_locs and not has_phi_use:
                    use_bbs = {bi for bi, _ in use_locs}
                    if len(use_bbs) == 1:
                        target_bi = next(iter(use_bbs))
                        first_use_ii = min(ii for _, ii in use_locs)
                        if target_bi != def_bb_idx or first_use_ii > def_mi_idx + 1:
                            mov_mi = mf.blocks[def_bb_idx].instrs.pop(def_mi_idx)
                            if target_bi == def_bb_idx and first_use_ii > def_mi_idx:
                                first_use_ii -= 1
                            mf.blocks[target_bi].instrs.insert(first_use_ii, mov_mi)

    return format_mir(mf), changed
