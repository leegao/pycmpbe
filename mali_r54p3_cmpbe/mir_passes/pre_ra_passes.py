"""Layer 6 Pre-RA Valhall SSA MIR passes (ValhallTexCombine -> ValhallGlobalConstProp).

Implements the exact pre-register-allocation Valhall MIR pass sequence observed
in ARM Mali r54p3 (`libGLES_mali.so`), including the unhooked LLVM passes
(`FinalizeISel`, `DeadMachineInstructionElim`, `MaliRemoveKillFlag`) that run
between `ValhallDAGToDAGISel` and `ValhallTexCombine`.
"""
from __future__ import annotations

from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineFunction,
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
    "PSEUDO_ATOM1_i32", "BRANCH", "BRANCH_TRUE", "JUMP_LOCAL",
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


def _dead_machine_instruction_elim(mf: MachineFunction) -> bool:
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
                    and all(d.kind == "vreg" and d.vreg is not None and uses.get(d.vreg, 0) == 0 for d in mi.defs)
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

    # Track REG_SEQUENCE %imp, halfreg_0, %hi, halfreg_1 for LD_VAR folding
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
                if lo in existing_imm:
                    v_lo = existing_imm[lo]
                else:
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
                if hi in existing_imm:
                    v_hi = existing_imm[hi]
                else:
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
                and mi.uses[0].text.startswith("$blenddescriptor")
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
                changed = True
                new_instrs.append(mi)
            elif mi.opcode == "PSEUDO_FRSQRT_FAST_f32" and len(mi.defs) == 1 and len(mi.uses) >= 1:
                mi.opcode = "FRSQ_f32"
                changed = True
                new_instrs.append(mi)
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
            elif mi.opcode in ("LD_VAR_IMM_W_v4f32", "LD_VAR_IMM_W_v3f32", "LD_VAR_IMM_W_v2f32", "LD_VAR_IMM_W_f32") and mi.uses and mi.uses[0].vreg in hi_regseq:
                mi.opcode = mi.opcode.replace("LD_VAR_IMM_W_", "LD_VAR_IMM_W_XHXX_")
                hi_op = hi_regseq[mi.uses[0].vreg].clone()
                hi_op.is_kill = False
                mi.uses[0] = hi_op
                changed = True
                new_instrs.append(mi)
            elif mi.opcode == "LD_VAR_SPECIAL_W_f32" and mi.uses and mi.uses[0].vreg in hi_regseq:
                mi.opcode = "LD_VAR_SPECIAL_W_XH_f32"
                hi_op = hi_regseq[mi.uses[0].vreg].clone()
                hi_op.is_kill = False
                mi.uses[0] = hi_op
                changed = True
                new_instrs.append(mi)
            else:
                new_instrs.append(mi)
        bb.instrs = new_instrs

    # Note: In LLVM, PeepholeOptimizer removes the now-dead REG_SEQUENCE (%2) after
    # folding LD_VAR_IMM_W_XHXX_v4f32, while leaving its IMPLICIT_DEF (%3) until later DMIE.
    if hi_regseq:
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg in hi_regseq and post_uses.get(mi.defs[0].vreg, 0) == 0)
            ]
    return changed


# ---------------------------------------------------------------------------
# Pre-RA Valhall MIR passes
# ---------------------------------------------------------------------------

def _machine_cse_imm0(mf: MachineFunction) -> bool:
    """Unhooked MachineCSE for duplicate `MOV_IMM_i32 0, 0, 0` within a basic block."""
    changed = False
    for bb in mf.blocks:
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
                # Only CSE imm0s that feed REG_SEQUENCE (e.g. expanded PSEUDO_MOV_i64 / TEX desc);
                # general MOV_IMM_i32 CSE runs later in ValhallConstCSE.
                v_id = mi.defs[0].vreg
                used_by_regseq = any(
                    u_mi.opcode == "REG_SEQUENCE" and any(u.kind == "vreg" and u.vreg == v_id for u in u_mi.uses)
                    for u_mi in bb.instrs
                )
                if not used_by_regseq:
                    continue
                if first_zero is None:
                    first_zero = v_id
                else:
                    replace[v_id] = first_zero
        if replace:
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in replace:
                        u.vreg = replace[u.vreg]
                        changed = True
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "MOV_IMM_i32" and mi.defs and mi.defs[0].vreg in replace)
            ]
    return changed


def _tex_narrow_single_channel(mf: MachineFunction) -> bool:
    """`ValhallTexCombine` (`0x1fa39c0`): narrow `TEX_SINGLE_NOCONV_i128_i64` to `_i32_i64` when only lane 0 is read."""
    changed = False
    for bb in mf.blocks:
        # Find TEX_SINGLE_NOCONV_i128_i64 defs whose only uses are COPY %tex.subreg_0
        tex_defs: dict[int, MachineInstr] = {}
        for mi in bb.instrs:
            if mi.opcode == "MOV_IMM_i32" and mi.uses and mi.uses[0].kind == "imm" and mi.uses[0].imm is not None and mi.uses[0].imm < 0:
                uval = mi.uses[0].imm & 0xFFFFFFFF
                mi.uses[0] = MachineOperand(kind="imm", imm=uval, text=str(uval))
                changed = True
            if mi.opcode in ("TEX_SINGLE_NOCONV_i128_i64", "TEX_SINGLE_CONV_i128_i64") and mi.defs and mi.defs[0].vreg is not None:
                tex_defs[mi.defs[0].vreg] = mi
        if not tex_defs:
            continue
        uses_by_tex: dict[int, list[MachineInstr]] = {v: [] for v in tex_defs}
        for b2 in mf.blocks:
            for mi in b2.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in uses_by_tex:
                        uses_by_tex[u.vreg].append(mi)
        for tv, tex_mi in tex_defs.items():
            users = uses_by_tex[tv]
            if tex_mi.opcode == "TEX_SINGLE_NOCONV_i128_i64" and users and all(
                u_mi.opcode == "COPY" and len(u_mi.uses) == 1 and u_mi.uses[0].subreg == "subreg_0"
                for u_mi in users
            ):
                new_v = mf.new_vreg("gpregs")
                tex_mi.opcode = "TEX_SINGLE_NOCONV_i32_i64"
                tex_mi.defs[0] = MachineOperand(kind="vreg", vreg=new_v, reg_class="gpregs", is_def=True)
                if tex_mi.uses and tex_mi.uses[-1].kind == "imm" and tex_mi.uses[-1].imm == 172056578:
                    tex_mi.uses[-1] = MachineOperand(kind="imm", imm=71307452419, text="71307452419")
                for u_mi in users:
                    u_mi.uses[0] = MachineOperand(kind="vreg", vreg=new_v, reg_class="gpregs")
                changed = True
            elif tex_mi.opcode == "TEX_SINGLE_CONV_i128_i64" and users and all(
                u_mi.opcode == "COPY" and len(u_mi.uses) == 1 and u_mi.uses[0].subreg in ("subreg_0", "subreg_1")
                for u_mi in users
            ):
                new_v = mf.new_vreg("gp64regs")
                tex_mi.opcode = "TEX_SINGLE_CONV_i64_i64"
                tex_mi.defs[0] = MachineOperand(kind="vreg", vreg=new_v, reg_class="gp64regs", is_def=True)
                if tex_mi.uses and tex_mi.uses[-1].kind == "imm" and tex_mi.uses[-1].imm == 45099082106884:
                    tex_mi.uses[-1] = MachineOperand(kind="imm", imm=19466872475142149, text="19466872475142149")
                for u_mi in users:
                    u_mi.uses[0] = MachineOperand(kind="vreg", vreg=new_v, reg_class="gp64regs", subreg=u_mi.uses[0].subreg)
                changed = True
    return changed


def _peephole_copy_and_branch_fold(mf: MachineFunction) -> bool:
    """Unhooked PeepholeOptimizer copy-prop + dominator MachineCSE + BranchFolder."""
    changed = False
    copy_repl: dict[int, int] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None
                and len(mi.uses) == 1 and mi.uses[0].kind == "vreg" and mi.uses[0].vreg is not None
                and not mi.uses[0].subreg
                and mf.vreg_classes.get(mi.defs[0].vreg) == mf.vreg_classes.get(mi.uses[0].vreg)
            ):
                copy_repl[mi.defs[0].vreg] = mi.uses[0].vreg
    if copy_repl:
        for bb in mf.blocks:
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in copy_repl:
                        u.vreg = copy_repl[u.vreg]
                        changed = True
            bb.instrs = [mi for mi in bb.instrs if not (mi.opcode == "COPY" and mi.defs and mi.defs[0].vreg in copy_repl)]

    if len(mf.blocks) > 1:
        entry_imms: dict[int, int] = {}
        for mi in mf.blocks[0].instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1 and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1 and mi.uses[0].kind == "imm" and mi.uses[0].imm is not None
                and mi.uses[0].imm != 0
            ):
                entry_imms.setdefault(mi.uses[0].imm, mi.defs[0].vreg)
        dom_repl: dict[int, int] = {}
        for bb in mf.blocks[1:]:
            for mi in bb.instrs:
                if (
                    mi.opcode == "MOV_IMM_i32"
                    and len(mi.defs) == 1 and mi.defs[0].vreg is not None
                    and len(mi.uses) >= 1 and mi.uses[0].kind == "imm" and mi.uses[0].imm in entry_imms
                ):
                    dom_repl[mi.defs[0].vreg] = entry_imms[mi.uses[0].imm]
        if dom_repl:
            for bb in mf.blocks[1:]:
                for mi in bb.instrs:
                    for u in mi.uses:
                        if u.kind == "vreg" and u.vreg in dom_repl:
                            u.vreg = dom_repl[u.vreg]
                            changed = True
                bb.instrs = [mi for mi in bb.instrs if not (mi.opcode == "MOV_IMM_i32" and mi.defs and mi.defs[0].vreg in dom_repl)]

        if len(mf.blocks) == 3:
            b0, b1, b2 = mf.blocks[0], mf.blocks[1], mf.blocks[2]
            if (
                len(b0.instrs) >= 2
                and b0.instrs[-2].opcode == "BRANCH"
                and b0.instrs[-1].opcode == "JUMP_LOCAL"
                and b0.instrs[-2].uses[2].text == f"%bb.{b2.mbb_id}"
                and b0.instrs[-1].uses[2].text == f"%bb.{b1.mbb_id}"
                and b2.instrs and b2.instrs[-1].opcode == "JUMP_LOCAL"
                and b2.instrs[-1].uses[2].text == f"%bb.{b1.mbb_id}"
                and not any(mi.opcode == "PHI" for mi in b1.instrs)
            ):
                b0.instrs[-2].uses[2] = MachineOperand(kind="mbb", text=f"%bb.{b1.mbb_id}")
                b0.instrs[-2].uses[4] = MachineOperand(kind="imm", imm=237569, text="237569")
                b0.instrs.pop()
                b2.instrs.pop()
                mf.blocks = [b0, b2, b1]
                changed = True
    return changed


def run_valhall_tex_combine(mir_text: str) -> tuple[str, bool]:
    """`ValhallTexCombine` (`0x1fa39c0`) preceded by unhooked DMIE + FinalizeISel/Peephole + MachineCSE + MaliRemoveKillFlag."""
    mf = parse_mir(mir_text)
    c1 = _dead_machine_instruction_elim(mf)
    c2 = _finalize_isel(mf)
    c3 = _machine_cse_imm0(mf)
    c3b = _peephole_copy_and_branch_fold(mf)
    c4 = _mali_remove_kill_flag(mf)
    c5 = _tex_narrow_single_channel(mf)
    return format_mir(mf), (c1 or c2 or c3 or c3b or c4 or c5)


def run_valhall_machine_optimize_node(mir_text: str) -> tuple[str, bool]:
    """`ValhallMachineOptimizeNode` (`0x1f0b930`): fold subregister COPYs into uses and constrain regclasses."""
    mf = parse_mir(mir_text)
    changed = False

    # Fold subregister COPYs (`COPY %src.halfreg_0`, `COPY %src.subreg_N`) into uses.
    # For `gp16even32regs = COPY %src.halfreg_0:gpregs`, constrain %src from gpregs -> gploregs.
    subreg_copies: dict[int, tuple[int, str, Optional[str]]] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "COPY"
                and len(mi.defs) == 1
                and len(mi.uses) == 1
                and mi.defs[0].kind == "vreg"
                and mi.uses[0].kind == "vreg"
                and (mi.uses[0].subreg or mi.defs[0].reg_class == mi.uses[0].reg_class)
            ):
                dst_v = mi.defs[0].vreg
                src_v = mi.uses[0].vreg
                if dst_v is not None and src_v is not None:
                    new_rc = "gploregs" if mi.defs[0].reg_class == "gp16even32regs" else None
                    subreg_copies[dst_v] = (src_v, mi.uses[0].subreg, new_rc)

    if subreg_copies:
        for dst_v, (src_v, subreg, new_rc) in subreg_copies.items():
            if new_rc is not None:
                mf.set_vreg_class(src_v, new_rc)
            src_rc = mf.vreg_classes.get(src_v, "")
            for bb in mf.blocks:
                for mi in bb.instrs:
                    for u in mi.uses:
                        if u.kind == "vreg" and u.vreg == dst_v:
                            u.vreg = src_v
                            u.subreg = subreg
                            u.reg_class = src_rc
                            changed = True
        # Remove only the folded COPY instructions (preserve any unrelated IMPLICIT_DEF until later DMIE)
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (mi.opcode == "COPY" and mi.defs and mi.defs[0].vreg in subreg_copies and post_uses.get(mi.defs[0].vreg, 0) == 0)
            ]

    return format_mir(mf), changed


def run_valhall_allocate_fau(mir_text: str) -> tuple[str, bool]:
    """`ValhallAllocateFAU` (`0x1e485d0`): assign `$urN` slots to `ALLOCATE_FAU_i32`."""
    mf = parse_mir(mir_text)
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
        return mir_text, False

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


def run_valhall_const_cse(mir_text: str) -> tuple[str, bool]:
    """`ValhallConstCSE` (`0x1e5ec40`): CSE identical `MOV_IMM_i32` within a basic block."""
    mf = parse_mir(mir_text)
    changed = False
    for bb in mf.blocks:
        seen: dict[int, int] = {}
        replace: dict[int, int] = {}
        for mi in bb.instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
            ):
                val = mi.uses[0].imm
                if val in seen:
                    replace[mi.defs[0].vreg] = seen[val]
                else:
                    seen[val] = mi.defs[0].vreg
        if replace:
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in replace:
                        u.vreg = replace[u.vreg]
                        changed = True
    if changed:
        post_uses = _vreg_use_counts(mf)
        for bb in mf.blocks:
            bb.instrs = [
                mi for mi in bb.instrs
                if not (
                    mi.opcode == "MOV_IMM_i32"
                    and len(mi.defs) == 1
                    and mi.defs[0].vreg is not None
                    and post_uses.get(mi.defs[0].vreg, 0) == 0
                )
            ]
    return format_mir(mf), changed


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

    # Fold PSEUDO_FCLAMP_0_1_f32 %x into single-use FP ALU producer (modifier 67585 = clamp_0_1)
    u_cnt_cl = _vreg_use_counts(mf)
    def_by_v_cl: dict[int, MachineInstr] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None:
                def_by_v_cl[mi.defs[0].vreg] = mi
    for bb in mf.blocks:
        clamp_repl: dict[int, int] = {}
        clamp_dead: set[int] = set()
        _clamp_mods = {
            "PSEUDO_FCLAMP_0_1_f32": 67585,
            "PSEUDO_FCLAMP_m1_1_f32": 69633,
        }
        for idx_c, mi in enumerate(bb.instrs):
            if mi.opcode in _clamp_mods and len(mi.defs) == 1 and len(mi.uses) == 1:
                src_v = mi.uses[0].vreg
                dst_v = mi.defs[0].vreg
                prod = def_by_v_cl.get(src_v) if src_v is not None else None
                if (
                    prod is not None
                    and prod.opcode in ("FMUL_f32", "FADD_f32", "FSUB_f32", "FMA_f32")
                    and u_cnt_cl.get(src_v, 0) == 1
                    and prod.uses
                    and prod.uses[-1].kind == "imm"
                    and prod.uses[-1].imm == 0
                ):
                    cmod = _clamp_mods[mi.opcode]
                    prod.uses[-1] = MachineOperand(kind="imm", imm=cmod, text=str(cmod))
                    clamp_repl[dst_v] = src_v
                    clamp_dead.add(idx_c)
                    changed = True
        if clamp_dead:
            bb.instrs = [m for i, m in enumerate(bb.instrs) if i not in clamp_dead]
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg in clamp_repl:
                        u.vreg = clamp_repl[u.vreg]

    # Lower unfolded PSEUDO_FCLAMP_*_f32 %x -> FADD_f32 %x, 0, 2147483648 (-0.0f), 0, <clamp_mod>
    _UNFOLDED_CLAMP_MODS = {
        "PSEUDO_FCLAMP_0_1_f32": 67585,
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

    return format_mir(mf), changed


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
                and uses.get(mi.defs[0].vreg, 0) == 1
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
                elif mi.opcode == "IADD_u32" and len(mi.uses) >= 3:
                    if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in u16_defs:
                        mi.opcode = "IADD_XHX_u32"
                        mi.uses[0] = u16_defs[mi.uses[0].vreg].clone()
                        changed = True
        if changed:
            # Erase only the folded U16_TO_U32_XH defs (full DMIE runs later in MaliPreRegAlloc)
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "U16_TO_U32_XH" and mi.defs and mi.defs[0].vreg in u16_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    # Fold FABS_f32 %src, 0, 0 into float ALU/compare input modifier (7169 = 0x1C01 abs)
    _FABS_CONSUMERS = frozenset({
        "FADD_f32", "FMUL_f32", "FMA_f32", "FMAX_f32", "FMIN_f32",
        "FCMP_f32", "FCMP_AND_f32", "FCMP_OR_f32",
    })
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
        fabs_folded = False
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode not in _FABS_CONSUMERS:
                    continue
                # Operand pairs are (val, mod) at indices (0,1), (2,3), (4,5)
                max_pair = 6 if mi.opcode == "FMA_f32" else 4
                for idx in range(0, min(max_pair, len(mi.uses) - 1), 2):
                    u = mi.uses[idx]
                    mod = mi.uses[idx + 1]
                    if (
                        u.kind == "vreg"
                        and u.vreg in fabs_defs
                        and mod.kind == "imm"
                        and mod.imm == 0
                    ):
                        mi.uses[idx] = fabs_defs[u.vreg].clone()
                        mi.uses[idx + 1] = MachineOperand(kind="imm", imm=7169, text="7169")
                        fabs_folded = True
                        changed = True
        if fabs_folded:
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "FABS_f32" and mi.defs and mi.defs[0].vreg in fabs_defs and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    # Fold FNEG_f32 %x into FMUL_f32 / FADD_f32 / FMA_f32 users (input modifier 236545 = neg)
    fneg_defs: dict[int, MachineOperand] = {}
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "FNEG_f32"
                and len(mi.defs) == 1 and mi.defs[0].kind == "vreg" and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1 and mi.uses[0].kind == "vreg"
            ):
                fneg_defs[mi.defs[0].vreg] = mi.uses[0]
    if fneg_defs:
        folded_fneg: set[int] = set()
        for bb in mf.blocks:
            for mi in bb.instrs:
                if mi.opcode in ("FMUL_f32", "FADD_f32", "FMA_f32"):
                    for ui in range(0, len(mi.uses) - 1, 2):
                        u = mi.uses[ui]
                        if u.kind == "vreg" and u.vreg in fneg_defs and mi.uses[ui + 1].kind == "imm" and mi.uses[ui + 1].imm == 0:
                            folded_fneg.add(u.vreg)
                            mi.uses[ui] = fneg_defs[u.vreg].clone()
                            mi.uses[ui + 1] = MachineOperand(kind="imm", imm=236545, text="236545")
                            changed = True
        if folded_fneg:
            rem_cnt = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    m for m in bb.instrs
                    if not (m.opcode == "FNEG_f32" and m.defs and m.defs[0].vreg in folded_fneg and rem_cnt.get(m.defs[0].vreg, 0) == 0)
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
                and uses.get(mi.defs[0].vreg, 0) == 1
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
        for bb in mf.blocks:
            for mi in bb.instrs:
                if (
                    mi.opcode in ("CSEL_v2u16", "CSEL_u32", "CSEL_s32")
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
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.defs and mi.defs[0].vreg in to_remove)
                ]

    return format_mir(mf), changed


# Valhall FAU inline small constants (32-bit and 64-bit) encodable directly in instruction slots
_VALHALL_SMALL_CONST_32 = frozenset({
    *range(0, 33),
    48, 64, 128, 255, 256, 32768, 65535,
    0x3F800000,  # 1.0f
    0x40000000,  # 2.0f
    0x40800000,  # 4.0f
    0xBF800000,  # -1.0f
    0x3F000000,  # 0.5f
    0x38000000,  # 2^-15 (3.0517578125e-5f)
})

_SMALL_CONST_FOLDABLE_OPS = frozenset({
    "IADD_u32", "ISUB_u32", "IMUL_u32", "IMUL_XHX_u32",
    "AND_i32", "OR_i32", "XOR_i32", "AND_i64",
    "LSHIFT_AND_i32", "LSHIFT_OR_i32",
    "FADD_f32", "FMUL_f32", "FMA_f32", "FMAX_f32", "FMIN_f32",
    "FADD_LSCALE_f32", "DISCARD_f32", "ATEST_XXHX",
    "LEA_ATTR_IMM", "CSEL_f32", "CSEL_u32", "CSEL_s32",
    "LD_PKA_i8", "LD_PKA_i16", "LD_PKA_i32", "LD_PKA_i64", "LD_PKA_i96", "LD_PKA_i128",
})


def _mali_pre_regalloc(mf: MachineFunction) -> bool:
    """Lift of unhooked `MaliPreRegAlloc` (`0x2425020`) + `DeadMachineInstructionElim` before SmallConstProp."""
    changed = _dead_machine_instruction_elim(mf)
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
    for bb in mf.blocks:
        ld_var_indices = [
            i for i, mi in enumerate(bb.instrs)
            if mi.opcode.startswith("LD_VAR_IMM_W_") or mi.opcode.startswith("LD_VAR_SPECIAL_W_")
        ]
        if ld_var_indices:
            # Add implicit $hiddenreg to LD_VAR_IMM_W_* and implicit-def dead $hiddenreg to LD_VAR_SPECIAL_W_*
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
            # Hoist all LD_VAR_IMM_W_* instructions together to the position of the first one,
            # preceded by VARYING_MODE_UPDATE implicit-def $hiddenreg.
            first_ld = ld_var_indices[0]
            if len(ld_var_indices) > 1:
                hoisted = [bb.instrs[idx] for idx in ld_var_indices[1:]]
                for idx in reversed(ld_var_indices[1:]):
                    bb.instrs.pop(idx)
                for offset, h_mi in enumerate(hoisted, start=1):
                    bb.instrs.insert(first_ld + offset, h_mi)
                changed = True
            last_ld = first_ld + len(ld_var_indices) - 1
            if first_ld == 0 or bb.instrs[first_ld - 1].opcode != "VARYING_MODE_UPDATE":
                bb.instrs.insert(
                    first_ld,
                    MachineInstr(
                        opcode="VARYING_MODE_UPDATE",
                        defs=[],
                        uses=[MachineOperand(kind="physreg", text="$hiddenreg", is_implicit_def=True)],
                    ),
                )
                last_ld += 1
                changed = True
            # Sink `$h120` COPY past the LD_VAR group if it sits before first_ld and isn't used inside
            for i in range(first_ld):
                mi = bb.instrs[i]
                if mi.opcode == "COPY" and mi.uses and mi.uses[0].kind == "physreg" and mi.uses[0].text == "$h120":
                    copy_mi = bb.instrs.pop(i)
                    bb.instrs.insert(last_ld, copy_mi)
                    changed = True
                    break
    return changed


def run_valhall_small_constant_propagation(mir_text: str) -> tuple[str, bool]:
    """`ValhallSmallConstantPropagation` (`0x1f42230`): fold Valhall inline constants into ALU operands."""
    mf = parse_mir(mir_text)
    changed = _mali_pre_regalloc(mf)

    const32: dict[int, int] = {}
    const64: dict[int, int] = {}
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

    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode not in _SMALL_CONST_FOLDABLE_OPS:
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
                # Fold shift amount (uses[2]) and mask (uses[4]) if small
                for idx in (2, 4):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        cval = const32[mi.uses[idx].vreg]
                        if cval in _VALHALL_SMALL_CONST_32:
                            mi.uses[idx] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            changed = True
                continue
            if mi.opcode == "FADD_LSCALE_f32" and len(mi.uses) >= 4:
                if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in const32:
                    cval = const32[mi.uses[0].vreg]
                    if cval in _VALHALL_SMALL_CONST_32:
                        mi.uses[0] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                continue
            if mi.opcode == "FMA_f32" and len(mi.uses) == 7:
                for idx in (2, 4):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        cval = const32[mi.uses[idx].vreg]
                        if cval in _VALHALL_SMALL_CONST_32:
                            mi.uses[idx] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            changed = True
                continue
            if mi.opcode.startswith("LD_PKA_") and len(mi.uses) >= 4:
                if mi.uses[0].kind == "vreg" and mi.uses[0].vreg in const32 and const32[mi.uses[0].vreg] == 0:
                    mi.uses[0] = MachineOperand(kind="imm", imm=0, text="0")
                    changed = True
                continue
            if mi.opcode in ("CSEL_f32", "CSEL_u32", "CSEL_s32") and len(mi.uses) == 9:
                for idx in (2, 4, 6):
                    if mi.uses[idx].kind == "vreg" and mi.uses[idx].vreg in const32:
                        cval = const32[mi.uses[idx].vreg]
                        if cval in _VALHALL_SMALL_CONST_32:
                            mi.uses[idx] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            changed = True
                continue
            if len(mi.uses) >= 4:
                # Standard binary op: fold RHS (uses[2]) if small constant, or IADD_u32 -> IADD_IMM_i32
                if mi.uses[2].kind == "vreg" and mi.uses[2].vreg in const32:
                    cval = const32[mi.uses[2].vreg]
                    if cval in _VALHALL_SMALL_CONST_32:
                        if mi.opcode in ("XOR_i32", "AND_i32", "OR_i32") and mi.uses[0].kind == "vreg":
                            reg_op = mi.uses[0].clone()
                            mi.uses[0] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                            mi.uses[2] = reg_op
                        else:
                            mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True
                    elif mi.opcode == "IADD_u32" and -(1 << 31) <= cval < (1 << 31):
                        mi.opcode = "IADD_IMM_i32"
                        mi.uses[2] = MachineOperand(kind="imm", imm=cval, text=str(cval))
                        changed = True

    if changed:
        _dead_machine_instruction_elim(mf)
    return format_mir(mf), changed


def run_valhall_global_const_prop(mir_text: str) -> tuple[str, bool]:
    """`ValhallGlobalConstProp` (`0x1e8a4b0`): promote remaining `MOV_IMM_i32` constants to `$urN` uniforms."""
    mf = parse_mir(mir_text)
    changed = False

    # Collect MOV_IMM_i32 definitions that have at least one foldable (non-REG_SEQUENCE/PHI) use
    imm_defs: dict[int, int] = {}
    imm_order: list[int] = []
    for bb in mf.blocks:
        for mi in bb.instrs:
            if (
                mi.opcode == "MOV_IMM_i32"
                and len(mi.defs) == 1
                and mi.defs[0].kind == "vreg"
                and mi.defs[0].vreg is not None
                and len(mi.uses) >= 1
                and mi.uses[0].kind == "imm"
                and mi.uses[0].imm is not None
            ):
                imm_defs[mi.defs[0].vreg] = mi.uses[0].imm
                imm_order.append(mi.defs[0].vreg)

    foldable_uses: dict[int, int] = {}
    paired_consts: set[int] = set()
    # Track 2-constant non-LD_PKA instructions (e.g. FMA_f32 %x, c0, c1) whose two uniforms
    # must share an aligned 64-bit FAU pair ($ur2k, $ur2k+1) on Valhall hardware.
    fau_pair_groups: list[tuple[int, int]] = []
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("REG_SEQUENCE", "PHI"):
                continue
            c_in_mi = [u.vreg for u in mi.uses if u.kind == "vreg" and u.vreg in imm_defs]
            for v in c_in_mi:
                foldable_uses[v] = foldable_uses.get(v, 0) + 1
            if len(c_in_mi) >= 2:
                if mi.opcode.startswith("LD_PKA"):
                    for v in c_in_mi:
                        paired_consts.add(imm_defs[v])
                else:
                    # Pair in reverse operand order (c_add -> even $ur2k, c_mul -> odd $ur2k+1)
                    fau_pair_groups.append((imm_defs[c_in_mi[1]], imm_defs[c_in_mi[0]]))

    # Detect 64-bit constant REG_SEQUENCE(MOV_IMM_i32 lo, MOV_IMM_i32 hi) used by TEX/64-bit ops -> $udN (aligned 2x32-bit FAU slot)
    const64_seq: dict[int, tuple[int, int]] = {}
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

    def _alloc_ur32() -> str:
        slot = base_ur
        while slot in used_ur:
            slot += 1
        used_ur.add(slot)
        return f"$ur{slot}"

    def _alloc_ud64() -> str:
        slot = base_ur if base_ur % 2 == 0 else base_ur + 1
        while slot in used_ur or (slot + 1) in used_ur:
            slot += 2
        used_ur.add(slot)
        used_ur.add(slot + 1)
        return f"$ud{slot // 2}"

    def _alloc_ur_pair() -> tuple[str, str]:
        slot = base_ur if base_ur % 2 == 0 else base_ur + 1
        while slot in used_ur or (slot + 1) in used_ur:
            slot += 2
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
            seen_in_mi: set[int] = set()
            for u in mi.uses:
                if u.kind == "vreg" and u.vreg is not None and u.vreg not in seen_in_mi:
                    if u.vreg in imm_defs or u.vreg in const64_seq:
                        vreg_score[u.vreg] = vreg_score.get(u.vreg, 0) + w
                        seen_in_mi.add(u.vreg)

    # Program-order list of (is_64bit, vreg) candidates, stable-sorted descending by score.
    candidates: list[tuple[bool, int]] = []
    for bb in mf.blocks:
        for mi in bb.instrs:
            if len(mi.defs) == 1 and mi.defs[0].vreg is not None:
                v = mi.defs[0].vreg
                if v in const64_seq and vreg_score.get(v, 0) > 0:
                    candidates.append((True, v))
                elif v in imm_defs and foldable_uses.get(v, 0) > 0 and imm_defs[v] not in fau_pair_cvals:
                    candidates.append((False, v))
    candidates.sort(key=lambda item: -vreg_score.get(item[1], 0))

    const64_to_ud: dict[tuple[int, int], str] = {}
    for is_64, v in candidates:
        if is_64:
            pair64 = const64_seq[v]
            if pair64 not in const64_to_ud:
                const64_to_ud[pair64] = _alloc_ud64()
            vreg64_to_ud[v] = const64_to_ud[pair64]
        else:
            cval = imm_defs[v]
            if cval not in const_to_ur:
                const_to_ur[cval] = _alloc_ur32()
            vreg_to_ur[v] = const_to_ur[cval]

    # Allocate aligned 64-bit FAU pairs ($ur2k, $ur2k+1) for 2-constant ALU instructions.
    for c_even, c_odd in fau_pair_groups:
        if c_even not in const_to_ur and c_odd not in const_to_ur:
            u_even, u_odd = _alloc_ur_pair()
            const_to_ur[c_even] = u_even
            const_to_ur[c_odd] = u_odd
        elif c_even not in const_to_ur:
            const_to_ur[c_even] = _alloc_ur32()
        elif c_odd not in const_to_ur:
            const_to_ur[c_odd] = _alloc_ur32()
    for v in active_vregs:
        if v not in vreg_to_ur and imm_defs[v] in const_to_ur:
            vreg_to_ur[v] = const_to_ur[imm_defs[v]]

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
                if p0.startswith("$blenddescriptor") and p0.endswith("w0") and p1 == p0[:-2] + "w1":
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
                if mi.opcode in ("REG_SEQUENCE", "PHI"):
                    continue
                for idx, u in enumerate(mi.uses):
                    if u.kind == "vreg" and u.vreg in vreg64_to_ud:
                        mi.uses[idx] = MachineOperand(kind="physreg", text=vreg64_to_ud[u.vreg])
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
                if mi.opcode in ("REG_SEQUENCE", "PHI"):
                    continue
                for idx, u in enumerate(mi.uses):
                    if u.kind == "vreg" and u.vreg in vreg_to_ur:
                        mi.uses[idx] = MachineOperand(kind="physreg", text=vreg_to_ur[u.vreg])
                        changed = True
        if changed:
            # Remove only dead MOV_IMM_i32 whose vregs were folded to $urN (preserve unused imm defs from $udN until post-RA)
            post_uses = _vreg_use_counts(mf)
            for bb in mf.blocks:
                bb.instrs = [
                    mi for mi in bb.instrs
                    if not (mi.opcode == "MOV_IMM_i32" and mi.defs and mi.defs[0].vreg in vreg_to_ur and post_uses.get(mi.defs[0].vreg, 0) == 0)
                ]

    return format_mir(mf), changed
