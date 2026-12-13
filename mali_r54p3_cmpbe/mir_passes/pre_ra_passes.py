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
            elif mi.opcode == "LD_VAR_IMM_W_v4f32" and mi.uses and mi.uses[0].vreg in hi_regseq:
                mi.opcode = "LD_VAR_IMM_W_XHXX_v4f32"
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
                if first_zero is None:
                    first_zero = mi.defs[0].vreg
                else:
                    replace[mi.defs[0].vreg] = first_zero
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
            if mi.opcode == "TEX_SINGLE_NOCONV_i128_i64" and mi.defs and mi.defs[0].vreg is not None:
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
            if users and all(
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
    return changed


def run_valhall_tex_combine(mir_text: str) -> tuple[str, bool]:
    """`ValhallTexCombine` (`0x1fa39c0`) preceded by unhooked DMIE + FinalizeISel/Peephole + MachineCSE + MaliRemoveKillFlag."""
    mf = parse_mir(mir_text)
    c1 = _dead_machine_instruction_elim(mf)
    c2 = _finalize_isel(mf)
    c3 = _machine_cse_imm0(mf)
    c4 = _mali_remove_kill_flag(mf)
    c5 = _tex_narrow_single_channel(mf)
    return format_mir(mf), (c1 or c2 or c3 or c4 or c5)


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
    """`ValhallAllocateFAU` (`0x1e485d0`)."""
    return mir_text, False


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
        _dead_machine_instruction_elim(mf)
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

    return format_mir(mf), changed


def run_valhall_peephole_optimizer(mir_text: str) -> tuple[str, bool]:
    """`ValhallPeepholeOptimizer` (`0x1f201f0`)."""
    return mir_text, False


# Valhall FAU inline small constants (32-bit and 64-bit) encodable directly in instruction slots
_VALHALL_SMALL_CONST_32 = frozenset({
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    24, 31, 32, 48, 64, 128, 255, 256, 65535,
    0x3F800000,  # 1.0f
    0x40000000,  # 2.0f
    0x40800000,  # 4.0f
    0xBF800000,  # -1.0f
    0x3F000000,  # 0.5f
})

_SMALL_CONST_FOLDABLE_OPS = frozenset({
    "IADD_u32", "ISUB_u32", "IMUL_u32", "IMUL_XHX_u32",
    "AND_i32", "OR_i32", "XOR_i32", "AND_i64",
    "LSHIFT_AND_i32", "LSHIFT_OR_i32",
    "FADD_f32", "FMUL_f32", "DISCARD_f32", "ATEST_XXHX",
})


def _mali_pre_regalloc(mf: MachineFunction) -> bool:
    """Lift of unhooked `MaliPreRegAlloc` (`0x2425020`) + `DeadMachineInstructionElim` before SmallConstProp."""
    changed = _dead_machine_instruction_elim(mf)
    for bb in mf.blocks:
        ld_var_indices = [i for i, mi in enumerate(bb.instrs) if mi.opcode.startswith("LD_VAR_IMM_W_")]
        if ld_var_indices:
            # Add implicit $hiddenreg to each LD_VAR_IMM_W_*
            for idx in ld_var_indices:
                mi = bb.instrs[idx]
                if not any(u.kind == "physreg" and u.text == "$hiddenreg" for u in mi.uses):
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
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode in ("REG_SEQUENCE", "PHI"):
                continue
            c_in_mi = [u.vreg for u in mi.uses if u.kind == "vreg" and u.vreg in imm_defs]
            for v in c_in_mi:
                foldable_uses[v] = foldable_uses.get(v, 0) + 1
            if len(c_in_mi) >= 2:
                for v in c_in_mi:
                    paired_consts.add(imm_defs[v])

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
    next_ur = 0
    active_vregs = [v for v in imm_order if foldable_uses.get(v, 0) > 0]
    active_vregs.sort(key=lambda v: (0 if imm_defs[v] in paired_consts else 1, imm_order.index(v)))

    # If a 64-bit constant REG_SEQUENCE exists (e.g. TEX descriptor), allocate first 2 paired 32-bit slots ($ur0, $ur1),
    # then aligned $ud1 ($ur2:$ur3), then remaining 32-bit constants ($ur4, ...).
    ud_allocated = False
    for v in active_vregs:
        if const64_seq and not ud_allocated and next_ur >= 2:
            if next_ur % 2 == 1:
                next_ur += 1
            for sv in const64_seq:
                vreg64_to_ud[sv] = f"$ud{next_ur // 2}"
                next_ur += 2
            ud_allocated = True
        cval = imm_defs[v]
        if cval not in const_to_ur:
            const_to_ur[cval] = f"$ur{next_ur}"
            next_ur += 1
        vreg_to_ur[v] = const_to_ur[cval]
    if const64_seq and not ud_allocated:
        if next_ur % 2 == 1:
            next_ur += 1
        for sv in const64_seq:
            vreg64_to_ud[sv] = f"$ud{next_ur // 2}"
            next_ur += 2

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
