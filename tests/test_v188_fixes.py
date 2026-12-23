"""Checkpoint v188 regression tests covering ValhallTexCombine, MachineScheduler,
MachineLICMBase, and MachineCSE fixes."""

import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineInstr,
    MachineOperand,
    parse_mir,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _early_machine_licm,
    _instr_cse_key,
    _machine_cse,
    _pack_mod_wrapper,
    _tex_combine_dual,
)
from mali_r54p3_cmpbe.pyllvm.mir_adapter import _extract_mem_info


class TestV188Fixes(unittest.TestCase):
    def test_extract_mem_info_dependency_as_999(self):
        """Dependency MMOs map to synthetic kDependencyAS = 999 for disjointness."""
        mir_text = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = IMPLICIT_DEF
  %1:gp128regs = LD_ATTR_IMM_CO_v4f32 %0:gpregs, 0, %0:gpregs, 0, 0, 0, 1, 0, 180456450 :: (load (s8) from Dependency)
  ST_CVT_CO_i32 %0:gpregs, 0, %0:gpregs, 0, 0 :: (store (s8) into Dependency)
  %2:gpregs = LOAD_i32 %0:gpregs, 0, 0 :: (load (s32) from %ir.ptr, addrspace 1)
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir_text)
        mi_load, mi_store, mi_normal = mf.blocks[0].instrs[1:4]

        as_val, mem_flags, _, _, _ = _extract_mem_info(mi_load)
        self.assertEqual(as_val, 999)
        self.assertEqual(mem_flags, 1)  # load

        s_as, s_flags, _, _, _ = _extract_mem_info(mi_store)
        self.assertEqual(s_as, 999)
        self.assertEqual(s_flags, 2)  # store

        n_as, _, _, _, _ = _extract_mem_info(mi_normal)
        self.assertEqual(n_as, 1)

    def test_tex_combine_dual_orders_non_skip_before_skip(self):
        """ValhallTexCombine places non-.skip TEX before .skip TEX in TEX_DUAL."""
        # ModId 306 is `.skip`; base modifiers [88, 71, 328] match real Valhall TEX_SINGLE_CONV.
        skip_mod = _pack_mod_wrapper([306, 88, 71, 328])[0]
        nonskip_mod = _pack_mod_wrapper([88, 71, 328])[0]
        mir_text = f"""# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gp64regs = IMPLICIT_DEF
  %1:gpregs = MOV_IMM_i32 537067525, 0, 0
  %2:gpregs = MOV_IMM_i32 0, 0, 0
  %3:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %2:gpregs, %subreg.subreg_1
  %4:gp128regs = TEX_SINGLE_CONV_i128_i64 %0:gp64regs, 0, %3:gp64regs, 0, {skip_mod}
  %5:gp128regs = TEX_SINGLE_CONV_i128_i64 %0:gp64regs, 0, %3:gp64regs, 0, {nonskip_mod}
  %6:gpregs = COPY %4.subreg_0:gp128regs
  %7:gpregs = COPY %5.subreg_0:gp128regs
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir_text)
        changed = _tex_combine_dual(mf)
        self.assertTrue(changed)
        duals = [mi for mi in mf.blocks[0].instrs if mi.opcode.startswith("TEX_DUAL")]
        self.assertEqual(len(duals), 1, "Expected two TEX_SINGLE_CONV ops to fuse into TEX_DUAL")
        # Non-.skip (%5 -> %7) must be placed in lane 0 (subreg_0) and .skip (%4 -> %6) in lane 1.
        copy_by_def = {
            mi.defs[0].vreg: mi.uses[0].subreg
            for mi in mf.blocks[0].instrs
            if mi.opcode == "COPY"
        }
        self.assertEqual(copy_by_def[7], "subreg_0")
        self.assertEqual(copy_by_def[6], "subreg_1")

    def test_instr_cse_key_includes_frcp(self):
        """FRCP_f32 participates in LICM CSE deduplication."""
        mi = MachineInstr(
            opcode="FRCP_f32",
            defs=[MachineOperand(kind="vreg", vreg=10, reg_class="gpregs", is_def=True)],
            uses=[
                MachineOperand(kind="vreg", vreg=2, reg_class="gpregs"),
                MachineOperand(kind="imm", imm=0),
                MachineOperand(kind="imm", imm=0),
            ],
        )
        key = _instr_cse_key(mi)
        self.assertIsNotNone(key)
        self.assertEqual(key[0], "FRCP_f32")

    def test_machine_cse_skips_phi_used_candidate(self):
        """isProfitableToCSE avoids CSE'ing a MOV_IMM whose vreg feeds a PHI."""
        mir_text = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = IMPLICIT_DEF
  BRANCH %1:gpregs, 0, %bb.2, 0, 0
  JUMP_LOCAL -1, 0, %bb.1, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  %2:gpregs = MOV_IMM_i32 0, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.0, %bb.1
  %3:gpregs = PHI %0:gpregs, %bb.0, %2:gpregs, %bb.1
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir_text)
        _machine_cse(mf)
        bb1_ops = [mi.opcode for mi in mf.blocks[1].instrs]
        self.assertIn("MOV_IMM_i32", bb1_ops)

    def test_machine_cse_pre_cse_skips_subreg_use_hoist(self):
        """PreCSE does not hoist instructions with subreg uses across sibling blocks."""
        mir_text = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %0:gp128regs = IMPLICIT_DEF
  %1:gpregs = IMPLICIT_DEF
  %2:gpregs = IMPLICIT_DEF
  BRANCH %1:gpregs, 0, %bb.2, 0, 0
  JUMP_LOCAL -1, 0, %bb.1, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.3(0x80000000); %bb.3(100.00%)
  %3:gpregs = FMA_f32 %1:gpregs, 0, %0.subreg_1:gp128regs, 0, %2:gpregs, 0, 0
  JUMP_LOCAL -1, 0, %bb.3, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.0
  successors: %bb.3(0x80000000); %bb.3(100.00%)
  %4:gpregs = FMA_f32 %1:gpregs, 0, %0.subreg_1:gp128regs, 0, %2:gpregs, 0, 0
bb.3 (%ir-block.3):
; predecessors: %bb.1, %bb.2
  %5:gpregs = PHI %3:gpregs, %bb.1, %4:gpregs, %bb.2
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir_text)
        _machine_cse(mf)
        bb0_ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertNotIn("FMA_f32", bb0_ops)
        self.assertIn("FMA_f32", [mi.opcode for mi in mf.blocks[1].instrs])
        self.assertIn("FMA_f32", [mi.opcode for mi in mf.blocks[2].instrs])

    def test_early_machine_licm_splits_critical_fallthrough_edge(self):
        """Early MachineLICM splits a critical fallthrough edge into a preheader."""
        mir_text = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.3(0x40000000); %bb.1(50.00%), %bb.3(50.00%)
  %0:gpregs = IMPLICIT_DEF
  %1:gpregs = IMPLICIT_DEF
  BRANCH %0:gpregs, 0, %bb.3, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0, %bb.2
  successors: %bb.2(0x40000000), %bb.3(0x40000000); %bb.2(50.00%), %bb.3(50.00%)
  %2:gpregs = PHI %1:gpregs, %bb.0, %4:gpregs, %bb.2
  %3:gpregs = FRCP_f32 %1:gpregs, 0, 0
  %4:gpregs = FADD_f32 %2:gpregs, 0, %3:gpregs, 0, 0
  BRANCH %0:gpregs, 0, %bb.3, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.1
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  JUMP_LOCAL -1, 0, %bb.1, 0, 0
bb.3 (%ir-block.3):
; predecessors: %bb.0, %bb.1
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir_text)
        _early_machine_licm(mf)
        # Critical edge bb.0 -> bb.1 is split into a new preheader block inserted
        # at index 1 (before loop header bb.1 now at index 2).
        self.assertEqual(len(mf.blocks), 5)
        preheader_ops = [mi.opcode for mi in mf.blocks[1].instrs]
        loop_ops = [mi.opcode for mi in mf.blocks[2].instrs]
        self.assertIn("FRCP_f32", preheader_ops)
        self.assertNotIn("FRCP_f32", loop_ops)


if __name__ == "__main__":
    unittest.main()
