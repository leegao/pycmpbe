"""Regression tests for Checkpoint v113 fixes (ISel scheduler, Pre-RA, MI scheduler, Post-RA, trace_shape)."""
import unittest

from mali_r54p3_cmpbe.mir_passes.dag_scheduler import schedule_mbb_bottom_up
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    _is_dep_store,
    _valhall_latency,
    schedule_pre_ra_function,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    _eliminate_phis,
    _renumber_blocks,
    make_gp_phys,
    phys_covered_r_regs,
    run_valhall_unspiller,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _early_machine_licm,
    _finalize_isel,
    run_valhall_small_constant_propagation,
)
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV113Fixes(unittest.TestCase):
    def test_dag_scheduler_exports_in_ir_vreg_order(self):
        """Exported virtual CopyToReg SUnits preserve LLVM IR definition (vreg) order."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %10:gp128regs = LD_PKA_i128 0, 0, $ur0, 0, 0
  %123:gpregs = COPY %10.subreg_3:gp128regs
  %200:gpregs = FADD_f32 %123:gpregs, 0, %123:gpregs, 0, 0
  %121:gpregs = COPY %10.subreg_2:gp128regs
  %122:gpregs = COPY %10.subreg_0:gp128regs
  %128:gpregs = nnan nsz contract FNEG_f32 %122:gpregs, 0, 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        out = schedule_mbb_bottom_up(mf.blocks[0], exported_vregs={121, 122, 123, 128, 200})
        defs = [mi.defs[0].vreg for mi in out if mi.defs]
        # %121 (earlier IR vreg) and %128 are both scheduled after %10; %122 precedes %128
        self.assertLess(defs.index(122), defs.index(128))
        self.assertLess(defs.index(10), defs.index(121))

    def test_finalize_isel_lowers_pseudo_atom_i32(self):
        """PSEUDO_ATOM_i32 lowers to ATOM_RETURN_i32 if used and ATOM_i32 (no def) if unused."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gp64regs = IMPLICIT_DEF
  %2:gpregs = PSEUDO_ATOM_i32 %0:gpregs, 0, %1:gp64regs, 0, 0, 0, 19457
  %3:gpregs = PSEUDO_ATOM_i32 %0:gpregs, 0, %1:gp64regs, 0, 0, 0, 19457
  %4:gpregs = IADD_u32 %2:gpregs, 0, %0:gpregs, 0, 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        changed = _finalize_isel(mf)
        self.assertTrue(changed)
        ops = [(mi.opcode, len(mi.defs)) for mi in mf.blocks[0].instrs]
        self.assertIn(("ATOM_RETURN_i32", 1), ops)
        self.assertIn(("ATOM_i32", 0), ops)

    def test_small_const_prop_discard_and_u32_iadd(self):
        """ValhallSmallConstantPropagation folds DISCARD_f32 LHS and u32 IADD_u32 -> IADD_IMM_i32."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 4294967295, 0, 0
  %1:gpregs = MOV_IMM_i32 4294967291, 0, 0
  %2:gpregs = COPY $r57
  DISCARD_f32 %0:gpregs, 0, %2:gpregs, 0, 221185
  %3:gpregs = IADD_u32 %2:gpregs, 0, %1:gpregs, 0, 0
  $r0 = COPY %3:gpregs
# End machine code for function __start.
"""
        out, changed = run_valhall_small_constant_propagation(mir)
        self.assertTrue(changed)
        self.assertIn("DISCARD_f32 4294967295", out)
        self.assertIn("IADD_IMM_i32 %2:gpregs, 0, 4294967291", out)

    def test_early_licm_hoists_pseudo_fi_i64(self):
        """_early_machine_licm hoists invariant PSEUDO_FI_i64 %stack.0 into the loop preheader."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %0:gpregs = MOV_IMM_i32 0, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0, %bb.1
  successors: %bb.1(0x7c000000), %bb.2(0x04000000); %bb.1(96.88%), %bb.2(3.12%)
  %1:gpregs = PHI %0:gpregs, %bb.0, %3:gpregs, %bb.1
  %2:gp64regs = PSEUDO_FI_i64 %stack.0
  %3:gpregs = IADD_IMM_i32 %1:gpregs, 0, 1, 0, 0
  %4:gp64regs = IADD_XXR_u64 %2:gp64regs, 0, %3:gpregs, 0, 0
  BRANCH %3:gpregs, 0, %bb.1, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.1
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        changed = _early_machine_licm(mf)
        self.assertTrue(changed)
        bb0_ops = [mi.opcode for mi in mf.blocks[0].instrs]
        bb1_ops = [mi.opcode for mi in mf.blocks[1].instrs]
        self.assertIn("PSEUDO_FI_i64", bb0_ops)
        self.assertNotIn("PSEUDO_FI_i64", bb1_ops)

    def test_mi_scheduler_tex_latency_and_dep_store(self):
        """TEX_* has higher latency than LD_VAR_* and ST_CVT_CO_* is not treated as DISCARD/ATEST."""
        self.assertGreater(_valhall_latency("TEX_SINGLE_CONV_i128_i64"), _valhall_latency("LD_VAR_IMM_W_XHXX_v4f32"))
        mf = parse_mir("""# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %0:gp128regs = IMPLICIT_DEF
  %1:gp64regs = IMPLICIT_DEF
  %2:gpregs = IMPLICIT_DEF
  ST_CVT_CO_i128 %0:gp128regs, 0, %1:gp64regs, 0, 0, 0, %2:gpregs, 0, 0 :: (store (s8) into Dependency)
  DISCARD_f32 %2:gpregs, 0, %2:gpregs, 0, 0 :: (store (s8) into Dependency)
# End machine code for function __start.
""")
        self.assertFalse(_is_dep_store(mf.blocks[0].instrs[3]))
        self.assertTrue(_is_dep_store(mf.blocks[0].instrs[4]))

    def test_post_ra_renumber_blocks_and_phi_elim_and_gp160(self):
        """_renumber_blocks renumbers out-of-order MBBs, _eliminate_phis lowers PHIs, and gp160regs maps to $tN."""
        self.assertEqual(make_gp_phys("gp160regs", 6), "$t3")
        self.assertEqual(phys_covered_r_regs("$t3"), {6, 7, 8, 9, 10})
        mf = parse_mir("""# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.2(0x40000000), %bb.1(0x40000000); %bb.2(50.00%), %bb.1(50.00%)
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  BRANCH %0:gpregs, 0, %bb.1, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.0
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %1:gpregs = MOV_IMM_i32 1, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0, %bb.2
  %2:gpregs = PHI %0:gpregs, %bb.0, %1:gpregs, %bb.2
# End machine code for function __start.
""")
        _renumber_blocks(mf)
        self.assertEqual([b.mbb_id for b in mf.blocks], [0, 1, 2])
        self.assertIn("%bb.1(0x40000000)", mf.blocks[0].successors[0])
        phi_vregs = _eliminate_phis(mf)
        self.assertEqual(phi_vregs, {2, 3})
        self.assertFalse(any(mi.opcode == "PHI" for bb in mf.blocks for mi in bb.instrs))
        self.assertTrue(any(mi.opcode == "COPY" for mi in mf.blocks[0].instrs))
        self.assertTrue(any(mi.opcode == "COPY" for mi in mf.blocks[1].instrs))

    def test_post_ra_duplicate_lane_reg_sequence_emits_copies(self):
        """REG_SEQUENCE repeating a vreg across multiple lanes emits lane COPYs instead of dropping them."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0, $h120 in %1

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $h123, $h120
  %0:gp16hiregs = COPY $h123
  %1:gp16loregs = COPY $h120
  %2:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %3:gpregs = MOV_IMM_i32 0, 0, 0
  %4:gp128regs = REG_SEQUENCE %2:gpregs, %subreg.subreg_0, %2:gpregs, %subreg.subreg_1, %2:gpregs, %subreg.subreg_2, %3:gpregs, %subreg.subreg_3
  BLEND_FRAG_TERM_XXXH_v4f32 %4:gp128regs, 0, $blenddescriptor0, 0, %bb.1, 0, %1:gp16loregs, 0, 0, implicit %0:gp16hiregs

bb.1 (%ir-block.0, address-taken):
; predecessors: %bb.0
  $q0 = COPY %4:gp128regs
  $h120 = COPY %1:gp16loregs
  $h123 = COPY %0:gp16hiregs
  PSEUDO_CALL_BLEND_IND_NORET_i32 $blenddescriptor0w1, 0, 0, implicit $q0, implicit $h120, implicit $h123
# End machine code for function __start.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        self.assertIn("renamable $r1 = COPY renamable $r0", out)
        self.assertIn("renamable $r2 = COPY renamable $r0", out)

    def test_trace_shape_ra_and_scheduler_specs_present(self):
        """trace_shape.KNOWN_PASS_SHAPES includes MachineScheduler, PHIElimination, RAGreedy, ValhallUnspiller."""
        for name in ("SlotIndexes", "PHIElimination", "RegisterCoalescer", "MachineScheduler", "RAGreedy", "VirtRegRewriter", "PostMachineScheduler", "ValhallUnspiller"):
            self.assertIn(name, KNOWN_PASS_SHAPES)


if __name__ == "__main__":
    unittest.main()
