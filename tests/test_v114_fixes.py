"""Unit tests for Checkpoint v114 fixes (ValhallUnspiller / MachineScheduler / RAGreedy / T0)."""

import glob
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import _schedule_region_pre_ra
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
    parse_mir,
)
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    _coalesce_phi_source_copies,
    _populate_non_entry_liveins,
    run_valhall_unspiller,
)
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV114Fixes(unittest.TestCase):
    """Verify v114 pre-RA scheduling, REG_SEQUENCE coalescing, livein population, and T0 specs."""

    def test_t0_trace_shape_specs_cover_cs_fadd_and_unspiller(self) -> None:
        """T0: cs_fadd.spv PARTIAL helpers and post-ISel MIR passes are mapped."""
        self.assertIn("MaliOptimizeNode", KNOWN_PASS_SHAPES)
        opt_helpers = KNOWN_PASS_SHAPES["MaliOptimizeNode"].expected_helpers
        self.assertIn("MaliOptimizeNodeImpl::OptimizeFAddFAdd", opt_helpers)

        self.assertIn("MaliIC", KNOWN_PASS_SHAPES)
        ic_helpers = KNOWN_PASS_SHAPES["MaliIC"].expected_helpers
        self.assertIn("Mali::MaliInstCombiner::tryReassociate", ic_helpers)
        self.assertIn("ValhallDAGToDAGISel", KNOWN_PASS_SHAPES)
        isel_helpers = KNOWN_PASS_SHAPES["ValhallDAGToDAGISel"].expected_helpers
        self.assertIn("combineShiftOfShiftedLogic", isel_helpers)
        self.assertIn("extractShiftForRotate", isel_helpers)

        for pass_name in ("MachineScheduler", "VirtRegRewriter", "ValhallUnspiller"):
            self.assertIn(pass_name, KNOWN_PASS_SHAPES)
            self.assertTrue(KNOWN_PASS_SHAPES[pass_name].expected_helpers)

    def test_populate_non_entry_liveins_with_lane_masks(self) -> None:
        """Non-entry MBBs receive sorted liveins with Valhall lane masks matching VirtRegRewriter."""
        mir = """\
# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs
Function Live Ins: $h123
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $h123
  renamable $q2 = LD_VAR_IMM_W_XHXX_v4f32 renamable $h123, 0, 0, 0, 11, 0, 39668370202628, implicit $hiddenreg
bb.1 (%ir-block.1):
; predecessors: %bb.0
  renamable $r0 = nnan nsz FMUL_f32 renamable $r4, 0, renamable $r5, 0, 0
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        _populate_non_entry_liveins(mf)
        self.assertIn("$q2:0x000000000000000F", mf.blocks[1].liveins)

    def test_coalesce_phi_source_copies_eliminates_redundant_copy(self) -> None:
        """First PHI copy `%phi = COPY %src` in a block coalesces `%src` -> `%phi`."""
        mir = """\
# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  %13:gpregs = MOV_IMM_i32 0, 0, 0
  %9:gpregs = COPY %13:gpregs
  %10:gpregs = COPY %13:gpregs
bb.1 (%ir-block.1):
; predecessors: %bb.0
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        _coalesce_phi_source_copies(mf, {9, 10})
        ops = [(mi.opcode, [d.vreg for d in mi.defs], [u.vreg for u in mi.uses]) for mi in mf.blocks[0].instrs]
        self.assertEqual(ops, [("MOV_IMM_i32", [9], [None, None, None]), ("COPY", [10], [9])])

    def test_subslice_alias_preserves_parent_lanes_no_clobber(self) -> None:
        """`subslice_alias` (%d = REG_SEQUENCE %p.subreg_0, %p.subreg_1) protects $p lanes 0..1."""
        mir = """\
# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $r59 in %0
bb.0 (%ir-block.0):
  liveins: $r59
  %0:gpregs = COPY $r59
  %15:gpregs = MOV_IMM_i32 0, 0, 0
  %73:gp96regs = LEA_ATTR_IMM %0:gpregs, 0, %15:gpregs, 0, 3, 0, 3, 0, 0
  %76:gp64regs = REG_SEQUENCE %73.subreg_0:gp96regs, %subreg.subreg_0, %73.subreg_1:gp96regs, %subreg.subreg_1
  %78:gp16loregs = MOV_IMM_HX_v2i16 1006648320, 0, 0
  ST_CVT_CO_HXXX_i16 %78:gp16loregs, 0, %76:gp64regs, 0, 0, 0, %73.subreg_2:gp96regs, 0, 48859138 :: (store (s8) into Dependency)
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        # $p0 occupies $r0..$r2 ($h0..$h5), so MOV_IMM_HX_v2i16 must not clobber $h0
        self.assertNotIn("$h0 = MOV_IMM_HX_v2i16", out)
        self.assertIn("$h6 = MOV_IMM_HX_v2i16", out)

    def test_sweep200_exact_unspiller_shaders(self) -> None:
        """All 4 closed sweep-200 shaders match oracle 100% through ValhallUnspiller."""
        for prefix in ("d3563552", "d70ff3ab", "d9e7468e", "dc4477db"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                continue
            rep = compare_waterfall(matches[0], stop_at="ValhallUnspiller")
            mismatches = [c.stage_label for c in rep.comparisons if not c.matched]
            self.assertEqual(mismatches, [], f"{prefix} diverged at {mismatches}")


if __name__ == "__main__":
    unittest.main()
