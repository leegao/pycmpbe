"""Checkpoint v117 unit tests: PHI-subreg coalescing, live-in super-reg kill
preservation, ValhallPreRASchedulingStrategy customTryCandidate depth/stall
gating, and end-to-end d792bf27 ValhallUnspiller parity.
"""

import glob
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    _coalesce_phi_source_copies,
    _coalesce_phi_subreg_copies,
    _eliminate_phis,
    _renumber_blocks,
    parse_mir,
    run_valhall_unspiller,
)


class TestV117Fixes(unittest.TestCase):
    def test_coalesce_phi_subreg_eliminates_edge_copy(self):
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h123 in %15, $h120 in %16
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $h123, $h120
  %15:gp16hiregs = COPY $h123
  %16:gp16loregs = COPY $h120
  %3:gp96regs = LD_VAR_IMM_W_XHXX_v3f32 %15:gp16hiregs, 0, 1, 0, 11, 0, 39668370201604
  %4:gpregs = MOV_IMM_i32 0, 0, 0
  BRANCH %4:gpregs, 0, %bb.2, 0, 237569
bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  %10:gpregs = nnan nsz FMA_f32 %3.subreg_1:gp96regs, 0, %3.subreg_1:gp96regs, 0, %3.subreg_0:gp96regs, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.0, %bb.1
  %9:gpregs = PHI %3.subreg_0:gp96regs, %bb.0, %10:gpregs, %bb.1
  %80:gp128regs = REG_SEQUENCE %4:gpregs, %subreg.subreg_0, %4:gpregs, %subreg.subreg_1, %4:gpregs, %subreg.subreg_2, %9:gpregs, %subreg.subreg_3
  BLEND_FRAG_TERM_XXXH_v4f32 %80:gp128regs, 0, $blenddescriptor0, 0, %bb.2, 0, %16:gp16loregs, 0, 24479883267, implicit %15:gp16hiregs :: (store (s8) into Dependency)
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        _renumber_blocks(mf)
        phi_vregs = _eliminate_phis(mf)
        _coalesce_phi_source_copies(mf, phi_vregs)
        _coalesce_phi_subreg_copies(mf, phi_vregs)
        self.assertNotIn(9, phi_vregs)
        # Edge copy in bb.0 must be eliminated; FMA in bb.1 must define %3.subreg_0
        bb0_copies = [m for m in mf.blocks[0].instrs if m.opcode == "COPY" and m.defs and m.defs[0].vreg == 9]
        self.assertEqual(bb0_copies, [])
        fma = [m for m in mf.blocks[1].instrs if m.opcode == "FMA_f32"][0]
        self.assertEqual(fma.defs[0].vreg, 3)
        self.assertEqual(fma.defs[0].subreg, "subreg_0")

    def test_pre_ra_preserves_order_on_branch_block_without_discard(self):
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h123 in %15
bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000); %bb.1(100.00%)
  liveins: $h123
  %15:gp16hiregs = COPY $h123
  VARYING_MODE_UPDATE implicit-def $hiddenreg
  %20:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %15:gp16hiregs, 0, 0, 0, 11, 0, 39668370194436, implicit $hiddenreg
  %3:gp96regs = LD_VAR_IMM_W_XHXX_v3f32 %15:gp16hiregs, 0, 1, 0, 11, 0, 39668370201604, implicit $hiddenreg
  %14:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gpregs = CSEL_f32 %20.subreg_1:gp64regs, 0, %20.subreg_1:gp64regs, 0, 0, 0, %20.subreg_1:gp64regs, 0, 235521
  %1:gpregs = CSEL_f32 %20.subreg_0:gp64regs, 0, %20.subreg_0:gp64regs, 0, 0, 0, %20.subreg_0:gp64regs, 0, 235521
  %25:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %2:gpregs, %subreg.subreg_1
  %89:gp64regs = TEX_DUAL_CONV_i64_i64 %25:gp64regs, 0, $ud1, 0, -7905542048231206906
  BRANCH %14:gpregs, 0, %bb.1, 0, 237569
bb.1 (%ir-block.1):
; predecessors: %bb.0
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertLess(ops.index("LD_VAR_IMM_W_XHXX_v3f32"), ops.index("TEX_DUAL_CONV_i64_i64"))
        self.assertIn("MOV_IMM_i32", ops)
        self.assertIn("CSEL_f32", ops)
        self.assertEqual(ops[-1], "BRANCH")

    def test_d792bf27_exact_at_valhall_unspiller(self):
        matches = glob.glob("shaders/sweep-200/d792bf27*.spv")
        if not matches:
            self.skipTest("sweep-200 corpus not present")
        report = compare_waterfall(matches[0], start_from="mir", stop_at="ValhallUnspiller")
        diffs = [c for c in report.comparisons if not c.matched]
        self.assertEqual(diffs, [], f"Expected 100% exact ValhallUnspiller on d792bf27, got {[d.stage_label for d in diffs]}")


if __name__ == "__main__":
    unittest.main()
