"""Unit tests for Checkpoint v115 fixes (ValhallExpandBlend multi-MRT, RAGreedy/killed, DiscardPathTracker, T0)."""

import glob
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import _schedule_region_pre_ra
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    MOD_FLOW_END,
    _mark_killed_flags,
    run_valhall_expand_blend,
    unpack_valhall_mods,
)
from mali_r54p3_cmpbe.verify.trace_shape import KNOWN_PASS_SHAPES


class TestV115Fixes(unittest.TestCase):
    """Verify v115 multi-MRT ValhallExpandBlend, DiscardPathTracker, killed flags, and T0 specs."""

    def test_t0_trace_shape_v115_specs(self) -> None:
        """T0: v115 decompiled RVAs and helpers are registered in KNOWN_PASS_SHAPES."""
        eb = KNOWN_PASS_SHAPES["ValhallExpandBlend"]
        self.assertEqual(eb.oracle_entry_rva, "0x1e63780")
        self.assertIn("ValhallExpandBlend::splitBasicBlock", eb.expected_helpers)

        rc = KNOWN_PASS_SHAPES["RegisterCoalescer"]
        self.assertEqual(rc.oracle_entry_rva, "0x281dbc0")
        self.assertIn("RegisterCoalescer::joinCopy", rc.expected_helpers)

        ms = KNOWN_PASS_SHAPES["MachineScheduler"]
        self.assertIn("DiscardPathTrackerBase::compareTrackedPaths", ms.expected_helpers)

        ra = KNOWN_PASS_SHAPES["RAGreedy"]
        self.assertEqual(ra.oracle_entry_rva, "0x2808940")
        self.assertIn("RAGreedy::enqueueImpl", ra.expected_helpers)
        self.assertIn("ValhallRegisterInfo::shouldEnableAllocationPriority", ra.expected_helpers)

    def test_expand_blend_multi_mrt_chain(self) -> None:
        """Multi-MRT ValhallExpandBlend chains non-final blends with 50/50 split and final with MOD_FLOW_END."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0, $h120 in %1

bb.0 (%ir-block.0):
  liveins: $h123, $h120
  %1:gp16loregs = COPY $h120
  %0:gp16hiregs = COPY $h123
  BLEND_FRAG_XXXH_v4f32 %10:gp128regs, 0, $blenddescriptor0, 0, 0, 0, %1:gp16loregs, 0, 52256770, implicit %0:gp16hiregs :: (store (s8) into Dependency)
  BLEND_FRAG_XXXH_v4f32 %11:gp128regs, 0, $blenddescriptor1, 0, 0, 0, %1:gp16loregs, 0, 52256770, implicit %0:gp16hiregs :: (store (s8) into Dependency)
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_expand_blend(mir)
        self.assertTrue(changed)
        mf = parse_mir(out)
        self.assertEqual([bb.mbb_id for bb in mf.blocks], [0, 1, 2, 3])

        # bb.0: non-final blend targeting %bb.2, no MOD_FLOW_END, 50/50 successors
        bb0, bb1, bb2, bb3 = mf.blocks
        self.assertEqual(bb0.instrs[-1].opcode, "BLEND_FRAG_TERM_XXXH_v4f32")
        self.assertEqual(bb0.instrs[-1].uses[4].text, "%bb.2")
        self.assertNotIn(MOD_FLOW_END, unpack_valhall_mods(bb0.instrs[-1].uses[8].imm))
        self.assertIn("%bb.2(0x40000000), %bb.1(0x40000000)", ", ".join(bb0.successors))

        # bb.1: non-final blend shader call (PSEUDO_CALL_BLEND_IND_i32) -> %bb.2
        self.assertEqual(bb1.ir_block, "%ir-block.0, address-taken")
        self.assertEqual(bb1.instrs[-1].opcode, "PSEUDO_CALL_BLEND_IND_i32")
        self.assertEqual(bb1.instrs[-1].uses[0].text, "$blenddescriptor0w1")
        self.assertIn("%bb.2(0x80000000)", bb1.successors[0])

        # bb.2: final blend targeting %bb.3, WITH MOD_FLOW_END, C_EOS erased
        self.assertEqual(bb2.ir_block, "%ir-block.0, address-taken")
        self.assertEqual(bb2.predecessors, ["%bb.0", "%bb.1"])
        self.assertEqual(len(bb2.instrs), 1)
        self.assertEqual(bb2.instrs[0].opcode, "BLEND_FRAG_TERM_XXXH_v4f32")
        self.assertEqual(bb2.instrs[0].uses[4].text, "%bb.3")
        self.assertIn(MOD_FLOW_END, unpack_valhall_mods(bb2.instrs[0].uses[8].imm))

        # bb.3: final blend shader call (PSEUDO_CALL_BLEND_IND_NORET_i32), no successors
        self.assertEqual(bb3.ir_block, "%ir-block.0, address-taken")
        self.assertEqual(bb3.predecessors, ["%bb.2"])
        self.assertEqual(bb3.successors, [])
        self.assertEqual(bb3.instrs[-1].opcode, "PSEUDO_CALL_BLEND_IND_NORET_i32")
        self.assertEqual(bb3.instrs[-1].uses[0].text, "$blenddescriptor1w1")

    def test_expand_blend_inserts_block_in_place(self) -> None:
        """Synthesized blend-call MBB is inserted immediately after its parent MBB, not at EOF."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0, $h120 in %1

bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $h123, $h120
  %1:gp16loregs = COPY $h120
  %0:gp16hiregs = COPY $h123
  BRANCH %2:gpregs, 0, %bb.2, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  BLEND_FRAG_XXXH_v4f32 %10:gp128regs, 0, $blenddescriptor0, 0, 0, 0, %1:gp16loregs, 0, 52256770, implicit %0:gp16hiregs :: (store (s8) into Dependency)
  C_EOS
bb.2 (%ir-block.2):
; predecessors: %bb.0
  C_EOS
# End machine code for function __start.
"""
        out, changed = run_valhall_expand_blend(mir)
        self.assertTrue(changed)
        mf = parse_mir(out)
        # %bb.3 must be inserted right after %bb.1 (before %bb.2)
        self.assertEqual([bb.mbb_id for bb in mf.blocks], [0, 1, 3, 2])

    def test_discard_path_tracker_earliest_discard_priority(self) -> None:
        """DiscardPathTracker prioritizes work feeding an earlier DISCARD over a later DISCARD."""
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
bb.0 (%ir-block.0):
  %10:gpregs = LD_PKA_i32 $ur1, 0, $ur0, 0, 0
  %11:gpregs = LD_PKA_i32 $ur2, 0, $ur0, 0, 0
  %12:gpregs = FMUL_f32 %10:gpregs, 0, %10:gpregs, 0, 0
  DISCARD_f32 %12:gpregs, 0, 0, 0, 124929 :: (store (s8) into Dependency)
  %13:gpregs = FMUL_f32 %11:gpregs, 0, %11:gpregs, 0, 0
  DISCARD_f32 %13:gpregs, 0, 0, 0, 124929 :: (store (s8) into Dependency)
  C_EOS
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        sched = _schedule_region_pre_ra(mf.blocks[0].instrs)
        # First DISCARD's producer (%10 -> %12) must complete before the second DISCARD (%13)
        pos_d1 = next(i for i, mi in enumerate(sched) if mi.opcode == "DISCARD_f32" and mi.uses[0].vreg == 12)
        pos_d2 = next(i for i, mi in enumerate(sched) if mi.opcode == "DISCARD_f32" and mi.uses[0].vreg == 13)
        pos_ld1 = next(i for i, mi in enumerate(sched) if mi.defs and mi.defs[0].vreg == 10)
        self.assertLess(pos_ld1, pos_d1)
        self.assertLess(pos_d1, pos_d2)

    def test_killed_flags_multi_subreg_and_whole_vector(self) -> None:
        """_mark_killed_flags suppresses duplicate killed on multi-subreg uses and active $q lanes."""
        mir = """# Machine code for function __start: TracksLiveness, NoVRegs
bb.0 (%ir-block.0):
  renamable $r0 = MOV_IMM_i32 1, 0, 0
  renamable $r1 = MOV_IMM_i32 2, 0, 0
  renamable $r2 = MOV_IMM_i32 3, 0, 0
  renamable $r3 = FMUL_f32 renamable $r1, 0, renamable $r0, 0, 0
  ST_CVT_CO_i128 renamable $q0, 0, renamable $r2, 0, 0
# End machine code for function __start.
"""
        mf = parse_mir(mir)
        _mark_killed_flags(mf)
        fmul = mf.blocks[0].instrs[3]
        # $r1 and $r0 are still needed by the whole-vector $q0 use in ST_CVT_CO_i128
        self.assertFalse(fmul.uses[0].is_kill)
        self.assertFalse(fmul.uses[2].is_kill)

    def test_sweep200_v115_closed_shaders(self) -> None:
        """End-to-end exactness on newly closed v115 ValhallUnspiller and ValhallExpandBlend shaders."""
        for prefix in ("d272acbc", "deefe18d"):
            paths = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            self.assertTrue(paths, f"Missing shader {prefix}")
            rep = compare_waterfall(paths[0], stop_at="ValhallUnspiller")
            ms = next(c for c in rep.comparisons if c.pass_name == "MachineScheduler")
            self.assertTrue(ms.matched, f"{prefix} diverged before/at MachineScheduler")
            last = rep.comparisons[-1]
            self.assertEqual(last.pass_name, "ValhallUnspiller")
            self.assertEqual(
                len(last.py_text.splitlines()),
                len(last.oracle_text.splitlines()),
                f"{prefix} ValhallUnspiller line count diverged",
            )
            self.assertEqual(
                last.py_text.count("stack."),
                last.oracle_text.count("stack."),
                f"{prefix} ValhallUnspiller spill-slot count diverged",
            )

        for prefix in ("d114e15c", "dcd9a220", "d8dc896d"):
            paths = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            self.assertTrue(paths, f"Missing shader {prefix}")
            rep = compare_waterfall(paths[0], stop_at="ValhallExpandBlend")
            last = rep.comparisons[-1]
            self.assertEqual(last.pass_name, "ValhallExpandBlend")
            self.assertTrue(last.matched, f"{prefix} diverged at {last.pass_name}")


if __name__ == "__main__":
    unittest.main()
