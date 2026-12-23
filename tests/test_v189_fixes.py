"""Regression tests for Checkpoint v189 fixes.

Covers:
1. `_MRIUseOrderTracker` + C++ `mir_bridge.cpp` `MRI` use-list restoration (`use_seq`):
   - RPO `max_def` seeding (`ValhallDAGToDAGISel`)
   - Preservation across `MachineSinking` / block moves
   - Eliminated-def rewrite ordering (`ValhallMachineOptimizeNode` & `ValhallPropagateOutputModifiers`)
   - Opcode-changing replacement fresh `use_seq` (`ValhallPeepholeOptimizer` `CSEL_u32 -> CSEL_f32`)
   - `C_PyLLVMOperand.use_seq` FFI field + `encode_machine_function` propagation
2. `ValhallTexCombine` (`0x1fa39c0`, `FindTexRec` `0x1fa8c90`, `TexCandidate::operator<` `0x1faa800`):
   - Per-coordinate grouping + `UncombinedTexs` visit ordering
   - `FindTexRec` `DISCARD*` backward dependency ID sorting (`[] < [1]` and `[2] < [3]`)
3. `MachineCSE` (`0x2786490` + `_compute_approx_block_freqs`):
   - Exact mass-conserving Gauss-Seidel block frequencies with self-loops (no double-division)
   - LIFO DomTree worklist order (`reversed(children[bi])`) in `_pre_cse_dfs`
"""

from __future__ import annotations

import ctypes
import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
    parse_mir,
)
from mali_r54p3_cmpbe.mir_passes.pipeline import _MRIUseOrderTracker
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _compute_approx_block_freqs,
    run_machine_cse,
    run_valhall_tex_combine,
)
from mali_r54p3_cmpbe.pyllvm.ffi import C_PyLLVMOperand
from mali_r54p3_cmpbe.pyllvm.mir_adapter import encode_machine_function


class TestV189MRIUseOrderTracker(unittest.TestCase):
    def test_ffi_operand_has_use_seq(self):
        field_names = [name for name, _ in C_PyLLVMOperand._fields_]
        self.assertIn("use_seq", field_names)
        op = C_PyLLVMOperand(use_seq=42)
        self.assertEqual(op.use_seq, 42)

    def test_encode_machine_function_propagates_use_seq(self):
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = IADD_u32 %0:gpregs, 0, %0:gpregs, 0, 0
  RET

# End machine code for function main.
"""
        mf = parse_mir(mir)
        mf.blocks[0].instrs[1].uses[0].use_seq = 17
        mf.blocks[0].instrs[1].uses[2].use_seq = 9
        enc = encode_machine_function(mf)
        seqs = [op.use_seq for op in enc.flat_operands if op.use_seq != 0]
        self.assertEqual(seqs, [17, 9])

    def test_tracker_rpo_max_def_seeding_and_opcode_replacement(self):
        # bb.2 has higher max_def (%200) than bb.1 (%100), even though bb.1 has exported %5.
        mir0 = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  BRANCH %0:gpregs, 0, %bb.1, 0, 0
  JUMP_LOCAL -1, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
  %100:gpregs = IADD_u32 %0:gpregs, 0, 1, 0, 0
  %5:gpregs = CSEL_u32 %100:gpregs, 0, 0, 0, %100:gpregs, 0, %0:gpregs, 0, 94209
  RET

bb.2 (%ir-block.2):
  %200:gpregs = IADD_u32 %0:gpregs, 0, 2, 0, 0
  RET

# End machine code for function main.
"""
        tracker = _MRIUseOrderTracker()
        tracker.seed(mir0)
        order0 = tracker.export_for_mir(mir0)
        # bb.1 (max_def=100) was emitted before bb.2 (max_def=200), so bb.1's uses have smaller seq.
        self.assertLess(order0[(1, 0, 0)], order0[(2, 0, 0)])

        # Simulate ValhallPeepholeOptimizer replacing CSEL_u32 with CSEL_f32 (same def %5, new opcode).
        mir1 = mir0.replace(
            "%5:gpregs = CSEL_u32 %100:gpregs, 0, 0, 0, %100:gpregs, 0, %0:gpregs, 0, 94209",
            "%5:gpregs = CSEL_f32 %100:gpregs, 0, %100:gpregs, 0, %0:gpregs, 0, %100:gpregs, 0, 235521",
        )
        tracker.update(mir1)
        order1 = tracker.export_for_mir(mir1)
        # The newly built CSEL_f32 uses of %0 must have fresher (higher) seq than bb.2's IADD_u32.
        self.assertGreater(order1[(1, 1, 4)], order1[(2, 0, 0)])


class TestV189ValhallTexCombine(unittest.TestCase):
    def test_uncombined_texs_coord_group_order_and_discard_sort(self):
        # Coord %10 has two TEX_SINGLE_CONV separated by DISCARD_f32:
        # L1 (%13) feeds DISCARD_f32 -> discard_ids=(1,), L2 (%14) does not -> discard_ids=().
        # Oracle TexCandidate::operator< sorts () < (1,), so %14 is narrowed BEFORE %13.
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 536936453, 0, 0
  %2:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1
  %10:gp64regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1
  %13:gp128regs = TEX_SINGLE_CONV_i128_i64 %10:gp64regs, 0, %2:gp64regs, 0, 45099082106884
  %15:gpregs = COPY %13.subreg_3:gp128regs
  DISCARD_f32 %15:gpregs, 0, %0:gpregs, 0, 227329
  %14:gp128regs = TEX_SINGLE_CONV_i128_i64 %10:gp64regs, 0, %2:gp64regs, 0, 45099082106884
  %16:gpregs = COPY %14.subreg_1:gp128regs
  RET

# End machine code for function main.
"""
        out, changed = run_valhall_tex_combine(mir, bundled=False)
        self.assertTrue(changed)
        tex_lines = [l.strip() for l in out.splitlines() if "TEX_SINGLE_CONV_" in l]
        self.assertEqual(len(tex_lines), 2)
        # %14 (second line) gets %17, %13 (first line) gets %18 because () < (1,).
        self.assertTrue(tex_lines[0].startswith("%18:gpregs = TEX_SINGLE_CONV_i32_i64"))
        self.assertTrue(tex_lines[1].startswith("%17:gpregs = TEX_SINGLE_CONV_i32_i64"))

    def test_two_discards_preserve_ascending_discard_id_order(self):
        # Both TEX_SINGLE_CONV feed distinct DISCARD_f32 instructions:
        # First TEX feeds DISCARD #1 -> (1,), second TEX feeds DISCARD #2 -> (2,).
        # Since (1,) < (2,), first TEX gets the lower vreg ID.
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = MOV_IMM_i32 536936453, 0, 0
  %2:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1
  %10:gp64regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1
  %13:gp128regs = TEX_SINGLE_CONV_i128_i64 %10:gp64regs, 0, %2:gp64regs, 0, 45099082106884
  %15:gpregs = COPY %13.subreg_0:gp128regs
  DISCARD_f32 %15:gpregs, 0, %0:gpregs, 0, 94209
  %14:gp128regs = TEX_SINGLE_CONV_i128_i64 %10:gp64regs, 0, %2:gp64regs, 0, 45099082106884
  %16:gpregs = COPY %14.subreg_0:gp128regs
  DISCARD_f32 %16:gpregs, 0, %0:gpregs, 0, 94209
  RET

# End machine code for function main.
"""
        out, changed = run_valhall_tex_combine(mir, bundled=False)
        self.assertTrue(changed)
        tex_lines = [l.strip() for l in out.splitlines() if "TEX_SINGLE_CONV_" in l]
        self.assertEqual(len(tex_lines), 2)
        self.assertTrue(tex_lines[0].startswith("%17:gpregs = TEX_SINGLE_CONV_i32_i64"))
        self.assertTrue(tex_lines[1].startswith("%18:gpregs = TEX_SINGLE_CONV_i32_i64"))


class TestV189MachineCSE(unittest.TestCase):
    def test_block_freqs_conserve_mass_with_self_loop(self):
        # bb.0 -> bb.1 (self-loop 96.88%, exit to bb.2 3.12%) -> bb.2 (50% bb.3, 50% bb.4)
        # Exact mass conservation: freq(bb.2) == 1.0, freq(bb.3) + freq(bb.4) == 1.0.
        mf = MachineFunction(name="f")
        mf.blocks = [
            MachineBasicBlock(mbb_id=0, successors=["%bb.1(0x80000000)"]),
            MachineBasicBlock(mbb_id=1, successors=["%bb.1(0x7c000000)", "%bb.2(0x04000000)"]),
            MachineBasicBlock(mbb_id=2, successors=["%bb.3(0x40000000)", "%bb.4(0x40000000)"]),
            MachineBasicBlock(mbb_id=3, successors=[]),
            MachineBasicBlock(mbb_id=4, successors=[]),
        ]
        succs = {0: [1], 1: [1, 2], 2: [3, 4], 3: [], 4: []}
        doms = {0: {0}, 1: {0, 1}, 2: {0, 1, 2}, 3: {0, 1, 2, 3}, 4: {0, 1, 2, 4}}
        freq = _compute_approx_block_freqs(mf, succs, doms)
        self.assertAlmostEqual(freq[1], 32.0, places=4)
        self.assertAlmostEqual(freq[2], 1.0, places=6)
        self.assertAlmostEqual(freq[3] + freq[4], freq[2], places=6)

    def test_pre_cse_lifo_worklist_hoists_inner_diamond_before_outer(self):
        # Outer diamond: bb.0 -> {bb.1, bb.2} -> bb.3; Inner diamond: bb.3 -> {bb.4, bb.5} -> bb.6.
        # Identical FMA_f32 in bb.1, bb.4, bb.5.
        # LIFO worklist visits bb.3 subtree (bb.5, bb.4) first -> hoists %10 to bb.3,
        # then visits bb.1 -> hoists %11 to bb.0, and Phase 2 CSEs all with %11.
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000)
  %0:gpregs = MOV_IMM_i32 1, 0, 0
  %1:gpregs = MOV_IMM_i32 2, 0, 0
  %2:gpregs = MOV_IMM_i32 3, 0, 0
  BRANCH %0:gpregs, 0, %bb.1, 0, 0
  JUMP_LOCAL -1, 0, %bb.2, 0, 0

bb.1 (%ir-block.1):
  successors: %bb.3(0x80000000)
  %3:gpregs = FMA_f32 %0:gpregs, 0, %1:gpregs, 0, %2:gpregs, 0, 0
  JUMP_LOCAL -1, 0, %bb.3, 0, 0

bb.2 (%ir-block.2):
  successors: %bb.3(0x80000000)
  JUMP_LOCAL -1, 0, %bb.3, 0, 0

bb.3 (%ir-block.3):
  successors: %bb.4(0x40000000), %bb.5(0x40000000)
  BRANCH %0:gpregs, 0, %bb.4, 0, 0
  JUMP_LOCAL -1, 0, %bb.5, 0, 0

bb.4 (%ir-block.4):
  successors: %bb.6(0x80000000)
  %4:gpregs = FMA_f32 %0:gpregs, 0, %1:gpregs, 0, %2:gpregs, 0, 0
  JUMP_LOCAL -1, 0, %bb.6, 0, 0

bb.5 (%ir-block.5):
  successors: %bb.6(0x80000000)
  %5:gpregs = FMA_f32 %0:gpregs, 0, %1:gpregs, 0, %2:gpregs, 0, 0
  JUMP_LOCAL -1, 0, %bb.6, 0, 0

bb.6 (%ir-block.6):
  successors: %bb.0(0x7c000000), %bb.7(0x04000000)
  BRANCH %0:gpregs, 0, %bb.0, 0, 0
  JUMP_LOCAL -1, 0, %bb.7, 0, 0

bb.7 (%ir-block.7):
  RET

# End machine code for function main.
"""
        out, changed = run_machine_cse(mir)
        self.assertTrue(changed)
        # First hoist (bb.4 + bb.5 -> bb.3) allocates %6; second hoist (bb.3 + bb.1 -> bb.0) allocates %7.
        self.assertIn("%7:gpregs = FMA_f32", out)
        self.assertNotIn("%6:gpregs = FMA_f32", out)


if __name__ == "__main__":
    unittest.main()
