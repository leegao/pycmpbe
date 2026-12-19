"""Unit tests for Checkpoint v123 fixes.

Covers:
  1. Exact `valhall-presched-*` cl::opt defaults extracted from libGLES_mali.so (0x24d2804).
  2. `!tbaa` / `invariant load` / `addrspace` alias disambiguation (`_mem_ops_may_alias`).
  3. `compute_tex_sched_rank` (0x1f9e4e0) and pairwise `compare_tex_sched_rank` (0x1fa0290).
  4. Single-live-lane `halfreg_1` / `subreg_1` REG_SEQUENCE coalescing (`post_ra_passes.py`).
  5. `inplace_overwrite` (INSERT_SUBREG-style REG_SEQUENCE) coalescing (`post_ra_passes.py`).
  6. `InlineSpiller` FrameObject + STORE_i*/LOAD_i* emission activating `ValhallUnspiller`.
"""
from __future__ import annotations

import unittest

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import (
    VALHALL_PRESCHED_LOAD_LATENCY,
    VALHALL_PRESCHED_LOW_RP_FACTOR,
    VALHALL_PRESCHED_LOW_RP_LIMIT,
    VALHALL_PRESCHED_TEX_REG_LIMIT,
    VALHALL_PRESCHED_TEX_REGION_SIZE_LIMIT,
    VALHALL_PRESCHED_TEX_ROOT_FACTOR,
    VALHALL_PRESCHED_TEX_RP_FACTOR,
    VALHALL_PRESCHED_TEXSINGLE_LATENCY,
    VALHALL_PRESCHED_VARYING_LOW_RP_FACTOR,
    _mem_ops_may_alias,
    compare_tex_sched_rank,
    compute_tex_sched_rank,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineInstr, parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_unspiller


class TestV123SchedulerConstantsAndAlias(unittest.TestCase):
    def test_presched_cl_opt_defaults(self) -> None:
        self.assertAlmostEqual(VALHALL_PRESCHED_LOW_RP_FACTOR, 0.4, places=5)
        self.assertAlmostEqual(VALHALL_PRESCHED_VARYING_LOW_RP_FACTOR, 0.8, places=5)
        self.assertEqual(VALHALL_PRESCHED_TEX_ROOT_FACTOR, 11)
        self.assertEqual(VALHALL_PRESCHED_TEX_REGION_SIZE_LIMIT, 400)
        self.assertEqual(VALHALL_PRESCHED_TEX_REG_LIMIT, 128)
        self.assertAlmostEqual(VALHALL_PRESCHED_TEX_RP_FACTOR, 3.0, places=5)
        self.assertEqual(VALHALL_PRESCHED_TEXSINGLE_LATENCY, 5)
        self.assertEqual(VALHALL_PRESCHED_LOAD_LATENCY, 5)
        self.assertAlmostEqual(VALHALL_PRESCHED_LOW_RP_LIMIT, 51.2, places=3)

    def test_mem_ops_may_alias_tbaa_and_invariant(self) -> None:
        ld_inv = MachineInstr(
            opcode="LOAD_i32",
            mem_operands="(invariant load (s32) from %ir.p, addrspace 1)",
        )
        st_a = MachineInstr(
            opcode="ST_CVT_CO_i128",
            mem_operands="(store (s128) into %ir.out0, !tbaa !57)",
        )
        st_b = MachineInstr(
            opcode="ST_CVT_CO_i128",
            mem_operands="(store (s128) into %ir.out1, !tbaa !59)",
        )
        st_a2 = MachineInstr(
            opcode="ST_CVT_CO_i128",
            mem_operands="(store (s128) into %ir.out0, !tbaa !57)",
        )
        self.assertFalse(_mem_ops_may_alias(ld_inv, st_a))
        self.assertFalse(_mem_ops_may_alias(st_a, ld_inv))
        self.assertFalse(_mem_ops_may_alias(st_a, st_b))
        self.assertTrue(_mem_ops_may_alias(st_a, st_a2))

    def test_compare_tex_sched_rank_semantics(self) -> None:
        # 0x1fa0290 lines 102-127: smaller positive rank wins; 0 ties with positive;
        # 0xffffffff loses to both 0 and positive.
        SINK = 0xFFFFFFFF
        self.assertEqual(compare_tex_sched_rank(2, 1), 1)   # try (1) beats cand (2)
        self.assertEqual(compare_tex_sched_rank(1, 2), -1)  # cand (1) beats try (2)
        self.assertEqual(compare_tex_sched_rank(2, 2), 0)   # tie
        self.assertEqual(compare_tex_sched_rank(0, 1), 0)   # 0 ties with positive
        self.assertEqual(compare_tex_sched_rank(1, 0), 0)   # positive ties with 0
        self.assertEqual(compare_tex_sched_rank(SINK, 1), 1)   # positive beats sink
        self.assertEqual(compare_tex_sched_rank(SINK, 0), 1)   # 0 beats sink
        self.assertEqual(compare_tex_sched_rank(1, SINK), -1)  # sink loses to positive
        self.assertEqual(compare_tex_sched_rank(0, SINK), -1)  # sink loses to 0

    def test_compute_tex_sched_rank_gating(self) -> None:
        mir = """# Machine code for function main: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0

bb.0 (%ir-block.0):
  liveins: $h123
  %0:gp16hiregs = COPY $h123
  %1:gp64regs = LD_VAR_IMM_W_XHXX_v2f32 %0:gp16hiregs, 0, 0, 0, 0
  %2:gp128regs = TEX_SINGLE_CONV_i128_i64 %1:gp64regs, 0, $ud0, 0, 0
  RET
# End machine code for function main.
"""
        mf = parse_mir(mir)
        instrs = mf.blocks[0].instrs
        n = len(instrs)
        succs = {i: ({i + 1: 1} if i + 1 < n else {}) for i in range(n)}
        preds = {i: ({i - 1: 1} if i > 0 else {}) for i in range(n)}
        height = [n - 1 - i for i in range(n)]
        depth = list(range(n))
        # Below 128 half-regs and < 400 SUs -> gated off (returns None)
        self.assertIsNone(
            compute_tex_sched_rank(
                instrs, succs, preds, height, depth, {}, has_blend_term=False, max_rp_halfregs=32
            )
        )
        # Above 128 half-regs -> activates and assigns positive rank to TEX chain
        ranks = compute_tex_sched_rank(
            instrs, succs, preds, height, depth, {2: 8, 1: 2}, has_blend_term=False, max_rp_halfregs=132
        )
        self.assertIsNotNone(ranks)
        self.assertEqual(len(ranks), n)
        self.assertGreater(ranks[2], 0)
        self.assertNotEqual(ranks[2], 0xFFFFFFFF)


class TestV123PostRACoalescingAndSpilling(unittest.TestCase):
    def test_halfreg_1_single_live_lane_coalescing(self) -> None:
        mir = """# Machine code for function main: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0

bb.0 (%ir-block.0):
  liveins: $h123
  %0:gp16hiregs = COPY $h123
  %1:gp16loregs = IMPLICIT_DEF
  %2:gpregs = REG_SEQUENCE %1:gp16loregs, %subreg.halfreg_0, %0:gp16hiregs, %subreg.halfreg_1
  %3:gpregs = RSHIFT_AND_i32 %2:gpregs, 0, 16, 0, 65535, 0, 0
  $r0 = COPY %3:gpregs
  RET implicit $r0
# End machine code for function main.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        # %0 ($h123) in halfreg_1 coalesces directly into $r61 (123 // 2 == 61) with no $h1 = COPY $h123
        self.assertNotIn("COPY renamable $h123", out)
        self.assertIn("RSHIFT_AND_i32 renamable $r61", out)

    def test_inplace_overwrite_reg_sequence_coalescing(self) -> None:
        mir = """# Machine code for function main: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0

bb.0 (%ir-block.0):
  liveins: $h123
  %0:gp16hiregs = COPY $h123
  %1:gp128regs = LD_VAR_IMM_W_XHXX_v4f32 %0:gp16hiregs, 0, 0, 0, 0
  %2:gpregs = MOV_IMM_i32 1065353216, 0, 0
  %3:gp128regs = REG_SEQUENCE %1.subreg_0:gp128regs, %subreg.subreg_0, %1.subreg_1:gp128regs, %subreg.subreg_1, %1.subreg_2:gp128regs, %subreg.subreg_2, %2:gpregs, %subreg.subreg_3
  $q0 = COPY %3:gp128regs
  RET implicit $q0
# End machine code for function main.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        # Only at most 1 lane COPY (subreg_3), never 3 redundant copies for subreg_0..2
        copy_lines = [ln for ln in out.splitlines() if " = COPY " in ln]
        self.assertLessEqual(len(copy_lines), 1)

    def test_inline_spiller_emits_frame_object_when_regs_exhausted(self) -> None:
        # Create 65 simultaneously live 32-bit vregs to exhaust the 60-register GP file.
        lines = [
            "# Machine code for function main: IsSSA, TracksLiveness",
            "",
            "bb.0 (%ir-block.0):",
            "  successors: %bb.1(0x80000000)",
        ]
        for i in range(65):
            lines.append(f"  %{i}:gpregs = MOV_IMM_i32 {i}, 0, 0")
        lines.append("  BRANCH %bb.1")
        lines.append("")
        lines.append("bb.1 (%ir-block.1):")
        # Keep all 65 live across bb.0 -> bb.1 so MachineScheduler cannot fold their live ranges
        acc = 0
        next_v = 65
        for i in range(1, 65):
            lines.append(f"  %{next_v}:gpregs = IADD_u32 %{acc}:gpregs, 0, %{i}:gpregs, 0, 0")
            acc = next_v
            next_v += 1
        lines.append(f"  $r0 = COPY %{acc}:gpregs")
        lines.append("  C_EOS")
        lines.append("# End machine code for function main.")
        out, changed = run_valhall_unspiller("\n".join(lines) + "\n")
        self.assertTrue(changed)
        self.assertIn("Frame Objects:", out)
        self.assertIn("fi#4: size=4, align=4, at location [SP]", out)
        self.assertIn("fi#0: size=4, align=4, at location [SP]", out)
        self.assertIn("STORE_i32", out)
        self.assertIn("LOAD_i32", out)


if __name__ == "__main__":
    unittest.main()
