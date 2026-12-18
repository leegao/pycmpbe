"""Regression tests for Checkpoint v128 fixes.

Covers:
1. `RegisterCoalescer` Stage 1b (`PHIElimination` `%dst = COPY %phi_tmp` coalescing
   before Stage 2) and unified program-order Stage 3 worklist (`d021cfe3`, `d0fb34a5`,
   and `d1295a47` 100% bit-exact at `RegisterCoalescer`).
2. `RegisterCoalescer` `JoinVals` same-source COPY non-interference across blocks.
3. `MachineLICMBase` `MRI->clearKillFlags` on hoisted def uses and `MayCSE` skipping
   `mayLoad` (`LD_PKA_*`) loads (`d59ce674` 100% bit-exact through `MachineLICMBase`).
4. `MachineScheduler` bidirectional `BotReady` leaf placement in mixed non-TEX `BRANCH`
   blocks and `gp192regs` pressure sinking in `JUMP_LOCAL` blocks (`d021cfe3 bb.4/bb.7`,
   `d1295a47 bb.2`, `d2557752 bb.2/bb.4` exact, with zero regressions on `d125b0d0`,
   `d792bf27`, `deefe18d`, `d0625ed6`).
"""

from __future__ import annotations

from pathlib import Path
import unittest

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_register_coalescer


SWEEP200_DIR = Path(__file__).resolve().parent.parent / "shaders" / "sweep-200"


def _extract_bb(mir_text: str, bb_name: str) -> str:
    out: list[str] = []
    in_bb = False
    for line in mir_text.splitlines():
        if line.startswith("bb."):
            in_bb = line.startswith(bb_name + " ") or line.startswith(bb_name + ":")
        if in_bb:
            out.append(line)
    return "\n".join(out)


class TestV128Fixes(unittest.TestCase):
    def test_joinvals_same_source_copy_coalescing(self) -> None:
        """Multiple `%dst = COPY %src` defs across blocks define the same VNInfo and coalesce."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $r0, $r1
  %0:gpregs = LD_PKA_i32 $ur0, 0, $ur8, 0, 0
  %1:gpregs = COPY $r1
  BRANCH %1:gpregs, 0, %bb.2, 0, 0
bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.3(0x80000000); %bb.3(100.00%)
  %2:gpregs = COPY %0:gpregs
  JUMP_LOCAL -1, 0, %bb.3, 0, 0
bb.2 (%ir-block.2):
; predecessors: %bb.0
  successors: %bb.3(0x80000000); %bb.3(100.00%)
  %2:gpregs = COPY %0:gpregs
bb.3 (%ir-block.3):
; predecessors: %bb.1, %bb.2
  %3:gpregs = FADD_f32 %2:gpregs, 0, %0:gpregs, 0, 0
  C_EOS
# End machine code for function __start."""
        rendered, changed = run_register_coalescer(mir)
        self.assertTrue(changed)
        self.assertNotIn("%2:gpregs = COPY %0:gpregs", rendered)
        self.assertIn("FADD_f32 %2:gpregs, 0, %2:gpregs", rendered)

    def test_machine_scheduler_mixed_branch_bot_leaf(self) -> None:
        """Mixed non-TEX BRANCH block preserves NodeOrder and places trailing root leaf before BRANCH."""
        mir = """# Machine code for function __start: TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x50000000), %bb.2(0x30000000); %bb.1(62.50%), %bb.2(37.50%)
  %131:gpregs = LD_PKA_i32 $ur15, 0, $ur8, 0, 0
  %1186:gpregs = nnan nsz FADD_f32 %11:gpregs, 0, %131:gpregs, 0, 0
  %134:gp128regs = LD_PKA_i128 $ur16, 0, $ur8, 0, 0
  %16:gpregs = LD_PKA_i32 $ur17, 0, $ur8, 0, 0
  %1010.subreg_0:gp192regs = MOV_IMM_i32 1065353216, 0, 0
  %145:gpregs = FCMP_f32 %16:gpregs, 0, 1065353216, 0, 117151746
  BRANCH %145:gpregs, 0, %bb.2, 0, 0
# End machine code for function __start."""
        mf = parse_mir(mir)
        schedule_pre_ra_function(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertEqual(
            ops,
            [
                "LD_PKA_i32",
                "FADD_f32",
                "LD_PKA_i128",
                "LD_PKA_i32",
                "FCMP_f32",
                "MOV_IMM_i32",
                "BRANCH",
            ],
        )

    def test_d021cfe3_register_coalescer_exact_and_ms_bb4_bb7_exact(self) -> None:
        """d021cfe3 matches oracle 100% at RegisterCoalescer and in MachineScheduler bb.4/bb.7."""
        spv = next(SWEEP200_DIR.glob("d021cfe3*.spv"))
        res = compare_waterfall(spv, stop_at="MachineScheduler")
        rc = [c for c in res.comparisons if c.pass_name == "RegisterCoalescer"][0]
        self.assertTrue(rc.matched, "d021cfe3 RegisterCoalescer must be 100% bit-exact")
        ms = res.target_comparison
        self.assertEqual(_extract_bb(ms.py_text, "bb.4"), _extract_bb(ms.oracle_text, "bb.4"))
        self.assertEqual(_extract_bb(ms.py_text, "bb.7"), _extract_bb(ms.oracle_text, "bb.7"))

    def test_d0fb34a5_register_coalescer_exact_and_ms_bb4_exact(self) -> None:
        """d0fb34a5 matches oracle 100% at RegisterCoalescer (1,159L) and MachineScheduler bb.4."""
        spv = next(SWEEP200_DIR.glob("d0fb34a5*.spv"))
        res = compare_waterfall(spv, stop_at="MachineScheduler")
        rc = [c for c in res.comparisons if c.pass_name == "RegisterCoalescer"][0]
        self.assertTrue(rc.matched, "d0fb34a5 RegisterCoalescer must be 100% bit-exact")
        ms = res.target_comparison
        self.assertEqual(_extract_bb(ms.py_text, "bb.4"), _extract_bb(ms.oracle_text, "bb.4"))

    def test_d1295a47_register_coalescer_exact_and_ms_bb2_exact(self) -> None:
        """d1295a47 matches oracle 100% at RegisterCoalescer and MachineScheduler bb.2."""
        spv = next(SWEEP200_DIR.glob("d1295a47*.spv"))
        res = compare_waterfall(spv, stop_at="MachineScheduler")
        rc = [c for c in res.comparisons if c.pass_name == "RegisterCoalescer"][0]
        self.assertTrue(rc.matched, "d1295a47 RegisterCoalescer must be 100% bit-exact")
        ms = res.target_comparison
        self.assertEqual(_extract_bb(ms.py_text, "bb.2"), _extract_bb(ms.oracle_text, "bb.2"))

    def test_d59ce674_machine_licm_base_exact(self) -> None:
        """d59ce674 passes MachineLICMBase 100% bit-exact (advancing to MachineCSE occ=2)."""
        spv = next(SWEEP200_DIR.glob("d59ce674*.spv"))
        res = compare_waterfall(spv, stop_at="MachineLICMBase")
        self.assertTrue(res.is_exact, f"d59ce674 diverged at {res.first_divergence}")


if __name__ == "__main__":
    unittest.main()
