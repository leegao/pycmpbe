"""Regression tests for Checkpoint v187: RAGreedy vreg ID parity, MIR bundles, and VirtRegRewriter snapshots."""
from __future__ import annotations

import unittest
from pathlib import Path

from mali_r54p3_cmpbe.cli import compare_waterfall
from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir

SWEEP_DIR = Path("shaders/sweep-200")


class TestV187MirBundles(unittest.TestCase):
    """Unit tests for MIR bundle syntax round-trip in mir_ir."""

    def test_bundle_parse_format_roundtrip(self) -> None:
        mir = """# *** IR Dump After RAGreedy (greedy) ***:
# Machine code for function test_fn: NoPHIs, TracksLiveness, TracksDebugUserValues
Function Live Ins: $r0

bb.0:
  undef %10.subreg_0:gp96regs = COPY %11.subreg_0:gp96regs {
    internal %10.subreg_2:gp96regs = COPY %11.subreg_2:gp96regs
  }
  %12:gpregs = COPY %10.subreg_0:gp96regs

# End machine code for function test_fn.
"""
        mf = parse_mir(mir)
        self.assertEqual(len(mf.blocks[0].instrs), 3)
        self.assertFalse(mf.blocks[0].instrs[0].bundled_with_pred)
        self.assertTrue(mf.blocks[0].instrs[0].bundled_with_succ)
        self.assertTrue(mf.blocks[0].instrs[1].bundled_with_pred)
        self.assertFalse(mf.blocks[0].instrs[1].bundled_with_succ)
        self.assertFalse(mf.blocks[0].instrs[2].bundled_with_pred)
        self.assertFalse(mf.blocks[0].instrs[2].bundled_with_succ)
        out = format_mir(mf)
        self.assertIn("undef %10.subreg_0:gp96regs = COPY %11.subreg_0:gp96regs {\n", out)
        self.assertIn("    internal %10.subreg_2:gp96regs = COPY %11.subreg_2:gp96regs\n  }\n", out)


class TestV187FullPassExactness(unittest.TestCase):
    """End-to-end 48/48 pass exactness checks for formerly shifted RAGreedy/VirtRegRewriter shaders."""

    def _run_waterfall(self, prefix: str):
        matches = list(SWEEP_DIR.glob(f"{prefix}*.spv"))
        if not matches:
            self.skipTest(f"Shader {prefix} not present in {SWEEP_DIR}")
        return compare_waterfall(
            str(matches[0]),
            stage="auto",
            start_from="mir",
            stop_at="ValhallUnspiller",
        )

    def test_vreg_numbering_and_bundle_shaders_48_of_48_exact(self) -> None:
        for prefix in ("d021cfe3", "d4834f07", "d4ff409e", "d0fb34a5", "d125b0d0"):
            with self.subTest(shader=prefix):
                rep = self._run_waterfall(prefix)
                diffs = [c.stage_label for c in rep.comparisons if not c.matched]
                self.assertEqual(diffs, [], f"{prefix} had unexpected diffs: {diffs}")

    def test_virt_reg_rewriter_snapshot_exact_before_stack_slot_coloring(self) -> None:
        rep = self._run_waterfall("d1295a47")
        vr = [c for c in rep.comparisons if "VirtRegRewriter" in c.stage_label][0]
        ssc = [c for c in rep.comparisons if "StackSlotColoring" in c.stage_label][0]
        unsp = [c for c in rep.comparisons if "ValhallUnspiller" in c.stage_label][0]
        self.assertTrue(vr.matched, "VirtRegRewriter should match before StackSlotColoring")
        self.assertTrue(ssc.matched, "StackSlotColoring should match")
        self.assertTrue(unsp.matched, "ValhallUnspiller should match")


if __name__ == "__main__":
    unittest.main()
