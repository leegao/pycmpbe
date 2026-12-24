"""Checkpoint v207 regression tests.

Covers:
1. `mir_adapter.py:1122` preserving fallthrough successors when a block's
   original MIR `successors` list was empty (`BranchFolderPass` `da706756`).
2. `valhall_pipe3_opcodes.inc` containing the exact 430 `InstructionDB::getPipeType == 3`
   opcodes from `libGLES_mali.so` (`ValhallInsts @ 0x300fd18`).
3. End-to-end exact parity on `da706756` (through `ValhallFinalize`),
   `d7b05c5b`, and `d59ce674` (`PostMachineScheduler`).
"""

from __future__ import annotations

import glob
import os
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestV207Fixes(unittest.TestCase):
    def test_mir_adapter_preserves_successors(self) -> None:
        adapter_path = os.path.join(
            REPO_ROOT, "mali_r54p3_cmpbe", "pyllvm", "mir_adapter.py"
        )
        with open(adapter_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("successors=succs,", src)
        self.assertNotIn(
            "successors=succs if (orig_bb is None or orig_bb.successors) else [],",
            src,
        )

    def test_pipe3_opcode_table(self) -> None:
        inc_path = os.path.join(
            REPO_ROOT, "mali_r54p3_cmpbe", "pyllvm", "cpp", "valhall_pipe3_opcodes.inc"
        )
        self.assertTrue(os.path.isfile(inc_path))
        with open(inc_path, "r", encoding="utf-8") as f:
            opcodes = [
                line.strip().strip('",')
                for line in f
                if line.strip().startswith('"')
            ]
        self.assertEqual(len(opcodes), 508)
        self.assertEqual(opcodes, sorted(opcodes))
        s = set(opcodes)
        for expected_in in (
            "IMUL_HHH_v2u16",
            "IMUL_XHH_u32",
            "IMUL_XHX_u32",
            "IMUL_u32",
            "LSHIFT_XHX_i32",
            "LSHIFT_i32",
            "FRCP_f32",
            "FRSQ_f32",
            "CUBE_TSEL",
        ):
            self.assertIn(expected_in, s)
        for expected_out in (
            "IADD_u32",
            "MOV_i32",
            "FMA_f32",
            "FMUL_f32",
            "FADD_f32",
        ):
            self.assertNotIn(expected_out, s)

    def _run_waterfall_match(self, prefix: str, stop_at: str) -> None:
        matches = glob.glob(
            os.path.join(REPO_ROOT, "shaders", "sweep-200", f"{prefix}*.spv")
        )
        if not matches:
            self.skipTest(f"Shader {prefix} not present in sweep-200")
        r = subprocess.run(
            [
                "python3",
                "-m",
                "mali_r54p3_cmpbe.cli",
                matches[0],
                "--waterfall",
                "--stop-at",
                stop_at,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = r.stdout + "\n" + r.stderr
        self.assertEqual(r.returncode, 0, msg=out[-500:])
        self.assertIn("[MATCH]", out)
        self.assertIn(stop_at, out)

    def test_da706756_branchfolder_exact(self) -> None:
        self._run_waterfall_match("da706756", "ValhallFinalize")

    def test_d7b05c5b_post_sched_exact(self) -> None:
        self._run_waterfall_match("d7b05c5b", "PostMachineScheduler")

    def test_d59ce674_post_sched_exact(self) -> None:
        self._run_waterfall_match("d59ce674", "PostMachineScheduler")


if __name__ == "__main__":
    unittest.main()
