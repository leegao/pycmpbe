"""Unit and oracle-parity tests for pyllvm (real upstream LLVM 15 CodeGen FFI)."""

from __future__ import annotations

import glob
import json
from pathlib import Path
import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
from mali_r54p3_cmpbe.pyllvm import (
    PYLLVM_ABI_VERSION,
    PyLLVMError,
    llvm_version,
    load_lib,
    query_reg_info,
    roundtrip_mir_llvm15,
    run_live_intervals_llvm15,
    run_machine_scheduler_llvm15,
)


_SAMPLE_MIR = """\
# Machine code for function frag_main: NoPHIs, TracksLiveness
Function Live Ins: $r0, $r1

bb.0 (%ir-block.0):
  liveins: $r0, $r1
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = FADD_f32 %0, %1
  %3:gpregs = FMUL_f32 %2, %0
  %4:gp128regs = IMPLICIT_DEF
  %4.subreg_0:gp128regs = COPY %2
  %4.subreg_1:gp128regs = COPY %3
  %5:gpregs = FMA_f32 %4.subreg_0, %4.subreg_1, %1
  $r0 = COPY %5
  C_EOS implicit $r0
"""


class TestPyLLVMCore(unittest.TestCase):
    def test_abi_and_llvm_version(self) -> None:
        lib = load_lib()
        self.assertEqual(int(lib.pyllvm_abi_version()), PYLLVM_ABI_VERSION)
        ver = llvm_version()
        self.assertTrue(ver.startswith("15."), f"Expected LLVM 15.x, got {ver}")

    def test_valhall_register_info_weights_and_lane_masks(self) -> None:
        expected = {
            "gp16regs": (1, 0x0001),
            "gp16loregs": (1, 0x0001),
            "gp16hiregs": (1, 0x0001),
            "gpregs": (2, 0x0003),
            "gp48regs": (3, 0x0007),
            "gp64regs": (4, 0x000F),
            "gp96regs": (6, 0x003F),
            "gp128regs": (8, 0x00FF),
            "gp160regs": (10, 0x03FF),
            "gp192regs": (12, 0x0FFF),
            "gp224regs": (14, 0x3FFF),
            "gp256regs": (16, 0xFFFF),
        }
        for rc, (exp_w, exp_mask) in expected.items():
            w, mask = query_reg_info(rc)
            self.assertEqual(w, exp_w, f"weight mismatch for {rc}")
            self.assertEqual(mask, exp_mask, f"lane mask mismatch for {rc}")

    def test_valhall_subreg_lane_masks(self) -> None:
        cases = [
            ("gpregs", "halfreg_0", 0x0001),
            ("gpregs", "halfreg_1", 0x0002),
            ("gp128regs", "subreg_0", 0x0003),
            ("gp128regs", "subreg_1", 0x000C),
            ("gp128regs", "subreg_2", 0x0030),
            ("gp128regs", "subreg_3", 0x00C0),
            ("gp128regs", "subreg_01", 0x000F),
            ("gp128regs", "subreg_23", 0x00F0),
            ("gp128regs", "subreg_012", 0x003F),
            ("gp128regs", "subreg_0123", 0x00FF),
            ("gp192regs", "subreg_2345", 0x0FF0),
        ]
        for rc, sub, exp_mask in cases:
            _, mask = query_reg_info(rc, sub)
            self.assertEqual(mask, exp_mask, f"lane mask mismatch for {rc}.{sub}")

    def test_fail_loudly_on_invalid_inputs(self) -> None:
        with self.assertRaises(PyLLVMError):
            query_reg_info("nonexistent_regclass")
        with self.assertRaises(PyLLVMError):
            query_reg_info("gpregs", "nonexistent_subreg")
        with self.assertRaises(PyLLVMError):
            load_lib(Path("/nonexistent/libpyllvm15.so"))

    def test_roundtrip_and_live_intervals_on_synthetic_mir(self) -> None:
        mf = parse_mir(_SAMPLE_MIR)
        self.assertTrue(roundtrip_mir_llvm15(mf))

        li = run_live_intervals_llvm15(mf)
        self.assertEqual(len(li.block_max_gp16_pressure), 1)
        # 32-bit gpregs = 2 halfregs, gp128regs with 2 subregs live <= 16 halfregs
        # (never inflated by unclipped 0xFFFF masks!)
        rp = li.block_max_gp16_pressure[0]
        self.assertGreater(rp, 0)
        self.assertLessEqual(rp, 32)
        # %4 has subreg_0 (0x3) and subreg_1 (0xC) live
        self.assertIn(4, li.vregs)
        self.assertGreater(li.vregs[4].num_segments, 0)

    def test_machine_scheduler_on_synthetic_mir(self) -> None:
        mf = parse_mir(_SAMPLE_MIR)
        orig_count = len(mf.blocks[0].instrs)
        rep = run_machine_scheduler_llvm15(mf)
        self.assertEqual(len(mf.blocks[0].instrs), orig_count)
        self.assertEqual(mf.blocks[0].instrs[-1].opcode, "C_EOS")
        self.assertEqual(len(rep.block_max_gp16_pressure), 1)
        self.assertGreater(rep.block_max_gp16_pressure[0], 0)

    def test_oracle_cache_smoke_shaders(self) -> None:
        cache_dir = Path(__file__).resolve().parent.parent.parent / "artifacts" / "oracle_cache"
        files = sorted(glob.glob(str(cache_dir / "*ValhallUnspiller.json")))[:5]
        if not files:
            self.skipTest("Warm oracle cache not present")
        for fp in files:
            with open(fp) as f:
                d = json.load(f)
            ris = next(
                (p["body"] for p in d.get("mir_dumps", []) if p["pass_name"] == "RenameIndependentSubregs"),
                None,
            )
            if not ris:
                continue
            mf = parse_mir(ris)
            self.assertTrue(roundtrip_mir_llvm15(mf), f"roundtrip failed on {fp}")
            li = run_live_intervals_llvm15(mf)
            self.assertEqual(len(li.block_max_gp16_pressure), len(mf.blocks))
            ms = run_machine_scheduler_llvm15(mf)
            self.assertEqual(len(ms.block_max_gp16_pressure), len(mf.blocks))


if __name__ == "__main__":
    unittest.main()
