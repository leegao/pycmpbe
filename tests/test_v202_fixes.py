"""Regression tests for Checkpoint v202 fixes in ValhallFinalize."""
from __future__ import annotations

import os
import re
import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    MOD_HALF_H1,
    MOD_SLOT0,
    MOD_SLOT1,
    run_valhall_finalize,
)

MOD_WAIT0 = 354
MOD_WAIT1 = 359
MOD_WAIT2 = 361

_HDR = (
    "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten\n"
    "Function Live Ins: $r0, $r1, $threadlocalpointer\n\n"
)
_FTR = "\n# End machine code for function __start.\n"


def _decode_last_mods(line: str) -> list[int]:
    core = line.split("::")[0].split("implicit")[0].strip()
    m = re.search(r"(?:i128\s+)?(-?\d+)\s*$", core)
    if not m:
        return []
    val = int(m.group(1))
    if val < 0:
        val &= (1 << 64) - 1
    cnt = val & 0x3FF
    if cnt > 12:
        return []
    return [(val >> (10 + 9 * i)) & 0x1FF for i in range(cnt)]


class TestV202ValhallFinalizeFixes(unittest.TestCase):
    def test_threadlocalpointer_disjoint_stack_no_alias(self) -> None:
        """Disjoint $threadlocalpointer stack offsets must not alias each other."""
        mir = (
            _HDR
            + """bb.0 (%ir-block.0):
  liveins: $r0, $r1, $threadlocalpointer
  STORE_i32 $r0, 0, $threadlocalpointer, 0, 0, 0, 0 :: (store (s32) into %stack.0)
  $r2 = LOAD_i32 $threadlocalpointer, 0, 4, 0, 0 :: (load (s32) from %stack.1)
  $r3 = FADD_f32 $r2, 0, $r1, 0, 0
  C_EOS
"""
            + _FTR
        )
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        store_line = next(l for l in lines if l.startswith("STORE_i32"))
        mods = _decode_last_mods(store_line)
        self.assertNotIn(MOD_WAIT0, mods)
        self.assertNotIn(MOD_WAIT1, mods)
        self.assertNotIn(MOD_WAIT2, mods)

    def test_threadlocalpointer_overlapping_stack_aliases(self) -> None:
        """Overlapping $threadlocalpointer stack offsets must trigger a wait."""
        mir = (
            _HDR
            + """bb.0 (%ir-block.0):
  liveins: $r0, $r1, $threadlocalpointer
  STORE_i32 $r0, 0, $threadlocalpointer, 0, 8, 0, 0 :: (store (s32) into %stack.2)
  $r4 = FADD_f32 $r1, 0, $r1, 0, 0
  $r2 = LOAD_i32 $threadlocalpointer, 0, 8, 0, 0 :: (load (s32) from %stack.2)
  $r3 = FADD_f32 $r2, 0, $r4, 0, 0
  C_EOS
"""
            + _FTR
        )
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        fadd_before_load = next(l for l in lines if "FADD_f32" in l and "$r4" in l)
        mods = _decode_last_mods(fadd_before_load)
        self.assertTrue(
            any(m in (MOD_WAIT0, MOD_WAIT1, MOD_WAIT2) for m in mods),
            f"Expected wait mod on {fadd_before_load}, got {mods}",
        )

    def test_live_range_merge_slot_block_split_avoids_false_fast_merge(self) -> None:
        """Merged prefix segment ends at Slot_Block (& ~3u), preventing false DelayAfterWait==0.

        Mirrors d9793c43 L73-L82: ST_CVT_CO at tail merge into Slot 0; LEA_ATTR_IMM
        whose wait is at the last ST_CVT_CO sees DelayAfterWait > 0 against Slot 0
        and takes Slot 1 instead of fast-merging into Slot 0.
        """
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $q0, $d26, $r54, $r59, $q26, $d28, $r58, $r63, $r62

bb.0 (%ir-block.0):
  liveins: $q0, $d26, $r54, $r59, $q26, $d28, $r58, $r63, $r62
  ST_CVT_CO_i128 $q0, 0, $d26, 0, 0, 0, $r54, 0, 25016754179
  $p30 = LEA_ATTR_IMM $r59, 0, 0, 0, 5, 0, 3, 0, 0
  $r0 = FADD_f32 $r63, 0, $r63, 0, 0
  $r1 = FADD_f32 $r0, 0, $r63, 0, 0
  $r2 = FADD_f32 $r1, 0, $r63, 0, 0
  ST_CVT_CO_i128 $q26, 0, $d28, 0, 0, 0, $r58, 0, 25016754179
  ST_CVT_CO_i16 $r63, 0, $d30, 0, 0, 0, $r62, 0, 48859138
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        lea_line = next(l for l in lines if "LEA_ATTR_IMM" in l)
        st_first = next(l for l in lines if "ST_CVT_CO_i128" in l and "$q0" in l)
        st_second = next(l for l in lines if "ST_CVT_CO_i128" in l and "$q26" in l)
        self.assertIn(MOD_SLOT1, _decode_last_mods(lea_line))
        self.assertIn(MOD_SLOT0, _decode_last_mods(st_first))
        self.assertIn(MOD_WAIT1, _decode_last_mods(st_second))

    def test_store_hxx_i16_widening_puts_h1_on_instr_mod(self) -> None:
        """STORE_HXX_i16 with odd $h register places MOD_HALF_H1 on instruction mod, not src mod."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $h123, $threadlocalpointer

bb.0 (%ir-block.0):
  liveins: $h123, $threadlocalpointer
  STORE_HXX_i16 $h123, 0, $threadlocalpointer, 0, 124, 0, 110593 :: (store (s16) into %stack.20)
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        store_line = next(l.strip() for l in out.splitlines() if "STORE_i16" in l)
        self.assertIn("$r61, 0, $threadlocalpointer", store_line)
        self.assertIn(MOD_HALF_H1, _decode_last_mods(store_line))

    def test_finalize_debug_env_preserves_output(self) -> None:
        """PYLLVM_FINALIZE_DEBUG=1 must not alter finalized MIR output."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $ur0, $ur1

bb.0 (%ir-block.0):
  liveins: $ur0, $ur1
  $r0 = LD_PKA_i32 $ur1, 0, $ur0, 0, 0
  $r1 = FADD_f32 $r0, 0, $r0, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out_plain, _ = run_valhall_finalize(mir, bundled=False)
        old = os.environ.get("PYLLVM_FINALIZE_DEBUG")
        try:
            os.environ["PYLLVM_FINALIZE_DEBUG"] = "1"
            out_dbg, _ = run_valhall_finalize(mir, bundled=False)
        finally:
            if old is None:
                os.environ.pop("PYLLVM_FINALIZE_DEBUG", None)
            else:
                os.environ["PYLLVM_FINALIZE_DEBUG"] = old
        self.assertEqual(out_plain, out_dbg)


if __name__ == "__main__":
    unittest.main()
