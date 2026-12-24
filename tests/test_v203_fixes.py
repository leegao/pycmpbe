"""Regression tests for Checkpoint v203 fixes in ValhallFinalize and widenRegs."""
from __future__ import annotations

import re
import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    MOD_HALF_H0,
    MOD_HALF_H1,
    MOD_SLOT0,
    run_valhall_finalize,
)

MOD_WAIT0 = 354
MOD_WAIT1 = 359
MOD_WAIT2 = 361
MOD_TEX_LOD_COMPUTED = 71
MOD_TEX_LOD_COMPUTED_FORCE_DELTA = 74
MOD_FLOW_SKIP = 85
MOD_H10_SWAP = 130
MOD_TEX_SKIP = 306


def _pack_mods(mods: list[int]) -> int:
    val = len(mods)
    for i, m in enumerate(mods):
        val |= (m & 0x1FF) << (10 + 9 * i)
    return val


_HDR = (
    "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten\n"
    "Function Live Ins: $r0, $r1, $r2, $r3, $threadlocalpointer\n\n"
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


def _decode_imm_mods(val: int) -> list[int]:
    if val < 0:
        val &= (1 << 64) - 1
    cnt = val & 0x3FF
    if cnt > 12:
        return []
    return [(val >> (10 + 9 * i)) & 0x1FF for i in range(cnt)]


class TestV203ValhallFinalizeFixes(unittest.TestCase):
    def test_load_to_store_war_memory_dependency(self) -> None:
        """Intra-BB LOAD followed by STORE to same stack offset must emit a WAR wait."""
        mir = (
            _HDR
            + """bb.0 (%ir-block.0):
  liveins: $r0, $r1, $threadlocalpointer
  $r2 = LOAD_i32 $threadlocalpointer, 0, 8, 0, 0 :: (load (s32) from %stack.2)
  $r4 = FADD_f32 $r1, 0, $r1, 0, 0
  STORE_i32 $r0, 0, $threadlocalpointer, 0, 8, 0, 0 :: (store (s32) into %stack.2)
  $r3 = FADD_f32 $r2, 0, $r4, 0, 0
  C_EOS
"""
            + _FTR
        )
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        fadd_before_store = next(l for l in lines if "FADD_f32" in l and "$r4" in l)
        mods = _decode_last_mods(fadd_before_store)
        self.assertTrue(
            any(m in (MOD_WAIT0, MOD_WAIT1, MOD_WAIT2) for m in mods),
            f"Expected WAR wait on {fadd_before_store}, got {mods}",
        )

    def test_invariant_load_does_not_alias_store(self) -> None:
        """An invariant LOAD must not force a WAR wait before an unrelated STORE."""
        mir = (
            _HDR
            + """bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r2, $r3, $threadlocalpointer
  $r4 = LOAD_i32 $r2, 0, 0, 0, 0 :: (invariant load (s32) from %ir.buf)
  $r5 = FADD_f32 $r1, 0, $r1, 0, 0
  STORE_i32 $r0, 0, $r3, 0, 0, 0, 0 :: (store (s32) into %ir.out)
  $r6 = FADD_f32 $r4, 0, $r5, 0, 0
  C_EOS
"""
            + _FTR
        )
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        fadd_before_store = next(l for l in lines if "FADD_f32" in l and "$r5" in l)
        mods = _decode_last_mods(fadd_before_store)
        self.assertNotIn(MOD_WAIT0, mods)
        self.assertNotIn(MOD_WAIT1, mods)
        self.assertNotIn(MOD_WAIT2, mods)

    def test_cross_bb_stack_locbitset_coarse_aliasing(self) -> None:
        """Cross-BB $threadlocalpointer stack accesses alias coarsely via LocBitSet."""
        mir = (
            _HDR
            + """bb.0 (%ir-block.0):
  successors: %bb.1
  liveins: $r0, $r1, $threadlocalpointer
  STORE_i32 $r0, 0, $threadlocalpointer, 0, 0, 0, 0 :: (store (s32) into %stack.0)
  BRANCH $r1, 0, %bb.1, 0

bb.1 (%ir-block.1):
  liveins: $r1, $threadlocalpointer
  $r4 = FADD_f32 $r1, 0, $r1, 0, 0
  $r2 = LOAD_i32 $threadlocalpointer, 0, 4, 0, 0 :: (load (s32) from %stack.1)
  $r3 = FADD_f32 $r2, 0, $r4, 0, 0
  C_EOS
"""
            + _FTR
        )
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        load_idx = next(i for i, l in enumerate(lines) if "LOAD_i32" in l)
        pre_load_waits = [
            l for l in lines[:load_idx]
            if any(m in (MOD_WAIT0, MOD_WAIT1, MOD_WAIT2) for m in _decode_last_mods(l))
        ]
        self.assertTrue(
            len(pre_load_waits) > 0,
            f"Expected cross-BB stack wait before LOAD_i32:\n{out}",
        )

    def test_cfg_aware_trim_and_cross_bb_wait_emission(self) -> None:
        """CFG-aware trim drains live ranges across successors via SlotRanges EndIsWait."""
        mir = (
            _HDR
            + """bb.0 (%ir-block.0):
  successors: %bb.1, %bb.2
  liveins: $r0, $r1, $ur0, $ur1
  $r2 = LD_PKA_i32 $ur1, 0, $ur0, 0, 0
  BRANCH $r0, 0, %bb.2, 0

bb.1 (%ir-block.1):
  successors: %bb.2
  liveins: $r1, $r2
  $r3 = FADD_f32 $r2, 0, $r1, 0, 0
  $r4 = FADD_f32 $r3, 0, $r1, 0, 0

bb.2 (%ir-block.2):
  liveins: $r1, $r2
  $r5 = FADD_f32 $r2, 0, $r1, 0, 0
  C_EOS
"""
            + _FTR
        )
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        ld_line = next(l for l in lines if "LD_PKA_i32" in l)
        self.assertIn(MOD_SLOT0, _decode_last_mods(ld_line))
        wait_lines = [l for l in lines if MOD_WAIT0 in _decode_last_mods(l)]
        self.assertTrue(len(wait_lines) >= 1, f"Expected WAIT0 in CFG output:\n{out}")

    def test_cross_bb_step7_flow_skip_and_exit_dominance_force_delta(self) -> None:
        """Non-cross-lane branch gets FLOW_SKIP from HelpersLiveOut; non-exit-dominating TEX skips FORCE_DELTA."""
        tex_mod = _pack_mods([MOD_TEX_LOD_COMPUTED, MOD_TEX_SKIP])
        mir = f"""# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r1, $p0, $p2

bb.0 (%ir-block.0):
  successors: %bb.1, %bb.2
  liveins: $r0, $r1, $p0, $p2
  BRANCH $r0, 0, %bb.2, 0

bb.1 (%ir-block.1):
  liveins: $r0, $r1, $p0, $p2
  $q4 = TEX_SINGLE_v4f32 $p0, 0, $p2, 0, {tex_mod}
  $r0 = FADD_f32 $r4, 0, $r5, 0, 0
  BLEND_FRAG_TERM_v4f32 $q4, 0, 0

bb.2 (%ir-block.2):
  liveins: $r0, $r1, $p0, $p2
  $r2 = FADD_f32 $r0, 0, $r1, 0, 0
  $r3 = FADD_f32 $r2, 0, $r1, 0, 0
  BLEND_FRAG_TERM_v4f32 $q0, 0, 0

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]

        # bb.1 does NOT dominate exit bb.2, so TEX must NOT be promoted to FORCE_DELTA (74).
        tex_line = next(l for l in lines if "TEX_SINGLE_v4f32" in l)
        tex_mods = _decode_last_mods(tex_line)
        self.assertIn(MOD_TEX_LOD_COMPUTED, tex_mods)
        self.assertNotIn(MOD_TEX_LOD_COMPUTED_FORCE_DELTA, tex_mods)

        # bb.0 has HelpersLiveOut=true (bb.1 has TEX), so bb.2.front() gets MOD_FLOW_SKIP (85).
        bb2_fadd = next(l for l in lines if "$r2 = FADD_f32" in l)
        self.assertIn(
            MOD_FLOW_SKIP,
            _decode_last_mods(bb2_fadd),
            f"Expected cross-BB MOD_FLOW_SKIP (85) on bb.2.front(), got:\n{out}",
        )

    def test_widen_regs_imul_and_icmp_v2u16_lane_swizzle(self) -> None:
        """IMUL_HHH_v2u16 and ICMP_HHH_v2u16 emit modifier 130 only when src lane != dst lane."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $h0, $h1, $h2, $h3

bb.0 (%ir-block.0):
  liveins: $h0, $h1, $h2, $h3
  $h5 = IMUL_HHH_v2u16 $h0, 0, $h3, 0, 0
  $h4 = ICMP_HHH_v2u16 $h1, 0, $h2, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        lines = [l.strip() for l in out.splitlines() if l.strip()]

        # $h5 (dst lane 1) = IMUL($h0 [lane 0 -> swap 130], $h3 [lane 1 -> no swap])
        imul_line = next(l for l in lines if "IMUL_v2u16" in l)
        m_imul = re.search(
            r"\$r2 = IMUL_v2u16 (?:killed )?\$r0, (\d+), (?:killed )?\$r1, (\d+),",
            imul_line,
        )
        self.assertIsNotNone(m_imul, f"Unexpected IMUL line: {imul_line}")
        self.assertIn(MOD_H10_SWAP, _decode_imm_mods(int(m_imul.group(1))))
        self.assertNotIn(MOD_H10_SWAP, _decode_imm_mods(int(m_imul.group(2))))
        self.assertIn(MOD_HALF_H1, _decode_last_mods(imul_line))

        # $h4 (dst lane 0) = ICMP($h1 [lane 1 -> swap 130], $h2 [lane 0 -> no swap])
        icmp_line = next(l for l in lines if "ICMP_v2u16" in l)
        m_icmp = re.search(
            r"\$r2 = ICMP_v2u16 (?:killed )?\$r0, (\d+), (?:killed )?\$r1, (\d+),",
            icmp_line,
        )
        self.assertIsNotNone(m_icmp, f"Unexpected ICMP line: {icmp_line}")
        self.assertIn(MOD_H10_SWAP, _decode_imm_mods(int(m_icmp.group(1))))
        self.assertNotIn(MOD_H10_SWAP, _decode_imm_mods(int(m_icmp.group(2))))
        self.assertIn(MOD_HALF_H0, _decode_last_mods(icmp_line))


if __name__ == "__main__":
    unittest.main()
