"""Regression tests for Checkpoint v201 ValhallFinalize and widenRegs fixes."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import unittest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    MOD_FLOW_SKIP,
    MOD_HALF_H0,
    MOD_HALF_H1,
    MOD_SLOT0,
    MOD_WAIT0,
    MOD_WAIT_DISCARD,
    run_valhall_finalize,
    unpack_valhall_mods,
)


def _last_imm(line: str) -> int:
    head = line.split("::")[0].split("implicit")[0]
    toks = [t.strip() for t in head.split(",")]
    for tok in reversed(toks):
        tok = tok.replace("i128 ", "").strip()
        if tok.lstrip("-").isdigit():
            return int(tok)
    raise AssertionError(f"No trailing immediate in: {line}")


class TestV201ValhallFinalizeFixes(unittest.TestCase):
    def test_mod_half_h1_constant_is_129(self) -> None:
        self.assertEqual(MOD_HALF_H0, 126)
        self.assertEqual(MOD_HALF_H1, 129)

    def test_lea_attr_is_async_producer(self) -> None:
        """LEA_ATTR (non-_IMM) must receive an async scoreboard slot."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r59, $r60

bb.0 (%ir-block.0):
  liveins: $r59, $r60
  renamable $p0 = LEA_ATTR renamable $r59, 0, renamable $r60, 0, 0, 0, 0
  $r0 = MOV_i32 killed renamable $r0, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        lea_lines = [l for l in out.splitlines() if "LEA_ATTR " in l]
        self.assertEqual(len(lea_lines), 1)
        mods = unpack_valhall_mods(_last_imm(lea_lines[0]))
        self.assertIn(MOD_SLOT0, mods)

    def test_end_is_wait_slot_register_fast_merge(self) -> None:
        """Adjacent producer->consumer (1-instr distance) has OverlapBeforeWait==1 so same-wait producer fast-merges into SLOT0."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $ur0, $ur7, $ur8, $r0

bb.0 (%ir-block.0):
  liveins: $ur0, $ur7, $ur8, $r0
  $r62 = LD_PKA_i32 $ur8, 0, $ur0, 0, 0
  renamable $r4 = MOV_IMM_i32 0, 0, 0
  renamable $r1 = LD_PKA_i32 $ur7, 0, $ur0, 0, 0
  renamable $r0 = nnan nsz FMA_f32 renamable $r0, 0, $r62, 0, renamable $r1, 0, 0
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        pka_lines = [l for l in out.splitlines() if "LD_PKA_i32" in l]
        self.assertEqual(len(pka_lines), 2)
        for line in pka_lines:
            self.assertIn(MOD_SLOT0, unpack_valhall_mods(_last_imm(line)), line)

    def test_wait_discard_before_atest_and_discard_default_wait0(self) -> None:
        """MOD_WAIT_DISCARD (357) attaches to std::prev(ATEST), and standalone DISCARD gets default MOD_WAIT0 (354)."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r1, $r60, $atestdatumw0

bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r60, $atestdatumw0
  DISCARD_f32 renamable $r0, 0, 0, 0, 235521 :: (store (s8) into Dependency)
  renamable $r2 = MOV_IMM_i32 1, 0, 0
  renamable $r60 = ATEST renamable $r60(tied-def 0), 0, 0, 129025, $atestdatumw0, 0, 0 :: (store (s8) into Dependency)
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        disc_line = [l for l in out.splitlines() if "DISCARD_f32" in l][0]
        mov_line = [l for l in out.splitlines() if "MOV_IMM_i32" in l][0]
        self.assertIn(MOD_FLOW_SKIP, unpack_valhall_mods(_last_imm(disc_line)))
        self.assertIn(MOD_WAIT_DISCARD, unpack_valhall_mods(_last_imm(mov_line)))

    def test_no_nop_wait_all_between_consecutive_blend_frag_terms(self) -> None:
        """A second BLEND_FRAG_TERM_ at MBB.begin() must not insert NOP 361473 when only a prior BLEND_FRAG_TERM_ is in flight."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $q0, $q24, $r60, $h122, $h123, $blenddescriptor0, $blenddescriptor1

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  liveins: $q0, $q24, $r60, $h122, $h123, $blenddescriptor0, $blenddescriptor1
  $r0 = MOV_IMM_i32 0, 0, 0
  BLEND_FRAG_TERM_XXXH_v4f32 renamable $q0, 0, $blenddescriptor0, 0, %bb.1, 0, renamable $h122, 0, 52256770, implicit renamable $h123 :: (store (s8) into Dependency)

bb.1 (%ir-block.0, address-taken):
; predecessors: %bb.0
  liveins: $q24, $h122, $h123, $blenddescriptor1
  BLEND_FRAG_TERM_XXXH_v4f32 renamable $q24, 0, $blenddescriptor1, 0, %bb.1, 0, renamable $h122, 0, 24479883267, implicit renamable $h123 :: (store (s8) into Dependency)

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        self.assertNotIn("NOP 361473", out)

    def test_widen_regs_subreg_h_opcodes(self) -> None:
        """widenRegs widens U16_TO_F32_XH, IADD_XHX_u32, IMUL_XHH_u32, LSHIFT_XHX_i32, and ICMP_OR_HHHH_v2u16 with MOD_HALF_H0/H1."""
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $r2, $r5, $r6, $r59

bb.0 (%ir-block.0):
  liveins: $r0, $r2, $r5, $r6, $r59
  renamable $r3 = U16_TO_F32_XH renamable $h119, 0, 0
  $r4 = nuw nsw IADD_XHX_u32 $h1, 0, 1, 0, 0
  $r7 = nuw nsw IADD_XHX_u32 $h0, 0, 1, 0, 0
  renamable $r8 = nuw IMUL_XHH_u32 renamable $h4, 0, renamable $h1, 0, 0
  $r9 = nuw LSHIFT_XHX_i32 renamable $h1, 0, 16, 0, 0
  renamable $h10 = ICMP_OR_HHHH_v2u16 renamable $h10, 0, 0, 0, renamable $h12, 0, 117151746
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_finalize(mir, bundled=False)
        self.assertIn("U16_TO_F32 killed $r59, 132097, 0", out)
        self.assertIn("IADD_u32 $r0, 132097, 1, 0, 0", out)
        self.assertIn("IADD_u32 $r0, 129025, 1, 0, 0", out)
        self.assertIn("IMUL_u32 killed $r2, 129025, $r0, 132097, 0", out)
        self.assertIn("LSHIFT_i32 killed $r0, 132097, 16, 0, 0", out)
        self.assertIn("$r5 = ICMP_OR_v2u16", out)

    def test_cached_sweep200_valhall_finalize_exact(self) -> None:
        """Newly fixed sweep-200 shaders match oracle ValhallFinalize bit-for-bit."""
        cache_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "oracle_cache")
        )
        if not os.path.isdir(cache_dir):
            self.skipTest("Warm oracle cache not present in this checkout")
        checked = 0
        for prefix in ("d0625ed6", "d1a9e5ba", "d2b3a318", "d845dfb3"):
            spvs = glob.glob(os.path.join("shaders", "sweep-200", f"{prefix}*.spv"))
            if not spvs:
                continue
            with open(spvs[0], "rb") as _f:
                h = hashlib.sha256(_f.read()).hexdigest()[:16]
            cands = glob.glob(os.path.join(cache_dir, f"{h}*_all_ValhallFinalize.json"))
            if not cands:
                continue
            with open(cands[0]) as _f:
                dumps = json.load(_f)["mir_dumps"]
            for i, d in enumerate(dumps):
                if d.get("pass_name") == "ValhallFinalize" and i > 0:
                    out, _ = run_valhall_finalize(dumps[i - 1]["body"], bundled=False)
                    self.assertEqual(out, d["body"], f"ValhallFinalize mismatch on {prefix}")
                    checked += 1
                    break
        if checked == 0:
            self.skipTest("Target shaders not found in warm oracle cache")


if __name__ == "__main__":
    unittest.main()
