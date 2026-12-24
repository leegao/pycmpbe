"""Regression tests for Checkpoint v205 ValhallFinalize fixes."""
from __future__ import annotations

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_finalize


def test_v205_partial_width_ld_pka_i8_preserves_kill_liveness():
    """LD_PKA_i8 (getSimpleVariant == 17) does not remove $r10 from LivePhysRegs,
    so when $r10 is used after LD_PKA_i8, an earlier use of $r10 must NOT be marked `killed`."""
    mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r10, $d0

bb.0 (%ir-block.0):
  liveins: $r10, $d0
  renamable $r2 = FMUL_f32 renamable $r10, 0, renamable $r10, 0, 0
  renamable $r10 = LD_PKA_i8 0, renamable $d0, 0, 0
  renamable $r4 = MOV_i32 renamable $r10, 0, 0
  C_EOS

# End machine code for function __start.
"""
    out, _ = run_valhall_finalize(mir, bundled=False)
    fmul_lines = [l for l in out.splitlines() if "FMUL_f32" in l]
    assert len(fmul_lines) == 1, f"Expected 1 FMUL_f32 line, got: {fmul_lines}"
    assert "killed" not in fmul_lines[0], f"FMUL_f32 should not kill $r10 before LD_PKA_i8: {fmul_lines[0]}"


def test_v205_full_width_ld_pka_i32_still_kills_prior_use():
    """Full-width LD_PKA_i32 removes $r10 from LivePhysRegs, so even when $r10
    is used after LD_PKA_i32, an earlier use of $r10 IS marked `killed`."""
    mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r10, $d0

bb.0 (%ir-block.0):
  liveins: $r10, $d0
  renamable $r2 = FMUL_f32 renamable $r10, 0, renamable $r10, 0, 0
  renamable $r10 = LD_PKA_i32 0, renamable $d0, 0, 0
  renamable $r4 = MOV_i32 renamable $r10, 0, 0
  C_EOS

# End machine code for function __start.
"""
    out, _ = run_valhall_finalize(mir, bundled=False)
    fmul_lines = [l for l in out.splitlines() if "FMUL_f32" in l]
    assert len(fmul_lines) == 1, f"Expected 1 FMUL_f32 line, got: {fmul_lines}"
    assert "killed" in fmul_lines[0], f"FMUL_f32 should kill $r10 before full-width LD_PKA_i32: {fmul_lines[0]}"


def test_v205_pre_widening_liveness_preserves_sibling_half():
    """Widening IMUL_HHH_v2u16 ($h1 def, $h1 use) to IMUL_v2u16 ($r0 def, $r0 use)
    must track pre-widening defs ($h1) in backward liveness so sibling $h0
    remains live and the widened $r0 use is NOT marked `killed`."""
    mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $r0, $h2

bb.0 (%ir-block.0):
  liveins: $r0, $h2
  renamable $h1 = IMUL_HHH_v2u16 renamable $h1, 0, renamable $h2, 0, 0
  renamable $r3 = U16_TO_F32_XH renamable $h0, 0, 0
  C_EOS

# End machine code for function __start.
"""
    out, _ = run_valhall_finalize(mir, bundled=False)
    imul_lines = [l for l in out.splitlines() if "IMUL_v2u16" in l]
    assert len(imul_lines) == 1, f"Expected 1 widened IMUL_v2u16 line, got: {imul_lines}"
    assert "killed $r0" not in imul_lines[0] and "killed renamable $r0" not in imul_lines[0], (
        f"Widened $r0 use must not be killed while sibling $h0 is live: {imul_lines[0]}"
    )


def test_v205_multibb_slotindex_sentinel_and_st_cvt_ordering():
    """Multi-BB ValhallFinalize executes cleanly with LLVM 15 per-MBB
    SlotIndexes sentinels and intra-BB ST_CVT_ vs LOAD_ aliasing."""
    mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten
Function Live Ins: $d0, $d2, $q0

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  liveins: $d0, $d2, $q0
  ST_CVT_CO_i128 renamable $q0, renamable $d0, 0, 0 :: (store (s128) into `i128 addrspace(1)* null`, addrspace 1)
  renamable $r8 = LOAD_i32 0, renamable $d2, 0, 0 :: (load (s32) from `i32 addrspace(1)* null`, addrspace 1)
  JUMP %bb.1, 0

bb.1 (%ir-block.1):
  liveins: $r8
  renamable $r9 = ADD_i32 renamable $r8, 0, 1, 0, 0
  C_EOS

# End machine code for function __start.
"""
    out, _ = run_valhall_finalize(mir, bundled=False)
    assert "ST_CVT_CO_i128" in out
    assert "LOAD_i32" in out
    assert "ADD_i32" in out
