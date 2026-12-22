"""Unit tests for the exact ValhallUnspiller MIR pass (0x01fc1800) in Checkpoint v122."""

import unittest

from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir
from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_unspiller
from mali_r54p3_cmpbe.mir_passes.valhall_unspiller import (
    FreeSeg,
    adjust_to_matching_reg_mode,
    get_register_usage,
    run_valhall_unspiller_pass,
    try_allocate_reg16,
    try_allocate_reg32,
)


class TestValhallUnspillerPass(unittest.TestCase):
    """Tests for `valhall_unspiller.py` grounded in `docs/ValhallUnspiller-decompilation.md`."""

    def test_zero_frame_objects_fast_exit(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  renamable $r0 = MOV_IMM_i32 1, 0, 0

# End machine code for function __start.
"""
        mf = parse_mir(mir)
        self.assertEqual(len(mf.frame_objects), 0)
        self.assertFalse(run_valhall_unspiller_pass(mf))

    def test_frame_objects_roundtrip_live_and_dead(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Frame Objects:
  fi#0: size=4, align=4, at location [SP]
  fi#1: dead
  fi#2: size=16, align=16, at location [SP]
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  renamable $r0 = MOV_IMM_i32 0, 0, 0

# End machine code for function __start.
"""
        mf = parse_mir(mir)
        self.assertEqual(len(mf.frame_objects), 3)
        self.assertEqual(mf.frame_objects[0].size, 4)
        self.assertTrue(mf.frame_objects[1].is_dead)
        self.assertEqual(mf.frame_objects[2].size, 16)
        self.assertEqual(format_mir(mf).strip(), mir.strip())

    def test_single_hop_32bit_unspill(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Frame Objects:
  fi#0: size=4, align=4, at location [SP]
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  renamable $r0 = MOV_IMM_i32 42, 0, 0
  STORE_i32 killed renamable $r0, 0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)
  renamable $r0 = MOV_IMM_i32 99, 0, 0
  renamable $r2 = LOAD_i32 %stack.0, 0, 0, 0, 0 :: (load (s32) from %stack.0)
  renamable $r3 = IADD_u32 killed renamable $r0, 0, killed renamable $r2, 0, 0

# End machine code for function __start.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        mf = parse_mir(out)
        self.assertTrue(mf.frame_objects[0].is_dead)
        opcodes = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertNotIn("STORE_i32", opcodes)
        self.assertNotIn("LOAD_i32", opcodes)
        # $r1 is the lowest free 32-bit register reaching past the reload.
        self.assertIn("MOV_i32", opcodes)
        movs = [mi for mi in mf.blocks[0].instrs if mi.opcode == "MOV_i32"]
        self.assertEqual(movs[0].defs[0].text, "$r1")
        self.assertEqual(movs[0].uses[0].text, "$r0")
        self.assertEqual(movs[1].defs[0].text, "$r2")
        self.assertEqual(movs[1].uses[0].text, "$r1")

    def test_single_hop_16bit_unspill_uses_swz_hh(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Frame Objects:
  fi#0: size=2, align=2, at location [SP]
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  renamable $h0 = MOV_IMM_HX_v2i16 1, 0, 0
  STORE_i16 killed renamable $h0, 0, %stack.0, 0, 0, 0, 0 :: (store (s16) into %stack.0)
  renamable $h0 = MOV_IMM_HX_v2i16 2, 0, 0
  renamable $h4 = LOAD_i16 %stack.0, 0, 0, 0, 0 :: (load (s16) from %stack.0)
  renamable $h5 = IADD_u16 killed renamable $h0, 0, killed renamable $h4, 0, 0

# End machine code for function __start.
"""
        out, changed = run_valhall_unspiller(mir)
        self.assertTrue(changed)
        mf = parse_mir(out)
        self.assertTrue(mf.frame_objects[0].is_dead)
        swzs = [mi for mi in mf.blocks[0].instrs if mi.opcode == "SWZ_HH_v2i16"]
        self.assertEqual(len(swzs), 2)
        self.assertEqual(swzs[0].defs[0].text, "$h1")
        self.assertEqual(swzs[0].uses[0].text, "$h0")
        self.assertEqual(swzs[1].defs[0].text, "$h4")
        self.assertEqual(swzs[1].uses[0].text, "$h1")

    def test_try_allocate_furthest_reach_and_tiebreak(self) -> None:
        free_segs: list[list[FreeSeg]] = [[] for _ in range(128)]
        # $h2 covers [0, 8], $h5 covers [2, 12], $h7 covers [2, 12] (tie -> prefer $h5).
        free_segs[2] = [FreeSeg(0, 8, True)]
        free_segs[5] = [FreeSeg(2, 12, True)]
        free_segs[7] = [FreeSeg(2, 12, True)]
        reg16, segs16 = try_allocate_reg16(free_segs, 3)
        self.assertEqual(reg16, "$h5")
        self.assertEqual(len(segs16), 1)
        self.assertEqual(segs16[0].end, 12)

        # 32-bit pairs: $r10 ($h20/$h21) reaches min(11, 15)=11; $r12 ($h24/$h25) reaches min(18, 18)=18.
        free_segs[20] = [FreeSeg(2, 11, True)]
        free_segs[21] = [FreeSeg(2, 15, True)]
        free_segs[24] = [FreeSeg(9, 18, True)]
        free_segs[25] = [FreeSeg(9, 18, True)]
        reg32_a, _ = try_allocate_reg32(free_segs, 3)
        self.assertEqual(reg32_a, "$r10")
        reg32_b, _ = try_allocate_reg32(free_segs, 11)
        self.assertEqual(reg32_b, "$r12")

    def test_non_candidates_preserved(self) -> None:
        # fi#0 is 16 bytes (excluded), fi#1 is cross-MBB (excluded).
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Frame Objects:
  fi#0: size=16, align=16, at location [SP]
  fi#1: size=4, align=4, at location [SP]
Function Live Ins: $r59

bb.0 (%ir-block.0):
  successors: %bb.1(0x80000000)
  liveins: $r59
  STORE_i128 killed renamable $q0, 0, %stack.0, 0, 0, 0, 0 :: (store (s128) into %stack.0)
  renamable $q0 = LOAD_i128 %stack.0, 0, 0, 0, 0 :: (load (s128) from %stack.0)
  STORE_i32 killed renamable $r2, 0, %stack.1, 0, 0, 0, 0 :: (store (s32) into %stack.1)

bb.1 (%ir-block.1):
  liveins: $r59
  renamable $r3 = LOAD_i32 %stack.1, 0, 0, 0, 0 :: (load (s32) from %stack.1)

# End machine code for function __start.
"""
        mf = parse_mir(mir)
        self.assertFalse(run_valhall_unspiller_pass(mf))
        self.assertFalse(mf.frame_objects[0].is_dead)
        self.assertFalse(mf.frame_objects[1].is_dead)

    def test_get_register_usage_and_reg_mode(self) -> None:
        mir_32 = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
bb.0 (%ir-block.0):
  renamable $r0 = MOV_IMM_i32 1, 0, 0
  renamable $r15 = MOV_IMM_i32 2, 0, 0

# End machine code for function __start.
"""
        mf32 = parse_mir(mir_32)
        self.assertEqual(get_register_usage(mf32), (1 << 0) | (1 << 15))
        self.assertEqual(adjust_to_matching_reg_mode(mf32), 2)

        mir_64 = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  renamable $r0 = MOV_IMM_i32 1, 0, 0

# End machine code for function __start.
"""
        mf64 = parse_mir(mir_64)
        self.assertTrue(get_register_usage(mf64) & (1 << 59))
        self.assertEqual(adjust_to_matching_reg_mode(mf64), 4)


    def test_multi_hop_relay_and_rollback(self) -> None:
        # Restrict reg_mode=2 (32 regs) and occupy all regs $r0..$r31 except
        # a two-hop relay: $r1 free on [0, 3], $r2 free on [2, 6].
        from mali_r54p3_cmpbe.mir_passes.mir_ir import (
            FrameObject, MachineBasicBlock, MachineFunction, MachineInstr, MachineOperand,
        )

        # Build a small block where $r0..$r31 are all live across [1..4] EXCEPT $r1 (clobbered at 3)
        # and $r2 (live until 2, free from 3..6).
        lines = [
            "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues",
            "Frame Objects:",
            "  fi#0: size=4, align=4, at location [SP]",
            "",
            "bb.0 (%ir-block.0):",
            "  renamable $r0 = MOV_IMM_i32 7, 0, 0",
            "  STORE_i32 killed renamable $r0, 0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)",
            "  renamable $r2 = MOV_IMM_i32 1, 0, 0",
            "  renamable $r1 = IADD_u32 killed renamable $r2, 0, killed renamable $r2, 0, 0",
            "  renamable $r0 = LOAD_i32 %stack.0, 0, 0, 0, 0 :: (load (s32) from %stack.0)",
            "  renamable $r1 = IADD_u32 killed renamable $r0, 0, killed renamable $r1, 0, 0",
            "",
            "# End machine code for function __start.",
        ]
        # Add uses/defs of $r3..$r31 via a single dummy op so only $r1 and $r2 are candidates in 32-reg mode.
        mf = parse_mir("\n".join(lines))
        # Make $r3..$r31 live-out via a successor block so their free segments are cleared.
        succ = MachineBasicBlock(
            mbb_id=1,
            ir_block="%ir-block.1",
            liveins=[f"$r{k}" for k in range(3, 32)],
        )
        mf.blocks[0].successors = ["%bb.1(0x80000000)"]
        mf.blocks.append(succ)

        changed = run_valhall_unspiller_pass(mf, reg_mode=2)
        self.assertTrue(changed)
        self.assertTrue(mf.frame_objects[0].is_dead)
        movs = [mi for mi in mf.blocks[0].instrs if mi.opcode == "MOV_i32"]
        # Store at 1 relays $r0 -> $r1 (reaches 3), handoff at 3 relays $r1 -> $r0 (reaches 4),
        # and reload at 4 ($r0 -> $r0) elides the identity move.
        self.assertEqual(len(movs), 2)
        self.assertEqual((movs[0].defs[0].text, movs[0].uses[0].text), ("$r1", "$r0"))
        self.assertEqual((movs[1].defs[0].text, movs[1].uses[0].text), ("$r0", "$r1"))

    def test_rollback_when_all_regs_live_out(self) -> None:
        lines = [
            "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues",
            "Frame Objects:",
            "  fi#0: size=4, align=4, at location [SP]",
            "",
            "bb.0 (%ir-block.0):",
            "  successors: %bb.1(0x80000000)",
            "  renamable $r0 = MOV_IMM_i32 7, 0, 0",
            "  STORE_i32 killed renamable $r0, 0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)",
            "  renamable $r0 = LOAD_i32 %stack.0, 0, 0, 0, 0 :: (load (s32) from %stack.0)",
            "",
            "bb.1 (%ir-block.1):",
            "  liveins: " + ", ".join(f"$r{k}" for k in range(32)),
            "",
            "# End machine code for function __start.",
        ]
        mf = parse_mir("\n".join(lines))
        # Every $r0..$r31 is live-out and not redefined in bb.0 (except $r0 used at store/load),
        # so no register is free across [1, 2] in 32-reg mode -> must roll back cleanly.
        self.assertFalse(run_valhall_unspiller_pass(mf, reg_mode=2))
        self.assertFalse(mf.frame_objects[0].is_dead)
        opcodes = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertIn("STORE_i32", opcodes)
        self.assertIn("LOAD_i32", opcodes)

    def test_multi_reload_single_store(self) -> None:
        mir = """# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues
Frame Objects:
  fi#0: size=4, align=4, at location [SP]
Function Live Ins: $r59

bb.0 (%ir-block.0):
  liveins: $r59
  renamable $r0 = MOV_IMM_i32 10, 0, 0
  STORE_i32 killed renamable $r0, 0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)
  renamable $r2 = LOAD_i32 %stack.0, 0, 0, 0, 0 :: (load (s32) from %stack.0)
  renamable $r3 = LOAD_i32 %stack.0, 0, 0, 0, 0 :: (load (s32) from %stack.0)
  renamable $r4 = IADD_u32 killed renamable $r2, 0, killed renamable $r3, 0, 0

# End machine code for function __start.
"""
        mf = parse_mir(mir)
        self.assertTrue(run_valhall_unspiller_pass(mf))
        self.assertTrue(mf.frame_objects[0].is_dead)
        opcodes = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertNotIn("STORE_i32", opcodes)
        self.assertNotIn("LOAD_i32", opcodes)
        movs = [mi for mi in mf.blocks[0].instrs if mi.opcode == "MOV_i32"]
        self.assertEqual(len(movs), 3)

    def test_duplicate_src_reg_sequence_tex_noconv_not_dropped(self):
        """REG_SEQUENCE(%20, subreg_0, %20, subreg_1) feeding TEX_SINGLE_NOCONV must emit COPY."""
        from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_valhall_unspiller
        mir = """# Machine code for function __start: IsSSA, TracksLiveness
Function Live Ins:

bb.0 (%ir-block.0):
  %20:gpregs = MOV_IMM_i32 1056964608, 0, 0
  %21:gp64regs = REG_SEQUENCE %20:gpregs, %subreg.subreg_0, %20:gpregs, %subreg.subreg_1
  %22:gp64regs = TEX_SINGLE_NOCONV_i64_i64 %21:gp64regs, 0, $ud5, 0, 74260242435
  C_EOS

# End machine code for function __start.
"""
        out, _ = run_valhall_unspiller(mir)
        # Must not silently drop the second lane copy when s0.vreg == s1.vreg
        self.assertIn("COPY", out)
        self.assertIn("TEX_SINGLE_NOCONV_i64_i64", out)

    def test_store_in_atest_tex_region_does_not_reorder_pre_atest_alu(self) -> None:
        """A STORE_i32 inside an ATEST+TEX region must not trigger has_mem_store base_h reordering."""
        from mali_r54p3_cmpbe.mir_passes.mi_scheduler import _schedule_region_pre_ra
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir

        # Build a >=50-instr region containing TEX_, STORE_i32, and ATEST_XXHX,
        # where an FMUL chain and a S16_TO_F32_XH chain both feed ATEST_XXHX.
        lines = [
            "# Machine code for function __start: NoPHIs",
            "bb.0 (%ir-block.0):",
            "  %0:gpregs = LD_PKA_i32 $ur1, 0, $ur0, 0, 0",
            "  %1:gpregs = FMUL_f32 %0:gpregs, 0, $ur2, 0, 0",
            "  %2:gpregs = FADD_f32 %1:gpregs, 0, $ur3, 0, 0",
            "  %3:gpregs = S16_TO_F32_XH %0:gpregs, 0, 0",
            "  %4:gpregs = IADD_u32 %3:gpregs, 0, 1, 0, 0",
            "  %5:gpregs = IADD_u32 %4:gpregs, 0, 2, 0, 0",
            "  %6:gpregs = IADD_u32 %5:gpregs, 0, 3, 0, 0",
            "  %7:gpregs = IADD_u32 %6:gpregs, 0, 4, 0, 0",
            "  %8:gpregs = IADD_u32 %7:gpregs, 0, %2:gpregs, 0, 0",
            "  STORE_i32 %8:gpregs, 0, $d0, 0, 0, 0, 0 :: (store (s32) into %ir.1)",
            "  %9:gpregs = ATEST_XXHX %8:gpregs(tied-def 0), 0, 0, 0, $atestdatumw0, 0, 0 :: (store (s8) into Dependency)",
            "  %10:gpregs = TEX_SINGLE_CONV_i32_i64 $d0, 0, $ud1, 0, 0",
        ]
        # Pad to >= 50 instructions so has_tex_sched is True
        for k in range(11, 55):
            lines.append(f"  %{k}:gpregs = MOV_IMM_i32 {k}, 0, 0")
        lines.append("# End machine code for function __start.")
        mf = parse_mir("\n".join(lines))
        sched = _schedule_region_pre_ra(mf.blocks[0].instrs, has_blend_term=True)
        ops = [mi.opcode for mi in sched]
        # FMUL_f32 must stay ahead of S16_TO_F32_XH (not overtaken via has_mem_store base_h)
        self.assertLess(ops.index("FMUL_f32"), ops.index("S16_TO_F32_XH"))



class TestCheckpointV182Unspiller(unittest.TestCase):
    def test_livein_covered_halves_respects_lanemask(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.valhall_unspiller import _livein_covered_halves

        # $q10 covers $r20..$r23 ($h40..$h47). Mask 0xCF = 0b1100_1111 leaves $r22 ($h44,$h45) dead.
        self.assertEqual(
            _livein_covered_halves("$q10:0x00000000000000CF"),
            [40, 41, 42, 43, 46, 47],
        )
        # Without a lane mask, all 8 half-registers are live.
        self.assertEqual(
            _livein_covered_halves("$q10"),
            [40, 41, 42, 43, 44, 45, 46, 47],
        )
        # Scalar live-in without mask returns its 2 half-registers.
        self.assertEqual(_livein_covered_halves("$r52"), [104, 105])

    def test_find_instr_identity_ignores_equal_duplicates(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.mir_ir import MachineInstr, MachineOperand
        from mali_r54p3_cmpbe.mir_passes.valhall_unspiller import _find_instr_identity

        def make_ld() -> MachineInstr:
            return MachineInstr(
                opcode="LD_PKA_i128",
                defs=[MachineOperand(kind="physreg", text="$q22", is_def=True)],
                uses=[
                    MachineOperand(kind="physreg", text="$ur25"),
                    MachineOperand(kind="imm", text="0"),
                    MachineOperand(kind="physreg", text="$ur8"),
                    MachineOperand(kind="imm", text="0"),
                    MachineOperand(kind="imm", text="0"),
                ],
            )

        first = make_ld()
        second = make_ld()
        self.assertEqual(first, second)
        instrs = [first, second]
        self.assertEqual(_find_instr_identity(instrs, first), 0)
        self.assertEqual(_find_instr_identity(instrs, second), 1)


class TestCheckpointV185Unspiller(unittest.TestCase):
    """Checkpoint v185: backward free-segment scan stops before instr[0] (0x01fc2860..0x01fc3064)."""

    def test_store_at_instr_zero_preserves_free_segment(self) -> None:
        """STORE_i32 at MBB.begin() (cur == 0) must not close its source reg's free segment."""
        lines = [
            "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten, TracksDebugUserValues",
            "Frame Objects:",
            "  fi#0: size=4, align=4, at location [SP]",
            "",
            "bb.0 (%ir-block.0):",
            "  successors: %bb.1(0x80000000)",
            "  liveins: $r0",
            "  STORE_i32 killed renamable $r0, 0, %stack.0, 0, 0, 0, 0 :: (store (s32) into %stack.0)",
            "  renamable $r1 = MOV_IMM_i32 5, 0, 0",
            "  renamable $r0 = LOAD_i32 %stack.0, 0, 0, 0, 0 :: (load (s32) from %stack.0)",
            "",
            "bb.1 (%ir-block.1):",
            "  liveins: " + ", ".join(f"$r{k}" for k in range(1, 32)),
            "",
            "# End machine code for function __start.",
        ]
        mf = parse_mir("\n".join(lines))
        # In 32-reg mode, $r1..$r31 are live-out into bb.1, so only $r0 is free across [0, 2].
        # Oracle stops its backward scan before cur==0 so $r0 remains free across [0, 2] and
        # the spill+reload is eliminated in place without a redundant MOV.
        changed = run_valhall_unspiller_pass(mf, reg_mode=2)
        self.assertTrue(changed)
        self.assertTrue(mf.frame_objects[0].is_dead)
        opcodes = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertNotIn("STORE_i32", opcodes)
        self.assertNotIn("LOAD_i32", opcodes)

    def test_fe5267cd_valhall_unspiller_exact(self) -> None:
        """fe5267cd matches Oracle bit-for-bit at ValhallUnspiller after cur==0 scan fix."""
        import glob
        import subprocess
        import sys
        from pathlib import Path

        if not Path("third_party/prebuilts/ddk/libGLES_mali.so").exists():
            self.skipTest("Oracle DDK not present")
        matches = glob.glob("shaders/sweep-200/fe5267cd*.spv")
        if not matches:
            self.skipTest("fe5267cd shader not present")
        res = subprocess.run(
            [
                sys.executable, "-m", "mali_r54p3_cmpbe.cli",
                matches[0], "--start-from", "mir", "--stop-at", "ValhallUnspiller",
                "--waterfall",
            ],
            capture_output=True, text=True, timeout=120,
        )
        out = res.stdout + res.stderr
        self.assertIn(
            "ValhallUnspiller (occ=1) (MATCH)",
            out,
            f"fe5267cd failed ValhallUnspiller MATCH:\n{out[-800:]}",
        )

if __name__ == "__main__":
    unittest.main()
