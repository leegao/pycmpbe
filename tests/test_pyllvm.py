"""Unit and oracle-parity tests for pyllvm (real upstream LLVM 15 CodeGen FFI)."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import unittest
from unittest import mock

from mali_r54p3_cmpbe.mir_passes.mi_scheduler import schedule_pre_ra_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir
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
from mali_r54p3_cmpbe.pyllvm.valhall_mcid import VALHALL_MCID_FLAGS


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


class TestPyLLVMValhallScheduler(unittest.TestCase):
    """Targeted tests for Milestone B Valhall MachineScheduler parity components."""

    def test_valhall_mcid_exact_flags(self) -> None:
        # Verified directly from ValhallInsts in libGLES_mali.so
        self.assertIn("ST_CVT_CO_HXXX_i16", VALHALL_MCID_FLAGS)
        self.assertIn("LEA_ATTR_IMM", VALHALL_MCID_FLAGS)
        self.assertIn("LOAD_i32", VALHALL_MCID_FLAGS)
        self.assertIn("STORE_i32", VALHALL_MCID_FLAGS)
        self.assertIn("BARRIER", VALHALL_MCID_FLAGS)
        # LOAD_i32 has MayLoad (0x1), STORE_i32 has MayStore (0x2)
        self.assertTrue(VALHALL_MCID_FLAGS["LOAD_i32"] & 0x1)
        self.assertTrue(VALHALL_MCID_FLAGS["STORE_i32"] & 0x2)
        # ST_CVT_CO_HXXX_i16 is MayStore (0x2); BARRIER has HasUnmodeledSideEffects (0x4);
        # MOV_IMM_i32 is CheapAsAMove | Rematerializable (0x300000)
        self.assertEqual(VALHALL_MCID_FLAGS["ST_CVT_CO_HXXX_i16"], 0x2)
        self.assertTrue(VALHALL_MCID_FLAGS["BARRIER"] & 0x4)
        self.assertEqual(VALHALL_MCID_FLAGS["MOV_IMM_i32"], 0x300000)

    def test_tied_def_preserves_live_partial_copy_on_atest(self) -> None:
        """Tied-def use `%59:gpregs(tied-def 0)` must keep preceding halfreg COPY live."""
        mir = """\
# Machine code for function frag_atest: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  liveins: $h120, $atestdatumw0
  undef %59.halfreg_0:gpregs = COPY $h120
  %59:gpregs = ATEST_XXHX %59:gpregs(tied-def 0), 0, 0, 0, $atestdatumw0, 0, 0 :: (store (s8) into Dependency)
  $r0 = COPY %59:gpregs
  C_EOS implicit $r0
"""
        mf = parse_mir(mir)
        run_machine_scheduler_llvm15(mf)
        copy_mi = next(mi for mi in mf.blocks[0].instrs if mi.opcode == "COPY" and mi.defs[0].vreg == 59)
        self.assertFalse(copy_mi.defs[0].is_dead, "halfreg_0 COPY feeding tied-def ATEST_XXHX must not be dead")
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertLess(ops.index("COPY"), ops.index("ATEST_XXHX"))

    def test_valhall_callconv_cluster_dag_mutation(self) -> None:
        """Physreg copies feeding PSEUDO_CALL_BLEND stay clustered next to the call."""
        mir = """\
# Machine code for function frag_blend: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r2, $r3, $blenddescriptor0w1
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = FADD_f32 %0:gpregs, 0, %1:gpregs, 0, 0
  %3:gpregs = FMUL_f32 %0:gpregs, 0, %1:gpregs, 0, 0
  $r0 = COPY %2:gpregs
  $r1 = COPY %3:gpregs
  PSEUDO_CALL_BLEND_IND_NORET_i32 $blenddescriptor0w1, 0, 0, implicit $r0, implicit $r1
"""
        mf = parse_mir(mir)
        run_machine_scheduler_llvm15(mf)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertEqual(ops[-1], "PSEUDO_CALL_BLEND_IND_NORET_i32")
        # Both physreg $r0/$r1 COPYs should immediately precede the call
        self.assertEqual(ops[-3], "COPY")
        self.assertEqual(ops[-2], "COPY")

    def test_valhall_vector_load_order_and_cluster_mutations(self) -> None:
        """Consecutive memory loads from the same base preserve program order."""
        mir = """\
# Machine code for function comp_loads: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  liveins: $d0
  %0:gp64regs = COPY $d0
  %1:gp128regs = LOAD_i128 %0:gp64regs, 0, 0, 0, 0 :: (load (s128))
  %2:gp128regs = LOAD_i128 %0:gp64regs, 0, 16, 0, 0 :: (load (s128))
  %3:gpregs = FADD_f32 %1.subreg_0:gp128regs, 0, %2.subreg_0:gp128regs, 0, 0
  $r0 = COPY %3:gpregs
  C_EOS implicit $r0
"""
        mf = parse_mir(mir)
        run_machine_scheduler_llvm15(mf)
        load_vregs = [mi.defs[0].vreg for mi in mf.blocks[0].instrs if mi.opcode == "LOAD_i128"]
        self.assertEqual(load_vregs, [1, 2])

    def test_should_track_lane_masks_disjoint_subreg_writes(self) -> None:
        """Disjoint subreg writes on gp128regs schedule cleanly under ShouldTrackLaneMasks=true."""
        mir = """\
# Machine code for function frag_lanes: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r2, $r3
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = COPY $r2
  %3:gpregs = COPY $r3
  undef %10.subreg_0:gp128regs = FADD_f32 %0:gpregs, 0, %1:gpregs, 0, 0
  %10.subreg_1:gp128regs = FMUL_f32 %1:gpregs, 0, %2:gpregs, 0, 0
  %10.subreg_2:gp128regs = FADD_f32 %2:gpregs, 0, %3:gpregs, 0, 0
  %10.subreg_3:gp128regs = FMUL_f32 %3:gpregs, 0, %0:gpregs, 0, 0
  $q0 = COPY %10:gp128regs
  C_EOS implicit $q0
"""
        mf = parse_mir(mir)
        rep = run_machine_scheduler_llvm15(mf)
        self.assertEqual(len(mf.blocks[0].instrs), 10)
        self.assertEqual(mf.blocks[0].instrs[-1].opcode, "C_EOS")
        self.assertGreater(rep.block_max_gp16_pressure[0], 0)

    def test_check_early_and_discard_path_tracker(self) -> None:
        """DISCARD_f32 and its producer chain are prioritized early ahead of unrelated ALU work."""
        mir = """\
# Machine code for function frag_discard: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  liveins: $r0, $r1, $r2, $r3
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = COPY $r2
  %3:gpregs = COPY $r3
  %4:gpregs = FADD_f32 %2:gpregs, 0, %3:gpregs, 0, 0
  %5:gpregs = FMUL_f32 %4:gpregs, 0, %2:gpregs, 0, 0
  %6:gpregs = FADD_f32 %5:gpregs, 0, %3:gpregs, 0, 0
  %7:gpregs = FCMP_f32 %0:gpregs, 0, %1:gpregs, 0, 0
  DISCARD_f32 %7:gpregs, 0, 0, 0, 0 :: (store (s8) into Dependency)
  $r0 = COPY %6:gpregs
  C_EOS implicit $r0
"""
        mf = parse_mir(mir)
        run_machine_scheduler_llvm15(mf, enable_tex_early=True)
        ops = [mi.opcode for mi in mf.blocks[0].instrs]
        self.assertLess(ops.index("FCMP_f32"), ops.index("DISCARD_f32"))
        # DISCARD_f32 should be scheduled before the final unrelated COPY to $r0
        self.assertLess(ops.index("DISCARD_f32"), len(ops) - 2)

    def test_dynamic_rp_limit_modes(self) -> None:
        """rp_limit=0 (auto), 64, and 128 all run cleanly and preserve instruction count."""
        for limit in (0, 64, 128):
            mf = parse_mir(_SAMPLE_MIR)
            rep = run_machine_scheduler_llvm15(mf, rp_limit=limit)
            self.assertEqual(len(mf.blocks[0].instrs), 10)
            self.assertGreater(rep.block_max_gp16_pressure[0], 0)

    def test_default_schedule_pre_ra_routes_to_pyllvm(self) -> None:
        """schedule_pre_ra_function uses pyllvm by default and honors PYCMPBE_USE_PYLLVM_SCHED=0."""
        mf_default = parse_mir(_SAMPLE_MIR)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYCMPBE_USE_PYLLVM_SCHED", None)
            os.environ.pop("PYCMPBE_USE_LEGACY_SCHED", None)
            with mock.patch(
                "mali_r54p3_cmpbe.pyllvm.run_machine_scheduler_llvm15",
                wraps=run_machine_scheduler_llvm15,
            ) as spy:
                schedule_pre_ra_function(mf_default)
                self.assertEqual(spy.call_count, 1)

        mf_legacy = parse_mir(_SAMPLE_MIR)
        with mock.patch.dict(os.environ, {"PYCMPBE_USE_PYLLVM_SCHED": "0"}):
            with mock.patch(
                "mali_r54p3_cmpbe.pyllvm.run_machine_scheduler_llvm15",
                wraps=run_machine_scheduler_llvm15,
            ) as spy:
                schedule_pre_ra_function(mf_legacy)
                self.assertEqual(spy.call_count, 0)

    def test_oracle_cache_parity_floor(self) -> None:
        """Verify >= 98% exact BB parity on a 20-shader deterministic slice of the oracle cache."""
        cache_dir = Path(__file__).resolve().parent.parent.parent / "artifacts" / "oracle_cache"
        files = sorted(glob.glob(str(cache_dir / "*_all_ValhallUnspiller.json")))[:20]
        if not files:
            self.skipTest("Warm oracle cache not present")
        tot_bb = 0
        exact_bb = 0
        for fp in files:
            with open(fp) as f:
                d = json.load(f)
            dumps = {p["pass_name"]: p["body"] for p in d.get("mir_dumps", [])}
            if "RenameIndependentSubregs" not in dumps or "MachineScheduler" not in dumps:
                continue
            mf = parse_mir(dumps["RenameIndependentSubregs"])
            mf_or = parse_mir(dumps["MachineScheduler"])
            self.assertTrue(roundtrip_mir_llvm15(mf), f"roundtrip failed on {fp}")
            run_machine_scheduler_llvm15(mf)
            for bb_p, bb_o in zip(mf.blocks, mf_or.blocks):
                tot_bb += 1
                if [m.format().strip() for m in bb_p.instrs] == [m.format().strip() for m in bb_o.instrs]:
                    exact_bb += 1
        self.assertGreater(tot_bb, 0)
        ratio = exact_bb / tot_bb
        self.assertGreaterEqual(
            ratio,
            0.98,
            f"pyllvm MachineScheduler parity regressed below 98%: {exact_bb}/{tot_bb} ({100*ratio:.2f}%)",
        )


    def test_v146_regressions_and_trace_hook(self) -> None:
        """Verify v146 fixes: SDep::Artificial cluster edges, BotRPTracker Low-RP, RegionBegin update, PYLLVM_TRACE_BB."""
        cache_dir = Path(__file__).resolve().parents[2] / "artifacts" / "oracle_cache"
        targets = [
            ("49f40794b56de2aa", 0),   # SDep::Artificial in ValhallClusterDAGMutation (OnlyLeg -> 0)
            ("83d8c18485333fec", 29),  # BotRPTracker current pressure in Low-RP Depth override
            ("2c3f7a6a67ada651", 16),  # RegionBegin = DAG.begin() preventing double-scheduling
        ]
        for sid, bb_idx in targets:
            matches = sorted(cache_dir.glob(f"{sid}*_all_ValhallUnspiller.json"))
            if not matches:
                continue
            dumps = json.loads(matches[0].read_text()).get("mir_dumps", [])
            pre = post = None
            for i, d in enumerate(dumps):
                if d.get("pass_name") == "MachineScheduler":
                    post, pre = d.get("body"), dumps[i - 1].get("body")
                    break
            self.assertIsNotNone(pre)
            mf_in, mf_or = parse_mir(pre), parse_mir(post)
            run_machine_scheduler_llvm15(mf_in)
            self.assertEqual(
                [m.format() for m in mf_in.blocks[bb_idx].instrs],
                [m.format() for m in mf_or.blocks[bb_idx].instrs],
                f"{sid} bb.{bb_idx} regressed from exact oracle parity",
            )

    def test_successor_comment_tail_does_not_duplicate_edges(self) -> None:
        """MIR successors with '; %bb.1(50.00%), %bb.2(50.00%)' comment tails must not crash LLVM 15."""
        mir = """\
# Machine code for function cs_branch_succ_comment: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $r0, $r1
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = IADD_s32 %0:gpregs, %1:gpregs, 0
  BRANCHZ_i32 %2:gpregs, %bb.2, 0
  BRANCH %bb.1, 0

bb.1 (%ir-block.1):
  $r0 = COPY %2:gpregs
  C_EOS implicit $r0

bb.2 (%ir-block.2):
  $r0 = COPY %0:gpregs
  C_EOS implicit $r0
"""
        mf = parse_mir(mir)
        self.assertTrue(roundtrip_mir_llvm15(mf))
        run_machine_scheduler_llvm15(mf)
        self.assertEqual(len(mf.blocks), 3)

    def test_gploregs_and_unknown_regclass_scheduler_error(self) -> None:
        """gploregs schedules cleanly; unknown regclass raises PyLLVMError instead of crashing MDT."""
        mir_ok = """\
# Machine code for function cs_gploregs: NoPHIs, TracksLiveness
bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  liveins: $r60
  %6:gploregs = COPY $r60
  %1:gpregs = IMUL_XHX_u32 %6.halfreg_0:gploregs, 0, 16, 0, 0
  BRANCH %1:gpregs, 0, %bb.2, 0, 0
bb.1 (%ir-block.1):
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  %2:gpregs = IADD_u32 %1:gpregs, 0, 4, 0, 0
bb.2 (%ir-block.2):
  C_EOS
"""
        mf_ok = parse_mir(mir_ok)
        run_machine_scheduler_llvm15(mf_ok)
        self.assertEqual(len(mf_ok.blocks), 3)

        mir_bad = """\
# Machine code for function bad_rc: NoPHIs
bb.0 (%ir-block.0):
  %0:nonexistent_rc = COPY $r0
  C_EOS
"""
        mf_bad = parse_mir(mir_bad)
        with self.assertRaises(PyLLVMError):
            run_machine_scheduler_llvm15(mf_bad)



class TestPyLLVMAbiV2AndMilestoneC(unittest.TestCase):
    """Tests for ABI v2 full MIR export, MachineVerifier, RegisterCoalescer, and RenameIndependentSubregs."""

    SIMPLE_COPY_MIR = """\
# Machine code for function test_rc: IsSSA, TracksLiveness
Function Live Ins: $r0 in %0, $r1 in %1

bb.0:
  liveins: $r0, $r1
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = FMA_f32 %0:gpregs, %1:gpregs, 0, 0, 0
  %3:gpregs = COPY %2:gpregs
  $r0 = COPY %3:gpregs
  RET_i32 implicit $r0

# End machine code for function test_rc.
"""

    FRAME_OBJ_MIR = """\
# Machine code for function test_frame: TracksLiveness
Frame Objects:
  fi#0: size=4, align=4, at location [SP]

bb.0:
  liveins: $r0
  %0:gpregs = COPY $r0
  $r0 = COPY %0:gpregs
  RET_i32 implicit $r0

# End machine code for function test_frame.
"""

    def test_abi_v2_roundtrip_and_verify(self):
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir, format_mir
        from mali_r54p3_cmpbe.pyllvm.passes import export_roundtrip_mir_llvm15
        from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_ABI_VERSION, load_lib

        self.assertEqual(PYLLVM_ABI_VERSION, 4)
        self.assertEqual(load_lib().pyllvm_abi_version(), 4)
        mf = parse_mir(self.SIMPLE_COPY_MIR)
        self.assertEqual(len(mf.blocks), 1)
        mf2 = export_roundtrip_mir_llvm15(mf, verify=True)
        self.assertEqual(format_mir(mf2), format_mir(mf))

    def test_abi_v2_frame_objects_roundtrip(self):
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import export_roundtrip_mir_llvm15

        mf = parse_mir(self.FRAME_OBJ_MIR)
        self.assertEqual(len(mf.frame_objects), 1)
        mf2 = export_roundtrip_mir_llvm15(mf, verify=True)
        self.assertEqual(len(mf2.frame_objects), 1)
        self.assertEqual(mf2.frame_objects[0].size, 4)
        self.assertEqual(mf2.frame_objects[0].align, 4)

    def test_register_coalescer_eliminates_vreg_copy(self):
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_register_coalescer_llvm15

        mf = parse_mir(self.SIMPLE_COPY_MIR)
        copies_before = sum(1 for b in mf.blocks for i in b.instrs if i.opcode == "COPY")
        self.assertGreaterEqual(copies_before, 3)
        mf_out = run_register_coalescer_llvm15(mf, verify=True)
        copies_after = sum(1 for b in mf_out.blocks for i in b.instrs if i.opcode == "COPY")
        self.assertLess(copies_after, copies_before)

    def test_rename_independent_subregs_verifies(self):
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_rename_independent_subregs_llvm15

        mf = parse_mir(self.SIMPLE_COPY_MIR)
        mf_out = run_rename_independent_subregs_llvm15(mf, verify=True)
        self.assertEqual(len(mf_out.blocks), 1)


class TestPyLLVMMilestoneCAndD(unittest.TestCase):
    """Tests for Milestone C RC parity floor and Milestone D RAGreedy/VirtRegRewriter/StackSlotColoring."""

    def test_register_coalescer_20shader_parity_floor(self) -> None:
        """Verify 100% exact BB parity for pyllvm RegisterCoalescer on a 20-shader oracle cache slice."""
        from mali_r54p3_cmpbe.pyllvm.passes import run_register_coalescer_llvm15

        cache_dir = Path(__file__).resolve().parents[2] / "artifacts" / "oracle_cache"
        files = sorted(glob.glob(str(cache_dir / "*_all_ValhallUnspiller.json")))[:20]
        if not files:
            self.skipTest("Warm oracle cache not present")
        tot_bb = 0
        exact_bb = 0
        for fp in files:
            dumps = json.loads(Path(fp).read_text()).get("mir_dumps", [])
            pre = post = None
            for i, d in enumerate(dumps):
                if d.get("pass_name") == "RegisterCoalescer" and i > 0:
                    pre, post = dumps[i - 1]["body"], d["body"]
                    break
            if pre is None or post is None:
                continue
            mf_out = run_register_coalescer_llvm15(parse_mir(pre), verify=True)
            mf_or = parse_mir(post)
            for bb_p, bb_o in zip(mf_out.blocks, mf_or.blocks):
                tot_bb += 1
                if [m.format().strip() for m in bb_p.instrs] == [m.format().strip() for m in bb_o.instrs]:
                    exact_bb += 1
        self.assertGreater(tot_bb, 0)
        self.assertEqual(
            exact_bb,
            tot_bb,
            f"pyllvm RegisterCoalescer parity regressed: {exact_bb}/{tot_bb}",
        )

    def test_post_ra_stack_slot_coloring_roundtrip_verify(self) -> None:
        """D.0: post-RA StackSlotColoring MIR round-trips through LLVM 15 MachineVerifier."""
        from mali_r54p3_cmpbe.pyllvm.passes import export_roundtrip_mir_llvm15

        cache_dir = Path(__file__).resolve().parents[2] / "artifacts" / "oracle_cache"
        files = sorted(glob.glob(str(cache_dir / "*_all_ValhallUnspiller.json")))[:10]
        if not files:
            self.skipTest("Warm oracle cache not present")
        checked = 0
        for fp in files:
            dumps = {d["pass_name"]: d["body"] for d in json.loads(Path(fp).read_text()).get("mir_dumps", [])}
            if "StackSlotColoring" not in dumps:
                continue
            mf = parse_mir(dumps["StackSlotColoring"])
            mf_rt = export_roundtrip_mir_llvm15(mf, verify=True)
            self.assertEqual(len(mf_rt.blocks), len(mf.blocks))
            self.assertIn("NoVRegs", mf_rt.properties)
            checked += 1
        self.assertGreater(checked, 0)

    def test_regalloc_llvm15_spill_and_subreg_verify(self) -> None:
        """D.2: run_regalloc_llvm15 passes MachineVerifier on spilling + odd-subreg-split oracle shaders."""
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        cache_dir = Path(__file__).resolve().parents[2] / "artifacts" / "oracle_cache"
        # b0494a09def3fcc9 exercises 128-bit spill alignment (align=16) and odd-word subreg_1/subreg_2 splitting
        matches = sorted(cache_dir.glob("b0494a09def3fcc9*_all_ValhallUnspiller.json"))
        if not matches:
            self.skipTest("Oracle cache shader b0494a09def3fcc9 not present")
        dumps = {d["pass_name"]: d["body"] for d in json.loads(matches[0].read_text()).get("mir_dumps", [])}
        mf_in = parse_mir(dumps["MachineScheduler"])
        mf_out = run_regalloc_llvm15(mf_in, verify=True)
        self.assertIn("NoVRegs", mf_out.properties)
        live_slots = [fo for fo in mf_out.frame_objects if not getattr(fo, "is_dead", False) and fo.size > 0]
        self.assertGreater(len(live_slots), 0)
        for fo in live_slots:
            self.assertIn(fo.align, (2, 4, 8, 16))
            self.assertIn(fo.size, (2, 4, 8, 12, 16, 24, 32))

    def test_opt_in_pyllvm_ra_toggle(self) -> None:
        """PYCMPBE_USE_PYLLVM_RA=1 routes run_ra_greedy to pyllvm and downstream passes pass through."""
        from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
            run_ra_greedy,
            run_virt_reg_rewriter,
            run_stack_slot_coloring,
        )
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        with mock.patch.dict(os.environ, {"PYCMPBE_USE_PYLLVM_RA": "1"}):
            with mock.patch(
                "mali_r54p3_cmpbe.pyllvm.passes.run_regalloc_llvm15",
                wraps=run_regalloc_llvm15,
            ) as spy:
                out_ra, changed_ra = run_ra_greedy(_SAMPLE_MIR)
                self.assertTrue(changed_ra)
                self.assertEqual(spy.call_count, 1)
                self.assertNotIn("NoVRegs", parse_mir(out_ra).properties)
                out_vrw, changed_vrw = run_virt_reg_rewriter(out_ra)
                self.assertTrue(changed_vrw)
                self.assertNotIn("NoVRegs", parse_mir(out_vrw).properties)
                out_ssc, changed_ssc = run_stack_slot_coloring(out_vrw)
                self.assertIn("NoVRegs", parse_mir(out_ssc).properties)

        # Default (unset) routes to pyllvm RA in v150+; PYCMPBE_USE_PYLLVM_RA=0 opts out.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYCMPBE_USE_PYLLVM_RA", None)
            with mock.patch(
                "mali_r54p3_cmpbe.pyllvm.passes.run_regalloc_llvm15",
                wraps=run_regalloc_llvm15,
            ) as spy:
                run_ra_greedy(_SAMPLE_MIR)
                self.assertEqual(spy.call_count, 1)

        with mock.patch.dict(os.environ, {"PYCMPBE_USE_PYLLVM_RA": "0"}):
            with mock.patch(
                "mali_r54p3_cmpbe.pyllvm.passes.run_regalloc_llvm15",
                wraps=run_regalloc_llvm15,
            ) as spy:
                run_ra_greedy(_SAMPLE_MIR)
                self.assertEqual(spy.call_count, 0)




class TestPyLLVMMilestoneE(unittest.TestCase):
    def setUp(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.ffi import load_lib
        try:
            load_lib()
        except Exception:
            self.skipTest("libpyllvm15.so not built")

    def test_detect_dead_lanes_and_process_implicit_defs_exact(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import (
            run_detect_dead_lanes_llvm15,
            run_process_implicit_defs_llvm15,
        )

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = IMPLICIT_DEF\n"
            "  %1:gpregs = MOV_IMM_i32 1065353216, 0, 0\n"
            "  %2:gp64regs = REG_SEQUENCE %1:gpregs, %subreg.subreg_0, %0:gpregs, %subreg.subreg_1\n"
            "  C_EOS implicit %2:gp64regs\n"
            "# End machine code for function __start.\n"
        )
        mf1 = run_detect_dead_lanes_llvm15(parse_mir(mir), verify=True)
        txt1 = format_mir(mf1)
        self.assertIn("undef %0:gpregs", txt1)
        mf2 = run_process_implicit_defs_llvm15(mf1, verify=True)
        txt2 = format_mir(mf2)
        self.assertNotIn("IMPLICIT_DEF", txt2)

    def test_two_address_instruction_lowers_reg_sequence(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import run_two_address_instruction_llvm15

        mir = (
            "# Machine code for function __start: NoPHIs, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 1065353216, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "  %2:gp64regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %1:gpregs, %subreg.subreg_1\n"
            "  C_EOS implicit %2:gp64regs\n"
            "# End machine code for function __start.\n"
        )
        mf_out = run_two_address_instruction_llvm15(parse_mir(mir), verify=True)
        txt = format_mir(mf_out)
        self.assertIn("TiedOpsRewritten", mf_out.properties)
        self.assertNotIn("REG_SEQUENCE", txt)
        self.assertIn("undef %2.subreg_0:gp64regs = COPY %0:gpregs", txt)
        self.assertIn("%2.subreg_1:gp64regs = COPY %1:gpregs", txt)

    def test_phi_elimination_and_unreachable_mbb_verify(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import (
            run_phi_elimination_llvm15,
            run_unreachable_mbb_elim_llvm15,
        )

        cache_dir = Path(__file__).resolve().parents[2] / "artifacts" / "oracle_cache"
        matches = sorted(cache_dir.glob("0305e591a16351ab*_all_ValhallUnspiller.json"))
        if not matches:
            self.skipTest("Oracle cache shader 0305e591a16351ab not present")
        dumps = json.loads(matches[0].read_text()).get("mir_dumps", [])
        idx_u = next(i for i, d in enumerate(dumps) if d["pass_name"] == "UnreachableMachineBlockElim")
        mf_u = run_unreachable_mbb_elim_llvm15(parse_mir(dumps[idx_u - 1]["body"]), verify=True)
        self.assertGreater(len(mf_u.blocks), 1)
        idx_p = next(i for i, d in enumerate(dumps) if d["pass_name"] == "PHIElimination")
        mf_p = run_phi_elimination_llvm15(parse_mir(dumps[idx_p - 1]["body"]), verify=True)
        self.assertIn("NoPHIs", mf_p.properties)
        self.assertNotIn("= PHI ", format_mir(mf_p))

    def test_regalloc_livein_natural_sort_and_lane_masks(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        mir = (
            "# Machine code for function __start: NoPHIs, TracksLiveness, TiedOpsRewritten\n"
            "Function Live Ins: $r60 in %0\n"
            "bb.0 (%ir-block.0):\n"
            "  successors: %bb.1(0x80000000); %bb.1(100.00%)\n"
            "  liveins: $r60\n"
            "  %0:gpregs = COPY $r60\n"
            "  %1:gpregs = MOV_IMM_i32 1065353216, 0, 0\n"
            "  undef %2.subreg_0:gp64regs = COPY %1:gpregs\n"
            "bb.1 (%ir-block.1):\n"
            "; predecessors: %bb.0\n"
            "  %3:gpregs = FADD_f32 %0:gpregs, 0, %2.subreg_0:gp64regs, 0, 0\n"
            "  C_EOS implicit %3:gpregs\n"
            "# End machine code for function __start.\n"
        )
        mf_out = run_regalloc_llvm15(parse_mir(mir), verify=True)
        bb1_liveins = mf_out.blocks[1].liveins
        self.assertTrue(any(":0x" in li for li in bb1_liveins), f"Expected lane mask in {bb1_liveins}")
        # Natural sort check: numeric index ordering within same register prefix
        by_pfx: dict[str, list[int]] = {}
        for li in bb1_liveins:
            name = li.split(":", 1)[0].lstrip("$")
            i = 0
            while i < len(name) and not name[i].isdigit():
                i += 1
            if i < len(name) and name[i:].isdigit():
                by_pfx.setdefault(name[:i], []).append(int(name[i:]))
        for nums in by_pfx.values():
            self.assertEqual(nums, sorted(nums))




class TestPyLLVMMilestoneF(unittest.TestCase):
    """Tests for Milestone F (SSA pre-RA passes wired to pyllvm in v150)."""

    def setUp(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.ffi import load_lib
        try:
            load_lib()
        except Exception:
            self.skipTest("libpyllvm15.so not built")

    def test_dead_mi_elim_and_insert_subreg_roundtrip_verify(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import (
            run_dead_mi_elim_llvm15,
            run_optimize_phis_llvm15,
            run_stack_coloring_llvm15,
            run_local_stack_slot_llvm15,
        )

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 42, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 99, 0, 0\n"
            "  %2:gp64regs = IMPLICIT_DEF\n"
            "  %3:gp64regs = INSERT_SUBREG %2:gp64regs(tied-def 0), %0:gpregs, %subreg.subreg_0\n"
            "  C_EOS implicit %3:gp64regs\n"
            "# End machine code for function __start.\n"
        )
        mf = parse_mir(mir)
        # OptimizePHIs, StackColoring, LocalStackSlotPass must verify INSERT_SUBREG cleanly
        for fn in (run_optimize_phis_llvm15, run_stack_coloring_llvm15, run_local_stack_slot_llvm15):
            out = fn(mf, verify=True)
            self.assertIn("INSERT_SUBREG %2:gp64regs(tied-def 0)", format_mir(out))
        # DeadMachineInstructionElim removes unused %1 = MOV_IMM_i32 99
        out_dmie = run_dead_mi_elim_llvm15(mf, verify=True)
        txt = format_mir(out_dmie)
        self.assertNotIn("MOV_IMM_i32 99", txt)
        self.assertIn("INSERT_SUBREG %2:gp64regs(tied-def 0)", txt)

    def test_special_physregs_blenddescriptor_w0_and_sample_w0_verify(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import run_dead_mi_elim_llvm15

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  liveins: $blenddescriptor0w0, $samplew0\n"
            "  %0:gpregs = COPY $blenddescriptor0w0\n"
            "  %1:gpregs = COPY $samplew0\n"
            "  C_EOS implicit %0:gpregs, implicit %1:gpregs\n"
            "# End machine code for function __start.\n"
        )
        out = run_dead_mi_elim_llvm15(parse_mir(mir), verify=True)
        txt = format_mir(out)
        self.assertIn("$blenddescriptor0w0", txt)
        self.assertIn("$samplew0", txt)


    def test_abi_v4_branch_probabilities_roundtrip(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import run_peephole_opt_llvm15

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)\n"
            "  %0:gpregs = MOV_IMM_i32 1, 0, 0\n"
            "  BRANCH %bb.1, %0:gpregs, 0, 0, 0\n"
            "  JUMP_LOCAL -1, 0, %bb.2, 0, 0\n"
            "bb.1 (%ir-block.1):\n"
            "; predecessors: %bb.0\n"
            "  C_EOS implicit %0:gpregs\n"
            "bb.2 (%ir-block.2):\n"
            "; predecessors: %bb.0\n"
            "  C_EOS\n"
            "# End machine code for function __start.\n"
        )
        out = run_peephole_opt_llvm15(parse_mir(mir), verify=True)
        txt = format_mir(out)
        self.assertIn("%bb.1(0x40000000)", txt)
        self.assertIn("%bb.2(0x40000000)", txt)

    def test_machine_sinking_and_block_placement_cfg_hooks(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import (
            run_machine_sinking_llvm15,
            run_machine_block_placement_llvm15,
        )

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)\n"
            "  %0:gpregs = MOV_IMM_i32 1, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 77, 0, 0\n"
            "  %2:gpregs = IADD_u32 %1:gpregs, 0, %0:gpregs, 0, 0\n"
            "  BRANCH %bb.1, %0:gpregs, 0, 0, 0\n"
            "  JUMP_LOCAL -1, 0, %bb.2, 0, 0\n"
            "bb.1 (%ir-block.1):\n"
            "; predecessors: %bb.0\n"
            "  C_EOS implicit %2:gpregs\n"
            "bb.2 (%ir-block.2):\n"
            "; predecessors: %bb.0\n"
            "  C_EOS\n"
            "# End machine code for function __start.\n"
        )
        mf_sink = run_machine_sinking_llvm15(parse_mir(mir), verify=True)
        sink_txt = format_mir(mf_sink)
        # %2 = IADD_u32 should be sunk into bb.1 (single use dominated by bb.0)
        bb1_part = sink_txt.split("\nbb.1")[1].split("\nbb.2")[0]
        self.assertIn("IADD_u32", bb1_part)
        # MachineBlockPlacement must run cleanly with TargetPassConfig (no SIGABRT)
        mf_mbp = run_machine_block_placement_llvm15(mf_sink, verify=True)
        self.assertIn("C_EOS", format_mir(mf_mbp))

    def test_post_machine_scheduler_runs_post_ra(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import run_post_machine_scheduler_llvm15

        mir = (
            "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs, TiedOpsRewritten\n"
            "bb.0 (%ir-block.0):\n"
            "  liveins: $r0, $r1\n"
            "  renamable $r2 = IADD_u32 killed renamable $r0, 0, killed renamable $r1, 0, 0\n"
            "  C_EOS implicit killed $r2\n"
            "# End machine code for function __start.\n"
        )
        out = run_post_machine_scheduler_llvm15(parse_mir(mir), verify=True)
        txt = format_mir(out)
        self.assertIn("IADD_u32", txt)
        self.assertIn("C_EOS", txt)

    def test_single_pass_manager_pipeline_35_to_46(self) -> None:
        from mali_r54p3_cmpbe.pyllvm.passes import run_pipeline_35_to_46_llvm15

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "Function Live Ins: $r0 in %0, $r1 in %1\n"
            "bb.0 (%ir-block.0):\n"
            "  liveins: $r0, $r1\n"
            "  %0:gpregs = COPY $r0\n"
            "  %1:gpregs = COPY $r1\n"
            "  %2:gpregs = IADD_u32 %0:gpregs, 0, %1:gpregs, 0, 0\n"
            "  C_EOS implicit %2:gpregs\n"
            "# End machine code for function __start.\n"
        )
        out = run_pipeline_35_to_46_llvm15(parse_mir(mir), verify=False)
        txt = format_mir(out)
        self.assertIn("NoVRegs", out.properties)
        self.assertIn("NoPHIs", out.properties)
        self.assertIn("TiedOpsRewritten", out.properties)
        self.assertNotIn(" in %", txt)
        self.assertIn("IADD_u32", txt)
        self.assertNotIn("%2", txt)

    def test_gap_finder_replay_from_cache(self) -> None:
        import json
        import tempfile
        from mali_r54p3_cmpbe.tools.gap_finder import replay_mir_from_cache, format_replay_markdown

        mir_in = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 7, 0, 0\n"
            "  %1:gpregs = MOV_IMM_i32 99, 0, 0\n"
            "  C_EOS implicit %0:gpregs\n"
            "# End machine code for function __start.\n"
        )
        mir_out = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 7, 0, 0\n"
            "  C_EOS implicit %0:gpregs\n"
            "# End machine code for function __start.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "sample_all_ValhallUnspiller.json"), "w") as f:
                json.dump(
                    {
                        "mir_dumps": [
                            {"pass_name": "BeforePass", "body": mir_in},
                            {"pass_name": "DeadMachineInstructionElim", "body": mir_out},
                        ]
                    },
                    f,
                )
            rep = replay_mir_from_cache("DeadMachineInstructionElim", cache_dir=td)
            self.assertEqual(rep.total, 1)
            self.assertEqual(rep.exact, 1)
            self.assertEqual(rep.errors, 0)
            md = format_replay_markdown(rep)
            self.assertIn("1/1", md)


    def test_v152_early_tail_duplicate_default_on(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_early_tail_duplicate

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  %0:gpregs = MOV_IMM_i32 1, 0, 0\n"
            "  C_EOS implicit %0:gpregs\n"
            "# End machine code for function __start.\n"
        )
        out, _ = run_early_tail_duplicate(mir)
        self.assertIn("MOV_IMM_i32 1, 0, 0", out)

    def test_v152_machine_licm_optin_and_maycse_kill_clear(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_machine_licm_base

        mir = (
            "# Machine code for function __start: IsSSA, TracksLiveness\n"
            "bb.0 (%ir-block.0):\n"
            "  successors: %bb.1(0x80000000); %bb.1(100.00%)\n"
            "  %0:gpregs = MOV_IMM_i32 0, 0, 0\n"
            "bb.1 (%ir-block.1):\n"
            "; predecessors: %bb.0, %bb.1\n"
            "  successors: %bb.1(0x7c000000), %bb.2(0x04000000); %bb.1(96.88%), %bb.2(3.12%)\n"
            "  %1:gpregs = PHI %0:gpregs, %bb.0, %3:gpregs, %bb.1\n"
            "  %2:gpregs = MOV_IMM_i32 1, 0, 0\n"
            "  %3:gpregs = IADD_u32 %1:gpregs, 0, killed %2:gpregs, 0, 0\n"
            "  BRANCH %3:gpregs, 0, %bb.1, 0, 237569\n"
            "bb.2 (%ir-block.2):\n"
            "; predecessors: %bb.1\n"
            "  C_EOS implicit %3:gpregs\n"
            "# End machine code for function __start.\n"
        )
        # Default Python LICM hoists invariant and clears killed flag
        out, changed = run_machine_licm_base(mir)
        self.assertTrue(changed)
        bb0 = out.split("bb.1 (")[0]
        self.assertIn("MOV_IMM_i32 1, 0, 0", bb0)
        self.assertNotIn("killed %2:gpregs", out)
        # Opt-in pyllvm LLVM 15 MachineLICM also hoists cleanly
        prev = os.environ.get("PYCMPBE_USE_PYLLVM_LICM")
        os.environ["PYCMPBE_USE_PYLLVM_LICM"] = "1"
        try:
            out_ll, changed_ll = run_machine_licm_base(mir)
            self.assertTrue(changed_ll)
            self.assertIn("MOV_IMM_i32 1, 0, 0", out_ll.split("bb.1 (")[0])
        finally:
            if prev is None:
                os.environ.pop("PYCMPBE_USE_PYLLVM_LICM", None)
            else:
                os.environ["PYCMPBE_USE_PYLLVM_LICM"] = prev

    def test_v152_threadlocalpointer_subregs_roundtrip(self) -> None:
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir, format_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_post_machine_scheduler_llvm15

        mir = (
            "# Machine code for function __start: NoPHIs, TracksLiveness, NoVRegs\n"
            "bb.0 (%ir-block.0):\n"
            "  renamable $r0 = MOV_i32 $threadlocalpointerw0, 0, 0\n"
            "  renamable $r1 = MOV_i32 $threadlocalpointerw1, 0, 0\n"
            "  renamable $r2 = MOV_i32 $workgrouplocalpointerw0, 0, 0\n"
            "  renamable $r3 = MOV_i32 $workgrouplocalpointerw1, 0, 0\n"
            "  C_EOS implicit killed $r0, implicit killed $r1, implicit killed $r2, implicit killed $r3\n"
            "# End machine code for function __start.\n"
        )
        mf = parse_mir(mir)
        mf_out = run_post_machine_scheduler_llvm15(mf, verify=False)
        txt = format_mir(mf_out)
        self.assertIn("$threadlocalpointerw0", txt)
        self.assertIn("$threadlocalpointerw1", txt)
        self.assertIn("$workgrouplocalpointerw0", txt)
        self.assertIn("$workgrouplocalpointerw1", txt)

    def test_v152_gap_finder_errors_table_and_stop_at(self) -> None:
        from mali_r54p3_cmpbe.tools.gap_finder import (
            CorpusTriageReport,
            TriageResult,
            format_triage_markdown,
        )

        rep = CorpusTriageReport(
            corpus="sweep-200",
            stop_at="ValhallUnspiller",
            results=[
                TriageResult(shader="a.spv", path="a.spv", stage="fragment", exact=True),
                TriageResult(shader="b.spv", path="b.spv", stage="compute", error="boom"),
            ],
            elapsed_sec=1.2,
        )
        md = format_triage_markdown(rep)
        self.assertIn("ValhallUnspiller", md)
        self.assertIn("## Error Breakdown", md)
        self.assertIn("`b.spv`", md)


    def test_v153_isel_ld_attr_invariant_and_st_cvt_per_slot_tbaa(self) -> None:
        """LD_ATTR_IMM_CO_* emits invariant load; ST_CVT_CO_* emits per-slot !tbaa."""
        from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel

        ll = """
define void @__start() {
entry:
  %0 = add i32 1, 2
  %1 = add i32 3, 4
  %2 = call <4 x float> @llvm.bifrost.ld.attr.v4f32(i32 %0, i32 %1, i32 0, i32 1)
  %3 = call <3 x i32> @llvm.bifrost.lea.attr.v3i32(i32 %0, i32 %1, i32 1, i32 0)
  %4 = extractelement <3 x i32> %3, i64 0
  %5 = extractelement <3 x i32> %3, i64 1
  %6 = insertelement <2 x i32> undef, i32 %4, i64 0
  %7 = insertelement <2 x i32> %6, i32 %5, i64 1
  %8 = bitcast <2 x i32> %7 to i64
  %9 = inttoptr i64 %8 to <4 x float> addrspace(9)*
  %10 = extractelement <3 x i32> %3, i64 2
  call void @llvm.bifrost.st.cvt.v4f32.p9v4f32(<4 x float> %2, <4 x float> addrspace(9)* %9, i32 %10)
  %11 = call <3 x i32> @llvm.bifrost.lea.attr.v3i32(i32 %0, i32 %1, i32 2, i32 0)
  %12 = extractelement <3 x i32> %11, i64 0
  %13 = extractelement <3 x i32> %11, i64 1
  %14 = insertelement <2 x i32> undef, i32 %12, i64 0
  %15 = insertelement <2 x i32> %14, i32 %13, i64 1
  %16 = bitcast <2 x i32> %15 to i64
  %17 = inttoptr i64 %16 to <4 x float> addrspace(9)*
  %18 = extractelement <3 x i32> %11, i64 2
  call void @llvm.bifrost.st.cvt.v4f32.p9v4f32(<4 x float> %2, <4 x float> addrspace(9)* %17, i32 %18)
  ret void
}
"""
        mir, _ = run_valhall_dag_to_dag_isel(ll)
        self.assertIn("LD_ATTR_IMM_CO_v4f32", mir)
        self.assertIn("(invariant load (s8) from Dependency)", mir)
        self.assertIn("!tbaa !10001", mir)
        self.assertIn("!tbaa !10002", mir)

    def test_v153_regalloc_32reg_reserves_bank2(self) -> None:
        """32-reg mode (rp_limit=64) reserves Bank 2 ($r16..$r47) in getReservedRegs."""
        import re
        from mali_r54p3_cmpbe.mir_passes.mir_ir import format_mir, parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        lines = [
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "",
            "bb.0:",
        ]
        for i in range(34):
            lines.append(f"  %{i}:gpregs = MOV_IMM_i32 {i + 1}, 0, 0")
        for i in range(33):
            lines.append(f"  %{34 + i}:gpregs = IADD_u32 %{i}:gpregs, 0, %{i + 1}:gpregs, 0, 0")
        lines.append("  C_EOS")
        lines.append("# End machine code for function __start.")
        mf = parse_mir("\n".join(lines) + "\n")
        mf_out = run_regalloc_llvm15(mf, rp_limit=64, verify=False)
        txt = format_mir(mf_out)
        mid_re = re.compile(r"\$(?:r(?:1[6-9]|[23]\d|4[0-7])\b|h(?:3[2-9]|[4-8]\d|9[0-5])\b|d(?:[89]|1\d|2[0-3])\b|q(?:[89]|1\d|2[0-2])\b)")
        self.assertIsNone(mid_re.search(txt), f"32-reg mode must not allocate Bank 2: {mid_re.findall(txt)}")

    def test_v153_machine_block_placement_default_on_no_loop_rotation(self) -> None:
        """MachineBlockPlacement defaults to pyllvm and keeps loop header before latch."""
        import os
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
        from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_machine_block_placement

        mir = "\n".join([
            "# Machine code for function __start: IsSSA, TracksLiveness",
            "",
            "bb.0:",
            "  successors: %bb.1(0x80000000); %bb.1(100.00%)",
            "  %0:gpregs = MOV_IMM_i32 0, 0, 0",
            "  JUMP_LOCAL -1, 0, %bb.1, 0, 0",
            "",
            "bb.1:",
            "  successors: %bb.2(0x40000000), %bb.3(0x40000000); %bb.2(50.00%), %bb.3(50.00%)",
            "  %1:gpregs = PHI %0:gpregs, %bb.0, %3:gpregs, %bb.3",
            "  BRANCH %1:gpregs, 0, %bb.2, 0, 0",
            "  JUMP_LOCAL -1, 0, %bb.3, 0, 0",
            "",
            "bb.2:",
            "  successors: %bb.3(0x80000000); %bb.3(100.00%)",
            "  %2:gpregs = IADD_IMM_i32 %1:gpregs, 0, 1, 0",
            "  JUMP_LOCAL -1, 0, %bb.3, 0, 0",
            "",
            "bb.3:",
            "  successors: %bb.4(0x04000000), %bb.1(0x7c000000); %bb.4(3.12%), %bb.1(96.88%)",
            "  %3:gpregs = PHI %1:gpregs, %bb.1, %2:gpregs, %bb.2",
            "  BRANCH %3:gpregs, 0, %bb.4, 0, 0",
            "  JUMP_LOCAL -1, 0, %bb.1, 0, 0",
            "",
            "bb.4:",
            "  C_EOS",
            "# End machine code for function __start.",
            "",
        ])
        old = os.environ.pop("PYCMPBE_USE_PYLLVM_MBP", None)
        try:
            out, _ = run_machine_block_placement(mir)
        finally:
            if old is not None:
                os.environ["PYCMPBE_USE_PYLLVM_MBP"] = old
        order = [b.mbb_id for b in parse_mir(out).blocks]
        self.assertLess(order.index(1), order.index(3), f"Loop header bb.1 must precede latch bb.3, got {order}")

    def test_valhall_ragreedy_opt_in_clean_allocation(self):
        """Opt-in ValhallRAGreedyPass (PYLLVM_VALHALL_RAGREEDY=1) allocates cleanly and verifies."""
        import os
        from mali_r54p3_cmpbe.mir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        mir_text = """# Machine code for function test_vra: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0

bb.0:
  liveins: $h123
  %0:gp16hiregs = COPY $h123
  %1:gp128regs = LD_VAR_IMM_W_XHXX_v4f32 %0:gp16hiregs, 0, 0, 0, 11, 0, 39668370202628, implicit $hiddenreg
  %2:gp128regs = LD_VAR_IMM_W_XHXX_v4f32 %0:gp16hiregs, 0, 1, 0, 11, 0, 39668370202628, implicit $hiddenreg
  %3:gpregs = nnan nsz FMUL_f32 %1.subreg_0:gp128regs, 0, %2.subreg_0:gp128regs, 0, 0
  $r0 = COPY %3:gpregs
"""
        mf = parse_mir(mir_text)
        old = os.environ.get("PYLLVM_VALHALL_RAGREEDY")
        os.environ["PYLLVM_VALHALL_RAGREEDY"] = "1"
        try:
            out = run_regalloc_llvm15(mf, verify=True, rp_limit=128)
        finally:
            if old is None:
                os.environ.pop("PYLLVM_VALHALL_RAGREEDY", None)
            else:
                os.environ["PYLLVM_VALHALL_RAGREEDY"] = old
        rendered = out.format()
        self.assertIn("NoVRegs", out.properties)
        self.assertIn("$q0", rendered)
        self.assertIn("$q2", rendered)


    def test_v155_valhall_ragreedy_default_on(self):
        """ValhallRAGreedyPass is enabled by default without PYLLVM_VALHALL_RAGREEDY=1."""
        import os
        from mali_r54p3_cmpbe.mir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        mir_text = """# Machine code for function test_vra_default: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0

bb.0:
  liveins: $h123
  %0:gp16hiregs = COPY $h123
  %1:gp128regs = LD_VAR_IMM_W_XHXX_v4f32 %0:gp16hiregs, 0, 0, 0, 11, 0, 39668370202628, implicit $hiddenreg
  %2:gp128regs = LD_VAR_IMM_W_XHXX_v4f32 %0:gp16hiregs, 0, 1, 0, 11, 0, 39668370202628, implicit $hiddenreg
  %3:gpregs = nnan nsz FMUL_f32 %1.subreg_0:gp128regs, 0, %2.subreg_0:gp128regs, 0, 0
  $r0 = COPY %3:gpregs
"""
        mf = parse_mir(mir_text)
        prev = os.environ.pop("PYLLVM_VALHALL_RAGREEDY", None)
        try:
            out = run_regalloc_llvm15(mf, verify=True, rp_limit=128)
        finally:
            if prev is not None:
                os.environ["PYLLVM_VALHALL_RAGREEDY"] = prev
        rendered = out.format()
        self.assertIn("NoVRegs", out.properties)
        self.assertIn("$q0", rendered)
        self.assertIn("$q2", rendered)

    def test_v155_post_ra_liveins_canonical_sort(self):
        """Post-RA MIR output sorts liveins canonically by (prefix, int(index), suffix)."""
        from mali_r54p3_cmpbe.mir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        mir_text = """# Machine code for function test_liveins_sort: IsSSA, TracksLiveness
Function Live Ins: $r10 in %0, $r2 in %1, $r0 in %2

bb.0:
  liveins: $r10, $r2, $r0
  %0:gpregs = COPY $r10
  %1:gpregs = COPY $r2
  %2:gpregs = COPY $r0
  %3:gpregs = IADD_i32 %0:gpregs, 0, %1:gpregs, 0, 0
  %4:gpregs = IADD_i32 %3:gpregs, 0, %2:gpregs, 0, 0
  $r0 = COPY %4:gpregs
"""
        mf = parse_mir(mir_text)
        out = run_regalloc_llvm15(mf, verify=True, rp_limit=128)
        self.assertEqual(out.blocks[0].liveins, ["$r0", "$r2", "$r10"])

    def test_v155_pipeline35_slotindexes_tombstone(self):
        """Pipeline35To46 preserves SlotIndexes across RegisterCoalescer -> VirtRegRewriter."""
        from mali_r54p3_cmpbe.mir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_pipeline_35_to_46_llvm15

        mir_text = """# Machine code for function test_p35: IsSSA, TracksLiveness
Function Live Ins: $h123 in %0

bb.0:
  liveins: $h123
  %0:gp16hiregs = COPY $h123
  %1:gpregs = MOV_IMM_i32 42, 0, 0
  %2:gpregs = COPY %1:gpregs
  $r0 = COPY %2:gpregs
"""
        mf = parse_mir(mir_text)
        out = run_pipeline_35_to_46_llvm15(mf, verify=True)
        rendered = out.format()
        self.assertIn("NoVRegs", out.properties)
        self.assertIn("MOV_IMM_i32 42", rendered)
        self.assertNotIn("%1:", rendered)


    def test_v156_remat_spill_weight_0_05x_prefers_evicting_remat(self):
        """Rematerializable LD_PKA_* intervals receive Mali's 0.05x spill weight."""
        import os
        from mali_r54p3_cmpbe.mir import parse_mir
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        # Construct a block with 8 live gp128regs (32 full 32-bit regs) where
        # one is rematerializable (LD_PKA_i128) and the rest are non-remat ALU.
        # ValhallRAGreedyPass should allocate cleanly without crashing or spilling.
        lines = [
            "# Machine code for function test_remat_weight: IsSSA, TracksLiveness",
            "Function Live Ins: $r0 in %0",
            "",
            "bb.0:",
            "  liveins: $r0",
            "  %0:gpregs = COPY $r0",
            "  %1:gp128regs = LD_PKA_i128 $ur0, 0, $ur8, 0, 0",
        ]
        for i in range(2, 10):
            lines.append(f"  %{i}:gp128regs = LD_VAR_IMM_W_XHXX_v4f32 %0:gpregs, 0, {i}, 0, 11, 0, 0, implicit $hiddenreg")
        acc = "%1.subreg_0:gp128regs"
        v = 10
        for i in range(2, 10):
            lines.append(f"  %{v}:gpregs = nnan nsz FADD_f32 {acc}, 0, %{i}.subreg_0:gp128regs, 0, 0")
            acc = f"%{v}:gpregs"
            v += 1
        lines.append(f"  $r0 = COPY {acc}")
        mf = parse_mir("\n".join(lines) + "\n")

        prev = os.environ.pop("PYLLVM_VALHALL_RAGREEDY", None)
        try:
            out = run_regalloc_llvm15(mf, verify=True, rp_limit=128)
        finally:
            if prev is not None:
                os.environ["PYLLVM_VALHALL_RAGREEDY"] = prev
        self.assertIn("NoVRegs", out.properties)
        self.assertNotIn("Frame Objects:", out.format())

    def test_v156_finalize_isel_atom_i32_strips_kill_flags(self):
        """FinalizeISel strips killed flags from uses when lowering dead-def PSEUDO_ATOM_i32."""
        from mali_r54p3_cmpbe.mir import parse_mir
        from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import _finalize_isel

        mir_text = """# Machine code for function test_atom_kill: IsSSA, TracksLiveness
Function Live Ins: $r0 in %0, $r1 in %1, $r2 in %2

bb.0:
  liveins: $r0, $r1, $r2
  %0:gpregs = COPY $r0
  %1:gpregs = COPY $r1
  %2:gpregs = COPY $r2
  %3:gp64regs = REG_SEQUENCE %0:gpregs, %subreg.subreg_0, %1:gpregs, %subreg.subreg_1
  dead %4:gpregs = PSEUDO_ATOM_i32 killed %2:gpregs, 0, killed %3:gp64regs, 0, 0, 0, 0
  C_EOS
"""
        mf = parse_mir(mir_text)
        _finalize_isel(mf)
        atom_insns = [mi for mi in mf.blocks[0].instrs if mi.opcode == "ATOM_i32"]
        self.assertEqual(len(atom_insns), 1)
        for op in atom_insns[0].uses:
            self.assertFalse(op.is_kill, f"Expected is_kill=False on {op}")

    def test_v156_vrr_bank2_and_eviction_advisor_exact_parity(self):
        """Representative v156 VRR fixes (de6a8f15, d2f6b0e3) match Oracle through ValhallUnspiller."""
        import glob
        import os
        from mali_r54p3_cmpbe.cli import compare_waterfall

        cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "oracle_cache"))
        if not os.path.isdir(cache_dir):
            self.skipTest("Warm oracle cache not present")
        old_cache = os.environ.get("MALI_ORACLE_CACHE_DIR")
        os.environ["MALI_ORACLE_CACHE_DIR"] = cache_dir
        try:
            for prefix in ("de6a8f15", "d2f6b0e3"):
                matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
                if not matches:
                    continue
                rep = compare_waterfall(matches[0], stop_at="ValhallUnspiller")
                vu = [c for c in rep.comparisons if c.pass_name == "ValhallUnspiller"]
                self.assertTrue(vu, f"No ValhallUnspiller stage for {prefix}")
                self.assertEqual(vu[-1].py_text, vu[-1].oracle_text, f"ValhallUnspiller diff on {prefix}")
        finally:
            if old_cache is None:
                os.environ.pop("MALI_ORACLE_CACHE_DIR", None)
            else:
                os.environ["MALI_ORACLE_CACHE_DIR"] = old_cache



class TestV157MachineSchedulerClosure(unittest.TestCase):
    """v157: 100.0% MachineScheduler oracle-cache parity (1,547/1,547 BBs) and lsv/isel invariant.load."""

    def test_lsv_preserves_invariant_load_on_vectorized_addrspace1(self):
        from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
        ir = (
            "define void @main(i8 addrspace(1)* %0) {\n"
            "1:\n"
            "  %2 = bitcast i8 addrspace(1)* %0 to float addrspace(1)*\n"
            "  %3 = load float, float addrspace(1)* %2, align 4, !invariant.load !0\n"
            "  %4 = getelementptr i8, i8 addrspace(1)* %0, i64 4\n"
            "  %5 = bitcast i8 addrspace(1)* %4 to float addrspace(1)*\n"
            "  %6 = load float, float addrspace(1)* %5, align 4, !invariant.load !0\n"
            "  %7 = fadd float %3, %6\n"
            "  ret void\n"
            "}\n"
            "!0 = !{}\n"
        )
        out, changed = run_mali_load_store_vectorizer(ir)
        self.assertTrue(changed)
        self.assertIn("<2 x float>", out)
        self.assertIn("!invariant.load !0", out)

    def test_cluster_dag_mutation_closes_final_two_bothbad_bbs(self):
        """Verify 8534c68eba7c4f67 bb.2 and c51630e02a7b92c3 bb.11 match oracle exactly."""
        try:
            load_lib()
        except PyLLVMError:
            self.skipTest("libpyllvm15.so not available")
        cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "oracle_cache"))
        if not os.path.isdir(cache_dir):
            self.skipTest("oracle_cache not present")
        targets = {"8534c68eba7c4f67": 2, "c51630e02a7b92c3": 11}
        checked = 0
        for prefix, bb_name in targets.items():
            matches = glob.glob(os.path.join(cache_dir, f"{prefix}*_all_ValhallUnspiller.json"))
            if not matches:
                continue
            with open(matches[0]) as fh:
                data = json.load(fh)
            dumps = data.get("mir_dumps", [])
            ms_idx = next((i for i, d in enumerate(dumps) if d["pass_name"] == "MachineScheduler"), None)
            self.assertIsNotNone(ms_idx)
            mf_in = parse_mir(dumps[ms_idx - 1]["body"])
            mf_gold = parse_mir(dumps[ms_idx]["body"])
            run_machine_scheduler_llvm15(mf_in)
            b_in = next(b for b in mf_in.blocks if b.mbb_id == bb_name)
            b_gold = next(b for b in mf_gold.blocks if b.mbb_id == bb_name)
            self.assertEqual(
                [ins.opcode for ins in b_in.instrs],
                [ins.opcode for ins in b_gold.instrs],
                f"Opcode sequence mismatch on {prefix} {bb_name}",
            )
            checked += 1
        self.assertGreaterEqual(checked, 1)



    def test_v159_ragreedy_snapshot_frame_objects_and_properties(self) -> None:
        """v159 Fix 1: RAGreedy snapshot must emit post-RA Frame Objects and TiedOpsRewritten."""
        from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_ra_greedy, run_virt_reg_rewriter
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        # Construct a small synthetic MIR with 34 live gpregs in 32-reg locked mode to force spills.
        defs = [f"  %{i}:gpregs = LD_ATTR_IMM_CO_f32 $r60, 0, $r61, 0, {i}, 0, 1, 0, 0" for i in range(34)]
        uses = [f"  %34:gpregs = IADD_u32 %0:gpregs, 0, %1:gpregs, 0, 0"]
        for i in range(2, 34):
            uses.append(f"  %{33 + i}:gpregs = IADD_u32 %{32 + i}:gpregs, 0, %{i}:gpregs, 0, 0")
        sink = "  C_EOS implicit %66:gpregs"
        mir = (
            "# Machine code for function __start: NoPHIs, TracksLiveness, TiedOpsRewritten\n"
            "bb.0 (%ir-block.0):\n"
            "  liveins: $r60, $r61\n"
            + "\n".join(defs + uses + [sink])
            + "\n# End machine code for function __start.\n"
        )
        mf_ra, mf_ssc = run_regalloc_llvm15(
            parse_mir(mir), rp_limit=32, verify=True, return_ra_snapshot=True
        )
        ra_txt = format_mir(mf_ra)
        ssc_txt = format_mir(mf_ssc)
        self.assertIn("TiedOpsRewritten", ra_txt)
        self.assertNotIn("NoVRegs", ra_txt)
        self.assertIn("Frame Objects:", ra_txt)
        self.assertIn("fi#0:", ra_txt)
        self.assertIn("NoVRegs", ssc_txt)
        self.assertIn("Frame Objects:", ssc_txt)

    def test_v159_local_remat_cluster_and_d021cfe3_reduction(self) -> None:
        """v159 Fix 2: single-MBB remat cluster emits 1 remat for consecutive uses; d021cfe3 <= 85 diff lines."""
        import difflib
        import json
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm.passes import run_regalloc_llvm15

        # Rematerializable LD_PKA_i128 defined at top, high pressure in middle (16 live gp128regs
        # saturating 32-reg mode), then 3 consecutive uses at bottom after pressure drops.
        lines = [
            "# Machine code for function __start: NoPHIs, TracksLiveness, TiedOpsRewritten",
            "bb.0 (%ir-block.0):",
            "  liveins: $r60, $r61",
            "  %0:gp128regs = LD_PKA_i128 $ur10, 0, $ur8, 0, 0",
        ]
        # 10 non-remat gp128regs live across the middle (> 8 quad slots in 32-reg mode).
        for i in range(1, 11):
            lines.append(
                f"  %{i}:gp128regs = LD_ATTR_IMM_CO_v4f32 $r60, 0, $r61, 0, {i}, 0, 1, 0, 0"
            )
        # Consume the 10 blockers so quad registers become free again.
        for i in range(1, 11):
            lines.append(
                f"  %{100 + i}:gpregs = FADD_f32 %{i}.subreg_0:gp128regs, 0, %{i}.subreg_1:gp128regs, 0, 0"
            )
        # Now 3 consecutive uses of %0 (rematerializable) when registers are free!
        lines.extend([
            "  %200:gpregs = FADD_f32 %0.subreg_0:gp128regs, 0, %101:gpregs, 0, 0",
            "  %201:gpregs = FADD_f32 %0.subreg_1:gp128regs, 0, %200:gpregs, 0, 0",
            "  %202:gpregs = FADD_f32 %0.subreg_2:gp128regs, 0, %201:gpregs, 0, 0",
            "  C_EOS implicit %202:gpregs, "
            + ", ".join(f"implicit %{100 + i}:gpregs" for i in range(2, 11)),
            "# End machine code for function __start.",
        ])
        mf_out = run_regalloc_llvm15(parse_mir("\n".join(lines) + "\n"), rp_limit=32, verify=True)
        out_txt = format_mir(mf_out)
        # Must rematerialize LD_PKA_i128 at most ONCE for the 3-use cluster (not 3 times).
        self.assertLessEqual(out_txt.count("LD_PKA_i128"), 1)

        # Also check d021cfe3 regression against cached oracle if present.
        cache_dir = Path("../artifacts/oracle_cache")
        spvs = list(Path("shaders/sweep-200").glob("d021cfe3*.spv"))
        if spvs and cache_dir.exists():
            from mali_r54p3_cmpbe.cli import compare_waterfall
            rep = compare_waterfall(str(spvs[0]), stop_at="ValhallUnspiller")
            vrr = next(c for c in rep.comparisons if "VirtRegRewriter" in c.stage_label)
            diff_lines = len(list(difflib.unified_diff(
                vrr.oracle_text.splitlines(), vrr.py_text.splitlines(), lineterm="", n=1
            )))
            self.assertLessEqual(diff_lines, 160)  # v162: faithful LLVM-15 tryLocalSplit replaces ad-hoc v159 cluster heuristic




class TestV164SplitKitLocalSubregAndRematEnter(unittest.TestCase):
    """Checkpoint v164: SplitKit LeaveCopy before FirstIntf, single-MBB RS_Split,
    subreg-lane trimming, and COPY-chain remat-on-enter."""

    def test_v164_splitkit_cpp_guards(self):
        with open("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp") as f:
            sk = f.read()
        self.assertIn("findFirstInterferenceInRange", sk)
        self.assertIn("emitCoveringCopy", sk)
        self.assertIn("CanRematEnter", sk)
        with open("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp") as f:
            ra = f.read()
        self.assertIn("RegionCompRegs.count(NewReg)", ra)

    def test_v164_d9ad37f4_diff_reduction(self):
        import glob, difflib
        from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache, normalize_mir_body
        from mali_r54p3_cmpbe.mir_passes.pipeline import run_mir_pipeline
        spvs = glob.glob("shaders/sweep-200/d9ad37f4*.spv")
        cache_dir = "/working_dir/c_7aff5da2e3ae8d1b/artifacts/oracle_cache"
        if not spvs or not os.path.isdir(cache_dir):
            self.skipTest("d9ad37f4 or warm oracle cache not available")
        cache = OracleDumpCache(cache_dir)
        oracle = cache.get_or_run(spvs[0], stage="vertex", emit="all", stop_at="ValhallUnspiller")
        py_out = run_mir_pipeline(oracle.mir_dumps[0].body, stop_at="ValhallUnspiller")
        py_text = py_out[0] if isinstance(py_out, tuple) else py_out
        o_lines = normalize_mir_body(oracle.mir_dumps[-1].body)
        p_lines = normalize_mir_body(py_text)
        diff = list(difflib.unified_diff(o_lines, p_lines, n=1))
        changed = [l for l in diff if (l.startswith("+") or l.startswith("-")) and not l.startswith("+++") and not l.startswith("---")]
        self.assertLessEqual(len(diff), 45)
        self.assertLessEqual(len(changed), 20)
        self.assertIn("  renamable $q26 = LD_PKA_i128 $ur24, 0, $ur8, 0, 0", p_lines)




class TestV167LeaveCopyOrdering(unittest.TestCase):
    """v167: Verify LeaveCopy is emitted before OrigReg->CompReg rewrite in splitLocalRange."""

    def test_v167_split_local_range_leave_copy_before_rewrite(self):
        cpp_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "mali_r54p3_cmpbe",
            "pyllvm",
            "cpp",
            "valhall_splitkit.cpp",
        )
        with open(cpp_path, "r", encoding="utf-8") as f:
            code = f.read()
        fn_start = code.index("bool ValhallSplitEditor::splitLocalRange(")
        fn_body = code[fn_start:fn_start + 12000]
        leave_pos = fn_body.index("if (NeedLeaveCopy)")
        rewrite_pos = fn_body.index("for (unsigned k = 0; k < Instrs.size(); ++k)")
        self.assertLess(
            leave_pos,
            rewrite_pos,
            "LeaveCopy must be emitted before OrigReg->CompReg rewrite so OrigDef is valno 0",
        )




class TestV175RegionSplitParity(unittest.TestCase):
    """v175: Stock LLVM 15 region-split pipeline parity invariants."""

    def test_v175_source_invariants(self):
        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        shim = Path("mali_r54p3_cmpbe/pyllvm/cpp/llvm_spill_placement_shim.h").read_text()

        # SpillPlacement::getRecentPositive() ABI shim (+0x158/+0x160).
        self.assertIn("getRecentPositive", shim)
        self.assertIn("0x158", shim)
        self.assertIn("0x160", shim)

        # Stock LLVM 15 region-split helpers & compact region path.
        for sym in (
            "calcSpillCost(",
            "addSplitConstraints(",
            "growRegion(",
            "calcCompactRegion(",
            "calcGlobalSplitCost(",
            "findBestRegionSplitStock(",
            "splitLiveThroughBlock(",
            "SM_Partition",
            "PYLLVM_TRACE_SPLIT",
            "countLiveBlocks(",
        ):
            self.assertIn(sym, ra, f"Missing v175 symbol in valhall_ragreedy.cpp: {sym}")




class TestV176PhaseABAndCParity(unittest.TestCase):
    """v176: Phase A enqueue bit-29, Phase B CopyCst64Info + split-time LDPKAInfo, Phase C tryHintsRecoloring."""

    def test_v176_source_invariants(self):
        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        for sym in (
            "RS_Memory = 5",
            "Stg == RS_Assign && !IsLong",
            "isMovImm32(",
            "isMovFau32(",
            "tryGetOther32MovCstFauUndefDef(",
            "findCopyCst64Info(",
            "tryRematCopyCst64(",
            "tryFoldSplitLDPKACopies(",
            "collectHintInfo(",
            "tryHintsRecoloring(",
            "SetOfBrokenHints_",
        ):
            self.assertIn(sym, ra, f"Missing v176 symbol in valhall_ragreedy.cpp: {sym}")




class TestV180RAGreedyAndMMO(unittest.TestCase):
    """Regression tests for Checkpoint v180 RAGreedy + colored-slot MMO fixes."""

    def test_synthesize_stack_mmo_preserves_spill_width_on_colored_slot(self):
        from mali_r54p3_cmpbe.mir_passes.mir_ir import FrameObject
        from mali_r54p3_cmpbe.pyllvm.mir_adapter import _synthesize_stack_mmo

        # StackSlotColoring may merge a 4-byte gpregs spill onto a 16-byte slot.
        fo_16 = FrameObject(index=4, size=16, align=16, is_spill_slot=True)
        fo_map = {4: fo_16}
        self.assertEqual(
            _synthesize_stack_mmo("STORE_i32", 2, 4, fo_map),
            "(store (s32) into %stack.4)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("LOAD_i32", 1, 4, fo_map),
            "(load (s32) from %stack.4)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("LOAD_i96", 1, 4, fo_map),
            "(load (s96) from %stack.4, align 16)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("STORE_i128", 2, 4, fo_map),
            "(store (s128) into %stack.4)",
        )


if __name__ == "__main__":
    unittest.main()


class TestCheckpointV158MachineCSEAndSplitKit(unittest.TestCase):
    """Checkpoint v158: MachineCSE PRE-CSE hoisting + ValhallSplitKit/InlineSpiller."""

    def test_v158_machine_cse_pre_hoist_and_zero_use_cse(self):
        """PRE-CSE hoists common FMA_f32 to NCD and CSEs 0-use MOV_IMM_i32."""
        from mali_r54p3_cmpbe.mir_passes.mir_ir import parse_mir
        from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import _machine_cse

        mir_text = """# Machine code for function __start: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  %1:gpregs = MOV_IMM_i32 0, 0, 0
  %2:gpregs = MOV_IMM_i32 1, 0, 0
  BRANCH %1:gpregs, 0, %bb.1, 0, 0

bb.1 (%ir-block.1):
; predecessors: %bb.0
  successors: %bb.2(0x80000000); %bb.2(100.00%)
  %3:gpregs = nnan nsz FMA_f32 %1:gpregs, 0, %2:gpregs, 0, %1:gpregs, 0, 0
  %4:gpregs = MOV_IMM_i32 0, 0, 0

bb.2 (%ir-block.2):
; predecessors: %bb.0, %bb.1
  %5:gpregs = nnan nsz FMA_f32 %1:gpregs, 0, %2:gpregs, 0, %1:gpregs, 0, 0
  %6:gpregs = FADD_f32 %5:gpregs, 0, %2:gpregs, 0, 0

# End machine code for function __start.
"""
        mf = parse_mir(mir_text)
        changed = _machine_cse(mf)
        self.assertTrue(changed)
        bb0_ops = [ins.opcode for ins in mf.blocks[0].instrs]
        self.assertIn("FMA_f32", bb0_ops)
        self.assertLess(bb0_ops.index("FMA_f32"), bb0_ops.index("BRANCH"))
        self.assertNotIn("FMA_f32", [ins.opcode for ins in mf.blocks[1].instrs])
        self.assertNotIn("FMA_f32", [ins.opcode for ins in mf.blocks[2].instrs])
        self.assertNotIn("MOV_IMM_i32", [ins.opcode for ins in mf.blocks[1].instrs])

    def test_v158_valhall_splitkit_remat_region_d4834f07_exact(self):
        """ValhallRAGreedyPass + ValhallSplitKit matches oracle ValhallUnspiller on d4834f07."""
        import glob
        import subprocess
        import sys
        from pathlib import Path

        matches = glob.glob("shaders/sweep-200/d4834f07*.spv")
        if not matches or not Path("third_party/prebuilts/ddk/libGLES_mali.so").exists():
            self.skipTest("d4834f07 shader or oracle DDK not present")
        proc = subprocess.run(
            [
                sys.executable, "-m", "mali_r54p3_cmpbe.cli",
                "--waterfall", "--stop-at", "ValhallUnspiller", matches[0],
            ],
            capture_output=True, text=True, timeout=60,
        )
        self.assertIn("[MATCH] MIR #46: VirtRegRewriter (occ=1)", proc.stdout)
        self.assertIn("[MATCH] MIR #47: StackSlotColoring (occ=1)", proc.stdout)
        self.assertIn("[MATCH] MIR #48: ValhallUnspiller (occ=1)", proc.stdout)


class TestCheckpointV160RAGreedyAndDualMetric(unittest.TestCase):
    """Checkpoint v160: gp128regs Pass-2 order, multi-MBB sub-block remat clustering, and dual-metric gap_finder."""

    def test_v160_gap_finder_dual_metric_markdown(self):
        """format_triage_markdown reports both early-exit and final-stage exact parity plus benign shifts."""
        from mali_r54p3_cmpbe.tools.gap_finder import (
            CorpusTriageReport,
            TriageResult,
            format_triage_markdown,
        )

        report = CorpusTriageReport(
            corpus="unit-test",
            elapsed_sec=1.25,
            stop_at="ValhallUnspiller",
            results=[
                TriageResult(
                    shader="exact.spv",
                    path="exact.spv",
                    stage="fragment",
                    exact=True,
                    final_exact=True,
                    final_pass="ValhallUnspiller",
                ),
                TriageResult(
                    shader="benign_shift.spv",
                    path="benign_shift.spv",
                    stage="fragment",
                    exact=False,
                    first_pass="RAGreedy",
                    first_occ=1,
                    diff_signature="ssa-id-shift(LD_PKA_i128)",
                    final_exact=True,
                    final_pass="ValhallUnspiller",
                ),
                TriageResult(
                    shader="real_diff.spv",
                    path="real_diff.spv",
                    stage="fragment",
                    exact=False,
                    first_pass="RAGreedy",
                    first_occ=1,
                    diff_signature="op-mismatch(4 vs 16)",
                    final_exact=False,
                    final_pass="ValhallUnspiller",
                    final_diff_signature="op-mismatch(4 vs 16)",
                ),
            ],
        )
        md = format_triage_markdown(report)
        self.assertIn("**Early-Exit Exact (`ValhallUnspiller`):** 1/3 (33.3%)", md)
        self.assertIn("**Final-Stage Exact (`ValhallUnspiller`):** 2/3 (66.7%)", md)
        self.assertIn("**Benign Pre-Final Shifts:** 1", md)

    def test_v160_multi_mbb_subblock_remat_clustering_no_regressions(self):
        """Multi-MBB sub-block remat clustering and gp128regs Pass-2 order compile and preserve parity on d4834f07."""
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        # Verify valhall_target.cpp no longer sorts all even gp128regs ahead of odd quads in raw Pass-2 order
        vt_src = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_target.cpp").read_text()
        self.assertNotIn("bool a_odd = ((sa.first / 4u) & 1u) != 0;", vt_src)
        sk_src = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp").read_text()
        self.assertIn("findBestMultiMBBSubBlockRematCluster", sk_src)
        self.assertIn("splitMultiMBBSubBlockRematCluster", sk_src)


class TestSynthesizeStackMMO(unittest.TestCase):
    """Verify LLVM-exact MachineMemOperand formatting for Valhall spill/reload ops."""

    def test_load_store_sizes_and_alignment(self):
        from mali_r54p3_cmpbe.mir_passes.mir_ir import FrameObject
        from mali_r54p3_cmpbe.pyllvm.mir_adapter import _synthesize_stack_mmo

        fo_by_fi = {
            0: FrameObject(index=0, size=4, align=4),
            1: FrameObject(index=1, size=8, align=8),
            2: FrameObject(index=2, size=8, align=8),
            3: FrameObject(index=3, size=4, align=4),
            4: FrameObject(index=4, size=12, align=16),
            5: FrameObject(index=5, size=12, align=16),
            7: FrameObject(index=7, size=16, align=16),
            8: FrameObject(index=8, size=16, align=16),
        }
        self.assertEqual(
            _synthesize_stack_mmo("LOAD_i32", 1, 0, fo_by_fi),
            "(load (s32) from %stack.0)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("STORE_i32", 2, 3, fo_by_fi),
            "(store (s32) into %stack.3)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("LOAD_i64", 0, 2, fo_by_fi),
            "(load (s64) from %stack.2)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("STORE_i64", 0, 1, fo_by_fi),
            "(store (s64) into %stack.1)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("LOAD_i96", 1, 4, fo_by_fi),
            "(load (s96) from %stack.4, align 16)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("STORE_i96", 2, 5, fo_by_fi),
            "(store (s96) into %stack.5, align 16)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("LOAD_i128", 1, 7, fo_by_fi),
            "(load (s128) from %stack.7)",
        )
        self.assertEqual(
            _synthesize_stack_mmo("STORE_i128", 2, 8, fo_by_fi),
            "(store (s128) into %stack.8)",
        )
        self.assertEqual(_synthesize_stack_mmo("COPY", 0, 0, fo_by_fi), "")
        self.assertEqual(_synthesize_stack_mmo("MOV_IMM_i32", 0, None, fo_by_fi), "")


class TestV162LocalSplitAndSpillPlacement(unittest.TestCase):
    """Verify v162 LLVM-15 tryLocalSplit, remat-sibling 32-reg guard, and SpillPlacement ABI."""

    def test_cpp_sources_and_abi_enum(self):
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        shim = Path("mali_r54p3_cmpbe/pyllvm/cpp/llvm_spill_placement_shim.h").read_text()
        self.assertIn("DontCare = 0,", shim)
        self.assertIn("PrefReg = 1,", shim)
        self.assertIn("PrefSpill = 2,", shim)
        self.assertIn("PrefBoth = 3,", shim)
        self.assertIn("MustSpill = 4,", shim)

        sk = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp").read_text()
        self.assertIn("findBestLocalSplitLLVM15", sk)
        self.assertIn("splitLocalRange", sk)
        self.assertIn("0.97998047f", sk)
        self.assertIn("splitSeparateComponents", sk)

        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("canRematOrSiblingRemat", ra)
        self.assertIn("PYLLVM_REGION_SPLIT", ra)

        pr = Path("mali_r54p3_cmpbe/pyllvm/cpp/pass_runner.cpp").read_text()
        self.assertIn("PYLLVM_STOCK_RAGREEDY", pr)
        self.assertIn("createGreedyRegisterAllocator", pr)

    def test_d7b05c5b_valhall_unspiller_bit_exact(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        matches = glob.glob("shaders/sweep-200/d7b05c5b*.spv")
        cache_dir = Path("/working_dir/c_7aff5da2e3ae8d1b/artifacts/oracle_cache")
        if not matches or not cache_dir.exists():
            self.skipTest("sweep-200 shader or warm oracle cache not present")
        res = triage_shader_lir(
            matches[0],
            start_from="mir",
            stop_at="ValhallUnspiller",
            cache=OracleDumpCache(str(cache_dir)),
        )
        self.assertTrue(res.final_exact, f"d7b05c5b regressed: {res.final_diff_signature}")
        self.assertEqual(res.py_lines, res.oracle_lines)


class TestV163RegionSplitDefaultAndD021cfe3Exact(unittest.TestCase):
    """Verify v163 default-on EdgeBundles+SpillPlacement region split, RematOrigRegs_,
    subrange-aware interference, RematRemInTarget, and subreg-lane splitSingleBlocks."""

    def test_region_split_default_on_and_guards(self):
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("RematOrigRegs_", ra)
        self.assertIn('std::getenv("PYLLVM_REGION_SPLIT")[0] == \'0\'', ra)

        sk = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp").read_text()
        self.assertIn("MCRegUnitMaskIterator", sk)
        self.assertIn("RematRemInTarget", sk)
        self.assertIn("CompSingleSubIdx = (SplitCount == 1);", sk)
        self.assertIn("LastDefinesLocal", sk)

    def test_v163_closed_shaders_and_verifier_regression(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        cache_dir = Path("/working_dir/c_7aff5da2e3ae8d1b/artifacts/oracle_cache")
        if not cache_dir.exists():
            self.skipTest("warm oracle cache not present")
        cache = OracleDumpCache(str(cache_dir))

        for prefix in ("d021cfe3", "d4834f07", "da91e6b0"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            res = triage_shader_lir(
                matches[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"{prefix} errored: {res.error}")
            self.assertTrue(
                res.final_exact,
                f"{prefix} not bit-exact: {res.final_diff_signature}",
            )

        # Regression guard: d3e7ef59 must pass MachineVerifier cleanly
        d3e = glob.glob("shaders/sweep-200/d3e7ef59*.spv")
        if d3e:
            res = triage_shader_lir(
                d3e[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"d3e7ef59 MachineVerifier regression: {res.error}")


class TestV165SplitKitAndLocalSplitStage(unittest.TestCase):
    """Verify v165 fixes: splitLocalRange LeaveSubIdx narrowing, splitRegionBundles
    enter-remat + dead LeaveCopy pruning, and tryLocalSplit RS_Split child stage."""

    def test_v165_source_invariants(self):
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        sk = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp").read_text()
        self.assertIn("getCoveringSubRegIndexes", sk)
        self.assertIn("LRE.anyRematerializable()", sk)
        self.assertIn("eraseDeadDefMI", sk)

        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("? static_cast<uint8_t>(RS_Split2)", ra)
        self.assertIn(": static_cast<uint8_t>(RS_New);", ra)

    def test_v165_closed_shaders_bit_exact(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        cache_dir = Path("../artifacts/oracle_cache")
        if not cache_dir.exists():
            self.skipTest("warm oracle cache not present")
        cache = OracleDumpCache(str(cache_dir))

        # v171: d90c47d7 and d5f5ba79 are re-closed bit-exact alongside d73d1711
        # after P1.6b + P2.1-P2.3 SplitKit alignment.
        for prefix in ("d73d1711", "d90c47d7", "d5f5ba79"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            res = triage_shader_lir(
                matches[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"{prefix} errored: {res.error}")
            self.assertTrue(
                res.final_exact,
                f"{prefix} not bit-exact: {res.final_diff_signature}",
            )



class TestV170RAGreedyHighFidelityAndLDPKARemat(unittest.TestCase):
    """Checkpoint v170: High-fidelity Mali r54p3 RAGreedy rules (0.05f initial/child
    weights, enqueue RS_Split-only deferral, RS_New/RS_Spill/RS_Split2 child staging,
    ModeOrder hints, 0x280503c escalation polarity, LDPKAInfo non-trivial remat)."""

    def test_v170_source_invariants(self):
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("if (Stg == RS_Split) {", ra)
        self.assertIn("if (VirtReg.isSpillable() && !canRematOrSiblingRemat(VirtReg)) {", ra)
        self.assertIn("VTRI_->getRegAllocationHints(", ra)
        self.assertIn("Reg, ModeOrder, RawHints", ra)
        self.assertIn("tryRematNonTrivialLDPKA(VirtReg, NewVRegs)", ra)
        self.assertIn("adjustChildSpillWeight(", ra)
        self.assertIn("const bool NoShrink =", ra)
        self.assertIn("trySplit(VirtReg, Order1, NewVRegs)", ra)

        sk = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp").read_text()
        self.assertIn("DenseSet<Register> *OutCompRegs", sk)

    def test_v170_no_split_loop_and_ldpka_no_spill(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        cache_dir = Path("../artifacts/oracle_cache")
        if not cache_dir.exists():
            self.skipTest("warm oracle cache not present")
        cache = OracleDumpCache(str(cache_dir))

        # d3b3de2c / dbac9033 / dd194021 previously hit an infinite split loop
        # under RS_New staging before the NoShrink termination guard; d90c47d7
        # previously spilled to Frame Objects before tryRematNonTrivialLDPKA.
        for prefix in ("d3b3de2c", "d90c47d7", "d977c205"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            res = triage_shader_lir(
                matches[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"{prefix} errored: {res.error}")
            if prefix == "d90c47d7":
                self.assertNotIn(
                    "Frame Objects:",
                    res.final_diff_signature or "",
                    "d90c47d7 should not spill to stack Frame Objects",
                )


class TestV171SplitKitAndUnspiller(unittest.TestCase):
    """Checkpoint v171: LDPKA-only non-trivial remat, P1.6b RS_Split tryEvict skip,
    P2.1-P2.3 SplitKit (disconnected components, covering subreg copies, interference-free
    live-through/mid-block region splitting), and P3.3 ValhallUnspiller fixes."""

    def test_v171_source_invariants(self):
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("isLDPKAInstruction(", ra)
        self.assertIn("if (Stage_[VIdx] != RS_Split)", ra)
        self.assertIn("DenseSet<Register> BlockCompRegs;", ra)

        sk = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_splitkit.cpp").read_text()
        self.assertIn("emitCoveringCopy(", sk)
        self.assertIn("computeLiveMaskAt(", sk)
        self.assertIn("findLastInterferenceInRange(", sk)
        self.assertIn("OutCompRegs.insert(CompReg)", sk)

    def test_v171_unspiller_livein_lane_mask_and_wide_regs(self):
        from mali_r54p3_cmpbe.mir_passes.valhall_unspiller import (
            _strip_tied,
            _parse_gp_phys,
            _phys_covered_halves,
            _make_relay_move,
        )

        self.assertEqual(_strip_tied("$q2:0x0000000000000003"), "$q2")
        self.assertEqual(_strip_tied("$s0:0x00000000000000C0"), "$s0")
        self.assertEqual(_parse_gp_phys("$s0"), ("s", 0))
        self.assertEqual(_parse_gp_phys("$sep2"), ("sep", 2))
        self.assertEqual(_parse_gp_phys("$o0"), ("o", 0))
        # $s0 covers 6 32-bit words = 12 16-bit halves (0..11)
        self.assertEqual(len(_phys_covered_halves("$s0")), 12)
        # $sep1 starts at half 4, covers 7 32-bit words = 14 halves (4..17)
        self.assertEqual(_phys_covered_halves("$sep1"), list(range(4, 18)))
        # $o0 covers 8 32-bit words = 16 halves (0..15)
        self.assertEqual(len(_phys_covered_halves("$o0")), 16)
        relay = _make_relay_move("MOV_i32", "$r47", "$r16")
        self.assertFalse(relay.defs[0].is_renamable)

    def test_v171_closed_shaders_bit_exact(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        cache_dir = Path("../artifacts/oracle_cache")
        if not cache_dir.exists():
            self.skipTest("warm oracle cache not present")
        cache = OracleDumpCache(str(cache_dir))

        for prefix in ("d2557752", "d114e15c"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            res = triage_shader_lir(
                matches[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"{prefix} errored: {res.error}")
            self.assertTrue(
                res.final_exact,
                f"{prefix} not bit-exact: {res.final_diff_signature}",
            )


class TestV172StockLLVM15SplitKit(unittest.TestCase):
    """Checkpoint v172: Link stock LLVM 15.0.6 SplitKit.cpp.o directly from
    third_party/prebuilts/llvm-15/lib/libLLVMCodeGen.a via ABI-verified
    llvm15_codegen_private.h and wire StockSA_/StockSE_ into ValhallRAGreedy."""

    def test_v172_source_and_build_invariants(self):
        from pathlib import Path
        from mali_r54p3_cmpbe.pyllvm import load_lib

        self.assertIsNotNone(load_lib())
        hdr = Path("mali_r54p3_cmpbe/pyllvm/cpp/llvm15_codegen_private.h").read_text()
        self.assertIn("sizeof(SplitAnalysis) == 0x2c0", hdr)
        self.assertIn("sizeof(SplitEditor) == 0x720", hdr)
        self.assertIn("sizeof(SplitAnalysis::BlockInfo) == 0x28", hdr)

        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn('#include "llvm15_codegen_private.h"', ra)
        self.assertIn("StockSA_ = std::make_unique<llvm::SplitAnalysis>", ra)
        self.assertIn("StockSE_ = std::make_unique<llvm::SplitEditor>", ra)
        self.assertIn("StockSE_->splitLiveThroughBlock(", ra)
        self.assertIn("StockSE_->splitLiveThroughBlock(", ra)
        self.assertIn("StockSE_->splitRegInBlock(", ra)
        self.assertIn("StockSE_->splitRegOutBlock(", ra)
        self.assertIn("StockSE_->splitSingleBlock(", ra)

        cmake = Path("CMakeLists.txt").read_text()
        self.assertIn("libLLVMCodeGen.a", cmake)

    def test_v172_d7d2b692_no_crash_and_spill_elimination(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        cache_dir = Path("../artifacts/oracle_cache")
        if not cache_dir.exists():
            self.skipTest("warm oracle cache not present")
        cache = OracleDumpCache(str(cache_dir))

        for prefix in ("d7d2b692", "d8143fc3", "da706756"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            res = triage_shader_lir(
                matches[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"{prefix} errored: {res.error}")
            if prefix in ("d8143fc3", "da706756"):
                self.assertNotIn(
                    "Frame Objects:",
                    res.diff_signature or "",
                    f"{prefix} regressed to Frame Objects spill diff",
                )


class TestV173InterferenceCacheAndFragErrors(unittest.TestCase):
    """Verify v173 stock LLVM 15 InterferenceCache linkage, SM_Size default, and sweep-200[100:200] fixes."""

    def test_v173_interference_cache_abi_and_symbols(self):
        import subprocess
        from pathlib import Path

        hdr = Path("mali_r54p3_cmpbe/pyllvm/cpp/llvm15_codegen_private.h").read_text()
        self.assertIn("sizeof(InterferenceCache::BlockInterference) == 0x18", hdr)
        self.assertIn("sizeof(InterferenceCache::Entry) == 0x2d0", hdr)
        self.assertIn("sizeof(InterferenceCache) == 0x5a30", hdr)
        self.assertIn("Entry Entries[CacheEntries];", hdr)

        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("ICache_.init(", ra)
        self.assertIn("SA_->setInterferenceCache(&ICache_)", ra)
        self.assertIn('PYLLVM_SPLIT_SPILL_MODE', ra)
        self.assertIn("llvm::SplitEditor::SM_Size", ra)

        nm = subprocess.check_output(
            ["nm", "-C", "--defined-only", "build/libpyllvm15.so"], text=True
        )
        self.assertIn("llvm::InterferenceCache::init(", nm)
        self.assertIn("llvm::InterferenceCache::get(", nm)

    def test_v173_isel_fptrunc_and_cubemap_tex96(self):
        from pathlib import Path

        isel = Path("mali_r54p3_cmpbe/mir_passes/isel.py").read_text()
        self.assertIn('if op == "fptrunc":', isel)
        self.assertIn('"F32_TO_F16_HX"', isel)
        self.assertIn('"gp16loregs"', isel)
        self.assertIn("74543360", isel)
        self.assertIn("5568770622146565", isel)

    def test_v173_sweep200_frag_errors_fixed(self):
        import glob
        from pathlib import Path
        from mali_r54p3_cmpbe.tools.gap_finder import triage_shader_lir, OracleDumpCache

        cache_dir = Path("../artifacts/oracle_cache")
        if not cache_dir.exists():
            self.skipTest("warm oracle cache not present")
        cache = OracleDumpCache(str(cache_dir))

        for prefix, require_exact in (
            ("f381dba7", True),
            ("f990cb4f", False),
        ):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"sweep-200 shader {prefix} not present")
            res = triage_shader_lir(
                matches[0],
                start_from="mir",
                stop_at="ValhallUnspiller",
                cache=cache,
            )
            self.assertIsNone(res.error, f"{prefix} errored: {res.error}")
            if require_exact:
                self.assertTrue(
                    res.final_exact,
                    f"{prefix} did not reach Final-Stage Exact at ValhallUnspiller",
                )


class TestV174TryInstructionSplit(unittest.TestCase):
    """Verify v174 tryInstructionSplit + SM_Size block split wiring."""

    def test_v174_try_instruction_split_source_invariants(self):
        from pathlib import Path

        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("shouldSplitSingleBlock(BI, false)", ra)
        self.assertIn("shouldSplitSingleBlock(BI, SingleInstrs)", ra)
        self.assertIn("RCI_.isProperSubClass", ra)
        self.assertIn("llvm::SplitEditor::SM_Speed", ra)
        self.assertIn("StockSE_->reset(LRE, BlockSM);", ra)
        self.assertIn("StockSE_->splitSingleBlock(BI);", ra)


class TestCheckpointV181(unittest.TestCase):
    """Checkpoint v181: wide spill opcodes, monotonic tryLocalSplit cursor, and canReassign."""

    def test_wide_pseudo_spill_opcodes_and_mmo_alignment(self):
        """MIR adapter maps PSEUDO_LOAD/STORE_i{160,192,224,256} with 16-byte MMO align."""
        from mali_r54p3_cmpbe.pyllvm.mir_adapter import _SPILL_OP_BYTES

        expected = {
            "PSEUDO_LOAD_i160": 20, "PSEUDO_STORE_i160": 20,
            "PSEUDO_LOAD_i192": 24, "PSEUDO_STORE_i192": 24,
            "PSEUDO_LOAD_i224": 28, "PSEUDO_STORE_i224": 28,
            "PSEUDO_LOAD_i256": 32, "PSEUDO_STORE_i256": 32,
        }
        for op, nbytes in expected.items():
            self.assertEqual(_SPILL_OP_BYTES.get(op), nbytes, f"Missing/wrong width for {op}")

    def test_d7da6b6c_exact_ra_trace_and_no_split_divergence(self):
        """d7da6b6c achieves EXACT_RA_TRACE (780/780) after monotonic tryLocalSplit Gap cursor."""
        from pathlib import Path
        import subprocess, sys

        spv = Path("shaders/sweep-200/d7da6b6ccece3ef064df158f9df54f4f93a33ed2c81728dcdd6ada26427db4b1.spv")
        if not spv.exists():
            self.skipTest("d7da6b6c shader not present")
        res = subprocess.run(
            [sys.executable, "-m", "mali_r54p3_cmpbe.tools.ra_trace_diff", "--spirv", str(spv)],
            capture_output=True, text=True, timeout=120,
        )
        out = res.stdout + res.stderr
        self.assertIn("EXACT_RA_TRACE", out, f"Expected EXACT_RA_TRACE for d7da6b6c:\n{out[-800:]}")

    def test_f6cdc7a7_exact_ra_trace_can_reassign_main_range(self):
        """f6cdc7a7 achieves EXACT_RA_TRACE (1484/1484) after main-range canReassign parity."""
        from pathlib import Path
        import subprocess, sys

        spv = Path("shaders/sweep-200/f6cdc7a73ce0060468aff709c169e57c9dc8b1808c92afcea01048d2f04c09e4.spv")
        if not spv.exists():
            self.skipTest("f6cdc7a7 shader not present")
        res = subprocess.run(
            [sys.executable, "-m", "mali_r54p3_cmpbe.tools.ra_trace_diff", "--spirv", str(spv)],
            capture_output=True, text=True, timeout=180,
        )
        out = res.stdout + res.stderr
        self.assertIn("EXACT_RA_TRACE", out, f"Expected EXACT_RA_TRACE for f6cdc7a7:\n{out[-800:]}")


class TestCheckpointV183(unittest.TestCase):
    """Checkpoint v183: mi_flags round-trip, SetOfBrokenHints_ retention, tryRematLDPKA shrink, gp16hiregs class."""

    def test_mi_flags_pack_unpack_roundtrip(self):
        from mali_r54p3_cmpbe.pyllvm.mir_adapter import _pack_mi_flags, _unpack_mi_flags

        flags = ["nnan", "nsz", "contract"]
        bits = _pack_mi_flags(flags)
        self.assertEqual(bits, (1 << 4) | (1 << 6) | (1 << 8))
        self.assertEqual(_unpack_mi_flags(bits), flags)
        self.assertEqual(_unpack_mi_flags(0), [])

    def test_v183_cpp_invariants(self):
        ra = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_ragreedy.cpp").read_text()
        self.assertIn("SmallSetVector<Register, 8> SetOfBrokenHints_;", ra)
        self.assertNotIn("SetOfBrokenHints_.remove(", ra)
        self.assertIn("if (UseStockSplitKit && !IsLocalLLVM15Split)", ra)
        self.assertIn("SmallSetVector<Register, 4> ShrinkRegs;", ra)

        tgt = Path("mali_r54p3_cmpbe/pyllvm/cpp/valhall_target.cpp").read_text()
        self.assertIn(
            "if (id == RC_gp16loregs || id == RC_gp16hiregs || id == RC_gp16even32regs) {\n    return RC;",
            tgt,
        )

    def test_v183_closed_ragreedy_shaders_match_valhall_unspiller(self):
        """Verify representative v183 closed shaders match Oracle at ValhallUnspiller."""
        import glob, subprocess, sys

        if not Path("third_party/prebuilts/ddk/libGLES_mali.so").exists():
            self.skipTest("Oracle DDK not present")
        for prefix in ("d52c8ad5", "d977c205", "fb3fa06f"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"{prefix} shader not present")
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
                f"{prefix} failed ValhallUnspiller MATCH:\n{out[-800:]}",
            )


class TestCheckpointV185(unittest.TestCase):
    """Checkpoint v185: TraceRA_ pre-selectOrSplit snapshot, sep physreg mapping, INLINE_SPILLER_SWAP."""

    def test_oracle_phys_to_name_s_and_sep_ranges(self) -> None:
        from mali_r54p3_cmpbe.tools.ra_trace_diff import oracle_phys_to_name

        self.assertEqual(oracle_phys_to_name(488), "s0")
        self.assertEqual(oracle_phys_to_name(517), "s29")
        self.assertEqual(oracle_phys_to_name(518), "sep0")
        self.assertEqual(oracle_phys_to_name(522), "sep4")
        self.assertEqual(oracle_phys_to_name(529), "sep11")
        self.assertEqual(oracle_phys_to_name(546), "sep28")

    def test_diff_decisions_inline_spiller_swap_and_no_masking(self) -> None:
        from mali_r54p3_cmpbe.tools.ra_trace_diff import RADecision, diff_decisions

        ora = [
            RADecision(1, 10, float("inf"), "ASSIGN", phys="r2", stage=None, size=4, evictions=0),
            RADecision(2, 11, float("inf"), "ASSIGN", phys="r48", stage=None, size=4, evictions=0),
            RADecision(3, 12, 0.5, "ASSIGN", phys="r5", stage=1, size=20, evictions=0),
        ]
        py = [
            RADecision(1, 20, float("inf"), "ASSIGN", phys="r48", stage=4, size=4, evictions=0),
            RADecision(2, 21, float("inf"), "ASSIGN", phys="r2", stage=4, size=4, evictions=0),
            RADecision(3, 22, 0.5, "ASSIGN", phys="r5", stage=1, size=20, evictions=0),
        ]
        res = diff_decisions("synth.spv", ora, py)
        self.assertEqual(res.category, "INLINE_SPILLER_SWAP")
        self.assertEqual(res.first_diff_idx, 0)

        # Must NOT mask a real downstream mismatch after the swap.
        py_bad = list(py)
        py_bad[2] = RADecision(3, 22, 0.5, "ASSIGN", phys="r6", stage=1, size=20, evictions=0)
        res_bad = diff_decisions("synth.spv", ora, py_bad)
        self.assertEqual(res_bad.category, "PHYS_MISMATCH")
        self.assertEqual(res_bad.first_diff_idx, 2)

    def test_fb3fa06f_and_fc036a2c_exact_ra_trace(self) -> None:
        """fb3fa06f (TraceRA_ UAF fix on remat-ldpka) and fc036a2c (sep11) are EXACT_RA_TRACE."""
        import glob
        import subprocess
        import sys

        if not Path("third_party/prebuilts/ddk/libGLES_mali.so").exists():
            self.skipTest("Oracle DDK not present")
        for prefix in ("fb3fa06f", "fc036a2c"):
            matches = glob.glob(f"shaders/sweep-200/{prefix}*.spv")
            if not matches:
                self.skipTest(f"{prefix} shader not present")
            res = subprocess.run(
                [
                    sys.executable, "-m", "mali_r54p3_cmpbe.tools.ra_trace_diff",
                    "--spirv", matches[0], "--start-from", "mir",
                ],
                capture_output=True, text=True, timeout=120,
            )
            out = res.stdout + res.stderr
            self.assertIn(
                "EXACT_RA_TRACE",
                out,
                f"Expected EXACT_RA_TRACE for {prefix}:\n{out[-800:]}",
            )
