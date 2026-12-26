"""Unit tests for Checkpoint v219 MaliIC parity fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import (
    _compute_sink_release_positions,
    _run_mali_ic_once,
    _sink_single_bb_uses,
    run_mali_ic,
)
from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_IC_PRE
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV219Fixes(unittest.TestCase):
    """Regression tests covering all 6 Checkpoint v219 MaliIC fixes."""

    def test_fold_logical_or_not_select_emits_duplicate_or_and_preserves_nested_select(self) -> None:
        """1f70a736bee9/58c99361e098/26478ba37489/e1877548d119: logical-or + not + select."""
        ir = """\
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = and i32 %1, 128
  %5 = icmp ugt i32 %4, 0
  %6 = fcmp nsz contract malinnan ogt float %2, 0.000000e+00
  %7 = select i1 %5, i1 true, i1 %6
  %8 = xor i1 %7, true
  %9 = bitcast float %3 to i32
  %10 = select i1 %7, i32 2, i32 %9
  %11 = select i1 %8, i32 0, i32 %10
  call void @llvm.bifrost.st.uniform.i32(i32 %11, i32 0, i32 0)
  ret void
}
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.i32(i32, i32, i32)
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        or_lines = [l.strip() for l in out.splitlines() if "= or i1 " in l]
        self.assertEqual(len(or_lines), 2, f"Expected two distinct or i1 defs:\n{out}")
        self.assertIn("= icmp ne i32 ", out)
        self.assertIn("= bitcast float ", out)
        sel_lines = [l.strip() for l in out.splitlines() if "= select i1 " in l]
        self.assertEqual(len(sel_lines), 2, f"Expected both nested selects preserved:\n{out}")

    def test_fmul_bitcast_phi_select_swaps_only_when_fold_op_into_phi_defers(self) -> None:
        """9a7a1d26bc76 vs bff05996ea79: fmul(bitcast(phi), select) complexity swap."""
        # Case A: incoming arm %sel_i32 from conditional pred %0 has a non-bitcast PHI arm -> defer -> swap
        ir_defer = """\
define void @__start() {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0)
  %2 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 12, i32 4)
  %5 = bitcast float %3 to i32
  %6 = select i1 %1, i32 %5, i32 %4
  %7 = select i1 %2, float 0.000000e+00, float %3
  br i1 %1, label %8, label %10

8:                                                ; preds = %0
  %9 = bitcast float %3 to i32
  br label %10

10:                                               ; preds = %0, %8
  %11 = phi i32 [ %6, %0 ], [ %9, %8 ]
  %12 = bitcast i32 %11 to float
  %13 = fmul nsz malinnan float %12, %7
  call void @llvm.bifrost.st.uniform.f32(float %13, i32 0, i32 0)
  ret void
}
declare i1 @llvm.bifrost.ld.uniform.i1(i32, i32)
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.f32(float, i32, i32)
"""
        out_defer, ch_defer = run_newpm_pass_llvm15(ir_defer, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertTrue(ch_defer)
        self.assertIn("fmul nsz malinnan float %7, %12", out_defer)

        # Case B: all incoming arms are bitcast/bitcast-select -> foldOpIntoPhi immediate -> no swap
        ir_easy = """\
define void @__start() {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0)
  %2 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  %5 = bitcast float %3 to i32
  %6 = bitcast float %4 to i32
  %7 = select i1 %1, i32 %5, i32 %6
  %8 = select i1 %2, float 0.000000e+00, float %3
  br i1 %1, label %9, label %11

9:                                                ; preds = %0
  %10 = bitcast float %3 to i32
  br label %11

11:                                               ; preds = %0, %9
  %12 = phi i32 [ %7, %0 ], [ %10, %9 ]
  %13 = bitcast i32 %12 to float
  %14 = fmul nsz malinnan float %13, %8
  call void @llvm.bifrost.st.uniform.f32(float %14, i32 0, i32 0)
  ret void
}
declare i1 @llvm.bifrost.ld.uniform.i1(i32, i32)
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.f32(float, i32, i32)
"""
        out_easy, _ = run_newpm_pass_llvm15(ir_easy, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertIn("fmul nsz malinnan float %13, %8", out_easy)

    def test_sink_release_positions_counts_distinct_user_instructions(self) -> None:
        """67aa490470dc/30f820d67396: single surviving user referencing %x twice still records release_pos."""
        orig_lines = [
            "  %1 = extractelement <4 x float> %0, i64 2",
            "  %2 = fmul float %1, %1",
            "  %3 = bitcast float %1 to i32",
            "  %4 = select i1 %c, i32 0, i32 %3",
            "  br i1 %c, label %5, label %6",
            "5:",
            "  call void @use(float %2)",
            "  ret void",
            "6:",
            "  ret void",
        ]
        cur_lines = [
            "  %1 = extractelement <4 x float> %0, i64 2",
            "  %2 = fmul float %1, %1",
            "  br i1 %c, label %5, label %6",
            "5:",
            "  call void @use(float %2)",
            "  ret void",
            "6:",
            "  ret void",
        ]
        orig_pos, release_pos = _compute_sink_release_positions(orig_lines, cur_lines)
        self.assertEqual(orig_pos["%1"], 0)
        self.assertEqual(release_pos.get("%1"), 3)

    def test_sink_single_bb_uses_release_tiebreaker(self) -> None:
        """b6fab2109909: def released at pos p sinks after def originally at pos p (lands above it)."""
        work = [
            "  %1 = select i1 %c, float %a, float %b",
            "  %2 = select i1 %c, float %d, float %b",
            "  br i1 %k, label %3, label %4",
            "3: ; preds = %0",
            "  %5 = select i1 %k, float %x, float %1",
            "  %6 = call float @llvm.bifrost.exp2.fast.f32(float %2)",
            "  ret void",
            "4: ; preds = %0",
            "  ret void",
        ]
        # %1 originally at pos 0, released by %2 at pos 1 -> eff_pos(%1)==1, eff_pos(%2)==1.
        # %2 must sink first, then %1 sinks above %2 at the top of block 3:.
        out, sank = _sink_single_bb_uses(
            work, orig_pos={"%1": 0, "%2": 1}, release_pos={"%1": 1}
        )
        self.assertTrue(sank)
        b3_idx = out.index("3: ; preds = %0")
        self.assertTrue(out[b3_idx + 1].strip().startswith("%1 = select"))
        self.assertTrue(out[b3_idx + 2].strip().startswith("%2 = select"))

    def test_sub_zero_bit0_select_emits_and_at_select_position(self) -> None:
        """13c584489cbc: sub 0, (select (icmp sgt (and X, 1), 0), -1, 0) emits `and X, 1` after prior shl/ashr."""
        ir = """\
define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = and i32 %1, 1
  %3 = and i32 %1, 2
  %4 = icmp sgt i32 %3, 0
  %5 = icmp sgt i32 %2, 0
  %6 = select i1 %4, i32 -1, i32 0
  %7 = select i1 %5, i32 -1, i32 0
  %8 = sub i32 0, %6
  %9 = sub i32 0, %7
  %10 = call float @llvm.bifrost.sitofp.te.f32.i32(i32 %9)
  %11 = call float @llvm.bifrost.sitofp.te.f32.i32(i32 %8)
  %12 = fadd float %10, %11
  call void @llvm.bifrost.st.uniform.f32(float %12, i32 0, i32 0)
  ret void
}
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare float @llvm.bifrost.sitofp.te.f32.i32(i32)
declare void @llvm.bifrost.st.uniform.f32(float, i32, i32)
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        lines = [l.strip() for l in out.splitlines()]
        idx_shl = next(i for i, l in enumerate(lines) if "= shl i32 " in l)
        idx_and = next(i for i, l in enumerate(lines) if "= and i32 " in l and ", 1" in l)
        self.assertGreater(idx_and, idx_shl, f"Expected `and X, 1` after `shl/ashr`:\n{out}")

    def test_h1f_fneg_select_iter0_gate_blocks_late_fsub_fold(self) -> None:
        """d328e1ae6982: (h1f) folds on iter 0 (visitFNeg) but not on iter >= 1 (visitFSub)."""
        ir = """\
define void @__start() {
  %1 = call i1 @llvm.bifrost.ld.uniform.i1(i32 0, i32 0)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = fneg nsz malinnan float %2
  %4 = select i1 %1, float %3, float %2
  %5 = fsub nsz malinnan float 5.000000e-01, %4
  call void @llvm.bifrost.st.uniform.f32(float %5, i32 0, i32 0)
  ret void
}
declare i1 @llvm.bifrost.ld.uniform.i1(i32, i32)
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.f32(float, i32, i32)
"""
        out_iter0, ch0 = _run_mali_ic_once(ir, allow_bc_commute=False, is_first_iter=True)
        self.assertTrue(ch0)
        self.assertIn("= fadd nsz malinnan float ", out_iter0)

        out_iter1, ch1 = _run_mali_ic_once(ir, allow_bc_commute=False, is_first_iter=False)
        self.assertFalse(ch1)
        self.assertIn("= fsub nsz malinnan float 5.000000e-01,", out_iter1)


if __name__ == "__main__":
    unittest.main()
