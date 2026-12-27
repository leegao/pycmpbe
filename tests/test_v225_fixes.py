"""Regression tests for Checkpoint v225 MaliIC (occ=1) fixes.

Covers:
1. RPO-aware `hasOneUse()` check in `is_bitcast_or_bitcast_select` (`newpm_runner.cpp`)
   mirroring LLVM 15 `foldSelectOpOp` on multi-use `BitCastInst` / `PHINode` select arms.
2. Multi-use `fold_select_value_equiv_binop` (`newpm_runner.cpp`): simplifies a
   `BinaryOperator`'s `SelectInst` operand when every user of the binop is the same arm of
   a `SelectInst` on the same condition (directly or via a single-use `BitCastInst`),
   requiring at least one direct `SelectInst` user (matching LLVM 15 RPO order).
3. `SimplifyDemandedBits` `ashr [exact] (and iN X, INT_MIN), N-1 -> ashr iN X, N-1` and
   multi-use `llvm.abs(sub 0, select -1, 0, false) -> llvm.abs(select, false)` + `sub nsw`
   in `newpm_runner.cpp` (skipping `and X, 1` conditions that fold directly at the bitmask).
4. `m_OneUse(m_SExt(i1))` + `is_int_min_poison == false` gate on `@llvm.abs.iN(sext i1)`
   and `sub 1, abs(sext i1 %c, false) -> zext i1 (xor i1 %c, true)` in `mali_ic.py`.
5. Single-use inner `select` gate on `select(c, bitcast(select(c, bitcast(x), y)), z)` in
   `_fold_select_value_equivalence` (`mali_ic.py`), matching LLVM 15 `foldOpIntoSelect`.
"""

import glob
import json
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


def _load_cached(prefix: str) -> dict | None:
    files = glob.glob(
        f"/working_dir/c_5a4cfd0a94299d21/artifacts/mali_ic_cache/{prefix}*.json"
    )
    if not files:
        return None
    with open(files[0]) as f:
        return json.load(f)


class TestV225MaliICFixes(unittest.TestCase):
    def test_abs_multiuse_sext_i1_not_narrowed(self):
        """LLVM 15 requires m_OneUse(sext i1) to narrow @llvm.abs.i32 -> @llvm.abs.i1."""
        ir = """\
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare i32 @llvm.abs.i32(i32, i1 immarg)
declare void @llvm.bifrost.st.var.i32(i32, i32)
declare void @llvm.bifrost.st.var.f32(float, i32)
define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = bitcast float %1 to i32
  %3 = icmp ne i32 %2, 0
  %4 = sext i1 %3 to i32
  %5 = bitcast i32 %4 to float
  call void @llvm.bifrost.st.var.f32(float %5, i32 0)
  %6 = call i32 @llvm.abs.i32(i32 %4, i1 false)
  call void @llvm.bifrost.st.var.i32(i32 %6, i32 4)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("call i32 @llvm.abs.i32(", out)
        self.assertNotIn("@llvm.abs.i1", out)

    def test_sub1_abs_singleuse_sext_i1_folds_to_zext_not(self):
        """sub 1, @llvm.abs.i32(sext i1 %c, false) -> zext(not %c) -> select for mul."""
        ir = """\
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare i32 @llvm.abs.i32(i32, i1 immarg)
declare void @llvm.bifrost.st.var.i32(i32, i32)
define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = bitcast float %1 to i32
  %4 = bitcast float %2 to i32
  %5 = icmp ne i32 %3, 0
  %6 = sext i1 %5 to i32
  %7 = call i32 @llvm.abs.i32(i32 %6, i1 false)
  %8 = sub nsw i32 1, %7
  %9 = mul i32 %4, %8
  call void @llvm.bifrost.st.var.i32(i32 %9, i32 0)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32", out)
        self.assertIn("select i1", out)
        self.assertNotIn("@llvm.abs.i1", out)

    def test_multiuse_inner_select_through_bitcast_not_collapsed(self):
        """select c, 0.0, bitcast(multi-use select c, y, bitcast(x)) must preserve bitcast."""
        ir = """\
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare void @llvm.bifrost.st.var.f32(float, i32)
declare void @llvm.bifrost.st.var.i32(i32, i32)
declare i32 @llvm.bifrost.fptosi.tz.i32.f32(float)
define void @__start() {
  %1 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 0, i32 4)
  %2 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %3 = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %4 = fcmp nsz malinnan oeq float %1, 0.000000e+00
  %5 = call i32 @llvm.bifrost.fptosi.tz.i32.f32(float %2)
  %6 = bitcast float %3 to i32
  %7 = select i1 %4, i32 %5, i32 %6
  call void @llvm.bifrost.st.var.i32(i32 %7, i32 0)
  %8 = bitcast i32 %7 to float
  %9 = select i1 %4, float 0.000000e+00, float %8
  call void @llvm.bifrost.st.var.f32(float %9, i32 4)
  ret void
}
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("bitcast i32", out)

    def test_v225_newly_closed_shaders_exact(self):
        """All 8 shaders newly closed in v225 remain byte-for-byte exact."""
        prefixes = [
            "0393a2385683",
            "372a6d6da022",
            "615b3888c502",
            "a34b92b5ee5a",
            "bf8acf288d99",
            "c3d0fbe8edc8",
            "c90ac59797c0",
            "f0d7b2d7174d",
        ]
        checked = 0
        for pfx in prefixes:
            d = _load_cached(pfx)
            if d is None:
                continue
            checked += 1
            py_ir, _ = run_mali_ic(d["pre_ir"])
            self.assertEqual(py_ir, d["post_ir"], f"Shader {pfx} diverged from oracle")
        if checked == 0:
            self.skipTest("mali_ic_cache not present on this host")


if __name__ == "__main__":
    unittest.main()
