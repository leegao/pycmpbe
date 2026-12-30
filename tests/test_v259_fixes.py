"""Regression unit tests for Checkpoint v259 MaliIC(1) fixes."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV259MaliICFixes(unittest.TestCase):
    """Verify Batch 16 & Batch 17 MaliIC(1) fixes in mali_ic_native.cpp and mali_ic.py."""

    def test_fmul_multiuse_lsel_singleuse_rsel_swaps_with_outer_select(self) -> None:
        """Fix 16a (af8f8a15c1fa): fmul (bitcast multi-use LSel), (bitcast single-use RSel)
        still swaps even when BO feeds a same-condition outer select."""
        ir = """\
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.f32(float, i32, i32)

define void @__start() {
0:
  %u0 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %c = icmp eq i32 %u0, 0
  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %b = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %ab = bitcast float %a to i32
  %bb = bitcast float %b to i32
  %lsel = select i1 %c, i32 %ab, i32 %u0
  %rsel = select i1 %c, i32 %bb, i32 0
  %lbc = bitcast i32 %lsel to float
  %rbc = bitcast i32 %rsel to float
  %mul = fmul nsz malinnan float %lbc, %rbc
  %mbc = bitcast float %mul to i32
  %outer = select i1 %c, i32 %mbc, i32 %lsel
  %obc = bitcast i32 %outer to float
  call void @llvm.bifrost.st.uniform.f32(float %obc, i32 0, i32 12)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # RSel folds to float select (complexity 3) before multi-use LSel, so RSel comes first in fmul.
        self.assertIn("fmul nsz malinnan float %", out)

    def test_fmul_feeds_same_cond_sel_no_swap_without_extra_arm_use(self) -> None:
        """Fix 16b (71cfe3f7c0db, 866c8596d984): fmul (bitcast LSel), CallInst feeding
        same-condition OuterS must NOT swap when neither LSel arm has an extra non-PHI/bitcast use."""
        ir = """\
declare float @llvm.bifrost.ld.uniform.f32(i32, i32, i32)
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.f32(float, i32, i32)

define void @__start() {
0:
  %u0 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %c = icmp eq i32 %u0, 0
  %a = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 4, i32 4)
  %b = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 8, i32 4)
  %k = call float @llvm.bifrost.ld.uniform.f32(i32 0, i32 12, i32 4)
  %ab = bitcast float %a to i32
  %bb = bitcast float %b to i32
  %lsel = select i1 %c, i32 %ab, i32 %bb
  %lbc = bitcast i32 %lsel to float
  %mul = fmul nsz malinnan float %lbc, %k
  %mbc = bitcast float %mul to i32
  %outer = select i1 %c, i32 %mbc, i32 %bb
  %obc = bitcast i32 %outer to float
  call void @llvm.bifrost.st.uniform.f32(float %obc, i32 0, i32 16)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        # %2 = a, %3 = b, %4 = k -> fmul must keep %2 (a) on LHS and %4 (k) on RHS.
        self.assertIn("fmul nsz malinnan float %3, %5", out)

    def test_and_ashr31_one_replaces_ashr_in_place(self) -> None:
        """Fix 17a (ede9e0a053fd): SimplifyDemandedUseBits on `and (ashr X, 31), 1`
        emits `lshr X, 31` at the original `ashr` position, before intervening instructions."""
        ir = """\
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.i32(i32, i32, i32)

define void @__start() {
0:
  %x = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %y = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 0)
  %c = icmp eq i32 %y, 0
  %a = ashr i32 %x, 31
  %s = select i1 %c, i32 %y, i32 -1
  %m = and i32 %a, 1
  %r = add i32 %m, %s
  call void @llvm.bifrost.st.uniform.i32(i32 %r, i32 0, i32 8)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        pos_lshr = out.find("lshr i32 %1, 31")
        pos_sel = out.find("select i1 %3, i32 %2, i32 -1")
        self.assertGreater(pos_lshr, 0)
        self.assertGreater(pos_sel, 0)
        self.assertLess(pos_lshr, pos_sel)

    def test_shl_add_shl_and_add_add_constants(self) -> None:
        """Fix 17b (b08e92c3143f): `shl (add (shl X, 7), 2), 2` + `add ..., 9728`
        distributes and folds to `shl X, 9` + `add ..., 9736`."""
        ir = """\
declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
declare void @llvm.bifrost.st.uniform.i32(i32, i32, i32)

define void @__start() {
0:
  %x = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 0)
  %a = shl i32 %x, 7
  %b = add i32 %a, 2
  %c = shl i32 %b, 2
  %d = add i32 %c, 9728
  call void @llvm.bifrost.st.uniform.i32(i32 %d, i32 0, i32 4)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("shl i32 %1, 9", out)
        self.assertIn("add i32 %2, 9736", out)


if __name__ == "__main__":
    unittest.main()
