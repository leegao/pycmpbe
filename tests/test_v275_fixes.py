"""Regression unit tests for Checkpoint v275 NewPM passes and MaliIC fixes."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.index_alloc import _parse_symb_slots
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_JUMP_THREADING,
    PYLLVM_NEWPM_MALI_IC,
    PYLLVM_NEWPM_MALI_IC_PRE,
    PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15


class TestV275Fixes(unittest.TestCase):
    """Verify Checkpoint v275 compiler pass fixes."""

    def test_mali_store_load_forwarding_removes_redundant_store(self):
        """MaliStoreLoadForwarding removes a store of a value loaded from the same pointer
        when no intervening clobber aliases the pointer (distinct SSBO ld.uniform bases)."""
        ir = """\
target datalayout = "e-m:e-p:64:64-p1:64:64-i64:64-f32:32-n8:16:32:64-S128"

declare i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32, i32, i32)

define void @__start(i1 %cond) {
entry:
  %p0 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 0, i32 8)
  %p1 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 8, i32 8)
  %f0 = bitcast i8 addrspace(1)* %p0 to float addrspace(1)*
  %f1 = bitcast i8 addrspace(1)* %p1 to float addrspace(1)*
  %v = load float, float addrspace(1)* %f0, align 4
  br i1 %cond, label %then, label %merge

then:
  store float 1.000000e+00, float addrspace(1)* %f1, align 4
  br label %merge

merge:
  store float %v, float addrspace(1)* %f0, align 4
  ret void
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING)
        self.assertTrue(changed)
        self.assertNotIn("store float %v", out)
        self.assertIn("store float 1.000000e+00", out)

    def test_mali_ic_canonicalizes_sub_const_to_add_neg(self):
        """MaliIC canonicalizes `sub nuw nsw i32 %x, 1` to `add nsw i32 %x, -1`."""
        ir = """\
define i32 @__start(i32 %x) {
entry:
  %r = sub nuw nsw i32 %x, 1
  ret i32 %r
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("add nsw i32", out)
        self.assertIn(", -1", out)
        self.assertNotIn("sub nuw nsw", out)

    def test_mali_ic_folds_icmp_select_sext_and_select_of_sexts(self):
        """MaliIC folds `icmp eq (select c, sext(a), 0), -1` -> `and c, a` and
        single-use `select c, sext(a), sext(b)` -> `sext (select c, a, b)`."""
        ir = """\
define i1 @__start(i1 %c1, i1 %c2, i1 %a, i1 %b) {
entry:
  %sa = sext i1 %a to i32
  %sb = sext i1 %b to i32
  %s1 = select i1 %c1, i32 %sa, i32 %sb
  %k1 = icmp eq i32 %s1, -1
  %s2 = select i1 %c2, i32 %sa, i32 0
  %k2 = icmp eq i32 %s2, -1
  %r = and i1 %k1, %k2
  ret i1 %r
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("sext i1", out)
        self.assertIn("select i1", out)

    def test_mali_ic_folds_or_of_disjoint_selects(self):
        """MaliIC folds `or (select c, X, 0), (select c, 0, Y)` -> `select c, X, Y`."""
        ir = """\
define i32 @__start(i1 %c, i32 %x, i32 %y) {
entry:
  %s0 = select i1 %c, i32 %x, i32 0
  %s1 = select i1 %c, i32 0, i32 %y
  %r = or i32 %s1, %s0
  ret i32 %r
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("select i1 %0, i32 %1, i32 %2", out)
        self.assertNotIn(" or i32 ", out)

    def test_mali_ic_folds_binop_of_two_phis(self):
        """MaliIC folds `fsub (phi [C0, bb0], [x, bb1]), (phi [C1, bb0], [y, bb1])`."""
        ir = """\
define float @__start(i1 %c, float %x, float %y) {
entry:
  br i1 %c, label %bb1, label %merge

bb1:
  br label %merge

merge:
  %p0 = phi float [ -1.000000e+07, %entry ], [ %x, %bb1 ]
  %p1 = phi float [ 1.000000e+07, %entry ], [ %y, %bb1 ]
  %r = fsub nsz float %p0, %p1
  ret float %r
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertIn("-2.000000e+07", out)

    def test_mali_ic_select_self_sext_zero(self):
        """MaliIC folds `select i1 %c, (sext i1 %c to i32), 0` -> `sext i1 %c to i32`."""
        ir = """\
define i32 @__start(i1 %c) {
entry:
  %s = sext i1 %c to i32
  %r = select i1 %c, i32 %s, i32 0
  ret i32 %r
}
"""
        out, changed = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC)
        self.assertTrue(changed)
        self.assertNotIn("select i1", out)
        self.assertIn("sext i1", out)

    def test_mali_ic_preserves_multiuse_bitcast_select(self):
        """fold_select_bitcast_binop_equiv_pre does not strip bitcast of multi-use InnerSel."""
        ir = """\
define { float, i32 } @__start(i1 %c, float %a, i32 %bi, float %k) {
entry:
  %ai = bitcast float %a to i32
  %sel = select i1 %c, i32 %ai, i32 %bi
  %sf = bitcast i32 %sel to float
  %m = fmul nsz float %k, %sf
  %o = select i1 %c, float %m, float 1.000000e+00
  %r0 = insertvalue { float, i32 } undef, float %o, 0
  %r1 = insertvalue { float, i32 } %r0, i32 %sel, 1
  ret { float, i32 } %r1
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_MALI_IC_PRE)
        self.assertIn("bitcast i32", out)

    def test_mali_index_allocation_parses_oracle_yaml_symb_metadata(self):
        """MaliIndexAllocation parses oracle YAML !symb.sinp metadata (296/370 fields)."""
        ir = (
            '!symb.sinp = !{!0, !1}\n'
            '!0 = !{!!*"---\n296: 4\n  370: 1\n...\n"}\n'
            '!1 = !{!!*"---\n296: 65535\n  370: 2\n...\n"}\n'
        )
        parsed = _parse_symb_slots(ir)
        self.assertEqual(parsed["sinp"][0], (1, 0, 4))
        self.assertEqual(parsed["sinp"][1], (2, 1, None))

    def test_jump_threading_strips_spurious_freeze(self):
        """MaliJumpThreadingWrapperPass never leaves newly inserted `freeze` instructions."""
        ir = """\
declare float @ext()

define float @__start(i1 %c) {
entry:
  %v = call float @ext()
  %cmp = fcmp une float %v, 0.000000e+00
  br i1 %c, label %bb1, label %bb2

bb1:
  br i1 %cmp, label %bb3, label %bb2

bb2:
  %p = phi i1 [ false, %entry ], [ %cmp, %bb1 ]
  br i1 %p, label %bb3, label %exit

bb3:
  ret float 1.000000e+00

exit:
  ret float 0.000000e+00
}
"""
        out, _ = run_newpm_pass_llvm15(ir, PYLLVM_NEWPM_JUMP_THREADING)
        self.assertNotIn(" = freeze ", out)


if __name__ == "__main__":
    unittest.main()
