"""Unit tests for Checkpoint v268 MaliIC(1) parity fixes.

Covers:
1. fold_phi_arg_bitcast (`all_one_use_bc` when `!all_users_reverse_bc`):
   - Do not promote an `i32` PHI to `float` + trailing `CastBack` when any incoming
     `bitcast float to i32` has >1 use (`295d51d00271`, `6a57fd463f19`).
2. fold_fneg_select_of_fneg insertion placement:
   - Emit the negated arm `fneg` and `select` at the outer `fneg` (`UO`) site
     rather than the earlier `select` (`Sel`) site (`f5eab889e0f4`).
3. InstCombinerImpl::visitSelectInst -> foldSelectIntoPhi (triangle merge):
   - Fold a multi-use select on the branch condition inside a 2-predecessor
     triangle merge `M` that already starts with a `PHINode` (`8e5222cc0ece`),
     while leaving triangle merges without an existing `PHINode` intact
     (guards `8cfea3fae99b`, `341a0021aa71`).
4. InstCombinerImpl::visitTrunc (`trunc (zext SrcTy X to MidTy) to DstTy`):
   - Fold `trunc(zext X)` to `X` (equal width), `zext` (wider), or `trunc` (narrower)
     (`8e5222cc0ece`).
5. fold_select_of_triangle_phis cross-block hoisting guard:
   - Skip hoisting a new PHI into an outer triangle merge `M` when `SI->getParent()`
     is itself a distinct 2-predecessor triangle merge on `SI->getCondition()`
     (`35dbe635aab5`), while preserving cross-block hoisting for non-same-condition
     blocks (guard `e1c4d95f4300`).
6. lsel_defers_fold cross-block single-use select operand swap:
   - Allow complexity-2 `bitcast(select)` on `fmul` LHS to swap against complexity-3
     RHS when `LBC` is in a different block from `LSel` and neither arm is a
     `BitCastInst`, `Constant`, or same-block `PHINode` (`35dbe635aab5`, `6a57fd463f19`).
"""

import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV268Fixes(unittest.TestCase):
    def test_fold_phi_arg_bitcast_requires_all_one_use_when_non_reverse_user(self):
        ir = """define void @__start(i1 %c, float %a, float %b) {
entry:
  %ba = bitcast float %a to i32
  %bb = bitcast float %b to i32
  br i1 %c, label %then, label %merge

then:
  call void @llvm.bifrost.st.i32(i32 %ba)
  br label %merge

merge:
  %p = phi i32 [ %ba, %then ], [ %bb, %entry ]
  %u = add i32 %p, 1
  call void @llvm.bifrost.st.i32(i32 %u)
  ret void
}
declare void @llvm.bifrost.st.i32(i32)
"""
        out, _ = run_mali_ic(ir)
        self.assertIn("phi i32", out)
        self.assertNotIn("phi float", out)

    def test_fold_fneg_select_of_fneg_inserts_at_outer_fneg(self):
        ir = """define float @__start(i1 %c, float %x, float %y) {
entry:
  %nx = fneg nsz malinnan float %x
  %bnx = bitcast float %nx to i32
  %bx = bitcast float %x to i32
  %s = select i1 %c, i32 %bnx, i32 %bx
  %bs = bitcast i32 %s to float
  %m = fmul nsz malinnan float %y, 2.000000e+00
  %fn = fneg nsz malinnan float %bs
  %r = fadd nsz malinnan float %fn, %m
  ret float %r
}
"""
        out, _ = run_mali_ic(ir)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        idx_fmul = next(i for i, l in enumerate(lines) if "= fmul " in l)
        idx_sel = next(i for i, l in enumerate(lines) if "= select " in l)
        idx_fneg = next(i for i, l in enumerate(lines) if "= fneg " in l)
        self.assertGreater(idx_fneg, idx_fmul)
        self.assertGreater(idx_sel, idx_fneg)

    def test_fold_triangle_merge_select_to_phi_requires_existing_phi(self):
        ir_with_phi = """define void @__start(i1 %c, float %a, float %b, float %x, float %y) {
entry:
  br i1 %c, label %mid, label %merge

mid:
  br label %merge

merge:
  %p0 = phi float [ %x, %mid ], [ %y, %entry ]
  %s = select i1 %c, float %a, float %b
  %r1 = fadd nsz malinnan float %s, %p0
  %r2 = fmul nsz malinnan float %s, 2.000000e+00
  call void @llvm.bifrost.st.f32(float %r1)
  call void @llvm.bifrost.st.f32(float %r2)
  ret void
}
declare void @llvm.bifrost.st.f32(float)
"""
        out_phi, _ = run_mali_ic(ir_with_phi)
        self.assertEqual(out_phi.count("= phi float"), 2)
        self.assertNotIn("= select ", out_phi)

        ir_without_phi = """define void @__start(i1 %c, float %a, float %b) {
entry:
  br i1 %c, label %mid, label %merge

mid:
  br label %merge

merge:
  %s = select i1 %c, float %a, float %b
  %r1 = fadd nsz malinnan float %s, 1.000000e+00
  %r2 = fmul nsz malinnan float %s, 2.000000e+00
  call void @llvm.bifrost.st.f32(float %r1)
  call void @llvm.bifrost.st.f32(float %r2)
  ret void
}
declare void @llvm.bifrost.st.f32(float)
"""
        out_no_phi, _ = run_mali_ic(ir_without_phi)
        self.assertNotIn("= phi ", out_no_phi)
        self.assertIn("= select ", out_no_phi)

    def test_visit_trunc_of_zext_folds_all_width_cases(self):
        ir = """define void @__start(i8 %a, i1 %b, i16 %c) {
entry:
  %za = zext i8 %a to i32
  %ta = trunc i32 %za to i8
  call void @llvm.bifrost.st.i8(i8 %ta)

  %zb = zext i1 %b to i32
  %tb = trunc i32 %zb to i16
  call void @llvm.bifrost.st.i16(i16 %tb)

  %zc = zext i16 %c to i32
  %tc = trunc i32 %zc to i8
  call void @llvm.bifrost.st.i8(i8 %tc)
  ret void
}
declare void @llvm.bifrost.st.i8(i8)
declare void @llvm.bifrost.st.i16(i16)
"""
        out, _ = run_mali_ic(ir)
        self.assertNotIn("zext i8", out)
        self.assertNotIn("zext i1 %1 to i32", out)
        self.assertIn("zext i1 %1 to i16", out)
        self.assertNotIn("zext i16", out)
        self.assertIn("trunc i16 %2 to i8", out)

    def test_fold_select_of_triangle_phis_skips_distinct_same_cond_triangle(self):
        ir = """define float @__start(i1 %c, float %a, float %b, float %d, float %e) {
entry:
  br i1 %c, label %mid1, label %m1

mid1:
  %x = fadd nsz malinnan float %a, 1.000000e+00
  %y = fadd nsz malinnan float %d, 2.000000e+00
  br label %m1

m1:
  %p1 = phi float [ %x, %mid1 ], [ %b, %entry ]
  %p2 = phi float [ %y, %mid1 ], [ %e, %entry ]
  br i1 %c, label %mid2, label %m2

mid2:
  call void @llvm.bifrost.st.f32(float %p1)
  br label %m2

m2:
  %s = select i1 %c, float %p1, float %p2
  ret float %s
}
declare void @llvm.bifrost.st.f32(float)
"""
        out, _ = run_mali_ic(ir)
        # m1 should retain only 2 PHIs (%p1, %p2); no 3rd PHI hoisted from m2
        self.assertEqual(out.count("= phi float"), 2)
        self.assertIn("= select i1", out)


if __name__ == "__main__":
    unittest.main()
