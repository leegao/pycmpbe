"""Regression tests for Checkpoint v283 MaliIC forward-RPO PHI-bitcast ordering fix."""
import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import _run_mali_ic_once, run_mali_ic


class TestV283Fixes(unittest.TestCase):
    def test_phi_bitcast_forward_rpo_order_blocks_earlier_select(self) -> None:
        """0b961156ffbd: In a single forward-RPO iteration (_run_mali_ic_once),
        Pass 2h must NOT fold a bitcast(select(bc(a), bc(b))) when one of its
        bitcast arms was only freed to 1 use by a LATER PHI-bitcast fold in the
        same forward-RPO scan (mirrors LLVM single-pass iteration order)."""
        ir = """define float @test_fn(i1 %c1, i1 %c2, float %x, float %y, float %z) {
0:
  %bc_x = bitcast float %x to i32
  %bc_y = bitcast float %y to i32
  %sel = select i1 %c1, i32 %bc_x, i32 %bc_y
  %f_sel = bitcast i32 %sel to float
  %use_f = fadd float %f_sel, 1.000000e+00
  br i1 %c2, label %1, label %2

1:                                                ; preds = %0
  %bc_z = bitcast float %z to i32
  br label %2

2:                                                ; preds = %1, %0
  %p = phi i32 [ %bc_z, %1 ], [ %bc_x, %0 ]
  %fp = bitcast i32 %p to float
  %sum = fadd float %fp, %use_f
  ret float %sum
}
"""
        out, _ = _run_mali_ic_once(ir)
        # Because %bc_x originally had 2 uses (%sel and %p) and %p is defined AFTER %f_sel,
        # %p's PHI-bitcast fold happens after %f_sel in forward RPO; %f_sel must NOT
        # retroactively commute %sel into a float select in the same pass iteration.
        self.assertIn("= select i1 %c1, i32 ", out)

    def test_phi_bitcast_earlier_allows_later_select_fold(self) -> None:
        """When a PHI-bitcast fold occurs BEFORE a select-bitcast in forward RPO,
        the freed bitcast arm has _freed_by_phi_bc_orig_idx <= _bd_orig_idx_2h and
        remains eligible for Pass 2h folding."""
        ir = """define float @test_fn2(i1 %c1, i1 %c2, float %x, float %y, float %z) {
0:
  %bc_x = bitcast float %x to i32
  %bc_y = bitcast float %y to i32
  br i1 %c2, label %1, label %2

1:                                                ; preds = %0
  %bc_z = bitcast float %z to i32
  br label %2

2:                                                ; preds = %1, %0
  %p = phi i32 [ %bc_z, %1 ], [ %bc_x, %0 ]
  %fp = bitcast i32 %p to float
  %sel = select i1 %c1, i32 %bc_x, i32 %bc_y
  %f_sel = bitcast i32 %sel to float
  %sum = fadd float %fp, %f_sel
  ret float %sum
}
"""
        out, _ = run_mali_ic(ir)
        # PHI %p is folded BEFORE %f_sel in forward RPO, freeing %bc_x to 1 use in time.
        self.assertIn("= select i1 %0, float ", out)


if __name__ == "__main__":
    unittest.main()
