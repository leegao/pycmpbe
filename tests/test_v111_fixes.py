"""Unit tests for Checkpoint v111 fixes (MaliIC, LoopUnroll/HoistTrace, MaliHoistATest, trace_shape, ISel)."""
import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    _PURE_LICM_OP_RE,
    run_loop_unroll_and_indvars,
    run_mali_hoist_atest,
)
from mali_r54p3_cmpbe.verify.trace_shape import (
    _MBS2_PLUMBING_ROOTS,
    _V111_EXTRA_HELPERS,
    _VALHALL_ISEL_HELPER_EXACT,
)


class TestV111Fixes(unittest.TestCase):
    def test_pure_licm_op_re_matches_addrspace_pointer(self):
        line = "  %10 = inttoptr i64 %9 to i8 addrspace(1)*"
        self.assertIsNotNone(_PURE_LICM_OP_RE.match(line))

    def test_trace_shape_v111_mbs2_and_helpers(self):
        self.assertIn("non-virtual thunk to", _MBS2_PLUMBING_ROOTS)
        self.assertIn("Mali::ValhallDAGToDAGISel::foldFPToIntToFP", _VALHALL_ISEL_HELPER_EXACT)
        self.assertIn("Mali::ValhallDAGToDAGISel::getFauRamArg", _VALHALL_ISEL_HELPER_EXACT)
        self.assertIn("Mali::ValhallDAGToDAGISel::extract16BitRegister", _VALHALL_ISEL_HELPER_EXACT)
        self.assertIn("MaliIC", _V111_EXTRA_HELPERS)
        self.assertIn("LoopUnrollPass", _V111_EXTRA_HELPERS)

    def test_mali_hoist_atest_intra_block_past_pure_ops(self):
        ir = """define void @__start() {
0:
  %1 = add i32 1, 2
  %2 = atomicrmw umin i32 addrspace(1)* null, i32 %1 seq_cst, align 4
  %3 = add i32 %1, 3
  %4 = call i32 @llvm.bifrost.atest.f16(i32 %1, half 0xH3C00)
  ret void
}
"""
        out = run_mali_hoist_atest(ir)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        idx_atom = next(i for i, l in enumerate(lines) if "atomicrmw" in l)
        idx_atest = next(i for i, l in enumerate(lines) if "llvm.bifrost.atest" in l)
        idx_add3 = next(i for i, l in enumerate(lines) if "%3 = add" in l)
        # atest must stay after atomicrmw (barrier), but hoist above pure non-operand %3
        self.assertGreater(idx_atest, idx_atom)
        self.assertLess(idx_atest, idx_add3)


if __name__ == "__main__":
    unittest.main()
