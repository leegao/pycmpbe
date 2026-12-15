"""Checkpoint v107 regression tests:
1. MaliIC: Pass 0 freelyInvertAllUsersOf (BranchInst), EvaluateInDifferentType (shl i64 zext and),
   and h1z sext-and-xor-icmp.
2. ValhallDAGToDAGISel: half select (COPY .halfreg_0 + MOV_IMM_HX_v2i16 + CSEL_HHHHH_v2u16 94209).
3. ValhallMachineOptimizeNode: double NOT_i32 cancellation.
4. ValhallPeepholeOptimizer + ValhallSmallConstantPropagation: CSEL_HHHHH_v2u16 -> CSEL_HXXHH_u32
   fusion and inline-zero folding.
5. trace_shape: MBS2::serialize unhooked *::runOnMachineFunction attribution split.
"""

import unittest

from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    run_valhall_machine_optimize_node,
    run_valhall_peephole_optimizer,
    run_valhall_small_constant_propagation,
)
from mali_r54p3_cmpbe.verify.trace_shape import TraceCallNode, TracePassEntry, analyze_trace


class TestV107Fixes(unittest.TestCase):
    def test_mali_ic_pass0_freely_invert_branch(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = xor i1 %2, true
  br i1 %3, label %4, label %5

4:                                                ; preds = %0
  ret void

5:                                                ; preds = %0
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertNotIn("xor i1", out)
        self.assertIn("br i1 %2, label %4, label %3", out)

    def test_mali_ic_evaluate_in_different_type_shl_zext_and(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = and i32 %1, 1073741823
  %3 = zext i32 %2 to i64
  %4 = shl i64 %3, 2
  %5 = inttoptr i64 %4 to i32 addrspace(1)*
  store i32 %1, i32 addrspace(1)* %5, align 4
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("shl i32 %1, 2", out)
        self.assertIn("zext i32", out)

    def test_mali_ic_h1z_sext_and_xor_icmp(self):
        ir = """define void @__start() {
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 4, i32 4)
  %3 = icmp ne i32 %1, 0
  %4 = sext i1 %3 to i32
  %5 = and i32 %2, %4
  %6 = xor i32 %5, %4
  %7 = icmp eq i32 %6, 0
  call void @llvm.bifrost.discard(i1 %7)
  ret void
}
"""
        out, changed = run_mali_ic(ir)
        self.assertTrue(changed)
        self.assertIn("icmp eq i32 %2, -1", out)

    def test_isel_half_select_csel_hhhhh_v2u16(self):
        ir = """define void @main() {
0:
  %1 = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
  %2 = icmp eq i32 %1, 0
  %3 = select i1 %2, half 0xHBC00, half 0xH0000
  %4 = fpext half %3 to float
  %5 = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 0, i32 8, i32 8)
  call void @llvm.bifrost.st.cvt.f32.p1i8(float %4, i8 addrspace(1)* %5, i32 0)
  ret void
}
"""
        mir, _ = run_valhall_dag_to_dag_isel(ir)
        self.assertIn(".halfreg_0:gpregs", mir)
        self.assertIn("MOV_IMM_HX_v2i16 -1140802560, 0, 0", mir)
        self.assertIn("CSEL_HHHHH_v2u16", mir)
        self.assertIn("94209", mir)
        self.assertIn("F16_TO_F32_XH", mir)

    def test_machine_opt_double_not_cancellation(self):
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %0:gpregs = MOV_IMM_i32 0, 0, 0
  %1:gpregs = FCMP_f32 %2:gpregs, 0, %0:gpregs, 0, 117137410
  %3:gpregs = NOT_i32 killed %1:gpregs, 0, 0
  %4:gpregs = NOT_i32 killed %3:gpregs, 0, 0
  %5:gpregs = FCMP_OR_f32 %6:gpregs, 0, %0:gpregs, 0, killed %4:gpregs, 0, 117137410
  BRANCH killed %5:gpregs, 0, %bb.0, 0, 237569

# End machine code for function main.
"""
        out, changed = run_valhall_machine_optimize_node(mir)
        self.assertTrue(changed)
        self.assertNotIn("NOT_i32", out)
        self.assertIn("FCMP_OR_f32 %6:gpregs, 0, %0:gpregs, 0, %1:gpregs, 0, 117137410", out)

    def test_peephole_and_small_const_prop_csel_hxxhh_u32(self):
        mir = """# Machine code for function main: IsSSA, TracksLiveness

bb.0 (%ir-block.0):
  %10:gpregs = MOV_IMM_i32 0, 0, 0
  %11:gpregs = ICMP_u32 %1:gpregs, 0, %10:gpregs, 0, 117010434
  %12:gp16loregs = MOV_IMM_HX_v2i16 3154164736, 0, 0
  %13:gp16loregs = MOV_IMM_HX_v2i16 0, 0, 0
  %14:gp16loregs = CSEL_HHHHH_v2u16 %11.halfreg_0:gpregs, 0, 0, 0, %13:gp16loregs, 0, %12:gp16loregs, 0, 94209
  %15:gpregs = F16_TO_F32_XH %14:gp16loregs, 0, 0
  ST_CVT_CO_i32 %15:gpregs, 0, %2:gp64regs, 0, 0, 0, %3:gpregs, 0, 0

# End machine code for function main.
"""
        peep, changed1 = run_valhall_peephole_optimizer(mir)
        self.assertTrue(changed1)
        self.assertIn("CSEL_HXXHH_u32 %1:gpregs, 0, %10:gpregs, 0, %12:gp16loregs, 0, %13:gp16loregs, 0, 94209", peep)
        scp, changed2 = run_valhall_small_constant_propagation(peep)
        self.assertTrue(changed2)
        self.assertIn("CSEL_HXXHH_u32 %1:gpregs, 0, 0, 0, %12:gp16loregs, 0, 0, 0, 94209", scp)

    def test_trace_shape_mbs2_serialize_attribution(self):
        root = TraceCallNode(
            name="MachineSinking::runOnMachineFunction",
            canonical_name="MachineSinking::runOnMachineFunction",
            rva="0x27d7a10",
            calls=1,
            incl_us=100.0,
            excl_us=100.0,
            children=[],
        )
        plumbing = TraceCallNode(
            name="releaseMemory",
            canonical_name="releaseMemory",
            rva="0x2419600",
            calls=1,
            incl_us=1.0,
            excl_us=1.0,
            children=[],
        )
        entry = TracePassEntry(
            pass_seq=124,
            layer="MBS2-Emit",
            pass_name="MBS2::serialize",
            dur_us=101.0,
            bbs_before=0,
            bbs_after=0,
            calls=[plumbing, root],
        )
        matches = analyze_trace([entry])
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].layer, "Valhall-MIR")
        self.assertEqual(matches[0].pass_name, "MachineSinking")
        self.assertEqual(matches[0].status, "MATCHED")


if __name__ == "__main__":
    unittest.main()
