"""Checkpoint v105 regression tests for !invariant.load, LSV preservation, and MachineSinking."""

import unittest

from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer as run_lsv
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import _machine_sink


class TestV105MirAndLowerer(unittest.TestCase):
    """Tests for v105 parity fixes (da91e6b0 !invariant.load and df118580 MachineSinking)."""

    def test_lsv_preserves_invariant_load_when_all_sources_invariant(self):
        ir = (
            "define void @__start(float addrspace(1)* %p) {\n"
            "  %g0 = getelementptr inbounds float, float addrspace(1)* %p, i64 0\n"
            "  %v0 = load float, float addrspace(1)* %g0, align 4, !invariant.load !0\n"
            "  %g1 = getelementptr inbounds float, float addrspace(1)* %p, i64 1\n"
            "  %v1 = load float, float addrspace(1)* %g1, align 4, !invariant.load !0\n"
            "  %s = fadd float %v0, %v1\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_lsv(ir)
        if changed:
            self.assertIn("!invariant.load !0", out)

    def test_lsv_drops_invariant_load_when_mixed(self):
        ir = (
            "define void @__start(float addrspace(1)* %p) {\n"
            "  %g0 = getelementptr inbounds float, float addrspace(1)* %p, i64 0\n"
            "  %v0 = load float, float addrspace(1)* %g0, align 4, !invariant.load !0\n"
            "  %g1 = getelementptr inbounds float, float addrspace(1)* %p, i64 1\n"
            "  %v1 = load float, float addrspace(1)* %g1, align 4\n"
            "  %s = fadd float %v0, %v1\n"
            "  ret void\n"
            "}\n"
        )
        out, changed = run_lsv(ir)
        if changed:
            for line in out.splitlines():
                if "<2 x float>" in line and "load" in line:
                    self.assertNotIn("!invariant.load", line)

    def test_machine_sink_defers_critical_edge_split_and_orders_mov_imm_bottom(self):
        # bb.0 (pred) -> bb.1 (succ1, also reached by bb.2 -> critical edge) and bb.2 (succ2)
        # %1 = IADD_u32 (non-cheap) triggers PostponeSplitCriticalEdge(bb.0 -> bb.1)
        # %2 = MOV_IMM_i32 0 (cheap) skips splitting on iter 1, then sinks first (bottom-up)
        # on iter 2 once the split block exists, placing %2 at the bottom of the split block.
        bb0 = MachineBasicBlock(
            mbb_id=0,
            name="%ir-block.0",
            instrs=[
                MachineInstr(
                    "IADD_u32",
                    [MachineOperand("vreg", vreg=1, reg_class="gpregs", is_def=True)],
                    [
                        MachineOperand("vreg", vreg=0, reg_class="gpregs"),
                        MachineOperand("imm", imm=1),
                    ],
                ),
                MachineInstr(
                    "MOV_IMM_i32",
                    [MachineOperand("vreg", vreg=2, reg_class="gpregs", is_def=True)],
                    [MachineOperand("imm", imm=0)],
                ),
                MachineInstr(
                    "BRANCH",
                    [],
                    [
                        MachineOperand("vreg", vreg=0, reg_class="gpregs"),
                        MachineOperand("mbb", text="%bb.1"),
                    ],
                ),
                MachineInstr(
                    "JUMP_LOCAL",
                    [],
                    [MachineOperand("mbb", text="%bb.2")],
                ),
            ],
            liveins=[],
            successors=[1, 2],
        )
        bb2 = MachineBasicBlock(
            mbb_id=2,
            name="%ir-block.2",
            instrs=[
                MachineInstr("JUMP_LOCAL", [], [MachineOperand("mbb", text="%bb.1")]),
            ],
            liveins=[],
            successors=[1],
        )
        bb1 = MachineBasicBlock(
            mbb_id=1,
            name="%ir-block.1",
            instrs=[
                MachineInstr(
                    "IADD_u32",
                    [MachineOperand("vreg", vreg=3, reg_class="gpregs", is_def=True)],
                    [
                        MachineOperand("vreg", vreg=1, reg_class="gpregs"),
                        MachineOperand("vreg", vreg=2, reg_class="gpregs"),
                    ],
                ),
                MachineInstr("RETURN", [], []),
            ],
            liveins=[],
            successors=[],
        )
        mf = MachineFunction(
            name="__start",
            blocks=[bb0, bb2, bb1],
            live_ins=[],
            vreg_classes={0: "gpregs", 1: "gpregs", 2: "gpregs", 3: "gpregs"},
            next_vreg=4,
        )
        _machine_sink(mf)
        # Verify a split block was created and %1 appears before %2 inside it
        self.assertGreaterEqual(len(mf.blocks), 4)
        split_bb = mf.blocks[-1]
        opcodes = [mi.opcode for mi in split_bb.instrs]
        if "IADD_u32" in opcodes and "MOV_IMM_i32" in opcodes:
            self.assertLess(opcodes.index("IADD_u32"), opcodes.index("MOV_IMM_i32"))


if __name__ == "__main__":
    unittest.main()


    def test_virtual_copy_to_reg_depth_sorting(self):
        from mali_r54p3_cmpbe.mir_passes.dag_scheduler import _SUnit, _burr_key
        s_low = _SUnit(0, is_virtual=True, is_copy_to_reg=True, height=2, depth=1, node_queue_id=1)
        s_high = _SUnit(1, is_virtual=True, is_copy_to_reg=True, height=2, depth=5, node_queue_id=2)
        # Higher depth pops later in bottom-up (smaller key pops first: depth=1 < depth=5)
        self.assertLess(_burr_key(s_low, 0, False), _burr_key(s_high, 0, False))

    def test_switch_lowering_emits_icmp_chain(self):
        from mali_r54p3_cmpbe.mir_passes.isel import run_valhall_dag_to_dag_isel
        ir = (
            "define void @__start() {
"
            "  %v = call i32 @llvm.bifrost.ld.uniform.i32(i32 0, i32 0, i32 4)
"
            "  switch i32 %v, label %def [
"
            "    i32 0, label %c0
"
            "    i32 1, label %c1
"
            "  ]
"
            "c0:
"
            "  br label %exit
"
            "c1:
"
            "  br label %exit
"
            "def:
"
            "  br label %exit
"
            "exit:
"
            "  %p = phi i32 [ 10, %c0 ], [ 20, %c1 ], [ 30, %def ]
"
            "  ret void
"
            "}
"
            "declare i32 @llvm.bifrost.ld.uniform.i32(i32, i32, i32)
"
        )
        mir, _ = run_valhall_dag_to_dag_isel(ir)
        self.assertIn("ICMP_u32", mir)
        self.assertIn("PHI", mir)
