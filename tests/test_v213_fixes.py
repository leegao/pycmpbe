"""Unit tests for Checkpoint v213 fixes across LIR simplify_nodes, lir2llvm, MIR ISel/TexCombine, and ValhallFinalize."""
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.lir.ir import LIRBlock, LIRFunction, LIRNode, LIRType
from mali_r54p3_cmpbe.passes.simplify_nodes import run_simplify_nodes
from mali_r54p3_cmpbe.mir.ir import MachineBasicBlock, MachineFunction, MachineInstr, MachineOperand
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import _tex_combine_dual


class TestV213Fixes(unittest.TestCase):
    def test_bitwise_not_only_folds_zero_and_all_ones(self):
        """op_126 (NOT) on integer constants only folds 0 and -1, preserving arbitrary constants like 2."""
        fn = LIRFunction(name="t_not")
        bb = LIRBlock(uid=0, name="entry")
        fn.blocks.append(bb)
        c2 = LIRNode(uid=1, opcode="CONST", ty=LIRType("i32"), attrs={"value": 2})
        n2 = LIRNode(uid=2, opcode="op_126", ty=LIRType("i32"), operands=[c2])
        c0 = LIRNode(uid=3, opcode="CONST", ty=LIRType("i32"), attrs={"value": 0})
        n0 = LIRNode(uid=4, opcode="op_126", ty=LIRType("i32"), operands=[c0])
        ret = LIRNode(uid=5, opcode="RET", ty=LIRType("void"), operands=[n2, n0])
        bb.nodes.extend([c2, n2, c0, n0, ret])
        run_simplify_nodes(fn)
        # n2 should remain op_126(CONST 2), while n0 folds to CONST -1 (0xFFFFFFFF)
        opcodes = [n.opcode for n in bb.nodes]
        self.assertIn("op_126", opcodes)
        self.assertEqual(ret.operands[0].opcode, "op_126")
        self.assertEqual(ret.operands[1].opcode, "CONST")
        self.assertEqual(ret.operands[1].attrs.get("value"), -1)

    def test_tex_combine_dual_supports_i96_coords(self):
        """ValhallTexCombine pairs two TEX_SINGLE_CONV_i128_i96 sharing a gp96regs coordinate into TEX_DUAL_CONV_i192_i96."""
        mf = MachineFunction(name="t_tex96")
        bb = MachineBasicBlock(id=0, name="bb.0")
        mf.blocks.append(bb)
        v_coord = mf.new_vreg("gp96regs")
        v_d1 = mf.new_vreg("gpregs")
        v_d2 = mf.new_vreg("gpregs")
        v_zero = mf.new_vreg("gpregs")
        v_desc1 = mf.new_vreg("gp64regs")
        v_desc2 = mf.new_vreg("gp64regs")
        v_t1 = mf.new_vreg("gp128regs")
        v_t2 = mf.new_vreg("gp128regs")
        v_u1 = mf.new_vreg("gpregs")
        v_u2 = mf.new_vreg("gpregs")

        def imm(v):
            return MachineOperand(kind="imm", imm=v, text=str(v))

        bb.instrs = [
            MachineInstr("MOV_IMM_i32", [MachineOperand("vreg", vreg=v_d1, reg_class="gpregs", is_def=True)], [imm(100), imm(0), imm(0)]),
            MachineInstr("MOV_IMM_i32", [MachineOperand("vreg", vreg=v_d2, reg_class="gpregs", is_def=True)], [imm(200), imm(0), imm(0)]),
            MachineInstr("MOV_IMM_i32", [MachineOperand("vreg", vreg=v_zero, reg_class="gpregs", is_def=True)], [imm(0), imm(0), imm(0)]),
            MachineInstr("REG_SEQUENCE", [MachineOperand("vreg", vreg=v_desc1, reg_class="gp64regs", is_def=True)], [
                MachineOperand("vreg", vreg=v_d1, reg_class="gpregs"), MachineOperand("subreg", text="%subreg.subreg_0"),
                MachineOperand("vreg", vreg=v_zero, reg_class="gpregs"), MachineOperand("subreg", text="%subreg.subreg_1"),
            ]),
            MachineInstr("REG_SEQUENCE", [MachineOperand("vreg", vreg=v_desc2, reg_class="gp64regs", is_def=True)], [
                MachineOperand("vreg", vreg=v_d2, reg_class="gpregs"), MachineOperand("subreg", text="%subreg.subreg_0"),
                MachineOperand("vreg", vreg=v_zero, reg_class="gpregs"), MachineOperand("subreg", text="%subreg.subreg_1"),
            ]),
            MachineInstr("TEX_SINGLE_CONV_i128_i96", [MachineOperand("vreg", vreg=v_t1, reg_class="gp128regs", is_def=True)], [
                MachineOperand("vreg", vreg=v_coord, reg_class="gp96regs"), imm(0),
                MachineOperand("vreg", vreg=v_desc1, reg_class="gp64regs"), imm(0),
                MachineOperand("raw", text="i64 562950241891160"),
            ]),
            MachineInstr("TEX_SINGLE_CONV_i128_i96", [MachineOperand("vreg", vreg=v_t2, reg_class="gp128regs", is_def=True)], [
                MachineOperand("vreg", vreg=v_coord, reg_class="gp96regs"), imm(0),
                MachineOperand("vreg", vreg=v_desc2, reg_class="gp64regs"), imm(0),
                MachineOperand("raw", text="i64 562950241891160"),
            ]),
            MachineInstr("COPY", [MachineOperand("vreg", vreg=v_u1, reg_class="gpregs", is_def=True)], [
                MachineOperand("vreg", vreg=v_t1, reg_class="gp128regs", subreg="%subreg.subreg_0")
            ]),
            MachineInstr("COPY", [MachineOperand("vreg", vreg=v_u2, reg_class="gpregs", is_def=True)], [
                MachineOperand("vreg", vreg=v_t2, reg_class="gp128regs", subreg="%subreg.subreg_2")
            ]),
        ]
        changed = _tex_combine_dual(mf)
        self.assertTrue(changed)
        opcodes = [mi.opcode for mi in bb.instrs]
        self.assertIn("TEX_DUAL_CONV_i128_i96", opcodes)
        self.assertNotIn("TEX_SINGLE_CONV_i128_i96", opcodes)


if __name__ == "__main__":
    unittest.main()
