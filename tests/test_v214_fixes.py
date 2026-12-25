"""Unit and regression tests for Checkpoint v214 fixes."""
import subprocess
import sys
import unittest
from pathlib import Path

from mali_r54p3_cmpbe.ir import LIRNode
from mali_r54p3_cmpbe.lir2llvm.spirv_match import (
    LirIOSig,
    SpvIOSig,
    _greedy_bipartite_match,
)
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
)
from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import (
    _pack_mod_wrapper,
    _tex_combine_dual,
    _unpack_mod_wrapper,
)


class TestV214Fixes(unittest.TestCase):
    def test_spirv_match_tex_inputs_tiebreak_by_uid_vs_decl(self):
        """Texture coord inputs with identical signatures tie-break by (sym.uid vs decl_idx), not first_use_pos."""
        s1 = LIRNode(uid=100, op="SYMBOL", ty="p2.ptr32")
        s2 = LIRNode(uid=200, op="SYMBOL", ty="p2.ptr32")
        # LIR hoisted s2 before s1 (first_use_pos reversed relative to uid)
        l1 = LirIOSig(sym=s1, order_idx=0, lanes={0, 1}, first_use_pos=50)
        l2 = LirIOSig(sym=s2, order_idx=1, lanes={0, 1}, first_use_pos=10)
        p1 = SpvIOSig(vid=1, decl_idx=0, storage_class="Input", location=2, lanes={0, 1}, sig_ops={"tex"}, first_use_pos=100)
        p2 = SpvIOSig(vid=2, decl_idx=1, storage_class="Input", location=1, lanes={0, 1}, sig_ops={"tex"}, first_use_pos=200)
        res = _greedy_bipartite_match([l1, l2], [p1, p2], is_output=False)
        self.assertEqual(res[100].decl_idx, 0)
        self.assertEqual(res[200].decl_idx, 1)

    def test_spirv_match_non_tex_inputs_tiebreak_by_first_use_pos(self):
        """Non-texture inputs with identical signatures tie-break by first_use_pos even if uid was cloned."""
        s1 = LIRNode(uid=100, op="SYMBOL", ty="p2.ptr32")
        s2 = LIRNode(uid=400, op="SYMBOL", ty="p2.ptr32")
        l1 = LirIOSig(sym=s1, order_idx=0, lanes={0, 1, 2, 3}, sig_ops={"clamp"}, first_use_pos=50)
        l2 = LirIOSig(sym=s2, order_idx=1, lanes={0, 1, 2, 3}, sig_ops={"clamp"}, first_use_pos=20)
        p1 = SpvIOSig(vid=1, decl_idx=0, storage_class="Input", location=0, lanes={0, 1, 2, 3}, sig_ops={"clamp"}, first_use_pos=100)
        p2 = SpvIOSig(vid=2, decl_idx=1, storage_class="Input", location=4, lanes={0, 1, 2, 3}, sig_ops={"clamp"}, first_use_pos=200)
        res = _greedy_bipartite_match([l1, l2], [p1, p2], is_output=False)
        self.assertEqual(res[400].decl_idx, 0)
        self.assertEqual(res[100].decl_idx, 1)

    def test_tex_combine_dual_forwards_array_mod_15(self):
        """ValhallTexCombine preserves extra modifiers (e.g. ModId 15 for 2D_ARRAY) between 328 and 71."""
        mf = MachineFunction(name="t_tex96_arr")
        bb = MachineBasicBlock(mbb_id=0)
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

        mod_imm, mod_txt = _pack_mod_wrapper([306, 88, 15, 71, 328])
        mod_op = MachineOperand(kind="imm" if mod_imm is not None else "raw", imm=mod_imm, text=mod_txt)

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
                mod_op.clone(),
            ]),
            MachineInstr("TEX_SINGLE_CONV_i128_i96", [MachineOperand("vreg", vreg=v_t2, reg_class="gp128regs", is_def=True)], [
                MachineOperand("vreg", vreg=v_coord, reg_class="gp96regs"), imm(0),
                MachineOperand("vreg", vreg=v_desc2, reg_class="gp64regs"), imm(0),
                mod_op.clone(),
            ]),
            MachineInstr("COPY", [MachineOperand("vreg", vreg=v_u1, reg_class="gpregs", is_def=True)], [
                MachineOperand("vreg", vreg=v_t1, reg_class="gp128regs", subreg="subreg_0")
            ]),
            MachineInstr("COPY", [MachineOperand("vreg", vreg=v_u2, reg_class="gpregs", is_def=True)], [
                MachineOperand("vreg", vreg=v_t2, reg_class="gp128regs", subreg="subreg_0")
            ]),
        ]
        self.assertTrue(_tex_combine_dual(mf))
        dual = next(mi for mi in bb.instrs if mi.opcode.startswith("TEX_DUAL_CONV_"))
        self.assertEqual(dual.opcode, "TEX_DUAL_CONV_i64_i96")
        mods = _unpack_mod_wrapper(dual.uses[-1].text)
        self.assertIn(15, mods)
        self.assertLess(mods.index(328), mods.index(15))
        self.assertLess(mods.index(15), mods.index(71))

    def test_fbb90640_exact_through_valhall_finalize(self):
        """sweep-200 fbb90640 passes all 164 waterfall stages through ValhallFinalize."""
        spv = Path("shaders/sweep-200/fbb90640378e7237a2d050b0a2fd6928ba758364561a5d5ab2740851f19f6d0f.spv")
        if not spv.exists():
            self.skipTest("sweep-200 fbb90640 not present")
        r = subprocess.run(
            [sys.executable, "-m", "mali_r54p3_cmpbe.cli", str(spv), "--waterfall"],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])


if __name__ == "__main__":
    unittest.main()
