"""Unit tests for the complete Python LLVM-IR model (mali_r54p3_cmpbe.llvm_ir) and lir2llvm integration."""
from __future__ import annotations

import json
import os
import unittest

from mali_r54p3_cmpbe import (
    CompilerConfig,
    Lir2LlvmLowerer,
    parse_oracle_lir_dump,
    run_full_lir_pipeline,
)
from mali_r54p3_cmpbe.llvm_ir import (
    ArrayType,
    AtomicOrdering,
    AtomicRMWInst,
    AtomicRMWOp,
    ConstantFP,
    ConstantInt,
    ConstantNull,
    ConstantVector,
    DOUBLE,
    FCmpPred,
    FLOAT,
    FastMathFlags,
    FunctionType,
    HALF,
    I1,
    I32,
    I64,
    I8,
    ICmpPred,
    IRBuilder,
    LLVMFunction,
    LLVMGlobalVariable,
    LLVMModule,
    MaliAddrSpace,
    Opcode,
    PTR,
    PointerType,
    SSAReg,
    StructType,
    VOID,
    VectorType,
    const_f16_hex,
    const_f32,
    const_i32,
    parse_llvm_type,
)

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "probes_snapshot.json")


class TestLLVMTypeSystem(unittest.TestCase):
    def test_typed_and_opaque_pointers_and_addrspaces(self):
        typed_g = PointerType(I8, MaliAddrSpace.GLOBAL)
        opaque_g = PointerType(None, MaliAddrSpace.GLOBAL)
        self.assertEqual(typed_g.format_ir(), "i8 addrspace(1)*")
        self.assertEqual(opaque_g.format_ir(), "ptr addrspace(1)")
        self.assertEqual(PTR.format_ir(), "ptr")
        self.assertEqual(parse_llvm_type("i8 addrspace(1)*"), typed_g)
        self.assertEqual(parse_llvm_type("ptr addrspace(1)"), opaque_g)
        self.assertEqual(parse_llvm_type("ptr"), PTR)

    def test_vectors_arrays_and_structs(self):
        v4f = VectorType(FLOAT, 4)
        sv = VectorType(I32, 4, scalable=True)
        arr = ArrayType(I32, 16)
        st = StructType((FLOAT, I32), packed=True)
        self.assertEqual(v4f.format_ir(), "<4 x float>")
        self.assertEqual(v4f.bit_width, 128)
        self.assertEqual(sv.format_ir(), "<vscale x 4 x i32>")
        self.assertIsNone(sv.bit_width)
        self.assertEqual(arr.format_ir(), "[16 x i32]")
        self.assertEqual(st.format_ir(), "<{ float, i32 }>")
        self.assertEqual(parse_llvm_type("<4 x float>"), v4f)
        self.assertEqual(parse_llvm_type("<vscale x 4 x i32>"), sv)
        self.assertEqual(parse_llvm_type("[16 x i32]"), arr)
        self.assertEqual(parse_llvm_type("<{ float, i32 }>"), st)

    def test_fast_math_flags_and_constants(self):
        fmf = FastMathFlags.mali_unsafe_math()
        self.assertEqual(fmf.format_ir(), "nsz contract malinnan")
        self.assertEqual(const_f16_hex(0x3C00).format_operand(), "0xH3C00")
        self.assertEqual(const_f32(1.0).format_operand(), "1.000000e+00")
        cv = ConstantVector(VectorType(FLOAT, 2), (const_f32(1.0), const_f32(2.0)))
        self.assertEqual(cv.format_operand(), "<float 1.000000e+00, float 2.000000e+00>")
        self.assertEqual(ConstantNull(VectorType(FLOAT, 4)).format_operand(), "zeroinitializer")
        self.assertEqual(ConstantNull(PTR).format_operand(), "null")


class TestIRBuilderAndVerifier(unittest.TestCase):
    def test_build_and_verify_multi_block_module(self):
        mod = LLVMModule(name="test_mod")
        mod.globals.append(
            LLVMGlobalVariable(name="shared_0", ty=ArrayType(I32, 64), addrspace=MaliAddrSpace.SHARED, align=4)
        )
        fn = LLVMFunction(name="__start", fn_type=FunctionType(VOID, ()))
        mod.functions.append(fn)

        entry = fn.add_block("0")
        bb_then = fn.add_block("1", preds=["0"])
        bb_else = fn.add_block("2", preds=["0"])
        bb_join = fn.add_block("3", preds=["1", "2"])

        b = IRBuilder(fn, entry)
        c = b.create_fcmp(FCmpPred.OLT, const_f32(1.0), const_f32(2.0), fmf=FastMathFlags.mali_unsafe_math())
        b.create_cond_br(c, "1", "2")

        b.set_insert_point(bb_then)
        v1 = b.create_binop(Opcode.FADD, const_f32(1.0), const_f32(2.0), fmf=FastMathFlags.mali_unsafe_math())
        b.create_br("3")

        b.set_insert_point(bb_else)
        v2 = b.create_binop(Opcode.FMUL, const_f32(3.0), const_f32(4.0), fmf=FastMathFlags.mali_unsafe_math())
        b.create_br("3")

        b.set_insert_point(bb_join)
        phi = b.create_phi(FLOAT, [(v1, "1"), (v2, "2")])
        sel = b.create_select(ConstantInt(I1, 1), phi, const_f32(0.0))
        b.create_call(VOID, "llvm.mali.blend.f32", [sel])
        b.create_ret()

        self.assertEqual(mod.verify(), [])
        text = mod.format_ir()
        self.assertIn("target triple = \"valhall---mbs2\"", text)
        self.assertIn("fcmp nsz contract malinnan olt float", text)
        self.assertIn("phi float [ %5, %1 ], [ %6, %2 ]", text)
        self.assertIn("call void @llvm.mali.blend.f32(float %8)", text)

    def test_verifier_catches_structural_errors(self):
        mod = LLVMModule(name="bad_mod")
        fn = LLVMFunction(name="bad", fn_type=FunctionType(VOID, ()))
        mod.functions.append(fn)
        bb = fn.add_block("0")
        b = IRBuilder(fn, bb)
        b.create_binop(Opcode.ADD, const_i32(1), const_i32(2), name="%dup")
        b.create_binop(Opcode.ADD, const_i32(3), const_i32(4), name="%dup")
        # PHI after non-PHI AND referencing unknown block %999, plus missing terminator
        b.create_phi(I32, [(const_i32(0), "999")], name="%p")

        errs = mod.verify()
        self.assertTrue(any("duplicate SSA definition %dup" in e for e in errs))
        self.assertTrue(any("PHI node after non-PHI" in e for e in errs))
        self.assertTrue(any("unknown block %999" in e for e in errs))
        self.assertTrue(any("does not end with a terminator" in e for e in errs))

    def test_all_13_probes_produce_verified_llvm_module(self):
        with open(FIXTURE_PATH, "r", encoding="utf-8") as fp:
            snap = json.load(fp)
        for bn, rec in sorted(snap.items()):
            with self.subTest(probe=bn):
                cfg = CompilerConfig(language="spirv", stage=rec["stage"])
                lds = rec["legalize_dumps"]
                mod = parse_oracle_lir_dump(lds[0], name="fn_0" if len(lds) > 1 else "__start")
                for idx, extra in enumerate(lds[1:], 1):
                    mod.functions.append(
                        parse_oracle_lir_dump(extra, name="__start" if idx == len(lds) - 1 else f"fn_{idx}").functions[0]
                    )
                run_full_lir_pipeline(mod, cfg)
                lowered = Lir2LlvmLowerer(mod, cfg).lower()
                self.assertIsNotNone(lowered.llvm_module)
                self.assertEqual(lowered.llvm_module.verify(), [], f"LLVMModule verify failed on {bn}")


if __name__ == "__main__":
    unittest.main()
