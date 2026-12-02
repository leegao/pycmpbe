"""LLVM-IR values, constants, predicates, atomic orderings, and Mali fast-math flags."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

from mali_r54p3_cmpbe.llvm_ir.types import (
    FLOAT,
    HALF,
    I32,
    LLVMType,
    VectorType,
)


@dataclass(frozen=True)
class FastMathFlags:
    """LLVM FastMathFlags plus Mali r54p3's custom 'malinnan' flag."""
    nnan: bool = False
    ninf: bool = False
    nsz: bool = False
    arcp: bool = False
    contract: bool = False
    afn: bool = False
    reassoc: bool = False
    fast: bool = False
    malinnan: bool = False

    @classmethod
    def mali_unsafe_math(cls) -> "FastMathFlags":
        return cls(nsz=True, contract=True, malinnan=True)

    def format_ir(self) -> str:
        if self.fast:
            return "fast"
        flags: list[str] = []
        if self.nnan:
            flags.append("nnan")
        if self.ninf:
            flags.append("ninf")
        if self.nsz:
            flags.append("nsz")
        if self.arcp:
            flags.append("arcp")
        if self.contract:
            flags.append("contract")
        if self.afn:
            flags.append("afn")
        if self.reassoc:
            flags.append("reassoc")
        if self.malinnan:
            flags.append("malinnan")
        return " ".join(flags)


class ICmpPred(str, Enum):
    EQ = "eq"
    NE = "ne"
    UGT = "ugt"
    UGE = "uge"
    ULT = "ult"
    ULE = "ule"
    SGT = "sgt"
    SGE = "sge"
    SLT = "slt"
    SLE = "sle"


class FCmpPred(str, Enum):
    FALSE = "false"
    OEQ = "oeq"
    OGT = "ogt"
    OGE = "oge"
    OLT = "olt"
    OLE = "ole"
    ONE = "one"
    ORD = "ord"
    UNO = "uno"
    UEQ = "ueq"
    UGT = "ugt"
    UGE = "uge"
    ULT = "ult"
    ULE = "ule"
    UNE = "une"
    TRUE = "true"


class AtomicOrdering(str, Enum):
    UNORDERED = "unordered"
    MONOTONIC = "monotonic"
    ACQUIRE = "acquire"
    RELEASE = "release"
    ACQ_REL = "acq_rel"
    SEQ_CST = "seq_cst"


class AtomicRMWOp(str, Enum):
    XCHG = "xchg"
    ADD = "add"
    SUB = "sub"
    AND = "and"
    NAND = "nand"
    OR = "or"
    XOR = "xor"
    MAX = "max"
    MIN = "min"
    UMAX = "umax"
    UMIN = "umin"
    FADD = "fadd"
    FSUB = "fsub"
    FMAX = "fmax"
    FMIN = "fmin"


class LLVMValue:
    """Base class for any typed SSA value, constant, argument, or global."""
    ty: LLVMType

    def format_operand(self) -> str:
        raise NotImplementedError

    def format_typed(self) -> str:
        return f"{self.ty.format_ir()} {self.format_operand()}"


@dataclass(frozen=True)
class SSAReg(LLVMValue):
    ty: LLVMType
    name: str  # e.g. "%1" or "%tmp"

    def format_operand(self) -> str:
        return self.name if self.name.startswith("%") else f"%{self.name}"


@dataclass(frozen=True)
class GlobalRef(LLVMValue):
    ty: LLVMType
    name: str  # e.g. "@__start" or "@llvm.mali.load.varying.v4f32"

    def format_operand(self) -> str:
        return self.name if self.name.startswith("@") else f"@{self.name}"


@dataclass(frozen=True)
class ConstantInt(LLVMValue):
    ty: LLVMType
    value: int

    def format_operand(self) -> str:
        if self.ty.format_ir() == "i1":
            return "true" if self.value else "false"
        return str(self.value)


@dataclass(frozen=True)
class ConstantFP(LLVMValue):
    ty: LLVMType
    value: float
    raw_hex: Optional[str] = None  # e.g. "0xH3C00" for half

    def format_operand(self) -> str:
        if self.raw_hex is not None:
            return self.raw_hex
        return f"{self.value:.6e}"


@dataclass(frozen=True)
class ConstantNull(LLVMValue):
    ty: LLVMType

    def format_operand(self) -> str:
        if self.ty.is_pointer:
            return "null"
        return "zeroinitializer"


@dataclass(frozen=True)
class ConstantVector(LLVMValue):
    ty: VectorType
    elements: tuple[LLVMValue, ...]

    def format_operand(self) -> str:
        return "<" + ", ".join(e.format_typed() for e in self.elements) + ">"


@dataclass(frozen=True)
class UndefValue(LLVMValue):
    ty: LLVMType

    def format_operand(self) -> str:
        return "undef"


@dataclass(frozen=True)
class PoisonValue(LLVMValue):
    ty: LLVMType

    def format_operand(self) -> str:
        return "poison"


@dataclass(frozen=True)
class LabelRef(LLVMValue):
    ty: LLVMType
    name: str

    def format_operand(self) -> str:
        return self.name if self.name.startswith("%") else f"%{self.name}"


@dataclass(frozen=True)
class RawOperand(LLVMValue):
    """Typed verbatim operand for specialized LLVM expressions (e.g. inline constant exprs)."""
    ty: LLVMType
    text: str

    def format_operand(self) -> str:
        return self.text


OperandLike = Union[LLVMValue, str]


def const_i32(v: int) -> ConstantInt:
    return ConstantInt(I32, v)


def const_f32(v: float) -> ConstantFP:
    return ConstantFP(FLOAT, v)


def const_f16_hex(bits: int) -> ConstantFP:
    return ConstantFP(HALF, 0.0, raw_hex=f"0xH{bits & 0xFFFF:04X}")
