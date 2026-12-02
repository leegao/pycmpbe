"""Complete LLVM-IR instruction hierarchy derived from LLVM Instruction.def."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from mali_r54p3_cmpbe.llvm_ir.types import I1, VOID, LLVMType
from mali_r54p3_cmpbe.llvm_ir.values import (
    AtomicOrdering,
    AtomicRMWOp,
    FCmpPred,
    FastMathFlags,
    GlobalRef,
    ICmpPred,
    LLVMValue,
    SSAReg,
)


class Opcode(str, Enum):
    """All canonical LLVM IR opcodes (cross-referenced with LLVM Instruction.def)."""
    # Terminators
    RET = "ret"
    BR = "br"
    SWITCH = "switch"
    INDIRECTBR = "indirectbr"
    INVOKE = "invoke"
    RESUME = "resume"
    UNREACHABLE = "unreachable"
    CLEANUPRET = "cleanupret"
    CATCHRET = "catchret"
    CATCHSWITCH = "catchswitch"
    CALLBR = "callbr"
    # Unary
    FNEG = "fneg"
    # Binary arithmetic & bitwise
    ADD = "add"
    FADD = "fadd"
    SUB = "sub"
    FSUB = "fsub"
    MUL = "mul"
    FMUL = "fmul"
    UDIV = "udiv"
    SDIV = "sdiv"
    FDIV = "fdiv"
    UREM = "urem"
    SREM = "srem"
    FREM = "frem"
    SHL = "shl"
    LSHR = "lshr"
    ASHR = "ashr"
    AND = "and"
    OR = "or"
    XOR = "xor"
    # Memory
    ALLOCA = "alloca"
    LOAD = "load"
    STORE = "store"
    GETELEMENTPTR = "getelementptr"
    FENCE = "fence"
    CMPXCHG = "cmpxchg"
    ATOMICRMW = "atomicrmw"
    # Casts
    TRUNC = "trunc"
    ZEXT = "zext"
    SEXT = "sext"
    FPTOUI = "fptoui"
    FPTOSI = "fptosi"
    UITOFP = "uitofp"
    SITOFP = "sitofp"
    FPTRUNC = "fptrunc"
    FPEXT = "fpext"
    PTRTOINT = "ptrtoint"
    INTTOPTR = "inttoptr"
    BITCAST = "bitcast"
    ADDRSPACECAST = "addrspacecast"
    # Other
    ICMP = "icmp"
    FCMP = "fcmp"
    PHI = "phi"
    CALL = "call"
    SELECT = "select"
    VA_ARG = "va_arg"
    EXTRACTELEMENT = "extractelement"
    INSERTELEMENT = "insertelement"
    SHUFFLEVECTOR = "shufflevector"
    EXTRACTVALUE = "extractvalue"
    INSERTVALUE = "insertvalue"
    LANDINGPAD = "landingpad"
    FREEZE = "freeze"


TERMINATOR_OPCODES: frozenset[Opcode] = frozenset({
    Opcode.RET, Opcode.BR, Opcode.SWITCH, Opcode.INDIRECTBR, Opcode.INVOKE,
    Opcode.RESUME, Opcode.UNREACHABLE, Opcode.CLEANUPRET, Opcode.CATCHRET,
    Opcode.CATCHSWITCH, Opcode.CALLBR,
})


@dataclass
class Instruction:
    """Base class for all LLVM IR instructions."""
    opcode: Opcode
    ty: LLVMType = VOID
    result: Optional[str] = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def is_terminator(self) -> bool:
        return self.opcode in TERMINATOR_OPCODES

    @property
    def value_ref(self) -> Optional[SSAReg]:
        if self.result is None or self.ty.is_void:
            return None
        return SSAReg(self.ty, self.result)

    def _prefix(self) -> str:
        if self.result is not None and not self.ty.is_void:
            reg = self.result if self.result.startswith("%") else f"%{self.result}"
            return f"  {reg} = "
        return "  "

    def _suffix(self) -> str:
        if not self.metadata:
            return ""
        return "".join(f", !{k} {v}" for k, v in self.metadata.items())

    def format_ir(self) -> str:
        raise NotImplementedError


@dataclass
class ReturnInst(Instruction):
    value: Optional[LLVMValue] = None

    def __init__(self, value: Optional[LLVMValue] = None) -> None:
        super().__init__(opcode=Opcode.RET, ty=VOID, result=None)
        self.value = value

    def format_ir(self) -> str:
        if self.value is None:
            return "  ret void"
        return f"  ret {self.value.format_typed()}{self._suffix()}"


@dataclass
class BranchInst(Instruction):
    cond: Optional[LLVMValue] = None
    true_label: str = ""
    false_label: Optional[str] = None

    def __init__(
        self,
        true_label: str,
        cond: Optional[LLVMValue] = None,
        false_label: Optional[str] = None,
    ) -> None:
        super().__init__(opcode=Opcode.BR, ty=VOID, result=None)
        self.cond = cond
        self.true_label = true_label if true_label.startswith("%") else f"%{true_label}"
        self.false_label = (
            (false_label if false_label.startswith("%") else f"%{false_label}")
            if false_label is not None else None
        )

    def format_ir(self) -> str:
        if self.cond is None:
            return f"  br label {self.true_label}{self._suffix()}"
        return (
            f"  br {self.cond.format_typed()}, label {self.true_label}, "
            f"label {self.false_label}{self._suffix()}"
        )


@dataclass
class UnreachableInst(Instruction):
    def __init__(self) -> None:
        super().__init__(opcode=Opcode.UNREACHABLE, ty=VOID, result=None)

    def format_ir(self) -> str:
        return "  unreachable"


@dataclass
class UnaryOperator(Instruction):
    operand: LLVMValue = None  # type: ignore[assignment]
    fmf: Optional[FastMathFlags] = None

    def format_ir(self) -> str:
        fm = f" {self.fmf.format_ir()}" if (self.fmf and self.fmf.format_ir()) else ""
        return f"{self._prefix()}{self.opcode.value}{fm} {self.operand.format_typed()}{self._suffix()}"


@dataclass
class BinaryOperator(Instruction):
    lhs: LLVMValue = None  # type: ignore[assignment]
    rhs: LLVMValue = None  # type: ignore[assignment]
    nuw: bool = False
    nsw: bool = False
    exact: bool = False
    fmf: Optional[FastMathFlags] = None

    def format_ir(self) -> str:
        flags: list[str] = []
        if self.nuw:
            flags.append("nuw")
        if self.nsw:
            flags.append("nsw")
        if self.exact:
            flags.append("exact")
        if self.fmf and self.fmf.format_ir():
            flags.append(self.fmf.format_ir())
        fl = (" " + " ".join(flags)) if flags else ""
        return (
            f"{self._prefix()}{self.opcode.value}{fl} "
            f"{self.lhs.ty.format_ir()} {self.lhs.format_operand()}, {self.rhs.format_operand()}{self._suffix()}"
        )


@dataclass
class CastInst(Instruction):
    src: LLVMValue = None  # type: ignore[assignment]

    def format_ir(self) -> str:
        return f"{self._prefix()}{self.opcode.value} {self.src.format_typed()} to {self.ty.format_ir()}{self._suffix()}"


@dataclass
class CmpInst(Instruction):
    pred: str = "eq"
    lhs: LLVMValue = None  # type: ignore[assignment]
    rhs: LLVMValue = None  # type: ignore[assignment]
    fmf: Optional[FastMathFlags] = None

    def format_ir(self) -> str:
        fm = f" {self.fmf.format_ir()}" if (self.fmf and self.fmf.format_ir()) else ""
        pred_s = self.pred.value if isinstance(self.pred, (ICmpPred, FCmpPred)) else str(self.pred)
        return (
            f"{self._prefix()}{self.opcode.value}{fm} {pred_s} "
            f"{self.lhs.ty.format_ir()} {self.lhs.format_operand()}, {self.rhs.format_operand()}{self._suffix()}"
        )


@dataclass
class LoadInst(Instruction):
    ptr: LLVMValue = None  # type: ignore[assignment]
    align: Optional[int] = None
    volatile: bool = False

    def format_ir(self) -> str:
        vol = "volatile " if self.volatile else ""
        al = f", align {self.align}" if self.align is not None else ""
        return f"{self._prefix()}load {vol}{self.ty.format_ir()}, {self.ptr.format_typed()}{al}{self._suffix()}"


@dataclass
class StoreInst(Instruction):
    value: LLVMValue = None  # type: ignore[assignment]
    ptr: LLVMValue = None  # type: ignore[assignment]
    align: Optional[int] = None
    volatile: bool = False

    def __init__(
        self,
        value: LLVMValue,
        ptr: LLVMValue,
        align: Optional[int] = None,
        volatile: bool = False,
    ) -> None:
        super().__init__(opcode=Opcode.STORE, ty=VOID, result=None)
        self.value = value
        self.ptr = ptr
        self.align = align
        self.volatile = volatile

    def format_ir(self) -> str:
        vol = "volatile " if self.volatile else ""
        al = f", align {self.align}" if self.align is not None else ""
        return f"  store {vol}{self.value.format_typed()}, {self.ptr.format_typed()}{al}{self._suffix()}"


@dataclass
class GetElementPtrInst(Instruction):
    source_elem_ty: LLVMType = VOID
    base_ptr: LLVMValue = None  # type: ignore[assignment]
    indices: list[LLVMValue] = field(default_factory=list)
    inbounds: bool = False

    def format_ir(self) -> str:
        ib = " inbounds" if self.inbounds else ""
        idxs = "".join(f", {i.format_typed()}" for i in self.indices)
        return (
            f"{self._prefix()}getelementptr{ib} {self.source_elem_ty.format_ir()}, "
            f"{self.base_ptr.format_typed()}{idxs}{self._suffix()}"
        )


@dataclass
class AllocaInst(Instruction):
    alloc_ty: LLVMType = VOID
    align: Optional[int] = None
    addrspace: int = 0

    def format_ir(self) -> str:
        al = f", align {self.align}" if self.align is not None else ""
        as_s = f", addrspace({self.addrspace})" if self.addrspace else ""
        return f"{self._prefix()}alloca {self.alloc_ty.format_ir()}{al}{as_s}{self._suffix()}"


@dataclass
class AtomicRMWInst(Instruction):
    rmw_op: AtomicRMWOp = AtomicRMWOp.ADD
    ptr: LLVMValue = None  # type: ignore[assignment]
    value: LLVMValue = None  # type: ignore[assignment]
    ordering: AtomicOrdering = AtomicOrdering.MONOTONIC
    syncscope: Optional[str] = None

    def format_ir(self) -> str:
        sc = f' syncscope("{self.syncscope}")' if self.syncscope else ""
        return (
            f"{self._prefix()}atomicrmw {self.rmw_op.value} {self.ptr.format_typed()}, "
            f"{self.value.format_typed()}{sc} {self.ordering.value}{self._suffix()}"
        )


@dataclass
class PHINode(Instruction):
    incoming: list[tuple[LLVMValue, str]] = field(default_factory=list)

    def format_ir(self) -> str:
        pairs = ", ".join(
            f"[ {val.format_operand()}, {lbl if lbl.startswith('%') else '%' + lbl} ]"
            for val, lbl in self.incoming
        )
        return f"{self._prefix()}phi {self.ty.format_ir()} {pairs}{self._suffix()}"


@dataclass
class SelectInst(Instruction):
    cond: LLVMValue = None  # type: ignore[assignment]
    true_val: LLVMValue = None  # type: ignore[assignment]
    false_val: LLVMValue = None  # type: ignore[assignment]
    fmf: Optional[FastMathFlags] = None

    def format_ir(self) -> str:
        fm = f" {self.fmf.format_ir()}" if (self.fmf and self.fmf.format_ir()) else ""
        return (
            f"{self._prefix()}select{fm} {self.cond.format_typed()}, "
            f"{self.true_val.format_typed()}, {self.false_val.format_typed()}{self._suffix()}"
        )


@dataclass
class CallInst(Instruction):
    callee: GlobalRef = None  # type: ignore[assignment]
    args: list[LLVMValue] = field(default_factory=list)
    tail: Optional[str] = None  # None | "tail" | "musttail" | "notail"
    fmf: Optional[FastMathFlags] = None
    attrs: list[str] = field(default_factory=list)

    def format_ir(self) -> str:
        tail_s = f"{self.tail} " if self.tail else ""
        fm = f" {self.fmf.format_ir()}" if (self.fmf and self.fmf.format_ir()) else ""
        arg_s = ", ".join(a.format_typed() for a in self.args)
        attr_s = (" " + " ".join(self.attrs)) if self.attrs else ""
        return (
            f"{self._prefix()}{tail_s}call{fm} {self.ty.format_ir()} "
            f"{self.callee.format_operand()}({arg_s}){attr_s}{self._suffix()}"
        )


@dataclass
class ExtractElementInst(Instruction):
    vec: LLVMValue = None  # type: ignore[assignment]
    index: LLVMValue = None  # type: ignore[assignment]

    def format_ir(self) -> str:
        return f"{self._prefix()}extractelement {self.vec.format_typed()}, {self.index.format_typed()}{self._suffix()}"


@dataclass
class InsertElementInst(Instruction):
    vec: LLVMValue = None  # type: ignore[assignment]
    elem: LLVMValue = None  # type: ignore[assignment]
    index: LLVMValue = None  # type: ignore[assignment]

    def format_ir(self) -> str:
        return (
            f"{self._prefix()}insertelement {self.vec.format_typed()}, "
            f"{self.elem.format_typed()}, {self.index.format_typed()}{self._suffix()}"
        )


@dataclass
class ShuffleVectorInst(Instruction):
    vec1: LLVMValue = None  # type: ignore[assignment]
    vec2: LLVMValue = None  # type: ignore[assignment]
    mask: LLVMValue = None  # type: ignore[assignment]

    def format_ir(self) -> str:
        return (
            f"{self._prefix()}shufflevector {self.vec1.format_typed()}, "
            f"{self.vec2.format_typed()}, {self.mask.format_typed()}{self._suffix()}"
        )


@dataclass
class RawInstruction(Instruction):
    """Lossless fallback for specialized Mali/LLVM instruction forms during incremental migration."""
    raw_line: str = ""

    def format_ir(self) -> str:
        return self.raw_line
