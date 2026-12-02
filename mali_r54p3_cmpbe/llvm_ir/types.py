"""Typed LLVM-IR type system supporting Mali r54p3 (LLVM 19 typed ptrs) and LLVM 21 opaque ptrs."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import re
from typing import Optional


class MaliAddrSpace(IntEnum):
    """ARM Mali Valhall r54p3 LLVM address space assignments."""
    GENERIC = 0
    GLOBAL = 1      # LIR p7.ptr64 (SSBO / storage buffer)
    CONSTANT = 2    # LIR p9.ptr64 (promoted constant / UBO)
    SHARED = 3      # LIR p6.ptr64 (workgroup shared memory)
    PRIVATE = 5     # LIR p5.ptr64 (thread-local / alloca)
    INPUT = 8       # LIR p1/p11 (varying / attribute / descriptor)


class LLVMType:
    """Base class for all immutable LLVM IR types."""

    def format_ir(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.format_ir()

    @property
    def is_void(self) -> bool:
        return isinstance(self, VoidType)

    @property
    def is_integer(self) -> bool:
        return isinstance(self, IntegerType)

    @property
    def is_float(self) -> bool:
        return isinstance(self, FloatType)

    @property
    def is_pointer(self) -> bool:
        return isinstance(self, PointerType)

    @property
    def is_vector(self) -> bool:
        return isinstance(self, VectorType)

    @property
    def bit_width(self) -> Optional[int]:
        return None


@dataclass(frozen=True)
class VoidType(LLVMType):
    def format_ir(self) -> str:
        return "void"


@dataclass(frozen=True)
class LabelType(LLVMType):
    def format_ir(self) -> str:
        return "label"


@dataclass(frozen=True)
class MetadataType(LLVMType):
    def format_ir(self) -> str:
        return "metadata"


@dataclass(frozen=True)
class IntegerType(LLVMType):
    bits: int

    def __post_init__(self) -> None:
        if self.bits < 1 or self.bits > (1 << 23):
            raise ValueError(f"Invalid LLVM integer bit width: {self.bits}")

    @property
    def bit_width(self) -> int:
        return self.bits

    def format_ir(self) -> str:
        return f"i{self.bits}"


_FLOAT_BITS = {
    "half": 16,
    "bfloat": 16,
    "float": 32,
    "double": 64,
    "fp128": 128,
}


@dataclass(frozen=True)
class FloatType(LLVMType):
    kind: str  # "half" | "bfloat" | "float" | "double" | "fp128"

    def __post_init__(self) -> None:
        if self.kind not in _FLOAT_BITS:
            raise ValueError(f"Unknown LLVM float type: {self.kind}")

    @property
    def bit_width(self) -> int:
        return _FLOAT_BITS[self.kind]

    def format_ir(self) -> str:
        return self.kind


@dataclass(frozen=True)
class PointerType(LLVMType):
    """Models both Mali r54p3 typed pointers (pointee != None) and LLVM 19/21 opaque pointers."""
    pointee: Optional[LLVMType] = None
    addrspace: int = 0

    def format_ir(self) -> str:
        if self.pointee is None:
            return f"ptr addrspace({self.addrspace})" if self.addrspace else "ptr"
        base = self.pointee.format_ir()
        if self.addrspace:
            return f"{base} addrspace({self.addrspace})*"
        return f"{base}*"


@dataclass(frozen=True)
class VectorType(LLVMType):
    elem: LLVMType
    count: int
    scalable: bool = False

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError(f"Invalid LLVM vector lane count: {self.count}")

    @property
    def bit_width(self) -> Optional[int]:
        if self.scalable or self.elem.bit_width is None:
            return None
        return self.elem.bit_width * self.count

    def format_ir(self) -> str:
        prefix = "vscale x " if self.scalable else ""
        return f"<{prefix}{self.count} x {self.elem.format_ir()}>"


@dataclass(frozen=True)
class ArrayType(LLVMType):
    elem: LLVMType
    count: int

    def format_ir(self) -> str:
        return f"[{self.count} x {self.elem.format_ir()}]"


@dataclass(frozen=True)
class StructType(LLVMType):
    fields: tuple[LLVMType, ...]
    name: Optional[str] = None
    packed: bool = False

    def format_ir(self) -> str:
        if self.name:
            return f"%{self.name}"
        inner = ", ".join(f.format_ir() for f in self.fields)
        if self.packed:
            return f"<{{ {inner} }}>"
        return f"{{ {inner} }}"


@dataclass(frozen=True)
class FunctionType(LLVMType):
    ret: LLVMType
    params: tuple[LLVMType, ...] = ()
    vararg: bool = False

    def format_ir(self) -> str:
        p = ", ".join(t.format_ir() for t in self.params)
        if self.vararg:
            p = f"{p}, ..." if p else "..."
        return f"{self.ret.format_ir()} ({p})"


# Canonical singleton primitives
VOID = VoidType()
LABEL = LabelType()
METADATA = MetadataType()
I1 = IntegerType(1)
I8 = IntegerType(8)
I16 = IntegerType(16)
I32 = IntegerType(32)
I64 = IntegerType(64)
I128 = IntegerType(128)
HALF = FloatType("half")
BFLOAT = FloatType("bfloat")
FLOAT = FloatType("float")
DOUBLE = FloatType("double")
PTR = PointerType(None, 0)

_PTR_AS_RE = re.compile(r"^(.*)\s+addrspace\((\d+)\)\*$")
_OPAQUE_AS_RE = re.compile(r"^ptr\s+addrspace\((\d+)\)$")
_VEC_RE = re.compile(r"^<(vscale\s+x\s+)?(\d+)\s+x\s+(.+)>$")
_ARR_RE = re.compile(r"^\[(\d+)\s+x\s+(.+)\]$")
_INT_RE = re.compile(r"^i(\d+)$")


def parse_llvm_type(text: str) -> LLVMType:
    """Parse an LLVM IR type string (typed or opaque pointers, vectors, arrays, structs)."""
    s = text.strip()
    if s == "void":
        return VOID
    if s == "label":
        return LABEL
    if s == "metadata":
        return METADATA
    if s == "ptr":
        return PTR
    m = _OPAQUE_AS_RE.match(s)
    if m:
        return PointerType(None, int(m.group(1)))
    m = _PTR_AS_RE.match(s)
    if m:
        return PointerType(parse_llvm_type(m.group(1)), int(m.group(2)))
    if s.endswith("*"):
        return PointerType(parse_llvm_type(s[:-1]), 0)
    if s in _FLOAT_BITS:
        return FloatType(s)
    m = _INT_RE.match(s)
    if m:
        return IntegerType(int(m.group(1)))
    m = _VEC_RE.match(s)
    if m:
        return VectorType(parse_llvm_type(m.group(3)), int(m.group(2)), scalable=bool(m.group(1)))
    m = _ARR_RE.match(s)
    if m:
        return ArrayType(parse_llvm_type(m.group(2)), int(m.group(1)))
    if s.startswith("<{") and s.endswith("}>"):
        inner = s[2:-2].strip()
        fields = tuple(parse_llvm_type(p) for p in _split_top_level(inner)) if inner else ()
        return StructType(fields=fields, packed=True)
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        fields = tuple(parse_llvm_type(p) for p in _split_top_level(inner)) if inner else ()
        return StructType(fields=fields, packed=False)
    if s.startswith("%"):
        return StructType(fields=(), name=s[1:])
    raise ValueError(f"Unrecognized LLVM type string: {text!r}")


def _split_top_level(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "<{[":
            depth += 1
        elif ch in ">}]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts
