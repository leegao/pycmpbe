"""Layer 4: Mali Valhall LIR-to-LLVM Type, Address-Space & Constant Lowering."""
from __future__ import annotations

import math
import struct

import re
from typing import Optional

from mali_r54p3_cmpbe.codec import parse_f32_const
from mali_r54p3_cmpbe.ir import LIRNode

TARGET_DATALAYOUT = "e-m:e-i8:8-i16:16-i32:32-i64:64-i128:128-n8:16:32:64-p8:32:32"
TARGET_TRIPLE = "valhall---mbs2"


def lir_ty_to_llvm(ty: str) -> str:
    scalar = {
        "f16": "half", "f32": "float", "f64": "double",
        "i8": "i8", "i16": "i16", "i32": "i32", "i64": "i64",
        "b16": "i1", "b32": "i1", "t8": "void",
    }
    if ty in scalar:
        return scalar[ty]
    m = re.match(r"^v(\d+)([fi]\d+)$", ty)
    if m:
        return f"<{m.group(1)} x {scalar[m.group(2)]}>"
    if ty == "p7.ptr64":
        return "i8 addrspace(1)*"
    if ty == "p6.ptr64":
        return "i8 addrspace(3)*"
    if ty == "p9.ptr64":
        return "i8 addrspace(2)*"
    if ty == "p5.ptr64":
        return "i8 addrspace(5)*"
    if ty in ("p1.ptr32", "p11.ptr32"):
        return "i32"
    return "i32"


def lir_ty_mangled(ty: str) -> str:
    return ty


def parse_const_int(imm_text: Optional[str]) -> Optional[int]:
    if not imm_text:
        return None
    m = re.match(r"(-?\d+)", imm_text.strip())
    return int(m.group(1)) if m else None


def format_llvm_float(val: float) -> str:
    # LLVM requires 64-bit IEEE-754 hex (0x...) whenever %.6e is not bit-exact as float32
    f32 = struct.unpack("<f", struct.pack("<f", val))[0]
    dec_s = f"{f32:.6e}"
    g_s = f"{f32:.6g}"
    try:
        if struct.pack("<d", float(g_s)) == struct.pack("<d", float(f32)):
            # LLVM also uses hex for very small sub-1e-4 powers like 2^-15 (0x38000000)
            if math.isfinite(f32) and (f32 == 0.0 or abs(f32) >= 1e-4):
                return dec_s
    except OverflowError:
        pass
    dbits = struct.unpack("<Q", struct.pack("<d", float(f32)))[0]
    return f"0x{dbits:016X}"


def lir_const_to_llvm(node: LIRNode) -> str:
    ty = node.ty
    if ty == "f32":
        v = parse_f32_const(node.imm_text)
        return format_llvm_float(v if v is not None else 0.0)
    if ty == "f16":
        m = re.search(r"\(0x([0-9a-fA-F]+)\)", node.imm_text or "")
        h = int(m.group(1), 16) & 0xFFFF if m else 0
        return f"0xH{h:04X}"
    if ty.startswith("v") and ty.endswith("f16") and ty[1:-3].isdigit():
        nlanes = int(ty[1:-3])
        if node.const_lanes and len(node.const_lanes) == nlanes:
            if all((b & 0xFFFF) == 0 for b in node.const_lanes):
                return "zeroinitializer"
            return "<" + ", ".join(f"half 0xH{b & 0xFFFF:04X}" for b in node.const_lanes) + ">"
        iv = parse_const_int(node.imm_text) or 0
        if iv == 0:
            return "zeroinitializer"
        lanes = [(iv >> (16 * k)) & 0xFFFF for k in range(nlanes)]
        return "<" + ", ".join(f"half 0xH{h:04X}" for h in lanes) + ">"
    if ty.startswith("v") and ty.endswith("f32"):
        nlanes = int(ty[1:-3])
        if node.const_lanes and len(node.const_lanes) == nlanes:
            if all(b == 0 for b in node.const_lanes):
                return "zeroinitializer"
            vals = [struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0] for b in node.const_lanes]
            return "<" + ", ".join(f"float {format_llvm_float(fv)}" for fv in vals) + ">"
        v = parse_f32_const(node.imm_text)
        if v == 0.0:
            return "zeroinitializer"
        s = format_llvm_float(v if v is not None else 0.0)
        return "<" + ", ".join(f"float {s}" for _ in range(nlanes)) + ">"
    if ty == "v4i8":
        iv = parse_const_int(node.imm_text) or 0
        lanes = [(iv >> (8 * k)) & 0xFF for k in range(4)]
        lanes = [x - 256 if x >= 128 else x for x in lanes]
        return "<" + ", ".join(f"i8 {x}" for x in lanes) + ">"
    if ty.startswith("v") and ty.endswith("i32") and ty[1:-3].isdigit():
        nlanes = int(ty[1:-3])
        if node.const_lanes and len(node.const_lanes) == nlanes:
            if all(b == 0 for b in node.const_lanes):
                return "zeroinitializer"
            vals = [b - 0x100000000 if (b & 0xFFFFFFFF) >= 0x80000000 else (b & 0xFFFFFFFF) for b in node.const_lanes]
            return "<" + ", ".join(f"i32 {v}" for v in vals) + ">"
        iv = parse_const_int(node.imm_text) or 0
        if iv == 0:
            return "zeroinitializer"
        if iv >= 0x80000000:
            iv -= 0x100000000
        return "<" + ", ".join(f"i32 {iv if j == 0 else 0}" for j in range(nlanes)) + ">"
    iv = parse_const_int(node.imm_text)
    if ty in ("b16", "b32"):
        return "false" if (iv is None or iv == 0) else "true"
    if iv is None:
        return "0"
    if ty == "i32" and iv >= 0x80000000:
        iv -= 0x100000000
    return str(iv)


def lir_const_lane_to_llvm(node: LIRNode, lane: int) -> str:
    ty = node.ty
    if not ty.startswith("v"):
        return lir_const_to_llvm(node)
    if ty.endswith("f32"):
        if node.const_lanes and lane < len(node.const_lanes):
            fv = struct.unpack("<f", struct.pack("<I", node.const_lanes[lane] & 0xFFFFFFFF))[0]
            return format_llvm_float(fv)
        v = parse_f32_const(node.imm_text)
        return format_llvm_float(v if v is not None else 0.0)
    if ty.endswith("f16") and ty[1:-3].isdigit():
        if node.const_lanes and lane < len(node.const_lanes):
            return f"0xH{node.const_lanes[lane] & 0xFFFF:04X}"
        iv = parse_const_int(node.imm_text) or 0
        return f"0xH{(iv >> (16 * lane)) & 0xFFFF:04X}"
    if ty.endswith("i32") and ty[1:-3].isdigit():
        if node.const_lanes and lane < len(node.const_lanes):
            b = node.const_lanes[lane] & 0xFFFFFFFF
            return str(b - 0x100000000 if b >= 0x80000000 else b)
        iv = parse_const_int(node.imm_text) or 0
        if iv >= 0x80000000:
            iv -= 0x100000000
        return str(iv if lane == 0 else 0)
    return lir_const_to_llvm(node)
