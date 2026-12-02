"""Auto-parser for SPIR-V binaries driven by third_party/spirv.core.grammar.json."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
import struct
from typing import Any, Optional

SPIRV_MAGIC = 0x07230203
SPIRV_MAGIC_SWAPPED = 0x03022307

EXECUTION_MODEL_TO_STAGE: dict[str, str] = {
    "Vertex": "vertex",
    "Fragment": "fragment",
    "GLCompute": "compute",
    "Kernel": "compute",
    "Geometry": "geom",
    "TessellationControl": "tesc",
    "TessellationEvaluation": "tese",
}


class SpirvParseError(ValueError):
    """Raised when a SPIR-V binary header or instruction stream is malformed."""


@dataclass(frozen=True)
class OperandSpec:
    kind: str
    quantifier: str = ""
    name: str = ""


@dataclass(frozen=True)
class EnumerantSpec:
    name: str
    value: int
    parameters: tuple[OperandSpec, ...] = ()


@dataclass(frozen=True)
class OperandKindSpec:
    kind: str
    category: str
    bases: tuple[str, ...] = ()
    value_map: dict[int, EnumerantSpec] = field(default_factory=dict)
    bit_entries: tuple[EnumerantSpec, ...] = ()


@dataclass(frozen=True)
class InstructionSpec:
    opcode: int
    opname: str
    inst_class: str
    operands: tuple[OperandSpec, ...]


class SpirvGrammar:
    """In-memory index compiled from Khronos spirv.core.grammar.json."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.major_version: int = int(raw.get("major_version", 1))
        self.minor_version: int = int(raw.get("minor_version", 6))
        self.revision: int = int(raw.get("revision", 0))
        self.instructions_by_opcode: dict[int, InstructionSpec] = {}
        self.instructions_by_name: dict[str, InstructionSpec] = {}
        self.operand_kinds: dict[str, OperandKindSpec] = {}

        for ok in raw.get("operand_kinds", ()):
            kind = ok["kind"]
            cat = ok["category"]
            bases = tuple(ok.get("bases", ()))
            val_map: dict[int, EnumerantSpec] = {}
            bit_list: list[EnumerantSpec] = []
            seen_bits: set[int] = set()
            for en in ok.get("enumerants", ()):
                raw_val = en["value"]
                int_val = int(raw_val, 0) if isinstance(raw_val, str) else int(raw_val)
                params = tuple(
                    OperandSpec(
                        kind=p["kind"],
                        quantifier=p.get("quantifier", ""),
                        name=p.get("name", ""),
                    )
                    for p in en.get("parameters", ())
                )
                spec = EnumerantSpec(name=en["enumerant"], value=int_val, parameters=params)
                if cat == "ValueEnum":
                    val_map.setdefault(int_val, spec)
                elif cat == "BitEnum":
                    if int_val != 0 and int_val not in seen_bits:
                        seen_bits.add(int_val)
                        bit_list.append(spec)
            bit_list.sort(key=lambda e: e.value)
            self.operand_kinds[kind] = OperandKindSpec(
                kind=kind,
                category=cat,
                bases=bases,
                value_map=val_map,
                bit_entries=tuple(bit_list),
            )

        for inst in raw.get("instructions", ()):
            ops = tuple(
                OperandSpec(
                    kind=op["kind"],
                    quantifier=op.get("quantifier", ""),
                    name=op.get("name", ""),
                )
                for op in inst.get("operands", ())
            )
            spec = InstructionSpec(
                opcode=int(inst["opcode"]),
                opname=inst["opname"],
                inst_class=inst.get("class", ""),
                operands=ops,
            )
            self.instructions_by_opcode[spec.opcode] = spec
            self.instructions_by_name[spec.opname] = spec


def default_grammar_path() -> str:
    """Locate third_party/spirv.core.grammar.json relative to the repository root."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    return os.path.join(repo_root, "third_party", "spirv.core.grammar.json")


@lru_cache(maxsize=4)
def load_grammar(path: Optional[str] = None) -> SpirvGrammar:
    """Load and cache the SPIR-V core grammar JSON."""
    grammar_path = os.path.abspath(path or default_grammar_path())
    with open(grammar_path, "r", encoding="utf-8") as fp:
        raw = json.load(fp)
    return SpirvGrammar(raw)


@dataclass
class SpirvOperand:
    """Decoded SPIR-V instruction operand with kind metadata and raw words."""
    kind: str
    value: Any
    name: str = ""
    raw_words: tuple[int, ...] = ()
    extra_operands: tuple["SpirvOperand", ...] = ()

    def format_text(self) -> str:
        if self.kind in ("IdResultType", "IdResult", "IdRef", "IdScope", "IdMemorySemantics"):
            return f"%{self.value}"
        if self.kind == "LiteralString":
            return json.dumps(self.value)
        if self.extra_operands:
            extras = " ".join(op.format_text() for op in self.extra_operands)
            return f"{self.value} {extras}"
        if isinstance(self.value, list):
            return "|".join(str(v) for v in self.value) if self.value else "None"
        if isinstance(self.value, tuple):
            return " ".join(str(v) for v in self.value)
        return str(self.value)


@dataclass
class SpirvInstruction:
    """One decoded SPIR-V instruction."""
    opcode: int
    opname: str
    word_count: int
    word_offset: int
    result_type_id: Optional[int] = None
    result_id: Optional[int] = None
    operands: list[SpirvOperand] = field(default_factory=list)
    raw_words: tuple[int, ...] = ()
    is_unknown: bool = False

    def format_disasm(self) -> str:
        prefix = f"%{self.result_id} = " if self.result_id is not None else ""
        parts = [self.opname]
        if self.result_type_id is not None:
            parts.append(f"%{self.result_type_id}")
        for op in self.operands:
            if op.kind in ("IdResultType", "IdResult"):
                continue
            parts.append(op.format_text())
        return prefix + " ".join(parts)


@dataclass
class SpirvEntryPoint:
    execution_model: str
    function_id: int
    name: str
    interface_ids: tuple[int, ...]


@dataclass
class SpirvModule:
    """Parsed SPIR-V binary module with indexed types, constants, and entry points."""
    version_major: int
    version_minor: int
    generator: int
    bound: int
    schema: int
    endian: str
    instructions: list[SpirvInstruction] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    ext_inst_imports: dict[int, str] = field(default_factory=dict)
    entry_points: list[SpirvEntryPoint] = field(default_factory=list)
    execution_modes: dict[int, list[tuple[str, tuple[Any, ...]]]] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    member_names: dict[tuple[int, int], str] = field(default_factory=dict)
    decorations: dict[int, list[tuple[str, tuple[Any, ...]]]] = field(default_factory=dict)
    member_decorations: dict[tuple[int, int], list[tuple[str, tuple[Any, ...]]]] = field(default_factory=dict)
    types: dict[int, SpirvInstruction] = field(default_factory=dict)
    constants: dict[int, SpirvInstruction] = field(default_factory=dict)

    @property
    def version_str(self) -> str:
        return f"{self.version_major}.{self.version_minor}"

    def detect_entry_point(self, entry_name: Optional[str] = None) -> Optional[SpirvEntryPoint]:
        if not self.entry_points:
            return None
        if entry_name is None:
            return self.entry_points[0]
        for ep in self.entry_points:
            if ep.name == entry_name:
                return ep
        return None

    def detect_stage(self, entry_name: Optional[str] = None) -> Optional[str]:
        ep = self.detect_entry_point(entry_name)
        if ep is None:
            return None
        return EXECUTION_MODEL_TO_STAGE.get(ep.execution_model)

    def format_disasm(self) -> str:
        header = [
            f"; SPIR-V",
            f"; Version: {self.version_str}",
            f"; Generator: 0x{self.generator:08x}",
            f"; Bound: {self.bound}",
            f"; Schema: {self.schema}",
        ]
        body = [inst.format_disasm() for inst in self.instructions]
        return "\n".join(header + body)


def _decode_literal_string(words: list[int], cursor: int, end: int, endian: str) -> tuple[str, int, tuple[int, ...]]:
    raw_bytes = bytearray()
    consumed: list[int] = []
    pack_fmt = "<I" if endian == "<" else ">I"
    while cursor < end:
        w = words[cursor]
        cursor += 1
        consumed.append(w)
        chunk = struct.pack(pack_fmt, w)
        nul = chunk.find(0)
        if nul != -1:
            raw_bytes.extend(chunk[:nul])
            return raw_bytes.decode("utf-8", errors="replace"), cursor, tuple(consumed)
        raw_bytes.extend(chunk)
    raise SpirvParseError("Unterminated LiteralString before end of SPIR-V instruction")


def _decode_typed_literal(
    raw_words: tuple[int, ...],
    type_inst: Optional[SpirvInstruction],
) -> Any:
    """Interpret context-dependent constant words using the target OpTypeInt/OpTypeFloat."""
    if not raw_words:
        return 0
    if type_inst is None:
        return raw_words[0] if len(raw_words) == 1 else list(raw_words)

    if type_inst.opname == "OpTypeInt" and len(type_inst.operands) >= 3:
        width = int(type_inst.operands[1].value)
        signedness = int(type_inst.operands[2].value)
        val = 0
        for idx, w in enumerate(raw_words):
            val |= (w & 0xFFFFFFFF) << (32 * idx)
        if width < 32 * len(raw_words):
            val &= (1 << width) - 1
        if signedness and width > 0 and (val & (1 << (width - 1))):
            val -= 1 << width
        return val

    if type_inst.opname == "OpTypeFloat" and len(type_inst.operands) >= 2:
        width = int(type_inst.operands[1].value)
        if width == 32 and len(raw_words) == 1:
            return struct.unpack("<f", struct.pack("<I", raw_words[0]))[0]
        if width == 64 and len(raw_words) == 2:
            bits = raw_words[0] | (raw_words[1] << 32)
            return struct.unpack("<d", struct.pack("<Q", bits))[0]
        if width == 16 and len(raw_words) == 1:
            return struct.unpack("<e", struct.pack("<H", raw_words[0] & 0xFFFF))[0]

    return raw_words[0] if len(raw_words) == 1 else list(raw_words)


def _decode_operand(
    grammar: SpirvGrammar,
    spec: OperandSpec,
    words: list[int],
    cursor: int,
    end: int,
    endian: str,
    types: dict[int, SpirvInstruction],
    result_type_id: Optional[int],
    switch_width_words: int = 1,
) -> tuple[SpirvOperand, int]:
    ok = grammar.operand_kinds.get(spec.kind)
    if ok is None:
        if cursor >= end:
            raise SpirvParseError(f"Unexpected end of instruction decoding unknown kind {spec.kind}")
        w = words[cursor]
        return SpirvOperand(kind=spec.kind, value=w, name=spec.name, raw_words=(w,)), cursor + 1

    cat = ok.category

    if cat == "Id":
        if cursor >= end:
            raise SpirvParseError(f"Unexpected end of instruction decoding {spec.kind}")
        w = words[cursor]
        return SpirvOperand(kind=spec.kind, value=w, name=spec.name, raw_words=(w,)), cursor + 1

    if cat == "Literal":
        if spec.kind == "LiteralString":
            text, cursor, consumed = _decode_literal_string(words, cursor, end, endian)
            return SpirvOperand(kind=spec.kind, value=text, name=spec.name, raw_words=consumed), cursor
        if spec.kind == "LiteralContextDependentNumber":
            consumed = tuple(words[cursor:end])
            if not consumed:
                raise SpirvParseError("Missing LiteralContextDependentNumber words")
            type_inst = types.get(result_type_id) if result_type_id is not None else None
            val = _decode_typed_literal(consumed, type_inst)
            return SpirvOperand(kind=spec.kind, value=val, name=spec.name, raw_words=consumed), end
        if spec.kind == "LiteralSpecConstantOpInteger":
            if cursor >= end:
                raise SpirvParseError("Missing opcode in LiteralSpecConstantOpInteger")
            inner_opcode = words[cursor]
            cursor += 1
            inner_spec = grammar.instructions_by_opcode.get(inner_opcode)
            extras: list[SpirvOperand] = []
            if inner_spec is not None:
                inner_ops = [op for op in inner_spec.operands if op.kind not in ("IdResultType", "IdResult")]
                cursor = _decode_operand_list(
                    grammar, inner_ops, words, cursor, end, endian, types, result_type_id, extras
                )
                label = inner_spec.opname
            else:
                while cursor < end:
                    w = words[cursor]
                    extras.append(SpirvOperand(kind="RawWord", value=w, raw_words=(w,)))
                    cursor += 1
                label = f"OpUnknown_{inner_opcode}"
            return (
                SpirvOperand(
                    kind=spec.kind,
                    value=label,
                    name=spec.name,
                    raw_words=(inner_opcode,),
                    extra_operands=tuple(extras),
                ),
                cursor,
            )
        if spec.kind == "LiteralFloat":
            if cursor >= end:
                raise SpirvParseError("Unexpected end of instruction decoding LiteralFloat")
            w = words[cursor]
            val = struct.unpack("<f", struct.pack("<I", w))[0]
            return SpirvOperand(kind=spec.kind, value=val, name=spec.name, raw_words=(w,)), cursor + 1
        # LiteralInteger / LiteralExtInstInteger
        if cursor >= end:
            raise SpirvParseError(f"Unexpected end of instruction decoding {spec.kind}")
        w = words[cursor]
        return SpirvOperand(kind=spec.kind, value=w, name=spec.name, raw_words=(w,)), cursor + 1

    if cat == "ValueEnum":
        if cursor >= end:
            raise SpirvParseError(f"Unexpected end of instruction decoding ValueEnum {spec.kind}")
        w = words[cursor]
        cursor += 1
        en = ok.value_map.get(w)
        if en is None:
            return SpirvOperand(kind=spec.kind, value=w, name=spec.name, raw_words=(w,)), cursor
        extras: list[SpirvOperand] = []
        if en.parameters and cursor < end:
            cursor = _decode_operand_list(
                grammar, list(en.parameters), words, cursor, end, endian, types, result_type_id, extras
            )
        return (
            SpirvOperand(
                kind=spec.kind,
                value=en.name,
                name=spec.name,
                raw_words=(w,),
                extra_operands=tuple(extras),
            ),
            cursor,
        )

    if cat == "BitEnum":
        if cursor >= end:
            raise SpirvParseError(f"Unexpected end of instruction decoding BitEnum {spec.kind}")
        mask = words[cursor]
        cursor += 1
        names: list[str] = []
        extras = []
        for en in ok.bit_entries:
            if mask & en.value:
                names.append(en.name)
                if en.parameters and cursor < end:
                    cursor = _decode_operand_list(
                        grammar, list(en.parameters), words, cursor, end, endian, types, result_type_id, extras
                    )
        return (
            SpirvOperand(
                kind=spec.kind,
                value=names,
                name=spec.name,
                raw_words=(mask,),
                extra_operands=tuple(extras),
            ),
            cursor,
        )

    if cat == "Composite":
        parts: list[Any] = []
        raw_accum: list[int] = []
        for base_kind in ok.bases:
            if spec.kind == "PairLiteralIntegerIdRef" and base_kind == "LiteralInteger" and switch_width_words > 1:
                if cursor + switch_width_words > end:
                    raise SpirvParseError("Truncated multi-word OpSwitch literal")
                chunk = tuple(words[cursor:cursor + switch_width_words])
                val = 0
                for idx, w in enumerate(chunk):
                    val |= (w & 0xFFFFFFFF) << (32 * idx)
                parts.append(val)
                raw_accum.extend(chunk)
                cursor += switch_width_words
            else:
                sub_op, cursor = _decode_operand(
                    grammar, OperandSpec(kind=base_kind), words, cursor, end, endian, types, result_type_id
                )
                parts.append(sub_op.value)
                raw_accum.extend(sub_op.raw_words)
        return (
            SpirvOperand(
                kind=spec.kind,
                value=tuple(parts),
                name=spec.name,
                raw_words=tuple(raw_accum),
            ),
            cursor,
        )

    raise SpirvParseError(f"Unsupported SPIR-V operand category: {cat}")


def _decode_operand_list(
    grammar: SpirvGrammar,
    specs: list[OperandSpec],
    words: list[int],
    cursor: int,
    end: int,
    endian: str,
    types: dict[int, SpirvInstruction],
    result_type_id: Optional[int],
    out: list[SpirvOperand],
    switch_width_words: int = 1,
) -> int:
    for spec in specs:
        if spec.quantifier == "?":
            if cursor < end:
                op, cursor = _decode_operand(
                    grammar, spec, words, cursor, end, endian, types, result_type_id, switch_width_words
                )
                out.append(op)
        elif spec.quantifier == "*":
            while cursor < end:
                prev = cursor
                op, cursor = _decode_operand(
                    grammar, spec, words, cursor, end, endian, types, result_type_id, switch_width_words
                )
                out.append(op)
                if cursor == prev:
                    break
        else:
            op, cursor = _decode_operand(
                grammar, spec, words, cursor, end, endian, types, result_type_id, switch_width_words
            )
            out.append(op)
    return cursor


def parse_spirv_bytes(data: bytes, grammar: Optional[SpirvGrammar] = None) -> SpirvModule:
    """Parse a raw SPIR-V binary buffer into a structured SpirvModule."""
    if len(data) < 20 or len(data) % 4 != 0:
        raise SpirvParseError(f"Invalid SPIR-V byte length: {len(data)}")

    magic_le = struct.unpack_from("<I", data, 0)[0]
    if magic_le == SPIRV_MAGIC:
        endian = "<"
    elif magic_le == SPIRV_MAGIC_SWAPPED:
        endian = ">"
    else:
        raise SpirvParseError(f"Invalid SPIR-V magic number: 0x{magic_le:08x}")

    nwords = len(data) // 4
    words = list(struct.unpack(f"{endian}{nwords}I", data))
    version_word = words[1]
    ver_major = (version_word >> 16) & 0xFF
    ver_minor = (version_word >> 8) & 0xFF
    generator = words[2]
    bound = words[3]
    schema = words[4]

    g = grammar or load_grammar()
    mod = SpirvModule(
        version_major=ver_major,
        version_minor=ver_minor,
        generator=generator,
        bound=bound,
        schema=schema,
        endian=endian,
    )

    id_to_type_id: dict[int, int] = {}
    pos = 5
    while pos < nwords:
        first = words[pos]
        word_count = (first >> 16) & 0xFFFF
        opcode = first & 0xFFFF
        if word_count == 0 or pos + word_count > nwords:
            raise SpirvParseError(
                f"Malformed SPIR-V instruction at word {pos}: word_count={word_count}, remaining={nwords - pos}"
            )
        end = pos + word_count
        raw_inst_words = tuple(words[pos:end])
        spec = g.instructions_by_opcode.get(opcode)

        if spec is None:
            operands = [
                SpirvOperand(kind="RawWord", value=w, raw_words=(w,))
                for w in words[pos + 1:end]
            ]
            inst = SpirvInstruction(
                opcode=opcode,
                opname=f"OpUnknown_{opcode}",
                word_count=word_count,
                word_offset=pos,
                operands=operands,
                raw_words=raw_inst_words,
                is_unknown=True,
            )
        else:
            operands = []
            cursor = pos + 1
            result_type_id: Optional[int] = None
            result_id: Optional[int] = None

            # Determine OpSwitch selector width (1 word for <=32-bit, 2 words for 64-bit)
            switch_width_words = 1
            if spec.opname == "OpSwitch" and cursor < end:
                sel_id = words[cursor]
                sel_ty_id = id_to_type_id.get(sel_id)
                sel_ty = mod.types.get(sel_ty_id) if sel_ty_id is not None else None
                if sel_ty and sel_ty.opname == "OpTypeInt" and len(sel_ty.operands) >= 2:
                    bit_width = int(sel_ty.operands[1].value)
                    switch_width_words = max(1, (bit_width + 31) // 32)

            for op_spec in spec.operands:
                if op_spec.kind == "IdResultType":
                    op, cursor = _decode_operand(g, op_spec, words, cursor, end, endian, mod.types, None)
                    result_type_id = int(op.value)
                    operands.append(op)
                elif op_spec.kind == "IdResult":
                    op, cursor = _decode_operand(g, op_spec, words, cursor, end, endian, mod.types, result_type_id)
                    result_id = int(op.value)
                    operands.append(op)
                elif op_spec.quantifier == "?":
                    if cursor < end:
                        op, cursor = _decode_operand(
                            g, op_spec, words, cursor, end, endian, mod.types, result_type_id, switch_width_words
                        )
                        operands.append(op)
                elif op_spec.quantifier == "*":
                    while cursor < end:
                        prev = cursor
                        op, cursor = _decode_operand(
                            g, op_spec, words, cursor, end, endian, mod.types, result_type_id, switch_width_words
                        )
                        operands.append(op)
                        if cursor == prev:
                            break
                else:
                    op, cursor = _decode_operand(
                        g, op_spec, words, cursor, end, endian, mod.types, result_type_id, switch_width_words
                    )
                    operands.append(op)

            # Preserve any trailing extension words not described in the core grammar
            while cursor < end:
                w = words[cursor]
                operands.append(SpirvOperand(kind="TrailingWord", value=w, raw_words=(w,)))
                cursor += 1

            inst = SpirvInstruction(
                opcode=opcode,
                opname=spec.opname,
                word_count=word_count,
                word_offset=pos,
                result_type_id=result_type_id,
                result_id=result_id,
                operands=operands,
                raw_words=raw_inst_words,
            )

        mod.instructions.append(inst)
        if inst.result_id is not None and inst.result_type_id is not None:
            id_to_type_id[inst.result_id] = inst.result_type_id

        # Populate semantic module indices
        if inst.opname == "OpCapability" and inst.operands:
            mod.capabilities.append(str(inst.operands[0].value))
        elif inst.opname == "OpExtension" and inst.operands:
            mod.extensions.append(str(inst.operands[0].value))
        elif inst.opname == "OpExtInstImport" and inst.result_id is not None and len(inst.operands) >= 2:
            mod.ext_inst_imports[inst.result_id] = str(inst.operands[1].value)
        elif inst.opname == "OpEntryPoint" and len(inst.operands) >= 3:
            exec_model = str(inst.operands[0].value)
            fn_id = int(inst.operands[1].value)
            ep_name = str(inst.operands[2].value)
            ifaces = tuple(int(op.value) for op in inst.operands[3:])
            mod.entry_points.append(SpirvEntryPoint(exec_model, fn_id, ep_name, ifaces))
        elif inst.opname == "OpExecutionMode" and len(inst.operands) >= 2:
            fn_id = int(inst.operands[0].value)
            mode_op = inst.operands[1]
            mode_params = tuple(p.value for p in mode_op.extra_operands)
            mod.execution_modes.setdefault(fn_id, []).append((str(mode_op.value), mode_params))
        elif inst.opname == "OpName" and len(inst.operands) >= 2:
            mod.names[int(inst.operands[0].value)] = str(inst.operands[1].value)
        elif inst.opname == "OpMemberName" and len(inst.operands) >= 3:
            mod.member_names[(int(inst.operands[0].value), int(inst.operands[1].value))] = str(inst.operands[2].value)
        elif inst.opname == "OpDecorate" and len(inst.operands) >= 2:
            target = int(inst.operands[0].value)
            dec = inst.operands[1]
            mod.decorations.setdefault(target, []).append((str(dec.value), tuple(p.value for p in dec.extra_operands)))
        elif inst.opname == "OpMemberDecorate" and len(inst.operands) >= 3:
            key = (int(inst.operands[0].value), int(inst.operands[1].value))
            dec = inst.operands[2]
            mod.member_decorations.setdefault(key, []).append(
                (str(dec.value), tuple(p.value for p in dec.extra_operands))
            )
        elif inst.opname.startswith("OpType") and inst.result_id is not None:
            mod.types[inst.result_id] = inst
        elif inst.opname.startswith("OpConstant") or inst.opname.startswith("OpSpecConstant"):
            if inst.result_id is not None:
                mod.constants[inst.result_id] = inst

        pos = end

    return mod


def parse_spirv_file(path: str, grammar: Optional[SpirvGrammar] = None) -> SpirvModule:
    """Read and parse a SPIR-V binary (.spv) file from disk."""
    with open(path, "rb") as fp:
        data = fp.read()
    return parse_spirv_bytes(data, grammar=grammar)
