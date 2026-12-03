"""End-to-end AArch64 reverse-engineering workbench for libGLES_mali.so passes.

Harvests RVA-to-symbol mappings from `mali-trace` outputs (`timeline_flat.ndjson`
and `*_trace.txt`), disassembles target pass functions and their non-plumbing
callees via `pyelftools` + `capstone`, resolves PC-relative `adrp`+`add` `.rodata`
string literals inline, and emits structured Markdown RE dossiers.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
import re
import sys
from typing import Optional

from mali_r54p3_cmpbe.verify.trace_shape import (
    DEFAULT_DDK,
    TracePassEntry,
    _is_plumbing,
    _is_tracer_folded_bleed,
    canonicalize_symbol,
    load_trace_dir,
)

_TRACE_SYM_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_:<>~,. *&()-]*?)\s+\[0x([0-9a-fA-F]+)\]"
)
_IMM_HEX_RE = re.compile(r"#0x([0-9a-fA-F]+)")
_ADRP_RE = re.compile(r"^(x\d+),\s*#0x([0-9a-fA-F]+)$")
_ADD_IMM_RE = re.compile(r"^(x\d+),\s*(x\d+),\s*#0x([0-9a-fA-F]+)$")
_STR_PRINTABLE_RE = re.compile(rb"^[ -~]{3,160}$")


def _ensure_re_env_on_path() -> None:
    """Add bundled `re_env/tools/python-site` to sys.path when present."""
    candidates = [
        os.path.abspath("re_env/tools/python-site"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "re_env", "tools", "python-site")),
    ]
    for path in candidates:
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def harvest_trace_symbols(paths: list[str]) -> dict[int, str]:
    """Harvest `rva -> canonical_symbol` mappings from NDJSON or text trace files."""
    sym_map: dict[int, str] = {}
    for p in paths:
        if not os.path.isfile(p):
            continue
        if p.endswith(".ndjson"):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rva_s = rec.get("rva")
                    name = rec.get("name")
                    if rva_s and name:
                        try:
                            addr = int(str(rva_s), 16)
                        except ValueError:
                            continue
                        sym_map.setdefault(addr, canonicalize_symbol(str(name)))
        else:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    for m in _TRACE_SYM_RE.finditer(line):
                        name = canonicalize_symbol(m.group(1).strip())
                        # Trim leading report tags like "[GAP  ]" or "- "
                        name = re.sub(r"^(?:\[[A-Z ]+\]\s*|[-│├└─\s]+)", "", name).strip()
                        if not name:
                            continue
                        addr = int(m.group(2), 16)
                        sym_map.setdefault(addr, name)
    return sym_map


@dataclass
class DisasmLine:
    addr: int
    mnemonic: str
    op_str: str
    comment: str = ""

    def format(self) -> str:
        tail = f"  ; {self.comment}" if self.comment else ""
        return f"  {self.addr:08x}: {self.mnemonic:8s} {self.op_str}{tail}"


@dataclass
class DisasmResult:
    rva: int
    symbol: str
    lines: list[DisasmLine] = field(default_factory=list)
    callees: list[tuple[int, str]] = field(default_factory=list)
    strings: list[tuple[int, str]] = field(default_factory=list)
    truncated: bool = False


class ElfImage:
    """Cached ELF section view supporting fast AArch64 disassembly and `.rodata` lookup."""

    def __init__(self, elf_path: str = DEFAULT_DDK) -> None:
        _ensure_re_env_on_path()
        from elftools.elf.elffile import ELFFile

        self.elf_path = elf_path
        self._sections: list[tuple[int, int, str, bytes]] = []
        with open(elf_path, "rb") as f:
            elf = ELFFile(f)
            for sec in elf.iter_sections():
                addr = int(sec["sh_addr"])
                size = int(sec["sh_size"])
                if addr > 0 and size > 0 and (sec["sh_flags"] & 0x2):
                    self._sections.append((addr, addr + size, sec.name, sec.data()))

    def read_bytes(self, vaddr: int, size: int) -> Optional[bytes]:
        for start, end, _, data in self._sections:
            if start <= vaddr < end:
                off = vaddr - start
                return data[off : off + size]
        return None

    def read_cstring(self, vaddr: int, max_len: int = 160) -> Optional[str]:
        raw = self.read_bytes(vaddr, max_len)
        if not raw:
            return None
        nul = raw.find(b"\x00")
        if nul < 3:
            return None
        cand = raw[:nul]
        if _STR_PRINTABLE_RE.match(cand):
            return cand.decode("ascii", errors="ignore")
        return None

    def disasm_function(
        self,
        rva: int,
        *,
        sym_map: Optional[dict[int, str]] = None,
        max_insns: int = 500,
    ) -> DisasmResult:
        """Disassemble an AArch64 function starting at `rva` with symbol and string annotations."""
        _ensure_re_env_on_path()
        from capstone import CS_ARCH_ARM64, CS_MODE_ARM, Cs

        syms = sym_map or {}
        label = syms.get(rva, f"sub_{rva:08x}")
        data = self.read_bytes(rva, max_insns * 4)
        if not data:
            raise ValueError(f"RVA 0x{rva:x} not mapped in {self.elf_path}")

        md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
        raw_insns = list(md.disasm(data, rva))

        result = DisasmResult(rva=rva, symbol=label)
        adrp_pages: dict[str, int] = {}
        seen_callees: set[int] = set()
        seen_strings: set[int] = set()

        for idx, insn in enumerate(raw_insns):
            if idx >= max_insns:
                result.truncated = True
                break
            # Stop if we hit a new function prologue after at least one instruction
            if idx > 0 and insn.mnemonic == "paciasp":
                break
            if idx > 0 and insn.address in syms and syms[insn.address] != label:
                break

            comment_parts: list[str] = []

            if insn.mnemonic == "adrp":
                ma = _ADRP_RE.match(insn.op_str)
                if ma:
                    adrp_pages[ma.group(1)] = int(ma.group(2), 16)
            elif insn.mnemonic == "add":
                madd = _ADD_IMM_RE.match(insn.op_str)
                if madd:
                    dst_r, src_r, imm_s = madd.groups()
                    if src_r in adrp_pages:
                        target_va = adrp_pages[src_r] + int(imm_s, 16)
                        s_lit = self.read_cstring(target_va)
                        if s_lit:
                            comment_parts.append(f'str "{s_lit}" @ 0x{target_va:x}')
                            if target_va not in seen_strings:
                                seen_strings.add(target_va)
                                result.strings.append((target_va, s_lit))
                    if dst_r != src_r and dst_r in adrp_pages:
                        adrp_pages.pop(dst_r, None)
            elif insn.mnemonic in ("mov", "ldr", "ldp") and "," in insn.op_str:
                dst_r = insn.op_str.split(",", 1)[0].strip()
                adrp_pages.pop(dst_r, None)

            if insn.mnemonic in ("bl", "b", "cbz", "cbnz", "tbz", "tbnz") or insn.mnemonic.startswith("b."):
                mh = _IMM_HEX_RE.search(insn.op_str)
                if mh:
                    tgt = int(mh.group(1), 16)
                    if tgt in syms:
                        comment_parts.append(syms[tgt])
                    if insn.mnemonic == "bl" and tgt not in seen_callees:
                        seen_callees.add(tgt)
                        result.callees.append((tgt, syms.get(tgt, f"sub_{tgt:08x}")))

            result.lines.append(
                DisasmLine(
                    addr=insn.address,
                    mnemonic=insn.mnemonic,
                    op_str=insn.op_str,
                    comment=" | ".join(comment_parts),
                )
            )

            # Stop right after ret/retaa/retab when followed by udf padding or paciasp
            if insn.mnemonic in ("ret", "retaa", "retab"):
                nxt = raw_insns[idx + 1] if idx + 1 < len(raw_insns) else None
                if nxt is None or nxt.mnemonic in ("udf", "paciasp"):
                    break

        return result


def collect_pass_callees(
    entries: list[TracePassEntry],
    pass_name: str,
    *,
    include_plumbing: bool = False,
) -> list[tuple[str, int, int, float]]:
    """Return unique `(canonical_name, rva, total_calls, incl_us)` for a pass from a trace."""
    agg: dict[tuple[str, int], list[float]] = {}
    order: list[tuple[str, int]] = []

    def _walk(nodes, entry):
        for n in nodes:
            if _is_tracer_folded_bleed(n, entry):
                continue
            if not include_plumbing and _is_plumbing(n.canonical_name):
                _walk(n.children, entry)
                continue
            if n.rva:
                try:
                    rva = int(n.rva, 16)
                except ValueError:
                    rva = 0
                if rva:
                    key = (n.canonical_name, rva)
                    if key not in agg:
                        agg[key] = [0.0, 0.0]
                        order.append(key)
                    agg[key][0] += n.calls
                    agg[key][1] += n.incl_us
            _walk(n.children, entry)

    for entry in entries:
        if entry.pass_name != pass_name:
            continue
        _walk(entry.calls, entry)

    return [(name, rva, int(agg[(name, rva)][0]), agg[(name, rva)][1]) for name, rva in order]


def build_pass_dossier(
    pass_name: str,
    *,
    trace_dir: Optional[str] = None,
    sym_trace_paths: Optional[list[str]] = None,
    extra_rvas: Optional[list[int]] = None,
    elf_path: str = DEFAULT_DDK,
    max_insns_per_fn: int = 400,
    max_functions: int = 12,
) -> str:
    """Build a self-contained Markdown RE dossier for `pass_name` and its callees."""
    sym_paths = list(sym_trace_paths or [])
    entries: list[TracePassEntry] = []
    if trace_dir:
        entries = load_trace_dir(trace_dir)
        nd = os.path.join(trace_dir, "timeline_flat.ndjson")
        if os.path.isfile(nd) and nd not in sym_paths:
            sym_paths.append(nd)

    sym_map = harvest_trace_symbols(sym_paths)
    img = ElfImage(elf_path)

    targets: list[tuple[str, int, int, float]] = []
    if entries:
        targets.extend(collect_pass_callees(entries, pass_name))
    seen_rvas = {r for _, r, _, _ in targets}
    for rva in extra_rvas or []:
        if rva not in seen_rvas:
            targets.append((sym_map.get(rva, f"sub_{rva:08x}"), rva, 0, 0.0))
            seen_rvas.add(rva)

    lines: list[str] = [
        f"# RE Dossier: `{pass_name}`",
        "",
        f"**Binary:** `{elf_path}` | **Harvested Symbols:** {len(sym_map)} | **Functions Disassembled:** {min(len(targets), max_functions)}",
        "",
        "## Call Summary",
        "",
        "| Function | RVA | Calls | Incl (us) |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for name, rva, calls, incl in targets[:max_functions]:
        lines.append(f"| `{name}` | `0x{rva:x}` | {calls} | {incl:.1f} |")
    lines.append("")

    for name, rva, calls, _ in targets[:max_functions]:
        res = img.disasm_function(rva, sym_map=sym_map, max_insns=max_insns_per_fn)
        lines.append(f"## `{name}` (`0x{rva:x}`, {len(res.lines)} insns{' [truncated]' if res.truncated else ''})")
        if res.callees:
            callee_s = ", ".join(f"`{cn}` (`0x{ca:x}`)" for ca, cn in res.callees)
            lines.append(f"- **Direct callees:** {callee_s}")
        if res.strings:
            str_s = ", ".join(f'`"{sv}"`' for _, sv in res.strings)
            lines.append(f"- **Strings:** {str_s}")
        lines.append("")
        lines.append("```asm")
        for dl in res.lines:
            lines.append(dl.format())
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Disassemble and build RE dossiers for libGLES_mali.so passes.")
    parser.add_argument("--pass", dest="pass_name", required=True, help="Pass name to inspect")
    parser.add_argument("--trace-dir", default=None, help="Directory with timeline_flat.ndjson")
    parser.add_argument("--sym-trace", action="append", default=[], help="Extra trace files for symbol harvesting")
    parser.add_argument("--rva", action="append", default=[], help="Extra hex RVAs to disassemble (e.g. 0x1d658f0)")
    parser.add_argument("--ddk", default=DEFAULT_DDK, help="Path to libGLES_mali.so")
    parser.add_argument("--max-insns", type=int, default=400, help="Max instructions per function")
    parser.add_argument("--max-fns", type=int, default=12, help="Max functions to disassemble")
    parser.add_argument("--out", default=None, help="Output Markdown path (prints to stdout if omitted)")
    args = parser.parse_args(argv)

    extra_rvas = [int(x, 16) for x in args.rva]
    dossier = build_pass_dossier(
        args.pass_name,
        trace_dir=args.trace_dir,
        sym_trace_paths=args.sym_trace,
        extra_rvas=extra_rvas,
        elf_path=args.ddk,
        max_insns_per_fn=args.max_insns,
        max_functions=args.max_fns,
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(dossier)
        print(f"Wrote RE dossier to {args.out} ({len(dossier)} bytes)")
    else:
        print(dossier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
