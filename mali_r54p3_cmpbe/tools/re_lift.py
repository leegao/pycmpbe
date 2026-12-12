"""End-to-end AArch64 reverse-engineering workbench for libGLES_mali.so passes.

Harvests RVA-to-symbol mappings from `mali-trace` outputs (`timeline_flat.ndjson`
and `*_trace.txt`), disassembles target pass functions and their non-plumbing
callees via `pyelftools` + `capstone`, optionally decompiles them to C / pseudo-C
via `radare2` (`pdg` / r2ghidra and `pdd` / r2dec), resolves PC-relative
`adrp`+`add` `.rodata` string literals inline, and emits structured Markdown RE
dossiers.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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
_R2_FLAG_SAFE_RE = re.compile(r"[^A-Za-z0-9_.]")

DECOMPILE_MODES = ("none", "pdg", "pdd", "auto", "both")


def _candidate_re_env_roots() -> list[str]:
    """Return candidate `re_env` roots relative to CWD and this module."""
    here = os.path.dirname(os.path.abspath(__file__))
    return [
        os.path.abspath("re_env"),
        os.path.abspath(os.path.join(os.getcwd(), "..", "re_env")),
        os.path.abspath(os.path.join(here, "..", "..", "re_env")),
        os.path.abspath(os.path.join(here, "..", "..", "..", "re_env")),
    ]


def _ensure_re_env_on_path() -> None:
    """Add bundled `re_env/tools/python-site` to sys.path when present."""
    for root in _candidate_re_env_roots():
        path = os.path.join(root, "tools", "python-site")
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def find_radare2_env() -> tuple[Optional[str], dict[str, str]]:
    """Locate `r2` and construct its runtime environment (PATH, LD_LIBRARY_PATH, R2_PREFIX).

    Checks bundled `re_env/tools/radare2` directories first, then falls back to `PATH`.
    """
    env = dict(os.environ)
    for root in _candidate_re_env_roots():
        r2_root = os.path.join(root, "tools", "radare2")
        r2_bin = os.path.join(r2_root, "bin", "r2")
        if os.path.isfile(r2_bin) and os.access(r2_bin, os.X_OK):
            env["R2_PREFIX"] = r2_root
            r2_bin_dir = os.path.join(r2_root, "bin")
            r2_lib_dir = os.path.join(r2_root, "lib")
            env["PATH"] = f"{r2_bin_dir}:{env.get('PATH', '')}"
            if os.path.isdir(r2_lib_dir):
                prev_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{r2_lib_dir}:{prev_ld}" if prev_ld else r2_lib_dir
            return r2_bin, env

    r2_bin = shutil.which("r2")
    return r2_bin, env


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


@dataclass
class DecompileResult:
    """Decompiled output for a single function RVA from radare2 (`pdg` or `pdd`)."""

    rva: int
    symbol: str
    backend: str
    code: str = ""
    error: Optional[str] = None
    truncated: bool = False


def _sanitize_r2_flag(name: str, rva: int) -> str:
    cleaned = _R2_FLAG_SAFE_RE.sub("_", name).strip("_")
    if not cleaned:
        cleaned = f"sub_{rva:08x}"
    return f"sym.trace.{cleaned[:96]}"


def _run_r2_batch(
    r2_bin: str,
    env: dict[str, str],
    elf_path: str,
    rvas: list[int],
    cmd: str,
    *,
    sym_map: Optional[dict[int, str]] = None,
    timeout_s: int = 180,
) -> tuple[dict[int, str], Optional[str]]:
    """Run a single batched radare2 session executing `af; <cmd>` for each RVA."""
    script_lines: list[str] = []
    if sym_map:
        # Annotate target functions and known symbols so pdg/pdd show readable names.
        for addr in rvas:
            if addr in sym_map:
                script_lines.append(f"f {_sanitize_r2_flag(sym_map[addr], addr)} @ 0x{addr:x}")
    for rva in rvas:
        script_lines.append(f"?e ===PYCMPBE_R2_START_{rva:x}===")
        script_lines.append(f"s 0x{rva:x}")
        script_lines.append("af")
        script_lines.append(cmd)
        script_lines.append(f"?e ===PYCMPBE_R2_END_{rva:x}===")

    script_text = "\n".join(script_lines) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".r2", delete=False, encoding="utf-8") as tf:
        tf.write(script_text)
        script_path = tf.name

    try:
        proc = subprocess.run(
            [
                r2_bin,
                "-q",
                "-e",
                "scr.color=0",
                "-e",
                "log.quiet=true",
                "-i",
                script_path,
                elf_path,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {}, f"radare2 `{cmd}` timed out after {timeout_s}s"
    except OSError as exc:
        return {}, f"failed to execute radare2: {exc}"
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass

    stdout = proc.stdout or ""
    outputs: dict[int, str] = {}
    for rva in rvas:
        start_tok = f"===PYCMPBE_R2_START_{rva:x}==="
        end_tok = f"===PYCMPBE_R2_END_{rva:x}==="
        s_idx = stdout.find(start_tok)
        if s_idx == -1:
            continue
        s_idx += len(start_tok)
        e_idx = stdout.find(end_tok, s_idx)
        if e_idx == -1:
            continue
        outputs[rva] = stdout[s_idx:e_idx].strip()

    if proc.returncode != 0 and not outputs:
        err = (proc.stderr or "").strip()
        return {}, f"radare2 `{cmd}` exited {proc.returncode}: {err[:240]}"
    return outputs, None


def _truncate_code(code: str, max_lines: int) -> tuple[str, bool]:
    if max_lines <= 0:
        return code, False
    lines = code.splitlines()
    if len(lines) <= max_lines:
        return code, False
    return "\n".join(lines[:max_lines]) + f"\n/* ... truncated ({len(lines) - max_lines} more lines) ... */", True


def decompile_functions_r2(
    elf_path: str,
    rvas: list[int],
    *,
    mode: str = "pdg",
    sym_map: Optional[dict[int, str]] = None,
    max_lines: int = 300,
    timeout_s: int = 180,
) -> dict[int, list[DecompileResult]]:
    """Decompile `rvas` in `elf_path` using radare2 (`pdg`, `pdd`, `auto`, or `both`).

    Returns a mapping `rva -> list[DecompileResult]` (length 1 for `pdg`/`pdd`/`auto`,
    length 2 for `both`).
    """
    if mode not in DECOMPILE_MODES:
        raise ValueError(f"Unsupported decompile mode {mode!r}; expected one of {DECOMPILE_MODES}")
    if mode == "none" or not rvas:
        return {}

    syms = sym_map or {}
    r2_bin, env = find_radare2_env()
    if not r2_bin:
        return {
            rva: [
                DecompileResult(
                    rva=rva,
                    symbol=syms.get(rva, f"sub_{rva:08x}"),
                    backend=mode,
                    error="radare2 (`r2`) not found in re_env/tools/radare2 or PATH",
                )
            ]
            for rva in rvas
        }

    results: dict[int, list[DecompileResult]] = {rva: [] for rva in rvas}

    if mode in ("pdg", "auto", "both"):
        pdg_out, pdg_err = _run_r2_batch(
            r2_bin, env, elf_path, rvas, "pdg", sym_map=syms, timeout_s=timeout_s
        )
        fallback_rvas: list[int] = []
        for rva in rvas:
            raw = pdg_out.get(rva, "").strip()
            if raw and not raw.startswith("Cannot decompile") and "Unknown command" not in raw:
                code, trunc = _truncate_code(raw, max_lines)
                results[rva].append(
                    DecompileResult(
                        rva=rva,
                        symbol=syms.get(rva, f"sub_{rva:08x}"),
                        backend="pdg",
                        code=code,
                        truncated=trunc,
                    )
                )
            elif mode == "auto":
                fallback_rvas.append(rva)
            else:
                results[rva].append(
                    DecompileResult(
                        rva=rva,
                        symbol=syms.get(rva, f"sub_{rva:08x}"),
                        backend="pdg",
                        error=pdg_err or (raw[:200] if raw else "empty pdg output"),
                    )
                )
        if mode == "auto" and fallback_rvas:
            pdd_out, pdd_err = _run_r2_batch(
                r2_bin, env, elf_path, fallback_rvas, "pdd", sym_map=syms, timeout_s=timeout_s
            )
            for rva in fallback_rvas:
                raw = pdd_out.get(rva, "").strip()
                if raw:
                    code, trunc = _truncate_code(raw, max_lines)
                    results[rva].append(
                        DecompileResult(
                            rva=rva,
                            symbol=syms.get(rva, f"sub_{rva:08x}"),
                            backend="pdd",
                            code=code,
                            truncated=trunc,
                        )
                    )
                else:
                    results[rva].append(
                        DecompileResult(
                            rva=rva,
                            symbol=syms.get(rva, f"sub_{rva:08x}"),
                            backend="pdd",
                            error=pdd_err or "empty pdd fallback output",
                        )
                    )

    if mode in ("pdd", "both"):
        pdd_out, pdd_err = _run_r2_batch(
            r2_bin, env, elf_path, rvas, "pdd", sym_map=syms, timeout_s=timeout_s
        )
        for rva in rvas:
            raw = pdd_out.get(rva, "").strip()
            if raw:
                code, trunc = _truncate_code(raw, max_lines)
                results[rva].append(
                    DecompileResult(
                        rva=rva,
                        symbol=syms.get(rva, f"sub_{rva:08x}"),
                        backend="pdd",
                        code=code,
                        truncated=trunc,
                    )
                )
            else:
                results[rva].append(
                    DecompileResult(
                        rva=rva,
                        symbol=syms.get(rva, f"sub_{rva:08x}"),
                        backend="pdd",
                        error=pdd_err or "empty pdd output",
                    )
                )

    return results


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
    decompile: str = "none",
    decompile_max_lines: int = 300,
    include_disasm: bool = True,
    r2_timeout_s: int = 180,
) -> str:
    """Build a self-contained Markdown RE dossier for `pass_name` and its callees.

    When `decompile` is `"pdg"` (r2ghidra), `"pdd"` (r2dec), `"auto"` (`pdg` with
    `pdd` fallback), or `"both"`, embeds decompiled C / pseudo-C sections alongside
    the Capstone AArch64 disassembly.
    """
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

    selected = targets[:max_functions]
    decompiled_by_rva: dict[int, list[DecompileResult]] = {}
    if decompile != "none" and selected:
        decompiled_by_rva = decompile_functions_r2(
            elf_path,
            [rva for _, rva, _, _ in selected],
            mode=decompile,
            sym_map=sym_map,
            max_lines=decompile_max_lines,
            timeout_s=r2_timeout_s,
        )

    lines: list[str] = [
        f"# RE Dossier: `{pass_name}`",
        "",
        (
            f"**Binary:** `{elf_path}` | **Harvested Symbols:** {len(sym_map)} | "
            f"**Functions:** {len(selected)} | **Decompiler:** `{decompile}`"
        ),
        "",
        "## Call Summary",
        "",
        "| Function | RVA | Calls | Incl (us) |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for name, rva, calls, incl in selected:
        lines.append(f"| `{name}` | `0x{rva:x}` | {calls} | {incl:.1f} |")
    lines.append("")

    for name, rva, calls, _ in selected:
        res = img.disasm_function(rva, sym_map=sym_map, max_insns=max_insns_per_fn) if include_disasm else None
        insn_meta = (
            f", {len(res.lines)} insns{' [truncated]' if res.truncated else ''}"
            if res is not None
            else ""
        )
        lines.append(f"## `{name}` (`0x{rva:x}`{insn_meta})")
        if res is not None and res.callees:
            callee_s = ", ".join(f"`{cn}` (`0x{ca:x}`)" for ca, cn in res.callees)
            lines.append(f"- **Direct callees:** {callee_s}")
        if res is not None and res.strings:
            str_s = ", ".join(f'`"{sv}"`' for _, sv in res.strings)
            lines.append(f"- **Strings:** {str_s}")
        lines.append("")

        for dec in decompiled_by_rva.get(rva, []):
            label = "r2ghidra (`pdg`)" if dec.backend == "pdg" else "r2dec (`pdd`)"
            trunc_tag = " [truncated]" if dec.truncated else ""
            lines.append(f"### Decompiled C — {label}{trunc_tag}")
            lines.append("")
            if dec.error:
                lines.append(f"> Decompilation unavailable: {dec.error}")
            else:
                lines.append("```c")
                lines.append(dec.code)
                lines.append("```")
            lines.append("")

        if res is not None:
            lines.append("### Disassembly (AArch64)")
            lines.append("")
            lines.append("```asm")
            for dl in res.lines:
                lines.append(dl.format())
            lines.append("```")
            lines.append("")

    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Disassemble, decompile (r2 pdg/pdd), and build RE dossiers for libGLES_mali.so passes."
    )
    parser.add_argument("--pass", dest="pass_name", required=True, help="Pass name to inspect")
    parser.add_argument("--trace-dir", default=None, help="Directory with timeline_flat.ndjson")
    parser.add_argument("--sym-trace", action="append", default=[], help="Extra trace files for symbol harvesting")
    parser.add_argument("--rva", action="append", default=[], help="Extra hex RVAs to inspect (e.g. 0x1d658f0)")
    parser.add_argument("--ddk", default=DEFAULT_DDK, help="Path to libGLES_mali.so")
    parser.add_argument("--max-insns", type=int, default=400, help="Max instructions per function")
    parser.add_argument("--max-fns", type=int, default=12, help="Max functions to include")
    parser.add_argument(
        "--decompile",
        choices=DECOMPILE_MODES,
        default="none",
        help="Radare2 decompilation mode: none, pdg (r2ghidra), pdd (r2dec), auto (pdg->pdd), or both",
    )
    parser.add_argument(
        "--decompile-max-lines",
        type=int,
        default=300,
        help="Max decompiled lines per function (0 = unlimited)",
    )
    parser.add_argument(
        "--no-disasm",
        action="store_true",
        help="Omit AArch64 disassembly (useful with --decompile for compact C dossiers)",
    )
    parser.add_argument(
        "--r2-timeout",
        type=int,
        default=180,
        help="Timeout in seconds for batched radare2 decompilation",
    )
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
        decompile=args.decompile,
        decompile_max_lines=args.decompile_max_lines,
        include_disasm=not args.no_disasm,
        r2_timeout_s=args.r2_timeout,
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
