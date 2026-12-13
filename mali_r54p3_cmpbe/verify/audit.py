"""Waterfall audit tool generating Markdown progress dashboards and remaining diffs.

Supports two modes:
  - `golden`: fast representative subset (~24 shaders) covering all stages,
    key pass families, and remaining divergence categories for inner-loop checks.
  - `full`: complete sweep over `probes/` + `synthesized/` (and optionally
    `samples/` / `sweep-200/` via `--corpora`).

Shaders that are already bit-equivalent across every pass are omitted from the
detailed waterfall section so the report focuses strictly on remaining gaps.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import glob
import os
import time
from typing import Optional

from mali_r54p3_cmpbe.cli import (
    DEFAULT_DDK,
    DEFAULT_LIBCPP,
    DEFAULT_ORACLE,
    WaterfallReport,
    compare_waterfall,
    format_waterfall_report,
)

# Curated fast subset (~24 shaders) covering vertex/fragment/compute stages,
# key LIR passes (mem2reg, simplify_nodes, cse_nodes, conditional_select,
# constant_fold_blocks, normalize_before_llvm), and lir2llvm edge cases.
GOLDEN_SHADERS: tuple[str, ...] = (
    "shaders/probes/probe_01_frag_fadd.spv",
    "shaders/probes/probe_07_frag_discard.spv",
    "shaders/probes/probe_10_comp_bitops.spv",
    "shaders/probes/probe_12_comp_subgroup_add.spv",
    "shaders/probes/probe_14_comp_dead_code_cse.spv",
    "shaders/synthesized/cs_fadd.spv",
    "shaders/synthesized/cs_f16_to_f32.spv",
    "shaders/synthesized/cs_atest.spv",
    "shaders/synthesized/cs_discard.spv",
    "shaders/synthesized/cs_barrier.spv",
    "shaders/synthesized/cs_fcmp_and.spv",
    "shaders/synthesized/cs_icmp_and.spv",
    "shaders/synthesized/cs_wmask.spv",
    "shaders/synthesized/cs_atom1_return.spv",
    "shaders/synthesized/cs_branch.spv",
    "shaders/synthesized/cs_ld_attr.spv",
    "shaders/synthesized/cs_ld_attr_imm.spv",
    "shaders/synthesized/cs_ld_pka.spv",
    "shaders/synthesized/cs_ld_var.spv",
    "shaders/synthesized/cs_ld_var_flat.spv",
    "shaders/synthesized/cs_mov.spv",
    "shaders/synthesized/cs_tex_gradient.spv",
    "shaders/synthesized/cs_tex_single.spv",
    "shaders/synthesized/cs_icmp_multi.spv",
)


@dataclass
class AuditEntry:
    corpus: str
    path: str
    shader: str
    report: Optional[WaterfallReport] = None
    error: Optional[str] = None

    @property
    def is_exact(self) -> bool:
        return self.report is not None and self.report.is_exact

    @property
    def lir_exact(self) -> bool:
        if self.report is None:
            return False
        return all(c.matched for c in self.report.comparisons if c.layer == "LIR")

    @property
    def lir2llvm_exact(self) -> bool:
        if self.report is None:
            return False
        return all(c.matched for c in self.report.comparisons if c.layer in ("LIR", "LLVM-IR"))


@dataclass
class AuditResult:
    mode: str
    elapsed_sec: float
    entries: list[AuditEntry] = field(default_factory=list)


def collect_shaders(mode: str, corpora: Optional[list[str]] = None) -> list[tuple[str, str]]:
    """Return `(corpus_name, spirv_path)` pairs for `golden` or `full` audit mode."""
    if mode == "golden":
        out: list[tuple[str, str]] = []
        for p in GOLDEN_SHADERS:
            if os.path.isfile(p):
                corpus = os.path.basename(os.path.dirname(p)) + "/"
                out.append((corpus, p))
        return out

    selected = corpora or ["probes", "synthesized"]
    out = []
    for c in selected:
        cdir = os.path.join("shaders", c)
        if not os.path.isdir(cdir):
            continue
        for p in sorted(glob.glob(os.path.join(cdir, "*.spv"))):
            out.append((f"{c}/", p))
    return out


def run_audit(
    mode: str = "golden",
    *,
    corpora: Optional[list[str]] = None,
    max_workers: int = 2,
    timeout: int = 20,
    oracle_bin: str = DEFAULT_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
) -> AuditResult:
    """Execute waterfall comparisons across the selected shader corpus."""
    pairs = collect_shaders(mode, corpora)
    t0 = time.time()

    def _run_one(item: tuple[str, str]) -> AuditEntry:
        corpus, path = item
        shader = os.path.basename(path)
        try:
            rep = compare_waterfall(
                path,
                include_mir=False,
                timeout=timeout,
                oracle_bin=oracle_bin,
                ddk_so=ddk_so,
                libcpp_so=libcpp_so,
            )
            return AuditEntry(corpus=corpus, path=path, shader=shader, report=rep)
        except Exception as exc:
            return AuditEntry(corpus=corpus, path=path, shader=shader, error=str(exc)[:180])

    workers = max(1, min(max_workers, 2))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        entries = list(ex.map(_run_one, pairs))

    return AuditResult(mode=mode, elapsed_sec=round(time.time() - t0, 2), entries=entries)


def render_audit_markdown(result: AuditResult, *, max_diff_lines: int = 45) -> str:
    """Render a Markdown dashboard + remaining non-equivalent waterfall outputs."""
    lines: list[str] = []
    lines.append(f"# Mali r54p3 Waterfall Audit Report (`mode={result.mode}`)")
    lines.append("")
    lines.append(
        f"**Shaders Audited:** {len(result.entries)} | "
        f"**Elapsed:** {result.elapsed_sec:.2f}s"
    )
    lines.append("")

    # 1. Corpus-level dashboard
    lines.append("## 1. Corpus Summary Dashboard")
    lines.append("")
    lines.append("| Corpus | Total | Runnable | LIR Exact | LIR2LLVM Exact | Full NewPM Exact | Remaining Diffs | Errors |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    by_corpus: dict[str, list[AuditEntry]] = defaultdict(list)
    for e in result.entries:
        by_corpus[e.corpus].append(e)

    tot_all = tot_run = tot_lir = tot_l2l = tot_full = tot_diff = tot_err = 0
    for corpus in sorted(by_corpus.keys()):
        items = by_corpus[corpus]
        n_tot = len(items)
        n_err = sum(1 for e in items if e.error is not None)
        n_run = n_tot - n_err
        n_lir = sum(1 for e in items if e.lir_exact)
        n_l2l = sum(1 for e in items if e.lir2llvm_exact)
        n_full = sum(1 for e in items if e.is_exact)
        n_diff = n_run - n_full
        denom = max(n_run, 1)
        lines.append(
            f"| `{corpus}` | {n_tot} | {n_run} | "
            f"{n_lir}/{n_run} ({100.0 * n_lir / denom:.1f}%) | "
            f"{n_l2l}/{n_run} ({100.0 * n_l2l / denom:.1f}%) | "
            f"{n_full}/{n_run} ({100.0 * n_full / denom:.1f}%) | "
            f"{n_diff} | {n_err} |"
        )
        tot_all += n_tot
        tot_run += n_run
        tot_lir += n_lir
        tot_l2l += n_l2l
        tot_full += n_full
        tot_diff += n_diff
        tot_err += n_err

    denom_all = max(tot_run, 1)
    lines.append(
        f"| **Total** | **{tot_all}** | **{tot_run}** | "
        f"**{tot_lir}/{tot_run} ({100.0 * tot_lir / denom_all:.1f}%)** | "
        f"**{tot_l2l}/{tot_run} ({100.0 * tot_l2l / denom_all:.1f}%)** | "
        f"**{tot_full}/{tot_run} ({100.0 * tot_full / denom_all:.1f}%)** | "
        f"**{tot_diff}** | **{tot_err}** |"
    )
    lines.append("")

    # 2. Per-layer & per-pass/subpass progress table
    pass_order: list[tuple[str, str, int]] = []
    pass_seen: set[tuple[str, str, int]] = set()
    pass_match: Counter[tuple[str, str, int]] = Counter()
    pass_total: Counter[tuple[str, str, int]] = Counter()
    first_div_cnt: Counter[tuple[str, str, int]] = Counter()

    for e in result.entries:
        if e.report is None:
            continue
        for c in e.report.comparisons:
            key = (c.layer, c.pass_name, c.occurrence)
            if key not in pass_seen:
                pass_seen.add(key)
                pass_order.append(key)
            pass_total[key] += 1
            if c.matched:
                pass_match[key] += 1
        if e.report.first_divergence is not None:
            fd = e.report.first_divergence
            first_div_cnt[(fd.layer, fd.pass_name, fd.occurrence)] += 1

    lines.append("## 2. Layer & Pass / Subpass Progress")
    lines.append("")
    lines.append("| Layer | Pass (occ) | Matched / Total | Parity | First-Divergence Count |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    for key in pass_order:
        layer, pname, occ = key
        m = pass_match[key]
        t = pass_total[key]
        fd_n = first_div_cnt[key]
        pct = 100.0 * m / max(t, 1)
        lines.append(f"| `{layer}` | `{pname}` (occ={occ}) | {m}/{t} | {pct:.1f}% | {fd_n} |")
    lines.append("")

    # 3. Remaining non-equivalent waterfall outputs (omitting equivalent shaders)
    remaining = [e for e in result.entries if not e.is_exact]
    lines.append(f"## 3. Remaining Non-Equivalent Shaders ({len(remaining)} omitted-exact excluded)")
    lines.append("")
    if not remaining:
        lines.append("All audited shaders are 100% bit-equivalent across every pass.")
        lines.append("")
        return "\n".join(lines)

    for e in remaining:
        if e.error is not None:
            lines.append(f"### `{e.corpus}{e.shader}` — ERROR")
            lines.append("")
            lines.append("```text")
            lines.append(e.error)
            lines.append("```")
            lines.append("")
            continue
        assert e.report is not None
        fd_lbl = e.report.first_divergence.stage_label if e.report.first_divergence else "NONE"
        lines.append(f"### `{e.corpus}{e.shader}` — First Divergence: `{fd_lbl}`")
        lines.append("")
        wf_txt = format_waterfall_report(e.report)
        wf_lines = wf_txt.splitlines()
        if len(wf_lines) > max_diff_lines + 55:
            wf_lines = wf_lines[: max_diff_lines + 55] + [
                f"... ({len(wf_lines) - (max_diff_lines + 55)} more diff lines truncated)"
            ]
        lines.append("```text")
        lines.extend(wf_lines)
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run waterfall audit over shaders and emit a Markdown dashboard + remaining diffs."
    )
    parser.add_argument("--mode", choices=["golden", "full"], default="golden", help="Audit mode (default: golden)")
    parser.add_argument(
        "--corpora",
        default=None,
        help="Comma-separated corpora under shaders/ for full mode (default: probes,synthesized)",
    )
    parser.add_argument("--out", "-o", default=None, help="Output Markdown path (prints to stdout if omitted)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker count (1-2)")
    parser.add_argument("--max-diff-lines", type=int, default=45, help="Max diff lines per diverging shader")
    args = parser.parse_args(argv)

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()] if args.corpora else None
    res = run_audit(mode=args.mode, corpora=corpora, max_workers=args.workers)
    md = render_audit_markdown(res, max_diff_lines=args.max_diff_lines)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Wrote audit report ({args.mode}, {len(res.entries)} shaders, {res.elapsed_sec:.1f}s) to {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
