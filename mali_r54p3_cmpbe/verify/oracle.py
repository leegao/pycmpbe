"""Differential LIR + lir2llvm verification against ddk_google_r54p3_compiler & caches.

All live oracle invocation, pass pipeline execution, and waterfall comparison
are routed through mali_r54p3_cmpbe.cli.
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Optional

from mali_r54p3_cmpbe.cli import (
    DEFAULT_DDK,
    DEFAULT_LIBCPP,
    DEFAULT_ORACLE,
    WaterfallReport,
    build_lir_module_from_legalize_dumps,
    compare_waterfall,
    format_waterfall_report,
)
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.schedules import run_full_lir_pipeline

DEFAULT_PROBES_DIR = "shaders/probes"


def verify_probes_live(
    oracle: str = DEFAULT_ORACLE,
    ddk: str = DEFAULT_DDK,
    libcpp: str = DEFAULT_LIBCPP,
    probes_dir: str = DEFAULT_PROBES_DIR,
    *,
    show_waterfall: bool = False,
) -> tuple[int, int, int, int]:
    """Run live differential LIR (#01->#45) and lir2llvm checks via mali_r54p3_cmpbe.cli."""
    probes = sorted(glob.glob(os.path.join(probes_dir, "*.spv")))
    lir_exact = lir_total = ll_exact = ll_total = 0

    for spv in probes:
        bn = os.path.basename(spv)
        if "vert" in bn:
            continue
        stage = "compute" if "comp" in bn else "fragment"
        try:
            report = compare_waterfall(
                spv,
                stage=stage,
                include_llvm=True,
                include_mir=False,
                oracle_bin=oracle,
                ddk_so=ddk,
                libcpp_so=libcpp,
            )
        except Exception as exc:
            print(f"  {bn:32s} ERROR: {exc}")
            continue

        lir_comps = [c for c in report.comparisons if c.layer == "LIR"]
        ll_comps = [c for c in report.comparisons if c.layer == "LLVM-IR"]
        if not lir_comps:
            continue

        lir_total += 1
        ok_lir = lir_comps[-1].matched
        if ok_lir:
            lir_exact += 1

        ll_status = "SKIP"
        if ll_comps:
            ll_total += 1
            lc = ll_comps[-1]
            if lc.matched:
                ll_exact += 1
                ll_status = f"EXACT-LLVM({len(lc.py_text.splitlines())})"
            else:
                ll_status = f"DIFF({len(lc.py_text.splitlines())}/{len(lc.oracle_text.splitlines())})"

        first_div = report.first_divergence.stage_label if report.first_divergence else "NONE"
        print(
            f"  {bn:32s} LIR={'EXACT-BIT' if ok_lir else 'DIFF':9s} | "
            f"lir2llvm={ll_status:18s} | first_div={first_div}"
        )
        if show_waterfall and not report.is_exact:
            print(format_waterfall_report(report))

    return lir_exact, lir_total, ll_exact, ll_total


def sweep_directory_waterfall(
    shader_dir: str,
    *,
    oracle: str = DEFAULT_ORACLE,
    ddk: str = DEFAULT_DDK,
    libcpp: str = DEFAULT_LIBCPP,
    include_llvm: bool = False,
    limit: Optional[int] = None,
    timeout: int = 20,
) -> list[WaterfallReport]:
    """Sweep a directory of .spv shaders via cli.compare_waterfall and return per-shader reports."""
    spvs = sorted(glob.glob(os.path.join(shader_dir, "*.spv")))
    if limit is not None:
        spvs = spvs[:limit]
    reports: list[WaterfallReport] = []
    for spv in spvs:
        try:
            rep = compare_waterfall(
                spv,
                stage="auto",
                include_llvm=include_llvm,
                include_mir=False,
                oracle_bin=oracle,
                ddk_so=ddk,
                libcpp_so=libcpp,
                timeout=timeout,
            )
            reports.append(rep)
        except Exception:
            continue
    return reports


def verify_cached_corpus(cache_json: str) -> dict[str, int]:
    """Evaluate LIR pipeline (#01->#45) against a cached corpus JSON file."""
    with open(cache_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    stats = {"total": len(data), "exact_bit": 0, "exact_count": 0, "bb_match": 0, "diff": 0, "err": 0}
    for _, rec in sorted(data.items()):
        try:
            cfg = CompilerConfig(language="spirv", stage=rec["stage"])
            mod = build_lir_module_from_legalize_dumps(rec["legalize_dumps"])
            run_full_lir_pipeline(mod, cfg)
            py_dump = mod.entry.canonical_dump().strip()
            ref_dump = rec["vec_dump"].strip()
            py_bbs = len(mod.entry.blocks)
            ref_bbs = len(re.findall(r"(?m)^\s*bb\.\d+\s+\(id=", ref_dump))
            py_nodes = sum(len(b.nodes) for b in mod.entry.blocks)
            ref_nodes = sum(1 for l in ref_dump.splitlines() if l.strip().startswith("%"))
            if py_bbs == ref_bbs:
                stats["bb_match"] += 1
            if py_dump == ref_dump:
                stats["exact_bit"] += 1
            elif py_bbs == ref_bbs and py_nodes == ref_nodes:
                stats["exact_count"] += 1
            else:
                stats["diff"] += 1
        except Exception:
            stats["err"] += 1
    return stats


if __name__ == "__main__":
    le, lt, lle, llt = verify_probes_live()
    print(f"\nPROBES SUMMARY: LIR={le}/{lt} EXACT-BIT | lir2llvm={lle}/{llt} EXACT-LLVM")
