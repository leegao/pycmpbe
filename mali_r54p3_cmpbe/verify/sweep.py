"""Full-corpus LIR & LLVM-IR metric dashboard sweep (probes, synthesized, sweep-200)."""
from __future__ import annotations

import json
import os
import re
import statistics
from dataclasses import dataclass, asdict
from typing import Optional

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer, normalize_llvm_body
from mali_r54p3_cmpbe.schedules import run_full_lir_pipeline


def levenshtein_seq(a: list[str], b: list[str]) -> int:
    """Fast edit distance: exact Levenshtein for <=100k cells, SequenceMatcher opcodes for huge shaders."""
    import difflib
    if a == b:
        return 0
    # Trim common prefix & suffix
    lo = 0
    na, nb = len(a), len(b)
    while lo < na and lo < nb and a[lo] == b[lo]:
        lo += 1
    hi_a, hi_b = na, nb
    while hi_a > lo and hi_b > lo and a[hi_a - 1] == b[hi_b - 1]:
        hi_a -= 1
        hi_b -= 1
    a_sub, b_sub = a[lo:hi_a], b[lo:hi_b]
    if not a_sub:
        return len(b_sub)
    if not b_sub:
        return len(a_sub)
    if len(a_sub) * len(b_sub) > 100_000:
        sm = difflib.SequenceMatcher(None, a_sub, b_sub, autojunk=False)
        return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    if len(a_sub) < len(b_sub):
        a_sub, b_sub = b_sub, a_sub
    prev = list(range(len(b_sub) + 1))
    for i, ca in enumerate(a_sub, 1):
        curr = [i]
        for j, cb in enumerate(b_sub, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _norm_lir_lines(dump_txt: str) -> list[str]:
    return [l.strip() for l in dump_txt.splitlines() if l.strip()]


def _sim_pct(ed: int, la: int, lb: int) -> float:
    denom = max(la, lb, 1)
    return max(0.0, 100.0 * (1.0 - ed / denom))


@dataclass
class CorpusMetrics:
    corpus: str
    layer: str
    total_files: int
    runnable: int
    skipped: int
    exact: int
    exact_pct: float
    exact_count: int
    bb_match: int
    bb_match_pct: float
    ed_mean: float
    ed_p50: float
    sim_mean: float
    sim_p50: float
    errors: int


def _summarize(
    corpus: str,
    layer: str,
    total_files: int,
    runnable: int,
    exact: int,
    exact_count: int,
    bb_match: int,
    eds: list[int],
    sims: list[float],
    errors: int,
) -> CorpusMetrics:
    r = max(runnable, 1)
    return CorpusMetrics(
        corpus=corpus,
        layer=layer,
        total_files=total_files,
        runnable=runnable,
        skipped=total_files - runnable,
        exact=exact,
        exact_pct=round(100.0 * exact / r, 1),
        exact_count=exact_count,
        bb_match=bb_match,
        bb_match_pct=round(100.0 * bb_match / r, 1),
        ed_mean=round(statistics.mean(eds), 2) if eds else 0.0,
        ed_p50=round(statistics.median(eds), 1) if eds else 0.0,
        sim_mean=round(statistics.mean(sims), 1) if sims else 0.0,
        sim_p50=round(statistics.median(sims), 1) if sims else 0.0,
        errors=errors,
    )


def evaluate_corpus(
    corpus_name: str,
    total_files: int,
    lir_cache: dict,
    ll_cache: Optional[dict[str, str]] = None,
) -> list[CorpusMetrics]:
    """Compute LIR, End-to-End LLVM-IR, and Isolated lir2llvm metrics for a cached corpus."""
    runnable = len(lir_cache)
    lir_exact = lir_cnt = lir_bb = lir_err = 0
    lir_eds: list[int] = []
    lir_sims: list[float] = []

    e2e_exact = e2e_cnt = e2e_err = 0
    e2e_eds: list[int] = []
    e2e_sims: list[float] = []

    iso_exact = iso_cnt = iso_err = 0
    iso_eds: list[int] = []
    iso_sims: list[float] = []

    for name, rec in sorted(lir_cache.items()):
        stage = rec["stage"]
        cfg = CompilerConfig(language="spirv", stage=stage)
        lds = rec["legalize_dumps"]
        ref_vec = rec["vec_dump"].strip()

        # 1. Python LIR (#01 -> #45)
        try:
            mod = parse_oracle_lir_dump(lds[0], name="fn_0" if len(lds) > 1 else "__start")
            for idx, extra in enumerate(lds[1:], 1):
                mod.functions.append(
                    parse_oracle_lir_dump(extra, name="__start" if idx == len(lds) - 1 else f"fn_{idx}").functions[0]
                )
            run_full_lir_pipeline(mod, cfg)
            py_vec = mod.entry.canonical_dump().strip()
            py_bbs = len(mod.entry.blocks)
            ref_bbs = len(re.findall(r"(?m)^\s*bb\.\d+\s+\(id=", ref_vec))
            py_nodes = sum(len(b.nodes) for b in mod.entry.blocks)
            ref_nodes = sum(1 for l in ref_vec.splitlines() if l.strip().startswith("%"))
            if py_bbs == ref_bbs:
                lir_bb += 1
            if py_vec == ref_vec:
                lir_exact += 1
            elif py_bbs == ref_bbs and py_nodes == ref_nodes:
                lir_cnt += 1
            a_l, b_l = _norm_lir_lines(py_vec), _norm_lir_lines(ref_vec)
            ed = levenshtein_seq(a_l, b_l)
            lir_eds.append(ed)
            lir_sims.append(_sim_pct(ed, len(a_l), len(b_l)))
        except Exception:
            lir_err += 1
            mod = None

        # 2. LLVM-IR (End-to-End Python LIR->LLVM & Isolated Oracle LIR->LLVM)
        ref_ll_raw = ll_cache.get(name) if ll_cache else rec.get("llvm_ir")
        if ref_ll_raw:
            ref_body = normalize_llvm_body(ref_ll_raw)
            if mod is not None:
                try:
                    py_body = normalize_llvm_body(Lir2LlvmLowerer(mod, cfg).lower().ir_text)
                    if py_body == ref_body:
                        e2e_exact += 1
                    elif len(py_body) == len(ref_body):
                        e2e_cnt += 1
                    ed = levenshtein_seq(py_body, ref_body)
                    e2e_eds.append(ed)
                    e2e_sims.append(_sim_pct(ed, len(py_body), len(ref_body)))
                except Exception:
                    e2e_err += 1

            try:
                omod = parse_oracle_lir_dump(ref_vec, name="__start")
                iso_body = normalize_llvm_body(Lir2LlvmLowerer(omod, cfg).lower().ir_text)
                if iso_body == ref_body:
                    iso_exact += 1
                elif len(iso_body) == len(ref_body):
                    iso_cnt += 1
                ed = levenshtein_seq(iso_body, ref_body)
                iso_eds.append(ed)
                iso_sims.append(_sim_pct(ed, len(iso_body), len(ref_body)))
            except Exception:
                iso_err += 1

    out = [
        _summarize(corpus_name, "LIR (#01->#45)", total_files, runnable,
                   lir_exact, lir_cnt, lir_bb, lir_eds, lir_sims, lir_err)
    ]
    if e2e_eds or iso_eds:
        out.append(_summarize(corpus_name, "LLVM (E2E Py-LIR->LLVM)", total_files, runnable,
                              e2e_exact, e2e_cnt, 0, e2e_eds, e2e_sims, e2e_err))
        out.append(_summarize(corpus_name, "LLVM (Iso Oracle-LIR->LLVM)", total_files, runnable,
                              iso_exact, iso_cnt, 0, iso_eds, iso_sims, iso_err))
    return out


def run_dashboard(cache_dir: str, probes_fixture: Optional[str] = None) -> list[CorpusMetrics]:
    results: list[CorpusMetrics] = []
    if probes_fixture and os.path.exists(probes_fixture):
        with open(probes_fixture) as f:
            psnap = json.load(f)
        results.extend(evaluate_corpus("probes/", 14, psnap))

    for cname, total in [("synthesized/", 129), ("sweep-200/", 200)]:
        slug = cname.strip("/")
        lir_p = os.path.join(cache_dir, f"{slug}_cache.json")
        ll_p = os.path.join(cache_dir, f"{slug}_lir2llvm_cache.json")
        if os.path.exists(lir_p):
            with open(lir_p) as f:
                lc = json.load(f)
            llc = None
            if os.path.exists(ll_p):
                with open(ll_p) as f:
                    llc = json.load(f)
            results.extend(evaluate_corpus(cname, total, lc, llc))

    print("=== MALI R54P3 PYTHON ENGINE: FULL LIR & LLVM-IR METRIC DASHBOARD ===")
    hdr = f"{'Corpus':13s} | {'Layer':26s} | {'Run/Tot':7s} | {'Exact':13s} | {'BB-Match':11s} | {'ED Mean':7s} | {'ED p50':6s} | {'Sim Mean':8s} | {'Sim p50':7s}"
    print(hdr)
    print("-" * len(hdr))
    for m in results:
        ex_s = f"{m.exact:3d} ({m.exact_pct:5.1f}%)"
        bb_s = f"{m.bb_match:3d} ({m.bb_match_pct:5.1f}%)" if "LIR" in m.layer else "    N/A    "
        print(f"{m.corpus:13s} | {m.layer:26s} | {m.runnable:3d}/{m.total_files:<3d} | {ex_s:13s} | {bb_s:11s} | {m.ed_mean:7.2f} | {m.ed_p50:6.1f} | {m.sim_mean:7.1f}% | {m.sim_p50:6.1f}%")
    return results


if __name__ == "__main__":
    default_cache = "corpus_cache"
    default_fix = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "tests", "fixtures", "probes_snapshot.json")
    metrics = run_dashboard(default_cache, default_fix)
    os.makedirs(default_cache, exist_ok=True)
    with open(os.path.join(default_cache, "sweep_dashboard.json"), "w") as f:
        json.dump([asdict(m) for m in metrics], f, indent=2)
