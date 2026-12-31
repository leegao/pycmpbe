"""Plot a cumulative bar chart of current sweep-1000 shader pass progression.

Reads either:
  - `--shards-dir <dir>` containing `triage_shard_*.json` files (as produced by
    `.github/workflows/ci-audit-sweep-1000.yml`), OR
  - `--report <path>` pointing to a triage/waterfall markdown report, OR
  - `--json <path>` pointing to a single `gap_finder --json-out` file.

Renders a cumulative bar chart:
  - x-axis: canonical pass (`#<idx> <pass_name>`), ending with `exact_match`
  - y-axis: cumulative # of shaders (highlighting each pass's incremental count)

Usage:
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_progress --shards-dir shards_out --out sweep_1000_progress.png
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_progress --report sweep_1000_waterfall.md --out sweep_1000_progress.png
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
import os
import re
from typing import Optional

import matplotlib
import numpy as np

from mali_r54p3_cmpbe.tools.gap_finder import build_canonical_pass_order

_HEADER_EXACT_RE = re.compile(r"\*\*Early-Exit Exact \(`all`\):\*\*\s*(\d+)/(\d+)")
_TOPO_ROW_RE = re.compile(
    r"^\|\s*(?:\d+|\?)\s*\|\s*`[^`]+`\s*\|\s*`([^`]+)`\s*\(occ=(\d+)\)\s*\|\s*(\d+)\s*\|"
)
_TOTALS_ROW_RE = re.compile(
    r"^\|\s*`([^`]+)`\s*\(occ=(\d+)\)\s*\|\s*(\d+)\s*\|"
)


def _load_from_json_files(paths: list[str]) -> tuple[Counter[tuple[str, int]], int, int]:
    """Return `(pass_diffs, exact_count, error_count)` from gap_finder JSON reports."""
    pass_diffs: Counter[tuple[str, int]] = Counter()
    exact_count = 0
    error_count = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for r in rep.get("results", []):
            if r.get("error"):
                error_count += 1
            elif r.get("exact"):
                exact_count += 1
            else:
                pname = r.get("first_pass") or "unknown"
                occ = int(r.get("first_occ") or 0)
                pass_diffs[(pname, occ)] += 1
    return pass_diffs, exact_count, error_count


def _load_from_markdown(text: str) -> tuple[Counter[tuple[str, int]], int]:
    """Return `(pass_diffs, exact_count)` from a triage/waterfall markdown report."""
    exact_count = 0
    m = _HEADER_EXACT_RE.search(text)
    if m:
        exact_count = int(m.group(1))

    section: Optional[str] = None
    topo_rows: list[tuple[str, int, int]] = []
    totals_rows: list[tuple[str, int, int]] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if "Topological Order" in line:
                section = "topo"
            elif "Per-Pass First-Divergence Totals" in line:
                section = "totals"
            else:
                section = None
            continue
        if section == "topo":
            rm = _TOPO_ROW_RE.match(line)
            if rm:
                topo_rows.append((rm.group(1), int(rm.group(2)), int(rm.group(3))))
        elif section == "totals":
            rm = _TOTALS_ROW_RE.match(line)
            if rm:
                totals_rows.append((rm.group(1), int(rm.group(2)), int(rm.group(3))))

    pass_diffs: Counter[tuple[str, int]] = Counter()
    for pname, occ, cnt in (topo_rows if topo_rows else totals_rows):
        pass_diffs[(pname, occ)] += cnt
    return pass_diffs, exact_count


def _resolve_pass_index(
    pname: str,
    occ: int,
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
) -> int:
    info = canon_order.get((pname, occ))
    if info is None:
        info = canon_order.get((pname, 1))
    if info is not None:
        return info[0]
    return max_pass


DEFAULT_CMAP_NAME = "rbg"
EXACT_MATCH_COLOR = "#2e7d32"
_RBG_STOPS = [
    (0.00, "#d32f2f"),  # red (earliest divergence)
    (0.50, "#1e88e5"),  # blue (mid pipeline)
    (1.00, "#2e7d32"),  # green (latest / exact_match)
]


def resolve_colormap(cmap_name: str = DEFAULT_CMAP_NAME):
    """Return the shared red->blue->green colormap, or a named matplotlib cmap."""
    if cmap_name == DEFAULT_CMAP_NAME:
        from matplotlib.colors import LinearSegmentedColormap

        return LinearSegmentedColormap.from_list("pycmpbe_rbg", _RBG_STOPS)
    return matplotlib.colormaps[cmap_name]


def pass_palette(
    active_passes: list[int],
    exact_idx: int,
    cmap_name: str = DEFAULT_CMAP_NAME,
) -> list:
    """Assign consistent red->blue->green colors across ordered pass indices."""
    cmap = resolve_colormap(cmap_name)
    non_exact = [p for p in active_passes if p != exact_idx]
    n_non_exact = len(non_exact)
    colors = []
    ne_i = 0
    for p in active_passes:
        if p == exact_idx:
            colors.append(EXACT_MATCH_COLOR)
        else:
            if n_non_exact <= 1:
                t = 0.0
            else:
                t = 0.85 * (ne_i / (n_non_exact - 1))
            colors.append(cmap(t))
            ne_i += 1
    return colors


def plot_progress_cumulative(
    pass_diffs: Counter[tuple[str, int]],
    exact_count: int,
    error_count: int,
    canon_order: dict[tuple[str, int], tuple[int, str]],
    *,
    out_path: Optional[str],
    show: bool = False,
    title: Optional[str] = None,
    cmap_name: str = DEFAULT_CMAP_NAME,
) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    max_pass = max((idx for idx, _stage in canon_order.values()), default=0)

    entries: list[tuple[int, str, int]] = []
    for (pname, occ), cnt in pass_diffs.items():
        if cnt <= 0:
            continue
        pidx = _resolve_pass_index(pname, occ, canon_order, max_pass)
        suffix = f" ({occ})" if occ > 1 else ""
        label = f"#{pidx} {pname}{suffix}" if pidx < max_pass else f"{pname}{suffix}"
        entries.append((pidx, label, cnt))

    entries.sort(key=lambda e: (e[0], e[1]))
    entries.append((max_pass + 1, "exact_match", exact_count))

    labels = [e[1] for e in entries]
    counts = np.array([e[2] for e in entries], dtype=float)
    cum_counts = np.cumsum(counts)
    prev_cum = cum_counts - counts
    total = float(cum_counts[-1]) if len(cum_counts) else 0.0
    n_bars = len(entries)

    fig_w = max(12.0, min(22.0, 0.72 * n_bars + 4.5))
    fig, ax = plt.subplots(figsize=(fig_w, 7.5), dpi=140)
    x = np.arange(n_bars, dtype=float)

    exact_idx = max_pass + 1
    bar_colors = pass_palette([e[0] for e in entries], exact_idx, cmap_name=cmap_name)

    # Cumulative base (all earlier passes)
    ax.bar(
        x,
        prev_cum,
        width=0.72,
        color="#cfd8dc",
        edgecolor="#b0bec5",
        linewidth=0.5,
        label="Cumulative (earlier passes)",
    )
    # Incremental slice (shaders diverging at this specific pass / exact_match)
    ax.bar(
        x,
        counts,
        bottom=prev_cum,
        width=0.72,
        color=bar_colors,
        edgecolor="#263238",
        linewidth=0.6,
        label="Shaders at this pass",
    )

    # Annotate each bar with its incremental count (and cumulative total on top).
    y_pad = max(total * 0.014, 0.8)
    for i in range(n_bars):
        inc = int(round(counts[i]))
        cum = int(round(cum_counts[i]))
        pct = (100.0 * cum / total) if total > 0 else 0.0
        if i == n_bars - 1:
            exact_bar_pct = (100.0 * inc / total) if total > 0 else 0.0
            txt = f"{inc}\n({exact_bar_pct:.1f}%)"
        else:
            txt = f"+{inc}\n({cum})"
        ax.text(
            x[i],
            cum_counts[i] + y_pad,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.5 if n_bars <= 20 else 6.5,
            fontweight="bold" if i == n_bars - 1 else "normal",
            color="#1b5e20" if i == n_bars - 1 else "#263238",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.0)
    ax.set_ylabel("Cumulative # of Shaders", labelpad=8)
    ax.set_xlabel("First-Divergence Pass (#) / exact_match", labelpad=8)
    ax.set_ylim(0.0, max(total * 1.16, 1.0))
    ax.set_xlim(-0.6, n_bars - 0.4)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.set_axisbelow(True)

    exact_pct = (100.0 * exact_count / total) if total > 0 else 0.0
    err_suffix = f", errors={error_count}" if error_count > 0 else ""
    ax.set_title(
        title
        or f"PyCMPBE Sweep-1000 Progress: {exact_count}/{int(round(total))} Exact ({exact_pct:.1f}%){err_suffix}",
        pad=14,
        fontsize=12.5,
    )

    legend_handles = [
        Patch(facecolor="#cfd8dc", edgecolor="#b0bec5", label="Cumulative (prior passes)"),
        Patch(facecolor="#1e88e5", edgecolor="#263238", label="First-divergence count at pass"),
        Patch(facecolor="#2e7d32", edgecolor="#263238", label="exact_match"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved cumulative progress chart to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--shards-dir", help="Directory containing triage_shard_*.json files")
    src.add_argument("--json", dest="json_path", help="Single gap_finder JSON report path")
    src.add_argument("--report", help="Triage/waterfall markdown report path")
    parser.add_argument("--out", default="sweep_1000_progress.png", help="Output PNG path")
    parser.add_argument("--show", action="store_true", help="Open interactive matplotlib window")
    parser.add_argument("--title", default=None, help="Optional chart title override")
    parser.add_argument(
        "--cmap",
        default=DEFAULT_CMAP_NAME,
        help="Matplotlib colormap name (default: rbg = red -> blue -> green)",
    )
    args = parser.parse_args(argv)

    error_count = 0
    if args.shards_dir:
        paths = sorted(glob.glob(os.path.join(args.shards_dir, "triage_shard_*.json")))
        if not paths:
            raise RuntimeError(f"No triage_shard_*.json files found in {args.shards_dir!r}")
        pass_diffs, exact_count, error_count = _load_from_json_files(paths)
    elif args.json_path:
        pass_diffs, exact_count, error_count = _load_from_json_files([args.json_path])
    else:
        with open(args.report, "r", encoding="utf-8") as f:
            text = f.read()
        pass_diffs, exact_count = _load_from_markdown(text)

    canon_order = build_canonical_pass_order()
    plot_progress_cumulative(
        pass_diffs,
        exact_count,
        error_count,
        canon_order,
        out_path=args.out,
        show=args.show,
        title=args.title,
        cmap_name=args.cmap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
