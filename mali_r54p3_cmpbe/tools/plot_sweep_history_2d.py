"""Plot a stacked 2D chart of sweep-1000 historical pass-progression from a results branch.

Loads all `*_sweep_1000_shard_<shard>_*.md` reports for one or more shards from a
git branch (default: `origin/sweep-1000-history`), combines their counts per commit,
maps every `(pass_name, occ)` onto HEAD's canonical pass order, and renders a stacked
2D chart:

  - x-axis: commit # (from 0 onwards)
  - y-axis: # of shaders whose final correct pass is at that pass at that commit
            (or % share with --normalize)

Supports both stacked bar (`--mode bar`, default) and stacked area (`--mode area`).

Usage:
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_history_2d --shards 0 --out sweep0_2d_bar.png
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_history_2d --shards 0,4,9 --mode area --out sweep_2d_area.png
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_history_2d --shards 0,4,9 --mode area --normalize --show
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from typing import Optional, Sequence

import matplotlib
import numpy as np

from mali_r54p3_cmpbe.tools.gap_finder import build_canonical_pass_order
from mali_r54p3_cmpbe.tools.plot_sweep_history_3d import (
    format_shards_label,
    load_shards_history,
    parse_shards,
    resolve_branch_ref,
)
from mali_r54p3_cmpbe.tools.plot_sweep_progress import (
    DEFAULT_CMAP_NAME,
    pass_palette,
)


def _build_pass_labels(
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
) -> dict[int, str]:
    """Map canonical pass index -> concise human-readable label (exact_match at `max_pass + 1`)."""
    by_idx: dict[int, str] = {}
    for (pname, occ), (pidx, _stage) in canon_order.items():
        if pidx in by_idx:
            continue
        suffix = f" ({occ})" if occ > 1 else ""
        by_idx[pidx] = f"#{pidx:3d}  {pname}{suffix}"
    by_idx[max_pass + 1] = "exact_match"
    return by_idx


def _compute_bar_width(x_vals: np.ndarray) -> float:
    if len(x_vals) < 2:
        return 0.8
    diffs = np.diff(np.sort(x_vals))
    pos_diffs = diffs[diffs > 0]
    min_gap = float(np.min(pos_diffs)) if len(pos_diffs) else 1.0
    if len(x_vals) >= 80:
        return min_gap * 1.0
    return min_gap * 0.82


def _spread_y_positions(mids: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    """Spread vertical label anchors apart so adjacent tally labels never overlap."""
    if not mids:
        return []
    pos = list(mids)
    # Forward pass: push overlapping labels upward.
    if pos[0] < lo:
        pos[0] = lo
    for i in range(1, len(pos)):
        if pos[i] < pos[i - 1] + min_gap:
            pos[i] = pos[i - 1] + min_gap
    # Backward pass: if we overflowed the top, pull back down cleanly.
    if pos[-1] > hi:
        pos[-1] = hi
        for i in range(len(pos) - 2, -1, -1):
            if pos[i] > pos[i + 1] - min_gap:
                pos[i] = pos[i + 1] - min_gap
    # If the stack is denser than (hi - lo), anchor at lo upward.
    if pos[0] < lo:
        shift = lo - pos[0]
        pos = [p + shift for p in pos]
    return pos


def plot_2d_stacked_history(
    commit_nums: list[int],
    hist_counts: list[Counter[int]],
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
    *,
    shards: Sequence[int],
    out_path: Optional[str],
    show: bool,
    mode: str = "bar",
    normalize: bool = False,
    cmap_name: str = DEFAULT_CMAP_NAME,
    max_legend: int = 24,
    start_at_zero: bool = True,
    show_final_tally: bool = True,
) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    exact_idx = max_pass + 1
    n_commits = len(commit_nums)
    x_vals = np.array(commit_nums, dtype=float)

    active_passes = sorted(
        {
            pass_idx
            for counts in hist_counts
            for pass_idx, cnt in counts.items()
            if cnt > 0 and 0 <= pass_idx <= exact_idx
        }
    )
    if not active_passes:
        raise RuntimeError("No active passes found in history data.")

    pass_to_row = {pidx: row for row, pidx in enumerate(active_passes)}
    Y = np.zeros((len(active_passes), n_commits), dtype=float)
    for ci, counts in enumerate(hist_counts):
        for pass_idx, cnt in counts.items():
            row = pass_to_row.get(pass_idx)
            if row is not None:
                Y[row, ci] = cnt

    totals = Y.sum(axis=0)
    if normalize:
        safe_totals = np.where(totals > 0, totals, 1.0)
        Y_plot = (Y / safe_totals) * 100.0
    else:
        Y_plot = Y

    n_passes = len(active_passes)
    colors = pass_palette(active_passes, exact_idx, cmap_name=cmap_name)

    pass_labels = _build_pass_labels(canon_order, max_pass)

    fig, ax = plt.subplots(figsize=(16, 8.5), dpi=140)

    if mode == "bar":
        width = _compute_bar_width(x_vals)
        bottom = np.zeros(n_commits, dtype=float)
        edge_lw = 0.0 if n_commits >= 80 else 0.2
        edge_col = (1.0, 1.0, 1.0, 0.25) if edge_lw > 0 else "none"
        for row in range(n_passes):
            vals = Y_plot[row]
            if np.any(vals > 0):
                ax.bar(
                    x_vals,
                    vals,
                    bottom=bottom,
                    width=width,
                    color=colors[row],
                    edgecolor=edge_col,
                    linewidth=edge_lw,
                    align="center",
                )
            bottom += vals
    elif mode == "area":
        ax.stackplot(
            x_vals,
            Y_plot,
            colors=colors,
            alpha=0.95,
            linewidth=0.25,
            edgecolor=(1.0, 1.0, 1.0, 0.2),
        )
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'bar' or 'area')")

    # Pick legend entries (always ordered top-to-bottom matching stack order).
    if max_legend <= 0 or n_passes <= max_legend:
        legend_rows = list(range(n_passes - 1, -1, -1))
        legend_title = f"First-Divergence Pass ({n_passes} active)"
    else:
        row_scores = Y.sum(axis=1)
        top_rows = set(np.argsort(row_scores)[-(max_legend - 1) :].tolist())
        # Always include exact_match if present.
        if exact_idx in pass_to_row:
            top_rows.add(pass_to_row[exact_idx])
        # If exact wasn't present, keep the top `max_legend` rows.
        if len(top_rows) < max_legend:
            top_rows = set(np.argsort(row_scores)[-max_legend:].tolist())
        legend_rows = sorted(top_rows, reverse=True)
        legend_title = f"First-Divergence Pass (top {len(legend_rows)} of {n_passes})"

    handles = [
        Patch(
            facecolor=colors[r],
            edgecolor=(0.2, 0.2, 0.2, 0.4),
            linewidth=0.4,
            label=pass_labels.get(active_passes[r], f"#{active_passes[r]:3d}"),
        )
        for r in legend_rows
    ]
    x_left = 0.0 if start_at_zero else float(x_vals[0])
    pad = max(1.0, (float(x_vals[-1]) - x_left) * 0.01)
    if mode == "bar":
        x_right = float(x_vals[-1]) + _compute_bar_width(x_vals) * 0.5
        if start_at_zero:
            x_left = -0.5 if x_vals[0] == 0 else 0.0
    else:
        x_right = float(x_vals[-1])

    ax.set_xlim(x_left, x_right)
    if normalize:
        y_top = 100.0
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("Share of Shaders (%)", labelpad=8)
    else:
        y_top = float(max(totals.max(), 1.0)) * 1.03
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("# of Shaders", labelpad=8)

    if show_final_tally:
        # Compute vertical midpoints for every nonzero pass at the most recent commit.
        tally_entries: list[tuple[int, float, float, float, str]] = []
        cum = 0.0
        for row in range(n_passes):
            raw_val = float(Y[row, -1])
            plot_val = float(Y_plot[row, -1])
            if plot_val > 0.0:
                y_mid = cum + plot_val * 0.5
                tally_entries.append((row, raw_val, plot_val, y_mid, pass_labels.get(active_passes[row], f"#{active_passes[row]:3d}")))
            cum += plot_val

        min_gap = y_top * 0.032
        y_anchors = _spread_y_positions(
            [e[3] for e in tally_entries],
            min_gap=min_gap,
            lo=min_gap * 0.6,
            hi=y_top * 0.96,
        )
        for (row, raw_val, plot_val, y_mid, lbl), y_lbl in zip(tally_entries, y_anchors):
            count_str = f"{plot_val:4.1f}%" if normalize else f"{int(round(raw_val)):3d}"
            ax.annotate(
                f"{count_str}  {lbl}",
                xy=(float(x_vals[-1]) + (_compute_bar_width(x_vals) * 0.5 if mode == "bar" else 0.0), y_mid),
                xycoords="data",
                xytext=(1.02, y_lbl),
                textcoords=("axes fraction", "data"),
                va="center",
                ha="left",
                fontsize=7.3,
                fontfamily="monospace",
                color="black",
                arrowprops=dict(
                    arrowstyle="-",
                    color=colors[row],
                    linewidth=1.1,
                    alpha=0.85,
                    shrinkA=2,
                    shrinkB=0,
                ),
                annotation_clip=False,
            )
        final_total = int(round(float(totals[-1])))
        ax.text(
            1.02,
            1.01,
            f"Final (#{commit_nums[-1]}, n={final_total})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    ax.legend(
        handles=handles,
        title=legend_title,
        loc="upper left",
        bbox_to_anchor=(1.31 if show_final_tally else 1.01, 1.0),
        fontsize=7.5,
        title_fontsize=8.5,
        frameon=True,
    )

    ax.set_xlabel("Commit #", labelpad=8)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.set_axisbelow(True)

    kind_label = "Stacked Bar" if mode == "bar" else "Stacked Area"
    share_suffix = " (Normalized %)" if normalize else ""
    shards_label = format_shards_label(shards)
    ax.set_title(
        f"PyCMPBE Sweep-1000 {shards_label}: First-Divergence Pass {kind_label}{share_suffix} "
        f"({n_commits} Commits, #{commit_nums[0]}..#{commit_nums[-1]})",
        pad=14,
        fontsize=12,
    )

    fig.tight_layout(rect=(0.0, 0.0, 0.99 if show_final_tally else 0.84, 1.0))
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved 2D stacked {mode} chart to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--branch",
        default="sweep-1000-history",
        help="Git branch holding sweep-1000 markdown reports",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch origin/<branch> before reading reports",
    )
    parser.add_argument(
        "--shards",
        "--shard",
        dest="shards",
        default="0",
        help="Comma- or space-separated shard numbers to plot and combine (default: 0)",
    )
    parser.add_argument(
        "--out",
        default="sweep_1000_history_2d.png",
        help="Output PNG path",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive matplotlib window",
    )
    parser.add_argument(
        "--mode",
        choices=("bar", "area"),
        default="bar",
        help="2D stacked plot style: bar or area (default: bar)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize each commit to percentage share (0-100%%)",
    )
    parser.add_argument(
        "--cmap",
        default=DEFAULT_CMAP_NAME,
        help="Matplotlib colormap ordered from early to late pass (default: rbg = red -> blue -> green)",
    )
    parser.add_argument(
        "--max-legend",
        type=int,
        default=24,
        help="Maximum passes shown in the legend (0 = show all, default: 24)",
    )
    parser.add_argument(
        "--min-commit",
        type=int,
        default=None,
        help="Optional minimum commit # filter",
    )
    parser.add_argument(
        "--max-commit",
        type=int,
        default=None,
        help="Optional maximum commit # filter",
    )
    parser.add_argument(
        "--no-final-tally",
        action="store_true",
        help="Disable right-edge final-commit tally annotations",
    )
    args = parser.parse_args(argv)

    shards = parse_shards(args.shards)
    canon_order = build_canonical_pass_order()
    max_pass = max((idx for idx, _stage in canon_order.values()), default=0)

    ref = resolve_branch_ref(args.branch, fetch=args.fetch)
    commit_nums, _shas, hist_counts = load_shards_history(
        ref,
        shards,
        canon_order,
        max_pass,
        min_commit=args.min_commit,
        max_commit=args.max_commit,
    )
    shards_label = format_shards_label(shards)
    print(
        f"Loaded {len(commit_nums)} combined {shards_label.lower()} commits from {ref} "
        f"(commits #{commit_nums[0]}..#{commit_nums[-1]}, max_pass={max_pass})"
    )
    plot_2d_stacked_history(
        commit_nums,
        hist_counts,
        canon_order,
        max_pass,
        shards=shards,
        out_path=args.out,
        show=args.show,
        mode=args.mode,
        normalize=args.normalize,
        cmap_name=args.cmap,
        max_legend=args.max_legend,
        start_at_zero=(args.min_commit is None),
        show_final_tally=(not args.no_final_tally),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
