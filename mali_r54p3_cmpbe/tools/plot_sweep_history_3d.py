"""Plot a 3D surface of sweep-1000 historical pass-progression from a results branch.

Loads all `*_sweep_1000_shard_<shard>_*.md` reports for one or more shards from a
git branch (default: `origin/sweep-1000-history`), combines their counts per commit,
maps every `(pass_name, occ)` onto HEAD's canonical pass order, and renders a 3D chart:

  - x-axis: commit #
  - y-axis: pass # (with reference lines marking major passes)
  - z-axis: # of shaders whose final correct pass is at that pass at that commit

Usage:
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_history_3d --shards 0 --out sweep0_3d.png
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_history_3d --shards 0,4,9 --out sweep_3d.png
    python3 -m mali_r54p3_cmpbe.tools.plot_sweep_history_3d --shards 0,4,9 --show
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
import re
import subprocess
import sys
from typing import Optional, Sequence

import matplotlib
import numpy as np

from mali_r54p3_cmpbe.tools.gap_finder import build_canonical_pass_order
from mali_r54p3_cmpbe.tools.plot_sweep_progress import (
    DEFAULT_CMAP_NAME,
    pass_palette,
    resolve_colormap,
)

_FILE_RE_TMPL = r"^(\d+)_sweep_1000_shard_{shard}_([0-9a-fA-F]+)\.md$"
_HEADER_EXACT_RE = re.compile(r"\*\*Early-Exit Exact \(`all`\):\*\*\s*(\d+)/(\d+)")
_HEADER_TOTAL_RE = re.compile(r"\*\*Total:\*\*\s*(\d+)")
_HEADER_ERRORS_RE = re.compile(r"\*\*Errors:\*\*\s*(\d+)")
_TOPO_ROW_RE = re.compile(
    r"^\|\s*(?:\d+|\?)\s*\|\s*`[^`]+`\s*\|\s*`([^`]+)`\s*\(occ=(\d+)\)\s*\|\s*(\d+)\s*\|"
)
_TOTALS_ROW_RE = re.compile(
    r"^\|\s*`([^`]+)`\s*\(occ=(\d+)\)\s*\|\s*(\d+)\s*\|"
)

MAJOR_PASSES: tuple[tuple[str, int, str], ...] = (
    ("mem2reg", 1, "mem2reg"),
    ("DummyModulePass", 1, "LLVM-IR"),
    ("GVNPass", 1, "GVN"),
    ("MaliIC", 1, "MaliIC"),
    ("MaliFindBestBlock", 1, "FindBestBlock"),
    ("ValhallDAGToDAGISel", 1, "MIR/ISel"),
    ("ValhallGlobalConstProp", 1, "GlobalConstProp"),
    ("RAGreedy", 1, "RAGreedy"),
    ("VirtRegRewriter", 1, "VirtRegRewriter"),
    ("PostMachineScheduler", 1, "PostRASched"),
    ("ValhallFinalize", 1, "ValhallFinalize"),
)


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=check,
    )


def resolve_branch_ref(branch: str, *, fetch: bool = False) -> str:
    """Resolve a local or remote branch name to a readable git ref."""
    if fetch:
        _git("fetch", "--depth=1", "origin", branch, check=False)
    for candidate in (branch, f"origin/{branch}", "FETCH_HEAD"):
        r = _git("rev-parse", "--verify", f"{candidate}^{{commit}}", check=False)
        if r.returncode == 0:
            if candidate == "FETCH_HEAD" and branch not in ("FETCH_HEAD",):
                continue
            return candidate
    raise RuntimeError(
        f"Branch '{branch}' not found locally or at 'origin/{branch}'. "
        f"Try running with --fetch."
    )


def parse_report_md(
    text: str,
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
) -> tuple[Counter[int], dict[str, int]]:
    """Parse a triage markdown report into `Counter[first_divergence_pass_idx]` (exact at `max_pass + 1`)."""
    first_div: Counter[int] = Counter()
    stats = {"total": 0, "exact": 0, "errors": 0, "parsed_diffs": 0}

    m = _HEADER_TOTAL_RE.search(text)
    if m:
        stats["total"] = int(m.group(1))
    m = _HEADER_ERRORS_RE.search(text)
    if m:
        stats["errors"] = int(m.group(1))
    m = _HEADER_EXACT_RE.search(text)
    if m:
        stats["exact"] = int(m.group(1))

    # Prefer the topological table; fall back to Per-Pass First-Divergence Totals.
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

    rows = topo_rows if topo_rows else totals_rows
    for pname, occ, count in rows:
        info = canon_order.get((pname, occ))
        if info is None:
            # Fallback to occ=1 if a historical report has an extra occurrence.
            info = canon_order.get((pname, 1))
        pass_idx = info[0] if info is not None else max_pass
        first_div[pass_idx] += count
        stats["parsed_diffs"] += count

    exact_idx = max_pass + 1
    if stats["exact"] > 0:
        first_div[exact_idx] += stats["exact"]

    return first_div, stats


def load_shard_history(
    ref: str,
    shard: int,
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
    *,
    min_commit: Optional[int] = None,
    max_commit: Optional[int] = None,
) -> tuple[list[int], list[str], list[Counter[int]]]:
    """Load and parse all reports for `shard` from git ref `ref`."""
    file_re = re.compile(_FILE_RE_TMPL.format(shard=shard))
    tree = _git("ls-tree", "--name-only", ref).stdout.splitlines()

    entries: list[tuple[int, str, str]] = []
    for path in tree:
        m = file_re.match(path.strip())
        if not m:
            continue
        cnum = int(m.group(1))
        csha = m.group(2)
        if min_commit is not None and cnum < min_commit:
            continue
        if max_commit is not None and cnum > max_commit:
            continue
        entries.append((cnum, csha, path.strip()))

    entries.sort(key=lambda e: e[0])
    if not entries:
        raise RuntimeError(f"No shard-{shard} reports found on '{ref}'.")

    # Deduplicate by commit number (keep latest sorted entry if duplicates exist).
    by_num: dict[int, tuple[str, str]] = {}
    for cnum, csha, path in entries:
        by_num[cnum] = (csha, path)

    commit_nums: list[int] = []
    commit_shas: list[str] = []
    hist_counts: list[Counter[int]] = []
    for cnum in sorted(by_num):
        csha, path = by_num[cnum]
        text = _git("show", f"{ref}:{path}").stdout
        counts, stats = parse_report_md(text, canon_order, max_pass)
        if stats["total"] == 0 and stats["parsed_diffs"] == 0 and stats["exact"] == 0:
            continue
        commit_nums.append(cnum)
        commit_shas.append(csha)
        hist_counts.append(counts)

    if not commit_nums:
        raise RuntimeError(f"No parseable shard-{shard} reports found on '{ref}'.")
    return commit_nums, commit_shas, hist_counts


def parse_shards(raw: str) -> list[int]:
    """Parse a comma- or space-separated list of shard indices (0..9)."""
    tokens = [t for t in re.split(r"[\s,]+", raw.strip()) if t]
    if not tokens:
        raise ValueError("No shards specified (expected e.g. '0' or '0,4,9').")
    shards: list[int] = []
    for t in tokens:
        if not re.fullmatch(r"[0-9]", t):
            raise ValueError(f"Invalid shard {t!r} (expected integer 0..9).")
        val = int(t)
        if val not in shards:
            shards.append(val)
    return shards


def format_shards_label(shards: Sequence[int]) -> str:
    """Format shard list for plot titles."""
    if len(shards) == 1:
        return f"Shard {shards[0]}"
    return f"Shards {','.join(str(s) for s in shards)}"


def load_shards_history(
    ref: str,
    shards: Sequence[int],
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
    *,
    min_commit: Optional[int] = None,
    max_commit: Optional[int] = None,
) -> tuple[list[int], list[str], list[Counter[int]]]:
    """Load and combine reports across multiple shards from git ref `ref`."""
    if not shards:
        raise ValueError("shards must not be empty")
    if len(shards) == 1:
        return load_shard_history(
            ref,
            shards[0],
            canon_order,
            max_pass,
            min_commit=min_commit,
            max_commit=max_commit,
        )

    combined_counts: dict[int, Counter[int]] = {}
    commit_sha_by_num: dict[int, str] = {}
    loaded_shards: list[int] = []

    for shard in shards:
        try:
            cnums, cshas, hcounts = load_shard_history(
                ref,
                shard,
                canon_order,
                max_pass,
                min_commit=min_commit,
                max_commit=max_commit,
            )
        except RuntimeError as exc:
            print(f"Warning: skipping shard {shard}: {exc}", file=sys.stderr)
            continue
        loaded_shards.append(shard)
        for cnum, csha, counts in zip(cnums, cshas, hcounts):
            commit_sha_by_num.setdefault(cnum, csha)
            combined_counts.setdefault(cnum, Counter()).update(counts)

    if not loaded_shards or not combined_counts:
        shard_str = ",".join(str(s) for s in shards)
        raise RuntimeError(f"No parseable reports found for shards [{shard_str}] on '{ref}'.")

    commit_nums = sorted(combined_counts)
    commit_shas = [commit_sha_by_num[cnum] for cnum in commit_nums]
    hist_counts = [combined_counts[cnum] for cnum in commit_nums]
    return commit_nums, commit_shas, hist_counts


def plot_3d_history(
    commit_nums: list[int],
    hist_counts: list[Counter[int]],
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
    *,
    shards: Sequence[int],
    out_path: Optional[str],
    show: bool,
    elev: float,
    azim: float,
    mode: str,
    full_y_axis: bool = False,
    cmap_name: str = DEFAULT_CMAP_NAME,
) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exact_idx = max_pass + 1
    n_commits = len(commit_nums)
    x_vals = np.array(commit_nums, dtype=float)

    if full_y_axis:
        active_passes = list(range(0, exact_idx + 1))
    else:
        hit_passes = sorted(
            {
                pass_idx
                for counts in hist_counts
                for pass_idx, cnt in counts.items()
                if cnt > 0 and 0 <= pass_idx <= exact_idx
            }
        )
        active_passes = hit_passes if hit_passes else list(range(0, exact_idx + 1))

    pass_to_row = {pidx: row for row, pidx in enumerate(active_passes)}
    y_vals = np.arange(len(active_passes), dtype=float)
    Z = np.zeros((len(active_passes), n_commits), dtype=float)
    for ci, counts in enumerate(hist_counts):
        for pass_idx, cnt in counts.items():
            row = pass_to_row.get(pass_idx)
            if row is not None:
                Z[row, ci] = cnt

    X, Y = np.meshgrid(x_vals, y_vals)

    fig = plt.figure(figsize=(15, 9), dpi=140)
    ax = fig.add_subplot(111, projection="3d")

    z_max = float(max(Z.max(), 1.0))
    if mode == "bars":
        nz_y, nz_x = np.nonzero(Z)
        bx = x_vals[nz_x]
        by = y_vals[nz_y]
        dz = Z[nz_y, nz_x]
        dx = max(0.8, (x_vals[-1] - x_vals[0]) / max(n_commits * 1.4, 1.0))
        dy = 0.72
        row_colors = pass_palette(active_passes, exact_idx, cmap_name=cmap_name)
        colors = [row_colors[int(r)] for r in nz_y]
        ax.bar3d(bx - dx / 2, by - dy / 2, np.zeros_like(dz), dx, dy, dz, color=colors, shade=True, alpha=0.9)
    else:
        cmap = resolve_colormap(cmap_name)
        surf = ax.plot_surface(
            X,
            Y,
            Z,
            cmap=cmap,
            rstride=1,
            cstride=1,
            linewidth=0.15,
            edgecolor=(0.15, 0.15, 0.15, 0.25),
            antialiased=True,
            alpha=0.92,
        )
        cbar = fig.colorbar(surf, ax=ax, shrink=0.58, pad=0.08)
        cbar.set_label("Shaders diverging at pass (exact_match at top)")

    # Map major pass indices onto the (possibly compressed) y-axis.
    active_arr = np.array(active_passes, dtype=float)
    active_rows = np.arange(len(active_passes), dtype=float)
    x_min, x_max = float(x_vals[0]), float(x_vals[-1])
    line_cmap = matplotlib.colormaps["tab20"].resampled(len(MAJOR_PASSES))
    legend_handles = []
    for li, (pname, occ, short_label) in enumerate(MAJOR_PASSES):
        info = canon_order.get((pname, occ))
        if info is None:
            continue
        pidx = info[0]
        if not full_y_axis and (pidx < active_passes[0] or pidx > active_passes[-1]):
            continue
        y_pos = float(np.interp(pidx, active_arr, active_rows))
        color = line_cmap(li)
        (ln,) = ax.plot(
            [x_min, x_max],
            [y_pos, y_pos],
            [0.0, 0.0],
            color=color,
            linestyle="--",
            linewidth=1.3,
            alpha=0.9,
            label=f"#{pidx:3d}  {short_label}",
        )
        legend_handles.append(ln)

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            title="Major Passes",
            loc="upper left",
            bbox_to_anchor=(0.015, 0.93),
            fontsize=8,
            title_fontsize=9,
            frameon=True,
        )

    # Label y-axis ticks with real pass #s (thin out if many active passes).
    max_ticks = 22
    step = max(1, int(np.ceil(len(active_passes) / max_ticks)))
    tick_rows = list(range(0, len(active_passes), step))
    if tick_rows[-1] != len(active_passes) - 1:
        tick_rows.append(len(active_passes) - 1)
    tick_labels = ["exact_match" if active_passes[r] == exact_idx else f"{active_passes[r]}" for r in tick_rows]

    ax.set_xlabel("Commit #", labelpad=10)
    y_label = (
        "First-Divergence Pass # / exact_match"
        if full_y_axis
        else f"First-Divergence Pass # / exact_match ({len(active_passes)} active)"
    )
    ax.set_ylabel(y_label, labelpad=12)
    ax.set_zlabel("# of Shaders", labelpad=8)
    ax.set_yticks(tick_rows)
    ax.set_yticklabels(tick_labels, fontsize=7.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, max(len(active_passes) - 1, 1))
    ax.set_zlim(0, z_max * 1.05)
    ax.view_init(elev=elev, azim=azim)
    shards_label = format_shards_label(shards)
    ax.set_title(
        f"PyCMPBE Sweep-1000 {shards_label}: First-Divergence Pass Across {n_commits} Commits "
        f"(#{commit_nums[0]}..#{commit_nums[-1]})",
        pad=16,
        fontsize=12,
    )

    fig.subplots_adjust(left=0.03, right=0.80, bottom=0.06, top=0.92)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved 3D chart to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", default="sweep-1000-history", help="Git branch holding sweep-1000 markdown reports")
    parser.add_argument("--fetch", action="store_true", help="Fetch origin/<branch> before reading reports")
    parser.add_argument(
        "--shards",
        "--shard",
        dest="shards",
        default="0",
        help="Comma- or space-separated shard numbers to plot and combine (default: 0)",
    )
    parser.add_argument("--out", default="sweep_1000_history_3d.png", help="Output PNG path")
    parser.add_argument("--show", action="store_true", help="Open interactive matplotlib window")
    parser.add_argument("--mode", choices=("surface", "bars"), default="bars", help="3D plot style (default: bars)")
    parser.add_argument("--elev", type=float, default=28.0, help="Camera elevation angle")
    parser.add_argument("--azim", type=float, default=-128.0, help="Camera azimuth angle")
    parser.add_argument("--min-commit", type=int, default=None, help="Optional minimum commit # filter")
    parser.add_argument("--max-commit", type=int, default=None, help="Optional maximum commit # filter")
    parser.add_argument(
        "--cmap",
        default=DEFAULT_CMAP_NAME,
        help="Matplotlib colormap name (default: rbg = red -> blue -> green)",
    )
    parser.add_argument("--full-y-axis", action="store_true", help="Include passes with zero hits on the y-axis")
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
    plot_3d_history(
        commit_nums,
        hist_counts,
        canon_order,
        max_pass,
        shards=shards,
        out_path=args.out,
        show=args.show,
        elev=args.elev,
        azim=args.azim,
        mode=args.mode,
        full_y_axis=args.full_y_axis,
        cmap_name=args.cmap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
