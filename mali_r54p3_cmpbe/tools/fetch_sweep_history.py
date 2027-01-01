"""Download recent collated sweep-1000 CI reports, archive them to a zip, and plot progress.

Queries GitHub Actions runs for `ci-audit-sweep-1000.yml` via `gh`, keeps only
completed successful runs whose commit is on `main`, extracts
`sweep_1000_waterfall.md` from each run's `sweep-1000-waterfall-*` artifact,
and:

  1. Writes a `.zip` archive containing each report named
     `000<commit_num>-<commit_hash>-sweep-1000-report.md` (zero-padded to 6 digits
     for the commit number so lexicographic order matches commit order).
  2. Renders a stacked 2D progress chart across those commits using the same
     canonical pass order and red -> blue -> green palette as
     `mali_r54p3_cmpbe.tools.plot_sweep_progress`.

Usage:
    python3 -m mali_r54p3_cmpbe.tools.fetch_sweep_history
    python3 -m mali_r54p3_cmpbe.tools.fetch_sweep_history --count 50 --out-zip sweep_1000_last50.zip --out-png sweep_1000_last50.png
    python3 -m mali_r54p3_cmpbe.tools.fetch_sweep_history --from-zip sweep_1000_last50.zip --out-png sweep_1000_last50.png
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import os
import re
import subprocess
import sys
from typing import Optional
import zipfile

from mali_r54p3_cmpbe.tools.gap_finder import build_canonical_pass_order
from mali_r54p3_cmpbe.tools.plot_sweep_history_2d import plot_2d_stacked_history
from mali_r54p3_cmpbe.tools.plot_sweep_history_3d import parse_report_md
from mali_r54p3_cmpbe.tools.plot_sweep_progress import DEFAULT_CMAP_NAME

DEFAULT_REPO = "leegao/pycmpbe"
DEFAULT_WORKFLOW = "ci-audit-sweep-1000.yml"
DEFAULT_COUNT = 50
REPORT_FILENAME = "sweep_1000_waterfall.md"
ARTIFACT_PREFIX = "sweep-1000-waterfall-"

_ZIP_ENTRY_RE = re.compile(r"^(\d+)-([0-9a-fA-F]+)-sweep-1000-report\.md$")
_WATERFALL_ROW_RE = re.compile(
    r"^\|\s*`([^`]+)`\s*\(occ=(\d+)\)\s*\|\s*(\d+)\s*\|"
)


def _run_gh(args: list[str], *, binary: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=not binary,
        check=True,
    )


def build_main_commit_index(ref: str = "main") -> dict[str, int]:
    """Map full commit SHA -> 1-based commit number on `ref`."""
    candidates = [ref]
    if not ref.startswith("origin/"):
        candidates.append(f"origin/{ref}")
    for cand in candidates:
        res = subprocess.run(
            ["git", "rev-list", "--reverse", cand],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            shas = [line.strip() for line in res.stdout.splitlines() if line.strip()]
            return {sha: idx for idx, sha in enumerate(shas, start=1)}
    raise RuntimeError(f"Could not resolve git ref {ref!r} (tried {candidates}).")


def list_workflow_runs(
    repo: str,
    workflow: str,
    *,
    per_page: int = 100,
    max_pages: int = 10,
) -> list[dict]:
    """Fetch workflow runs newest-first via GitHub REST API (paginated)."""
    runs: list[dict] = []
    for page in range(1, max_pages + 1):
        endpoint = (
            f"repos/{repo}/actions/workflows/{workflow}/runs"
            f"?per_page={per_page}&page={page}"
        )
        res = _run_gh(["api", endpoint])
        payload = json.loads(res.stdout)
        batch = payload.get("workflow_runs", [])
        if not batch:
            break
        runs.extend(batch)
        if len(batch) < per_page:
            break
    return runs


def find_waterfall_artifact(repo: str, run_id: int) -> Optional[dict]:
    """Return the non-expired `sweep-1000-waterfall-*` artifact dict for `run_id`, if any."""
    res = _run_gh(["api", f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100"])
    payload = json.loads(res.stdout)
    for art in payload.get("artifacts", []):
        name = art.get("name", "")
        if name.startswith(ARTIFACT_PREFIX) and not art.get("expired", False):
            return art
    return None


def download_waterfall_markdown(repo: str, artifact_id: int) -> Optional[str]:
    """Download an artifact zip and return the UTF-8 text of `sweep_1000_waterfall.md`."""
    res = _run_gh(["api", f"repos/{repo}/actions/artifacts/{artifact_id}/zip"], binary=True)
    with zipfile.ZipFile(io.BytesIO(res.stdout), "r") as zf:
        for member in zf.namelist():
            if os.path.basename(member) == REPORT_FILENAME:
                return zf.read(member).decode("utf-8", errors="replace")
    return None


def format_report_entry_name(commit_num: int, sha: str, *, short_len: int = 7) -> str:
    """Format zip entry name as `000${COMMIT_NUMBER_IN_MAIN}-${COMMIT_REF_HASH}-sweep-1000-report.md`."""
    short_sha = sha[:short_len]
    return f"{commit_num:06d}-{short_sha}-sweep-1000-report.md"


def parse_collated_report_md(
    text: str,
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
) -> tuple[Counter[int], dict[str, int]]:
    """Parse a collated waterfall markdown report, reusing `parse_report_md` with fallback."""
    counts, stats = parse_report_md(text, canon_order, max_pass)
    if stats["parsed_diffs"] > 0 or stats["exact"] == 0:
        return counts, stats

    # Fallback for reports that only contain `## Per-Pass First-Divergence Waterfall`
    # without the Topological Order section.
    in_waterfall = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_waterfall = (
                "Per-Pass First-Divergence Waterfall" in line
                and "Topological Order" not in line
            )
            continue
        if in_waterfall:
            rm = _WATERFALL_ROW_RE.match(line)
            if rm:
                pname, occ, cnt = rm.group(1), int(rm.group(2)), int(rm.group(3))
                info = canon_order.get((pname, occ)) or canon_order.get((pname, 1))
                pass_idx = info[0] if info is not None else max_pass
                counts[pass_idx] += cnt
                stats["parsed_diffs"] += cnt
    return counts, stats


def fetch_and_zip_reports(
    repo: str,
    workflow: str,
    count: int,
    out_zip: str,
    *,
    main_ref: str = "main",
    short_sha_len: int = 7,
    max_pages: int = 10,
) -> list[tuple[int, str, str]]:
    """Download up to `count` recent successful collated reports and save them to `out_zip`.

    Returns sorted list of `(commit_num, short_sha, md_text)`.
    """
    sha_to_num = build_main_commit_index(main_ref)
    print(f"Indexed {len(sha_to_num)} commits on {main_ref}.")

    runs = list_workflow_runs(repo, workflow, max_pages=max_pages)
    print(f"Fetched {len(runs)} workflow runs from {repo}/{workflow}.")

    collected: list[tuple[int, str, str]] = []
    seen_commits: set[int] = set()
    skipped_status = 0
    skipped_branch = 0
    skipped_dup = 0
    skipped_artifact = 0

    for run in runs:
        if len(collected) >= count:
            break

        status = run.get("status")
        conclusion = run.get("conclusion")
        if status != "completed" or conclusion != "success":
            skipped_status += 1
            continue

        head_sha = run.get("head_sha", "")
        commit_num = sha_to_num.get(head_sha)
        if commit_num is None:
            skipped_branch += 1
            continue

        if commit_num in seen_commits:
            skipped_dup += 1
            continue

        run_id = int(run["id"])
        art = find_waterfall_artifact(repo, run_id)
        if art is None:
            skipped_artifact += 1
            print(
                f"  [skip] commit #{commit_num:06d} ({head_sha[:short_sha_len]}), "
                f"run {run_id}: no unexpired {ARTIFACT_PREFIX}* artifact",
                file=sys.stderr,
            )
            continue

        md_text = download_waterfall_markdown(repo, int(art["id"]))
        if md_text is None:
            skipped_artifact += 1
            print(
                f"  [skip] commit #{commit_num:06d} ({head_sha[:short_sha_len]}), "
                f"run {run_id}: {REPORT_FILENAME} missing inside artifact",
                file=sys.stderr,
            )
            continue

        seen_commits.add(commit_num)
        short_sha = head_sha[:short_sha_len]
        collected.append((commit_num, short_sha, md_text))
        print(
            f"  [{len(collected):2d}/{count}] commit #{commit_num:06d} "
            f"({short_sha}, run {run_id})"
        )

    if not collected:
        raise RuntimeError(
            "No matching successful collated sweep-1000 reports were downloaded."
        )

    collected.sort(key=lambda item: item[0])
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for commit_num, short_sha, md_text in collected:
            entry_name = format_report_entry_name(
                commit_num, short_sha, short_len=short_sha_len
            )
            zf.writestr(entry_name, md_text.encode("utf-8"))

    print(
        f"Saved {len(collected)} reports to {out_zip} "
        f"(skipped: status={skipped_status}, non-main={skipped_branch}, "
        f"dup={skipped_dup}, missing-artifact={skipped_artifact})."
    )
    return collected


def load_reports_from_zip(zip_path: str) -> list[tuple[int, str, str]]:
    """Read `(commit_num, short_sha, md_text)` tuples sorted by commit number from a zip."""
    entries: list[tuple[int, str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            base = os.path.basename(name)
            m = _ZIP_ENTRY_RE.match(base)
            if not m:
                continue
            commit_num = int(m.group(1))
            short_sha = m.group(2)
            md_text = zf.read(name).decode("utf-8", errors="replace")
            entries.append((commit_num, short_sha, md_text))
    entries.sort(key=lambda item: item[0])
    if not entries:
        raise RuntimeError(f"No matching `*-sweep-1000-report.md` entries found in {zip_path!r}.")
    return entries


def parse_reports(
    reports: list[tuple[int, str, str]],
    canon_order: dict[tuple[str, int], tuple[int, str]],
    max_pass: int,
) -> tuple[list[int], list[Counter[int]]]:
    """Parse report tuples into parallel `(commit_nums, hist_counts)` lists."""
    commit_nums: list[int] = []
    hist_counts: list[Counter[int]] = []
    for commit_num, short_sha, md_text in reports:
        counts, stats = parse_collated_report_md(md_text, canon_order, max_pass)
        if stats["total"] == 0 and stats["parsed_diffs"] == 0 and stats["exact"] == 0:
            print(
                f"  [skip] commit #{commit_num:06d} ({short_sha}): unparseable/empty report",
                file=sys.stderr,
            )
            continue
        commit_nums.append(commit_num)
        hist_counts.append(counts)
    if not commit_nums:
        raise RuntimeError("No parseable sweep-1000 reports found.")
    return commit_nums, hist_counts


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository slug (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--workflow",
        default=DEFAULT_WORKFLOW,
        help=f"Workflow filename (default: {DEFAULT_WORKFLOW})",
    )
    parser.add_argument(
        "--count",
        "-n",
        type=int,
        default=DEFAULT_COUNT,
        help=f"Number of most recent successful collated reports to fetch (default: {DEFAULT_COUNT})",
    )
    parser.add_argument(
        "--main-ref",
        default="main",
        help="Git ref used to compute commit numbers in main (default: main)",
    )
    parser.add_argument(
        "--short-sha-len",
        type=int,
        default=7,
        help="Length of commit hash in zip filenames (default: 7)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=10,
        help="Maximum GitHub API pages (100 runs/page) to scan (default: 10)",
    )
    parser.add_argument(
        "--out-zip",
        default="sweep_1000_reports.zip",
        help="Output zip file path (default: sweep_1000_reports.zip)",
    )
    parser.add_argument(
        "--from-zip",
        default=None,
        help="Read reports from an existing zip instead of downloading from GitHub",
    )
    parser.add_argument(
        "--out-png",
        default="sweep_1000_progress_history.png",
        help="Output PNG chart path (default: sweep_1000_progress_history.png)",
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
        help="Matplotlib colormap ordered early -> late pass (default: rbg)",
    )
    parser.add_argument(
        "--max-legend",
        type=int,
        default=24,
        help="Maximum passes shown in the legend (0 = show all, default: 24)",
    )
    parser.add_argument(
        "--no-final-tally",
        action="store_true",
        help="Disable right-edge final-commit tally annotations",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive matplotlib window",
    )
    args = parser.parse_args(argv)

    if args.from_zip:
        reports = load_reports_from_zip(args.from_zip)
        print(f"Loaded {len(reports)} reports from {args.from_zip}.")
    else:
        reports = fetch_and_zip_reports(
            args.repo,
            args.workflow,
            args.count,
            args.out_zip,
            main_ref=args.main_ref,
            short_sha_len=args.short_sha_len,
            max_pages=args.max_pages,
        )

    canon_order = build_canonical_pass_order()
    max_pass = max((idx for idx, _stage in canon_order.values()), default=0)
    commit_nums, hist_counts = parse_reports(reports, canon_order, max_pass)
    print(
        f"Parsed {len(commit_nums)} collated reports "
        f"(commits #{commit_nums[0]}..#{commit_nums[-1]}, max_pass={max_pass})."
    )

    plot_2d_stacked_history(
        commit_nums,
        hist_counts,
        canon_order,
        max_pass,
        shards=list(range(10)),
        out_path=args.out_png,
        show=args.show,
        mode=args.mode,
        normalize=args.normalize,
        cmap_name=args.cmap,
        max_legend=args.max_legend,
        start_at_zero=False,
        show_final_tally=(not args.no_final_tally),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
