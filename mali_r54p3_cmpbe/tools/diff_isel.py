"""Ultra-fast ValhallDAGToDAGISel diff inspector and corpus ranker using OracleDumpCache.

CLI usage:
    python3 -m mali_r54p3_cmpbe.tools.diff_isel --rank [--limit 100] [--top 30] [--cache-dir DIR]
    python3 -m mali_r54p3_cmpbe.tools.diff_isel <prefix_or_spv> [...] [--max 40] [--llvm] [--cache-dir DIR]
"""
from __future__ import annotations

import argparse
import difflib
import glob
import os
import sys
from typing import Optional

from mali_r54p3_cmpbe.cli import STAGE_ALIAS
from mali_r54p3_cmpbe.mir_passes import run_mir_pipeline
from mali_r54p3_cmpbe.spirv import parse_spirv_file
from mali_r54p3_cmpbe.tools.gap_finder import OracleDumpCache, normalize_mir_body


def _default_cache_dir() -> Optional[str]:
    """Resolve default oracle cache directory from $ORACLE_CACHE or sibling artifacts/oracle_cache."""
    env_dir = os.environ.get("ORACLE_CACHE")
    if env_dir:
        return env_dir
    candidate = os.path.abspath(os.path.join(os.getcwd(), "..", "artifacts", "oracle_cache"))
    if os.path.isdir(candidate):
        return candidate
    return None


def eval_isel(
    spv_path: str,
    cache: OracleDumpCache,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Run ValhallDAGToDAGISel on the oracle's final NewPM IR and return (py_mir, oracle_mir, llvm_ir)."""
    stage = STAGE_ALIAS.get(parse_spirv_file(spv_path).detect_stage(None) or "fragment", "fragment")
    ores = cache.get_or_run(spv_path, stage=stage, emit="all", stop_at="ValhallGlobalConstProp")
    if not ores.newpm_dumps or not ores.mir_dumps:
        return None, None, None
    last_ir = ores.newpm_dumps[-1].body
    _, py_snaps = run_mir_pipeline(last_ir, pass_sequence=["ValhallDAGToDAGISel"], stop_at="ValhallDAGToDAGISel")
    py_m = "\n".join(normalize_mir_body(py_snaps[0].mir_text))
    or_m = "\n".join(normalize_mir_body(ores.mir_dumps[0].body))
    return py_m, or_m, last_ir


def resolve_shader_path(prefix_or_path: str, corpus_dir: str) -> Optional[str]:
    """Resolve an explicit .spv path or filename prefix within corpus_dir."""
    if os.path.isfile(prefix_or_path):
        return prefix_or_path
    matches = sorted(glob.glob(os.path.join(corpus_dir, f"{prefix_or_path}*.spv")))
    return matches[0] if matches else None


def diff_shader(
    prefix_or_path: str,
    cache: OracleDumpCache,
    *,
    corpus_dir: str = "shaders/sweep-200",
    max_lines: int = 30,
    show_llvm: bool = False,
) -> int:
    """Print unified ValhallDAGToDAGISel diff for a single shader; returns changed line count (or -1)."""
    spv = resolve_shader_path(prefix_or_path, corpus_dir)
    if spv is None:
        print(f"[NOT FOUND] {prefix_or_path}", file=sys.stderr)
        return -1
    py_m, or_m, last_ir = eval_isel(spv, cache)
    if py_m is None or or_m is None or last_ir is None:
        print(f"[NO MIR/NEWPM] {spv}", file=sys.stderr)
        return -1
    diff_lines = list(
        difflib.unified_diff(
            or_m.splitlines(),
            py_m.splitlines(),
            fromfile="oracle",
            tofile="pycmpbe",
            n=2,
            lineterm="",
        )
    )
    changed = sum(
        1
        for line in diff_lines
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith("+++")
        and not line.startswith("---")
    )
    print(f"=== {os.path.basename(spv)} | diff_lines={changed} ===")
    for line in diff_lines[:max_lines]:
        print(" ", line)
    if show_llvm:
        print("--- LLVM IR ---")
        for i, line in enumerate(last_ir.splitlines(), 1):
            print(f"  {i:3d}: {line}")
    return changed


def rank_corpus(
    cache: OracleDumpCache,
    *,
    corpus_dir: str = "shaders/sweep-200",
    limit: int = 100,
    top: int = 30,
) -> tuple[int, list[tuple[int, str, str, str]]]:
    """Rank shaders in corpus_dir by ValhallDAGToDAGISel unified diff line count."""
    spvs = sorted(glob.glob(os.path.join(corpus_dir, "*.spv")))[:limit]
    exact = 0
    rows: list[tuple[int, str, str, str]] = []
    for spv in spvs:
        py_m, or_m, _ = eval_isel(spv, cache)
        if py_m is None or or_m is None:
            continue
        if py_m == or_m:
            exact += 1
            continue
        diff_lines = list(difflib.unified_diff(or_m.splitlines(), py_m.splitlines(), n=0, lineterm=""))
        changed = sum(
            1
            for line in diff_lines
            if (line.startswith("+") or line.startswith("-"))
            and not line.startswith("+++")
            and not line.startswith("---")
        )
        first_or = next((line[1:] for line in diff_lines if line.startswith("-") and not line.startswith("---")), "")
        first_py = next((line[1:] for line in diff_lines if line.startswith("+") and not line.startswith("+++")), "")
        rows.append((changed, os.path.basename(spv)[:8], first_or.strip()[:55], first_py.strip()[:55]))
    rows.sort()
    print(f"Exact ISel (from oracle NewPM): {exact}/{len(spvs)} (non-exact={len(rows)})")
    for ch, name, fo, fp in rows[:top]:
        print(f"  {ch:4d}  {name}  OR: {fo:<55s} | PY: {fp}")
    return exact, rows


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for mali_r54p3_cmpbe.tools.diff_isel."""
    parser = argparse.ArgumentParser(
        prog="python3 -m mali_r54p3_cmpbe.tools.diff_isel",
        description="Inspect or rank ValhallDAGToDAGISel MIR diffs using OracleDumpCache.",
    )
    parser.add_argument(
        "shaders",
        nargs="*",
        help="Shader filename prefixes (in --corpus) or explicit .spv paths to diff.",
    )
    parser.add_argument(
        "--rank",
        action="store_true",
        help="Rank shaders in --corpus by ISel diff size (smallest diffs first).",
    )
    parser.add_argument(
        "--corpus",
        default="shaders/sweep-200",
        help="Corpus directory containing .spv shaders (default: shaders/sweep-200).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of shaders to evaluate in --rank mode (default: 100).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=30,
        help="Number of smallest-diff shaders to display in --rank mode (default: 30).",
    )
    parser.add_argument(
        "--max",
        dest="max_lines",
        type=int,
        default=30,
        help="Maximum unified diff lines to print per shader (default: 30).",
    )
    parser.add_argument(
        "--llvm",
        action="store_true",
        help="Also print the numbered final NewPM LLVM-IR input to ValhallDAGToDAGISel.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="OracleDumpCache directory (defaults to $ORACLE_CACHE or ../artifacts/oracle_cache).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cache_dir = args.cache_dir or _default_cache_dir()
    cache = OracleDumpCache(cache_dir)
    if args.rank:
        rank_corpus(cache, corpus_dir=args.corpus, limit=args.limit, top=args.top)
        return 0
    if not args.shaders:
        parser.print_help()
        return 2
    rc = 0
    for target in args.shaders:
        if diff_shader(
            target,
            cache,
            corpus_dir=args.corpus,
            max_lines=args.max_lines,
            show_llvm=args.llvm,
        ) < 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
