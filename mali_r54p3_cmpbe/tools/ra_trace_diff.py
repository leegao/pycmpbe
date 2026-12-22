"""Oracle vs PyLLVM RAGreedy decision-trace differ and corpus clusterer.

Runs Mali r54p3 Oracle (`ddk_google_r54p3_compiler --trace-ra`) and PyLLVM
(`PYLLVM_TRACE_RA=1`) on one or more SPIR-V shaders, parses both `select`/
`pop` decision streams, and pinpoints the exact first register-allocation
divergence (weight mismatch, physical register choice, assign vs defer/split,
split child count, or 32->64 reg mode escalation).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from typing import Optional

from mali_r54p3_cmpbe.cli import DEFAULT_DDK, DEFAULT_LIBCPP, DEFAULT_ORACLE, STAGE_ALIAS
from mali_r54p3_cmpbe.spirv.parser import parse_spirv_file

# Verified Mali r54p3 Oracle MCPhysReg enum -> Valhall register name bases.
_ORACLE_PHYS_RANGES: list[tuple[int, int, str]] = [
    (59, 59 + 32, "d"),
    (97, 97 + 128, "h"),
    (321, 321 + 29, "o"),
    (350, 350 + 31, "p"),
    (387, 387 + 31, "q"),
    (418, 418 + 64, "r"),
    (488, 488 + 30, "s"),
    (518, 518 + 29, "sep"),
    (553, 553 + 30, "t"),
]


def oracle_phys_to_name(phys_id: int) -> str:
    """Convert an Oracle MCPhysReg integer ID to a Valhall register name."""
    for lo, hi, prefix in _ORACLE_PHYS_RANGES:
        if lo <= phys_id < hi:
            return f"{prefix}{phys_id - lo}"
    return f"phys_{phys_id}"


@dataclasses.dataclass
class RADecision:
    """Single register-allocator select/pop decision."""

    step: int
    vreg: int
    weight: float
    action: str  # "ASSIGN" | "DEFER"
    phys: Optional[str] = None
    mode_before: Optional[int] = None
    mode_after: Optional[int] = None
    new_vregs: list[int] = dataclasses.field(default_factory=list)
    reg_class: str = ""
    stage: Optional[int] = None
    size: Optional[int] = None
    evictions: Optional[int] = None
    raw: str = ""


_ORACLE_STAGE_MAP = {
    "RS_New": 0,
    "RS_Assign": 1,
    "RS_Split": 2,
    "RS_Split2": 3,
    "RS_Spill": 4,
    "RS_Done": 5,
}

_ORACLE_SELECT_RE = re.compile(
    r"\[OracleRA\]\s+#(\d+)\s+select\s+%(\d+)\s+"
    r"(?:stage=(\S+)\s+)?"
    r"(?:size=(\d+)\s+)?"
    r"w=([0-9eE.+\-infnanINFNAN]+)\s+"
    r"(?:hint=\S+\s+)?"
    r"mode=(-?\d+)->(-?\d+)\s+->\s+(?:phys=(\d+)|(DEFER/SPLIT))\s+"
    r"(?:new|evicted|split_children)=\[([^\]]*)\]"
)

_ORACLE_ENQUEUE_RE = re.compile(
    r"\[OracleRA\]\s+#(\d+)\s+enqueue\s+%(\d+)\s+"
    r"(?:stage=\S+\s+)?"
    r"(?:prio=0x[0-9a-fA-F]+\s+)?"
    r"(?:size=\d+\s+)?"
    r"w=([0-9eE.+\-infnanINFNAN]+)\s+"
    r"(?:hint=\S+\s+)?"
    r"mode=(-?\d+)"
)

_PY_POP_RE = re.compile(
    r"\[ValhallRA\]\s+pop\s+%(\d+)\s+\(([^)]+)\)\s+stg=(\d+)\s+prio=0x[0-9a-fA-F]+\s+"
    r"size=(\d+)\s+in1mbb=\d+\s+w=([0-9eE.+\-infnanINFNAN]+)\s+->\s+(\S+)\s+"
    r"\(mode32=(\d+)\s+ev=(\d+)\)"
)

_PY_DEFER_RE = re.compile(
    r"\[ValhallRA\]\s+defer\s+%(\d+)\s+\(([^)]+)\)\s+->\s+stg=(\d+)\s+"
    r"prio=0x[0-9a-fA-F]+\s+size=(\d+)\s+w=([0-9eE.+\-infnanINFNAN]+)\s+\(mode32=(\d+)\)"
)

_PY_SPLIT_RE = re.compile(
    r"\[ValhallRA\]\s+split\s+%(\d+)\s+\(([^)]+)\)\s+remat=\d+\s+local=\d+\s+->\s+(\d+)\s+new vregs"
)

_PY_SPILL_RE = re.compile(
    r"\[ValhallRA\]\s+spilled/remat\s+%(\d+)\s+\(([^)]+)\)\s+->\s+(\d+)\s+new vregs\s+\(mode32=(\d+)\)"
)

_PY_ESCALATE_RE = re.compile(
    r"\[ValhallRA\]\s+ESCALATE\s+32->64\s+on\s+%(\d+)"
)


def _parse_float(tok: str) -> float:
    low = tok.lower()
    if low == "inf" or low == "+inf":
        return float("inf")
    if low == "-inf":
        return float("-inf")
    if low == "nan":
        return float("nan")
    return float(tok)


def parse_oracle_ra_log(text: str) -> tuple[list[RADecision], dict[int, float]]:
    """Parse `[OracleRA]` lines into select decisions and initial enqueue weights."""
    decisions: list[RADecision] = []
    init_weights: dict[int, float] = {}
    for line in text.splitlines():
        m = _ORACLE_SELECT_RE.search(line)
        if m:
            step = int(m.group(1))
            vreg = int(m.group(2))
            stage_s = m.group(3)
            stage_val = _ORACLE_STAGE_MAP.get(stage_s.split("->")[-1]) if stage_s else None
            size_val = int(m.group(4)) if m.group(4) is not None else None
            weight = _parse_float(m.group(5))
            m1 = int(m.group(6))
            m2 = int(m.group(7))
            phys_s = m.group(8)
            new_s = m.group(10).strip()
            new_vregs = [int(x.strip().lstrip("%")) for x in new_s.split(",") if x.strip()]
            if phys_s is not None:
                decisions.append(
                    RADecision(
                        step=step,
                        vreg=vreg,
                        weight=weight,
                        action="ASSIGN",
                        phys=oracle_phys_to_name(int(phys_s)),
                        mode_before=m1,
                        mode_after=m2,
                        new_vregs=new_vregs,
                        stage=stage_val,
                        size=size_val,
                        evictions=len(new_vregs),
                        raw=line.strip(),
                    )
                )
            else:
                decisions.append(
                    RADecision(
                        step=step,
                        vreg=vreg,
                        weight=weight,
                        action="DEFER",
                        phys=None,
                        mode_before=m1,
                        mode_after=m2,
                        new_vregs=new_vregs,
                        stage=stage_val,
                        size=size_val,
                        raw=line.strip(),
                    )
                )
            continue
        em = _ORACLE_ENQUEUE_RE.search(line)
        if em:
            vreg = int(em.group(2))
            if vreg not in init_weights:
                init_weights[vreg] = _parse_float(em.group(3))
    return decisions, init_weights


def parse_pyllvm_ra_log(text: str) -> list[RADecision]:
    """Parse `[ValhallRA]` stderr lines into a normalized select/pop decision list."""
    decisions: list[RADecision] = []
    step = 0
    pending_split_vreg: Optional[int] = None
    pending_split_count: int = 0

    for line in text.splitlines():
        m = _PY_POP_RE.search(line)
        if m:
            step += 1
            mode32 = int(m.group(7))
            # Oracle mode: 0 = 32-reg, 1 = 64-reg
            ora_mode = 0 if mode32 == 1 else 1
            decisions.append(
                RADecision(
                    step=step,
                    vreg=int(m.group(1)),
                    reg_class=m.group(2),
                    stage=int(m.group(3)),
                    size=int(m.group(4)),
                    weight=_parse_float(m.group(5)),
                    action="ASSIGN",
                    phys=m.group(6),
                    mode_before=ora_mode,
                    mode_after=ora_mode,
                    evictions=int(m.group(8)),
                    raw=line.strip(),
                )
            )
            pending_split_vreg = None
            continue

        m = _PY_SPLIT_RE.search(line)
        if m:
            pending_split_vreg = int(m.group(1))
            pending_split_count = int(m.group(3))
            continue

        m = _PY_SPILL_RE.search(line)
        if m:
            pending_split_vreg = int(m.group(1))
            pending_split_count = int(m.group(3))
            continue

        m = _PY_DEFER_RE.search(line)
        if m:
            step += 1
            vreg = int(m.group(1))
            mode32 = int(m.group(6))
            ora_mode = 0 if mode32 == 1 else 1
            n_new = pending_split_count if pending_split_vreg == vreg else 1
            pending_split_vreg = None
            decisions.append(
                RADecision(
                    step=step,
                    vreg=vreg,
                    reg_class=m.group(2),
                    stage=int(m.group(3)),
                    size=int(m.group(4)),
                    weight=_parse_float(m.group(5)),
                    action="DEFER",
                    phys=None,
                    mode_before=ora_mode,
                    mode_after=ora_mode,
                    new_vregs=[-1] * n_new,
                    raw=line.strip(),
                )
            )
            continue

    return decisions


def weights_close(a: float, b: float, rel_tol: float = 1e-3) -> bool:
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    if math.isinf(a) or math.isinf(b) or math.isnan(a) or math.isnan(b):
        return False
    if a == 0.0 and b == 0.0:
        return True
    denom = max(abs(a), abs(b), 1e-30)
    return abs(a - b) / denom <= rel_tol


def classify_weight_ratio(ora_w: float, py_w: float) -> str:
    if math.isinf(ora_w) or math.isinf(py_w) or ora_w <= 0 or py_w <= 0:
        return f"WEIGHT_DIFF(ora={ora_w:g},py={py_w:g})"
    ratio = py_w / ora_w
    for target, label in [
        (20.0, "WEIGHT_PY_20X_ORA"),
        (10.0, "WEIGHT_PY_10X_ORA"),
        (2.0, "WEIGHT_PY_2X_ORA"),
        (0.5, "WEIGHT_PY_0.5X_ORA"),
        (0.1, "WEIGHT_PY_0.1X_ORA"),
        (0.05, "WEIGHT_PY_0.05X_ORA"),
    ]:
        if abs(ratio - target) / target < 0.02:
            return label
    return f"WEIGHT_DIFF(ratio={ratio:.3g})"


@dataclasses.dataclass
class TraceDiffResult:
    shader: str
    oracle_selects: int
    pyllvm_selects: int
    first_diff_idx: Optional[int]
    category: str
    detail: str
    ora_dec: Optional[RADecision] = None
    py_dec: Optional[RADecision] = None
    weight_delta: Optional[str] = None
    bucket: str = ""

    def to_dict(self) -> dict:
        return {
            "shader": self.shader,
            "oracle_selects": self.oracle_selects,
            "pyllvm_selects": self.pyllvm_selects,
            "first_diff_idx": self.first_diff_idx,
            "category": self.category,
            "bucket": self.bucket or self.category,
            "detail": self.detail,
            "weight_delta": self.weight_delta,
        }


def _format_weight_delta(ora_w: float, py_w: float) -> str:
    if weights_close(ora_w, py_w):
        return "eq"
    if math.isinf(ora_w) or math.isinf(py_w) or ora_w <= 0 or py_w <= 0:
        return f"ora={ora_w:g},py={py_w:g}"
    ratio = py_w / ora_w
    return f"ora={ora_w:g},py={py_w:g} (py/ora={ratio:.3g}x)"


def _is_spill_child_assign(dec: RADecision, require_known_stage: bool = False) -> bool:
    """True for a single-use InlineSpiller child (RS_Spill/RS_Memory, size=4, w=inf, ev=0)."""
    stage_ok = dec.stage == 4 if require_known_stage else dec.stage in (4, None)
    return (
        dec.action == "ASSIGN"
        and stage_ok
        and dec.size is not None and dec.size <= 16
        and math.isinf(dec.weight)
        and dec.weight > 0
        and (dec.evictions or 0) == 0
    )


def diff_decisions(
    shader: str,
    ora: list[RADecision],
    py: list[RADecision],
) -> TraceDiffResult:
    """Compare Oracle and PyLLVM select streams and return the first divergence."""
    n = min(len(ora), len(py))
    swap_count = 0
    first_swap: Optional[tuple[int, str, RADecision, RADecision]] = None
    i = 0
    while i < n:
        od = ora[i]
        pd = py[i]

        w_close = weights_close(od.weight, pd.weight)
        w_delta = _format_weight_delta(od.weight, pd.weight)

        # 1. Weight comparison (catches spill-weight / remat-multiplier / pop-order bugs)
        if not w_close:
            cat = classify_weight_ratio(od.weight, pd.weight)
            detail = (
                f"idx={i} ora=%{od.vreg} w={od.weight:g} ({od.action} {od.phys or len(od.new_vregs)}) "
                f"vs py=%{pd.vreg} ({pd.reg_class}) w={pd.weight:g} ({pd.action} {pd.phys or len(pd.new_vregs)})"
            )
            return TraceDiffResult(
                shader, len(ora), len(py), i, cat, detail, od, pd,
                weight_delta=w_delta, bucket="PRIO_OR_ORDER",
            )

        # 2. Mode check (skip when Oracle reports mode=-1)
        if (
            od.mode_after is not None
            and od.mode_after >= 0
            and pd.mode_after is not None
            and od.mode_after != pd.mode_after
        ):
            detail = (
                f"idx={i} ora=%{od.vreg} mode={od.mode_before}->{od.mode_after} "
                f"vs py=%{pd.vreg} mode={pd.mode_after}"
            )
            return TraceDiffResult(
                shader, len(ora), len(py), i, "MODE_MISMATCH", detail, od, pd,
                weight_delta=w_delta, bucket="MODE_MISMATCH",
            )

        # 3. Stage check when weights match (ignore size=0 post-split artifact)
        if od.stage is not None and pd.stage is not None and od.stage != pd.stage:
            if od.action == pd.action and (od.action != "ASSIGN" or od.phys == pd.phys):
                detail = (
                    f"idx={i} w={od.weight:g} ora=%{od.vreg} (stg={od.stage} sz={od.size}) "
                    f"vs py=%{pd.vreg} ({pd.reg_class} stg={pd.stage} sz={pd.size})"
                )
                return TraceDiffResult(
                    shader, len(ora), len(py), i, "PRIO_OR_ORDER", detail, od, pd,
                    weight_delta=w_delta, bucket="PRIO_OR_ORDER",
                )

        # 4. Action check (ASSIGN vs DEFER)
        if od.action != pd.action:
            cat = "ORA_ASSIGN_PY_DEFER" if od.action == "ASSIGN" else "ORA_DEFER_PY_ASSIGN"
            detail = (
                f"idx={i} w={od.weight:g} ora=%{od.vreg}->{od.phys or f'DEFER({len(od.new_vregs)})'} "
                f"vs py=%{pd.vreg} ({pd.reg_class})->{pd.phys or f'DEFER({len(pd.new_vregs)})'}"
            )
            return TraceDiffResult(
                shader, len(ora), len(py), i, cat, detail, od, pd,
                weight_delta=w_delta, bucket="SPLIT_DECISION",
            )

        # 5. Physical register assignment check
        if od.action == "ASSIGN" and od.phys != pd.phys:
            # Check for benign InlineSpiller equal-priority child-order permutation:
            # a contiguous run of (stage=4, size=4, w=inf, ev=0) children assigned the
            # exact same multiset of physical registers in a different MRI use-list order.
            if _is_spill_child_assign(od) and _is_spill_child_assign(pd, require_known_stage=True):
                j = i
                ora_phys_run: Counter[Optional[str]] = Counter()
                py_phys_run: Counter[Optional[str]] = Counter()
                matched_end: Optional[int] = None
                while j < n and _is_spill_child_assign(ora[j]) and _is_spill_child_assign(py[j], require_known_stage=True):
                    ora_phys_run[ora[j].phys] += 1
                    py_phys_run[py[j].phys] += 1
                    j += 1
                    if j > i + 1 and ora_phys_run == py_phys_run:
                        matched_end = j
                        break
                if matched_end is not None:
                    swap_count += 1
                    if first_swap is None:
                        ora_seq = [ora[k].phys for k in range(i, matched_end)]
                        py_seq = [py[k].phys for k in range(i, matched_end)]
                        first_swap = (
                            i,
                            f"idx={i}..{matched_end - 1} equal-prio spill children swapped: "
                            f"ora={ora_seq} vs py={py_seq}",
                            od,
                            pd,
                        )
                    i = matched_end
                    continue
            oe = od.evictions or 0
            pe = pd.evictions or 0
            bucket = "PHYS_MISMATCH (FREE)" if (oe == 0 and pe == 0) else "PHYS_MISMATCH (EVICT)"
            detail = (
                f"idx={i} w={od.weight:g} ora=%{od.vreg} (ev={oe})->{od.phys} "
                f"vs py=%{pd.vreg} ({pd.reg_class} stg={pd.stage} ev={pe})->{pd.phys}"
            )
            return TraceDiffResult(
                shader, len(ora), len(py), i, "PHYS_MISMATCH", detail, od, pd,
                weight_delta=w_delta, bucket=bucket,
            )

        # 6. Split/defer child count check
        if od.action == "DEFER" and len(od.new_vregs) != len(pd.new_vregs):
            detail = (
                f"idx={i} w={od.weight:g} ora=%{od.vreg} new={len(od.new_vregs)} ({od.new_vregs}) "
                f"vs py=%{pd.vreg} ({pd.reg_class} stg={pd.stage}) new={len(pd.new_vregs)}"
            )
            return TraceDiffResult(
                shader, len(ora), len(py), i, "SPLIT_NEW_COUNT_MISMATCH", detail, od, pd,
                weight_delta=w_delta, bucket="SPLIT_DECISION",
            )
        i += 1

    if len(ora) != len(py):
        return TraceDiffResult(
            shader,
            len(ora),
            len(py),
            n,
            "LEN_MISMATCH",
            f"prefix matched {n}, ora_len={len(ora)} vs py_len={len(py)}",
            weight_delta="eq",
            bucket="SELECT_COUNT_ONLY",
        )
    if first_swap is not None:
        s_idx, s_detail, s_od, s_pd = first_swap
        suffix = f" ({swap_count} swap(s), rest exact)"
        return TraceDiffResult(
            shader, len(ora), len(py), s_idx, "INLINE_SPILLER_SWAP", s_detail + suffix,
            s_od, s_pd, weight_delta="eq", bucket="INLINE_SPILLER_SWAP",
        )
    return TraceDiffResult(
        shader, len(ora), len(py), None, "EXACT_RA_TRACE", "all decisions match",
        weight_delta="eq", bucket="EXACT_RA_TRACE",
    )


def run_oracle_ra_trace(spirv_path: str, stage: str = "auto", timeout: int = 30) -> str:
    """Run Oracle with `--trace-ra` and return the raw trace text."""
    resolved_stage = STAGE_ALIAS.get(stage, stage)
    if resolved_stage == "auto":
        spv_mod = parse_spirv_file(spirv_path)
        detected = spv_mod.detect_stage(None)
        resolved_stage = STAGE_ALIAS.get(detected or "fragment", "fragment")

    with tempfile.NamedTemporaryFile(prefix="ora_ra_", suffix=".log", delete=False) as tf:
        out_path = tf.name
    try:
        env = os.environ.copy()
        env["MALI_AOT_DRIVER_SO"] = os.path.abspath(DEFAULT_DDK)
        env["MALI_AOT_LIBCPP_SO"] = os.path.abspath(DEFAULT_LIBCPP)
        cmd = [
            os.path.abspath(DEFAULT_ORACLE),
            "--spirv",
            os.path.abspath(spirv_path),
            "--stage",
            resolved_stage,
            "--emit",
            "all",
            "--stop-at",
            "ValhallUnspiller",
            "--trace-ra",
            "--trace-ra-out",
            out_path,
        ]
        subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
        with open(out_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def run_pyllvm_ra_trace(
    spirv_path: str,
    timeout: int = 60,
    start_from: Optional[str] = None,
) -> str:
    """Run PyLLVM waterfall up to ValhallUnspiller with PYLLVM_TRACE_RA=1 and return stderr."""
    env = os.environ.copy()
    env["PYLLVM_TRACE_RA"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "mali_r54p3_cmpbe.cli",
        "--waterfall",
        "--stop-at",
        "ValhallUnspiller",
    ]
    if start_from:
        cmd.extend(["--start-from", start_from])
    cmd.append(spirv_path)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return res.stderr


def diff_shader(
    spirv_path: str,
    context: int = 5,
    oracle_timeout: int = 60,
    pyllvm_timeout: int = 120,
    start_from: Optional[str] = None,
) -> tuple[TraceDiffResult, list[RADecision], list[RADecision]]:
    shader = os.path.basename(spirv_path)
    ora_txt = run_oracle_ra_trace(spirv_path, timeout=oracle_timeout)
    py_txt = run_pyllvm_ra_trace(spirv_path, timeout=pyllvm_timeout, start_from=start_from)
    ora_decs, _ = parse_oracle_ra_log(ora_txt)
    py_decs = parse_pyllvm_ra_log(py_txt)
    res = diff_decisions(shader, ora_decs, py_decs)
    return res, ora_decs, py_decs


def _parse_non_exact_from_triage(triage_md: str) -> set[str]:
    """Extract shader prefixes that are non-exact at final stage from a triage markdown report."""
    non_exact: set[str] = set()
    with open(triage_md, "r", encoding="utf-8") as f:
        for line in f:
            # Table rows: | `d114e15c6a32af13c654` | ... | NO | or similar
            if "| `d" in line or "| `0" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 6:
                    sh = parts[1].strip("`")
                    # Check if final-stage column says diff / NO / non-zero lines
                    if any("NO" == p or "diff" in p.lower() for p in parts[2:]):
                        non_exact.add(sh)
    return non_exact


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Diff Oracle --trace-ra vs PyLLVM PYLLVM_TRACE_RA=1")
    ap.add_argument("--spirv", help="Single SPIR-V file to inspect")
    ap.add_argument("--corpus", help="Directory of .spv shaders for batch triage")
    ap.add_argument("--limit", type=int, default=100, help="Max shaders from corpus")
    ap.add_argument("--shaders", nargs="*", help="Optional list of shader filename prefixes to filter")
    ap.add_argument("--context", type=int, default=4, help="Context lines around first diff")
    ap.add_argument("--timeout", type=int, default=120, help="Per-shader PyLLVM subprocess timeout (s)")
    ap.add_argument(
        "--start-from",
        dest="start_from",
        default=None,
        help="Optional cli --start-from stage (e.g. 'mir' to isolate MIR/RA from upstream LIR/LLVM diffs)",
    )
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON cluster report")
    args = ap.parse_args(argv)

    if args.spirv:
        res, ora_decs, py_decs = diff_shader(
            args.spirv,
            context=args.context,
            oracle_timeout=max(60, args.timeout // 2),
            pyllvm_timeout=args.timeout,
            start_from=args.start_from,
        )
        print(f"Shader: {res.shader}")
        print(f"Selects: Oracle={res.oracle_selects}, PyLLVM={res.pyllvm_selects}")
        print(f"First Diff: {res.category} [{res.bucket}] @ idx={res.first_diff_idx}")
        if res.weight_delta:
            print(f"Weight Delta: {res.weight_delta}")
        print(f"Detail: {res.detail}")
        if res.first_diff_idx is not None:
            lo = max(0, res.first_diff_idx - args.context)
            hi = res.first_diff_idx + args.context + 1
            print("\n--- Context around first diff ---")
            for idx in range(lo, hi):
                mark = ">>>" if idx == res.first_diff_idx else "   "
                os_str = ora_decs[idx].raw if idx < len(ora_decs) else "<EOF>"
                py_str = py_decs[idx].raw if idx < len(py_decs) else "<EOF>"
                print(f"{mark} [{idx:04d}] ORA: {os_str}")
                print(f"{mark} [{idx:04d}]  PY: {py_str}")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump([res.to_dict()], f, indent=2)
        return 0

    if args.corpus:
        spvs = sorted(glob.glob(os.path.join(args.corpus, "*.spv")))
        if args.shaders:
            prefixes = tuple(args.shaders)
            spvs = [p for p in spvs if os.path.basename(p).startswith(prefixes)]
        if args.limit:
            spvs = spvs[: args.limit]
        results: list[TraceDiffResult] = []
        bucket_counts: Counter[str] = Counter()
        by_bucket: dict[str, list[TraceDiffResult]] = defaultdict(list)
        for spv in spvs:
            try:
                res, _, _ = diff_shader(
                    spv,
                    oracle_timeout=max(60, args.timeout // 2),
                    pyllvm_timeout=args.timeout,
                    start_from=args.start_from,
                )
            except Exception as e:
                res = TraceDiffResult(
                    os.path.basename(spv), 0, 0, 0,
                    f"ERROR({type(e).__name__})", str(e),
                    bucket=f"ERROR({type(e).__name__})",
                )
            results.append(res)
            b = res.bucket or res.category
            bucket_counts[b] += 1
            by_bucket[b].append(res)
            print(f"[{b:22s}] {res.shader[:16]} | {res.category:22s} | {res.detail}", flush=True)

        print("\n=== Grouped Cluster Summary (shortest 3 by total selects) ===")
        print(f"{'Bucket':24s} | {'Count':>5s} | {'First-Diff Pattern':30s} | Shortest 3 Shaders")
        print("-" * 100)
        for b, cnt in bucket_counts.most_common():
            items = sorted(by_bucket[b], key=lambda r: (r.oracle_selects or 10**9, r.shader))
            top_cat = Counter(r.category for r in items).most_common(1)[0][0]
            shortest = ", ".join(f"{r.shader[:8]}({r.oracle_selects})" for r in items[:3])
            print(f"{b:24s} | {cnt:5d} | {top_cat:30s} | {shortest}")

        if args.json_out:
            payload = {
                "summary": {
                    b: [r.to_dict() for r in sorted(by_bucket[b], key=lambda r: (r.oracle_selects or 10**9, r.shader))]
                    for b, _ in bucket_counts.most_common()
                },
                "results": [r.to_dict() for r in results],
            }
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
