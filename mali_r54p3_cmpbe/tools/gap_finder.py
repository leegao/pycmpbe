"""Automated gap-finding, early-exit corpus triage, unhooked-pass detection, and oracle caching.

Provides three focused diagnostics:
  1. `OracleDumpCache`: content-addressed disk cache for C oracle pass dumps
     keyed by `(sha256(spv), sha256(oracle_bin), emit, stop_at)` with refreshed
     mtimes so `vmaas_tiered_fs` never sweeps cached entries.
  2. `triage_corpus`: fast early-exit first-divergence triager across shader
     corpora (such as `sweep-200/`) that clusters divergences by `(layer, pass,
     occ, diff_signature)` without wasting time on downstream passes.
  3. `detect_unhooked_passes`: cross-references oracle NewPM IR dump deltas
     against `timeline_flat.ndjson` call trees to flag hidden passes that mutate
     IR without their own dump hook (e.g. `MaliInvariantContract`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
import glob
import hashlib
import json
import os
import re
import time
from typing import Optional

from mali_r54p3_cmpbe.cli import (
    DEFAULT_DDK,
    DEFAULT_LIBCPP,
    DEFAULT_ORACLE,
    IMPLEMENTED_LIR_PASSES,
    IMPLEMENTED_NEWPM_PASSES,
    OracleNewPMDump,
    OraclePassDump,
    OracleRunResult,
    compile_spirv_to_lir_and_llvm,
    mask_oracle_const_padding,
    normalize_llvm_body,
    STAGE_ALIAS,
    run_newpm_pipeline,
    run_oracle,
    strip_stop_occurrence,
)
try:
    from mali_r54p3_cmpbe.cli import ALL_MIR_PASSES
except ImportError:
    ALL_MIR_PASSES = frozenset()
try:
    from mali_r54p3_cmpbe.cli import OracleMIRDump
except ImportError:
    @dataclass
    class OracleMIRDump:
        pass_name: str
        occurrence: int
        changed: bool
        body: str
try:
    from mali_r54p3_cmpbe.cli import normalize_mir_body
except ImportError:
    def normalize_mir_body(text: str) -> list[str]:
        return [ln for ln in (text or "").splitlines() if ln.strip()]
try:
    from mali_r54p3_cmpbe.mir_passes.pipeline import run_mir_pipeline
except ImportError:
    run_mir_pipeline = None
from mali_r54p3_cmpbe.spirv import parse_spirv_file
from mali_r54p3_cmpbe.verify.trace_shape import (
    DEFAULT_TRACING_ORACLE,
    run_tracing_oracle,
)
try:
    from mali_r54p3_cmpbe.verify.trace_shape import _is_tracer_folded_bleed
except ImportError:
    def _is_tracer_folded_bleed(*args, **kwargs) -> bool:
        return False

MIR_END_ALIASES = frozenset({"mir-end", "ValhallFinalize", "valhall-mir-end", "all"})
_SSA_NUM_RE = re.compile(r"%\d+")
_OP_EXTRACT_RE = re.compile(r"=\s*([A-Za-z0-9_.]+)")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


class OracleDumpCache:
    """Persistent SHA-256-keyed cache for `OracleRunResult` LIR/NewPM dumps."""

    def __init__(
        self,
        cache_dir: str,
        oracle_bin: str = DEFAULT_ORACLE,
        *,
        oracle_sig: Optional[str] = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.oracle_bin = oracle_bin
        os.makedirs(cache_dir, exist_ok=True)
        if oracle_sig is not None:
            self._oracle_sig = oracle_sig
        else:
            self._oracle_sig = _sha256_file(oracle_bin) if os.path.isfile(oracle_bin) else "no-oracle"

    def _key_path(self, spirv_path: str, emit: str, stop_at: Optional[str]) -> str:
        spv_sig = _sha256_file(spirv_path)
        stop_slug = (stop_at or "none").replace(":", "_")
        return os.path.join(self.cache_dir, f"{spv_sig}_{self._oracle_sig}_{emit}_{stop_slug}.json")

    def get_or_run(
        self,
        spirv_path: str,
        *,
        stage: str,
        emit: str = "lir-full",
        stop_at: Optional[str] = "vectorizer",
        timeout: int = 15,
        ddk_so: str = DEFAULT_DDK,
        libcpp_so: str = DEFAULT_LIBCPP,
    ) -> OracleRunResult:
        path = self._key_path(spirv_path, emit, stop_at)
        superset_slice_mir = False
        if not os.path.isfile(path) and emit == "all":
            if stop_at == "MaliSplitSelects":
                for alt_stop in ("SLPVectorizerPass", "ValhallFinalize", "ValhallGlobalConstProp"):
                    alt_path = self._key_path(spirv_path, emit, alt_stop)
                    if os.path.isfile(alt_path):
                        path = alt_path
                        break
            elif stop_at in ALL_MIR_PASSES and stop_at != "ValhallFinalize":
                fin_path = self._key_path(spirv_path, emit, "ValhallFinalize")
                if os.path.isfile(fin_path):
                    path = fin_path
                    superset_slice_mir = True
        if os.path.isfile(path):
            os.utime(path, None)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            need_newpm = emit == "all" and stop_at not in (None, "DummyModulePass")
            need_mir = emit == "all" and (stop_at in ALL_MIR_PASSES or stop_at in MIR_END_ALIASES)
            if (not need_newpm or "newpm_dumps" in data) and (not need_mir or "mir_dumps" in data):
                mir_list = [
                    OracleMIRDump(
                        pass_name=d["pass_name"],
                        occurrence=d["occurrence"],
                        changed=bool(d.get("changed", False)),
                        body=d["body"],
                    )
                    for d in data.get("mir_dumps", [])
                ]
                if superset_slice_mir and stop_at:
                    stop_base = strip_stop_occurrence(stop_at)
                    sliced: list[OracleMIRDump] = []
                    for md in mir_list:
                        sliced.append(md)
                        if md.pass_name == stop_base:
                            break
                    mir_list = sliced
                ores_kwargs = dict(
                    returncode=int(data.get("returncode", 0)),
                    stdout="",
                    stderr="",
                    pass_dumps=[OraclePassDump(**{"pass_num": 0, "num_bbs": 0, "num_nodes": 0, **d}) for d in data.get("pass_dumps", [])],
                    llvm_ir=data.get("llvm_ir"),
                    newpm_dumps=[OracleNewPMDump(pass_name=d["pass_name"], occurrence=d["occurrence"], body=d["body"]) for d in data.get("newpm_dumps", [])],
                )
                if any(f.name == "mir_dumps" for f in fields(OracleRunResult)):
                    ores_kwargs["mir_dumps"] = mir_list
                return OracleRunResult(**ores_kwargs)
        res = run_oracle(
            spirv_path,
            stage=stage,
            emit=emit,
            stop_at=stop_at,
            timeout=timeout,
            oracle_bin=self.oracle_bin,
            ddk_so=ddk_so,
            libcpp_so=libcpp_so,
        )
        payload = {
            "returncode": res.returncode,
            "pass_dumps": [asdict(d) for d in res.pass_dumps],
            "llvm_ir": res.llvm_ir,
            "newpm_dumps": [asdict(d) for d in res.newpm_dumps],
            "mir_dumps": [asdict(d) for d in getattr(res, "mir_dumps", [])],
        }
        tmp_path = f"{path}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_path, path)
        os.utime(path, None)
        return res


def classify_diff_signature(py_text: str, oracle_text: str) -> str:
    """Produce a compact structural signature describing the first divergence."""
    py_lines = py_text.splitlines()
    or_lines = oracle_text.splitlines()
    for a, b in zip(py_lines, or_lines):
        if a == b:
            continue
        ma = _OP_EXTRACT_RE.search(a)
        mb = _OP_EXTRACT_RE.search(b)
        if ma and mb:
            op_a, op_b = ma.group(1), mb.group(1)
            if op_a == op_b:
                if _SSA_NUM_RE.sub("%N", a) == _SSA_NUM_RE.sub("%N", b):
                    return f"ssa-id-shift({op_a})"
                return f"operand-diff({op_a})"
            return f"op-mismatch({op_a} vs {op_b})"
        if a.strip().startswith("bb.") or b.strip().startswith("bb."):
            return "cfg-block-diff"
        return f"line-diff({a.strip()[:28]} vs {b.strip()[:28]})"
    if len(py_lines) != len(or_lines):
        return f"length-diff(py={len(py_lines)} vs or={len(or_lines)})"
    return "exact"


@dataclass
class TriageResult:
    shader: str
    path: str
    stage: str = ""
    exact: bool = False
    first_pass: Optional[str] = None
    first_occ: int = 0
    diff_signature: str = ""
    py_lines: int = 0
    oracle_lines: int = 0
    final_exact: Optional[bool] = None
    final_pass: Optional[str] = None
    final_diff_signature: str = ""
    error: Optional[str] = None
    elapsed_sec: float = 0.0


def triage_shader_lir(
    spirv_path: str,
    *,
    stop_at: str = "vectorizer",
    start_from: Optional[str] = None,
    cache: Optional[OracleDumpCache] = None,
    timeout: int = 15,
    oracle_bin: str = DEFAULT_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
) -> TriageResult:
    """Fast early-exit LIR divergence triager stopping at the first differing pass."""
    t0 = time.time()
    shader = os.path.basename(spirv_path)
    try:
        spv_mod = parse_spirv_file(spirv_path)
        detected = spv_mod.detect_stage(None)
        stage = STAGE_ALIAS.get(detected or "fragment", "fragment")
        stop_base = strip_stop_occurrence(stop_at)
        want_mir_end = stop_base in MIR_END_ALIASES
        want_mir = want_mir_end or (stop_base in ALL_MIR_PASSES)
        want_llvm = want_mir or (stop_base not in IMPLEMENTED_LIR_PASSES)
        want_newpm = want_mir or (stop_base in IMPLEMENTED_NEWPM_PASSES)
        oracle_emit = "all" if want_llvm else "lir-full"
        if want_mir_end:
            oracle_stop = "ValhallFinalize"
        elif want_mir:
            oracle_stop = stop_base
        else:
            oracle_stop = stop_base if (want_newpm or stop_base in IMPLEMENTED_LIR_PASSES) else "DummyModulePass"
        if cache is not None:
            ores = cache.get_or_run(
                spirv_path,
                stage=stage,
                emit=oracle_emit,
                stop_at=oracle_stop,
                timeout=timeout,
                ddk_so=ddk_so,
                libcpp_so=libcpp_so,
            )
        else:
            ores = run_oracle(
                spirv_path,
                stage=stage,
                emit=oracle_emit,
                stop_at=oracle_stop,
                timeout=timeout,
                oracle_bin=oracle_bin,
                ddk_so=ddk_so,
                libcpp_so=libcpp_so,
            )
        if start_from == "mir":
            if run_mir_pipeline is None:
                return TriageResult(
                    shader=shader,
                    path=spirv_path,
                    stage=stage,
                    error="run_mir_pipeline unavailable at this commit",
                    elapsed_sec=round(time.time() - t0, 2),
                )
            if not ores.newpm_dumps or not getattr(ores, "mir_dumps", None):
                return TriageResult(
                    shader=shader,
                    path=spirv_path,
                    stage=stage,
                    error="oracle emitted no NewPM/MIR dumps",
                    elapsed_sec=round(time.time() - t0, 2),
                )
            last_llvm_ir = ores.newpm_dumps[-1].body
            mir_seq = [d.pass_name for d in ores.mir_dumps]
            _, py_mir_snaps = run_mir_pipeline(
                last_llvm_ir,
                pass_sequence=mir_seq,
                stop_at=None if want_mir_end else stop_at,
            )
            pairs = list(zip(py_mir_snaps, ores.mir_dumps))
            final_exact: Optional[bool] = None
            final_pass: Optional[str] = None
            final_sig = ""
            if pairs:
                f_msnap, f_od = pairs[-1]
                f_py = "\n".join(normalize_mir_body(f_msnap.mir_text))
                f_or = "\n".join(normalize_mir_body(f_od.body))
                final_pass = f_od.pass_name
                final_exact = (f_py == f_or)
                if not final_exact:
                    final_sig = classify_diff_signature(f_py, f_or)
            for msnap, od_mir in pairs:
                py_m = "\n".join(normalize_mir_body(msnap.mir_text))
                or_m = "\n".join(normalize_mir_body(od_mir.body))
                if py_m != or_m:
                    return TriageResult(
                        shader=shader,
                        path=spirv_path,
                        stage=stage,
                        exact=False,
                        first_pass=od_mir.pass_name,
                        first_occ=od_mir.occurrence,
                        diff_signature=classify_diff_signature(py_m, or_m),
                        py_lines=len(py_m.splitlines()),
                        oracle_lines=len(or_m.splitlines()),
                        final_exact=final_exact,
                        final_pass=final_pass,
                        final_diff_signature=final_sig,
                        elapsed_sec=round(time.time() - t0, 2),
                    )
            return TriageResult(
                shader=shader,
                path=spirv_path,
                stage=stage,
                exact=True,
                final_exact=True if pairs else None,
                final_pass=final_pass,
                elapsed_sec=round(time.time() - t0, 2),
            )
        legalize_dumps = ores.legalize_dumps()
        if not legalize_dumps:
            return TriageResult(
                shader=shader,
                path=spirv_path,
                stage=stage,
                error="oracle emitted no legalize_cfg dump",
                elapsed_sec=round(time.time() - t0, 2),
            )
        py_res = compile_spirv_to_lir_and_llvm(
            spirv_path,
            stage=stage,
            emit="ll" if want_llvm else "lir-full",
            stop_at=stop_at if not want_llvm else "DummyModulePass",
            initial_lir_dumps=legalize_dumps,
            oracle_bin=oracle_bin,
            ddk_so=ddk_so,
            libcpp_so=libcpp_so,
            timeout=timeout,
            record_trace=True,
        )
        py_by_key = {(s.pass_name, s.occurrence): s for s in py_res.trace}
        non_empty = [d for d in ores.pass_dumps if d.body.strip()]
        oracle_occ: dict[str, int] = {}
        helper_count = max(0, len(legalize_dumps) - 1)
        pre_inline_seen: dict[str, int] = {}
        pre_inline_passes = {"legalize_cfg", "split_blocks"}

        for od in non_empty:
            if helper_count > 0 and od.pass_name in pre_inline_passes:
                pre_inline_seen[od.pass_name] = pre_inline_seen.get(od.pass_name, 0) + 1
                if pre_inline_seen[od.pass_name] <= helper_count:
                    continue
            occ = oracle_occ.get(od.pass_name, 0) + 1
            oracle_occ[od.pass_name] = occ
            snap = py_by_key.get((od.pass_name, occ))
            if snap is None:
                continue
            py_txt = mask_oracle_const_padding(snap.dump.strip())
            raw_or = od.body.strip()
            if "-- [cmpbe_program function " in raw_or:
                parts = re.split(r"(?m)^\s*-- \[cmpbe_program function \d+/\d+\] --\s*$", raw_or)
                raw_or = parts[-1].strip()
            or_txt = mask_oracle_const_padding(raw_or)
            if py_txt != or_txt:
                return TriageResult(
                    shader=shader,
                    path=spirv_path,
                    stage=stage,
                    exact=False,
                    first_pass=od.pass_name,
                    first_occ=occ,
                    diff_signature=classify_diff_signature(py_txt, or_txt),
                    py_lines=len(py_txt.splitlines()),
                    oracle_lines=len(or_txt.splitlines()),
                    elapsed_sec=round(time.time() - t0, 2),
                )
        if want_llvm and py_res.llvm_ir is not None and ores.llvm_ir is not None:
            py_ll = "\n".join(normalize_llvm_body(py_res.llvm_ir))
            or_ll = "\n".join(normalize_llvm_body(ores.llvm_ir))
            if py_ll != or_ll:
                return TriageResult(
                    shader=shader,
                    path=spirv_path,
                    stage=stage,
                    exact=False,
                    first_pass="DummyModulePass",
                    first_occ=1,
                    diff_signature=classify_diff_signature(py_ll, or_ll),
                    py_lines=len(py_ll.splitlines()),
                    oracle_lines=len(or_ll.splitlines()),
                    elapsed_sec=round(time.time() - t0, 2),
                )
        last_llvm_ir = py_res.llvm_ir
        if want_newpm and py_res.llvm_ir is not None and ores.newpm_dumps:
            newpm_seq = [d.pass_name for d in ores.newpm_dumps]
            try:
                _, py_newpm_snaps = run_newpm_pipeline(
                    py_res.llvm_ir,
                    pass_sequence=newpm_seq,
                    stop_at=None if want_mir else stop_at,
                )
            except Exception as exc:
                # Find the first NewPM pass that crashes (or diverges before crashing)
                # via binary search over pass_sequence prefixes (works across all commits).
                lo, hi = 0, len(newpm_seq)
                last_good_snaps = []
                last_exc: Exception = exc
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    try:
                        _, mid_snaps = run_newpm_pipeline(
                            py_res.llvm_ir,
                            pass_sequence=newpm_seq[:mid],
                            stop_at=None,
                        )
                    except Exception as mid_exc:
                        hi = mid
                        last_exc = mid_exc
                    else:
                        # Check if an earlier pass already diverged before the crash.
                        for snap, od_npm in zip(mid_snaps, ores.newpm_dumps[:mid]):
                            py_np = "\n".join(normalize_llvm_body(snap.ir_text))
                            or_np = "\n".join(normalize_llvm_body(od_npm.body))
                            if py_np != or_np:
                                return TriageResult(
                                    shader=shader,
                                    path=spirv_path,
                                    stage=stage,
                                    exact=False,
                                    first_pass=od_npm.pass_name,
                                    first_occ=od_npm.occurrence,
                                    diff_signature=classify_diff_signature(py_np, or_np),
                                    py_lines=len(py_np.splitlines()),
                                    oracle_lines=len(or_np.splitlines()),
                                    elapsed_sec=round(time.time() - t0, 2),
                                )
                        last_good_snaps = mid_snaps
                        lo = mid
                for snap, od_npm in zip(last_good_snaps, ores.newpm_dumps[:lo]):
                    py_np = "\n".join(normalize_llvm_body(snap.ir_text))
                    or_np = "\n".join(normalize_llvm_body(od_npm.body))
                    if py_np != or_np:
                        return TriageResult(
                            shader=shader,
                            path=spirv_path,
                            stage=stage,
                            exact=False,
                            first_pass=od_npm.pass_name,
                            first_occ=od_npm.occurrence,
                            diff_signature=classify_diff_signature(py_np, or_np),
                            py_lines=len(py_np.splitlines()),
                            oracle_lines=len(or_np.splitlines()),
                            elapsed_sec=round(time.time() - t0, 2),
                        )
                crash_od = ores.newpm_dumps[lo]
                sig = f"crash({type(last_exc).__name__}: {str(last_exc).splitlines()[0][:80]})"
                return TriageResult(
                    shader=shader,
                    path=spirv_path,
                    stage=stage,
                    exact=False,
                    first_pass=crash_od.pass_name,
                    first_occ=crash_od.occurrence,
                    diff_signature=sig,
                    elapsed_sec=round(time.time() - t0, 2),
                )
            if py_newpm_snaps:
                last_llvm_ir = py_newpm_snaps[-1].ir_text
            for snap, od_npm in zip(py_newpm_snaps, ores.newpm_dumps):
                py_np = "\n".join(normalize_llvm_body(snap.ir_text))
                or_np = "\n".join(normalize_llvm_body(od_npm.body))
                if py_np != or_np:
                    return TriageResult(
                        shader=shader,
                        path=spirv_path,
                        stage=stage,
                        exact=False,
                        first_pass=od_npm.pass_name,
                        first_occ=od_npm.occurrence,
                        diff_signature=classify_diff_signature(py_np, or_np),
                        py_lines=len(py_np.splitlines()),
                        oracle_lines=len(or_np.splitlines()),
                        elapsed_sec=round(time.time() - t0, 2),
                    )
        if want_mir and run_mir_pipeline is not None and last_llvm_ir is not None and getattr(ores, "mir_dumps", None):
            mir_seq = [d.pass_name for d in ores.mir_dumps]
            _, py_mir_snaps = run_mir_pipeline(
                last_llvm_ir,
                pass_sequence=mir_seq,
                stop_at=None if want_mir_end else stop_at,
            )
            pairs = list(zip(py_mir_snaps, ores.mir_dumps))
            final_exact: Optional[bool] = None
            final_pass: Optional[str] = None
            final_sig = ""
            if pairs:
                f_msnap, f_od = pairs[-1]
                f_py = "\n".join(normalize_mir_body(f_msnap.mir_text))
                f_or = "\n".join(normalize_mir_body(f_od.body))
                final_pass = f_od.pass_name
                final_exact = (f_py == f_or)
                if not final_exact:
                    final_sig = classify_diff_signature(f_py, f_or)
            for msnap, od_mir in pairs:
                py_m = "\n".join(normalize_mir_body(msnap.mir_text))
                or_m = "\n".join(normalize_mir_body(od_mir.body))
                if py_m != or_m:
                    return TriageResult(
                        shader=shader,
                        path=spirv_path,
                        stage=stage,
                        exact=False,
                        first_pass=od_mir.pass_name,
                        first_occ=od_mir.occurrence,
                        diff_signature=classify_diff_signature(py_m, or_m),
                        py_lines=len(py_m.splitlines()),
                        oracle_lines=len(or_m.splitlines()),
                        final_exact=final_exact,
                        final_pass=final_pass,
                        final_diff_signature=final_sig,
                        elapsed_sec=round(time.time() - t0, 2),
                    )
            return TriageResult(
                shader=shader,
                path=spirv_path,
                stage=stage,
                exact=True,
                final_exact=True if pairs else None,
                final_pass=final_pass,
                elapsed_sec=round(time.time() - t0, 2),
            )
        return TriageResult(
            shader=shader,
            path=spirv_path,
            stage=stage,
            exact=True,
            elapsed_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        return TriageResult(
            shader=shader,
            path=spirv_path,
            error=str(exc)[:160],
            elapsed_sec=round(time.time() - t0, 2),
        )


@dataclass
class CorpusTriageReport:
    corpus: str
    elapsed_sec: float
    results: list[TriageResult] = field(default_factory=list)
    stop_at: str = "vectorizer"


def _triage_worker(
    args: tuple[str, str, Optional[str], Optional[str], Optional[str], int]
) -> TriageResult:
    spirv_path, stop_at, start_from, cache_dir, oracle_sig, timeout = args
    cache = OracleDumpCache(cache_dir, oracle_sig=oracle_sig) if cache_dir else None
    return triage_shader_lir(
        spirv_path,
        stop_at=stop_at,
        start_from=start_from,
        cache=cache,
        timeout=timeout,
    )


def triage_corpus(
    spirv_paths: list[str],
    *,
    corpus_label: str = "custom",
    stop_at: str = "vectorizer",
    start_from: Optional[str] = None,
    cache_dir: Optional[str] = None,
    max_workers: int = 0,
    timeout: int = 15,
) -> CorpusTriageReport:
    """Run early-exit triage across a list of SPIR-V files using multiprocessing."""
    t0 = time.time()
    cpu_cnt = os.cpu_count() or 2
    workers = max(1, max_workers if max_workers > 0 else cpu_cnt)
    oracle_sig = (
        (_sha256_file(DEFAULT_ORACLE) if os.path.isfile(DEFAULT_ORACLE) else "no-oracle")
        if cache_dir
        else None
    )
    if workers == 1:
        cache = OracleDumpCache(cache_dir, oracle_sig=oracle_sig) if cache_dir else None
        results = [
            triage_shader_lir(p, stop_at=stop_at, start_from=start_from, cache=cache, timeout=timeout)
            for p in spirv_paths
        ]
    else:
        tasks = [(p, stop_at, start_from, cache_dir, oracle_sig, timeout) for p in spirv_paths]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_triage_worker, tasks))
    return CorpusTriageReport(
        corpus=corpus_label,
        elapsed_sec=round(time.time() - t0, 2),
        results=results,
        stop_at=stop_at,
    )


def build_canonical_pass_order() -> dict[tuple[str, int], tuple[int, str]]:
    """Build canonical `(pass_name, occ) -> (order_idx, stage)` mapping from repo pipelines."""
    from mali_r54p3_cmpbe.config import CompilerConfig
    from mali_r54p3_cmpbe.schedules import SPIRV_EARLY_TABLE, SPIRV_LATE_TABLE
    try:
        from mali_r54p3_cmpbe.llvm_passes.pipeline import DEFAULT_NEWPM_PASS_ORDER
    except ImportError:
        DEFAULT_NEWPM_PASS_ORDER = ()
    try:
        from mali_r54p3_cmpbe.mir_passes.pipeline import DEFAULT_VALHALL_MIR_PASS_ORDER
    except ImportError:
        DEFAULT_VALHALL_MIR_PASS_ORDER = ()

    order: dict[tuple[str, int], tuple[int, str]] = {}
    idx = 0
    occ_map: dict[str, int] = {}
    cfg = CompilerConfig()
    cfg.optimization_level = 2
    for stage_name, table in (("LIR-early", SPIRV_EARLY_TABLE), ("LIR-late", SPIRV_LATE_TABLE)):
        for pname, min_opt, _pred in table:
            if pname == "optimize_basic_block_sequences" and min_opt == 0:
                continue
            if pname == "remove_dead_code" and min_opt == 2 and not cfg.enable_early_dce_pred:
                continue
            occ = occ_map.get(pname, 0) + 1
            occ_map[pname] = occ
            idx += 1
            order[(pname, occ)] = (idx, stage_name)
    idx += 1
    order[("DummyModulePass", 1)] = (idx, "LLVM-bridge")
    newpm_order = list(DEFAULT_NEWPM_PASS_ORDER)
    # Ensure historical/variant NewPM pass names get canonical stage & ordering
    # even when running against older commits whose DEFAULT_NEWPM_PASS_ORDER omits them.
    _newpm_backfill = (
        ("MaliInvariantContract", "before", ("MaliRemoveFastMathFlags", "MaliTexGatherOptimize")),
        ("MaliOptimizeDiscard", "after", ("SeparateConstOffsetFromGEPPass", "MaliIC")),
        ("MaliFindBestBlock", "before", ("DSEPass", "MaliUniformAllocation")),
        ("MaliFindBestBlockFragment", "after", ("MaliFindBestBlock",)),
        ("MaliIncreaseAlignment", "after", ("MaliLoadStoreVectorizer", "MaliUniformAllocation")),
        ("MaliPerFragment", "after", ("JumpThreadingPass", "MaliIncreaseAlignment")),
        ("ValhallPromotePrecision", "after", ("MaliPerFragment",)),
        ("MaliAlphaInfo", "after", ("ValhallSIMDConv", "ValhallPromotePrecision")),
        ("SinkingPass", "after", ("SLPVectorizerPass", "MaliAlphaInfo")),
    )
    for pname, rel, anchors in _newpm_backfill:
        if pname in newpm_order:
            continue
        insert_at = None
        for anchor in anchors:
            if anchor in newpm_order:
                insert_at = newpm_order.index(anchor) + (1 if rel == "after" else 0)
                break
        if insert_at is None:
            newpm_order.append(pname)
        else:
            newpm_order.insert(insert_at, pname)
    for pname in newpm_order:
        occ = occ_map.get(pname, 0) + 1
        occ_map[pname] = occ
        idx += 1
        order[(pname, occ)] = (idx, "NewPM")
    for pname in DEFAULT_VALHALL_MIR_PASS_ORDER:
        occ = occ_map.get(pname, 0) + 1
        occ_map[pname] = occ
        idx += 1
        order[(pname, occ)] = (idx, "MIR")
    return order


def format_topo_waterfall_lines(
    pass_totals: Counter[tuple[str, int]],
    pass_final_diffs: Counter[tuple[str, int]],
    *,
    topo_order: Optional[dict[tuple[str, int], tuple[int, str]]] = None,
    bar_width: int = 24,
) -> list[str]:
    """Render Markdown lines for the topological-order first-divergence waterfall table."""
    if topo_order is None:
        topo_order = build_canonical_pass_order()
    lines = [
        "## Per-Pass First-Divergence Waterfall (Topological Order)",
        "",
        "| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    if not pass_totals:
        return lines
    max_cnt = max(pass_totals.values())
    diff_denom = max(sum(pass_totals.values()), 1)
    topo_items = sorted(
        pass_totals.items(),
        key=lambda kv: (topo_order.get(kv[0], (10**9, "unknown"))[0], kv[0][0], kv[0][1]),
    )
    for (pname, occ), cnt in topo_items:
        t_idx, stage_name = topo_order.get((pname, occ), (None, "unknown"))
        idx_str = str(t_idx) if t_idx is not None else "?"
        filled = max(1, round(bar_width * cnt / max(max_cnt, 1)))
        bar = "█" * filled + "░" * (bar_width - filled)
        pct = 100.0 * cnt / diff_denom
        fd = pass_final_diffs[(pname, occ)]
        lines.append(f"| {idx_str} | `{stage_name}` | `{pname}` (occ={occ}) | {cnt} | {fd} | {pct:.1f}% | `{bar}` |")
    return lines


def format_triage_markdown(report: CorpusTriageReport, *, only_final_diffs: bool = False) -> str:
    """Render a clustered first-divergence summary table in Markdown."""
    total = len(report.results)
    errors = [r for r in report.results if r.error]
    runnable = total - len(errors)
    exact = [r for r in report.results if r.exact]
    diffs = [r for r in report.results if not r.exact and not r.error]

    has_final_metric = any(r.final_exact is not None for r in report.results if not r.error)
    final_exact_list = [r for r in report.results if not r.error and r.final_exact is True]
    benign_shifts = [r for r in diffs if r.final_exact is True]
    final_diffs = [r for r in diffs if r.final_exact is False]
    shown_diffs = final_diffs if (only_final_diffs and has_final_metric) else diffs

    lines = [
        f"# Early-Exit Divergence Triage (`{report.corpus}`, stop-at `{report.stop_at}`)",
        "",
        f"**Total:** {total} | **Runnable:** {runnable} | **Early-Exit Exact (`{report.stop_at}`):** {len(exact)}/{max(runnable,1)} ({100.0*len(exact)/max(runnable,1):.1f}%) | **Diffs:** {len(diffs)} | **Errors:** {len(errors)} | **Elapsed:** {report.elapsed_sec:.2f}s",
    ]
    if has_final_metric:
        lines.append(
            f"**Final-Stage Exact (`{report.stop_at}`):** {len(final_exact_list)}/{max(runnable,1)} ({100.0*len(final_exact_list)/max(runnable,1):.1f}%) | **Benign Pre-Final Shifts:** {len(benign_shifts)} | **Final-Stage Diffs:** {len(final_diffs)}"
        )
    if has_final_metric:
        cluster_hdr = "| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |"
        cluster_sep = "| ---: | ---: | :--- | :--- | :--- |"
    else:
        cluster_hdr = "| Count | Pass (occ) | Signature | Example Shaders |"
        cluster_sep = "| ---: | :--- | :--- | :--- |"
    lines.extend([
        "",
        "## First-Divergence Clusters" + (" (Final-Stage Diffs Only)" if (only_final_diffs and has_final_metric) else ""),
        "",
        cluster_hdr,
        cluster_sep,
    ])
    by_cluster: dict[tuple[str, int, str], list[ShaderTriageResult]] = defaultdict(list)
    by_pass: Counter[tuple[str, int]] = Counter()
    by_pass_final_diff: Counter[tuple[str, int]] = Counter()
    for r in shown_diffs:
        key = (r.first_pass or "unknown", r.first_occ, r.diff_signature)
        by_cluster[key].append(r)
        by_pass[(r.first_pass or "unknown", r.first_occ)] += 1
        if r.final_exact is False:
            by_pass_final_diff[(r.first_pass or "unknown", r.first_occ)] += 1

    for (pname, occ, sig), items in sorted(by_cluster.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ex = ", ".join(f"`{r.shader[:20]}`" for r in items[:3])
        if has_final_metric:
            fd_cnt = sum(1 for r in items if r.final_exact is False)
            lines.append(f"| {len(items)} | {fd_cnt} | `{pname}` (occ={occ}) | `{sig}` | {ex} |")
        else:
            lines.append(f"| {len(items)} | `{pname}` (occ={occ}) | `{sig}` | {ex} |")

    lines.append("")
    lines.append("## Per-Pass First-Divergence Totals")
    lines.append("")
    if has_final_metric:
        lines.append("| Pass (occ) | First-Divergence Count | Final-Stage Diffs |")
        lines.append("| :--- | ---: | ---: |")
        for (pname, occ), cnt in by_pass.most_common():
            lines.append(f"| `{pname}` (occ={occ}) | {cnt} | {by_pass_final_diff[(pname, occ)]} |")
    else:
        lines.append("| Pass (occ) | First-Divergence Count |")
        lines.append("| :--- | ---: |")
        for (pname, occ), cnt in by_pass.most_common():
            lines.append(f"| `{pname}` (occ={occ}) | {cnt} |")
    lines.append("")
    if by_pass:
        lines.extend(format_topo_waterfall_lines(by_pass, by_pass_final_diff))
        lines.append("")
    if errors:
        lines.append("## Error Breakdown")
        lines.append("")
        lines.append("| Count | Error Signature | Example Shaders |")
        lines.append("| ---: | :--- | :--- |")
        by_err: dict[str, list[str]] = defaultdict(list)
        for r in errors:
            esig = _SSA_NUM_RE.sub("%N", (r.error or "unknown"))
            esig = re.sub(r"\b\d+\b", "N", esig)[:96]
            by_err[esig].append(r.shader)
        for esig, shaders in sorted(by_err.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            ex = ", ".join(f"`{s[:20]}`" for s in shaders[:3])
            lines.append(f"| {len(shaders)} | `{esig}` | {ex} |")
        lines.append("")
    return "\n".join(lines)


@dataclass
class UnhookedPassAnomaly:
    prev_pass: str
    curr_pass: str
    prev_bytes: int
    curr_bytes: int
    trace_dur_us: float
    trace_callee_count: int


def detect_unhooked_passes(
    spirv_path: str,
    *,
    oracle_bin: str = DEFAULT_ORACLE,
    tracing_oracle_bin: str = DEFAULT_TRACING_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
) -> list[UnhookedPassAnomaly]:
    """Detect hidden passes that mutate IR between consecutive NewPM oracle dumps."""
    ores = run_oracle(
        spirv_path,
        emit="all",
        stop_at="MaliSplitSelects",
        oracle_bin=oracle_bin,
        ddk_so=ddk_so,
        libcpp_so=libcpp_so,
    )
    entries = run_tracing_oracle(
        spirv_path,
        tracing_oracle_bin=tracing_oracle_bin,
        ddk_so=ddk_so,
        libcpp_so=libcpp_so,
    )
    trace_by_key: dict[tuple[str, int], tuple[float, int]] = {}
    occ_seen: dict[str, int] = {}
    for e in entries:
        if e.layer != "LLVM-NewPM" or e.pass_name == "CompilerDriver":
            continue
        occ = occ_seen.get(e.pass_name, 0) + 1
        occ_seen[e.pass_name] = occ
        real_roots = [r for r in e.calls if not _is_tracer_folded_bleed(r, e)]
        child_count = sum(len(r.children) for r in real_roots)
        trace_by_key[(e.pass_name, occ)] = (e.dur_us, child_count)

    anomalies: list[UnhookedPassAnomaly] = []
    for i in range(1, len(ores.newpm_dumps)):
        prev_d = ores.newpm_dumps[i - 1]
        curr_d = ores.newpm_dumps[i]
        if prev_d.body == curr_d.body:
            continue
        dur_us, child_cnt = trace_by_key.get((curr_d.pass_name, curr_d.occurrence), (-1.0, -1))
        if child_cnt == 0 and dur_us >= 0.0:
            anomalies.append(
                UnhookedPassAnomaly(
                    prev_pass=prev_d.pass_name,
                    curr_pass=curr_d.pass_name,
                    prev_bytes=len(prev_d.body),
                    curr_bytes=len(curr_d.body),
                    trace_dur_us=dur_us,
                    trace_callee_count=child_cnt,
                )
            )
    return anomalies




@dataclass
class ReplayShaderOutcome:
    cache_file: str
    exact: bool
    oracle_changed: bool
    py_changed: bool
    first_diff_pass: Optional[str]
    diff_signature: str
    error: Optional[str] = None


@dataclass
class ReplayReport:
    start_pass: str
    stop_pass: str
    cache_dir: str
    total: int
    exact: int
    oracle_changed: int
    errors: int
    elapsed_sec: float
    clusters: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    outcomes: list[ReplayShaderOutcome] = field(default_factory=list)


def replay_mir_from_cache(
    start_pass: str,
    *,
    stop_pass: Optional[str] = None,
    cache_dir: str = "../artifacts/oracle_cache",
    limit: int = 0,
) -> ReplayReport:
    """Replay pycmpbe MIR pass(es) from cached oracle MIR snapshots without re-running LIR/NewPM.

    Starts from the cached oracle snapshot immediately preceding `start_pass`,
    executes the registered MIR pass(es) from `start_pass` through `stop_pass`
    (default: single-pass replay of `start_pass`), and compares normalized MIR
    against the cached oracle output for `stop_pass`.
    """
    from mali_r54p3_cmpbe.cli import normalize_mir_body
    from mali_r54p3_cmpbe.mir_passes.pipeline import VALHALL_MIR_PASS_REGISTRY

    target_stop = stop_pass or start_pass
    cache_files = sorted(glob.glob(os.path.join(cache_dir, "*.json")))
    if limit > 0:
        cache_files = cache_files[:limit]

    t0 = time.perf_counter()
    outcomes: list[ReplayShaderOutcome] = []
    clusters: dict[tuple[str, str], list[str]] = defaultdict(list)
    n_exact = n_ora_chg = n_err = 0

    for fp in cache_files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        mir_dumps = data.get("mir_dumps") or []
        names = [m.get("pass_name") for m in mir_dumps]
        if start_pass not in names or target_stop not in names:
            continue
        i_start = names.index(start_pass)
        i_stop = names.index(target_stop, i_start)
        if i_start == 0:
            continue
        in_body = mir_dumps[i_start - 1].get("body", "")
        ora_stop_body = mir_dumps[i_stop].get("body", "")
        ora_changed = normalize_mir_body(ora_stop_body) != normalize_mir_body(in_body)
        if ora_changed:
            n_ora_chg += 1

        cur_body = in_body
        first_diff_pass: Optional[str] = None
        diff_sig = "exact"
        err_msg: Optional[str] = None
        try:
            from mali_r54p3_cmpbe.mir_passes.pipeline import _VREG_ID_RE
            from mali_r54p3_cmpbe.mir_passes.pre_ra_passes import run_early_tail_duplicate
            from mali_r54p3_cmpbe.mir_passes.post_ra_passes import run_phi_elimination
            vreg_hwm = -1
            for m_v in _VREG_ID_RE.finditer(cur_body):
                vid = int(m_v.group(1))
                if vid > vreg_hwm:
                    vreg_hwm = vid
            for idx in range(i_start, i_stop + 1):
                pname = names[idx]
                occ = mir_dumps[idx].get("occurrence", 1)
                if pname == "TailDuplicateBase" and occ <= 2:
                    cur_body, _ = run_early_tail_duplicate(cur_body)
                elif pname == "PHIElimination":
                    cur_body, _ = run_phi_elimination(cur_body, min_next_vreg=vreg_hwm + 1)
                else:
                    fn = VALHALL_MIR_PASS_REGISTRY.get(pname)
                    if fn is None:
                        raise KeyError(f"Unregistered MIR pass: {pname}")
                    cur_body, _ = fn(cur_body)
                for m_v in _VREG_ID_RE.finditer(cur_body):
                    vid = int(m_v.group(1))
                    if vid > vreg_hwm:
                        vreg_hwm = vid
                if first_diff_pass is None:
                    ora_mid = mir_dumps[idx].get("body", "")
                    py_norm = normalize_mir_body(cur_body)
                    ora_norm = normalize_mir_body(ora_mid)
                    if py_norm != ora_norm:
                        first_diff_pass = pname
                        diff_sig = classify_diff_signature("\n".join(py_norm), "\n".join(ora_norm))
        except Exception as exc:
            n_err += 1
            err_msg = str(exc)
            first_diff_pass = first_diff_pass or start_pass
            diff_sig = f"exception({type(exc).__name__})"

        py_changed = normalize_mir_body(cur_body) != normalize_mir_body(in_body)
        is_exact = (err_msg is None) and (
            normalize_mir_body(cur_body) == normalize_mir_body(ora_stop_body)
        )
        if is_exact:
            n_exact += 1
        else:
            clusters[(first_diff_pass or target_stop, diff_sig)].append(os.path.basename(fp))
        outcomes.append(
            ReplayShaderOutcome(
                cache_file=os.path.basename(fp),
                exact=is_exact,
                oracle_changed=ora_changed,
                py_changed=py_changed,
                first_diff_pass=first_diff_pass,
                diff_signature=diff_sig,
                error=err_msg,
            )
        )

    return ReplayReport(
        start_pass=start_pass,
        stop_pass=target_stop,
        cache_dir=cache_dir,
        total=len(outcomes),
        exact=n_exact,
        oracle_changed=n_ora_chg,
        errors=n_err,
        elapsed_sec=time.perf_counter() - t0,
        clusters=dict(clusters),
        outcomes=outcomes,
    )


def format_replay_markdown(rep: ReplayReport) -> str:
    """Format a `ReplayReport` as a compact Markdown summary."""
    lines = [
        f"# MIR Cache Replay: `{rep.start_pass}` -> `{rep.stop_pass}`",
        "",
        f"- **Cache Dir:** `{rep.cache_dir}`",
        f"- **Shaders Replayed:** {rep.total} (`oracle_changed={rep.oracle_changed}`)",
        f"- **Bit-Exact:** {rep.exact}/{rep.total} (`errors={rep.errors}`)",
        f"- **Elapsed:** {rep.elapsed_sec:.2f}s",
        "",
    ]
    if rep.clusters:
        lines.append("## Divergence Clusters")
        lines.append("")
        lines.append("| First-Diff Pass | Signature | Count | Sample |")
        lines.append("| :--- | :--- | ---: | :--- |")
        for (pname, sig), files in sorted(rep.clusters.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"| `{pname}` | `{sig}` | {len(files)} | `{files[0][:16]}` |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Early-exit LIR triage & unhooked-pass detector.")
    parser.add_argument("--corpus", default="sweep-200", help="Shader directory under shaders/")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on shader count")
    parser.add_argument("--offset", type=int, default=0, help="Optional start offset into sorted shader list")
    parser.add_argument("--cache-dir", default=None, help="Directory for persistent oracle dump cache")
    parser.add_argument("--stop-at", default="vectorizer", help="Stop pass (e.g. mem2reg:1, ValhallGlobalConstProp, ValhallFinalize)")
    parser.add_argument("--start-from", default=None, help="Optional fast-start stage (e.g. 'mir' to seed from cached oracle NewPM output)")
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto os.cpu_count())")
    parser.add_argument("--timeout", type=int, default=15, help="Per-shader timeout in seconds")
    parser.add_argument("--unhooked", default=None, help="Single SPIR-V file to check for unhooked NewPM passes")
    parser.add_argument("--replay-from", default=None, help="Replay MIR pass(es) from cached oracle dumps starting at this pass")
    parser.add_argument("--only-final-diffs", action="store_true", help="Filter clusters to shaders where final_exact is False")
    parser.add_argument("--out", default=None, help="Write Markdown report to this path")
    parser.add_argument("--json-out", default=None, help="Write full triage report JSON to this path")
    args = parser.parse_args(argv)

    if args.replay_from:
        cdir = args.cache_dir or "../artifacts/oracle_cache"
        stop_p = None if args.stop_at == "vectorizer" else args.stop_at
        rep = replay_mir_from_cache(args.replay_from, stop_pass=stop_p, cache_dir=cdir, limit=args.limit)
        md = format_replay_markdown(rep)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(md)
            print(f"Wrote replay report to {args.out}")
        else:
            print(md)
        return 0

    if args.unhooked:
        anomalies = detect_unhooked_passes(args.unhooked)
        for a in anomalies:
            print(
                f"[UNHOOKED] between {a.prev_pass} ({a.prev_bytes}B) and {a.curr_pass} ({a.curr_bytes}B): "
                f"trace dur={a.trace_dur_us:.1f}us, callees={a.trace_callee_count}"
            )
        if not anomalies:
            print("No unhooked NewPM pass anomalies detected.")
        return 0

    if args.corpus == "golden":
        from mali_r54p3_cmpbe.verify.audit import GOLDEN_SHADERS
        spvs = list(GOLDEN_SHADERS)
    else:
        spvs = sorted(glob.glob(os.path.join("shaders", args.corpus, "*.spv")))
    if args.offset > 0:
        spvs = spvs[args.offset :]
    if args.limit > 0:
        spvs = spvs[: args.limit]
    rep = triage_corpus(
        spvs,
        corpus_label=args.corpus,
        stop_at=args.stop_at,
        start_from=args.start_from,
        cache_dir=args.cache_dir,
        max_workers=args.workers,
        timeout=args.timeout,
    )
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(asdict(rep), f, indent=2)
        print(f"Wrote triage JSON to {args.json_out}")
    md = format_triage_markdown(rep, only_final_diffs=args.only_final_diffs)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Wrote triage report to {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
