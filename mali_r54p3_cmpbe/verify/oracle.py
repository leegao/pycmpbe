"""Differential LIR + lir2llvm verification against ddk_google_r54p3_compiler & caches."""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from typing import Optional

from mali_r54p3_cmpbe.codec import extract_oracle_pass_dump, parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer, normalize_llvm_body
from mali_r54p3_cmpbe.schedules import run_full_lir_pipeline

DEFAULT_ORACLE = "/working_dir/c_0fc8c13da4163da3/artifacts/file_generation/ttl=63d/intermediate/repo/build/ddk_google_r54p3_compiler"
DEFAULT_DDK = "/working_dir/c_0fc8c13da4163da3/artifacts/file_generation/ttl=63d/intermediate/repo/ddk/libGLES_mali.so"
DEFAULT_LIBCPP = "/working_dir/c_0fc8c13da4163da3/artifacts/file_generation/ttl=63d/intermediate/repo/ddk/libc++_shared.so"
DEFAULT_PROBES_DIR = "/working_dir/c_06e29e2ec7d4daeb/repo/shaders/probes"


def verify_probes_live(
    oracle: str = DEFAULT_ORACLE,
    ddk: str = DEFAULT_DDK,
    libcpp: str = DEFAULT_LIBCPP,
    probes_dir: str = DEFAULT_PROBES_DIR,
) -> tuple[int, int, int, int]:
    """Run live differential LIR (#01->#45) and lir2llvm checks on all runnable probes."""
    probes = sorted(glob.glob(os.path.join(probes_dir, "*.spv")))
    env = os.environ.copy()
    env["MALI_AOT_DRIVER_SO"] = ddk
    env["MALI_AOT_LIBCPP_SO"] = libcpp
    env["MALI_LIR_DUMP_FULL"] = "1"

    lir_exact = lir_total = ll_exact = ll_total = 0
    for spv in probes:
        bn = os.path.basename(spv)
        if "vert" in bn:
            continue
        stage = "compute" if "comp" in bn else "fragment"
        res_lir = subprocess.run(
            [oracle, "--spirv", spv, "--stage", stage, "--emit", "lir", "--timeout", "20"],
            env=env, capture_output=True, text=True,
        )
        in1 = extract_oracle_pass_dump(res_lir.stdout, "legalize_cfg", 1)
        in2 = extract_oracle_pass_dump(res_lir.stdout, "legalize_cfg", 2)
        end = extract_oracle_pass_dump(res_lir.stdout, "vectorizer", 1)
        if not in1 or not end:
            continue
        cfg = CompilerConfig(language="spirv", stage=stage)
        mod = parse_oracle_lir_dump(in1, name="fn_0" if in2 else "__start")
        if in2:
            mod.functions.append(parse_oracle_lir_dump(in2, name="__start").functions[0])
        run_full_lir_pipeline(mod, cfg)

        lir_total += 1
        ok_lir = (mod.entry.canonical_dump().strip() == end.strip())
        if ok_lir:
            lir_exact += 1

        res_ll = subprocess.run(
            [oracle, "--spirv", spv, "--stage", stage, "--emit", "lir", "--pass", "lir2llvm", "--timeout", "20"],
            env=env, capture_output=True, text=True,
        )
        m = re.search(r"=== \[STAGE: lir2llvm / DummyModulePass Entry\] LLVM Module IR \(\d+ bytes\) ===\n", res_ll.stdout)
        ll_status = "SKIP"
        if m:
            ll_total += 1
            ref_body = normalize_llvm_body(res_ll.stdout[m.end():].strip())
            py_body = normalize_llvm_body(Lir2LlvmLowerer(mod, cfg).lower().ir_text)
            if py_body == ref_body:
                ll_exact += 1
                ll_status = f"EXACT-LLVM({len(py_body)})"
            else:
                ll_status = f"DIFF({len(py_body)}/{len(ref_body)})"
        print(f"  {bn:32s} LIR={'EXACT-BIT' if ok_lir else 'DIFF':9s} | lir2llvm={ll_status}")
    return lir_exact, lir_total, ll_exact, ll_total


def verify_cached_corpus(cache_json: str) -> dict[str, int]:
    """Evaluate LIR pipeline (#01->#45) against a cached corpus JSON file."""
    with open(cache_json) as f:
        data = json.load(f)
    stats = {"total": len(data), "exact_bit": 0, "exact_count": 0, "bb_match": 0, "diff": 0, "err": 0}
    for _, rec in sorted(data.items()):
        try:
            cfg = CompilerConfig(language="spirv", stage=rec["stage"])
            lds = rec["legalize_dumps"]
            mod = parse_oracle_lir_dump(lds[0], name="fn_0" if len(lds) > 1 else "__start")
            for idx, extra in enumerate(lds[1:], 1):
                mod.functions.append(
                    parse_oracle_lir_dump(extra, name="__start" if idx == len(lds) - 1 else f"fn_{idx}").functions[0]
                )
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
