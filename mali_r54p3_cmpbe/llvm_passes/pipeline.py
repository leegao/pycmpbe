"""Layer 5: Mali r54p3 NewPM LLVM-IR pass pipeline runner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_dce_pass, run_gvn_pass
from mali_r54p3_cmpbe.llvm_passes.index_alloc import run_mali_index_allocation
from mali_r54p3_cmpbe.llvm_passes.invariant_contract import run_mali_invariant_contract
from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.pilot_shader import run_mali_pilot_shader
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    run_mali_hoist_atest,
    run_eliminate_dead_stores,
    run_jump_threading,
    run_mali_alpha_info,
    run_mali_find_best_block_fragment,
    run_mali_increase_alignment,
    run_mali_optimize_barrier,
    run_mali_per_fragment,
    run_mali_uniform_allocation,
    run_valhall_promote_precision,
    run_valhall_simd_conv,
)

NewPMPassFn = Callable[[str], tuple[str, bool]]


def _run_mali_sink_eos_intrinsics(ir_text: str) -> tuple[str, bool]:
    """Sink end-of-shader `@llvm.bifrost.blend.*` calls adjacent to `ret void` in every exit block."""
    import re
    from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False
    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    if not lines:
        return ir_text, False

    # Split into basic blocks and sink blend calls before `ret void` in every exit block
    out_lines: list[str] = []
    changed = False
    bb_start = 0
    while bb_start < len(lines):
        bb_end = bb_start + 1
        while bb_end < len(lines) and not re.match(r"^\d+:", lines[bb_end].strip()):
            bb_end += 1
        bb = lines[bb_start:bb_end]
        if bb and bb[-1].strip() == "ret void":
            hdr_off = 1 if re.match(r"^\d+:", bb[0].strip()) else 0
            bb_insns = bb[hdr_off:-1]
            blends = [l for l in bb_insns if "call void @llvm.bifrost.blend." in l]
            if blends:
                non_blends = [l for l in bb_insns if "call void @llvm.bifrost.blend." not in l]
                reordered = non_blends + blends
                if reordered != bb_insns:
                    bb = bb[:hdr_off] + reordered + [bb[-1]]
                    changed = True
        out_lines.extend(bb)
        bb_start = bb_end

    if not changed:
        return ir_text, False
    new_lines = _renumber_function_lines(out_lines)
    return ir_text[: m.start()] + prefix + "\n".join(new_lines) + suffix + ir_text[m.end() :], True


def _noop_pass(ir_text: str) -> tuple[str, bool]:
    return ir_text, False


# Canonical r54p3 NewPM pass order after DummyModulePass Entry
DEFAULT_NEWPM_PASS_ORDER: tuple[str, ...] = (
    "mali-simplifycfg",
    "MaliScalarizer",
    "DCEPass",
    "GVNPass",
    "MaliTexGatherOptimize",
    "MaliOptimizeNode",
    "MaliIC",
    "mali-simplifycfg",
    "GVNPass",
    "mali-loop-schedule",
    "LoopUnrollPass",
    "MaliIC",
    "EarlyCSEPass",
    "MaliPilotShader",
    "MaliIDVSVariants",
    "MaliDeadVectorElementRemoval",
    "mali-simplifycfg",
    "ADCEPass",
    "MaliIndexAllocation",
    "mali-sink-eos-intrinsics",
    "mali-expand-lib-calls",
    "mali-simplifycfg",
    "MaliUniformAllocation",
    "MaliLoadStoreVectorizer",
    "MaliIC",
    "MaliOptimizeNode",
    "mali-latesimplifycfg",
    "DCEPass",
    "MaliSplitSelects",
    "SLPVectorizerPass",
)

NEWPM_PASS_REGISTRY: dict[str, NewPMPassFn] = {
    "mali-simplifycfg": run_mali_simplifycfg,
    "mali-latesimplifycfg": run_mali_simplifycfg,
    "MaliScalarizer": run_mali_scalarizer,
    "DCEPass": run_dce_pass,
    "ADCEPass": run_dce_pass,
    "GVNPass": run_gvn_pass,
    "EarlyCSEPass": run_gvn_pass,
    # Upstream runs MaliInvariantContract right before MaliTexGatherOptimize
    # without a separate oracle dump hook, so its IR changes surface here.
    "MaliTexGatherOptimize": run_mali_invariant_contract,
    "MaliOptimizeNode": run_mali_optimize_node,
    "MaliIC": run_mali_ic,
    "mali-loop-schedule": _noop_pass,
    "LoopUnrollPass": _noop_pass,
    "MaliPilotShader": run_mali_pilot_shader,
    "MaliIDVSVariants": _noop_pass,
    "MaliDeadVectorElementRemoval": _noop_pass,
    "MaliIndexAllocation": run_mali_index_allocation,
    "mali-sink-eos-intrinsics": _run_mali_sink_eos_intrinsics,
    "mali-expand-lib-calls": _noop_pass,
    "MaliUniformAllocation": run_mali_uniform_allocation,
    "MaliLoadStoreVectorizer": run_mali_load_store_vectorizer,
    "MaliSplitSelects": _noop_pass,
    "SLPVectorizerPass": _noop_pass,
    "MaliIncreaseAlignment": run_mali_increase_alignment,
    "DSEPass": run_eliminate_dead_stores,
    "JumpThreadingPass": run_jump_threading,
    "MaliPerFragment": run_mali_per_fragment,
    "ValhallPromotePrecision": run_valhall_promote_precision,
    "MaliFindBestBlockFragment": run_mali_find_best_block_fragment,
    "ValhallSIMDConv": run_valhall_simd_conv,
    "MaliAlphaInfo": run_mali_alpha_info,
    "MaliOptimizeBarrier": run_mali_optimize_barrier,
}


@dataclass
class NewPMSnapshot:
    pass_name: str
    occurrence: int
    ir_text: str
    changed: bool


def run_newpm_pipeline(
    llvm_ir: str,
    *,
    pass_sequence: Optional[list[str]] = None,
    stop_at: Optional[str] = None,
) -> tuple[str, list[NewPMSnapshot]]:
    """Run the NewPM LLVM-IR pass sequence and capture per-pass IR snapshots."""
    seq = list(pass_sequence) if pass_sequence is not None else list(DEFAULT_NEWPM_PASS_ORDER)
    cur_ir = llvm_ir
    snapshots: list[NewPMSnapshot] = []
    occ_counts: dict[str, int] = {}

    stop_name: Optional[str] = None
    stop_occ: Optional[int] = None
    if stop_at:
        if ":" in stop_at:
            parts = stop_at.rsplit(":", 1)
            stop_name = parts[0]
            try:
                stop_occ = int(parts[1])
            except ValueError:
                stop_name = stop_at
        else:
            stop_name = stop_at

    for pname in seq:
        occ = occ_counts.get(pname, 0) + 1
        occ_counts[pname] = occ
        if pname == "MaliOptimizeNode" and occ_counts.get("MaliLoadStoreVectorizer", 0) >= 1:
            cur_ir, _jt_ch = run_jump_threading(cur_ir)
        elif pname == "MaliOptimizeNode" and occ == 2:
            cur_ir, _jt_ch = run_mali_simplifycfg(cur_ir, allow_speculate=False)
        elif pname == "MaliUniformAllocation":
            cur_ir, _jt_ch = run_mali_hoist_atest(cur_ir)
        else:
            _jt_ch = False
        fn = NEWPM_PASS_REGISTRY.get(pname, _noop_pass)
        cur_ir, changed = fn(cur_ir)
        changed = changed or _jt_ch
        snapshots.append(
            NewPMSnapshot(pass_name=pname, occurrence=occ, ir_text=cur_ir, changed=changed)
        )
        if stop_name == pname and (stop_occ is None or stop_occ == occ):
            break

    return cur_ir, snapshots
