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
    run_mali_indvar_simplify,
    run_eliminate_dead_stores,
    run_jump_threading,
    run_loop_unroll_and_indvars,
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


def _run_mali_loop_schedule(ir_text: str) -> tuple[str, bool]:
    """LLVM LoopPassManager LCSSAPass (formLCSSA) before mali-loop-schedule / LoopUnrollPass.

    For every natural loop (backedge P -> H where H dominates P), any SSA value defined
    inside the loop body and used outside the loop is closed via a single-entry LCSSA PHI
    at the top of the dominating loop exit block.
    """
    import re
    from mali_r54p3_cmpbe.llvm_passes.dce_gvn import _renumber_function_lines

    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False
    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    if not lines:
        return ir_text, False

    # Split into basic blocks: (lbl, hdr_or_None, insns)
    blocks: list[tuple[str, Optional[str], list[str]]] = []
    cur_lbl, cur_hdr, cur_ins = "0", None, []
    for l in lines:
        ml = re.match(r"^(\d+):(.*)$", l.strip())
        if ml:
            blocks.append((cur_lbl, cur_hdr, cur_ins))
            cur_lbl, cur_hdr, cur_ins = ml.group(1), l, []
        else:
            cur_ins.append(l)
    blocks.append((cur_lbl, cur_hdr, cur_ins))
    if len(blocks) <= 1:
        return ir_text, False

    # Build CFG predecessors and dominators
    blk_order = [b[0] for b in blocks]
    by_lbl = {b[0]: idx for idx, b in enumerate(blocks)}
    preds: dict[str, list[str]] = {b[0]: [] for b in blocks}
    succs: dict[str, list[str]] = {b[0]: [] for b in blocks}
    for lbl, _, insns in blocks:
        if not insns:
            continue
        term = insns[-1].strip()
        for tgt in re.findall(r"label\s+%(\d+)", term):
            if tgt in by_lbl:
                if tgt not in succs[lbl]:
                    succs[lbl].append(tgt)
                if lbl not in preds[tgt]:
                    preds[tgt].append(lbl)

    all_set = set(blk_order)
    dom: dict[str, set[str]] = {blk_order[0]: {blk_order[0]}}
    for lbl in blk_order[1:]:
        dom[lbl] = set(all_set)
    dch = True
    while dch:
        dch = False
        for lbl in blk_order[1:]:
            ps = [p for p in preds[lbl] if p in dom]
            nd = (set.intersection(*(dom[p] for p in ps)) | {lbl}) if ps else {lbl}
            if nd != dom[lbl]:
                dom[lbl] = nd
                dch = True

    # Find natural loops: backedge p -> h where h dominates p
    loops: list[tuple[str, set[str]]] = []
    for h in blk_order:
        body_set: set[str] = set()
        for p in preds[h]:
            if h in dom.get(p, set()):
                body_set.add(h)
                stk = [p]
                while stk:
                    c = stk.pop()
                    if c not in body_set:
                        body_set.add(c)
                        for pp in preds[c]:
                            stk.append(pp)
        if body_set:
            loops.append((h, body_set))

    if not loops:
        return ir_text, False

    # Map SSA def -> (blk_lbl, llvm_type)
    def_info: dict[str, tuple[str, str]] = {}
    for lbl, _, insns in blocks:
        for ins in insns:
            s = ins.strip()
            md = re.match(r"^(%\d+)\s*=\s*(.+)$", s)
            if not md:
                continue
            reg, rhs = md.group(1), md.group(2)
            m_ty = re.match(
                r"^(?:phi|fadd|fsub|fmul|fdiv|fneg|add|sub|mul|shl|lshr|ashr|and|or|xor|select)\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast|nuw|nsw|exact)\s+)*(?:i1\s+%\d+,\s*)?(<[^>]+>|float|half|double|i\d+)",
                rhs,
            )
            if not m_ty:
                m_ty = re.match(r"^call\s+(?:(?:nsz|contract|malinnan|nnan|ninf|arcp|afn|reassoc|fast)\s+)*(<[^>]+>|float|half|double|i\d+)\s+@", rhs)
            if m_ty:
                def_info[reg] = (lbl, m_ty.group(1))

    changed = False
    tmp_id = 0
    for _, lbody in loops:
        # Find dedicated single-pred exit blocks (exit not in lbody, sole pred in lbody)
        exit_blks: list[tuple[str, str]] = []
        for b in lbody:
            for s_lbl in succs[b]:
                if s_lbl not in lbody and len(preds[s_lbl]) == 1:
                    exit_blks.append((s_lbl, b))
        if len(exit_blks) != 1:
            continue
        exit_lbl, exit_pred = exit_blks[0]
        # Find values defined in lbody and used in blocks outside lbody (and not already closed by a PHI in exit_lbl)
        e_idx = by_lbl[exit_lbl]
        _, _, e_insns = blocks[e_idx]
        already_closed = set()
        for ins in e_insns:
            mp = re.match(r"^%\d+\s*=\s*phi\s+\S+\s+\[\s*(%\d+),\s*%" + re.escape(exit_pred) + r"\s*\]$", ins.strip())
            if mp:
                already_closed.add(mp.group(1))

        outside_used_set: set[str] = set()
        for lbl, _, insns in blocks:
            if lbl in lbody:
                continue
            for ins in insns:
                s = ins.strip()
                rhs = s.split("=", 1)[1] if "=" in s else s
                for r in re.findall(r"%\d+", rhs):
                    if r in def_info and def_info[r][0] in lbody and r not in already_closed:
                        if exit_lbl in dom.get(lbl, set()):
                            outside_used_set.add(r)
        # Upstream formLCSSA collects loop instructions in definition order and pops LIFO
        # inserting at ExitBB->begin(), yielding ascending definition order at the top of ExitBB.
        used_outside: list[str] = []
        for lbl, _, insns in blocks:
            if lbl not in lbody:
                continue
            for ins in insns:
                md = re.match(r"^(%\d+)\s*=", ins.strip())
                if md and md.group(1) in outside_used_set:
                    used_outside.append(md.group(1))
        if not used_outside:
            continue
        # Insert LCSSA PHIs at top of exit_lbl in ascending definition order and rewrite outside uses
        for r in reversed(used_outside):
            _, rty = def_info[r]
            tmp_id += 1
            lcssa_reg = f"%_lcssa_{tmp_id}"
            blocks[e_idx][2].insert(0, f"  {lcssa_reg} = phi {rty} [ {r}, %{exit_pred} ]")
            rpat = re.compile(rf"{re.escape(r)}(?![a-zA-Z0-9_.])")
            for bi, (lbl, hdr, insns) in enumerate(blocks):
                if lbl in lbody:
                    continue
                new_ins = []
                for ins in insns:
                    if ins.strip().startswith(f"{lcssa_reg} ="):
                        new_ins.append(ins)
                    else:
                        new_ins.append(rpat.sub(lcssa_reg, ins))
                blocks[bi] = (lbl, hdr, new_ins)
            changed = True

    if not changed:
        return ir_text, False
    out_lines: list[str] = []
    for _, hdr, insns in blocks:
        if hdr is not None:
            out_lines.append(hdr)
        out_lines.extend(insns)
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
    "EarlyCSEPass": lambda ir: run_gvn_pass(ir, block_scan_limit=None),
    # Upstream runs MaliInvariantContract right before MaliTexGatherOptimize
    # without a separate oracle dump hook, so its IR changes surface here.
    "MaliTexGatherOptimize": run_mali_invariant_contract,
    "MaliOptimizeNode": run_mali_optimize_node,
    "MaliIC": run_mali_ic,
    "mali-loop-schedule": _run_mali_loop_schedule,
    "LoopUnrollPass": run_loop_unroll_and_indvars,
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
            cur_ir, _iv_ch = run_mali_indvar_simplify(cur_ir)
            _jt_ch = _jt_ch or _iv_ch
        elif pname == "GVNPass" and occ == 2:
            cur_ir, _jt_ch = run_eliminate_dead_stores(cur_ir)
        elif pname == "MaliIC" and occ == 2:
            cur_ir, _jt_ch = run_mali_simplifycfg(cur_ir)
        elif pname == "MaliPilotShader" and occ == 1 and occ_counts.get("LoopUnrollPass", 0) >= 1 and occ_counts.get("MaliIC", 0) < 2:
            cur_ir, _jt_ch = run_mali_simplifycfg(cur_ir, allow_hoist=False)
        elif pname == "MaliUniformAllocation":
            cur_ir, _jt_ch = run_mali_hoist_atest(cur_ir)
        else:
            _jt_ch = False
        fn = NEWPM_PASS_REGISTRY.get(pname, _noop_pass)
        if pname == "MaliIC":
            cur_ir, changed = run_mali_ic(cur_ir, after_pilot=occ_counts.get("MaliPilotShader", 0) >= 1)
        else:
            cur_ir, changed = fn(cur_ir)
        changed = changed or _jt_ch
        snapshots.append(
            NewPMSnapshot(pass_name=pname, occurrence=occ, ir_text=cur_ir, changed=changed)
        )
        if stop_name == pname and (stop_occ is None or stop_occ == occ):
            break

    return cur_ir, snapshots
