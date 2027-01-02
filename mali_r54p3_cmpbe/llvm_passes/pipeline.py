"""Layer 5: Mali r54p3 NewPM LLVM-IR pass pipeline runner."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Optional

from mali_r54p3_cmpbe.llvm_passes.dce_gvn import run_dce_pass, run_adce_pass, run_gvn_pass, run_mali_pre
from mali_r54p3_cmpbe.pyllvm.ffi import (
    PYLLVM_NEWPM_ADCE,
    PYLLVM_NEWPM_DCE,
    PYLLVM_NEWPM_DSE,
    PYLLVM_NEWPM_EARLY_CSE,
    PYLLVM_NEWPM_GVN,
    PYLLVM_NEWPM_INDVAR_SIMPLIFY,
    PYLLVM_NEWPM_LICM,
    PYLLVM_NEWPM_SROA,
    PYLLVM_NEWPM_JUMP_THREADING,
    PYLLVM_NEWPM_SIMPLIFY_CFG,
    PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD,
    PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG,
    PYLLVM_NEWPM_SIMPLIFY_CFG_STD,
    PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA,
    PYLLVM_NEWPM_LOOP_DELETION,
    PYLLVM_NEWPM_LOOP_UNROLL,
    PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE,
    PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY,
    PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING,
    PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK,
    PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT,
    PYLLVM_NEWPM_LOAD_STORE_VECTORIZER,
    PYLLVM_NEWPM_SEPARATE_CONST_OFFSET_FROM_GEP,
    PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS,
    PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT,
    PYLLVM_NEWPM_MALI_OPTIMIZE_NODE,
    PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE,
    PYLLVM_NEWPM_MALI_PILOT_SHADER,
    PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT,
    PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION,
    PYLLVM_NEWPM_SINKING,
    PYLLVM_NEWPM_VALHALL_SIMD_CONV,
    PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER,
    PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION,
    PYLLVM_NEWPM_MALI_SCALARIZER,
)
from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15
from mali_r54p3_cmpbe.llvm_passes.index_alloc import run_mali_index_allocation
from mali_r54p3_cmpbe.llvm_passes.invariant_contract import run_mali_invariant_contract
from mali_r54p3_cmpbe.llvm_passes.lsv import run_mali_load_store_vectorizer
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic
from mali_r54p3_cmpbe.llvm_passes.optimize_node import run_mali_optimize_node
from mali_r54p3_cmpbe.llvm_passes.pilot_shader import run_mali_pilot_shader, run_mali_range_optimize
from mali_r54p3_cmpbe.llvm_passes.scalarizer import run_mali_scalarizer
from mali_r54p3_cmpbe.llvm_passes.simplifycfg import run_mali_simplifycfg
from mali_r54p3_cmpbe.llvm_passes.mali_aux_passes import (
    run_mali_hoist_atest,
    run_mali_indvar_simplify,
    run_eliminate_dead_stores,
    run_jump_threading,
    run_loop_unroll_and_indvars,
    run_mali_alpha_info,
    run_mali_find_best_block,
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

    def _rebuild_cfg():
        _bo = [b[0] for b in blocks]
        _bl = {b[0]: idx for idx, b in enumerate(blocks)}
        _pr: dict[str, list[str]] = {b[0]: [] for b in blocks}
        _su: dict[str, list[str]] = {b[0]: [] for b in blocks}
        for _l, _, _ins in blocks:
            if not _ins:
                continue
            for _t in re.findall(r"label\s+%([a-zA-Z0-9_.]+)", _ins[-1].strip()):
                if _t in _bl:
                    if _t not in _su[_l]:
                        _su[_l].append(_t)
                    if _l not in _pr[_t]:
                        _pr[_t].append(_l)
        return _bo, _bl, _pr, _su

    # Step 1: LLVM LoopSimplifyPass (InsertPreheaderForLoop + RewriteLoopExitBlock)
    # Run outer-to-inner (ascending header index) so preheaders and dedicated exit blocks
    # match LLVM's FunctionToLoopPassAdaptor canonicalization.
    for h_lbl, lbody in loops:
        blk_order, by_lbl, preds, succs = _rebuild_cfg()
        # 1a. InsertPreheaderForLoop: if loop has a single outside predecessor P whose
        #     terminator has >1 successor (critical entry edge), split P -> h_lbl right after P.
        out_preds = [p for p in preds.get(h_lbl, []) if p not in lbody]
        if len(out_preds) == 1:
            p_lbl = out_preds[0]
            if len(succs.get(p_lbl, [])) > 1:
                tmp_id += 1
                ph_lbl = str(900000 + tmp_id)
                p_idx = by_lbl[p_lbl]
                # Rewrite P's terminator target %h_lbl -> %ph_lbl
                p_ins = list(blocks[p_idx][2])
                p_ins[-1] = re.sub(
                    rf"label\s+%{re.escape(h_lbl)}(?![a-zA-Z0-9_.])",
                    f"label %{ph_lbl}",
                    p_ins[-1],
                )
                blocks[p_idx] = (blocks[p_idx][0], blocks[p_idx][1], p_ins)
                # Insert preheader immediately after P (LLVM SplitCriticalEdge placement)
                blocks.insert(p_idx + 1, (ph_lbl, f"{ph_lbl}: ; preds = %{p_lbl}", [f"  br label %{h_lbl}"]))
                # Update h_lbl's ; preds = and PHIs: %p_lbl -> %ph_lbl
                _, by_lbl, _, _ = _rebuild_cfg()
                h_idx = by_lbl[h_lbl]
                h_hdr = blocks[h_idx][1]
                if h_hdr:
                    h_hdr = re.sub(rf"%{re.escape(p_lbl)}(?![a-zA-Z0-9_.])", f"%{ph_lbl}", h_hdr)
                h_ins = []
                for ins in blocks[h_idx][2]:
                    if "= phi " in ins:
                        ins = re.sub(rf",\s*%{re.escape(p_lbl)}(?![a-zA-Z0-9_.])", f", %{ph_lbl}", ins)
                    h_ins.append(ins)
                blocks[h_idx] = (h_lbl, h_hdr, h_ins)
                changed = True

        # 1b. RewriteLoopExitBlock: if an exit block E has both in-loop and out-of-loop preds,
        #     split the in-loop predecessors into a dedicated exit block immediately before E.
        blk_order, by_lbl, preds, succs = _rebuild_cfg()
        non_ded_exits: list[tuple[str, list[str]]] = []
        seen_e: set[str] = set()
        for b in blk_order:
            if b not in lbody:
                continue
            for e_lbl in succs.get(b, []):
                if e_lbl not in lbody and e_lbl not in seen_e:
                    e_in = [ep for ep in preds.get(e_lbl, []) if ep in lbody]
                    e_out = [ep for ep in preds.get(e_lbl, []) if ep not in lbody]
                    if e_in and e_out:
                        seen_e.add(e_lbl)
                        non_ded_exits.append((e_lbl, e_in))
        for e_lbl, e_in in non_ded_exits:
            blk_order, by_lbl, preds, succs = _rebuild_cfg()
            tmp_id += 1
            de_lbl = str(900000 + tmp_id)
            e_idx = by_lbl[e_lbl]
            # Rewrite each in-loop pred's terminator: label %e_lbl -> label %de_lbl
            for ep in e_in:
                ep_idx = by_lbl[ep]
                ep_ins = list(blocks[ep_idx][2])
                ep_ins[-1] = re.sub(
                    rf"label\s+%{re.escape(e_lbl)}(?![a-zA-Z0-9_.])",
                    f"label %{de_lbl}",
                    ep_ins[-1],
                )
                blocks[ep_idx] = (blocks[ep_idx][0], blocks[ep_idx][1], ep_ins)
            # Split PHIs in e_lbl: move in-loop incoming pairs to de_lbl
            de_ins: list[str] = []
            new_e_ins: list[str] = []
            e_in_set = set(e_in)
            for ins in blocks[e_idx][2]:
                mp = re.match(r"^(\s*)(%[a-zA-Z0-9_.]+)\s*=\s*phi\s+(\S+)\s+(.+)$", ins)
                if mp:
                    indent, dst, pty, rest = mp.groups()
                    pairs = re.findall(r"\[\s*([^,\]]+?)\s*,\s*%([a-zA-Z0-9_.]+)\s*\]", rest)
                    in_pairs = [(v.strip(), pb) for v, pb in pairs if pb in e_in_set]
                    out_pairs = [(v.strip(), pb) for v, pb in pairs if pb not in e_in_set]
                    if in_pairs:
                        tmp_id += 1
                        de_phi = f"%_lcssa_{tmp_id}"
                        in_str = ", ".join(f"[ {v}, %{pb} ]" for v, pb in in_pairs)
                        de_ins.append(f"  {de_phi} = phi {pty} {in_str}")
                        out_str = ", ".join(f"[ {v}, %{pb} ]" for v, pb in out_pairs + [(de_phi, de_lbl)])
                        new_e_ins.append(f"{indent}{dst} = phi {pty} {out_str}")
                        continue
                new_e_ins.append(ins)
            de_ins.append(f"  br label %{e_lbl}")
            # Update e_lbl header preds: prepend %de_lbl and drop e_in preds (LLVM SplitBlockPredecessors order)
            e_hdr = blocks[e_idx][1]
            if e_hdr:
                mp_hdr = re.search(r";\s*preds\s*=\s*(.+)$", e_hdr)
                if mp_hdr:
                    old_ps = [x.strip().lstrip("%") for x in mp_hdr.group(1).split(",") if x.strip()]
                    kept_ps = [x for x in old_ps if x not in e_in_set]
                    new_ps = [de_lbl] + kept_ps
                    e_hdr = f"{e_lbl}: ; preds = " + ", ".join(f"%{x}" for x in new_ps)
            blocks[e_idx] = (e_lbl, e_hdr, new_e_ins)
            de_hdr = f"{de_lbl}: ; preds = " + ", ".join(f"%{x}" for x in e_in)
            blocks.insert(e_idx, (de_lbl, de_hdr, de_ins))
            changed = True

    if changed:
        blk_order, by_lbl, preds, succs = _rebuild_cfg()
        all_set = set(blk_order)
        dom = {blk_order[0]: {blk_order[0]}}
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
            mp = re.match(r"^%[a-zA-Z0-9_.]+\s*=\s*phi\s+\S+\s+\[\s*(%[a-zA-Z0-9_.]+),\s*%" + re.escape(exit_pred) + r"\s*\]$", ins.strip())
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


def _run_simplifycfg_pass(ir_text: str) -> tuple[str, bool]:
    """LLVM SimplifyCFGPass (`0x2928990`): simplify CFG without Mali-specific hoisting."""
    return run_mali_simplifycfg(ir_text, allow_hoist=False)


def _run_indvar_simplify_pass(ir_text: str) -> tuple[str, bool]:
    """LLVM IndVarSimplifyPass (`0x29b0...`): IV canonicalization + LFTR + preheader-to-exit sink."""
    ir_out, ch1 = run_loop_unroll_and_indvars(ir_text)
    ir_out, ch2 = run_mali_indvar_simplify(ir_out)
    return ir_out, (ch1 or ch2)


# Canonical r54p3 NewPM pass order after DummyModulePass Entry
DEFAULT_NEWPM_PASS_ORDER: tuple[str, ...] = (
    "MaliExpandLibCallsEarly",
    "MaliMemDeps",
    "mali-simplifycfg",
    "MaliScalarizer",
    "DCEPass",
    "MaliPRE",
    "GVNPass",
    "MaliInvariantContract",
    "MaliRemoveFastMathFlags",
    "MaliTexGatherOptimize",
    "MaliOptimizeNode",
    "MaliIC",
    "mali-simplifycfg",
    "SeparateConstOffsetFromGEPPass",
    "GVNPass",
    "mali-loop-schedule",
    "IndVarSimplifyPass",
    "LICMPass",
    "LoopDeletionPass",
    "LoopUnrollPass",
    "MaliTripcountTracking",
    "SimplifyCFGPass",
    "MaliIC",
    "EarlyCSEPass",
    "MaliRangeOptimize",
    "MaliPilotShader",
    "MaliIDVSVariants",
    "MaliDeadVectorElementRemoval",
    "SROAPass",
    "mali-simplifycfg",
    "ADCEPass",
    "MaliIndexAllocation",
    "mali-sink-eos-intrinsics",
    "mali-expand-lib-calls",
    "mali-simplifycfg",
    "MaliFindBestBlock",
    "DSEPass",
    "MaliUniformAllocation",
    "MaliLoadStoreVectorizer",
    "MaliIncreaseAlignment",
    "MaliIC",
    "SROAPass",
    "JumpThreadingPass",
    "MaliOptimizeBarrier",
    "MaliOptimizeNode",
    "mali-latesimplifycfg",
    "ValhallSIMDConv",
    "DCEPass",
    "MaliSplitSelects",
    "SLPVectorizerPass",
)

def _use_pyllvm_newpm() -> bool:
    """Return True unless PYCMPBE_USE_PYLLVM_NEWPM=0 forces Python fallback."""
    return os.environ.get("PYCMPBE_USE_PYLLVM_NEWPM", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _run_dce_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run DCEPass via LLVM 15 NewPM (libpyllvm15.so), with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_DCE)
    return run_dce_pass(ir_text)


def _run_adce_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run ADCEPass via LLVM 15 NewPM (libpyllvm15.so), with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_ADCE)
    return run_adce_pass(ir_text)


def _run_mali_simplifycfg_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run mali-simplifycfg via LLVM 15 NewPM (libpyllvm15.so) with MaliTTIImpl, with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_SIMPLIFY_CFG)
    return run_mali_simplifycfg(ir_text)


def _run_mali_late_simplifycfg_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run mali-latesimplifycfg via LLVM 15 NewPM (NeedCanonicalLoop=false, HoistCommonInsts=true)."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG)
    return run_mali_simplifycfg(ir_text)


def _run_simplifycfg_std_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run upstream SimplifyCFGPass via LLVM 15 NewPM (HoistCommonInsts=false)."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_SIMPLIFY_CFG_STD)
    return _run_simplifycfg_pass(ir_text)


def _run_mali_optimize_discard_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run MaliOptimizeDiscard via native C++ pyllvm (libGLES_mali.so @ 0x024896f0)."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD)
    return ir_text, False


def _run_mali_loop_schedule_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run LoopSimplifyPass + LCSSAPass via LLVM 15 NewPM, with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA)
    return _run_mali_loop_schedule(ir_text)


def _run_licm_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run upstream LLVM 15 LICMPass via pyllvm (MemorySSA + MaliAddrSpaceAA + MaliTTIImpl)."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_LICM)
    return run_loop_unroll_and_indvars(ir_text, mode="licm")


def _run_loop_deletion_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run upstream LLVM 15 LoopDeletionPass via pyllvm."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_LOOP_DELETION)
    return ir_text, False


def _run_loop_unroll_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run upstream LLVM 15 LoopUnrollPass via pyllvm."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_LOOP_UNROLL)
    return run_loop_unroll_and_indvars(ir_text, mode="unroll")


def _run_mali_indvar_simplify_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run Mali::MaliIndVarSimplify (0x02464910, unhooked before MaliTripcountTracking)."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY)
    return ir_text, False


def _run_early_cse_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run EarlyCSEPass via LLVM 15 NewPM (libpyllvm15.so), with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_EARLY_CSE)
    return run_gvn_pass(ir_text, block_scan_limit=None)


def _run_dse_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run DSEPass via LLVM 15 NewPM (libpyllvm15.so), with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_DSE)
    return run_eliminate_dead_stores(ir_text)


def _run_sroa_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run SROAPass via LLVM 15 NewPM (libpyllvm15.so), with no-op fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_SROA)
    return ir_text, False


def _run_jump_threading_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run JumpThreadingPass via LLVM 15 NewPM (libpyllvm15.so), with Python fallback."""
    if _use_pyllvm_newpm() and os.environ.get("PYCMPBE_USE_PYLLVM_JT", "1") != "0":
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_JUMP_THREADING)
    return run_jump_threading(ir_text)


_CONST_BIFROST_ISNAN_RE = re.compile(
    r"^(\s*%\d+\s*=\s*)(?:tail\s+)?call\s+(?:<\d+\s+x\s+i1>|i1)\s+"
    r"@llvm\.bifrost\.isnan\.[^(]+\("
    r"((?:<\d+\s+x\s+(?:half|float|double)>|half|float|double))\s+"
    r"([^%\n)]+)\)\s*$",
    re.MULTILINE,
)


def _rewrite_const_bifrost_isnan(ir_text: str) -> tuple[str, bool]:
    """Rewrite constant-operand @llvm.bifrost.isnan calls to `fcmp uno <ty> <c>, <c>`.

    Mali's patched LLVM 15 ConstantFoldCall folds @llvm.bifrost.isnan on
    constant FP operands during GVNPass, whereas stock LLVM 15 (libpyllvm15.so)
    treats the custom Mali intrinsic as opaque. Replacing constant-operand
    calls in-place with `fcmp uno <ty> <c>, <c>` preserves sequential `%N`
    numbering for parseAssemblyString and lets LLVM 15 GVNPass fold and
    simplify dependent `or`/`and`/`select`/`br` instructions identically.
    """
    if "@llvm.bifrost.isnan." not in ir_text:
        return ir_text, False
    changed = False

    def _repl(m: re.Match) -> str:
        nonlocal changed
        lhs, ty, const_val = m.group(1), m.group(2), m.group(3).strip()
        changed = True
        return f"{lhs}fcmp uno {ty} {const_val}, {const_val}"

    out = _CONST_BIFROST_ISNAN_RE.sub(_repl, ir_text)
    return out, changed


def _run_gvn_dispatch(ir_text: str, *, run_pre: bool = True) -> tuple[str, bool]:
    """Run GVNPass via LLVM 15 NewPM (GVNOptions().setPRE(false)), with Python fallback."""
    if _use_pyllvm_newpm():
        cur, pre_ch = _rewrite_const_bifrost_isnan(ir_text)
        out, ch = run_newpm_pass_llvm15(cur, PYLLVM_NEWPM_GVN)
        changed = pre_ch or ch
        for _ in range(3):
            cur2, post_ch = _rewrite_const_bifrost_isnan(out)
            if not post_ch:
                break
            out, ch2 = run_newpm_pass_llvm15(cur2, PYLLVM_NEWPM_GVN)
            changed = changed or post_ch or ch2
        return out, changed
    return run_gvn_pass(ir_text, run_pre=run_pre)


def _run_mali_find_best_block_dispatch(ir_text: str) -> tuple[str, bool]:
    """Run Mali::MaliFindBestBlock via C++ LLVM 15 NewPM, with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK)
    return run_mali_find_best_block(ir_text)


def _run_mali_load_store_vectorizer_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_LOAD_STORE_VECTORIZER)
    return run_mali_load_store_vectorizer(ir_text)


def _run_mali_invariant_contract_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT)
    return run_mali_invariant_contract(ir_text)

def _run_mali_optimize_node_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_OPTIMIZE_NODE)
    return run_mali_optimize_node(ir_text)


def _run_mali_range_optimize_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE)
    return run_mali_range_optimize(ir_text)


def _run_mali_pilot_shader_dispatch(ir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        changed = False
        if bundled:
            ir_text, ch_ro = run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE)
            changed = changed or ch_ro
        ir_text, ch_ps = run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_PILOT_SHADER)
        return ir_text, changed or ch_ps
    return run_mali_pilot_shader(ir_text, bundled=bundled)


def _run_mali_increase_alignment_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT)
    return run_mali_increase_alignment(ir_text)


def _run_valhall_promote_precision_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION)
    return run_valhall_promote_precision(ir_text)


def _run_sinking_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_SINKING)
    return run_loop_unroll_and_indvars(ir_text, mode="sink")


def _run_valhall_simd_conv_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_VALHALL_SIMD_CONV)
    return run_valhall_simd_conv(ir_text)


def _run_mali_optimize_barrier_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER)
    return run_mali_optimize_barrier(ir_text)


def _run_mali_uniform_allocation_dispatch(ir_text: str, *, bundled: bool = True) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        if bundled:
            ir_text, fbb_ch = _run_mali_find_best_block_dispatch(ir_text)
            ir_text, ua_ch = run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION)
            return ir_text, (fbb_ch or ua_ch)
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION)
    return run_mali_uniform_allocation(ir_text, bundled=bundled)


def _run_mali_scalarizer_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_SCALARIZER)
    return run_mali_scalarizer(ir_text)


def _run_mali_sink_eos_dispatch(ir_text: str) -> tuple[str, bool]:
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS)
    return _run_mali_sink_eos_intrinsics(ir_text)


def _run_mali_find_best_block_fragment(ir_text: str) -> tuple[str, bool]:
    """Run Mali::MaliFindBestBlockFragment via C++ LLVM 15 NewPM, with Python fallback."""
    if _use_pyllvm_newpm():
        return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT)
    ir1, ch1 = run_mali_find_best_block(ir_text)
    ir2, ch2 = run_mali_hoist_atest(ir1)
    return ir2, (ch1 or ch2)


def _run_mali_pre_dispatch(ir_text: str) -> tuple[str, bool]:
    """Dispatch MaliPRE to native C++ pyllvm MaliPREPass."""
    from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_PRE
    from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_PRE)


def _run_mali_index_allocation_dispatch(ir_text: str) -> tuple[str, bool]:
    """Dispatch MaliIndexAllocation to native C++ pyllvm MaliIndexAllocationPass."""
    from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_INDEX_ALLOCATION
    from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_INDEX_ALLOCATION)


def _run_mali_per_fragment_dispatch(ir_text: str) -> tuple[str, bool]:
    """Dispatch MaliPerFragment to native C++ pyllvm MaliPerFragmentPass."""
    from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_PER_FRAGMENT
    from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_PER_FRAGMENT)


def _run_mali_alpha_info_dispatch(ir_text: str) -> tuple[str, bool]:
    """Dispatch MaliAlphaInfo to native C++ pyllvm MaliAlphaInfoPass."""
    from mali_r54p3_cmpbe.pyllvm.ffi import PYLLVM_NEWPM_MALI_ALPHA_INFO
    from mali_r54p3_cmpbe.pyllvm.passes import run_newpm_pass_llvm15
    return run_newpm_pass_llvm15(ir_text, PYLLVM_NEWPM_MALI_ALPHA_INFO)


NEWPM_PASS_REGISTRY: dict[str, NewPMPassFn] = {
    "MaliExpandLibCallsEarly": _noop_pass,
    "MaliMemDeps": _noop_pass,
    "mali-simplifycfg": _run_mali_simplifycfg_dispatch,
    "mali-latesimplifycfg": _run_mali_late_simplifycfg_dispatch,
    "MaliScalarizer": _run_mali_scalarizer_dispatch,
    "DCEPass": _run_dce_dispatch,
    "ADCEPass": _run_adce_dispatch,
    "MaliPRE": _run_mali_pre_dispatch,
    "GVNPass": _run_gvn_dispatch,
    "EarlyCSEPass": _run_early_cse_dispatch,
    "MaliInvariantContract": _run_mali_invariant_contract_dispatch,
    "MaliRemoveFastMathFlags": _noop_pass,
    "MaliTexGatherOptimize": _noop_pass,
    "MaliOptimizeNode": _run_mali_optimize_node_dispatch,
    "MaliIC": run_mali_ic,
    "SeparateConstOffsetFromGEPPass": _noop_pass,
    "MaliOptimizeDiscard": _run_mali_optimize_discard_dispatch,
    "mali-loop-schedule": _run_mali_loop_schedule_dispatch,
    "IndVarSimplifyPass": _run_indvar_simplify_pass,
    "LICMPass": _run_licm_dispatch,
    "LoopDeletionPass": _run_loop_deletion_dispatch,
    "LoopUnrollPass": _run_loop_unroll_dispatch,
    "MaliTripcountTracking": _run_mali_indvar_simplify_dispatch,
    "SimplifyCFGPass": _run_simplifycfg_std_dispatch,
    "MaliRangeOptimize": _run_mali_range_optimize_dispatch,
    "MaliPilotShader": _run_mali_pilot_shader_dispatch,
    "MaliIDVSVariants": _noop_pass,
    "MaliDeadVectorElementRemoval": _noop_pass,
    "SROAPass": _run_sroa_dispatch,
    "MaliIndexAllocation": _run_mali_index_allocation_dispatch,
    "mali-sink-eos-intrinsics": _run_mali_sink_eos_dispatch,
    "mali-expand-lib-calls": _noop_pass,
    "MaliFindBestBlock": _run_mali_find_best_block_dispatch,
    "MaliFindBestBlockFragment": _run_mali_find_best_block_fragment,
    "DSEPass": _run_dse_dispatch,
    "MaliUniformAllocation": _run_mali_uniform_allocation_dispatch,
    "MaliLoadStoreVectorizer": _run_mali_load_store_vectorizer_dispatch,
    "MaliIncreaseAlignment": _run_mali_increase_alignment_dispatch,
    "JumpThreadingPass": _run_jump_threading_dispatch,
    "MaliOptimizeBarrier": _run_mali_optimize_barrier_dispatch,
    "ValhallSIMDConv": _run_valhall_simd_conv_dispatch,
    "MaliSplitSelects": _noop_pass,
    "SLPVectorizerPass": _noop_pass,
    "SinkingPass": _run_sinking_dispatch,
    "MaliPerFragment": _run_mali_per_fragment_dispatch,
    "ValhallPromotePrecision": _run_valhall_promote_precision_dispatch,
    "MaliAlphaInfo": _run_mali_alpha_info_dispatch,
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

    has_jt = "JumpThreadingPass" in seq
    has_dse = "DSEPass" in seq
    has_scfg = "SimplifyCFGPass" in seq
    has_indvars = "IndVarSimplifyPass" in seq
    has_licm = "LICMPass" in seq
    has_inv_contract = "MaliInvariantContract" in seq
    has_range_opt = "MaliRangeOptimize" in seq
    has_fbb = ("MaliFindBestBlock" in seq) or ("MaliFindBestBlockFragment" in seq)
    has_mali_pre = "MaliPRE" in seq
    has_vpp = "ValhallPromotePrecision" in seq

    for pname in seq:
        occ = occ_counts.get(pname, 0) + 1
        occ_counts[pname] = occ
        if pname == "MaliOptimizeNode" and occ_counts.get("MaliLoadStoreVectorizer", 0) >= 1 and not has_jt:
            cur_ir, _jt_ch = run_jump_threading(cur_ir)
        elif pname == "MaliOptimizeNode" and occ == 2 and not has_scfg and not has_indvars:
            cur_ir, _jt_ch = run_mali_simplifycfg(cur_ir, allow_speculate=False)
            cur_ir, _iv_ch = run_mali_indvar_simplify(cur_ir)
            _jt_ch = _jt_ch or _iv_ch
        elif pname == "GVNPass" and occ == 2:
            if _use_pyllvm_newpm():
                cur_ir, _jt_ch = run_newpm_pass_llvm15(cur_ir, PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING)
            elif not has_dse:
                cur_ir, _jt_ch = run_eliminate_dead_stores(cur_ir)
            else:
                _jt_ch = False
        elif pname == "MaliIC" and occ == 2:
            _jt_ch = False
            if not has_scfg:
                cur_ir, _jt_ch = run_mali_simplifycfg(cur_ir)
            if not has_vpp:
                cur_ir, _vpp_ch = _run_valhall_promote_precision_dispatch(cur_ir)
                _jt_ch = _jt_ch or _vpp_ch
        elif pname == "MaliPilotShader" and occ == 1 and occ_counts.get("LoopUnrollPass", 0) >= 1 and occ_counts.get("MaliIC", 0) < 2 and not has_scfg:
            cur_ir, _jt_ch = run_mali_simplifycfg(cur_ir, allow_hoist=False)
        elif pname == "MaliUniformAllocation" and not has_fbb:
            cur_ir, _jt_ch = run_mali_hoist_atest(cur_ir)
        else:
            _jt_ch = False
        fn = NEWPM_PASS_REGISTRY.get(pname, _noop_pass)
        if pname == "MaliIC":
            cur_ir, changed = run_mali_ic(cur_ir, after_pilot=occ_counts.get("MaliPilotShader", 0) >= 1)
        elif pname == "MaliTexGatherOptimize" and not has_inv_contract:
            cur_ir, changed = run_mali_invariant_contract(cur_ir)
        elif pname == "IndVarSimplifyPass":
            if _use_pyllvm_newpm():
                cur_ir, changed = run_newpm_pass_llvm15(cur_ir, PYLLVM_NEWPM_INDVAR_SIMPLIFY, loop_index=occ - 1)
            elif has_licm:
                cur_ir, changed = run_loop_unroll_and_indvars(cur_ir, mode="indvars", loop_index=occ - 1)
            else:
                cur_ir, changed = _run_indvar_simplify_pass(cur_ir)
        elif pname == "LICMPass":
            if _use_pyllvm_newpm():
                cur_ir, changed = run_newpm_pass_llvm15(cur_ir, PYLLVM_NEWPM_LICM, loop_index=occ - 1)
            else:
                cur_ir, changed = run_loop_unroll_and_indvars(cur_ir, mode="licm", loop_index=occ - 1)
        elif pname == "LoopDeletionPass":
            if _use_pyllvm_newpm():
                cur_ir, changed = run_newpm_pass_llvm15(cur_ir, PYLLVM_NEWPM_LOOP_DELETION, loop_index=occ - 1)
            else:
                changed = False
        elif pname == "LoopUnrollPass":
            if _use_pyllvm_newpm():
                cur_ir, changed = run_newpm_pass_llvm15(cur_ir, PYLLVM_NEWPM_LOOP_UNROLL)
            elif not has_indvars:
                cur_ir, changed = run_loop_unroll_and_indvars(cur_ir)
            else:
                cur_ir, ch_u = run_loop_unroll_and_indvars(cur_ir, mode="unroll")
                cur_ir, ch_m = run_mali_indvar_simplify(cur_ir)
                changed = ch_u or ch_m
        elif pname == "MaliPilotShader" and has_range_opt:
            cur_ir, changed = _run_mali_pilot_shader_dispatch(cur_ir, bundled=False)
        elif pname == "MaliUniformAllocation" and has_fbb:
            cur_ir, changed = _run_mali_uniform_allocation_dispatch(cur_ir, bundled=False)
        elif pname == "GVNPass" and has_mali_pre:
            cur_ir, changed = _run_gvn_dispatch(cur_ir, run_pre=False)
        else:
            cur_ir, changed = fn(cur_ir)
        changed = changed or _jt_ch
        snapshots.append(
            NewPMSnapshot(pass_name=pname, occurrence=occ, ir_text=cur_ir, changed=changed)
        )
        if stop_name == pname and (stop_occ is None or stop_occ == occ):
            break

    return cur_ir, snapshots
