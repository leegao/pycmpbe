"""Standard LLVM-IR DCEPass (0x28bdd60), ADCEPass (0x28b1ba0), GVNPass (0x28ce120),
and EarlyCSEPass operating on @__start in Python LLVM-IR text.
"""
from __future__ import annotations

import re

_DEF_RE = re.compile(r"^\s*(%\d+)\s*=\s*(.+)$")
_REG_USE_RE = re.compile(r"%\d+")
_BLOCK_HDR_RE = re.compile(r"^\d+:\s*(?:;.*)?$")
_BITCAST_RE = re.compile(r"^bitcast\s+(.+?)\s+(%\d+)\s+to\s+(.+)$")
_UNCOND_BR_RE = re.compile(r"^br\s+label\s+%(\d+)$")
_COND_BR_RE = re.compile(r"^br\s+i1\s+(%\d+),\s*label\s+%(\d+),\s*label\s+%(\d+)$")

_PURE_OPCODES = (
    "add ", "sub ", "mul ", "udiv ", "sdiv ", "urem ", "srem ",
    "shl ", "lshr ", "ashr ", "and ", "or ", "xor ",
    "fadd ", "fsub ", "fmul ", "fdiv ", "frem ", "fneg ",
    "trunc ", "zext ", "sext ", "fptrunc ", "fpext ",
    "fptoui ", "fptosi ", "uitofp ", "sitofp ",
    "ptrtoint ", "inttoptr ", "bitcast ", "addrspacecast ",
    "icmp ", "fcmp ", "select ", "getelementptr ",
    "extractelement ", "insertelement ", "shufflevector ",
    "extractvalue ", "insertvalue ",
)

_PURE_CALL_PREFIXES = (
    "@llvm.bifrost.get.",
    "@llvm.bifrost.default.uniform.buffer",
    "@llvm.bifrost.ld.uniform.",
    "@llvm.bifrost.ld.var.",
    "@llvm.bifrost.ld.attr.",
    "@llvm.bifrost.ld.sysval.",
    "@llvm.bifrost.ld.push.const.",
    "@llvm.bifrost.ld.shader.arg.",
    "@llvm.fabs.",
    "@llvm.fma.",
    "@llvm.fmuladd.",
    "@llvm.minnum.",
    "@llvm.maxnum.",
    "@llvm.floor.",
    "@llvm.ceil.",
    "@llvm.trunc.",
    "@llvm.rint.",
    "@llvm.sqrt.",
    "@llvm.sin.",
    "@llvm.cos.",
    "@llvm.exp2.",
    "@llvm.log2.",
    "@llvm.bitreverse.",
    "@llvm.ctpop.",
    "@llvm.ctlz.",
    "@llvm.cttz.",
    "@llvm.fshl.",
    "@llvm.fshr.",
    "@llvm.smin.",
    "@llvm.smax.",
    "@llvm.umin.",
    "@llvm.umax.",
)


def _is_trivially_dead_rhs(rhs: str) -> bool:
    if rhs.startswith(_PURE_OPCODES):
        return True
    if rhs.startswith("load ") and "!invariant.load" in rhs:
        return True
    if rhs.startswith("call ") or rhs.startswith("tail call "):
        return any(pfx in rhs for pfx in _PURE_CALL_PREFIXES)
    return False


def _replace_ssa_in_lines(lines: list[str], old_reg: str, new_val: str) -> list[str]:
    pat = re.compile(rf"(?<!\w){re.escape(old_reg)}(?!\w)")
    out: list[str] = []
    for line in lines:
        if "=" in line and line.lstrip().startswith(old_reg + " ="):
            out.append(line)
        else:
            out.append(pat.sub(new_val, line))
    return out


def _renumber_function_lines(raw_lines: list[str]) -> list[str]:
    """Two-pass SSA renumbering for single-block or multi-block @__start.

    Supports both `%123` and temporary `%_sc1` names, properly handling
    forward branch targets and PHI incoming block references.
    """
    any_reg_re = re.compile(r"%[a-zA-Z0-9_.]+")
    any_def_re = re.compile(r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*(.+)$")

    mapping: dict[str, str] = {}
    nxt = 1
    for l in raw_lines:
        s = l.strip()
        mh = _BLOCK_HDR_RE.match(s)
        if mh:
            old_lbl = "%" + s.split(":", 1)[0].strip()
            mapping[old_lbl] = f"%{nxt}"
            nxt += 1
            continue
        md = any_def_re.match(s)
        if md:
            mapping[md.group(1)] = f"%{nxt}"
            nxt += 1

    def _sub(m: re.Match[str]) -> str:
        tok = m.group(0)
        return mapping.get(tok, tok)

    out: list[str] = []
    for l in raw_lines:
        s = l.strip()
        mh = _BLOCK_HDR_RE.match(s)
        if mh:
            old_lbl = "%" + s.split(":", 1)[0].strip()
            new_num = mapping.get(old_lbl, old_lbl).lstrip("%")
            if ";" in s:
                _, comment = s.split(";", 1)
                comment = any_reg_re.sub(_sub, comment)
                out.append(f"{new_num}: ;{comment}")
            else:
                out.append(f"{new_num}:")
            continue
        md = any_def_re.match(s)
        if md:
            new_lhs = mapping.get(md.group(1), md.group(1))
            new_rhs = any_reg_re.sub(_sub, md.group(2))
            out.append(f"  {new_lhs} = {new_rhs}")
        else:
            out.append("  " + any_reg_re.sub(_sub, s))
    return out


def run_dce_pass(ir_text: str) -> tuple[str, bool]:
    """Iteratively remove trivially dead side-effect-free instructions (DCEPass 0x28bdd60)."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    changed = False

    while True:
        uses: dict[str, int] = {}
        for l in lines:
            s = l.strip()
            if _BLOCK_HDR_RE.match(s):
                continue
            md = _DEF_RE.match(s)
            rhs = md.group(2) if md else s
            for tok in _REG_USE_RE.findall(rhs):
                uses[tok] = uses.get(tok, 0) + 1

        new_lines: list[str] = []
        removed = False
        for l in lines:
            s = l.strip()
            md = _DEF_RE.match(s)
            if md and uses.get(md.group(1), 0) == 0 and _is_trivially_dead_rhs(md.group(2)):
                removed = True
                changed = True
                continue
            new_lines.append(l)
        lines = new_lines
        if not removed:
            break

    if not changed:
        return ir_text, False

    renumbered = _renumber_function_lines(lines)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True


_BINOP_SIMP_RE = re.compile(
    r"^(add|sub|mul|and|or|xor|shl|lshr|ashr)(?:\s+(?:nuw|nsw|exact))*\s+(i\d+)\s+([^,]+),\s*(.+)$"
)


def _simplify_instruction(
    rhs: str,
    bitcast_map: dict[str, tuple[str, str, str]] | None = None,
) -> str | None:
    """Fold trivial InstructionSimplify algebraic identities (called inside GVNPass 0x28ce120)."""
    mbc = _BITCAST_RE.match(rhs)
    if mbc:
        src_ty, src_reg, dst_ty = mbc.group(1).strip(), mbc.group(2).strip(), mbc.group(3).strip()
        if src_ty == dst_ty:
            return src_reg
        if bitcast_map is not None and src_reg in bitcast_map:
            orig_ty, orig_reg, mid_ty = bitcast_map[src_reg]
            if orig_ty == dst_ty and mid_ty == src_ty:
                return orig_reg
        return None

    mb = _BINOP_SIMP_RE.match(rhs)
    if not mb:
        return None
    op, ty, lhs, r = mb.group(1), mb.group(2), mb.group(3).strip(), mb.group(4).strip()
    if op == "mul":
        if lhs == "1":
            return r
        if r == "1":
            return lhs
        if lhs == "0" or r == "0":
            return "0"
    elif op == "add":
        if lhs == "0":
            return r
        if r == "0":
            return lhs
    elif op == "sub":
        if r == "0":
            return lhs
        if lhs == r:
            return "0"
    elif op == "or":
        if lhs == "0":
            return r
        if r == "0":
            return lhs
    elif op == "xor":
        if lhs == "0":
            return r
        if r == "0":
            return lhs
        if lhs == r:
            return "0"
    elif op == "and":
        if lhs == "0" or r == "0":
            return "0"
        if lhs == "-1":
            return r
        if r == "-1":
            return lhs
        if lhs == r:
            return lhs
    elif op in ("shl", "lshr", "ashr"):
        if r == "0":
            return lhs
    return None


def _compute_dominators(
    block_order: list[str],
    preds: dict[str, list[str]],
) -> dict[str, set[str]]:
    """Compute exact dominator sets for each basic block."""
    if not block_order:
        return {}
    entry = block_order[0]
    all_b = set(block_order)
    dom: dict[str, set[str]] = {entry: {entry}}
    for b in block_order[1:]:
        dom[b] = set(all_b)
    changed = True
    while changed:
        changed = False
        for b in block_order[1:]:
            ps = [p for p in preds.get(b, []) if p in dom]
            if not ps:
                new_d = {b}
            else:
                new_d = set.intersection(*(dom[p] for p in ps)) | {b}
            if new_d != dom[b]:
                dom[b] = new_d
                changed = True
    return dom


def run_gvn_pass(ir_text: str) -> tuple[str, bool]:
    """Dominator-scoped value numbering / CSE, InstructionSimplify, and edge-condition
    propagation into PHI nodes (GVNPass 0x28ce120).
    """
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    raw_lines = [l.rstrip() for l in body.splitlines() if l.strip()]

    # Split into basic blocks preserving original block headers
    blocks: list[tuple[str, str | None, list[str]]] = []
    cur_lbl = "0"
    cur_hdr: str | None = None
    cur_insns: list[str] = []
    for l in raw_lines:
        s = l.strip()
        if _BLOCK_HDR_RE.match(s):
            if cur_insns or blocks or cur_hdr is not None:
                blocks.append((cur_lbl, cur_hdr, cur_insns))
            cur_lbl = s.split(":", 1)[0].strip()
            cur_hdr = s
            cur_insns = []
        else:
            cur_insns.append(s)
    blocks.append((cur_lbl, cur_hdr, cur_insns))

    block_order = [lbl for lbl, _, _ in blocks]
    preds: dict[str, list[str]] = {lbl: [] for lbl in block_order}
    # (pred_lbl, succ_lbl) -> (cond_reg, "true"|"false")
    edge_conds: dict[tuple[str, str], tuple[str, str]] = {}
    for lbl, _, insns in blocks:
        if not insns:
            continue
        term = insns[-1]
        mu = _UNCOND_BR_RE.match(term)
        if mu:
            t = mu.group(1)
            if t in preds and lbl not in preds[t]:
                preds[t].append(lbl)
            continue
        mc = _COND_BR_RE.match(term)
        if mc:
            cond_reg, t_lbl, f_lbl = mc.group(1), mc.group(2), mc.group(3)
            if t_lbl in preds and lbl not in preds[t_lbl]:
                preds[t_lbl].append(lbl)
            if f_lbl in preds and lbl not in preds[f_lbl]:
                preds[f_lbl].append(lbl)
            if t_lbl != f_lbl:
                edge_conds[(lbl, t_lbl)] = (cond_reg, "true")
                edge_conds[(lbl, f_lbl)] = (cond_reg, "false")

    dom = _compute_dominators(block_order, preds)
    changed = False

    # Step 1: Edge-condition propagation into PHI nodes (GVN::propagateEquality)
    for b_idx, (lbl, hdr, insns) in enumerate(blocks):
        new_insns: list[str] = []
        for ins in insns:
            if "= phi i1 " in ins:
                updated = ins
                for (p_lbl, s_lbl), (cond_reg, const_val) in edge_conds.items():
                    if s_lbl != lbl:
                        continue
                    pat = re.compile(rf"\[\s*{re.escape(cond_reg)}\s*,\s*%{re.escape(p_lbl)}\s*\]")
                    if pat.search(updated):
                        updated = pat.sub(f"[ {const_val}, %{p_lbl} ]", updated)
                        changed = True
                new_insns.append(updated)
            else:
                new_insns.append(ins)
        blocks[b_idx] = (lbl, hdr, new_insns)

    # Step 2: Dominator-scoped InstructionSimplify + GVN/CSE
    # Track per-block defined pure expressions so any dominated block can reuse them.
    block_exprs: dict[str, dict[str, str]] = {lbl: {} for lbl in block_order}
    bitcast_map: dict[str, tuple[str, str, str]] = {}

    def lookup_dom_expr(cur_b: str, rhs: str) -> str | None:
        # Check current block first, then dominators in block order
        if rhs in block_exprs[cur_b]:
            return block_exprs[cur_b][rhs]
        for db in block_order:
            if db != cur_b and db in dom[cur_b] and rhs in block_exprs[db]:
                return block_exprs[db][rhs]
        return None

    def replace_all(old_reg: str, new_val: str) -> None:
        pat = re.compile(rf"(?<!\w){re.escape(old_reg)}(?!\w)")
        for idx, (bl, bh, bi) in enumerate(blocks):
            blocks[idx] = (
                bl,
                bh,
                [
                    x if ("=" in x and x.lstrip().startswith(old_reg + " =")) else pat.sub(new_val, x)
                    for x in bi
                ],
            )

    for b_idx in range(len(blocks)):
        lbl = blocks[b_idx][0]
        i = 0
        while i < len(blocks[b_idx][2]):
            s = blocks[b_idx][2][i]
            md = _DEF_RE.match(s)
            if md:
                reg, rhs = md.group(1), md.group(2).strip()
                simp = _simplify_instruction(rhs, bitcast_map)
                if simp is not None:
                    replace_all(reg, simp)
                    blocks[b_idx][2].pop(i)
                    changed = True
                    continue
                mbc = _BITCAST_RE.match(rhs)
                if mbc:
                    bitcast_map[reg] = (mbc.group(1).strip(), mbc.group(2).strip(), mbc.group(3).strip())
                if _is_trivially_dead_rhs(rhs):
                    prev = lookup_dom_expr(lbl, rhs)
                    if prev is not None:
                        replace_all(reg, prev)
                        blocks[b_idx][2].pop(i)
                        changed = True
                        continue
                    block_exprs[lbl][rhs] = reg
            i += 1

    if not changed:
        return ir_text, False

    flat: list[str] = []
    for lbl, hdr, insns in blocks:
        if hdr is not None:
            flat.append(hdr)
        flat.extend(f"  {x}" for x in insns)

    renumbered = _renumber_function_lines(flat)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
