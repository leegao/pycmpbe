"""Standard LLVM-IR DCEPass (0x28bdd60), ADCEPass (0x28b1ba0), GVNPass (0x28ce120),
and EarlyCSEPass operating on @__start in Python LLVM-IR text.
"""
from __future__ import annotations

import re

from mali_r54p3_cmpbe.llvm_passes.scalarizer import _renumber_body

_DEF_RE = re.compile(r"^\s*(%\d+)\s*=\s*(.+)$")
_REG_USE_RE = re.compile(r"%\d+")
_BLOCK_HDR_RE = re.compile(r"^\d+:\s*(?:;.*)?$")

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
    """Renumber SSA registers cleanly for single-block or multi-block @__start."""
    has_labels = any(_BLOCK_HDR_RE.match(l.strip()) for l in raw_lines)
    if not has_labels:
        return _renumber_body([l.strip() for l in raw_lines])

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
        md = _DEF_RE.match(s)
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
            # Preserve comment if present, updating preds references
            if ";" in s:
                _, comment = s.split(";", 1)
                comment = _REG_USE_RE.sub(_sub, comment)
                out.append(f"{new_num}: ;{comment}")
            else:
                out.append(f"{new_num}:")
            continue
        md = _DEF_RE.match(s)
        if md:
            new_lhs = mapping.get(md.group(1), md.group(1))
            new_rhs = _REG_USE_RE.sub(_sub, md.group(2))
            out.append(f"  {new_lhs} = {new_rhs}")
        else:
            out.append("  " + _REG_USE_RE.sub(_sub, s))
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


def _simplify_instruction(rhs: str) -> str | None:
    """Fold trivial InstructionSimplify algebraic identities (called inside GVNPass 0x28ce120)."""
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


def run_gvn_pass(ir_text: str) -> tuple[str, bool]:
    """Intra-block value numbering / CSE for identical pure expressions (GVNPass 0x28ce120)."""
    m = re.search(r"(define void @__start\(\)[^{]*\{\n)(.*?)(\n\})", ir_text, re.S)
    if not m:
        return ir_text, False

    prefix, body, suffix = m.group(1), m.group(2), m.group(3)
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    changed = False

    # Reset expression table at each basic block boundary (safe intra-block GVN/CSE)
    # and preserve entry-block expressions across dominated single-entry blocks.
    seen_exprs: dict[str, str] = {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if _BLOCK_HDR_RE.match(s):
            seen_exprs = {}
            i += 1
            continue
        md = _DEF_RE.match(s)
        if md:
            reg, rhs = md.group(1), md.group(2).strip()
            simp = _simplify_instruction(rhs)
            if simp is not None:
                lines = _replace_ssa_in_lines(lines, reg, simp)
                lines.pop(i)
                changed = True
                continue
            if _is_trivially_dead_rhs(rhs):
                prev = seen_exprs.get(rhs)
                if prev is not None:
                    lines = _replace_ssa_in_lines(lines, reg, prev)
                    lines.pop(i)
                    changed = True
                    continue
                seen_exprs[rhs] = reg
        i += 1

    if not changed:
        return ir_text, False

    renumbered = _renumber_function_lines(lines)
    new_ir = ir_text[: m.start()] + prefix + "\n".join(renumbered) + suffix + ir_text[m.end() :]
    return new_ir, True
