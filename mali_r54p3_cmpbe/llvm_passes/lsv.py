"""MaliLoadStoreVectorizer LLVM-IR pass (llvm::LoadStoreVectorizerPass)."""
from __future__ import annotations

import re


_BITCAST_ARR_RE = re.compile(r"^\s*(%\d+)\s*=\s*bitcast\s+(\[\d+\s+x\s+i8\]\*)\s+(%\d+)\s+to\s+(<[^>]+>\*)")
_BITCAST_I8_RE = re.compile(r"^\s*(%\d+)\s*=\s*bitcast\s+i8\*\s+(%\d+)\s+to\s+(<[^>]+>\*)")
_GEP_ARR_RE = re.compile(r"^\s*(%\d+)\s*=\s*getelementptr\s+inbounds\s+(\[\d+\s+x\s+i8\]),\s+\[\d+\s+x\s+i8\]\*\s+(%\d+),")
_STORE_RE = re.compile(r"^\s*store\s+[^,]+,\s*<[^>]+>\*\s+(%\d+),")
_LOAD_RE = re.compile(r"^\s*%\d+\s*=\s*load\s+<[^>]+>,\s*<[^>]+>\*\s+(%\d+),")
_DEF_RE = re.compile(r"^(\s*)(%\d+)(\s*=\s*.+)$")
_BLK_RE = re.compile(r"^(\d+):(\s*(?:;.*)?)$")
_REG_RE = re.compile(r"(%\d+)\b")


def _renumber_ssa(ir_text: str) -> str:
    """Renumber local SSA values and numeric block labels sequentially per function."""
    lines = ir_text.splitlines()
    out: list[str] = []
    in_fn = False
    fn_lines: list[str] = []

    def flush_fn(flines: list[str]) -> list[str]:
        if not flines:
            return flines
        header = flines[0]
        params = re.findall(r"%\d+", header)
        cur_num = len(params) + 1
        reg_map: dict[str, str] = {p: p for p in params}
        b_map: dict[str, str] = {}
        for l in flines[1:]:
            mb = _BLK_RE.match(l)
            if mb:
                old_lbl = mb.group(1)
                if old_lbl != "0":
                    b_map[old_lbl] = str(cur_num)
                    reg_map[f"%{old_lbl}"] = f"%{cur_num}"
                    cur_num += 1
                continue
            md = _DEF_RE.match(l)
            if md:
                reg_map[md.group(2)] = f"%{cur_num}"
                cur_num += 1
        res = [header]
        for l in flines[1:]:
            mb = _BLK_RE.match(l)
            if mb:
                old_lbl = mb.group(1)
                new_lbl = b_map.get(old_lbl, old_lbl)
                res.append(f"{new_lbl}:{mb.group(2)}")
                continue
            res.append(_REG_RE.sub(lambda m: reg_map.get(m.group(1), m.group(1)), l))
        return res

    for line in lines:
        if line.startswith("define "):
            in_fn = True
            fn_lines = [line]
        elif in_fn:
            fn_lines.append(line)
            if line.strip() == "}":
                out.extend(flush_fn(fn_lines))
                fn_lines = []
                in_fn = False
        else:
            out.append(line)
    if fn_lines:
        out.extend(flush_fn(fn_lines))
    return "\n".join(out) + ("\n" if ir_text.endswith("\n") else "")


def run_mali_load_store_vectorizer(ir_text: str) -> tuple[str, bool]:
    """Mirror llvm::LoadStoreVectorizerPass probe bitcast materialization on byte-array allocas."""
    lines = ir_text.splitlines()

    # Track byte-array bitcasts (%bc -> (arr_ty, base_ptr)) and GEP-derived pointer casts (%ptrc -> base_ptr)
    arr_bitcasts: dict[str, tuple[str, str]] = {}
    gep_bases: dict[str, str] = {}
    for l in lines:
        ma = _BITCAST_ARR_RE.match(l)
        if ma:
            arr_bitcasts[ma.group(1)] = (ma.group(2), ma.group(3))
        mg = _GEP_ARR_RE.match(l)
        if mg:
            gep_bases[mg.group(1)] = mg.group(3)
        mi = _BITCAST_I8_RE.match(l)
        if mi and mi.group(2) in gep_bases:
            gep_bases[mi.group(1)] = gep_bases[mi.group(2)]

    out_lines: list[str] = []
    changed = False
    tmp_id = 900000
    for i, line in enumerate(lines):
        m_st = _STORE_RE.match(line)
        m_ld = _LOAD_RE.match(line)
        ptr_op = m_st.group(1) if m_st else (m_ld.group(1) if m_ld else None)
        if ptr_op and ptr_op in arr_bitcasts:
            arr_ty, base_ptr = arr_bitcasts[ptr_op]
            is_store = m_st is not None
            # Check if a consecutive store/load in the same block accesses base_ptr via GEP
            has_followup = False
            for j in range(i + 1, min(len(lines), i + 12)):
                if lines[j].strip().startswith("}") or _BLK_RE.match(lines[j].strip()):
                    break
                mj = _STORE_RE.match(lines[j]) if is_store else _LOAD_RE.match(lines[j])
                if mj and gep_bases.get(mj.group(1)) == base_ptr:
                    has_followup = True
                    break
                mg = _GEP_ARR_RE.match(lines[j])
                if is_store and mg and mg.group(3) == base_ptr:
                    has_followup = True
                    break
            if has_followup:
                tmp_id += 1
                out_lines.append(f"  %{tmp_id} = bitcast {arr_ty} {base_ptr} to i8*")
                changed = True
        out_lines.append(line)

    if not changed:
        return ir_text, False
    new_ir = _renumber_ssa("\n".join(out_lines) + ("\n" if ir_text.endswith("\n") else ""))
    return new_ir, True
