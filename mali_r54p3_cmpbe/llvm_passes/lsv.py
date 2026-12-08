"""MaliLoadStoreVectorizer LLVM-IR pass (Mali::MaliLoadStoreVectorizer::run 0x2472b90)."""
from __future__ import annotations

import re
from collections import defaultdict


_BITCAST_ARR_RE = re.compile(r"^\s*(%\d+)\s*=\s*bitcast\s+(\[\d+\s+x\s+i8\]\*)\s+(%\d+)\s+to\s+(<[^>]+>\*)")
_BITCAST_I8_RE = re.compile(r"^\s*(%\d+)\s*=\s*bitcast\s+i8\*\s+(%\d+)\s+to\s+(<[^>]+>\*)")
_GEP_ARR_RE = re.compile(r"^\s*(%\d+)\s*=\s*getelementptr\s+inbounds\s+(\[\d+\s+x\s+i8\]),\s+\[\d+\s+x\s+i8\]\*\s+(%\d+),")
_STORE_RE = re.compile(r"^\s*store\s+[^,]+,\s*<[^>]+>\*\s+(%\d+),")
_LOAD_RE = re.compile(r"^\s*%\d+\s*=\s*load\s+<[^>]+>,\s*<[^>]+>\*\s+(%\d+),")
_LD_UNIFORM_F32_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*call\s+float\s+@llvm\.bifrost\.ld\.uniform\.f32\(i32\s+([^,]+),\s*i32\s+(\d+),\s*i32\s+(\d+)\)$"
)
_DEF_RE = re.compile(r"^(\s*)(%[a-zA-Z0-9_.]+)(\s*=\s*.+)$")
_BLK_RE = re.compile(r"^(\d+):(\s*(?:;.*)?)$")
_REG_RE = re.compile(r"(%[a-zA-Z0-9_.]+)\b")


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
                res.append(f"{new_lbl}:{_REG_RE.sub(lambda m: reg_map.get(m.group(1), m.group(1)), mb.group(2))}")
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


def _vectorize_uniform_loads_in_block(
    blk_lines: list[str],
    tmp_counter: list[int],
) -> tuple[list[str], dict[str, str], bool]:
    """Mirror MaliVectorizer::mergeLS (0x2478fb0) + mergeSubrange (0x247b2c0)
    for constant-offset @llvm.bifrost.ld.uniform.f32 loads within a basic block.
    """
    # Group loads by (buf_arg, flags_arg) -> {offset: [(line_idx, reg), ...]}
    groups: dict[tuple[str, str], dict[int, list[tuple[int, str]]]] = defaultdict(lambda: defaultdict(list))
    for i, line in enumerate(blk_lines):
        m = _LD_UNIFORM_F32_RE.match(line)
        if m:
            reg, buf_s, off_s, flg_s = m.group(1), m.group(2).strip(), int(m.group(3)), m.group(4).strip()
            groups[(buf_s, flg_s)][off_s].append((i, reg))

    if not groups:
        return blk_lines, {}, False

    insert_at: dict[int, list[str]] = {}
    remove_idx: set[int] = set()
    repls: dict[str, str] = {}
    changed = False

    for (buf_s, flg_s), off_map in groups.items():
        sorted_offs = sorted(off_map.keys())
        # Partition into maximal contiguous runs (stride = 4 bytes)
        runs: list[list[int]] = []
        for off in sorted_offs:
            if runs and off == runs[-1][-1] + 4:
                runs[-1].append(off)
            else:
                runs.append([off])

        for run in runs:
            # Split runs > 4 into chunks of 4, then remainder (2, 3, or 4; skip 1)
            pos = 0
            while pos < len(run):
                rem = len(run) - pos
                chunk_len = 4 if rem >= 4 else rem
                chunk_offs = run[pos : pos + chunk_len]
                pos += chunk_len
                if len(chunk_offs) < 2:
                    continue

                base_off = chunk_offs[0]
                n = len(chunk_offs)
                # Earliest instruction index in this block among all loads in the chunk
                all_loads = [(li, r, off) for off in chunk_offs for (li, r) in off_map[off]]
                earliest_idx = min(li for li, _, _ in all_loads)

                vec_reg = f"%_lsv_{tmp_counter[0]}"
                tmp_counter[0] += 1
                emitted = [
                    f"  {vec_reg} = call <{n} x float> @llvm.bifrost.ld.uniform.v{n}f32(i32 {buf_s}, i32 {base_off}, i32 {flg_s})"
                ]
                # Emit extractelement in descending lane order (and reverse occurrence order per lane),
                # matching LLVM IRBuilder inserting each extract immediately after VecLoad.
                for lane in range(n - 1, -1, -1):
                    off = base_off + lane * 4
                    for li, orig_reg in reversed(off_map[off]):
                        ext_reg = f"%_lsv_{tmp_counter[0]}"
                        tmp_counter[0] += 1
                        emitted.append(f"  {ext_reg} = extractelement <{n} x float> {vec_reg}, i64 {lane}")
                        repls[orig_reg] = ext_reg
                        remove_idx.add(li)

                insert_at.setdefault(earliest_idx, []).extend(emitted)
                changed = True

    if not changed:
        return blk_lines, {}, False

    out: list[str] = []
    for i, line in enumerate(blk_lines):
        if i in insert_at:
            out.extend(insert_at[i])
        if i not in remove_idx:
            out.append(line)
    return out, repls, True


def run_mali_load_store_vectorizer(ir_text: str) -> tuple[str, bool]:
    """Mirror Mali::MaliLoadStoreVectorizer::run (0x2472b90):
    1. Probe bitcast materialization on byte-array allocas.
    2. Vectorize contiguous constant-offset @llvm.bifrost.ld.uniform.f32 loads into v2f32/v3f32/v4f32.
    """
    lines = ir_text.splitlines()

    # Pass 1: byte-array alloca probe bitcasts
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

    # Pass 2: constant-offset @llvm.bifrost.ld.uniform.f32 vectorization per basic block
    final_lines: list[str] = []
    in_fn = False
    fn_buf: list[str] = []
    tmp_counter = [0]

    def _process_fn_lsv(flines: list[str]) -> tuple[list[str], bool]:
        if len(flines) < 2:
            return flines, False
        header = flines[0]
        closing = flines[-1]
        body = flines[1:-1]
        # Split body into basic blocks
        blocks: list[list[str]] = []
        cur: list[str] = []
        for ln in body:
            if _BLK_RE.match(ln.strip()) and cur:
                blocks.append(cur)
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            blocks.append(cur)

        fn_changed = False
        all_repls: dict[str, str] = {}
        new_body: list[str] = []
        for blk in blocks:
            nblk, brepls, bch = _vectorize_uniform_loads_in_block(blk, tmp_counter)
            if bch:
                fn_changed = True
                all_repls.update(brepls)
            new_body.extend(nblk)

        if not fn_changed:
            return flines, False

        if all_repls:
            new_body = [
                _REG_RE.sub(lambda m: all_repls.get(m.group(1), m.group(1)), ln)
                for ln in new_body
            ]
        return [header] + new_body + [closing], True

    for ln in out_lines:
        if ln.startswith("define "):
            in_fn = True
            fn_buf = [ln]
        elif in_fn:
            fn_buf.append(ln)
            if ln.strip() == "}":
                pfl, fch = _process_fn_lsv(fn_buf)
                if fch:
                    changed = True
                final_lines.extend(pfl)
                fn_buf = []
                in_fn = False
        else:
            final_lines.append(ln)
    if fn_buf:
        final_lines.extend(fn_buf)

    if not changed:
        return ir_text, False
    new_ir = _renumber_ssa("\n".join(final_lines) + ("\n" if ir_text.endswith("\n") else ""))
    return new_ir, True
