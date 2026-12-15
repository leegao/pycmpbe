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
_AS1_GEP_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*getelementptr\s+(?:inbounds\s+)?i8,\s*i8\s+addrspace\(1\)\*\s+(%\d+),\s*i64\s+(-?\d+)\s*$"
)
_AS1_BC_32_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*bitcast\s+i8\s+addrspace\(1\)\*\s+(%\d+)\s+to\s+(float|i32)\s+addrspace\(1\)\*\s*$"
)
_AS1_LOAD_32_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*load\s+(float|i32),\s*(float|i32)\s+addrspace\(1\)\*\s+(%\d+),\s*align\s+(\d+)(?:,\s*!.*)?\s*$"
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
                    # Deduplicate identical same-offset ld.uniform.f32 loads in the same block
                    # (MaliVectorizer::mergeLS 0x2478fb0).
                    sole_off = chunk_offs[0]
                    occs = off_map[sole_off]
                    if len(occs) >= 2:
                        keep_reg = occs[0][1]
                        for dup_li, dup_reg in occs[1:]:
                            repls[dup_reg] = keep_reg
                            remove_idx.add(dup_li)
                        changed = True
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



def _vectorize_as1_loads_in_block(
    blk_lines: list[str],
    tmp_counter: list[int],
    fn_use_counts: dict[str, int],
) -> tuple[list[str], dict[str, str], bool]:
    """Mirror MaliVectorizer::mergeLS (0x2478fb0) + mergeSubrange (0x247b2c0)
    for contiguous constant-offset addrspace(1) GEP + bitcast + load float chains.
    """
    gep_info: dict[str, tuple[int, str, int]] = {}  # gep_reg -> (line_idx, base_reg, offset)
    bc_info: dict[str, tuple[int, str, str]] = {}   # bc_reg -> (line_idx, ptr_reg, elem_ty)

    # Groups: (base_reg, align) -> {offset: [(load_idx, load_reg, bc_idx, bc_reg, gep_idx, gep_reg, elem_ty), ...]}
    groups: dict[tuple[str, int], dict[int, list[tuple[int, str, int, str, int, str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    mem_barriers: list[int] = []

    for i, line in enumerate(blk_lines):
        mg = _AS1_GEP_RE.match(line)
        if mg:
            gep_info[mg.group(1)] = (i, mg.group(2), int(mg.group(3)))
            continue
        mb = _AS1_BC_32_RE.match(line)
        if mb:
            bc_info[mb.group(1)] = (i, mb.group(2), mb.group(3))
            continue
        ml = _AS1_LOAD_32_RE.match(line)
        if ml and ml.group(2) == ml.group(3):
            ld_reg, elem_ty, bc_reg, align = ml.group(1), ml.group(2), ml.group(4), int(ml.group(5))
            if bc_reg in bc_info:
                bc_idx, ptr_reg, _ = bc_info[bc_reg]
                if ptr_reg in gep_info:
                    gep_idx, base_reg, off = gep_info[ptr_reg]
                    groups[(base_reg, align)][off].append((i, ld_reg, bc_idx, bc_reg, gep_idx, ptr_reg, elem_ty))
                else:
                    groups[(ptr_reg, align)][0].append((i, ld_reg, bc_idx, bc_reg, -1, ptr_reg, elem_ty))
            continue
        s = line.strip()
        if s.startswith("store ") or "@llvm.bifrost.st." in s or "@llvm.bifrost.barrier" in s:
            mem_barriers.append(i)

    if not groups:
        return blk_lines, {}, False

    insert_at: dict[int, list[str]] = {}
    remove_idx: set[int] = set()
    repls: dict[str, str] = {}
    changed = False

    for (base_reg, align), off_map in groups.items():
        sorted_offs = sorted(off_map.keys())
        # Group into runs allowing contiguous 4-byte steps or a single 4-byte gap (8-byte step)
        # when the resulting span stays within 4 lanes (16 bytes).
        runs: list[list[int]] = []
        off_set = set(sorted_offs)
        for off in sorted_offs:
            if runs and off == runs[-1][-1] + 4:
                runs[-1].append(off)
            elif (
                runs
                and len(runs[-1]) == 1
                and runs[-1][0] % 16 == 0
                and (runs[-1][0] - 8) not in off_set
                and off == runs[-1][-1] + 8
                and (off + 4) not in off_set
                and (off + 8) not in off_set
            ):
                runs[-1].append(off)
            else:
                runs.append([off])

        for run in runs:
            pos = 0
            while pos < len(run):
                # Take up to 4 lanes of span starting at run[pos]
                base_off = run[pos]
                end = pos
                while end < len(run) and (run[end] - base_off) // 4 + 1 <= 4:
                    end += 1
                chunk_offs = run[pos:end]
                pos = end
                if len(chunk_offs) < 2:
                    continue

                all_entries = [e for off in chunk_offs for e in off_map[off]]
                earliest_ld = min(e[0] for e in all_entries)
                latest_ld = max(e[0] for e in all_entries)
                # Abort if any store/barrier sits between earliest and latest load
                if any(earliest_ld < mb < latest_ld for mb in mem_barriers):
                    continue

                n = (chunk_offs[-1] - base_off) // 4 + 1
                vec_elem_ty = "i32" if any(e[6] == "i32" for e in all_entries) else "float"
                first_off_entry = off_map[base_off][0]
                _, _, _, _, gep0_idx, gep0_reg, _ = first_off_entry

                emitted: list[str] = []
                if gep0_idx == -1:
                    ptr_for_bc = gep0_reg
                elif gep0_idx < earliest_ld:
                    ptr_for_bc = gep0_reg
                else:
                    ptr_for_bc = f"%_lsv_{tmp_counter[0]}"
                    tmp_counter[0] += 1
                    emitted.append(
                        f"  {ptr_for_bc} = getelementptr i8, i8 addrspace(1)* {base_reg}, i64 {base_off}"
                    )

                bc_vec_reg = f"%_lsv_{tmp_counter[0]}"
                tmp_counter[0] += 1
                vec_reg = f"%_lsv_{tmp_counter[0]}"
                tmp_counter[0] += 1
                emitted.append(
                    f"  {bc_vec_reg} = bitcast i8 addrspace(1)* {ptr_for_bc} to <{n} x {vec_elem_ty}> addrspace(1)*"
                )
                _all_inv = all(
                    "!invariant.load" in blk_lines[ld_idx]
                    for lane in range(n)
                    if (base_off + lane * 4) in off_map
                    for ld_idx, *_ in off_map[base_off + lane * 4]
                )
                _inv_md = ", !invariant.load !0" if _all_inv else ""
                emitted.append(
                    f"  {vec_reg} = load <{n} x {vec_elem_ty}>, <{n} x {vec_elem_ty}> addrspace(1)* {bc_vec_reg}, align {align}{_inv_md}"
                )

                for lane in range(n - 1, -1, -1):
                    off = base_off + lane * 4
                    if off not in off_map:
                        continue
                    for ld_idx, ld_reg, bc_idx, bc_reg, g_idx, g_reg, elem_ty in reversed(off_map[off]):
                        ext_reg = f"%_lsv_{tmp_counter[0]}"
                        tmp_counter[0] += 1
                        emitted.append(f"  {ext_reg} = extractelement <{n} x {vec_elem_ty}> {vec_reg}, i64 {lane}")
                        if elem_ty != vec_elem_ty:
                            bc_lane_reg = f"%_lsv_{tmp_counter[0]}"
                            tmp_counter[0] += 1
                            emitted.append(f"  {bc_lane_reg} = bitcast {vec_elem_ty} {ext_reg} to {elem_ty}")
                            repls[ld_reg] = bc_lane_reg
                        else:
                            repls[ld_reg] = ext_reg
                        remove_idx.add(ld_idx)
                        if fn_use_counts.get(bc_reg, 0) <= 1:
                            remove_idx.add(bc_idx)
                            if g_idx != -1 and g_reg != ptr_for_bc and fn_use_counts.get(g_reg, 0) <= 1:
                                remove_idx.add(g_idx)

                insert_at.setdefault(earliest_ld, []).extend(emitted)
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


_AS3_CONST_STORE_RE = re.compile(
    r"^\s*store\s+(float|i32)\s+([^,]+),\s*(float|i32)\s+addrspace\(3\)\*\s+"
    r"bitcast\s*\(i8\s+addrspace\(3\)\*\s+getelementptr\s+inbounds\s*"
    r"\((\[\d+\s+x\s+i8\]),\s*\[\d+\s+x\s+i8\]\s+addrspace\(3\)\*\s+(@[^,]+),\s*"
    r"i(?:32|64)\s+0,\s*i64\s+(\d+)\)\s+to\s+(?:float|i32)\s+addrspace\(3\)\*\),\s*align\s+(\d+)(?:,\s*!.*)?\s*$"
)


def _vectorize_as0_alloca_stores_in_block(
    blk_lines: list[str],
    tmp_counter: list[int],
    fn_use_counts: dict[str, int],
) -> tuple[list[str], bool]:
    """Vectorize contiguous addrspace(0) alloca `[N x i8]*` scalar float/i32 stores.

    Mirrors MaliVectorizer::mergeLS (0x2478fb0) on `alloca [N x i8]`:
    - Recognizes `bitcast [N x i8]* %base to float*` (offset 0) and
      `getelementptr inbounds [N x i8], [N x i8]* %base, i64 0, i64 OFF` + `bitcast i8* to float*`.
    - Groups contiguous 4-byte-strided runs of length 2..4 (splitting at max width 4),
      emits `bitcast [N x i8]* %base to i8*` (reusing an existing one if present),
      and emits `insertelement <W x ty>` + `getelementptr i8` (when base_off != 0) +
      `bitcast i8* to <W x ty>*` + `store <W x ty>` at the latest store in each run.
    """
    _bc_arr_to_i8_re = re.compile(
        r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(\[\d+\s+x\s+i8\]\*)\s+(%[a-zA-Z0-9_.]+)\s+to\s+i8\*$"
    )
    _bc_arr_to_el_re = re.compile(
        r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+(\[\d+\s+x\s+i8\]\*)\s+(%[a-zA-Z0-9_.]+)\s+to\s+(float|i32)\*$"
    )
    _gep_arr_off_re = re.compile(
        r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*getelementptr(?:\s+inbounds)?\s+\[\d+\s+x\s+i8\],\s*(\[\d+\s+x\s+i8\]\*)\s+(%[a-zA-Z0-9_.]+),\s*i64\s+0,\s*i64\s+(\d+)$"
    )
    _bc_i8_to_el_re = re.compile(
        r"^\s*(%[a-zA-Z0-9_.]+)\s*=\s*bitcast\s+i8\*\s+(%[a-zA-Z0-9_.]+)\s+to\s+(float|i32)\*$"
    )
    _st_el_re = re.compile(
        r"^\s*store\s+(float|i32)\s+([^,]+),\s*(float|i32)\*\s+(%[a-zA-Z0-9_.]+),\s*align\s+(\d+)(.*)$"
    )

    arr_i8_bc: dict[str, str] = {}  # base -> i8* reg
    gep_info: dict[str, tuple[int, str, str, int]] = {}  # gep_reg -> (li, arr_ty, base, off)
    ptr_info: dict[str, tuple[int, Optional[int], str, str, int, str]] = {}  # ptr_reg -> (bc_li, gep_li, arr_ty, base, off, el_ty)

    # (store_li, bc_li, gep_li, arr_ty, base, off, el_ty, val, align, tail, ptr_reg, gep_reg)
    stores: list[tuple[int, int, Optional[int], str, str, int, str, str, int, str, str, Optional[str]]] = []

    for li, ln in enumerate(blk_lines):
        m = _bc_arr_to_i8_re.match(ln)
        if m:
            arr_i8_bc.setdefault(m.group(3), m.group(1))
            continue
        m = _gep_arr_off_re.match(ln)
        if m:
            gep_info[m.group(1)] = (li, m.group(2), m.group(3), int(m.group(4)))
            continue
        m = _bc_arr_to_el_re.match(ln)
        if m:
            ptr_info[m.group(1)] = (li, None, m.group(2), m.group(3), 0, m.group(4))
            continue
        m = _bc_i8_to_el_re.match(ln)
        if m and m.group(2) in gep_info:
            gli, aty, base, off = gep_info[m.group(2)]
            ptr_info[m.group(1)] = (li, gli, aty, base, off, m.group(3))
            continue
        m = _st_el_re.match(ln)
        if m and m.group(1) == m.group(3) and m.group(4) in ptr_info:
            bc_li, gli, aty, base, off, el_ty = ptr_info[m.group(4)]
            if el_ty == m.group(1):
                gep_reg = None
                if gli is not None:
                    gm = _gep_arr_off_re.match(blk_lines[gli])
                    if gm:
                        gep_reg = gm.group(1)
                stores.append((li, bc_li, gli, aty, base, off, el_ty, m.group(2).strip(), int(m.group(5)), m.group(6), m.group(4), gep_reg))

    if len(stores) < 2:
        return blk_lines, False

    # Check if there are any loads/calls with memory side effects in the block (conservative: check for loads from the same base)
    # Group by (base, el_ty)
    by_base: dict[tuple[str, str], list] = defaultdict(list)
    for st in stores:
        by_base[(st[4], st[6])].append(st)

    drop_lines: set[int] = set()
    insert_at: dict[int, list[str]] = defaultdict(list)
    changed = False

    for (base, el_ty), group in by_base.items():
        if len(group) < 2:
            continue
        # Index by offset (keep first store per offset; if duplicate offsets exist, bail on this base)
        by_off: dict[int, tuple] = {}
        dup = False
        for st in group:
            if st[5] in by_off:
                dup = True
                break
            by_off[st[5]] = st
        if dup:
            continue
        offs = sorted(by_off.keys())
        # Partition into maximal contiguous 4-byte runs, chunked to <= 4
        runs: list[list[int]] = []
        cur_run = [offs[0]]
        for o in offs[1:]:
            if o == cur_run[-1] + 4 and len(cur_run) < 4:
                cur_run.append(o)
            else:
                if len(cur_run) >= 2:
                    runs.append(cur_run)
                cur_run = [o]
        if len(cur_run) >= 2:
            runs.append(cur_run)
        if not runs:
            continue

        # Ensure an i8* bitcast exists for `base`
        i8_reg = arr_i8_bc.get(base)
        if i8_reg is None:
            # Create at the earliest store's bitcast line
            first_st = min(group, key=lambda x: x[0])
            tmp_counter[0] += 1
            i8_reg = f"%_lsv_a0i8_{tmp_counter[0]}"
            insert_at[first_st[1]].append(f"  {i8_reg} = bitcast {first_st[3]} {base} to i8*")
            arr_i8_bc[base] = i8_reg

        for run in runs:
            # Check no load between min_li and max_li in this block
            sts = [by_off[o] for o in run]
            min_li = min(s[0] for s in sts)
            max_li = max(s[0] for s in sts)
            if any("= load " in blk_lines[k] for k in range(min_li + 1, max_li)):
                continue
            w = len(run)
            base_off = run[0]
            base_align = sts[0][8]
            tail = sts[-1][9]
            emit_lines: list[str] = []
            prev_v = "undef"
            for lane, st in enumerate(sts):
                tmp_counter[0] += 1
                vr = f"%_lsv_a0v_{tmp_counter[0]}"
                emit_lines.append(f"  {vr} = insertelement <{w} x {el_ty}> {prev_v}, {el_ty} {st[7]}, i32 {lane}")
                prev_v = vr
            if base_off == 0:
                ptr_i8 = i8_reg
            else:
                tmp_counter[0] += 1
                ptr_i8 = f"%_lsv_a0g_{tmp_counter[0]}"
                emit_lines.append(f"  {ptr_i8} = getelementptr i8, i8* {i8_reg}, i64 {base_off}")
            tmp_counter[0] += 1
            vec_ptr = f"%_lsv_a0p_{tmp_counter[0]}"
            emit_lines.append(f"  {vec_ptr} = bitcast i8* {ptr_i8} to <{w} x {el_ty}>*")
            emit_lines.append(f"  store <{w} x {el_ty}> {prev_v}, <{w} x {el_ty}>* {vec_ptr}, align {base_align}{tail}")
            insert_at[max_li].extend(emit_lines)
            for st in sts:
                drop_lines.add(st[0])
                if fn_use_counts.get(st[10], 0) <= 1:
                    drop_lines.add(st[1])
                if st[2] is not None and st[11] is not None and fn_use_counts.get(st[11], 0) <= 1:
                    drop_lines.add(st[2])
            changed = True

    if not changed:
        return blk_lines, False

    out: list[str] = []
    for li, ln in enumerate(blk_lines):
        if li in insert_at:
            out.extend(insert_at[li])
        if li not in drop_lines:
            out.append(ln)
    return out, True


def _vectorize_as3_const_stores_in_block(
    blk_lines: list[str],
    tmp_counter: list[int],
) -> tuple[list[str], bool]:
    """Mirror MaliVectorizer::mergeLS (0x2478fb0) for contiguous constant-expression
    addrspace(3) GEP stores (`store float %v, float addrspace(3)* bitcast (gep ...)`).
    """
    groups: dict[tuple[str, str, str, int], dict[int, list[tuple[int, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    barriers: list[int] = []
    for i, line in enumerate(blk_lines):
        ms = _AS3_CONST_STORE_RE.match(line)
        if ms and ms.group(1) == ms.group(3):
            ty, val_s, arr_ty, gname, off, align = (
                ms.group(1),
                ms.group(2).strip(),
                ms.group(4),
                ms.group(5).strip(),
                int(ms.group(6)),
                int(ms.group(7)),
            )
            groups[(ty, arr_ty, gname, align)][off].append((i, val_s))
            continue
        s = line.strip()
        if "load " in s and "addrspace(3)" in s or "@llvm.bifrost.barrier" in s:
            barriers.append(i)

    if not groups:
        return blk_lines, False

    insert_at: dict[int, list[str]] = {}
    remove_idx: set[int] = set()
    changed = False

    for (ty, arr_ty, gname, align), off_map in groups.items():
        sorted_offs = sorted(off_map.keys())
        runs: list[list[int]] = []
        for off in sorted_offs:
            if len(off_map[off]) != 1:
                continue
            if runs and off == runs[-1][-1] + 4:
                runs[-1].append(off)
            else:
                runs.append([off])

        for run in runs:
            pos = 0
            while pos < len(run):
                rem = len(run) - pos
                chunk_len = 4 if rem >= 4 else rem
                chunk_offs = run[pos : pos + chunk_len]
                pos += chunk_len
                if len(chunk_offs) < 2:
                    continue
                entries = [off_map[o][0] for o in chunk_offs]
                earliest = min(e[0] for e in entries)
                latest = max(e[0] for e in entries)
                if any(earliest < b < latest for b in barriers):
                    continue
                n = len(chunk_offs)
                base_off = chunk_offs[0]
                emitted: list[str] = []
                cur_vec = "undef"
                for lane, (st_i, val_s) in enumerate(entries):
                    vreg = f"%_lsv_{tmp_counter[0]}"
                    tmp_counter[0] += 1
                    emitted.append(f"  {vreg} = insertelement <{n} x {ty}> {cur_vec}, {ty} {val_s}, i32 {lane}")
                    cur_vec = vreg
                    remove_idx.add(st_i)
                emitted.append(
                    f"  store <{n} x {ty}> {cur_vec}, <{n} x {ty}> addrspace(3)* "
                    f"bitcast (i8 addrspace(3)* getelementptr inbounds ({arr_ty}, {arr_ty} addrspace(3)* {gname}, i32 0, i64 {base_off}) "
                    f"to <{n} x {ty}> addrspace(3)*), align {align}"
                )
                insert_at.setdefault(latest, []).extend(emitted)
                changed = True

    if not changed:
        return blk_lines, False

    out: list[str] = []
    for i, line in enumerate(blk_lines):
        if i not in remove_idx:
            out.append(line)
        if i in insert_at:
            out.extend(insert_at[i])
    return out, True


_LD_UNIFORM_V2I16_RE = re.compile(
    r"^\s*(%\d+)\s*=\s*call\s+<2\s+x\s+i16>\s+@llvm\.bifrost\.ld\.uniform\.v2i16\(i32\s+([^,]+),\s*i32\s+(\d+),\s*i32\s+(\d+)\)$"
)


def _vectorize_overlapping_v2i16_in_block(
    blk_lines: list[str],
    tmp_counter: list[int],
) -> tuple[list[str], dict[str, str], bool]:
    """Merge overlapping @llvm.bifrost.ld.uniform.v2i16(buf, off, flg) and (buf, off+2, flg)
    into a single @llvm.bifrost.ld.uniform.v3i16(buf, off, flg) (MaliVectorizer::mergeLS 0x2478fb0).
    """
    groups: dict[tuple[str, str], dict[int, list[tuple[int, str]]]] = defaultdict(lambda: defaultdict(list))
    for i, line in enumerate(blk_lines):
        m = _LD_UNIFORM_V2I16_RE.match(line)
        if m:
            groups[(m.group(2).strip(), m.group(4).strip())][int(m.group(3))].append((i, m.group(1)))
    if not groups:
        return blk_lines, {}, False

    insert_at: dict[int, list[str]] = {}
    remove_idx: set[int] = set()
    repls: dict[str, str] = {}
    changed = False

    for (buf_s, flg_s), off_map in groups.items():
        used_offs: set[int] = set()
        for off in sorted(off_map):
            if off in used_offs or (off + 2) not in off_map or (off + 2) in used_offs:
                continue
            if len(off_map[off]) != 1 or len(off_map[off + 2]) != 1:
                continue
            li0, r0 = off_map[off][0]
            li1, r1 = off_map[off + 2][0]
            earliest = min(li0, li1)
            vec_r = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            e1 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            e2 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            i1_0 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            i1_1 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            e0 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            e1b = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            i0_0 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            i0_1 = f"%_lsv_{tmp_counter[0]}"; tmp_counter[0] += 1
            emitted = [
                f"  {vec_r} = call <3 x i16> @llvm.bifrost.ld.uniform.v3i16(i32 {buf_s}, i32 {off}, i32 {flg_s})",
                f"  {e1} = extractelement <3 x i16> {vec_r}, i64 1",
                f"  {e2} = extractelement <3 x i16> {vec_r}, i64 2",
                f"  {i1_0} = insertelement <2 x i16> undef, i16 {e1}, i32 0",
                f"  {i1_1} = insertelement <2 x i16> {i1_0}, i16 {e2}, i32 1",
                f"  {e0} = extractelement <3 x i16> {vec_r}, i64 0",
                f"  {e1b} = extractelement <3 x i16> {vec_r}, i64 1",
                f"  {i0_0} = insertelement <2 x i16> undef, i16 {e0}, i32 0",
                f"  {i0_1} = insertelement <2 x i16> {i0_0}, i16 {e1b}, i32 1",
            ]
            repls[r1] = i1_1
            repls[r0] = i0_1
            remove_idx.add(li0)
            remove_idx.add(li1)
            insert_at.setdefault(earliest, []).extend(emitted)
            used_offs.add(off)
            used_offs.add(off + 2)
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

        fn_use_counts: dict[str, int] = defaultdict(int)
        for ln in body:
            md = _DEF_RE.match(ln)
            rhs = md.group(3) if md else ln
            for tok in _REG_RE.findall(rhs):
                fn_use_counts[tok] += 1

        fn_changed = False
        all_repls: dict[str, str] = {}
        new_body: list[str] = []
        for blk in blocks:
            nblk, brepls, bch = _vectorize_uniform_loads_in_block(blk, tmp_counter)
            if bch:
                fn_changed = True
                all_repls.update(brepls)
            nblk2, brepls2, bch2 = _vectorize_as1_loads_in_block(nblk, tmp_counter, fn_use_counts)
            if bch2:
                fn_changed = True
                all_repls.update(brepls2)
            nblk3, bch3 = _vectorize_as3_const_stores_in_block(nblk2, tmp_counter)
            if bch3:
                fn_changed = True
            nblk4, brepls4, bch4 = _vectorize_overlapping_v2i16_in_block(nblk3, tmp_counter)
            if bch4:
                fn_changed = True
                all_repls.update(brepls4)
            nblk5, bch5 = _vectorize_as0_alloca_stores_in_block(nblk4, tmp_counter, fn_use_counts)
            if bch5:
                fn_changed = True
            new_body.extend(nblk5)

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
