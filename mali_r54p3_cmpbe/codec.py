"""Layer 1: Oracle LIR Dump Parser, IEEE-754 Float32 Hex Codec & Pass Extractor."""
from __future__ import annotations

import re
import struct
from typing import Optional

from mali_r54p3_cmpbe.ir import LIRBlock, LIRFunction, LIRModule, LIRNode, _BB_RE, _NODE_RE


def parse_f32_const(imm_text: Optional[str]) -> Optional[float]:
    m = re.search(r"\(0x([0-9a-fA-F]+)\)", imm_text or "")
    if not m:
        return None
    bits = int(m.group(1), 16) & 0xFFFFFFFF
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def format_f32_const(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    v = struct.unpack("<f", struct.pack("<I", bits))[0]
    if bits == 0x80000000:
        s = "-0"
    else:
        s = str(int(v)) if (v.is_integer() and abs(v) < 1e7) else f"{v:g}"
    return f"{s} ({hex(bits)})"


def parse_oracle_lir_dump(text: str, name: str = "__start") -> LIRModule:
    fn = LIRFunction(name=name)
    raw_blocks = []
    cur_idx, cur_id, cur_succs, cur_lines = -1, -1, [], []
    for line in text.splitlines():
        m = _BB_RE.match(line)
        if m:
            if cur_idx >= 0:
                raw_blocks.append((cur_idx, cur_id, cur_succs, cur_lines))
            cur_idx, cur_id = int(m.group(1)), int(m.group(2))
            sr = m.group(3) or ""
            cur_succs = [int(x.strip()[3:]) for x in sr.split(",") if x.strip().startswith("bb.")]
            cur_lines = []
        elif cur_idx >= 0 and line.strip().startswith("%"):
            cur_lines.append(line)
    if cur_idx >= 0:
        raw_blocks.append((cur_idx, cur_id, cur_succs, cur_lines))

    idx_to_id = {bi: bid for bi, bid, _, _ in raw_blocks}
    fn.next_bb_id = max((bid for _, bid, _, _ in raw_blocks), default=0) + 1
    max_uid = 0
    for bi, bid, succ_idxs, nlines in raw_blocks:
        bb = LIRBlock(bb_id=bid, succs=[idx_to_id[si] for si in succ_idxs if si in idx_to_id])
        for nl in nlines:
            nm = _NODE_RE.match(nl)
            if not nm:
                continue
            uid = int(nm.group(1))
            max_uid = max(max_uid, uid)
            op, ty, rest = nm.group(2), nm.group(3), (nm.group(4) or "").strip()
            st = 0
            sm = re.search(r"\s*\[st=(\d+)\]\s*$", rest)
            if sm:
                st = int(sm.group(1))
                rest = rest[:sm.start()].strip()
            args, imm_text = [], None
            if op == "CONST":
                imm_text = rest
            elif rest:
                toks = [t.strip() for t in rest.split(",") if t.strip()]
                if all(t.startswith("%") for t in toks):
                    args = [int(t[1:]) for t in toks]
                else:
                    imm_text = rest
            bb.nodes.append(LIRNode(uid=uid, op=op, ty=ty, args=args, imm_text=imm_text, st=st))
        if len(bb.succs) == 2 and bb.cond_uid is None:
            used_in_blk = {a for x in bb.nodes if x.st != 2 for a in x.args}
            for x in reversed(bb.nodes):
                if (
                    x.st != 2
                    and not x.op.startswith(("ST_", "DISCARD", "PHI"))
                    and x.ty in ("b8", "b16", "b32", "i1")
                    and x.uid not in used_in_blk
                ):
                    bb.cond_uid = x.uid
                    break
        fn.blocks.append(bb)
    fn.next_uid = max_uid + 100
    return LIRModule(functions=[fn])




def extract_oracle_pass_dump(stdout: str, target_pass: str, occurrence: int = 1) -> Optional[str]:
    seen, cap, buf = 0, False, []
    for line in stdout.splitlines():
        m = re.match(r"=== \[CMPBE LIR PASS #\d+: ([^\]]+)\]", line)
        if m:
            if cap:
                break
            if m.group(1) == target_pass:
                seen += 1
                if seen == occurrence:
                    cap = True
            continue
        if line.startswith("=== [STAGE:"):
            if cap:
                break
        if cap:
            buf.append(line)
    return "\n".join(buf) if buf else None

