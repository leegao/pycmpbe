"""Layer 1: CMPBE LIR Graph Model (LIRNode, LIRBlock, LIRFunction, LIRModule)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Any, Optional


@dataclass
class LIRNode:
    uid: int
    op: str
    ty: str
    args: list[int] = field(default_factory=list)
    imm_text: Optional[str] = None
    st: int = 0
    tags: set[str] = field(default_factory=set)
    swizzle: Optional[list[int]] = None
    combine_mask: Optional[list[int]] = None
    const_lanes: Optional[list[int]] = None
    phi_preds: Optional[list[int]] = None
    cdep_srcs: list[int] = field(default_factory=list)
    cdep_uses: list[int] = field(default_factory=list)


@dataclass
class LIRBlock:
    bb_id: int
    nodes: list[LIRNode] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)
    rpo_idx: int = -1
    cond_uid: Optional[int] = None


@dataclass
class LIRFunction:
    name: str = "__start"
    blocks: list[LIRBlock] = field(default_factory=list)
    next_uid: int = 10000
    next_bb_id: int = 10
    metadata: dict[str, object] = field(default_factory=dict)

    def alloc_uid(self) -> int:
        u = self.next_uid
        self.next_uid += 1
        return u

    def block_by_id(self, bid: int) -> Optional[LIRBlock]:
        for b in self.blocks:
            if b.bb_id == bid:
                return b
        return None

    def preds_map(self) -> dict[int, list[int]]:
        pm: dict[int, list[int]] = {b.bb_id: [] for b in self.blocks}
        for b in self.blocks:
            for s in b.succs:
                if s in pm:
                    pm[s].append(b.bb_id)
        return pm

    def entry_block(self) -> Optional[LIRBlock]:
        if not self.blocks:
            return None
        pm = self.preds_map()
        roots = [b for b in self.blocks if len(pm[b.bb_id]) == 0]
        return min(roots, key=lambda b: b.bb_id) if roots else self.blocks[0]

    def rpo_blocks(self) -> list[LIRBlock]:
        """Return reachable blocks in Reverse Post-Order (mirrors 0x1d97f00 + 0x1d980c0 mode 0)."""
        entry = self.entry_block()
        if entry is None:
            return list(self.blocks)
        by_id = {b.bb_id: b for b in self.blocks}
        visited: set[int] = set()
        postorder: list[LIRBlock] = []

        def dfs(bid: int) -> None:
            stack: list[tuple[int, int]] = [(bid, 0)]
            visited.add(bid)
            while stack:
                cur_id, child_idx = stack[-1]
                cur_bb = by_id.get(cur_id)
                if cur_bb is None or child_idx >= len(cur_bb.succs):
                    stack.pop()
                    if cur_bb is not None:
                        postorder.append(cur_bb)
                    continue
                stack[-1] = (cur_id, child_idx + 1)
                nxt = cur_bb.succs[child_idx]
                if nxt not in visited and nxt in by_id:
                    visited.add(nxt)
                    stack.append((nxt, 0))

        dfs(entry.bb_id)
        rpo = list(reversed(postorder))
        # Preserve any unreachable blocks after reachable RPO blocks
        for b in self.blocks:
            if b.bb_id not in visited:
                rpo.append(b)
        return rpo

    def node_map(self) -> dict[int, tuple[LIRBlock, LIRNode]]:
        return {n.uid: (b, n) for b in self.blocks for n in b.nodes}

    def use_counts(self) -> dict[int, int]:
        uc: dict[int, int] = {}
        for b in self.blocks:
            for n in b.nodes:
                if n.st == 2:
                    continue
                for a in n.args:
                    uc[a] = uc.get(a, 0) + 1
        return uc

    def replace_all_uses(self, old_uid: int, new_uid: int) -> None:
        for b in self.blocks:
            if b.cond_uid == old_uid:
                b.cond_uid = new_uid
            for n in b.nodes:
                n.args = [new_uid if a == old_uid else a for a in n.args]

    def remove_node(self, uid: int) -> None:
        for b in self.blocks:
            b.nodes = [n for n in b.nodes if n.uid != uid]

    def sweep_st2(self) -> bool:
        """Sweep removed (st==2) nodes and cascade unused pure/read-only operands (cmpbep_node_free_unused 0x1da7700)."""
        changed = False
        cond_uids = {b.cond_uid for b in self.blocks if b.cond_uid is not None}
        while True:
            uc = self.use_counts()
            dead_nodes = [
                n for b in self.blocks for n in b.nodes
                if n.st == 2 and uc.get(n.uid, 0) == 0
            ]
            if not dead_nodes:
                break
            cand_children: set[int] = set()
            for n in dead_nodes:
                cand_children.update(n.args)
                self.remove_node(n.uid)
            changed = True
            if cand_children:
                uc2 = self.use_counts()
                nmap = self.node_map()
                for cuid in cand_children:
                    if cuid in cond_uids or uc2.get(cuid, 0) != 0:
                        continue
                    rec = nmap.get(cuid)
                    if rec is None:
                        continue
                    cn = rec[1]
                    if cn.st == 0 and cn.op not in _FREE_UNUSED_KEEP_OPS:
                        cn.st = 2
        return changed

    def compute_dominators(self) -> dict[int, set[int]]:
        entry = self.entry_block()
        all_ids = [b.bb_id for b in self.blocks]
        dom = {bid: set(all_ids) for bid in all_ids}
        if not entry:
            return dom
        pm = self.preds_map()
        dom[entry.bb_id] = {entry.bb_id}
        changed = True
        while changed:
            changed = False
            for bid in all_ids:
                if bid == entry.bb_id:
                    continue
                preds = pm.get(bid, [])
                nd = {bid} if not preds else (set.intersection(*(dom[p] for p in preds)) | {bid})
                if nd != dom[bid]:
                    dom[bid] = nd
                    changed = True
        return dom

    def canonical_dump(self) -> str:
        bb_idx_map = {b.bb_id: i for i, b in enumerate(self.blocks)}
        uid_to_num: dict[int, int] = {}
        cur = 0
        for b in self.blocks:
            for n in b.nodes:
                uid_to_num[n.uid] = cur
                cur += 1
        lines = []
        for i, b in enumerate(self.blocks):
            succ_strs = [f"bb.{bb_idx_map[s]}" for s in b.succs if s in bb_idx_map]
            if succ_strs:
                lines.append(f"  bb.{i} (id={b.bb_id}, succs=[{', '.join(succ_strs)}]):")
            else:
                lines.append(f"  bb.{i} (id={b.bb_id}):")
            for n in b.nodes:
                nid = uid_to_num[n.uid]
                parts = [f"    %{nid} = {n.op}.{n.ty}"]
                if n.imm_text is not None:
                    parts.append(n.imm_text)
                if n.args:
                    parts.append(", ".join(f"%{uid_to_num.get(a, a)}" for a in n.args))
                line = " ".join(parts)
                if n.st:
                    line += f" [st={n.st}]"
                lines.append(line)
        return "\n".join(lines)


@dataclass
class LIRModule:
    functions: list[LIRFunction] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
    variant_flags: int = 0
    passes_executed: list[str] = field(default_factory=list)

    @property
    def entry(self) -> LIRFunction:
        for fn in self.functions:
            if fn.name == "__start":
                return fn
        return self.functions[0]


# ---- Parser & Float32 Utilities ----

_BB_RE = re.compile(r"^\s*bb\.(\d+)\s+\(id=(\d+)(?:,\s*succs=\[([^\]]*)\])?\):")
_NODE_RE = re.compile(r"^\s*%(\d+)\s*=\s*([A-Za-z0-9_]+)\.([A-Za-z0-9_.]+)(?:\s+(.*))?$")

PURE_OPS = {
    "CONST", "SYMBOL", "BITCAST", "ZEXT", "SEXT", "TRUNC", "EXTRACT",
    "IADD", "ISUB", "IMUL", "FADD", "FSUB", "op_4", "op_5", "op_9",
    "AND", "OR", "XOR", "SHL", "LD_BUF_BASE", "LD_GLOBAL_ID",
    "op_49", "op_61", "op_82", "op_83", "op_85", "op_126",
}
SIDE_EFFECT_OPS = {"ST_BUF", "ST_TILE", "BLEND", "DISCARD", "ATEST", "CALL", "op_53", "ATOMIC", "BARRIER"}
DCE_PURE_OPS = PURE_OPS | {"LD_BUF", "EXTRACT_0"}
_FREE_UNUSED_KEEP_OPS = SIDE_EFFECT_OPS | {
    "PHI", "UNDEF", "ST_ATTR", "ST_VAR", "ST_IMAGE", "MEMCPY",
    "op_196", "op_200", "op_201", "op_202", "op_208", "op_209", "op_210",
    "op_216", "op_217", "op_219", "op_223", "op_236",
}

