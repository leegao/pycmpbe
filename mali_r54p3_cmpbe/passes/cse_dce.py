"""Stage 5 CSE, DCE & Undef passes: cse_nodes, remove_dead_code, remove_undefs."""
from __future__ import annotations

from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import (
    DCE_PURE_OPS,
    LIRBlock,
    LIRFunction,
    LIRModule,
    LIRNode,
    SIDE_EFFECT_OPS,
)

# Commutative binary ops from cmpbep_is_node_commutative (libGLES_mali.so 0x1da7e80).
_COMMUTATIVE_OPS: frozenset[str] = frozenset({
    "IADD", "FADD", "IMUL", "FMUL", "AND", "OR", "XOR",
    "op_0", "op_2", "op_3", "op_5", "op_10", "op_11", "op_12",
})

# Side-effecting / memory-mutating ops excluded from pure default CSE buckets.
_CSE_SIDE_EFFECT_OPS: frozenset[str] = frozenset(SIDE_EFFECT_OPS) | frozenset({
    "op_197", "op_208", "op_209", "op_210", "op_216", "op_223", "op_231", "op_232",
})

# Ops whose hidden payload (not printed in text LIR dumps) prevents text-level CSE.
_OPAQUE_PAYLOAD_OPS: frozenset[str] = frozenset({
    "EXTRACT_0",
    "op_52",
    "op_85",
    "op_188",
    "FCMP",
    "ICMP",
})

# Max elements per CSE bucket in r54p3 cse_nodes (cmp w8, #0x64; b.ls -> 101 entries).
_BUCKET_CAP = 101
_NUM_BUCKETS = 29


def _addrspace_of(ty: str) -> int:
    """Return numeric address space from an LIR pointer type (0 if unadorned ptr32/ptr64)."""
    if ".p" in ty:
        after = ty.split(".p", 1)[1]
        digits = []
        for ch in after:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if digits:
            return int("".join(digits))
    if ty.startswith("p"):
        digits = []
        for ch in ty[1:]:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if digits:
            return int("".join(digits))
    return 0


def _bucket_for_node(node: LIRNode, uid_to_node: dict[int, LIRNode]) -> Optional[int]:
    """Map an LIR node to its r54p3 cse_nodes bucket index (0x40d302 jump table)."""
    op = node.op
    if op in ("IADD", "FADD", "ISUB", "FSUB", "op_0", "op_1"):
        return 1
    if op in ("LD_GLOBAL_ID", "op_248", "op_249", "op_250"):
        return 2
    if op == "op_183":
        return 3
    if op in ("op_214", "op_226", "op_234", "op_269", "op_270", "op_271"):
        # 0x1d61180: child 0 must have addrspace == 0 (lsr w8, #0x19; cbnz skip)
        if node.args:
            c0 = uid_to_node.get(node.args[0])
            if c0 is not None and _addrspace_of(c0.ty) != 0:
                return None
        return 4
    if op in ("op_215", "op_227", "op_235"):
        return 5
    if op in ("op_67", "LD_BUF_BASE", "LD_BUF", "op_220", "op_222", "op_239", "op_241", "op_242", "op_247"):
        return 6
    if op in ("LD_VAR", "op_211", "op_225", "op_233"):
        return 8
    if op in ("IMUL", "FMUL", "FDIV", "op_5", "op_12"):
        return 9
    if op in ("op_188", "op_191", "op_192"):
        return 10
    if op == "op_40":
        return 11

    # Default case (0x1d6138c): pure ops with 1..2 children or op_66 (vector combine).
    if op in _CSE_SIDE_EFFECT_OPS or op == "PHI":
        return None
    n_ch = len(node.args)
    if (1 <= n_ch <= 2) or op == "op_66":
        bk = 12 + n_ch
        return bk if bk < _NUM_BUCKETS else None
    return None


def _insert_after_head(bucket: list[LIRNode], node: LIRNode) -> None:
    """Match r54p3 singly-linked bucket list insertion (insert immediately after head).

    Inserting [A, B, C, D] yields [A, D, C, B], capped at 101 elements per bucket.
    """
    if len(bucket) >= _BUCKET_CAP:
        return
    if not bucket:
        bucket.append(node)
    else:
        bucket.insert(1, node)


def _list_move_up_before(
    bb: LIRBlock,
    before_node: LIRNode,
    node: LIRNode,
    uid_to_bb: dict[int, LIRBlock],
    uid_to_node: dict[int, LIRNode],
) -> None:
    """Match libGLES_mali.so list_move_up_before (0x1d9dae0).

    Moves `node` immediately before `before_node` within `bb`, then recursively
    hoists any same-BB non-PHI operand of `node` (iterated in C pred-edge /
    reverse-argument order) that currently appears after `node`.
    """
    pos_node = bb.nodes.index(node)
    pos_before = bb.nodes.index(before_node)
    if pos_node <= pos_before:
        return
    bb.nodes.pop(pos_node)
    pos_before = bb.nodes.index(before_node)
    bb.nodes.insert(pos_before, node)

    for arg_uid in reversed(node.args):
        child = uid_to_node.get(arg_uid)
        if child is None or child.op == "PHI" or uid_to_bb.get(arg_uid) is not bb:
            continue
        if bb.nodes.index(child) > bb.nodes.index(node):
            _list_move_up_before(bb, node, child, uid_to_bb, uid_to_node)


def _cmpbep_node_replace(
    fn: LIRFunction,
    old_node: LIRNode,
    new_node: LIRNode,
    uid_to_bb: dict[int, LIRBlock],
    uid_to_node: dict[int, LIRNode],
) -> None:
    """Match libGLES_mali.so cmpbep_node_replace (0x1da58e0).

    Rewrites all uses of `old_node` to `new_node`, marks `old_node` as tombstone
    (`st = 2`) if unused and removable, revives `new_node` (`st = 0`) if it was
    a tombstone and now has uses, and hoists `new_node` before its earliest
    same-BB non-PHI consumer via `_list_move_up_before`.
    """
    if old_node is new_node:
        return
    fn.replace_all_uses(old_node.uid, new_node.uid)
    uc = fn.use_counts()
    if uc.get(old_node.uid, 0) == 0 and old_node.op not in _CSE_SIDE_EFFECT_OPS:
        old_node.st = 2
    if new_node.st == 2 and uc.get(new_node.uid, 0) > 0:
        new_node.st = 0

    bb = uid_to_bb[new_node.uid]
    earliest: Optional[LIRNode] = None
    for cand in bb.nodes:
        if cand.op in ("PHI", "op_258"):
            continue
        if new_node.uid in cand.args:
            earliest = cand
            break
    if earliest is not None and bb.nodes.index(new_node) > bb.nodes.index(earliest):
        _list_move_up_before(bb, earliest, new_node, uid_to_bb, uid_to_node)


def _const_indexed_symbol(
    node: LIRNode,
    uid_to_node: dict[int, LIRNode],
    expected_addrspace: int,
) -> Optional[tuple[LIRNode, Optional[LIRNode]]]:
    """Check if `node.args[0]` is a SYMBOL (or const-indexed op_55 of a SYMBOL)
    in `expected_addrspace` (matching 0x1d60680..0x1d607e0).
    Returns `(symbol_node, op55_node_or_None)` or None.
    """
    if not node.args:
        return None
    base = uid_to_node.get(node.args[0])
    if base is None:
        return None
    if base.op == "SYMBOL":
        if _addrspace_of(base.ty) == expected_addrspace:
            return (base, None)
        return None
    if base.op == "op_55" and base.args:
        sym = uid_to_node.get(base.args[0])
        if sym is None or sym.op != "SYMBOL":
            return None
        if _addrspace_of(base.ty) != expected_addrspace:
            return None
        for idx_uid in base.args[1:]:
            idx_node = uid_to_node.get(idx_uid)
            if idx_node is None or idx_node.op != "CONST":
                return None
        return (sym, base)
    return None



def _compute_idom(fn: LIRFunction) -> dict[int, Optional[int]]:
    """Compute immediate dominators (Cooper-Harvey-Kennedy) for cross-BB CSE (0x1d6080c, 0x1d61700)."""
    entry = fn.entry_block()
    if entry is None:
        return {}
    preds = fn.preds_map()
    # Compute RPO
    visited: set[int] = set()
    postorder: list[int] = []

    def dfs(bid: int) -> None:
        if bid in visited:
            return
        visited.add(bid)
        bb = fn.block_by_id(bid)
        if bb is not None:
            for succ in bb.succs:
                dfs(succ)
        postorder.append(bid)

    dfs(entry.bb_id)
    rpo = list(reversed(postorder))
    rpo_pos = {bid: idx for idx, bid in enumerate(rpo)}
    idom: dict[int, Optional[int]] = {entry.bb_id: entry.bb_id}

    def intersect(b1: int, b2: int) -> int:
        f1, f2 = b1, b2
        while f1 != f2:
            while rpo_pos[f1] > rpo_pos[f2]:
                f1 = idom[f1]  # type: ignore[assignment]
            while rpo_pos[f2] > rpo_pos[f1]:
                f2 = idom[f2]  # type: ignore[assignment]
        return f1

    changed = True
    while changed:
        changed = False
        for bid in rpo[1:]:
            processed = [pr for pr in preds.get(bid, []) if pr in idom]
            if not processed:
                continue
            new_idom = processed[0]
            for pr in processed[1:]:
                new_idom = intersect(pr, new_idom)
            if idom.get(bid) != new_idom:
                idom[bid] = new_idom
                changed = True

    return {bid: (None if bid == entry.bb_id else parent) for bid, parent in idom.items()}


def _dominates(idom: dict[int, Optional[int]], a: int, b: int) -> bool:
    """Return True iff block `a` dominates block `b`."""
    cur: Optional[int] = b
    seen: set[int] = set()
    while cur is not None and cur not in seen:
        if cur == a:
            return True
        seen.add(cur)
        cur = idom.get(cur)
    return False


def _cse_function(fn: LIRFunction) -> bool:
    """Run the 3-phase r54p3 cse_nodes algorithm (0x1d604d0) on a single LIRFunction."""
    entry_bb = fn.entry_block()
    if entry_bb is None:
        return False

    changed = False
    uid_to_bb: dict[int, LIRBlock] = {}
    uid_to_node: dict[int, LIRNode] = {}
    # Track underlying symbol identity (C node->0x90 symbol pointer) across Phase-1 clones.
    sym_identity: dict[int, int] = {}

    for b in fn.blocks:
        for n in b.nodes:
            uid_to_bb[n.uid] = b
            uid_to_node[n.uid] = n
            if n.op == "SYMBOL":
                sym_identity[n.uid] = n.uid
    # Identify perspective-interpolation 1/w broadcasts: op_5.vNf32(LD_VAR, EXTRACT_0.vNf32(op_85.f32))
    for b in fn.blocks:
        for n in b.nodes:
            if n.op == "op_5" and n.ty.startswith("v") and len(n.args) == 2:
                lhs = uid_to_node.get(n.args[0])
                rhs = uid_to_node.get(n.args[1])
                if (
                    lhs is not None
                    and rhs is not None
                    and lhs.op == "LD_VAR"
                    and rhs.op == "EXTRACT_0"
                    and len(rhs.args) == 1
                ):
                    src_n = uid_to_node.get(rhs.args[0])
                    if src_n is not None and src_n.op == "op_85" and src_n.ty == "f32":
                        src_n.tags.add("builtin:frag_w")
                        if rhs.swizzle is None:
                            vlen = int(n.ty[1]) if len(n.ty) >= 2 and n.ty[1].isdigit() else 4
                            rhs.swizzle = [0] * vlen
            # Identify texture coordinate padding: op_189..op_196(..., EXTRACT_0.v4f32(v2f32/v3f32), ...)
            if n.op in ("op_189", "op_191", "op_192", "op_193", "op_194", "op_195", "op_196") and len(n.args) >= 3:
                coord = uid_to_node.get(n.args[2])
                if coord is not None and coord.op == "EXTRACT_0" and coord.swizzle is None and len(coord.args) == 1:
                    csrc = uid_to_node.get(coord.args[0])
                    if csrc is not None and coord.ty.startswith("v") and coord.ty[1].isdigit():
                        out_l = int(coord.ty[1])
                        in_l = int(csrc.ty[1]) if csrc.ty.startswith("v") and csrc.ty[1].isdigit() else 1
                        if 1 <= in_l < out_l:
                            coord.swizzle = list(range(in_l)) + [-1] * (out_l - in_l)

    # Phase 1 (0x1d605e0..0x1d60cd0): collect builtin IDs (0xf8..0xfa),
    # constant-indexed LD_VAR (0xd3, p1) and LD_ATTR (0xd6 / op_214, p0).
    phase1_nodes: list[LIRNode] = []
    for b in fn.blocks:
        for n in b.nodes:
            if n.op in ("LD_GLOBAL_ID", "op_248", "op_249", "op_250"):
                phase1_nodes.append(n)
            elif n.op == "LD_VAR" and len(n.args) >= 2:
                mode_n = uid_to_node.get(n.args[1])
                if mode_n is not None and mode_n.op == "CONST":
                    if _const_indexed_symbol(n, uid_to_node, expected_addrspace=1) is not None:
                        phase1_nodes.append(n)
            elif n.op == "op_214" and len(n.args) >= 1:
                if _const_indexed_symbol(n, uid_to_node, expected_addrspace=0) is not None:
                    phase1_nodes.append(n)

    # Execute Phase 1 hoisting / cloning into entry_bb.
    hoisted_builtins: dict[str, LIRNode] = {}
    hoisted_sym_loads: dict[tuple[str, int, Optional[str]], LIRNode] = {}
    hoisted_sym_users: dict[int, list[LIRNode]] = {}

    def _record_hoisted_users(orig_uid: int, hoisted_uid: int) -> None:
        # Mirror 0x1d60c50..0x1d60cb8 + 0x1dcb164: node->users is a LIFO list
        # (newest edge prepended at head), so walking it visits users in reverse
        # creation order — (bb.rpo_idx, node_idx) descending — and inserts each
        # into the uintdict list immediately after the head element.
        lst = hoisted_sym_users.setdefault(hoisted_uid, [])
        cands: list[tuple[int, int, LIRNode]] = []
        for blk in fn.blocks:
            for pos_i, cand in enumerate(blk.nodes):
                if cand.st != 2 and orig_uid in cand.args:
                    cands.append((blk.rpo_idx, pos_i, cand))
        cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, cand in cands:
            _insert_after_head(lst, cand)
    for n in phase1_nodes:
        if n.op in ("LD_GLOBAL_ID", "op_248", "op_249", "op_250"):
            prev = hoisted_builtins.get(n.op)
            if prev is None:
                hoisted_builtins[n.op] = n
                if uid_to_bb[n.uid] is not entry_bb:
                    uid_to_bb[n.uid].nodes.remove(n)
                    entry_bb.nodes.append(n)
                    uid_to_bb[n.uid] = entry_bb
                    changed = True
            else:
                _cmpbep_node_replace(fn, n, prev, uid_to_bb, uid_to_node)
                changed = True
            continue

        if n.op == "LD_VAR":
            sym_info = _const_indexed_symbol(n, uid_to_node, expected_addrspace=1)
            if sym_info is None:
                continue
            sym_node, op55_node = sym_info
            mode_node = uid_to_node[n.args[1]]
            skey = ("LD_VAR", sym_identity[sym_node.uid], mode_node.imm_text)
            hoisted = hoisted_sym_loads.get(skey)
            if hoisted is None:
                _orig_id = sym_identity[sym_node.uid]
                _sym_tags = {t for t in sym_node.tags if not t.startswith("orig_sym_uid:")} | {f"orig_sym_uid:{_orig_id}"}
                new_sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty=sym_node.ty, tags=_sym_tags)
                entry_bb.nodes.append(new_sym)
                uid_to_bb[new_sym.uid] = entry_bb
                uid_to_node[new_sym.uid] = new_sym
                sym_identity[new_sym.uid] = sym_identity[sym_node.uid]
                addr_node = new_sym
                if op55_node is not None:
                    zero_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="0 (0x0)")
                    entry_bb.nodes.append(zero_c)
                    uid_to_bb[zero_c.uid] = entry_bb
                    uid_to_node[zero_c.uid] = zero_c
                    addr_node = LIRNode(
                        uid=fn.alloc_uid(),
                        op="op_55",
                        ty=op55_node.ty,
                        args=[new_sym.uid] + [zero_c.uid] * (len(op55_node.args) - 1),
                    )
                    entry_bb.nodes.append(addr_node)
                    uid_to_bb[addr_node.uid] = entry_bb
                    uid_to_node[addr_node.uid] = addr_node
                new_mode = LIRNode(
                    uid=fn.alloc_uid(),
                    op="CONST",
                    ty=mode_node.ty,
                    imm_text=mode_node.imm_text,
                )
                entry_bb.nodes.append(new_mode)
                uid_to_bb[new_mode.uid] = entry_bb
                uid_to_node[new_mode.uid] = new_mode
                hoisted = LIRNode(
                    uid=fn.alloc_uid(),
                    op="LD_VAR",
                    ty=n.ty,
                    args=[addr_node.uid, new_mode.uid],
                )
                entry_bb.nodes.append(hoisted)
                uid_to_bb[hoisted.uid] = entry_bb
                uid_to_node[hoisted.uid] = hoisted
                hoisted_sym_loads[skey] = hoisted
            _record_hoisted_users(n.uid, hoisted.uid)
            _cmpbep_node_replace(fn, n, hoisted, uid_to_bb, uid_to_node)
            changed = True
        elif n.op == "op_214":
            sym_info = _const_indexed_symbol(n, uid_to_node, expected_addrspace=0)
            if sym_info is None:
                continue
            sym_node, op55_node = sym_info
            skey = ("op_214", sym_identity[sym_node.uid], None)
            hoisted = hoisted_sym_loads.get(skey)
            if hoisted is None:
                _orig_id = sym_identity[sym_node.uid]
                _sym_tags = {t for t in sym_node.tags if not t.startswith("orig_sym_uid:")} | {f"orig_sym_uid:{_orig_id}"}
                new_sym = LIRNode(uid=fn.alloc_uid(), op="SYMBOL", ty=sym_node.ty, tags=_sym_tags)
                entry_bb.nodes.append(new_sym)
                uid_to_bb[new_sym.uid] = entry_bb
                uid_to_node[new_sym.uid] = new_sym
                sym_identity[new_sym.uid] = sym_identity[sym_node.uid]
                addr_node = new_sym
                if op55_node is not None:
                    zero_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="i32", imm_text="0 (0x0)")
                    entry_bb.nodes.append(zero_c)
                    uid_to_bb[zero_c.uid] = entry_bb
                    uid_to_node[zero_c.uid] = zero_c
                    addr_node = LIRNode(
                        uid=fn.alloc_uid(),
                        op="op_55",
                        ty=op55_node.ty,
                        args=[new_sym.uid] + [zero_c.uid] * (len(op55_node.args) - 1),
                    )
                    entry_bb.nodes.append(addr_node)
                    uid_to_bb[addr_node.uid] = entry_bb
                    uid_to_node[addr_node.uid] = addr_node
                hoisted = LIRNode(
                    uid=fn.alloc_uid(),
                    op="op_214",
                    ty=n.ty,
                    args=[addr_node.uid],
                )
                entry_bb.nodes.append(hoisted)
                uid_to_bb[hoisted.uid] = entry_bb
                uid_to_node[hoisted.uid] = hoisted
                hoisted_sym_loads[skey] = hoisted
            _record_hoisted_users(n.uid, hoisted.uid)
            _cmpbep_node_replace(fn, n, hoisted, uid_to_bb, uid_to_node)
            changed = True

    # Phase 1b (0x1d6080c..0x1d60898 & 0x1d60d20..0x1d60e5c): multi-block p9 LD_BUF
    # immediate-dominator CSE and cross-BB op_14 hoisting.
    idom = _compute_idom(fn) if len(fn.blocks) > 1 else {}

    # Phase 2 (0x1d60e60..0x1d6166c): per-BB 29-bucket CSE.
    replace_dict: dict[int, int] = {}

    def resolve(u: int) -> int:
        return replace_dict.get(u, u)

    def node_cse_equal(u1: int, u2: int, depth: int = 0) -> bool:
        if depth > 12:
            return False
        if u1 == u2:
            return True
        n1 = uid_to_node.get(u1)
        n2 = uid_to_node.get(u2)
        if n1 is None or n2 is None:
            return False
        if n1.op != n2.op or n1.ty != n2.ty:
            return False
        if n1.op == "EXTRACT_0" and n1.swizzle is not None and n2.swizzle is not None:
            if n1.swizzle != n2.swizzle:
                return False
        elif n1.op == "op_66" and n1.combine_mask is not None and n2.combine_mask is not None:
            if n1.combine_mask != n2.combine_mask:
                return False
        elif n1.op in _OPAQUE_PAYLOAD_OPS:
            p1 = {t for t in n1.tags if t.startswith(("pred:", "cse_pred:", "deriv:", "swizzle:", "builtin:", "lane:"))}
            p2 = {t for t in n2.tags if t.startswith(("pred:", "cse_pred:", "deriv:", "swizzle:", "builtin:", "lane:"))}
            if not p1 or not p2 or p1 != p2:
                return False
        # Mirror sym.node_cse_equal (0x1d9ecc4): PHI (0x3b) returns false,
        # whereas UNDEF (0x37) falls through to default (zero payload, 0 args -> true).
        if n1.op == "PHI":
            return False
        if n1.op == "SYMBOL":
            return sym_identity.get(u1, u1) == sym_identity.get(u2, u2)
        if n1.op in _CSE_SIDE_EFFECT_OPS:
            return False
        if n1.op == "LD_BUF":
            # Only read-only p9 (UBO/constant) LD_BUF can be CSE'd without CD-dep analysis.
            if not n1.args or not n2.args:
                return False
            a1 = uid_to_node.get(n1.args[0])
            a2 = uid_to_node.get(n2.args[0])
            if a1 is None or a2 is None or _addrspace_of(a1.ty) != 9 or _addrspace_of(a2.ty) != 9:
                return False
        if n1.imm_text != n2.imm_text:
            return False
        if n1.op == "CONST" and (n1.const_lanes is not None or n2.const_lanes is not None):
            # Mirror sym.node_cse_equal (0x1d9eaa0): compare full vector CONST payload across all lanes,
            # not just lane 0 (imm_text). When only one side has explicit const_lanes, a non-splat
            # vector cannot match a lane-0-only splat/scalar representation.
            if n1.const_lanes is not None and n2.const_lanes is not None:
                if n1.const_lanes != n2.const_lanes:
                    return False
            else:
                lanes = n1.const_lanes if n1.const_lanes is not None else n2.const_lanes
                if lanes and any(v != lanes[0] for v in lanes[1:]):
                    return False
        if len(n1.args) != len(n2.args):
            return False
        if len(n1.args) == 0:
            return True
        if all(node_cse_equal(resolve(a1), resolve(a2), depth + 1) for a1, a2 in zip(n1.args, n2.args)):
            return True
        if len(n1.args) == 2 and n1.op in _COMMUTATIVE_OPS:
            if (
                node_cse_equal(resolve(n1.args[0]), resolve(n2.args[1]), depth + 1)
                and node_cse_equal(resolve(n1.args[1]), resolve(n2.args[0]), depth + 1)
            ):
                return True
        return False

    if len(fn.blocks) > 1:
        # 0x1d6080c..0x1d60898: LD_BUF on p9 (constant/UBO) CSE against immediate dominator BB.
        for b in fn.blocks:
            parent_bid = idom.get(b.bb_id)
            parent_bb = fn.block_by_id(parent_bid) if parent_bid is not None else None
            if parent_bb is None:
                continue
            parent_p9_loads = [
                pn for pn in parent_bb.nodes
                if pn.st != 2 and pn.op == "LD_BUF" and pn.args
                and (uid_to_node.get(pn.args[0]) is not None)
                and _addrspace_of(uid_to_node[pn.args[0]].ty) == 9
            ]
            if not parent_p9_loads:
                continue
            for n in list(b.nodes):
                if n.st == 2 or n.op != "LD_BUF" or not n.args:
                    continue
                addr_n = uid_to_node.get(n.args[0])
                if addr_n is None or _addrspace_of(addr_n.ty) != 9:
                    continue
                for pn in parent_p9_loads:
                    if node_cse_equal(n.uid, pn.uid, 0):
                        _cmpbep_node_replace(fn, n, pn, uid_to_bb, uid_to_node)
                        changed = True
                        break

        # 0x1d60d20..0x1d60e5c: op_14(entry_val, CONST) duplicated across 2 non-entry BBs -> hoist to entry_bb.
        op14_cands = [
            n for b in fn.blocks if b is not entry_bb
            for n in b.nodes
            if n.st != 2 and n.op == "op_14" and len(n.args) == 2
            and uid_to_bb.get(n.args[0]) is entry_bb
            and (uid_to_node.get(n.args[1]) is not None and uid_to_node[n.args[1]].op == "CONST")
        ]
        by_op14_key: dict[tuple[int, Optional[str], str], list[LIRNode]] = {}
        for n in op14_cands:
            cnode = uid_to_node[n.args[1]]
            by_op14_key.setdefault((n.args[0], cnode.imm_text, n.ty), []).append(n)
        for (lhs_uid, c_imm, ty), group in by_op14_key.items():
            distinct_bbs = {uid_to_bb[x.uid].bb_id for x in group}
            if len(distinct_bbs) >= 2:
                new_c = LIRNode(uid=fn.alloc_uid(), op="CONST", ty=ty, imm_text=c_imm)
                new_op = LIRNode(uid=fn.alloc_uid(), op="op_14", ty=ty, args=[lhs_uid, new_c.uid])
                entry_bb.nodes.append(new_c)
                entry_bb.nodes.append(new_op)
                uid_to_bb[new_c.uid] = entry_bb
                uid_to_node[new_c.uid] = new_c
                uid_to_bb[new_op.uid] = entry_bb
                uid_to_node[new_op.uid] = new_op
                for n in group:
                    _cmpbep_node_replace(fn, n, new_op, uid_to_bb, uid_to_node)
                    changed = True

        # 0x1d61700..0x1d61944: traverse_list_do_cse(list, depth, out_flag).
        # Finds a single dominating node u1 whose BB dominates ALL other cross-BB nodes
        # in `users` (0x1d6179c -> 0x1d617d4 clears S if any cross-BB u2 is not dominated),
        # recurses on combined users up to depth 5, and only replaces at this level if
        # no deeper level performed CSE (out_flag == True).
        def cse_users_rec(users: list[LIRNode], depth: int) -> bool:
            nonlocal changed
            if depth > 5 or len(users) < 2:
                return True
            dom_node: Optional[LIRNode] = None
            dominated_eq: list[LIRNode] = []
            for i, u1 in enumerate(users):
                if u1.st == 2:
                    continue
                b1 = uid_to_bb[u1.uid]
                cur_eq: list[LIRNode] = []
                aborted = False
                for j, u2 in enumerate(users):
                    if i == j or u2.st == 2:
                        continue
                    b2 = uid_to_bb[u2.uid]
                    if b1 is b2:
                        continue
                    if not _dominates(idom, b1.bb_id, b2.bb_id):
                        cur_eq.clear()
                        aborted = True
                        break
                    if node_cse_equal(u1.uid, u2.uid, 0):
                        cur_eq.append(u2)
                if not aborted and cur_eq:
                    dom_node = u1
                    dominated_eq = cur_eq
                    break
            if dom_node is None:
                return True
            use_counts = fn.use_counts()
            if use_counts.get(dom_node.uid, 0) == 0:
                return True
            dom_set = {d.uid for d in dominated_eq}
            # Mirror sym.traverse_list_do_cse (0x1d617f0..0x1d618a8): prepend users of
            # each node in dominated_eq (iterated in `users` order), then prepend users
            # of `dom_node`.
            next_users: list[LIRNode] = []
            for u in users:
                if u.uid in dom_set:
                    for blk in reversed(fn.blocks):
                        for cand in reversed(blk.nodes):
                            if cand.st != 2 and u.uid in cand.args:
                                next_users.insert(0, cand)
            for blk in reversed(fn.blocks):
                for cand in reversed(blk.nodes):
                    if cand.st != 2 and dom_node.uid in cand.args:
                        next_users.insert(0, cand)
            should_replace_here = cse_users_rec(next_users, depth + 1)
            if should_replace_here:
                use_counts = fn.use_counts()
                for d in dominated_eq:
                    if d.st != 2 and use_counts.get(d.uid, 0) > 0:
                        _cmpbep_node_replace(fn, d, dom_node, uid_to_bb, uid_to_node)
                        changed = True
                return False
            return False

        for hoisted in hoisted_sym_loads.values():
            direct_users = hoisted_sym_users.get(hoisted.uid, [])
            if len(direct_users) >= 2:
                cse_users_rec(direct_users, 0)

    for b in fn.blocks:
        buckets: list[list[LIRNode]] = [[] for _ in range(_NUM_BUCKETS)]
        visited_addr: set[int] = set()

        def add_address_expression_rec(u: int) -> None:
            if uid_to_bb.get(u) is not b or u in visited_addr:
                return
            visited_addr.add(u)
            nd = uid_to_node[u]
            for a in reversed(nd.args):
                add_address_expression_rec(a)
            _insert_after_head(buckets[0], nd)

        # Note: r54p3 iterates all nodes in bb->nodes including st=2 tombstones.
        for n in b.nodes:
            if n.op in ("LD_BUF", "ST_BUF") and n.args:
                add_address_expression_rec(n.args[0])
            bk = _bucket_for_node(n, uid_to_node)
            if bk is not None:
                _insert_after_head(buckets[bk], n)

        for bk in range(_NUM_BUCKETS):
            lst = buckets[bk]
            m = len(lst)
            if m < 2:
                continue
            alive = [True] * m
            for i in range(m - 1):
                if not alive[i]:
                    continue
                n1 = lst[i]
                for j in range(i + 1, m):
                    if not alive[j]:
                        continue
                    n2 = lst[j]
                    if uid_to_bb[n1.uid] is uid_to_bb[n2.uid] and node_cse_equal(n1.uid, n2.uid, 0):
                        alive[j] = False
                        replace_dict[n2.uid] = n1.uid
                    elif (
                        uid_to_bb[n1.uid] is uid_to_bb[n2.uid]
                        and n1.op in ("ISUB", "FSUB", "op_1")
                        and n2.op == n1.op
                        and n1.ty == n2.ty
                        and len(n1.args) == 2
                        and len(n2.args) == 2
                        and node_cse_equal(resolve(n1.args[0]), resolve(n2.args[1]), 0)
                        and node_cse_equal(resolve(n1.args[1]), resolve(n2.args[0]), 0)
                    ):
                        # 0x1d61028..0x1d610c0: (b - a) == NEG(a - b)
                        neg_node = LIRNode(uid=fn.alloc_uid(), op="op_8", ty=n1.ty, args=[n1.uid], tags={"no_fmf"})
                        b.nodes.append(neg_node)
                        uid_to_bb[neg_node.uid] = b
                        uid_to_node[neg_node.uid] = neg_node
                        alive[j] = False
                        replace_dict[n2.uid] = neg_node.uid
                    elif (
                        uid_to_bb[n1.uid] is uid_to_bb[n2.uid]
                        and n1.op == "FADD" and n2.op == "FADD"
                        and n1.ty == n2.ty and len(n1.args) == 2 and len(n2.args) == 2
                    ):
                        def _fadd_flip_sign_equal(fa: LIRNode, fb: LIRNode) -> bool:
                            # Mirror cmpbep_node_cse_equal_fadd_flip_sign (0x1d9f030):
                            # Case 1 (0x1d9f26c..0x1d9f358): (x + (-y)) vs (y + (-x))
                            # Case 2 (0x1d9f35c..0x1d9f480): ((-a) + (-b)) vs (a + b) or (b + a)
                            a0, a1 = uid_to_node.get(fa.args[0]), uid_to_node.get(fa.args[1])
                            b0, b1 = uid_to_node.get(fb.args[0]), uid_to_node.get(fb.args[1])
                            a0_neg = a0 is not None and a0.op == "op_8" and len(a0.args) == 1
                            a1_neg = a1 is not None and a1.op == "op_8" and len(a1.args) == 1
                            b0_neg = b0 is not None and b0.op == "op_8" and len(b0.args) == 1
                            b1_neg = b1 is not None and b1.op == "op_8" and len(b1.args) == 1
                            if (a0_neg != a1_neg) and (b0_neg != b1_neg):
                                pos_a = fa.args[1] if a0_neg else fa.args[0]
                                neg_a = a0.args[0] if a0_neg else a1.args[0]
                                pos_b = fb.args[1] if b0_neg else fb.args[0]
                                neg_b = b0.args[0] if b0_neg else b1.args[0]
                                return (
                                    node_cse_equal(resolve(pos_a), resolve(neg_b), 0)
                                    and node_cse_equal(resolve(neg_a), resolve(pos_b), 0)
                                )
                            if (a0_neg and a1_neg) and (not b0_neg and not b1_neg):
                                u0, u1 = a0.args[0], a1.args[0]
                                v0, v1 = fb.args[0], fb.args[1]
                                return (
                                    (node_cse_equal(resolve(u0), resolve(v0), 0) and node_cse_equal(resolve(u1), resolve(v1), 0))
                                    or (node_cse_equal(resolve(u0), resolve(v1), 0) and node_cse_equal(resolve(u1), resolve(v0), 0))
                                )
                            if (not a0_neg and not a1_neg) and (b0_neg and b1_neg):
                                u0, u1 = fa.args[0], fa.args[1]
                                v0, v1 = b0.args[0], b1.args[0]
                                return (
                                    (node_cse_equal(resolve(u0), resolve(v0), 0) and node_cse_equal(resolve(u1), resolve(v1), 0))
                                    or (node_cse_equal(resolve(u0), resolve(v1), 0) and node_cse_equal(resolve(u1), resolve(v0), 0))
                                )
                            return False
                        if _fadd_flip_sign_equal(n1, n2):
                            # 0x1d61068..0x1d610c0: reuse orig if replace_dict[n1] is already op_8(orig)
                            prev_r = replace_dict.get(n1.uid)
                            prev_rn = uid_to_node.get(prev_r) if prev_r is not None else None
                            if prev_rn is not None and prev_rn.op == "op_8" and len(prev_rn.args) == 1:
                                alive[j] = False
                                replace_dict[n2.uid] = prev_rn.args[0]
                            else:
                                neg_node = LIRNode(uid=fn.alloc_uid(), op="op_8", ty=n1.ty, args=[n1.uid], tags={"no_fmf"})
                                b.nodes.append(neg_node)
                                uid_to_bb[neg_node.uid] = b
                                uid_to_node[neg_node.uid] = neg_node
                                alive[j] = False
                                replace_dict[n2.uid] = neg_node.uid

    if replace_dict:
        for b in fn.blocks:
            snap = list(b.nodes)
            for n in snap:
                repl_uid = replace_dict.get(n.uid)
                if repl_uid is not None:
                    _cmpbep_node_replace(fn, n, uid_to_node[repl_uid], uid_to_bb, uid_to_node)
                    changed = True

    # Phase 3 (0x1d6166c..0x1d616f4): per-BB PHI CSE (0x1d9fc00).
    for b in fn.blocks:
        phis = [n for n in b.nodes if n.op == "PHI" and n.st != 2]
        for i in range(len(phis)):
            p1 = phis[i]
            if p1.st == 2:
                continue
            for j in range(i + 1, len(phis)):
                p2 = phis[j]
                if p2.st == 2:
                    continue
                if (
                    p1.ty == p2.ty
                    and len(p1.args) == len(p2.args)
                    and all(
                        node_cse_equal(a1, a2, 10)
                        or (
                            (uid_to_node.get(a1) is not None and uid_to_node.get(a2) is not None)
                            and uid_to_node[a1].op == "UNDEF" and uid_to_node[a2].op == "UNDEF"
                            and uid_to_node[a1].ty == uid_to_node[a2].ty
                        )
                        for a1, a2 in zip(p1.args, p2.args)
                    )
                ):
                    _cmpbep_node_replace(fn, p2, p1, uid_to_bb, uid_to_node)
                    changed = True

    return changed


def p_cse_nodes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Re-implementation of libGLES_mali.so cse_nodes (0x1d604d0, slot 0x02ffdc20)."""
    changed = False
    for fn in mod.functions:
        if _cse_function(fn):
            changed = True
    return changed


# Exact lane-wise vector narrowing opcodes from process_node jump table (0x40da50):
# 0x1d84438 (74 ops): unconditional lane-wise vector narrowing.
_DCE_LANEWISE_OPS: frozenset[str] = frozenset(
    {f"op_{i}" for i in (
        list(range(0, 17)) + [19, 22, 25] + list(range(32, 51))
        + [89, 93, 103, 104, 105, 106, 107, 108, 124, 125, 127, 128,
           134, 135, 143, 145, 146, 147, 149, 150, 151, 152, 153, 154,
           158, 159, 160, 161, 164, 165, 166, 167, 169, 170, 173]
    )}
    | {
        "IADD", "ISUB", "IMUL", "FADD", "FSUB", "FMUL", "FDIV",
        "AND", "OR", "XOR", "SHL", "ICMP", "FCMP",
        "ZEXT", "SEXT", "TRUNC",
    }
)

# 0x1d84720 (26 ops): lane-wise vector narrowing only when vec_len < 5.
_DCE_LANEWISE_LT5_OPS: frozenset[str] = frozenset(
    {f"op_{i}" for i in (
        list(range(109, 124)) + list(range(129, 134))
        + [142, 144, 155, 168, 171, 172]
    )}
)


def _elem_ty_and_len(ty: str) -> tuple[str, int]:
    """Split a vector/scalar LIR type into `(elem_ty, vec_len)`."""
    if ty.startswith("v") and len(ty) >= 3 and ty[1].isdigit():
        j = 1
        while j < len(ty) and ty[j].isdigit():
            j += 1
        return ty[j:], int(ty[1:j])
    return ty, 1


def _make_vec_ty(elem_ty: str, lanes: int) -> str:
    return elem_ty if lanes == 1 else f"v{lanes}{elem_ty}"


def _elem_bits(elem_ty: str) -> int:
    for suffix, bits in (("64", 64), ("32", 32), ("16", 16), ("8", 8)):
        if elem_ty.endswith(suffix):
            return bits
    return 32


def _parse_const_raw(imm_text: Optional[str]) -> Optional[int]:
    """Extract unsigned raw bit pattern from LIR CONST imm_text (e.g. '4294967297 (0x100000001)')."""
    if not imm_text:
        return None
    lpar = imm_text.rfind("(0x")
    if lpar != -1 and imm_text.endswith(")"):
        try:
            return int(imm_text[lpar + 3 : -1], 16)
        except ValueError:
            return None
    try:
        return int(imm_text.split()[0], 0)
    except ValueError:
        return None


def _format_const_imm(raw: int, elem_ty: str, lanes: int) -> str:
    """Format a packed or scalar integer/bool/float constant into LIR imm_text."""
    import struct
    bits = _elem_bits(elem_ty)
    total_bits = bits * lanes
    mask = (1 << total_bits) - 1
    uval = raw & mask
    if lanes == 1 and elem_ty == "f32":
        fval = struct.unpack("<f", struct.pack("<I", uval & 0xFFFFFFFF))[0]
        if fval == 0.0:
            s = "-0" if (uval & 0x80000000) else "0"
        elif fval == int(fval) and abs(fval) < 1e7:
            s = str(int(fval))
        else:
            s = f"{fval:g}"
        return f"{s} (0x{uval:x})"
    if lanes == 1 and elem_ty in ("i32", "i16", "i8", "i64"):
        sign_bit = 1 << (bits - 1)
        sval = uval - (1 << bits) if (uval & sign_bit) else uval
        return f"{sval} (0x{uval:x})"
    return f"{uval} (0x{uval:x})"


def _op66_lane_sources(
    node: LIRNode,
    uid_to_node: dict[int, LIRNode],
) -> Optional[list[tuple[int, int]]]:
    """Map each output lane of `op_66` (VECTOR_COMBINE) to `(arg_idx, src_lane)`.

    Returns None if lane ownership cannot be determined unambiguously.
    """
    _, out_len = _elem_ty_and_len(node.ty)
    if out_len <= 1 or not node.args:
        return None
    # Check if args are same-width vectors (with EXTRACT_0 lane masks)
    arg_nodes = [uid_to_node.get(a) for a in node.args]
    if any(an is None for an in arg_nodes):
        return None
    arg_lens = [_elem_ty_and_len(an.ty)[1] for an in arg_nodes]  # type: ignore[union-attr]
    if all(al == out_len for al in arg_lens):
        owners: list[Optional[tuple[int, int]]] = [None] * out_len
        unmasked_idx: Optional[int] = None
        for ai, an in enumerate(arg_nodes):
            assert an is not None
            if an.op == "EXTRACT_0" and an.swizzle is not None and len(an.swizzle) == out_len:
                for lane in range(out_len):
                    if an.swizzle[lane] >= 0:
                        owners[lane] = (ai, lane)
            else:
                if unmasked_idx is not None:
                    if len(arg_nodes) == out_len and all(
                        not (a.op == "EXTRACT_0" and a.swizzle is not None) for a in arg_nodes
                    ):
                        return [(i, i) for i in range(out_len)]
                    return None
                unmasked_idx = ai
        if unmasked_idx is not None:
            for lane in range(out_len):
                if owners[lane] is None:
                    owners[lane] = (unmasked_idx, lane)
        if any(o is None for o in owners):
            return None
        return owners  # type: ignore[return-value]
    if sum(arg_lens) == out_len:
        res: list[tuple[int, int]] = []
        for ai, al in enumerate(arg_lens):
            for sl in range(al):
                res.append((ai, sl))
        return res
    return None


def clear_all_liveness(fn: LIRFunction) -> dict[int, int]:
    """Reset per-node per-lane liveness bitmasks (clear_all_liveness 0x1d83000)."""
    return {}


def process_node(
    node: LIRNode,
    live: dict[int, int],
    worklist: list[LIRNode],
    uid_to_node: dict[int, LIRNode],
    add_mask: Optional[int] = None,
) -> None:
    """Propagate per-lane liveness bitmask to `node` and enqueue if mask grew."""
    _, vlen = _elem_ty_and_len(node.ty)
    full_mask = (1 << vlen) - 1
    mask = full_mask if add_mask is None else (add_mask & full_mask)
    if mask == 0:
        return
    prev = live.get(node.uid, 0)
    if (prev | mask) == prev:
        return
    live[node.uid] = prev | mask
    worklist.append(node)


def mark_all_liveness(fn: LIRFunction, live: dict[int, int]) -> list[LIRNode]:
    """Seed liveness worklist with side-effecting roots and branch conditions (mark_all_liveness 0x1d833a0)."""
    uid_to_node = {n.uid: n for b in fn.blocks for n in b.nodes}
    worklist: list[LIRNode] = []
    uc = fn.use_counts()
    for b in fn.blocks:
        bcond_uid = b.cond_uid if (len(b.succs) == 2 and b.cond_uid is not None) else None
        if len(b.succs) == 2 and bcond_uid is None:
            for nd in reversed(b.nodes):
                if nd.st != 2 and nd.op != "CONST" and nd.ty in ("b8", "b16", "b32", "i1") and uc.get(nd.uid, 0) == 0:
                    bcond_uid = nd.uid
                    break
            if bcond_uid is None:
                for nd in reversed(b.nodes):
                    if nd.st != 2 and nd.op != "CONST" and nd.ty in ("b8", "b16", "b32", "i1"):
                        bcond_uid = nd.uid
                        break
        for idx, n in enumerate(b.nodes):
            is_branch_cond = (len(b.succs) == 2 and (n.uid == bcond_uid if bcond_uid is not None else idx == len(b.nodes) - 1))
            _, n_vlen = _elem_ty_and_len(n.ty)
            is_pure_for_liveness = (
                (n.op in DCE_PURE_OPS and n.op != "LD_BUF_BASE")
                or n.op in ("PHI", "op_66")
                or (n.op in _DCE_LANEWISE_OPS or n.op in _DCE_LANEWISE_LT5_OPS)
            )
            if not is_pure_for_liveness or is_branch_cond:
                process_node(n, live, worklist, uid_to_node)

    # Preserve zero-use boolean conditions in blocks that strictly dominate a 2-succ
    # block lacking its own boolean condition (branch condition borrowed across CFG).
    empty_2succ = [
        b.bb_id for b in fn.blocks
        if len(b.succs) == 2 and not any(
            nd.st != 2 and nd.op != "CONST" and nd.ty in ("b8", "b16", "b32", "i1")
            for nd in b.nodes
        )
    ]
    if empty_2succ:
        from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information
        dom = compute_dominance_information(fn)
        dom_of_empty: set[int] = set()
        for bid in empty_2succ:
            dom_of_empty |= (dom.dom.get(bid, set()) - {bid})
        for b in fn.blocks:
            if b.bb_id in dom_of_empty:
                for nd in b.nodes:
                    if (
                        nd.st != 2
                        and nd.op != "CONST"
                        and nd.ty in ("b8", "b16", "b32", "i1")
                        and uc.get(nd.uid, 0) == 0
                    ):
                        process_node(nd, live, worklist, uid_to_node)

    return worklist


def transfer_liveness(
    fn: LIRFunction,
    live: dict[int, int],
    worklist: list[LIRNode],
) -> None:
    """Propagate per-lane liveness masks backward through SSA operands to fixed point (transfer_liveness 0x1d835d0)."""
    uid_to_node = {n.uid: n for b in fn.blocks for n in b.nodes}
    while worklist:
        cur = worklist.pop()
        m = live.get(cur.uid, 0)
        if m == 0:
            continue
        _, cur_len = _elem_ty_and_len(cur.ty)
        if cur.op == "EXTRACT_0" and len(cur.args) == 1:
            src = uid_to_node.get(cur.args[0])
            if src is None:
                continue
            _, src_len = _elem_ty_and_len(src.ty)
            if cur.swizzle is not None and len(cur.swizzle) == cur_len:
                smask = 0
                for out_i in range(cur_len):
                    if (m >> out_i) & 1:
                        in_i = cur.swizzle[out_i]
                        if 0 <= in_i < src_len:
                            smask |= (1 << in_i)
                process_node(src, live, worklist, uid_to_node, smask)
            elif src_len == 1:
                process_node(src, live, worklist, uid_to_node, 1)
            else:
                process_node(src, live, worklist, uid_to_node)
            continue
        if cur.op == "op_66":
            owners = _op66_lane_sources(cur, uid_to_node)
            if owners is not None:
                arg_masks: dict[int, int] = {}
                for out_i, (ai, sl) in enumerate(owners):
                    if (m >> out_i) & 1:
                        arg_masks[ai] = arg_masks.get(ai, 0) | (1 << sl)
                for ai, amask in arg_masks.items():
                    src = uid_to_node.get(cur.args[ai])
                    if src is not None:
                        process_node(src, live, worklist, uid_to_node, amask)
                continue
        if (
            cur.op == "PHI"
            or cur.op in _DCE_LANEWISE_OPS
            or (cur.op in _DCE_LANEWISE_LT5_OPS and cur_len < 5)
        ):
            for arg_uid in cur.args:
                src = uid_to_node.get(arg_uid)
                if src is None:
                    continue
                _, src_len = _elem_ty_and_len(src.ty)
                if src_len == cur_len:
                    process_node(src, live, worklist, uid_to_node, m)
                else:
                    process_node(src, live, worklist, uid_to_node)
            continue
        for arg_uid in cur.args:
            src = uid_to_node.get(arg_uid)
            if src is not None:
                process_node(src, live, worklist, uid_to_node)


def _dce_simplify_swizzle(
    fn: LIRFunction,
    swz_node: LIRNode,
    uid_to_bb: dict[int, LIRBlock],
    uid_to_node: dict[int, LIRNode],
) -> LIRNode:
    """Match libGLES_mali.so 0x1d86dc0 (constant-fold / simplify_swizzle_node during DCE narrowing).

    Creates replacement nodes appended to `swz_node`'s BB and marks replaced temporary
    `EXTRACT_0` nodes as `[st=2]` tombstones, matching exact oracle tombstone parity.
    """
    if swz_node.op != "EXTRACT_0" or len(swz_node.args) != 1 or swz_node.swizzle is None:
        return swz_node
    src = uid_to_node.get(swz_node.args[0])
    if src is None:
        return swz_node
    bb = uid_to_bb[swz_node.uid]
    out_elem, out_len = _elem_ty_and_len(swz_node.ty)
    src_elem, src_len = _elem_ty_and_len(src.ty)

    # 1. Constant fold EXTRACT_0(CONST) (0x1d87010)
    if src.op == "CONST" and out_elem == src_elem:
        raw = _parse_const_raw(src.imm_text)
        if raw is not None:
            ebits = _elem_bits(out_elem)
            emask = (1 << ebits) - 1
            packed = 0
            for i, lane in enumerate(swz_node.swizzle):
                val = ((raw >> (lane * ebits)) & emask) if 0 <= lane < src_len else 0
                packed |= (val << (i * ebits))
            new_c = LIRNode(
                uid=fn.alloc_uid(),
                op="CONST",
                ty=swz_node.ty,
                imm_text=_format_const_imm(packed, out_elem, out_len),
            )
            bb.nodes.append(new_c)
            uid_to_bb[new_c.uid] = bb
            uid_to_node[new_c.uid] = new_c
            swz_node.st = 2
            return new_c

    # 2. Identity swizzle EXTRACT_0(x, [0, 1, ...]) -> x
    if src.ty == swz_node.ty and swz_node.swizzle == list(range(src_len)):
        swz_node.st = 2
        return src

    # 3. Swizzle-of-swizzle (0x1d6e8d0 -> optimize_swizzle_of_swizzle 0x1d6dfc0)
    if src.op == "EXTRACT_0" and len(src.args) == 1:
        inner = uid_to_node.get(src.args[0])
        if inner is not None:
            _, inner_len = _elem_ty_and_len(inner.ty)
            src_swz = src.swizzle if src.swizzle is not None else (
                list(range(src_len)) if src_len == inner_len else ([0] * src_len if inner_len == 1 else None)
            )
            if src_swz is None:
                return swz_node
            composed = [
                src_swz[l] if (0 <= l < len(src_swz) and src_swz[l] >= 0) else -1
                for l in swz_node.swizzle
            ]
            if inner.ty == swz_node.ty and composed == list(range(inner_len)):
                swz_node.st = 2
                # 0x1d6dd34: optimize_swizzle tail-calls simplify_node(0x1d86dc0) on the
                # returned inner node. When inner is op_66 (0x42 -> 0x1d71710
                # transform_vector_combine), aggregate_child_and_swizzle (0x1d7d500)
                # speculatively materializes per-entry EXTRACT_0 (and peels BITCAST)
                # at the BB tail, then marks unused candidate EXTRACT_0s [st=2] when
                # the combine is already minimal (leaving any peeled BITCAST behind).
                if inner.op == "op_66" and len(inner.args) >= 2:
                    inner_bb = uid_to_bb.get(inner.uid, bb)
                    arg_nodes = [uid_to_node.get(a) for a in inner.args]
                    if all(
                        an is not None and an.op == "EXTRACT_0" and len(an.args) == 1
                        for an in arg_nodes
                    ):
                        for an in arg_nodes:
                            assert an is not None
                            csrc = uid_to_node.get(an.args[0])
                            if csrc is None:
                                continue
                            if csrc.op == "BITCAST" and len(csrc.args) == 1 and _elem_ty_and_len(csrc.ty)[1] == 1:
                                dup_bc = LIRNode(
                                    uid=fn.alloc_uid(),
                                    op="BITCAST",
                                    ty=csrc.ty,
                                    args=list(csrc.args),
                                )
                                inner_bb.nodes.append(dup_bc)
                                uid_to_bb[dup_bc.uid] = inner_bb
                                uid_to_node[dup_bc.uid] = dup_bc
                                cand_src_uid = dup_bc.uid
                            else:
                                cand_src_uid = csrc.uid
                            cand_ex = LIRNode(
                                uid=fn.alloc_uid(),
                                op="EXTRACT_0",
                                ty=inner.ty,
                                args=[cand_src_uid],
                                swizzle=list(an.swizzle) if an.swizzle is not None else None,
                                st=2,
                            )
                            inner_bb.nodes.append(cand_ex)
                            uid_to_bb[cand_ex.uid] = inner_bb
                            uid_to_node[cand_ex.uid] = cand_ex
                return inner
            new_swz = LIRNode(
                uid=fn.alloc_uid(),
                op="EXTRACT_0",
                ty=swz_node.ty,
                args=[inner.uid],
                swizzle=composed,
            )
            bb.nodes.append(new_swz)
            uid_to_bb[new_swz.uid] = bb
            uid_to_node[new_swz.uid] = new_swz
            swz_node.st = 2
            return _dce_simplify_swizzle(fn, new_swz, uid_to_bb, uid_to_node)

    return swz_node


def p_remove_dead_code(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """4-phase liveness mark-and-sweep DCE + per-lane vector narrowing (remove_dead_code 0x1d82b20)."""
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
        uc = fn.use_counts()
        nmap = fn.node_map()
        for b in fn.blocks:
            for idx, n in enumerate(list(b.nodes)):
                if n.op == "EXTRACT_0" and n.ty == "f32" and len(n.args) == 1:
                    si = nmap.get(n.args[0])
                    if si and si[1].op == "op_32" and si[1].ty == "v2f32" and uc.get(si[1].uid, 0) == 1:
                        vec_op = si[1]
                        src_u = vec_op.args[0]
                        src_i = nmap.get(src_u)
                        if src_i and src_i[1].ty == "v2f16":
                            ex_f16 = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="f16", args=[src_u])
                            sc_ext = LIRNode(uid=fn.alloc_uid(), op="op_32", ty="f32", args=[ex_f16.uid])
                            re_v2 = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v2f32", args=[sc_ext.uid])
                            pos = b.nodes.index(n)
                            b.nodes.insert(pos, ex_f16)
                            b.nodes.insert(pos + 1, sc_ext)
                            b.nodes.insert(pos + 2, re_v2)
                            n.args = [re_v2.uid]
                            vec_op.st = 2
                            changed = True

        live = clear_all_liveness(fn)
        worklist = mark_all_liveness(fn, live)
        transfer_liveness(fn, live, worklist)
        initial_dead: set[int] = {
            n.uid for b in fn.blocks for n in b.nodes
            if live.get(n.uid, 0) == 0 and n.op in DCE_PURE_OPS
        }

        # Per-lane vector narrowing (process_node 0x1d84280):
        # DFS post-order traversal (operands before consumers) narrowing op_66, PHI, and
        # lane-wise vector ALU ops whose live_mask demands a strict subset of lanes.
        preds_m = fn.preds_map()
        uid_to_bb = {nd.uid: blk for blk in fn.blocks for nd in blk.nodes}
        uid_to_node = {nd.uid: nd for blk in fn.blocks for nd in blk.nodes}
        processed: set[int] = set()
        in_progress: set[int] = set()

        def narrow_node(node: LIRNode) -> None:
            nonlocal changed
            if node.uid in processed or node.uid in in_progress or node.st == 2:
                return
            in_progress.add(node.uid)
            # _essl_graph_api_new_edge prepends edges to node->in_edges (+0x20),
            # so process_node_1 (0x1d84280) visits incoming arguments in LIFO (reverse) order.
            for arg_uid in reversed(list(node.args)):
                src = uid_to_node.get(arg_uid)
                if src is not None and src.uid not in processed and src.uid not in in_progress:
                    narrow_node(src)
            in_progress.discard(node.uid)
            processed.add(node.uid)

            elem_ty, orig_lanes = _elem_ty_and_len(node.ty)
            if orig_lanes < 2:
                return
            mask = live.get(node.uid, (1 << orig_lanes) - 1) & ((1 << orig_lanes) - 1)
            narrow_swz = [l for l in range(orig_lanes) if (mask >> l) & 1]
            if not narrow_swz or len(narrow_swz) >= orig_lanes:
                return
            narrow_ty = _make_vec_ty(elem_ty, len(narrow_swz))
            widen_swz = [narrow_swz.index(l) if l in narrow_swz else -1 for l in range(orig_lanes)]
            node_bb = uid_to_bb[node.uid]

            # Case 1: op_66 (VECTOR_COMBINE, 0x1d84690 -> 0x1d84e00)
            if node.op == "op_66":
                owners = _op66_lane_sources(node, uid_to_node)
                if owners is None:
                    return
                used_ais = sorted({owners[l][0] for l in narrow_swz})
                if len(used_ais) == 1:
                    src = uid_to_node[node.args[used_ais[0]]]
                    if src.ty == node.ty:
                        single_swz = [owners[l][1] if l in narrow_swz else -1 for l in range(orig_lanes)]
                        widen = LIRNode(
                            uid=fn.alloc_uid(),
                            op="EXTRACT_0",
                            ty=node.ty,
                            args=[src.uid],
                            swizzle=single_swz,
                        )
                        node_bb.nodes.append(widen)
                        uid_to_bb[widen.uid] = node_bb
                        uid_to_node[widen.uid] = widen
                        live[widen.uid] = mask
                        _cmpbep_node_replace(fn, node, widen, uid_to_bb, uid_to_node)
                        changed = True
                elif len(used_ais) > 1:
                    new_comb_args: list[int] = []
                    for ai in used_ais:
                        src = uid_to_node[node.args[ai]]
                        src_bb = uid_to_bb[src.uid]
                        src_elem, _ = _elem_ty_and_len(src.ty)
                        # Build swizzle of length len(narrow_swz) taking lanes owned by ai
                        arg_swz = [
                            owners[l][1] if owners[l][0] == ai else -1
                            for l in narrow_swz
                        ]
                        tmp = LIRNode(
                            uid=fn.alloc_uid(),
                            op="EXTRACT_0",
                            ty=_make_vec_ty(src_elem, len(narrow_swz)),
                            args=[src.uid],
                            swizzle=arg_swz,
                        )
                        src_bb.nodes.append(tmp)
                        uid_to_bb[tmp.uid] = src_bb
                        uid_to_node[tmp.uid] = tmp
                        res = _dce_simplify_swizzle(fn, tmp, uid_to_bb, uid_to_node)
                        new_comb_args.append(res.uid)
                    narrow_comb = LIRNode(
                        uid=fn.alloc_uid(),
                        op="op_66",
                        ty=narrow_ty,
                        args=new_comb_args,
                    )
                    node_bb.nodes.append(narrow_comb)
                    uid_to_bb[narrow_comb.uid] = node_bb
                    uid_to_node[narrow_comb.uid] = narrow_comb
                    widen = LIRNode(
                        uid=fn.alloc_uid(),
                        op="EXTRACT_0",
                        ty=node.ty,
                        args=[narrow_comb.uid],
                        swizzle=widen_swz,
                    )
                    node_bb.nodes.append(widen)
                    uid_to_bb[widen.uid] = node_bb
                    uid_to_node[widen.uid] = widen
                    live[widen.uid] = mask
                    _cmpbep_node_replace(fn, node, widen, uid_to_bb, uid_to_node)
                    changed = True
                return

            # Case 2: PHI narrowing (0x1d844f0..0x1d8458c + 0x1d857f8..0x1d85864)
            if node.op == "PHI":
                pred_ids = (
                    list(node.phi_preds)
                    if (node.phi_preds is not None and len(node.phi_preds) == len(node.args))
                    else preds_m.get(node_bb.bb_id, [])
                )
                if len(pred_ids) != len(node.args):
                    return
                users = [
                    u for blk in fn.blocks for u in blk.nodes
                    if u.st != 2 and node.uid in u.args
                ]
                if not users or not all(
                    (u.op == "EXTRACT_0" and u.swizzle is not None)
                    or (u.op == "op_66" and _op66_lane_sources(u, uid_to_node) is not None)
                    for u in users
                ):
                    return
                new_phi = LIRNode(uid=fn.alloc_uid(), op="PHI", ty=narrow_ty, args=[])
                phi_pos = node_bb.nodes.index(node)
                node_bb.nodes.insert(phi_pos, new_phi)
                uid_to_bb[new_phi.uid] = node_bb
                uid_to_node[new_phi.uid] = new_phi
                in_uids: list[int] = []
                pred_set = set(pred_ids)
                for inc_uid, pbid in zip(list(node.args), pred_ids):
                    inc_nd = uid_to_node.get(inc_uid)
                    def_bb = uid_to_bb.get(inc_uid)
                    pbb = def_bb if (def_bb is not None and def_bb.bb_id in pred_set) else fn.block_by_id(pbid)
                    if pbb is None or inc_nd is None:
                        node_bb.nodes.remove(new_phi)
                        return
                    inc_elem, _ = _elem_ty_and_len(inc_nd.ty)
                    tmp = LIRNode(
                        uid=fn.alloc_uid(),
                        op="EXTRACT_0",
                        ty=_make_vec_ty(inc_elem, len(narrow_swz)),
                        args=[inc_uid],
                        swizzle=list(narrow_swz),
                    )
                    pbb.nodes.append(tmp)
                    uid_to_bb[tmp.uid] = pbb
                    uid_to_node[tmp.uid] = tmp
                    res = _dce_simplify_swizzle(fn, tmp, uid_to_bb, uid_to_node)
                    in_uids.append(res.uid)
                # cmpbe_add_phi_node_src (0x1da72d0) prepends each edge, reversing order.
                new_phi.args = list(reversed(in_uids))
                if node.phi_preds is not None and len(node.phi_preds) == len(node.args):
                    new_phi.phi_preds = list(reversed(pred_ids))
                widen = LIRNode(
                    uid=fn.alloc_uid(),
                    op="EXTRACT_0",
                    ty=node.ty,
                    args=[new_phi.uid],
                    swizzle=widen_swz,
                )
                node_bb.nodes.append(widen)
                uid_to_bb[widen.uid] = node_bb
                uid_to_node[widen.uid] = widen
                live[widen.uid] = mask
                _cmpbep_node_replace(fn, node, widen, uid_to_bb, uid_to_node)
                # Dead PHI sweep (0x1d82e1c..0x1d82e44): remove dead PHI and emit UNDEF tombstone.
                node_bb.nodes.remove(node)
                undef_tomb = LIRNode(uid=fn.alloc_uid(), op="UNDEF", ty=node.ty, st=2)
                node_bb.nodes.append(undef_tomb)
                uid_to_bb[undef_tomb.uid] = node_bb
                uid_to_node[undef_tomb.uid] = undef_tomb
                changed = True
                return

            # Case 3: Lane-wise vector ALU narrowing (0x1d84eb8..0x1d85864)
            is_lanewise = (
                node.op in _DCE_LANEWISE_OPS
                or (node.op in _DCE_LANEWISE_LT5_OPS and orig_lanes < 5)
            )
            if not is_lanewise:
                return
            # Skip op_5(LD_VAR, op_85) here only when users lack swizzle metadata
            # (fallback heuristic below handles legacy swizzle-less dumps).
            if node.op == "op_5" and len(node.args) == 2:
                r1 = uid_to_node.get(node.args[1])
                if r1 is not None and r1.op == "EXTRACT_0" and len(r1.args) == 1:
                    r1_in = uid_to_node.get(r1.args[0])
                    if r1_in is not None and r1_in.op == "op_85" and r1_in.ty == "f32":
                        op5_users = [
                            u for blk in fn.blocks for u in blk.nodes
                            if u.st != 2 and node.uid in u.args
                        ]
                        if any(u.op == "EXTRACT_0" and u.swizzle is None for u in op5_users):
                            return

            new_args: list[int] = []
            for arg_uid in list(node.args):
                src = uid_to_node.get(arg_uid)
                if src is None:
                    return
                src_elem, src_len = _elem_ty_and_len(src.ty)
                if src_len == 1:
                    new_args.append(src.uid)
                    continue
                src_bb = uid_to_bb[src.uid]
                tmp = LIRNode(
                    uid=fn.alloc_uid(),
                    op="EXTRACT_0",
                    ty=_make_vec_ty(src_elem, len(narrow_swz)),
                    args=[src.uid],
                    swizzle=list(narrow_swz),
                )
                src_bb.nodes.append(tmp)
                uid_to_bb[tmp.uid] = src_bb
                uid_to_node[tmp.uid] = tmp
                res = _dce_simplify_swizzle(fn, tmp, uid_to_bb, uid_to_node)
                new_args.append(res.uid)

            narrow = LIRNode(
                uid=fn.alloc_uid(),
                op=node.op,
                ty=narrow_ty,
                args=new_args,
                imm_text=node.imm_text,
                tags=set(node.tags),
            )
            node_bb.nodes.append(narrow)
            uid_to_bb[narrow.uid] = node_bb
            uid_to_node[narrow.uid] = narrow
            widen = LIRNode(
                uid=fn.alloc_uid(),
                op="EXTRACT_0",
                ty=node.ty,
                args=[narrow.uid],
                swizzle=widen_swz,
            )
            node_bb.nodes.append(widen)
            uid_to_bb[widen.uid] = node_bb
            uid_to_node[widen.uid] = widen
            live[widen.uid] = mask
            _cmpbep_node_replace(fn, node, widen, uid_to_bb, uid_to_node)
            changed = True

        from mali_r54p3_cmpbe.passes.cfg_legalize import compute_dominance_information
        rpo_ids = compute_dominance_information(fn).rpo_order
        rpo_blocks = [fn.block_by_id(bid) for bid in rpo_ids if fn.block_by_id(bid) is not None]
        if len(rpo_blocks) < len(fn.blocks):
            seen_bids = {blk.bb_id for blk in rpo_blocks}
            rpo_blocks.extend(blk for blk in fn.blocks if blk.bb_id not in seen_bids)
        uc_narrow = fn.use_counts()
        for b in rpo_blocks:
            # 0x1d82da0..0x1d82ddc: process_node(branch_cond) first
            bcond_uid = b.cond_uid if (len(b.succs) == 2 and b.cond_uid is not None) else None
            if len(b.succs) == 2 and bcond_uid is None:
                for nd in reversed(b.nodes):
                    if nd.st != 2 and nd.op != "CONST" and nd.ty in ("b8", "b16", "b32", "i1") and uc_narrow.get(nd.uid, 0) == 0:
                        bcond_uid = nd.uid
                        break
                if bcond_uid is None:
                    for nd in reversed(b.nodes):
                        if nd.st != 2 and nd.op != "CONST" and nd.ty in ("b8", "b16", "b32", "i1"):
                            bcond_uid = nd.uid
                            break
            if bcond_uid is not None:
                bcond_nd = uid_to_node.get(bcond_uid)
                if bcond_nd is not None and bcond_nd.st != 2 and bcond_nd.uid not in initial_dead:
                    narrow_node(bcond_nd)
            # 0x1d82e64..0x1d82e94: only invoke process_node on side-effecting roots (bit 0)
            for idx, nd in enumerate(list(b.nodes)):
                if nd.st == 2 or nd.uid in initial_dead:
                    continue
                _, n_vlen = _elem_ty_and_len(nd.ty)
                is_pure_for_liveness = (
                    (nd.op in DCE_PURE_OPS and nd.op != "LD_BUF_BASE")
                    or nd.op in ("PHI", "op_66")
                    or (nd.op in _DCE_LANEWISE_OPS or nd.op in _DCE_LANEWISE_LT5_OPS)
                )
                is_branch_cond = (len(b.succs) == 2 and (nd.uid == bcond_uid if bcond_uid is not None else idx == len(b.nodes) - 1))
                if not is_pure_for_liveness or is_branch_cond:
                    narrow_node(nd)

        if initial_dead:
            still_referenced = {a for b in fn.blocks for n in b.nodes for a in n.args}
            truly_dead = initial_dead - still_referenced
            if truly_dead:
                for b in fn.blocks:
                    kept = [n for n in b.nodes if n.uid not in truly_dead]
                    if len(kept) != len(b.nodes):
                        b.nodes = kept
                        changed = True

        nmap = fn.node_map()
        for b in fn.blocks:
            # Demanded-lane vector narrowing (0x1d86dc0): op_5.v4f32(lhs, EXTRACT_0.v4f32(op_85.f32))
            # when all live users only demand lanes 0..1 (EXTRACT_0.v2f32 / EXTRACT_0.f32).
            for vec_op in list(b.nodes):
                if vec_op.st == 2 or vec_op.op != "op_5" or vec_op.ty != "v4f32" or len(vec_op.args) != 2:
                    continue
                rhs_rec = nmap.get(vec_op.args[1])
                if rhs_rec is None or rhs_rec[1].op != "EXTRACT_0" or len(rhs_rec[1].args) != 1:
                    continue
                rhs_inner = nmap.get(rhs_rec[1].args[0])
                if rhs_inner is None or rhs_inner[1].op != "op_85" or rhs_inner[1].ty != "f32":
                    continue
                users = [
                    u for blk in fn.blocks for u in blk.nodes
                    if u.st != 2 and vec_op.uid in u.args
                ]
                if not users:
                    continue
                if (
                    any(u.swizzle is None for u in users)
                    and all(u.op == "EXTRACT_0" and u.ty in ("v2f32", "v3f32", "f32") for u in users)
                ):
                    has_v3 = any(u.ty == "v3f32" for u in users)
                    has_v2 = any(u.ty == "v2f32" for u in users)
                    f32_cnt = sum(1 for u in users if u.ty == "f32")
                    max_swz = max(
                        (max(u.swizzle) for u in users if u.swizzle is not None and u.swizzle),
                        default=-1,
                    )
                    if has_v3 or (not has_v2 and f32_cnt == 3) or max_swz == 2:
                        nt = "v3f32"
                        n_lanes = 3
                    elif has_v2 or (f32_cnt <= 2 and max_swz < 2):
                        nt = "v2f32"
                        n_lanes = 2
                    else:
                        continue
                    uid_to_bb = {nd.uid: blk for blk in fn.blocks for nd in blk.nodes}
                    uid_to_node = {nd.uid: nd for blk in fn.blocks for nd in blk.nodes}
                    tmp_rhs = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=nt, args=[vec_op.args[1]], st=2, swizzle=list(range(n_lanes)))
                    ex_rhs = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=nt, args=[rhs_inner[1].uid], swizzle=[0] * n_lanes)
                    ex_lhs = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty=nt, args=[vec_op.args[0]], swizzle=list(range(n_lanes)))
                    narrow = LIRNode(uid=fn.alloc_uid(), op="op_5", ty=nt, args=[ex_lhs.uid, ex_rhs.uid])
                    widen = LIRNode(uid=fn.alloc_uid(), op="EXTRACT_0", ty="v4f32", args=[narrow.uid], swizzle=list(range(n_lanes)) + [-1] * (4 - n_lanes))
                    for new_nd in (tmp_rhs, ex_rhs, ex_lhs, narrow, widen):
                        b.nodes.append(new_nd)
                        uid_to_bb[new_nd.uid] = b
                        uid_to_node[new_nd.uid] = new_nd
                    _cmpbep_node_replace(fn, vec_op, widen, uid_to_bb, uid_to_node)
                    changed = True

    return changed


def remove_undefined_stores(fn: LIRFunction) -> bool:
    """Delete stores whose value operand is UNDEF (remove_undefined_stores 0x1d85ea0)."""
    uid_to_node = {n.uid: n for b in fn.blocks for n in b.nodes}
    changed = False
    for b in fn.blocks:
        kept: list[LIRNode] = []
        for n in b.nodes:
            if n.op in ("ST_BUF", "ST_ATTR", "ST_VAR", "ST_TILE") and len(n.args) >= 2:
                val_n = uid_to_node.get(n.args[1])
                if val_n is not None and val_n.op == "UNDEF":
                    changed = True
                    continue
            kept.append(n)
        b.nodes = kept
    return changed


def p_remove_undefs(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Remove stores of UNDEF values (remove_undefined_stores 0x1d85ea0)."""
    changed = False
    for fn in mod.functions:
        if remove_undefined_stores(fn):
            changed = True
    return changed
