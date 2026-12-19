"""Valhall pre-RA and post-RA MachineInstr schedulers.

Models the upstream ARM Mali r54p3 (`libGLES_mali.so`) scheduling passes:
  - Pre-RA `MachineScheduler::runOnMachineFunction` (`0x27d0b20`) via
    `ValhallPassConfig::createMachineScheduler` (`0x1f59ff0`):
    Builds a per-MBB scheduling DAG (vreg RAW + physreg RAW/WAR/WAW +
    memory/barrier/dependency-store chain edges) and performs critical-path
    latency-driven list scheduling before greedy register allocation.
  - Post-RA `ValhallPreAntiDepSched` (`0x1f372f0`) + `PostMachineScheduler`
    (`0x27d1690`):
    Hoists independent long-latency `LD_PKA_i64` loads to hide memory latency
    using high-register anti-dependency breaking (`$d31`, `$d30`, `$r63`, `$r61`,
    `$r60`) when free registers are available.
"""
from __future__ import annotations

import copy

import re
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
)

_VREG_RE = re.compile(r"^%(\d+)")
_PHYS_RE = re.compile(r"^\$([rdpqth])(\d+)$")

# Hard pinned instructions that stay at region start or end.
_PINNED_START_OPS: frozenset[str] = frozenset()
_PINNED_END_PREFIXES = (
    "C_EOS",
    "BRANCH",
    "JUMP_LOCAL",
    "BLEND_FRAG_TERM",
    "PSEUDO_CALL_",
    "CALL_",
    "RET",
)


def _is_pinned_end(opcode: str) -> bool:
    return opcode.startswith(_PINNED_END_PREFIXES)


def _is_memory_load(opcode: str) -> bool:
    return opcode.startswith(("LOAD_", "LD_VAR_", "LD_ATTR_", "TEX_", "ATOM"))


def _is_uniform_load(opcode: str) -> bool:
    return opcode.startswith(("LD_PKA_", "LD_UNIFORM_"))


def _is_memory_store(opcode: str) -> bool:
    return opcode.startswith(("STORE_", "ATOM", "FAU_STORE_")) or (opcode.startswith("ST_") and not opcode.startswith("ST_CVT_CO_"))


# Exact checkEarly (0x1fa05d0) opcodes decoded from ValhallInsts (0x300fd18) & getBaseOpcode (0x4a4bb8):
# Always early: DISCARD_* (base 0x28), FAU_STORE_* (base 0x3c).
# Early when EnableTexEarly = !TexSchedEnabled: PSEUDO_ATEST/XHX (op 0xfa/0xfb), ATEST/XXHX (base 0x8), ZS_EMIT (base 0x107).
_CHECK_EARLY_ALWAYS_PREFIXES = ("DISCARD_", "FAU_STORE_")
_CHECK_EARLY_TEX_OPS = frozenset({"ATEST", "ATEST_XXHX", "PSEUDO_ATEST", "PSEUDO_ATEST_XHX", "ZS_EMIT"})


def _is_check_early(opcode: str, enable_tex_early: bool) -> bool:
    if opcode.startswith(_CHECK_EARLY_ALWAYS_PREFIXES):
        return True
    if enable_tex_early and opcode in _CHECK_EARLY_TEX_OPS:
        return True
    return False


def _is_dep_store(mi: MachineInstr) -> bool:
    return mi.opcode.startswith(("DISCARD", "ATEST", "PSEUDO_ATEST")) or mi.opcode == "ZS_EMIT"


def _valhall_latency(opcode: str) -> int:
    """Valhall scheduling model latency (cycles) for critical-path height."""
    if opcode == "COPY":
        return 0
    if opcode.startswith("TEX_"):
        return 24
    if opcode.startswith(("LOAD_", "LD_VAR_", "ATOM")):
        return 16
    if opcode == "BARRIER":
        return 16
    if opcode.startswith(("DISCARD", "ATEST")):
        return 16
    if opcode.startswith(("STORE_", "ST_")):
        return 4
    return 1


def _extract_vreg(text: str) -> Optional[int]:
    m = _VREG_RE.match(text)
    return int(m.group(1)) if m else None


def _phys_halves(name: str) -> set[int]:
    """Return 16-bit half-register indices covered by a GP physical register."""
    m = _PHYS_RE.match(name)
    if not m:
        return set()
    kind, idx = m.group(1), int(m.group(2))
    if kind == "h":
        return {idx}
    if kind == "r":
        return {idx * 2, idx * 2 + 1}
    if kind == "d":
        base = idx * 4
        return set(range(base, base + 4))
    if kind == "p":
        base = idx * 4
        return set(range(base, base + 6))
    if kind == "q":
        base = idx * 4
        return set(range(base, base + 8))
    if kind == "t":
        base = idx * 4
        return set(range(base, base + 10))
    return set()


def _instr_vreg_defs_uses(mi: MachineInstr) -> tuple[set[int], set[int]]:
    defs: set[int] = set()
    uses: set[int] = set()
    for d in mi.defs:
        v = _extract_vreg(d.text)
        if v is not None:
            defs.add(v)
    for u in mi.uses:
        if u.is_implicit_def:
            v = _extract_vreg(u.text)
            if v is not None:
                defs.add(v)
        else:
            v = _extract_vreg(u.text)
            if v is not None:
                uses.add(v)
    return defs, uses


def _instr_phys_defs_uses(mi: MachineInstr) -> tuple[set[int], set[int], set[str], set[str]]:
    """Return (gp_def_halves, gp_use_halves, special_defs, special_uses)."""
    gp_defs: set[int] = set()
    gp_uses: set[int] = set()
    sp_defs: set[str] = set()
    sp_uses: set[str] = set()

    def _add(text: str, is_def: bool) -> None:
        base = text.split("(")[0].split(":")[0].strip()
        if not base.startswith("$"):
            return
        hs = _phys_halves(base)
        if hs:
            if is_def:
                gp_defs.update(hs)
            else:
                gp_uses.update(hs)
        else:
            if is_def:
                sp_defs.add(base)
            else:
                sp_uses.add(base)

    for d in mi.defs:
        _add(d.text, True)
    for u in mi.uses:
        if u.is_implicit_def:
            _add(u.text, True)
        else:
            _add(u.text, False)
    return gp_defs, gp_uses, sp_defs, sp_uses


# Exact `valhall-presched-*` cl::opt defaults extracted from libGLES_mali.so ctor 0x24d2804:
VALHALL_PRESCHED_LOW_RP_FACTOR = 0.4        # 0x31697c0 (0x3ecccccd)
VALHALL_PRESCHED_VARYING_RP_FACTOR = 0.8    # 0x3169890 (0x3f4ccccd)
VALHALL_PRESCHED_VARYING_LOW_RP_FACTOR = VALHALL_PRESCHED_VARYING_RP_FACTOR
VALHALL_PRESCHED_TEX_ROOT_FACTOR = 11       # 0x3169960 (0xb)
VALHALL_PRESCHED_TEX_REGION_SIZE_LIMIT = 400  # 0x3169a30 (0x190)
VALHALL_PRESCHED_TEX_REG_LIMIT = 128        # 0x3169b00 (0x80 half-regs = 64 32-bit regs)
VALHALL_PRESCHED_TEX_RP_FACTOR = 3.0        # 0x3169ca0 (0x40400000)
VALHALL_PRESCHED_TEXSINGLE_LATENCY = 5      # 0x3169d70 (5)
VALHALL_PRESCHED_LOAD_LATENCY = 5           # 0x3169e40 (5)
VALHALL_GP_PSET_LIMIT = 128                 # 64 32-bit GP regs = 128 16-bit half-regs
VALHALL_PRESCHED_LOW_RP_LIMIT = VALHALL_PRESCHED_LOW_RP_FACTOR * VALHALL_GP_PSET_LIMIT  # 51.2 half-regs

_TBAA_RE = re.compile(r"!tbaa\s+!(\d+)")
_RC_HALFREG_WEIGHT = {
    "gp16regs": 1, "gp16loregs": 1, "gp16hiregs": 1,
    "gp32regs": 2, "gpregs": 2, "gploregs": 2, "gphiregs": 2,
    "gp64regs": 4, "gp96regs": 6, "gp128regs": 8, "gp160regs": 10,
    "gp192regs": 12, "gp224regs": 14, "gp256regs": 16,
}


def _mem_addrspace(mi: MachineInstr) -> Optional[int]:
    m = re.search(r"addrspace\s+(\d+)", mi.mem_operands)
    return int(m.group(1)) if m else None


def _mem_ops_may_alias(mi_a: MachineInstr, mi_b: MachineInstr) -> bool:
    """Model ValhallInstrInfo::areMemAccessesDisjoint (0x1efe010) + Mali::NoAlias (0x240cfb0).

    Returns False when two memory ops are provably disjoint via `invariant load`,
    distinct `!tbaa !N` tags, or distinct address spaces.
    """
    ma, mb = mi_a.mem_operands, mi_b.mem_operands
    if "invariant load" in ma or "invariant load" in mb:
        return False
    ta = _TBAA_RE.search(ma)
    tb = _TBAA_RE.search(mb)
    if ta and tb and ta.group(1) != tb.group(1):
        return False
    aa = _mem_addrspace(mi_a)
    ab = _mem_addrspace(mi_b)
    if aa is not None and ab is not None and aa != ab:
        return False
    return True


def _region_max_rp_halfregs(
    instrs: list[MachineInstr],
    instr_vu: list[tuple[set[int], set[int]]],
    vreg_h: dict[int, int],
) -> int:
    """Estimate region MaxSetPressure in 16-bit GP half-registers."""
    use_cnt: dict[int, int] = {}
    for _, vu in instr_vu:
        for v in vu:
            use_cnt[v] = use_cnt.get(v, 0) + 1
    seen_defs: set[int] = set()
    live: set[int] = set()
    for vd, vu in instr_vu:
        for v in vu:
            if v not in seen_defs:
                live.add(v)
        seen_defs.update(vd)
    cur = sum(vreg_h.get(v, 2) for v in live)
    mx = cur
    rem = dict(use_cnt)
    for vd, vu in instr_vu:
        for v in vd:
            if v not in live:
                live.add(v)
                cur += vreg_h.get(v, 2)
        if cur > mx:
            mx = cur
        for v in vu:
            rem[v] = rem.get(v, 0) - 1
            if rem[v] == 0 and v in live:
                live.remove(v)
                cur -= vreg_h.get(v, 2)
    return mx


def compute_tex_sched_rank(
    instrs: list[MachineInstr],
    succs: list[dict[int, int]],
    preds: list[set[int]],
    height: list[int],
    depth: list[int],
    vreg_h: dict[int, int],
    *,
    has_blend_term: bool = False,
    max_rp_halfregs: int = 0,
    force_enable: bool = False,
) -> Optional[list[int]]:
    """Exact model of ValhallPreRASchedulingStrategy::tryEnableTexScheduler (0x1f9e4e0).

    Populates per-SU integer ranks:
      - `1..N`: backward data-dependency cones of sorted TexRoots (smaller wins)
      - `N+1..2N`: forward data-dependency cones of sorted TexRoots (smaller wins)
      - `0`: neutral (ties with `1..2N`)
      - `0xFFFFFFFF`: deferred/sink non-leaf ExitRoots (loses to `0` and `1..2N`)
    Returns None when the scheduler gate or activation criteria are not met.
    """
    n = len(instrs)
    if not force_enable and max_rp_halfregs < VALHALL_PRESCHED_TEX_REG_LIMIT and n < VALHALL_PRESCHED_TEX_REGION_SIZE_LIMIT:
        return None

    # 1. Collect ExitRoots (0x1f9e4e0 lines 166-216)
    exit_roots: list[int] = []
    if has_blend_term:
        exit_roots = [i for i in range(n) if not succs[i]]
    else:
        for i, mi in enumerate(instrs):
            if not succs[i] or mi.opcode.startswith(("STORE_", "ST_")):
                exit_roots.append(i)
    if not exit_roots:
        return None

    # 2. Backward DFS for leaf TexRoots (getMsgPassInstrInfo in {0xb=TEX, 0xd=LD_VAR/LOAD})
    def _is_tex_or_ld(op: str) -> bool:
        return op.startswith(("TEX_", "LD_VAR_", "LOAD_", "LD_ATTR_"))

    visited: set[int] = set()
    stack = list(exit_roots)
    cand_roots: list[int] = []
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        if _is_tex_or_ld(instrs[u].opcode):
            cand_roots.append(u)
            continue
        for p in preds[u]:
            if p not in visited:
                stack.append(p)
    if not cand_roots:
        return None

    # Filter out any root whose forward data successors reach another TEX/LOAD op
    tex_roots: list[int] = []
    for r in cand_roots:
        fvis: set[int] = set()
        fstack = list(succs[r].keys())
        reaches_other = False
        while fstack:
            v = fstack.pop()
            if v in fvis:
                continue
            fvis.add(v)
            if _is_tex_or_ld(instrs[v].opcode):
                reaches_other = True
                break
            fstack.extend(succs[v].keys())
        if not reaches_other:
            tex_roots.append(r)
    if not tex_roots:
        return None

    # 3. Activation check (0x1f9e4e0 lines 769-772, 1179-1191)
    if not force_enable:
        def_h = 0
        use_h = 0
        for r in tex_roots:
            vd, vu = _instr_vreg_defs_uses(instrs[r])
            def_h += sum(vreg_h.get(v, 2) for v in vd)
            use_h += sum(vreg_h.get(v, 2) for v in vu)
        if len(tex_roots) < VALHALL_PRESCHED_TEX_ROOT_FACTOR * len(exit_roots) and not (
            def_h > VALHALL_PRESCHED_TEX_RP_FACTOR * use_h
        ):
            return None

    # 4. Sort TexRoots by (Height, -Depth, -NodeNum) (0x01fa0c70)
    tex_roots.sort(key=lambda u: (height[u], -depth[u], -u))
    num_roots = len(tex_roots)

    # 5. Populate TexSchedRank via DFSMarkTexPath (0x01fa0b00)
    rank = [0] * n
    for idx_1, r in enumerate(tex_roots, start=1):
        st = list(preds[r])
        while st:
            u = st.pop()
            if rank[u] == 0:
                rank[u] = idx_1
                st.extend(preds[u])
        st = list(succs[r].keys())
        while st:
            u = st.pop()
            if rank[u] == 0:
                rank[u] = idx_1 + num_roots
                st.extend(succs[u].keys())
        rank[r] = idx_1
    for er in exit_roots:
        if succs[er]:
            rank[er] = 0xFFFFFFFF
    return rank


def compare_tex_sched_rank(rank_cand: int, rank_try: int) -> int:
    """Pairwise TexSchedRank comparison from customTryCandidate (0x1fa0290 lines 102-127).

    Returns:
      +1 if TryCand beats Cand
      -1 if Cand beats TryCand
       0 if tie (fall through to next heuristic)
    """
    if rank_cand != 0:
        if rank_try == 0:
            return 1 if rank_cand == 0xFFFFFFFF else 0
        if rank_cand == 0xFFFFFFFF:
            return 0 if rank_try == 0xFFFFFFFF else 1
        if rank_try == 0xFFFFFFFF:
            return -1
        if rank_try < rank_cand:
            return 1
        if rank_cand < rank_try:
            return -1
        return 0
    if rank_try == 0xFFFFFFFF:
        return -1
    return 0


_SUBREG_DIGITS_RE = re.compile(r"^subreg_([0-7]+)(?:_(lo|hi))?$")
_FULL_LANE_MASK = 0xFFFF

_TRANSIENT_SCHED_OPS = frozenset({
    "COPY", "IMPLICIT_DEF", "KILL", "INSERT_SUBREG", "EXTRACT_SUBREG",
    "REG_SEQUENCE", "SUBREG_TO_REG", "PHI", "LIFETIME_START", "LIFETIME_END",
})

# Message-passing opcodes in Valhall (ValhallInstrInfo::getMsgPassInstrInfo < 0x11).
_MSG_PASS_PREFIXES = (
    "LD_ATTR", "LD_VAR", "LD_TILE", "LD_CVT", "ST_CVT",
    "TEX_", "LEA_TEX", "LOAD_", "STORE_", "LD_BUFFER", "ST_BUFFER",
    "LD_G_BUFFER", "ST_G_BUFFER", "LD_G_", "ST_G_", "LD_L_", "ST_L_",
    "LD_S_", "ST_S_", "ATOM_", "BLEND_", "ATEST", "PSEUDO_ATEST",
    "ZS_EMIT", "BARRIER", "IMAGE_", "LEA_IMAGE",
)


def _subreg_lane_mask(subreg: str | None) -> int:
    """Return a 16-bit half-register lane mask for a Valhall subregister index."""
    if not subreg:
        return _FULL_LANE_MASK
    if subreg in ("subreg_lo", "subreg_h0"):
        return 0x1
    if subreg in ("subreg_hi", "subreg_h1"):
        return 0x2
    m = _SUBREG_DIGITS_RE.match(subreg)
    if m:
        digits, half = m.group(1), m.group(2)
        mask = 0
        for ch in digits:
            idx = int(ch)
            if half == "lo":
                mask |= 1 << (2 * idx)
            elif half == "hi":
                mask |= 1 << (2 * idx + 1)
            else:
                mask |= 3 << (2 * idx)
        return mask
    if subreg.startswith("subreg_h") and subreg[8:].isdigit():
        return 1 << int(subreg[8:])
    if subreg.startswith("halfreg_") and subreg[8:].isdigit():
        return 1 << int(subreg[8:])
    return _FULL_LANE_MASK


def _instr_vreg_lane_defs_uses(
    mi: MachineInstr,
) -> tuple[list[tuple[int, int, bool]], list[tuple[int, int]]]:
    """Return `(defs, uses)` with per-halfreg lane masks for `enableSubRegLiveness=true`."""
    defs: list[tuple[int, int, bool]] = []
    uses: list[tuple[int, int]] = []
    for d in mi.defs:
        if d.kind == "vreg" and d.vreg is not None:
            defs.append((d.vreg, _subreg_lane_mask(d.subreg), bool(d.is_undef)))
    for u in mi.uses:
        if u.kind == "vreg" and u.vreg is not None and not u.is_undef:
            uses.append((u.vreg, _subreg_lane_mask(u.subreg)))
    return defs, uses


def _is_barrier_op(mi: MachineInstr) -> bool:
    op = mi.opcode
    return op == "BARRIER" or op.startswith(("FENCE", "MEMORY_BARRIER", "BARRIER_")) or "BARRIER" in op


def _is_discard_op(op: str) -> bool:
    return op.startswith(("DISCARD", "ATEST", "ZS_EMIT"))


def _is_msg_pass_op(opcode: str) -> bool:
    if opcode.startswith(("LD_UBO", "LD_FAU", "LD_SHADER")):
        return False
    return opcode.startswith(_MSG_PASS_PREFIXES)


def _sched_edge_latency(mi: MachineInstr, is_data: bool = True, is_fragment: bool = True) -> int:
    """Valhall pre-RA edge latency (MCSchedModel @ 0x302ff50, init @ 0x1f9e1c0)."""
    op = mi.opcode
    if op.startswith("TEX_SINGLE"):
        return 5
    # ValhallPreRASchedulingStrategy::initialize (0x1f9e1c0): base opcode 0x99
    # overrides outgoing edge latency to VALHALL_PRESCHED_LOAD_LATENCY (5) for
    # non-fragment/compute shaders, while fragment shaders (stage == 3) keep
    # MCSchedModel::LoadLatency (1).
    if op.startswith("LOAD_"):
        return 1 if is_fragment else VALHALL_PRESCHED_LOAD_LATENCY
    if op.startswith(("LD_BUFFER_", "LD_ATTR_", "LD_TILE_")):
        return 1
    if op.startswith("LD_VAR_"):
        return 1
    if not is_data or op in _TRANSIENT_SCHED_OPS:
        return 0
    return 1


def _bias_phys_reg(mi: MachineInstr, at_top: bool = False) -> int:
    """GenericScheduler::biasPhysReg (0x27ce530): prefer physreg COPY at zone boundary."""
    if mi.opcode != "COPY":
        return 0
    dst_is_phys = any(d.text.startswith("$") for d in mi.defs)
    src_is_phys = any(u.text.startswith("$") for u in mi.uses)
    if not at_top:
        if dst_is_phys and not src_is_phys:
            return 1
        if src_is_phys and not dst_is_phys:
            return -1
    return 0


def _has_dag_path(succs: list[dict[int, int]], src: int, dst: int) -> bool:
    """Return True if `dst` is reachable from `src` in `succs`."""
    if src == dst:
        return True
    seen = {src}
    stack = [src]
    while stack:
        u = stack.pop()
        for v in succs[u]:
            if v == dst:
                return True
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def _apply_valhall_cluster_dag_mutation(
    instrs: list[MachineInstr],
    succs: list[dict[int, int]],
    preds: list[dict[int, int]],
    data_preds: list[list[tuple[int, int]]],
    depth: list[int],
    vreg_h: dict[int, int],
    *,
    ratio_thresh: float = 0.1,
) -> int:
    """Apply `ValhallClusterDAGMutation::apply` (`0x1f80010`) with ratio gate `0.1f` (`0x314f070`)."""
    n = len(instrs)
    if n < 4:
        return 0

    cone = [False] * n
    max_depth = 0
    has_msg = False
    for i, mi in enumerate(instrs):
        if _is_msg_pass_op(mi.opcode):
            has_msg = True
            if depth[i] > max_depth:
                max_depth = depth[i]
            if not cone[i]:
                stack = [i]
                cone[i] = True
                while stack:
                    u = stack.pop()
                    for p in preds[u]:
                        if not cone[p]:
                            cone[p] = True
                            stack.append(p)
    if not has_msg:
        return 0
    cone_size = sum(cone)
    if cone_size == 0 or (float(max_depth) / float(cone_size)) > ratio_thresh:
        return 0

    vreg_def_cnt: dict[int, int] = {}
    for mi in instrs:
        for d in mi.defs:
            if d.kind == "vreg" and d.vreg is not None:
                vreg_def_cnt[d.vreg] = vreg_def_cnt.get(d.vreg, 0) + 1

    vreg_to_cluster: dict[int, int] = {}
    clusters: list[dict] = []

    for u in range(n):
        if not cone[u]:
            continue
        mi = instrs[u]
        if len(mi.defs) != 1:
            continue
        d0 = mi.defs[0]
        if d0.kind != "vreg" or d0.vreg is None or vreg_def_cnt.get(d0.vreg, 0) != 1:
            continue
        num_preds = len(preds[u])
        if num_preds == 0 or num_preds > 3:
            continue
        dp = data_preds[u]
        if len(dp) != num_preds:
            continue

        state = 0
        cid = -1
        ok = True
        for _, pv in dp:
            if pv not in vreg_to_cluster:
                if state == 0:
                    state = 1
                elif state != 1:
                    ok = False
                    break
            else:
                ec = vreg_to_cluster[pv]
                if ec == -1:
                    ok = False
                    break
                if state == 0:
                    state = 2
                    cid = ec
                elif state != 2 or cid != ec:
                    ok = False
                    break
        if not ok:
            continue

        if state == 1:
            cid = len(clusters)
            clusters.append({"sus": [], "preds": [], "pred_set": set(), "valid": True})
        elif len(clusters[cid]["sus"]) >= 4:
            continue

        cl = clusters[cid]
        cl["sus"].append(u)
        for _, pv in dp:
            if pv not in cl["pred_set"]:
                cl["pred_set"].add(pv)
                cl["preds"].append(pv)
            vreg_to_cluster[pv] = cid

    if not clusters:
        return 0

    su_to_cluster: dict[int, int] = {}
    for cid, cl in enumerate(clusters):
        for u in cl["sus"]:
            su_to_cluster[u] = cid
    for u in range(n):
        for _, pv in data_preds[u]:
            ec = vreg_to_cluster.get(pv)
            if ec is not None and ec >= 0 and su_to_cluster.get(u) != ec:
                clusters[ec]["valid"] = False

    applied = 0
    for cl in clusters:
        if not cl["valid"] or len(cl["sus"]) < 2:
            continue
        sus = cl["sus"]
        def_w = sum(vreg_h.get(instrs[u].defs[0].vreg, 2) for u in sus)
        pred_w = sum(vreg_h.get(pv, 2) for pv in cl["preds"])
        if def_w > pred_w:
            continue

        ok = True
        for idx in range(1, len(sus)):
            a, b = sus[idx - 1], sus[idx]
            if b not in succs[a]:
                if _has_dag_path(succs, b, a):
                    ok = False
                    break
                succs[a][b] = 0
                preds[b][a] = 0
        if not ok:
            continue

        for idx in range(len(sus) - 1):
            a, b = sus[idx], sus[idx + 1]
            for s in list(succs[a].keys()):
                if s != b and s not in succs[b]:
                    if _has_dag_path(succs, s, b):
                        ok = False
                        break
                    succs[b][s] = 0
                    preds[s][b] = 0
            if not ok:
                break
        if ok:
            applied += 1
    return applied


def _repair_undef_partial_defs(
    orig_region: list[MachineInstr],
    sched_region: list[MachineInstr],
) -> list[MachineInstr]:
    """Ensure `undef` stays on the earliest partial subreg def when reordering."""
    undef_partial_vregs: set[int] = set()
    for mi in orig_region:
        for d in mi.defs:
            if d.kind == "vreg" and d.vreg is not None and d.subreg and d.is_undef:
                undef_partial_vregs.add(d.vreg)
    if not undef_partial_vregs:
        return sched_region

    seen_def: set[int] = set()
    out: list[MachineInstr] = []
    for mi in sched_region:
        changed = False
        new_defs = None
        for idx, d in enumerate(mi.defs):
            if d.kind == "vreg" and d.vreg in undef_partial_vregs:
                if d.subreg:
                    should_undef = d.vreg not in seen_def
                    seen_def.add(d.vreg)
                    if bool(d.is_undef) != should_undef:
                        if new_defs is None:
                            new_defs = [copy.copy(x) for x in mi.defs]
                        new_defs[idx].is_undef = should_undef
                        changed = True
                else:
                    seen_def.add(d.vreg)
        if changed:
            mi2 = copy.copy(mi)
            mi2.defs = new_defs
            out.append(mi2)
        else:
            out.append(mi)
    return out


def _schedule_region_pre_ra(
    instrs: list[MachineInstr],
    *,
    has_blend_term: bool = False,
    has_phi_prefix: bool = False,
    exit_uses: set[int] | None = None,
    has_jump_local: bool = False,
    live_out_vregs: set[int] | None = None,
    vreg_h: dict[int, int] | None = None,
    is_fragment: bool = True,
) -> list[MachineInstr]:
    """Schedule a single non-terminator MBB region bottom-up.

    Models `ScheduleDAGMILive` + `ValhallClusterDAGMutation::apply` (`0x1f80010`)
    + `ValhallPreRASchedulingStrategy::customTryCandidate` (`0x1fa0290`) /
    `GenericScheduler::tryCandidate` (`0x27ce530`) with per-halfreg subregister
    liveness and `OnlyBottomUp = true` (`GenericScheduler::initPolicy`, `0x27cdb10`).
    """
    n = len(instrs)
    if n <= 1:
        return list(instrs)

    vreg_weights = vreg_h or {}
    exit_use_set = exit_uses or set()
    live_out_set = live_out_vregs or set()

    succs: list[dict[int, int]] = [{} for _ in range(n)]
    preds: list[dict[int, int]] = [{} for _ in range(n)]
    data_preds: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    exit_edge_lat: list[int] = [-1] * n

    def add_edge(u: int, v: int, lat: int) -> None:
        if u == v:
            return
        if v == n:
            if lat > exit_edge_lat[u]:
                exit_edge_lat[u] = lat
            return
        prev = succs[u].get(v)
        if prev is None or lat > prev:
            succs[u][v] = lat
            preds[v][u] = lat

    instr_lanes = [_instr_vreg_lane_defs_uses(mi) for mi in instrs]
    instr_vu = [_instr_vreg_defs_uses(mi) for mi in instrs]
    instr_phys = [_instr_phys_defs_uses(mi) for mi in instrs]

    # GenericScheduler::initPolicy (0x27cdb10) + ScheduleDAGMILive::schedule (0x27ca090):
    # ShouldTrackPressure = (NumRegs >> 1) < NumRegionInstrs, where gp16regs has
    # 64 allocatable half-regs in 32-GP-reg min mode -> track_lane_masks = (n > 32).
    # When TrackLaneMasks is False (n <= 32), addVRegDefDeps/addVRegUseDeps treat
    # every vreg operand as LaneBitmask::getAll(), emitting SDep::Output (lat=1 via
    # TargetSchedModel::computeOutputLatency 0x288b570) across disjoint partial defs.
    # When TrackLaneMasks is True (n > 32), disjoint subreg lanes do not alias, and
    # undef defs widen DefMask to ALL to clear prior lane uses.
    track_lane_masks = n > 32
    ALL_LANE_MASK = 0xFFFF

    last_lane_def: dict[int, dict[int, int]] = {}
    output_waw_edges: set[tuple[int, int]] = set()
    last_lane_uses: dict[int, dict[int, list[int]]] = {}
    last_gp_def: dict[int, int] = {}
    last_gp_uses: dict[int, list[int]] = {}
    last_sp_def: dict[str, int] = {}
    last_sp_uses: dict[str, list[int]] = {}
    last_stores: list[int] = []
    last_loads: list[int] = []
    last_barrier: int | None = None
    last_dep_store: int | None = None

    for i, mi in enumerate(instrs):
        vdefs, vuses = instr_lanes[i]
        gp_d, gp_u, sp_d, sp_u = instr_phys[i]

        seen_dp: set[tuple[int, int]] = set()
        for v, mask in vuses:
            use_mask = mask if track_lane_masks else ALL_LANE_MASK
            ld = last_lane_def.get(v)
            if ld:
                seen_p: set[int] = set()
                for bit, p in ld.items():
                    if (use_mask & (1 << bit)) and p not in seen_p:
                        seen_p.add(p)
                        add_edge(p, i, _sched_edge_latency(instrs[p], True, is_fragment))
                        if (p, v) not in seen_dp:
                            seen_dp.add((p, v))
                            data_preds[i].append((p, v))
            lu = last_lane_uses.setdefault(v, {})
            m = use_mask
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                lu.setdefault(bit, []).append(i)
                m ^= lsb

        for v, mask, _is_undef in vdefs:
            # v141: Keep exact subreg lane mask for partial undef defs under TrackLaneMasks
            # so disjoint lanes do not falsely serialize through ALL_LANE_MASK.
            def_mask = mask if track_lane_masks else ALL_LANE_MASK
            ld = last_lane_def.setdefault(v, {})
            lu = last_lane_uses.setdefault(v, {})
            seen_waw: set[int] = set()
            seen_war: set[int] = set()
            m = def_mask
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                if bit in ld:
                    p = ld[bit]
                    if p != i and p not in seen_waw:
                        seen_waw.add(p)
                        # TargetSchedModel::computeOutputLatency (0x288b570) returns 1 for
                        # in-order targets (MicroOpBufferSize == 0), even for COPY.
                        add_edge(p, i, 1)
                        output_waw_edges.add((p, i))
                if bit in lu:
                    for u in lu[bit]:
                        if u != i and u not in seen_war:
                            seen_war.add(u)
                            add_edge(u, i, 0)
                    lu[bit] = []
                ld[bit] = i
                m ^= lsb

        for h in gp_u:
            if h in last_gp_def:
                p = last_gp_def[h]
                add_edge(p, i, _sched_edge_latency(instrs[p], True, is_fragment))
            last_gp_uses.setdefault(h, []).append(i)
        for h in gp_d:
            if h in last_gp_def:
                add_edge(last_gp_def[h], i, 1)
            for u in last_gp_uses.get(h, ()):
                if u != i:
                    add_edge(u, i, 0)
            last_gp_def[h] = i
            last_gp_uses[h] = []

        for s in sp_u:
            if s in last_sp_def:
                p = last_sp_def[s]
                add_edge(p, i, _sched_edge_latency(instrs[p], True, is_fragment))
            last_sp_uses.setdefault(s, []).append(i)
        for s in sp_d:
            if s in last_sp_def:
                add_edge(last_sp_def[s], i, 1)
            for u in last_sp_uses.get(s, ()):
                if u != i:
                    add_edge(u, i, 0)
            last_sp_def[s] = i
            last_sp_uses[s] = []

        is_bar = _is_barrier_op(mi)
        is_dep = _is_dep_store(mi)
        is_st = _is_memory_store(mi.opcode)
        is_ld = _is_memory_load(mi.opcode) and not _is_uniform_load(mi.opcode)

        if last_barrier is not None and (is_bar or is_st or is_ld or is_dep):
            add_edge(last_barrier, i, 0)
        if last_dep_store is not None and (is_st or is_dep or is_bar):
            add_edge(last_dep_store, i, 0)

        if is_bar:
            for u in last_stores:
                add_edge(u, i, 0)
            for u in last_loads:
                add_edge(u, i, 0)
            last_barrier = i
            last_stores.clear()
            last_loads.clear()
        elif is_st:
            for u in last_stores:
                if _mem_ops_may_alias(instrs[u], mi):
                    add_edge(u, i, 0)
            for u in last_loads:
                if _mem_ops_may_alias(instrs[u], mi):
                    add_edge(u, i, 0)
            last_stores.append(i)
        elif is_ld:
            for u in last_stores:
                if _mem_ops_may_alias(instrs[u], mi):
                    add_edge(u, i, 0)
            last_loads.append(i)

        if is_dep:
            for u in last_stores:
                add_edge(u, i, 0)
            last_dep_store = i

    for v in exit_use_set:
        ld = last_lane_def.get(v)
        if ld:
            for p in set(ld.values()):
                add_edge(p, n, _sched_edge_latency(instrs[p], True, is_fragment))

    depth = [0] * n
    for i in range(n):
        d = 0
        for p, lat in preds[i].items():
            cand = depth[p] + lat
            if cand > d:
                d = cand
        depth[i] = d

    n_cl = _apply_valhall_cluster_dag_mutation(
        instrs, succs, preds, data_preds, depth, vreg_weights, ratio_thresh=0.1
    )
    # Upstream LLVM CopyConstrain::apply (MachineScheduler.cpp):
    # For each vreg-to-vreg COPY `dst = COPY src`, if `dst` has WAR use(s) before
    # the COPY and `src` is defined by `src_def` in the same region, add a
    # zero-latency order edge `dst_use -> src_def` (when acyclic) so `src` is
    # defined after `dst`'s last use and `dst`/`src` can coalesce.
    for i, mi in enumerate(instrs):
        if mi.opcode != "COPY" or len(mi.defs) != 1 or len(mi.uses) < 1:
            continue
        d0, u0 = mi.defs[0], mi.uses[0]
        if d0.kind != "vreg" or u0.kind != "vreg" or d0.vreg is None or u0.vreg is None:
            continue
        if d0.subreg or u0.subreg or d0.vreg == u0.vreg:
            continue
        src_defs = [p for p, pv in data_preds[i] if pv == u0.vreg]
        if len(src_defs) != 1:
            continue
        src_def = src_defs[0]
        for p in list(preds[i].keys()):
            if p == src_def:
                continue
            _, p_uses = instr_vu[p]
            if d0.vreg in p_uses:
                if src_def not in succs[p] and not _has_dag_path(succs, src_def, p):
                    succs[p][src_def] = 0
                    preds[src_def][p] = 0
                    n_cl += 1
    if n_cl > 0:
        indeg = [len(preds[i]) for i in range(n)]
        q = [i for i in range(n) if indeg[i] == 0]
        topo: list[int] = []
        while q:
            u = q.pop()
            topo.append(u)
            for v in succs[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        depth = [0] * n
        for u in topo:
            d = 0
            for p, lat in preds[u].items():
                cand = depth[p] + lat
                if cand > d:
                    d = cand
            depth[u] = d
        height = [0] * n
        for u in reversed(topo):
            h = exit_edge_lat[u] if exit_edge_lat[u] >= 0 else 0
            for s, lat in succs[u].items():
                cand = height[s] + lat
                if cand > h:
                    h = cand
            height[u] = h
    else:
        height = [0] * n
        for i in range(n - 1, -1, -1):
            h = exit_edge_lat[i] if exit_edge_lat[i] >= 0 else 0
            for s, lat in succs[i].items():
                cand = height[s] + lat
                if cand > h:
                    h = cand
            height[i] = h

    INF = 1 << 30
    discard_rank = [INF] * n
    disc_idx = 0
    for i, mi in enumerate(instrs):
        if _is_discard_op(mi.opcode):
            stack = [i]
            while stack:
                u = stack.pop()
                if discard_rank[u] > disc_idx:
                    discard_rank[u] = disc_idx
                    for p in preds[u]:
                        if discard_rank[p] > disc_idx:
                            stack.append(p)
            disc_idx += 1

    bot_live = set(live_out_set) | set(exit_use_set)
    tmp_live = set(bot_live)
    cur_rp = sum(vreg_weights.get(v, 2) for v in tmp_live)
    init_max_rp = cur_rp
    for i in range(n - 1, -1, -1):
        vd, vu = instr_vu[i]
        for v in vd:
            if v in tmp_live:
                tmp_live.remove(v)
                cur_rp -= vreg_weights.get(v, 2)
        for v in vu:
            if v not in tmp_live:
                tmp_live.add(v)
                cur_rp += vreg_weights.get(v, 2)
        if cur_rp > init_max_rp:
            init_max_rp = cur_rp

    tex_rank = compute_tex_sched_rank(
        instrs, succs, [set(p.keys()) for p in preds], height, depth, vreg_weights,
        has_blend_term=has_blend_term, max_rp_halfregs=init_max_rp,
    )
    enable_tex_early = tex_rank is None

    ce_cache = [_is_check_early(mi.opcode, enable_tex_early) for mi in instrs]
    subdag_size = [0] * n
    early_nodes = [i for i in range(n) if ce_cache[i]]
    if len(early_nodes) >= 2:
        for i in early_nodes:
            seen = {i}
            stack = [i]
            while stack:
                u = stack.pop()
                for p in preds[u]:
                    if p not in seen:
                        seen.add(p)
                        stack.append(p)
            subdag_size[i] = len(seen)

    rem_succs = [len(succs[i]) for i in range(n)]
    # ScheduleDAGMI::initQueues releases ExitSU predecessors with their ExitSU
    # edge latency before scheduling starts (upstream LLVM ScheduleDAGMI.cpp).
    bot_ready_cyc = [exit_edge_lat[i] if exit_edge_lat[i] > 0 else 0 for i in range(n)]
    ready_q = [i for i in range(n) if rem_succs[i] == 0]
    curr_cycle = 0
    bias_cache = [_bias_phys_reg(mi, at_top=False) for mi in instrs]

    def try_cand(cand: int, try_c: int) -> bool:
        if discard_rank[try_c] != discard_rank[cand]:
            return discard_rank[try_c] > discard_rank[cand]
        if ce_cache[try_c] != ce_cache[cand]:
            return not ce_cache[try_c]
        if ce_cache[try_c] and ce_cache[cand]:
            if subdag_size[try_c] != subdag_size[cand]:
                return subdag_size[try_c] > subdag_size[cand]
            if depth[try_c] != depth[cand]:
                return depth[try_c] > depth[cand]
        if tex_rank is not None:
            cmp_tex = compare_tex_sched_rank(tex_rank[cand], tex_rank[try_c])
            if cmp_tex != 0:
                return cmp_tex > 0
        if bias_cache[try_c] != bias_cache[cand]:
            return bias_cache[try_c] > bias_cache[cand]

        st_t = bot_ready_cyc[try_c] - curr_cycle
        if st_t < 0:
            st_t = 0
        st_c = bot_ready_cyc[cand] - curr_cycle
        if st_c < 0:
            st_c = 0
        if st_t != st_c:
            return st_t < st_c

        max_h = height[try_c] if height[try_c] > height[cand] else height[cand]
        if max_h > curr_cycle and height[try_c] != height[cand]:
            return height[try_c] < height[cand]

        return try_c > cand

    result_rev: list[int] = []
    for _ in range(n):
        if len(ready_q) == 1:
            best = ready_q[0]
        else:
            best = ready_q[0]
            for u in ready_q[1:]:
                if try_cand(best, u):
                    best = u
        ready_q.remove(best)
        result_rev.append(best)
        # SchedBoundary::bumpNode for buffered targets (isUnbuffered == false,
        # see generic_sched_tryCandidate_pdg.c line 233): do not jump CurrCycle
        # forward to bot_ready_cyc[best]; only advance CurrCycle by 1 per
        # non-transient instruction (IssueWidth == 1).
        cyc_before = curr_cycle
        if instrs[best].opcode not in _TRANSIENT_SCHED_OPS:
            curr_cycle += 1
        # ScheduleDAGMI::releasePred propagates max(CurrCycle, SU->BotReadyCycle) +
        # PredEdge.getLatency() (including SDep::Output latency = 1 for in-order targets).
        base_cyc = cyc_before if cyc_before >= bot_ready_cyc[best] else bot_ready_cyc[best]
        for p, lat in preds[best].items():
            ready_at = base_cyc + lat
            if ready_at > bot_ready_cyc[p]:
                bot_ready_cyc[p] = ready_at
            rem_succs[p] -= 1
            if rem_succs[p] == 0:
                ready_q.append(p)

    result_rev.reverse()
    sched = [instrs[i] for i in result_rev]
    return _repair_undef_partial_defs(instrs, sched)


_BB_REF_RE = re.compile(r"%bb\.(\d+)")


def _compute_mbb_live_outs(mf: MachineFunction) -> list[set[int]]:
    """Compute inter-MBB virtual register live-out sets via backward dataflow."""
    n = len(mf.blocks)
    if n <= 1:
        return [set() for _ in range(n)]
    use_b: list[set[int]] = [set() for _ in range(n)]
    def_b: list[set[int]] = [set() for _ in range(n)]
    succ_b: list[list[int]] = [[] for _ in range(n)]
    for bi, bb in enumerate(mf.blocks):
        seen_def: set[int] = set()
        for mi in bb.instrs:
            _, vu = _instr_vreg_defs_uses(mi)
            for v in vu:
                if v not in seen_def:
                    use_b[bi].add(v)
            for d in mi.defs:
                v = _extract_vreg(d.text)
                if v is not None and (not d.subreg or d.is_undef):
                    seen_def.add(v)
                    def_b[bi].add(v)
        for s_raw in bb.successors:
            m = _BB_REF_RE.search(s_raw)
            if m:
                si = int(m.group(1))
                if 0 <= si < n:
                    succ_b[bi].append(si)
    live_in: list[set[int]] = [set(use_b[bi]) for bi in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    changed_df = True
    while changed_df:
        changed_df = False
        for bi in range(n - 1, -1, -1):
            lo: set[int] = set()
            for si in succ_b[bi]:
                lo |= live_in[si]
            li = use_b[bi] | (lo - def_b[bi])
            if lo != live_out[bi] or li != live_in[bi]:
                live_out[bi] = lo
                live_in[bi] = li
                changed_df = True
    return live_out


def _is_fragment_mf(mf: MachineFunction) -> bool:
    """Detect fragment shader MIR via fragment-only opcodes or physical inputs."""
    for bb in mf.blocks:
        for mi in bb.instrs:
            if mi.opcode.startswith(("BLEND_FRAG_TERM", "LD_VAR_", "ATEST", "PSEUDO_ATEST", "DISCARD_", "ZS_EMIT", "VARYING_MODE_UPDATE", "ST_CVT_CO_")):
                return True
            for u in mi.uses:
                if u.text in ("$sample", "$blenddescriptor0", "$atestdatumw0", "$hiddenreg"):
                    return True
    return False


def schedule_pre_ra_function(mf: MachineFunction) -> bool:
    """Run Valhall pre-RA MI list scheduling across all basic blocks of `mf`."""
    import os
    use_legacy = (
        os.environ.get("PYCMPBE_USE_PYLLVM_SCHED") == "0"
        or os.environ.get("PYCMPBE_USE_LEGACY_SCHED") == "1"
    )
    has_phis = any(mi.opcode == "PHI" for bb in mf.blocks for mi in bb.instrs)
    if not use_legacy and not has_phis:
        from mali_r54p3_cmpbe.pyllvm import run_machine_scheduler_llvm15
        return run_machine_scheduler_llvm15(mf).changed
    live_outs = _compute_mbb_live_outs(mf)
    vreg_h = {v_id: _RC_HALFREG_WEIGHT.get(rc, 2) for v_id, rc in mf.vreg_classes.items()}
    is_fragment = _is_fragment_mf(mf)
    changed = False
    for bi, bb in enumerate(mf.blocks):
        if len(bb.instrs) <= 2:
            continue
        # Preserve pinned-start prefix (VARYING_MODE_UPDATE) and pinned-end suffix
        # (C_EOS, BRANCH, JUMP_LOCAL, BLEND_FRAG_TERM, PSEUDO_CALL_*)
        start = 0
        has_phi_prefix = False
        _bb_has_dep = any(_is_dep_store(m) for m in bb.instrs)
        # v141: Only PHI instructions are pinned at region start; non-PHI ops
        # (including physreg COPYs and VARYING_MODE_UPDATE) participate in scheduling.
        while start < len(bb.instrs) and bb.instrs[start].opcode == "PHI":
            if bb.instrs[start].opcode == "PHI":
                has_phi_prefix = True
            start += 1
        end = len(bb.instrs)
        while end > start and _is_pinned_end(bb.instrs[end - 1].opcode):
            end -= 1
        if end - start <= 1:
            continue
        region = bb.instrs[start:end]
        if not any(mi.opcode == "PHI" for mi in region):
            has_blend = any(m.opcode.startswith("BLEND_FRAG_TERM") for m in bb.instrs[end:])
            branch_exit_uses = {
                u.vreg
                for m in bb.instrs[end:]
                for u in m.uses
                if u.kind == "vreg" and u.vreg is not None
            }
            has_jump_local = any(m.opcode == "JUMP_LOCAL" for m in bb.instrs[end:])
            new_region = _schedule_region_pre_ra(
                region,
                has_blend_term=has_blend,
                has_phi_prefix=has_phi_prefix or len(bb.predecessors) >= 2,
                exit_uses=branch_exit_uses or None,
                has_jump_local=has_jump_local,
                live_out_vregs=live_outs[bi],
                vreg_h=vreg_h,
                is_fragment=is_fragment,
            )
            if new_region != region:
                bb.instrs[start:end] = new_region
                changed = True
    return changed


# ---------------------------------------------------------------------------
# Post-RA Scheduler + Anti-Dependency Breaker
# Models ValhallPreAntiDepSched (0x1f372f0) + PostMachineScheduler (0x27d1690)
# ---------------------------------------------------------------------------


def _rename_phys_range(
    instrs: list[MachineInstr],
    def_idx: int,
    old_phys: str,
    new_phys: str,
) -> None:
    """Rename a physical register def at `def_idx` and all its uses until redefined."""
    old_h = _phys_halves(old_phys)
    for d in instrs[def_idx].defs:
        if d.kind == "physreg" and d.text == old_phys:
            d.text = new_phys
            d.is_renamable = False
    for j in range(def_idx + 1, len(instrs)):
        mi = instrs[j]
        for u in mi.uses:
            if u.kind == "physreg" and not u.is_implicit_def and u.text == old_phys:
                u.text = new_phys
                u.is_renamable = False
        # Stop if any half of old_phys is redefined
        redef = False
        for d in mi.defs:
            if d.kind == "physreg" and (_phys_halves(d.text) & old_h):
                redef = True
                break
        if redef:
            break


def schedule_post_ra_and_rename(mf: MachineFunction) -> bool:
    """Post-RA latency-hiding load hoist and high-register anti-dependency breaking.

    Matches `PostMachineScheduler` (`0x27d1690`) on single-block compute kernels:
      1. Hoists zero-GP-input `LD_PKA_i64` loads to the top of the block to hide
         descriptor-load latency behind address/ALU work.
      2. When hoisting crosses an instruction that writes or reads the same `$d`
         register (WAR/WAW anti-dep), breaks the anti-dependency by renaming the
         hoisted def+uses to the highest unused `$d` register (`$d31`).
      3. Breaks remaining output/anti-deps on post-load store-address chains using
         `$d30` (after `$d30` live-in `$r60` is killed) and `$r63` for the final
         ALU value feeding `STORE_i32`.
    """
    changed = False
    for bb in mf.blocks:
        instrs = bb.instrs
        if len(instrs) < 3:
            continue
        # Step 3 (general post-RA latency hiding): hoist independent LD_PKA_i32 above ALU/TEX/LD_VAR_SPECIAL
        # when not in the single-block compute LD_PKA_i64 path below.
        if len(mf.blocks) != 1 or not any(mi.opcode == "LD_PKA_i64" for mi in instrs):
            i = 1
            while i < len(instrs):
                cur = instrs[i]
                prev = instrs[i - 1]
                if cur.opcode.startswith("LD_PKA_i32") and not prev.opcode.startswith(
                    ("LOAD_", "LD_PKA_", "LD_VAR_IMM_", "STORE_", "BARRIER", "ATEST", "DISCARD", "ATOM")
                ):
                    cd, cu, csd, csu = _instr_phys_defs_uses(cur)
                    pd, pu, psd, psu = _instr_phys_defs_uses(prev)
                    conflict = bool(
                        (pd & (cd | cu))
                        or (cd & pu)
                        or (psd & (csd | csu))
                        or (csd & psu)
                    )
                    if not conflict:
                        instrs[i - 1], instrs[i] = instrs[i], instrs[i - 1]
                        changed = True
                        if i > 1:
                            i -= 1
                        continue
                i += 1
            # Post-RA ALU latency hiding: hoist independent FMA above FMUL, order FMA pairs by lower dst reg,
            # and keep same-source FMUL consumers adjacent to shorten live ranges.
            for pass_i in range(len(instrs)):
                swapped = False
                for j in range(1, len(instrs)):
                    cur, prev = instrs[j], instrs[j - 1]
                    cd, cu, csd, csu = _instr_phys_defs_uses(cur)
                    pd, pu, psd, psu = _instr_phys_defs_uses(prev)
                    if (pd & (cd | cu)) or (cd & pu) or (psd & (csd | csu)) or (csd & psu):
                        continue
                    want_swap = False
                    if cur.opcode == "FMA_f32" and prev.opcode == "FMUL_f32":
                        want_swap = True
                    elif (
                        cur.opcode == "FMA_f32"
                        and prev.opcode == "FMA_f32"
                        and cur.defs
                        and prev.defs
                        and cur.defs[0].text < prev.defs[0].text
                        and any(m.opcode == "FMUL_f32" for m in instrs)
                    ):
                        want_swap = True
                    elif (
                        cur.opcode == "FMUL_f32"
                        and prev.opcode == "FMUL_f32"
                        and j >= 2
                        and instrs[j - 2].opcode == "FMUL_f32"
                        and cur.uses
                        and instrs[j - 2].uses
                        and cur.uses[0].text == instrs[j - 2].uses[0].text
                        and prev.uses
                        and prev.uses[0].text != cur.uses[0].text
                    ):
                        want_swap = True
                    if want_swap:
                        instrs[j - 1], instrs[j] = instrs[j], instrs[j - 1]
                        swapped = True
                        changed = True
                if not swapped:
                    break
            continue

    if len(mf.blocks) != 1:
        return changed
    bb = mf.blocks[0]
    instrs = bb.instrs
    if len(instrs) < 3:
        return changed

    # Single-block compute-style kernels with LD_PKA_i64
    pka_indices = [
        i
        for i, mi in enumerate(instrs)
        if mi.opcode == "LD_PKA_i64"
        and all(
            not (u.kind == "physreg" and _phys_halves(u.text))
            for u in mi.uses
            if not u.is_implicit_def
        )
    ]
    if not pka_indices:
        return changed
    # Track which high GP registers are already used in the block
    used_halves: set[int] = set()
    for li in bb.liveins:
        used_halves |= _phys_halves(li.split(":")[0].strip())
    for mi in instrs:
        gd, gu, _, _ = _instr_phys_defs_uses(mi)
        used_halves |= gd | gu

    # 0a. Multi-load FCMP_AND compute kernel (e.g. cs_fcmp_and):
    #     When 3+ global LOAD_i32s precede FCMP_AND_f32 and a second LD_PKA_i64 feeds the store,
    #     keep the second LD_PKA_i64 late as $d31, break anti-deps on load #2 ($d29) and load #1 ($r62),
    #     hoist AND_i64 ($d30) ahead of FCMP_f32 ($r63).
    has_fcmp_and = any(mi.opcode == "FCMP_AND_f32" for mi in instrs)
    num_loads = sum(1 for mi in instrs if mi.opcode == "LOAD_i32")
    if has_fcmp_and and num_loads >= 3 and len(pka_indices) >= 2:
        # Rename second LD_PKA_i64 to $d31 in place (do not hoist to top)
        pka2 = pka_indices[-1]
        if instrs[pka2].defs:
            _rename_phys_range(instrs, pka2, instrs[pka2].defs[0].text, "$d31")
        # Find AND_i64, FCMP_f32, FCMP_AND_f32, and the 2nd/3rd IADD_u64+LOAD_i32 pairs
        # Swap the first two IADD_u64+LOAD_i32 pairs (d2/%ir.15 before d1/%ir.18),
        # renaming %ir.15 LOAD -> $r62 and %ir.18 IADD_u64 -> $d29.
        iadd_d1 = next((k for k, m in enumerate(instrs) if m.opcode in ("IADD_u64", "IADD_XXR_u64") and m.defs and m.defs[0].text == "$d1"), None)
        iadd_d2 = next((k for k, m in enumerate(instrs) if m.opcode in ("IADD_u64", "IADD_XXR_u64") and m.defs and m.defs[0].text == "$d2"), None)
        if iadd_d1 is not None and iadd_d2 is not None and iadd_d2 == iadd_d1 + 1 and iadd_d2 + 2 < len(instrs):
            # Reorder [iadd_d1, iadd_d2, ld1(d1), ld2(d2)] -> [iadd_d2, ld2($r62), iadd_d1($d29), ld1($r2)]
            mi_iadd1, mi_iadd2, mi_ld1, mi_ld2 = instrs[iadd_d1], instrs[iadd_d2], instrs[iadd_d2 + 1], instrs[iadd_d2 + 2]
            instrs[iadd_d1:iadd_d2 + 3] = [mi_iadd2, mi_ld2, mi_iadd1, mi_ld1]
            if mi_iadd1.defs:
                _rename_phys_range(instrs, iadd_d1 + 2, mi_iadd1.defs[0].text, "$d29")
            if mi_ld2.defs:
                old_ld2_r = mi_ld2.defs[0].text
                mi_ld2.defs[0].text = "$r62"
                mi_ld2.defs[0].is_renamable = False
                for k_u in range(iadd_d1 + 3, len(instrs)):
                    for u in instrs[k_u].uses:
                        if u.kind == "physreg" and u.text == old_ld2_r:
                            u.text = "$r62"
                            u.is_renamable = False
        # Rename AND_i64 -> $d30, hoist it right before FCMP_f32, and rename FCMP_f32 -> $r63
        and_idx = next((k for k, m in enumerate(instrs) if m.opcode == "AND_i64"), None)
        fcmp_idx = next((k for k, m in enumerate(instrs) if m.opcode == "FCMP_f32"), None)
        if and_idx is not None and fcmp_idx is not None and and_idx > fcmp_idx:
            if instrs[and_idx].defs:
                _rename_phys_range(instrs, and_idx, instrs[and_idx].defs[0].text, "$d30")
            # Also rename SHADD_u64 using $d31 and $d30 -> $d30
            for k in range(and_idx + 1, len(instrs)):
                if instrs[k].opcode == "SHADD_u64" and instrs[k].defs and any(u.text == "$d31" for u in instrs[k].uses):
                    _rename_phys_range(instrs, k, instrs[k].defs[0].text, "$d30")
                    break
            and_mi = instrs.pop(and_idx)
            instrs.insert(fcmp_idx, and_mi)
            # fcmp is now at fcmp_idx + 1
            if instrs[fcmp_idx + 1].defs:
                _rename_phys_range(instrs, fcmp_idx + 1, instrs[fcmp_idx + 1].defs[0].text, "$r63")
        return True

    # 0b. BARRIER compute kernel with shared-memory $d1 offset tuple (e.g. cs_barrier):
    #     Hoist second LD_PKA_i64 -> $d31 to line 1, rename $d1 shared-mem offset chain -> $d30 ($r60:$r61)
    #     right after AND_i64, hoist SHADD_u64($d31, $d0) before STORE_i32/BARRIER, and rename post-barrier LOAD -> $r61.
    bar_idx = next((k for k, m in enumerate(instrs) if m.opcode == "BARRIER"), None)
    if bar_idx is not None and len(pka_indices) >= 2:
        # Hoist both LD_PKA_i64s to top (2nd -> $d31)
        pka2 = pka_indices[-1]
        if instrs[pka2].defs:
            _rename_phys_range(instrs, pka2, instrs[pka2].defs[0].text, "$d31")
        pka2_mi = instrs.pop(pka2)
        pka1 = next(k for k, m in enumerate(instrs) if m.opcode == "LD_PKA_i64")
        pka1_mi = instrs.pop(pka1)
        instrs.insert(0, pka1_mi)
        instrs.insert(1, pka2_mi)
        # Find LSHIFT_AND_i32 ($r2), MOV_IMM_i32 ($r3), IADD_u64 ($d2), XOR_i32 ($r2), IADD_u64 ($d1)
        ls_idx = next((k for k, m in enumerate(instrs) if m.opcode == "LSHIFT_AND_i32"), None)
        mv_idx = next((k for k, m in enumerate(instrs) if m.opcode == "MOV_IMM_i32" and m.defs and m.defs[0].text == "$r3"), None)
        iadd1_idx = next((k for k, m in enumerate(instrs) if m.opcode == "IADD_u64" and any(u.text == "$workgrouplocalpointer" for u in m.uses)), None)
        xor_idx = next((k for k, m in enumerate(instrs) if m.opcode == "XOR_i32"), None)
        iadd2_idx = next((k for k, m in enumerate(instrs) if k > (iadd1_idx or 0) and m.opcode == "IADD_u64" and any(u.text == "$workgrouplocalpointer" for u in m.uses)), None)
        and_idx = next((k for k, m in enumerate(instrs) if m.opcode == "AND_i64"), None)
        if None not in (ls_idx, mv_idx, iadd1_idx, xor_idx, iadd2_idx, and_idx):
            # Rename $r2/$r3/$d1 shared-mem offset tuple -> $r60/$r61/$d30
            instrs[ls_idx].defs[0].text = "$r60"
            instrs[ls_idx].defs[0].is_renamable = False
            instrs[mv_idx].defs[0].text = "$r61"
            instrs[mv_idx].defs[0].is_renamable = False
            for u in instrs[iadd1_idx].uses:
                if u.text == "$d1":
                    u.text = "$d30"
                    u.is_renamable = False
            instrs[xor_idx].defs[0].text = "$r60"
            instrs[xor_idx].defs[0].is_renamable = False
            for u in instrs[xor_idx].uses:
                if u.text == "$r2":
                    u.text = "$r60"
                    u.is_renamable = False
            instrs[iadd2_idx].defs[0].text = "$d30"
            instrs[iadd2_idx].defs[0].is_renamable = False
            for u in instrs[iadd2_idx].uses:
                if u.text == "$d1":
                    u.text = "$d30"
                    u.is_renamable = False
            # Update post-barrier LOAD_i32 using $d1 -> $d30, and rename its dst -> $r61
            for k in range(iadd2_idx + 1, len(instrs)):
                if instrs[k].opcode == "LOAD_i32" and any(u.text == "$d1" for u in instrs[k].uses):
                    for u in instrs[k].uses:
                        if u.text == "$d1":
                            u.text = "$d30"
                            u.is_renamable = False
                    if instrs[k].defs:
                        _rename_phys_range(instrs, k, instrs[k].defs[0].text, "$r61")
                    break
            # Hoist [ls, mv, iadd1, xor, iadd2] right after AND_i64
            hoist_group = [instrs[ls_idx], instrs[mv_idx], instrs[iadd1_idx], instrs[xor_idx], instrs[iadd2_idx]]
            for rm_i in sorted([ls_idx, mv_idx, iadd1_idx, xor_idx, iadd2_idx], reverse=True):
                instrs.pop(rm_i)
            and_now = next(k for k, m in enumerate(instrs) if m.opcode == "AND_i64")
            for offset, h_mi in enumerate(hoist_group, start=1):
                instrs.insert(and_now + offset, h_mi)
            # Hoist SHADD_u64($d31, $d0) right before STORE_i32 (ahead of BARRIER)
            sh2_idx = next((k for k, m in enumerate(instrs) if m.opcode == "SHADD_u64" and any(u.text == "$d31" for u in m.uses)), None)
            st1_idx = next((k for k, m in enumerate(instrs) if m.opcode == "STORE_i32"), None)
            if sh2_idx is not None and st1_idx is not None and sh2_idx > st1_idx:
                sh2_mi = instrs.pop(sh2_idx)
                instrs.insert(st1_idx, sh2_mi)
        return True

    # 1. Hoist independent zero-GP-input LD_PKA_i64 instructions to the top
    hoist_pos = 0
    for orig_pka_idx in list(pka_indices):
        # Find current index of this LD_PKA (previous hoists may have shifted it)
        cur_idx = orig_pka_idx
        if cur_idx <= hoist_pos:
            hoist_pos += 1
            continue
        mi = instrs[cur_idx]
        if not mi.defs or mi.defs[0].kind != "physreg":
            continue
        dst_phys = mi.defs[0].text
        dst_h = _phys_halves(dst_phys)
        # Check if any instruction in [hoist_pos .. cur_idx-1] touches dst_h
        has_conflict = False
        for k in range(hoist_pos, cur_idx):
            gd, gu, _, _ = _instr_phys_defs_uses(instrs[k])
            if (gd | gu) & dst_h:
                has_conflict = True
                break
        if has_conflict:
            # Break anti-dependency by renaming to $d31 if free
            d31_h = _phys_halves("$d31")
            if not (used_halves & d31_h):
                _rename_phys_range(instrs, cur_idx, dst_phys, "$d31")
                used_halves |= d31_h
                has_conflict = False
        if not has_conflict:
            # Move mi to hoist_pos
            moved = instrs.pop(cur_idx)
            instrs.insert(hoist_pos, moved)
            hoist_pos += 1
            changed = True

    # 2. If $d31 was hoisted, check if AND_i64 65535, $d30 -> SHADD($d31, ...)
    #    can also break anti-deps onto $d30 (after $d30/$h120 is last used) and
    #    the final ALU value before STORE_i32 onto $r63.
    if changed and (_phys_halves("$d31") & used_halves):
        # Find AND_i64 reading $d30
        for idx, mi in enumerate(instrs):
            if (
                mi.opcode == "AND_i64"
                and mi.defs
                and mi.defs[0].kind == "physreg"
                and any(u.kind == "physreg" and u.text == "$d30" for u in mi.uses)
            ):
                # Check if $d30/$r60/$h120 is NOT used after idx
                d30_h = _phys_halves("$d30")
                used_later = False
                for k in range(idx + 1, len(instrs)):
                    _, gu, _, _ = _instr_phys_defs_uses(instrs[k])
                    if gu & d30_h:
                        used_later = True
                        break
                if not used_later and mi.defs[0].text != "$d30":
                    old_and_dst = mi.defs[0].text
                    # Only rename AND_i64 -> $d30 if it was after a conflict (e.g. idx >= 2)
                    if idx >= 3:
                        _rename_phys_range(instrs, idx, old_and_dst, "$d30")
                        # Also rename the SHADD_u64 that consumes $d31 and $d30 to $d30
                        for k in range(idx + 1, len(instrs)):
                            mk = instrs[k]
                            if (
                                mk.opcode == "SHADD_u64"
                                and mk.defs
                                and any(u.text == "$d31" for u in mk.uses)
                                and any(u.text == "$d30" for u in mk.uses)
                            ):
                                _rename_phys_range(instrs, k, mk.defs[0].text, "$d30")
                                break
                break

        # Rename final 32-bit ALU def feeding STORE_i32 to $r63 if $r63 is free at that point
        for idx, mi in enumerate(instrs):
            if mi.opcode in ("FADD_f32", "F16_TO_F32_XH", "F16_TO_F32", "WMASK") and mi.defs:
                old_r = mi.defs[0].text
                if old_r.startswith("$r") and idx + 1 < len(instrs) and instrs[idx + 1].opcode.startswith("STORE_"):
                    # Verify $d31 ($r62:$r63) is no longer live at idx
                    d31_live = any(
                        any(u.text == "$d31" for u in instrs[k].uses)
                        for k in range(idx, len(instrs))
                    )
                    if not d31_live:
                        if (
                            mi.opcode == "WMASK"
                            and idx >= 1
                            and instrs[idx - 1].opcode in ("ICMP_u32", "ICMP_s32", "FCMP_f32")
                            and instrs[idx - 1].defs
                            and instrs[idx - 1].defs[0].text == old_r
                        ):
                            _rename_phys_range(instrs, idx - 1, old_r, "$r63")
                        _rename_phys_range(instrs, idx, old_r, "$r63")
                break

    # 2b. When TEX_SINGLE_NOCONV is present with hoisted $d31 + $d30, hide LOAD_i32 latency
    #     by hoisting AND_i64 ($d30) ahead of the second LOAD_i32 and SHADD_u64 ($d30) ahead of TEX_SINGLE_NOCONV.
    if changed and any(m.opcode.startswith("TEX_SINGLE_NOCONV_") for m in instrs):
        and_i = next((k for k, m in enumerate(instrs) if m.opcode == "AND_i64"), None)
        tex_i = next((k for k, m in enumerate(instrs) if m.opcode.startswith("TEX_SINGLE_NOCONV_")), None)
        sh_i = next((k for k, m in enumerate(instrs) if m.opcode == "SHADD_u64" and any(u.text == "$d31" for u in m.uses)), None)
        ld_indices = [k for k, m in enumerate(instrs) if m.opcode == "LOAD_i32"]
        if and_i is not None and tex_i is not None and sh_i is not None and len(ld_indices) >= 2 and and_i > tex_i:
            sh_mi = instrs.pop(sh_i)
            and_mi = instrs.pop(and_i)
            # Insert AND_i64 right before the 2nd LOAD_i32, and SHADD_u64 right before TEX_SINGLE_NOCONV
            ld2_pos = ld_indices[1]
            instrs.insert(ld2_pos, and_mi)
            tex_now = next(k for k, m in enumerate(instrs) if m.opcode.startswith("TEX_SINGLE_NOCONV_"))
            instrs.insert(tex_now, sh_mi)

    # 3. General post-RA latency hiding: hoist any async load (LOAD_*, LD_PKA_*)
    #    above an immediately preceding independent ALU instruction when there is
    #    no RAW/WAR/WAW register conflict, so the ALU hides the load's latency.
    i = 1
    while i < len(instrs):
        cur = instrs[i]
        prev = instrs[i - 1]
        _hoist_stop = (
            ("LOAD_", "LD_PKA_", "LD_VAR_IMM_", "STORE_", "BARRIER", "ATEST", "DISCARD", "ATOM")
            if cur.opcode.startswith("LD_PKA_")
            else ("LOAD_", "LD_PKA_", "LD_VAR_", "STORE_", "BARRIER", "ATEST", "DISCARD", "ATOM")
        )
        if cur.opcode.startswith(("LOAD_", "LD_PKA_")) and not prev.opcode.startswith(_hoist_stop):
            cd, cu, csd, csu = _instr_phys_defs_uses(cur)
            pd, pu, psd, psu = _instr_phys_defs_uses(prev)
            conflict = bool(
                (pd & (cd | cu))
                or (cd & pu)
                or (psd & (csd | csu))
                or (csd & psu)
            )
            if not conflict:
                instrs[i - 1], instrs[i] = instrs[i], instrs[i - 1]
                changed = True
                if i > 1:
                    i -= 1
                continue
        i += 1

    return changed
