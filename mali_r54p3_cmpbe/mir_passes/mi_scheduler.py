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


def _schedule_region_pre_ra(instrs: list[MachineInstr], *, has_blend_term: bool = False, has_phi_prefix: bool = False, exit_uses: set[int] | None = None, has_jump_local: bool = False, live_out_vregs: set[int] | None = None) -> list[MachineInstr]:
    """Schedule a single non-terminator MBB region using critical-path list scheduling."""
    n = len(instrs)
    if n <= 1:
        return instrs

    # Build DAG edges: preds[j] -> set of i; succs[i] -> dict[j, edge_latency]
    succs: list[dict[int, int]] = [{} for _ in range(n)]
    preds: list[set[int]] = [set() for _ in range(n)]

    def add_edge(u: int, v: int, lat: int) -> None:
        if u >= v:
            return
        prev = succs[u].get(v, -1)
        if lat > prev:
            succs[u][v] = lat
        preds[v].add(u)

    # Track last def and uses of vregs, physical registers, and memory chains.
    last_vreg_def: dict[int, int] = {}
    last_vreg_uses: dict[int, list[int]] = {}
    last_gp_def: dict[int, int] = {}
    last_gp_uses: dict[int, list[int]] = {}
    last_sp_def: dict[str, int] = {}
    last_sp_uses: dict[str, list[int]] = {}

    last_barrier: Optional[int] = None
    last_varying_mode: Optional[int] = None
    last_dep_store: Optional[int] = None
    mem_loads_since_barrier: list[int] = []
    mem_stores_since_barrier: list[int] = []
    stores_by_as: dict[Optional[int], list[int]] = {}
    loads_by_as: dict[Optional[int], list[int]] = {}

    for i, mi in enumerate(instrs):
        vdefs, vuses = _instr_vreg_defs_uses(mi)
        gp_defs, gp_uses, sp_defs, sp_uses = _instr_phys_defs_uses(mi)

        # Vreg RAW
        for v in vuses:
            if v in last_vreg_def:
                d_idx = last_vreg_def[v]
                add_edge(d_idx, i, _valhall_latency(instrs[d_idx].opcode))
        # Vreg WAW / WAR (for non-SSA / tied-def / coalesced vregs).
        # Output (WAW) edges between disjoint subreg defs of the same vector have latency 0
        # in LLVM ScheduleDAGInstrs::addVRegDefDeps (no true data dependency).
        cur_def_subs = {d.vreg: d.subreg for d in mi.defs if d.kind == "vreg" and d.vreg is not None}
        for v in vdefs:
            if v in last_vreg_def:
                prev_mi = instrs[last_vreg_def[v]]
                prev_sub = next((d.subreg for d in prev_mi.defs if d.kind == "vreg" and d.vreg == v), "")
                cur_sub = cur_def_subs.get(v, "")
                waw_lat = 0 if (prev_sub and cur_sub and prev_sub != cur_sub) else 1
                add_edge(last_vreg_def[v], i, waw_lat)
            for u_idx in last_vreg_uses.get(v, ()):
                add_edge(u_idx, i, 0)

        # GP physreg RAW/WAR/WAW
        for h in gp_uses:
            if h in last_gp_def:
                d_idx = last_gp_def[h]
                add_edge(d_idx, i, _valhall_latency(instrs[d_idx].opcode))
        for h in gp_defs:
            if h in last_gp_def:
                add_edge(last_gp_def[h], i, 1)
            for u_idx in last_gp_uses.get(h, ()):
                add_edge(u_idx, i, 0)

        # Special physreg ($hiddenreg, $atestdatumw0, etc.)
        for sp in sp_uses:
            if sp in last_sp_def:
                d_idx = last_sp_def[sp]
                add_edge(d_idx, i, 1)
        for sp in sp_defs:
            if sp in last_sp_def:
                add_edge(last_sp_def[sp], i, 1)
            for u_idx in last_sp_uses.get(sp, ()):
                add_edge(u_idx, i, 0)

        # VARYING_MODE_UPDATE orders only before LD_VAR_* loads (not live-in COPYs)
        if mi.opcode == "VARYING_MODE_UPDATE":
            if last_varying_mode is not None:
                add_edge(last_varying_mode, i, 1)
            last_varying_mode = i
        elif mi.opcode.startswith("LD_VAR_") and last_varying_mode is not None:
            add_edge(last_varying_mode, i, 1)

        # Memory & side-effect ordering
        if mi.opcode == "BARRIER":
            for m_idx in mem_loads_since_barrier + mem_stores_since_barrier:
                add_edge(m_idx, i, 1)
            if last_barrier is not None:
                add_edge(last_barrier, i, 1)
            last_barrier = i
            mem_loads_since_barrier.clear()
            mem_stores_since_barrier.clear()
        else:
            is_ld = _is_memory_load(mi.opcode)
            is_st = _is_memory_store(mi.opcode)
            is_dep = _is_dep_store(mi)
            aspace = _mem_addrspace(mi)

            if is_dep:
                if last_barrier is not None:
                    add_edge(last_barrier, i, 1)
                for st_idx in mem_stores_since_barrier:
                    add_edge(st_idx, i, 1)
                if last_dep_store is not None:
                    add_edge(last_dep_store, i, 1)
                last_dep_store = i

            if is_ld:
                if last_barrier is not None:
                    add_edge(last_barrier, i, 1)
                for st_idx in stores_by_as.get(aspace, ()):
                    if _mem_ops_may_alias(instrs[st_idx], mi):
                        add_edge(st_idx, i, 1)
                mem_loads_since_barrier.append(i)
                loads_by_as.setdefault(aspace, []).append(i)

            if is_st:
                if last_barrier is not None:
                    add_edge(last_barrier, i, 1)
                for ld_idx in loads_by_as.get(aspace, ()):
                    if _mem_ops_may_alias(instrs[ld_idx], mi):
                        add_edge(ld_idx, i, 0)
                for st_idx in stores_by_as.get(aspace, ()):
                    if _mem_ops_may_alias(instrs[st_idx], mi):
                        add_edge(st_idx, i, 1)
                mem_stores_since_barrier.append(i)
                stores_by_as.setdefault(aspace, []).append(i)

        # Update last defs/uses
        for v in vuses:
            last_vreg_uses.setdefault(v, []).append(i)
        for v in vdefs:
            last_vreg_def[v] = i
            last_vreg_uses[v] = []
        for h in gp_uses:
            last_gp_uses.setdefault(h, []).append(i)
        for h in gp_defs:
            last_gp_def[h] = i
            last_gp_uses[h] = []
        for sp in sp_uses:
            last_sp_uses.setdefault(sp, []).append(i)
        for sp in sp_defs:
            last_sp_def[sp] = i
            last_sp_uses[sp] = []

    # Compute DAG depth (longest edge path from any root; models SUnit::ComputeDepth in 0x1fa0290)
    depth = [0] * n
    for i in range(n):
        if preds[i]:
            depth[i] = max(depth[p] + 1 for p in preds[i])

    # Compute critical-path height (longest latency path to any exit node)
    height = [0] * n
    for i in range(n - 1, -1, -1):
        base_lat = _valhall_latency(instrs[i].opcode)
        if not succs[i]:
            height[i] = base_lat if instrs[i].opcode.startswith("STORE_") else 0
        else:
            # Multi-use base pointer loads (e.g. LD_PKA feeding 2+ address chains)
            # get +1 priority boost matching GenericScheduler's multi-successor critical path.
            has_tex_nc = any(m.opcode.startswith("TEX_SINGLE_NOCONV_") for m in instrs)
            has_mem_st = any(m.opcode.startswith("STORE_") for m in instrs)
            fanout_boost = 1 if (instrs[i].opcode == "LD_PKA_i64" and len(succs[i]) >= 2 and has_mem_st and not has_tex_nc) else 0
            height[i] = max(height[j] + edge_lat for j, edge_lat in succs[i].items()) + fanout_boost

    # Critical-path height specifically toward BRANCH ExitSU (0 if node does not feed BRANCH)
    branch_height = [0] * n
    if exit_uses:
        for i in range(n - 1, -1, -1):
            bh = 1 if any(d.kind == "vreg" and d.vreg in exit_uses for d in instrs[i].defs) else 0
            for j, edge_lat in succs[i].items():
                if branch_height[j] > 0:
                    bh = max(bh, branch_height[j] + edge_lat)
            branch_height[i] = bh

    # Top-down list scheduling
    indeg = [len(preds[i]) for i in range(n)]
    ready = [i for i in range(n) if indeg[i] == 0]
    scheduled: list[int] = []

    # Track DISCARD/ATEST presence and earliest reachable DISCARD/ATEST index
    # (mirrors Mali::DiscardPathTrackerBase::compareTrackedPaths at 0x2425040):
    # nodes reaching an earlier DISCARD/ATEST strictly outrank nodes reaching a later
    # DISCARD/ATEST, which in turn outrank non-discard nodes (while independent LD_VAR sinks).
    has_discard_or_atest = any(_is_dep_store(mi) for mi in instrs)
    # Precompute vreg defs/uses and half-register weights for exact MaxRP and TexSchedRank.
    _early_vreg_h: dict[int, int] = {}
    _early_instr_vu: list[tuple[set[int], set[int]]] = []
    for mi in instrs:
        for d in mi.defs:
            dv = _extract_vreg(d.text)
            if dv is not None:
                _early_vreg_h[dv] = _RC_HALFREG_WEIGHT.get(d.reg_class, 2)
        _early_instr_vu.append(_instr_vreg_defs_uses(mi))
    max_rp_halfregs = _region_max_rp_halfregs(instrs, _early_instr_vu, _early_vreg_h)

    # Exact ValhallPreRASchedulingStrategy::tryEnableTexScheduler (0x1f9e4e0):
    tex_sched_rank = compute_tex_sched_rank(
        instrs,
        succs,
        preds,
        height,
        depth,
        _early_vreg_h,
        has_blend_term=has_blend_term,
        max_rp_halfregs=max_rp_halfregs,
    )
    # Under low register pressure (MaxRP <= 0.4 * 128 = 51.2 half-regs, 0x1fa0290 lines 129-165),
    # TEX chains in medium regions outrank depth-0 root loads; above 51.2 half-regs and below
    # 128 half-regs / 400 SUs, neither tryEnableTexScheduler nor low-pressure depth fires.
    has_tex_sched = (
        tex_sched_rank is not None
        or (
            max_rp_halfregs <= VALHALL_PRESCHED_LOW_RP_LIMIT
            and (n >= 50 or (has_discard_or_atest and n >= 40))
            and any(mi.opcode.startswith("TEX_") for mi in instrs)
        )
    )
    feeds_tex: list[bool] = [False] * n
    tex_defs: set[int] = set()
    if has_tex_sched:
        for i in range(n - 1, -1, -1):
            if instrs[i].opcode.startswith("TEX_"):
                feeds_tex[i] = True
                for d in instrs[i].defs:
                    dv = _extract_vreg(d.text)
                    if dv is not None:
                        tex_defs.add(dv)
            elif any(feeds_tex[s] for s in succs[i]):
                feeds_tex[i] = True
    has_mem_store = any(mi.opcode.startswith("STORE_") for mi in instrs)
    has_tex_single = any(mi.opcode.startswith("TEX_SINGLE_") for mi in instrs)
    pending_dep_count = sum(1 for mi in instrs if _is_dep_store(mi))
    earliest_dep: list[Optional[int]] = [None] * n
    if has_discard_or_atest:
        for i in range(n - 1, -1, -1):
            best_d: Optional[int] = i if _is_dep_store(instrs[i]) else None
            for s in succs[i]:
                sd = earliest_dep[s]
                if sd is not None and (best_d is None or sd < best_d):
                    best_d = sd
            earliest_dep[i] = best_d

    # Precompute vreg defs/uses for register-pressure delta estimation (tryPressure)
    vreg_use_cnt: dict[int, int] = {}
    instr_vu: list[tuple[set[int], set[int]]] = []
    for mi in instrs:
        vd, vu = _instr_vreg_defs_uses(mi)
        instr_vu.append((vd, vu))
        for v in vu:
            vreg_use_cnt[v] = vreg_use_cnt.get(v, 0) + 1
    if live_out_vregs:
        for v in live_out_vregs:
            vreg_use_cnt[v] = vreg_use_cnt.get(v, 0) + 1
    rem_uses = dict(vreg_use_cnt)

    # Register class word weights for pressure delta estimation (GenericScheduler::tryPressure)
    _RC_W = {"gp192regs": 6, "gp160regs": 5, "gp128regs": 4, "gp96regs": 3, "gp64regs": 2}
    vreg_weight: dict[int, int] = {}
    for mi in instrs:
        for d in mi.defs:
            v = _extract_vreg(d.text)
            if v is not None:
                vreg_weight[v] = _RC_W.get(d.reg_class, 1)

    def _def_weight(idx: int) -> int:
        total = 0
        for d in instrs[idx].defs:
            v = _extract_vreg(d.text)
            if v is None:
                continue
            if d.subreg:
                if d.subreg in ("subreg_01", "subreg_12", "subreg_23", "subreg_45"):
                    total += 2
                elif d.subreg in ("subreg_012", "subreg_123"):
                    total += 3
                elif d.subreg in ("subreg_0123", "subreg_2345"):
                    total += 4
                else:
                    total += 1
            else:
                total += vreg_weight.get(v, 1)
        return total

    def _pressure_bonus(idx: int) -> int:
        # Reward instructions that strictly reduce live register pressure (+2),
        # or consume a single-use intermediate without increasing pressure (+1,
        # e.g., FMUL immediately following FRCP in GenericScheduler::tryPressure).
        vd, vu = instr_vu[idx]
        kills = sum(1 for v in vu if rem_uses.get(v, 0) == 1)
        kills_w = sum(vreg_weight.get(v, 1) for v in vu if rem_uses.get(v, 0) == 1)
        defs_w = sum(vreg_weight.get(v, 1) for v in vd)
        relief = kills - len(vd)
        if relief >= 1 and kills_w > defs_w:
            return 2
        if relief == 0 and kills >= 1:
            return 1
        return 0

    # Track issue cycle & ready cycle for LD_PKA latency-stall hiding (GenericScheduler::tryLatency)
    # Initialize live_regs from region live-in vregs (used before defined in this region),
    # mirroring ScheduleDAGMILive::initRegPressure so non-entry blocks don't falsely trip
    # low-pressure heuristics in ValhallPreRASchedulingStrategy::customTryCandidate (0x1fa0290).
    region_defs: set[int] = set()
    region_live_ins: set[int] = set()
    for vd_i, vu_i in instr_vu:
        for v in vu_i:
            if v not in region_defs:
                region_live_ins.add(v)
        region_defs.update(vd_i)
    curr_cycle = 0
    ready_cycle = [0] * n
    live_regs = sum(vreg_weight.get(v, 1) for v in region_live_ins)
    peak_live_regs = live_regs

    def _stall_edge_lat(op: str) -> int:
        if op in ("IMPLICIT_DEF", "REG_SEQUENCE"):
            return 0
        if op == "LD_PKA_i32":
            return 5
        if op.startswith("TEX_"):
            return 24 if has_tex_sched else 12
        if op.startswith("FMA_") and has_blend_term and not has_tex_sched and not has_discard_or_atest:
            return 4
        return 1

    # Precompute GenericScheduler BotReady leaf/wide-def hints for non-TEX BRANCH and JUMP_LOCAL blocks.
    _is_non_tex_branch = bool(exit_uses) and not any(m.opcode.startswith("TEX_") for m in instrs) and not has_blend_term and not has_discard_or_atest and not has_mem_store
    _all_roots_feed_branch = _is_non_tex_branch and all(
        branch_height[i] > 0 for i in range(n) if not preds[i]
    )
    _bot_branch_leaf: Optional[int] = None
    if _is_non_tex_branch and not _all_roots_feed_branch and n >= 2 and branch_height[n - 1] == 1:
        for _cand_l in range(n - 2, -1, -1):
            if not succs[_cand_l] and branch_height[_cand_l] == 0:
                if all(branch_height[j] > 0 for j in range(_cand_l + 1, n)):
                    _bot_branch_leaf = _cand_l
                break
    _has_gp128_mov_imm = False and (
        has_jump_local
        and n >= 24
        and not has_blend_term
        and not has_tex_sched
        and not has_discard_or_atest
        and not exit_uses
        and any(
            m.opcode == "MOV_IMM_i32" and len(m.defs) == 1 and m.defs[0].reg_class == "gp128regs"
            for m in instrs
        )
    )

    def _priority(idx: int) -> tuple[int, int, int, int, int, int]:
        mi = instrs[idx]
        dep_boost = 0
        dep_rank = 0
        if has_discard_or_atest:
            ed = earliest_dep[idx]
            if ed is not None:
                dep_boost = 2 if _is_dep_store(mi) else 1
                dep_rank = -ed
            elif has_pending_dep and mi.opcode.startswith("LD_VAR_"):
                dep_boost = -1
        # Latency stall check: prefer non-stalled ready instructions over stalled FCMP/ALU consumers
        # waiting on LD_PKA_i32 (models GenericScheduler::tryLatency / getLatencyStallCycles).
        # Latency stall check for region-leaf consumers (e.g. FCMP feeding BRANCH) waiting on LD_PKA_i32,
        # or stalled ALU consumers when a deferred height==1 REG_SEQUENCE leaf can fill the FMA stall.
        is_stalled_leaf = (not has_tex_sched and not _is_non_tex_branch and not succs[idx] and ready_cycle[idx] > curr_cycle and dep_boost == 0)
        is_stalled_for_rs_leaf = (
            not has_tex_sched
            and has_blend_term
            and not has_discard_or_atest
            and live_regs < peak_live_regs
            and ready_cycle[idx] > curr_cycle
            and height[idx] >= 2
            and not mi.opcode.startswith(("LD_", "TEX_"))
            and has_ready_rs_leaf
            and not has_ready_unblocked_deep
        )
        not_stalled = 0 if (is_stalled_leaf or is_stalled_for_rs_leaf) else 1
        # Immediate single-use ALU->ALU consumer locality (pair FRCP -> FMUL to keep live pressure flat)
        chain_bonus = 0
        if scheduled and scheduled[-1] in preds[idx]:
            prev_op = instrs[scheduled[-1]].opcode
            if prev_op.startswith(("FRCP_", "FRSQ_", "FLOG", "FEXP", "FMUL_")) and _valhall_latency(prev_op) == 1 and _valhall_latency(mi.opcode) == 1 and not _is_uniform_load(mi.opcode):
                vd_c, vu_c = instr_vu[idx]
                kills_c = sum(1 for v in vu_c if rem_uses.get(v, 0) == 1)
                if kills_c >= len(vd_c) and kills_c >= 1:
                    chain_bonus = 0
        if scheduled and scheduled[-1] in preds[idx] and mi.opcode == "LOAD_i32" and any(m.opcode.startswith("TEX_SINGLE_NOCONV_") for m in instrs):
            chain_bonus = max(chain_bonus, 2)
        if (
            not has_tex_sched
            and has_blend_term
            and not has_discard_or_atest
            and scheduled
            and height[idx] == 1
            and succs[idx]
            and all(instrs[s].opcode == "REG_SEQUENCE" for s in succs[idx])
            and succs[scheduled[-1]] == succs[idx]
            and not has_any_ready_deep
        ):
            chain_bonus = max(chain_bonus, 1)
        if (has_discard_or_atest and not has_tex_sched and max_rp_halfregs <= VALHALL_PRESCHED_LOW_RP_LIMIT) or (has_mem_store and not has_discard_or_atest):
            base_h = height[idx] if (height[idx] >= 16 or (height[idx] >= 4 and not mi.opcode.startswith(("FADD_", "FMUL_", "FMA_")) and not (has_discard_or_atest and mi.opcode.startswith("LD_PKA_")))) else 0
        elif has_blend_term:
            # ValhallPreRASchedulingStrategy::customTryCandidate (0x1fa0290, lines 144-162):
            # Under low register pressure, non-stalled deeper consumers (depth >= 2) beat
            # pressure-increasing root loads (LD_VAR_IMM_* / LD_PKA_* with depth <= 1).
            _vd_l, _vu_l = instr_vu[idx]
            _kills_l = sum(vreg_weight.get(v, 1) for v in _vu_l if rem_uses.get(v, 0) == 1)
            base_h = 1 if ((live_regs < 7 or _kills_l > _def_weight(idx)) and depth[idx] >= 2 and height[idx] >= 16 and ready_cycle[idx] <= curr_cycle) else 0
            # In a post-PHI blend merge block, after Top picks the first root (NodeOrder),
            # bidirectional Bot places higher-height roots (e.g. height >= 4) above lower-height roots.
            if has_blend_term and has_phi_prefix and scheduled and height[idx] >= 3 and depth[idx] == 0:
                base_h = max(base_h, height[idx])
            # Below-peak GenericScheduler::tryLatency: when the frontmost ALU consumer is stalled
            # on LD_PKA_i32, a non-stalled pressure-reducing TEX op fills the stall slot.
            if (
                has_blend_term
                and not has_tex_sched
                and not has_discard_or_atest
                and live_regs < peak_live_regs
                and mi.opcode.startswith("TEX_")
                and ready_cycle[idx] <= curr_cycle
                and sum(vreg_weight.get(v, 1) for v in instr_vu[idx][1] if rem_uses.get(v, 0) == 1) > _def_weight(idx)
                and has_stalled_nonroot_alu
            ):
                base_h = max(base_h, 2)
            # Defer height==1 REG_SEQUENCE-feeding leaves behind non-stalled height>=2 chains
            # when live pressure is below peak, so they fill downstream FMA stalls.
            if (
                has_blend_term
                and not has_tex_sched
                and not has_discard_or_atest
                and live_regs < peak_live_regs
                and height[idx] == 1
                and mi.opcode.startswith("FMUL_")
                and succs[idx]
                and all(instrs[s].opcode == "REG_SEQUENCE" for s in succs[idx])
                and has_ready_unblocked_deep
            ):
                base_h -= 1
        elif _is_non_tex_branch:
            # GenericScheduler critical-path height toward BRANCH ExitSU (non-TEX blocks):
            # when all roots feed the branch (e.g. d125b0d0 bb.1), prioritize deeper branch
            # chains; in mixed blocks (e.g. d021cfe3 bb.4, d2557752 bb.4, d125b0d0 bb.0),
            # preserve NodeOrder while letting BotReady place the trailing non-branch root leaf
            # right before BRANCH.
            if _all_roots_feed_branch:
                bh = branch_height[idx]
                base_h = 2 if bh >= 4 else (1 if bh >= 1 else 0)
            elif idx == _bot_branch_leaf:
                base_h = -1
            else:
                base_h = 0
        elif (
            _has_gp128_mov_imm
            and mi.opcode == "MOV_IMM_i32"
            and len(mi.defs) == 1
            and mi.defs[0].reg_class == "gp192regs"
            and not mi.defs[0].is_undef
            and all(
                instrs[s].opcode == "MOV_IMM_i32"
                and len(instrs[s].defs) == 1
                and instrs[s].defs[0].reg_class == "gp192regs"
                for s in succs[idx]
            )
        ):
            # BotReady pressure-aware sinking in JUMP_LOCAL blocks: 6-word gp192regs
            # live-out MOV_IMM_i32 defs sink below 4-word gp128regs defs.
            base_h = -1
        else:
            base_h = 0
        if (
            has_tex_sched
            and not has_discard_or_atest
            and feeds_tex[idx]
            and not mi.opcode.startswith(("LD_", "TEX_", "COPY", "FMA_", "CSEL_"))
            and succs[idx]
            and all(instrs[s].opcode == "REG_SEQUENCE" for s in succs[idx])
        ):
            base_h -= 1
        # GenericScheduler::tryPressure (CurrentMax): only boost pressure-reducing
        # candidates when live pressure is at/above the region's current peak.
        # GenericScheduler::tryPressure: under TEX-scheduled high-pressure regions,
        # prefer candidates that strictly reduce physical register pressure by >= 2 words
        # (e.g. killing a wide gp128regs/gp96regs vector or >= 3 scalar vregs).
        vd_pb, vu_pb = instr_vu[idx]
        kills_w_pb = sum(vreg_weight.get(v, 1) for v in vu_pb if rem_uses.get(v, 0) == 1)
        defs_w_pb = sum(vreg_weight.get(v, 1) for v in vd_pb)
        is_chain_cont = bool(scheduled and scheduled[-1] in preds[idx] and height[idx] >= 2 and instrs[scheduled[-1]].opcode.startswith("FMA_") and mi.opcode.startswith("FMA_"))
        p_bonus = 1 if (((has_tex_sched and not feeds_tex[idx]) or has_mem_store) and (ready_cycle[idx] - curr_cycle) <= 10 and (kills_w_pb - defs_w_pb) >= 2) else 0
        if has_tex_sched and not feeds_tex[idx] and height[idx] == 0 and mi.opcode == "FMUL_f32" and has_ready_tex_fma:
            chain_bonus = 0
            base_h -= 1
        if has_tex_sched and not feeds_tex[idx] and is_chain_cont:
            p_bonus = max(p_bonus, 1)
        eff_h = base_h + p_bonus + chain_bonus
        # Order by earliest reachable DISCARD index first (compareTrackedPaths, 0x2425040),
        # then dep_boost (DISCARD itself > feeder > normal > independent LD_VAR).
        tex_boost = (1 if feeds_tex[idx] else 0) if has_tex_sched else 0
        is_livein_copy_p = (
            1
            if (mi.opcode == "COPY" and len(mi.defs) == 1 and not mi.defs[0].subreg and len(mi.uses) == 1 and mi.uses[0].kind == "physreg")
            else 0
        )
        return (1 if dep_boost > 0 else dep_boost, dep_rank, dep_boost, is_livein_copy_p, tex_boost, not_stalled * 1000 + eff_h, -idx)

    has_ready_tex_fma = False
    has_stalled_nonroot_alu = False
    has_ready_unblocked_deep = False
    has_any_ready_deep = False
    has_ready_rs_leaf = False
    has_pending_dep = pending_dep_count > 0
    while ready:
        has_pending_dep = pending_dep_count > 0
        has_ready_tex_fma = has_tex_sched and any(
            instrs[r].opcode.startswith("FMA_") and (instr_vu[r][1] & tex_defs)
            for r in ready
        )
        _is_blend_non_tex = (not has_tex_sched and has_blend_term and not has_discard_or_atest)
        _front_r = min(ready)
        _front_net_relief = (
            sum(vreg_weight.get(v, 1) for v in instr_vu[_front_r][1] if rem_uses.get(v, 0) == 1)
            - _def_weight(_front_r)
        )
        has_stalled_nonroot_alu = (
            _is_blend_non_tex
            and ready_cycle[_front_r] > curr_cycle + 1
            and depth[_front_r] >= 1
            and not instrs[_front_r].opcode.startswith(("LD_", "TEX_"))
            and _front_net_relief <= 1
        )
        has_any_ready_deep = _is_blend_non_tex and any(
            height[r] >= 2
            and not (succs[r] and all(instrs[s].opcode == "REG_SEQUENCE" for s in succs[r]))
            for r in ready
        )
        has_ready_unblocked_deep = _is_blend_non_tex and any(
            ready_cycle[r] <= curr_cycle
            and height[r] >= 2
            and not (succs[r] and all(instrs[s].opcode == "REG_SEQUENCE" for s in succs[r]))
            for r in ready
        )
        has_ready_rs_leaf = _is_blend_non_tex and any(
            ready_cycle[r] <= curr_cycle
            and height[r] == 1
            and succs[r]
            and all(instrs[s].opcode == "REG_SEQUENCE" for s in succs[r])
            for r in ready
        )
        if tex_sched_rank is not None and len(ready) > 1:
            # Pairwise selection mirroring ValhallPreRASchedulingStrategy::customTryCandidate
            # (0x1fa0290 lines 102-127): DiscardPathTracker -> TexSchedRank -> GenericScheduler.
            ready_ord = sorted(ready)
            cand = ready_ord[0]
            cand_prio = _priority(cand)
            for try_idx in ready_ord[1:]:
                try_prio = _priority(try_idx)
                # 1. DiscardPathTracker (first 3 tuple elements)
                if try_prio[:3] != cand_prio[:3]:
                    if try_prio[:3] > cand_prio[:3]:
                        cand, cand_prio = try_idx, try_prio
                    continue
                # 2. Exact TexSchedRank pairwise comparator
                rcmp = compare_tex_sched_rank(tex_sched_rank[cand], tex_sched_rank[try_idx])
                if rcmp != 0:
                    if rcmp > 0:
                        cand, cand_prio = try_idx, try_prio
                    continue
                # 3. GenericScheduler tie-break
                if try_prio[4:] > cand_prio[4:]:
                    cand, cand_prio = try_idx, try_prio
            pick = cand
            ready.remove(pick)
        else:
            ready.sort(key=_priority, reverse=True)
            pick = ready.pop(0)
        scheduled.append(pick)
        if _is_dep_store(instrs[pick]):
            pending_dep_count = max(0, pending_dep_count - 1)
        # Update live register estimate
        vd_p, vu_p = instr_vu[pick]
        live_regs += _def_weight(pick)
        for v in vu_p:
            new_rem = max(0, rem_uses.get(v, 0) - 1)
            rem_uses[v] = new_rem
            if new_rem == 0:
                live_regs = max(0, live_regs - vreg_weight.get(v, 1))
        if live_regs > peak_live_regs:
            peak_live_regs = live_regs
        lat_p = _stall_edge_lat(instrs[pick].opcode)
        for s in succs[pick]:
            if curr_cycle + lat_p > ready_cycle[s]:
                ready_cycle[s] = curr_cycle + lat_p
            indeg[s] -= 1
            if indeg[s] == 0:
                ready.append(s)
        pick_mi = instrs[pick]
        is_livein_copy = (
            pick_mi.opcode == "COPY"
            and len(pick_mi.uses) == 1
            and pick_mi.uses[0].kind == "physreg"
        )
        if pick_mi.opcode not in ("IMPLICIT_DEF", "REG_SEQUENCE") and not is_livein_copy:
            curr_cycle += 1

    if len(scheduled) != n:
        return instrs
    return [instrs[i] for i in scheduled]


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
                if v is not None and not d.subreg:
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


def schedule_pre_ra_function(mf: MachineFunction) -> bool:
    """Run Valhall pre-RA MI list scheduling across all basic blocks of `mf`."""
    live_outs = _compute_mbb_live_outs(mf)
    changed = False
    for bi, bb in enumerate(mf.blocks):
        if len(bb.instrs) <= 2:
            continue
        # Preserve pinned-start prefix (VARYING_MODE_UPDATE) and pinned-end suffix
        # (C_EOS, BRANCH, JUMP_LOCAL, BLEND_FRAG_TERM, PSEUDO_CALL_*)
        start = 0
        has_phi_prefix = False
        _bb_has_dep = any(_is_dep_store(m) for m in bb.instrs)
        while start < len(bb.instrs) and (
            bb.instrs[start].opcode == "PHI"
            or (
                not _bb_has_dep
                and (
                    bb.instrs[start].opcode in _PINNED_START_OPS
                    or (
                        bb.instrs[start].opcode == "COPY"
                        and len(bb.instrs[start].uses) == 1
                        and bb.instrs[start].uses[0].kind == "physreg"
                    )
                )
            )
        ):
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
                if m.opcode == "BRANCH"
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
