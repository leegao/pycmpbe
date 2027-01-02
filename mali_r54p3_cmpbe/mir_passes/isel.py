"""Layer 6: ValhallDAGToDAGISel — LLVM-IR (MaliSplitSelects output) to Valhall SSA MIR.

Implements SelectionDAG lowering, DAGCombine/legalization patterns,
Valhall instruction selection (`ValhallDAGToDAGISel::Select`), and bottom-up
DAG scheduling matching ARM Mali r54p3 (`libGLES_mali.so`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct
from typing import Optional

from mali_r54p3_cmpbe.mir_passes.dag_scheduler import schedule_and_renumber_function
from mali_r54p3_cmpbe.mir_passes.mir_ir import (
    MachineBasicBlock,
    MachineFunction,
    MachineInstr,
    MachineOperand,
    format_mir,
)

# ---------------------------------------------------------------------------
# Lightweight LLVM-IR function parser (for MaliSplitSelects output)
# ---------------------------------------------------------------------------

@dataclass
class LLInst:
    lhs: Optional[str]  # e.g. "%7" or None
    opcode: str
    flags: list[str]
    ret_type: str
    raw_rhs: str
    args_str: str = ""
    intrinsic: Optional[str] = None
    mem_align: Optional[int] = None
    mem_invariant: bool = False
    mem_addrspace: Optional[int] = None
    mem_ptr: Optional[str] = None
    mem_type: str = ""
    raw_line: str = ""


@dataclass
class LLBlock:
    label: str  # "0" for entry, or block label string
    insts: list[LLInst] = field(default_factory=list)


@dataclass
class LLFunction:
    name: str
    blocks: list[LLBlock] = field(default_factory=list)
    inst_by_lhs: dict[str, LLInst] = field(default_factory=dict)


_LL_FLAGS = frozenset({
    "nuw", "nsw", "exact", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc",
    "malinnan", "fast", "inbounds",
})
_CALL_RE = re.compile(
    r"^(?:tail\s+)?call\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(.+?)\s+@([A-Za-z0-9_.$]+)\((.*)\)(.*)$"
)
_LOAD_RE = re.compile(
    r"^load\s+(?:volatile\s+)?(.+?),\s+(.+?)\s+(%\S+)(.*)$"
)
_STORE_RE = re.compile(
    r"^store\s+(?:volatile\s+)?(<[^>]+>|\S+)\s+(%\S+|[^,]+),\s+(.+?)\s+(%\S+)(.*)$"
)
_ATOMICRMW_RE = re.compile(
    r"^atomicrmw\s+(\w+)\s+(.+?)\s+(%\S+),\s+(.+?)\s+(\S+)\s+(\w+)(.*)$"
)
_ALIGN_RE = re.compile(r"align\s+(\d+)")
_ADDRSPACE_RE = re.compile(r"addrspace\((\d+)\)")


def _split_top_level_commas(s: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def parse_llvm_function(llvm_ir: str) -> LLFunction:
    """Parse the primary `define ... @__start(...)` function from LLVM-IR text."""
    fn_name = "__start"
    blocks: list[LLBlock] = []
    cur_bb: Optional[LLBlock] = None
    in_fn = False

    raw_lines = llvm_ir.splitlines()
    joined_lines: list[str] = []
    idx_ln = 0
    while idx_ln < len(raw_lines):
        ln = raw_lines[idx_ln].rstrip()
        if ln.strip().startswith("switch ") and "[" in ln and "]" not in ln:
            buf = [ln.split(";", 1)[0].strip()]
            idx_ln += 1
            while idx_ln < len(raw_lines):
                ln2 = raw_lines[idx_ln].split(";", 1)[0].strip()
                buf.append(ln2)
                idx_ln += 1
                if "]" in ln2:
                    break
            joined_lines.append("  " + " ".join(buf))
            continue
        joined_lines.append(ln)
        idx_ln += 1

    for raw in joined_lines:
        line = raw.rstrip()
        if not in_fn:
            if line.startswith("define "):
                m = re.search(r"@([A-Za-z0-9_.$]+)\(", line)
                if m:
                    fn_name = m.group(1)
                in_fn = True
                cur_bb = LLBlock(label="0")
                blocks.append(cur_bb)
            continue
        if line.strip() == "}":
            break
        if not line.strip() or line.strip().startswith(";"):
            continue
        if not line.startswith(" "):
            lbl = line.split(":", 1)[0].strip()
            if cur_bb is not None and not cur_bb.insts and cur_bb.label == "0":
                cur_bb.label = lbl
            else:
                cur_bb = LLBlock(label=lbl)
                blocks.append(cur_bb)
            continue
        if cur_bb is None:
            cur_bb = LLBlock(label="0")
            blocks.append(cur_bb)

        s = line.strip()
        lhs: Optional[str] = None
        rhs = s
        if s.startswith("%") and " = " in s:
            lhs, rhs = s.split(" = ", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()

        toks = rhs.split()
        opcode = toks[0] if toks else ""
        flags: list[str] = []
        ret_type = ""
        intrinsic: Optional[str] = None
        args_str = ""
        mem_align: Optional[int] = None
        mem_inv = "!invariant.load" in rhs
        mem_as: Optional[int] = None
        mem_ptr: Optional[str] = None
        mem_ty = ""

        if opcode in ("call", "tail"):
            mc = _CALL_RE.match(rhs)
            if mc:
                opcode = "call"
                prefix = rhs[: rhs.index(mc.group(1))]
                for t in prefix.split():
                    if t in _LL_FLAGS:
                        flags.append(t)
                ret_type = mc.group(1).strip()
                intrinsic = mc.group(2).strip()
                args_str = mc.group(3).strip()
        elif opcode == "load":
            ml = _LOAD_RE.match(rhs)
            if ml:
                ret_type = ml.group(1).strip()
                mem_ty = ret_type
                ptr_ty = ml.group(2).strip()
                mem_ptr = ml.group(3).strip().rstrip(",")
                tail = ml.group(4)
                ma = _ALIGN_RE.search(tail)
                if ma:
                    mem_align = int(ma.group(1))
                mas = _ADDRSPACE_RE.search(ptr_ty)
                if mas:
                    mem_as = int(mas.group(1))
            else:
                ml_ce = re.match(
                    r"^load\s+(?:volatile\s+)?(<[^>]+>|\S+),\s+(.+?\*)\s+(bitcast\s*\(.+?\)|getelementptr\s*\(.+?\)|@[A-Za-z0-9_.$]+)(.*)$",
                    rhs,
                )
                if ml_ce:
                    ret_type = ml_ce.group(1).strip()
                    mem_ty = ret_type
                    ptr_ty = ml_ce.group(2).strip()
                    mem_ptr = ml_ce.group(3).strip()
                    tail = ml_ce.group(4)
                    ma = _ALIGN_RE.search(tail)
                    if ma:
                        mem_align = int(ma.group(1))
                    mas = _ADDRSPACE_RE.search(ptr_ty)
                    if mas:
                        mem_as = int(mas.group(1))
        elif opcode == "store":
            ms = _STORE_RE.match(rhs)
            if ms:
                mem_ty = ms.group(1).strip()
                ptr_ty = ms.group(3).strip()
                mem_ptr = ms.group(4).strip().rstrip(",")
                tail = ms.group(5)
                ma = _ALIGN_RE.search(tail)
                if ma:
                    mem_align = int(ma.group(1))
                mas = _ADDRSPACE_RE.search(ptr_ty)
                if mas:
                    mem_as = int(mas.group(1))
        elif opcode == "atomicrmw":
            ma_rmw = _ATOMICRMW_RE.match(rhs)
            if ma_rmw:
                ret_type = ma_rmw.group(4).strip()
                mem_ty = ret_type
                ptr_ty = ma_rmw.group(2).strip()
                mem_ptr = ma_rmw.group(3).strip().rstrip(",")
                tail = ma_rmw.group(7)
                ma = _ALIGN_RE.search(tail)
                if ma:
                    mem_align = int(ma.group(1))
                mas = _ADDRSPACE_RE.search(ptr_ty)
                if mas:
                    mem_as = int(mas.group(1))
        else:
            for t in toks[1:]:
                if t in _LL_FLAGS:
                    flags.append(t)
                else:
                    break

        inst = LLInst(
            lhs=lhs,
            opcode=opcode,
            flags=flags,
            ret_type=ret_type,
            raw_rhs=rhs,
            args_str=args_str,
            intrinsic=intrinsic,
            mem_align=mem_align,
            mem_invariant=mem_inv,
            mem_addrspace=mem_as,
            mem_ptr=mem_ptr,
            mem_type=mem_ty,
            raw_line=s,
        )
        cur_bb.insts.append(inst)

    fn = LLFunction(name=fn_name, blocks=blocks)
    for bb in blocks:
        for inst in bb.insts:
            if inst.lhs:
                fn.inst_by_lhs[inst.lhs] = inst
    return fn


# ---------------------------------------------------------------------------
# Helpers for LLVM literals, types, and Valhall encodings
# ---------------------------------------------------------------------------

def _float_to_u32(val_str: str) -> int:
    s = val_str.strip()
    if s.startswith("0x"):
        bits64 = int(s, 16)
        fval = struct.unpack(">d", struct.pack(">Q", bits64))[0]
        return struct.unpack("<i", struct.pack("<f", fval))[0]
    fval = float(s)
    return struct.unpack("<i", struct.pack("<f", fval))[0]


def _half_to_u16(val_str: str) -> int:
    s = val_str.strip()
    if s.startswith("0xH"):
        return int(s[3:], 16) & 0xFFFF
    return 0


def _mir_flags(ll_flags: list[str]) -> list[str]:
    out: list[str] = []
    order = ["nuw", "nsw", "exact", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc"]
    mapped = {"nnan" if f == "malinnan" else f for f in ll_flags}
    for f in order:
        if f in mapped:
            out.append(f)
    return out


def _compose_load_pka_arg(arg0: int, arg2: int) -> int:
    """Exact lift of `ValhallDAGToDAGISel::composeLoadPKAArg` (`0x1f7f070`): arg0 | (arg2 << 24)."""
    return (arg0 & 0xFFFFFFFF) | ((arg2 & 0xFF) << 24)


def _strip_type_prefix(arg: str) -> tuple[str, str]:
    s = arg.strip()
    if s.startswith("<"):
        end = s.index(">")
        rest = s[end + 1:].strip()
        if rest.startswith("<") and rest.endswith(">"):
            return s[: end + 1], rest
        parts = rest.rsplit(" ", 1)
        if len(parts) == 2:
            return (s[: end + 1] + " " + parts[0]).strip(), parts[1].strip()
        return s[: end + 1], rest
    parts = s.rsplit(" ", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "", s


def _vreg_op(vreg: int, rc: str, *, subreg: str = "", is_def: bool = False, is_kill: bool = False) -> MachineOperand:
    return MachineOperand(kind="vreg", vreg=vreg, reg_class=rc, subreg=subreg, is_def=is_def, is_kill=is_kill)


def _imm_op(val: int) -> MachineOperand:
    return MachineOperand(kind="imm", imm=val, text=str(val))


def _phys_op(name: str) -> MachineOperand:
    return MachineOperand(kind="physreg", text=name)


def _subreg_op(name: str) -> MachineOperand:
    return MachineOperand(kind="subreg", text=f"%subreg.{name}")


def _mbb_op(mbb_id: int) -> MachineOperand:
    return MachineOperand(kind="mbb", text=f"%bb.{mbb_id}")


# Special-purpose register mapping from ValhallTargetLowering::LowerGetSPRegister (0x1eb7390)
_SP_REG_INTRINSICS: dict[str, tuple[str, str]] = {
    "llvm.bifrost.get.global.id": ("$r60", "gpregs"),
    "llvm.bifrost.get.internal.vertex.id": ("$r59", "gpregs"),
    "llvm.bifrost.get.vertex.index": ("$r60", "gpregs"),
    "llvm.bifrost.get.instance.index": ("$r61", "gpregs"),
    "llvm.bifrost.get.sample.centroid.id": ("$h123", "gp16hiregs"),
    "llvm.bifrost.get.fragment.xy": ("$r59", "gpregs"),
    "llvm.bifrost.get.primitive.flags": ("$r58", "gpregs"),
    "llvm.bifrost.get.cumulative.coverage": ("$h120", "gp16regs"),
}

# Valhall ICMP/FCMP condition-code immediate encodings
_ICMP_CC_IMM: dict[str, tuple[str, int, bool]] = {
    # pred -> (opcode, cc_imm, swap_operands)
    "eq": ("ICMP_u32", 117010434, False),
    "ne": ("ICMP_u32", 117151746, False),
    "ugt": ("ICMP_u32", 117043202, False),
    "ult": ("ICMP_u32", 117043202, True),
    "uge": ("ICMP_u32", 117041154, False),
    "ule": ("ICMP_u32", 117041154, True),
    "sgt": ("ICMP_s32", 117043202, False),
    "slt": ("ICMP_s32", 117043202, True),
    "sge": ("ICMP_s32", 117041154, False),
    "sle": ("ICMP_s32", 117041154, True),
}

_FCMP_CC_IMM: dict[str, tuple[int, bool]] = {
    "oeq": (117010434, False),
    "olt": (117143554, False),
    "ogt": (117043202, False),
    "ole": (117159938, False),
    "oge": (117059586, False),
    "one": (117044226, False),
    "une": (117151746, False),
}



# Pure, side-effect-free Valhall MIR opcodes eligible for per-BB SelectionDAG
# FoldingSet CSE (SelectionDAG::getNode / FindNodeOrInsertPos).
_SD_CSE_PURE_OPCODES: frozenset[str] = frozenset({
    "FABS_f32",
    "FNEG_f32",
    "FADD_f32",
    "FMUL_f32",
    "FMA_f32",
    "FMIN_f32",
    "FMAX_f32",
    "FROUND_f32",
    "FCLAMP_0_1_f32",
    "PSEUDO_FLOG2_FAST",
    "PSEUDO_FEXP2_FAST",
    "PSEUDO_FEXP2_MUL_FAST",
    "PSEUDO_FRECIP_FAST_f32",
    "PSEUDO_FRSQRT_FAST_f32",
    "PSEUDO_FSQRT_FAST_f32",
    "PSEUDO_FSIN_GLES",
    "PSEUDO_FCOS_GLES",
    "IADD_u32",
    "ISUB_u32",
    "IMUL_i32",
    "AND_i32",
    "OR_i32",
    "XOR_i32",
    "LSHIFT_AND_i32",
    "RSHIFT_AND_i32",
    "LSHIFT_OR_i32",
    "RSHIFT_OR_i32",
    "FCMP_f32",
    "ICMP_u32",
    "ICMP_s32",
    "CSEL_u32",
    "CSEL_v2u16",
    "F32_TO_S32",
    "F32_TO_U32",
    "S32_TO_F32",
    "U32_TO_F32",
})


class ValhallDAGToDAGISel:
    """Lifts LLVM-IR (`MaliSplitSelects` output) into Valhall SSA MachineFunction MIR."""

    def __init__(self, fn: LLFunction) -> None:
        self.fn = fn
        self.mf = MachineFunction(name=fn.name)
        self.livein_vregs: dict[str, int] = {}
        self.bb_liveins: dict[int, list[int]] = {}
        self.val_vreg: dict[str, int] = {}
        self.imm32_vreg: dict[int, int] = {}  # per-BB SelectionDAG ConstantSDNode CSE
        self.reg_seq_vreg: dict[tuple, int] = {}  # per-BB SelectionDAG BUILD_VECTOR/REG_SEQUENCE CSE
        self._tex_desc_cache: dict[tuple[int, int], int] = {}
        self._bb_fneg_cache: dict[int, tuple[int, MachineInstr]] = {}
        self._bb_sincos_pairs: set[str] = set()
        self._bb_sincos_cache: dict[str, int] = {}
        self._bb_fexp2_mul_cache: dict[tuple[int, int], int] = {}
        self._bb_i1_ne0_cache: dict[int, int] = {}
        self._bb_sd_cse: dict[tuple, int] = {}
        self._bb_sd_cse_vreg_to_key: dict[int, tuple] = {}
        self._bb_vreg_alias: dict[int, int] = {}
        self._implicit_def_vt: dict[int, str] = {}
        self.val_bb: dict[str, int] = {}
        self.exported_vregs: dict[str, int] = {}
        self._phi_i1_incoming: set[str] = set()
        self.exported_by_bb: dict[int, list[str]] = {}
        self.static_allocas: dict[str, int] = {}
        self.sunk_vals: set[str] = set()
        self._bb_sunk_vreg: dict[str, int] = {}
        self.phi_const_vregs: dict[tuple[int, str], int] = {}
        self.bb_phi_consts: dict[int, list[int]] = {}
        self._bb_phi_const_map: dict[object, int] = {}
        self.label_to_mbb: dict[str, int] = {}
        self.cur_bb_idx: int = 0
        self.zext16_to_64_vreg: dict[str, int] = {}
        self.halfreg0_copy_vreg: dict[str, int] = {}
        self.centroid_r32_vreg: Optional[int] = None
        self.use_counts: dict[str, int] = {}
        self._compute_use_counts()

    def _compute_use_counts(self) -> None:
        for bb in self.fn.blocks:
            for inst in bb.insts:
                for tok in re.findall(r"%\d+", inst.raw_rhs):
                    self.use_counts[tok] = self.use_counts.get(tok, 0) + 1

    def _fmt_ir_ref(self, ll_name: Optional[str]) -> str:
        if not ll_name:
            return "%ir."
        mapped = getattr(self, "_ir_slot_map", {}).get(ll_name)
        if mapped is not None:
            return f"%ir.{mapped}"
        return f"%ir.{ll_name.lstrip('%')}"

    def _demanded_vector_width(self, ll_name: Optional[str]) -> Optional[int]:
        """Return max demanded vector width (1..4) when all uses are constant extractelement."""
        if not ll_name:
            return None
        used_lanes: list[int] = []
        for bb_c in self.fn.blocks:
            for cand in bb_c.insts:
                if ll_name in re.findall(r"%\d+", cand.raw_rhs):
                    m_ext = re.match(r"^extractelement\s+(.+?)\s+(%\d+),\s+i\d+\s+(\d+)$", cand.raw_rhs)
                    if cand.opcode == "extractelement" and m_ext and m_ext.group(2) == ll_name:
                        used_lanes.append(int(m_ext.group(3)))
                    else:
                        return None
        if not used_lanes:
            return None
        return max(used_lanes) + 1

    def _is_fragment_shader(self) -> bool:
        """Return True if the LLVM function is a fragment shader (has 2x2 pixel quad helper lanes)."""
        if not hasattr(self, "_is_frag_cached"):
            _FRAG_PREFIXES = (
                "llvm.bifrost.blend",
                "llvm.bifrost.zs.emit",
                "llvm.bifrost.ld.vary",
                "llvm.bifrost.get.fragment",
                "llvm.bifrost.discard",
                "llvm.bifrost.texture.conv",
                "llvm.bifrost.quad",
            )
            is_frag = False
            for bb_u in self.fn.blocks:
                for iu in bb_u.insts:
                    if iu.opcode == "call" and iu.intrinsic and any(iu.intrinsic.startswith(p) for p in _FRAG_PREFIXES):
                        is_frag = True
                        break
                if is_frag:
                    break
            self._is_frag_cached = is_frag
        return self._is_frag_cached

    def _has_helper_lane_consumer(self) -> bool:
        if not hasattr(self, "_fn_has_helper_consumer"):
            self._fn_has_helper_consumer = any(
                iu.opcode == "call" and iu.intrinsic and (
                    ".texture.conv." in iu.intrinsic
                    or any(k in iu.intrinsic for k in ("dfdx", "dfdy", "quad"))
                )
                for bu in self.fn.blocks for iu in bu.insts
            )
        return self._fn_has_helper_consumer

    def _tex_needs_helper_lanes(self, ll_name: Optional[str]) -> bool:
        """Return True if a texture result transitively feeds an implicit-LOD texture or derivative.

        Matches ValhallDAGToDAGISel::selectTexture (0x1f77820) .skip (0x132) suppression:
        helper lanes in a 2x2 pixel quad must stay active when a texture result feeds
        downstream screen-space derivatives (implicit-LOD .conv. textures or dfdx/dfdy/quad).
        """
        if not ll_name:
            return False
        if not hasattr(self, "_ll_users_map"):
            umap: dict[str, list[LLInst]] = {}
            for bb_u in self.fn.blocks:
                for iu in bb_u.insts:
                    for tok in re.findall(r"%\d+", iu.raw_rhs):
                        umap.setdefault(tok, []).append(iu)
            self._ll_users_map = umap
        vis: set[str] = set()
        stack: list[str] = [ll_name]
        while stack:
            cur = stack.pop()
            if cur in vis:
                continue
            vis.add(cur)
            for u in self._ll_users_map.get(cur, ()):
                if u.opcode == "call" and u.intrinsic:
                    if (".texture.conv." in u.intrinsic and u.lhs != ll_name) or any(
                        k in u.intrinsic for k in ("dfdx", "dfdy", "quad")
                    ):
                        return True
                if u.opcode == "br":
                    # Helper lanes only need to stay active across a branch if the function
                    # actually contains a helper-lane consumer (implicit-LOD .conv. texture or derivative).
                    if self._has_helper_lane_consumer():
                        return True
                if u.lhs:
                    stack.append(u.lhs)
        return False

    def _legalize_bb_liveins(self, ll_bb: LLBlock) -> None:
        """Register physical live-ins in exact SelectionDAG::Legalize (0x26379a0) reverse-topological order.

        In LLVM SelectionDAG::AssignTopologicalOrder (0x257d9b0) + Legalize (0x26379a0):
        1. Chained root-adjacent intrinsics (e.g. llvm.bifrost.blend.*) sit near AllNodes.end()
           and are legalized first (calling LowerGetSampleID -> $h123).
        2. INTRINSIC_WO_CHAIN leaves (llvm.bifrost.get.*) sit near AllNodes.begin() in forward
           IR order, so reverse AllNodes iteration visits them in reverse IR order.
        """
        for inst in ll_bb.insts:
            if inst.opcode == "call" and inst.intrinsic and inst.intrinsic.startswith("llvm.bifrost.blend."):
                self._ensure_livein("$h123", "gp16hiregs")
                break
        for inst in reversed(ll_bb.insts):
            if inst.opcode != "call" or not inst.intrinsic:
                continue
            intr = inst.intrinsic
            if intr == "llvm.bifrost.get.workgroup.id":
                m_idx = re.search(r"i32\s+(\d+)", inst.args_str)
                idx = int(m_idx.group(1)) if m_idx else 0
                self._ensure_livein(f"$r{57 + idx}", "gpregs")
            elif intr in _SP_REG_INTRINSICS:
                phys, rc = _SP_REG_INTRINSICS[intr]
                self._ensure_livein(phys, rc)

    def _ensure_livein(self, phys: str, rc: str) -> int:
        if phys not in self.livein_vregs:
            v = self.mf.new_vreg(rc)
            self.livein_vregs[phys] = v
            self.mf.live_ins.append((phys, v))
            self.bb_liveins.setdefault(self.cur_bb_idx, []).append(v)
            if self.mf.blocks:
                entry = self.mf.blocks[0]
                if phys not in entry.liveins:
                    entry.liveins.append(phys)
                entry.instrs.insert(0, MachineInstr("COPY", [_vreg_op(v, rc, is_def=True)], [_phys_op(phys)]))
        return self.livein_vregs[phys]

    def _resolve_vreg(self, v: int) -> int:
        while v in self._bb_vreg_alias:
            v = self._bb_vreg_alias[v]
        return v

    def _emit(
        self,
        mbb: MachineBasicBlock,
        opcode: str,
        defs: list[MachineOperand],
        uses: list[MachineOperand],
        *,
        flags: Optional[list[str]] = None,
        mem: str = "",
    ) -> MachineInstr:
        if self._bb_vreg_alias:
            for u in uses:
                if u.kind == "vreg" and u.vreg is not None and u.vreg in self._bb_vreg_alias:
                    u.vreg = self._resolve_vreg(u.vreg)
        fl = flags or []
        if opcode in _SD_CSE_PURE_OPCODES and not mem and len(defs) == 1 and defs[0].kind == "vreg" and defs[0].vreg is not None:
            def_v = defs[0].vreg
            if def_v not in self.exported_vregs.values():
                use_key = tuple(
                    (u.kind, u.vreg, u.imm, u.subreg, u.text) for u in uses
                )
                cse_key = (opcode, defs[0].reg_class, use_key, tuple(fl))
                prev_v = self._bb_sd_cse.get(cse_key)
                if prev_v is not None:
                    self._bb_vreg_alias[def_v] = prev_v
                    return MachineInstr(opcode=opcode, defs=defs, uses=uses, flags=fl, mem_operands=mem)
                self._bb_sd_cse[cse_key] = def_v
                self._bb_sd_cse_vreg_to_key[def_v] = cse_key
        mi = MachineInstr(opcode=opcode, defs=defs, uses=uses, flags=fl, mem_operands=mem)
        if opcode != "COPY":
            for u in uses:
                if u.kind == "vreg" and u.vreg is not None and u.reg_class == "gp16loregs":
                    if self.mf.vreg_classes.get(u.vreg) == "gp16regs":
                        self.mf.vreg_classes[u.vreg] = "gp16loregs"
                        for prev in mbb.instrs:
                            for d in prev.defs:
                                if d.kind == "vreg" and d.vreg == u.vreg:
                                    d.reg_class = "gp16loregs"
        mbb.instrs.append(mi)
        return mi

    def _all_users_negate(self, val_ll: str) -> bool:
        users = [
            u for b_u in self.fn.blocks for u in b_u.insts
            if re.search(rf"{re.escape(val_ll)}\b", u.raw_rhs)
        ]
        if not users:
            return False
        for u in users:
            if u.opcode == "fneg":
                continue
            if u.opcode == "fsub":
                m = re.match(r"^fsub\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", u.raw_rhs)
                if m and m.group(2).strip() == val_ll and m.group(1).strip() != val_ll:
                    continue
            return False
        return True

    def _can_cheaply_negate_f32(self, ll_val: str, depth: int = 0) -> bool:
        """Model TargetLowering::getNegatedExpression (0x26bc640) Cost == Cheaper (0) for f32.

        Matches 0x26bc640:
        - ISD::FNEG (0xd8): returns Cheaper (0) BEFORE the hasOneUse() and depth checks.
        - Depth limit > 6 returns False.
        - ISD::FMUL (0x61), ISD::FMA, and nsz ISD::FADD (0x5f) require single use and
          propagate Cheaper (0) when their operand(s) are cheaply negatable.
        """
        if not ll_val.startswith("%"):
            return False
        if self.val_bb.get(ll_val, self.cur_bb_idx) != self.cur_bb_idx:
            return False
        inst = self.fn.inst_by_lhs.get(ll_val)
        if inst is None:
            return False
        if inst.opcode == "fneg":
            return bool(re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", inst.raw_rhs))
        if ll_val in self.val_vreg or ll_val in self.exported_vregs:
            return False
        if depth > 6:
            return False
        if self.use_counts.get(ll_val, 0) != 1 and not (depth == 0 and self._all_users_negate(ll_val)):
            return False
        if inst.opcode == "fmul":
            mm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if mm:
                fa, fb = mm.group(1).strip(), mm.group(2).strip()
                return self._can_cheaply_negate_f32(fa, depth + 1) or self._can_cheaply_negate_f32(fb, depth + 1)
        if inst.opcode == "fadd" and "nsz" in inst.flags:
            ma = re.match(r"^fadd\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if ma:
                fa, fb = ma.group(1).strip(), ma.group(2).strip()
                return self._can_cheaply_negate_f32(fa, depth + 1) or self._can_cheaply_negate_f32(fb, depth + 1)
        if inst.opcode == "call" and inst.intrinsic == "llvm.fma.f32":
            args = _split_top_level_commas(inst.args_str)
            if len(args) == 3:
                _, x0 = _strip_type_prefix(args[0])
                _, x1 = _strip_type_prefix(args[1])
                _, x2 = _strip_type_prefix(args[2])
                def _is_neutral_fsub(v_ll: str) -> bool:
                    if not v_ll.startswith("%") or v_ll in self.val_vreg or v_ll in self.exported_vregs:
                        return False
                    if self.val_bb.get(v_ll, self.cur_bb_idx) != self.cur_bb_idx or self.use_counts.get(v_ll, 0) != 1:
                        return False
                    vi = self.fn.inst_by_lhs.get(v_ll)
                    if vi is None or vi.opcode != "fsub" or "nsz" not in vi.flags:
                        return False
                    ms = re.match(r"^fsub\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", vi.raw_rhs)
                    if not ms:
                        return False
                    return ms.group(1).strip().startswith("%") and ms.group(2).strip().startswith("%")
                def _is_neutral_const_fp(c_str: str) -> bool:
                    if c_str.startswith("%") or c_str.startswith("__u32_fp__:"):
                        return False
                    cur_bb = self.fn.blocks[self.cur_bb_idx]
                    neg_u = (_float_to_u32(c_str) ^ 0x80000000) & 0xFFFFFFFF
                    neg_i32 = neg_u - 0x100000000 if neg_u >= 0x80000000 else neg_u
                    if ('fp', neg_u) in self.imm32_vreg or ('fp', neg_i32) in self.imm32_vreg or neg_u in self.imm32_vreg or neg_i32 in self.imm32_vreg:
                        return True
                    neg_s = c_str[1:] if c_str.startswith("-") else ("-" + c_str)
                    if any(neg_s in bi.raw_rhs for bi in cur_bb.insts):
                        return True
                    if any(bi.opcode == "fsub" and bi.raw_rhs.rstrip().endswith(", " + c_str) for bi in cur_bb.insts):
                        return True
                    return sum(bi.raw_rhs.count(c_str) for bi in cur_bb.insts) <= 1
                return (
                    (
                        self._can_cheaply_negate_f32(x0, depth + 1)
                        or self._can_cheaply_negate_f32(x1, depth + 1)
                        or _is_neutral_fsub(x0)
                        or _is_neutral_fsub(x1)
                        or _is_neutral_const_fp(x0)
                        or _is_neutral_const_fp(x1)
                    )
                    and self._can_cheaply_negate_f32(x2, depth + 1)
                )
        return False

    def _lower_negated_f32(self, mbb: MachineBasicBlock, ll_val: str, depth: int = 0) -> int:
        """Emit the negated expression for a `_can_cheaply_negate_f32` operand."""
        inst = self.fn.inst_by_lhs[ll_val]
        if inst.opcode == "fneg":
            m = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", inst.raw_rhs)
            assert m is not None
            return self._lower_val(mbb, m.group(1))
        if inst.opcode == "fmul":
            mm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            assert mm is not None
            fa, fb = mm.group(1).strip(), mm.group(2).strip()
            if self._can_cheaply_negate_f32(fa, depth + 1):
                va = self._lower_negated_f32(mbb, fa, depth + 1)
                vb = self._lower_val(mbb, fb) if fb.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fb), is_fp=True)
            else:
                va = self._lower_val(mbb, fa) if fa.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fa), is_fp=True)
                vb = self._lower_negated_f32(mbb, fb, depth + 1)
            v_out = self.mf.new_vreg("gpregs")
            self._emit(
                mbb,
                "FMUL_f32",
                [_vreg_op(v_out, "gpregs", is_def=True)],
                [_vreg_op(va, "gpregs"), _imm_op(0), _vreg_op(vb, "gpregs"), _imm_op(0), _imm_op(0)],
                flags=_mir_flags(inst.flags),
            )
            return v_out
        if inst.opcode == "fadd":
            # TargetLowering::getNegatedExpression (0x26bc640, lines 194-239):
            # -(A + B) = FSUB(-B, A) or FSUB(-A, B), lowered on Valhall as FADD(-B, FNEG(A)).
            ma = re.match(r"^fadd\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            assert ma is not None
            fa, fb = ma.group(1).strip(), ma.group(2).strip()
            a_cheap = self._can_cheaply_negate_f32(fa, depth + 1)
            b_cheap = self._can_cheaply_negate_f32(fb, depth + 1)
            if a_cheap and b_cheap:
                va = self._lower_negated_f32(mbb, fa, depth + 1)
                vb = self._lower_negated_f32(mbb, fb, depth + 1)
            elif a_cheap:
                va = self._lower_negated_f32(mbb, fa, depth + 1)
                if not fb.startswith("%"):
                    nc_b = (_float_to_u32(fb) ^ 0x80000000) & 0xFFFFFFFF
                    vb = self._emit_mov_imm32(mbb, nc_b - 0x100000000 if nc_b >= 0x80000000 else nc_b, is_fp=True)
                else:
                    raw_b = self._lower_val(mbb, fb)
                    vb = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "FNEG_f32", [_vreg_op(vb, "gpregs", is_def=True)], [_vreg_op(raw_b, "gpregs"), _imm_op(0), _imm_op(0)])
            else:
                va = self._lower_negated_f32(mbb, fb, depth + 1)
                if not fa.startswith("%"):
                    nc_a = (_float_to_u32(fa) ^ 0x80000000) & 0xFFFFFFFF
                    vb = self._emit_mov_imm32(mbb, nc_a - 0x100000000 if nc_a >= 0x80000000 else nc_a, is_fp=True)
                else:
                    raw_a = self._lower_val(mbb, fa)
                    vb = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "FNEG_f32", [_vreg_op(vb, "gpregs", is_def=True)], [_vreg_op(raw_a, "gpregs"), _imm_op(0), _imm_op(0)])
            v_out = self.mf.new_vreg("gpregs")
            self._emit(
                mbb,
                "FADD_f32",
                [_vreg_op(v_out, "gpregs", is_def=True)],
                [_vreg_op(va, "gpregs"), _imm_op(0), _vreg_op(vb, "gpregs"), _imm_op(0), _imm_op(0)],
                flags=_mir_flags(inst.flags),
            )
            return v_out
        if inst.opcode == "call" and inst.intrinsic == "llvm.fma.f32":
            args = _split_top_level_commas(inst.args_str)
            _, x0 = _strip_type_prefix(args[0])
            _, x1 = _strip_type_prefix(args[1])
            _, x2 = _strip_type_prefix(args[2])
            x0_i = self.fn.inst_by_lhs.get(x0) if x0.startswith("%") else None
            def _emit_neg_fp_lit(lit: str) -> int:
                nc = (_float_to_u32(lit) ^ 0x80000000) & 0xFFFFFFFF
                return self._emit_mov_imm32(mbb, nc - 0x100000000 if nc >= 0x80000000 else nc, is_fp=True)
            if self._can_cheaply_negate_f32(x0, depth + 1) or (x0_i is not None and x0_i.opcode == "fsub" and "nsz" in x0_i.flags and self.use_counts.get(x0, 0) == 1 and not self._can_cheaply_negate_f32(x1, depth + 1)):
                v0 = self._lower_negated_f32(mbb, x0, depth + 1)
                v1 = self._lower_val(mbb, x1) if x1.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(x1), is_fp=True)
            elif self._can_cheaply_negate_f32(x1, depth + 1):
                v0 = self._lower_val(mbb, x0) if x0.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(x0), is_fp=True)
                v1 = self._lower_negated_f32(mbb, x1, depth + 1)
            elif not x1.startswith("%"):
                v0 = self._lower_val(mbb, x0) if x0.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(x0), is_fp=True)
                v1 = _emit_neg_fp_lit(x1)
            elif not x0.startswith("%"):
                v0 = _emit_neg_fp_lit(x0)
                v1 = self._lower_val(mbb, x1)
            else:
                v0 = self._lower_val(mbb, x0)
                v1 = self._lower_negated_f32(mbb, x1, depth + 1)
            v2 = self._lower_negated_f32(mbb, x2, depth + 1)
            v_out = self.mf.new_vreg("gpregs")
            self._emit(
                mbb,
                "FMA_f32",
                [_vreg_op(v_out, "gpregs", is_def=True)],
                [_vreg_op(v0, "gpregs"), _imm_op(0), _vreg_op(v1, "gpregs"), _imm_op(0), _vreg_op(v2, "gpregs"), _imm_op(0), _imm_op(0)],
                flags=_mir_flags(inst.flags),
            )
            return v_out
        if inst.opcode == "fsub":
            ms = re.match(r"^fsub\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            assert ms is not None
            fa, fb = ms.group(1).strip(), ms.group(2).strip()
            # -(A - B) = B - A = FADD_f32(B, FNEG(A))
            va_raw = self._lower_val(mbb, fa) if fa.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fa), is_fp=True)
            v_neg_a = self.mf.new_vreg("gpregs")
            self._emit(mbb, "FNEG_f32", [_vreg_op(v_neg_a, "gpregs", is_def=True)], [_vreg_op(va_raw, "gpregs"), _imm_op(0), _imm_op(0)])
            vb = self._lower_val(mbb, fb) if fb.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fb), is_fp=True)
            v_out = self.mf.new_vreg("gpregs")
            self._emit(
                mbb,
                "FADD_f32",
                [_vreg_op(v_out, "gpregs", is_def=True)],
                [_vreg_op(vb, "gpregs"), _imm_op(0), _vreg_op(v_neg_a, "gpregs"), _imm_op(0), _imm_op(0)],
                flags=_mir_flags(inst.flags),
            )
            return v_out
        raise AssertionError(f"Unexpected _lower_negated_f32 opcode: {inst.opcode}")

    def _try_fold_negated_fmul(self, mbb: MachineBasicBlock, src_ll: str) -> Optional[int]:
        if src_ll in self._bb_fneg_cache:
            return self._bb_fneg_cache[src_ll][0]
        src_inst = self.fn.inst_by_lhs.get(src_ll)
        if not (src_inst and src_inst.opcode == "fmul" and self._all_users_negate(src_ll)):
            return None
        mi_fm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", src_inst.raw_rhs)
        if not mi_fm:
            return None
        fa_s, fb_s = mi_fm.group(1).strip(), mi_fm.group(2).strip()
        fa_i = self.fn.inst_by_lhs.get(fa_s) if fa_s.startswith("%") else None
        fb_i = self.fn.inst_by_lhs.get(fb_s) if fb_s.startswith("%") else None
        neg_a = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", fa_i.raw_rhs) if (fa_i and fa_i.opcode == "fneg") else None
        neg_b = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", fb_i.raw_rhs) if (fb_i and fb_i.opcode == "fneg") else None
        if not (neg_a or neg_b):
            return None
        if neg_b:
            na_s, nb_s = fa_s, neg_b.group(1)
        else:
            na_s, nb_s = neg_a.group(1), fb_s
        nav = self._lower_val(mbb, na_s) if na_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(na_s), is_fp=True)
        nbv = self._lower_val(mbb, nb_s) if nb_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(nb_s), is_fp=True)
        v_out = self.mf.new_vreg("gpregs")
        self._emit(
            mbb,
            "FMUL_f32",
            [_vreg_op(v_out, "gpregs", is_def=True)],
            [_vreg_op(nav, "gpregs"), _imm_op(0), _vreg_op(nbv, "gpregs"), _imm_op(0), _imm_op(0)],
            flags=_mir_flags(src_inst.flags),
        )
        self._bb_fneg_cache[src_ll] = (v_out, mbb.instrs[-1])
        return v_out

    def _emit_mov_imm32(self, mbb: MachineBasicBlock, val: int, *, is_fp: bool = False) -> int:
        """Emit or reuse a CSE'd `MOV_IMM_i32` within the current SelectionDAG basic block."""
        key = ("fp", val) if is_fp else val
        if key in self.imm32_vreg:
            return self.imm32_vreg[key]
        v = self._bb_phi_const_map.get(key)
        if v is None:
            v = self.mf.new_vreg("gpregs")
        self._emit(mbb, "MOV_IMM_i32", [_vreg_op(v, "gpregs", is_def=True)], [_imm_op(val), _imm_op(0), _imm_op(0)])
        self.imm32_vreg[key] = v
        return v

    def _get_or_emit_pka_desc(self, mbb: MachineBasicBlock, arg0: int, arg2: int) -> int:
        return self._emit_mov_imm32(mbb, _compose_load_pka_arg(arg0, arg2))

    def _emit_zext16_to_64(self, mbb: MachineBasicBlock, src_ll: str) -> int:
        if src_ll in self.zext16_to_64_vreg:
            return self.zext16_to_64_vreg[src_ll]
        src_v = self._lower_val(mbb, src_ll)
        v_seq = self.mf.new_vreg("gp64regs")
        v_imp0 = self.mf.new_vreg("gpregs")
        v_imp1 = self.mf.new_vreg("gpregs")
        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_imp0, "gpregs", is_def=True)], [])
        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_imp1, "gpregs", is_def=True)], [])
        self._emit(
            mbb,
            "REG_SEQUENCE",
            [_vreg_op(v_seq, "gp64regs", is_def=True)],
            [_vreg_op(src_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(v_imp0, "gpregs"), _subreg_op("subreg_1")],
        )
        v_mask = self.mf.new_vreg("gp64regs")
        self._emit(mbb, "PSEUDO_MOV_i64", [_vreg_op(v_mask, "gp64regs", is_def=True)], [_imm_op(65535)])
        v_and = self.mf.new_vreg("gp64regs")
        self._emit(
            mbb,
            "AND_i64",
            [_vreg_op(v_and, "gp64regs", is_def=True)],
            [_vreg_op(v_seq, "gp64regs"), _imm_op(0), _vreg_op(v_mask, "gp64regs"), _imm_op(0), _imm_op(0)],
        )
        self.zext16_to_64_vreg[src_ll] = v_and
        return v_and

    def _constrain_vreg_rc(self, mbb: MachineBasicBlock, v: int, target_rc: str) -> None:
        """Model MachineRegisterInfo::constrainRegClass (e.g. gp16regs -> gp16even32regs)."""
        if self.mf.vreg_classes.get(v) == "gp16regs" and target_rc == "gp16even32regs":
            self.mf.vreg_classes[v] = target_rc
            for mi in mbb.instrs:
                for op in mi.defs:
                    if op.kind == "vreg" and op.vreg == v and op.reg_class == "gp16regs":
                        op.reg_class = target_rc
                for op in mi.uses:
                    if op.kind == "vreg" and op.vreg == v and op.reg_class == "gp16regs":
                        op.reg_class = target_rc

    def _emit_halfreg0_copy(self, mbb: MachineBasicBlock, src_ll: str) -> int:
        if src_ll in self.halfreg0_copy_vreg:
            return self.halfreg0_copy_vreg[src_ll]
        src_v = self._lower_val(mbb, src_ll)
        # If there is an exported `trunc i32 src_ll to i16`, bind directly to its exported vreg
        exp_trunc_ll: Optional[str] = None
        for ell, ev in self.exported_vregs.items():
            ei = self.fn.inst_by_lhs.get(ell)
            if ei and ei.opcode == "trunc" and ei.raw_rhs == f"trunc i32 {src_ll} to i16":
                exp_trunc_ll = ell
                break
        if exp_trunc_ll is not None:
            v = self.exported_vregs[exp_trunc_ll]
            self.val_vreg[exp_trunc_ll] = v
        else:
            v = self.mf.new_vreg("gp16regs")
        self._emit(
            mbb,
            "COPY",
            [_vreg_op(v, "gp16regs", is_def=True)],
            [_vreg_op(src_v, "gpregs", subreg="halfreg_0")],
        )
        self.halfreg0_copy_vreg[src_ll] = v
        return v

    def _emit_centroid_r32(self, mbb: MachineBasicBlock) -> int:
        if self.centroid_r32_vreg is not None:
            return self.centroid_r32_vreg
        v_h123 = self._ensure_livein("$h123", "gp16hiregs")
        v_seq = self.mf.new_vreg("gpregs")
        v_imp0 = self.mf.new_vreg("gp16regs")
        v_imp1 = self.mf.new_vreg("gp16regs")
        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_imp0, "gp16regs", is_def=True)], [])
        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_imp1, "gp16regs", is_def=True)], [])
        self._emit(
            mbb,
            "REG_SEQUENCE",
            [_vreg_op(v_seq, "gpregs", is_def=True)],
            [_vreg_op(v_imp0, "gp16regs"), _subreg_op("halfreg_0"), _vreg_op(v_h123, "gp16hiregs"), _subreg_op("halfreg_1")],
        )
        self.centroid_r32_vreg = v_seq
        return v_seq

    def _known_trailing_zeros_i32(self, val_ll: str, depth: int = 0) -> int:
        """Compute lower bound on trailing zero bits of an i32 LLVM value (DAGCombiner KnownBits)."""
        if depth > 8:
            return 0
        if not val_ll.startswith("%"):
            try:
                c = int(val_ll) & 0xFFFFFFFF
                return 32 if c == 0 else (c & -c).bit_length() - 1
            except ValueError:
                return 0
        inst = self.fn.inst_by_lhs.get(val_ll)
        if not inst:
            return 0
        op = inst.opcode
        if op == "mul":
            m = re.match(r"^mul\s+(?:(?:nuw|nsw)\s+)*i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                return min(32, self._known_trailing_zeros_i32(m.group(1).strip(), depth + 1)
                           + self._known_trailing_zeros_i32(m.group(2).strip(), depth + 1))
        elif op == "shl":
            m = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+([^,]+),\s+(\d+)$", inst.raw_rhs)
            if m:
                return min(32, self._known_trailing_zeros_i32(m.group(1).strip(), depth + 1) + int(m.group(2)))
        elif op == "and":
            m = re.match(r"^and\s+i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                return max(self._known_trailing_zeros_i32(m.group(1).strip(), depth + 1),
                           self._known_trailing_zeros_i32(m.group(2).strip(), depth + 1))
        elif op in ("add", "sub", "or"):
            m = re.match(r"^(?:add|sub|or)\s+(?:(?:nuw|nsw|disjoint)\s+)*i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                return min(self._known_trailing_zeros_i32(m.group(1).strip(), depth + 1),
                           self._known_trailing_zeros_i32(m.group(2).strip(), depth + 1))
        return 0

    def _decompose_add_const_i32(self, val_ll: str, depth: int = 0) -> Tuple[str, int]:
        """Decompose an i32 LLVM value into (base_ll, signed_i32_offset) through add/and-align chains.

        Models DAGCombiner::visitADD constant reassociation ``(x + c1) + c2 -> x + (c1 + c2)``
        and DAGCombiner::visitAND KnownBits alignment ``(x + c) & (-1 << k) -> x + (c & (-1 << k))``
        when ``known_trailing_zeros(x) >= k``.
        """
        if depth > 8 or not val_ll.startswith("%"):
            return (val_ll, 0)
        if self.val_bb.get(val_ll, self.cur_bb_idx) != self.cur_bb_idx:
            return (val_ll, 0)
        inst = self.fn.inst_by_lhs.get(val_ll)
        if not inst:
            return (val_ll, 0)
        if inst.opcode == "add":
            m = re.match(r"^add\s+(?:(?:nuw|nsw)\s+)*i32\s+(%\d+),\s+(-?\d+)$", inst.raw_rhs)
            if m:
                base, off = self._decompose_add_const_i32(m.group(1), depth + 1)
                total = (off + int(m.group(2))) & 0xFFFFFFFF
                if total >= 0x80000000:
                    total -= 0x100000000
                return (base, total)
        elif inst.opcode == "and":
            m = re.match(r"^and\s+i32\s+(%\d+),\s+(-?\d+)$", inst.raw_rhs)
            if m:
                mask_u = int(m.group(2)) & 0xFFFFFFFF
                inv = (~mask_u) & 0xFFFFFFFF
                if inv > 0:
                    base, off = self._decompose_add_const_i32(m.group(1), depth + 1)
                    tz = self._known_trailing_zeros_i32(base)
                    lo_mask = ((1 << tz) - 1) if tz < 32 else 0xFFFFFFFF
                    kz_sum = self._known_zero_i32(m.group(1))
                    if (inv & ~(lo_mask | kz_sum) & 0xFFFFFFFF) == 0:
                        new_off = (off & mask_u) & 0xFFFFFFFF
                        if new_off >= 0x80000000:
                            new_off -= 0x100000000
                        return (base, new_off)
        return (val_ll, 0)

    def _match_trunc16_src(self, val: str) -> Optional[str]:
        inst = self.fn.inst_by_lhs.get(val)
        if inst and inst.opcode == "trunc":
            m = re.match(r"^trunc\s+i32\s+(%\d+)\s+to\s+i16$", inst.raw_rhs)
            if m:
                return m.group(1)
        return None

    def _resolve_static_alloca_ptr(self, ptr_ll: str) -> Optional[tuple[int, int]]:
        """If ptr_ll traces through bitcast / constant-offset GEP to a static alloca, return (fi_idx, byte_off)."""
        cur = ptr_ll
        off = 0
        for _ in range(4):
            if cur in self.static_allocas:
                return self.static_allocas[cur], off
            pinst = self.fn.inst_by_lhs.get(cur)
            if pinst is None:
                return None
            if pinst.opcode == "bitcast":
                mbc = re.match(r"^bitcast\s+.+?\s+(%\d+)\s+to\s+.+$", pinst.raw_rhs)
                if not mbc:
                    return None
                cur = mbc.group(1)
                continue
            if pinst.opcode == "getelementptr":
                m_arr = re.match(
                    r"^getelementptr\s+(?:inbounds\s+)?\[\d+\s+x\s+i8\],\s+\[\d+\s+x\s+i8\]\*\s+(%\d+),\s+i64\s+0,\s+i64\s+(-?\d+)$",
                    pinst.raw_rhs,
                )
                if m_arr:
                    cur = m_arr.group(1)
                    off += int(m_arr.group(2))
                    continue
                m_i8 = re.match(
                    r"^getelementptr\s+(?:inbounds\s+)?i8,\s+i8\*\s+(%\d+),\s+i(?:32|64)\s+(-?\d+)$",
                    pinst.raw_rhs,
                )
                if m_i8:
                    cur = m_i8.group(1)
                    off += int(m_i8.group(2))
                    continue
            return None
        return None

    @staticmethod
    def _extract_mem_alias_md(raw_rhs: str) -> str:
        parts: list[str] = []
        m_tb = re.search(r"!tbaa\s+(!\d+)", raw_rhs)
        if m_tb:
            parts.append(f", !tbaa {m_tb.group(1)}")
        m_as = re.search(r"!alias\.scope\s+(!\d+)", raw_rhs)
        if m_as:
            parts.append(f", !alias.scope {m_as.group(1)}")
        m_na = re.search(r"!noalias\s+(!\d+)", raw_rhs)
        if m_na:
            parts.append(f", !noalias {m_na.group(1)}")
        return "".join(parts)

    def _st_cvt_mem_operand(self, inst: LLInst, ptr_s: str, cvt_s: str) -> str:
        """Build the MIR memoperand for ST_CVT_CO_* with per-attribute-slot TBAA.

        In Mali's pipeline, MaliMemDeps attaches a distinct !tbaa tag per output
        attribute slot so MachineScheduler's areMemAccessesTriviallyDisjoint can
        reorder independent varying/attribute stores while preserving WAW order
        for stores to the same (table, slot).
        """
        md = self._extract_mem_alias_md(inst.raw_rhs)
        if "!tbaa" not in md:
            # Trace cvt_s (typically `extractelement <3 x i32> %lea, i64 2`)
            # or ptr_s (inttoptr -> bitcast -> insertelement -> extractelement)
            # back to the defining llvm.bifrost.lea.attr.* intrinsic.
            lea_inst = None
            worklist = [s for s in (cvt_s, ptr_s) if s.startswith("%")]
            visited: set[str] = set()
            while worklist and lea_inst is None:
                tok = worklist.pop(0)
                if tok in visited:
                    continue
                visited.add(tok)
                cur = self.fn.inst_by_lhs.get(tok)
                if cur is None:
                    continue
                if cur.intrinsic and cur.intrinsic.startswith("llvm.bifrost.lea.attr."):
                    lea_inst = cur
                    break
                if cur.opcode in ("extractelement", "extractvalue", "inttoptr", "bitcast", "insertelement"):
                    for ref in re.findall(r"%\d+", cur.raw_rhs):
                        if ref not in visited:
                            worklist.append(ref)
            if lea_inst is not None:
                try:
                    largs = _split_top_level_commas(lea_inst.args_str)
                    _, la2 = _strip_type_prefix(largs[2])
                    _, la3 = _strip_type_prefix(largs[3])
                    slot_tag = 10000 + int(la3) * 256 + int(la2)
                    md = f", !tbaa !{slot_tag}{md}"
                except (ValueError, IndexError):
                    pass
        return f"(store (s8) into Dependency{md})"

    def _lower_gep(self, mbb: MachineBasicBlock, inst: LLInst) -> int:
        """Select `getelementptr` for addrspace(1) and addrspace(3) workgroup-local buffers."""
        # addrspace(3) workgroup local array GEP:
        # getelementptr inbounds [N x i8], [N x i8] addrspace(3)* @sym, i64 0, i64 %off
        m3 = re.match(
            r"^getelementptr\s+(?:inbounds\s+)?\[[^\]]+\],\s+\[[^\]]+\]\s+addrspace\(3\)\*\s+@\S+,\s+i64\s+0,\s+i64\s+(%\d+)$",
            inst.raw_rhs,
        )
        if m3:
            off_ll = m3.group(1)
            off_inst = self.fn.inst_by_lhs.get(off_ll)
            if off_inst and off_inst.opcode == "zext":
                mz = re.match(r"^zext\s+i32\s+(%\d+)\s+to\s+i64$", off_inst.raw_rhs)
                if mz:
                    lo_v = self._lower_val(mbb, mz.group(1))
                    hi_v = self._emit_mov_imm32(mbb, 0)
                    v_seq = self.mf.new_vreg("gp64regs")
                    self._emit(
                        mbb,
                        "REG_SEQUENCE",
                        [_vreg_op(v_seq, "gp64regs", is_def=True)],
                        [_vreg_op(lo_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(hi_v, "gpregs"), _subreg_op("subreg_1")],
                    )
                    v_out = self.mf.new_vreg("gp64regs")
                    self._emit(
                        mbb,
                        "IADD_u64",
                        [_vreg_op(v_out, "gp64regs", is_def=True)],
                        [_phys_op("$workgrouplocalpointer"), _imm_op(0), _vreg_op(v_seq, "gp64regs"), _imm_op(0), _imm_op(0)],
                    )
                    return v_out

        m_arr = re.match(r"^getelementptr\s+(?:inbounds\s+)?\[\d+\s+x\s+i8\],\s+\[\d+\s+x\s+i8\](?:\s+addrspace\(\d+\))?\*\s+(%\d+),\s+i64\s+0,\s+i64\s+(%\d+|\d+)$", inst.raw_rhs)
        if m_arr:
            base_ll = m_arr.group(1)
            off_s = m_arr.group(2)
            if base_ll in self.static_allocas:
                fi_idx = self.static_allocas[base_ll]
                fi_key = ("PSEUDO_FI_i64", fi_idx)
                fi_v = self._bb_sd_cse.get(fi_key)
                if fi_v is None:
                    fi_v = self.mf.new_vreg("gp64regs")
                    self._emit(
                        mbb,
                        "PSEUDO_FI_i64",
                        [_vreg_op(fi_v, "gp64regs", is_def=True)],
                        [MachineOperand(kind="other", text=f"%stack.{fi_idx}")],
                    )
                    self._bb_sd_cse[fi_key] = fi_v
                off_inst = self.fn.inst_by_lhs.get(off_s)
                if off_inst and off_inst.opcode == "zext":
                    mz = re.match(r"^zext\s+i32\s+(%\d+)\s+to\s+i64$", off_inst.raw_rhs)
                    if mz:
                        idx32_v = self._lower_val(mbb, mz.group(1))
                        v_add = self.mf.new_vreg("gp64regs")
                        self._emit(
                            mbb,
                            "IADD_XXR_u64",
                            [_vreg_op(v_add, "gp64regs", is_def=True)],
                            [_vreg_op(fi_v, "gp64regs"), _imm_op(0), _vreg_op(idx32_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        )
                        v_out = self.mf.new_vreg("gp64regs")
                        self._emit(
                            mbb,
                            "IADD_u64",
                            [_vreg_op(v_out, "gp64regs", is_def=True)],
                            [_phys_op("$threadlocalpointer"), _imm_op(0), _vreg_op(v_add, "gp64regs"), _imm_op(0), _imm_op(0)],
                        )
                        return v_out
                off_v = self._lower_val(mbb, off_s)
                v_add = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb,
                    "IADD_u64",
                    [_vreg_op(v_add, "gp64regs", is_def=True)],
                    [_vreg_op(fi_v, "gp64regs"), _imm_op(0), _vreg_op(off_v, "gp64regs"), _imm_op(0), _imm_op(0)],
                )
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb,
                    "IADD_u64",
                    [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_phys_op("$threadlocalpointer"), _imm_op(0), _vreg_op(v_add, "gp64regs"), _imm_op(0), _imm_op(0)],
                )
                return v_out
            base_v = self._lower_val(mbb, base_ll)
            if off_s.isdigit():
                byte_off = int(off_s)
                if byte_off == 0:
                    return base_v
                lo_v = self._emit_mov_imm32(mbb, byte_off & 0xFFFFFFFF)
                hi_v = self._emit_mov_imm32(mbb, (byte_off >> 32) & 0xFFFFFFFF)
                v_seq = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb, "REG_SEQUENCE", [_vreg_op(v_seq, "gp64regs", is_def=True)],
                    [_vreg_op(lo_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(hi_v, "gpregs"), _subreg_op("subreg_1")],
                )
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb, "IADD_u64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(v_seq, "gp64regs"), _imm_op(0), _imm_op(0)],
                )
                return v_out
            off_v = self._lower_val(mbb, off_s)
            v_out = self.mf.new_vreg("gp64regs")
            self._emit(
                mbb, "IADD_u64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(off_v, "gp64regs"), _imm_op(0), _imm_op(0)],
            )
            return v_out

        m = re.match(r"^getelementptr\s+(?:inbounds\s+)?(.+?),\s+.+?\s+(?:addrspace\(\d+\))?\*\s+(%\d+),\s+i64\s+(%\d+|\d+)$", inst.raw_rhs)
        if not m:
            raise ValueError(f"Unsupported GEP: {inst.raw_rhs}")
        elem_ty_str, base_ll, off_ll = m.group(1).strip(), m.group(2), m.group(3)
        _elem_shift = {
            "i8": 0,
            "i16": 1, "half": 1,
            "i32": 2, "float": 2, "<2 x i16>": 2, "<2 x half>": 2, "<4 x i8>": 2,
            "i64": 3, "double": 3, "<2 x i32>": 3, "<2 x float>": 3, "<4 x i16>": 3, "<4 x half>": 3,
            "<4 x i32>": 4, "<4 x float>": 4, "<2 x i64>": 4,
        }.get(elem_ty_str, 0)
        if _elem_shift > 0:
            base_v = self._lower_val(mbb, base_ll)
            if off_ll.isdigit():
                byte_off = int(off_ll) << _elem_shift
                lo_v = self._emit_mov_imm32(mbb, byte_off & 0xFFFFFFFF)
                hi_v = self._emit_mov_imm32(mbb, (byte_off >> 32) & 0xFFFFFFFF)
                v_seq = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb, "REG_SEQUENCE", [_vreg_op(v_seq, "gp64regs", is_def=True)],
                    [_vreg_op(lo_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(hi_v, "gpregs"), _subreg_op("subreg_1")],
                )
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb, "IADD_u64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(v_seq, "gp64regs"), _imm_op(0), _imm_op(0)],
                )
                return v_out
            off_i = self.fn.inst_by_lhs.get(off_ll)
            if off_i and off_i.opcode == "zext":
                mz32 = re.match(r"^zext\s+i32\s+(%\d+)\s+to\s+i64$", off_i.raw_rhs)
                if mz32:
                    idx_v = self._lower_val(mbb, mz32.group(1))
                    v_out = self.mf.new_vreg("gp64regs")
                    self._emit(
                        mbb, "SHADD_XXRX_u64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                        [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx_v, "gpregs"), _imm_op(0), _imm_op(_elem_shift), _imm_op(0), _imm_op(0)],
                    )
                    return v_out
            idx_v = self._lower_val(mbb, off_ll)
            idx_rc = self.mf.vreg_classes.get(idx_v, "gp64regs")
            v_out = self.mf.new_vreg("gp64regs")
            if idx_rc == "gpregs":
                self._emit(
                    mbb, "SHADD_XXRX_u64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx_v, "gpregs"), _imm_op(0), _imm_op(_elem_shift), _imm_op(0), _imm_op(0)],
                )
            else:
                self._emit(
                    mbb, "SHADD_u64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx_v, "gp64regs"), _imm_op(0), _imm_op(_elem_shift), _imm_op(0), _imm_op(0)],
                )
            return v_out
        off_inst = self.fn.inst_by_lhs.get(off_ll)

        # Pattern 1: off = shl i64 (zext i32/i16 %g to i64), K
        if off_inst and off_inst.opcode == "shl":
            ms = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i64\s+(%\d+),\s+(\d+)$", off_inst.raw_rhs)
            if ms:
                sh_src, sh_amt = ms.group(1), int(ms.group(2))
                z_inst = self.fn.inst_by_lhs.get(sh_src)
                if z_inst and z_inst.opcode == "zext":
                    mz32 = re.match(r"^zext\s+i32\s+(%\d+)\s+to\s+i64$", z_inst.raw_rhs)
                    if mz32:
                        base_v = self._lower_val(mbb, base_ll)
                        idx_v = self._lower_val(mbb, mz32.group(1))
                        v_out = self.mf.new_vreg("gp64regs")
                        self._emit(
                            mbb,
                            "SHADD_XXRX_u64",
                            [_vreg_op(v_out, "gp64regs", is_def=True)],
                            [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx_v, "gpregs"), _imm_op(0), _imm_op(sh_amt), _imm_op(0), _imm_op(0)],
                        )
                        return v_out
                    mz16 = re.match(r"^zext\s+i16\s+(%\d+)\s+to\s+i64$", z_inst.raw_rhs)
                    if mz16:
                        i16_ll = mz16.group(1)
                        if i16_ll in self.exported_vregs and self.val_bb.get(i16_ll) != self.cur_bb_idx:
                            base_v = self._lower_val(mbb, base_ll)
                            idx16_v = self.exported_vregs[i16_ll]
                            self._constrain_vreg_rc(mbb, idx16_v, "gp16even32regs")
                            idx16_rc = self.mf.vreg_classes.get(idx16_v, "gp16even32regs")
                            v_out = self.mf.new_vreg("gp64regs")
                            self._emit(
                                mbb,
                                "SHADD_XXHX_u64",
                                [_vreg_op(v_out, "gp64regs", is_def=True)],
                                [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx16_v, idx16_rc), _imm_op(0), _imm_op(sh_amt), _imm_op(0), _imm_op(0)],
                            )
                            return v_out
                        tsrc = self._match_trunc16_src(i16_ll)
                        if tsrc:
                            idx64_v = self._emit_zext16_to_64(mbb, tsrc)
                            base_v = self._lower_val(mbb, base_ll)
                            v_out = self.mf.new_vreg("gp64regs")
                            self._emit(
                                mbb,
                                "SHADD_u64",
                                [_vreg_op(v_out, "gp64regs", is_def=True)],
                                [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx64_v, "gp64regs"), _imm_op(0), _imm_op(sh_amt), _imm_op(0), _imm_op(0)],
                            )
                            return v_out

        # Cross-BB exported i64 offset: cannot fold zext from another BB -> IADD_u64
        if off_ll in self.exported_vregs and self.val_bb.get(off_ll) != self.cur_bb_idx:
            base_v = self._lower_val(mbb, base_ll)
            off_v = self.exported_vregs[off_ll]
            v_out = self.mf.new_vreg("gp64regs")
            self._emit(
                mbb,
                "IADD_u64",
                [_vreg_op(v_out, "gp64regs", is_def=True)],
                [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(off_v, "gp64regs"), _imm_op(0), _imm_op(0)],
            )
            return v_out

        # Pattern 2: off = zext i32 %x to i64
        if off_inst and off_inst.opcode == "zext":
            mz = re.match(r"^zext\s+i32\s+(%\d+)\s+to\s+i64$", off_inst.raw_rhs)
            if mz:
                x_ll = mz.group(1)
                x_inst = self.fn.inst_by_lhs.get(x_ll)
                if x_inst and x_inst.opcode == "shl":
                    ms32 = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+(%\d+),\s+(\d+)$", x_inst.raw_rhs)
                    if ms32:
                        z16_ll, sh_amt = ms32.group(1), int(ms32.group(2))
                        z16_inst = self.fn.inst_by_lhs.get(z16_ll)
                        if z16_inst and z16_inst.opcode == "zext":
                            mz16_32 = re.match(r"^zext\s+i16\s+(%\d+)\s+to\s+i32$", z16_inst.raw_rhs)
                            if mz16_32:
                                tsrc = self._match_trunc16_src(mz16_32.group(1))
                                if tsrc:
                                    # When shl has single use and zext16_to_64 exists or will be shared:
                                    if self.use_counts.get(x_ll, 0) == 1:
                                        idx64_v = self._emit_zext16_to_64(mbb, tsrc)
                                        base_v = self._lower_val(mbb, base_ll)
                                        v_out = self.mf.new_vreg("gp64regs")
                                        self._emit(
                                            mbb,
                                            "SHADD_u64",
                                            [_vreg_op(v_out, "gp64regs", is_def=True)],
                                            [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(idx64_v, "gp64regs"), _imm_op(0), _imm_op(sh_amt), _imm_op(0), _imm_op(0)],
                                        )
                                        return v_out
                                    base_v = self._lower_val(mbb, base_ll)
                                    h_v = self._emit_halfreg0_copy(mbb, tsrc)
                                    v_out = self.mf.new_vreg("gp64regs")
                                    self._constrain_vreg_rc(mbb, h_v, "gp16even32regs")
                                    self._emit(
                                        mbb,
                                        "SHADD_XXHX_u64",
                                        [_vreg_op(v_out, "gp64regs", is_def=True)],
                                        [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(h_v, "gp16even32regs"), _imm_op(0), _imm_op(sh_amt), _imm_op(0), _imm_op(0)],
                                    )
                                    return v_out
                base_v = self._lower_val(mbb, base_ll)
                x_v = self._lower_val(mbb, x_ll)
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb,
                    "IADD_XXR_u64",
                    [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(x_v, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                return v_out

        base_v = self._lower_val(mbb, base_ll)
        if off_ll.isdigit():
            byte_off = int(off_ll)
            if byte_off == 0:
                return base_v
            if byte_off <= 0xFFFFFFFF:
                off32_v = self._emit_mov_imm32(mbb, byte_off)
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb,
                    "IADD_XXR_u64",
                    [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(off32_v, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                return v_out
        off_v = self._lower_val(mbb, off_ll)
        v_out = self.mf.new_vreg("gp64regs")
        self._emit(
            mbb,
            "IADD_u64",
            [_vreg_op(v_out, "gp64regs", is_def=True)],
            [_vreg_op(base_v, "gp64regs"), _imm_op(0), _vreg_op(off_v, "gp64regs"), _imm_op(0), _imm_op(0)],
        )
        return v_out

    def _lower_val(self, mbb: MachineBasicBlock, val: str) -> int:
        if val in self.sunk_vals and self.val_bb.get(val) != self.cur_bb_idx:
            if val in self._bb_sunk_vreg:
                return self._bb_sunk_vreg[val]
            inst = self.fn.inst_by_lhs.get(val)
            if inst is not None:
                v = self._lower_inst_value(mbb, inst)
                self._bb_sunk_vreg[val] = v
                return v
        if val in self.exported_vregs and self.val_bb.get(val) != self.cur_bb_idx:
            return self.exported_vregs[val]
        if val in self.val_vreg:
            return self.val_vreg[val]
        if val.startswith("<") and val.endswith(">"):
            elems = [e.strip() for e in val[1:-1].split(",")]
            n = len(elems)
            if n in (2, 3, 4):
                lane_vregs = []
                for e in elems:
                    ety, eval_s = _strip_type_prefix(e)
                    if eval_s in ("undef", "poison"):
                        lv = self.mf.new_vreg("gpregs")
                        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(lv, "gpregs", is_def=True)], [])
                    elif ety == "float":
                        lv = self._emit_mov_imm32(mbb, _float_to_u32(eval_s), is_fp=True)
                    else:
                        lv = self._emit_mov_imm32(mbb, int(eval_s))
                    lane_vregs.append(lv)
                rc = {2: "gp64regs", 3: "gp96regs", 4: "gp128regs"}[n]
                v_vec = self.mf.new_vreg(rc)
                ops = []
                for i, lv in enumerate(lane_vregs):
                    ops.append(_vreg_op(lv, "gpregs"))
                    ops.append(MachineOperand(kind="subreg", text=f"%subreg.subreg_{i}"))
                self._emit(mbb, "REG_SEQUENCE", [_vreg_op(v_vec, rc, is_def=True)], ops)
                return v_vec
        inst = self.fn.inst_by_lhs.get(val)
        if inst is None:
            v_s = val.strip()
            if v_s in ("undef", "poison"):
                v_ud = self.mf.new_vreg("gpregs")
                self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_ud, "gpregs", is_def=True)], [])
                return v_ud
            if v_s == "zeroinitializer":
                return self._emit_mov_imm32(mbb, 0)
            if v_s.startswith("0xH"):
                return self._emit_mov_imm32(mbb, int(v_s[3:], 16))
            if v_s in ("true", "false"):
                return self._emit_mov_imm32(mbb, 1 if v_s == "true" else 0)
            if re.match(r"^-?\d+$", v_s):
                return self._emit_mov_imm32(mbb, int(v_s) & 0xFFFFFFFF)
            if re.match(r"^(?:0x[0-9a-fA-F]+|-?\d+\.\d*(?:e[+-]?\d+)?)$", v_s):
                return self._emit_mov_imm32(mbb, _float_to_u32(v_s), is_fp=True)
            if v_s.startswith("<") and v_s.endswith(">"):
                elems = _split_top_level_commas(v_s[1:-1])
                elem_vregs = []
                for e in elems:
                    _, ev = _strip_type_prefix(e)
                    elem_vregs.append(self._lower_val(mbb, ev))
                rc_map = {2: "gp64regs", 3: "gp96regs", 4: "gp128regs"}
                if len(elem_vregs) in rc_map:
                    rc = rc_map[len(elem_vregs)]
                    v_vec = self.mf.new_vreg(rc)
                    uses = []
                    for idx, ev in enumerate(elem_vregs):
                        uses.append(_vreg_op(ev, self.mf.vreg_classes.get(ev, "gpregs")))
                        uses.append(MachineOperand(kind="subreg_idx", text=f"%subreg.subreg_{idx}"))
                    self._emit(mbb, "REG_SEQUENCE", [_vreg_op(v_vec, rc, is_def=True)], uses)
                    return v_vec
                if len(elem_vregs) == 1:
                    return elem_vregs[0]
            raise ValueError(f"Unknown LLVM SSA value: {val}")
        v = self._resolve_vreg(self._lower_inst_value(mbb, inst))
        v = self._export_value_if_needed(mbb, val, v)
        self.val_vreg[val] = v
        return v

    def _lower_inst_value(self, mbb: MachineBasicBlock, inst: LLInst) -> int:
        op = inst.opcode

        if op in ("bitcast", "inttoptr"):
            m = re.match(r"^(?:bitcast|inttoptr)\s+.+?\s+(%\d+)\s+to\s+(.+)$", inst.raw_rhs)
            if m:
                return self._lower_val(mbb, m.group(1))

        if op == "getelementptr":
            return self._lower_gep(mbb, inst)

        if op == "call" and inst.intrinsic:
            intr = inst.intrinsic
            if intr == "llvm.bifrost.get.workgroup.id":
                m_idx = re.search(r"i32\s+(\d+)", inst.args_str)
                idx = int(m_idx.group(1)) if m_idx else 0
                return self._ensure_livein(f"$r{57 + idx}", "gpregs")
            if intr == "llvm.bifrost.get.sample.position.array":
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(mbb, "PSEUDO_MOV_i64", [_vreg_op(v_out, "gp64regs", is_def=True)], [_phys_op("$sample")])
                return v_out
            if intr in _SP_REG_INTRINSICS:
                phys, rc = _SP_REG_INTRINSICS[intr]
                if intr == "llvm.bifrost.get.sample.centroid.id":
                    return self._emit_centroid_r32(mbb)
                return self._ensure_livein(phys, rc)

            if intr.startswith("llvm.bifrost.ld.uniform."):
                suffix = intr.split("llvm.bifrost.ld.uniform.", 1)[1]
                _PKA_TY_MAP = {
                    "p1i8": ("LD_PKA_i64", "gp64regs"),
                    "i64": ("LD_PKA_i64", "gp64regs"),
                    "v2i32": ("LD_PKA_i64", "gp64regs"),
                    "v2f32": ("LD_PKA_i64", "gp64regs"),
                    "v4i16": ("LD_PKA_i64", "gp64regs"),
                    "v4f16": ("LD_PKA_i64", "gp64regs"),
                    "i32": ("LD_PKA_i32", "gpregs"),
                    "f32": ("LD_PKA_i32", "gpregs"),
                    "v2i16": ("LD_PKA_i32", "gpregs"),
                    "v2f16": ("LD_PKA_i32", "gpregs"),
                    "v4i8": ("LD_PKA_i32", "gpregs"),
                    "v3i32": ("LD_PKA_i96", "gp96regs"),
                    "v3f32": ("LD_PKA_i96", "gp96regs"),
                    "v3i16": ("LD_PKA_i64", "gp64regs"),
                    "v3f16": ("LD_PKA_i64", "gp64regs"),
                    "v4i32": ("LD_PKA_i128", "gp128regs"),
                    "v4f32": ("LD_PKA_i128", "gp128regs"),
                    "v2i64": ("LD_PKA_i128", "gp128regs"),
                    "i16": ("LD_PKA_i16", "gp16regs"),
                    "f16": ("LD_PKA_i16", "gp16regs"),
                    "v2i8": ("LD_PKA_i16", "gp16regs"),
                    "i8": ("LD_PKA_i8", "gpregs"),
                }
                if suffix in _PKA_TY_MAP:
                    pka_op, out_rc = _PKA_TY_MAP[suffix]
                    if suffix in ("v3i16", "v3f16") and inst.lhs:
                        n_lanes = self._demanded_vector_width(inst.lhs)
                        if n_lanes == 1:
                            pka_op, out_rc = "LD_PKA_i16", "gpregs"
                        elif n_lanes is not None and n_lanes <= 2:
                            pka_op, out_rc = "LD_PKA_i32", "gpregs"
                    elif suffix in ("v2i16", "v2f16") and inst.lhs:
                        n_lanes = self._demanded_vector_width(inst.lhs)
                        if n_lanes == 1:
                            pka_op, out_rc = "LD_PKA_i16", "gpregs"
                    args = _split_top_level_commas(inst.args_str)
                    _, a0 = _strip_type_prefix(args[0])
                    _, a1 = _strip_type_prefix(args[1])
                    _, a2 = _strip_type_prefix(args[2])
                    desc_v = self._get_or_emit_pka_desc(mbb, int(a0), int(a2))
                    off_v = self._lower_val(mbb, a1) if a1.startswith("%") else self._emit_mov_imm32(mbb, int(a1))
                    v_out = self.mf.new_vreg(out_rc)
                    self._emit(
                        mbb,
                        pka_op,
                        [_vreg_op(v_out, out_rc, is_def=True)],
                        [_vreg_op(off_v, "gpregs"), _imm_op(0), _vreg_op(desc_v, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                    if suffix == "i8":
                        v_lo = self.mf.new_vreg("gp16regs")
                        self._emit(
                            mbb,
                            "COPY",
                            [_vreg_op(v_lo, "gp16regs", is_def=True)],
                            [_vreg_op(v_out, "gpregs", subreg="halfreg_0")],
                        )
                        return v_lo
                    return v_out

            if intr == "llvm.bifrost.ld.var.v4f32":
                args = _split_top_level_commas(inst.args_str)
                _, a1 = _strip_type_prefix(args[1])
                _, a2 = _strip_type_prefix(args[2])
                c_v = self._lower_val(mbb, a1)
                # Narrow LD_VAR_IMM_W_* when only a prefix of lanes is demanded
                demanded_w = self._demanded_vector_width(inst.lhs)
                if demanded_w == 1:
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "LD_VAR_IMM_W_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(c_v, "gpregs"), _imm_op(0), _imm_op(int(a2)), _imm_op(0), _imm_op(11), _imm_op(0), _imm_op(77477284867)],
                    )
                    return v_out
                if demanded_w == 2:
                    v_out = self.mf.new_vreg("gp64regs")
                    self._emit(
                        mbb,
                        "LD_VAR_IMM_W_v2f32",
                        [_vreg_op(v_out, "gp64regs", is_def=True)],
                        [_vreg_op(c_v, "gpregs"), _imm_op(0), _imm_op(int(a2)), _imm_op(0), _imm_op(11), _imm_op(0), _imm_op(39668370194436)],
                    )
                    return v_out
                if demanded_w == 3:
                    v_out = self.mf.new_vreg("gp96regs")
                    self._emit(
                        mbb,
                        "LD_VAR_IMM_W_v3f32",
                        [_vreg_op(v_out, "gp96regs", is_def=True)],
                        [_vreg_op(c_v, "gpregs"), _imm_op(0), _imm_op(int(a2)), _imm_op(0), _imm_op(11), _imm_op(0), _imm_op(39668370201604)],
                    )
                    return v_out
                v_out = self.mf.new_vreg("gp128regs")
                self._emit(
                    mbb,
                    "LD_VAR_IMM_W_v4f32",
                    [_vreg_op(v_out, "gp128regs", is_def=True)],
                    [_vreg_op(c_v, "gpregs"), _imm_op(0), _imm_op(int(a2)), _imm_op(0), _imm_op(11), _imm_op(0), _imm_op(39668370202628)],
                )
                return v_out

            if intr.startswith("llvm.bifrost.ld.var.flat."):
                args = _split_top_level_commas(inst.args_str)
                _, a1 = _strip_type_prefix(args[1])
                if not a1.startswith("%"):
                    used_lanes_f: list[int] = []
                    all_ext_f = True
                    if inst.lhs:
                        for bb_c in self.fn.blocks:
                            for cand in bb_c.insts:
                                if inst.lhs in re.findall(r"%\d+", cand.raw_rhs):
                                    m_ext = re.match(r"^extractelement\s+(.+?)\s+(%\d+),\s+i\d+\s+(\d+)$", cand.raw_rhs)
                                    if cand.opcode == "extractelement" and m_ext and m_ext.group(2) == inst.lhs:
                                        used_lanes_f.append(int(m_ext.group(3)))
                                    else:
                                        all_ext_f = False
                                        break
                            if not all_ext_f:
                                break
                    max_l = max(used_lanes_f) if (all_ext_f and used_lanes_f) else 3
                    if intr.endswith(".f32") or intr.endswith(".i32") or max_l == 0:
                        mop_f, rc_f, fl_f = "LD_VAR_FLAT_IMM_W_f32", "gpregs", 101377
                    elif max_l == 1 or intr.endswith(".v2f32") or intr.endswith(".v2i32"):
                        mop_f, rc_f, fl_f = "LD_VAR_FLAT_IMM_W_v2f32", "gp64regs", 52248578
                    elif max_l == 2 or intr.endswith(".v3f32") or intr.endswith(".v3i32"):
                        mop_f, rc_f, fl_f = "LD_VAR_FLAT_IMM_W_v3f32", "gp96regs", 52255746
                    else:
                        mop_f, rc_f, fl_f = "LD_VAR_FLAT_IMM_W_v4f32", "gp128regs", 52256770
                    v_out = self.mf.new_vreg(rc_f)
                    self._emit(
                        mbb,
                        mop_f,
                        [_vreg_op(v_out, rc_f, is_def=True)],
                        [_imm_op(int(a1)), _imm_op(0), _imm_op(11), _imm_op(0), _imm_op(fl_f)],
                    )
                    return v_out

            if intr in ("llvm.bifrost.ld.var.sys.f32", "llvm.bifrost.ld.var.sys.center.f32"):
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                a0_i = int(a0)
                v_out = self.mf.new_vreg("gpregs")
                if len(args) >= 2:
                    _, a1 = _strip_type_prefix(args[1])
                    c_v = self._lower_val(mbb, a1)
                    sp_flags = 39600998943748 if (a0_i & 0x10000) else 77368232963
                    self._emit(
                        mbb,
                        "LD_VAR_SPECIAL_W_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(c_v, "gpregs"), _imm_op(0), _imm_op(sp_flags)],
                    )
                else:
                    self._emit(
                        mbb,
                        "LD_VAR_SPECIAL_W_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_imm_op(0), _imm_op(0), _imm_op(8814673366020)],
                    )
                return v_out

            if intr == "llvm.bifrost.get.internal.blend.descriptor":
                args = _split_top_level_commas(inst.args_str)
                _, idx_s = _strip_type_prefix(args[0])
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb,
                    "PSEUDO_MOV_i64",
                    [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_phys_op(f"$blenddescriptor{int(idx_s)}")],
                )
                return v_out

            if intr == "llvm.bifrost.atest.f16":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                v_imm = self.mf.new_vreg("gp16regs")
                self._emit(
                    mbb,
                    "MOV_IMM_HX_v2i16",
                    [_vreg_op(v_imm, "gp16regs", is_def=True)],
                    [_imm_op(_half_to_u16(a0)), _imm_op(0), _imm_op(0)],
                )
                cov_v = self._lower_val(mbb, a1)
                v_out = self.mf.new_vreg("gp16loregs")
                self._emit(
                    mbb,
                    "PSEUDO_ATEST_XHX",
                    [_vreg_op(v_out, "gp16loregs", is_def=True)],
                    [_vreg_op(v_imm, "gp16regs"), _imm_op(0), _vreg_op(cov_v, "gp16loregs"), _imm_op(0), _imm_op(0)],
                    mem="(store (s8) into Dependency)",
                )
                return v_out

            if intr == "llvm.bifrost.wmask":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                wmask_imm = 328705 if int(a1) == 3 else int(a1)
                self._emit(
                    mbb,
                    "WMASK",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(wmask_imm)],
                )
                return v_out

            if intr == "llvm.bitreverse.i32":
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "BITREV_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)])
                return v_out

            if intr == "llvm.ctpop.i32":
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "POPCOUNT_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)])
                return v_out

            if intr == "llvm.ctlz.i32":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "CLZ_u32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)])
                return v_out

            if intr == "llvm.fabs.f32":
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "FABS_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)], flags=_mir_flags(inst.flags))
                return v_out

            if intr in ("llvm.maxnum.f32", "llvm.maximum.f32", "llvm.minnum.f32", "llvm.minimum.f32"):
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                # Pattern: minnum(maxnum(%x, -1.0|0.0), C)
                if intr == "llvm.minnum.f32" and a0.startswith("%") and not a1.startswith("%"):
                    inner = self.fn.inst_by_lhs.get(a0)
                    if inner and inner.opcode == "call" and inner.intrinsic == "llvm.maxnum.f32":
                        iargs = _split_top_level_commas(inner.args_str)
                        _, ia0 = _strip_type_prefix(iargs[0])
                        _, ia1 = _strip_type_prefix(iargs[1])
                        if a1 in ("1.000000e+00", "1.0"):
                            if ia0.startswith("%") and ia1 in ("-1.000000e+00", "-1.0"):
                                xv = self._lower_val(mbb, ia0)
                                v_out = self.mf.new_vreg("gpregs")
                                self._emit(mbb, "PSEUDO_FCLAMP_m1_1_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(xv, "gpregs")], flags=_mir_flags(inst.flags))
                                return v_out
                            if ia0.startswith("%") and ia1 in ("0.000000e+00", "0.0"):
                                xv = self._lower_val(mbb, ia0)
                                v_out = self.mf.new_vreg("gpregs")
                                self._emit(mbb, "PSEUDO_FCLAMP_0_1_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(xv, "gpregs")], flags=_mir_flags(inst.flags))
                                return v_out
                            if ia0.startswith("%") and not ia1.startswith("%"):
                                try:
                                    lo_c = float(ia1)
                                except ValueError:
                                    lo_c = -2.0
                                if lo_c > -1.0:
                                    inner_v = self._lower_val(mbb, a0)
                                    v_out = self.mf.new_vreg("gpregs")
                                    self._emit(mbb, "PSEUDO_FCLAMP_m1_1_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(inner_v, "gpregs")], flags=_mir_flags(inst.flags))
                                    return v_out
                        elif ia0.startswith("%") and ia1 in ("0.000000e+00", "0.0"):
                            try:
                                c_val = float(a1)
                            except ValueError:
                                c_val = -1.0
                            if c_val > 0.0:
                                # Commute minnum(maxnum(x, 0.0), C) -> PSEUDO_FCLAMP_0_inf_f32(FMIN_f32(x, C, 232449))
                                # Using NaN-propagating FMIN (232449) preserves NaN -> 0.0 semantics of outer clamp.
                                xv = self._lower_val(mbb, ia0)
                                cv = self._emit_mov_imm32(mbb, _float_to_u32(a1), is_fp=True)
                                v_min = self.mf.new_vreg("gpregs")
                                self._emit(mbb, "FMIN_f32", [_vreg_op(v_min, "gpregs", is_def=True)], [_vreg_op(xv, "gpregs"), _imm_op(0), _vreg_op(cv, "gpregs"), _imm_op(0), _imm_op(232449)], flags=_mir_flags(inst.flags))
                                v_out = self.mf.new_vreg("gpregs")
                                self._emit(mbb, "PSEUDO_FCLAMP_0_inf_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_min, "gpregs")], flags=_mir_flags(inst.flags))
                                return v_out
                if intr == "llvm.maxnum.f32" and a0.startswith("%") and a1 in ("0.000000e+00", "0.0"):
                    xv = self._lower_val(mbb, a0)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "PSEUDO_FCLAMP_0_inf_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(xv, "gpregs")], flags=_mir_flags(inst.flags))
                    return v_out
                if a0.startswith("%") and a1.startswith("%"):
                    v1 = self._lower_val(mbb, a1)
                    v0 = self._lower_val(mbb, a0)
                else:
                    v0 = self._lower_val(mbb, a0) if a0.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a0), is_fp=True)
                    v1 = self._lower_val(mbb, a1) if a1.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a1), is_fp=True)
                mop = "FMAX_f32" if "max" in intr else "FMIN_f32"
                mode_imm = 232449 if intr in ("llvm.maximum.f32", "llvm.minimum.f32") else 0
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, mop, [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v0, "gpregs"), _imm_op(0), _vreg_op(v1, "gpregs"), _imm_op(0), _imm_op(mode_imm)], flags=_mir_flags(inst.flags))
                return v_out

            if intr == "llvm.bifrost.ld.attr.v4f32":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                _, a2 = _strip_type_prefix(args[2])
                _, a3 = _strip_type_prefix(args[3])
                v1 = self._lower_val(mbb, a1)
                v0 = self._lower_val(mbb, a0)
                demanded_w = self._demanded_vector_width(inst.lhs)
                _ATTR_W_MAP = {
                    1: ("LD_ATTR_IMM_CO_f32", "gpregs", 101377),
                    2: ("LD_ATTR_IMM_CO_v2f32", "gp64regs", 176262146),
                    3: ("LD_ATTR_IMM_CO_v3f32", "gp96regs", 179932162),
                    4: ("LD_ATTR_IMM_CO_v4f32", "gp128regs", 180456450),
                }
                attr_op, attr_rc, attr_mod = _ATTR_W_MAP.get(demanded_w or 4, _ATTR_W_MAP[4])
                v_out = self.mf.new_vreg(attr_rc)
                self._emit(
                    mbb,
                    attr_op,
                    [_vreg_op(v_out, attr_rc, is_def=True)],
                    [_vreg_op(v0, "gpregs"), _imm_op(0), _vreg_op(v1, "gpregs"), _imm_op(0), _imm_op(int(a2)), _imm_op(0), _imm_op(int(a3)), _imm_op(0), _imm_op(attr_mod)],
                    mem=f"(invariant load (s8) from Dependency{self._extract_mem_alias_md(inst.raw_rhs)})",
                )
                return v_out

            if intr.startswith("llvm.bifrost.lea.attr."):
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                _, a2 = _strip_type_prefix(args[2])
                _, a3 = _strip_type_prefix(args[3])
                v0 = self._lower_val(mbb, a0)
                v1 = self._lower_val(mbb, a1) if a1.startswith("%") else self._emit_mov_imm32(mbb, int(a1))
                attr_idx = int(a2)
                attr_table = int(a3)
                v_out = self.mf.new_vreg("gp96regs")
                if attr_idx >= 16:
                    v_desc = self._emit_mov_imm32(mbb, (attr_table << 24) | attr_idx)
                    self._emit(
                        mbb,
                        "LEA_ATTR",
                        [_vreg_op(v_out, "gp96regs", is_def=True)],
                        [_vreg_op(v0, "gpregs"), _imm_op(0), _vreg_op(v1, "gpregs"), _imm_op(0), _vreg_op(v_desc, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                else:
                    self._emit(
                        mbb,
                        "LEA_ATTR_IMM",
                        [_vreg_op(v_out, "gp96regs", is_def=True)],
                        [_vreg_op(v0, "gpregs"), _imm_op(0), _vreg_op(v1, "gpregs"), _imm_op(0), _imm_op(attr_idx), _imm_op(0), _imm_op(attr_table), _imm_op(0), _imm_op(0)],
                    )
                return v_out

            if intr == "llvm.bifrost.allocate.fau.f32":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                _, a2 = _strip_type_prefix(args[2])
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "ALLOCATE_FAU_i32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_imm_op(int(a0)), _imm_op(int(a1)), _imm_op(int(a2))],
                )
                return v_out

            if intr == "llvm.fma.f32":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                _, a2 = _strip_type_prefix(args[2])
                # DAGCombiner::visitFMA: fma(a, fsub(C, x), fneg(c)) -> fneg(fma(a, fadd(x, -C), c))
                # (and symmetric fma(fsub(C, x), b, fneg(c)) -> fneg(fma(fadd(x, -C), b, c)))
                a2_i = self.fn.inst_by_lhs.get(a2) if (a2.startswith("%") and self.val_bb.get(a2, self.cur_bb_idx) == self.cur_bb_idx) else None
                # DAGCombiner::visitFMA (0x25eed80) -> TLI.getNegatedExpression(N) (0x26bc640)
                # requires hasNUsesOfValue(1) on the FMA node itself before hoisting FNEG.
                if (
                    self.use_counts.get(inst.lhs, 0) == 1
                    and inst.lhs not in self.exported_vregs
                    and a2_i and a2_i.opcode == "fneg"
                    and a2 not in self.val_vreg
                    and self.use_counts.get(a2, 0) == 1
                ):
                    m_cneg = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", a2_i.raw_rhs)
                    if m_cneg:
                        c_inner = m_cneg.group(1)
                        for sub_cand, other_cand, sub_is_a0 in ((a0, a1, True), (a1, a0, False)):
                            sub_i = self.fn.inst_by_lhs.get(sub_cand) if (sub_cand.startswith("%") and self.val_bb.get(sub_cand, self.cur_bb_idx) == self.cur_bb_idx) else None
                            if (
                                sub_i and sub_i.opcode == "fsub"
                                and sub_cand not in self.val_vreg
                                and self.use_counts.get(sub_cand, 0) == 1
                            ):
                                m_fsub = re.match(r"^fsub\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(%\d+)$", sub_i.raw_rhs)
                                if m_fsub and not m_fsub.group(1).strip().startswith("%"):
                                    c_u32 = (_float_to_u32(m_fsub.group(1).strip()) & 0xFFFFFFFF) ^ 0x80000000
                                    c_bits = c_u32 - 0x100000000 if c_u32 >= 0x80000000 else c_u32
                                    x_ll = m_fsub.group(2).strip()
                                    v_other = self._lower_val(mbb, other_cand) if other_cand.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(other_cand), is_fp=True)
                                    v_c = self._lower_val(mbb, c_inner)
                                    v_x = self._lower_val(mbb, x_ll)
                                    v_negc = self._emit_mov_imm32(mbb, c_bits, is_fp=True)
                                    v_add = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb,
                                        "FADD_f32",
                                        [_vreg_op(v_add, "gpregs", is_def=True)],
                                        [_vreg_op(v_x, "gpregs"), _imm_op(0), _vreg_op(v_negc, "gpregs"), _imm_op(0), _imm_op(0)],
                                        flags=_mir_flags(sub_i.flags),
                                    )
                                    v_fma = self.mf.new_vreg("gpregs")
                                    op0, op1 = (v_add, v_other) if sub_is_a0 else (v_other, v_add)
                                    self._emit(
                                        mbb,
                                        "FMA_f32",
                                        [_vreg_op(v_fma, "gpregs", is_def=True)],
                                        [_vreg_op(op0, "gpregs"), _imm_op(0), _vreg_op(op1, "gpregs"), _imm_op(0), _vreg_op(v_c, "gpregs"), _imm_op(0), _imm_op(0)],
                                        flags=_mir_flags(inst.flags),
                                    )
                                    v_out = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb,
                                        "FNEG_f32",
                                        [_vreg_op(v_out, "gpregs", is_def=True)],
                                        [_vreg_op(v_fma, "gpregs"), _imm_op(0), _imm_op(0)],
                                    )
                                    return v_out
                # DAGCombiner::visitFMA double-negation: fma(A, B, C) -> fma(-A, -B, C)
                # when A = single-use fma(x, neg_const, const) and B = single-use fmul(y, fneg(z))
                a0_i = self.fn.inst_by_lhs.get(a0) if (a0.startswith("%") and self.val_bb.get(a0, self.cur_bb_idx) == self.cur_bb_idx) else None
                a1_i = self.fn.inst_by_lhs.get(a1) if (a1.startswith("%") and self.val_bb.get(a1, self.cur_bb_idx) == self.cur_bb_idx) else None
                if (
                    a0_i and a0_i.opcode == "call" and a0_i.intrinsic == "llvm.fma.f32"
                    and self.use_counts.get(a0, 0) == 1
                    and a1_i and a1_i.opcode == "fmul"
                ):
                    ia = _split_top_level_commas(a0_i.args_str)
                    _, ix = _strip_type_prefix(ia[0])
                    _, ic1 = _strip_type_prefix(ia[1])
                    _, ic2 = _strip_type_prefix(ia[2])
                    mi_fm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", a1_i.raw_rhs)
                    if mi_fm and ix.startswith("%") and not ic1.startswith("%") and not ic2.startswith("%"):
                        u1 = _float_to_u32(ic1)
                        u2 = _float_to_u32(ic2)
                        def _to_s32(x: int) -> int:
                            x &= 0xFFFFFFFF
                            return x - 0x100000000 if x >= 0x80000000 else x
                        fa_s, fb_s = mi_fm.group(1).strip(), mi_fm.group(2).strip()
                        fb_i = self.fn.inst_by_lhs.get(fb_s) if (fb_s.startswith("%") and self.val_bb.get(fb_s, self.cur_bb_idx) == self.cur_bb_idx) else None
                        neg_b = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", fb_i.raw_rhs) if (fb_i and fb_i.opcode == "fneg") else None
                        if (u1 & 0x80000000) and neg_b:
                            v2 = self._lower_val(mbb, a2) if a2.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a2), is_fp=True)
                            vx = self._lower_val(mbb, ix)
                            vc2 = self._emit_mov_imm32(mbb, _to_s32(u2 ^ 0x80000000), is_fp=True)
                            vc1 = self._emit_mov_imm32(mbb, _to_s32(u1 ^ 0x80000000), is_fp=True)
                            v_neg_a0 = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FMA_f32",
                                [_vreg_op(v_neg_a0, "gpregs", is_def=True)],
                                [_vreg_op(vx, "gpregs"), _imm_op(0), _vreg_op(vc1, "gpregs"), _imm_op(0), _vreg_op(vc2, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(a0_i.flags),
                            )
                            vy = self._lower_val(mbb, fa_s) if fa_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fa_s), is_fp=True)
                            vz = self._lower_val(mbb, neg_b.group(1))
                            v_neg_a1 = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FMUL_f32",
                                [_vreg_op(v_neg_a1, "gpregs", is_def=True)],
                                [_vreg_op(vy, "gpregs"), _imm_op(0), _vreg_op(vz, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(a1_i.flags),
                            )
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FMA_f32",
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(v_neg_a0, "gpregs"), _imm_op(0), _vreg_op(v_neg_a1, "gpregs"), _imm_op(0), _vreg_op(v2, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(inst.flags),
                            )
                            return v_out
                if (
                    a0_i and a0_i.opcode == "call" and a0_i.intrinsic == "llvm.fma.f32"
                    and self.use_counts.get(a0, 0) == 1
                    and a1_i and a1_i.opcode == "fneg"
                    and self.val_bb.get(a1, -1) == self.cur_bb_idx
                ):
                    ia = _split_top_level_commas(a0_i.args_str)
                    _, ix = _strip_type_prefix(ia[0])
                    _, ic1 = _strip_type_prefix(ia[1])
                    _, ic2 = _strip_type_prefix(ia[2])
                    neg_a1 = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", a1_i.raw_rhs)
                    if neg_a1 and ix.startswith("%") and not ic1.startswith("%") and not ic2.startswith("%"):
                        u1 = _float_to_u32(ic1)
                        u2 = _float_to_u32(ic2)
                        # TargetLowering::getNegatedExpression (0x26bc640 lines 301-307):
                        # Only negate ConstantFP(c) when c has one use OR -c already exists in this BB.
                        cur_bb = self.fn.blocks[self.cur_bb_idx]
                        def _const_fp_negatable(c_str: str) -> bool:
                            neg_u = (_float_to_u32(c_str) ^ 0x80000000) & 0xFFFFFFFF
                            neg_i32 = neg_u - 0x100000000 if neg_u >= 0x80000000 else neg_u
                            if ('fp', neg_u) in self.imm32_vreg or ('fp', neg_i32) in self.imm32_vreg or neg_u in self.imm32_vreg or neg_i32 in self.imm32_vreg:
                                return True
                            neg_s = c_str[1:] if c_str.startswith("-") else ("-" + c_str)
                            if any(neg_s in bi.raw_rhs for bi in cur_bb.insts):
                                return True
                            # fsub ..., c_str lowers to fadd ..., -c_str in SelectionDAG, creating ConstantFP(-c)
                            if any(bi.opcode == "fsub" and c_str in bi.raw_rhs for bi in cur_bb.insts):
                                return True
                            return sum(bi.raw_rhs.count(c_str) for bi in cur_bb.insts) <= 1
                        if not (_const_fp_negatable(ic1) and _const_fp_negatable(ic2)):
                            neg_a1 = None
                    if neg_a1 and ix.startswith("%") and not ic1.startswith("%") and not ic2.startswith("%"):
                        def _to_s32_f(x: int) -> int:
                            x &= 0xFFFFFFFF
                            return x - 0x100000000 if x >= 0x80000000 else x
                        v2 = self._lower_val(mbb, a2) if a2.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a2), is_fp=True)
                        vx = self._lower_val(mbb, ix)
                        vc1 = self._emit_mov_imm32(mbb, _to_s32_f(u1 ^ 0x80000000), is_fp=True)
                        vc2 = vc1 if u1 == u2 else self._emit_mov_imm32(mbb, _to_s32_f(u2 ^ 0x80000000), is_fp=True)
                        v_neg_a0 = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FMA_f32",
                            [_vreg_op(v_neg_a0, "gpregs", is_def=True)],
                            [_vreg_op(vx, "gpregs"), _imm_op(0), _vreg_op(vc1, "gpregs"), _imm_op(0), _vreg_op(vc2, "gpregs"), _imm_op(0), _imm_op(0)],
                            flags=_mir_flags(a0_i.flags),
                        )
                        vz = self._lower_val(mbb, neg_a1.group(1))
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FMA_f32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(v_neg_a0, "gpregs"), _imm_op(0), _vreg_op(vz, "gpregs"), _imm_op(0), _vreg_op(v2, "gpregs"), _imm_op(0), _imm_op(0)],
                            flags=_mir_flags(inst.flags),
                        )
                        return v_out
                if (
                    a0_i and a0_i.opcode == "call" and a0_i.intrinsic == "llvm.fma.f32"
                    and self.use_counts.get(a0, 0) == 1
                    and a0 not in self.val_vreg
                    and not a1.startswith("%")
                    and not a1.startswith("__u32_fp__:")
                ):
                    ia = _split_top_level_commas(a0_i.args_str)
                    _, ix = _strip_type_prefix(ia[0])
                    _, ic1 = _strip_type_prefix(ia[1])
                    _, ic2 = _strip_type_prefix(ia[2])
                    ic2_i = self.fn.inst_by_lhs.get(ic2) if (ic2.startswith("%") and self.val_bb.get(ic2, self.cur_bb_idx) == self.cur_bb_idx) else None
                    if (
                        ix.startswith("%")
                        and not ic1.startswith("%")
                        and ic2_i and ic2_i.opcode == "fneg"
                        and ic2 not in self.val_vreg
                        and self.use_counts.get(ic2, 0) == 1
                    ):
                        m_ic2neg = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", ic2_i.raw_rhs)
                        u_c1 = _float_to_u32(ic1)
                        u_a1 = _float_to_u32(a1)
                        if m_ic2neg and (u_c1 & 0x80000000) and not (u_a1 & 0x80000000):
                            def _to_s32_g(x: int) -> int:
                                x &= 0xFFFFFFFF
                                return x - 0x100000000 if x >= 0x80000000 else x
                            vx = self._lower_val(mbb, ix)
                            vc1_pos = self._emit_mov_imm32(mbb, _to_s32_g(u_c1 ^ 0x80000000), is_fp=True)
                            vy = self._lower_val(mbb, m_ic2neg.group(1))
                            v_neg_a0 = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FMA_f32",
                                [_vreg_op(v_neg_a0, "gpregs", is_def=True)],
                                [_vreg_op(vx, "gpregs"), _imm_op(0), _vreg_op(vc1_pos, "gpregs"), _imm_op(0), _vreg_op(vy, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(a0_i.flags),
                            )
                            va1_neg = self._emit_mov_imm32(mbb, _to_s32_g(u_a1 ^ 0x80000000), is_fp=True)
                            v2 = self._lower_val(mbb, a2) if a2.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a2), is_fp=True)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FMA_f32",
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(v_neg_a0, "gpregs"), _imm_op(0), _vreg_op(va1_neg, "gpregs"), _imm_op(0), _vreg_op(v2, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(inst.flags),
                            )
                            return v_out
                # DAGCombiner::visitFMA (0x25eed80): fold single-use same-BB fneg into ConstantFP mul operand
                def _neg_fp_literal(lit: str) -> str:
                    u = (_float_to_u32(lit) ^ 0x80000000) & 0xFFFFFFFF
                    return f"__u32_fp__:{u}"
                neg_a0_expr = False
                neg_a1_expr = False
                if (
                    a0.startswith("%") and not a1.startswith("%")
                    and self.use_counts.get(a0, 0) == 1
                    and self._can_cheaply_negate_f32(a0)
                ):
                    if a0_i and a0_i.opcode == "fneg":
                        if a0 not in self.val_vreg and a0 not in self.exported_vregs:
                            mn0 = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", a0_i.raw_rhs)
                            if mn0:
                                a0 = mn0.group(1)
                                a1 = _neg_fp_literal(a1)
                    elif sum(bi.raw_rhs.count(a1) for bi in self.fn.blocks[self.cur_bb_idx].insts) <= 1:
                        neg_a0_expr = True
                        a1 = _neg_fp_literal(a1)
                elif (
                    a1.startswith("%") and not a0.startswith("%")
                    and self.use_counts.get(a1, 0) == 1
                    and self._can_cheaply_negate_f32(a1)
                ):
                    if a1_i and a1_i.opcode == "fneg":
                        if a1 not in self.val_vreg and a1 not in self.exported_vregs:
                            mn1 = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", a1_i.raw_rhs)
                            if mn1:
                                a1 = mn1.group(1)
                                a0 = _neg_fp_literal(a0)
                    elif sum(bi.raw_rhs.count(a0) for bi in self.fn.blocks[self.cur_bb_idx].insts) <= 1:
                        neg_a1_expr = True
                        a0 = _neg_fp_literal(a0)
                def _emit_fp_arg(arg_s: str) -> int:
                    if arg_s.startswith("__u32_fp__:"):
                        u = int(arg_s.split(":", 1)[1])
                        iv = u - 0x100000000 if u >= 0x80000000 else u
                        return self._emit_mov_imm32(mbb, iv, is_fp=True)
                    if arg_s.startswith("%"):
                        return self._lower_val(mbb, arg_s)
                    return self._emit_mov_imm32(mbb, _float_to_u32(arg_s), is_fp=True)
                a2_i = self.fn.inst_by_lhs.get(a2)
                if neg_a0_expr:
                    v0 = self._lower_negated_f32(mbb, a0)
                    v2 = _emit_fp_arg(a2)
                    v1 = _emit_fp_arg(a1)
                elif neg_a1_expr:
                    v1 = self._lower_negated_f32(mbb, a1)
                    v2 = _emit_fp_arg(a2)
                    v0 = _emit_fp_arg(a0)
                elif a2_i and a2_i.opcode == "call" and a2_i.intrinsic == "llvm.bifrost.allocate.fau.f32":
                    v0 = self._lower_val(mbb, a0) if a0.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a0), is_fp=True)
                    v2 = self._lower_val(mbb, a2)
                    v1 = self._lower_val(mbb, a1) if a1.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a1), is_fp=True)
                elif a0.startswith("%") and not a1.startswith("%") and not a2.startswith("%"):
                    v0 = _emit_fp_arg(a0)
                    v2 = _emit_fp_arg(a2)
                    v1 = _emit_fp_arg(a1)
                else:
                    v2 = _emit_fp_arg(a2)
                    v1 = _emit_fp_arg(a1)
                    v0 = _emit_fp_arg(a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "FMA_f32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(v0, "gpregs"), _imm_op(0), _vreg_op(v1, "gpregs"), _imm_op(0), _vreg_op(v2, "gpregs"), _imm_op(0), _imm_op(0)],
                    flags=_mir_flags(inst.flags),
                )
                return v_out

            if intr == "llvm.bifrost.recip.fast.f32":
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "PSEUDO_FRECIP_FAST_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)], flags=_mir_flags(inst.flags))
                return v_out

            if intr in ("llvm.bifrost.delta.x.coarse.f32", "llvm.bifrost.delta.y.coarse.f32"):
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                hi_lane = 1 if intr.endswith(".x.coarse.f32") else 2
                v_hi_lane = self._emit_mov_imm32(mbb, hi_lane)
                v_hi = self.mf.new_vreg("gpregs")
                self._emit(mbb, "CLPER_NO_SE", [_vreg_op(v_hi, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _vreg_op(v_hi_lane, "gpregs"), _imm_op(0), _imm_op(330753)])
                v_lo_lane = self._emit_mov_imm32(mbb, 0)
                v_lo = self.mf.new_vreg("gpregs")
                self._emit(mbb, "CLPER_NO_SE", [_vreg_op(v_lo, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _vreg_op(v_lo_lane, "gpregs"), _imm_op(0), _imm_op(330753)])
                v_neg = self.mf.new_vreg("gpregs")
                self._emit(mbb, "FNEG_f32", [_vreg_op(v_neg, "gpregs", is_def=True)], [_vreg_op(v_lo, "gpregs"), _imm_op(0), _imm_op(0)])
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "FADD_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_hi, "gpregs"), _imm_op(0), _vreg_op(v_neg, "gpregs"), _imm_op(0), _imm_op(0)])
                return v_out

            _UNARY_FP_INTRS = {
                "llvm.bifrost.rsqrt.fast.f32": ("PSEUDO_FRSQRT_FAST_f32", 0),
                "llvm.bifrost.sqrt.fast.f32": ("PSEUDO_FSQRT_FAST_f32", 0),
                "llvm.fabs.f32": ("FABS_f32", 0),
                "llvm.bifrost.exp2.fast.f32": ("PSEUDO_FEXP2_FAST", 0),
                "llvm.bifrost.log2.fast.f32": ("PSEUDO_FLOG2_FAST", 0),
                "llvm.bifrost.sin.gles.f32": ("PSEUDO_FSIN_GLES", 0),
                "llvm.bifrost.cos.gles.f32": ("PSEUDO_FCOS_GLES", 0),
                "llvm.floor.f32": ("FROUND_f32", 287745),
                "llvm.ceil.f32": ("FROUND_f32", 290817),
                "llvm.trunc.f32": ("FROUND_f32", 291841),
                "llvm.roundeven.f32": ("FROUND_f32", 286721),
            }
            if intr in _UNARY_FP_INTRS:
                mop, mode_imm = _UNARY_FP_INTRS[intr]
                _, a0 = _strip_type_prefix(inst.args_str)
                if intr == "llvm.bifrost.sqrt.fast.f32":
                    sv = self._lower_val(mbb, a0)
                    is_clamped_0_1 = any(
                        mi.opcode == "PSEUDO_FCLAMP_0_1_f32" and mi.defs and mi.defs[0].vreg == sv
                        for mi in mbb.instrs
                    )
                    if is_clamped_0_1:
                        fl = _mir_flags(inst.flags)
                        v_rsq = self.mf.new_vreg("gpregs")
                        self._emit(mbb, "PSEUDO_FRSQRT_FAST_f32", [_vreg_op(v_rsq, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)], flags=fl)
                        v_mul = self.mf.new_vreg("gpregs")
                        self._emit(mbb, "FMUL_f32", [_vreg_op(v_mul, "gpregs", is_def=True)], [_vreg_op(v_rsq, "gpregs"), _imm_op(0), _vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)], flags=fl)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(mbb, "PSEUDO_FCLAMP_0_inf_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_mul, "gpregs")])
                        return v_out
                if intr in ("llvm.bifrost.sin.gles.f32", "llvm.bifrost.cos.gles.f32") and a0 in self._bb_sincos_pairs:
                    v_sc = self._bb_sincos_cache.get(a0)
                    if v_sc is None:
                        sv = self._lower_val(mbb, a0)
                        v_sc = self.mf.new_vreg("gp64regs")
                        self._emit(
                            mbb,
                            "PSEUDO_FSINCOS_GLES",
                            [_vreg_op(v_sc, "gp64regs", is_def=True)],
                            [_vreg_op(sv, "gpregs")],
                            flags=_mir_flags(inst.flags),
                        )
                        self._bb_sincos_cache[a0] = v_sc
                    sub = "subreg_0" if intr == "llvm.bifrost.sin.gles.f32" else "subreg_1"
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "COPY",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(v_sc, "gp64regs", subreg=sub)],
                    )
                    return v_out
                if intr == "llvm.bifrost.exp2.fast.f32" and a0.startswith("%") and self.val_bb.get(a0, self.cur_bb_idx) == self.cur_bb_idx:
                    a0_inst = self.fn.inst_by_lhs.get(a0)
                    if a0_inst and a0_inst.opcode == "fmul":
                        mm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", a0_inst.raw_rhs)
                        if mm:
                            ma_s, mb_s = mm.group(1).strip(), mm.group(2).strip()
                            ma_v = self._lower_val(mbb, ma_s) if ma_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(ma_s), is_fp=True)
                            mb_v = self._lower_val(mbb, mb_s) if mb_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(mb_s), is_fp=True)
                            key = (ma_v, mb_v)
                            cached = self._bb_fexp2_mul_cache.get(key)
                            if cached is not None:
                                return cached
                            exp_v_cand: Optional[int] = None
                            if inst.lhs and inst.lhs in self.exported_vregs and self.mf.vreg_classes.get(self.exported_vregs[inst.lhs]) == "gpregs":
                                exp_v_cand = self.exported_vregs[inst.lhs]
                            else:
                                cur_ll_bb = self.fn.blocks[self.cur_bb_idx] if self.cur_bb_idx < len(self.fn.blocks) else None
                                if cur_ll_bb is not None:
                                    for sib in cur_ll_bb.insts:
                                        if (
                                            sib.lhs and sib.lhs in self.exported_vregs
                                            and sib.opcode == "call" and sib.intrinsic == "llvm.bifrost.exp2.fast.f32"
                                            and self.mf.vreg_classes.get(self.exported_vregs[sib.lhs]) == "gpregs"
                                        ):
                                            _, sa0 = _strip_type_prefix(sib.args_str)
                                            sa0_i = self.fn.inst_by_lhs.get(sa0) if sa0.startswith("%") else None
                                            if sa0_i and sa0_i.opcode == "fmul":
                                                smm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", sa0_i.raw_rhs)
                                                if smm and smm.group(1).strip() == ma_s and smm.group(2).strip() == mb_s:
                                                    exp_v_cand = self.exported_vregs[sib.lhs]
                                                    break
                            v_out = exp_v_cand if exp_v_cand is not None else self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "PSEUDO_FEXP2_MUL_FAST",
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(ma_v, "gpregs"), _imm_op(0), _vreg_op(mb_v, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(inst.flags),
                            )
                            self._bb_fexp2_mul_cache[key] = v_out
                            return v_out
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, mop, [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(mode_imm)], flags=_mir_flags(inst.flags))
                return v_out

            _FP_TO_INT_INTRS = {
                "llvm.bifrost.fptosi.tz.i32.f32": ("F32_TO_S32", "gpregs", 291841),
                "llvm.bifrost.fptoui.tz.i32.f32": ("F32_TO_U32", "gpregs", 291841),
                "llvm.bifrost.fptosi.tz.i32.f16": ("F16_TO_S32_XH", "gp16regs", 291841),
                "llvm.bifrost.fptoui.tz.i32.f16": ("F16_TO_U32_XH", "gp16regs", 291841),
                "llvm.bifrost.fptosi.te.i32.f32": ("F32_TO_S32", "gpregs", 0),
                "llvm.bifrost.fptoui.te.i32.f32": ("F32_TO_U32", "gpregs", 0),
                "llvm.bifrost.fptoui.down.i32.f32": ("F32_TO_U32", "gpregs", 287745),
                "llvm.bifrost.fptosi.down.i32.f32": ("F32_TO_S32", "gpregs", 287745),
                "llvm.bifrost.fptoui.up.i32.f32": ("F32_TO_U32", "gpregs", 290817),
                "llvm.bifrost.fptosi.up.i32.f32": ("F32_TO_S32", "gpregs", 290817),
                "llvm.bifrost.sitofp.te.f32.i32": ("S32_TO_F32", "gpregs", 0),
                "llvm.bifrost.uitofp.te.f32.i32": ("U32_TO_F32", "gpregs", 0),
                "llvm.bifrost.sitofp.te.v2f16.v2i8": ("V2S8_TO_V2F16_XH", "gp16regs", 0),
                "llvm.bifrost.uitofp.te.v2f16.v2i8": ("V2U8_TO_V2F16_XH", "gp16regs", 0),
            }
            if intr == "llvm.bifrost.get.workgroup.id":
                _, d_s = _strip_type_prefix(inst.args_str)
                wg_phys = {0: "$r57", 1: "$r58", 2: "$r59"}.get(int(d_s), "$r57")
                return self._ensure_livein(wg_phys, "gpregs")

            if intr.startswith("llvm.bifrost.do.not.pilot."):
                _, a0 = _strip_type_prefix(inst.args_str)
                return self._lower_val(mbb, a0)

            if intr == "llvm.abs.i32":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "IABS_s32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)])
                return v_out

            if intr == "llvm.abs.i1":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                v_lo = self._emit_halfreg0_copy(mbb, a0)
                v_abs = self.mf.new_vreg("gp16regs")
                self._emit(mbb, "IABS_HH_v4s8", [_vreg_op(v_abs, "gp16regs", is_def=True)], [_vreg_op(v_lo, "gp16regs"), _imm_op(0), _imm_op(0)])
                v_out = self.mf.new_vreg("gpregs")
                v_imp0 = self.mf.new_vreg("gp16regs")
                v_imp1 = self.mf.new_vreg("gp16regs")
                mi_imp0 = self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_imp0, "gp16regs", is_def=True)], [])
                self._implicit_def_vt[id(mi_imp0)] = "v4i8"
                mi_imp1 = self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v_imp1, "gp16regs", is_def=True)], [])
                self._implicit_def_vt[id(mi_imp1)] = "v4i8"
                self._emit(
                    mbb,
                    "REG_SEQUENCE",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(v_abs, "gp16regs"), _subreg_op("halfreg_0"), _vreg_op(v_imp0, "gp16regs"), _subreg_op("halfreg_1")],
                )
                return v_out

            if intr == "llvm.bifrost.cubemap":
                args = _split_top_level_commas(inst.args_str)
                _, a0 = _strip_type_prefix(args[0])
                _, a1 = _strip_type_prefix(args[1])
                _, a2 = _strip_type_prefix(args[2])
                v0 = self._lower_val(mbb, a0)
                v1 = self._lower_val(mbb, a1)
                v2 = self._lower_val(mbb, a2)
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(mbb, "PSEUDO_CUBEMAP", [_vreg_op(v_out, "gp64regs", is_def=True)], [_vreg_op(v0, "gpregs"), _vreg_op(v1, "gpregs"), _vreg_op(v2, "gpregs")])
                return v_out

            if intr == "llvm.bifrost.isnan.i1.f32":
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "FCMP_f32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(sv, "gpregs"), _imm_op(0), _vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(117151746)],
                )
                return v_out
            if intr in _FP_TO_INT_INTRS:
                mop, src_rc, mode_imm = _FP_TO_INT_INTRS[intr]
                _, a0 = _strip_type_prefix(inst.args_str)
                sv = self._lower_val(mbb, a0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, mop, [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, src_rc), _imm_op(0), _imm_op(mode_imm)])
                return v_out

            if intr.startswith("llvm.bifrost.texture."):
                args = _split_top_level_commas(inst.args_str)
                if len(args) >= 5:
                    _, u_s = _strip_type_prefix(args[0])
                    _, v_s = _strip_type_prefix(args[1])
                    _, fl_s = _strip_type_prefix(args[2])
                    _, tbl_s = _strip_type_prefix(args[3])
                    _, idx_s = _strip_type_prefix(args[4])
                    fl_val = int(fl_s)
                    tbl_val, idx_val = int(tbl_s), int(idx_s)
                    zero_lod_folded = False
                    zero_lod_folded_3d = False
                    const_lod_desc_hi: Optional[int] = None
                    if len(args) == 6 and fl_val in (71852288, 75133184, 68706560):
                        _, r_chk = _strip_type_prefix(args[5])
                        if r_chk in ("0.000000e+00", "0.0", "0"):
                            zero_lod_folded = True
                    elif len(args) == 6 and fl_val == 75034880:
                        _, off_chk = _strip_type_prefix(args[5])
                        if not off_chk.startswith("%"):
                            try:
                                off_i = int(off_chk)
                                dx = ((off_i & 0xFF) ^ 0x80) - 0x80
                                dy = (((off_i >> 8) & 0xFF) ^ 0x80) - 0x80
                                dz = (((off_i >> 16) & 0xFF) ^ 0x80) - 0x80
                                if -8 <= dx <= 7 and -8 <= dy <= 7 and -8 <= dz <= 7:
                                    const_lod_desc_hi = (dx & 0xF) | ((dy & 0xF) << 4) | ((dz & 0xF) << 8)
                            except ValueError:
                                pass
                    elif len(args) == 7 and fl_val in (75198720, 71463168):
                        _, r_chk = _strip_type_prefix(args[6])
                        if r_chk in ("0.000000e+00", "0.0", "0"):
                            zero_lod_folded_3d = True
                    elif len(args) == 7 and fl_val == 71332096:
                        _, lod_chk = _strip_type_prefix(args[5])
                        if not lod_chk.startswith("%"):
                            lod_bits = _float_to_u32(lod_chk)
                            if lod_bits is not None:
                                const_lod_desc_hi = (lod_bits & 0xFFFF) << 4
                    if len(args) == 5 or zero_lod_folded or (len(args) == 6 and fl_val == 74477824) or (const_lod_desc_hi is not None):
                        v_v = self._lower_val(mbb, v_s)
                        u_v = self._lower_val(mbb, u_s)
                        coord_rc = "gp64regs"
                        _ckey = ("gp64regs", (u_v, v_v))
                        if _ckey in self.reg_seq_vreg:
                            coord_v = self.reg_seq_vreg[_ckey]
                        else:
                            coord_v = self.mf.new_vreg("gp64regs")
                            self._emit(
                                mbb,
                                "REG_SEQUENCE",
                                [_vreg_op(coord_v, "gp64regs", is_def=True)],
                                [_vreg_op(u_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(v_v, "gpregs"), _subreg_op("subreg_1")],
                            )
                            self.reg_seq_vreg[_ckey] = coord_v
                    elif len(args) == 6 or zero_lod_folded_3d or (len(args) == 7 and fl_val in (71332096, 74543360)):
                        _, r_s = _strip_type_prefix(args[5])
                        r_v = self._lower_val(mbb, r_s)
                        v_v = self._lower_val(mbb, v_s)
                        u_v = self._lower_val(mbb, u_s)
                        coord_rc = "gp96regs"
                        _ckey = ("gp96regs", (u_v, v_v, r_v))
                        if _ckey in self.reg_seq_vreg:
                            coord_v = self.reg_seq_vreg[_ckey]
                        else:
                            coord_v = self.mf.new_vreg("gp96regs")
                            self._emit(
                                mbb,
                                "REG_SEQUENCE",
                                [_vreg_op(coord_v, "gp96regs", is_def=True)],
                                [
                                    _vreg_op(u_v, "gpregs"), _subreg_op("subreg_0"),
                                    _vreg_op(v_v, "gpregs"), _subreg_op("subreg_1"),
                                    _vreg_op(r_v, "gpregs"), _subreg_op("subreg_2"),
                                ],
                            )
                            self.reg_seq_vreg[_ckey] = coord_v
                    elif len(args) == 8 and fl_val == 72052992:
                        _, e0_s = _strip_type_prefix(args[5])
                        _, e1_s = _strip_type_prefix(args[6])
                        _, e2_s = _strip_type_prefix(args[7])
                        e2_v = self._lower_val(mbb, e2_s)
                        e1_v = self._lower_val(mbb, e1_s)
                        e0_v = self._lower_val(mbb, e0_s)
                        v_v = self._lower_val(mbb, v_s)
                        u_v = self._lower_val(mbb, u_s)
                        coord_rc = "gp160regs"
                        _ckey = ("gp160regs", (u_v, v_v, e2_v, e1_v, e0_v))
                        if _ckey in self.reg_seq_vreg:
                            coord_v = self.reg_seq_vreg[_ckey]
                        else:
                            coord_v = self.mf.new_vreg("gp160regs")
                            self._emit(
                                mbb,
                                "REG_SEQUENCE",
                                [_vreg_op(coord_v, "gp160regs", is_def=True)],
                                [
                                    _vreg_op(u_v, "gpregs"), _subreg_op("subreg_0"),
                                    _vreg_op(v_v, "gpregs"), _subreg_op("subreg_1"),
                                    _vreg_op(e2_v, "gpregs"), _subreg_op("subreg_2"),
                                    _vreg_op(e1_v, "gpregs"), _subreg_op("subreg_3"),
                                    _vreg_op(e0_v, "gpregs"), _subreg_op("subreg_4"),
                                ],
                            )
                            self.reg_seq_vreg[_ckey] = coord_v
                    else:
                        _, e0_s = _strip_type_prefix(args[5])
                        _, e1_s = _strip_type_prefix(args[6])
                        is_grad = (fl_val == 73941248)
                        if is_grad:
                            e1_v = self._lower_val(mbb, e1_s)
                            v_v = self._lower_val(mbb, v_s)
                            e0_v = self._lower_val(mbb, e0_s)
                            u_v = self._lower_val(mbb, u_s)
                            c_ops = [u_v, e0_v, v_v, e1_v]
                        elif fl_val in (75198720, 74150144, 73036032):
                            e1_v = self._lower_val(mbb, e1_s)
                            e0_v = self._lower_val(mbb, e0_s)
                            v_v = self._lower_val(mbb, v_s)
                            u_v = self._lower_val(mbb, u_s)
                            c_ops = [u_v, v_v, e1_v, e0_v]
                        else:
                            e1_v = self._lower_val(mbb, e1_s)
                            e0_v = self._lower_val(mbb, e0_s)
                            v_v = self._lower_val(mbb, v_s)
                            u_v = self._lower_val(mbb, u_s)
                            c_ops = [u_v, v_v, e0_v, e1_v]
                        coord_rc = "gp128regs"
                        _ckey = ("gp128regs", tuple(c_ops))
                        if _ckey in self.reg_seq_vreg:
                            coord_v = self.reg_seq_vreg[_ckey]
                        else:
                            coord_v = self.mf.new_vreg("gp128regs")
                            self._emit(
                                mbb,
                                "REG_SEQUENCE",
                                [_vreg_op(coord_v, "gp128regs", is_def=True)],
                                [
                                    _vreg_op(c_ops[0], "gpregs"), _subreg_op("subreg_0"),
                                    _vreg_op(c_ops[1], "gpregs"), _subreg_op("subreg_1"),
                                    _vreg_op(c_ops[2], "gpregs"), _subreg_op("subreg_2"),
                                    _vreg_op(c_ops[3], "gpregs"), _subreg_op("subreg_3"),
                                ],
                            )
                            self.reg_seq_vreg[_ckey] = coord_v
                    desc_hi_val = const_lod_desc_hi if const_lod_desc_hi is not None else 0
                    desc_key = (tbl_val, idx_val, desc_hi_val)
                    if desc_key in self._tex_desc_cache:
                        desc_v = self._tex_desc_cache[desc_key]
                    else:
                        desc_hi = self._emit_mov_imm32(mbb, desc_hi_val)
                        desc_lo_val = 0x20000000 | (idx_val << 16) | tbl_val
                        desc_lo = self._emit_mov_imm32(mbb, desc_lo_val)
                        desc_v = self.mf.new_vreg("gp64regs")
                        self._emit(
                            mbb,
                            "REG_SEQUENCE",
                            [_vreg_op(desc_v, "gp64regs", is_def=True)],
                            [_vreg_op(desc_lo, "gpregs"), _subreg_op("subreg_0"), _vreg_op(desc_hi, "gpregs"), _subreg_op("subreg_1")],
                        )
                        self._tex_desc_cache[desc_key] = desc_v
                    is_conv = ".conv." in intr
                    needs_helpers = self._tex_needs_helper_lanes(inst.lhs)
                    tex_conv_i64_mod = 88084144131 if needs_helpers else 45099082106884
                    tex_conv_i96_arr_mod = 88352579587 if needs_helpers else 45236521060356
                    tex_noconv_i96_mod = 88096202755 if needs_helpers else 45105256122372
                    tex_grad_i64_mod = 88191623171 if needs_helpers else 45154111375364
                    _TEX_FLAG_MAP = {
                        71332096: (
                            ("TEX_SINGLE_NOCONV_i128_i64", "gp128regs", 21252851715)
                            if const_lod_desc_hi is not None
                            else ("TEX_SINGLE_NOCONV_i128_i96", "gp128regs", 10882956707844)
                        ),
                        71856384: ("TEX_SINGLE_NOCONV_i128_i96", "gp128regs", tex_noconv_i96_mod),
                        72052992: ("TEX_SINGLE_NOCONV_i128_i160", "gp128regs", -6628233474320578554),
                        73953536: ("TEX_SINGLE_NOCONV_i128_i64", "gp128regs", 88093280259 if (self._is_fragment_shader() and not needs_helpers) else 172056578),
                        74084608: ("TEX_SINGLE_NOCONV_i128_i96", "gp128regs", 88054784515 if needs_helpers else 45084049721348),
                        74150144: ("TEX_SINGLE_NOCONV_i128_i128", "gp128regs", 45084040060932),
                        73941248: ("TEX_GRADIENT_NOCONV_i64_i128", "gp64regs", 45102133239812),
                        73945344: ("TEX_GRADIENT_CONV_i64_i64", "gp64regs", tex_grad_i64_mod),
                        70807808: ("TEX_SINGLE_NOCONV_i128_i128", "gp128regs", 45113040750596),
                        73036032: ("TEX_SINGLE_CONV_i128_i128", "gp128regs", 23083029048379397),
                        75133184: (
                            ("TEX_SINGLE_CONV_i128_i64", "gp128regs", tex_conv_i64_mod)
                            if zero_lod_folded
                            else ("TEX_SINGLE_CONV_i128_i96", "gp128regs", 45084040585220 if needs_helpers else 23083028779943941)
                        ),
                        75002112: ("TEX_SINGLE_CONV_i128_i64", "gp128regs", tex_conv_i64_mod),
                        75067648: ("TEX_SINGLE_CONV_i128_i96", "gp128regs", 23090587922384901),
                        75034880: (
                            ("TEX_SINGLE_CONV_i128_i64", "gp128regs", tex_conv_i64_mod)
                            if const_lod_desc_hi is not None
                            else ("TEX_SINGLE_CONV_i128_i96", "gp128regs", 75034880)
                        ),
                        75264256: ("TEX_SINGLE_CONV_i128_i96", "gp128regs", tex_conv_i96_arr_mod),
                        74477824: ("TEX_SINGLE_CONV_i128_i64", "gp128regs", 21243715587 if needs_helpers else 10876782692356),
                        74543360: ("TEX_SINGLE_CONV_i128_i96", "gp128regs", 5568770622146565),
                    }
                    if zero_lod_folded:
                        if fl_val == 68706560:
                            _TEX_FLAG_MAP[68706560] = ("TEX_FETCH_NOCONV_i128_i64", "gp128regs", 172056578)
                        elif is_conv:
                            _TEX_FLAG_MAP[71852288] = ("TEX_SINGLE_CONV_i128_i64", "gp128regs", tex_conv_i64_mod)
                        else:
                            gather_mod = 88109309955 if (needs_helpers or not self._has_helper_lane_consumer()) else 45111967008772
                            _TEX_FLAG_MAP[71852288] = ("TEX_GATHER_NOCONV_i128_i64", "gp128regs", gather_mod)
                    if zero_lod_folded_3d:
                        _TEX_FLAG_MAP[75198720] = ("TEX_SINGLE_CONV_i128_i96", "gp128regs", 23090587922384901)
                        _TEX_FLAG_MAP[71463168] = ("TEX_SINGLE_NOCONV_i128_i96", "gp128regs", 10882956707844)
                    else:
                        _TEX_FLAG_MAP[75198720] = ("TEX_SINGLE_CONV_i128_i128", "gp128regs", -6628233480494594042)
                    coord_bits = {5: "i64", 6: "i96", 7: "i128", 8: "i128"}.get(len(args), "i128")
                    out_rc_def = "gp64regs" if ".v2f32." in intr else ("gp96regs" if ".v3f32." in intr else "gp128regs")
                    out_bits = {"gp64regs": "i64", "gp96regs": "i96", "gp128regs": "i128"}[out_rc_def]
                    conv_tag = "CONV" if is_conv else "NOCONV"
                    mop, out_rc, tex_flags = _TEX_FLAG_MAP.get(
                        fl_val,
                        (f"TEX_SINGLE_{conv_tag}_{out_bits}_{coord_bits}", out_rc_def, fl_val),
                    )
                    v_out = self.mf.new_vreg(out_rc)
                    self._emit(
                        mbb,
                        mop,
                        [_vreg_op(v_out, out_rc, is_def=True)],
                        [_vreg_op(coord_v, coord_rc), _imm_op(0), _vreg_op(desc_v, "gp64regs"), _imm_op(0), _imm_op(tex_flags)],
                    )
                    return v_out

        if op == "load":
            ptr_ll = inst.mem_ptr or ""
            load_off = 0
            if ptr_ll and not ptr_ll.startswith("%"):
                # Constant-expression global pointer (e.g. addrspace(3) bitcast/gep on @_49)
                m_gep_off = re.search(r"getelementptr\s+(?:inbounds\s+)?\(.*?,\s*i(?:32|64)\s+0,\s*i(?:32|64)\s+(-?\d+)\)", ptr_ll)
                if m_gep_off:
                    load_off = int(m_gep_off.group(1))
                as_num = inst.mem_addrspace if inst.mem_addrspace is not None else 0
                base_phys = "$workgrouplocalpointer" if as_num == 3 else "$threadlocalpointer"
                _VEC_LOAD_SPEC_CE = {
                    "<2 x float>": ("LOAD_i64", "gp64regs", "s64", 8),
                    "<2 x i32>": ("LOAD_i64", "gp64regs", "s64", 8),
                    "i64": ("LOAD_i64", "gp64regs", "s64", 8),
                    "<3 x float>": ("LOAD_i96", "gp96regs", "s96", 12),
                    "<3 x i32>": ("LOAD_i96", "gp96regs", "s96", 12),
                    "<4 x float>": ("LOAD_i128", "gp128regs", "s128", 16),
                    "<4 x i32>": ("LOAD_i128", "gp128regs", "s128", 16),
                }
                ld_op, ld_rc, ld_sz, nat_align = _VEC_LOAD_SPEC_CE.get(inst.mem_type or "", ("LOAD_i32", "gpregs", "s32", 4))
                al_eff = f", align {inst.mem_align}" if (inst.mem_align and inst.mem_align != nat_align) else ""
                md_str_ce = self._extract_mem_alias_md(inst.raw_rhs)
                as_str_ce = f", addrspace {as_num}" if inst.mem_addrspace is not None else ""
                mem = f"(dereferenceable load ({ld_sz}) from `{inst.mem_type} addrspace({as_num})* {ptr_ll}`{al_eff}{md_str_ce}{as_str_ce})"
                v_out = self.mf.new_vreg(ld_rc)
                self._emit(
                    mbb,
                    ld_op,
                    [_vreg_op(v_out, ld_rc, is_def=True)],
                    [_phys_op(base_phys), _imm_op(0), _imm_op(load_off), _imm_op(0), _imm_op(0)],
                    mem=mem,
                )
                return v_out
            # Fold bitcast(getelementptr i8, i8 addrspace(N)* %base, i64 <const_off>) into LOAD offset
            cur_ptr_ll = ptr_ll
            ptr_inst = self.fn.inst_by_lhs.get(cur_ptr_ll)
            if ptr_inst and ptr_inst.opcode == "bitcast":
                mbc = re.match(r"^bitcast\s+.+?\s+(%\d+)\s+to\s+.+$", ptr_inst.raw_rhs)
                if mbc:
                    cur_ptr_ll = mbc.group(1)
                    ptr_inst = self.fn.inst_by_lhs.get(cur_ptr_ll)
            if ptr_inst and ptr_inst.opcode == "getelementptr" and cur_ptr_ll not in self.val_vreg and self.val_bb.get(cur_ptr_ll, self.cur_bb_idx) == self.cur_bb_idx:
                mgep = re.match(r"^getelementptr\s+(?:inbounds\s+)?i8,\s+i8(?:\s+addrspace\(\d+\))?\*\s+(%\d+),\s+i(?:32|64)\s+(-?\d+)$", ptr_inst.raw_rhs)
                if mgep:
                    off_cand = int(mgep.group(2))
                    if -32768 <= off_cand <= 32767:
                        ptr_v = self._lower_val(mbb, mgep.group(1))
                        load_off = off_cand
                    else:
                        ptr_v = self._lower_val(mbb, ptr_ll)
                else:
                    ptr_v = self._lower_val(mbb, ptr_ll)
            else:
                ptr_v = self._lower_val(mbb, ptr_ll)
            inv_prefix = "invariant " if inst.mem_invariant else ""
            as_str = f", addrspace {inst.mem_addrspace}" if inst.mem_addrspace is not None else ""
            ir_ref = self._fmt_ir_ref(inst.mem_ptr)
            al_str = f", align {inst.mem_align}" if inst.mem_align else ""
            if inst.mem_type == "<2 x half>":
                ir_self = self._fmt_ir_ref(inst.lhs)
                mem = f"({inv_prefix}load (s16) from {ir_self}{al_str}{as_str})"
                v_out = self.mf.new_vreg("gp16regs")
                self._emit(
                    mbb,
                    "LOAD_HXX_i16",
                    [_vreg_op(v_out, "gp16regs", is_def=True)],
                    [_vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(load_off), _imm_op(0), _imm_op(0)],
                    mem=mem,
                )
                return v_out
            _VEC_LOAD_SPEC = {
                "<2 x float>": ("LOAD_i64", "gp64regs", "s64", 8),
                "<2 x i32>": ("LOAD_i64", "gp64regs", "s64", 8),
                "i64": ("LOAD_i64", "gp64regs", "s64", 8),
                "<3 x float>": ("LOAD_i96", "gp96regs", "s96", 12),
                "<3 x i32>": ("LOAD_i96", "gp96regs", "s96", 12),
                "<4 x float>": ("LOAD_i128", "gp128regs", "s128", 16),
                "<4 x i32>": ("LOAD_i128", "gp128regs", "s128", 16),
            }
            if inst.mem_type in _VEC_LOAD_SPEC:
                ld_op, ld_rc, ld_sz, nat_align = _VEC_LOAD_SPEC[inst.mem_type]
                al_eff = f", align {inst.mem_align}" if (inst.mem_align and inst.mem_align != nat_align) else ""
                md_str_vec = self._extract_mem_alias_md(inst.raw_rhs)
                mem = f"({inv_prefix}load ({ld_sz}) from {ir_ref}{al_eff}{md_str_vec}{as_str})"
                v_out = self.mf.new_vreg(ld_rc)
                self._emit(
                    mbb,
                    ld_op,
                    [_vreg_op(v_out, ld_rc, is_def=True)],
                    [_vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(load_off), _imm_op(0), _imm_op(0)],
                    mem=mem,
                )
                return v_out
            al_eff32 = f", align {inst.mem_align}" if (inst.mem_align and inst.mem_align != 4) else ""
            md_str32 = self._extract_mem_alias_md(inst.raw_rhs)
            mem = f"({inv_prefix}load (s32) from {ir_ref}{al_eff32}{md_str32}{as_str})"
            v_out = self.mf.new_vreg("gpregs")
            self._emit(
                mbb,
                "LOAD_i32",
                [_vreg_op(v_out, "gpregs", is_def=True)],
                [_vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(load_off), _imm_op(0), _imm_op(0)],
                mem=mem,
            )
            return v_out

        if op == "atomicrmw":
            m_at = _ATOMICRMW_RE.match(inst.raw_rhs)
            at_op = m_at.group(1) if m_at else "add"
            val_s = m_at.group(5).strip() if m_at else "1"
            ir_ref = self._fmt_ir_ref(inst.mem_ptr)
            as_str = f", addrspace {inst.mem_addrspace}" if inst.mem_addrspace is not None else ""
            mem = f"(load store seq_cst (s32) on {ir_ref}{as_str})"
            if at_op == "add" and val_s == "1":
                ptr_v = self._lower_val(mbb, inst.mem_ptr or "")
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "PSEUDO_ATOM1_i32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(11265)],
                    mem=mem,
                )
                return v_out
            _ATOM_MOD = {
                "add": 11265,
                "smax": 15361,
                "smin": 17409,
                "umax": 19457,
                "umin": 21505,
                "and": 23553,
                "or": 25601,
                "xor": 27649,
                "xchg": 29697,
            }
            ptr_v = self._lower_val(mbb, inst.mem_ptr or "")
            val_v = self._lower_val(mbb, val_s) if val_s.startswith("%") else self._emit_mov_imm32(mbb, int(val_s))
            v_out = self.mf.new_vreg("gpregs")
            self._emit(
                mbb,
                "PSEUDO_ATOM_i32",
                [_vreg_op(v_out, "gpregs", is_def=True)],
                [_vreg_op(val_v, "gpregs"), _imm_op(0), _vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(_ATOM_MOD.get(at_op, 11265))],
                mem=mem,
            )
            return v_out

        if op == "extractelement":
            m = re.match(r"^extractelement\s+(.+?)\s+(%\d+),\s+i\d+\s+(\d+)$", inst.raw_rhs)
            if m:
                vec_ty, vec_ll, lane = m.group(1).strip(), m.group(2), int(m.group(3))
                vec_inst = self.fn.inst_by_lhs.get(vec_ll)
                if vec_ty == "<2 x half>" and vec_inst and vec_inst.opcode == "load" and lane == 0:
                    return self._lower_val(mbb, vec_ll)
                vec_v = self._lower_val(mbb, vec_ll)
                vec_rc = self.mf.vreg_classes.get(vec_v, "gp128regs")
                if re.match(r"^<\d+\s+x\s+(?:i16|half)>$", vec_ty):
                    v_out = self.mf.new_vreg("gp16regs")
                    self._emit(
                        mbb,
                        "COPY",
                        [_vreg_op(v_out, "gp16regs", is_def=True)],
                        [_vreg_op(vec_v, vec_rc, subreg=f"halfreg_{lane}")],
                    )
                    return v_out
                if vec_rc == "gpregs" and lane == 0:
                    return vec_v
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "COPY",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(vec_v, vec_rc, subreg=f"subreg_{lane}")],
                )
                return v_out

        if op == "fpext":
            m = re.match(r"^fpext\s+half\s+(%\d+)\s+to\s+float$", inst.raw_rhs)
            if m:
                sv = self._lower_val(mbb, m.group(1))
                v_out = self.mf.new_vreg("gpregs")
                sv_rc = self.mf.vreg_classes.get(sv, "gp16regs")
                self._emit(
                    mbb,
                    "F16_TO_F32_XH",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(sv, sv_rc), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op == "fptrunc":
            m = re.match(r"^fptrunc\s+float\s+(%\d+)\s+to\s+half$", inst.raw_rhs)
            if m:
                sv = self._lower_val(mbb, m.group(1))
                v_out = self.mf.new_vreg("gp16loregs")
                sv_rc = self.mf.vreg_classes.get(sv, "gpregs")
                self._emit(
                    mbb,
                    "F32_TO_F16_HX",
                    [_vreg_op(v_out, "gp16loregs", is_def=True)],
                    [_vreg_op(sv, sv_rc), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op in ("sitofp", "uitofp"):
            m = re.match(r"^(sitofp|uitofp)\s+(i16|i32)\s+(%\d+)\s+to\s+float$", inst.raw_rhs)
            if m:
                kind, src_ty, src_ll = m.group(1), m.group(2), m.group(3)
                sv = self._lower_val(mbb, src_ll)
                if src_ty == "i16":
                    mop = "S16_TO_F32_XH" if kind == "sitofp" else "U16_TO_F32_XH"
                    src_rc = "gp16regs"
                else:
                    mop = "S32_TO_F32" if kind == "sitofp" else "U32_TO_F32"
                    src_rc = "gpregs"
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    mop,
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(sv, src_rc), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op == "ashr":
            m = re.match(r"^ashr\s+(exact\s+)?i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                is_exact = bool(m.group(1))
                a_s, b_s = m.group(2).strip(), m.group(3).strip()
                if b_s == "31":
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "ICMP_s32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(117143554)],
                        flags=["exact"] if is_exact else [],
                    )
                    return v_out
                if a_s.startswith("%") and b_s.startswith("%"):
                    bv = self._lower_val(mbb, b_s)
                    av = self._lower_val(mbb, a_s)
                elif b_s == "1":
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "HADD_s32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(av, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(0)])
                    return v_out
                else:
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                    bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, int(b_s))
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "ARSHIFT_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)], flags=_mir_flags(inst.flags))
                return v_out

        if op == "sext":
            m = re.match(r"^sext\s+i1\s+(%\d+)\s+to\s+i32$", inst.raw_rhs)
            if m:
                # Valhall ICMP/FCMP already produces 0xFFFFFFFF/-1 for true, 0 for false
                return self._lower_val(mbb, m.group(1))
            m16 = re.match(r"^sext\s+i1\s+(%\d+)\s+to\s+i16$", inst.raw_rhs)
            if m16:
                # Valhall i1 in gpregs is already 0xFFFFFFFF/0; take low 16 bits (.halfreg_0)
                src_ll = m16.group(1)
                sv = self._lower_val(mbb, src_ll)
                if self.mf.vreg_classes.get(sv) in ("gp16regs", "gp16loregs", "gp16hiregs"):
                    return sv
                return self._emit_halfreg0_copy(mbb, src_ll)

        if op == "trunc":
            m_tr = re.match(r"^trunc\s+i32\s+(%\d+)\s+to\s+i16$", inst.raw_rhs)
            if m_tr:
                return self._emit_halfreg0_copy(mbb, m_tr.group(1))

        if op == "zext":
            mz32_64 = re.match(r"^zext\s+i32\s+(%\d+)\s+to\s+i64$", inst.raw_rhs)
            if mz32_64:
                lo_v = self._lower_val(mbb, mz32_64.group(1))
                hi_v = self._emit_mov_imm32(mbb, 0)
                v_seq = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb,
                    "REG_SEQUENCE",
                    [_vreg_op(v_seq, "gp64regs", is_def=True)],
                    [_vreg_op(lo_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(hi_v, "gpregs"), _subreg_op("subreg_1")],
                )
                return v_seq
            m1 = re.match(r"^zext\s+i1\s+(%\d+)\s+to\s+i32$", inst.raw_rhs)
            if m1:
                cv = self._lower_val(mbb, m1.group(1))
                one_v = self._emit_mov_imm32(mbb, 1)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "AND_i32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(cv, "gpregs"), _imm_op(0), _vreg_op(one_v, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                return v_out
            m1_16 = re.match(r"^zext\s+i1\s+(%\d+)\s+to\s+i16$", inst.raw_rhs)
            if m1_16:
                cv = self._lower_val(mbb, m1_16.group(1))
                one_v = self._emit_mov_imm32(mbb, 1)
                v_and = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "AND_i32",
                    [_vreg_op(v_and, "gpregs", is_def=True)],
                    [_vreg_op(cv, "gpregs"), _imm_op(0), _vreg_op(one_v, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                v_out = self.mf.new_vreg("gp16regs")
                self._emit(
                    mbb,
                    "COPY",
                    [_vreg_op(v_out, "gp16regs", is_def=True)],
                    [_vreg_op(v_and, "gpregs", subreg="halfreg_0")],
                )
                return v_out
            m = re.match(r"^zext\s+i16\s+(%\d+)\s+to\s+i32$", inst.raw_rhs)
            if m:
                tsrc = self._match_trunc16_src(m.group(1))
                if tsrc:
                    # DAGCombiner::visitZERO_EXTEND: zext i16 (trunc i32 (lshr i32 %x, C>=16)) to i32 -> lshr
                    tsrc_i = self.fn.inst_by_lhs.get(tsrc)
                    if tsrc_i and tsrc_i.opcode == "lshr":
                        m_ls = re.match(r"^lshr\s+(?:exact\s+)?i32\s+[^,]+,\s+(\d+)$", tsrc_i.raw_rhs)
                        if m_ls and int(m_ls.group(1)) >= 16:
                            return self._lower_val(mbb, tsrc)
                    hv = self._emit_halfreg0_copy(mbb, tsrc)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "U16_TO_U32_XH",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(hv, "gp16regs"), _imm_op(0), _imm_op(0)],
                    )
                    return v_out

        if op == "icmp":
            m8 = re.match(r"^icmp\s+(\w+)\s+i8\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m8:
                pred, a_s, b_s = m8.group(1), m8.group(2).strip(), m8.group(3).strip()
                mop32, cc_imm, swap = _ICMP_CC_IMM.get(pred, ("ICMP_u32", 117010434, False))
                mop8 = "ICMP_HHH_v4s8" if mop32 == "ICMP_s32" else "ICMP_HHH_v4u8"
                def _lower_i8_op(s: str) -> tuple[int, str]:
                    if s.startswith("%"):
                        v = self._lower_val(mbb, s)
                        return v, self.mf.vreg_classes.get(v, "gp16regs")
                    byte_v = int(s) & 0xFF
                    splat4 = byte_v | (byte_v << 8) | (byte_v << 16) | (byte_v << 24)
                    if splat4 >= 0x80000000:
                        splat4 -= 0x100000000
                    # CSE splat4 MOV_IMM_HX_v2i16 per BB
                    ckey = ("i8_splat", splat4)
                    if ckey in self.imm32_vreg:
                        v = self.imm32_vreg[ckey]
                        return v, self.mf.vreg_classes.get(v, "gp16regs")
                    v = self.mf.new_vreg("gp16regs")
                    self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(v, "gp16regs", is_def=True)], [_imm_op(splat4), _imm_op(0), _imm_op(0)])
                    self.imm32_vreg[ckey] = v
                    return v, "gp16regs"
                bv, b_rc = _lower_i8_op(b_s)
                av, a_rc = _lower_i8_op(a_s)
                if swap:
                    av, a_rc, bv, b_rc = bv, b_rc, av, a_rc
                v_cmp = self.mf.new_vreg("gp16regs")
                self._emit(mbb, mop8, [_vreg_op(v_cmp, "gp16regs", is_def=True)], [_vreg_op(av, a_rc), _imm_op(0), _vreg_op(bv, b_rc), _imm_op(0), _imm_op(cc_imm)])
                v_ext = self.mf.new_vreg("gpregs")
                self._emit(mbb, "S8_TO_S32_XH", [_vreg_op(v_ext, "gpregs", is_def=True)], [_vreg_op(v_cmp, "gp16regs"), _imm_op(0), _imm_op(0)])
                return v_ext
            m = re.match(r"^icmp\s+(\w+)\s+i(?:16|32|64)\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                pred, a_s, b_s = m.group(1), m.group(2).strip(), m.group(3).strip()
                if pred in ("eq", "ne") and b_s == "0" and a_s.startswith("%"):
                    a_inst = self.fn.inst_by_lhs.get(a_s)
                    if a_inst and a_inst.opcode == "zext":
                        mz1 = re.match(r"^zext\s+i1\s+(%\d+)\s+to\s+i(?:16|32|64)$", a_inst.raw_rhs)
                        if mz1:
                            c_ll = mz1.group(1)
                            if pred == "ne":
                                return self._lower_val(mbb, c_ll)
                            c_inst = self.fn.inst_by_lhs.get(c_ll)
                            if c_inst and c_inst.opcode == "fcmp" and self.val_bb.get(c_ll, self.cur_bb_idx) == self.cur_bb_idx:
                                mf_z = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", c_inst.raw_rhs)
                                if mf_z:
                                    fp_p, fa_s, fb_s = mf_z.group(1), mf_z.group(2).strip(), mf_z.group(3).strip()
                                    fp_nnan = any(fl in c_inst.flags for fl in ("nnan", "malinnan"))
                                    if fp_nnan:
                                        fp_p = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge", "une": "one"}.get(fp_p, fp_p)
                                        inv_p = {"oeq": "one", "one": "oeq", "olt": "oge", "oge": "olt", "ogt": "ole", "ole": "ogt"}.get(fp_p, fp_p)
                                    else:
                                        inv_p = {
                                            "oeq": "une", "une": "oeq", "one": "ueq", "ueq": "one",
                                            "olt": "uge", "uge": "olt", "oge": "ult", "ult": "oge",
                                            "ogt": "ule", "ule": "ogt", "ole": "ugt", "ugt": "ole",
                                        }.get(fp_p, fp_p)
                                    if inv_p == "one" and fp_nnan:
                                        cc_z, sw_z = 117151746, False
                                    elif inv_p == "une":
                                        cc_z, sw_z = 117151746, False
                                    elif inv_p == "ole" and fp_nnan:
                                        cc_z, sw_z = 117137410, False
                                    elif inv_p == "oge" and fp_nnan:
                                        cc_z, sw_z = 117041154, False
                                    else:
                                        norm_z = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge"}.get(inv_p, inv_p)
                                        cc_z, sw_z = _FCMP_CC_IMM.get(norm_z, (117151746, False))
                                    fb_v = self._lower_val(mbb, fb_s) if fb_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fb_s), is_fp=True)
                                    fa_v = self._lower_val(mbb, fa_s) if fa_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(fa_s), is_fp=True)
                                    if sw_z:
                                        fa_v, fb_v = fb_v, fa_v
                                    v_out = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb, "FCMP_f32", [_vreg_op(v_out, "gpregs", is_def=True)],
                                        [_vreg_op(fa_v, "gpregs"), _imm_op(0), _vreg_op(fb_v, "gpregs"), _imm_op(0), _imm_op(cc_z)],
                                        flags=[],
                                    )
                                    return v_out
                if pred in ("eq", "ne") and b_s == "0" and a_s.startswith("%"):
                    a_and = self.fn.inst_by_lhs.get(a_s)
                    if (
                        a_and and a_and.opcode == "and"
                        and a_s not in self.val_vreg
                        and self.val_bb.get(a_s, self.cur_bb_idx) == self.cur_bb_idx
                    ):
                        mand = re.match(r"^and\s+i32\s+([^,]+),\s+(.+)$", a_and.raw_rhs)
                        if mand:
                            ao1, ao2 = mand.group(1).strip(), mand.group(2).strip()
                            for sh_cand, x_cand in ((ao1, ao2), (ao2, ao1)):
                                if not sh_cand.startswith("%") or sh_cand in self.val_vreg:
                                    continue
                                sh_i = self.fn.inst_by_lhs.get(sh_cand)
                                if sh_i and sh_i.opcode == "shl" and self.val_bb.get(sh_cand, self.cur_bb_idx) == self.cur_bb_idx:
                                    msh = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+1,\s+(%\d+)$", sh_i.raw_rhs)
                                    if msh:
                                        amt_ll = msh.group(1)
                                        amt_i = self.fn.inst_by_lhs.get(amt_ll)
                                        if amt_i and amt_i.opcode == "and" and amt_ll not in self.val_vreg and self.val_bb.get(amt_ll, self.cur_bb_idx) == self.cur_bb_idx:
                                            m31 = re.match(r"^and\s+i32\s+(%\d+),\s+31$", amt_i.raw_rhs)
                                            if m31:
                                                amt_ll = m31.group(1)
                                        xv = self._lower_val(mbb, x_cand)
                                        yv = self._lower_val(mbb, amt_ll)
                                        one_v = self._emit_mov_imm32(mbb, 1)
                                        v_rs = self.mf.new_vreg("gpregs")
                                        self._emit(
                                            mbb, "RSHIFT_AND_i32",
                                            [_vreg_op(v_rs, "gpregs", is_def=True)],
                                            [_vreg_op(xv, "gpregs"), _imm_op(0), _vreg_op(yv, "gpregs"), _imm_op(0), _vreg_op(one_v, "gpregs"), _imm_op(0), _imm_op(0)],
                                        )
                                        mop, cc_imm, _ = _ICMP_CC_IMM.get(pred, ("ICMP_u32", 117010434, False))
                                        zv = self._emit_mov_imm32(mbb, 0)
                                        v_out = self.mf.new_vreg("gpregs")
                                        self._emit(
                                            mbb, mop,
                                            [_vreg_op(v_out, "gpregs", is_def=True)],
                                            [_vreg_op(v_rs, "gpregs"), _imm_op(0), _vreg_op(zv, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                                        )
                                        return v_out
                if pred in ("eq", "ne") and b_s == "-1" and self._is_all_sign_bits_i32(a_s):
                    pred = "ne" if pred == "eq" else "eq"
                    b_s = "0"
                mop, cc_imm, swap = _ICMP_CC_IMM.get(pred, ("ICMP_u32", 117010434, False))
                bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, int(b_s))
                av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                if swap:
                    av, bv = bv, av
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    mop,
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                )
                return v_out

        if op == "fcmp":
            m = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                pred, a_s, b_s = m.group(1), m.group(2).strip(), m.group(3).strip()
                has_nnan = any(fl in inst.flags for fl in ("nnan", "malinnan"))
                if has_nnan:
                    pred = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge", "une": "one"}.get(pred, pred)
                cc_imm, swap = _FCMP_CC_IMM.get(pred, (117010434, False))
                if pred == "ole" and has_nnan:
                    cc_imm = 117137410
                elif pred == "oge" and has_nnan:
                    cc_imm = 117041154
                elif pred == "one" and has_nnan:
                    cc_imm = 117151746
                bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                if swap:
                    av, bv = bv, av
                v_out = self.mf.new_vreg("gpregs")
                fcmp_users = [
                    (b_idx_u, u) for b_idx_u, b_u in enumerate(self.fn.blocks) for u in b_u.insts
                    if inst.lhs and re.search(rf"{re.escape(inst.lhs)}\b", u.raw_rhs)
                ]
                def _is_inverted_fallthrough_br(b_idx_u: int, u: LLInst) -> bool:
                    if u.opcode != "br":
                        return False
                    mb = re.match(r"^br\s+i1\s+(%\d+),\s+label\s+%([^,\s]+),\s+label\s+%([^,\s]+)$", u.raw_rhs)
                    if not mb or mb.group(1) != inst.lhs:
                        return False
                    return self.label_to_mbb.get(mb.group(2), -1) == b_idx_u + 1
                eff_users = [u for b_idx_u, u in fcmp_users if not _is_inverted_fallthrough_br(b_idx_u, u)]
                same_bb_eff = [u for b_idx_u, u in fcmp_users if b_idx_u == self.cur_bb_idx and not _is_inverted_fallthrough_br(b_idx_u, u)]
                has_same_bb_sel = any(u.opcode == "select" for u in same_bb_eff)
                only_sel_ext_discard = bool(same_bb_eff) and len(same_bb_eff) == len(eff_users) and all(
                    u.opcode in ("select", "sext", "zext") or (u.opcode == "call" and u.intrinsic == "llvm.bifrost.discard")
                    for u in same_bb_eff
                )
                only_sel_or_discard = bool(eff_users) and all(
                    u.opcode == "select" or (u.opcode == "call" and u.intrinsic == "llvm.bifrost.discard")
                    for u in eff_users
                )
                is_cross_bb_fcmp = self.val_bb.get(inst.lhs, self.cur_bb_idx) != self.cur_bb_idx
                fcmp_flags = [] if (is_cross_bb_fcmp or has_same_bb_sel or only_sel_ext_discard or only_sel_or_discard) else _mir_flags(inst.flags)
                self._emit(
                    mbb,
                    "FCMP_f32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                    flags=fcmp_flags,
                )
                return v_out
            mh = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+half\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if mh:
                pred, a_s, b_s = mh.group(1), mh.group(2).strip(), mh.group(3).strip()
                has_nnan = any(fl in inst.flags for fl in ("nnan", "malinnan"))
                if has_nnan:
                    pred = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge", "une": "one"}.get(pred, pred)
                cc_imm, swap = _FCMP_CC_IMM.get(pred, (117010434, False))
                if pred == "ole" and has_nnan:
                    cc_imm = 117137410
                elif pred == "oge" and has_nnan:
                    cc_imm = 117041154
                elif pred == "one" and has_nnan:
                    cc_imm = 117151746
                def _lower_f16_cmp_op(tok: str) -> tuple[int, str]:
                    if tok.startswith("%"):
                        v = self._lower_val(mbb, tok)
                        return v, self.mf.vreg_classes.get(v, "gp16regs")
                    h16 = _half_to_u16(tok)
                    splat = h16 | (h16 << 16)
                    if splat >= 0x80000000:
                        splat -= 0x100000000
                    ckey = ("f16_cmp_splat", splat)
                    if ckey in self.imm32_vreg:
                        v = self.imm32_vreg[ckey]
                        return v, self.mf.vreg_classes.get(v, "gp16regs")
                    v = self.mf.new_vreg("gp16regs")
                    self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(v, "gp16regs", is_def=True)], [_imm_op(splat), _imm_op(0), _imm_op(0)])
                    self.imm32_vreg[ckey] = v
                    return v, "gp16regs"
                av, a_rc = _lower_f16_cmp_op(a_s)
                bv, b_rc = _lower_f16_cmp_op(b_s)
                if swap:
                    av, a_rc, bv, b_rc = bv, b_rc, av, a_rc
                v_out = self.mf.new_vreg("gp16regs")
                self._emit(
                    mbb,
                    "FCMP_HHH_v2f16",
                    [_vreg_op(v_out, "gp16regs", is_def=True)],
                    [_vreg_op(av, a_rc), _imm_op(0), _vreg_op(bv, b_rc), _imm_op(0), _imm_op(cc_imm)],
                    flags=_mir_flags(inst.flags),
                )
                return v_out

        if op == "select":
            m = re.match(r"^select\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*i1\s+(%\d+),\s+(i32|float)\s+([^,]+),\s+(?:i32|float)\s+(.+)$", inst.raw_rhs)
            if m:
                cond_ll, val_ty, t_s, f_s = m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()
                cond_inst = self.fn.inst_by_lhs.get(cond_ll)
                # DAGCombiner::visitSELECT: select (icmp eq (and X, 1<<k), 0), 0, Y
                # -> AND_i32 (ICMP_s32 (LSHIFT_i32 X, 31-k), 0, slt), Y (sign-bit mask)
                if (
                    val_ty == "i32"
                    and t_s == "0"
                    and f_s.startswith("%")
                    and cond_inst is not None
                    and cond_inst.opcode == "icmp"
                    and cond_ll not in self.val_vreg
                    and self.val_bb.get(cond_ll, self.cur_bb_idx) == self.cur_bb_idx
                ):
                    m_ic_bt = re.match(r"^icmp\s+eq\s+i32\s+(%\d+),\s+0$", cond_inst.raw_rhs)
                    if m_ic_bt:
                        and_ll = m_ic_bt.group(1)
                        and_i = self.fn.inst_by_lhs.get(and_ll)
                        if and_i and and_i.opcode == "and" and self.val_bb.get(and_ll, self.cur_bb_idx) == self.cur_bb_idx:
                            m_and_bt = re.match(r"^and\s+i32\s+(%\d+),\s+(\d+)$", and_i.raw_rhs)
                            if m_and_bt:
                                x_ll, mask_v = m_and_bt.group(1), int(m_and_bt.group(2))
                                if mask_v > 0 and (mask_v & (mask_v - 1)) == 0 and mask_v < 0x80000000:
                                    if not hasattr(self, "_bit_mask_cache"):
                                        self._bit_mask_cache: dict[str, int] = {}
                                    mask_vreg = self._bit_mask_cache.get(cond_ll)
                                    if mask_vreg is None:
                                        sh_amt = 31 - (mask_v.bit_length() - 1)
                                        xv = self._lower_val(mbb, x_ll)
                                        v_sh_imm = self._emit_mov_imm32(mbb, sh_amt)
                                        v_sh = self.mf.new_vreg("gpregs")
                                        self._emit(mbb, "LSHIFT_i32", [_vreg_op(v_sh, "gpregs", is_def=True)], [_vreg_op(xv, "gpregs"), _imm_op(0), _vreg_op(v_sh_imm, "gpregs"), _imm_op(0), _imm_op(0)])
                                        mask_vreg = self.mf.new_vreg("gpregs")
                                        self._emit(mbb, "ICMP_s32", [_vreg_op(mask_vreg, "gpregs", is_def=True)], [_vreg_op(v_sh, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(117143554)])
                                        self._bit_mask_cache[cond_ll] = mask_vreg
                                    fv = self._lower_val(mbb, f_s)
                                    v_out = self.mf.new_vreg("gpregs")
                                    self._emit(mbb, "AND_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(mask_vreg, "gpregs"), _imm_op(0), _vreg_op(fv, "gpregs"), _imm_op(0), _imm_op(0)])
                                    return v_out
                # DAGCombiner::visitSELECT: select (fcmp nsz nnan pred a, b), a/b, b/a -> FMIN_f32 / FMAX_f32
                if (
                    val_ty == "float"
                    and cond_inst is not None
                    and cond_inst.opcode == "fcmp"
                    and "nsz" in cond_inst.flags
                    and any(fl in cond_inst.flags for fl in ("nnan", "malinnan"))
                ):
                    mf_mm = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", cond_inst.raw_rhs)
                    if mf_mm:
                        mm_pred, ca_s, cb_s = mf_mm.group(1), mf_mm.group(2).strip(), mf_mm.group(3).strip()
                        mm_op = None
                        if (mm_pred in ("olt", "ole", "ult", "ule") and t_s == cb_s and f_s == ca_s) or (
                            mm_pred in ("ogt", "oge", "ugt", "uge") and t_s == ca_s and f_s == cb_s
                        ):
                            mm_op = "FMAX_f32"
                        elif (mm_pred in ("olt", "ole", "ult", "ule") and t_s == ca_s and f_s == cb_s) or (
                            mm_pred in ("ogt", "oge", "ugt", "uge") and t_s == cb_s and f_s == ca_s
                        ):
                            mm_op = "FMIN_f32"
                        if mm_op is not None:
                            av = self._lower_val(mbb, ca_s) if ca_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(ca_s), is_fp=True)
                            bv = self._lower_val(mbb, cb_s) if cb_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(cb_s), is_fp=True)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                mm_op,
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(inst.flags),
                            )
                            return v_out
                # Valhall FCMP_f32.f1: select i1 (fcmp pred a, b), 1.0f/0.0f (float or bitcast i32)
                _is_f1_sel = (
                    (val_ty == "float" and (
                        (t_s in ("1.000000e+00", "1.0") and f_s in ("0.000000e+00", "0.0"))
                        or (t_s in ("0.000000e+00", "0.0") and f_s in ("1.000000e+00", "1.0"))
                    ))
                    or (val_ty == "i32" and (
                        (t_s == "1065353216" and f_s == "0")
                        or (t_s == "0" and f_s == "1065353216")
                    ))
                )
                # In Valhall SelectionDAG, Pat<(select (setcc a, b, cc), 1.0f, 0.0f)>
                # -> FCMP_f32.f1 has no hasOneUse() check on the setcc node: it fires
                # whenever the fcmp is in the same basic block, even if the fcmp is
                # also materialized for other selects/branches.
                if (
                    _is_f1_sel
                    and cond_inst and cond_inst.opcode == "fcmp"
                    and self.val_bb.get(cond_ll, self.cur_bb_idx) == self.cur_bb_idx
                ):
                    mf = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", cond_inst.raw_rhs)
                    if mf:
                        pred, ca_s, cb_s = mf.group(1), mf.group(2).strip(), mf.group(3).strip()
                        has_nnan = any(fl in cond_inst.flags for fl in ("nnan", "malinnan"))
                        if has_nnan:
                            pred = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge", "une": "one"}.get(pred, pred)
                        if t_s in ("0.000000e+00", "0.0", "0"):
                            pred = {"oeq": "one", "one": "oeq", "olt": "oge", "oge": "olt", "ogt": "ole", "ole": "ogt"}.get(pred, pred)
                        cc_imm, swap = _FCMP_CC_IMM.get(pred, (117010434, False))
                        if pred == "ole" and has_nnan:
                            cc_imm = 117137410
                        elif pred == "oge" and has_nnan:
                            cc_imm = 117041154
                        elif pred == "one" and has_nnan:
                            cc_imm = 117151746
                        cb_v = self._lower_val(mbb, cb_s) if cb_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(cb_s), is_fp=True)
                        ca_v = self._lower_val(mbb, ca_s) if ca_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(ca_s), is_fp=True)
                        if swap:
                            ca_v, cb_v = cb_v, ca_v
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FCMP_f32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(ca_v, "gpregs"), _imm_op(0), _vreg_op(cb_v, "gpregs"), _imm_op(0), _imm_op(cc_imm - 0x03F00000)],
                            flags=_mir_flags(inst.flags),
                        )
                        return v_out
                # DAGCombiner::visitSELECT: select (x < 0), y, 0 -> and(sra(x, 31), y)
                if (
                    val_ty == "i32"
                    and f_s == "0"
                    and cond_inst and cond_inst.opcode == "icmp"
                    and cond_ll not in self.val_vreg
                    and self.use_counts.get(cond_ll, 0) == 1
                ):
                    m_slt0 = re.match(r"^icmp\s+slt\s+i32\s+(%\d+),\s+0$", cond_inst.raw_rhs)
                    if m_slt0:
                        xv = self._lower_val(mbb, m_slt0.group(1))
                        sra_v = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "ICMP_s32",
                            [_vreg_op(sra_v, "gpregs", is_def=True)],
                            [_vreg_op(xv, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(117143554)],
                        )
                        t_v = self._lower_val(mbb, t_s) if t_s.startswith("%") else self._emit_mov_imm32(mbb, int(t_s))
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "AND_i32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(sra_v, "gpregs"), _imm_op(0), _vreg_op(t_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        )
                        return v_out
                # DAGCombiner::visitSELECT: select i1 %cond, i32 (1 << k), i32 0 -> shl(and(cond, 1), k)
                if val_ty == "i32" and f_s == "0" and re.fullmatch(r"\d+", t_s):
                    t_imm = int(t_s)
                    if t_imm > 1 and (t_imm & (t_imm - 1)) == 0:
                        cond_v = self._lower_val(mbb, cond_ll)
                        one_v = self._emit_mov_imm32(mbb, 1)
                        zext_v = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "AND_i32",
                            [_vreg_op(zext_v, "gpregs", is_def=True)],
                            [_vreg_op(cond_v, "gpregs"), _imm_op(0), _vreg_op(one_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        )
                        v_out = self.mf.new_vreg("gpregs")
                        if t_imm == 2:
                            self._emit(
                                mbb,
                                "IADD_u32",
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(zext_v, "gpregs"), _imm_op(0), _vreg_op(zext_v, "gpregs"), _imm_op(0), _imm_op(0)],
                            )
                            return v_out
                        shamt_v = self._emit_mov_imm32(mbb, t_imm.bit_length() - 1)
                        self._emit(
                            mbb,
                            "LSHIFT_i32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(zext_v, "gpregs"), _imm_op(0), _vreg_op(shamt_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        )
                        return v_out
                # For select(icmp ult/slt %a, %b), Valhall lowers ICMP_u32/ICMP_s32 %a, %b, 117143554 (unswapped)
                _select_local_icmp = False
                if cond_inst and cond_inst.opcode == "icmp" and cond_ll not in self.val_vreg:
                    mi_c = re.match(r"^icmp\s+(ult|slt)\s+i32\s+([^,]+),\s+(.+)$", cond_inst.raw_rhs)
                    if mi_c:
                        ic_pred, ca_s, cb_s = mi_c.group(1), mi_c.group(2).strip(), mi_c.group(3).strip()
                        ic_mop = "ICMP_u32" if ic_pred == "ult" else "ICMP_s32"
                        cb_v = self._lower_val(mbb, cb_s) if cb_s.startswith("%") else self._emit_mov_imm32(mbb, int(cb_s))
                        ca_v = self._lower_val(mbb, ca_s) if ca_s.startswith("%") else self._emit_mov_imm32(mbb, int(ca_s))
                        cv = self.mf.new_vreg("gpregs")
                        self._emit(mbb, ic_mop, [_vreg_op(cv, "gpregs", is_def=True)], [_vreg_op(ca_v, "gpregs"), _imm_op(0), _vreg_op(cb_v, "gpregs"), _imm_op(0), _imm_op(117143554)])
                        self.val_vreg[cond_ll] = cv
                        _term = self.fn.blocks[self.cur_bb_idx].insts[-1] if self.fn.blocks[self.cur_bb_idx].insts else None
                        if _term and _term.opcode == "br" and re.match(rf"^br\s+i1\s+{re.escape(cond_ll)}\s*,", _term.raw_rhs):
                            _select_local_icmp = True
                if cond_ll in self.exported_vregs and cond_inst and cond_inst.opcode in ("and", "or"):
                    cond_raw = self._lower_val(mbb, cond_ll)
                    if cond_raw in self._bb_i1_ne0_cache:
                        cond_v = self._bb_i1_ne0_cache[cond_raw]
                    else:
                        z_v = self._emit_mov_imm32(mbb, 0)
                        cond_v = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "ICMP_u32",
                            [_vreg_op(cond_v, "gpregs", is_def=True)],
                            [_vreg_op(cond_raw, "gpregs"), _imm_op(0), _vreg_op(z_v, "gpregs"), _imm_op(0), _imm_op(117151746)],
                        )
                        self._bb_i1_ne0_cache[cond_raw] = cond_v
                    f_v = self._lower_val(mbb, f_s) if f_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(f_s) if val_ty == "float" else int(f_s), is_fp=(val_ty == "float"))
                    t_v = self._lower_val(mbb, t_s) if t_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(t_s) if val_ty == "float" else int(t_s), is_fp=(val_ty == "float"))
                    csel_op = "CSEL_v2u16"
                    csel_cc = 235521
                elif cond_inst and cond_inst.opcode == "call" and cond_inst.intrinsic == "llvm.abs.i1":
                    cond_raw = self._lower_val(mbb, cond_ll)
                    one_v = self._emit_mov_imm32(mbb, 1)
                    and_v = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "AND_i32",
                        [_vreg_op(and_v, "gpregs", is_def=True)],
                        [_vreg_op(cond_raw, "gpregs"), _imm_op(0), _vreg_op(one_v, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                    zero_v = self._emit_mov_imm32(mbb, 0)
                    cond_v = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "ISUB_u32",
                        [_vreg_op(cond_v, "gpregs", is_def=True)],
                        [_vreg_op(zero_v, "gpregs"), _imm_op(0), _vreg_op(and_v, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                    f_v = self._lower_val(mbb, f_s) if f_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(f_s) if val_ty == "float" else int(f_s), is_fp=(val_ty == "float"))
                    t_v = self._lower_val(mbb, t_s) if t_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(t_s) if val_ty == "float" else int(t_s), is_fp=(val_ty == "float"))
                    csel_op = "CSEL_u32"
                    csel_cc = 94209
                    t_v, f_v = f_v, t_v
                elif cond_inst and (cond_inst.opcode in ("and", "or") or (cond_inst.opcode == "call" and cond_inst.intrinsic == "llvm.bifrost.isnan.i1.f32") or (cond_inst.opcode == "icmp" and re.match(r"^icmp\s+\w+\s+i8\s+", cond_inst.raw_rhs))):
                    cond_v = self._lower_val(mbb, cond_ll)
                    f_v = self._lower_val(mbb, f_s) if f_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(f_s) if val_ty == "float" else int(f_s), is_fp=(val_ty == "float"))
                    t_v = self._lower_val(mbb, t_s) if t_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(t_s) if val_ty == "float" else int(t_s), is_fp=(val_ty == "float"))
                    csel_op = "CSEL_u32"
                    csel_cc = 94209
                    t_v, f_v = f_v, t_v
                else:
                    f_v = self._lower_val(mbb, f_s) if f_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(f_s) if val_ty == "float" else int(f_s), is_fp=(val_ty == "float"))
                    t_v = self._lower_val(mbb, t_s) if t_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(t_s) if val_ty == "float" else int(t_s), is_fp=(val_ty == "float"))
                    cond_v = self._lower_val(mbb, cond_ll)
                    csel_op = "CSEL_v2u16"
                    csel_cc = 235521
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    csel_op,
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(cond_v, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _vreg_op(t_v, "gpregs"), _imm_op(0), _vreg_op(f_v, "gpregs"), _imm_op(0), _imm_op(csel_cc)],
                    flags=_mir_flags(inst.flags),
                )
                if _select_local_icmp:
                    self.val_vreg.pop(cond_ll, None)
                return v_out

        if op in ("lshr", "ashr"):
            m_sr = re.match(r"^(lshr|ashr)\s+(?:exact\s+)*i(?:16|32)\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m_sr:
                sop, a_s, b_s = m_sr.group(1), m_sr.group(2).strip(), m_sr.group(3).strip()
                if sop in ("ashr", "lshr") and b_s == "31":
                    av = self._lower_val(mbb, a_s)
                    v_out = self.mf.new_vreg("gpregs")
                    cc_imm = 117143554 if sop == "ashr" else 227329
                    self._emit(
                        mbb,
                        "ICMP_s32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(cc_imm)],
                    )
                    return v_out
                av = self._lower_val(mbb, a_s)
                bv = self._lower_val(mbb, b_s)
                v_out = self.mf.new_vreg("gpregs")
                if sop == "lshr":
                    self._emit(
                        mbb,
                        "RSHIFT_i32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                else:
                    z_v = self._emit_mov_imm32(mbb, 0)
                    mop_s = "RSHIFT_OR_i32" if sop == "lshr" else "RSHIFT_OR_s32"
                    self._emit(
                        mbb,
                        mop_s,
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(z_v, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                return v_out

        if op in ("zext", "sext"):
            m_zx = re.match(r"^(zext|sext)\s+(i1|i8|i16)\s+([^\s]+)\s+to\s+i32$", inst.raw_rhs)
            if m_zx:
                zop, src_ty, a_s = m_zx.group(1), m_zx.group(2), m_zx.group(3)
                av = self._lower_val(mbb, a_s)
                if src_ty == "i1":
                    if zop == "zext":
                        v_one = self._emit_mov_imm32(mbb, 1)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(mbb, "AND_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(v_one, "gpregs"), _imm_op(0), _imm_op(0)])
                        return v_out
                    return av
                src_rc = self.mf.vreg_classes.get(av, "gp16regs")
                mop_z = {
                    ("zext", "i16"): "U16_TO_U32_XH",
                    ("sext", "i16"): "S16_TO_S32_XH",
                    ("zext", "i8"): "U8_TO_U32_XH",
                    ("sext", "i8"): "S8_TO_S32_XH",
                }[(zop, src_ty)]
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, mop_z, [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(av, src_rc), _imm_op(0), _imm_op(0)])
                return v_out

        if op == "shl":
            m_shv = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+([^,]+),\s+(%\d+)$", inst.raw_rhs)
            if m_shv:
                av = self._lower_val(mbb, m_shv.group(1).strip())
                bv = self._lower_val(mbb, m_shv.group(2).strip())
                z_v = self._emit_mov_imm32(mbb, 0)
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "LSHIFT_OR_i32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(z_v, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                return v_out
            m = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+(%[^\s,]+),\s+(\d+)$", inst.raw_rhs)
            if m:
                sh = int(m.group(2))
                sv = None
                if sh >= 16:
                    src_i = self.fn.inst_by_lhs.get(m.group(1))
                    if src_i and src_i.opcode == "mul" and self.use_counts.get(m.group(1), 0) == 1:
                        mm_s = re.match(r"^mul\s+(?:(?:nuw|nsw)\s+)*i32\s+([^,]+),\s+(.+)$", src_i.raw_rhs)
                        if mm_s:
                            ma_s, mb_s = mm_s.group(1).strip(), mm_s.group(2).strip()
                            def _strip_zext_trunc16(s: str) -> str:
                                zi = self.fn.inst_by_lhs.get(s)
                                if zi and zi.opcode == "zext":
                                    mz = re.match(r"^zext\s+i16\s+(%\d+)\s+to\s+i32$", zi.raw_rhs)
                                    if mz:
                                        tsrc = self._match_trunc16_src(mz.group(1))
                                        if tsrc and self.val_bb.get(tsrc, self.cur_bb_idx) == self.cur_bb_idx:
                                            return tsrc
                                return s
                            ma_n, mb_n = _strip_zext_trunc16(ma_s), _strip_zext_trunc16(mb_s)
                            if ma_n != ma_s or mb_n != mb_s:
                                av_m = self._lower_val(mbb, ma_n) if ma_n.startswith("%") else self._emit_mov_imm32(mbb, int(ma_n))
                                bv_m = self._lower_val(mbb, mb_n) if mb_n.startswith("%") else self._emit_mov_imm32(mbb, int(mb_n))
                                v_mul = self.mf.new_vreg("gpregs")
                                self._emit(mbb, "IMUL_u32", [_vreg_op(v_mul, "gpregs", is_def=True)], [_vreg_op(av_m, "gpregs"), _imm_op(0), _vreg_op(bv_m, "gpregs"), _imm_op(0), _imm_op(0)])
                                sv = v_mul
                    if src_i and src_i.opcode == "zext" and self.use_counts.get(m.group(1), 0) == 1:
                        mz16 = re.match(r"^zext\s+i16\s+(%\d+)\s+to\s+i32$", src_i.raw_rhs)
                        if mz16:
                            x16_v = self._lower_val(mbb, mz16.group(1))
                            x16_rc = self.mf.vreg_classes.get(x16_v, "gp16regs")
                            imp0 = self.mf.new_vreg("gp16regs")
                            imp1 = self.mf.new_vreg("gp16regs")
                            self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(imp0, "gp16regs", is_def=True)], [])
                            self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(imp1, "gp16regs", is_def=True)], [])
                            sv = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "REG_SEQUENCE",
                                [_vreg_op(sv, "gpregs", is_def=True)],
                                [_vreg_op(x16_v, x16_rc), _subreg_op("halfreg_0"), _vreg_op(imp0, "gp16regs"), _subreg_op("halfreg_1")],
                            )
                if sv is None:
                    sv = self._lower_val(mbb, m.group(1))
                v_out = self.mf.new_vreg("gpregs")
                if sh == 1:
                    self._emit(
                        mbb,
                        "IADD_u32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(sv, "gpregs"), _imm_op(0), _vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)],
                        flags=_mir_flags(inst.flags),
                    )
                    return v_out
                if sh >= 9:
                    sh_v = self._emit_mov_imm32(mbb, sh)
                    self._emit(
                        mbb,
                        "LSHIFT_i32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(sv, "gpregs"), _imm_op(0), _vreg_op(sh_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        flags=_mir_flags(inst.flags),
                    )
                    return v_out
                mul_v = self._emit_mov_imm32(mbb, 1 << sh)
                self._emit(
                    mbb,
                    "IMUL_u32",
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(sv, "gpregs"), _imm_op(0), _vreg_op(mul_v, "gpregs"), _imm_op(0), _imm_op(0)],
                    flags=_mir_flags(inst.flags),
                )
                return v_out

        if op == "and":
            # Pattern: and i1 %cmp1, %cmp2 -> FCMP_AND_f32 / ICMP_AND_u32
            m1 = re.match(r"^and\s+i1\s+(%\d+),\s+(%\d+)$", inst.raw_rhs)
            if m1:
                c1_ll, c2_ll = m1.group(1), m1.group(2)
                c1_i = self.fn.inst_by_lhs.get(c1_ll)
                c2_i = self.fn.inst_by_lhs.get(c2_ll)
                def _is_xbb_gp16(ll_n: str) -> bool:
                    return (
                        ll_n in self.exported_vregs
                        and self.val_bb.get(ll_n, self.cur_bb_idx) != self.cur_bb_idx
                        and self.mf.vreg_classes.get(self.exported_vregs[ll_n]) in ("gp16regs", "gp16loregs")
                    )

                if _is_xbb_gp16(c1_ll) != _is_xbb_gp16(c2_ll):
                    xb_ll, other_ll = (c1_ll, c2_ll) if _is_xbb_gp16(c1_ll) else (c2_ll, c1_ll)
                    other_v = self._lower_val(mbb, other_ll)
                    other_rc = self.mf.vreg_classes.get(other_v, "gpregs")
                    if other_rc == "gpregs":
                        other_lo = self.mf.new_vreg("gp16loregs")
                        self._emit(
                            mbb,
                            "COPY",
                            [_vreg_op(other_lo, "gp16loregs", is_def=True)],
                            [_vreg_op(other_v, "gpregs", subreg="halfreg_0")],
                        )
                    else:
                        other_lo = other_v
                    xb_v = self._lower_val(mbb, xb_ll)
                    xb_rc = self.mf.vreg_classes.get(xb_v, "gp16regs")
                    z16_v = self.mf.new_vreg("gp16regs")
                    self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(z16_v, "gp16regs", is_def=True)], [_imm_op(0), _imm_op(0), _imm_op(0)])
                    v_out = self.mf.new_vreg("gp16loregs")
                    self._emit(
                        mbb,
                        "ICMP_AND_HHHH_v2u16",
                        [_vreg_op(v_out, "gp16loregs", is_def=True)],
                        [_vreg_op(xb_v, xb_rc), _imm_op(0), _vreg_op(z16_v, "gp16regs"), _imm_op(0), _vreg_op(other_lo, "gp16loregs"), _imm_op(0), _imm_op(117151746)],
                    )
                    return v_out

                def _can_fold_fcmp(fi: Optional[LLInst], ll_name: str) -> bool:
                    if not fi or fi.opcode != "fcmp" or ll_name in self.val_vreg:
                        return False
                    m_chk = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+", fi.raw_rhs)
                    if not m_chk:
                        return False
                    p_chk = m_chk.group(1)
                    has_nn = any(fl in fi.flags for fl in ("nnan", "malinnan"))
                    if not has_nn and p_chk in ("one", "ueq", "uno", "ord"):
                        return False
                    return True

                fc_pair = None
                c1_fc = _can_fold_fcmp(c1_i, c1_ll)
                c2_fc = _can_fold_fcmp(c2_i, c2_ll)
                if c1_fc and c2_fc:
                    if self.use_counts.get(c1_ll, 0) > 1 and self.use_counts.get(c2_ll, 0) == 1:
                        fc_pair = (c2_i, c1_ll)
                    else:
                        fc_pair = (c1_i, c2_ll)
                elif c1_fc:
                    fc_pair = (c1_i, c2_ll)
                elif c2_fc:
                    fc_pair = (c2_i, c1_ll)
                def _will_produce_gp16(ll_n: str) -> bool:
                    if ll_n in self.val_vreg:
                        return self.mf.vreg_classes.get(self.val_vreg[ll_n]) in ("gp16regs", "gp16loregs")
                    if _is_xbb_gp16(ll_n):
                        return True
                    ni = self.fn.inst_by_lhs.get(ll_n)
                    if ni and ni.opcode == "and" and self.val_bb.get(ll_n, self.cur_bb_idx) == self.cur_bb_idx:
                        m_sub = re.match(r"^and\s+i1\s+(%\d+),\s+(%\d+)$", ni.raw_rhs)
                        if m_sub and (_is_xbb_gp16(m_sub.group(1)) != _is_xbb_gp16(m_sub.group(2))):
                            return True
                    return False

                if fc_pair is not None and not _will_produce_gp16(fc_pair[1]):
                    fc_i, other_ll = fc_pair
                    mf1 = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", fc_i.raw_rhs)
                    if mf1:
                        pred, a_s, b_s = mf1.group(1), mf1.group(2).strip(), mf1.group(3).strip()
                        has_nnan = any(fl in fc_i.flags for fl in ("nnan", "malinnan"))
                        if has_nnan:
                            pred = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge", "une": "one"}.get(pred, pred)
                        cc_imm, swap = _FCMP_CC_IMM.get(pred, (117143554, False))
                        if pred == "ole" and has_nnan:
                            cc_imm = 117137410
                        elif pred == "oge" and has_nnan:
                            cc_imm = 117041154
                        elif pred == "one" and has_nnan:
                            cc_imm = 117151746
                        c2_v = self._lower_val(mbb, other_ll)
                        av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                        bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                        if swap:
                            av, bv = bv, av
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FCMP_AND_f32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(c2_v, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                        )
                        return v_out
                ic_pair = None
                if c1_i and c1_i.opcode == "icmp" and c1_ll not in self.val_vreg and (self.use_counts.get(c1_ll, 0) == 1 or (c2_i and c2_i.opcode == "icmp")):
                    ic_pair = (c1_i, c2_ll)
                elif c2_i and c2_i.opcode == "icmp" and c2_ll not in self.val_vreg and self.use_counts.get(c2_ll, 0) == 1:
                    ic_pair = (c2_i, c1_ll)
                if ic_pair is not None and not _will_produce_gp16(ic_pair[1]):
                    ic_i, other_ll = ic_pair
                    mi1 = re.match(r"^icmp\s+(\w+)\s+i32\s+([^,]+),\s+(.+)$", ic_i.raw_rhs)
                    if mi1:
                        pred, a_s, b_s = mi1.group(1), mi1.group(2).strip(), mi1.group(3).strip()
                        mop_ic, cc_imm, swap = _ICMP_CC_IMM.get(pred, ("ICMP_u32", 117043202, False))
                        mop_and = "ICMP_AND_s32" if mop_ic == "ICMP_s32" else "ICMP_AND_u32"
                        c2_v = self._lower_val(mbb, other_ll)
                        av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                        bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, int(b_s))
                        if swap:
                            av, bv = bv, av
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            mop_and,
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(c2_v, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                        )
                        return v_out
                # Cross-BB i1 (exported gpregs) AND same-BB i1 mask -> ICMP_AND_u32 %cross, 0, 0, 0, %mask, 0, NE
                xbb_pair = None
                if c1_ll in self.exported_vregs and self.val_bb.get(c1_ll, self.cur_bb_idx) != self.cur_bb_idx and c2_i and c2_i.opcode == "xor":
                    xbb_pair = (c1_ll, c2_ll)
                elif c2_ll in self.exported_vregs and self.val_bb.get(c2_ll, self.cur_bb_idx) != self.cur_bb_idx and c1_i and c1_i.opcode == "xor":
                    xbb_pair = (c2_ll, c1_ll)
                if xbb_pair is not None:
                    xb_ll, mask_ll = xbb_pair
                    if self.mf.vreg_classes.get(self.exported_vregs[xb_ll]) == "gpregs":
                        mask_v = self._lower_val(mbb, mask_ll)
                        xb_v = self._lower_val(mbb, xb_ll)
                        z_v = self._emit_mov_imm32(mbb, 0)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "ICMP_AND_u32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(xb_v, "gpregs"), _imm_op(0), _vreg_op(z_v, "gpregs"), _imm_op(0), _vreg_op(mask_v, "gpregs"), _imm_op(0), _imm_op(117151746)],
                        )
                        return v_out

            m8 = re.match(r"^and\s+i8\s+(%\d+),\s+(-?\d+|%\d+)$", inst.raw_rhs)
            if m8:
                a_ll, b_ll = m8.group(1), m8.group(2)
                av = self._lower_val(mbb, a_ll)
                a_rc = self.mf.vreg_classes.get(av, "gp16regs")
                if b_ll.startswith("%"):
                    bv = self._lower_val(mbb, b_ll)
                    b_rc = self.mf.vreg_classes.get(bv, "gp16regs")
                else:
                    byte_v = int(b_ll) & 0xFF
                    splat4 = byte_v | (byte_v << 8) | (byte_v << 16) | (byte_v << 24)
                    if splat4 >= 0x80000000:
                        splat4 -= 0x100000000
                    bv = self.mf.new_vreg("gp16loregs")
                    b_rc = "gp16loregs"
                    self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(bv, b_rc, is_def=True)], [_imm_op(splat4), _imm_op(0), _imm_op(0)])
                v_out = self.mf.new_vreg("gp16loregs")
                self._emit(mbb, "AND_HHH_v4i8", [_vreg_op(v_out, "gp16loregs", is_def=True)], [_vreg_op(av, a_rc), _imm_op(0), _vreg_op(bv, b_rc), _imm_op(0), _imm_op(0)])
                return v_out

            m = re.match(r"^and\s+i32\s+(%\d+),\s+(-?\d+|%\d+)$", inst.raw_rhs)
            if m:
                a_ll, b_ll = m.group(1), m.group(2)
                a_inst = self.fn.inst_by_lhs.get(a_ll)
                if a_inst and a_inst.opcode in ("shl", "lshr") and not b_ll.startswith("%"):
                    ms = re.match(r"^(shl|lshr)\s+(?:(?:nuw|nsw|exact)\s+)*i32\s+(%\d+),\s+(\d+)$", a_inst.raw_rhs)
                    if ms:
                        sh_op = ms.group(1)
                        z_inst = self.fn.inst_by_lhs.get(ms.group(2))
                        sh_amt = int(ms.group(3))
                        mask_val = int(b_ll)
                        src_ll = ms.group(2)
                        if sh_op == "shl" and z_inst and z_inst.opcode == "zext":
                            mz = re.match(r"^zext\s+i16\s+(%\d+)\s+to\s+i32$", z_inst.raw_rhs)
                            if mz:
                                tsrc = self._match_trunc16_src(mz.group(1))
                                if tsrc:
                                    src_ll = tsrc
                        src_v = self._lower_val(mbb, src_ll)
                        mask_v = self._emit_mov_imm32(mbb, mask_val)
                        sh_v = self._emit_mov_imm32(mbb, sh_amt)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "LSHIFT_AND_i32" if sh_op == "shl" else "RSHIFT_AND_i32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(src_v, "gpregs"), _imm_op(0), _vreg_op(sh_v, "gpregs"), _imm_op(0), _vreg_op(mask_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        )
                        return v_out
                if a_inst and a_inst.opcode in ("shl", "lshr") and b_ll.startswith("%"):
                    ms = re.match(r"^(shl|lshr)\s+(?:(?:nuw|nsw|exact)\s+)*i32\s+(%\d+),\s+(%\d+)$", a_inst.raw_rhs)
                    if ms:
                        sh_op, src_ll, amt_ll = ms.group(1), ms.group(2), ms.group(3)
                        mask_v = self._lower_val(mbb, b_ll)
                        amt_v = self._lower_val(mbb, amt_ll)
                        src_v = self._lower_val(mbb, src_ll)
                        mop = "LSHIFT_AND_i32" if sh_op == "shl" else "RSHIFT_AND_i32"
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            mop,
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(src_v, "gpregs"), _imm_op(0), _vreg_op(amt_v, "gpregs"), _imm_op(0), _vreg_op(mask_v, "gpregs"), _imm_op(0), _imm_op(0)],
                        )
                        return v_out
                if not b_ll.startswith("%"):
                    mask_u = int(b_ll) & 0xFFFFFFFF
                    inv = (~mask_u) & 0xFFFFFFFF
                    if inv > 0 and (inv & (inv + 1)) == 0:
                        k = inv.bit_length()
                        base, off = self._decompose_add_const_i32(a_ll)
                        if self._known_trailing_zeros_i32(base) >= k:
                            new_off = (off & mask_u) & 0xFFFFFFFF
                            if new_off >= 0x80000000:
                                new_off -= 0x100000000
                            bv_base = self._lower_val(mbb, base)
                            if new_off == 0:
                                return bv_base
                            imm_v = self._emit_mov_imm32(mbb, new_off)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(mbb, "IADD_u32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(bv_base, "gpregs"), _imm_op(0), _vreg_op(imm_v, "gpregs"), _imm_op(0), _imm_op(0)])
                            return v_out
                if a_ll.startswith("%") and b_ll == "255":
                    v_lo = self._emit_halfreg0_copy(mbb, a_ll)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "U8_TO_U32_XH", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_lo, "gp16regs"), _imm_op(0), _imm_op(0)])
                    return v_out
                if a_ll.startswith("%") and b_ll.startswith("%"):
                    bv = self._lower_val(mbb, b_ll)
                    av = self._lower_val(mbb, a_ll)
                else:
                    av = self._lower_val(mbb, a_ll)
                    bv = self._lower_val(mbb, b_ll) if b_ll.startswith("%") else self._emit_mov_imm32(mbb, int(b_ll))
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "AND_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)])
                return v_out

        if op == "or":
            # Pattern: or i1 %cmp1, %cmp2 -> FCMP_OR_f32 (ValhallDAGToDAGISel TableGen pattern)
            m1 = re.match(r"^or\s+i1\s+(%\d+),\s+(%\d+)$", inst.raw_rhs)
            if m1:
                c1_ll, c2_ll = m1.group(1), m1.group(2)
                c1_i = self.fn.inst_by_lhs.get(c1_ll)
                c2_i = self.fn.inst_by_lhs.get(c2_ll)
                def _can_fold_fcmp_or(fi: Optional[LLInst], ll_name: str) -> bool:
                    if not fi or fi.opcode != "fcmp" or ll_name in self.val_vreg:
                        return False
                    m_chk = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+", fi.raw_rhs)
                    if not m_chk:
                        return False
                    p_chk = m_chk.group(1)
                    has_nn = any(fl in fi.flags for fl in ("nnan", "malinnan"))
                    if not has_nn and p_chk in ("one", "ueq", "uno", "ord"):
                        return False
                    return True

                fc_or_pair = None
                c1_fc = _can_fold_fcmp_or(c1_i, c1_ll)
                c2_fc = _can_fold_fcmp_or(c2_i, c2_ll)
                if c1_fc and c2_fc:
                    if self.use_counts.get(c1_ll, 0) > 1 and self.use_counts.get(c2_ll, 0) == 1:
                        fc_or_pair = (c2_i, c1_ll)
                    else:
                        fc_or_pair = (c1_i, c2_ll)
                elif c1_fc and c2_i and (
                    c2_i.opcode == "or"
                    or (c2_i.opcode == "icmp" and self.use_counts.get(c1_ll, 0) == 1)
                    or (c2_i.opcode == "xor" and c2_i.raw_rhs.endswith(", true"))
                    or (c2_i.opcode == "fcmp" and c2_ll in self.val_vreg and _can_fold_fcmp_or(c2_i, "__chk__"))
                ):
                    fc_or_pair = (c1_i, c2_ll)
                elif c2_fc and c1_i and (
                    c1_i.opcode == "or"
                    or (c1_i.opcode == "icmp" and self.use_counts.get(c2_ll, 0) == 1)
                    or (c1_i.opcode == "xor" and c1_i.raw_rhs.endswith(", true"))
                    or (c1_i.opcode == "fcmp" and c1_ll in self.val_vreg and _can_fold_fcmp_or(c1_i, "__chk__"))
                ):
                    fc_or_pair = (c2_i, c1_ll)
                if fc_or_pair is not None:
                    fc_i, other_ll = fc_or_pair
                    c2_v = self._lower_val(mbb, other_ll)
                    mf1 = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", fc_i.raw_rhs)
                    if mf1:
                        pred, a_s, b_s = mf1.group(1), mf1.group(2).strip(), mf1.group(3).strip()
                        c1_nnan = any(fl in fc_i.flags for fl in ("nnan", "malinnan"))
                        cc_imm, swap = _FCMP_CC_IMM.get(pred, (117043202, False))
                        if pred in ("ole", "ule") and c1_nnan:
                            cc_imm, swap = 117137410, False
                        elif pred in ("oge", "uge") and c1_nnan:
                            cc_imm, swap = 117041154, False
                        elif pred in ("one", "une") and c1_nnan:
                            cc_imm, swap = 117151746, False
                        av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                        bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                        if swap:
                            av, bv = bv, av
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FCMP_OR_f32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(c2_v, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                        )
                        return v_out
                ic_or_pair = None
                if c1_i and c1_i.opcode == "icmp" and c1_ll not in self.val_vreg and (self.use_counts.get(c1_ll, 0) == 1 or (c2_i and c2_i.opcode == "icmp")):
                    ic_or_pair = (c1_i, c2_ll)
                elif c2_i and c2_i.opcode == "icmp" and c2_ll not in self.val_vreg and self.use_counts.get(c2_ll, 0) == 1:
                    ic_or_pair = (c2_i, c1_ll)
                if ic_or_pair is not None:
                    ic_i, other_ll = ic_or_pair
                    mi1 = re.match(r"^icmp\s+(\w+)\s+i32\s+([^,]+),\s+(.+)$", ic_i.raw_rhs)
                    if mi1:
                        pred, a_s, b_s = mi1.group(1), mi1.group(2).strip(), mi1.group(3).strip()
                        mop_ic, cc_imm, swap = _ICMP_CC_IMM.get(pred, ("ICMP_u32", 117010434, False))
                        mop_or = "ICMP_OR_s32" if mop_ic == "ICMP_s32" else "ICMP_OR_u32"
                        c2_v = self._lower_val(mbb, other_ll)
                        av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                        bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, int(b_s))
                        if swap:
                            av, bv = bv, av
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            mop_or,
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(c2_v, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                        )
                        return v_out
                # Pattern: or i1 %phi16, %cmp32 (or xor i1 %phi16, true) -> ICMP_OR_HHHH_v2u16
                def _is_i16_bool(ll_s: str) -> tuple[Optional[str], int]:
                    inst_s = self.fn.inst_by_lhs.get(ll_s)
                    if inst_s and inst_s.opcode == "xor":
                        mx = re.match(r"^xor\s+i1\s+(%\d+),\s+true$", inst_s.raw_rhs)
                        if mx and mx.group(1) in self.exported_vregs and self.mf.vreg_classes.get(self.exported_vregs[mx.group(1)]) in ("gp16regs", "gp16loregs"):
                            return mx.group(1), 117010434  # EQ 0
                    if ll_s in self.exported_vregs and self.mf.vreg_classes.get(self.exported_vregs[ll_s]) in ("gp16regs", "gp16loregs"):
                        return ll_s, 117151746  # NE 0
                    return None, 0
                b16_ll, b16_cc = _is_i16_bool(c1_ll)
                other_ll = c2_ll
                if b16_ll is None:
                    b16_ll, b16_cc = _is_i16_bool(c2_ll)
                    other_ll = c1_ll
                if b16_ll is not None:
                    b16_v = self._lower_val(mbb, b16_ll)
                    b16_rc = self.mf.vreg_classes.get(b16_v, "gp16regs")
                    other_v = self._lower_val(mbb, other_ll)
                    other_rc = self.mf.vreg_classes.get(other_v, "gpregs")
                    if other_rc == "gpregs":
                        other_h = self.mf.new_vreg("gp16loregs")
                        self._emit(mbb, "COPY", [_vreg_op(other_h, "gp16loregs", is_def=True)], [_vreg_op(other_v, "gpregs", subreg="halfreg_0")])
                    else:
                        other_h = other_v
                    z16 = self.mf.new_vreg("gp16regs")
                    self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(z16, "gp16regs", is_def=True)], [_imm_op(0), _imm_op(0), _imm_op(0)])
                    v_out = self.mf.new_vreg("gp16loregs")
                    self._emit(
                        mbb,
                        "ICMP_OR_HHHH_v2u16",
                        [_vreg_op(v_out, "gp16loregs", is_def=True)],
                        [_vreg_op(b16_v, b16_rc), _imm_op(0), _vreg_op(z16, "gp16regs"), _imm_op(0), _vreg_op(other_h, "gp16loregs"), _imm_op(0), _imm_op(b16_cc)],
                    )
                    return v_out

        if op == "xor":
            mx1 = re.match(r"^xor\s+i1\s+(%\d+),\s+true$", inst.raw_rhs)
            if mx1:
                src_ll = mx1.group(1)
                src_i = self.fn.inst_by_lhs.get(src_ll)
                if src_i and src_i.opcode in ("fcmp", "icmp") and self.val_bb.get(src_ll) == self.cur_bb_idx:
                    v_inv, br_cc = self._lower_inverted_br_cond(mbb, src_ll, self.cur_bb_idx)
                    if br_cc == 0:
                        return v_inv
                if src_i and src_i.opcode in ("fcmp", "icmp") and (src_ll in self.val_vreg or src_ll in self.sunk_vals):
                    sv = self._lower_val(mbb, src_ll)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "NOT_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)])
                    return v_out

        if op == "fneg":
            m = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", inst.raw_rhs)
            if m:
                src_ll = m.group(1)
                src_inst = self.fn.inst_by_lhs.get(src_ll)
                # DAGCombiner::visitFNEG: fneg(fneg(x)) -> x
                if src_inst and src_inst.opcode == "fneg":
                    mi_fn = re.match(r"^fneg\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+)$", src_inst.raw_rhs)
                    if mi_fn:
                        return self._lower_val(mbb, mi_fn.group(1))
                v_nfm = self._try_fold_negated_fmul(mbb, src_ll)
                if v_nfm is not None:
                    return v_nfm
                if src_ll in self._bb_fneg_cache:
                    return self._bb_fneg_cache[src_ll][0]
                if self._can_cheaply_negate_f32(src_ll):
                    v_neg = self._lower_negated_f32(mbb, src_ll)
                    self._bb_fneg_cache[src_ll] = (v_neg, mbb.instrs[-1])
                    return v_neg
                sv = self._lower_val(mbb, src_ll)
                new_fl = _mir_flags(inst.flags)
                cached = self._bb_fneg_cache.get(sv)
                if cached is not None:
                    v_c, mi_c = cached
                    mi_c.flags = [f for f in mi_c.flags if f in new_fl]
                    return v_c
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "FNEG_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)], flags=new_fl)
                self._bb_fneg_cache[sv] = (v_out, mbb.instrs[-1])
                return v_out

        if op in ("add", "sub", "mul", "or", "xor", "fadd", "fsub", "fmul"):
            m = re.match(r"^(?:add|sub|mul|or|xor|fadd|fsub|fmul)\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(?:i32|float)\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                a_s, b_s = m.group(1).strip(), m.group(2).strip()
                if op == "fmul" and a_s.startswith("%") and not b_s.startswith("%") and _float_to_u32(b_s) == 0x40000000:
                    av = self._lower_val(mbb, a_s)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "FADD_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(av, "gpregs"), _imm_op(0), _imm_op(0)],
                        flags=_mir_flags(inst.flags),
                    )
                    return v_out
                if op == "fmul" and a_s.startswith("%") and not b_s.startswith("%") and self._can_cheaply_negate_f32(a_s):
                    av = self._lower_negated_f32(mbb, a_s)
                    neg_c = (_float_to_u32(b_s) ^ 0x80000000) & 0xFFFFFFFF
                    if neg_c >= 0x80000000:
                        neg_c -= 0x100000000
                    bv = self._emit_mov_imm32(mbb, neg_c, is_fp=True)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "FMUL_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)],
                        flags=_mir_flags(inst.flags),
                    )
                    return v_out
                if op == "xor" and a_s.startswith("%") and b_s == "-1":
                    av = self._lower_val(mbb, a_s)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(mbb, "NOT_i32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(av, "gpregs"), _imm_op(0), _imm_op(0)])
                    return v_out
                if op == "fadd" and "contract" in inst.flags and a_s.startswith("%"):
                    a_i = self.fn.inst_by_lhs.get(a_s)
                    if a_i and a_i.opcode == "fmul" and "contract" in a_i.flags:
                        mm = re.match(r"^fmul\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+([^,]+),\s+(.+)$", a_i.raw_rhs)
                        if mm:
                            m_a, m_b = mm.group(1).strip(), mm.group(2).strip()
                            cv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                            bv = self._lower_val(mbb, m_b) if m_b.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(m_b), is_fp=True)
                            av = self._lower_val(mbb, m_a) if m_a.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(m_a), is_fp=True)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FMA_f32",
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _vreg_op(cv, "gpregs"), _imm_op(0), _imm_op(0)],
                                flags=_mir_flags(inst.flags),
                            )
                            return v_out
                if op == "add" and a_s.startswith("%") and b_s.startswith("%"):
                    # DAGCombiner::visitADD: add(X, zext(setcc)) -> sub(X, setcc)
                    for z_cand, x_other in ((a_s, b_s), (b_s, a_s)):
                        zi = self.fn.inst_by_lhs.get(z_cand)
                        if (
                            zi and zi.opcode == "zext"
                            and self.val_bb.get(z_cand, self.cur_bb_idx) == self.cur_bb_idx
                            and self.use_counts.get(z_cand, 0) == 1
                        ):
                            mz1 = re.match(r"^zext\s+i1\s+(%\d+)\s+to\s+i32$", zi.raw_rhs)
                            if mz1:
                                sc_ll = mz1.group(1)
                                sc_i = self.fn.inst_by_lhs.get(sc_ll)
                                if sc_i and sc_i.opcode in ("icmp", "fcmp"):
                                    sc_v = self._lower_val(mbb, sc_ll)
                                    x_v = self._lower_val(mbb, x_other)
                                    v_out = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb,
                                        "ISUB_u32",
                                        [_vreg_op(v_out, "gpregs", is_def=True)],
                                        [_vreg_op(x_v, "gpregs"), _imm_op(0), _vreg_op(sc_v, "gpregs"), _imm_op(0), _imm_op(0)],
                                    )
                                    return v_out
                if op == "sub" and a_s == "0" and b_s.startswith("%"):
                    bi_sub = self.fn.inst_by_lhs.get(b_s)
                    if bi_sub and bi_sub.opcode == "lshr":
                        m_lshr31 = re.match(r"^lshr\s+(?:exact\s+)?i32\s+(%\d+),\s+31$", bi_sub.raw_rhs)
                        if m_lshr31:
                            xv = self._lower_val(mbb, m_lshr31.group(1))
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "ICMP_s32",
                                [_vreg_op(v_out, "gpregs", is_def=True)],
                                [_vreg_op(xv, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(117143554)],
                            )
                            return v_out
                    if bi_sub and bi_sub.opcode == "sext":
                        m_sx1 = re.match(r"^sext\s+i1\s+(%\d+)\s+to\s+i32$", bi_sub.raw_rhs)
                        if m_sx1:
                            ci_s = self.fn.inst_by_lhs.get(m_sx1.group(1))
                            if ci_s and ci_s.opcode == "icmp":
                                m_slt0 = re.match(r"^icmp\s+slt\s+i32\s+(%\d+),\s+0$", ci_s.raw_rhs)
                                if m_slt0:
                                    xv = self._lower_val(mbb, m_slt0.group(1))
                                    v_out = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb,
                                        "ICMP_s32",
                                        [_vreg_op(v_out, "gpregs", is_def=True)],
                                        [_vreg_op(xv, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(227329)],
                                    )
                                    return v_out
                if op == "or" and a_s.startswith("%"):
                    # DAGCombiner::reassociateOpsCommutative (0x260ba00) on OR:
                    # (a) or(or(A, or(Y, C1)), C2) -> or(or(Y, A), C1|C2) (folding C1+C2 when disjoint)
                    # (b) or(X, or(Y, C1)) -> or(or(Y, X), C1) BEFORE or->add conversion.
                    def _match_same_bb_or(v_ll: str) -> Optional[tuple[str, str]]:
                        if (
                            not v_ll.startswith("%")
                            or v_ll in self.val_vreg
                            or v_ll in self.exported_vregs
                            or self.val_bb.get(v_ll, -1) != self.cur_bb_idx
                            or self.use_counts.get(v_ll, 0) != 1
                        ):
                            return None
                        vi = self.fn.inst_by_lhs.get(v_ll)
                        if vi and vi.opcode == "or":
                            mo = re.match(r"^or\s+i32\s+([^,]+),\s+(.+)$", vi.raw_rhs)
                            if mo:
                                return mo.group(1).strip(), mo.group(2).strip()
                        return None
                    if not b_s.startswith("%"):
                        c2 = int(b_s) & 0xFFFFFFFF
                        inner = _match_same_bb_or(a_s)
                        if inner is not None:
                            ia, ib = inner
                            # Check if either side is a single-use same-BB or(Y, C1)
                            sub_pair = None
                            if ib.startswith("%"):
                                sub_b = _match_same_bb_or(ib)
                                if sub_b is not None and sub_b[0].startswith("%") and not sub_b[1].startswith("%"):
                                    sub_pair = (sub_b[0], ia, int(sub_b[1]) & 0xFFFFFFFF)
                            if sub_pair is None and ia.startswith("%"):
                                sub_a = _match_same_bb_or(ia)
                                if sub_a is not None and sub_a[0].startswith("%") and not sub_a[1].startswith("%"):
                                    sub_pair = (sub_a[0], ib, int(sub_a[1]) & 0xFFFFFFFF)
                            if sub_pair is not None:
                                y_s, x_s, c1 = sub_pair
                                c_comb = (c1 | c2) & 0xFFFFFFFF
                                if c_comb >= 0x80000000:
                                    c_comb -= 0x100000000
                                yv = self._lower_val(mbb, y_s)
                                xv = self._lower_val(mbb, x_s)
                                kz_y = self._known_zero_i32(y_s)
                                kz_x = self._known_zero_i32(x_s)
                                inner_op = "IADD_u32" if (((~kz_y) & (~kz_x)) & 0xFFFFFFFF) == 0 else "OR_i32"
                                v_mid = self.mf.new_vreg("gpregs")
                                self._emit(mbb, inner_op, [_vreg_op(v_mid, "gpregs", is_def=True)], [_vreg_op(yv, "gpregs"), _imm_op(0), _vreg_op(xv, "gpregs"), _imm_op(0), _imm_op(0)])
                                kz_mid = kz_y & kz_x
                                outer_op = "IADD_u32" if (((~kz_mid) & (c_comb & 0xFFFFFFFF)) & 0xFFFFFFFF) == 0 else "OR_i32"
                                cv = self._emit_mov_imm32(mbb, c_comb)
                                v_out = self.mf.new_vreg("gpregs")
                                self._emit(mbb, outer_op, [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_mid, "gpregs"), _imm_op(0), _vreg_op(cv, "gpregs"), _imm_op(0), _imm_op(0)])
                                return v_out
                    elif b_s.startswith("%"):
                        sub_b = _match_same_bb_or(b_s)
                        if sub_b is not None and sub_b[0].startswith("%") and not sub_b[1].startswith("%"):
                            y_s, c1_s = sub_b
                            c1 = int(c1_s)
                            yv = self._lower_val(mbb, y_s)
                            xv = self._lower_val(mbb, a_s)
                            kz_y = self._known_zero_i32(y_s)
                            kz_x = self._known_zero_i32(a_s)
                            inner_op = "IADD_u32" if (((~kz_y) & (~kz_x)) & 0xFFFFFFFF) == 0 else "OR_i32"
                            v_mid = self.mf.new_vreg("gpregs")
                            self._emit(mbb, inner_op, [_vreg_op(v_mid, "gpregs", is_def=True)], [_vreg_op(yv, "gpregs"), _imm_op(0), _vreg_op(xv, "gpregs"), _imm_op(0), _imm_op(0)])
                            kz_mid = kz_y & kz_x
                            outer_op = "IADD_u32" if (((~kz_mid) & (c1 & 0xFFFFFFFF)) & 0xFFFFFFFF) == 0 else "OR_i32"
                            cv = self._emit_mov_imm32(mbb, c1)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(mbb, outer_op, [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_mid, "gpregs"), _imm_op(0), _vreg_op(cv, "gpregs"), _imm_op(0), _imm_op(0)])
                            return v_out
                if op == "add" and a_s.startswith("%") and not b_s.startswith("%"):
                    base, off = self._decompose_add_const_i32(a_s)
                    if base != a_s:
                        total = (off + int(b_s)) & 0xFFFFFFFF
                        if total >= 0x80000000:
                            total -= 0x100000000
                        bv_base = self._lower_val(mbb, base)
                        if total == 0:
                            return bv_base
                        add_fl: list[str] = []
                        a_inst_chk = self.fn.inst_by_lhs.get(a_s)
                        if a_inst_chk and a_inst_chk.opcode == "and":
                            ma_chk = re.match(r"^and\s+i32\s+(%\d+),\s+(-?\d+)$", a_inst_chk.raw_rhs)
                            if ma_chk:
                                inner_a = self.fn.inst_by_lhs.get(ma_chk.group(1))
                                if inner_a and inner_a.opcode == "add":
                                    mia = re.match(r"^add\s+(?:(?:nuw|nsw)\s+)*i32\s+(%\d+),\s+(-?\d+)$", inner_a.raw_rhs)
                                    if mia and mia.group(1) == base and int(mia.group(2)) == total:
                                        add_fl = _mir_flags(inner_a.flags)
                        imm_v = self._emit_mov_imm32(mbb, total)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(mbb, "IADD_u32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(bv_base, "gpregs"), _imm_op(0), _vreg_op(imm_v, "gpregs"), _imm_op(0), _imm_op(0)], flags=add_fl)
                        return v_out
                if op == "add" and a_s.startswith("%") and b_s.startswith("%"):
                    b_inst = self.fn.inst_by_lhs.get(b_s)
                    if b_inst and b_inst.opcode == "sub" and self.use_counts.get(b_s, 0) == 1:
                        msub = re.match(r"^sub\s+(?:(?:nuw|nsw)\s+)*i32\s+(-?\d+),\s+(%\d+)$", b_inst.raw_rhs)
                        if msub:
                            c_imm, c_sub = int(msub.group(1)), msub.group(2)
                            av = self._lower_val(mbb, a_s)
                            cv = self._lower_val(mbb, c_sub)
                            v_sub = self.mf.new_vreg("gpregs")
                            self._emit(mbb, "ISUB_u32", [_vreg_op(v_sub, "gpregs", is_def=True)], [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(cv, "gpregs"), _imm_op(0), _imm_op(0)])
                            v_imm = self._emit_mov_imm32(mbb, c_imm)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(mbb, "IADD_u32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_sub, "gpregs"), _imm_op(0), _vreg_op(v_imm, "gpregs"), _imm_op(0), _imm_op(0)])
                            return v_out
                    if b_inst and b_inst.opcode == "add" and self.use_counts.get(b_s, 0) == 1 and self.val_bb.get(b_s, self.cur_bb_idx) == self.cur_bb_idx:
                        madd = re.match(r"^add\s+(?:(?:nuw|nsw)\s+)*i32\s+(%\d+),\s+(-?\d+)$", b_inst.raw_rhs)
                        if madd:
                            c_x, c_imm = madd.group(1), int(madd.group(2))
                            xv = self._lower_val(mbb, c_x)
                            av = self._lower_val(mbb, a_s)
                            v_add = self.mf.new_vreg("gpregs")
                            self._emit(mbb, "IADD_u32", [_vreg_op(v_add, "gpregs", is_def=True)], [_vreg_op(xv, "gpregs"), _imm_op(0), _vreg_op(av, "gpregs"), _imm_op(0), _imm_op(0)])
                            v_imm = self._emit_mov_imm32(mbb, c_imm)
                            v_out = self.mf.new_vreg("gpregs")
                            self._emit(mbb, "IADD_u32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_add, "gpregs"), _imm_op(0), _vreg_op(v_imm, "gpregs"), _imm_op(0), _imm_op(0)])
                            return v_out

                if op == "fsub" and b_s.startswith("%"):
                    v_nfm = self._try_fold_negated_fmul(mbb, b_s)
                    if v_nfm is None and b_s in self._bb_fneg_cache:
                        v_nfm = self._bb_fneg_cache[b_s][0]
                    if v_nfm is None and self._can_cheaply_negate_f32(b_s):
                        v_nfm = self._lower_negated_f32(mbb, b_s)
                        self._bb_fneg_cache[b_s] = (v_nfm, mbb.instrs[-1])
                    if v_nfm is not None:
                        av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FADD_f32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(v_nfm, "gpregs"), _imm_op(0), _imm_op(0)],
                            flags=_mir_flags(inst.flags),
                        )
                        return v_out
                if (
                    op == "fadd"
                    and "float" in inst.raw_rhs
                    and "nsz" in inst.flags
                    and self._can_cheaply_negate_f32(a_s)
                    and self.fn.inst_by_lhs[a_s].opcode != "fneg"
                ):
                    # DAGCombiner::visitFADD: fold FADD(X, Y) -> FSUB(Y, -X) when
                    # getNegatedExpression(X) has Cost == Cheaper (0). Valhall then
                    # expands FSUB(Y, -X) -> FADD(Y, FNEG(-X)) (no FMF on FNEG).
                    av = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                    neg_a = self._lower_negated_f32(mbb, a_s)
                    bv = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "FNEG_f32",
                        [_vreg_op(bv, "gpregs", is_def=True)],
                        [_vreg_op(neg_a, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                    if not b_s.startswith("%"):
                        av, bv = bv, av
                elif (
                    op == "fadd"
                    and "float" in inst.raw_rhs
                    and "nsz" in inst.flags
                    and self._can_cheaply_negate_f32(b_s)
                    and self.fn.inst_by_lhs[b_s].opcode != "fneg"
                ):
                    # DAGCombiner::visitFADD: fold FADD(X, Y) -> FSUB(X, -Y) when
                    # getNegatedExpression(Y) has Cost == Cheaper (0).
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                    neg_b = self._lower_negated_f32(mbb, b_s)
                    bv = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "FNEG_f32",
                        [_vreg_op(bv, "gpregs", is_def=True)],
                        [_vreg_op(neg_b, "gpregs"), _imm_op(0), _imm_op(0)],
                    )
                elif op in ("add", "fadd", "sub", "fsub", "mul", "fmul", "or", "xor") and a_s.startswith("%") and b_s.startswith("%"):
                    ai_o = self.fn.inst_by_lhs.get(a_s)
                    bi_o = self.fn.inst_by_lhs.get(b_s)
                    if op == "fmul" and (
                        (ai_o and ai_o.opcode == "extractelement")
                        or (ai_o and ai_o.opcode == "call" and ai_o.intrinsic == "llvm.fma.f32")
                    ) and bi_o and (
                        bi_o.opcode == "fneg"
                        or (bi_o.opcode == "call" and (bi_o.intrinsic or "").startswith("llvm.bifrost.ld.var.sys"))
                        or (bi_o.opcode == "call" and (bi_o.intrinsic or "").startswith("llvm.bifrost.ld.uniform"))
                    ):
                        av = self._lower_val(mbb, a_s)
                        bv = self._lower_val(mbb, b_s)
                    else:
                        bv = self._lower_val(mbb, b_s)
                        av = self._lower_val(mbb, a_s)
                else:
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s) if op.startswith("f") else int(a_s), is_fp=op.startswith("f"))
                    bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s) if op.startswith("f") else int(b_s), is_fp=op.startswith("f"))
                if op.startswith("f"):
                    flags = _mir_flags(inst.flags)
                elif op == "add" and ("nuw" in inst.flags or "nsw" in inst.flags):
                    # DAGCombiner::visitADD converts ADD(X, C) -> OR(X, C) when
                    # haveNoCommonBitsSet(X, C), dropping nuw/nsw before Valhall
                    # re-selects OR -> IADD_u32.
                    # SelectionDAG computeKnownBits is per-basic-block: only
                    # inspect same-BB defs for haveNoCommonBitsSet.
                    def _same_bb_tz(v_ll: str) -> int:
                        ai_t = self.fn.inst_by_lhs.get(v_ll)
                        if not ai_t or self.val_bb.get(v_ll, self.cur_bb_idx) != self.cur_bb_idx:
                            return 0
                        return self._known_trailing_zeros_i32(v_ll)
                    no_common = (
                        a_s.startswith("%")
                        and not b_s.startswith("%")
                        and (int(b_s) & 0xFFFFFFFF) < (1 << _same_bb_tz(a_s))
                    )
                    # Also drop nuw/nsw when LHS is a same-BB LSHIFT_AND (and(shl, mask))
                    # folded by Valhall DAG combine into a rebuilt ADD without flags.
                    if not no_common and a_s.startswith("%") and not b_s.startswith("%"):
                        ai_l = self.fn.inst_by_lhs.get(a_s)
                        if ai_l and ai_l.opcode == "and" and self.val_bb.get(a_s, self.cur_bb_idx) == self.cur_bb_idx:
                            ma_l = re.match(r"^and\s+i32\s+(%\d+),\s+\d+$", ai_l.raw_rhs)
                            if ma_l:
                                sh_i = self.fn.inst_by_lhs.get(ma_l.group(1))
                                if sh_i and sh_i.opcode == "shl" and self.val_bb.get(ma_l.group(1), self.cur_bb_idx) == self.cur_bb_idx:
                                    no_common = True
                    flags = [] if no_common else _mir_flags(inst.flags)
                elif op == "sub" and ("nuw" in inst.flags or "nsw" in inst.flags):
                    flags = _mir_flags(inst.flags)
                elif op == "mul" and ("nuw" in inst.flags or "nsw" in inst.flags):
                    # SimplifyDemandedBits drops nuw/nsw on mul when only used by shl >= 16
                    drop_wrap = False
                    if inst.lhs and self.use_counts.get(inst.lhs, 0) == 1:
                        for ui in self.fn.blocks[self.cur_bb_idx].insts:
                            if ui.opcode == "shl" and re.match(rf"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+{re.escape(inst.lhs)},\s+16$", ui.raw_rhs):
                                drop_wrap = True
                                break
                    flags = [] if drop_wrap else _mir_flags(inst.flags)
                else:
                    flags = []
                if op == "fsub":
                    # Valhall ISA has no FSUB_f32: lower fsub(a, b) -> FADD_f32(a, FNEG_f32(b))
                    # or FADD_f32(a, MOV_IMM_i32(-b)) for constant b.
                    if not b_s.startswith("%"):
                        neg_bits = (_float_to_u32(b_s) ^ 0x80000000) & 0xFFFFFFFF
                        bv_neg = self._emit_mov_imm32(mbb, neg_bits, is_fp=True)
                    else:
                        cached = self._bb_fneg_cache.get(bv)
                        if cached is not None:
                            bv_neg, mi_c = cached
                            mi_c.flags = []
                        else:
                            bv_neg = self.mf.new_vreg("gpregs")
                            self._emit(
                                mbb,
                                "FNEG_f32",
                                [_vreg_op(bv_neg, "gpregs", is_def=True)],
                                [_vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)],
                            )
                            self._bb_fneg_cache[bv] = (bv_neg, mbb.instrs[-1])
                    lhs_add, rhs_add = (bv_neg, av) if (not a_s.startswith("%") and b_s.startswith("%")) else (av, bv_neg)
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "FADD_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(lhs_add, "gpregs"), _imm_op(0), _vreg_op(rhs_add, "gpregs"), _imm_op(0), _imm_op(0)],
                        flags=flags,
                    )
                    return v_out
                mir_op = {
                    "add": "IADD_u32",
                    "sub": "ISUB_u32",
                    "mul": "IMUL_u32",
                    "or": "IADD_u32" if (op == "or" and (((~self._known_zero_i32(a_s)) & (~self._known_zero_i32(b_s))) & 0xFFFFFFFF) == 0) else "OR_i32",
                    "xor": "XOR_i32",
                    "fadd": "FADD_f32",
                    "fmul": "FMUL_f32",
                }[op]
                if op == "fadd":
                    # DAGCombiner::visitFADD: fadd(fneg(x), y) -> fsub(y, x) -> FADD_f32(y, fneg(x))
                    def _is_fneg_def(v_id: int) -> bool:
                        for mi_c in reversed(mbb.instrs):
                            if mi_c.defs and mi_c.defs[0].vreg == v_id:
                                return mi_c.opcode == "FNEG_f32"
                        return False
                    if b_s.startswith("%") and _is_fneg_def(av) and not _is_fneg_def(bv):
                        av, bv = bv, av
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    mir_op,
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)],
                    flags=flags,
                )
                return v_out

        if op in ("or", "and", "xor"):
            m_b1 = re.match(r"^(or|and|xor)\s+i(?:1|8|16)\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m_b1:
                bop, a_s, b_s = m_b1.group(1), m_b1.group(2).strip(), m_b1.group(3).strip()
                av = self._lower_val(mbb, a_s)
                bv = self._lower_val(mbb, b_s)
                def _widen16_to_32(v: int) -> int:
                    rc = self.mf.vreg_classes.get(v, "gpregs")
                    if rc in ("gp16regs", "gp16loregs"):
                        w = self.mf.new_vreg("gpregs")
                        imp1 = self.mf.new_vreg("gp16regs")
                        imp2 = self.mf.new_vreg("gp16regs")
                        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(imp1, "gp16regs", is_def=True)], [])
                        self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(imp2, "gp16regs", is_def=True)], [])
                        self._emit(
                            mbb,
                            "REG_SEQUENCE",
                            [_vreg_op(w, "gpregs", is_def=True)],
                            [_vreg_op(v, rc), _subreg_op("halfreg_0"), _vreg_op(imp1, "gp16regs"), _subreg_op("halfreg_1")],
                        )
                        return w
                    return v
                av = _widen16_to_32(av)
                bv = _widen16_to_32(bv)
                mop_b = {"or": "OR_i32", "and": "AND_i32", "xor": "XOR_i32"}[bop]
                v_out = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    mop_b,
                    [_vreg_op(v_out, "gpregs", is_def=True)],
                    [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op == "insertelement":
            # General insertelement chain supporting <N x T> with SSA/constant elements and undef/constant-vector base
            m_hdr = re.match(r"^insertelement\s+<(\d+)\s+x\s+(\S+)>\s+", inst.raw_rhs)
            if m_hdr:
                vec_n = int(m_hdr.group(1))
                elem_ty = m_hdr.group(2)
                lanes_g: dict[int, str] = {}
                base_vec_str: Optional[str] = None
                cur_g: Optional[LLInst] = inst
                while cur_g and cur_g.opcode == "insertelement":
                    # Parse: insertelement <N x T> <vec>, <T> <elem>, i64 <idx>
                    rest = cur_g.raw_rhs[len(f"insertelement <{vec_n} x {elem_ty}>"):].strip()
                    parts_g = _split_top_level_commas(rest)
                    if len(parts_g) != 3:
                        break
                    prev_v = parts_g[0].strip()
                    _, elem_v = _strip_type_prefix(parts_g[1].strip())
                    _, idx_s = _strip_type_prefix(parts_g[2].strip())
                    lane_idx = int(idx_s)
                    if lane_idx not in lanes_g:
                        lanes_g[lane_idx] = elem_v
                    if prev_v.startswith("%"):
                        cur_g = self.fn.inst_by_lhs.get(prev_v)
                    else:
                        base_vec_str = prev_v
                        cur_g = None
                # Fill remaining lanes from constant vector base if present
                if base_vec_str:
                    if base_vec_str == "zeroinitializer":
                        for li in range(vec_n):
                            lanes_g.setdefault(li, "0.0" if elem_ty in ("float", "half") else "0")
                    elif base_vec_str in ("undef", "poison"):
                        for li in range(vec_n):
                            lanes_g.setdefault(li, "undef")
                    elif base_vec_str.startswith("<") and base_vec_str.endswith(">"):
                        inner = _split_top_level_commas(base_vec_str[1:-1])
                        for li, item in enumerate(inner):
                            _, iv = _strip_type_prefix(item.strip())
                            lanes_g.setdefault(li, iv)
                if len(lanes_g) == vec_n:
                    if elem_ty in ("float", "i32") and vec_n in (2, 3, 4):
                        out_rc = {2: "gp64regs", 3: "gp96regs", 4: "gp128regs"}[vec_n]
                        if vec_n == 4:
                            def _extract_v2_pair(l0: str, l1: str) -> Optional[str]:
                                i0 = self.fn.inst_by_lhs.get(l0) if l0.startswith("%") else None
                                i1 = self.fn.inst_by_lhs.get(l1) if l1.startswith("%") else None
                                if not (i0 and i1 and i0.opcode == "extractelement" and i1.opcode == "extractelement"):
                                    return None
                                m0 = re.match(rf"^extractelement\s+<(2|4) x {elem_ty}>\s+(%\d+),\s+i\d+\s+0$", i0.raw_rhs)
                                m1 = re.match(rf"^extractelement\s+<(2|4) x {elem_ty}>\s+(%\d+),\s+i\d+\s+1$", i1.raw_rhs)
                                if m0 and m1 and m0.group(2) == m1.group(2):
                                    vec_ll = m0.group(2)
                                    if m0.group(1) == "2" or self._demanded_vector_width(vec_ll) == 2:
                                        return vec_ll
                                return None
                            p01 = _extract_v2_pair(lanes_g[0], lanes_g[1])
                            p23 = _extract_v2_pair(lanes_g[2], lanes_g[3])
                            if p01 is not None and p23 is not None:
                                v23 = self._lower_val(mbb, p23)
                                v01 = self._lower_val(mbb, p01)
                                v_out = self.mf.new_vreg("gp128regs")
                                self._emit(
                                    mbb,
                                    "REG_SEQUENCE",
                                    [_vreg_op(v_out, "gp128regs", is_def=True)],
                                    [_vreg_op(v01, "gp64regs"), _subreg_op("subreg_01"), _vreg_op(v23, "gp64regs"), _subreg_op("subreg_23")],
                                )
                                return v_out
                        lane_vregs: dict[int, int] = {}
                        for li in range(vec_n - 1, -1, -1):
                            ev = lanes_g[li]
                            if ev.startswith("%"):
                                lane_vregs[li] = self._lower_val(mbb, ev)
                            elif ev in ("undef", "poison"):
                                vu = self.mf.new_vreg("gpregs")
                                self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(vu, "gpregs", is_def=True)], [])
                                lane_vregs[li] = vu
                            elif elem_ty == "float":
                                lane_vregs[li] = self._emit_mov_imm32(mbb, _float_to_u32(ev), is_fp=True)
                            else:
                                lane_vregs[li] = self._emit_mov_imm32(mbb, int(ev) & 0xFFFFFFFF)
                        v_out = self.mf.new_vreg(out_rc)
                        ops: list[MachineOperand] = []
                        for li in range(vec_n):
                            ops.append(_vreg_op(lane_vregs[li], "gpregs"))
                            ops.append(_subreg_op(f"subreg_{li}"))
                        self._emit(mbb, "REG_SEQUENCE", [_vreg_op(v_out, out_rc, is_def=True)], ops)
                        return v_out
                    if elem_ty in ("i16", "half") and vec_n == 2:
                        def _lower_16_lane(tok: str) -> tuple[int, str]:
                            tok = tok.strip()
                            if tok.startswith("%"):
                                v = self._lower_val(mbb, tok)
                                rc = self.mf.vreg_classes.get(v, "gp16regs")
                                if rc == "gpregs":
                                    hv = self.mf.new_vreg("gp16regs")
                                    self._emit(mbb, "COPY", [_vreg_op(hv, "gp16regs", is_def=True)], [_vreg_op(v, "gpregs", subreg="halfreg_0")])
                                    return hv, "gp16regs"
                                return v, rc
                            if tok in ("undef", "poison"):
                                v = self.mf.new_vreg("gp16regs")
                                self._emit(mbb, "IMPLICIT_DEF", [_vreg_op(v, "gp16regs", is_def=True)], [])
                                return v, "gp16regs"
                            u16 = _half_to_u16(tok) if elem_ty == "half" else (int(tok) & 0xFFFF)
                            splat = u16 | (u16 << 16)
                            if splat >= 0x80000000:
                                splat -= 0x100000000
                            ckey = ("lane16_splat", splat)
                            if ckey in self.imm32_vreg:
                                v = self.imm32_vreg[ckey]
                                return v, self.mf.vreg_classes.get(v, "gp16regs")
                            v = self.mf.new_vreg("gp16regs")
                            self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(v, "gp16regs", is_def=True)], [_imm_op(splat), _imm_op(0), _imm_op(0)])
                            self.imm32_vreg[ckey] = v
                            return v, "gp16regs"
                        v1, rc1 = _lower_16_lane(lanes_g[1])
                        v0, rc0 = _lower_16_lane(lanes_g[0])
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "REG_SEQUENCE",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(v0, rc0), _subreg_op("halfreg_0"), _vreg_op(v1, rc1), _subreg_op("halfreg_1")],
                        )
                        return v_out

        if op in ("mul", "add", "sub"):
            m16 = re.match(rf"^{op}\s+(?:(?:nuw|nsw)\s+)*i16\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m16:
                def _lower_i16_arith_op(tok: str) -> tuple[int, str]:
                    tok = tok.strip()
                    if tok.startswith("%"):
                        v = self._lower_val(mbb, tok)
                        rc = self.mf.vreg_classes.get(v, "gp16regs")
                        if rc == "gpregs":
                            hv = self.mf.new_vreg("gp16regs")
                            self._emit(mbb, "COPY", [_vreg_op(hv, "gp16regs", is_def=True)], [_vreg_op(v, "gpregs", subreg="halfreg_0")])
                            return hv, "gp16regs"
                        return v, rc
                    u16 = int(tok) & 0xFFFF
                    splat = u16 | (u16 << 16)
                    if splat >= 0x80000000:
                        splat -= 0x100000000
                    ckey = ("i16_splat", splat)
                    if ckey in self.imm32_vreg:
                        v = self.imm32_vreg[ckey]
                        return v, self.mf.vreg_classes.get(v, "gp16regs")
                    v = self.mf.new_vreg("gp16regs")
                    self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(v, "gp16regs", is_def=True)], [_imm_op(splat), _imm_op(0), _imm_op(0)])
                    self.imm32_vreg[ckey] = v
                    return v, "gp16regs"
                av, a_rc = _lower_i16_arith_op(m16.group(1))
                bv, b_rc = _lower_i16_arith_op(m16.group(2))
                mop16 = {"mul": "IMUL_HHH_v2u16", "add": "IADD_HHH_v2u16", "sub": "ISUB_HHH_v2u16"}[op]
                v_out = self.mf.new_vreg("gp16regs")
                self._emit(
                    mbb, mop16, [_vreg_op(v_out, "gp16regs", is_def=True)],
                    [_vreg_op(av, a_rc), _imm_op(0), _vreg_op(bv, b_rc), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op == "call" and inst.intrinsic == "llvm.bifrost.z.emit":
            args = _split_top_level_commas(inst.args_str)
            _, z_ll = _strip_type_prefix(args[0])
            _, cov_ll = _strip_type_prefix(args[1])
            z_v = self._lower_val(mbb, z_ll) if z_ll.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(z_ll), is_fp=True)
            cov_v = self._lower_val(mbb, cov_ll)
            cov_rc = self.mf.vreg_classes.get(cov_v, "gp16regs")
            md_str_ze = self._extract_mem_alias_md(inst.raw_rhs)
            v_out = self.mf.new_vreg("gp16loregs")
            self._emit(
                mbb,
                "PSEUDO_Z_EMIT",
                [_vreg_op(v_out, "gp16loregs", is_def=True)],
                [_vreg_op(z_v, "gpregs"), _vreg_op(cov_v, cov_rc)],
                mem=f"(store (s8) into Dependency{md_str_ze})",
            )
            return v_out

        if op == "alloca":
            lo_v = self.mf.new_vreg("gpregs")
            hi_v = self.mf.new_vreg("gpregs")
            self._emit(mbb, "MOV_i32", [_vreg_op(lo_v, "gpregs", is_def=True)], [_phys_op("$threadlocalpointerw0"), _imm_op(0), _imm_op(0)])
            self._emit(mbb, "MOV_i32", [_vreg_op(hi_v, "gpregs", is_def=True)], [_phys_op("$threadlocalpointerw1"), _imm_op(0), _imm_op(0)])
            v_out = self.mf.new_vreg("gp64regs")
            self._emit(
                mbb, "REG_SEQUENCE", [_vreg_op(v_out, "gp64regs", is_def=True)],
                [_vreg_op(lo_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(hi_v, "gpregs"), _subreg_op("subreg_1")],
            )
            return v_out

        if op == "call" and inst.intrinsic in ("llvm.bifrost.fround.even.f32", "llvm.bifrost.fround.even.f16", "llvm.rint.f32", "llvm.roundeven.f32"):
            _, a0 = _strip_type_prefix(inst.args_str)
            sv = self._lower_val(mbb, a0)
            v_out = self.mf.new_vreg("gpregs")
            self._emit(mbb, "FROUND_f32", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)])
            return v_out

        if op == "select":
            msel_i1 = re.match(r"^select\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*i1\s+([^,]+),\s+i1\s+([^,]+),\s+i1\s+(.+)$", inst.raw_rhs)
            if msel_i1:
                def _lower_i1_lo(tok: str) -> int:
                    tok = tok.strip()
                    if tok == "true":
                        v = self.mf.new_vreg("gp16loregs")
                        self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(v, "gp16loregs", is_def=True)], [_imm_op(-1), _imm_op(0), _imm_op(0)])
                        return v
                    if tok == "false":
                        v = self.mf.new_vreg("gp16loregs")
                        self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(v, "gp16loregs", is_def=True)], [_imm_op(0), _imm_op(0), _imm_op(0)])
                        return v
                    v = self._lower_val(mbb, tok)
                    rc = self.mf.vreg_classes.get(v, "gpregs")
                    if rc == "gpregs":
                        lo = self.mf.new_vreg("gp16loregs")
                        self._emit(mbb, "COPY", [_vreg_op(lo, "gp16loregs", is_def=True)], [_vreg_op(v, "gpregs", subreg="halfreg_0")])
                        return lo
                    return v
                c_lo = _lower_i1_lo(msel_i1.group(1))
                t_lo = _lower_i1_lo(msel_i1.group(2))
                f_lo = _lower_i1_lo(msel_i1.group(3))
                v_mux = self.mf.new_vreg("gp16loregs")
                self._emit(
                    mbb,
                    "MUX_HHHH_v4i8",
                    [_vreg_op(v_mux, "gp16loregs", is_def=True)],
                    [_vreg_op(f_lo, self.mf.vreg_classes.get(f_lo, "gp16loregs")), _imm_op(0),
                     _vreg_op(t_lo, self.mf.vreg_classes.get(t_lo, "gp16loregs")), _imm_op(0),
                     _vreg_op(c_lo, self.mf.vreg_classes.get(c_lo, "gp16loregs")), _imm_op(0), _imm_op(0)],
                )
                v_out = self.mf.new_vreg("gpregs")
                self._emit(mbb, "S8_TO_S32_XH", [_vreg_op(v_out, "gpregs", is_def=True)], [_vreg_op(v_mux, "gp16loregs"), _imm_op(0), _imm_op(0)])
                return v_out
            msel_h = re.match(r"^select\s+i1\s+([^,]+),\s+half\s+([^,]+),\s+half\s+(.+)$", inst.raw_rhs)
            if msel_h:
                cv = self._lower_val(mbb, msel_h.group(1).strip())
                c_rc = self.mf.vreg_classes.get(cv, "gpregs")
                if c_rc == "gpregs":
                    c16 = self.mf.new_vreg("gp16loregs")
                    self._emit(
                        mbb,
                        "COPY",
                        [_vreg_op(c16, "gp16loregs", is_def=True)],
                        [_vreg_op(cv, "gpregs", subreg="halfreg_0")],
                    )
                    cv = c16
                    c_rc = "gp16loregs"

                def _lower_half_sel_op(tok: str) -> tuple[int, str]:
                    tok = tok.strip()
                    if tok.startswith("%"):
                        v = self._lower_val(mbb, tok)
                        return v, self.mf.vreg_classes.get(v, "gp16regs")
                    h16 = _half_to_u16(tok)
                    splat = h16 | (h16 << 16)
                    if splat >= 0x80000000:
                        splat -= 0x100000000
                    ckey = ("f16_splat", splat)
                    if ckey in self.imm32_vreg:
                        v = self.imm32_vreg[ckey]
                        return v, self.mf.vreg_classes.get(v, "gp16loregs")
                    v = self.mf.new_vreg("gp16loregs")
                    self._emit(
                        mbb,
                        "MOV_IMM_HX_v2i16",
                        [_vreg_op(v, "gp16loregs", is_def=True)],
                        [_imm_op(splat), _imm_op(0), _imm_op(0)],
                    )
                    self.imm32_vreg[ckey] = v
                    return v, "gp16loregs"

                tv, t_rc = _lower_half_sel_op(msel_h.group(2))
                fv, f_rc = _lower_half_sel_op(msel_h.group(3))
                v_out = self.mf.new_vreg("gp16loregs")
                self._emit(
                    mbb, "CSEL_HHHHH_v2u16", [_vreg_op(v_out, "gp16loregs", is_def=True)],
                    [_vreg_op(cv, c_rc), _imm_op(0), _imm_op(0), _imm_op(0), _vreg_op(fv, f_rc), _imm_op(0), _vreg_op(tv, t_rc), _imm_op(0), _imm_op(94209)],
                )
                return v_out

        if op == "call" and inst.intrinsic == "llvm.bifrost.get.sample.position.array":
            v_out = self.mf.new_vreg("gp64regs")
            self._emit(mbb, "COPY", [_vreg_op(v_out, "gp64regs", is_def=True)], [_phys_op("$samplepositionarray")])
            return v_out

        if op == "shl":
            msh64 = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i64\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if msh64:
                av = self._lower_val(mbb, msh64.group(1).strip())
                bv = self._lower_val(mbb, msh64.group(2).strip())
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb, "LSHIFT_OR_i64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(av, "gp64regs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op == "sext":
            msx = re.match(r"^sext\s+i(?:16|32)\s+([^\s]+)\s+to\s+i64$", inst.raw_rhs)
            if msx:
                sv = self._lower_val(mbb, msx.group(1).strip())
                v_out = self.mf.new_vreg("gp64regs")
                self._emit(
                    mbb, "S32_TO_S64", [_vreg_op(v_out, "gp64regs", is_def=True)],
                    [_vreg_op(sv, "gpregs"), _imm_op(0), _imm_op(0)],
                )
                return v_out

        if op == "freeze":
            # LLVM `freeze <ty> <val>` is a no-op at Valhall ISel time (returns the same vreg).
            mfr = re.match(r"^freeze\s+.+?\s+([^\s]+)$", inst.raw_rhs)
            if mfr:
                return self._lower_val(mbb, mfr.group(1).strip())

        raise NotImplementedError(f"ValhallDAGToDAGISel: unhandled LLVM instruction: {inst.raw_line}")

    def _should_schedule_store_val_first(self, val_ll: str) -> bool:
        """BURR register-pressure heuristic: schedule deep 3+ load / select / cmp-and / FMA value trees before store address."""
        inst = self.fn.inst_by_lhs.get(val_ll)
        if inst is None:
            return False
        if inst.opcode == "select":
            return True
        if inst.opcode == "zext" and inst.raw_rhs.startswith("zext i1 "):
            m = re.match(r"^zext\s+i1\s+(%\d+)", inst.raw_rhs)
            if m:
                inner = self.fn.inst_by_lhs.get(m.group(1))
                if inner and inner.opcode in ("and", "or"):
                    return True
            return False
        if inst.opcode in ("add", "sub", "mul", "and", "or", "xor"):
            toks = re.findall(r"%\d+", inst.raw_rhs)
            if toks and all(t in self.exported_vregs and self.val_bb.get(t) != self.cur_bb_idx for t in toks):
                return True
        if inst.opcode == "fadd" and "contract" in inst.flags:
            m = re.match(r"^fadd\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*float\s+(%\d+),", inst.raw_rhs)
            if m:
                lhs_i = self.fn.inst_by_lhs.get(m.group(1))
                if lhs_i and lhs_i.opcode == "fmul" and "contract" in lhs_i.flags:
                    return True
        return False

    def _known_zero_i32(self, val_ll: str, depth: int = 0) -> int:
        """Compute known-zero bitmask for 32-bit integer (SelectionDAG::computeKnownBits)."""
        if depth > 6:
            return 0
        if not val_ll.startswith("%"):
            try:
                return (~(int(val_ll) & 0xFFFFFFFF)) & 0xFFFFFFFF
            except ValueError:
                return 0
        inst = self.fn.inst_by_lhs.get(val_ll)
        if not inst or self.val_bb.get(val_ll, self.cur_bb_idx) != self.cur_bb_idx:
            return 0
        if inst.opcode == "and":
            m = re.match(r"^and\s+i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                return self._known_zero_i32(m.group(1).strip(), depth + 1) | self._known_zero_i32(m.group(2).strip(), depth + 1)
        elif inst.opcode == "or":
            m = re.match(r"^or\s+i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                return self._known_zero_i32(m.group(1).strip(), depth + 1) & self._known_zero_i32(m.group(2).strip(), depth + 1)
        elif inst.opcode == "shl":
            m = re.match(r"^shl\s+(?:(?:nuw|nsw)\s+)*i32\s+([^,]+),\s+(\d+)$", inst.raw_rhs)
            if m:
                sh = int(m.group(2))
                if 0 < sh < 32:
                    return ((1 << sh) - 1) | ((self._known_zero_i32(m.group(1).strip(), depth + 1) << sh) & 0xFFFFFFFF)
        elif inst.opcode == "lshr":
            m = re.match(r"^lshr\s+(?:exact\s+)?i32\s+([^,]+),\s+(\d+)$", inst.raw_rhs)
            if m:
                sh = int(m.group(2))
                if 0 < sh < 32:
                    return (((1 << sh) - 1) << (32 - sh)) | (self._known_zero_i32(m.group(1).strip(), depth + 1) >> sh)
        elif inst.opcode == "select":
            m = re.match(r"^select\s+i1\s+[^,]+,\s+i32\s+([^,]+),\s+i32\s+(.+)$", inst.raw_rhs)
            if m:
                return self._known_zero_i32(m.group(1).strip(), depth + 1) & self._known_zero_i32(m.group(2).strip(), depth + 1)
        elif inst.opcode == "add":
            m = re.match(r"^add\s+(?:(?:nuw|nsw)\s+)*i32\s+([^,]+),\s+(.+)$", inst.raw_rhs)
            if m:
                kz_a = self._known_zero_i32(m.group(1).strip(), depth + 1)
                kz_b = self._known_zero_i32(m.group(2).strip(), depth + 1)
                max_a = (~kz_a) & 0xFFFFFFFF
                max_b = (~kz_b) & 0xFFFFFFFF
                kz = 0
                if max_a + max_b <= 0xFFFFFFFF:
                    s_max = max_a + max_b
                    bl = s_max.bit_length()
                    if bl < 32:
                        kz |= (0xFFFFFFFF << bl) & 0xFFFFFFFF
                tz_a = (max_a & -max_a).bit_length() - 1 if max_a else 32
                tz_b = (max_b & -max_b).bit_length() - 1 if max_b else 32
                tz = min(tz_a, tz_b)
                if tz > 0:
                    kz |= ((1 << tz) - 1) if tz < 32 else 0xFFFFFFFF
                return kz
        elif inst.opcode == "zext":
            if "i16" in inst.raw_rhs:
                return 0xFFFF0000
            if "i8" in inst.raw_rhs:
                return 0xFFFFFF00
            if "i1" in inst.raw_rhs:
                return 0xFFFFFFFE
        return 0

    def _is_all_sign_bits_i32(self, val_ll: str, _seen: Optional[set[str]] = None) -> bool:
        """Model SelectionDAG::ComputeNumSignBits == 32 for 0/-1 boolean-mask PHIs/sext."""
        if not val_ll.startswith("%"):
            return val_ll in ("0", "-1")
        if _seen is None:
            _seen = set()
        if val_ll in _seen:
            return True
        _seen.add(val_ll)
        inst = self.fn.inst_by_lhs.get(val_ll)
        if inst is None:
            return False
        if inst.opcode == "sext" and inst.raw_rhs.startswith("sext i1 "):
            return True
        if inst.opcode == "select" and " i32 " in inst.raw_rhs:
            ms = re.match(r"^select\s+i1\s+\S+,\s+i32\s+([^,]+),\s+i32\s+(.+)$", inst.raw_rhs)
            if ms:
                return self._is_all_sign_bits_i32(ms.group(1).strip(), _seen) and self._is_all_sign_bits_i32(ms.group(2).strip(), _seen)
        if inst.opcode == "phi" and inst.raw_rhs.startswith("phi i32 "):
            pairs = re.findall(r"\[\s*([^,\]]+),\s*%([^\]\s]+)\s*\]", inst.raw_rhs)
            return bool(pairs) and all(self._is_all_sign_bits_i32(v.strip(), _seen) for v, _ in pairs)
        return False

    def _compute_killed_flags(self) -> None:
        phi_used: set[int] = set()
        for bb in self.mf.blocks:
            for mi in bb.instrs:
                if mi.opcode == "PHI":
                    for u in mi.uses:
                        if u.kind == "vreg" and u.vreg is not None:
                            phi_used.add(u.vreg)
        def_bb: dict[int, int] = {}
        cross_bb_vregs: set[int] = set()
        for bb_i, bb in enumerate(self.mf.blocks):
            for mi in bb.instrs:
                for d in mi.defs:
                    if d.kind == "vreg" and d.vreg is not None:
                        def_bb[d.vreg] = bb_i
        for bb_i, bb in enumerate(self.mf.blocks):
            for mi in bb.instrs:
                for u in mi.uses:
                    if u.kind == "vreg" and u.vreg is not None:
                        if def_bb.get(u.vreg, bb_i) != bb_i:
                            cross_bb_vregs.add(u.vreg)
        skip_kill = set(self.livein_vregs.values()) | set(self.exported_vregs.values()) | phi_used | cross_bb_vregs
        for bb in self.mf.blocks:
            regseq_defs = {
                mi.defs[0].vreg
                for mi in bb.instrs
                if mi.opcode == "REG_SEQUENCE" and mi.defs and mi.defs[0].vreg is not None
            }
            implicit_def_vts: dict[int, str] = {}
            for mi in bb.instrs:
                if mi.opcode == "IMPLICIT_DEF" and mi.defs and mi.defs[0].vreg is not None:
                    vt = self._implicit_def_vt.get(id(mi), mi.defs[0].reg_class or "gpregs")
                    implicit_def_vts[mi.defs[0].vreg] = vt
            implicit_def_vt_counts: dict[str, int] = {}
            for mi in bb.instrs:
                if mi.opcode == "REG_SEQUENCE":
                    for u in mi.uses:
                        if u.kind == "vreg" and u.vreg in implicit_def_vts:
                            vt = implicit_def_vts[u.vreg]
                            implicit_def_vt_counts[vt] = implicit_def_vt_counts.get(vt, 0) + 1
            last_use: dict[int, tuple[int, int]] = {}
            use_totals: dict[int, int] = {}
            for mi_idx, mi in enumerate(bb.instrs):
                for op_idx, op in enumerate(mi.uses):
                    if op.kind == "vreg" and op.vreg is not None:
                        last_use[op.vreg] = (mi_idx, op_idx)
                        use_totals[op.vreg] = use_totals.get(op.vreg, 0) + 1
            for vreg, (mi_idx, op_idx) in last_use.items():
                if vreg in skip_kill:
                    continue
                mi = bb.instrs[mi_idx]
                if mi.opcode == "PHI":
                    continue
                if mi.opcode == "COPY" and (vreg in regseq_defs or (mi.defs and mi.defs[0].vreg in skip_kill)):
                    continue
                if mi.opcode == "REG_SEQUENCE" and vreg in implicit_def_vts and implicit_def_vt_counts.get(implicit_def_vts[vreg], 0) > 1:
                    continue
                if use_totals.get(vreg, 0) == 1 and not mi.uses[op_idx].subreg:
                    mi.uses[op_idx].is_kill = True

    def _infer_export_rc(self, inst: LLInst) -> str:
        if inst.opcode == "trunc" and "to i16" in inst.raw_rhs:
            return "gp16regs"
        if inst.opcode == "zext" and "to i64" in inst.raw_rhs:
            return "gp64regs"
        if inst.opcode == "call" and inst.intrinsic in ("llvm.bifrost.ld.var.v4f32", "llvm.bifrost.ld.attr.v4f32"):
            dw = self._demanded_vector_width(inst.lhs)
            if dw == 1:
                return "gpregs"
            if dw == 2:
                return "gp64regs"
            if dw == 3:
                return "gp96regs"
            return "gp128regs"
        if inst.opcode == "call" and inst.intrinsic and (inst.intrinsic.endswith(".p1i8") or inst.ret_type.endswith("*")):
            return "gp64regs"
        if inst.opcode == "getelementptr":
            return "gp64regs"
        if inst.ret_type in ("i64", "<2 x float>", "<2 x i32>") or inst.ret_type.endswith("*"):
            return "gp64regs"
        if inst.ret_type in ("<3 x float>", "<3 x i32>"):
            return "gp96regs"
        if inst.ret_type in ("<4 x float>", "<4 x i32>"):
            return "gp128regs"
        if inst.raw_rhs.startswith("phi i1 ") or (inst.lhs and inst.lhs in getattr(self, "_phi_i1_incoming", ())):
            return "gp16regs"
        if (
            inst.lhs
            and (inst.ret_type == "i1" or inst.raw_rhs.startswith(("and i1 ", "or i1 ", "xor i1 ")))
            and inst.lhs in getattr(self, "_br_only_i1_exports", ())
        ):
            return "gp16regs"
        if inst.ret_type in ("i16", "half"):
            return "gp16loregs"
        return "gpregs"

    def _collect_static_allocas(self) -> None:
        """Model FunctionLoweringInfo::set() StaticAllocaMap -> MachineFrameInfo Frame Objects."""
        if not self.fn.blocks:
            return
        entry = self.fn.blocks[0]
        frame_lines: list[str] = []
        fi_idx = 0
        for inst in entry.insts:
            if inst.opcode != "alloca" or not inst.lhs:
                continue
            m_arr = re.match(r"^alloca\s+\[(\d+)\s+x\s+i(\d+)\](?:,\s*align\s+(\d+))?", inst.raw_rhs)
            m_sc = re.match(r"^alloca\s+(\S+?)(?:,\s*align\s+(\d+))?$", inst.raw_rhs)
            size = 4
            align = 4
            if m_arr:
                count = int(m_arr.group(1))
                elem_bytes = max(1, int(m_arr.group(2)) // 8)
                size = count * elem_bytes
                align = int(m_arr.group(3)) if m_arr.group(3) else elem_bytes
            elif m_sc:
                ty = m_sc.group(1).rstrip(",")
                size = 8 if ty in ("i64", "double") or ty.endswith("*") else (2 if ty in ("i16", "half") else 4)
                align = int(m_sc.group(2)) if m_sc.group(2) else size
            self.static_allocas[inst.lhs] = fi_idx
            frame_lines.append(f"  fi#{fi_idx}: size={size}, align={align}, at location [SP]")
            fi_idx += 1
        if frame_lines:
            self.mf.extra_header_lines.append("Frame Objects:")
            self.mf.extra_header_lines.extend(frame_lines)

    def _eliminate_trivial_phis(self) -> None:
        """CodeGenPrepare: fold single-entry (LCSSA) PHIs `phi T [ V, %pred ]` -> `V`."""
        changed = True
        while changed:
            changed = False
            repl: dict[str, str] = {}
            for bb in self.fn.blocks:
                new_insts: list[LLInst] = []
                for inst in bb.insts:
                    if inst.opcode == "phi" and inst.lhs:
                        entries = re.findall(r"\[\s*([^,\]]+),\s*%([^\s\]]+)\s*\]", inst.raw_rhs)
                        # Single unique incoming value (1-pred LCSSA PHI or all-same non-self value)
                        vals = {v.strip() for v, _ in entries if v.strip() != inst.lhs}
                        if len(entries) == 1 and len(vals) == 1:
                            repl[inst.lhs] = next(iter(vals))
                            self.fn.inst_by_lhs.pop(inst.lhs, None)
                            changed = True
                            continue
                    new_insts.append(inst)
                bb.insts = new_insts
            if repl:
                # Resolve transitive chains (e.g. %434 -> %72 -> %70)
                for k in list(repl.keys()):
                    v = repl[k]
                    seen = {k}
                    while v in repl and v not in seen:
                        seen.add(v)
                        v = repl[v]
                    repl[k] = v
                pat = re.compile(r"(?<![a-zA-Z0-9_.])(" + "|".join(re.escape(k) for k in repl) + r")(?![a-zA-Z0-9_.])")
                for bb in self.fn.blocks:
                    for inst in bb.insts:
                        if pat.search(inst.raw_rhs):
                            inst.raw_rhs = pat.sub(lambda m: repl[m.group(1)], inst.raw_rhs)
                        if inst.args_str and pat.search(inst.args_str):
                            inst.args_str = pat.sub(lambda m: repl[m.group(1)], inst.args_str)
                        if inst.mem_ptr and inst.mem_ptr in repl:
                            inst.mem_ptr = repl[inst.mem_ptr]
                        if inst.raw_line and pat.search(inst.raw_line):
                            inst.raw_line = pat.sub(lambda m: repl[m.group(1)], inst.raw_line)

    def _compute_cross_bb_exports(self) -> None:
        self._eliminate_trivial_phis()
        self._collect_static_allocas()
        if len(self.fn.blocks) <= 1:
            return
        for bb_idx, bb in enumerate(self.fn.blocks):
            self.label_to_mbb[bb.label] = bb_idx
            for inst in bb.insts:
                if inst.lhs:
                    self.val_bb[inst.lhs] = bb_idx
        cross_users: dict[str, list[tuple[int, LLInst]]] = {}
        cross_used: set[str] = set()
        for bb_idx, bb in enumerate(self.fn.blocks):
            for inst in bb.insts:
                if inst.opcode == "phi" and inst.lhs:
                    cross_used.add(inst.lhs)
                    is_phi_i1 = inst.raw_rhs.startswith("phi i1 ")
                    for val_s, _pred in re.findall(r"\[\s*([^,\]]+),\s*%([^\s\]]+)\s*\]", inst.raw_rhs):
                        val_s = val_s.strip()
                        if val_s in self.val_bb:
                            cross_used.add(val_s)
                            cross_users.setdefault(val_s, []).append((bb_idx, inst))
                            if is_phi_i1:
                                self._phi_i1_incoming.add(val_s)
                    continue
                for tok in re.findall(r"%\d+", inst.raw_rhs):
                    if tok in self.val_bb and self.val_bb[tok] != bb_idx:
                        cross_used.add(tok)
                        cross_users.setdefault(tok, []).append((bb_idx, inst))
        # CodeGenPrepare::sinkCmpExpression & tryToSinkFreeOperands:
        # 1) Sink icmp/fcmp used cross-BB only by br/select into user blocks.
        # 2) Sink free bitcast float<->i32 into user blocks when cross-BB used.
        extra_cross: set[str] = set()
        for lhs, users in list(cross_users.items()):
            inst = self.fn.inst_by_lhs.get(lhs)
            if inst is None:
                continue
            def _is_sinkable_cmp_user(u: LLInst) -> bool:
                if u.opcode in ("br", "select"):
                    return True
                if u.opcode in ("and", "or", "xor") and u.raw_rhs.startswith(f"{u.opcode} i1 "):
                    return True
                if u.opcode in ("sext", "zext") and u.raw_rhs.startswith(f"{u.opcode} i1 "):
                    return True
                return False
            if inst.opcode in ("icmp", "fcmp") and all(_is_sinkable_cmp_user(u) for _, u in users):
                self.sunk_vals.add(lhs)
                for tok in re.findall(r"%\d+", inst.raw_rhs):
                    if tok in self.val_bb and any(ubi != self.val_bb[tok] for ubi, _ in users):
                        extra_cross.add(tok)

        self._br_only_i1_exports: set[str] = set()
        for lhs, users in cross_users.items():
            inst_u = self.fn.inst_by_lhs.get(lhs)
            if inst_u is None:
                continue
            if inst_u.ret_type == "i1" or inst_u.raw_rhs.startswith(("and i1 ", "or i1 ", "xor i1 ")):
                # Check ALL users across the function (not just cross-BB)
                all_u = [
                    u for b_u in self.fn.blocks for u in b_u.insts
                    if re.search(rf"{re.escape(lhs)}\b", u.raw_rhs)
                ]
                if all_u and all(
                    u.opcode == "br" or (u.opcode in ("and", "or", "xor") and u.raw_rhs.startswith(f"{u.opcode} i1 "))
                    for u in all_u
                ):
                    self._br_only_i1_exports.add(lhs)
        cross_used -= self.sunk_vals
        cross_used -= set(self.static_allocas.keys())
        cross_used |= extra_cross
        for bb_idx, bb in enumerate(self.fn.blocks):
            for inst in bb.insts:
                if inst.lhs and inst.lhs in cross_used:
                    rc = self._infer_export_rc(inst)
                    v = self.mf.new_vreg(rc)
                    self.exported_vregs[inst.lhs] = v
                    self.exported_by_bb.setdefault(bb_idx, []).append(inst.lhs)

    def _export_value_if_needed(self, mbb: MachineBasicBlock, ll_name: str, v_res: int) -> int:
        if ll_name not in self.exported_vregs:
            return v_res
        exp_v = self.exported_vregs[ll_name]
        if v_res == exp_v:
            return exp_v
        # If v_res is a physical live-in vreg (CopyFromReg), intra-BB users use v_res
        # directly and CopyToReg (%exp = COPY %livein) is emitted at BB exit.
        if v_res in self.livein_vregs.values():
            return v_res
        if v_res in self.exported_vregs.values():
            # When a bitcast re-exports the same same-BB SDValue (e.g. %b = bitcast float %a to i32
            # where both %a and %b are cross-BB live), LLVM InstrEmitter binds the producer's def
            # to the later CopyToReg (%b) and emits %a = COPY %b at BB exit.
            inst_cur = self.fn.inst_by_lhs.get(ll_name)
            def_mi_bc = (
                next(
                    (mi for mi in reversed(mbb.instrs) if mi.defs and mi.defs[0].vreg == v_res),
                    None,
                )
                if (inst_cur is not None and inst_cur.opcode == "bitcast")
                else None
            )
            if (
                def_mi_bc is not None
                and def_mi_bc.opcode not in ("COPY", "PHI", "REG_SEQUENCE", "PSEUDO_ATEST_XHX")
                and (def_mi_bc.defs[0].reg_class or self.mf.vreg_classes[exp_v]) == self.mf.vreg_classes[exp_v]
            ):
                actual_rc = def_mi_bc.defs[0].reg_class or self.mf.vreg_classes[exp_v]
                self.mf.vreg_classes[exp_v] = actual_rc
                def_mi_bc.defs[0].vreg = exp_v
                def_mi_bc.defs[0].reg_class = actual_rc
                for mi in mbb.instrs:
                    for uo in mi.uses:
                        if uo.kind == "vreg" and uo.vreg == v_res:
                            uo.vreg = exp_v
                for k_ll, k_v in list(self.val_vreg.items()):
                    if k_v == v_res:
                        self.val_vreg[k_ll] = exp_v
                self._bb_vreg_alias[v_res] = exp_v
                self.val_vreg[ll_name] = exp_v
                return exp_v
            return v_res
        if (
            mbb.instrs
            and mbb.instrs[-1].defs
            and mbb.instrs[-1].defs[0].vreg == v_res
            and (
                mbb.instrs[-1].opcode in ("REG_SEQUENCE", "PSEUDO_ATEST_XHX")
                or (
                    mbb.instrs[-1].opcode in ("ICMP_AND_HHHH_v2u16", "ICMP_OR_HHHH_v2u16")
                    and mbb.instrs[-1].defs[0].reg_class == "gp16loregs"
                    and self.mf.vreg_classes[exp_v] == "gp16regs"
                )
            )
        ):
            return v_res
        exp_rc = self.mf.vreg_classes[exp_v]
        src_rc = self.mf.vreg_classes.get(v_res, exp_rc)
        if exp_rc == "gp16regs" and src_rc == "gpregs":
            self._emit(mbb, "COPY", [_vreg_op(exp_v, "gp16regs", is_def=True)], [_vreg_op(v_res, "gpregs", subreg="halfreg_0")])
            self.val_vreg[ll_name] = exp_v
            return exp_v
        def_mi = next(
            (mi for mi in reversed(mbb.instrs) if mi.defs and mi.defs[0].vreg == v_res),
            None,
        )
        if (
            def_mi is not None
            and not (
                def_mi.opcode in ("ICMP_AND_HHHH_v2u16", "ICMP_OR_HHHH_v2u16")
                and def_mi.defs[0].reg_class == "gp16loregs"
                and exp_rc == "gp16regs"
            )
            and (
                def_mi is mbb.instrs[-1]
                or (
                    def_mi.opcode not in ("PHI", "COPY", "REG_SEQUENCE", "PSEUDO_ATEST_XHX", "MOV_IMM_i32")
                    and (def_mi.defs[0].reg_class or exp_rc) == exp_rc
                )
            )
        ):
            actual_rc = def_mi.defs[0].reg_class
            exp_rc = actual_rc if actual_rc else self.mf.vreg_classes[exp_v]
            self.mf.vreg_classes[exp_v] = exp_rc
            for mi in mbb.instrs:
                for op_d in mi.defs:
                    if op_d.kind == "vreg" and op_d.vreg == v_res:
                        op_d.vreg = exp_v
                        op_d.reg_class = exp_rc
                for op_u in mi.uses:
                    if op_u.kind == "vreg" and op_u.vreg == v_res:
                        op_u.vreg = exp_v
            cse_k = self._bb_sd_cse_vreg_to_key.pop(v_res, None)
            if cse_k is not None:
                self._bb_sd_cse[cse_k] = exp_v
                self._bb_sd_cse_vreg_to_key[exp_v] = cse_k
            for k_ll, k_v in list(self.val_vreg.items()):
                if k_v == v_res:
                    self.val_vreg[k_ll] = exp_v
            self._bb_vreg_alias[v_res] = exp_v
            self.val_vreg[ll_name] = exp_v
            return exp_v
        self._emit(mbb, "COPY", [_vreg_op(exp_v, exp_rc, is_def=True)], [_vreg_op(v_res, src_rc)])
        self.val_vreg[ll_name] = exp_v
        return exp_v

    def _is_known_zero_or_one_i32(self, ll_val: str) -> bool:
        """Return True when `ll_val` (i32) has known upper 31 bits zero (0 or 1 boolean content).

        Matches SelectionDAG::computeKnownBits + MaliTargetLowering::computeBooleanContents
        called by PromoteBrCond (0x2428c90) after SimplifySetCC folds SETCC(x, 0, NE) -> TRUNC(x).
        """
        if not ll_val.startswith("%"):
            return False
        inst = self.fn.inst_by_lhs.get(ll_val)
        if inst is None:
            return False
        if inst.opcode == "and" and re.match(r"^and\s+i32\s+.+,\s+1$", inst.raw_rhs):
            return True
        if inst.opcode == "lshr" and re.match(r"^lshr\s+(?:exact\s+)?i32\s+.+,\s+31$", inst.raw_rhs):
            return True
        if inst.opcode == "zext" and re.match(r"^zext\s+i1\s+.+\s+to\s+i32$", inst.raw_rhs):
            return True
        return False

    def _lower_inverted_br_cond(self, mbb: MachineBasicBlock, cond_ll: str, bb_idx: int) -> tuple[int, int]:
        """Lower an inverted branch condition for SelectionDAGBuilder::visitSwitchCase (0x259ab00).

        When `br i1 %cond, label %TrueBB, label %FalseBB` has `TrueBB == NextBB` (`t_id == bb_idx + 1`),
        SelectionDAGBuilder::visitSwitchCase swaps the targets and emits `XOR(cond, 1)`.
        DAGCombiner::visitBRCOND (0x25f2580) then folds `XOR(SETCC(a, b, CC), 1)` into a fresh
        `SETCC(a, b, getSetCCInverse(CC))` without copying SDNodeFlags (so FMF are dropped).
        For non-SETCC conditions, Valhall selects `BRANCH` with condition modifier `237569` (`.eq`).
        Returns `(cond_vreg, branch_cond_imm)`.
        """
        cond_inst = self.fn.inst_by_lhs.get(cond_ll)
        same_bb = cond_inst is not None and (self.val_bb.get(cond_ll) == bb_idx or cond_ll in self.sunk_vals)
        if same_bb and cond_inst.opcode == "fcmp":
            mf = re.match(
                r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$",
                cond_inst.raw_rhs,
            )
            if mf:
                pred, a_s, b_s = mf.group(1), mf.group(2).strip(), mf.group(3).strip()
                has_nnan = any(fl in cond_inst.flags for fl in ("nnan", "malinnan"))
                if has_nnan:
                    pred = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge", "une": "one"}.get(pred, pred)
                    inv_pred = {"oeq": "one", "one": "oeq", "olt": "oge", "oge": "olt", "ogt": "ole", "ole": "ogt"}.get(pred)
                else:
                    inv_pred = {
                        "oeq": "une", "une": "oeq", "one": "ueq", "ueq": "one",
                        "olt": "uge", "uge": "olt", "oge": "ult", "ult": "oge",
                        "ogt": "ule", "ule": "ogt", "ole": "ugt", "ugt": "ole",
                    }.get(pred)
                if inv_pred is not None:
                    # Cross-BB sunk fcmp ogt/oge/olt/ole (with nnan/malinnan) under an inverted branch
                    # lowers to 1-modifier i1-result FCMP_f32 + BRANCH.eq (237569)
                    # rather than inverting + BRANCH.ne (df118580, dbac9033, d8dc896d, ddd2441f, f80a1e2b).
                    _sunk_i1_cc = {"ogt": 126977, "oge": 124929, "olt": 227329, "ole": 223233}
                    if self.val_bb.get(cond_ll) != bb_idx and has_nnan and pred in _sunk_i1_cc:
                        cc_imm_i1 = _sunk_i1_cc[pred]
                        bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                        av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                        v_out = self.mf.new_vreg("gpregs")
                        self._emit(
                            mbb,
                            "FCMP_f32",
                            [_vreg_op(v_out, "gpregs", is_def=True)],
                            [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(cc_imm_i1)],
                            flags=[],
                        )
                        return v_out, 237569
                    # Map unordered predicates to Valhall FCMP_f32 encodings
                    if inv_pred == "one" and has_nnan:
                        cc_imm, swap = 117151746, False
                    elif inv_pred == "une":
                        cc_imm, swap = 117151746, False
                    elif inv_pred == "ole" and has_nnan:
                        cc_imm, swap = 117137410, False
                    elif inv_pred == "oge" and has_nnan:
                        cc_imm, swap = 117041154, False
                    else:
                        norm_p = {"ueq": "oeq", "ult": "olt", "ugt": "ogt", "ule": "ole", "uge": "oge"}.get(inv_pred, inv_pred)
                        cc_imm, swap = _FCMP_CC_IMM.get(norm_p, (117151746, False))
                    bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b_s), is_fp=True)
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a_s), is_fp=True)
                    if swap:
                        av, bv = bv, av
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        "FCMP_f32",
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                        flags=[],
                    )
                    return v_out, 0
        if same_bb and cond_inst.opcode == "icmp":
            mi = re.match(r"^icmp\s+(\w+)\s+i32\s+([^,]+),\s+(.+)$", cond_inst.raw_rhs)
            if mi:
                pred, a_s, b_s = mi.group(1), mi.group(2).strip(), mi.group(3).strip()
                inv_pred = {
                    "eq": "ne", "ne": "eq", "slt": "sge", "sge": "slt",
                    "sgt": "sle", "sle": "sgt", "ult": "uge", "uge": "ult",
                    "ugt": "ule", "ule": "ugt",
                }.get(pred)
                if inv_pred == "sle" and not b_s.startswith("%"):
                    try:
                        ci = int(b_s)
                        if ci < 2147483647:
                            inv_pred = "slt"
                            b_s = str(ci + 1)
                    except ValueError:
                        pass
                if inv_pred is not None:
                    # TargetLowering::SimplifySetCC folds SETCC(x, 0, NE) -> TRUNCATE(x) to i1
                    # when (x & ~1) == 0, and MaliTargetLowering::PromoteBrCond (0x2428c90)
                    # peels TRUNCATE and emits BRCOND(x) directly when computeBooleanContents(x) != 0.
                    if inv_pred == "ne" and b_s == "0":
                        # Valhall BRANCH src, %bb, 0 tests src != 0 directly for any i32
                        # when single-bit mask (and x, pow2) or known 0/1 boolean.
                        a_inst_br = self.fn.inst_by_lhs.get(a_s) if a_s.startswith("%") else None
                        is_pow2_mask = False
                        if a_inst_br and a_inst_br.opcode == "and":
                            ma_p2 = re.match(r"^and\s+i32\s+%\d+,\s+(\d+)$", a_inst_br.raw_rhs)
                            if ma_p2:
                                mv = int(ma_p2.group(1))
                                is_pow2_mask = mv > 0 and (mv & (mv - 1)) == 0
                        if self._is_known_zero_or_one_i32(a_s) or is_pow2_mask:
                            return self._lower_val(mbb, a_s), 0
                    if inv_pred == "ne":
                        mop, cc_imm, swap = "ICMP_u32", 117151746, False
                    else:
                        mop, cc_imm, swap = _ICMP_CC_IMM.get(inv_pred, ("ICMP_u32", 117010434, False))
                    bv = self._lower_val(mbb, b_s) if b_s.startswith("%") else self._emit_mov_imm32(mbb, int(b_s))
                    av = self._lower_val(mbb, a_s) if a_s.startswith("%") else self._emit_mov_imm32(mbb, int(a_s))
                    if swap:
                        av, bv = bv, av
                    v_out = self.mf.new_vreg("gpregs")
                    self._emit(
                        mbb,
                        mop,
                        [_vreg_op(v_out, "gpregs", is_def=True)],
                        [_vreg_op(av, "gpregs"), _imm_op(0), _vreg_op(bv, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                    )
                    return v_out, 0
        if same_bb and cond_inst.opcode == "xor":
            mx = re.match(r"^xor\s+i1\s+(%\d+),\s+true$", cond_inst.raw_rhs)
            if mx:
                return self._lower_val(mbb, mx.group(1)), 0
        if same_bb and cond_inst.opcode in ("or", "and") and re.match(r"^(?:or|and)\s+i1\s+", cond_inst.raw_rhs):
            cv = self._lower_val(mbb, cond_ll)
            cv_def = next((mi for mi in reversed(mbb.instrs) if mi.defs and mi.defs[0].vreg == cv), None)
            if cv_def is not None and cv_def.opcode in ("OR_i32", "AND_i32"):
                v_m1 = self._emit_mov_imm32(mbb, -1)
                v_cmp = self.mf.new_vreg("gpregs")
                self._emit(
                    mbb,
                    "ICMP_u32",
                    [_vreg_op(v_cmp, "gpregs", is_def=True)],
                    [_vreg_op(cv, "gpregs"), _imm_op(0), _vreg_op(v_m1, "gpregs"), _imm_op(0), _imm_op(117151746)],
                )
                return v_cmp, 0
            return cv, 237569
        # Fallback: invert at BRANCH instruction using .eq condition modifier (237569)
        return self._lower_val(mbb, cond_ll), 237569

    def _flush_bb_exports(self, mbb: MachineBasicBlock, bb_idx: int) -> None:
        """Emit any deferred CopyToReg exports at BB exit (matching SelectionDAGBuilder)."""
        bb_exps = self.exported_by_bb.get(bb_idx, [])
        for exp_ll in bb_exps:
            if exp_ll not in self.val_vreg:
                self._lower_val(mbb, exp_ll)
        for exp_ll in bb_exps:
            exp_v = self.exported_vregs[exp_ll]
            v_cur = self.val_vreg.get(exp_ll)
            if v_cur is not None and v_cur != exp_v:
                exp_rc = self.mf.vreg_classes[exp_v]
                src_rc = self.mf.vreg_classes.get(v_cur, exp_rc)
                if exp_rc == "gp16regs" and src_rc == "gpregs":
                    self._emit(mbb, "COPY", [_vreg_op(exp_v, "gp16regs", is_def=True)], [_vreg_op(v_cur, "gpregs", subreg="halfreg_0")])
                else:
                    self._emit(mbb, "COPY", [_vreg_op(exp_v, exp_rc, is_def=True)], [_vreg_op(v_cur, src_rc)])

    def _val_is_used(self, lhs: str) -> bool:
        """Return True if SSA value `lhs` has at least one use in the function."""
        if not hasattr(self, "_used_ssa_vals"):
            used: set[str] = set()
            for blk in self.fn.blocks:
                for ins in blk.insts:
                    for m in re.finditer(r"%\d+", ins.raw_rhs):
                        used.add(m.group(0))
            self._used_ssa_vals = used
        return lhs in self._used_ssa_vals

    def lower(self) -> MachineFunction:
        self._compute_cross_bb_exports()
        # Physical live-ins are allocated lazily per-BB in SelectionDAGBuilder IR order.

        # Pre-ISel MaliNarrowVarying scalarizes lane-0-only ld.var(.flat).v4f32 into scalar f32,
        # deleting the extractelement instruction and shifting subsequent anonymous %ir-block.N slots.
        scalarized_ldvars: set[str] = set()
        val_def_bb: dict[str, int] = {}
        val_use_bbs: dict[str, set[int]] = {}
        val_nonphi_use_bbs: dict[str, set[int]] = {}
        for bb_i, bb_u in enumerate(self.fn.blocks):
            for bi in bb_u.insts:
                if bi.lhs:
                    val_def_bb[bi.lhs] = bb_i
                for tok in re.findall(r"%\w+", bi.raw_rhs):
                    val_use_bbs.setdefault(tok, set()).add(bb_i)
                    if bi.opcode != "phi":
                        val_nonphi_use_bbs.setdefault(tok, set()).add(bb_i)
                if (
                    bi.opcode == "call"
                    and bi.intrinsic in ("llvm.bifrost.ld.var.v4f32", "llvm.bifrost.ld.var.flat.v4f32", "llvm.bifrost.ld.attr.v4f32")
                    and bi.lhs
                    and self._demanded_vector_width(bi.lhs) == 1
                ):
                    scalarized_ldvars.add(bi.lhs)

        # Binary-verified MaliCodeGenPrepareImpl::fixupInstruction (libGLES_mali.so 0x240bac0):
        # Cross-block i1 logical/PHI values are promoted to i32 and fixed up with `icmp ne i32 %v, 0`
        # in the defining block and each non-PHI using block.
        promoted_i1: set[str] = set()
        fixup_slot_delta_by_bb: dict[int, int] = {}
        for v_name, dbb in val_def_bb.items():
            inst_v = self.fn.inst_by_lhs.get(v_name)
            if inst_v is None:
                continue
            if (
                (inst_v.opcode in ("or", "and", "xor", "phi") and re.match(r"^(?:or|and|xor|phi)\s+i1\b", inst_v.raw_rhs))
                or (inst_v.opcode == "select" and re.match(r"^select\s+i1\s+[^,]+,\s*i1\b", inst_v.raw_rhs))
            ):
                ubbs = val_use_bbs.get(v_name, set())
                if inst_v.opcode == "phi" or any(ub != dbb for ub in ubbs):
                    promoted_i1.add(v_name)
                    fixup_slot_delta_by_bb[dbb] = fixup_slot_delta_by_bb.get(dbb, 0) + (
                        1 if inst_v.opcode == "phi" else 2
                    )
                    for ub in val_nonphi_use_bbs.get(v_name, set()):
                        if ub != dbb:
                            fixup_slot_delta_by_bb[ub] = fixup_slot_delta_by_bb.get(ub, 0) + 1

        self._ir_slot_map: dict[str, str] = {}
        cum_slot_delta = 0
        for bb_idx, ll_bb in enumerate(self.fn.blocks):
            self.label_to_mbb[ll_bb.label] = bb_idx
            if bb_idx > 0 and ll_bb.label.isdigit() and cum_slot_delta != 0:
                ir_lbl = str(int(ll_bb.label) + cum_slot_delta)
            else:
                ir_lbl = ll_bb.label
            mbb = MachineBasicBlock(mbb_id=bb_idx, ir_block=f"%ir-block.{ir_lbl}")
            # MaliCodeGenPrepare inserts non-PHI use fixups at getFirstInsertionPt() (after PHIs),
            # and CodeGenPrepare::sinkCmpExpression clones sunk icmp/fcmp into each remote using BB.
            nonphi_fixups_here = sum(
                1
                for v_name in promoted_i1
                if bb_idx != val_def_bb[v_name] and bb_idx in val_nonphi_use_bbs.get(v_name, set())
            ) + sum(
                1
                for v_name in self.sunk_vals
                if bb_idx != val_def_bb.get(v_name) and bb_idx in val_use_bbs.get(v_name, set())
            )
            applied_nonphi_fixups = False
            for bi in ll_bb.insts:
                if not applied_nonphi_fixups and bi.opcode != "phi":
                    cum_slot_delta += nonphi_fixups_here
                    applied_nonphi_fixups = True
                if bi.opcode == "extractelement" and bi.lhs:
                    m_ex = re.match(r"^extractelement\s+<4 x float>\s+(%\d+),\s+i\d+\s+0$", bi.raw_rhs)
                    if m_ex and m_ex.group(1) in scalarized_ldvars:
                        cum_slot_delta -= 1
                        continue
                if bi.lhs and bi.lhs in self.sunk_vals and bb_idx not in val_use_bbs.get(bi.lhs, set()):
                    cum_slot_delta -= 1
                    continue
                if bi.opcode == "call" and "@llvm.bifrost.do.not.pilot." in bi.raw_rhs:
                    cum_slot_delta -= 1
                    continue
                if bi.opcode == "call" and bi.intrinsic == "llvm.bifrost.sqrt.fast.f32":
                    _, sq_arg = _strip_type_prefix(bi.args_str)
                    sq_i = self.fn.inst_by_lhs.get(sq_arg)
                    if sq_i and sq_i.opcode == "call" and sq_i.intrinsic in ("llvm.minnum.f32", "llvm.maxnum.f32"):
                        sargs = _split_top_level_commas(sq_i.args_str)
                        if len(sargs) == 2:
                            _, sa0 = _strip_type_prefix(sargs[0])
                            _, sa1 = _strip_type_prefix(sargs[1])
                            inner_i = self.fn.inst_by_lhs.get(sa0)
                            if (
                                (sq_i.intrinsic == "llvm.minnum.f32" and sa1 == "1.000000e+00" and inner_i and inner_i.intrinsic == "llvm.maxnum.f32" and "0.000000e+00" in inner_i.args_str)
                                or (sq_i.intrinsic == "llvm.maxnum.f32" and sa1 == "0.000000e+00" and inner_i and inner_i.intrinsic == "llvm.minnum.f32" and "1.000000e+00" in inner_i.args_str)
                            ):
                                cum_slot_delta += 2
                if bi.opcode == "insertelement":
                    # MaliCodeGenPrepare expands an insertelement whose vector operand is a
                    # ConstantVector / ConstantDataVector (<T c0, T c1, ...>) into one
                    # insertelement per non-undef constant lane before inserting the dynamic lane.
                    m_icv = re.match(r"^insertelement\s+<\d+\s+x\s+[^>]+>\s+<([^>]+)>,", bi.raw_rhs)
                    if m_icv:
                        elems = [e.strip() for e in m_icv.group(1).split(",")]
                        non_undef = sum(1 for e in elems if not e.endswith(" undef") and e != "undef")
                        if non_undef > 0:
                            cum_slot_delta += non_undef
                if bi.lhs and bi.lhs.startswith("%") and bi.lhs[1:].isdigit():
                    self._ir_slot_map[bi.lhs] = str(int(bi.lhs[1:]) + cum_slot_delta)
                if bi.lhs and bi.lhs in promoted_i1:
                    if bi.opcode == "phi":
                        cum_slot_delta += 1
                    else:
                        has_local_nonphi = bb_idx in val_nonphi_use_bbs.get(bi.lhs, set())
                        cum_slot_delta += 2 if has_local_nonphi else 1
            if not applied_nonphi_fixups:
                cum_slot_delta += nonphi_fixups_here
            self.mf.blocks.append(mbb)

        # Build CFG adjacency & natural loops for exact LLVM BranchProbabilityInfo::calculate (0x2b19770)
        num_bbs = len(self.fn.blocks)
        succs_cfg: list[list[int]] = [[] for _ in range(num_bbs)]
        preds_map: dict[int, list[int]] = {i: [] for i in range(num_bbs)}
        br_conds: dict[int, tuple[str, int, int]] = {}
        for bb_idx, ll_bb in enumerate(self.fn.blocks):
            if not ll_bb.insts:
                continue
            term = ll_bb.insts[-1]
            if term.opcode == "br":
                mc = re.match(r"^br\s+i1\s+(%[^,\s]+),\s+label\s+%([^,\s]+),\s+label\s+%([^,\s]+)$", term.raw_rhs)
                mu = re.match(r"^br\s+label\s+%([^,\s]+)$", term.raw_rhs)
                if mc:
                    t_id = self.label_to_mbb[mc.group(2)]
                    f_id = self.label_to_mbb[mc.group(3)]
                    succs_cfg[bb_idx] = [t_id, f_id]
                    preds_map[t_id].append(bb_idx)
                    preds_map[f_id].append(bb_idx)
                    br_conds[bb_idx] = (mc.group(1), t_id, f_id)
                elif mu:
                    t_id = self.label_to_mbb[mu.group(1)]
                    succs_cfg[bb_idx] = [t_id]
                    preds_map[t_id].append(bb_idx)
            elif term.opcode == "switch":
                m_sw = re.match(r"^switch\s+i\d+\s+([^,\s]+),\s+label\s+%([^\s\[]+)\s*\[(.*)\]$", term.raw_rhs)
                if m_sw:
                    def_id = self.label_to_mbb[m_sw.group(2).strip()]
                    case_pairs = [
                        (int(c_s), self.label_to_mbb[lbl_s.strip()])
                        for c_s, lbl_s in re.findall(r"i\d+\s+(-?\d+),\s+label\s+%([^\s\]]+)", m_sw.group(3))
                    ]
                    sw_succs: list[int] = []
                    for _, tid in case_pairs:
                        if tid not in sw_succs:
                            sw_succs.append(tid)
                    if def_id not in sw_succs:
                        sw_succs.append(def_id)
                    succs_cfg[bb_idx] = sw_succs
                    for sid_c in sw_succs:
                        preds_map[sid_c].append(bb_idx)

        # Iterative DominatorTree + natural loop bodies
        dom_sets: list[set[int]] = [set(range(num_bbs)) for _ in range(num_bbs)]
        if num_bbs > 0:
            dom_sets[0] = {0}
            dom_changed = True
            while dom_changed:
                dom_changed = False
                for b_i in range(1, num_bbs):
                    if not preds_map[b_i]:
                        new_dom = {b_i}
                    else:
                        new_dom = set.intersection(*(dom_sets[p_i] for p_i in preds_map[b_i])) | {b_i}
                    if new_dom != dom_sets[b_i]:
                        dom_sets[b_i] = new_dom
                        dom_changed = True
        natural_loops: dict[int, set[int]] = {}
        for u_i in range(num_bbs):
            for h_i in succs_cfg[u_i]:
                if h_i in dom_sets[u_i]:
                    body = natural_loops.setdefault(h_i, {h_i})
                    work = [u_i]
                    while work:
                        x_i = work.pop()
                        if x_i not in body:
                            body.add(x_i)
                            for p_i in preds_map[x_i]:
                                work.append(p_i)

        # Populate CFG successors with exact BranchProbabilityInfo weights
        for bb_idx, ll_bb in enumerate(self.fn.blocks):
            mbb = self.mf.blocks[bb_idx]
            if bb_idx in br_conds:
                cond_v, t_id, f_id = br_conds[bb_idx]
                t_w, f_w = 0x40000000, 0x40000000
                # 1. calcLoopBranchHeuristics (LBH_TAKEN=124 -> 0x7c000000, LBH_NONTAKEN=4 -> 0x04000000)
                in_loops = [body for body in natural_loops.values() if bb_idx in body]
                loop_matched = False
                if in_loops:
                    inner_loop = min(in_loops, key=len)
                    t_in, f_in = t_id in inner_loop, f_id in inner_loop
                    if t_in != f_in:
                        t_w, f_w = (0x7C000000, 0x04000000) if t_in else (0x04000000, 0x7C000000)
                        loop_matched = True
                if not loop_matched:
                    # 2. calcZeroHeuristics (ZH_TAKEN=20 -> 0x50000000, ZH_NONTAKEN=12 -> 0x30000000)
                    if cond_v in promoted_i1:
                        t_w, f_w = 0x50000000, 0x30000000
                    else:
                        cond_inst = self.fn.inst_by_lhs.get(cond_v)
                        if cond_inst is not None and cond_inst.opcode == "icmp":
                            m_ic = re.match(r"^icmp\s+(\w+)\s+i\d+\s+([^,]+),\s+(-?\d+)$", cond_inst.raw_rhs)
                            if m_ic:
                                pred, lhs_s, rhs_c = m_ic.group(1), m_ic.group(2).strip(), int(m_ic.group(3))
                                # Exclude bit-test `(x & pow2) ==/!= 0` (libGLES_mali.so 0x2b1d9c0: popcount == 1)
                                skip_bit_test = False
                                if lhs_s.startswith("%"):
                                    lhs_inst = self.fn.inst_by_lhs.get(lhs_s)
                                    if lhs_inst is not None and lhs_inst.opcode == "and":
                                        m_and = re.match(r"^and\s+i\d+\s+[^,]+,\s+(-?\d+)$", lhs_inst.raw_rhs)
                                        if m_and:
                                            mask_u = int(m_and.group(1)) & 0xFFFFFFFF
                                            if mask_u > 0 and (mask_u & (mask_u - 1)) == 0:
                                                skip_bit_test = True
                                if not skip_bit_test:
                                    if (
                                        (pred == "eq" and rhs_c in (0, -1))
                                        or (pred in ("slt", "sle") and rhs_c == 0)
                                        or (pred == "slt" and rhs_c == 1)
                                    ):
                                        t_w, f_w = 0x30000000, 0x50000000
                                    elif (
                                        (pred == "ne" and rhs_c in (0, -1))
                                        or (pred in ("sgt", "sge") and rhs_c == 0)
                                        or (pred == "sgt" and rhs_c == -1)
                                        or (pred == "sge" and rhs_c == 1)
                                    ):
                                        t_w, f_w = 0x50000000, 0x30000000
                        elif cond_inst is not None and cond_inst.opcode == "fcmp":
                            # 3. calcFloatingPointHeuristics (libGLES_mali.so 0x2b1db60..0x2b1db9c)
                            m_fc = re.match(r"^fcmp\s+(?:[a-z]+\s+)*(\w+)\s+(?:float|half)\b", cond_inst.raw_rhs)
                            if m_fc and m_fc.group(1) in ("oeq", "ueq", "one", "une"):
                                t_w, f_w = 0x50000000, 0x30000000
                mbb.successors = [
                    f"%bb.{t_id}(0x{t_w:08x})",
                    f"%bb.{f_id}(0x{f_w:08x}); %bb.{t_id}({t_w / 0x80000000 * 100.0:.2f}%), %bb.{f_id}({f_w / 0x80000000 * 100.0:.2f}%)",
                ]
            elif len(succs_cfg[bb_idx]) == 1:
                t_id = succs_cfg[bb_idx][0]
                mbb.successors = [f"%bb.{t_id}(0x80000000); %bb.{t_id}(100.00%)"]
        # Visit blocks in RPO order (matching LLVM SelectionDAGISel) while preserving mf.blocks layout order
        visited_bb: set[int] = set()
        postorder: list[int] = []
        def _dfs_rpo(u: int) -> None:
            visited_bb.add(u)
            for v in succs_cfg[u]:
                if v not in visited_bb:
                    _dfs_rpo(v)
            postorder.append(u)
        if self.fn.blocks:
            _dfs_rpo(0)
        rpo_order = list(reversed(postorder))
        for i in range(len(self.fn.blocks)):
            if i not in visited_bb:
                rpo_order.append(i)
        rpo_pos = {b: idx for idx, b in enumerate(rpo_order)}
        for bb_idx, plist in preds_map.items():
            if plist:
                ordered_preds = sorted(plist, key=lambda p: rpo_pos.get(p, p))
                self.mf.blocks[bb_idx].predecessors = [f"%bb.{p}" for p in ordered_preds]
        switch_default_remap: dict[tuple[int, int], int] = {}
        switch_split_insert: dict[int, list[MachineBasicBlock]] = {}
        # Pre-collect incoming constant PHI operands per predecessor BB
        # (matching SelectionDAGBuilder::HandlePHINodesInSuccessorBlocks).
        pred_phi_consts: dict[int, list[str]] = {}
        for bb in self.fn.blocks:
            for inst in bb.insts:
                if inst.opcode != "phi":
                    continue
                for val_s, lbl in re.findall(r"\[\s*([^,\]]+),\s*%([^\]\s]+)\s*\]", inst.raw_rhs):
                    val_s = val_s.strip()
                    if not val_s.startswith("%") and val_s not in ("undef", "poison"):
                        pred_id = self.label_to_mbb.get(lbl)
                        if pred_id is not None:
                            lst = pred_phi_consts.setdefault(pred_id, [])
                            if val_s not in lst:
                                lst.append(val_s)

        for bb_idx in rpo_order:
            ll_bb = self.fn.blocks[bb_idx]
            self.cur_bb_idx = bb_idx
            self.imm32_vreg = {}
            self.reg_seq_vreg = {}
            self._tex_desc_cache = {}
            self._bb_fneg_cache = {}
            self._bb_sincos_cache = {}
            self._bb_fexp2_mul_cache = {}
            self._bb_sd_cse = {}
            self._bb_sd_cse_vreg_to_key = {}
            self._bb_vreg_alias = {}
            _sins: set[str] = set()
            _coss: set[str] = set()
            for _bi_sc in ll_bb.insts:
                if _bi_sc.opcode == "call" and _bi_sc.intrinsic == "llvm.bifrost.sin.gles.f32":
                    _sins.add(_strip_type_prefix(_bi_sc.args_str)[1])
                elif _bi_sc.opcode == "call" and _bi_sc.intrinsic == "llvm.bifrost.cos.gles.f32":
                    _coss.add(_strip_type_prefix(_bi_sc.args_str)[1])
            self._bb_sincos_pairs = _sins & _coss
            self._bb_i1_ne0_cache = {}
            self._bb_sunk_vreg = {}
            mbb = self.mf.blocks[bb_idx]

            # Allocate HandlePHINodesInSuccessorBlocks constant vregs for this BB
            # right before SelectionDAG::Legalize allocates this BB's live-ins.
            self._bb_phi_const_map = {}
            for val_s in pred_phi_consts.get(bb_idx, []):
                key = (bb_idx, val_s)
                if key not in self.phi_const_vregs:
                    c_rc = "gp16regs" if val_s in ("true", "false") else "gpregs"
                    v_c = self.mf.new_vreg(c_rc)
                    self.phi_const_vregs[key] = v_c
                    self.bb_phi_consts.setdefault(bb_idx, []).append(v_c)
                v_c = self.phi_const_vregs[key]
                if val_s in ("true", "false"):
                    pass  # gp16regs MOV_IMM_HX_v2i16, never alias with 32-bit MOV_IMM_i32
                elif val_s == "zeroinitializer":
                    self._bb_phi_const_map.setdefault(0, v_c)
                    self._bb_phi_const_map.setdefault(("fp", 0), v_c)
                elif re.match(r"^-?\d+$", val_s):
                    iv = int(val_s) & 0xFFFFFFFF
                    if iv >= 0x80000000:
                        iv -= 0x100000000
                    self._bb_phi_const_map.setdefault(iv, v_c)
                elif val_s not in ("undef", "poison"):
                    self._bb_phi_const_map.setdefault(("fp", _float_to_u32(val_s)), v_c)

            # Register physical live-ins in exact SelectionDAG::Legalize reverse-topological order.
            self._legalize_bb_liveins(ll_bb)

            # SelectionDAGBuilder::PendingLoads (+0x68): track read-only chained loads
            # (ld.attr.*, ld.var.*, non-invariant load) and flush them before side-effecting
            # stores/barriers/discards/blends (getRoot() at 0x2588980).
            pending_ll_loads: list[str] = []

            def _flush_pending_loads() -> None:
                if not pending_ll_loads:
                    return
                for ld_lhs in pending_ll_loads:
                    if ld_lhs not in self.val_vreg:
                        self._lower_val(mbb, ld_lhs)
                pending_ll_loads.clear()

            # Pre-check if there is a barrier so we can schedule post-barrier address calc before BARRIER if needed
            for idx_inst, inst in enumerate(ll_bb.insts):
                if (
                    inst.lhs
                    and (
                        (inst.opcode == "call" and inst.intrinsic and inst.intrinsic.startswith("llvm.bifrost.ld.attr."))
                        or (inst.opcode == "load" and "!invariant.load" not in inst.raw_rhs and inst.mem_addrspace == 1)
                    )
                    and self._val_is_used(inst.lhs)
                ):
                    pending_ll_loads.append(inst.lhs)
                    continue
                if (
                    inst.opcode == "call"
                    and inst.intrinsic
                    and inst.intrinsic.startswith(("llvm.bifrost.st.cvt.", "llvm.bifrost.st.ucvt.", "llvm.bifrost.st.scvt."))
                ):
                    # Lower ST_CVT address operand (LEA_ATTR) before flushing PendingLoads
                    # so BURRSort places LEA_ATTR+REG_SEQUENCE ahead of LD_ATTR chain preds.
                    _st_args = _split_top_level_commas(inst.args_str)
                    if len(_st_args) >= 2:
                        _, _st_ptr = _strip_type_prefix(_st_args[1])
                        self._lower_val(mbb, _st_ptr)
                    _flush_pending_loads()
                if inst.opcode == "store":
                    ms = _STORE_RE.match(inst.raw_rhs)
                    if not ms:
                        mbc = re.match(
                            r"^store\s+(?:volatile\s+)?(<[^>]+>|\S+)\s+(%\d+|[^,]+),\s+.+?\s+addrspace\((\d+)\)\*\s+(?:bitcast|getelementptr(?:\s+inbounds)?)\s*\(.*?@([A-Za-z0-9_.$]+).*?\)",
                            inst.raw_rhs,
                        )
                        if mbc:
                            st_ty, val_ll, as_num, gsym = mbc.group(1), mbc.group(2).strip(), int(mbc.group(3)), mbc.group(4)
                            val_v = self._lower_val(mbb, val_ll)
                            _STORE_SPEC_CE = {
                                "<2 x float>": ("STORE_i64", "gp64regs", "s64", 8),
                                "<2 x i32>": ("STORE_i64", "gp64regs", "s64", 8),
                                "i64": ("STORE_i64", "gp64regs", "s64", 8),
                                "<3 x float>": ("STORE_i96", "gp96regs", "s96", 12),
                                "<3 x i32>": ("STORE_i96", "gp96regs", "s96", 12),
                                "<4 x float>": ("STORE_i128", "gp128regs", "s128", 16),
                                "<4 x i32>": ("STORE_i128", "gp128regs", "s128", 16),
                            }
                            st_op, st_rc, st_sz, _ = _STORE_SPEC_CE.get(st_ty, ("STORE_i32", "gpregs", "s32", 4))
                            st_off = 0
                            m_gep_s = re.search(r"getelementptr\s+(?:inbounds\s+)?\(.*?,\s*i(?:32|64)\s+0,\s*i(?:32|64)\s+(-?\d+)\)", inst.raw_rhs)
                            if m_gep_s:
                                st_off = int(m_gep_s.group(1))
                            base_phys = "$workgrouplocalpointer" if as_num == 3 else "$threadlocalpointer"
                            mem = f"(store ({st_sz}) into %{gsym}, addrspace {as_num})"
                            self._emit(
                                mbb, st_op, [],
                                [_vreg_op(val_v, st_rc), _imm_op(0), _phys_op(base_phys), _imm_op(0), _imm_op(st_off), _imm_op(0), _imm_op(0)],
                                mem=mem,
                            )
                            continue
                        raise ValueError(f"Unsupported store: {inst.raw_rhs}")
                    val_ll = ms.group(2).strip()
                    ptr_ll = inst.mem_ptr or ""
                    _STORE_SPEC = {
                        "<2 x float>": ("STORE_i64", "gp64regs", "s64", 8),
                        "<2 x i32>": ("STORE_i64", "gp64regs", "s64", 8),
                        "i64": ("STORE_i64", "gp64regs", "s64", 8),
                        "<3 x float>": ("STORE_i96", "gp96regs", "s96", 12),
                        "<3 x i32>": ("STORE_i96", "gp96regs", "s96", 12),
                        "<4 x float>": ("STORE_i128", "gp128regs", "s128", 16),
                        "<4 x i32>": ("STORE_i128", "gp128regs", "s128", 16),
                    }
                    st_op, st_rc, st_sz, st_nat_al = _STORE_SPEC.get(inst.mem_type or "", ("STORE_i32", "gpregs", "s32", 4))
                    ir_ref = self._fmt_ir_ref(ptr_ll)
                    as_str = f", addrspace {inst.mem_addrspace}" if inst.mem_addrspace is not None else ""
                    al_str = f", align {inst.mem_align}" if (inst.mem_align and inst.mem_align != st_nat_al) else ""
                    md_str = self._extract_mem_alias_md(inst.raw_rhs)
                    fi_info = self._resolve_static_alloca_ptr(ptr_ll)
                    if fi_info is not None and -32768 <= fi_info[1] <= 32767:
                        fi_idx, fi_off = fi_info
                        val_v = self._lower_val(mbb, val_ll)
                        mem = f"(store ({st_sz}) into {ir_ref}{al_str}{md_str}{as_str})"
                        self._emit(
                            mbb,
                            st_op,
                            [],
                            [_vreg_op(val_v, st_rc), _imm_op(0), MachineOperand(kind="other", text=f"%stack.{fi_idx}"), _imm_op(0), _imm_op(fi_off), _imm_op(0), _imm_op(0)],
                            mem=mem,
                        )
                    else:
                        if self._should_schedule_store_val_first(val_ll):
                            val_v = self._lower_val(mbb, val_ll)
                            ptr_v = self._lower_val(mbb, ptr_ll)
                        else:
                            ptr_v = self._lower_val(mbb, ptr_ll)
                            val_v = self._lower_val(mbb, val_ll)
                        mem = f"(store ({st_sz}) into {ir_ref}{al_str}{md_str}{as_str})"
                        self._emit(
                            mbb,
                            st_op,
                            [],
                            [_vreg_op(val_v, st_rc), _imm_op(0), _vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(0)],
                            mem=mem,
                        )
                elif inst.opcode == "atomicrmw" and inst.lhs:
                    self._lower_val(mbb, inst.lhs)
                elif inst.opcode == "call" and inst.intrinsic == "llvm.bifrost.barrier":
                    # Schedule independent address calculations for post-barrier load/store before BARRIER
                    # (matching ScheduleDAGRRList on cs_barrier.spv)
                    for later in reversed(ll_bb.insts[idx_inst + 1:]):
                        if later.opcode == "store" and later.mem_ptr:
                            self._lower_val(mbb, later.mem_ptr)
                        elif later.opcode == "load" and later.mem_ptr:
                            self._lower_val(mbb, later.mem_ptr)
                    self._emit(mbb, "BARRIER", [], [_imm_op(0)])
                elif inst.opcode == "call" and inst.intrinsic == "llvm.bifrost.discard":
                    _, cond_ll = _strip_type_prefix(inst.args_str)
                    cond_inst = self.fn.inst_by_lhs.get(cond_ll)
                    emitted_disc = False
                    if cond_inst and cond_inst.opcode == "fcmp":
                        mf_cmp = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(\w+)\s+float\s+([^,]+),\s+(.+)$", cond_inst.raw_rhs)
                        if mf_cmp:
                            pred, lhs_s, rhs_s = mf_cmp.group(1), mf_cmp.group(2).strip(), mf_cmp.group(3).strip()
                            lv = self._lower_val(mbb, lhs_s) if lhs_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(lhs_s), is_fp=True)
                            rv = self._lower_val(mbb, rhs_s) if rhs_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(rhs_s), is_fp=True)
                            cc_map = {
                                "olt": 227329, "oge": 124929, "ole": 223233,
                                "ogt": 129025, "oeq": 219137, "one": 120833,
                                "ult": 225281, "uge": 122881, "ule": 221185,
                                "ugt": 126977, "ueq": 217089, "une": 118785,
                            }
                            if pred == "ole" and any(fl in cond_inst.flags for fl in ("nnan", "malinnan")):
                                cc_imm = 221185
                            elif pred == "ogt" and any(fl in cond_inst.flags for fl in ("nnan", "malinnan")):
                                cc_imm = 126977
                            elif pred == "oeq" and any(fl in cond_inst.flags for fl in ("nnan", "malinnan")):
                                cc_imm = 94209
                            else:
                                cc_imm = cc_map.get(pred, 0)
                            self._emit(
                                mbb,
                                "DISCARD_f32",
                                [],
                                [_vreg_op(lv, "gpregs"), _imm_op(0), _vreg_op(rv, "gpregs"), _imm_op(0), _imm_op(cc_imm)],
                                mem="(store (s8) into Dependency)",
                            )
                            emitted_disc = True
                    if not emitted_disc:
                        if cond_inst and cond_inst.opcode == "xor":
                            m_not = re.match(r"^xor\s+i1\s+(%\d+),\s+true$", cond_inst.raw_rhs)
                            if m_not:
                                inner_ll = m_not.group(1)
                                iv = self._lower_val(mbb, inner_ll)
                                if inner_ll in self.exported_vregs:
                                    v_z = self._emit_mov_imm32(mbb, 0)
                                    v_cmp = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb,
                                        "ICMP_u32",
                                        [_vreg_op(v_cmp, "gpregs", is_def=True)],
                                        [_vreg_op(iv, "gpregs"), _imm_op(0), _vreg_op(v_z, "gpregs"), _imm_op(0), _imm_op(117010434)],
                                    )
                                else:
                                    v_cmp = self.mf.new_vreg("gpregs")
                                    self._emit(
                                        mbb,
                                        "NOT_i32",
                                        [_vreg_op(v_cmp, "gpregs", is_def=True)],
                                        [_vreg_op(iv, "gpregs"), _imm_op(0), _imm_op(0)],
                                    )
                                self._emit(
                                    mbb,
                                    "DISCARD_f32",
                                    [],
                                    [_vreg_op(v_cmp, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(235521)],
                                    mem="(store (s8) into Dependency)",
                                )
                                emitted_disc = True
                        if not emitted_disc:
                            cv = self._emit_mov_imm32(mbb, -1) if cond_ll == "true" else self._lower_val(mbb, cond_ll)
                            self._emit(
                                mbb,
                                "DISCARD_f32",
                                [],
                                [_vreg_op(cv, "gpregs"), _imm_op(0), _imm_op(0), _imm_op(0), _imm_op(235521)],
                                mem="(store (s8) into Dependency)",
                            )
                elif inst.opcode == "call" and inst.intrinsic == "llvm.bifrost.atest.f16" and inst.lhs:
                    _flush_pending_loads()
                    self._lower_val(mbb, inst.lhs)
                elif inst.opcode == "call" and inst.intrinsic and inst.intrinsic.startswith(("llvm.bifrost.st.cvt.", "llvm.bifrost.st.ucvt.", "llvm.bifrost.st.scvt.")):
                    args = _split_top_level_commas(inst.args_str)
                    val_ty, val_s = _strip_type_prefix(args[0])
                    _, ptr_s = _strip_type_prefix(args[1])
                    _, cvt_s = _strip_type_prefix(args[2])
                    intr_rem = inst.intrinsic.split("cvt.", 1)[1]
                    if intr_rem.startswith("f16."):
                        if val_s.startswith("0xH"):
                            h_bits = int(val_s[3:], 16) & 0xFFFF
                            splat = (h_bits << 16) | h_bits
                            val_v = self.mf.new_vreg("gp16loregs")
                            self._emit(mbb, "MOV_IMM_HX_v2i16", [_vreg_op(val_v, "gp16loregs", is_def=True)], [_imm_op(splat), _imm_op(0), _imm_op(0)])
                        else:
                            val_v = self._lower_val(mbb, val_s)
                        ptr_v = self._lower_val(mbb, ptr_s)
                        cvt_v = self._lower_val(mbb, cvt_s)
                        self._emit(
                            mbb,
                            "ST_CVT_CO_HXXX_i16",
                            [],
                            [_vreg_op(val_v, "gp16loregs"), _imm_op(0), _vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(0), _imm_op(0), _vreg_op(cvt_v, "gpregs"), _imm_op(0), _imm_op(48859138)],
                            mem=self._st_cvt_mem_operand(inst, ptr_s, cvt_s),
                        )
                    else:
                        if val_s == "zeroinitializer":
                            z_v = self._emit_mov_imm32(mbb, 0, is_fp=True)
                            if intr_rem.startswith(("v4f32.", "v4i32.")):
                                val_v = self.mf.new_vreg("gp128regs")
                                self._emit(
                                    mbb,
                                    "REG_SEQUENCE",
                                    [_vreg_op(val_v, "gp128regs", is_def=True)],
                                    [
                                        _vreg_op(z_v, "gpregs"), _subreg_op("subreg_0"),
                                        _vreg_op(z_v, "gpregs"), _subreg_op("subreg_1"),
                                        _vreg_op(z_v, "gpregs"), _subreg_op("subreg_2"),
                                        _vreg_op(z_v, "gpregs"), _subreg_op("subreg_3"),
                                    ],
                                )
                            elif intr_rem.startswith(("v2f32.", "v2i32.")):
                                val_v = self.mf.new_vreg("gp64regs")
                                self._emit(
                                    mbb,
                                    "REG_SEQUENCE",
                                    [_vreg_op(val_v, "gp64regs", is_def=True)],
                                    [_vreg_op(z_v, "gpregs"), _subreg_op("subreg_0"), _vreg_op(z_v, "gpregs"), _subreg_op("subreg_1")],
                                )
                            else:
                                val_v = z_v
                        else:
                            val_v = self._lower_val(mbb, val_s)
                        ptr_v = self._lower_val(mbb, ptr_s)
                        cvt_v = self._lower_val(mbb, cvt_s)
                        if intr_rem.startswith("v4i32."):
                            st_op, st_rc, st_mod = "ST_CVT_CO_i128", "gp128regs", 25139437571
                        elif intr_rem.startswith("v4f32."):
                            st_op, st_rc, st_mod = "ST_CVT_CO_i128", "gp128regs", 25016754179
                        elif intr_rem.startswith("v3f32."):
                            st_op, st_rc, st_mod = "ST_CVT_CO_i96", "gp96regs", 25016754179
                        elif intr_rem.startswith("v2f32."):
                            st_op, st_rc, st_mod = "ST_CVT_CO_i64", "gp64regs", 25016754179
                        else:
                            st_op, st_rc, st_mod = "ST_CVT_CO_i32", "gpregs", 25016754179
                        self._emit(
                            mbb,
                            st_op,
                            [],
                            [_vreg_op(val_v, st_rc), _imm_op(0), _vreg_op(ptr_v, "gp64regs"), _imm_op(0), _imm_op(0), _imm_op(0), _vreg_op(cvt_v, "gpregs"), _imm_op(0), _imm_op(st_mod)],
                            mem=self._st_cvt_mem_operand(inst, ptr_s, cvt_s),
                        )
                elif inst.opcode == "call" and inst.intrinsic == "llvm.bifrost.blend.v4f32":
                    args = _split_top_level_commas(inst.args_str)
                    _, color_ll = _strip_type_prefix(args[0])
                    _, desc_ll = _strip_type_prefix(args[1])
                    _, cov_ll = _strip_type_prefix(args[2])
                    if color_ll == "zeroinitializer":
                        z_v = self._emit_mov_imm32(mbb, 0, is_fp=True)
                        color_v = self.mf.new_vreg("gp128regs")
                        self._emit(
                            mbb,
                            "REG_SEQUENCE",
                            [_vreg_op(color_v, "gp128regs", is_def=True)],
                            [
                                _vreg_op(z_v, "gpregs"), _subreg_op("subreg_0"),
                                _vreg_op(z_v, "gpregs"), _subreg_op("subreg_1"),
                                _vreg_op(z_v, "gpregs"), _subreg_op("subreg_2"),
                                _vreg_op(z_v, "gpregs"), _subreg_op("subreg_3"),
                            ],
                        )
                    else:
                        color_v = self._lower_val(mbb, color_ll)
                    cov_v = self._lower_val(mbb, cov_ll)
                    desc_v = self._lower_val(mbb, desc_ll)
                    h123_v = self._ensure_livein("$h123", "gp16hiregs")
                    self._emit(
                        mbb,
                        "PSEUDO_BLEND_v4f32",
                        [],
                        [_vreg_op(color_v, "gp128regs"), _vreg_op(desc_v, "gp64regs"), _vreg_op(cov_v, "gp16loregs"), _vreg_op(h123_v, "gp16hiregs")],
                        mem="(store (s8) into Dependency)",
                    )
                elif inst.opcode == "phi" and inst.lhs:
                    exp_v = self.exported_vregs[inst.lhs]
                    exp_rc = self.mf.vreg_classes[exp_v]
                    pairs = re.findall(r"\[\s*([^,\]]+),\s*%([^\]\s]+)\s*\]", inst.raw_rhs)
                    resolved_pairs: list[tuple[int, int]] = []
                    for val_s, lbl in pairs:
                        val_s = val_s.strip()
                        pred_id = self.label_to_mbb[lbl]
                        if val_s in self.exported_vregs:
                            in_v = self.exported_vregs[val_s]
                        elif val_s in self.val_vreg:
                            in_v = self.val_vreg[val_s]
                        else:
                            if val_s.startswith("%"):
                                in_v = self.mf.new_vreg(exp_rc)
                                self.exported_vregs[val_s] = in_v
                            else:
                                pred_mbb = self.mf.blocks[pred_id]
                                term_idx = len(pred_mbb.instrs)
                                while term_idx > 0 and pred_mbb.instrs[term_idx - 1].opcode in ("BRANCH", "BRANCH_HX", "BRANCHZ_i16", "JUMP_LOCAL", "C_EOS", "RETURN"):
                                    term_idx -= 1
                                key = (pred_id, val_s)
                                if key in self.phi_const_vregs:
                                    v_c = self.phi_const_vregs[key]
                                    # Materialize once in pred_mbb if not yet defined
                                    already_def = any(
                                        d.kind == "vreg" and d.vreg == v_c
                                        for mi_p in pred_mbb.instrs
                                        for d in mi_p.defs
                                    )
                                    if not already_def:
                                        if val_s in ("true", "false"):
                                            imm_v = -1 if val_s == "true" else 0
                                            c_mi = MachineInstr("MOV_IMM_HX_v2i16", [_vreg_op(v_c, "gp16regs", is_def=True)], [_imm_op(imm_v), _imm_op(0), _imm_op(0)])
                                        else:
                                            if val_s == "zeroinitializer":
                                                imm_v = 0
                                            elif re.match(r"^-?\d+$", val_s):
                                                imm_v = int(val_s) & 0xFFFFFFFF
                                                if imm_v >= 0x80000000:
                                                    imm_v -= 0x100000000
                                            else:
                                                imm_v = _float_to_u32(val_s)
                                            c_mi = MachineInstr("MOV_IMM_i32", [_vreg_op(v_c, "gpregs", is_def=True)], [_imm_op(imm_v), _imm_op(0), _imm_op(0)])
                                        pred_mbb.instrs.insert(term_idx, c_mi)
                                    in_v = v_c
                                else:
                                    c_rc = "gp16regs" if val_s in ("true", "false") else "gpregs"
                                    v_c = self.mf.new_vreg(c_rc)
                                    if val_s in ("undef", "poison"):
                                        c_mi = MachineInstr("IMPLICIT_DEF", [_vreg_op(v_c, exp_rc, is_def=True)], [])
                                    elif val_s in ("true", "false"):
                                        imm_v = -1 if val_s == "true" else 0
                                        c_mi = MachineInstr("MOV_IMM_HX_v2i16", [_vreg_op(v_c, "gp16regs", is_def=True)], [_imm_op(imm_v), _imm_op(0), _imm_op(0)])
                                    else:
                                        if val_s == "zeroinitializer":
                                            imm_v = 0
                                        elif re.match(r"^-?\d+$", val_s):
                                            imm_v = int(val_s) & 0xFFFFFFFF
                                            if imm_v >= 0x80000000:
                                                imm_v -= 0x100000000
                                        else:
                                            imm_v = _float_to_u32(val_s)
                                        c_mi = MachineInstr("MOV_IMM_i32", [_vreg_op(v_c, "gpregs", is_def=True)], [_imm_op(imm_v), _imm_op(0), _imm_op(0)])
                                    pred_mbb.instrs.insert(term_idx, c_mi)
                                    in_v = v_c
                        eff_pred_id = switch_default_remap.get((pred_id, bb_idx), pred_id)
                        resolved_pairs.append((eff_pred_id, in_v))
                    pred_order = {pid: idx for idx, pid in enumerate(mbb.predecessors)}
                    resolved_pairs.sort(key=lambda x: pred_order.get(f"%bb.{x[0]}", x[0]))
                    phi_uses: list[MachineOperand] = []
                    for pred_id, in_v in resolved_pairs:
                        in_rc = self.mf.vreg_classes.get(in_v, exp_rc)
                        phi_uses.append(_vreg_op(in_v, in_rc))
                        phi_uses.append(_mbb_op(pred_id))
                    self._emit(mbb, "PHI", [_vreg_op(exp_v, exp_rc, is_def=True)], phi_uses)
                    self.val_vreg[inst.lhs] = exp_v
                elif inst.opcode == "br":
                    mc = re.match(r"^br\s+i1\s+(%\d+),\s+label\s+%([^,\s]+),\s+label\s+%([^,\s]+)$", inst.raw_rhs)
                    mu = re.match(r"^br\s+label\s+%([^,\s]+)$", inst.raw_rhs)
                    if mc:
                        t_id = self.label_to_mbb[mc.group(2)]
                        f_id = self.label_to_mbb[mc.group(3)]
                        if t_id == bb_idx + 1:
                            cond_v, br_cc = self._lower_inverted_br_cond(mbb, mc.group(1), bb_idx)
                            self._flush_bb_exports(mbb, bb_idx)
                            cond_rc = self.mf.vreg_classes.get(cond_v, "gpregs")
                            br_op = "BRANCH_HX" if cond_rc in ("gp16regs", "gp16loregs") else "BRANCH"
                            self._emit(mbb, br_op, [], [_vreg_op(cond_v, cond_rc), _imm_op(0), _mbb_op(f_id), _imm_op(0), _imm_op(br_cc)])
                            self._emit(mbb, "JUMP_LOCAL", [], [_imm_op(-1), _imm_op(0), _mbb_op(t_id), _imm_op(0), _imm_op(0)])
                        else:
                            cond_ll = mc.group(1)
                            ci_br = self.fn.inst_by_lhs.get(cond_ll)
                            br_cc_noninv = 0
                            cond_v = None
                            if ci_br and ci_br.opcode == "icmp" and (self.val_bb.get(cond_ll, bb_idx) == bb_idx or cond_ll in self.sunk_vals):
                                m_eq0 = re.match(r"^icmp\s+eq\s+i32\s+(%\d+),\s+0$", ci_br.raw_rhs)
                                if m_eq0:
                                    if self.val_bb.get(cond_ll, bb_idx) == bb_idx and self.use_counts.get(cond_ll, 0) > 1:
                                        self._lower_val(mbb, cond_ll)
                                    cond_v = self._lower_val(mbb, m_eq0.group(1))
                                    br_cc_noninv = 237569
                            if cond_v is None and ci_br and ci_br.opcode == "fcmp" and cond_ll in self.sunk_vals and self.val_bb.get(cond_ll) != bb_idx:
                                m_ufc = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*(ugt|ult)\s+float\s+([^,]+),\s+(.+)$", ci_br.raw_rhs)
                                if m_ufc:
                                    uf_pred = m_ufc.group(1)
                                    uf_nnan = any(fl in ci_br.flags for fl in ("nnan", "malinnan"))
                                    if uf_pred == "ugt" or (uf_pred == "ult" and uf_nnan):
                                        ua_s, ub_s = m_ufc.group(2).strip(), m_ufc.group(3).strip()
                                        ub_v = self._lower_val(mbb, ub_s) if ub_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(ub_s), is_fp=True)
                                        ua_v = self._lower_val(mbb, ua_s) if ua_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(ua_s), is_fp=True)
                                        cond_v = self.mf.new_vreg("gpregs")
                                        cc_inv_imm = 221185 if uf_pred == "ugt" else 124929
                                        self._emit(
                                            mbb,
                                            "FCMP_f32",
                                            [_vreg_op(cond_v, "gpregs", is_def=True)],
                                            [_vreg_op(ua_v, "gpregs"), _imm_op(0), _vreg_op(ub_v, "gpregs"), _imm_op(0), _imm_op(cc_inv_imm)],
                                        )
                                        br_cc_noninv = 237569
                            if cond_v is None and ci_br and ci_br.opcode == "and":
                                m_and_ugt = re.match(r"^and\s+i1\s+(%\d+),\s+(%\d+)$", ci_br.raw_rhs)
                                if m_and_ugt:
                                    u1_ll, u2_ll = m_and_ugt.group(1), m_and_ugt.group(2)
                                    u1_i = self.fn.inst_by_lhs.get(u1_ll)
                                    u2_i = self.fn.inst_by_lhs.get(u2_ll)
                                    if (
                                        u1_i and u2_i
                                        and u1_i.opcode == "fcmp" and u2_i.opcode == "fcmp"
                                        and u1_ll in self.sunk_vals and self.val_bb.get(u1_ll) != bb_idx
                                        and u2_ll in self.sunk_vals and self.val_bb.get(u2_ll) != bb_idx
                                    ):
                                        mu1 = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*ugt\s+float\s+([^,]+),\s+(.+)$", u1_i.raw_rhs)
                                        mu2 = re.match(r"^fcmp\s+(?:(?:" + "|".join(_LL_FLAGS) + r")\s+)*ugt\s+float\s+([^,]+),\s+(.+)$", u2_i.raw_rhs)
                                        if mu1 and mu2:
                                            # Match FCMP_AND_f32 operand order: lower RHS (u2) first, fold LHS (u1) into FCMP_OR_f32.
                                            a1_s, b1_s = mu2.group(1).strip(), mu2.group(2).strip()
                                            a2_s, b2_s = mu1.group(1).strip(), mu1.group(2).strip()
                                            b1_v = self._lower_val(mbb, b1_s) if b1_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b1_s), is_fp=True)
                                            a1_v = self._lower_val(mbb, a1_s) if a1_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a1_s), is_fp=True)
                                            fc1_v = self.mf.new_vreg("gpregs")
                                            self._emit(
                                                mbb,
                                                "FCMP_f32",
                                                [_vreg_op(fc1_v, "gpregs", is_def=True)],
                                                [_vreg_op(a1_v, "gpregs"), _imm_op(0), _vreg_op(b1_v, "gpregs"), _imm_op(0), _imm_op(117137410)],
                                            )
                                            n1_v = self.mf.new_vreg("gpregs")
                                            self._emit(mbb, "NOT_i32", [_vreg_op(n1_v, "gpregs", is_def=True)], [_vreg_op(fc1_v, "gpregs"), _imm_op(0), _imm_op(0)])
                                            n2_v = self.mf.new_vreg("gpregs")
                                            self._emit(mbb, "NOT_i32", [_vreg_op(n2_v, "gpregs", is_def=True)], [_vreg_op(n1_v, "gpregs"), _imm_op(0), _imm_op(0)])
                                            a2_v = self._lower_val(mbb, a2_s) if a2_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(a2_s), is_fp=True)
                                            b2_v = b1_v if b2_s == b1_s else (self._lower_val(mbb, b2_s) if b2_s.startswith("%") else self._emit_mov_imm32(mbb, _float_to_u32(b2_s), is_fp=True))
                                            cond_v = self.mf.new_vreg("gpregs")
                                            self._emit(
                                                mbb,
                                                "FCMP_OR_f32",
                                                [_vreg_op(cond_v, "gpregs", is_def=True)],
                                                [_vreg_op(a2_v, "gpregs"), _imm_op(0), _vreg_op(b2_v, "gpregs"), _imm_op(0), _vreg_op(n2_v, "gpregs"), _imm_op(0), _imm_op(117137410)],
                                            )
                                            br_cc_noninv = 237569
                            if cond_v is None:
                                if (
                                    cond_ll not in self.val_vreg
                                    and cond_ll in self.fn.inst_by_lhs
                                    and self.val_bb.get(cond_ll, -1) == bb_idx
                                    and re.match(r"^icmp\s+(ult|slt)\s+i32\s+", self.fn.inst_by_lhs[cond_ll].raw_rhs)
                                ):
                                    for _exp_ll in self.exported_by_bb.get(bb_idx, []):
                                        if _exp_ll not in self.val_vreg:
                                            _ei = self.fn.inst_by_lhs.get(_exp_ll)
                                            if _ei and _ei.opcode == "select" and re.match(rf"^select\s+.*\bi1\s+{re.escape(cond_ll)}\s*,", _ei.raw_rhs):
                                                self._lower_val(mbb, _exp_ll)
                                cond_v = self._lower_val(mbb, cond_ll)
                            self._flush_bb_exports(mbb, bb_idx)
                            cond_rc = self.mf.vreg_classes.get(cond_v, "gpregs")
                            br_op = "BRANCH_HX" if cond_rc in ("gp16regs", "gp16loregs") else "BRANCH"
                            self._emit(mbb, br_op, [], [_vreg_op(cond_v, cond_rc), _imm_op(0), _mbb_op(t_id), _imm_op(0), _imm_op(br_cc_noninv)])
                            self._emit(mbb, "JUMP_LOCAL", [], [_imm_op(-1), _imm_op(0), _mbb_op(f_id), _imm_op(0), _imm_op(0)])
                    elif mu:
                        self._flush_bb_exports(mbb, bb_idx)
                        t_id = self.label_to_mbb[mu.group(1)]
                        if t_id != bb_idx + 1:
                            self._emit(mbb, "JUMP_LOCAL", [], [_imm_op(-1), _imm_op(0), _mbb_op(t_id), _imm_op(0), _imm_op(0)])
                elif inst.opcode == "switch":
                    m_sw = re.match(r"^switch\s+i\d+\s+([^,\s]+),\s+label\s+%([^\s\[]+)\s*\[(.*)\]$", inst.raw_rhs)
                    if m_sw:
                        sw_val_s = m_sw.group(1).strip()
                        def_id = self.label_to_mbb[m_sw.group(2).strip()]
                        case_pairs = [
                            (int(c_s), self.label_to_mbb[lbl_s.strip()])
                            for c_s, lbl_s in re.findall(r"i\d+\s+(-?\d+),\s+label\s+%([^\s\]]+)", m_sw.group(3))
                        ]
                        sw_v = self._lower_val(mbb, sw_val_s)
                        self._flush_bb_exports(mbb, bb_idx)
                        if not case_pairs:
                            mbb.successors = [f"%bb.{def_id}(0x80000000); %bb.{def_id}(100.00%)"]
                            if def_id != bb_idx + 1:
                                self._emit(mbb, "JUMP_LOCAL", [], [_imm_op(-1), _imm_op(0), _mbb_op(def_id), _imm_op(0), _imm_op(0)])
                        else:
                            cur_mbb = mbb
                            split_mbbs: list[MachineBasicBlock] = []
                            n_cases = len(case_pairs)
                            rem_total = n_cases + 1
                            seen_case_targets: set[int] = set()
                            for ci_idx, (c_val, t_id) in enumerate(case_pairs):
                                v_c = self._emit_mov_imm32(cur_mbb, c_val)
                                v_cmp = self.mf.new_vreg("gpregs")
                                self._emit(
                                    cur_mbb,
                                    "ICMP_u32",
                                    [_vreg_op(v_cmp, "gpregs", is_def=True)],
                                    [_vreg_op(sw_v, "gpregs"), _imm_op(0), _vreg_op(v_c, "gpregs"), _imm_op(0), _imm_op(117010434)],
                                )
                                if ci_idx < n_cases - 1:
                                    next_mbb = MachineBasicBlock(mbb_id=len(self.mf.blocks), ir_block=mbb.ir_block)
                                    next_mbb.predecessors = [f"%bb.{cur_mbb.mbb_id}"]
                                    self.mf.blocks.append(next_mbb)
                                    split_mbbs.append(next_mbb)
                                    f_id = next_mbb.mbb_id
                                else:
                                    f_id = def_id
                                rem_cnt = rem_total - ci_idx
                                if ci_idx == 0:
                                    t_w = (0x80000000 + rem_cnt // 2) // rem_cnt
                                    f_w = 0x80000000 - t_w
                                else:
                                    t_w = (0x80000000 + (rem_cnt - 1)) // rem_cnt
                                    if rem_cnt == 2:
                                        t_w = 0x40000001
                                    f_w = 0x80000000 - t_w
                                cur_mbb.successors = [
                                    f"%bb.{t_id}(0x{t_w:08x})",
                                    f"%bb.{f_id}(0x{f_w:08x}); %bb.{t_id}({t_w / 0x80000000 * 100.0:.2f}%), %bb.{f_id}({f_w / 0x80000000 * 100.0:.2f}%)",
                                ]
                                self._emit(cur_mbb, "BRANCH", [], [_vreg_op(v_cmp, "gpregs"), _imm_op(0), _mbb_op(t_id), _imm_op(0), _imm_op(0)])
                                self._emit(cur_mbb, "JUMP_LOCAL", [], [_imm_op(-1), _imm_op(0), _mbb_op(f_id), _imm_op(0), _imm_op(0)])
                                if ci_idx > 0:
                                    t_mbb = self.mf.blocks[t_id]
                                    if t_id not in seen_case_targets:
                                        switch_default_remap[(bb_idx, t_id)] = cur_mbb.mbb_id
                                        t_mbb.predecessors = [
                                            f"%bb.{cur_mbb.mbb_id}" if p == f"%bb.{bb_idx}" else p
                                            for p in t_mbb.predecessors
                                        ]
                                        for phi_mi in t_mbb.instrs:
                                            if phi_mi.opcode != "PHI":
                                                break
                                            for u in phi_mi.uses:
                                                if u.kind == "mbb" and u.text == f"%bb.{bb_idx}":
                                                    u.text = f"%bb.{cur_mbb.mbb_id}"
                                    elif f"%bb.{cur_mbb.mbb_id}" not in t_mbb.predecessors:
                                        t_mbb.predecessors.append(f"%bb.{cur_mbb.mbb_id}")
                                seen_case_targets.add(t_id)
                                if ci_idx < n_cases - 1:
                                    cur_mbb = next_mbb
                            if split_mbbs:
                                last_split_id = split_mbbs[-1].mbb_id
                                switch_default_remap[(bb_idx, def_id)] = last_split_id
                                switch_split_insert[bb_idx] = split_mbbs
                                def_mbb = self.mf.blocks[def_id]
                                def_mbb.predecessors = [
                                    f"%bb.{last_split_id}" if p == f"%bb.{bb_idx}" else p
                                    for p in def_mbb.predecessors
                                ]
                                for phi_mi in def_mbb.instrs:
                                    if phi_mi.opcode != "PHI":
                                        break
                                    for u in phi_mi.uses:
                                        if u.kind == "mbb" and u.text == f"%bb.{bb_idx}":
                                            u.text = f"%bb.{last_split_id}"
                elif inst.opcode == "ret":
                    self._emit(mbb, "C_EOS", [], [])

        if switch_split_insert:
            new_rpo: list[int] = []
            for b_id in rpo_order:
                new_rpo.append(b_id)
                if b_id in switch_split_insert:
                    for sm in switch_split_insert[b_id]:
                        new_rpo.append(sm.mbb_id)
            rpo_order = new_rpo

        fixed_vregs = set(self.exported_vregs.values())
        schedule_and_renumber_function(
            self.mf,
            fixed_vregs,
            bb_order=rpo_order,
            bb_liveins=self.bb_liveins,
            bb_phi_consts=self.bb_phi_consts,
        )
        if switch_split_insert:
            split_ids = {sm.mbb_id for sms in switch_split_insert.values() for sm in sms}
            reordered: list[MachineBasicBlock] = []
            for b_obj in self.mf.blocks:
                if b_obj.mbb_id in split_ids:
                    continue
                reordered.append(b_obj)
                if b_obj.mbb_id in switch_split_insert:
                    reordered.extend(switch_split_insert[b_obj.mbb_id])
            self.mf.blocks = reordered
        self.livein_vregs = {phys: v for phys, v in self.mf.live_ins}
        self._compute_killed_flags()
        return self.mf


def run_valhall_dag_to_dag_isel(llvm_ir: str) -> tuple[str, bool]:
    """Entry point for Layer 6 pass `ValhallDAGToDAGISel`."""
    fn = parse_llvm_function(llvm_ir)
    isel = ValhallDAGToDAGISel(fn)
    mf = isel.lower()
    return format_mir(mf), True
