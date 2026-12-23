"""Layer 6 Valhall Machine IR (MIR) data model, parser, and formatter.

Provides a lossless round-trip representation of LLVM/Valhall MachineFunction MIR
dumps emitted by `ddk_google_r54p3_compiler` (`ValhallDAGToDAGISel` through
`ValhallFinalize`), supporting SSA virtual registers, subregister indices,
physical registers, immediates, basic block references, instruction flags, and
MachineMemOperands (`:: (...)`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional


@dataclass
class MachineOperand:
    """Single operand of a Valhall MachineInstr."""

    kind: str  # "vreg" | "physreg" | "imm" | "subreg" | "mbb" | "raw"
    text: str = ""
    vreg: Optional[int] = None
    reg_class: str = ""
    subreg: str = ""
    imm: Optional[int] = None
    is_def: bool = False
    is_kill: bool = False
    is_dead: bool = False
    is_undef: bool = False
    is_early_clobber: bool = False
    is_implicit: bool = False
    is_implicit_def: bool = False
    is_renamable: bool = False
    use_seq: int = 0

    def format(self, vreg_classes: Optional[dict[int, str]] = None) -> str:
        if self.kind == "vreg" and self.vreg is not None:
            parts: list[str] = []
            if self.is_implicit_def:
                parts.append("implicit-def")
            elif self.is_implicit:
                parts.append("implicit")
            if self.is_early_clobber:
                parts.append("early-clobber")
            if self.is_dead:
                parts.append("dead")
            if self.is_kill:
                parts.append("killed")
            if self.is_undef:
                parts.append("undef")
            rc = (vreg_classes.get(self.vreg, self.reg_class) if vreg_classes is not None else self.reg_class)
            reg_str = f"%{self.vreg}"
            if self.subreg:
                reg_str += f".{self.subreg}"
            if rc:
                reg_str += f":{rc}"
            parts.append(reg_str)
            return " ".join(parts)
        if self.kind == "physreg":
            parts = []
            if self.is_implicit_def:
                parts.append("implicit-def")
            elif self.is_implicit:
                parts.append("implicit")
            if self.is_dead:
                parts.append("dead")
            if self.is_kill:
                parts.append("killed")
            if self.is_undef:
                parts.append("undef")
            if self.is_renamable:
                parts.append("renamable")
            parts.append(self.text)
            return " ".join(parts)
        if self.kind == "imm" and self.imm is not None:
            return str(self.imm)
        return self.text

    def clone(self) -> "MachineOperand":
        return MachineOperand(
            kind=self.kind,
            text=self.text,
            vreg=self.vreg,
            reg_class=self.reg_class,
            subreg=self.subreg,
            imm=self.imm,
            is_def=self.is_def,
            is_kill=self.is_kill,
            is_dead=self.is_dead,
            is_undef=self.is_undef,
            is_early_clobber=self.is_early_clobber,
            is_implicit=self.is_implicit,
            is_implicit_def=self.is_implicit_def,
            is_renamable=self.is_renamable,
        )


@dataclass
class MachineInstr:
    """Single instruction inside a Valhall MachineBasicBlock."""

    opcode: str
    defs: list[MachineOperand] = field(default_factory=list)
    uses: list[MachineOperand] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    mem_operands: str = ""  # verbatim text after ' :: '
    bundled_with_pred: bool = False
    bundled_with_succ: bool = False

    def format(self, vreg_classes: Optional[dict[int, str]] = None) -> str:
        lhs = ""
        if self.defs:
            lhs = ", ".join(d.format(vreg_classes) for d in self.defs) + " = "
        flag_str = (" ".join(self.flags) + " ") if self.flags else ""
        rhs = f"{flag_str}{self.opcode}"
        if self.uses:
            rhs += " " + ", ".join(u.format(vreg_classes) for u in self.uses)
        mem = f" :: {self.mem_operands}" if self.mem_operands else ""
        return f"  {lhs}{rhs}{mem}"

    def all_operands(self) -> list[MachineOperand]:
        return self.defs + self.uses


@dataclass
class MachineBasicBlock:
    """Basic block in a Valhall MachineFunction."""

    mbb_id: int
    ir_block: str = ""
    header_extra: str = ""  # e.g. "(address-taken)" or anything after ir_block
    predecessors: list[str] = field(default_factory=list)
    liveins: list[str] = field(default_factory=list)
    instrs: list[MachineInstr] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)

    def format(self, vreg_classes: Optional[dict[int, str]] = None) -> list[str]:
        hdr = f"bb.{self.mbb_id}"
        if self.ir_block:
            hdr += f" ({self.ir_block})"
        if self.header_extra:
            hdr += f" {self.header_extra}"
        hdr += ":"
        lines = [hdr]
        if self.predecessors:
            lines.append(f"; predecessors: {', '.join(self.predecessors)}")
        if self.successors:
            lines.append(f"  successors: {', '.join(self.successors)}")
        if self.liveins:
            lines.append(f"  liveins: {', '.join(self.liveins)}")
        for mi in self.instrs:
            line = mi.format(vreg_classes)
            if mi.bundled_with_pred:
                lines.append("    internal " + line.lstrip())
                if not mi.bundled_with_succ:
                    lines.append("  }")
            elif mi.bundled_with_succ:
                lines.append(line + " {")
            else:
                lines.append(line)
        return lines


@dataclass
class FrameObject:
    """Stack frame object (`fi#k`) in a Valhall MachineFunction."""

    index: int
    size: int  # -1 represents a dead stack object (`fi#k: dead`)
    align: int = 4
    location: str = "[SP]"
    is_spill_slot: bool = True

    @property
    def is_dead(self) -> bool:
        return self.size < 0

    def format(self) -> str:
        if self.is_dead:
            return f"  fi#{self.index}: dead"
        return f"  fi#{self.index}: size={self.size}, align={self.align}, at location {self.location}"


@dataclass
class MachineFunction:
    """Valhall MachineFunction in LLVM MIR format."""

    name: str = "__start"
    properties: str = "IsSSA, TracksLiveness"
    live_ins: list[tuple[str, Optional[int]]] = field(default_factory=list)  # [("$r60", 0), ...]
    frame_objects: list[FrameObject] = field(default_factory=list)
    extra_header_lines: list[str] = field(default_factory=list)
    blocks: list[MachineBasicBlock] = field(default_factory=list)
    vreg_classes: dict[int, str] = field(default_factory=dict)
    next_vreg: int = 0

    def new_vreg(self, reg_class: str) -> int:
        v = self.next_vreg
        self.next_vreg += 1
        self.vreg_classes[v] = reg_class
        return v

    def set_vreg_class(self, vreg: int, reg_class: str) -> None:
        self.vreg_classes[vreg] = reg_class
        for bb in self.blocks:
            for mi in bb.instrs:
                for op in mi.all_operands():
                    if op.kind == "vreg" and op.vreg == vreg:
                        op.reg_class = reg_class

    def format(self) -> str:
        lines: list[str] = [f"# Machine code for function {self.name}: {self.properties}"]
        if self.frame_objects:
            lines.append("Frame Objects:")
            for fo in self.frame_objects:
                lines.append(fo.format())
        for extra in self.extra_header_lines:
            lines.append(extra)
        if self.live_ins:
            li = ", ".join((f"{phys} in %{vreg}" if vreg is not None else phys) for phys, vreg in self.live_ins)
            lines.append(f"Function Live Ins: {li}")
        lines.append("")
        for idx, bb in enumerate(self.blocks):
            if idx > 0:
                lines.append("")
            lines.extend(bb.format(self.vreg_classes))
        lines.append("")
        lines.append(f"# End machine code for function {self.name}.")
        return "\n".join(lines)


_FUNC_HDR_RE = re.compile(r"^# Machine code for function ([^:]+):\s*(.*)$")
_FI_LIVE_RE = re.compile(r"^fi#(\d+):\s*size=(\d+),\s*align=(\d+),\s*at location\s+(.+)$")
_FI_DEAD_RE = re.compile(r"^fi#(\d+):\s*dead$")
_BB_HDR_RE = re.compile(r"^bb\.(\d+)(?:\s+\(([^)]+)\))?(?:\s+(.*))?:$")
_VREG_OP_RE = re.compile(r"^%(\d+)(?:\.([A-Za-z0-9_]+))?(?::([A-Za-z0-9_]+))?$")
_INT_RE = re.compile(r"^-?\d+$")

_INSTR_FLAGS = frozenset({
    "nuw", "nsw", "exact", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc",
    "frame-setup", "frame-destroy", "noconvergent",
})


def _parse_operand(tok: str, *, is_def: bool = False) -> MachineOperand:
    s = tok.strip()
    is_kill = False
    is_dead = False
    is_undef = False
    is_ec = False
    is_imp = False
    is_imp_def = False
    is_renamable = False

    while True:
        if s.startswith("implicit-def "):
            is_imp_def = True
            s = s[len("implicit-def "):].lstrip()
        elif s.startswith("implicit "):
            is_imp = True
            s = s[len("implicit "):].lstrip()
        elif s.startswith("early-clobber "):
            is_ec = True
            s = s[len("early-clobber "):].lstrip()
        elif s.startswith("dead "):
            is_dead = True
            s = s[len("dead "):].lstrip()
        elif s.startswith("killed "):
            is_kill = True
            s = s[len("killed "):].lstrip()
        elif s.startswith("undef "):
            is_undef = True
            s = s[len("undef "):].lstrip()
        elif s.startswith("renamable "):
            is_renamable = True
            s = s[len("renamable "):].lstrip()
        else:
            break

    mv = _VREG_OP_RE.match(s)
    if mv:
        return MachineOperand(
            kind="vreg",
            text=s,
            vreg=int(mv.group(1)),
            subreg=mv.group(2) or "",
            reg_class=mv.group(3) or "",
            is_def=is_def,
            is_kill=is_kill,
            is_dead=is_dead,
            is_undef=is_undef,
            is_early_clobber=is_ec,
            is_implicit=is_imp,
            is_implicit_def=is_imp_def,
            is_renamable=is_renamable,
        )
    if s.startswith("$"):
        return MachineOperand(
            kind="physreg",
            text=s,
            is_def=is_def,
            is_kill=is_kill,
            is_dead=is_dead,
            is_undef=is_undef,
            is_early_clobber=is_ec,
            is_implicit=is_imp,
            is_implicit_def=is_imp_def,
            is_renamable=is_renamable,
        )
    if s.startswith("%subreg."):
        return MachineOperand(kind="subreg", text=s)
    if s.startswith("%bb."):
        return MachineOperand(kind="mbb", text=s)
    if _INT_RE.match(s):
        return MachineOperand(kind="imm", text=s, imm=int(s))
    return MachineOperand(kind="raw", text=s)


def _split_operands(ops_str: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in ops_str:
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


def parse_mir(mir_text: str) -> MachineFunction:
    """Parse a Valhall MachineFunction MIR dump into a structured MachineFunction."""
    mf = MachineFunction()
    cur_bb: Optional[MachineBasicBlock] = None
    max_vreg = -1

    for raw in mir_text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("# End machine code for function"):
            break
        mh = _FUNC_HDR_RE.match(line)
        if mh:
            mf.name = mh.group(1).strip()
            mf.properties = mh.group(2).strip()
            continue
        if line.startswith("Function Live Ins:"):
            rest = line[len("Function Live Ins:"):].strip()
            for part in rest.split(","):
                part = part.strip()
                if " in %" in part:
                    phys, vr = part.split(" in %", 1)
                    vid = int(vr.strip())
                    mf.live_ins.append((phys.strip(), vid))
                    max_vreg = max(max_vreg, vid)
                elif part:
                    mf.live_ins.append((part, None))
            continue
        mb = _BB_HDR_RE.match(line)
        if mb:
            cur_bb = MachineBasicBlock(
                mbb_id=int(mb.group(1)),
                ir_block=(mb.group(2) or "").strip(),
                header_extra=(mb.group(3) or "").strip(),
            )
            mf.blocks.append(cur_bb)
            continue
        if cur_bb is None:
            stripped_hdr = line.strip()
            if stripped_hdr == "Frame Objects:":
                continue
            m_fi = _FI_LIVE_RE.match(stripped_hdr)
            if m_fi:
                mf.frame_objects.append(
                    FrameObject(
                        index=int(m_fi.group(1)),
                        size=int(m_fi.group(2)),
                        align=int(m_fi.group(3)),
                        location=m_fi.group(4).strip(),
                    )
                )
                continue
            m_fid = _FI_DEAD_RE.match(stripped_hdr)
            if m_fid:
                mf.frame_objects.append(
                    FrameObject(index=int(m_fid.group(1)), size=-1)
                )
                continue
            mf.extra_header_lines.append(line)
            continue
        stripped = line.strip()
        if stripped.startswith("; predecessors:"):
            preds = stripped[len("; predecessors:"):].strip()
            cur_bb.predecessors = [p.strip() for p in preds.split(",") if p.strip()]
            continue
        if stripped.startswith("successors:"):
            succs = stripped[len("successors:"):].strip()
            cur_bb.successors = _split_operands(succs)
            continue
        if stripped.startswith("liveins:"):
            lis = stripped[len("liveins:"):].strip()
            cur_bb.liveins = [x.strip() for x in lis.split(",") if x.strip()]
            continue

        # Bundle closing brace
        if stripped == "}":
            continue

        # Instruction line (supporting LLVM MIR bundle syntax: `{` / `internal ...`)
        bundled_with_pred = False
        bundled_with_succ = False
        body = stripped
        if body.startswith("internal "):
            bundled_with_pred = True
            body = body[len("internal "):].lstrip()
            if cur_bb.instrs:
                cur_bb.instrs[-1].bundled_with_succ = True
        if body.endswith(" {"):
            bundled_with_succ = True
            body = body[:-2].rstrip()
        mem_ops = ""
        if " :: " in body:
            body, mem_ops = body.split(" :: ", 1)

        defs: list[MachineOperand] = []
        rhs = body
        if " = " in body:
            lhs, rhs = body.split(" = ", 1)
            for dtok in _split_operands(lhs):
                op = _parse_operand(dtok, is_def=True)
                if op.kind == "vreg" and op.vreg is not None:
                    max_vreg = max(max_vreg, op.vreg)
                    if op.reg_class:
                        mf.vreg_classes[op.vreg] = op.reg_class
                defs.append(op)

        tokens = rhs.strip().split()
        flags: list[str] = []
        idx = 0
        while idx < len(tokens) and tokens[idx] in _INSTR_FLAGS:
            flags.append(tokens[idx])
            idx += 1
        opcode = tokens[idx] if idx < len(tokens) else ""
        op_rest = rhs.strip()
        # Strip leading flags and opcode cleanly preserving operand commas/spaces
        for fl in flags:
            op_rest = op_rest[len(fl):].lstrip()
        op_rest = op_rest[len(opcode):].lstrip()

        uses: list[MachineOperand] = []
        if op_rest:
            for utok in _split_operands(op_rest):
                op = _parse_operand(utok, is_def=False)
                if op.kind == "vreg" and op.vreg is not None:
                    max_vreg = max(max_vreg, op.vreg)
                    if op.reg_class and op.vreg not in mf.vreg_classes:
                        mf.vreg_classes[op.vreg] = op.reg_class
                uses.append(op)

        cur_bb.instrs.append(
            MachineInstr(
                opcode=opcode,
                defs=defs,
                uses=uses,
                flags=flags,
                mem_operands=mem_ops,
                bundled_with_pred=bundled_with_pred,
                bundled_with_succ=bundled_with_succ,
            )
        )

    mf.next_vreg = max_vreg + 1
    return mf


def format_mir(mf: MachineFunction) -> str:
    """Serialize a MachineFunction back to LLVM/Valhall MIR text."""
    return mf.format()
