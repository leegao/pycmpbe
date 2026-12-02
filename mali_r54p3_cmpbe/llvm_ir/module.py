"""LLVM-IR Module, Function, BasicBlock, GlobalVariable, IRBuilder, and Verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from mali_r54p3_cmpbe.llvm_ir.instructions import (
    BinaryOperator,
    BranchInst,
    CallInst,
    CastInst,
    CmpInst,
    ExtractElementInst,
    GetElementPtrInst,
    InsertElementInst,
    Instruction,
    LoadInst,
    Opcode,
    PHINode,
    RawInstruction,
    ReturnInst,
    SelectInst,
    ShuffleVectorInst,
    StoreInst,
    UnaryOperator,
)
from mali_r54p3_cmpbe.llvm_ir.types import (
    FunctionType,
    I1,
    LLVMType,
    PointerType,
    VOID,
    VectorType,
    parse_llvm_type,
)
from mali_r54p3_cmpbe.llvm_ir.values import (
    FastMathFlags,
    GlobalRef,
    LLVMValue,
    SSAReg,
)


@dataclass
class LLVMGlobalVariable:
    name: str
    ty: LLVMType
    addrspace: int = 0
    linkage: str = "internal"
    is_constant: bool = False
    initializer: str = "undef"
    align: Optional[int] = None

    def format_ir(self) -> str:
        nm = self.name if self.name.startswith("@") else f"@{self.name}"
        kind = "constant" if self.is_constant else "global"
        as_s = f"addrspace({self.addrspace}) " if self.addrspace else ""
        al = f", align {self.align}" if self.align is not None else ""
        return f"{nm} = {self.linkage} {as_s}{kind} {self.ty.format_ir()} {self.initializer}{al}"


@dataclass
class LLVMBasicBlock:
    name: str
    instructions: list[Instruction] = field(default_factory=list)
    preds: list[str] = field(default_factory=list)

    @property
    def terminator(self) -> Optional[Instruction]:
        if self.instructions and self.instructions[-1].is_terminator:
            return self.instructions[-1]
        return None

    def append(self, inst: Instruction) -> Instruction:
        self.instructions.append(inst)
        return inst

    def format_ir(self, is_entry: bool = False) -> str:
        lines: list[str] = []
        if not is_entry:
            lbl = self.name.lstrip("%")
            if self.preds:
                pstr = ", ".join(p if p.startswith("%") else f"%{p}" for p in self.preds)
                lines.append(f"{lbl}:                                                ; preds = {pstr}")
            else:
                lines.append(f"{lbl}:")
        for inst in self.instructions:
            lines.append(inst.format_ir())
        return "\n".join(lines)


@dataclass
class LLVMFunction:
    name: str
    fn_type: FunctionType
    params: list[tuple[LLVMType, str]] = field(default_factory=list)
    blocks: list[LLVMBasicBlock] = field(default_factory=list)
    is_declaration: bool = False
    linkage: str = ""
    calling_conv: str = ""
    attrs: list[str] = field(default_factory=list)
    next_reg: int = 1

    def alloc_reg(self) -> str:
        r = f"%{self.next_reg}"
        self.next_reg += 1
        return r

    def add_block(self, name: Optional[str] = None, preds: Optional[list[str]] = None) -> LLVMBasicBlock:
        bname = name if name is not None else self.alloc_reg().lstrip("%")
        if bname.isdigit():
            self.next_reg = max(self.next_reg, int(bname) + 1)
        bb = LLVMBasicBlock(name=bname, preds=list(preds or ()))
        self.blocks.append(bb)
        return bb

    def format_ir(self) -> str:
        nm = self.name if self.name.startswith("@") else f"@{self.name}"
        if self.is_declaration:
            p_str = ", ".join(t.format_ir() for t in self.fn_type.params)
            if self.fn_type.vararg:
                p_str = f"{p_str}, ..." if p_str else "..."
            return f"declare {self.fn_type.ret.format_ir()} {nm}({p_str})"
        link = f"{self.linkage} " if self.linkage else ""
        cc = f"{self.calling_conv} " if self.calling_conv else ""
        p_str = ", ".join(f"{t.format_ir()} {n}" for t, n in self.params)
        attr_s = (" " + " ".join(self.attrs)) if self.attrs else ""
        hdr = f"define {link}{cc}{self.fn_type.ret.format_ir()} {nm}({p_str}){attr_s} {{"
        body = [bb.format_ir(is_entry=(idx == 0)) for idx, bb in enumerate(self.blocks)]
        return "\n".join([hdr] + body + ["}"])


@dataclass
class LLVMModule:
    name: str = "mali_shader"
    data_layout: str = "e-m:e-i8:8-i16:16-i32:32-i64:64-i128:128-n8:16:32:64-p8:32:32"
    target_triple: str = "valhall---mbs2"
    globals: list[LLVMGlobalVariable] = field(default_factory=list)
    functions: list[LLVMFunction] = field(default_factory=list)
    declarations: dict[str, str] = field(default_factory=dict)
    named_metadata: dict[str, str] = field(default_factory=dict)

    def add_declaration(self, name: str, raw_decl: str) -> None:
        self.declarations[name] = raw_decl

    def format_ir(self) -> str:
        lines = [
            f'target datalayout = "{self.data_layout}"',
            f'target triple = "{self.target_triple}"',
            "",
        ]
        for g in self.globals:
            lines.append(g.format_ir())
        if self.globals:
            lines.append("")
        for fn in self.functions:
            lines.append(fn.format_ir())
            lines.append("")
        for name in sorted(self.declarations):
            lines.append(self.declarations[name])
        return "\n".join(lines).rstrip() + "\n"

    def verify(self) -> list[str]:
        """Run structural LLVM IR verification checks (SSA uniqueness, terminators, PHI blocks)."""
        errors: list[str] = []
        for fn in self.functions:
            if fn.is_declaration:
                continue
            defined_regs: set[str] = {p[1] for p in fn.params}
            block_names = {b.name.lstrip("%") for b in fn.blocks}
            for idx, bb in enumerate(fn.blocks):
                if idx > 0:
                    lbl = f"%{bb.name.lstrip('%')}"
                    if lbl in defined_regs:
                        errors.append(f"{fn.name}: duplicate block label {lbl}")
                    defined_regs.add(lbl)
                seen_non_phi = False
                for inst in bb.instructions:
                    if isinstance(inst, PHINode):
                        if seen_non_phi:
                            errors.append(f"{fn.name}:{bb.name}: PHI node after non-PHI instruction")
                        for _, inc_lbl in inst.incoming:
                            clean = inc_lbl.lstrip("%")
                            if clean not in block_names and clean != "0":
                                errors.append(f"{fn.name}:{bb.name}: PHI references unknown block %{clean}")
                    else:
                        seen_non_phi = True
                    if inst.result is not None and not inst.ty.is_void:
                        reg = inst.result if inst.result.startswith("%") else f"%{inst.result}"
                        if reg in defined_regs:
                            errors.append(f"{fn.name}:{bb.name}: duplicate SSA definition {reg}")
                        defined_regs.add(reg)
                if bb.instructions and not bb.instructions[-1].is_terminator and not isinstance(bb.instructions[-1], RawInstruction):
                    errors.append(f"{fn.name}:{bb.name}: basic block does not end with a terminator")
        return errors


class IRBuilder:
    """Ergonomic LLVM-style IRBuilder targeting an active LLVMBasicBlock."""

    def __init__(self, fn: LLVMFunction, bb: Optional[LLVMBasicBlock] = None) -> None:
        self.fn = fn
        self.bb = bb or (fn.blocks[-1] if fn.blocks else fn.add_block("entry"))

    def set_insert_point(self, bb: LLVMBasicBlock) -> None:
        self.bb = bb

    def _emit(self, inst: Instruction) -> SSAReg:
        self.bb.append(inst)
        assert inst.value_ref is not None
        return inst.value_ref

    def create_binop(
        self,
        opcode: Opcode,
        lhs: LLVMValue,
        rhs: LLVMValue,
        *,
        name: Optional[str] = None,
        nuw: bool = False,
        nsw: bool = False,
        exact: bool = False,
        fmf: Optional[FastMathFlags] = None,
    ) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(
            BinaryOperator(opcode=opcode, ty=lhs.ty, result=reg, lhs=lhs, rhs=rhs, nuw=nuw, nsw=nsw, exact=exact, fmf=fmf)
        )

    def create_fneg(self, operand: LLVMValue, *, fmf: Optional[FastMathFlags] = None, name: Optional[str] = None) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(UnaryOperator(opcode=Opcode.FNEG, ty=operand.ty, result=reg, operand=operand, fmf=fmf))

    def create_cast(self, opcode: Opcode, src: LLVMValue, dst_ty: LLVMType, *, name: Optional[str] = None) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(CastInst(opcode=opcode, ty=dst_ty, result=reg, src=src))

    def create_icmp(self, pred: str, lhs: LLVMValue, rhs: LLVMValue, *, name: Optional[str] = None) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        res_ty: LLVMType = VectorType(I1, lhs.ty.count) if isinstance(lhs.ty, VectorType) else I1
        return self._emit(CmpInst(opcode=Opcode.ICMP, ty=res_ty, result=reg, pred=pred, lhs=lhs, rhs=rhs))

    def create_fcmp(
        self, pred: str, lhs: LLVMValue, rhs: LLVMValue, *, fmf: Optional[FastMathFlags] = None, name: Optional[str] = None
    ) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        res_ty: LLVMType = VectorType(I1, lhs.ty.count) if isinstance(lhs.ty, VectorType) else I1
        return self._emit(CmpInst(opcode=Opcode.FCMP, ty=res_ty, result=reg, pred=pred, lhs=lhs, rhs=rhs, fmf=fmf))

    def create_load(self, ty: LLVMType, ptr: LLVMValue, *, align: Optional[int] = None, name: Optional[str] = None) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(LoadInst(opcode=Opcode.LOAD, ty=ty, result=reg, ptr=ptr, align=align))

    def create_store(self, value: LLVMValue, ptr: LLVMValue, *, align: Optional[int] = None) -> StoreInst:
        inst = StoreInst(value=value, ptr=ptr, align=align)
        self.bb.append(inst)
        return inst

    def create_gep(
        self,
        source_elem_ty: LLVMType,
        base_ptr: LLVMValue,
        indices: list[LLVMValue],
        *,
        inbounds: bool = False,
        name: Optional[str] = None,
    ) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        addrspace = base_ptr.ty.addrspace if isinstance(base_ptr.ty, PointerType) else 0
        res_ty = PointerType(source_elem_ty if isinstance(base_ptr.ty, PointerType) and base_ptr.ty.pointee else None, addrspace)
        return self._emit(
            GetElementPtrInst(
                opcode=Opcode.GETELEMENTPTR,
                ty=res_ty,
                result=reg,
                source_elem_ty=source_elem_ty,
                base_ptr=base_ptr,
                indices=indices,
                inbounds=inbounds,
            )
        )

    def create_phi(self, ty: LLVMType, incoming: list[tuple[LLVMValue, str]], *, name: Optional[str] = None) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(PHINode(opcode=Opcode.PHI, ty=ty, result=reg, incoming=incoming))

    def create_select(
        self,
        cond: LLVMValue,
        true_val: LLVMValue,
        false_val: LLVMValue,
        *,
        fmf: Optional[FastMathFlags] = None,
        name: Optional[str] = None,
    ) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(
            SelectInst(opcode=Opcode.SELECT, ty=true_val.ty, result=reg, cond=cond, true_val=true_val, false_val=false_val, fmf=fmf)
        )

    def create_call(
        self,
        ret_ty: LLVMType,
        callee_name: str,
        args: list[LLVMValue],
        *,
        tail: Optional[str] = None,
        fmf: Optional[FastMathFlags] = None,
        attrs: Optional[list[str]] = None,
        name: Optional[str] = None,
    ) -> Optional[SSAReg]:
        reg = None if ret_ty.is_void else (name or self.fn.alloc_reg())
        inst = CallInst(
            opcode=Opcode.CALL,
            ty=ret_ty,
            result=reg,
            callee=GlobalRef(ret_ty, callee_name),
            args=args,
            tail=tail,
            fmf=fmf,
            attrs=list(attrs or ()),
        )
        self.bb.append(inst)
        return inst.value_ref

    def create_extract_element(self, vec: LLVMValue, index: LLVMValue, *, name: Optional[str] = None) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        elem_ty = vec.ty.elem if isinstance(vec.ty, VectorType) else vec.ty
        return self._emit(ExtractElementInst(opcode=Opcode.EXTRACTELEMENT, ty=elem_ty, result=reg, vec=vec, index=index))

    def create_insert_element(
        self, vec: LLVMValue, elem: LLVMValue, index: LLVMValue, *, name: Optional[str] = None
    ) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(InsertElementInst(opcode=Opcode.INSERTELEMENT, ty=vec.ty, result=reg, vec=vec, elem=elem, index=index))

    def create_shuffle_vector(
        self, vec1: LLVMValue, vec2: LLVMValue, mask: LLVMValue, res_ty: LLVMType, *, name: Optional[str] = None
    ) -> SSAReg:
        reg = name or self.fn.alloc_reg()
        return self._emit(ShuffleVectorInst(opcode=Opcode.SHUFFLEVECTOR, ty=res_ty, result=reg, vec1=vec1, vec2=vec2, mask=mask))

    def create_br(self, target_label: str) -> BranchInst:
        inst = BranchInst(true_label=target_label)
        self.bb.append(inst)
        return inst

    def create_cond_br(self, cond: LLVMValue, true_label: str, false_label: str) -> BranchInst:
        inst = BranchInst(true_label=true_label, cond=cond, false_label=false_label)
        self.bb.append(inst)
        return inst

    def create_ret(self, value: Optional[LLVMValue] = None) -> ReturnInst:
        inst = ReturnInst(value=value)
        self.bb.append(inst)
        return inst


_BB_HDR_RE = re.compile(r"^([A-Za-z0-9_.-]+):(?:\s*;\s*preds\s*=\s*(.*))?$")
_ASSIGN_RE = re.compile(r"^\s*(%[A-Za-z0-9_.-]+)\s*=\s*([a-z_]+)\b")


def build_module_from_ir_lines(
    fn_name: str,
    body_lines: list[str],
    declarations: dict[str, str],
    shared_globals: list[str],
    data_layout: str,
    target_triple: str,
) -> LLVMModule:
    """Wrap lowered IR instruction lines into a structured, verifiable LLVMModule."""
    mod = LLVMModule(name=fn_name, data_layout=data_layout, target_triple=target_triple)
    for gline in shared_globals:
        # Parse "@shared_N = internal addrspace(3) global [M x i32] undef, align 4"
        m = re.match(r"^@(\S+)\s*=\s*(\S+)\s+addrspace\((\d+)\)\s+global\s+(.+?)\s+undef(?:,\s*align\s+(\d+))?$", gline.strip())
        if m:
            mod.globals.append(
                LLVMGlobalVariable(
                    name=m.group(1),
                    ty=parse_llvm_type(m.group(4)),
                    addrspace=int(m.group(3)),
                    linkage=m.group(2),
                    align=int(m.group(5)) if m.group(5) else None,
                )
            )
    fn = LLVMFunction(name=fn_name, fn_type=FunctionType(VOID, ()))
    cur_bb = fn.add_block("0")
    for line in body_lines:
        stripped = line.strip()
        if not stripped:
            continue
        hm = _BB_HDR_RE.match(stripped)
        if hm:
            preds = [p.strip() for p in (hm.group(2) or "").split(",") if p.strip()]
            cur_bb = fn.add_block(hm.group(1), preds=preds)
            continue
        am = _ASSIGN_RE.match(line)
        res = am.group(1) if am else None
        op_str = am.group(2) if am else stripped.split()[0]
        try:
            op = Opcode(op_str)
        except ValueError:
            op = Opcode.CALL
        cur_bb.append(RawInstruction(opcode=op, ty=I1 if res else VOID, result=res, raw_line=line))
    mod.functions.append(fn)
    for k, v in declarations.items():
        mod.add_declaration(k, v)
    return mod
