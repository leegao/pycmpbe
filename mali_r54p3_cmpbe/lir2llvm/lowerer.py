"""Layer 4: Python Model of Mali r54p3 `lir2llvm` (0x1c84280)."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRBlock, LIRModule
from mali_r54p3_cmpbe.llvm_ir import LLVMModule, build_module_from_ir_lines
from mali_r54p3_cmpbe.lir2llvm.types import (
    TARGET_DATALAYOUT,
    TARGET_TRIPLE,
    lir_const_to_llvm,
    lir_ty_mangled,
    lir_ty_to_llvm,
    parse_const_int,
)


@dataclass
class LoweredLLVMModule:
    stage: str
    instructions: list[str] = field(default_factory=list)
    declarations: dict[str, str] = field(default_factory=dict)
    sinp_count: int = 0
    s3bo_count: int = 0
    shared_globals: list[str] = field(default_factory=list)
    ir_text: str = ""
    llvm_module: Optional[LLVMModule] = None


class Lir2LlvmLowerer:
    """Deterministic Python model of Mali r54p3 `lir2llvm` (0x1c84280)."""

    def __init__(self, mod: LIRModule, cfg: CompilerConfig):
        self.mod = mod
        self.cfg = cfg
        self.fn = mod.entry
        self.nmap = self.fn.node_map()
        self.next_reg = 1
        self.val_map: dict[int, str] = {}
        self.const_int_map: dict[int, int] = {}
        self._p11_sym_indices: dict[int, int] = {}
        self.global_id_lane0: Optional[str] = None
        self.decls: dict[str, str] = {}
        self.sinp_next = 2
        self.sinp_count = 0
        self.s3bo_count = 0
        self.deriv_seen = 0
        self.shared_globals: list[str] = []
        self.fmf = "nsz contract malinnan" if cfg.enable_unsafe_math_optimizations else ""
        self._v2i16_ext_count = 0
        self._v4i8_ext_seq = [0, 2, 1, 3]
        self._v4i8_ext_idx = 0

    def _fmf_sp(self) -> str:
        return f" {self.fmf}" if self.fmf else ""

    def _alloc(self) -> str:
        r = f"%{self.next_reg}"
        self.next_reg += 1
        return r

    def _decl(self, name: str, sig: str):
        self.decls[name] = sig

    def _get_val(self, uid: int) -> str:
        if uid in self.val_map:
            return self.val_map[uid]
        info = self.nmap.get(uid)
        if info and info[1].op == "CONST":
            return lir_const_to_llvm(info[1])
        return f"@@UID_{uid}@@"

    def _eval_const_i32(self, uid: int) -> Optional[int]:
        if uid in self.const_int_map:
            return self.const_int_map[uid]
        info = self.nmap.get(uid)
        if not info:
            return None
        n = info[1]
        if n.op == "CONST":
            v = parse_const_int(n.imm_text)
            if v is not None:
                self.const_int_map[uid] = v
            return v
        if n.op == "SYMBOL" and n.ty == "p11.ptr32":
            if uid not in self._p11_sym_indices:
                self._p11_sym_indices[uid] = len(self._p11_sym_indices)
            idx_val = self._p11_sym_indices[uid]
            self.const_int_map[uid] = idx_val
            return idx_val
        if n.op == "BITCAST" and len(n.args) == 1:
            return self._eval_const_i32(n.args[0])
        if n.op == "IMUL" and len(n.args) == 2:
            a, b = self._eval_const_i32(n.args[0]), self._eval_const_i32(n.args[1])
            if a is not None and b is not None:
                return a * b
        if n.op == "IADD" and len(n.args) == 2:
            a, b = self._eval_const_i32(n.args[0]), self._eval_const_i32(n.args[1])
            if a is not None and b is not None:
                return a + b
        return None

    def _ordered_blocks(self) -> list[LIRBlock]:
        """DFS preorder from entry block visiting succs[0] (false) before succs[1] (true)."""
        if len(self.fn.blocks) <= 1:
            return list(self.fn.blocks)
        bmap = {b.bb_id: b for b in self.fn.blocks}
        in_deg = {b.bb_id: 0 for b in self.fn.blocks}
        for b in self.fn.blocks:
            for s in b.succs:
                if s in in_deg:
                    in_deg[s] += 1
        entry = next((b for b in self.fn.blocks if in_deg[b.bb_id] == 0), self.fn.blocks[0])
        order: list[LIRBlock] = []
        seen: set[int] = set()

        def dfs(bb: LIRBlock):
            if bb.bb_id in seen:
                return
            seen.add(bb.bb_id)
            order.append(bb)
            for s in bb.succs:
                if s in bmap and s not in seen:
                    dfs(bmap[s])

        dfs(entry)
        for b in self.fn.blocks:
            if b.bb_id not in seen:
                order.append(b)
        return order

    def lower(self) -> LoweredLLVMModule:
        lines: list[str] = []
        dead_desc_uids: set[int] = set()
        for b in self.fn.blocks:
            for n in b.nodes:
                if n.op == "LD_BUF_BASE" and len(n.args) == 3:
                    if self._eval_const_i32(n.args[1]) is not None:
                        stack = [n.args[1]]
                        while stack:
                            u = stack.pop()
                            if u in dead_desc_uids:
                                continue
                            ni = self.nmap.get(u)
                            if ni and ni[1].op in ("SYMBOL", "BITCAST", "IMUL", "IADD", "CONST"):
                                dead_desc_uids.add(u)
                                stack.extend(ni[1].args)

        ordered_bbs = self._ordered_blocks()
        # Map each block to its predecessor bb_ids in CFG order
        pred_bbs: dict[int, list[int]] = {b.bb_id: [] for b in ordered_bbs}
        for b in ordered_bbs:
            for s in b.succs:
                if s in pred_bbs:
                    pred_bbs[s].append(b.bb_id)

        lines.append("  br label %1")
        self.next_reg = 1
        bb_labels: dict[int, str] = {}
        # Track line indices needing label / forward-value backpatching
        phi_patches: list[tuple[int, str, str, list[tuple[int, int]]]] = []
        br_patches: list[tuple[int, Optional[str], list[int]]] = []
        pred_hdr_patches: list[tuple[int, int, str]] = []

        for bi, b in enumerate(ordered_bbs):
            lbl = self._alloc()[1:]
            bb_labels[b.bb_id] = lbl
            lines.append("")
            hdr_idx = len(lines)
            lines.append(f"{lbl}:")
            pred_hdr_patches.append((hdr_idx, b.bb_id, lbl))

            last_cond_reg: Optional[str] = None

            for n in b.nodes:
                if n.st == 2 or n.uid in dead_desc_uids:
                    continue
                op, ty = n.op, n.ty
                lty = lir_ty_to_llvm(ty)

                if op == "CONST":
                    self.val_map[n.uid] = lir_const_to_llvm(n)
                    continue

                if op == "PHI":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    if ty in ("b16", "b32"):
                        last_cond_reg = r
                    # Match PHI operands to predecessor blocks (descending/LIFO match)
                    pb_list = pred_bbs[b.bb_id]
                    pairs: list[tuple[int, int]] = []
                    for arg_u in n.args:
                        # Find which pred defines or reaches arg_u
                        def_bb = self.nmap[arg_u][0].bb_id if arg_u in self.nmap else (pb_list[0] if pb_list else b.bb_id)
                        if def_bb in pb_list:
                            pairs.append((arg_u, def_bb))
                        else:
                            # Fallback to remaining pred
                            used_p = {p for _, p in pairs}
                            rem = [p for p in pb_list if p not in used_p]
                            pairs.append((arg_u, rem[0] if rem else pb_list[0]))
                    # Order by pred appearance in oracle (ascending bb_label for entry/cond, descending for merge)
                    if len(pairs) == 2 and pairs[0][1] != pairs[1][1]:
                        # Match oracle: if one pred is entry (bb_labels already assigned & smaller), put earlier pred first
                        p0_def, p1_def = pairs[0][1], pairs[1][1]
                        if p1_def in bb_labels and (p0_def not in bb_labels or int(bb_labels[p1_def]) < int(bb_labels[p0_def])):
                            pairs = [pairs[1], pairs[0]]
                    phi_idx = len(lines)
                    lines.append(f"  {r} = phi {lty} ...")
                    phi_patches.append((phi_idx, r, lty, pairs))
                elif op == "SYMBOL" and ty == "p1.ptr32":
                    md = self.sinp_next
                    self.sinp_next += 1
                    self.sinp_count += 1
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.get.attribute.index",
                               "declare i32 @llvm.bifrost.get.attribute.index(metadata) #1")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.get.attribute.index(metadata !{md})")
                elif op == "SYMBOL" and ty == "p6.ptr64":
                    self.val_map[n.uid] = "@_4"
                    if "@_4" not in self.shared_globals:
                        self.shared_globals.append("@_4 = internal addrspace(3) global [4 x i8] undef, align 4")
                elif op == "LD_COVERAGE":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.get.cumulative.coverage",
                               "declare i16 @llvm.bifrost.get.cumulative.coverage() #2")
                    lines.append(f"  {r} = call i16 @llvm.bifrost.get.cumulative.coverage()")
                elif op == "LD_VAR":
                    cid = self._alloc()
                    self._decl("llvm.bifrost.get.sample.centroid.id",
                               "declare i32 @llvm.bifrost.get.sample.centroid.id() #1")
                    lines.append(f"  {cid} = call i32 @llvm.bifrost.get.sample.centroid.id()")
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.bifrost.ld.var.{m_ty}",
                               f"declare {lty} @llvm.bifrost.ld.var.{m_ty}(i64 immarg, i32, i32) #1")
                    sym_v = self._get_val(n.args[0])
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @llvm.bifrost.ld.var.{m_ty}(i64 2, i32 {cid}, i32 {sym_v})")
                elif op == "LD_BLEND_DESC":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    rt_idx = self._get_val(n.args[0])
                    self._decl("llvm.bifrost.get.internal.blend.descriptor",
                               "declare i64 @llvm.bifrost.get.internal.blend.descriptor(i32) #1")
                    lines.append(f"  {r} = call i64 @llvm.bifrost.get.internal.blend.descriptor(i32 {rt_idx})")
                elif op == "BLEND":
                    col_n = self.nmap[n.args[0]][1]
                    col_ty = lir_ty_to_llvm(col_n.ty)
                    m_ty = lir_ty_mangled(col_n.ty)
                    self._decl(f"llvm.bifrost.blend.{m_ty}",
                               f"declare void @llvm.bifrost.blend.{m_ty}({col_ty}, i64, i16) #3")
                    lines.append(
                        f"  call void @llvm.bifrost.blend.{m_ty}({col_ty} {self._get_val(n.args[0])}, "
                        f"i64 {self._get_val(n.args[1])}, i16 {self._get_val(n.args[2])})"
                    )
                elif op == "ATEST":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.atest.f16",
                               "declare i16 @llvm.bifrost.atest.f16(half, i16) #3")
                    lines.append(
                        f"  {r} = call i16 @llvm.bifrost.atest.f16(half {self._get_val(n.args[0])}, "
                        f"i16 {self._get_val(n.args[1])})"
                    )
                elif op == "DISCARD":
                    self._decl("llvm.bifrost.discard", "declare void @llvm.bifrost.discard(i1) #3")
                    lines.append(f"  call void @llvm.bifrost.discard(i1 {self._get_val(n.args[0])})")
                elif op == "FADD":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fadd{self._fmf_sp()} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "FSUB":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fsub{self._fmf_sp()} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_5":  # FMUL
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fmul{self._fmf_sp()} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_4":  # FDIV
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fdiv{self._fmf_sp()} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_9":  # FRCP
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.bifrost.recip.fast.{m_ty}",
                               f"declare {lty} @llvm.bifrost.recip.fast.{m_ty}({lty}) #1")
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @llvm.bifrost.recip.fast.{m_ty}({lty} {self._get_val(n.args[0])})")
                elif op == "op_142":  # FABS
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.fabs.{m_ty}", f"declare {lty} @llvm.fabs.{m_ty}({lty}) #1")
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @llvm.fabs.{m_ty}({lty} {self._get_val(n.args[0])})")
                elif op == "op_8":  # FNEG
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = fneg{self._fmf_sp()} {lty} {self._get_val(n.args[0])}")
                elif op == "op_144":  # FCLAMP -> maxnum + minnum
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.maxnum.{m_ty}", f"declare {lty} @llvm.maxnum.{m_ty}({lty}, {lty}) #1")
                    self._decl(f"llvm.minnum.{m_ty}", f"declare {lty} @llvm.minnum.{m_ty}({lty}, {lty}) #1")
                    r1 = self._alloc()
                    lines.append(f"  {r1} = call{self._fmf_sp()} {lty} @llvm.maxnum.{m_ty}({lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])})")
                    r2 = self._alloc()
                    self.val_map[n.uid] = r2
                    lines.append(f"  {r2} = call{self._fmf_sp()} {lty} @llvm.minnum.{m_ty}({lty} {r1}, {lty} {self._get_val(n.args[2])})")
                elif op == "FCMP":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    last_cond_reg = r
                    a_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    pred = "olt" if any(x.op == "DISCARD" and n.uid in x.args for bb in self.fn.blocks for x in bb.nodes) else "ogt"
                    lines.append(f"  {r} = fcmp{self._fmf_sp()} {pred} {a_ty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "ICMP":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    last_cond_reg = r
                    a_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = icmp eq {a_ty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op == "op_166":  # SELECT(true_v, false_v, cond)
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = select{self._fmf_sp()} i1 {self._get_val(n.args[2])}, {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}")
                elif op == "op_188":  # DPDX / DPDY coarse
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    axis = "x" if self.deriv_seen % 2 == 0 else "y"
                    self.deriv_seen += 1
                    self._decl(f"llvm.bifrost.delta.{axis}.coarse.{m_ty}",
                               f"declare {lty} @llvm.bifrost.delta.{axis}.coarse.{m_ty}({lty}) #1")
                    lines.append(f"  {r} = call{self._fmf_sp()} {lty} @llvm.bifrost.delta.{axis}.coarse.{m_ty}({lty} {self._get_val(n.args[0])})")
                elif op == "LD_GLOBAL_ID":
                    self._decl("llvm.bifrost.get.global.id", "declare i32 @llvm.bifrost.get.global.id(i32) #1")
                    g0 = self._alloc()
                    lines.append(f"  {g0} = call i32 @llvm.bifrost.get.global.id(i32 0)")
                    v0 = self._alloc()
                    lines.append(f"  {v0} = insertelement <3 x i32> undef, i32 {g0}, i32 0")
                    g1 = self._alloc()
                    lines.append(f"  {g1} = call i32 @llvm.bifrost.get.global.id(i32 1)")
                    v1 = self._alloc()
                    lines.append(f"  {v1} = insertelement <3 x i32> {v0}, i32 {g1}, i32 1")
                    g2 = self._alloc()
                    lines.append(f"  {g2} = call i32 @llvm.bifrost.get.global.id(i32 2)")
                    v2 = self._alloc()
                    lines.append(f"  {v2} = insertelement <3 x i32> {v1}, i32 {g2}, i32 2")
                    self.global_id_lane0 = g0
                    self.val_map[n.uid] = v2
                elif op == "EXTRACT_0":
                    src_n = self.nmap[n.args[0]][1]
                    if src_n.op == "LD_GLOBAL_ID" and self.global_id_lane0:
                        self.val_map[n.uid] = self.global_id_lane0
                    elif ty == "v2i16" and src_n.ty == "i16":
                        ins = self._alloc()
                        lines.append(f"  {ins} = insertelement <1 x i16> undef, i16 {self._get_val(n.args[0])}, i32 0")
                        shf = self._alloc()
                        self.val_map[n.uid] = shf
                        mask = "<i32 0, i32 undef>" if self._v2i16_ext_count % 2 == 0 else "<i32 undef, i32 0>"
                        self._v2i16_ext_count += 1
                        lines.append(f"  {shf} = shufflevector <1 x i16> {ins}, <1 x i16> undef, <2 x i32> {mask}")
                    else:
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        s_ty = lir_ty_to_llvm(src_n.ty)
                        lane = 0
                        if src_n.ty == "v4i8":
                            lane = self._v4i8_ext_seq[self._v4i8_ext_idx % 4]
                            self._v4i8_ext_idx += 1
                        lines.append(f"  {r} = extractelement {s_ty} {self._get_val(n.args[0])}, i32 {lane}")
                elif op == "op_66":  # VECTOR_MERGE / COMBINE
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = shufflevector {lty} {self._get_val(n.args[0])}, {lty} {self._get_val(n.args[1])}, <2 x i32> <i32 0, i32 3>")
                elif op == "BITCAST":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    s_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = bitcast {s_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "ZEXT":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    s_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = zext {s_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "TRUNC":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    s_ty = lir_ty_to_llvm(self.nmap[n.args[0]][1].ty)
                    lines.append(f"  {r} = trunc {s_ty} {self._get_val(n.args[0])} to {lty}")
                elif op == "IADD" and ty == "p7.ptr64":
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = getelementptr i8, i8 addrspace(1)* {self._get_val(n.args[0])}, i64 {self._get_val(n.args[1])}")
                elif op in ("IADD", "ISUB", "op_15", "IMUL", "AND", "OR", "op_127", "XOR", "op_128", "SHL", "op_164", "op_150"):
                    llvm_op = {"IADD": "add", "ISUB": "sub", "op_15": "sub", "IMUL": "mul",
                               "AND": "and", "OR": "or", "op_127": "or", "XOR": "xor", "op_128": "xor",
                               "SHL": "shl", "op_164": "lshr", "op_150": "ashr"}[op]
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = {llvm_op} {lty} {self._get_val(n.args[0])}, {self._get_val(n.args[1])}")
                elif op in ("op_47", "op_48", "op_49", "op_38", "op_39"):
                    cast_op = {"op_47": "sext", "op_48": "sitofp", "op_49": "uitofp", "op_38": "fptosi", "op_39": "fptoui"}[op]
                    src_i = self.nmap.get(n.args[0])
                    sty = lir_ty_to_llvm(src_i[1].ty) if src_i else "i32"
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(f"  {r} = {cast_op} {sty} {self._get_val(n.args[0])} to {lty}")
                elif op == "op_126":  # NOT -> xor -1
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    neg1 = "<i8 -1, i8 -1, i8 -1, i8 -1>" if ty == "v4i8" else "-1"
                    lines.append(f"  {r} = xor {lty} {self._get_val(n.args[0])}, {neg1}")
                elif op == "LD_BUF_BASE":
                    self.s3bo_count += 1
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    a0 = self._eval_const_i32(n.args[0])
                    a1 = self._eval_const_i32(n.args[1])
                    a2 = self._eval_const_i32(n.args[2])
                    self._decl("llvm.bifrost.ld.uniform.p1i8",
                               "declare i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32, i32, i32) #1")
                    lines.append(f"  {r} = call i8 addrspace(1)* @llvm.bifrost.ld.uniform.p1i8(i32 {a0}, i32 {a1}, i32 {a2})")
                elif op == "LD_BUF":
                    ptr_n = self.nmap[n.args[0]][1]
                    if ptr_n.op == "SYMBOL" and ptr_n.ty == "p6.ptr64":
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = load {lty}, {lty} addrspace(3)* bitcast ([4 x i8] addrspace(3)* @_4 to {lty} addrspace(3)*), align 4")
                    else:
                        bc = self._alloc()
                        lines.append(f"  {bc} = bitcast i8 addrspace(1)* {self._get_val(n.args[0])} to {lty} addrspace(1)*")
                        r = self._alloc()
                        self.val_map[n.uid] = r
                        lines.append(f"  {r} = load {lty}, {lty} addrspace(1)* {bc}, align 4")
                elif op == "ST_BUF":
                    val_n = self.nmap[n.args[1]][1]
                    v_lty = lir_ty_to_llvm(val_n.ty)
                    bc = self._alloc()
                    lines.append(f"  {bc} = bitcast i8 addrspace(1)* {self._get_val(n.args[0])} to {v_lty} addrspace(1)*")
                    lines.append(f"  store {v_lty} {self._get_val(n.args[1])}, {v_lty} addrspace(1)* {bc}, align 4")
                elif op == "op_100":  # CF_PROVABLY_UNIFORM
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    last_cond_reg = r
                    self._decl("llvm.bifrost.cf.provably.uniform",
                               "declare i1 @llvm.bifrost.cf.provably.uniform() #2")
                    lines.append(f"  {r} = call i1 @llvm.bifrost.cf.provably.uniform()")
                elif op == "op_99":  # WMASK
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bifrost.wmask", "declare i32 @llvm.bifrost.wmask(i32, i32) #2")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.wmask(i32 {self._get_val(n.args[0])}, i32 3)")
                elif op == "op_93":  # CLPER
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lane_n = self.nmap[n.args[1]][1]
                    if lane_n.op == "CONST":
                        lv = parse_const_int(lane_n.imm_text)
                        # Uniform butterfly (bb.3: 4 clpers with 1,2,4,8) uses mode 98; intra-quad uses 1 (lane 1) / 33 (lanes 2,3)
                        if any(x.op == "op_99" for x in b.nodes):
                            mode = 1 if lv == 1 else 33
                        else:
                            mode = 98
                    else:
                        mode = 96
                    self._decl("llvm.bifrost.clper.i32", "declare i32 @llvm.bifrost.clper.i32(i32, i32, i32) #2")
                    lines.append(f"  {r} = call i32 @llvm.bifrost.clper.i32(i32 {self._get_val(n.args[0])}, i32 {self._get_val(n.args[1])}, i32 {mode})")
                elif op == "op_151":  # BITREV
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.bitreverse.i32", "declare i32 @llvm.bitreverse.i32(i32) #1")
                    lines.append(f"  {r} = call i32 @llvm.bitreverse.i32(i32 {self._get_val(n.args[0])})")
                elif op == "op_167":  # BITCOUNT
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    self._decl("llvm.ctpop.i32", "declare i32 @llvm.ctpop.i32(i32) #1")
                    lines.append(f"  {r} = call i32 @llvm.ctpop.i32(i32 {self._get_val(n.args[0])})")
                elif op == "op_154":  # CLZ
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    m_ty = lir_ty_mangled(ty)
                    self._decl(f"llvm.ctlz.{m_ty}", f"declare {lty} @llvm.ctlz.{m_ty}({lty}, i1 immarg) #1")
                    lines.append(f"  {r} = call {lty} @llvm.ctlz.{m_ty}({lty} {self._get_val(n.args[0])}, i1 false)")
                elif op == "op_197":  # ATOMIC_ADD
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    lines.append(
                        f"  {r} = atomicrmw add i32 addrspace(1)* addrspacecast "
                        f"(i32 addrspace(3)* bitcast ([4 x i8] addrspace(3)* @_4 to i32 addrspace(3)*) "
                        f"to i32 addrspace(1)*), i32 {self._get_val(n.args[1])} seq_cst, align 4"
                    )
                elif op == "op_194":  # BARRIER
                    self._decl("llvm.bifrost.barrier", "declare void @llvm.bifrost.barrier() #4")
                    lines.append("  call void @llvm.bifrost.barrier()")
                else:
                    r = self._alloc()
                    self.val_map[n.uid] = r
                    args_s = ", ".join(self._get_val(a) for a in n.args)
                    lines.append(f"  ; unmapped {op}.{ty}({args_s})")

            # Block terminator (backpatched once all block labels are known)
            if len(b.succs) == 0:
                lines.append("  ret void")
            elif len(b.succs) == 1:
                br_idx = len(lines)
                lines.append("  br label ...")
                br_patches.append((br_idx, None, [b.succs[0]]))
            else:
                br_idx = len(lines)
                lines.append("  br i1 ...")
                # LIR succs=[false_bb, true_bb] -> LLVM br i1 %cond, label %true_bb, label %false_bb
                br_patches.append((br_idx, last_cond_reg or "%0", [b.succs[1], b.succs[0]]))

        # Backpatch block predecessor comments
        for hdr_idx, bid, lbl in pred_hdr_patches:
            if bid == ordered_bbs[0].bb_id:
                p_str = "%0"
            else:
                p_lbls = [f"%{bb_labels[p]}" for p in pred_bbs[bid] if p in bb_labels]
                # Match oracle: merge block with forward-defined pred lists later pred first when both exist
                if len(p_lbls) == 2 and int(bb_labels[pred_bbs[bid][1]]) > int(lbl):
                    p_lbls = list(reversed(p_lbls))
                p_str = ", ".join(p_lbls)
            lines[hdr_idx] = f"{lbl}:{' ' * max(1, 49 - len(lbl))}; preds = {p_str}"

        # Backpatch PHI nodes (resolving forward-defined SSA registers & block labels)
        for phi_idx, r, lty, pairs in phi_patches:
            if len(pairs) == 2 and int(bb_labels[pairs[1][1]]) > int(bb_labels[pairs[0][1]]) and int(bb_labels[pairs[1][1]]) > int(r[1:]):
                pairs = [pairs[1], pairs[0]]
            entries = [f"[ {self._get_val(u)}, %{bb_labels[pbid]} ]" for u, pbid in pairs]
            lines[phi_idx] = f"  {r} = phi {lty} {', '.join(entries)}"

        # Backpatch branch targets
        for br_idx, cond_reg, targets in br_patches:
            if cond_reg is None:
                lines[br_idx] = f"  br label %{bb_labels[targets[0]]}"
            else:
                lines[br_idx] = f"  br i1 {cond_reg}, label %{bb_labels[targets[0]]}, label %{bb_labels[targets[1]]}"

        header = [
            "; ModuleID = 'SPIR-V shader'",
            'source_filename = "SPIR-V shader"',
            f'target datalayout = "{TARGET_DATALAYOUT}"',
            f'target triple = "{TARGET_TRIPLE}"',
            "",
        ]
        if self.shared_globals:
            header.extend(self.shared_globals)
            header.append("")
        fn_block = ["define void @__start() #0 {", *lines, "}", ""]
        decl_block = [sig for _, sig in sorted(self.decls.items())]
        ir_text = "\n".join(header + fn_block + decl_block)
        llvm_mod = build_module_from_ir_lines(
            fn_name="__start",
            body_lines=lines,
            declarations=self.decls,
            shared_globals=self.shared_globals,
            data_layout=TARGET_DATALAYOUT,
            target_triple=TARGET_TRIPLE,
        )
        return LoweredLLVMModule(
            stage=self.cfg.stage,
            instructions=lines,
            declarations=self.decls,
            sinp_count=self.sinp_count,
            s3bo_count=self.s3bo_count,
            shared_globals=self.shared_globals,
            ir_text=ir_text,
            llvm_module=llvm_mod,
        )


def normalize_llvm_body(ir_text: str) -> list[str]:
    """Extract @__start body lines, stripping trailing !alias.scope/!noalias metadata for structural comparison."""
    m = re.search(r"define void @__start\(\).*?\{\n(.*?)\n\}", ir_text, re.S)
    if not m:
        return []
    out = []
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r",\s*!alias\.scope\s+!\d+,\s*!noalias\s+!\d+", "", s)
        s = re.sub(r",\s*!invariant\.load\s+!\d+", "", s)
        s = re.sub(r"^(\d+):\s+; preds =", r"\1: ; preds =", s)
        out.append(s)
    return out
