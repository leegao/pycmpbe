"""Stage 5 & Stage 6 Loop, If-Conversion & Range passes: loop_unroll, conditional_select, range_analysis."""
from __future__ import annotations

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule, LIRNode


def p_loop_unroll(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if not cfg.aggressive_unrolling:
        return False
    mod.metadata["loop_unroll_checked"] = True
    return False


def p_conditional_select(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """If-convert conditional DISCARD triangle (probe_07 #35)."""
    changed = False
    for fn in mod.functions:
        for b in fn.blocks:
            if len(b.succs) == 2 and b.nodes:
                cond_node = next((n for n in reversed(b.nodes) if n.op in ("FCMP", "ICMP")), None)
                if cond_node is None:
                    continue
                cond_uid = cond_node.uid
                # Check if succs[1] contains solely CONST(0xffff) + DISCARD
                t_bb = fn.block_by_id(b.succs[1])
                if t_bb and len(t_bb.nodes) == 2 and t_bb.nodes[0].op == "CONST" and t_bb.nodes[1].op == "DISCARD":
                    disc = LIRNode(uid=fn.alloc_uid(), op="DISCARD", ty=t_bb.nodes[1].ty, args=[cond_uid])
                    c0 = LIRNode(uid=fn.alloc_uid(), op="CONST", ty="b16", imm_text="0 (0x0)")
                    b.nodes.extend([disc, c0])
                    t_bb.nodes[0].st = 2
                    t_bb.nodes = [t_bb.nodes[0]]
                    changed = True
    return changed




def p_range_analysis(mod: LIRModule, cfg: CompilerConfig) -> bool:
    changed = False
    for fn in mod.functions:
        if fn.sweep_st2():
            changed = True
    return changed
