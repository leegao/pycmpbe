"""Stage 6-8 Precision, Metadata, Robustness & Variant policy passes."""
from __future__ import annotations

from typing import Callable

from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule, LIRNode


def p_optimize_precision(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if not cfg.allow_fp16():
        mod.metadata["precision_narrowing"] = "disabled_by_config"
        return False
    mod.metadata["precision_narrowing"] = "enabled"
    return False


def p_varying_precision(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if not cfg.allow_fp16():
        return False
    return False


def p_mix_fast_path(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False


# ---- Stage 7 & 8: Lowering, AddrAlloc, Vectorizer, Graphics/RT/Variants ----
def find_ssbo_stores_recurse(
    uid: int,
    users_map: dict[int, list[LIRNode]],
    visited: set[int],
) -> bool:
    """Recursively check whether an SSBO symbol flows to any store (find_ssbo_stores_recurse 0x1d81760)."""
    if uid in visited:
        return False
    visited.add(uid)
    for user in users_map.get(uid, []):
        if user.op in ("ST_BUF", "ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX", "ATOMIC_AND",
                       "ATOMIC_OR", "ATOMIC_XOR", "ATOMIC_XCHG", "ATOMIC_CMPXCHG",
                       "op_197", "op_208", "op_209", "op_210", "op_216", "op_231", "op_232"):
            return True
        if user.op in ("LD_BUF", "LD_BUF_BASE"):
            continue
        if find_ssbo_stores_recurse(user.uid, users_map, visited):
            return True
    return False


def p_program_metadata_pass(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Collect shader-wide metadata including SSBO store analysis (0x1d81440, 0x1d81760)."""
    ops = {n.op for fn in mod.functions for b in fn.blocks for n in b.nodes}
    has_ssbo_store = False
    for fn in mod.functions:
        users_map: dict[int, list[LIRNode]] = {}
        symbols: list[LIRNode] = []
        for b in fn.blocks:
            for n in b.nodes:
                if n.op == "SYMBOL" and ".p11." in n.ty:
                    symbols.append(n)
                for a in n.args:
                    users_map.setdefault(a, []).append(n)
        for sym in symbols:
            if find_ssbo_stores_recurse(sym.uid, users_map, set()):
                has_ssbo_store = True
    mod.metadata.update({
        "has_discard": "DISCARD" in ops,
        "has_atest": "ATEST" in ops,
        "has_blend": "BLEND" in ops,
        "has_ssbo_store": has_ssbo_store,
        "robustness": cfg.has_robustness(),
        "unsafe_math": cfg.enable_unsafe_math_optimizations,
        "allow_fp16": cfg.allow_fp16(),
    })
    return False


def init_addr_alloc_context(mod: LIRModule) -> dict:
    """Initialize resource address-allocation context (cmpbep_init_addr_alloc_context 0x1d95650)."""
    return {"symbols": [], "sets": {}, "fixed_uniforms": []}


def find_symbols_for_address_allocation(mod: LIRModule, ctx: dict) -> None:
    """Collect resource symbols across functions (cmpbep_find_symbols_for_address_allocation 0x1d94990)."""
    for fn in mod.functions:
        for b in fn.blocks:
            for n in b.nodes:
                if n.op == "SYMBOL":
                    ctx["symbols"].append((n.uid, n.ty))


def allocate_address_from_resource_layout(sym: tuple[int, str], slot: int) -> dict:
    """Assign descriptor slot from resource layout (allocate_address_from_resource_layout 0x1d94080)."""
    return {"uid": sym[0], "ty": sym[1], "slot": slot}


def allocate_addresses_from_locations_for_set(ctx: dict, set_id: int) -> list[dict]:
    """Allocate descriptor addresses for a descriptor set (0x1d95180)."""
    return [allocate_address_from_resource_layout(sym, idx) for idx, sym in enumerate(ctx["symbols"])]


def allocate_addresses_for_fixed_uniforms(ctx: dict) -> None:
    """Allocate fixed uniform buffer offsets (cmpbep_allocate_addresses_for_fixed_uniforms 0x1d94d20)."""
    ctx["fixed_uniforms"] = [s for s in ctx["symbols"] if ".p10." in s[1]]


def p_spirv_addr_alloc(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """SPIR-V descriptor/uniform address allocation (0x1d93790)."""
    ctx = init_addr_alloc_context(mod)
    find_symbols_for_address_allocation(mod, ctx)
    ctx["sets"][0] = allocate_addresses_from_locations_for_set(ctx, 0)
    allocate_addresses_for_fixed_uniforms(ctx)
    mod.metadata["addr_alloc"] = ctx
    return False


def p_coalesce_fifo_attributes(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Rewrite FIFO attribute accesses when multiview is inactive (rewrite_fifo_attributes 0x1dccd10)."""
    return False


def p_noperspective_interpolation(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Apply noperspective interpolation fixups (cmpbep_apply_noperspective_interpolation 0x1d93010)."""
    return False


def p_vectorizer(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """Late LIR vectorization pass (vectorizer 0x1d8c780)."""
    return False


def p_texture_index_masking(mod: LIRModule, cfg: CompilerConfig) -> bool:
    if cfg.has_robustness():
        mod.metadata["texture_index_masked"] = True
    return False


def p_variant_stub(flag: int) -> Callable[[LIRModule, CompilerConfig], bool]:
    def _fn(mod: LIRModule, cfg: CompilerConfig) -> bool:
        mod.variant_flags |= flag
        return False
    return _fn


def p_noop(mod: LIRModule, cfg: CompilerConfig) -> bool:
    return False



def p_normalize_before_llvm(mod: LIRModule, cfg: CompilerConfig) -> bool:
    """r54p3 normalize_before_llvm (0x1c9c940):
    Expands op_252.v4f32 (gl_mali_ViewportTransform) into the exact 67-node
    perspective-divide + guard-band clamp + viewport scale/offset sequence.
    """
    changed = False
    for fn in mod.functions:
        for b in fn.blocks:
            i = 0
            while i < len(b.nodes):
                n = b.nodes[i]
                if n.op == "op_252" and n.ty == "v4f32" and len(n.args) == 2 and n.st != 2:
                    pos_u, vp_u = n.args[0], n.args[1]
                    seq: list[LIRNode] = []

                    def emit(
                        op: str,
                        ty: str,
                        args: list[int] | None = None,
                        imm: str | None = None,
                        tags: set[str] | None = None,
                    ) -> int:
                        nd = LIRNode(
                            uid=fn.alloc_uid(),
                            op=op,
                            ty=ty,
                            args=list(args or []),
                            imm_text=imm,
                            tags=set(tags or ()),
                        )
                        seq.append(nd)
                        return nd.uid

                    c0 = emit("CONST", "f32", imm="0 (0x0)")
                    w = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:3"})
                    w_lt0 = emit("FCMP", "b32", [w, c0])
                    ceps = emit("CONST", "f32", imm="2.27817e-15 (0x272428e0)")
                    z = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:2"})
                    az = emit("op_142", "f32", [z])
                    t1 = emit("op_5", "f32", [az, ceps])
                    y = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:1"})
                    ay = emit("op_142", "f32", [y])
                    t2 = emit("op_143", "f32", [ay, ceps, t1])
                    x = emit("EXTRACT_0", "f32", [pos_u], tags={"lane:0"})
                    ax = emit("op_142", "f32", [x])
                    t3 = emit("op_143", "f32", [ax, ceps, t2])
                    cmin = emit("CONST", "f32", imm="3.05176e-05 (0x38000000)")
                    aw = emit("op_142", "f32", [w])
                    m1 = emit("op_146", "f32", [aw, cmin])
                    m2 = emit("op_146", "f32", [m1, t3])
                    rcp = emit("op_9", "f32", [m2])
                    nrcp = emit("op_8", "f32", [rcp])
                    inv_w = emit("op_166", "f32", [nrcp, rcp, w_lt0])
                    inv_w_v4 = emit("EXTRACT_0", "v4f32", [inv_w])

                    ci0 = emit("CONST", "i32", imm="0 (0x0)")
                    ci16 = emit("CONST", "i32", imm="16 (0x10)")
                    ci32 = emit("CONST", "i32", imm="32 (0x20)")
                    vp_off = emit("IMUL", "i32", [vp_u, ci32])
                    off_p16 = emit("IADD", "i32", [vp_off, ci16])
                    sys_base1 = emit("op_58", "i32")
                    addr_off = emit("IADD", "i32", [sys_base1, off_p16])
                    p10_1 = emit("op_52", "p10.ptr32")
                    vp_offset = emit("LD_BUF_BASE", "v4f32", [p10_1, addr_off, ci0])
                    oz = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:2"})

                    ci0_2 = emit("CONST", "i32", imm="0 (0x0)")
                    sys_base2 = emit("op_58", "i32")
                    addr_scale = emit("IADD", "i32", [sys_base2, vp_off])
                    p10_2 = emit("op_52", "p10.ptr32")
                    vp_scale = emit("LD_BUF_BASE", "v4f32", [p10_2, addr_scale, ci0_2])
                    sz = emit("EXTRACT_0", "f32", [vp_scale], tags={"lane:2"})

                    z_gt_w = emit("FCMP", "b32", [az, aw])
                    c16 = emit("CONST", "f32", imm="16 (0x41800000)")
                    cm16 = emit("CONST", "f32", imm="-16 (0xc1800000)")
                    z_div_w = emit("op_5", "f32", [z, inv_w])
                    z_clamped = emit("op_144", "f32", [z_div_w, cm16, c16])
                    z_sel = emit("op_166", "f32", [z_div_w, z_clamped, z_gt_w])
                    z_scaled = emit("op_5", "f32", [z_sel, sz])
                    z_out = emit("FADD", "f32", [z_scaled, oz])
                    z_v3 = emit("EXTRACT_0", "v3f32", [z_out], tags={"splat"})

                    oy1 = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:1"})
                    ox1 = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:3"})
                    x_ox = emit("op_5", "f32", [x, ox1])
                    x_ox_v2 = emit("EXTRACT_0", "v2f32", [x_ox], tags={"splat"})
                    sy1 = emit("EXTRACT_0", "f32", [vp_scale], tags={"lane:3"})
                    y_sy = emit("op_5", "f32", [y, sy1])
                    y_sy_v2 = emit("EXTRACT_0", "v2f32", [y_sy], tags={"splat"})
                    xy_bias = emit("op_66", "v2f32", [y_sy_v2, x_ox_v2])
                    s_xy = emit("EXTRACT_0", "v2f32", [vp_scale])
                    p_xy = emit("EXTRACT_0", "v2f32", [pos_u])
                    xy_fma = emit("op_143", "v2f32", [p_xy, s_xy, xy_bias])
                    xy_y = emit("EXTRACT_0", "f32", [xy_fma], tags={"lane:1"})
                    y_out = emit("op_143", "f32", [xy_y, inv_w, oy1])
                    y_v3 = emit("EXTRACT_0", "v3f32", [y_out], tags={"splat"})
                    ox2 = emit("EXTRACT_0", "f32", [vp_offset], tags={"lane:0"})
                    xy_x = emit("EXTRACT_0", "f32", [xy_fma], tags={"lane:0"})
                    x_out = emit("op_143", "f32", [xy_x, inv_w, ox2])
                    x_v3 = emit("EXTRACT_0", "v3f32", [x_out], tags={"splat"})
                    xyz_v3 = emit("op_66", "v3f32", [x_v3, y_v3, z_v3])
                    xyz_v4 = emit("EXTRACT_0", "v4f32", [xyz_v3])
                    out_v4 = emit("op_66", "v4f32", [xyz_v4, inv_w_v4])

                    fn.replace_all_uses(n.uid, out_v4)
                    b.nodes[i:i + 1] = seq
                    changed = True
                    i += len(seq)
                else:
                    i += 1
    return changed
