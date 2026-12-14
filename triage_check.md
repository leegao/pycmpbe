# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 30/100 (30.0%) | **Diffs:** 70 | **Errors:** 0 | **Elapsed:** 116.93s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 6 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(nnan)` | `d125b0d0946c17e79339`, `d297e6ddcc8a1bb722b6`, `d3fcab049d73374cf7b7` |
| 4 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(ICMP_u32 vs AND_i32)` | `d1295a471a5f54c6fd48`, `d5e069417996ab2db916`, `d7f24494f48c1e4672fd` |
| 4 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs MOV_IMM_i32)` | `d114e15c6a32af13c654`, `d792bf27016bc0fd2506`, `d7cb057049e3c236bef3` |
| 3 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d021cfe321515b685122`, `d98e1f47fa6b987da933`, `dd1940217f1eccef1b53` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d4ff409e73047d5c3a20`, `d8e271e1c6ec042afb76`, `dd6b215ad2f18720637a` |
| 2 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(CSEL_v2u16 vs AND_i32)` | `d3e7ef59deb977ccbd6c`, `d5f5ba798b1c13ff4a58` |
| 2 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(IADD_u32 vs FCMP_f32)` | `d4834f07f807b98087dd`, `d90c47d76044d6c0a832` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a`, `d83fa6fcd1ad533403c8` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d63d1e5f6d387a9aa65a`, `df11858037b5515813ea` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3b3de2cfce30e5a7eea`, `d5f8a4f45a4e41c81201` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(CSEL_u32 vs MOV_IMM_i32)` | `d0625ed6e74d74160a40`, `d9ad37f4c4ea41c025bd` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(FNEG_f32 vs MOV_IMM_i32)` | `d2195b26a9d5b48b5d85` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(IMPLICIT_DEF vs LD_VAR_IMM_W_XHXX_f32)` | `ddc4261196fb6a2c5966` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(IMPLICIT_DEF vs LD_VAR_IMM_W_XHXX_v4f32)` | `d18fb1bcfbaa324b2d53` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(LD_PKA_i128 vs MOV_IMM_i32)` | `ddafd9908ef8282e5b2e` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_ATTR_IMM_CO_v4f32)` | `da706756bc1854f674c3` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `d0fb34a5c15f3160138c` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(nnan vs IABS_s32)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallAllocateFAU` (occ=1) | `operand-diff(MOV_IMM_i32)` | `df0559aa3eac148528c5` |
| 1 | `ValhallAllocateFAU` (occ=1) | `operand-diff(nnan)` | `d338ddafb18151e6eb6d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(ST_CVT_CO_i128 %143:gpregs,  vs %153:gpregs = MOV_IMM_i32 0,)` | `d7d2e24f9273a77896e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs COPY)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc598756df88c4ad60fd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d5ded472ef9ec78262d9` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d2557752eca9c972cf5e` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(ISUB_u32)` | `d98ec91cbe451460f744` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `dcf460352fb36d09f137` |
| 1 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(LD_PKA_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `ValhallPropagateInputModifiers` (occ=1) | `op-mismatch(REG_SEQUENCE vs AND_XHX_i32)` | `d7b05c5b0805a28195a4` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%22:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(IADD_IMM_i32 vs IADD_u32)` | `da01e63c13edcd6eec3e` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IADD_s32)` | `d7da6b6ccece3ef064df` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs MOV_IMM_i32)` | `d845dfb338d55d352c06` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i64_i64 vs MOV_IMM_i32)` | `d78867edb6ef1a1bf31d` |
| 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_GATHER_NOCONV_i96_i64)` | `d1a9e5ba9485c233d733` |
| 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i96_i96)` | `dcd9a2202cca3e5381f4` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 27 |
| `ValhallAllocateFAU` (occ=1) | 20 |
| `ValhallTexCombine` (occ=1) | 8 |
| `ValhallGlobalConstProp` (occ=1) | 7 |
| `ValhallSmallConstantPropagation` (occ=1) | 5 |
| `DummyModulePass` (occ=1) | 2 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 |
