# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 52/100 (52.0%) | **Diffs:** 48 | **Errors:** 0 | **Elapsed:** 114.68s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 4 | `ValhallGlobalConstProp` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_PKA_i32)` | `d1295a471a5f54c6fd48`, `d7f24494f48c1e4672fd`, `d90c47d76044d6c0a832` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 3 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(nnan)` | `d0fb34a5c15f3160138c`, `d4ff409e73047d5c3a20`, `dd1940217f1eccef1b53` |
| 2 | `ValhallAllocateFAU` (occ=1) | `operand-diff(nnan)` | `d021cfe321515b685122`, `df0bf5428ea35ca9ce18` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `d8dc896d356ab0b979c3`, `ddd2441fa924d0a8ad3f` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3b3de2cfce30e5a7eea`, `d5f8a4f45a4e41c81201` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `dcf460352fb36d09f137`, `df11858037b5515813ea` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `operand-diff(LEA_ATTR)` | `d2195b26a9d5b48b5d85`, `df0559aa3eac148528c5` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs LD_ATTR_IMM_CO_v2f32)` | `da706756bc1854f674c3` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs MOV_IMM_i32)` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallAllocateFAU` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3e7ef59deb977ccbd6c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(%322:gpregs = MOV_IMM_i32 0, vs successors: %bb.5(0x2aaaaaab)` | `d83fa6fcd1ad533403c8` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(ST_CVT_CO_i128 %143:gpregs,  vs %153:gpregs = MOV_IMM_i32 0,)` | `d7d2e24f9273a77896e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs COPY)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `dd6b215ad2f18720637a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc598756df88c4ad60fd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d5ded472ef9ec78262d9` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_VAR_IMM_W_v3f32)` | `dbac90337112bccea125` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d2557752eca9c972cf5e` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(ISUB_u32)` | `d98ec91cbe451460f744` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d8e271e1c6ec042afb76` |
| 1 | `ValhallPropagateInputModifiers` (occ=1) | `op-mismatch(U16_TO_U32_XH vs nuw)` | `d78867edb6ef1a1bf31d` |
| 1 | `ValhallPropagateOutputModifiers` (occ=1) | `operand-diff(nnan)` | `d114e15c6a32af13c654` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%22:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %114:gpregs = LD_VAR_SPECIAL)` | `d5c7076b7ba7f364d1ec` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %154:gpregs = LD_VAR_SPECIAL)` | `da937411abad2c649265` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %52:gpregs = LD_VAR_SPECIAL_)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %76:gpregs = LD_VAR_SPECIAL_)` | `d0e74f88005266d62845` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 25 |
| `ValhallSmallConstantPropagation` (occ=1) | 7 |
| `ValhallGlobalConstProp` (occ=1) | 7 |
| `ValhallAllocateFAU` (occ=1) | 5 |
| `DummyModulePass` (occ=1) | 2 |
| `ValhallPropagateOutputModifiers` (occ=1) | 1 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 |
