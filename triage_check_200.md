# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 200 | **Runnable:** 200 | **LIR Exact:** 131/200 (65.5%) | **Diffs:** 69 | **Errors:** 0 | **Elapsed:** 188.87s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i128_i64)` | `d8dc896d356ab0b979c3`, `f011f60be79ff54ca07a`, `f471e06074f6f277709a` |
| 4 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `f6cdc7a73ce0060468af`, `f73c4343fe6857dedf98`, `fadd643b69368e837fdd` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825`, `f42c882aa1b12ff1bf84` |
| 3 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `fb0341fa8811172e231e`, `fb9f5f6722673d4b5dd7`, `ff1610494e52e061b813` |
| 3 | `MaliIC` (occ=1) | `operand-diff(call)` | `f53858aff860caef1546`, `f80a1e2b59849cd02405`, `ff507e7ad1dfa3ff2c2c` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 2 | `GVNPass` (occ=1) | `line-diff(74: ; preds = %64, %88, %103 vs 74: ; preds = %64, %93, %108)` | `d59ce6746a6e08360aa1`, `f6c7a36c55e68d894dd2` |
| 2 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691`, `fd5995456823a502ef5e` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `f920e630065ea0ae690b`, `f97218f0613c5bf2c87c` |
| 2 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f41f30a7aa8845850e54`, `f4767fb997a4d1c61f98` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `fb8889fd4154e1233c1b` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1742, labe vs br i1 %10, label %1741, labe)` | `f5a8f9c5f75a7c7db12e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1008, labe vs br i1 %10, label %1009, labe)` | `f7e07b58f6041426a021` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1093, labe vs br i1 %10, label %1092, labe)` | `f666e0a9eb38a1c4ebb5` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1177, labe vs br i1 %10, label %1178, labe)` | `fa376ab7eed819d27ff4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1466, labe vs br i1 %10, label %1468, labe)` | `f990cb4f1367a21ca6cc` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1467, labe vs br i1 %10, label %1462, labe)` | `fb098d8269dc234a51a8` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %40, label %280, label vs br i1 %40, label %281, label)` | `ffbcf80e532f9453ce66` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1323, label vs br i1 %9, label %1321, label)` | `fa5e9a0ae0e5a744e035` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %806, label  vs br i1 %9, label %807, label )` | `f714c190b7cf0fd456df` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs extractelement)` | `fc036a2c38d778e3128a` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(sext vs select)` | `f1e83b7ebef9f5f5d5c8` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(zext vs xor)` | `f4f91fc83436bce691c2` |
| 1 | `MaliIC` (occ=1) | `operand-diff(select)` | `f2297f03841ebbde856c` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `f8abf824f37f1b395eff` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(or)` | `fb27f295d2d9df08896e` |
| 1 | `MaliIC` (occ=2) | `line-diff(br i1 %72, label %1869, labe vs br i1 %72, label %1868, labe)` | `fe5267cde259832a3091` |
| 1 | `MaliUniformAllocation` (occ=1) | `line-diff(%393 = lshr i32 %1, 16 vs br i1 %392, label %570, labe)` | `fe2a7c003adaf4b063c6` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_HX_v2i16 vs LOAD_i32)` | `f9b4999162b652b8fee6` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `dd6b215ad2f18720637a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `f86324366b972c1f81ae` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FNEG_f32)` | `d3b3de2cfce30e5a7eea` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_VAR_IMM_W_v3f32)` | `dbac90337112bccea125` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i96)` | `fbb90640378e7237a2d0` |
| 1 | `ValhallPropagateInputModifiers` (occ=1) | `operand-diff(nnan)` | `df7bec591ff868f2df06` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%26:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `f1b1bc90da8e4aead6a7` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(EXTRACT_0.f32)` | `f52e15b56c3f089cfbf9` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `f5e0a1a3040e11f1403a` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `f73efbb48fb545b3545d` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.f32)` | `fed3a260305b8fbaad40` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v4f32)` | `f2668ea5c74a9ba0b61d` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `f98c46daf81b3eedf9e9` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(CONST.i32 vs BITCAST.f32)` | `f445483ec56bc94de9e5` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs EXTRACT_0.v2f32)` | `f381dba7b5feb49e4799` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 24 |
| `MaliIC` (occ=1) | 21 |
| `DummyModulePass` (occ=1) | 5 |
| `GVNPass` (occ=1) | 3 |
| `MaliUniformAllocation` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 3 |
| `mem2reg` (occ=1) | 3 |
| `conditional_select` (occ=1) | 3 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 |
| `ValhallSmallConstantPropagation` (occ=1) | 1 |
| `simplify_nodes` (occ=1) | 1 |
| `MaliIC` (occ=2) | 1 |
