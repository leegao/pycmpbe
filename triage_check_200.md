# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 200 | **Runnable:** 200 | **LIR Exact:** 85/200 (42.5%) | **Diffs:** 115 | **Errors:** 0 | **Elapsed:** 203.53s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 5 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1`, `f6c7a36c55e68d894dd2`, `fb0341fa8811172e231e` |
| 5 | `ValhallGlobalConstProp` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_PKA_i32)` | `d1295a471a5f54c6fd48`, `d7f24494f48c1e4672fd`, `d90c47d76044d6c0a832` |
| 4 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `f6cdc7a73ce0060468af`, `f73c4343fe6857dedf98`, `fadd643b69368e837fdd` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825`, `f42c882aa1b12ff1bf84` |
| 4 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(nnan)` | `d0fb34a5c15f3160138c`, `d4ff409e73047d5c3a20`, `dd1940217f1eccef1b53` |
| 3 | `MaliIC` (occ=1) | `operand-diff(call)` | `f53858aff860caef1546`, `f80a1e2b59849cd02405`, `ff507e7ad1dfa3ff2c2c` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc598756df88c4ad60fd`, `f60c3977816831632917`, `f86324366b972c1f81ae` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `d8dc896d356ab0b979c3`, `ddd2441fa924d0a8ad3f`, `f011f60be79ff54ca07a` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3b3de2cfce30e5a7eea`, `d5f8a4f45a4e41c81201`, `df7bec591ff868f2df06` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i128_i64)` | `f471e06074f6f277709a`, `faa3437c84514f7fe3ff`, `faa587744499ab6adb39` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d2557752eca9c972cf5e`, `f920e630065ea0ae690b`, `f97218f0613c5bf2c87c` |
| 3 | `ValhallPropagateInputModifiers` (occ=1) | `op-mismatch(U16_TO_U32_XH vs nuw)` | `d78867edb6ef1a1bf31d`, `f03472ae4a11cb0c957c`, `f0ab020190b8d6e98c56` |
| 3 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%22:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `ddf8f19c87b32a9e0f3d`, `fea7049e124da87c2f61`, `ff709f647b5033259ee8` |
| 2 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691`, `fd5995456823a502ef5e` |
| 2 | `ValhallAllocateFAU` (occ=1) | `operand-diff(nnan)` | `d021cfe321515b685122`, `df0bf5428ea35ca9ce18` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d5ded472ef9ec78262d9`, `f55de6c189fe8157ebb6` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `dcf460352fb36d09f137`, `df11858037b5515813ea` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%26:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `f1b1bc90da8e4aead6a7`, `fcdf972286526e558bb3` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `operand-diff(LEA_ATTR)` | `d2195b26a9d5b48b5d85`, `df0559aa3eac148528c5` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `operand-diff(nnan)` | `f39b630e6b499a2d6ec0`, `f3d7179792478d739410` |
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
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs LD_ATTR_IMM_CO_v2f32)` | `da706756bc1854f674c3` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs MOV_IMM_i32)` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallAllocateFAU` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3e7ef59deb977ccbd6c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(%322:gpregs = MOV_IMM_i32 0, vs successors: %bb.5(0x2aaaaaab)` | `d83fa6fcd1ad533403c8` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(ST_CVT_CO_i128 %143:gpregs,  vs %153:gpregs = MOV_IMM_i32 0,)` | `d7d2e24f9273a77896e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs COPY)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_HX_v2i16 vs LOAD_i32)` | `f9b4999162b652b8fee6` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `dd6b215ad2f18720637a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(FCMP_f32)` | `fdeecadfce6b0184764f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_VAR_IMM_W_v3f32)` | `dbac90337112bccea125` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i96)` | `fbb90640378e7237a2d0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(ISUB_u32)` | `d98ec91cbe451460f744` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d8e271e1c6ec042afb76` |
| 1 | `ValhallPropagateOutputModifiers` (occ=1) | `operand-diff(nnan)` | `d114e15c6a32af13c654` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %114:gpregs = LD_VAR_SPECIAL)` | `d5c7076b7ba7f364d1ec` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %126:gpregs = LD_VAR_SPECIAL)` | `f5a28f122325de6c328f` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %154:gpregs = LD_VAR_SPECIAL)` | `da937411abad2c649265` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %52:gpregs = LD_VAR_SPECIAL_)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %76:gpregs = LD_VAR_SPECIAL_)` | `d0e74f88005266d62845` |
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
| `ValhallDAGToDAGISel` (occ=1) | 40 |
| `MaliIC` (occ=1) | 21 |
| `ValhallSmallConstantPropagation` (occ=1) | 14 |
| `ValhallGlobalConstProp` (occ=1) | 9 |
| `DummyModulePass` (occ=1) | 7 |
| `ValhallAllocateFAU` (occ=1) | 5 |
| `ValhallPropagateInputModifiers` (occ=1) | 3 |
| `MaliUniformAllocation` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 3 |
| `mem2reg` (occ=1) | 3 |
| `conditional_select` (occ=1) | 3 |
| `ValhallPropagateOutputModifiers` (occ=1) | 1 |
| `simplify_nodes` (occ=1) | 1 |
| `GVNPass` (occ=1) | 1 |
| `MaliIC` (occ=2) | 1 |
