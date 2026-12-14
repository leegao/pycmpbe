# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 200 | **Runnable:** 200 | **LIR Exact:** 51/200 (25.5%) | **Diffs:** 149 | **Errors:** 0 | **Elapsed:** 208.85s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 10 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(nnan)` | `d125b0d0946c17e79339`, `d297e6ddcc8a1bb722b6`, `d3fcab049d73374cf7b7` |
| 5 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1`, `f6c7a36c55e68d894dd2`, `fb0341fa8811172e231e` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125`, `f011f60be79ff54ca07a` |
| 5 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs MOV_IMM_i32)` | `d114e15c6a32af13c654`, `d792bf27016bc0fd2506`, `d7cb057049e3c236bef3` |
| 4 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `f6cdc7a73ce0060468af`, `f73c4343fe6857dedf98`, `fadd643b69368e837fdd` |
| 4 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(CSEL_v2u16 vs AND_i32)` | `d3e7ef59deb977ccbd6c`, `d5f5ba798b1c13ff4a58`, `f3436d90952de027dfb6` |
| 4 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(ICMP_u32 vs AND_i32)` | `d1295a471a5f54c6fd48`, `d5e069417996ab2db916`, `d7f24494f48c1e4672fd` |
| 4 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d021cfe321515b685122`, `d98e1f47fa6b987da933`, `dd1940217f1eccef1b53` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825`, `f42c882aa1b12ff1bf84` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3b3de2cfce30e5a7eea`, `d5f8a4f45a4e41c81201`, `df7bec591ff868f2df06` |
| 3 | `MaliIC` (occ=1) | `operand-diff(call)` | `f53858aff860caef1546`, `f80a1e2b59849cd02405`, `ff507e7ad1dfa3ff2c2c` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d63d1e5f6d387a9aa65a`, `df11858037b5515813ea`, `ffc0473e45cb66cda91e` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc598756df88c4ad60fd`, `f60c3977816831632917`, `f86324366b972c1f81ae` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d2557752eca9c972cf5e`, `f920e630065ea0ae690b`, `f97218f0613c5bf2c87c` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d4ff409e73047d5c3a20`, `d8e271e1c6ec042afb76`, `dd6b215ad2f18720637a` |
| 3 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%22:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `ddf8f19c87b32a9e0f3d`, `fea7049e124da87c2f61`, `ff709f647b5033259ee8` |
| 3 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(IADD_IMM_i32 vs IADD_u32)` | `da01e63c13edcd6eec3e`, `f70f0136a8f0be9ea9bd`, `f8e16b2484440814c035` |
| 2 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691`, `fd5995456823a502ef5e` |
| 2 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(IADD_u32 vs FCMP_f32)` | `d4834f07f807b98087dd`, `d90c47d76044d6c0a832` |
| 2 | `ValhallAllocateFAU` (occ=1) | `operand-diff(nnan)` | `d338ddafb18151e6eb6d`, `fc363e29ce215dd478d3` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a`, `d83fa6fcd1ad533403c8` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d5ded472ef9ec78262d9`, `f55de6c189fe8157ebb6` |
| 2 | `ValhallPropagateInputModifiers` (occ=1) | `op-mismatch(REG_SEQUENCE vs AND_XHX_i32)` | `d7b05c5b0805a28195a4`, `fc04ebc46a2b6e472863` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `line-diff(%26:gpregs = LD_VAR_SPECIAL_ vs VARYING_MODE_UPDATE implicit)` | `f1b1bc90da8e4aead6a7`, `fcdf972286526e558bb3` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(CSEL_u32 vs MOV_IMM_i32)` | `d0625ed6e74d74160a40`, `d9ad37f4c4ea41c025bd` |
| 2 | `ValhallSmallConstantPropagation` (occ=1) | `operand-diff(nnan)` | `f39b630e6b499a2d6ec0`, `f3d7179792478d739410` |
| 2 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs MOV_IMM_i32)` | `d845dfb338d55d352c06`, `fc5162b7213e53a00547` |
| 2 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i64_i64 vs MOV_IMM_i32)` | `d78867edb6ef1a1bf31d`, `f0ab020190b8d6e98c56` |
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
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(FNEG_f32 vs MOV_IMM_i32)` | `d2195b26a9d5b48b5d85` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(IMPLICIT_DEF vs LD_VAR_IMM_W_XHXX_f32)` | `ddc4261196fb6a2c5966` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(IMPLICIT_DEF vs LD_VAR_IMM_W_XHXX_v4f32)` | `d18fb1bcfbaa324b2d53` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(LD_PKA_i128 vs MOV_IMM_i32)` | `ddafd9908ef8282e5b2e` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_ATTR_IMM_CO_v4f32)` | `da706756bc1854f674c3` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `d0fb34a5c15f3160138c` |
| 1 | `ValhallAllocateFAU` (occ=1) | `op-mismatch(nnan vs IABS_s32)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallAllocateFAU` (occ=1) | `operand-diff(MOV_IMM_i32)` | `df0559aa3eac148528c5` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(ST_CVT_CO_i128 %143:gpregs,  vs %153:gpregs = MOV_IMM_i32 0,)` | `d7d2e24f9273a77896e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs COPY)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_HX_v2i16 vs LOAD_i32)` | `f9b4999162b652b8fee6` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(FCMP_f32)` | `fdeecadfce6b0184764f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i96)` | `fbb90640378e7237a2d0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i128_i64)` | `faa3437c84514f7fe3ff` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(ISUB_u32)` | `d98ec91cbe451460f744` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `dcf460352fb36d09f137` |
| 1 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(LD_PKA_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IADD_s32)` | `d7da6b6ccece3ef064df` |
| 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_GATHER_NOCONV_i96_i64)` | `d1a9e5ba9485c233d733` |
| 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i64_i64)` | `f03472ae4a11cb0c957c` |
| 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i96_i96)` | `dcd9a2202cca3e5381f4` |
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
| `ValhallDAGToDAGISel` (occ=1) | 44 |
| `ValhallAllocateFAU` (occ=1) | 24 |
| `MaliIC` (occ=1) | 21 |
| `ValhallSmallConstantPropagation` (occ=1) | 13 |
| `ValhallTexCombine` (occ=1) | 12 |
| `ValhallGlobalConstProp` (occ=1) | 11 |
| `DummyModulePass` (occ=1) | 7 |
| `MaliUniformAllocation` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 3 |
| `mem2reg` (occ=1) | 3 |
| `conditional_select` (occ=1) | 3 |
| `ValhallPropagateInputModifiers` (occ=1) | 2 |
| `simplify_nodes` (occ=1) | 1 |
| `GVNPass` (occ=1) | 1 |
| `MaliIC` (occ=2) | 1 |
