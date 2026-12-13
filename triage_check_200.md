# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 200 | **Runnable:** 174 | **LIR Exact:** 0/174 (0.0%) | **Diffs:** 174 | **Errors:** 26 | **Elapsed:** 221.33s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 21 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d0625ed6e74d74160a40`, `d2ed37df78b624549dd8`, `d338ddafb18151e6eb6d` |
| 20 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d0fb34a5c15f3160138c`, `d2195b26a9d5b48b5d85`, `d3b3de2cfce30e5a7eea` |
| 19 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d03a8d734aacb72cc79e`, `d272acbc0b34f78373cd`, `d297e6ddcc8a1bb722b6` |
| 8 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_f32 vs LD_VAR_IMM_W_v4f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `da937411abad2c649265` |
| 8 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IMPLICIT_DEF)` | `d1a9e5ba9485c233d733`, `d2b3a318f5cc654dcd07`, `d845dfb338d55d352c06` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.19(0x4000000 vs successors: %bb.19(0x3000000)` | `d5e069417996ab2db916`, `d7f24494f48c1e4672fd`, `d81ecf3e1786a799c4e4` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.8(0x40000000 vs successors: %bb.8(0x30000000)` | `d125b0d0946c17e79339`, `d3fcab049d73374cf7b7`, `d7b05c5b0805a28195a4` |
| 4 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `f6cdc7a73ce0060468af`, `f73c4343fe6857dedf98`, `fadd643b69368e837fdd` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.10(0x4000000 vs successors: %bb.10(0x3000000)` | `d7d2e24f9273a77896e2`, `d8143fc32e3799f0af16`, `f37cf7d35ee6e0776305` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.11(0x4000000 vs successors: %bb.11(0x3000000)` | `d2f6b0e3de567148bf75`, `d9ad37f4c4ea41c025bd`, `ddafd9908ef8282e5b2e` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x40000000)` | `d977c205ebb3d7ba7de3`, `da01e63c13edcd6eec3e`, `f70f0136a8f0be9ea9bd` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_f32 vs LD_VAR_SPECIAL_W_f32)` | `d5058f27b3bb62c5df80`, `de5a8b338fe9239a998e`, `f39b630e6b499a2d6ec0` |
| 3 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `fb0341fa8811172e231e`, `fb9f5f6722673d4b5dd7`, `ff1610494e52e061b813` |
| 3 | `MaliIC` (occ=1) | `operand-diff(call)` | `f53858aff860caef1546`, `f80a1e2b59849cd02405`, `ff507e7ad1dfa3ff2c2c` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.15(0x4000000 vs successors: %bb.15(0x3000000)` | `d8db1eae13fd6c8e8ada`, `f60c3977816831632917`, `fa540e9196c2ec7c6b80` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.17(0x4000000 vs successors: %bb.17(0x3000000)` | `d021cfe321515b685122`, `d5f5ba798b1c13ff4a58`, `f55de6c189fe8157ebb6` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.18(0x4000000 vs successors: %bb.18(0x3000000)` | `d5f8a4f45a4e41c81201`, `dd3c9bd492514a475783`, `f3436d90952de027dfb6` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_f32 vs LD_VAR_IMM_W_v2f32)` | `d5c7076b7ba7f364d1ec`, `d70ff3aba4f52982376c`, `f077d9252854d5a72879` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_HX_v2i16 vs IMPLICIT_DEF)` | `d425b9ec2df4bf20a682`, `f204df1c7426e5a6fd5e`, `fa2914014c09d709da3d` |
| 2 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691`, `fd5995456823a502ef5e` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h120 in )` | `dcd9a2202cca3e5381f4`, `fbb90640378e7237a2d0` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.20(0x4000000 vs successors: %bb.20(0x3000000)` | `d4834f07f807b98087dd`, `d9a46f3e22bdceb5268f` |
| 2 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f41f30a7aa8845850e54`, `f4767fb997a4d1c61f98` |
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
| 1 | `ValhallConstCSE` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs IMPLICIT_DEF)` | `d356355266a545d06f86` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.1(0x40000000 vs successors: %bb.1(0x40000000)` | `fdeecadfce6b0184764f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.14(0x4000000 vs successors: %bb.14(0x3000000)` | `fd65b92bef22aa757e66` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.16(0x4000000 vs successors: %bb.16(0x3000000)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.23(0x4000000 vs successors: %bb.23(0x3000000)` | `d1295a471a5f54c6fd48` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.25(0x4000000 vs successors: %bb.25(0x3000000)` | `d90c47d76044d6c0a832` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.28(0x4000000 vs successors: %bb.28(0x3000000)` | `dd1940217f1eccef1b53` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.3(0x40000000 vs successors: %bb.3(0x40000000)` | `f8d73268cba94e82b301` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.5(0x40000000 vs successors: %bb.5(0x50000000)` | `f920e630065ea0ae690b` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.7(0x40000000 vs successors: %bb.7(0x30000000)` | `d83fa6fcd1ad533403c8` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.9(0x40000000 vs successors: %bb.9(0x30000000)` | `d2557752eca9c972cf5e` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v4f32 vs LD_VAR_IMM_W_v2f32)` | `ddb2a4a0037c271d1592` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d52c8ad5025c1e8477a1` |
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
| `ValhallDAGToDAGISel` (occ=1) | 133 |
| `MaliIC` (occ=1) | 21 |
| `DummyModulePass` (occ=1) | 4 |
| `MaliUniformAllocation` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 3 |
| `mem2reg` (occ=1) | 3 |
| `conditional_select` (occ=1) | 3 |
| `ValhallConstCSE` (occ=1) | 1 |
| `simplify_nodes` (occ=1) | 1 |
| `GVNPass` (occ=1) | 1 |
| `MaliIC` (occ=2) | 1 |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 9 | `Unsupported GEP: getelementptr inbounds <N x i16>, <N x i16> addrspace(N)* %N, i64 %N` | `d114e15c6a32af13c654`, `d18fb1bcfbaa324b2d53`, `d3b66d87e23643b24c3c` |
| 6 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = call <N x float> (float, float, i64, i32, ` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125`, `ddd2441fa924d0a8ad3f` |
| 4 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = mul i16 %N, %N` | `d1c1ab8d7e2ee8e377dc`, `d78867edb6ef1a1bf31d`, `f03472ae4a11cb0c957c` |
| 3 | `N` | `d59ce6746a6e08360aa1`, `db67dc3b33a7b26113be`, `f6c7a36c55e68d894dd2` |
| 1 | `Unsupported store: store i32 %N, i32 addrspace(N)* bitcast ([N x i8] addrspace(N)* @_53 to i32 a` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = alloca [N x i8], align N` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = call nsz contract malinnan float @llvm.bif` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = select i1 %N, half 0xHBC00, half 0xH0000` | `dd6b215ad2f18720637a` |
