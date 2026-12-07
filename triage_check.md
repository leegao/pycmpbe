# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 6/98 (6.1%) | **Diffs:** 92 | **Errors:** 2 | **Elapsed:** 195.09s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 24 | `MaliIC` (occ=1) | `op-mismatch(select vs call)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d114e15c6a32af13c654` |
| 9 | `MaliIC` (occ=1) | `operand-diff(call)` | `d272acbc0b34f78373cd`, `d2ed37df78b624549dd8`, `d3b66d87e23643b24c3c` |
| 6 | `MaliIC` (occ=1) | `op-mismatch(lshr vs call)` | `d03a8d734aacb72cc79e`, `d37114312c21d28b4565`, `d37b0c0c80e966568ed9` |
| 4 | `MaliScalarizer` (occ=1) | `operand-diff(insertelement)` | `d4ff409e73047d5c3a20`, `d78867edb6ef1a1bf31d`, `d7cb057049e3c236bef3` |
| 3 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs extractelement)` | `d70ff3aba4f52982376c`, `dbac90337112bccea125`, `ddb2a4a0037c271d1592` |
| 3 | `MaliIC` (occ=1) | `op-mismatch(fneg vs fsub)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d9793c43f9f3f91b989c` |
| 2 | `GVNPass` (occ=1) | `operand-diff(phi)` | `d3a8028f6ee6296bb24a`, `df11858037b5515813ea` |
| 2 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs call)` | `d0625ed6e74d74160a40`, `d9e7468e97c698d450d1` |
| 2 | `MaliIC` (occ=1) | `op-mismatch(fadd vs fsub)` | `d5c7076b7ba7f364d1ec`, `de5a8b338fe9239a998e` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1022, labe vs br i1 %10, label %1023, labe)` | `ddafd9908ef8282e5b2e` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1106, labe vs br i1 %10, label %1107, labe)` | `d7d2e24f9273a77896e2` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1143, labe vs br i1 %10, label %1144, labe)` | `d7da6b6ccece3ef064df` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1164, labe vs br i1 %10, label %1165, labe)` | `d4834f07f807b98087dd` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1242, labe vs br i1 %10, label %1243, labe)` | `d2557752eca9c972cf5e` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1729, labe vs br i1 %10, label %1730, labe)` | `d5acb972ed425d0a1a15` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1909, labe vs br i1 %10, label %1910, labe)` | `d7f24494f48c1e4672fd` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1088, labe vs br i1 %13, label %1089, labe)` | `d8db1eae13fd6c8e8ada` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1231, labe vs br i1 %13, label %1230, labe)` | `dd3c9bd492514a475783` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1448, labe vs br i1 %13, label %1449, labe)` | `dc598756df88c4ad60fd` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1504, labe vs br i1 %13, label %1508, labe)` | `d3e7ef59deb977ccbd6c` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2197, labe vs br i1 %13, label %2198, labe)` | `df0559aa3eac148528c5` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2502, labe vs br i1 %13, label %2503, labe)` | `d3b3de2cfce30e5a7eea` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2566, labe vs br i1 %13, label %2567, labe)` | `d2195b26a9d5b48b5d85` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2624, labe vs br i1 %13, label %2625, labe)` | `d98ec91cbe451460f744` |
| 1 | `GVNPass` (occ=1) | `ssa-id-shift(phi)` | `da01e63c13edcd6eec3e` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %26 = extractelement <4 x fl)` | `ddc4261196fb6a2c5966` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %67 = extractelement <4 x fl)` | `d18fb1bcfbaa324b2d53` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs fneg)` | `df40b355a86137389825` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fneg vs fadd)` | `d99fb7cce6a94aba6531` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fsub vs fadd)` | `d297e6ddcc8a1bb722b6` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(lshr vs zext)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(select vs add)` | `d977c205ebb3d7ba7de3` |
| 1 | `MaliIC` (occ=1) | `operand-diff(add)` | `d425b9ec2df4bf20a682` |
| 1 | `MaliIC` (occ=1) | `operand-diff(extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIC` (occ=1) | `operand-diff(fcmp)` | `d78314fe884a13099fd0` |
| 1 | `MaliIC` (occ=1) | `operand-diff(icmp)` | `ddd2441fa924d0a8ad3f` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `dcd9a2202cca3e5381f4` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(phi)` | `de6a8f1558a3b353b2ab` |
| 1 | `MaliOptimizeNode` (occ=1) | `line-diff(br i1 %10, label %1062, labe vs br i1 %10, label %1063, labe)` | `d125b0d0946c17e79339` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(286: ; preds = %437, %102 vs 286: ; preds = %102, %437, %)` | `d338ddafb18151e6eb6d` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(481: ; preds = %2010, %1941, vs 481: ; preds = %1941, %2010,)` | `d8dc896d356ab0b979c3` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %16, label %3041, labe vs br i1 %16, label %3046, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %461, label %692, labe vs br i1 %461, label %689, labe)` | `d83fa6fcd1ad533403c8` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %67, label %1396, labe vs br i1 %67, label %1394, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %29, label %41, label  vs br i1 %29, label %40, label )` | `d792bf27016bc0fd2506` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 62 |
| `GVNPass` (occ=1) | 18 |
| `mali-simplifycfg` (occ=1) | 5 |
| `MaliScalarizer` (occ=1) | 4 |
| `MaliOptimizeNode` (occ=1) | 1 |
| `simplify_nodes` (occ=2) | 1 |
| `mali-simplifycfg` (occ=2) | 1 |
