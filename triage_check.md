# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 12/98 (12.2%) | **Diffs:** 86 | **Errors:** 2 | **Elapsed:** 214.10s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 8 | `MaliIC` (occ=1) | `operand-diff(call)` | `d2ed37df78b624549dd8`, `d3b3de2cfce30e5a7eea`, `d977c205ebb3d7ba7de3` |
| 8 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d272acbc0b34f78373cd`, `d37114312c21d28b4565`, `d37b0c0c80e966568ed9` |
| 4 | `MaliScalarizer` (occ=1) | `operand-diff(insertelement)` | `d4ff409e73047d5c3a20`, `d78867edb6ef1a1bf31d`, `d7cb057049e3c236bef3` |
| 2 | `GVNPass` (occ=1) | `operand-diff(phi)` | `d3a8028f6ee6296bb24a`, `df11858037b5515813ea` |
| 2 | `MaliIC` (occ=1) | `operand-diff(fmul)` | `ddd2441fa924d0a8ad3f`, `df40b355a86137389825` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1232, labe vs br i1 %13, label %1230, labe)` | `dd3c9bd492514a475783` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1505, labe vs br i1 %13, label %1508, labe)` | `d3e7ef59deb977ccbd6c` |
| 1 | `GVNPass` (occ=1) | `ssa-id-shift(phi)` | `da01e63c13edcd6eec3e` |
| 1 | `MaliIC` (occ=1) | `line-diff(%22 = call i32 @llvm.bifrost vs call void @llvm.bifrost.disc)` | `d9e7468e97c698d450d1` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1003, labe vs br i1 %10, label %996, label)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1017, labe vs br i1 %10, label %1000, labe)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1046, labe vs br i1 %10, label %1037, labe)` | `d4834f07f807b98087dd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1116, labe vs br i1 %10, label %1113, labe)` | `d021cfe321515b685122` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1144, labe vs br i1 %10, label %1091, labe)` | `dcf460352fb36d09f137` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1159, labe vs br i1 %10, label %1129, labe)` | `dd1940217f1eccef1b53` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1340, labe vs br i1 %10, label %1342, labe)` | `d90c47d76044d6c0a832` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1347, labe vs br i1 %10, label %1335, labe)` | `d9a46f3e22bdceb5268f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1353, labe vs br i1 %10, label %1331, labe)` | `d5ded472ef9ec78262d9` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1392, labe vs br i1 %10, label %1358, labe)` | `d0fb34a5c15f3160138c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1423, labe vs br i1 %10, label %1422, labe)` | `d1295a471a5f54c6fd48` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1478, labe vs br i1 %10, label %1459, labe)` | `df0bf5428ea35ca9ce18` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1511, labe vs br i1 %10, label %1455, labe)` | `d5acb972ed425d0a1a15` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1707, labe vs br i1 %10, label %1681, labe)` | `d7f24494f48c1e4672fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1822, labe vs br i1 %10, label %1748, labe)` | `dd6b215ad2f18720637a` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1960, labe vs br i1 %10, label %1918, labe)` | `df0559aa3eac148528c5` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2277, labe vs br i1 %10, label %2238, labe)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2317, labe vs br i1 %10, label %2275, labe)` | `d98ec91cbe451460f744` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %697, label vs br i1 %10, label %688, label)` | `d5e069417996ab2db916` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %713, label vs br i1 %10, label %707, label)` | `d63d1e5f6d387a9aa65a` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %727, label vs br i1 %10, label %723, label)` | `da019aec06f0dd062a9f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %734, label vs br i1 %10, label %737, label)` | `d3fcab049d73374cf7b7` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %759, label vs br i1 %10, label %764, label)` | `d98e1f47fa6b987da933` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %772, label vs br i1 %10, label %760, label)` | `d8e271e1c6ec042afb76` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %782, label vs br i1 %10, label %779, label)` | `d2f6b0e3de567148bf75` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %827, label vs br i1 %10, label %823, label)` | `d5f5ba798b1c13ff4a58` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %836, label vs br i1 %10, label %826, label)` | `d8143fc32e3799f0af16` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %939, label vs br i1 %10, label %930, label)` | `ddafd9908ef8282e5b2e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %981, label vs br i1 %10, label %941, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %995, label vs br i1 %10, label %985, label)` | `d5f8a4f45a4e41c81201` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %995, label vs br i1 %10, label %993, label)` | `d81ecf3e1786a799c4e4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1027, label vs br i1 %9, label %1017, label)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1102, label vs br i1 %9, label %1082, label)` | `d2557752eca9c972cf5e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1317, label vs br i1 %9, label %1286, label)` | `dc598756df88c4ad60fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %430, label  vs br i1 %9, label %435, label )` | `d9ad37f4c4ea41c025bd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %964, label  vs br i1 %9, label %941, label )` | `d8db1eae13fd6c8e8ada` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %26 = extractelement <4 x fl)` | `ddc4261196fb6a2c5966` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %67 = extractelement <4 x fl)` | `d18fb1bcfbaa324b2d53` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs call)` | `d0625ed6e74d74160a40` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs extractelement)` | `dbac90337112bccea125` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs and)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fneg vs fadd)` | `d99fb7cce6a94aba6531` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fsub vs fadd)` | `d297e6ddcc8a1bb722b6` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(icmp vs call)` | `d3b66d87e23643b24c3c` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(lshr vs zext)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `operand-diff(add)` | `d425b9ec2df4bf20a682` |
| 1 | `MaliIC` (occ=1) | `operand-diff(fcmp)` | `d78314fe884a13099fd0` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `dcd9a2202cca3e5381f4` |
| 1 | `MaliOptimizeNode` (occ=1) | `line-diff(br i1 %10, label %1062, labe vs br i1 %10, label %1063, labe)` | `d125b0d0946c17e79339` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(286: ; preds = %437, %102 vs 286: ; preds = %102, %437, %)` | `d338ddafb18151e6eb6d` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(481: ; preds = %2010, %1941, vs 481: ; preds = %1941, %2010,)` | `d8dc896d356ab0b979c3` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %16, label %3041, labe vs br i1 %16, label %3046, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %461, label %692, labe vs br i1 %461, label %689, labe)` | `d83fa6fcd1ad533403c8` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %67, label %1396, labe vs br i1 %67, label %1394, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %29, label %41, label  vs br i1 %29, label %40, label )` | `d792bf27016bc0fd2506` |
| 1 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %32, label %56, label  vs %45 = call float @llvm.maxnu)` | `d70ff3aba4f52982376c` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 60 |
| `MaliIndexAllocation` (occ=1) | 8 |
| `mali-simplifycfg` (occ=1) | 5 |
| `GVNPass` (occ=1) | 5 |
| `MaliScalarizer` (occ=1) | 4 |
| `mali-simplifycfg` (occ=2) | 2 |
| `MaliOptimizeNode` (occ=1) | 1 |
| `simplify_nodes` (occ=2) | 1 |
