# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 26/98 (26.5%) | **Diffs:** 72 | **Errors:** 2 | **Elapsed:** 4773.32s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 8 | `MaliLoadStoreVectorizer` (occ=1) | `operand-diff(call)` | `d37114312c21d28b4565`, `d37b0c0c80e966568ed9`, `d52c8ad5025c1e8477a1` |
| 4 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `d2f6b0e3de567148bf75`, `d81ecf3e1786a799c4e4`, `d98e1f47fa6b987da933` |
| 2 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs call)` | `d0625ed6e74d74160a40`, `ddd2441fa924d0a8ad3f` |
| 2 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs extractelement)` | `dbac90337112bccea125`, `df40b355a86137389825` |
| 2 | `MaliIC` (occ=1) | `op-mismatch(zext vs call)` | `d338ddafb18151e6eb6d`, `d78314fe884a13099fd0` |
| 2 | `MaliIC` (occ=1) | `ssa-id-shift(or)` | `d8db1eae13fd6c8e8ada`, `d90c47d76044d6c0a832` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1472, labe vs br i1 %13, label %1475, labe)` | `d3e7ef59deb977ccbd6c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1057, labe vs br i1 %10, label %1045, labe)` | `dd3c9bd492514a475783` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1099, labe vs br i1 %10, label %1074, labe)` | `dcf460352fb36d09f137` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1109, labe vs br i1 %10, label %1094, labe)` | `dd1940217f1eccef1b53` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1315, labe vs br i1 %10, label %1312, labe)` | `d9a46f3e22bdceb5268f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1316, labe vs br i1 %10, label %1305, labe)` | `d5ded472ef9ec78262d9` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1351, labe vs br i1 %10, label %1331, labe)` | `d0fb34a5c15f3160138c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1364, labe vs br i1 %10, label %1355, labe)` | `d4ff409e73047d5c3a20` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1390, labe vs br i1 %10, label %1385, labe)` | `d1295a471a5f54c6fd48` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1443, labe vs br i1 %10, label %1434, labe)` | `df0bf5428ea35ca9ce18` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1445, labe vs br i1 %10, label %1420, labe)` | `d5acb972ed425d0a1a15` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1659, labe vs br i1 %10, label %1650, labe)` | `d7f24494f48c1e4672fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1737, labe vs br i1 %10, label %1699, labe)` | `dd6b215ad2f18720637a` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1891, labe vs br i1 %10, label %1877, labe)` | `df0559aa3eac148528c5` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2154, labe vs br i1 %10, label %2136, labe)` | `d3b3de2cfce30e5a7eea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2207, labe vs br i1 %10, label %2193, labe)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2244, labe vs br i1 %10, label %2227, labe)` | `d98ec91cbe451460f744` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %675, label vs br i1 %10, label %676, label)` | `d5e069417996ab2db916` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %714, label vs br i1 %10, label %713, label)` | `da019aec06f0dd062a9f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %737, label vs br i1 %10, label %746, label)` | `d8e271e1c6ec042afb76` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %817, label vs br i1 %10, label %815, label)` | `d8143fc32e3799f0af16` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %909, label vs br i1 %10, label %911, label)` | `ddafd9908ef8282e5b2e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %912, label vs br i1 %10, label %907, label)` | `d125b0d0946c17e79339` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %953, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %962, label vs br i1 %10, label %963, label)` | `d5f8a4f45a4e41c81201` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %964, label vs br i1 %10, label %954, label)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %969, label vs br i1 %10, label %970, label)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %969, label vs br i1 %10, label %980, label)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %999, label vs br i1 %10, label %1006, labe)` | `d4834f07f807b98087dd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1066, label vs br i1 %9, label %1069, label)` | `d2557752eca9c972cf5e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1266, label vs br i1 %9, label %1265, label)` | `dc598756df88c4ad60fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %434, label  vs br i1 %9, label %435, label )` | `d9ad37f4c4ea41c025bd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %995, label  vs br i1 %9, label %1005, label)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %109 = extractelement <4 x f)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %25 = extractelement <4 x fl)` | `ddc4261196fb6a2c5966` |
| 1 | `MaliIC` (occ=1) | `line-diff(call void @llvm.bifrost.disc vs %66 = extractelement <4 x fl)` | `d18fb1bcfbaa324b2d53` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(and vs call)` | `d63d1e5f6d387a9aa65a` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs and)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs extractelement)` | `dcd9a2202cca3e5381f4` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs fadd)` | `d3fcab049d73374cf7b7` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs fneg)` | `d3b66d87e23643b24c3c` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fneg vs call)` | `d5f5ba798b1c13ff4a58` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fsub vs fadd)` | `d297e6ddcc8a1bb722b6` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(icmp vs call)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(lshr vs zext)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `operand-diff(call)` | `d977c205ebb3d7ba7de3` |
| 1 | `MaliIC` (occ=1) | `operand-diff(extractelement)` | `d3a8028f6ee6296bb24a` |
| 1 | `MaliIC` (occ=1) | `operand-diff(mul)` | `d78867edb6ef1a1bf31d` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(480: ; preds = %1996, %1929, vs 480: ; preds = %1929, %1996,)` | `d8dc896d356ab0b979c3` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %16, label %2974, labe vs br i1 %16, label %2969, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %10, label %1092, labe vs br i1 %10, label %1090, labe)` | `d021cfe321515b685122` |
| 1 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %32, label %48, label  vs %45 = call float @llvm.maxnu)` | `d70ff3aba4f52982376c` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 55 |
| `MaliLoadStoreVectorizer` (occ=1) | 8 |
| `MaliUniformAllocation` (occ=1) | 4 |
| `mali-simplifycfg` (occ=2) | 2 |
| `mali-simplifycfg` (occ=1) | 2 |
| `GVNPass` (occ=1) | 1 |
