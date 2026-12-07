# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 0/98 (0.0%) | **Diffs:** 98 | **Errors:** 2 | **Elapsed:** 178.90s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 22 | `MaliScalarizer` (occ=1) | `op-mismatch(insertelement vs call)` | `d0625ed6e74d74160a40`, `d0e74f88005266d62845`, `d114e15c6a32af13c654` |
| 15 | `MaliScalarizer` (occ=1) | `op-mismatch(insertelement vs select)` | `d021cfe321515b685122`, `d125b0d0946c17e79339`, `d3fcab049d73374cf7b7` |
| 7 | `MaliScalarizer` (occ=1) | `op-mismatch(insertelement vs extractelement)` | `d2ed37df78b624549dd8`, `d5058f27b3bb62c5df80`, `d9c159dcc0376cc6000d` |
| 6 | `MaliTexGatherOptimize` (occ=1) | `operand-diff(call)` | `d37114312c21d28b4565`, `d37b0c0c80e966568ed9`, `d52c8ad5025c1e8477a1` |
| 3 | `MaliScalarizer` (occ=1) | `operand-diff(insertelement)` | `d272acbc0b34f78373cd`, `de465ca42651306d74b3`, `deefe18d5cb15c2d08e2` |
| 2 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `ddafd9908ef8282e5b2e`, `de5a8b338fe9239a998e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(lshr vs call)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliScalarizer` (occ=1) | `line-diff(584: ; preds = %0, %850, %85 vs 584: ; preds = %0, %850, %85)` | `da01e63c13edcd6eec3e` |
| 1 | `MaliScalarizer` (occ=1) | `line-diff(br i1 %22, label %61, label  vs br i1 %22, label %64, label )` | `d9e7468e97c698d450d1` |
| 1 | `MaliScalarizer` (occ=1) | `line-diff(br i1 %30, label %306, label vs br i1 %30, label %290, label)` | `ddc4261196fb6a2c5966` |
| 1 | `MaliScalarizer` (occ=1) | `operand-diff(call)` | `d9793c43f9f3f91b989c` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(1011: ; preds = %486, %2180, vs 1011: ; preds = %2180, %486)` | `dd6b215ad2f18720637a` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(1056: ; preds = %599, %1888, vs 1056: ; preds = %1888, %599)` | `df0bf5428ea35ca9ce18` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(1125: ; preds = %506, %3039, vs 1125: ; preds = %3039, %506)` | `d98ec91cbe451460f744` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(1151: ; preds = %518, %3005, vs 1151: ; preds = %3005, %518)` | `d2195b26a9d5b48b5d85` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(316: ; preds = %289, %1318,  vs 316: ; preds = %1318, %289)` | `d8db1eae13fd6c8e8ada` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(425: ; preds = %366, %1700,  vs 425: ; preds = %1700, %366)` | `dc598756df88c4ad60fd` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(513: ; preds = %198, %970, % vs 513: ; preds = %970, %198)` | `d2f6b0e3de567148bf75` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(518: ; preds = %381, %1797,  vs 518: ; preds = %1797, %381)` | `d1295a471a5f54c6fd48` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(526: ; preds = %466, %1290,  vs 526: ; preds = %1290, %466)` | `d7d2e24f9273a77896e2` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(566: ; preds = %471, %1585,  vs 566: ; preds = %1585, %471)` | `d4ff409e73047d5c3a20` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(642: ; preds = %405, %1666,  vs 642: ; preds = %1666, %405)` | `d90c47d76044d6c0a832` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(673: ; preds = %205, %1429,  vs 673: ; preds = %1429, %205)` | `d2557752eca9c972cf5e` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(712: ; preds = %437, %1258,  vs 712: ; preds = %1258, %437)` | `d4834f07f807b98087dd` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(738: ; preds = %330, %1417,  vs 738: ; preds = %1417, %330)` | `dd3c9bd492514a475783` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(752: ; preds = %281, %1594,  vs 752: ; preds = %1594, %281)` | `d9a46f3e22bdceb5268f` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(772: ; preds = %344, %1808,  vs 772: ; preds = %1808, %344)` | `d5ded472ef9ec78262d9` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(840: ; preds = %529, %1601,  vs 840: ; preds = %1601, %529)` | `d0fb34a5c15f3160138c` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(855: ; preds = %307, %1784,  vs 855: ; preds = %1784, %307)` | `d3e7ef59deb977ccbd6c` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(936: ; preds = %496, %2853,  vs 936: ; preds = %2853, %496)` | `d3b3de2cfce30e5a7eea` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(992: ; preds = %372, %2581,  vs 992: ; preds = %2581, %372)` | `df0559aa3eac148528c5` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(999: ; preds = %682, %1878,  vs 999: ; preds = %1878, %682)` | `d5acb972ed425d0a1a15` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1261, labe vs br i1 %12, label %1252, labe)` | `df11858037b5515813ea` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1326, labe vs br i1 %12, label %1324, labe)` | `d7b05c5b0805a28195a4` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1413, labe vs br i1 %12, label %1411, labe)` | `d7da6b6ccece3ef064df` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1509, labe vs br i1 %12, label %1507, labe)` | `dcf460352fb36d09f137` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2224, labe vs br i1 %12, label %2222, labe)` | `d7f24494f48c1e4672fd` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %126, label %1663, lab vs br i1 %126, label %1608, lab)` | `df40b355a86137389825` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %15, label %821, label vs br i1 %15, label %791, label)` | `d3a8028f6ee6296bb24a` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %16, label %3055, labe vs br i1 %16, label %3046, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %192, label %2548, lab vs br i1 %192, label %2493, lab)` | `ddd2441fa924d0a8ad3f` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %224, label %1558, lab vs br i1 %224, label %1556, lab)` | `da91e6b05b31dbd8ad5d` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %461, label %692, labe vs br i1 %461, label %689, labe)` | `d83fa6fcd1ad533403c8` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %62, label %505, label vs br i1 %62, label %500, label)` | `d338ddafb18151e6eb6d` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %67, label %1454, labe vs br i1 %67, label %1394, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %75, label %2649, labe vs br i1 %75, label %2602, labe)` | `d78314fe884a13099fd0` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %84, label %2395, labe vs br i1 %84, label %2336, labe)` | `dbac90337112bccea125` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %88, label %2602, labe vs br i1 %88, label %2545, labe)` | `d8dc896d356ab0b979c3` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliScalarizer` (occ=1) | 51 |
| `mali-simplifycfg` (occ=1) | 37 |
| `MaliTexGatherOptimize` (occ=1) | 6 |
| `DummyModulePass` (occ=1) | 2 |
| `MaliIC` (occ=1) | 1 |
| `simplify_nodes` (occ=2) | 1 |
