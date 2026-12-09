# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 69/98 (70.4%) | **Diffs:** 29 | **Errors:** 2 | **Elapsed:** 393.78s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 3 | `MaliIC` (occ=1) | `operand-diff(add)` | `d98ec91cbe451460f744`, `dd3c9bd492514a475783`, `df0559aa3eac148528c5` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1072, labe vs br i1 %10, label %1074, labe)` | `dcf460352fb36d09f137` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1317, labe vs br i1 %10, label %1312, labe)` | `d9a46f3e22bdceb5268f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1336, labe vs br i1 %10, label %1331, labe)` | `d0fb34a5c15f3160138c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1360, labe vs br i1 %10, label %1355, labe)` | `d4ff409e73047d5c3a20` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1389, labe vs br i1 %10, label %1385, labe)` | `d1295a471a5f54c6fd48` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1654, labe vs br i1 %10, label %1650, labe)` | `d7f24494f48c1e4672fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2137, labe vs br i1 %10, label %2136, labe)` | `d3b3de2cfce30e5a7eea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %734, label vs br i1 %10, label %746, label)` | `d8e271e1c6ec042afb76` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %932, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %936, label vs br i1 %10, label %954, label)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %976, label vs br i1 %10, label %980, label)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %47, label %1006, labe vs br i1 %47, label %1004, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %78, label %1739, labe vs br i1 %78, label %1738, labe)` | `dbac90337112bccea125` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1000, label vs br i1 %9, label %1005, label)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs and)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs select)` | `ddd2441fa924d0a8ad3f` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(select vs fsub)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(shl vs and)` | `d5acb972ed425d0a1a15` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `operand-diff(icmp)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIC` (occ=1) | `operand-diff(phi)` | `dd6b215ad2f18720637a` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %72, label %2347, labe vs br i1 %72, label %2348, labe)` | `d78314fe884a13099fd0` |
| 1 | `MaliUniformAllocation` (occ=1) | `op-mismatch(call vs lshr)` | `df40b355a86137389825` |
| 1 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `d3e7ef59deb977ccbd6c` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 25 |
| `MaliUniformAllocation` (occ=1) | 2 |
| `MaliIndexAllocation` (occ=1) | 1 |
| `MaliOptimizeNode` (occ=2) | 1 |
