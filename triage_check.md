# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 70/98 (71.4%) | **Diffs:** 28 | **Errors:** 2 | **Elapsed:** 351.07s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 2 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `d977c205ebb3d7ba7de3`, `dcd9a2202cca3e5381f4` |
| 2 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `d1c1ab8d7e2ee8e377dc`, `d3e7ef59deb977ccbd6c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1383, labe vs br i1 %10, label %1385, labe)` | `d1295a471a5f54c6fd48` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1432, labe vs br i1 %10, label %1434, labe)` | `df0bf5428ea35ca9ce18` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1695, labe vs br i1 %10, label %1699, labe)` | `dd6b215ad2f18720637a` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2225, labe vs br i1 %10, label %2227, labe)` | `d98ec91cbe451460f744` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %736, label vs br i1 %10, label %746, label)` | `d8e271e1c6ec042afb76` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %927, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %936, label vs br i1 %10, label %954, label)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %976, label vs br i1 %10, label %980, label)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %15, label %516, label vs br i1 %15, label %518, label)` | `d3a8028f6ee6296bb24a` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %78, label %1736, labe vs br i1 %78, label %1738, labe)` | `dbac90337112bccea125` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %8, label %1962, label vs br i1 %8, label %1966, label)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %81, label %1889, labe vs br i1 %81, label %1891, labe)` | `d8dc896d356ab0b979c3` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1000, label vs br i1 %9, label %1005, label)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %927, label  vs br i1 %9, label %928, label )` | `d8db1eae13fd6c8e8ada` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(add vs fsub)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fadd vs fsub)` | `d3b3de2cfce30e5a7eea` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs select)` | `ddd2441fa924d0a8ad3f` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fadd)` | `d0625ed6e74d74160a40` |
| 1 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %72, label %2347, labe vs br i1 %72, label %2348, labe)` | `d78314fe884a13099fd0` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %9, label %1059, label vs br i1 %9, label %1058, label)` | `dcf460352fb36d09f137` |
| 1 | `MaliUniformAllocation` (occ=1) | `op-mismatch(call vs lshr)` | `df40b355a86137389825` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 22 |
| `MaliUniformAllocation` (occ=1) | 3 |
| `MaliOptimizeNode` (occ=2) | 2 |
| `MaliIndexAllocation` (occ=1) | 1 |
