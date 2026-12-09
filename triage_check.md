# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 77/98 (78.6%) | **Diffs:** 21 | **Errors:** 2 | **Elapsed:** 350.47s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %10, label %1377, labe vs br i1 %10, label %1376, labe)` | `d1295a471a5f54c6fd48` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %736, label vs br i1 %10, label %746, label)` | `d8e271e1c6ec042afb76` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %929, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %936, label vs br i1 %10, label %954, label)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %976, label vs br i1 %10, label %980, label)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %47, label %1006, labe vs br i1 %47, label %1004, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1001, label vs br i1 %9, label %1005, label)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(and vs call)` | `dc598756df88c4ad60fd` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs and)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fadd vs fsub)` | `d3b3de2cfce30e5a7eea` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs select)` | `ddd2441fa924d0a8ad3f` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(select vs fsub)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `operand-diff(icmp)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIC` (occ=2) | `line-diff(br i1 %9, label %1696, label vs br i1 %9, label %1697, label)` | `dd6b215ad2f18720637a` |
| 1 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %72, label %2347, labe vs br i1 %72, label %2348, labe)` | `d78314fe884a13099fd0` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %9, label %1059, label vs br i1 %9, label %1058, label)` | `dcf460352fb36d09f137` |
| 1 | `MaliUniformAllocation` (occ=1) | `op-mismatch(call vs lshr)` | `df40b355a86137389825` |
| 1 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `d3e7ef59deb977ccbd6c` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 14 |
| `MaliUniformAllocation` (occ=1) | 2 |
| `MaliOptimizeNode` (occ=2) | 2 |
| `GVNPass` (occ=2) | 1 |
| `MaliIndexAllocation` (occ=1) | 1 |
| `MaliIC` (occ=2) | 1 |
