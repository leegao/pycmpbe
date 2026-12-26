# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 41/100 (41.0%) | **Diffs:** 59 | **Errors:** 0 | **Elapsed:** 140.22s
**Final-Stage Exact (`all`):** 41/100 (41.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 4

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `ddafd9908ef8282e5b2e` |
| 2 | 0 | `GVNPass` (occ=1) | `op-mismatch(call vs xor)` | `d0625ed6e74d74160a40`, `d425b9ec2df4bf20a682` |
| 2 | 0 | `GVNPass` (occ=1) | `operand-diff(call)` | `d78867edb6ef1a1bf31d`, `d9793c43f9f3f91b989c` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(%30 = call i1 @llvm.bifrost. vs br i1 %29, label %41, label )` | `d792bf27016bc0fd2506` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(%33 = call i1 @llvm.bifrost. vs br i1 %32, label %44, label )` | `de6a8f1558a3b353b2ab` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(553: ; preds = %0, %778, %78 vs 553: ; preds = %0, %778, %78)` | `da01e63c13edcd6eec3e` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(741: ; preds = %1437, %675 vs 741: ; preds = %675, %1437)` | `d3e7ef59deb977ccbd6c` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1062, labe vs br i1 %10, label %1060, labe)` | `d81ecf3e1786a799c4e4` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1072, labe vs br i1 %10, label %1070, labe)` | `df11858037b5515813ea` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1089, labe vs br i1 %10, label %1087, labe)` | `d7d2e24f9273a77896e2` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1133, labe vs br i1 %10, label %1131, labe)` | `d7da6b6ccece3ef064df` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1136, labe vs br i1 %10, label %1134, labe)` | `d4834f07f807b98087dd` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1210, labe vs br i1 %10, label %1208, labe)` | `d021cfe321515b685122` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1232, labe vs br i1 %10, label %1230, labe)` | `d2557752eca9c972cf5e` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1277, labe vs br i1 %10, label %1274, labe)` | `dd1940217f1eccef1b53` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1511, labe vs br i1 %10, label %1509, labe)` | `d9a46f3e22bdceb5268f` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1550, labe vs br i1 %10, label %1548, labe)` | `d4ff409e73047d5c3a20` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1567, labe vs br i1 %10, label %1565, labe)` | `d1295a471a5f54c6fd48` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1579, labe vs br i1 %10, label %1576, labe)` | `d0fb34a5c15f3160138c` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1648, labe vs br i1 %10, label %1646, labe)` | `df0bf5428ea35ca9ce18` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1697, labe vs br i1 %10, label %1695, labe)` | `d5acb972ed425d0a1a15` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1881, labe vs br i1 %10, label %1879, labe)` | `d7f24494f48c1e4672fd` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1994, labe vs br i1 %10, label %1992, labe)` | `dd6b215ad2f18720637a` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %788, label vs br i1 %10, label %786, label)` | `d63d1e5f6d387a9aa65a` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %867, label vs br i1 %10, label %865, label)` | `d8e271e1c6ec042afb76` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %884, label vs br i1 %10, label %882, label)` | `d5f5ba798b1c13ff4a58` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %945, label vs br i1 %10, label %943, label)` | `d8143fc32e3799f0af16` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %11, label %2584, labe vs br i1 %11, label %2578, labe)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %113, label %1416, lab vs br i1 %113, label %1410, lab)` | `df40b355a86137389825` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1078, labe vs br i1 %13, label %1076, labe)` | `d8db1eae13fd6c8e8ada` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1106, labe vs br i1 %13, label %1104, labe)` | `da706756bc1854f674c3` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1120, labe vs br i1 %13, label %1118, labe)` | `d5f8a4f45a4e41c81201` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1430, labe vs br i1 %13, label %1428, labe)` | `dc598756df88c4ad60fd` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1459, labe vs br i1 %13, label %1457, labe)` | `d90c47d76044d6c0a832` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1525, labe vs br i1 %13, label %1523, labe)` | `d5ded472ef9ec78262d9` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2160, labe vs br i1 %13, label %2157, labe)` | `df0559aa3eac148528c5` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2461, labe vs br i1 %13, label %2459, labe)` | `d3b3de2cfce30e5a7eea` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2524, labe vs br i1 %13, label %2522, labe)` | `d2195b26a9d5b48b5d85` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2579, labe vs br i1 %13, label %2577, labe)` | `d98ec91cbe451460f744` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %484, label vs br i1 %13, label %482, label)` | `d9ad37f4c4ea41c025bd` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %773, label vs br i1 %13, label %771, label)` | `d5e069417996ab2db916` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %15, label %606, label vs br i1 %15, label %591, label)` | `d3a8028f6ee6296bb24a` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %166, label %422, labe vs br i1 %166, label %419, labe)` | `dcd9a2202cca3e5381f4` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %181, label %2189, lab vs br i1 %181, label %2187, lab)` | `ddd2441fa924d0a8ad3f` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %220, label %1315, lab vs br i1 %220, label %1312, lab)` | `da91e6b05b31dbd8ad5d` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %27, label %263, label vs br i1 %27, label %261, label)` | `ddc4261196fb6a2c5966` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %54, label %1200, labe vs br i1 %54, label %1194, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %70, label %306, label vs br i1 %70, label %304, label)` | `d18fb1bcfbaa324b2d53` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %82, label %2075, labe vs br i1 %82, label %2073, labe)` | `dbac90337112bccea125` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %83, label %2218, labe vs br i1 %83, label %2216, labe)` | `d8dc896d356ab0b979c3` |
| 1 | 0 | `GVNPass` (occ=1) | `op-mismatch(call vs select)` | `d99fb7cce6a94aba6531` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %903, label vs br i1 %10, label %907, label)` | `d125b0d0946c17e79339` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %122, label %593, labe vs br i1 %122, label %591, labe)` | `db67dc3b33a7b26113be` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(phi)` | `d78314fe884a13099fd0` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `GVNPass` (occ=1) | 52 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 4 | 4 |
| `MaliIC` (occ=1) | 3 | 0 |
