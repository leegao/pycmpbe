# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 43/98 (43.9%) | **Diffs:** 55 | **Errors:** 2 | **Elapsed:** 248.34s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 2 | `MaliIC` (occ=1) | `op-mismatch(icmp vs call)` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `MaliIC` (occ=1) | `ssa-id-shift(phi)` | `d0625ed6e74d74160a40`, `d5f8a4f45a4e41c81201` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1056, labe vs br i1 %10, label %1045, labe)` | `dd3c9bd492514a475783` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1087, labe vs br i1 %10, label %1074, labe)` | `dcf460352fb36d09f137` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1098, labe vs br i1 %10, label %1094, labe)` | `dd1940217f1eccef1b53` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1292, labe vs br i1 %10, label %1286, labe)` | `d3e7ef59deb977ccbd6c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1304, labe vs br i1 %10, label %1303, labe)` | `d90c47d76044d6c0a832` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1315, labe vs br i1 %10, label %1305, labe)` | `d5ded472ef9ec78262d9` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1315, labe vs br i1 %10, label %1312, labe)` | `d9a46f3e22bdceb5268f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1337, labe vs br i1 %10, label %1331, labe)` | `d0fb34a5c15f3160138c` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1353, labe vs br i1 %10, label %1355, labe)` | `d4ff409e73047d5c3a20` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1388, labe vs br i1 %10, label %1385, labe)` | `d1295a471a5f54c6fd48` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1414, labe vs br i1 %10, label %1420, labe)` | `d5acb972ed425d0a1a15` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1443, labe vs br i1 %10, label %1434, labe)` | `df0bf5428ea35ca9ce18` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1653, labe vs br i1 %10, label %1650, labe)` | `d7f24494f48c1e4672fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1706, labe vs br i1 %10, label %1699, labe)` | `dd6b215ad2f18720637a` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1888, labe vs br i1 %10, label %1877, labe)` | `df0559aa3eac148528c5` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2151, labe vs br i1 %10, label %2136, labe)` | `d3b3de2cfce30e5a7eea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2204, labe vs br i1 %10, label %2193, labe)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %2243, labe vs br i1 %10, label %2227, labe)` | `d98ec91cbe451460f744` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %714, label vs br i1 %10, label %713, label)` | `da019aec06f0dd062a9f` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %731, label vs br i1 %10, label %746, label)` | `d8e271e1c6ec042afb76` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %816, label vs br i1 %10, label %815, label)` | `d8143fc32e3799f0af16` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %908, label vs br i1 %10, label %907, label)` | `d125b0d0946c17e79339` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %909, label vs br i1 %10, label %911, label)` | `ddafd9908ef8282e5b2e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %940, label vs br i1 %10, label %954, label)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %946, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %963, label vs br i1 %10, label %980, label)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %999, label vs br i1 %10, label %1006, labe)` | `d4834f07f807b98087dd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %30, label %242, label vs br i1 %30, label %241, label)` | `ddc4261196fb6a2c5966` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %57, label %407, label vs br i1 %57, label %420, label)` | `d338ddafb18151e6eb6d` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %72, label %2357, labe vs br i1 %72, label %2348, labe)` | `d78314fe884a13099fd0` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %72, label %284, label vs br i1 %72, label %283, label)` | `d18fb1bcfbaa324b2d53` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %78, label %1729, labe vs br i1 %78, label %1738, labe)` | `dbac90337112bccea125` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %81, label %1900, labe vs br i1 %81, label %1891, labe)` | `d8dc896d356ab0b979c3` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1066, label vs br i1 %9, label %1069, label)` | `d2557752eca9c972cf5e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1256, label vs br i1 %9, label %1265, label)` | `dc598756df88c4ad60fd` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %921, label  vs br i1 %9, label %928, label )` | `d8db1eae13fd6c8e8ada` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %992, label  vs br i1 %9, label %1005, label)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(and vs call)` | `d63d1e5f6d387a9aa65a` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs and)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs fcmp)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs call)` | `d5e069417996ab2db916` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fmul vs fneg)` | `d3b66d87e23643b24c3c` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fneg vs call)` | `d5f5ba798b1c13ff4a58` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fsub vs extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(icmp vs select)` | `ddd2441fa924d0a8ad3f` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(lshr vs zext)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(select vs shl)` | `d977c205ebb3d7ba7de3` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(zext vs mul)` | `d78867edb6ef1a1bf31d` |
| 1 | `MaliIC` (occ=1) | `operand-diff(and)` | `dcd9a2202cca3e5381f4` |
| 1 | `MaliIC` (occ=1) | `operand-diff(call)` | `d9ad37f4c4ea41c025bd` |
| 1 | `MaliIC` (occ=1) | `operand-diff(icmp)` | `d7d2b692f1100b1f5558` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 55 |
