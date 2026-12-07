# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 25/98 (25.5%) | **Diffs:** 73 | **Errors:** 2 | **Elapsed:** 155.28s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 35 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 8 | `DummyModulePass` (occ=1) | `operand-diff(icmp)` | `d3b3de2cfce30e5a7eea`, `d3e7ef59deb977ccbd6c`, `d5ded472ef9ec78262d9` |
| 6 | `DummyModulePass` (occ=1) | `operand-diff(shufflevector)` | `d0e74f88005266d62845`, `d1c1ab8d7e2ee8e377dc`, `d38d2dc2f91acf4a2ad3` |
| 3 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `d3b66d87e23643b24c3c`, `d5c7076b7ba7f364d1ec`, `db64c9f056444d4a3ba9` |
| 2 | `DummyModulePass` (occ=1) | `operand-diff(select)` | `d1295a471a5f54c6fd48`, `df11858037b5515813ea` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(1102: ; preds = %1062, %1262 vs 1102: ; preds = %1367, %1359)` | `d5f8a4f45a4e41c81201` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(1104: ; preds = %1064, %1264 vs 1104: ; preds = %1350, %1342)` | `da706756bc1854f674c3` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(242: ; preds = %187, %833, % vs 242: ; preds = %187, %933, %)` | `d8e271e1c6ec042afb76` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(256: ; preds = %213, %1642,  vs 256: ; preds = %213, %1709, )` | `d4ff409e73047d5c3a20` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(266: ; preds = %223, %1627,  vs 266: ; preds = %223, %1694, )` | `d9a46f3e22bdceb5268f` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(436: ; preds = %422, %574, % vs 436: ; preds = %640, %632, %)` | `d9ad37f4c4ea41c025bd` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(581: ; preds = %579, %589, % vs 581: ; preds = %693, %657, %)` | `d83fa6fcd1ad533403c8` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(675: ; preds = %661, %835, % vs 675: ; preds = %968, %960, %)` | `d5e069417996ab2db916` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(738: ; preds = %698, %898, % vs 738: ; preds = %966, %958, %)` | `d63d1e5f6d387a9aa65a` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(779: ; preds = %767, %961, % vs 779: ; preds = %1063, %1055,)` | `d5f5ba798b1c13ff4a58` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %17, label %3073, labe vs br i1 %17, label %3056, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %32, label %302, label vs br i1 %32, label %306, label)` | `ddc4261196fb6a2c5966` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %63, label %503, label vs br i1 %63, label %506, label)` | `d338ddafb18151e6eb6d` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %76, label %2660, labe vs br i1 %76, label %2653, labe)` | `d78314fe884a13099fd0` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %82, label %352, label vs br i1 %82, label %356, label)` | `d18fb1bcfbaa324b2d53` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %86, label %2390, labe vs br i1 %86, label %2398, labe)` | `dbac90337112bccea125` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %90, label %2597, labe vs br i1 %90, label %2605, labe)` | `d8dc896d356ab0b979c3` |
| 1 | `DummyModulePass` (occ=1) | `op-mismatch(uitofp vs fmul)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `DummyModulePass` (occ=1) | 72 |
| `simplify_nodes` (occ=2) | 1 |
