# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 2/100 (2.0%) | **Diffs:** 98 | **Errors:** 0 | **Elapsed:** 166.81s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 38 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d0e74f88005266d62845`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 15 | `DummyModulePass` (occ=1) | `ssa-id-shift(phi)` | `d021cfe321515b685122`, `d1295a471a5f54c6fd48`, `d2557752eca9c972cf5e` |
| 10 | `DummyModulePass` (occ=1) | `operand-diff(fmul)` | `d114e15c6a32af13c654`, `d2ed37df78b624549dd8`, `d338ddafb18151e6eb6d` |
| 8 | `DummyModulePass` (occ=1) | `operand-diff(fcmp)` | `d0625ed6e74d74160a40`, `d792bf27016bc0fd2506`, `d7d2e24f9273a77896e2` |
| 4 | `DummyModulePass` (occ=1) | `operand-diff(shufflevector)` | `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831`, `d9793c43f9f3f91b989c` |
| 3 | `DummyModulePass` (occ=1) | `op-mismatch(call vs extractelement)` | `d38d2dc2f91acf4a2ad3`, `dc4477db3d07d092bcc7`, `dcd9a2202cca3e5381f4` |
| 3 | `DummyModulePass` (occ=1) | `op-mismatch(extractelement vs fcmp)` | `d03a8d734aacb72cc79e`, `d37114312c21d28b4565`, `d68b9d3cba91e9dd6497` |
| 2 | `DummyModulePass` (occ=1) | `op-mismatch(extractelement vs call)` | `d272acbc0b34f78373cd`, `deefe18d5cb15c2d08e2` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(581: ; preds = %579, %589, % vs 581: ; preds = %693, %657, %)` | `d83fa6fcd1ad533403c8` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %13, label %1326, labe vs br i1 %13, label %1327, labe)` | `d7b05c5b0805a28195a4` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %14, label %3105, labe vs br i1 %14, label %3106, labe)` | `d98ec91cbe451460f744` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %14, label %69, label  vs br i1 %14, label %72, label )` | `d59ce6746a6e08360aa1` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %157, label %738, labe vs br i1 %157, label %761, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %32, label %298, label vs br i1 %32, label %306, label)` | `ddc4261196fb6a2c5966` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %76, label %2646, labe vs br i1 %76, label %2653, labe)` | `d78314fe884a13099fd0` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %82, label %348, label vs br i1 %82, label %356, label)` | `d18fb1bcfbaa324b2d53` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %86, label %2369, labe vs br i1 %86, label %2398, labe)` | `dbac90337112bccea125` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %90, label %2574, labe vs br i1 %90, label %2605, labe)` | `d8dc896d356ab0b979c3` |
| 1 | `DummyModulePass` (occ=1) | `op-mismatch(uitofp vs fmul)` | `d78867edb6ef1a1bf31d` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `d3b66d87e23643b24c3c` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(icmp)` | `d63d1e5f6d387a9aa65a` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(select)` | `ddd2441fa924d0a8ad3f` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `DummyModulePass` (occ=1) | 97 |
| `simplify_nodes` (occ=2) | 1 |
