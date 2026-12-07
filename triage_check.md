# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 2/98 (2.0%) | **Diffs:** 96 | **Errors:** 2 | **Elapsed:** 186.59s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 27 | `GVNPass` (occ=1) | `op-mismatch(xor vs call)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 14 | `GVNPass` (occ=1) | `operand-diff(select)` | `d2195b26a9d5b48b5d85`, `d3b3de2cfce30e5a7eea`, `d3e7ef59deb977ccbd6c` |
| 9 | `MaliOptimizeNode` (occ=1) | `op-mismatch(fpext vs sitofp)` | `d2ed37df78b624549dd8`, `d5058f27b3bb62c5df80`, `d5c7076b7ba7f364d1ec` |
| 6 | `GVNPass` (occ=1) | `op-mismatch(select vs icmp)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `dc4477db3d07d092bcc7` |
| 6 | `MaliTexGatherOptimize` (occ=1) | `operand-diff(call)` | `d37114312c21d28b4565`, `d37b0c0c80e966568ed9`, `d52c8ad5025c1e8477a1` |
| 4 | `GVNPass` (occ=1) | `operand-diff(fcmp)` | `d0625ed6e74d74160a40`, `d425b9ec2df4bf20a682`, `d792bf27016bc0fd2506` |
| 4 | `MaliScalarizer` (occ=1) | `operand-diff(insertelement)` | `d4ff409e73047d5c3a20`, `d78867edb6ef1a1bf31d`, `d7cb057049e3c236bef3` |
| 3 | `GVNPass` (occ=1) | `op-mismatch(call vs select)` | `d297e6ddcc8a1bb722b6`, `d2b3a318f5cc654dcd07`, `d99fb7cce6a94aba6531` |
| 3 | `GVNPass` (occ=1) | `operand-diff(call)` | `d272acbc0b34f78373cd`, `d9793c43f9f3f91b989c`, `deefe18d5cb15c2d08e2` |
| 2 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs call)` | `d114e15c6a32af13c654`, `d9e7468e97c698d450d1` |
| 1 | `GVNPass` (occ=1) | `line-diff(553: ; preds = %0, %778, %78 vs 553: ; preds = %0, %778, %78)` | `da01e63c13edcd6eec3e` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %15, label %655, label vs br i1 %15, label %593, label)` | `d3a8028f6ee6296bb24a` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %221, label %1371, lab vs br i1 %221, label %1335, lab)` | `da91e6b05b31dbd8ad5d` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %28, label %270, label vs br i1 %28, label %265, label)` | `ddc4261196fb6a2c5966` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %33, label %65, label  vs br i1 %33, label %62, label )` | `d70ff3aba4f52982376c` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %71, label %313, label vs br i1 %71, label %308, label)` | `d18fb1bcfbaa324b2d53` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %73, label %2526, labe vs br i1 %73, label %2507, labe)` | `d78314fe884a13099fd0` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %83, label %2108, labe vs br i1 %83, label %2084, labe)` | `dbac90337112bccea125` |
| 1 | `GVNPass` (occ=1) | `ssa-id-shift(call)` | `de5a8b338fe9239a998e` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs extractelement)` | `ddb2a4a0037c271d1592` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(lshr vs call)` | `d03a8d734aacb72cc79e` |
| 1 | `MaliIC` (occ=1) | `operand-diff(call)` | `d3b66d87e23643b24c3c` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(286: ; preds = %437, %102 vs 286: ; preds = %102, %437, %)` | `d338ddafb18151e6eb6d` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(481: ; preds = %2010, %1941, vs 481: ; preds = %1941, %2010,)` | `d8dc896d356ab0b979c3` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %16, label %3045, labe vs br i1 %16, label %3046, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %461, label %692, labe vs br i1 %461, label %689, labe)` | `d83fa6fcd1ad533403c8` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %67, label %1396, labe vs br i1 %67, label %1394, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `GVNPass` (occ=1) | 66 |
| `MaliOptimizeNode` (occ=1) | 9 |
| `MaliTexGatherOptimize` (occ=1) | 6 |
| `MaliIC` (occ=1) | 5 |
| `mali-simplifycfg` (occ=1) | 5 |
| `MaliScalarizer` (occ=1) | 4 |
| `simplify_nodes` (occ=2) | 1 |
