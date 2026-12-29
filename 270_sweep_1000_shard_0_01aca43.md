# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 31/100 (31.0%) | **Diffs:** 69 | **Errors:** 0 | **Elapsed:** 177.56s
**Final-Stage Exact (`all`):** 31/100 (31.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 6

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 5 | 0 | `GVNPass` (occ=1) | `operand-diff(call)` | `0a665214cd73557fd13a`, `0a8d690f8b3ed5695fc7`, `0bf71b7c620f030f05d8` |
| 2 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `089280a56289334e9387`, `0ec95bba7c2acdf223d4` |
| 2 | 0 | `GVNPass` (occ=1) | `op-mismatch(call vs select)` | `05324f39bda8dd560825`, `078bc0d6caa87c269bb2` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(%31 = call i1 @llvm.bifrost. vs br i1 %30, label %42, label )` | `0fa5b48dc0514ef85f6c` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(731: ; preds = %1033, %1018, vs 731: ; preds = %638, %1018, )` | `0fc98fee72979a7c97c4` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(762: ; preds = %1247, %529 vs 762: ; preds = %529, %1247)` | `09b9b5be65db9dc0f7eb` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(843: ; preds = %1386, %476 vs 843: ; preds = %476, %1386)` | `1072394ee4828c188b32` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1235, labe vs br i1 %10, label %1232, labe)` | `05cbd8e8944d24f607fd` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1265, labe vs br i1 %10, label %1262, labe)` | `02c689b833cb07f4a2a4` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1276, labe vs br i1 %10, label %1274, labe)` | `0fb1ab6ef676ab4639d8` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1338, labe vs br i1 %10, label %1336, labe)` | `13238c672234e1f1eb97` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1352, labe vs br i1 %10, label %1350, labe)` | `02d5c4950ea6fd5dfb3b` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1388, labe vs br i1 %10, label %1385, labe)` | `053a699267dcd7b071f4` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1454, labe vs br i1 %10, label %1452, labe)` | `13c584489cbc27837d6d` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1533, labe vs br i1 %10, label %1531, labe)` | `067f918212a30070e63b` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1563, labe vs br i1 %10, label %1561, labe)` | `127eacd2c05a179b8b0e` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1661, labe vs br i1 %10, label %1659, labe)` | `10ebaa532fa40d99aafd` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1667, labe vs br i1 %10, label %1665, labe)` | `04f1c28aec393851bdbf` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1709, labe vs br i1 %10, label %1707, labe)` | `0b961156ffbd1aa61515` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1720, labe vs br i1 %10, label %1718, labe)` | `12a64690ad37dc87c367` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1799, labe vs br i1 %10, label %1797, labe)` | `10cb9f8e834506ec9c46` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %455, label vs br i1 %10, label %453, label)` | `01586f6ba2e8afa2ce5b` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %617, label vs br i1 %10, label %615, label)` | `0787b8e2839db8b23570` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %618, label vs br i1 %10, label %616, label)` | `035b031af51ce94516ca` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %740, label vs br i1 %10, label %738, label)` | `070f6e4bb808446e42e7` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %767, label vs br i1 %10, label %765, label)` | `03df9bf7695e7900a82e` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %873, label vs br i1 %10, label %871, label)` | `00fc9ffbfc5465e1deee` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %920, label vs br i1 %10, label %918, label)` | `00d50911306b2bf22a64` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %127, label %2163, lab vs br i1 %127, label %2161, lab)` | `02c9d8ac00582d2cf3a6` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1117, labe vs br i1 %13, label %1115, labe)` | `15c9cbe4870d37da7a43` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1314, labe vs br i1 %13, label %1312, labe)` | `09cdd35e41fea0345b39` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1412, labe vs br i1 %13, label %1410, labe)` | `0e9e7755b85ad4e663ad` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1491, labe vs br i1 %13, label %1489, labe)` | `06172451423137b7d98c` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1588, labe vs br i1 %13, label %1586, labe)` | `06c175758483799b2a93` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1702, labe vs br i1 %13, label %1700, labe)` | `15f1ea3341fe65c4486e` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1760, labe vs br i1 %13, label %1758, labe)` | `0d5d06fca776c809beb4` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %2362, labe vs br i1 %13, label %2360, labe)` | `08bd628237e86a55e760` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %990, label vs br i1 %13, label %988, label)` | `1344267b01137db50eaf` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %183, label %2339, lab vs br i1 %183, label %2337, lab)` | `0577a424a8ab3238c600` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %21, label %234, label vs br i1 %21, label %231, label)` | `024cecbe7753791dc787` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %227, label %368, labe vs br i1 %227, label %365, labe)` | `1523a1c87619fa579cdb` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %28, label %179, label vs br i1 %28, label %176, label)` | `077530a280849aaad80f` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %84, label %2211, labe vs br i1 %84, label %2209, labe)` | `0a0f5cfad6f675c19484` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %88, label %2194, labe vs br i1 %88, label %2192, labe)` | `13972d4e27e8318cb9ed` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %89, label %2246, labe vs br i1 %89, label %2244, labe)` | `0756c13072c5c6a9b7bb` |
| 1 | 0 | `GVNPass` (occ=1) | `op-mismatch(call vs xor)` | `16418fb341979adfdfe8` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(and vs xor)` | `08fcf1b5ebe15ec171d9` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(fcmp)` | `082e94bf4d4249a3278f` |
| 1 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `0344a11fd96161b0c874` |
| 1 | 0 | `MaliOptimizeNode` (occ=1) | `op-mismatch(call vs uitofp)` | `162b2621c885fa431aa0` |
| 1 | 0 | `MaliPRE` (occ=1) | `line-diff(br i1 %12, label %617, label vs br i1 %12, label %618, label)` | `038d653e365f719b1f49` |
| 1 | 0 | `MaliPRE` (occ=1) | `line-diff(br i1 %12, label %630, label vs br i1 %12, label %631, label)` | `02b77889269426a9cff5` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(STORE_i32 %573:gpregs, 0, %s vs STORE_i32 %573:gpregs, 0, %s)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `16892e9a65b9e60a4b0a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(CSEL_v2u16 vs CSEL_u32)` | `09ff37a9f59be26490bc` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `0227b4d7912874e98ded` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `04270ae6af72028c1fa2` |
| 1 | 1 | `ValhallPropagateInputModifiers` (occ=1) | `line-diff(%29:gpregs = nnan nsz contra vs DISCARD_f32 %26:gpregs, 0, %)` | `13f0464e00545d3be0f5` |
| 1 | 0 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `0a44cb957b9a5042fb21` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(335: ; preds = %234, %674, % vs 335: ; preds = %674, %234)` | `0a0c2e11115256c0a741` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(872: ; preds = %484, %1211,  vs 872: ; preds = %1211, %484)` | `14c857b3e761c2516097` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `op-mismatch(select vs and)` | `11778964f9d3d2164fcf` |
| 1 | 0 | `remove_dead_code` (occ=2) | `ssa-id-shift(op_40.f16)` | `053aa2e57c8037aa844e` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `GVNPass` (occ=1) | 50 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 3 | 3 |
| `MaliIC` (occ=1) | 3 | 0 |
| `mali-simplifycfg` (occ=1) | 3 | 0 |
| `MaliPRE` (occ=1) | 2 | 0 |
| `DummyModulePass` (occ=1) | 2 | 0 |
| `RAGreedy` (occ=1) | 2 | 2 |
| `remove_dead_code` (occ=2) | 1 | 0 |
| `cse_nodes` (occ=1) | 1 | 0 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 |
| `MaliOptimizeNode` (occ=1) | 1 | 0 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 1 | 0 | 1.4% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 47 | `LIR-late` | `remove_dead_code` (occ=2) | 1 | 0 | 1.4% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 2 | 0 | 2.9% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 66 | `NewPM` | `mali-simplifycfg` (occ=1) | 3 | 0 | 4.3% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 69 | `NewPM` | `MaliPRE` (occ=1) | 2 | 0 | 2.9% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 70 | `NewPM` | `GVNPass` (occ=1) | 50 | 0 | 72.5% | `████████████████████████` |
| 74 | `NewPM` | `MaliOptimizeNode` (occ=1) | 1 | 0 | 1.4% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 3 | 0 | 4.3% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 114 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 3 | 3 | 4.3% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 139 | `MIR` | `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 | 1.4% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 161 | `MIR` | `RAGreedy` (occ=1) | 2 | 2 | 2.9% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
