# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 98 | **Early-Exit Exact (`all`):** 0/98 (0.0%) | **Diffs:** 98 | **Errors:** 2 | **Elapsed:** 201.45s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 32 | `MaliInvariantContract` (occ=1) | `operand-diff(call)` | `00d50911306b2bf22a64`, `00fc9ffbfc5465e1deee`, `013cc416afea1f6cd4a2` |
| 22 | `MaliIncreaseAlignment` (occ=1) | `crash(NameError: name 'fbb_changed' is not defined)` | `006e24f2756cdbf61c69`, `0182716255f1b0acbad9`, `01a475a570b09f374994` |
| 4 | `MaliFindBestBlock` (occ=1) | `operand-diff(call)` | `018e9a2aa125fc57ab27`, `0a3013d4f43c4d2d75e1`, `1654de84c4987b8825c4` |
| 2 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `0001a896bf9bd7cc3d45`, `0ec95bba7c2acdf223d4` |
| 2 | `MaliIC` (occ=1) | `operand-diff(extractelement)` | `0743158fda534204291c`, `13ea753567b50127f6da` |
| 2 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `10cb9f8e834506ec9c46`, `12a64690ad37dc87c367` |
| 2 | `conditional_select` (occ=1) | `ssa-id-shift(op_8.f32)` | `086a246caf2173df8724`, `12bcfa7c71d6bbc31073` |
| 2 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs EXTRACT_0.v2f32)` | `05324f39bda8dd560825`, `078bc0d6caa87c269bb2` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `04270ae6af72028c1fa2` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1727, labe vs br i1 %10, label %1707, labe)` | `0b961156ffbd1aa61515` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1704, labe vs br i1 %13, label %1700, labe)` | `15f1ea3341fe65c4486e` |
| 1 | `GVNPass` (occ=2) | `ssa-id-shift(phi)` | `0a8d690f8b3ed5695fc7` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %67, label %117, label vs %70 = call i16 @llvm.bifrost)` | `0f747e840b354703c52d` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %68, label %193, label vs %73 = call i16 @llvm.bifrost)` | `14cb613f60f5879154b0` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %83, label %109, label vs %88 = call i16 @llvm.bifrost)` | `1638938b019d20230459` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %173, label %1983, lab vs br i1 %173, label %1982, lab)` | `0577a424a8ab3238c600` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %43, label %319, label vs br i1 %43, label %311, label)` | `09ff37a9f59be26490bc` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %80, label %1877, labe vs br i1 %80, label %1876, labe)` | `0a0f5cfad6f675c19484` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %84, label %1867, labe vs br i1 %84, label %1864, labe)` | `13972d4e27e8318cb9ed` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %87, label %1902, labe vs br i1 %87, label %1899, labe)` | `0756c13072c5c6a9b7bb` |
| 1 | `MaliIC` (occ=1) | `operand-diff(select)` | `0bf71b7c620f030f05d8` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `0344a11fd96161b0c874` |
| 1 | `MaliInvariantContract` (occ=1) | `operand-diff(fcmp)` | `091fe95354bf369431f9` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `0a44cb957b9a5042fb21` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(op_66.v4f32)` | `01586f6ba2e8afa2ce5b` |
| 1 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `053aa2e57c8037aa844e` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %113, label %236, labe vs %135 = fcmp nsz contract mal)` | `11778964f9d3d2164fcf` |
| 1 | `mali-sink-eos-intrinsics` (occ=1) | `line-diff(call void @llvm.bifrost.blen vs %165 = call i64 @llvm.bifros)` | `077530a280849aaad80f` |
| 1 | `mali-sink-eos-intrinsics` (occ=1) | `line-diff(call void @llvm.bifrost.blen vs %214 = call i64 @llvm.bifros)` | `024cecbe7753791dc787` |
| 1 | `mali-sink-eos-intrinsics` (occ=1) | `line-diff(call void @llvm.bifrost.blen vs %308 = call i64 @llvm.bifros)` | `1523a1c87619fa579cdb` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `04f1c28aec393851bdbf` |
| 1 | `mem2reg` (occ=2) | `ssa-id-shift(op_5.f32)` | `02c9d8ac00582d2cf3a6` |
| 1 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_5.f32)` | `0a0c2e11115256c0a741` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.f32)` | `0471d1b43af54aa45260` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.i32)` | `08fcf1b5ebe15ec171d9` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `082e94bf4d4249a3278f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `162b2621c885fa431aa0` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.i32)` | `14c857b3e761c2516097` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliInvariantContract` (occ=1) | 33 |
| `MaliIncreaseAlignment` (occ=1) | 22 |
| `MaliIC` (occ=1) | 9 |
| `simplify_nodes` (occ=1) | 6 |
| `MaliFindBestBlock` (occ=1) | 4 |
| `conditional_select` (occ=1) | 4 |
| `DummyModulePass` (occ=1) | 3 |
| `mali-sink-eos-intrinsics` (occ=1) | 3 |
| `MaliFindBestBlockFragment` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 2 |
| `GVNPass` (occ=1) | 2 |
| `mem2reg` (occ=2) | 1 |
| `mem2reg` (occ=1) | 1 |
| `inline_functions` (occ=1) | 1 |
| `remove_dead_code` (occ=1) | 1 |
| `GVNPass` (occ=2) | 1 |
| `mali-simplifycfg` (occ=1) | 1 |
| `simplify_nodes` (occ=2) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 6 | 0 | 6.1% | `████░░░░░░░░░░░░░░░░░░░░` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 2 | 0 | 2.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 26 | `LIR-early` | `mem2reg` (occ=2) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 4 | 0 | 4.1% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 3 | 0 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 64 | `NewPM` | `mali-simplifycfg` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 67 | `NewPM` | `GVNPass` (occ=1) | 2 | 0 | 2.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 68 | `NewPM` | `MaliInvariantContract` (occ=1) | 33 | 0 | 33.7% | `████████████████████████` |
| 71 | `NewPM` | `MaliIC` (occ=1) | 9 | 0 | 9.2% | `███████░░░░░░░░░░░░░░░░░` |
| 74 | `NewPM` | `GVNPass` (occ=2) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 85 | `NewPM` | `mali-sink-eos-intrinsics` (occ=1) | 3 | 0 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 88 | `NewPM` | `MaliFindBestBlock` (occ=1) | 4 | 0 | 4.1% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 89 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 3 | 0 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 92 | `NewPM` | `MaliIncreaseAlignment` (occ=1) | 22 | 0 | 22.4% | `████████████████░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 2 | `N` | `02b77889269426a9cff5`, `038d653e365f719b1f49` |
