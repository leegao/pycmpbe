# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 72/100 (72.0%) | **Diffs:** 28 | **Errors:** 0 | **Elapsed:** 234.31s
**Final-Stage Exact (`all`):** 73/100 (73.0%) | **Benign Pre-Final Shifts:** 1 | **Final-Stage Diffs:** 8

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `0743158fda534204291c`, `086a246caf2173df8724`, `0f747e840b354703c52d` |
| 3 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `02d5c4950ea6fd5dfb3b`, `0344a11fd96161b0c874`, `09ff37a9f59be26490bc` |
| 2 | 0 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `02c9d8ac00582d2cf3a6`, `0756c13072c5c6a9b7bb` |
| 2 | 2 | `ValhallGlobalConstProp` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_u32)` | `0a44cb957b9a5042fb21`, `0bf71b7c620f030f05d8` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1281, labe vs br i1 %10, label %1280, labe)` | `067f918212a30070e63b` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1419, labe vs br i1 %10, label %1424, labe)` | `04f1c28aec393851bdbf` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %12, label %513, label vs br i1 %12, label %514, label)` | `038d653e365f719b1f49` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %12, label %524, label vs br i1 %12, label %525, label)` | `02b77889269426a9cff5` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1479, label vs br i1 %9, label %1474, label)` | `0b961156ffbd1aa61515` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(and vs bitcast)` | `162b2621c885fa431aa0` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(and vs xor)` | `08fcf1b5ebe15ec171d9` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(fcmp)` | `082e94bf4d4249a3278f` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(shl)` | `15f1ea3341fe65c4486e` |
| 1 | 0 | `MaliOptimizeDiscard` (occ=1) | `op-mismatch(or vs call)` | `11778964f9d3d2164fcf` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(STORE_i32 %573:gpregs, 0, %s vs STORE_i32 %573:gpregs, 0, %s)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `16892e9a65b9e60a4b0a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `1072394ee4828c188b32` |
| 1 | 0 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(CSEL_v2u16)` | `035b031af51ce94516ca` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(PHI)` | `0577a424a8ab3238c600` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 killed renamable $ vs STORE_i32 killed renamable $)` | `06172451423137b7d98c` |
| 1 | 1 | `ValhallPropagateInputModifiers` (occ=1) | `line-diff(%29:gpregs = nnan nsz contra vs DISCARD_f32 %26:gpregs, 0, %)` | `13f0464e00545d3be0f5` |
| 1 | 0 | `remove_dead_code` (occ=2) | `ssa-id-shift(op_40.f16)` | `053aa2e57c8037aa844e` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MaliIC` (occ=1) | 14 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 3 | 2 |
| `DummyModulePass` (occ=1) | 3 | 0 |
| `ValhallGlobalConstProp` (occ=1) | 2 | 2 |
| `RAGreedy` (occ=1) | 2 | 2 |
| `remove_dead_code` (occ=2) | 1 | 0 |
| `ValhallFinalize` (occ=1) | 1 | 1 |
| `MaliOptimizeDiscard` (occ=1) | 1 | 0 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 47 | `LIR-late` | `remove_dead_code` (occ=2) | 1 | 0 | 3.6% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 3 | 0 | 10.7% | `█████░░░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 14 | 0 | 50.0% | `████████████████████████` |
| 78 | `NewPM` | `MaliOptimizeDiscard` (occ=1) | 1 | 0 | 3.6% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 3 | 2 | 10.7% | `█████░░░░░░░░░░░░░░░░░░░` |
| 145 | `MIR` | `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 | 3.6% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 151 | `MIR` | `ValhallGlobalConstProp` (occ=1) | 2 | 2 | 7.1% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 2 | 2 | 7.1% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 195 | `MIR` | `ValhallFinalize` (occ=1) | 1 | 1 | 3.6% | `██░░░░░░░░░░░░░░░░░░░░░░` |
