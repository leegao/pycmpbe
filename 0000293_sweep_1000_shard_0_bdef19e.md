# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 75/100 (75.0%) | **Diffs:** 25 | **Errors:** 0 | **Elapsed:** 414.77s
**Final-Stage Exact (`all`):** 75/100 (75.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 13

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `05cbd8e8944d24f607fd`, `08bd628237e86a55e760`, `0a0f5cfad6f675c19484` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `02b77889269426a9cff5`, `038d653e365f719b1f49` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1203, labe vs br i1 %10, label %1204, labe)` | `1072394ee4828c188b32` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1227, labe vs br i1 %10, label %1226, labe)` | `053a699267dcd7b071f4` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1504, labe vs br i1 %10, label %1503, labe)` | `12a64690ad37dc87c367` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %562, label vs br i1 %10, label %560, label)` | `035b031af51ce94516ca` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %43, label %312, label vs br i1 %43, label %311, label)` | `09ff37a9f59be26490bc` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1471, label vs br i1 %9, label %1474, label)` | `0b961156ffbd1aa61515` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `013cc416afea1f6cd4a2` |
| 1 | 0 | `MaliOptimizeDiscard` (occ=1) | `op-mismatch(or vs call)` | `11778964f9d3d2164fcf` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(STORE_i32 %573:gpregs, 0, %s vs STORE_i32 %573:gpregs, 0, %s)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(fi#5: size=4, align=4, at lo vs Function Live Ins: $r59 in %)` | `067f918212a30070e63b` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `16892e9a65b9e60a4b0a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs nnan)` | `04f1c28aec393851bdbf` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `08fcf1b5ebe15ec171d9` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `053aa2e57c8037aa844e` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `082e94bf4d4249a3278f` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(PHI)` | `0577a424a8ab3238c600` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 killed renamable $ vs STORE_i32 killed renamable $)` | `06172451423137b7d98c` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `op-mismatch(IADD_XXH_u32 vs IADD_u32)` | `15f1ea3341fe65c4486e` |
| 1 | 1 | `ValhallPropagateOutputModifiers` (occ=1) | `operand-diff(nnan)` | `162b2621c885fa431aa0` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MaliIC` (occ=1) | 11 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 7 | 7 |
| `RAGreedy` (occ=1) | 3 | 3 |
| `ValhallFinalize` (occ=1) | 2 | 2 |
| `MaliOptimizeDiscard` (occ=1) | 1 | 0 |
| `ValhallPropagateOutputModifiers` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 75 | `NewPM` | `MaliIC` (occ=1) | 11 | 0 | 44.0% | `████████████████████████` |
| 78 | `NewPM` | `MaliOptimizeDiscard` (occ=1) | 1 | 0 | 4.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 7 | 7 | 28.0% | `███████████████░░░░░░░░░` |
| 144 | `MIR` | `ValhallPropagateOutputModifiers` (occ=1) | 1 | 1 | 4.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 3 | 3 | 12.0% | `███████░░░░░░░░░░░░░░░░░` |
| 195 | `MIR` | `ValhallFinalize` (occ=1) | 2 | 2 | 8.0% | `████░░░░░░░░░░░░░░░░░░░░` |
