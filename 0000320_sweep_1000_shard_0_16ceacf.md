# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 81/100 (81.0%) | **Diffs:** 19 | **Errors:** 0 | **Elapsed:** 353.41s
**Final-Stage Exact (`all`):** 82/100 (82.0%) | **Benign Pre-Final Shifts:** 1 | **Final-Stage Diffs:** 16

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `08fcf1b5ebe15ec171d9`, `1072394ee4828c188b32` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `02b77889269426a9cff5`, `038d653e365f719b1f49` |
| 2 | 2 | `ValhallPropagateOutputModifiers` (occ=1) | `operand-diff(nnan)` | `11778964f9d3d2164fcf`, `162b2621c885fa431aa0` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %87, label %1900, labe vs br i1 %87, label %1899, labe)` | `0756c13072c5c6a9b7bb` |
| 1 | 0 | `MaliIC` (occ=2) | `ssa-id-shift(phi)` | `0b961156ffbd1aa61515` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(STORE_i32 %573:gpregs, 0, %s vs STORE_i32 %573:gpregs, 0, %s)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(fi#5: size=4, align=4, at lo vs Function Live Ins: $r59 in %)` | `067f918212a30070e63b` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `16892e9a65b9e60a4b0a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(CSEL_v2u16 vs CSEL_u32)` | `09ff37a9f59be26490bc` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs nnan)` | `04f1c28aec393851bdbf` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `053aa2e57c8037aa844e` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `082e94bf4d4249a3278f` |
| 1 | 0 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(CSEL_v2u16)` | `035b031af51ce94516ca` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(PHI)` | `0577a424a8ab3238c600` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 killed renamable $ vs STORE_i32 killed renamable $)` | `06172451423137b7d98c` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `op-mismatch(IADD_XXH_u32 vs IADD_u32)` | `15f1ea3341fe65c4486e` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 10 | 9 |
| `RAGreedy` (occ=1) | 3 | 3 |
| `ValhallFinalize` (occ=1) | 2 | 2 |
| `ValhallPropagateOutputModifiers` (occ=1) | 2 | 2 |
| `MaliIC` (occ=1) | 1 | 0 |
| `MaliIC` (occ=2) | 1 | 0 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 75 | `NewPM` | `MaliIC` (occ=1) | 1 | 0 | 5.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 1 | 0 | 5.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 10 | 9 | 52.6% | `████████████████████████` |
| 144 | `MIR` | `ValhallPropagateOutputModifiers` (occ=1) | 2 | 2 | 10.5% | `█████░░░░░░░░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 3 | 3 | 15.8% | `███████░░░░░░░░░░░░░░░░░` |
| 195 | `MIR` | `ValhallFinalize` (occ=1) | 2 | 2 | 10.5% | `█████░░░░░░░░░░░░░░░░░░░` |
