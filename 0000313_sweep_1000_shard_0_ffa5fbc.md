# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 78/100 (78.0%) | **Diffs:** 22 | **Errors:** 0 | **Elapsed:** 220.72s
**Final-Stage Exact (`all`):** 79/100 (79.0%) | **Benign Pre-Final Shifts:** 1 | **Final-Stage Diffs:** 13

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `08fcf1b5ebe15ec171d9`, `1072394ee4828c188b32` |
| 2 | 2 | `ValhallPropagateOutputModifiers` (occ=1) | `operand-diff(nnan)` | `11778964f9d3d2164fcf`, `162b2621c885fa431aa0` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %74, label %1868, labe vs %81 = call i16 @llvm.bifrost)` | `0a0f5cfad6f675c19484` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %77, label %1854, labe vs %84 = call i16 @llvm.bifrost)` | `13972d4e27e8318cb9ed` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `14cb613f60f5879154b0` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %87, label %1900, labe vs br i1 %87, label %1899, labe)` | `0756c13072c5c6a9b7bb` |
| 1 | 0 | `MaliIC` (occ=2) | `line-diff(br i1 %43, label %308, label vs br i1 %43, label %309, label)` | `09ff37a9f59be26490bc` |
| 1 | 0 | `MaliIC` (occ=2) | `ssa-id-shift(phi)` | `0b961156ffbd1aa61515` |
| 1 | 0 | `MaliTripcountTracking` (occ=1) | `line-diff(br i1 %12, label %547, label vs br i1 %12, label %515, label)` | `038d653e365f719b1f49` |
| 1 | 0 | `MaliTripcountTracking` (occ=1) | `line-diff(br i1 %12, label %558, label vs br i1 %12, label %526, label)` | `02b77889269426a9cff5` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(STORE_i32 %573:gpregs, 0, %s vs STORE_i32 %573:gpregs, 0, %s)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(fi#5: size=4, align=4, at lo vs Function Live Ins: $r59 in %)` | `067f918212a30070e63b` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `16892e9a65b9e60a4b0a` |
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
| `ValhallDAGToDAGISel` (occ=1) | 7 | 6 |
| `RAGreedy` (occ=1) | 3 | 3 |
| `MaliFindBestBlockFragment` (occ=1) | 3 | 0 |
| `MaliTripcountTracking` (occ=1) | 2 | 0 |
| `ValhallFinalize` (occ=1) | 2 | 2 |
| `MaliIC` (occ=2) | 2 | 0 |
| `ValhallPropagateOutputModifiers` (occ=1) | 2 | 2 |
| `MaliIC` (occ=1) | 1 | 0 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 75 | `NewPM` | `MaliIC` (occ=1) | 1 | 0 | 4.5% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 85 | `NewPM` | `MaliTripcountTracking` (occ=1) | 2 | 0 | 9.1% | `███████░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 2 | 0 | 9.1% | `███████░░░░░░░░░░░░░░░░░` |
| 101 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 3 | 0 | 13.6% | `██████████░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 7 | 6 | 31.8% | `████████████████████████` |
| 144 | `MIR` | `ValhallPropagateOutputModifiers` (occ=1) | 2 | 2 | 9.1% | `███████░░░░░░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 3 | 3 | 13.6% | `██████████░░░░░░░░░░░░░░` |
| 195 | `MIR` | `ValhallFinalize` (occ=1) | 2 | 2 | 9.1% | `███████░░░░░░░░░░░░░░░░░` |
