# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 79/100 (79.0%) | **Diffs:** 21 | **Errors:** 0 | **Elapsed:** 241.64s
**Final-Stage Exact (`all`):** 80/100 (80.0%) | **Benign Pre-Final Shifts:** 1 | **Final-Stage Diffs:** 6

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 2 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `02d5c4950ea6fd5dfb3b`, `0393a23856836a3854dd` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1235, labe vs br i1 %10, label %1229, labe)` | `053aa2e57c8037aa844e` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1412, labe vs br i1 %10, label %1424, labe)` | `04f1c28aec393851bdbf` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %12, label %513, label vs br i1 %12, label %514, label)` | `038d653e365f719b1f49` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %12, label %524, label vs br i1 %12, label %525, label)` | `02b77889269426a9cff5` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1479, label vs br i1 %9, label %1474, label)` | `0b961156ffbd1aa61515` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(and vs bitcast)` | `162b2621c885fa431aa0` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(and vs xor)` | `08fcf1b5ebe15ec171d9` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `013cc416afea1f6cd4a2` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(fcmp)` | `082e94bf4d4249a3278f` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(select)` | `067f918212a30070e63b` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(shl)` | `15f1ea3341fe65c4486e` |
| 1 | 0 | `MaliOptimizeDiscard` (occ=1) | `op-mismatch(or vs call)` | `11778964f9d3d2164fcf` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(STORE_i32 %573:gpregs, 0, %s vs STORE_i32 %573:gpregs, 0, %s)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `16892e9a65b9e60a4b0a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(CSEL_v2u16 vs CSEL_u32)` | `09ff37a9f59be26490bc` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `1072394ee4828c188b32` |
| 1 | 0 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(CSEL_v2u16)` | `035b031af51ce94516ca` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(PHI)` | `0577a424a8ab3238c600` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 killed renamable $ vs STORE_i32 killed renamable $)` | `06172451423137b7d98c` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MaliIC` (occ=1) | 13 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 4 | 3 |
| `RAGreedy` (occ=1) | 2 | 2 |
| `ValhallFinalize` (occ=1) | 1 | 1 |
| `MaliOptimizeDiscard` (occ=1) | 1 | 0 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 75 | `NewPM` | `MaliIC` (occ=1) | 13 | 0 | 61.9% | `████████████████████████` |
| 114 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 4 | 3 | 19.0% | `███████░░░░░░░░░░░░░░░░░` |
| 161 | `MIR` | `RAGreedy` (occ=1) | 2 | 2 | 9.5% | `████░░░░░░░░░░░░░░░░░░░░` |
| 189 | `MIR` | `ValhallFinalize` (occ=1) | 1 | 1 | 4.8% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| ? | `unknown` | `MaliOptimizeDiscard` (occ=1) | 1 | 0 | 4.8% | `██░░░░░░░░░░░░░░░░░░░░░░` |
