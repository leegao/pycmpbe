# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 88/100 (88.0%) | **Diffs:** 12 | **Errors:** 0 | **Elapsed:** 160.85s
**Final-Stage Exact (`all`):** 88/100 (88.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 9

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 6 | 6 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d0e74f88005266d62845`, `d2195b26a9d5b48b5d85`, `d38d2dc2f91acf4a2ad3` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `d1a9e5ba9485c233d733`, `d99fb7cce6a94aba6531` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 9 | 9 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `GVNPass` (occ=2) | 1 | 0 |
