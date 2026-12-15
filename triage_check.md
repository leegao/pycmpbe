# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 94/100 (94.0%) | **Diffs:** 6 | **Errors:** 0 | **Elapsed:** 155.49s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallTexCombine` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d59ce6746a6e08360aa1` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 4 |
| `ValhallTexCombine` (occ=1) | 1 |
| `DummyModulePass` (occ=1) | 1 |
