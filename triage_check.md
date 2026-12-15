# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 85/100 (85.0%) | **Diffs:** 15 | **Errors:** 0 | **Elapsed:** 123.73s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=1) | `line-diff(74: ; preds = %64, %88, %103 vs 74: ; preds = %64, %93, %108)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `dd6b215ad2f18720637a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FNEG_f32)` | `d3b3de2cfce30e5a7eea` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_VAR_IMM_W_v3f32)` | `dbac90337112bccea125` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i128_i64)` | `d8dc896d356ab0b979c3` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 13 |
| `GVNPass` (occ=1) | 1 |
| `DummyModulePass` (occ=1) | 1 |
