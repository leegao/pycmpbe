# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 82/98 (83.7%) | **Diffs:** 16 | **Errors:** 2 | **Elapsed:** 170.50s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 11 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d5acb972ed425d0a1a15`, `d68b9d3cba91e9dd6497`, `d7cb057049e3c236bef3` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %17, label %3073, labe vs br i1 %17, label %3056, labe)` | `d7d2b692f1100b1f5558` |
| 1 | `DummyModulePass` (occ=1) | `op-mismatch(call vs extractelement)` | `d5c7076b7ba7f364d1ec` |
| 1 | `DummyModulePass` (occ=1) | `op-mismatch(uitofp vs fmul)` | `d78867edb6ef1a1bf31d` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `d3b66d87e23643b24c3c` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `DummyModulePass` (occ=1) | 15 |
| `simplify_nodes` (occ=2) | 1 |
