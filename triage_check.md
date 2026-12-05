# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 98/100 (98.0%) | **Diffs:** 2 | **Errors:** 0 | **Elapsed:** 205.64s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `optimize_basic_block_sequences` (occ=2) | `op-mismatch(135 vs 139)` | `df11858037b5515813ea` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=2) | 1 |
| `optimize_basic_block_sequences` (occ=2) | 1 |
