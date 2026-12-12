# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 96/98 (98.0%) | **Diffs:** 2 | **Errors:** 2 | **Elapsed:** 380.18s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `LoopUnrollPass` (occ=1) | `line-diff(br i1 %10, label %1058, labe vs br i1 %10, label %1056, labe)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=2) | `op-mismatch(select vs and)` | `d7d2b692f1100b1f5558` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=2) | 1 |
| `LoopUnrollPass` (occ=1) | 1 |
