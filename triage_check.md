# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 94/98 (95.9%) | **Diffs:** 4 | **Errors:** 2 | **Elapsed:** 359.79s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %8, label %1962, label vs br i1 %8, label %1966, label)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %45, label %280, label vs br i1 %45, label %280, label)` | `d7d2e24f9273a77896e2` |
| 1 | `mali-loop-schedule` (occ=1) | `line-diff(br i1 %10, label %953, label vs br i1 %10, label %957, label)` | `df11858037b5515813ea` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIndexAllocation` (occ=1) | 1 |
| `MaliIC` (occ=1) | 1 |
| `MaliOptimizeNode` (occ=2) | 1 |
| `mali-loop-schedule` (occ=1) | 1 |
