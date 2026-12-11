# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 93/98 (94.9%) | **Diffs:** 5 | **Errors:** 2 | **Elapsed:** 382.80s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %927, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %8, label %1975, label vs br i1 %8, label %1966, label)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliOptimizeNode` (occ=2) | `line-diff(br i1 %45, label %280, label vs br i1 %45, label %280, label)` | `d7d2e24f9273a77896e2` |
| 1 | `mali-loop-schedule` (occ=1) | `line-diff(br i1 %10, label %953, label vs br i1 %10, label %957, label)` | `df11858037b5515813ea` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 2 |
| `MaliIndexAllocation` (occ=1) | 1 |
| `MaliOptimizeNode` (occ=2) | 1 |
| `mali-loop-schedule` (occ=1) | 1 |
