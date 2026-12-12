# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 89/98 (90.8%) | **Diffs:** 9 | **Errors:** 2 | **Elapsed:** 373.93s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `LoopUnrollPass` (occ=1) | `line-diff(br i1 %10, label %1058, labe vs br i1 %10, label %1056, labe)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %814, label vs br i1 %10, label %815, label)` | `d8143fc32e3799f0af16` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %109, label %1161, lab vs br i1 %109, label %1162, lab)` | `df40b355a86137389825` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %17, label %979, label vs br i1 %17, label %973, label)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %47, label %1003, labe vs br i1 %47, label %1004, labe)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs call)` | `d7da6b6ccece3ef064df` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `d125b0d0946c17e79339` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fcmp vs bitcast)` | `d2195b26a9d5b48b5d85` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(and)` | `d0fb34a5c15f3160138c` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 8 |
| `LoopUnrollPass` (occ=1) | 1 |
