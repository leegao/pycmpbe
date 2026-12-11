# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 98 | **LIR Exact:** 90/98 (91.8%) | **Diffs:** 8 | **Errors:** 2 | **Elapsed:** 366.03s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %929, label vs br i1 %10, label %926, label)` | `d7b05c5b0805a28195a4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %942, label vs br i1 %10, label %954, label)` | `df11858037b5515813ea` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %979, label vs br i1 %10, label %980, label)` | `d7d2e24f9273a77896e2` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %8, label %1983, label vs br i1 %8, label %1966, label)` | `d7d2b692f1100b1f5558` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(fadd vs fsub)` | `d3b3de2cfce30e5a7eea` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `da706756bc1854f674c3` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(extractelement)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MaliIndexAllocation` (occ=1) | `operand-diff(call)` | `d2195b26a9d5b48b5d85` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliIC` (occ=1) | 7 |
| `MaliIndexAllocation` (occ=1) | 1 |
