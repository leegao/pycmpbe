# Early-Exit Divergence Triage (`sweep-200`, stop-at `ValhallUnspiller`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`ValhallUnspiller`):** 88/100 (88.0%) | **Diffs:** 12 | **Errors:** 0 | **Elapsed:** 149.38s
**Final-Stage Exact (`ValhallUnspiller`):** 96/100 (96.0%) | **Benign Pre-Final Shifts:** 8 | **Final-Stage Diffs:** 1

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 0 | `RAGreedy` (occ=1) | `ssa-id-shift(LOAD_i32)` | `d2195b26a9d5b48b5d85`, `d2557752eca9c972cf5e`, `dd1940217f1eccef1b53` |
| 2 | 0 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i64)` | `d7f24494f48c1e4672fd`, `dd6b215ad2f18720637a` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 0 | `MachineCSE` (occ=2) | `ssa-id-shift(nnan)` | `d59ce6746a6e08360aa1` |
| 1 | 0 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i32)` | `d1295a471a5f54c6fd48` |
| 1 | 0 | `RAGreedy` (occ=1) | `ssa-id-shift(LOAD_HXX_i16)` | `d8dc896d356ab0b979c3` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `RAGreedy` (occ=1) | 7 | 0 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `MachineCSE` (occ=2) | 1 | 0 |
| `GVNPass` (occ=2) | 1 | 0 |
