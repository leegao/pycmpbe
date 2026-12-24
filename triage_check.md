# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 85/100 (85.0%) | **Diffs:** 15 | **Errors:** 0 | **Elapsed:** 172.38s
**Final-Stage Exact (`all`):** 85/100 (85.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 12

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d5, $p4, $d7, $p6, vs liveins: $d5, $p4, $d7, $p6,)` | `dcf460352fb36d09f137` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r19, $hp9, $h123,  vs liveins: $r19, $hp9, $h123, )` | `dbac90337112bccea125` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r21, $hp10, $r10,  vs liveins: $r21, $hp10, $r10, )` | `d8dc896d356ab0b979c3` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r59, $p0, $p2, $d9 vs liveins: $p0, $p2, $d9, $p8,)` | `d8e271e1c6ec042afb76` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $t0, $q1, $r50, $r1 vs liveins: $t0, $q1, $r50, $r1)` | `dd1940217f1eccef1b53` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LOAD_i32 vs nnan)` | `d52c8ad5025c1e8477a1` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(LOAD_i32)` | `d98ec91cbe451460f744` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(MOV_i32)` | `d2195b26a9d5b48b5d85` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `ddb2a4a0037c271d1592` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 renamable $r2, 0,  vs STORE_i32 renamable $r2, 0, )` | `d7f24494f48c1e4672fd` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(LOAD_i32)` | `df40b355a86137389825` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `BranchFolderPass` (occ=1) | 5 | 5 |
| `PostMachineScheduler` (occ=1) | 4 | 4 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `ValhallFinalize` (occ=1) | 2 | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `GVNPass` (occ=2) | 1 | 0 |
