# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 76/100 (76.0%) | **Diffs:** 24 | **Errors:** 0 | **Elapsed:** 170.36s
**Final-Stage Exact (`all`):** 76/100 (76.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 21

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `operand-diff(nnan)` | `d7f24494f48c1e4672fd`, `dcd9a2202cca3e5381f4`, `ddd2441fa924d0a8ad3f` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(nuw vs IMUL_XHX_u32)` | `d1c1ab8d7e2ee8e377dc`, `d78867edb6ef1a1bf31d` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d5, $p4, $d7, $p6, vs liveins: $d5, $p4, $d7, $p6,)` | `dcf460352fb36d09f137` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r19, $hp9, $h123,  vs liveins: $r19, $hp9, $h123, )` | `dbac90337112bccea125` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r21, $hp10, $r10,  vs liveins: $r21, $hp10, $r10, )` | `d8dc896d356ab0b979c3` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r59, $p0, $p2, $d9 vs liveins: $p0, $p2, $d9, $p8,)` | `d8e271e1c6ec042afb76` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $t0, $q1, $r50, $r1 vs liveins: $t0, $q1, $r50, $r1)` | `dd1940217f1eccef1b53` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `line-diff(renamable $r7 = FCMP_OR_f32  vs PSEUDO_STORE_i160 renamable )` | `df40b355a86137389825` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(CUBE_TSEL vs CUBE_SSEL)` | `d114e15c6a32af13c654` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i96 vs CUBE_SSEL)` | `d0e74f88005266d62845` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LOAD_i32 vs nnan)` | `d52c8ad5025c1e8477a1` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(nnan vs CUBE_SSEL)` | `d7cb057049e3c236bef3` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_PKA_i32)` | `d338ddafb18151e6eb6d` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(LOAD_i32)` | `d98ec91cbe451460f744` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(MOV_i32)` | `d2195b26a9d5b48b5d85` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `ddb2a4a0037c271d1592` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff($r54 = LD_PKA_i32 $ur31, 0,  vs NOP 87041)` | `db67dc3b33a7b26113be` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `PostMachineScheduler` (occ=1) | 14 | 14 |
| `BranchFolderPass` (occ=1) | 5 | 5 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `GVNPass` (occ=2) | 1 | 0 |
| `ValhallFinalize` (occ=1) | 1 | 1 |
