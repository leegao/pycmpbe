# Early-Exit Divergence Triage (`sweep-200`, stop-at `ValhallUnspiller`)

**Total:** 100 | **Runnable:** 100 | **Exact (`ValhallUnspiller`):** 37/100 (37.0%) | **Diffs:** 63 | **Errors:** 0 | **Elapsed:** 151.51s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 23 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Frame Objects:)` | `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339`, `d1295a471a5f54c6fd48` |
| 14 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i128)` | `d021cfe321515b685122`, `d114e15c6a32af13c654`, `d297e6ddcc8a1bb722b6` |
| 6 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i32)` | `d4834f07f807b98087dd`, `d4ff409e73047d5c3a20`, `d5f5ba798b1c13ff4a58` |
| 3 | `VirtRegRewriter` (occ=1) | `operand-diff(nnan)` | `d5e069417996ab2db916`, `da019aec06f0dd062a9f`, `dd3c9bd492514a475783` |
| 2 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Frame Objects:)` | `ddd2441fa924d0a8ad3f`, `df40b355a86137389825` |
| 2 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Frame Objects:)` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `MachineCSE` (occ=2) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `da91e6b05b31dbd8ad5d` |
| 1 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i96)` | `d9ad37f4c4ea41c025bd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `VirtRegRewriter` (occ=1) | `line-diff(renamable $h114 = COPY $h120 vs VARYING_MODE_UPDATE implicit)` | `de6a8f1558a3b353b2ab` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d2f6b0e3de567148bf75` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_PKA_i32)` | `d5f8a4f45a4e41c81201` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_PKA_i64)` | `d83fa6fcd1ad533403c8` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d98e1f47fa6b987da933` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `RAGreedy` (occ=1) | 48 |
| `VirtRegRewriter` (occ=1) | 8 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `MachineCSE` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
| `MachineScheduler` (occ=1) | 1 |
| `FinalizeISel` (occ=1) | 1 |
