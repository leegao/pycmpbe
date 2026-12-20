# Early-Exit Divergence Triage (`sweep-200`, stop-at `ValhallUnspiller`)

**Total:** 100 | **Runnable:** 100 | **Exact (`ValhallUnspiller`):** 16/100 (16.0%) | **Diffs:** 84 | **Errors:** 0 | **Elapsed:** 141.58s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 23 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Frame Objects:)` | `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339`, `d1295a471a5f54c6fd48` |
| 14 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i128)` | `d021cfe321515b685122`, `d114e15c6a32af13c654`, `d297e6ddcc8a1bb722b6` |
| 7 | `VirtRegRewriter` (occ=1) | `operand-diff(nnan)` | `d1a9e5ba9485c233d733`, `d2f6b0e3de567148bf75`, `d5e069417996ab2db916` |
| 6 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i32)` | `d4834f07f807b98087dd`, `d4ff409e73047d5c3a20`, `d5f5ba798b1c13ff4a58` |
| 4 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_XH_f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d5058f27b3bb62c5df80` |
| 3 | `VirtRegRewriter` (occ=1) | `operand-diff(CSEL_f32)` | `d0625ed6e74d74160a40`, `d1c1ab8d7e2ee8e377dc`, `d845dfb338d55d352c06` |
| 2 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Frame Objects:)` | `ddd2441fa924d0a8ad3f`, `df40b355a86137389825` |
| 2 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Frame Objects:)` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125` |
| 2 | `VirtRegRewriter` (occ=1) | `operand-diff(IADD_u32)` | `d03a8d734aacb72cc79e`, `dcf460352fb36d09f137` |
| 2 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `d425b9ec2df4bf20a682`, `d99fb7cce6a94aba6531` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `MachineCSE` (occ=2) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `da91e6b05b31dbd8ad5d` |
| 1 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i96)` | `d9ad37f4c4ea41c025bd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `VirtRegRewriter` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs renamable $h122 = COPY $h120)` | `d83fa6fcd1ad533403c8` |
| 1 | `VirtRegRewriter` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs renamable $h127 = COPY $h123)` | `dcd9a2202cca3e5381f4` |
| 1 | `VirtRegRewriter` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `d8db1eae13fd6c8e8ada` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d98e1f47fa6b987da933` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_PKA_i32)` | `d5f8a4f45a4e41c81201` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `d7cb057049e3c236bef3` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `da01e63c13edcd6eec3e` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(MOV_IMM_i32)` | `deefe18d5cb15c2d08e2` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i32_i96)` | `da937411abad2c649265` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i64_i64)` | `d9793c43f9f3f91b989c` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `RAGreedy` (occ=1) | 48 |
| `VirtRegRewriter` (occ=1) | 29 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `MachineCSE` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
| `MachineScheduler` (occ=1) | 1 |
| `FinalizeISel` (occ=1) | 1 |
