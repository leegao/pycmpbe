# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 190.58s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 65 | `PHIElimination` (occ=1) | `ssa-id-shift(COPY)` | `d021cfe321515b685122`, `d0625ed6e74d74160a40`, `d0fb34a5c15f3160138c` |
| 9 | `TwoAddressInstructionPass` (occ=1) | `op-mismatch(ATEST_XXHX vs COPY)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d425b9ec2df4bf20a682` |
| 7 | `RegisterCoalescer` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d03a8d734aacb72cc79e`, `d114e15c6a32af13c654`, `d37114312c21d28b4565` |
| 4 | `MachineScheduler` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %1:gp16loregs = COPY $h120)` | `d1a9e5ba9485c233d733`, `d356355266a545d06f86`, `d845dfb338d55d352c06` |
| 3 | `RegisterCoalescer` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v3f32)` | `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831` |
| 2 | `RegisterCoalescer` (occ=1) | `operand-diff(nnan)` | `d99fb7cce6a94aba6531`, `dc4477db3d07d092bcc7` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(65: ; preds = %56, %85, %93 vs 65: ; preds = %56, %86, %94)` | `d59ce6746a6e08360aa1` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `RegisterCoalescer` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v2f32)` | `d9793c43f9f3f91b989c` |
| 1 | `RegisterCoalescer` (occ=1) | `operand-diff(LD_PKA_i32)` | `d272acbc0b34f78373cd` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(CSEL_f32)` | `d2b3a318f5cc654dcd07` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(LD_ATTR_IMM_CO_v4f32)` | `d52c8ad5025c1e8477a1` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `PHIElimination` (occ=1) | 65 |
| `RegisterCoalescer` (occ=1) | 16 |
| `TwoAddressInstructionPass` (occ=1) | 9 |
| `MachineScheduler` (occ=1) | 4 |
| `IndVarSimplifyPass` (occ=1) | 3 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `GVNPass` (occ=2) | 1 |
| `FinalizeISel` (occ=1) | 1 |
