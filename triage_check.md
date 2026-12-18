# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 8/100 (8.0%) | **Diffs:** 92 | **Errors:** 0 | **Elapsed:** 145.80s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 11 | `MachineScheduler` (occ=1) | `operand-diff(nnan)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d2557752eca9c972cf5e` |
| 11 | `RegisterCoalescer` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d2195b26a9d5b48b5d85`, `d2f6b0e3de567148bf75`, `d3e7ef59deb977ccbd6c` |
| 7 | `RegisterCoalescer` (occ=1) | `operand-diff(nnan)` | `d37114312c21d28b4565`, `d37b0c0c80e966568ed9`, `d52c8ad5025c1e8477a1` |
| 5 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `d3fcab049d73374cf7b7`, `d7f24494f48c1e4672fd`, `d8143fc32e3799f0af16` |
| 4 | `RegisterCoalescer` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d5acb972ed425d0a1a15`, `d8db1eae13fd6c8e8ada`, `da706756bc1854f674c3` |
| 4 | `RegisterCoalescer` (occ=1) | `operand-diff(COPY)` | `d18fb1bcfbaa324b2d53`, `d1c1ab8d7e2ee8e377dc`, `ddc4261196fb6a2c5966` |
| 3 | `RegisterCoalescer` (occ=1) | `op-mismatch(COPY vs TEX_GRADIENT_CONV_i32_i64)` | `d2ed37df78b624549dd8`, `d5058f27b3bb62c5df80`, `d9c159dcc0376cc6000d` |
| 3 | `RegisterCoalescer` (occ=1) | `op-mismatch(LD_PKA_i32 vs MOV_IMM_i32)` | `d5e069417996ab2db916`, `d5f8a4f45a4e41c81201`, `d90c47d76044d6c0a832` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs S16_TO_F32_XH)` | `d114e15c6a32af13c654`, `d7cb057049e3c236bef3` |
| 2 | `RegisterCoalescer` (occ=1) | `op-mismatch(CSEL_f32 vs MOV_IMM_i32)` | `dbac90337112bccea125`, `ddd2441fa924d0a8ad3f` |
| 2 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(CSEL_f32)` | `d338ddafb18151e6eb6d`, `d83fa6fcd1ad533403c8` |
| 2 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(nnan)` | `d8dc896d356ab0b979c3`, `d99fb7cce6a94aba6531` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `MachineCSE` (occ=2) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `MachineScheduler` (occ=1) | `line-diff(%1:gpregs = COPY $r59 vs VARYING_MODE_UPDATE implicit)` | `d78867edb6ef1a1bf31d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs nnan)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs nuw)` | `d425b9ec2df4bf20a682` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(FMUL_f32 vs CSEL_f32)` | `d1a9e5ba9485c233d733` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(IADD_u32 vs IMUL_u32)` | `d03a8d734aacb72cc79e` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs LD_PKA_i96)` | `d5f5ba798b1c13ff4a58` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `d9ad37f4c4ea41c025bd` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs TEX_GRADIENT_CONV_i32_i64)` | `da937411abad2c649265` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs CSEL_f32)` | `de6a8f1558a3b353b2ab` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs CSEL_f32)` | `d0e74f88005266d62845` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i128)` | `ddb2a4a0037c271d1592` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i64)` | `dcd9a2202cca3e5381f4` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_VAR_IMM_W_XHXX_v3f32)` | `dc13b28b493c15bda20c` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs nnan)` | `de5a8b338fe9239a998e` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_PKA_i96)` | `d1295a471a5f54c6fd48` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LEA_ATTR_IMM)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(MUX_i32 vs LD_PKA_i32)` | `dd1a6ee7334cbb5ddc74` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs LD_PKA_i128)` | `d845dfb338d55d352c06` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs LD_PKA_i96)` | `d2b3a318f5cc654dcd07` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs TEX_GRADIENT_CONV_i32_i64)` | `db64c9f056444d4a3ba9` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs CSEL_u32)` | `d7b05c5b0805a28195a4` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs IADD_u32)` | `da01e63c13edcd6eec3e` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_PKA_i128)` | `d98e1f47fa6b987da933` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs S16_TO_F32_XH)` | `d3b66d87e23643b24c3c` |
| 1 | `MachineScheduler` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d7da6b6ccece3ef064df` |
| 1 | `MachineScheduler` (occ=1) | `ssa-id-shift(nnan)` | `d125b0d0946c17e79339` |
| 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(LD_PKA_i128 vs MOV_IMM_i32)` | `d3b3de2cfce30e5a7eea` |
| 1 | `RegisterCoalescer` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v3f32)` | `d297e6ddcc8a1bb722b6` |
| 1 | `RegisterCoalescer` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `de465ca42651306d74b3` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d81ecf3e1786a799c4e4` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MachineScheduler` (occ=1) | 44 |
| `RegisterCoalescer` (occ=1) | 42 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `MachineCSE` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
| `FinalizeISel` (occ=1) | 1 |
