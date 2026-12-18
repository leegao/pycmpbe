# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 6/100 (6.0%) | **Diffs:** 94 | **Errors:** 0 | **Elapsed:** 178.20s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 14 | `MachineScheduler` (occ=1) | `operand-diff(nnan)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d4834f07f807b98087dd` |
| 9 | `MachineScheduler` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d1295a471a5f54c6fd48`, `d2557752eca9c972cf5e`, `d3b3de2cfce30e5a7eea` |
| 4 | `RegisterCoalescer` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3e7ef59deb977ccbd6c`, `d4ff409e73047d5c3a20`, `d7d2e24f9273a77896e2` |
| 3 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs nnan)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966`, `ddf8f19c87b32a9e0f3d` |
| 3 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `d3fcab049d73374cf7b7`, `d8143fc32e3799f0af16`, `da019aec06f0dd062a9f` |
| 2 | `MachineScheduler` (occ=1) | `line-diff(%8:gpregs = RSHIFT_AND_i32 % vs VARYING_MODE_UPDATE implicit)` | `d114e15c6a32af13c654`, `d7cb057049e3c236bef3` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs nnan)` | `d2195b26a9d5b48b5d85`, `d98ec91cbe451460f744` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_FLAT_IMM_W_f32 vs nnan)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LEA_ATTR_IMM)` | `d37114312c21d28b4565`, `da91e6b05b31dbd8ad5d` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_PKA_i128)` | `d52c8ad5025c1e8477a1`, `d98e1f47fa6b987da933` |
| 2 | `MachineScheduler` (occ=1) | `operand-diff(LD_PKA_i128)` | `dc598756df88c4ad60fd`, `ddafd9908ef8282e5b2e` |
| 2 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(nnan)` | `d8dc896d356ab0b979c3`, `d99fb7cce6a94aba6531` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `MachineCSE` (occ=2) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs FMUL_f32)` | `d338ddafb18151e6eb6d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i128)` | `d5acb972ed425d0a1a15` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs MOV_IMM_i32)` | `d792bf27016bc0fd2506` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs nuw)` | `d425b9ec2df4bf20a682` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_u32 vs FADD_f32)` | `da937411abad2c649265` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(IADD_u32 vs MOV_IMM_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs LD_ATTR_IMM_CO_v4f32)` | `d37b0c0c80e966568ed9` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs MOV_IMM_i32)` | `d73d17118a8b5fa5a831` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs CSEL_u32)` | `d7da6b6ccece3ef064df` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs LD_PKA_i96)` | `d5f5ba798b1c13ff4a58` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `d9ad37f4c4ea41c025bd` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs nnan)` | `dc4477db3d07d092bcc7` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i64 vs MOV_IMM_i32)` | `de6a8f1558a3b353b2ab` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs S16_TO_F32_XH)` | `d78867edb6ef1a1bf31d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs nnan)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs CSEL_f32)` | `df40b355a86137389825` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i64)` | `dcd9a2202cca3e5381f4` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs nnan)` | `de5a8b338fe9239a998e` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs LD_ATTR_IMM_CO_v4f32)` | `d297e6ddcc8a1bb722b6` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs LD_PKA_i32)` | `de465ca42651306d74b3` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_ATTR_IMM_CO_v2f32)` | `d977c205ebb3d7ba7de3` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_PKA_i128)` | `d68b9d3cba91e9dd6497` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(MUX_i32 vs LD_PKA_i32)` | `dd1a6ee7334cbb5ddc74` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs TEX_GRADIENT_CONV_i32_i64)` | `d9c159dcc0376cc6000d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs LD_PKA_i96)` | `d2b3a318f5cc654dcd07` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs TEX_GRADIENT_CONV_i32_i64)` | `db64c9f056444d4a3ba9` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_NOCONV_i128_i96 vs TEX_GRADIENT_CONV_i32_i64)` | `d2ed37df78b624549dd8` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs COPY)` | `d9e7468e97c698d450d1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs CSEL_u32)` | `d7b05c5b0805a28195a4` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs IADD_u32)` | `da01e63c13edcd6eec3e` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_ATTR_IMM_CO_v3f32)` | `d125b0d0946c17e79339` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_VAR_IMM_W_XHXX_v4f32)` | `d5058f27b3bb62c5df80` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs S16_TO_F32_XH)` | `d3b66d87e23643b24c3c` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs TEX_SINGLE_CONV_i32_i64)` | `d845dfb338d55d352c06` |
| 1 | `MachineScheduler` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `dc13b28b493c15bda20c` |
| 1 | `MachineScheduler` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `d5c7076b7ba7f364d1ec` |
| 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(CSEL_f32 vs MOV_IMM_i32)` | `dbac90337112bccea125` |
| 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `d2f6b0e3de567148bf75` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(CSEL_f32)` | `d83fa6fcd1ad533403c8` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(IADD_u32)` | `d03a8d734aacb72cc79e` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MachineScheduler` (occ=1) | 77 |
| `RegisterCoalescer` (occ=1) | 10 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `VirtRegRewriter` (occ=1) | 1 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `MachineCSE` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
| `FinalizeISel` (occ=1) | 1 |
