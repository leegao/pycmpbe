# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 13/100 (13.0%) | **Diffs:** 87 | **Errors:** 0 | **Elapsed:** 177.92s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 16 | `MachineScheduler` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `d1295a471a5f54c6fd48`, `d2557752eca9c972cf5e`, `d3b3de2cfce30e5a7eea` |
| 5 | `RAGreedy` (occ=1) | `line-diff(Frame Objects: vs Function Live Ins: $r59 in %)` | `d021cfe321515b685122`, `d3fcab049d73374cf7b7`, `d5f5ba798b1c13ff4a58` |
| 5 | `RAGreedy` (occ=1) | `op-mismatch(12 vs 4)` | `d5ded472ef9ec78262d9`, `d7b05c5b0805a28195a4`, `da706756bc1854f674c3` |
| 5 | `VirtRegRewriter` (occ=1) | `operand-diff(CSEL_f32)` | `d1c1ab8d7e2ee8e377dc`, `d2ed37df78b624549dd8`, `d5058f27b3bb62c5df80` |
| 4 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i128)` | `d114e15c6a32af13c654`, `d2b3a318f5cc654dcd07`, `d338ddafb18151e6eb6d` |
| 3 | `MachineScheduler` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs COPY)` | `d125b0d0946c17e79339`, `d4834f07f807b98087dd`, `d81ecf3e1786a799c4e4` |
| 3 | `VirtRegRewriter` (occ=1) | `operand-diff(IADD_u32)` | `d03a8d734aacb72cc79e`, `d2f6b0e3de567148bf75`, `dcf460352fb36d09f137` |
| 3 | `VirtRegRewriter` (occ=1) | `operand-diff(nnan)` | `d18fb1bcfbaa324b2d53`, `ddf8f19c87b32a9e0f3d`, `de6a8f1558a3b353b2ab` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs LD_ATTR_IMM_CO_v4f32)` | `d37114312c21d28b4565`, `d68b9d3cba91e9dd6497` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs LD_ATTR_IMM_CO_v4f32)` | `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9` |
| 2 | `MachineScheduler` (occ=1) | `operand-diff(COPY)` | `d2195b26a9d5b48b5d85`, `ddafd9908ef8282e5b2e` |
| 2 | `MachineScheduler` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `d5acb972ed425d0a1a15`, `d7da6b6ccece3ef064df` |
| 2 | `RAGreedy` (occ=1) | `op-mismatch(4 vs 12)` | `d8143fc32e3799f0af16`, `d8dc896d356ab0b979c3` |
| 2 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i32)` | `d63d1e5f6d387a9aa65a`, `d8e271e1c6ec042afb76` |
| 2 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `d7cb057049e3c236bef3`, `dc13b28b493c15bda20c` |
| 2 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_XH_f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3` |
| 2 | `VirtRegRewriter` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `d5e069417996ab2db916`, `dd3c9bd492514a475783` |
| 2 | `VirtRegRewriter` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i96_i96)` | `d9c159dcc0376cc6000d`, `db64c9f056444d4a3ba9` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `MachineCSE` (occ=2) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(FMA_f32 vs FCMP_f32)` | `d0fb34a5c15f3160138c` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_f32 vs nnan)` | `d52c8ad5025c1e8477a1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v2f32 vs nnan)` | `d977c205ebb3d7ba7de3` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs MOV_IMM_i32)` | `d73d17118a8b5fa5a831` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `da91e6b05b31dbd8ad5d` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs LD_PKA_i32)` | `de465ca42651306d74b3` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_PKA_i128)` | `da01e63c13edcd6eec3e` |
| 1 | `MachineScheduler` (occ=1) | `operand-diff(nnan)` | `d9793c43f9f3f91b989c` |
| 1 | `RAGreedy` (occ=1) | `line-diff(Frame Objects: vs Function Live Ins: $h123 in )` | `d83fa6fcd1ad533403c8` |
| 1 | `RAGreedy` (occ=1) | `op-mismatch(12 vs 20)` | `df40b355a86137389825` |
| 1 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i96)` | `d9ad37f4c4ea41c025bd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `VirtRegRewriter` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs renamable $h127 = COPY $h123)` | `dcd9a2202cca3e5381f4` |
| 1 | `VirtRegRewriter` (occ=1) | `line-diff(liveins: $h120, $h123, $p1:0 vs liveins: $p1:0x0000000000000)` | `ddc4261196fb6a2c5966` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `da019aec06f0dd062a9f` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `d425b9ec2df4bf20a682` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LOAD_i32)` | `d3b66d87e23643b24c3c` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(S16_TO_F32_XH)` | `d78867edb6ef1a1bf31d` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MachineScheduler` (occ=1) | 35 |
| `VirtRegRewriter` (occ=1) | 25 |
| `RAGreedy` (occ=1) | 21 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `MachineCSE` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
| `FinalizeISel` (occ=1) | 1 |
