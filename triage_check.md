# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 3/100 (3.0%) | **Diffs:** 97 | **Errors:** 0 | **Elapsed:** 192.58s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 52 | `RegisterCoalescer` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d021cfe321515b685122`, `d0625ed6e74d74160a40`, `d0fb34a5c15f3160138c` |
| 4 | `RegisterCoalescer` (occ=1) | `operand-diff(COPY)` | `d18fb1bcfbaa324b2d53`, `d1c1ab8d7e2ee8e377dc`, `ddc4261196fb6a2c5966` |
| 4 | `RegisterCoalescer` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v3f32)` | `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831` |
| 4 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(LD_VAR_IMM_W_XHXX_v2f32)` | `db64c9f056444d4a3ba9`, `dc13b28b493c15bda20c`, `dd1a6ee7334cbb5ddc74` |
| 4 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d37114312c21d28b4565`, `d68b9d3cba91e9dd6497`, `dbac90337112bccea125` |
| 3 | `RegisterCoalescer` (occ=1) | `operand-diff(nnan)` | `d338ddafb18151e6eb6d`, `d52c8ad5025c1e8477a1`, `d5c7076b7ba7f364d1ec` |
| 2 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs S16_TO_F32_XH)` | `d114e15c6a32af13c654`, `d7cb057049e3c236bef3` |
| 2 | `MachineScheduler` (occ=1) | `operand-diff(nnan)` | `d38d2dc2f91acf4a2ad3`, `d845dfb338d55d352c06` |
| 2 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(LD_ATTR_IMM_CO_v2f32)` | `d977c205ebb3d7ba7de3`, `d9793c43f9f3f91b989c` |
| 1 | `FinalizeISel` (occ=1) | `line-diff(ATOM_i32 %59:gpregs, 0, kill vs ATOM_i32 %59:gpregs, 0, %444)` | `db67dc3b33a7b26113be` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `LICMPass` (occ=2) | `op-mismatch(call vs add)` | `d59ce6746a6e08360aa1` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(IADD_u32 vs IMUL_u32)` | `d03a8d734aacb72cc79e` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs TEX_GRADIENT_CONV_i32_i64)` | `da937411abad2c649265` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs CSEL_f32)` | `dc4477db3d07d092bcc7` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs CSEL_f32)` | `d0e74f88005266d62845` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i128)` | `ddb2a4a0037c271d1592` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs LD_PKA_i96)` | `d2b3a318f5cc654dcd07` |
| 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs FMUL_f32)` | `d1a9e5ba9485c233d733` |
| 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(COPY vs TEX_GRADIENT_CONV_i32_i64)` | `d5058f27b3bb62c5df80` |
| 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(COPY vs TEX_SINGLE_NOCONV_i96_i96)` | `d425b9ec2df4bf20a682` |
| 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_f32)` | `d8dc896d356ab0b979c3` |
| 1 | `RegisterCoalescer` (occ=1) | `operand-diff(FCMP_f32)` | `d3b66d87e23643b24c3c` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i128_i64)` | `d78867edb6ef1a1bf31d` |
| 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(nnan)` | `d99fb7cce6a94aba6531` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `VirtRegRewriter` (occ=1) | `operand-diff(MOV_IMM_i32)` | `deefe18d5cb15c2d08e2` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `RegisterCoalescer` (occ=1) | 79 |
| `MachineScheduler` (occ=1) | 11 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `LICMPass` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
| `FinalizeISel` (occ=1) | 1 |
| `VirtRegRewriter` (occ=1) | 1 |
