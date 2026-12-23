# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 1/100 (1.0%) | **Diffs:** 99 | **Errors:** 0 | **Elapsed:** 165.99s
**Final-Stage Exact (`all`):** 1/100 (1.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 96

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 35 | 35 | `BranchFolderPass` (occ=1) | `operand-diff(IMPLICIT_DEF)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i64)` | `d0625ed6e74d74160a40`, `d18fb1bcfbaa324b2d53`, `de6a8f1558a3b353b2ab` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `op-mismatch(IADD_u32 vs LD_PKA_i128)` | `d297e6ddcc8a1bb722b6`, `d37114312c21d28b4565`, `d37b0c0c80e966568ed9` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i64 vs LD_PKA_i32)` | `d68b9d3cba91e9dd6497`, `d9793c43f9f3f91b989c`, `deefe18d5cb15c2d08e2` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_PKA_i32)` | `d272acbc0b34f78373cd`, `d59ce6746a6e08360aa1`, `da01e63c13edcd6eec3e` |
| 3 | 3 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(CSEL_f32 vs TEX_GRADIENT_CONV_i32_i64)` | `d5058f27b3bb62c5df80`, `d9c159dcc0376cc6000d`, `db64c9f056444d4a3ba9` |
| 2 | 2 | `BranchFolderPass` (occ=1) | `cfg-block-diff` | `d1c1ab8d7e2ee8e377dc`, `db67dc3b33a7b26113be` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(IADD_u32 vs LEA_ATTR_IMM)` | `d73d17118a8b5fa5a831`, `d977c205ebb3d7ba7de3` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs LD_PKA_i64)` | `d114e15c6a32af13c654`, `d7cb057049e3c236bef3` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(TEX_GRADIENT_CONV_i32_i64 vs LD_PKA_i8)` | `dc13b28b493c15bda20c`, `dd1a6ee7334cbb5ddc74` |
| 2 | 2 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(IADD_IMM_i32)` | `dbac90337112bccea125`, `ddd2441fa924d0a8ad3f` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(; predecessors: %bb.6, %bb.7 vs ; predecessors: %bb.7, %bb.6)` | `d83fa6fcd1ad533403c8` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d1, $p6, $r1, $r6, vs liveins: $d1, $r1, $p6, $r6,)` | `da91e6b05b31dbd8ad5d` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d3, $p2, $d28, $p2 vs liveins: $d3, $p2, $d28, $t0)` | `df0559aa3eac148528c5` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r20, $r21, $r10, $ vs liveins: $r21, $hp10, $r10, )` | `d8dc896d356ab0b979c3` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r59, $d2, $r10, $r vs liveins: $r3, $d2, $r10, $r5)` | `dd3c9bd492514a475783` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r62, $q10, $q11, $ vs liveins: $hp31, $s11, $sep10)` | `df40b355a86137389825` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r62, $r63, $h120,  vs liveins: $r63, $hp31, $h120,)` | `d338ddafb18151e6eb6d` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i128)` | `ddb2a4a0037c271d1592` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i32)` | `d70ff3aba4f52982376c` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(FADD_f32 vs LD_VAR_IMM_W_XHXX_v3f32)` | `dc4477db3d07d092bcc7` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(IMUL_u32 vs LD_ATTR_IMM_CO_v4f32)` | `d03a8d734aacb72cc79e` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs LD_PKA_i32)` | `d792bf27016bc0fd2506` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i128)` | `de5a8b338fe9239a998e` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LEA_ATTR_IMM)` | `de465ca42651306d74b3` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(RSHIFT_AND_i32 vs LD_PKA_i32)` | `d3b66d87e23643b24c3c` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_PKA_i32)` | `ddc4261196fb6a2c5966` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(nnan vs MOV_i32)` | `d9e7468e97c698d450d1` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d52c8ad5025c1e8477a1` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | 1 | `ValhallPostRAOptimizeNode` (occ=1) | `op-mismatch(SWZ_HH_v2i16 vs MKVEC_XHH_v2i16)` | `dcd9a2202cca3e5381f4` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_PKA_i128 vs LD_VAR_FLAT_IMM_W_f32)` | `d38d2dc2f91acf4a2ad3` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_PKA_i128 vs TEX_SINGLE_CONV_i32_i64)` | `d845dfb338d55d352c06` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_PKA_i64 vs LD_VAR_FLAT_IMM_W_f32)` | `ddf8f19c87b32a9e0f3d` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_PKA_i96 vs TEX_SINGLE_CONV_i32_i64)` | `d2b3a318f5cc654dcd07` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs TEX_DUAL_CONV_i96_i64)` | `d78867edb6ef1a1bf31d` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_VAR_FLAT_IMM_W_v2f32)` | `d0e74f88005266d62845` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_VAR_SPECIAL_W_XH_f32 vs LD_VAR_FLAT_IMM_W_v2f32)` | `da937411abad2c649265` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(LD_VAR_SPECIAL_W_XH_f32 vs LD_VAR_FLAT_IMM_W_v3f32)` | `d5c7076b7ba7f364d1ec` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(TEX_GRADIENT_CONV_i32_i64 vs TEX_SINGLE_NOCONV_i128_i96)` | `d2ed37df78b624549dd8` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_DUAL_CONV_i96_i64)` | `d1a9e5ba9485c233d733` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_SINGLE_CONV_i32_i96)` | `d99fb7cce6a94aba6531` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_SINGLE_NOCONV_i96_i96)` | `d425b9ec2df4bf20a682` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `line-diff(STORE_i64 $d7, 0, %stack.14, vs STORE_i64 $d7, 0, %stack.15,)` | `df0bf5428ea35ca9ce18` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `line-diff(fi#2: dead vs fi#2: size=4, align=4, at lo)` | `dd6b215ad2f18720637a` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `op-mismatch(12 vs 8)` | `d98ec91cbe451460f744` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `operand-diff(4)` | `d2195b26a9d5b48b5d85` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `BranchFolderPass` (occ=1) | 44 | 44 |
| `PostMachineScheduler` (occ=1) | 29 | 29 |
| `ValhallPreAntiDepSched` (occ=1) | 15 | 15 |
| `ValhallSpillVectorizer` (occ=1) | 4 | 4 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `ValhallInstructionPatcher` (occ=1) | 2 | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `GVNPass` (occ=2) | 1 | 0 |
| `ValhallPostRAOptimizeNode` (occ=1) | 1 | 1 |
