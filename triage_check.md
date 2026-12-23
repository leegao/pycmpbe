# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 20/100 (20.0%) | **Diffs:** 80 | **Errors:** 0 | **Elapsed:** 167.55s
**Final-Stage Exact (`all`):** 20/100 (20.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 77

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 4 | `ValhallFinalize` (occ=1) | `line-diff(ST_CVT_CO_i128 killed renama vs ST_CVT_CO_i128 killed renama)` | `d3fcab049d73374cf7b7`, `d90c47d76044d6c0a832`, `da01e63c13edcd6eec3e` |
| 4 | 4 | `ValhallFinalize` (occ=1) | `operand-diff(LD_PKA_i32)` | `d7d2e24f9273a77896e2`, `dc598756df88c4ad60fd`, `dd3c9bd492514a475783` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_PKA_i32)` | `d338ddafb18151e6eb6d`, `db67dc3b33a7b26113be`, `de6a8f1558a3b353b2ab` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `operand-diff(nnan)` | `d70ff3aba4f52982376c`, `d7f24494f48c1e4672fd`, `ddd2441fa924d0a8ad3f` |
| 3 | 3 | `ValhallFinalize` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v3f32)` | `d4ff409e73047d5c3a20`, `d73d17118a8b5fa5a831`, `ddafd9908ef8282e5b2e` |
| 3 | 3 | `ValhallFinalize` (occ=1) | `operand-diff(LD_PKA_i128)` | `d2557752eca9c972cf5e`, `d81ecf3e1786a799c4e4`, `d8db1eae13fd6c8e8ada` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(AND_HHH_v4i8 vs CSEL_f32)` | `dc13b28b493c15bda20c`, `dd1a6ee7334cbb5ddc74` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i64 vs LD_PKA_i128)` | `d425b9ec2df4bf20a682`, `de5a8b338fe9239a998e` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i128)` | `d38d2dc2f91acf4a2ad3`, `d5058f27b3bb62c5df80` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(SHADD_XXRX_u64 vs U16_TO_F32_XH)` | `d7cb057049e3c236bef3`, `ddc4261196fb6a2c5966` |
| 2 | 2 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 killed renamable $ vs STORE_i32 killed renamable $)` | `d1295a471a5f54c6fd48`, `d3e7ef59deb977ccbd6c` |
| 2 | 2 | `ValhallFinalize` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d3b3de2cfce30e5a7eea`, `d5f5ba798b1c13ff4a58` |
| 2 | 2 | `ValhallFinalize` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `d63d1e5f6d387a9aa65a`, `d98e1f47fa6b987da933` |
| 2 | 2 | `ValhallFinalize` (occ=1) | `operand-diff(MOV_i32)` | `d021cfe321515b685122`, `d9a46f3e22bdceb5268f` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d5, $p4, $d7, $p6, vs liveins: $d5, $p4, $d7, $p6,)` | `dcf460352fb36d09f137` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d5, $p4, $d7, $p6, vs successors: %bb.23(0x8000000)` | `da706756bc1854f674c3` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r19, $hp9, $h123,  vs liveins: $r19, $hp9, $h123, )` | `dbac90337112bccea125` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r21, $hp10, $r10,  vs liveins: $r21, $hp10, $r10, )` | `d8dc896d356ab0b979c3` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $r59, $p0, $p2, $d9 vs liveins: $p0, $p2, $d9, $p8,)` | `d8e271e1c6ec042afb76` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $t0, $q1, $r50, $r1 vs liveins: $t0, $q1, $r50, $r1)` | `dd1940217f1eccef1b53` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `line-diff(STORE_i32 renamable $r46, 0, vs STORE_i32 renamable $r61, 0,)` | `d5acb972ed425d0a1a15` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `line-diff(renamable $q4 = LD_ATTR_IMM_ vs STORE_i32 $r37, 0, %stack.9,)` | `d125b0d0946c17e79339` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(IADD_XXR_u64 vs IADD_u32)` | `da91e6b05b31dbd8ad5d` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_VAR_IMM_W_XHXX_v3f32)` | `d0625ed6e74d74160a40` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs RSHIFT_AND_i32)` | `d78867edb6ef1a1bf31d` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i96 vs LD_VAR_IMM_W_XHXX_v2f32)` | `da937411abad2c649265` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs LD_PKA_i32)` | `d18fb1bcfbaa324b2d53` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs LD_PKA_i8)` | `d5c7076b7ba7f364d1ec` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs MOV_IMM_i32)` | `df40b355a86137389825` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_PKA_i32)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_SPECIAL_W_f32 vs LD_PKA_i32)` | `d356355266a545d06f86` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LOAD_i32 vs nnan)` | `d52c8ad5025c1e8477a1` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LSHIFT_i32 vs nnan)` | `d7b05c5b0805a28195a4` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(MOV_i32 vs nnan)` | `d99fb7cce6a94aba6531` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(RSHIFT_AND_i32 vs LD_PKA_i128)` | `d3b66d87e23643b24c3c` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(RSHIFT_AND_i32 vs LD_PKA_i96)` | `d114e15c6a32af13c654` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d9e7468e97c698d450d1` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(nuw vs IMUL_HHH_v2u16)` | `d59ce6746a6e08360aa1` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_PKA_i96)` | `d2b3a318f5cc654dcd07` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_VAR_FLAT_IMM_W_f32)` | `ddf8f19c87b32a9e0f3d` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(TEX_GRADIENT_CONV_i32_i64)` | `d2ed37df78b624549dd8` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `ddb2a4a0037c271d1592` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(NOP 369665 vs renamable $q24 = LD_ATTR_IMM)` | `d0fb34a5c15f3160138c` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `op-mismatch(LD_VAR_SPECIAL_W_XH_f32 vs LD_VAR_SPECIAL_W_f32)` | `d0e74f88005266d62845` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(CSEL_f32)` | `d8143fc32e3799f0af16` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(LD_VAR_IMM_W_v2f32)` | `d1a9e5ba9485c233d733` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(LOAD_i32)` | `d977c205ebb3d7ba7de3` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `d9c159dcc0376cc6000d` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i32_i64)` | `db64c9f056444d4a3ba9` |
| 1 | 1 | `ValhallPostRAOptimizeNode` (occ=1) | `op-mismatch(SWZ_HH_v2i16 vs MKVEC_XHH_v2i16)` | `dcd9a2202cca3e5381f4` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `line-diff(STORE_i64 $d7, 0, %stack.14, vs STORE_i64 $d7, 0, %stack.15,)` | `df0bf5428ea35ca9ce18` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `line-diff(fi#2: dead vs fi#2: size=4, align=4, at lo)` | `dd6b215ad2f18720637a` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `op-mismatch(12 vs 8)` | `d98ec91cbe451460f744` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `operand-diff(4)` | `d2195b26a9d5b48b5d85` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `PostMachineScheduler` (occ=1) | 36 | 36 |
| `ValhallFinalize` (occ=1) | 29 | 29 |
| `BranchFolderPass` (occ=1) | 6 | 6 |
| `ValhallSpillVectorizer` (occ=1) | 4 | 4 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `GVNPass` (occ=2) | 1 | 0 |
| `ValhallPostRAOptimizeNode` (occ=1) | 1 | 1 |
