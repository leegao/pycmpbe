# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 1/100 (1.0%) | **Diffs:** 99 | **Errors:** 0 | **Elapsed:** 158.85s
**Final-Stage Exact (`all`):** 1/100 (1.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 96

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 15 | 15 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_f32)` | `d0e74f88005266d62845`, `d2ed37df78b624549dd8`, `d38d2dc2f91acf4a2ad3` |
| 15 | 15 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(MOV_i32)` | `d021cfe321515b685122`, `d114e15c6a32af13c654`, `d297e6ddcc8a1bb722b6` |
| 12 | 12 | `BranchFolderPass` (occ=1) | `operand-diff(IMPLICIT_DEF)` | `d2f6b0e3de567148bf75`, `d4834f07f807b98087dd`, `d4ff409e73047d5c3a20` |
| 5 | 5 | `ValhallSpillVectorizer` (occ=1) | `line-diff(fi#1: size=4, align=4, at lo vs fi#1: dead)` | `d3e7ef59deb977ccbd6c`, `d5acb972ed425d0a1a15`, `dbac90337112bccea125` |
| 4 | 4 | `ValhallInstructionPatcher` (occ=1) | `line-diff(PSEUDO_CALL_BLEND_IND_i32 $b vs $r52 = MOV_i32 $threadlocalp)` | `d2b3a318f5cc654dcd07`, `d78867edb6ef1a1bf31d`, `d7cb057049e3c236bef3` |
| 4 | 4 | `ValhallSpillVectorizer` (occ=1) | `operand-diff(4)` | `d7f24494f48c1e4672fd`, `d98ec91cbe451460f744`, `dd6b215ad2f18720637a` |
| 3 | 3 | `PostMachineScheduler` (occ=1) | `operand-diff(LD_PKA_i32)` | `d272acbc0b34f78373cd`, `d59ce6746a6e08360aa1`, `da01e63c13edcd6eec3e` |
| 3 | 3 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `d18fb1bcfbaa324b2d53`, `db67dc3b33a7b26113be`, `ddc4261196fb6a2c5966` |
| 3 | 3 | `ValhallSpillVectorizer` (occ=1) | `line-diff(fi#0: size=4, align=4, at lo vs fi#0: dead)` | `d125b0d0946c17e79339`, `dd1940217f1eccef1b53`, `df0bf5428ea35ca9ce18` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i64)` | `d0625ed6e74d74160a40`, `de6a8f1558a3b353b2ab` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i64 vs LD_PKA_i32)` | `d9793c43f9f3f91b989c`, `deefe18d5cb15c2d08e2` |
| 2 | 2 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r7, 0,  vs STORE_i32 renamable $r7, 0, )` | `d3b3de2cfce30e5a7eea`, `da706756bc1854f674c3` |
| 2 | 2 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(; predecessors: %bb.6, %bb.7 vs ; predecessors: %bb.7, %bb.6)` | `d83fa6fcd1ad533403c8` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d1, $d2, $q6:0x000 vs liveins: $d1, $r1, $p6, $r6,)` | `da91e6b05b31dbd8ad5d` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d2, $d5, $r3, $r19 vs liveins: $r3, $d2, $r10, $r5)` | `dd3c9bd492514a475783` |
| 1 | 1 | `BranchFolderPass` (occ=1) | `line-diff(liveins: $d31:0x000000000000 vs liveins: $r63, $hp31, $h120,)` | `d338ddafb18151e6eb6d` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i128)` | `ddb2a4a0037c271d1592` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(IADD_u32 vs LEA_ATTR_IMM)` | `d977c205ebb3d7ba7de3` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(IMUL_u32 vs LD_ATTR_IMM_CO_v4f32)` | `d03a8d734aacb72cc79e` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs LD_PKA_i32)` | `d792bf27016bc0fd2506` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(RSHIFT_AND_i32 vs LD_PKA_i32)` | `d3b66d87e23643b24c3c` |
| 1 | 1 | `PostRAMachineSinking` (occ=1) | `operand-diff(COPY)` | `d2195b26a9d5b48b5d85` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i128 renamable $q2, 0, vs STORE_i128 renamable $q2, 0,)` | `d0fb34a5c15f3160138c` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 $r2, 0, %stack.9,  vs STORE_i32 $r2, 0, %stack.9, )` | `d52c8ad5025c1e8477a1` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r0, 0,  vs STORE_i32 renamable $r0, 0, )` | `d8143fc32e3799f0af16` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r11, 0, vs STORE_i32 renamable $r11, 0,)` | `d7b05c5b0805a28195a4` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r49, 0, vs STORE_i32 renamable $r49, 0,)` | `d2557752eca9c972cf5e` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r5, 0,  vs STORE_i32 renamable $r5, 0, )` | `d7d2e24f9273a77896e2` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r6, 0,  vs STORE_i32 renamable $r6, 0, )` | `d1295a471a5f54c6fd48` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `line-diff(STORE_i32 renamable $r9, 0,  vs STORE_i32 renamable $r9, 0, )` | `d9a46f3e22bdceb5268f` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `dcd9a2202cca3e5381f4` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_DUAL_CONV_i96_i64)` | `d1a9e5ba9485c233d733` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_SINGLE_CONV_i32_i96)` | `d99fb7cce6a94aba6531` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_SINGLE_NOCONV_i96_i96)` | `d425b9ec2df4bf20a682` |
| 1 | 1 | `ValhallSpillVectorizer` (occ=1) | `operand-diff(2)` | `d8dc896d356ab0b979c3` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ValhallInstructionPatcher` (occ=1) | 50 | 50 |
| `BranchFolderPass` (occ=1) | 16 | 16 |
| `ValhallSpillVectorizer` (occ=1) | 13 | 13 |
| `PostMachineScheduler` (occ=1) | 12 | 12 |
| `ValhallPreAntiDepSched` (occ=1) | 3 | 3 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `PostRAMachineSinking` (occ=1) | 1 | 1 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `GVNPass` (occ=2) | 1 | 0 |
