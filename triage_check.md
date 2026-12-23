# Early-Exit Divergence Triage (`sweep-200`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 1/100 (1.0%) | **Diffs:** 99 | **Errors:** 0 | **Elapsed:** 163.20s
**Final-Stage Exact (`all`):** 1/100 (1.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 96

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 37 | 37 | `ExpandPostRA` (occ=1) | `op-mismatch(COPY vs MOV_i32)` | `d03a8d734aacb72cc79e`, `d0625ed6e74d74160a40`, `d114e15c6a32af13c654` |
| 18 | 18 | `PEI` (occ=1) | `operand-diff(4)` | `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339`, `d1295a471a5f54c6fd48` |
| 10 | 10 | `MachineCopyPropagation` (occ=1) | `operand-diff(COPY)` | `d021cfe321515b685122`, `d338ddafb18151e6eb6d`, `d37b0c0c80e966568ed9` |
| 6 | 6 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d5058f27b3bb62c5df80` |
| 2 | 2 | `MachineCopyPropagation` (occ=1) | `line-diff(ST_CVT_CO_i128 killed renama vs ST_CVT_CO_i128 renamable $q2)` | `d297e6ddcc8a1bb722b6`, `d4834f07f807b98087dd` |
| 2 | 2 | `MachineCopyPropagation` (occ=1) | `line-diff(renamable $r20 = COPY renama vs ST_CVT_CO_i128 killed renama)` | `d4ff409e73047d5c3a20`, `d63d1e5f6d387a9aa65a` |
| 2 | 2 | `MachineCopyPropagation` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `d68b9d3cba91e9dd6497`, `d9793c43f9f3f91b989c` |
| 2 | 2 | `MachineCopyPropagation` (occ=1) | `operand-diff(LD_PKA_i128)` | `d37114312c21d28b4565`, `d8e271e1c6ec042afb76` |
| 2 | 2 | `MachineCopyPropagation` (occ=1) | `operand-diff(nnan)` | `d7da6b6ccece3ef064df`, `df40b355a86137389825` |
| 2 | 2 | `PostRAMachineSinking` (occ=1) | `op-mismatch(COPY vs nnan)` | `d5acb972ed425d0a1a15`, `da706756bc1854f674c3` |
| 2 | 2 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 1 | 1 | `ExpandPostRA` (occ=1) | `op-mismatch(COPY vs SWZ_HH_v2i16)` | `d2b3a318f5cc654dcd07` |
| 1 | 0 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | 0 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `op-mismatch(COPY vs TEX_SINGLE_NOCONV_i96_i96)` | `de6a8f1558a3b353b2ab` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `operand-diff(LD_PKA_i64)` | `d5ded472ef9ec78262d9` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `dcd9a2202cca3e5381f4` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `d8db1eae13fd6c8e8ada` |
| 1 | 1 | `PEI` (occ=1) | `operand-diff(2)` | `d8dc896d356ab0b979c3` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i128)` | `ddb2a4a0037c271d1592` |
| 1 | 1 | `PostRAMachineSinking` (occ=1) | `op-mismatch(COPY vs LD_PKA_i32)` | `ddd2441fa924d0a8ad3f` |
| 1 | 1 | `PostRAMachineSinking` (occ=1) | `operand-diff(COPY)` | `d2195b26a9d5b48b5d85` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_DUAL_CONV_i96_i64)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ExpandPostRA` (occ=1) | 38 | 38 |
| `MachineCopyPropagation` (occ=1) | 24 | 24 |
| `PEI` (occ=1) | 19 | 19 |
| `ValhallInstructionPatcher` (occ=1) | 8 | 8 |
| `PostRAMachineSinking` (occ=1) | 4 | 4 |
| `IndVarSimplifyPass` (occ=1) | 2 | 0 |
| `ValhallPreAntiDepSched` (occ=1) | 1 | 1 |
| `ValhallDAGToDAGISel` (occ=1) | 1 | 1 |
| `GVNPass` (occ=2) | 1 | 0 |
| `PostMachineScheduler` (occ=1) | 1 | 1 |
