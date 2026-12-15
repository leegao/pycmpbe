# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 1/100 (1.0%) | **Diffs:** 99 | **Errors:** 0 | **Elapsed:** 173.82s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 23 | `ValhallUnspiller` (occ=1) | `line-diff(Function Live Ins: $r59, $r6 vs Frame Objects:)` | `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339`, `d1295a471a5f54c6fd48` |
| 8 | `ValhallBreakLiveRange` (occ=1) | `operand-diff(REG_SEQUENCE)` | `d021cfe321515b685122`, `d297e6ddcc8a1bb722b6`, `d425b9ec2df4bf20a682` |
| 5 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.1(0x80000000 vs successors: %bb.2(0x40000000)` | `d114e15c6a32af13c654`, `d2b3a318f5cc654dcd07`, `d78867edb6ef1a1bf31d` |
| 5 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_XH_f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d5058f27b3bb62c5df80` |
| 4 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.11(0x3000000 vs successors: %bb.3(0x30000000)` | `d2f6b0e3de567148bf75`, `d98e1f47fa6b987da933`, `d9ad37f4c4ea41c025bd` |
| 4 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `d1a9e5ba9485c233d733`, `d70ff3aba4f52982376c`, `db64c9f056444d4a3ba9` |
| 3 | `ValhallUnspiller` (occ=1) | `operand-diff(IADD_u32)` | `d03a8d734aacb72cc79e`, `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831` |
| 2 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.31(0x8000000 vs successors: %bb.32(0x4000000)` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.18(0x3000000 vs successors: %bb.3(0x30000000)` | `d5f8a4f45a4e41c81201`, `dd3c9bd492514a475783` |
| 2 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.19(0x3000000 vs successors: %bb.3(0x30000000)` | `d5e069417996ab2db916`, `d81ecf3e1786a799c4e4` |
| 2 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.1(0x40000000)` | `d792bf27016bc0fd2506`, `da01e63c13edcd6eec3e` |
| 2 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.21(0x3000000 vs successors: %bb.3(0x30000000)` | `dcf460352fb36d09f137`, `df11858037b5515813ea` |
| 2 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.8(0x30000000 vs successors: %bb.3(0x30000000)` | `d3fcab049d73374cf7b7`, `da019aec06f0dd062a9f` |
| 2 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i8 vs LD_VAR_IMM_W_XHXX_v2f32)` | `dc13b28b493c15bda20c`, `dd1a6ee7334cbb5ddc74` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_PKA_i32)` | `d272acbc0b34f78373cd`, `deefe18d5cb15c2d08e2` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `d9c159dcc0376cc6000d`, `ddf8f19c87b32a9e0f3d` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `ValhallCreateImmSequence` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_f32)` | `d18fb1bcfbaa324b2d53` |
| 1 | `ValhallCreateImmSequence` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `ddc4261196fb6a2c5966` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallExpandBlend` (occ=1) | `cfg-block-diff` | `d8dc896d356ab0b979c3` |
| 1 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.5(0x80000000 vs successors: %bb.6(0x40000000)` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallTexCombine` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.1(0x40000000 vs successors: %bb.2(0x40000000)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.11(0x5000000 vs successors: %bb.1(0x50000000)` | `d338ddafb18151e6eb6d` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.12(0x3000000 vs successors: %bb.3(0x30000000)` | `d63d1e5f6d387a9aa65a` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.15(0x3000000 vs successors: %bb.3(0x30000000)` | `d8db1eae13fd6c8e8ada` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.17(0x3000000 vs successors: %bb.3(0x30000000)` | `d5f5ba798b1c13ff4a58` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x40000000)` | `d977c205ebb3d7ba7de3` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.2(0x50000000 vs successors: %bb.1(0x50000000)` | `d0625ed6e74d74160a40` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.20(0x3000000 vs successors: %bb.3(0x30000000)` | `d4834f07f807b98087dd` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.24(0x3000000 vs successors: %bb.3(0x30000000)` | `d8e271e1c6ec042afb76` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.25(0x3000000 vs successors: %bb.3(0x30000000)` | `d90c47d76044d6c0a832` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.3(0x40000000 vs successors: %bb.1(0x40000000)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(successors: %bb.32(0x3000000 vs successors: %bb.3(0x30000000)` | `d4ff409e73047d5c3a20` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(IADD_u32 vs MOV_IMM_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `d68b9d3cba91e9dd6497` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_VAR_IMM_W_XHXX_v4f32)` | `d9e7468e97c698d450d1` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i32 vs LEA_ATTR_IMM)` | `d37114312c21d28b4565` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i32 vs MOV_IMM_i32)` | `de465ca42651306d74b3` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i8 vs LD_VAR_IMM_W_XHXX_v4f32)` | `d2ed37df78b624549dd8` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `dc4477db3d07d092bcc7` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallUnspiller` (occ=1) | 74 |
| `ValhallExpandBlend` (occ=1) | 9 |
| `ValhallBreakLiveRange` (occ=1) | 8 |
| `ValhallDAGToDAGISel` (occ=1) | 4 |
| `ValhallCreateImmSequence` (occ=1) | 2 |
| `ValhallTexCombine` (occ=1) | 1 |
| `DummyModulePass` (occ=1) | 1 |
