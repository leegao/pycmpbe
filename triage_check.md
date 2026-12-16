# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 4/100 (4.0%) | **Diffs:** 96 | **Errors:** 0 | **Elapsed:** 143.23s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 23 | `ValhallUnspiller` (occ=1) | `line-diff(Function Live Ins: $r59, $r6 vs Frame Objects:)` | `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339`, `d1295a471a5f54c6fd48` |
| 15 | `ValhallUnspiller` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3fcab049d73374cf7b7`, `d4834f07f807b98087dd`, `d5e069417996ab2db916` |
| 9 | `ValhallBreakLiveRange` (occ=1) | `operand-diff(REG_SEQUENCE)` | `d021cfe321515b685122`, `d297e6ddcc8a1bb722b6`, `d425b9ec2df4bf20a682` |
| 5 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.1(0x80000000 vs successors: %bb.2(0x40000000)` | `d114e15c6a32af13c654`, `d2b3a318f5cc654dcd07`, `d78867edb6ef1a1bf31d` |
| 5 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_XH_f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d5058f27b3bb62c5df80` |
| 4 | `ValhallUnspiller` (occ=1) | `operand-diff(IADD_u32)` | `d03a8d734aacb72cc79e`, `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831` |
| 4 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `d1a9e5ba9485c233d733`, `d338ddafb18151e6eb6d`, `d792bf27016bc0fd2506` |
| 2 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.31(0x8000000 vs successors: %bb.32(0x4000000)` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i32 vs MOV_IMM_i32)` | `d4ff409e73047d5c3a20`, `de465ca42651306d74b3` |
| 2 | `ValhallUnspiller` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LEA_ATTR_IMM)` | `d37114312c21d28b4565`, `da91e6b05b31dbd8ad5d` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_PKA_i32)` | `d272acbc0b34f78373cd`, `da01e63c13edcd6eec3e` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `d2f6b0e3de567148bf75`, `d9ad37f4c4ea41c025bd` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(S16_TO_F32_XH)` | `dc13b28b493c15bda20c`, `dd1a6ee7334cbb5ddc74` |
| 1 | `ValhallBreakLiveRange` (occ=1) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallCreateImmSequence` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_f32)` | `d18fb1bcfbaa324b2d53` |
| 1 | `ValhallCreateImmSequence` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `ddc4261196fb6a2c5966` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallExpandBlend` (occ=1) | `cfg-block-diff` | `d8dc896d356ab0b979c3` |
| 1 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.25(0x8000000 vs successors: %bb.26(0x4000000)` | `db67dc3b33a7b26113be` |
| 1 | `ValhallExpandBlend` (occ=1) | `line-diff(successors: %bb.5(0x80000000 vs successors: %bb.6(0x40000000)` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(Function Live Ins: $h123, $h vs fi#1: size=2, align=2, at lo)` | `d78314fe884a13099fd0` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(COPY vs CSEL_f32)` | `d9c159dcc0376cc6000d` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(COPY vs RSHIFT_AND_i32)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(COPY vs TEX_GRADIENT_CONV_i32_i64)` | `d2ed37df78b624549dd8` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(IADD_u32 vs MOV_IMM_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `d68b9d3cba91e9dd6497` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_PKA_i64 vs LD_PKA_i32)` | `deefe18d5cb15c2d08e2` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `d8db1eae13fd6c8e8ada` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(CSEL_f32)` | `d0625ed6e74d74160a40` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `ddf8f19c87b32a9e0f3d` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `ddb2a4a0037c271d1592` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallUnspiller` (occ=1) | 72 |
| `ValhallBreakLiveRange` (occ=1) | 10 |
| `ValhallExpandBlend` (occ=1) | 10 |
| `ValhallCreateImmSequence` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 2 |
