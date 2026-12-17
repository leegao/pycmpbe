# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 11/100 (11.0%) | **Diffs:** 89 | **Errors:** 0 | **Elapsed:** 138.18s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 13 | `ValhallUnspiller` (occ=1) | `line-diff(Frame Objects: vs Function Live Ins: $r59, $r6)` | `d021cfe321515b685122`, `d3fcab049d73374cf7b7`, `d4834f07f807b98087dd` |
| 10 | `ValhallUnspiller` (occ=1) | `op-mismatch(16 vs 4)` | `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339`, `d2195b26a9d5b48b5d85` |
| 7 | `ValhallUnspiller` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d5e069417996ab2db916`, `d5f5ba798b1c13ff4a58`, `d63d1e5f6d387a9aa65a` |
| 6 | `ValhallUnspiller` (occ=1) | `operand-diff(IADD_u32)` | `d03a8d734aacb72cc79e`, `d297e6ddcc8a1bb722b6`, `d2f6b0e3de567148bf75` |
| 6 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_XH_f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d5058f27b3bb62c5df80` |
| 5 | `ValhallUnspiller` (occ=1) | `op-mismatch(4 vs 16)` | `d5acb972ed425d0a1a15`, `d9a46f3e22bdceb5268f`, `dc598756df88c4ad60fd` |
| 3 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `d1a9e5ba9485c233d733`, `d425b9ec2df4bf20a682`, `d99fb7cce6a94aba6531` |
| 2 | `ValhallUnspiller` (occ=1) | `line-diff(fi#0: size=12, align=12, at  vs fi#0: dead)` | `d52c8ad5025c1e8477a1`, `d7da6b6ccece3ef064df` |
| 2 | `ValhallUnspiller` (occ=1) | `op-mismatch(12 vs 4)` | `d7b05c5b0805a28195a4`, `da706756bc1854f674c3` |
| 2 | `ValhallUnspiller` (occ=1) | `op-mismatch(4 vs 12)` | `d1295a471a5f54c6fd48`, `d3e7ef59deb977ccbd6c` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `db67dc3b33a7b26113be`, `ddf8f19c87b32a9e0f3d` |
| 2 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_f32)` | `d114e15c6a32af13c654`, `d338ddafb18151e6eb6d` |
| 1 | `ValhallBreakLiveRange` (occ=1) | `line-diff(BRANCH %74:gpregs, 0, %bb.14 vs %288:gpregs = nnan nsz FMA_f)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(Frame Objects: vs Function Live Ins: $h123, $h)` | `d83fa6fcd1ad533403c8` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(Frame Objects: vs Function Live Ins: $h123, $r)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(Function Live Ins: $h120, $h vs Frame Objects:)` | `df40b355a86137389825` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs renamable $h122 = COPY $h120)` | `d2b3a318f5cc654dcd07` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs renamable $h127 = COPY $h123)` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(fi#0: size=16, align=16, at  vs fi#0: dead)` | `d5ded472ef9ec78262d9` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(fi#0: size=4, align=4, at lo vs fi#0: dead)` | `d2557752eca9c972cf5e` |
| 1 | `ValhallUnspiller` (occ=1) | `line-diff(fi#1: dead vs fi#1: size=2, align=2, at lo)` | `d78314fe884a13099fd0` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(16 vs 12)` | `dbac90337112bccea125` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(4 vs 2)` | `d8dc896d356ab0b979c3` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(4 vs 24)` | `d7f24494f48c1e4672fd` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs CSEL_f32)` | `de6a8f1558a3b353b2ab` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs LD_PKA_i32)` | `ddc4261196fb6a2c5966` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs CSEL_f32)` | `d1c1ab8d7e2ee8e377dc` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs LD_VAR_IMM_W_XHXX_v3f32)` | `dc13b28b493c15bda20c` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_PKA_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LEA_ATTR_IMM)` | `d37114312c21d28b4565` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs TEX_GRADIENT_CONV_i32_i64)` | `d9c159dcc0376cc6000d` |
| 1 | `ValhallUnspiller` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i64 vs TEX_GRADIENT_CONV_i32_i64)` | `db64c9f056444d4a3ba9` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(CSEL_f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_PKA_i128)` | `d68b9d3cba91e9dd6497` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `d7cb057049e3c236bef3` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `d9ad37f4c4ea41c025bd` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(S32_TO_F32)` | `da01e63c13edcd6eec3e` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(S8_TO_S32_XH)` | `d2ed37df78b624549dd8` |
| 1 | `ValhallUnspiller` (occ=1) | `operand-diff(nnan)` | `d18fb1bcfbaa324b2d53` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallUnspiller` (occ=1) | 86 |
| `ValhallDAGToDAGISel` (occ=1) | 2 |
| `ValhallBreakLiveRange` (occ=1) | 1 |
