# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 5/100 (5.0%) | **Diffs:** 95 | **Errors:** 0 | **Elapsed:** 114.50s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 8 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d1295a471a5f54c6fd48`, `d2195b26a9d5b48b5d85`, `d3b3de2cfce30e5a7eea` |
| 6 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d021cfe321515b685122`, `d5e069417996ab2db916`, `d8db1eae13fd6c8e8ada` |
| 6 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i64_i64 vs TEX_SINGLE_CONV_i32_i64)` | `d0625ed6e74d74160a40`, `d425b9ec2df4bf20a682`, `d5058f27b3bb62c5df80` |
| 5 | `ValhallTexCombine` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs MOV_IMM_i32)` | `d272acbc0b34f78373cd`, `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9` |
| 5 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_GRADIENT_CONV_i64_i64 vs TEX_GRADIENT_CONV_i32_i64)` | `d2ed37df78b624549dd8`, `d9c159dcc0376cc6000d`, `da937411abad2c649265` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(IADD_u32 vs MOV_IMM_i32)` | `d5ded472ef9ec78262d9`, `d7b05c5b0805a28195a4`, `dd3c9bd492514a475783` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `d0fb34a5c15f3160138c`, `d9a46f3e22bdceb5268f`, `dcf460352fb36d09f137` |
| 4 | `ValhallTexCombine` (occ=1) | `op-mismatch(REG_SEQUENCE vs MOV_IMM_i32)` | `d37114312c21d28b4565`, `d52c8ad5025c1e8477a1`, `d68b9d3cba91e9dd6497` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 3 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs TEX_SINGLE_CONV_i32_i64)` | `d38d2dc2f91acf4a2ad3`, `d5c7076b7ba7f364d1ec`, `db64c9f056444d4a3ba9` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a`, `d83fa6fcd1ad533403c8` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d63d1e5f6d387a9aa65a`, `df11858037b5515813ea` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v3f32 vs COPY)` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `d338ddafb18151e6eb6d`, `d78314fe884a13099fd0` |
| 2 | `ValhallTexCombine` (occ=1) | `op-mismatch(PSEUDO_MOV_i64 vs MOV_i32)` | `d114e15c6a32af13c654`, `d7cb057049e3c236bef3` |
| 2 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i96 vs TEX_SINGLE_CONV_i96_i96)` | `dc4477db3d07d092bcc7`, `dcd9a2202cca3e5381f4` |
| 2 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i64_i64 vs MOV_IMM_i32)` | `d792bf27016bc0fd2506`, `d99fb7cce6a94aba6531` |
| 2 | `ValhallTexCombine` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i64_i64)` | `d0e74f88005266d62845`, `d18fb1bcfbaa324b2d53` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(ST_CVT_CO_i128 %143:gpregs,  vs %153:gpregs = MOV_IMM_i32 0,)` | `d7d2e24f9273a77896e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(AND_i32 vs MOV_IMM_i32)` | `d2557752eca9c972cf5e` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs MOV_IMM_i32)` | `d4834f07f807b98087dd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `d3e7ef59deb977ccbd6c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc598756df88c4ad60fd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `d4ff409e73047d5c3a20` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_GATHER_NOCONV_i128_i64)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %108:gpregs, 0, %bb.1 vs %5:gpregs = COPY %90:gpregs)` | `d8143fc32e3799f0af16` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %111:gpregs, 0, %bb.1 vs %7:gpregs = COPY %94:gpregs)` | `d7da6b6ccece3ef064df` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %119:gpregs, 0, %bb.1 vs %5:gpregs = COPY %101:gpregs)` | `d98e1f47fa6b987da933` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %122:gpregs, 0, %bb.2 vs %6:gpregs = COPY %103:gpregs)` | `da706756bc1854f674c3` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %126:gpregs, 0, %bb.1 vs %5:gpregs = COPY %108:gpregs)` | `d5f5ba798b1c13ff4a58` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %313:gpregs, 0, %bb.2 vs %20:gpregs = COPY %27:gpregs)` | `da01e63c13edcd6eec3e` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %33:gpregs, 0, %bb.2, vs %4:gp16loregs = COPY %32:gp1)` | `d9e7468e97c698d450d1` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %74:gpregs, 0, %bb.11 vs %5:gpregs = COPY %55:gpregs)` | `d9ad37f4c4ea41c025bd` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %83:gpregs, 0, %bb.8, vs %5:gpregs = COPY %65:gpregs)` | `da019aec06f0dd062a9f` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %87:gpregs, 0, %bb.8, vs %5:gpregs = COPY %69:gpregs)` | `d3fcab049d73374cf7b7` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %93:gpregs, 0, %bb.11 vs %7:gpregs = COPY %75:gpregs)` | `ddafd9908ef8282e5b2e` |
| 1 | `ValhallTexCombine` (occ=1) | `line-diff(BRANCH %98:gpregs, 0, %bb.8, vs %5:gpregs = COPY %80:gpregs)` | `d125b0d0946c17e79339` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_GATHER_NOCONV_i128_i64 vs TEX_GATHER_NOCONV_i96_i64)` | `d1a9e5ba9485c233d733` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs MOV_IMM_i32)` | `d845dfb338d55d352c06` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs TEX_SINGLE_CONV_i96_i64)` | `d2b3a318f5cc654dcd07` |
| 1 | `ValhallTexCombine` (occ=1) | `operand-diff(COPY)` | `ddc4261196fb6a2c5966` |
| 1 | `ValhallTexCombine` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d78867edb6ef1a1bf31d` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallTexCombine` (occ=1) | 48 |
| `ValhallDAGToDAGISel` (occ=1) | 45 |
| `DummyModulePass` (occ=1) | 2 |
