# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 4/100 (4.0%) | **Diffs:** 96 | **Errors:** 0 | **Elapsed:** 115.33s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 10 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x40000000)` | `d2ed37df78b624549dd8`, `d792bf27016bc0fd2506`, `d977c205ebb3d7ba7de3` |
| 9 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d1295a471a5f54c6fd48`, `d2557752eca9c972cf5e`, `d3e7ef59deb977ccbd6c` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d18fb1bcfbaa324b2d53`, `d338ddafb18151e6eb6d`, `d83fa6fcd1ad533403c8` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.11(0x3000000 vs successors: %bb.11(0x3000000)` | `d2f6b0e3de567148bf75`, `d98e1f47fa6b987da933`, `d9ad37f4c4ea41c025bd` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.8(0x30000000 vs successors: %bb.8(0x30000000)` | `d125b0d0946c17e79339`, `d3fcab049d73374cf7b7`, `d7b05c5b0805a28195a4` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `ddd2441fa924d0a8ad3f`, `df40b355a86137389825` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.19(0x3000000 vs successors: %bb.19(0x3000000)` | `d5e069417996ab2db916`, `d81ecf3e1786a799c4e4`, `df0559aa3eac148528c5` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.21(0x3000000 vs successors: %bb.21(0x3000000)` | `d3b3de2cfce30e5a7eea`, `dcf460352fb36d09f137`, `df11858037b5515813ea` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IMPLICIT_DEF)` | `d5058f27b3bb62c5df80`, `da937411abad2c649265`, `de5a8b338fe9239a998e` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.10(0x3000000 vs successors: %bb.10(0x3000000)` | `d7d2e24f9273a77896e2`, `d8143fc32e3799f0af16` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.17(0x3000000 vs successors: %bb.17(0x3000000)` | `d021cfe321515b685122`, `d5f5ba798b1c13ff4a58` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.18(0x3000000 vs successors: %bb.18(0x3000000)` | `d5f8a4f45a4e41c81201`, `dd3c9bd492514a475783` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.20(0x3000000 vs successors: %bb.20(0x3000000)` | `d5ded472ef9ec78262d9`, `d9a46f3e22bdceb5268f` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v2f32 vs LD_ATTR_IMM_CO_v3f32)` | `d52c8ad5025c1e8477a1`, `d73d17118a8b5fa5a831` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v4f32 vs LD_ATTR_IMM_CO_v3f32)` | `d37114312c21d28b4565`, `de465ca42651306d74b3` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs PSEUDO_MOV_i64)` | `d114e15c6a32af13c654`, `d7cb057049e3c236bef3` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `d78867edb6ef1a1bf31d`, `d99fb7cce6a94aba6531` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.1(0x30000000 vs successors: %bb.1(0x40000000)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.1(0x40000000 vs successors: %bb.1(0x40000000)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.15(0x3000000 vs successors: %bb.15(0x3000000)` | `d8db1eae13fd6c8e8ada` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.16(0x3000000 vs successors: %bb.16(0x3000000)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x50000000)` | `d0625ed6e74d74160a40` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x50000000 vs successors: %bb.2(0x40000000)` | `da01e63c13edcd6eec3e` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.20(0x4000000 vs successors: %bb.20(0x5000000)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.22(0x3000000 vs successors: %bb.22(0x3000000)` | `da706756bc1854f674c3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.23(0x3000000 vs successors: %bb.23(0x3000000)` | `dc598756df88c4ad60fd` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.25(0x3000000 vs successors: %bb.25(0x3000000)` | `d90c47d76044d6c0a832` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.26(0x3000000 vs successors: %bb.26(0x3000000)` | `d2195b26a9d5b48b5d85` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.28(0x3000000 vs successors: %bb.28(0x3000000)` | `dd1940217f1eccef1b53` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.30(0x3000000 vs successors: %bb.30(0x3000000)` | `d98ec91cbe451460f744` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.32(0x3000000 vs successors: %bb.32(0x3000000)` | `d0fb34a5c15f3160138c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.34(0x3000000 vs successors: %bb.34(0x3000000)` | `d5acb972ed425d0a1a15` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.37(0x3000000 vs successors: %bb.37(0x3000000)` | `dd6b215ad2f18720637a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.4(0x30000000 vs successors: %bb.4(0x30000000)` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.40(0x4000000 vs successors: %bb.40(0x5000000)` | `d8dc896d356ab0b979c3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.41(0x4000000 vs successors: %bb.41(0x5000000)` | `dbac90337112bccea125` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.44(0x4000000 vs successors: %bb.44(0x4000000)` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d845dfb338d55d352c06` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v2f32 vs LD_ATTR_IMM_CO_f32)` | `d37b0c0c80e966568ed9` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_FLAT_IMM_W_f32 vs LD_VAR_SPECIAL_W_f32)` | `d0e74f88005266d62845` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_FLAT_IMM_W_v2f32 vs IMPLICIT_DEF)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_FLAT_IMM_W_v3f32 vs COPY)` | `d5c7076b7ba7f364d1ec` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i64 vs TEX_GATHER_NOCONV_i128_i64)` | `d1a9e5ba9485c233d733` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(COPY)` | `d425b9ec2df4bf20a682` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v3f32)` | `d68b9d3cba91e9dd6497` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d297e6ddcc8a1bb722b6` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d9793c43f9f3f91b989c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `d2b3a318f5cc654dcd07` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(COPY)` | `d70ff3aba4f52982376c` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs MOV_IMM_i32)` | `d272acbc0b34f78373cd` |
| 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i128_i96 vs TEX_SINGLE_CONV_i96_i96)` | `dc4477db3d07d092bcc7` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 92 |
| `ValhallTexCombine` (occ=1) | 2 |
| `DummyModulePass` (occ=1) | 2 |
