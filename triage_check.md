# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 1/100 (1.0%) | **Diffs:** 99 | **Errors:** 0 | **Elapsed:** 121.13s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 43 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r61 in % vs Function Live Ins: $r59 in %)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 16 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d0625ed6e74d74160a40`, `d2ed37df78b624549dd8`, `d338ddafb18151e6eb6d` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `dcd9a2202cca3e5381f4`, `ddd2441fa924d0a8ad3f` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v4f32 vs LD_ATTR_IMM_CO_v2f32)` | `d272acbc0b34f78373cd`, `d68b9d3cba91e9dd6497`, `d9793c43f9f3f91b989c` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `d0e74f88005266d62845`, `d2b3a318f5cc654dcd07`, `d5c7076b7ba7f364d1ec` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v4f32 vs LD_ATTR_IMM_CO_v3f32)` | `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IMPLICIT_DEF)` | `d5058f27b3bb62c5df80`, `da937411abad2c649265`, `de5a8b338fe9239a998e` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d114e15c6a32af13c654`, `d37114312c21d28b4565`, `d7cb057049e3c236bef3` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `d1a9e5ba9485c233d733`, `d845dfb338d55d352c06`, `d99fb7cce6a94aba6531` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h123 in )` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i32)` | `d03a8d734aacb72cc79e`, `d52c8ad5025c1e8477a1` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Frame Objects:)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $h123 in )` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r60 in % vs Function Live Ins: $r59 in %)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x40000000)` | `d977c205ebb3d7ba7de3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs MOV_IMM_i32)` | `deefe18d5cb15c2d08e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_FLAT_IMM_W_v2f32 vs IMPLICIT_DEF)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc4477db3d07d092bcc7` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FNEG_f32)` | `d70ff3aba4f52982376c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(COPY)` | `d425b9ec2df4bf20a682` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 97 |
| `DummyModulePass` (occ=1) | 2 |
