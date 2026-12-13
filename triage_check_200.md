# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 200 | **Runnable:** 200 | **LIR Exact:** 1/200 (0.5%) | **Diffs:** 199 | **Errors:** 0 | **Elapsed:** 204.61s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 57 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r61 in % vs Function Live Ins: $r59 in %)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 32 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d0625ed6e74d74160a40`, `d2ed37df78b624549dd8`, `d338ddafb18151e6eb6d` |
| 8 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v4f32 vs LD_ATTR_IMM_CO_v3f32)` | `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9`, `d73d17118a8b5fa5a831` |
| 8 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IMPLICIT_DEF)` | `d5058f27b3bb62c5df80`, `da937411abad2c649265`, `de5a8b338fe9239a998e` |
| 6 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `dcd9a2202cca3e5381f4`, `ddd2441fa924d0a8ad3f` |
| 6 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v4f32 vs LD_ATTR_IMM_CO_v2f32)` | `d272acbc0b34f78373cd`, `d68b9d3cba91e9dd6497`, `d9793c43f9f3f91b989c` |
| 5 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1`, `f6c7a36c55e68d894dd2`, `fb0341fa8811172e231e` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d114e15c6a32af13c654`, `d37114312c21d28b4565`, `d7cb057049e3c236bef3` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `d1a9e5ba9485c233d733`, `d845dfb338d55d352c06`, `d99fb7cce6a94aba6531` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `d0e74f88005266d62845`, `d2b3a318f5cc654dcd07`, `d5c7076b7ba7f364d1ec` |
| 4 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `f6cdc7a73ce0060468af`, `f73c4343fe6857dedf98`, `fadd643b69368e837fdd` |
| 3 | `MaliIC` (occ=1) | `operand-diff(call)` | `f53858aff860caef1546`, `f80a1e2b59849cd02405`, `ff507e7ad1dfa3ff2c2c` |
| 2 | `MaliUniformAllocation` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691`, `fd5995456823a502ef5e` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h123 in )` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_PKA_i64 vs LD_PKA_i32)` | `f204df1c7426e5a6fd5e`, `fa2914014c09d709da3d` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FNEG_f32)` | `d70ff3aba4f52982376c`, `f077d9252854d5a72879` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i32)` | `d03a8d734aacb72cc79e`, `d52c8ad5025c1e8477a1` |
| 2 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f41f30a7aa8845850e54`, `f4767fb997a4d1c61f98` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `fb8889fd4154e1233c1b` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1742, labe vs br i1 %10, label %1741, labe)` | `f5a8f9c5f75a7c7db12e` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1008, labe vs br i1 %10, label %1009, labe)` | `f7e07b58f6041426a021` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1093, labe vs br i1 %10, label %1092, labe)` | `f666e0a9eb38a1c4ebb5` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1177, labe vs br i1 %10, label %1178, labe)` | `fa376ab7eed819d27ff4` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1466, labe vs br i1 %10, label %1468, labe)` | `f990cb4f1367a21ca6cc` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1467, labe vs br i1 %10, label %1462, labe)` | `fb098d8269dc234a51a8` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %40, label %280, label vs br i1 %40, label %281, label)` | `ffbcf80e532f9453ce66` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1323, label vs br i1 %9, label %1321, label)` | `fa5e9a0ae0e5a744e035` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %806, label  vs br i1 %9, label %807, label )` | `f714c190b7cf0fd456df` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs extractelement)` | `fc036a2c38d778e3128a` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(sext vs select)` | `f1e83b7ebef9f5f5d5c8` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(zext vs xor)` | `f4f91fc83436bce691c2` |
| 1 | `MaliIC` (occ=1) | `operand-diff(select)` | `f2297f03841ebbde856c` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `f8abf824f37f1b395eff` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(or)` | `fb27f295d2d9df08896e` |
| 1 | `MaliIC` (occ=2) | `line-diff(br i1 %72, label %1869, labe vs br i1 %72, label %1868, labe)` | `fe5267cde259832a3091` |
| 1 | `MaliUniformAllocation` (occ=1) | `line-diff(%393 = lshr i32 %1, 16 vs br i1 %392, label %570, labe)` | `fe2a7c003adaf4b063c6` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Frame Objects:)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h120 in )` | `fbb90640378e7237a2d0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $h123 in )` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `fd537ee606bf88bae92c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r60 in % vs Function Live Ins: $r59 in %)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.1(0x30000000 vs successors: %bb.1(0x40000000)` | `fdeecadfce6b0184764f` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x40000000)` | `d977c205ebb3d7ba7de3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.3(0x40000000 vs successors: %bb.3(0x40000000)` | `f8d73268cba94e82b301` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.5(0x40000000 vs successors: %bb.5(0x50000000)` | `f920e630065ea0ae690b` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs MOV_IMM_i32)` | `deefe18d5cb15c2d08e2` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs MOV_IMM_i32)` | `f97218f0613c5bf2c87c` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_FLAT_IMM_W_v2f32 vs IMPLICIT_DEF)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v4f32 vs LD_VAR_SPECIAL_W_f32)` | `f39b630e6b499a2d6ec0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc4477db3d07d092bcc7` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(COPY)` | `d425b9ec2df4bf20a682` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(EXTRACT_0.f32)` | `f52e15b56c3f089cfbf9` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `f5e0a1a3040e11f1403a` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `f73efbb48fb545b3545d` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.f32)` | `fed3a260305b8fbaad40` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v4f32)` | `f2668ea5c74a9ba0b61d` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `f98c46daf81b3eedf9e9` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(CONST.i32 vs BITCAST.f32)` | `f445483ec56bc94de9e5` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs EXTRACT_0.v2f32)` | `f381dba7b5feb49e4799` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 156 |
| `MaliIC` (occ=1) | 21 |
| `DummyModulePass` (occ=1) | 7 |
| `MaliUniformAllocation` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 3 |
| `mem2reg` (occ=1) | 3 |
| `conditional_select` (occ=1) | 3 |
| `simplify_nodes` (occ=1) | 1 |
| `GVNPass` (occ=1) | 1 |
| `MaliIC` (occ=2) | 1 |
