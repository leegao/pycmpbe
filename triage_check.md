# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 83 | **LIR Exact:** 0/83 (0.0%) | **Diffs:** 83 | **Errors:** 17 | **Elapsed:** 132.63s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 17 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d0fb34a5c15f3160138c`, `d2195b26a9d5b48b5d85`, `d3b3de2cfce30e5a7eea` |
| 11 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d0625ed6e74d74160a40`, `d2ed37df78b624549dd8`, `d338ddafb18151e6eb6d` |
| 10 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d03a8d734aacb72cc79e`, `d272acbc0b34f78373cd`, `d297e6ddcc8a1bb722b6` |
| 5 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs IMPLICIT_DEF)` | `d1a9e5ba9485c233d733`, `d2b3a318f5cc654dcd07`, `d845dfb338d55d352c06` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.19(0x4000000 vs successors: %bb.19(0x3000000)` | `d5e069417996ab2db916`, `d7f24494f48c1e4672fd`, `d81ecf3e1786a799c4e4` |
| 4 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.8(0x40000000 vs successors: %bb.8(0x30000000)` | `d125b0d0946c17e79339`, `d3fcab049d73374cf7b7`, `d7b05c5b0805a28195a4` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.11(0x4000000 vs successors: %bb.11(0x3000000)` | `d2f6b0e3de567148bf75`, `d9ad37f4c4ea41c025bd`, `ddafd9908ef8282e5b2e` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_f32 vs LD_VAR_IMM_W_v4f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `da937411abad2c649265` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.10(0x4000000 vs successors: %bb.10(0x3000000)` | `d7d2e24f9273a77896e2`, `d8143fc32e3799f0af16` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.17(0x4000000 vs successors: %bb.17(0x3000000)` | `d021cfe321515b685122`, `d5f5ba798b1c13ff4a58` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.18(0x4000000 vs successors: %bb.18(0x3000000)` | `d5f8a4f45a4e41c81201`, `dd3c9bd492514a475783` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.2(0x40000000 vs successors: %bb.2(0x40000000)` | `d977c205ebb3d7ba7de3`, `da01e63c13edcd6eec3e` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.20(0x4000000 vs successors: %bb.20(0x3000000)` | `d4834f07f807b98087dd`, `d9a46f3e22bdceb5268f` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_f32 vs LD_VAR_IMM_W_v2f32)` | `d5c7076b7ba7f364d1ec`, `d70ff3aba4f52982376c` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_f32 vs LD_VAR_SPECIAL_W_f32)` | `d5058f27b3bb62c5df80`, `de5a8b338fe9239a998e` |
| 1 | `ValhallConstCSE` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs IMPLICIT_DEF)` | `d356355266a545d06f86` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h120 in )` | `dcd9a2202cca3e5381f4` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.15(0x4000000 vs successors: %bb.15(0x3000000)` | `d8db1eae13fd6c8e8ada` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.16(0x4000000 vs successors: %bb.16(0x3000000)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.23(0x4000000 vs successors: %bb.23(0x3000000)` | `d1295a471a5f54c6fd48` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.25(0x4000000 vs successors: %bb.25(0x3000000)` | `d90c47d76044d6c0a832` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.28(0x4000000 vs successors: %bb.28(0x3000000)` | `dd1940217f1eccef1b53` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.7(0x40000000 vs successors: %bb.7(0x30000000)` | `d83fa6fcd1ad533403c8` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(successors: %bb.9(0x40000000 vs successors: %bb.9(0x30000000)` | `d2557752eca9c972cf5e` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(LD_VAR_IMM_W_v4f32 vs LD_VAR_IMM_W_v2f32)` | `ddb2a4a0037c271d1592` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_HX_v2i16 vs IMPLICIT_DEF)` | `d425b9ec2df4bf20a682` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v4f32)` | `d52c8ad5025c1e8477a1` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 82 |
| `ValhallConstCSE` (occ=1) | 1 |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 6 | `Unsupported GEP: getelementptr inbounds <N x i16>, <N x i16> addrspace(N)* %N, i64 %N` | `d114e15c6a32af13c654`, `d18fb1bcfbaa324b2d53`, `d3b66d87e23643b24c3c` |
| 3 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = call <N x float> (float, float, i64, i32, ` | `d8dc896d356ab0b979c3`, `dbac90337112bccea125`, `ddd2441fa924d0a8ad3f` |
| 2 | `N` | `d59ce6746a6e08360aa1`, `db67dc3b33a7b26113be` |
| 2 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = mul i16 %N, %N` | `d1c1ab8d7e2ee8e377dc`, `d78867edb6ef1a1bf31d` |
| 1 | `Unsupported store: store i32 %N, i32 addrspace(N)* bitcast ([N x i8] addrspace(N)* @_53 to i32 a` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = alloca [N x i8], align N` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = call nsz contract malinnan float @llvm.bif` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = select i1 %N, half 0xHBC00, half 0xH0000` | `dd6b215ad2f18720637a` |
