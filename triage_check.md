# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 23/100 (23.0%) | **Diffs:** 77 | **Errors:** 0 | **Elapsed:** 119.98s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 18 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d021cfe321515b685122`, `d03a8d734aacb72cc79e`, `d3b3de2cfce30e5a7eea` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `d125b0d0946c17e79339`, `d1c1ab8d7e2ee8e377dc`, `d2f6b0e3de567148bf75` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `d297e6ddcc8a1bb722b6`, `d37114312c21d28b4565`, `d37b0c0c80e966568ed9` |
| 4 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `d3fcab049d73374cf7b7`, `d98ec91cbe451460f744`, `dbac90337112bccea125` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `d4ff409e73047d5c3a20`, `d5e069417996ab2db916`, `d9793c43f9f3f91b989c` |
| 3 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `d0fb34a5c15f3160138c`, `d7d2b692f1100b1f5558`, `dcf460352fb36d09f137` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `d338ddafb18151e6eb6d`, `d425b9ec2df4bf20a682`, `de6a8f1558a3b353b2ab` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `d7b05c5b0805a28195a4`, `d81ecf3e1786a799c4e4`, `d9ad37f4c4ea41c025bd` |
| 2 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v2f32)` | `d0625ed6e74d74160a40`, `d792bf27016bc0fd2506` |
| 2 | `optimize_basic_block_joins` (occ=1) | `operand-diff(39)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `d7f24494f48c1e4672fd`, `df0bf5428ea35ca9ce18` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `d5ded472ef9ec78262d9`, `d8dc896d356ab0b979c3` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `d3b66d87e23643b24c3c`, `dc598756df88c4ad60fd` |
| 1 | `constant_fold_blocks` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d7cb057049e3c236bef3` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(BITCAST.f32 vs CONST.i32)` | `d2557752eca9c972cf5e` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `d5acb972ed425d0a1a15` |
| 1 | `optimize_basic_block_joins` (occ=1) | `operand-diff(PHI.f32)` | `d83fa6fcd1ad533403c8` |
| 1 | `optimize_basic_block_sequences` (occ=1) | `ssa-id-shift(PHI.f32)` | `d977c205ebb3d7ba7de3` |
| 1 | `optimize_basic_block_sequences` (occ=1) | `ssa-id-shift(PHI.i32)` | `dcd9a2202cca3e5381f4` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs op_5.f32)` | `da937411abad2c649265` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(EXTRACT_0.v4f32 vs CONST.v4f32)` | `d114e15c6a32af13c654` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(IADD.i32 vs FADD.f32)` | `d2195b26a9d5b48b5d85` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(op_15.i32 vs CONST.i32)` | `dd3c9bd492514a475783` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `d9a46f3e22bdceb5268f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `d1295a471a5f54c6fd48` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(IADD.i32)` | `db67dc3b33a7b26113be` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `d99fb7cce6a94aba6531` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `d59ce6746a6e08360aa1` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_214.v4f32)` | `ddafd9908ef8282e5b2e` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 60 |
| `mem2reg` (occ=1) | 9 |
| `optimize_basic_block_joins` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 2 |
| `optimize_basic_block_sequences` (occ=1) | 2 |
| `constant_fold_blocks` (occ=1) | 1 |
