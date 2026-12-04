# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 23/100 (23.0%) | **Diffs:** 77 | **Errors:** 0 | **Elapsed:** 168.07s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 14 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d114e15c6a32af13c654`, `d2f6b0e3de567148bf75`, `d3b3de2cfce30e5a7eea` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `d4ff409e73047d5c3a20`, `d5e069417996ab2db916`, `d7da6b6ccece3ef064df` |
| 4 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `d3fcab049d73374cf7b7`, `d98ec91cbe451460f744`, `dbac90337112bccea125` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `d125b0d0946c17e79339`, `d1c1ab8d7e2ee8e377dc`, `d3a8028f6ee6296bb24a` |
| 3 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `d0fb34a5c15f3160138c`, `d7d2b692f1100b1f5558`, `dcf460352fb36d09f137` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `d2195b26a9d5b48b5d85`, `d3e7ef59deb977ccbd6c`, `d78314fe884a13099fd0` |
| 2 | `optimize_basic_block_joins` (occ=1) | `operand-diff(39)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 2 | `optimize_basic_block_joins` (occ=1) | `operand-diff(PHI.f32)` | `d83fa6fcd1ad533403c8`, `df11858037b5515813ea` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `d5ded472ef9ec78262d9`, `d8dc896d356ab0b979c3` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `ddd2441fa924d0a8ad3f`, `df0bf5428ea35ca9ce18` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_214.v4f32)` | `d7b05c5b0805a28195a4`, `ddafd9908ef8282e5b2e` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `d425b9ec2df4bf20a682`, `de6a8f1558a3b353b2ab` |
| 2 | `simplify_nodes` (occ=2) | `op-mismatch(CONST.v2f32 vs op_149.v2b32)` | `d792bf27016bc0fd2506`, `d845dfb338d55d352c06` |
| 2 | `simplify_nodes` (occ=2) | `op-mismatch(op_85.f32 vs EXTRACT_0.f32)` | `d1a9e5ba9485c233d733`, `d99fb7cce6a94aba6531` |
| 2 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.f32)` | `d1295a471a5f54c6fd48`, `d81ecf3e1786a799c4e4` |
| 1 | `constant_fold_blocks` (occ=1) | `operand-diff(90)` | `d8e271e1c6ec042afb76` |
| 1 | `constant_fold_blocks` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d7cb057049e3c236bef3` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(BITCAST.f32 vs CONST.i32)` | `d2557752eca9c972cf5e` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `d5acb972ed425d0a1a15` |
| 1 | `optimize_basic_block_joins` (occ=1) | `ssa-id-shift(PHI.i32)` | `d338ddafb18151e6eb6d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `d9a46f3e22bdceb5268f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(IADD.i32)` | `db67dc3b33a7b26113be` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `d7f24494f48c1e4672fd` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `d59ce6746a6e08360aa1` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_15.i32)` | `dd3c9bd492514a475783` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_164.i32)` | `dc598756df88c4ad60fd` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `d9ad37f4c4ea41c025bd` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `d3b66d87e23643b24c3c` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_48.f32 vs CONST.i32)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_66.v4f32 vs EXTRACT_0.v4f32)` | `d977c205ebb3d7ba7de3` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_66.v4f32 vs SYMBOL.ptr32)` | `d73d17118a8b5fa5a831` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_66.v4f32 vs op_143.f32)` | `d37b0c0c80e966568ed9` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_66.v4f32 vs op_147.f32)` | `d297e6ddcc8a1bb722b6` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_85.f32 vs EXTRACT_0.v2f32)` | `d356355266a545d06f86` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v3f32)` | `dc4477db3d07d092bcc7` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v4f32)` | `d272acbc0b34f78373cd` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.i32)` | `dcd9a2202cca3e5381f4` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(op_144.f32)` | `d0625ed6e74d74160a40` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 45 |
| `simplify_nodes` (occ=2) | 16 |
| `mem2reg` (occ=1) | 9 |
| `optimize_basic_block_joins` (occ=1) | 5 |
| `constant_fold_blocks` (occ=1) | 2 |
