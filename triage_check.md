# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 6/100 (6.0%) | **Diffs:** 94 | **Errors:** 0 | **Elapsed:** 114.68s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 17 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d3b3de2cfce30e5a7eea`, `d4834f07f807b98087dd`, `d5c7076b7ba7f364d1ec` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `d114e15c6a32af13c654`, `d125b0d0946c17e79339`, `d1c1ab8d7e2ee8e377dc` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `d37114312c21d28b4565`, `d3b66d87e23643b24c3c`, `d5058f27b3bb62c5df80` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `d2ed37df78b624549dd8`, `d792bf27016bc0fd2506`, `d99fb7cce6a94aba6531` |
| 5 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `d37b0c0c80e966568ed9`, `d52c8ad5025c1e8477a1`, `d90c47d76044d6c0a832` |
| 4 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `d3fcab049d73374cf7b7`, `d98ec91cbe451460f744`, `dbac90337112bccea125` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `d0e74f88005266d62845`, `d1295a471a5f54c6fd48`, `d38d2dc2f91acf4a2ad3` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `d59ce6746a6e08360aa1`, `d7cb057049e3c236bef3`, `d977c205ebb3d7ba7de3` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `d021cfe321515b685122`, `d5ded472ef9ec78262d9`, `d7b05c5b0805a28195a4` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `d4ff409e73047d5c3a20`, `d5e069417996ab2db916`, `d7da6b6ccece3ef064df` |
| 3 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `d0fb34a5c15f3160138c`, `d7d2b692f1100b1f5558`, `dcf460352fb36d09f137` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `d338ddafb18151e6eb6d`, `d425b9ec2df4bf20a682`, `de6a8f1558a3b353b2ab` |
| 2 | `simplify_nodes` (occ=1) | `op-mismatch(op_82.v2i16 vs EXTRACT_0.f32)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `d9793c43f9f3f91b989c`, `d9a46f3e22bdceb5268f` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `d7f24494f48c1e4672fd`, `df0bf5428ea35ca9ce18` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `dc598756df88c4ad60fd`, `ddf8f19c87b32a9e0f3d` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v4f32)` | `d1a9e5ba9485c233d733` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(BITCAST.f32 vs CONST.i32)` | `d2557752eca9c972cf5e` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `d5acb972ed425d0a1a15` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(BITCAST.f32 vs EXTRACT_0.v4f32)` | `d0625ed6e74d74160a40` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs op_5.f32)` | `da937411abad2c649265` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(EXTRACT_0.v2f32 vs EXTRACT_0.f32)` | `d845dfb338d55d352c06` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(IADD.i32 vs FADD.f32)` | `d2195b26a9d5b48b5d85` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(op_15.i32 vs CONST.i32)` | `dd3c9bd492514a475783` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.i32)` | `d73d17118a8b5fa5a831` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(AND.i32)` | `d03a8d734aacb72cc79e` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(IADD.i32)` | `db67dc3b33a7b26113be` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `d70ff3aba4f52982376c` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_147.f32)` | `d297e6ddcc8a1bb722b6` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 84 |
| `mem2reg` (occ=1) | 9 |
| `cse_nodes` (occ=1) | 1 |
