# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 90.90s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 14 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d0e74f88005266d62845`, `d38d2dc2f91acf4a2ad3`, `d3b3de2cfce30e5a7eea` |
| 12 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `d0625ed6e74d74160a40`, `d114e15c6a32af13c654`, `d125b0d0946c17e79339` |
| 11 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `d1a9e5ba9485c233d733`, `d2b3a318f5cc654dcd07`, `d2ed37df78b624549dd8` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `d03a8d734aacb72cc79e`, `d1295a471a5f54c6fd48`, `d297e6ddcc8a1bb722b6` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `d3b66d87e23643b24c3c`, `d5058f27b3bb62c5df80`, `d5e069417996ab2db916` |
| 4 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `d3fcab049d73374cf7b7`, `d98ec91cbe451460f744`, `dbac90337112bccea125` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `d59ce6746a6e08360aa1`, `d977c205ebb3d7ba7de3`, `d98e1f47fa6b987da933` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `d021cfe321515b685122`, `d5ded472ef9ec78262d9`, `d7b05c5b0805a28195a4` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_214.v4f32)` | `d272acbc0b34f78373cd`, `d73d17118a8b5fa5a831`, `de465ca42651306d74b3` |
| 3 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `d0fb34a5c15f3160138c`, `d7d2b692f1100b1f5558`, `dcf460352fb36d09f137` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `d90c47d76044d6c0a832`, `ddb2a4a0037c271d1592`, `df0559aa3eac148528c5` |
| 2 | `shrink_phis` (occ=1) | `operand-diff(CONST.f16)` | `dd6b215ad2f18720637a`, `df11858037b5515813ea` |
| 2 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v4f32 vs 37)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `d7f24494f48c1e4672fd`, `df0bf5428ea35ca9ce18` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `d425b9ec2df4bf20a682`, `de6a8f1558a3b353b2ab` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `dc598756df88c4ad60fd`, `ddf8f19c87b32a9e0f3d` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v4f32)` | `d356355266a545d06f86` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(BITCAST.f32 vs CONST.i32)` | `d2557752eca9c972cf5e` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `d5acb972ed425d0a1a15` |
| 1 | `shrink_phis` (occ=1) | `ssa-id-shift(BITCAST.f32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `shrink_phis` (occ=1) | `ssa-id-shift(op_143.f32)` | `d4ff409e73047d5c3a20` |
| 1 | `shrink_phis` (occ=1) | `ssa-id-shift(op_8.f32)` | `d8dc896d356ab0b979c3` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs op_5.f32)` | `da937411abad2c649265` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v4f32 vs CONST.f32)` | `d9793c43f9f3f91b989c` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(EXTRACT_0.v2f32 vs EXTRACT_0.f32)` | `d845dfb338d55d352c06` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(FMUL.i32 vs CONST.i32)` | `dd3c9bd492514a475783` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(IADD.i32 vs FADD.f32)` | `d2195b26a9d5b48b5d85` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.f32)` | `d70ff3aba4f52982376c` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `da01e63c13edcd6eec3e` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `d83fa6fcd1ad533403c8` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 85 |
| `mem2reg` (occ=1) | 9 |
| `shrink_phis` (occ=1) | 5 |
| `cse_nodes` (occ=1) | 1 |
