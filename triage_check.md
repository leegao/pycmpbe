# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 68/100 (68.0%) | **Diffs:** 32 | **Errors:** 0 | **Elapsed:** 203.10s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d1c1ab8d7e2ee8e377dc`, `d59ce6746a6e08360aa1`, `da91e6b05b31dbd8ad5d` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `d425b9ec2df4bf20a682`, `de6a8f1558a3b353b2ab` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `d5ded472ef9ec78262d9`, `dbac90337112bccea125` |
| 2 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v3f32)` | `dc4477db3d07d092bcc7`, `dcd9a2202cca3e5381f4` |
| 1 | `constant_fold_blocks` (occ=1) | `ssa-id-shift(op_8.f32)` | `dc598756df88c4ad60fd` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `d5acb972ed425d0a1a15` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_15.i32)` | `d3b3de2cfce30e5a7eea` |
| 1 | `mem2reg` (occ=2) | `ssa-id-shift(PHI.i32)` | `d7cb057049e3c236bef3` |
| 1 | `mem2reg` (occ=2) | `ssa-id-shift(op_5.f32)` | `d114e15c6a32af13c654` |
| 1 | `optimize_basic_block_sequences` (occ=2) | `op-mismatch(135 vs 139)` | `df11858037b5515813ea` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(op_48.f32 vs CONST.i32)` | `da01e63c13edcd6eec3e` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(op_48.f32 vs op_15.i32)` | `d2195b26a9d5b48b5d85` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `d78314fe884a13099fd0` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `db67dc3b33a7b26113be` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `d3a8028f6ee6296bb24a` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.v4f32)` | `d98ec91cbe451460f744` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `d8dc896d356ab0b979c3` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_127.i32)` | `df40b355a86137389825` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_164.i32)` | `d7d2b692f1100b1f5558` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `d9793c43f9f3f91b989c` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `d3b66d87e23643b24c3c` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_48.f32 vs CONST.i32)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.f32)` | `d8db1eae13fd6c8e8ada` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(op_5.f32)` | `d90c47d76044d6c0a832` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 20 |
| `simplify_nodes` (occ=2) | 6 |
| `mem2reg` (occ=2) | 2 |
| `cse_nodes` (occ=1) | 2 |
| `constant_fold_blocks` (occ=1) | 1 |
| `optimize_basic_block_sequences` (occ=2) | 1 |
