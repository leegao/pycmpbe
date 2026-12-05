# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 76/100 (76.0%) | **Diffs:** 24 | **Errors:** 0 | **Elapsed:** 185.35s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `d3a8028f6ee6296bb24a`, `d8dc896d356ab0b979c3` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `d425b9ec2df4bf20a682`, `de6a8f1558a3b353b2ab` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(op_126.b32)` | `da91e6b05b31dbd8ad5d` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `d5acb972ed425d0a1a15` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_15.i32)` | `d3b3de2cfce30e5a7eea` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `dc598756df88c4ad60fd` |
| 1 | `optimize_basic_block_sequences` (occ=2) | `op-mismatch(135 vs 139)` | `df11858037b5515813ea` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `d78867edb6ef1a1bf31d` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `d78314fe884a13099fd0` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `d59ce6746a6e08360aa1` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `db67dc3b33a7b26113be` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.v4f32)` | `d98ec91cbe451460f744` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_164.i32)` | `d7d2b692f1100b1f5558` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `ddd2441fa924d0a8ad3f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `d9793c43f9f3f91b989c` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `d3b66d87e23643b24c3c` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(EXTRACT_0.v3f32 vs op_48.f32)` | `d38d2dc2f91acf4a2ad3` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_48.f32 vs EXTRACT_0.v4f32)` | `da01e63c13edcd6eec3e` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.f32)` | `d8db1eae13fd6c8e8ada` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 15 |
| `simplify_nodes` (occ=2) | 4 |
| `cse_nodes` (occ=1) | 4 |
| `optimize_basic_block_sequences` (occ=2) | 1 |
