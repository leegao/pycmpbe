# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 80/100 (80.0%) | **Diffs:** 20 | **Errors:** 0 | **Elapsed:** 301.75s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 4 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `d338ddafb18151e6eb6d`, `d5acb972ed425d0a1a15`, `d8143fc32e3799f0af16` |
| 3 | `conditional_select` (occ=1) | `ssa-id-shift(op_166.i32)` | `d0625ed6e74d74160a40`, `d3a8028f6ee6296bb24a`, `db67dc3b33a7b26113be` |
| 2 | `shrink_phis` (occ=3) | `op-mismatch(CONST.v4f32 vs DISCARD.t8)` | `d18fb1bcfbaa324b2d53`, `ddc4261196fb6a2c5966` |
| 1 | `conditional_select` (occ=1) | `op-mismatch(595 vs 602)` | `d7d2b692f1100b1f5558` |
| 1 | `conditional_select` (occ=1) | `op-mismatch(CONST.f32 vs CONST.v4f32)` | `d9793c43f9f3f91b989c` |
| 1 | `conditional_select` (occ=1) | `op-mismatch(CONST.f32 vs op_126.b32)` | `d7b05c5b0805a28195a4` |
| 1 | `conditional_select` (occ=1) | `op-mismatch(op_5.f32 vs op_126.b32)` | `d3fcab049d73374cf7b7` |
| 1 | `conditional_select` (occ=1) | `operand-diff(121)` | `ddd2441fa924d0a8ad3f` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(FCMP.b32)` | `d4ff409e73047d5c3a20` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_143.f32)` | `df0bf5428ea35ca9ce18` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `d98ec91cbe451460f744` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_8.f32)` | `d425b9ec2df4bf20a682` |
| 1 | `optimize_precision` (occ=1) | `op-mismatch(op_236.v4i32 vs CONST.f16)` | `d297e6ddcc8a1bb722b6` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `conditional_select` (occ=1) | 16 |
| `shrink_phis` (occ=3) | 2 |
| `simplify_nodes` (occ=2) | 1 |
| `optimize_precision` (occ=1) | 1 |
