# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 98 | **Early-Exit Exact (`all`):** 0/98 (0.0%) | **Diffs:** 98 | **Errors:** 2 | **Elapsed:** 81.35s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 12 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `e2f8c2535c9635b888f7`, `e55e80301cfd68bd2328`, `e920d666a2007831802d` |
| 9 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `e3c36a7b33133267f576`, `e7744e5fedd34482e385`, `eb104b823a4329b01bc6` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `e423178a95c8fd284289`, `eb32526e8bed2632555c`, `eb64b2e8f6a5c309e1a0` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `e3ac5fb661c5be8a46c1`, `ea59b67abaa0b80ff50c`, `eff00a55bd55222b51bc` |
| 7 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `e5a2cea7de1943f7b8cc`, `ed813059860456842932`, `f610a4998b37a285dad0` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `e48d5e58dc5ca493a4ee`, `e7bf7515b9ca9a8d09e4`, `ee011b5f4847e49a57b8` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `e89a8e2db7e104016681`, `e9f456854fb90c662eaa`, `f36b8216aeac00ff9f69` |
| 3 | `coalesce_fifo_attributes` (occ=1) | `operand-diff(SYMBOL.p1.ptr32)` | `e38b21723218ae202653`, `e501e7dc817ffa2b1149`, `f301b6e1126e165516bb` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `eb5862ea5e6635e501dc`, `f0d7b2d7174dfc6c8596`, `fa414cbd9256c9e0e37e` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `e55211def7c46274c52d`, `f5eab889e0f432cb6110`, `fe9df4207be442bec62b` |
| 3 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v4f32)` | `ed19f86a460cad81148a`, `f7150fa8c03090a5800e`, `f80e40d24fa176e625a0` |
| 2 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `f7d62d2e7a1c3653472f`, `fcf78c0faab705a6ca24` |
| 2 | `coalesce_fifo_attributes` (occ=1) | `ssa-id-shift(PHI.f32)` | `e31c9c9a441479dd8498`, `e473bd978465e36f08f3` |
| 2 | `mem2reg` (occ=1) | `op-mismatch(BITCAST.f32 vs CONST.i32)` | `e7aa77938f55f5f15ade`, `fe778cd3700d60fba399` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `ea94eff2a887fd8d1399`, `f6478074a944f5084d46` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `f588b68303832160bcb2`, `f944c50dd8887a467ec3` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `e792265685416b6aeafb`, `f97e440b708631875df2` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(BITCAST.f32)` | `fef1d40bd9980fa9539b` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_166.i32)` | `f7b474a4fcba7d9ea04d` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_8.f32)` | `ea15e46a05a66cb189d4` |
| 1 | `constant_fold_blocks` (occ=3) | `operand-diff(UNDEF.v4f32)` | `e61a29569066f496f182` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f4767fb997a4d1c61f98` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `e52bdc1c7fcd0dccce13` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_8.f32)` | `e3542ac517970bc2a906` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs CONST.i32)` | `f8a82e7a9440e434bb2e` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.v4f32)` | `e5387963171f54906384` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.f32)` | `e64eddb0af6c6a4152c5` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `e3f815494052c40c32f4` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `e607698d90786f2d97d3` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.v4f32)` | `f209bee08ab8b50902b6` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_142.f32)` | `f3d7179792478d739410` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `ede85523f8493c72b35b` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_164.i32)` | `eb06272332077db12365` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_191.f32)` | `fc363e29ce215dd478d3` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `ede9e0a053fd726275ad` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `e44256e496ef67f8e5ae` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 72 |
| `mem2reg` (occ=1) | 12 |
| `coalesce_fifo_attributes` (occ=1) | 5 |
| `conditional_select` (occ=1) | 3 |
| `simplify_nodes` (occ=2) | 3 |
| `DummyModulePass` (occ=1) | 2 |
| `constant_fold_blocks` (occ=3) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 12 | 0 | 12.2% | `████░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 72 | 0 | 73.5% | `████████████████████████` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 3 | 0 | 3.1% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 35 | `LIR-early` | `coalesce_fifo_attributes` (occ=1) | 5 | 0 | 5.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 3 | 0 | 3.1% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 44 | `LIR-late` | `constant_fold_blocks` (occ=3) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 2 | 0 | 2.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 2 | `N` | `e3dc2b11d3d7ce413ec7`, `fbcedc7682dde66a7a06` |
