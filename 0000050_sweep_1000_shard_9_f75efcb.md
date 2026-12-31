# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 81.12s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 12 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `e2f8c2535c9635b888f7`, `e55e80301cfd68bd2328`, `e920d666a2007831802d` |
| 9 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `e423178a95c8fd284289`, `eb32526e8bed2632555c`, `eb64b2e8f6a5c309e1a0` |
| 9 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `e3c36a7b33133267f576`, `e7744e5fedd34482e385`, `eb104b823a4329b01bc6` |
| 8 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `e5387963171f54906384`, `e61a29569066f496f182`, `ea15e46a05a66cb189d4` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `e3ac5fb661c5be8a46c1`, `e7aa77938f55f5f15ade`, `eff00a55bd55222b51bc` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `e48d5e58dc5ca493a4ee`, `e7bf7515b9ca9a8d09e4`, `ea59b67abaa0b80ff50c` |
| 5 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `eb5862ea5e6635e501dc`, `f0d7b2d7174dfc6c8596`, `fa414cbd9256c9e0e37e` |
| 4 | `coalesce_fifo_attributes` (occ=1) | `operand-diff(SYMBOL.p1.ptr32)` | `e38b21723218ae202653`, `e501e7dc817ffa2b1149`, `f301b6e1126e165516bb` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `e607698d90786f2d97d3`, `eb06272332077db12365`, `ed813059860456842932` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `e89a8e2db7e104016681`, `e9f456854fb90c662eaa`, `f36b8216aeac00ff9f69` |
| 3 | `coalesce_fifo_attributes` (occ=1) | `ssa-id-shift(PHI.f32)` | `e31c9c9a441479dd8498`, `e473bd978465e36f08f3`, `ed19f86a460cad81148a` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `e5a2cea7de1943f7b8cc`, `ea94eff2a887fd8d1399`, `faa587744499ab6adb39` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `e55211def7c46274c52d`, `f5eab889e0f432cb6110`, `fe9df4207be442bec62b` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `f588b68303832160bcb2`, `f944c50dd8887a467ec3` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `e792265685416b6aeafb`, `f97e440b708631875df2` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `e3f815494052c40c32f4`, `fa9a966717d337b3c550` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `e3dc2b11d3d7ce413ec7` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f4767fb997a4d1c61f98` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `e52bdc1c7fcd0dccce13` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_8.f32)` | `e3542ac517970bc2a906` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs CONST.i32)` | `f8a82e7a9440e434bb2e` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.f32)` | `e64eddb0af6c6a4152c5` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.v4f32)` | `f209bee08ab8b50902b6` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_142.f32)` | `f3d7179792478d739410` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `ede85523f8493c72b35b` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_164.i32)` | `fec8659689ad921fcf08` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_191.f32)` | `fc363e29ce215dd478d3` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `ede9e0a053fd726275ad` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `e44256e496ef67f8e5ae` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v4f32)` | `f7150fa8c03090a5800e` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 80 |
| `DummyModulePass` (occ=1) | 8 |
| `coalesce_fifo_attributes` (occ=1) | 7 |
| `mem2reg` (occ=1) | 4 |
| `simplify_nodes` (occ=2) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 4 | 0 | 4.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 80 | 0 | 80.0% | `████████████████████████` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 35 | `LIR-early` | `coalesce_fifo_attributes` (occ=1) | 7 | 0 | 7.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 8 | 0 | 8.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
