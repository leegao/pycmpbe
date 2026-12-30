# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 325.91s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 27 | `MaliInvariantContract` (occ=1) | `operand-diff(call)` | `e3ac5fb661c5be8a46c1`, `e3c36a7b33133267f576`, `e423178a95c8fd284289` |
| 22 | `MaliIncreaseAlignment` (occ=1) | `crash(NameError: name 'fbb_changed' is not defined)` | `e3f815494052c40c32f4`, `e501e7dc817ffa2b1149`, `e5387963171f54906384` |
| 6 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `e607698d90786f2d97d3`, `e7744e5fedd34482e385`, `ecbe4aa4417b3f806ef4` |
| 3 | `remove_dead_code` (occ=1) | `ssa-id-shift(PHI.f32)` | `e48d5e58dc5ca493a4ee`, `eb104b823a4329b01bc6`, `fae7900a802bd0be190f` |
| 2 | `MaliFindBestBlock` (occ=1) | `operand-diff(call)` | `e473bd978465e36f08f3`, `ed19f86a460cad81148a` |
| 2 | `MaliFindBestBlockFragment` (occ=1) | `op-mismatch(call vs fmul)` | `ec009b74db23be613927`, `fc363e29ce215dd478d3` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `f8c2007f1b6dc35f3f07` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(icmp)` | `eff00a55bd55222b51bc` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1743, labe vs br i1 %13, label %1742, labe)` | `f3637665ac69ee1651e6` |
| 1 | `GVNPass` (occ=1) | `operand-diff(call)` | `e38b21723218ae202653` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %113, label %215, labe vs %174 = call i16 @llvm.bifros)` | `ed251f205795bc959dcf` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %115, label %237, labe vs %120 = call i16 @llvm.bifros)` | `f1a8cb5ed2a301e7fe01` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %115, label %256, labe vs %120 = call i16 @llvm.bifros)` | `e7bf7515b9ca9a8d09e4` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %141, label %251, labe vs %146 = call i16 @llvm.bifros)` | `ff62e97687f9959e63c7` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %48, label %60, label  vs %49 = call i16 @llvm.bifrost)` | `e920d666a2007831802d` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %61, label %137, label vs %74 = call i16 @llvm.bifrost)` | `ea15e46a05a66cb189d4` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %83, label %1846, labe vs %87 = call i16 @llvm.bifrost)` | `faa587744499ab6adb39` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %85, label %109, label vs %89 = call i16 @llvm.bifrost)` | `e44256e496ef67f8e5ae` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %95, label %229, label vs %100 = call i16 @llvm.bifros)` | `e2f8c2535c9635b888f7` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `op-mismatch(extractelement vs fneg)` | `fec8659689ad921fcf08` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `op-mismatch(fmul vs and)` | `f6478074a944f5084d46` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %40, label %280, label vs br i1 %40, label %281, label)` | `ffbcf80e532f9453ce66` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %49, label %214, label vs br i1 %49, label %213, label)` | `f5f3002b38d0bebcd808` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %53, label %1069, labe vs br i1 %53, label %1074, labe)` | `eb06272332077db12365` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1064, label vs br i1 %9, label %1067, label)` | `ed813059860456842932` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(or vs and)` | `ebe45c2491a486f666d8` |
| 1 | `MaliIC` (occ=1) | `operand-diff(call)` | `fef1d40bd9980fa9539b` |
| 1 | `MaliInvariantContract` (occ=1) | `operand-diff(fcmp)` | `e31c9c9a441479dd8498` |
| 1 | `MaliPRE` (occ=1) | `line-diff(br i1 %52, label %1234, labe vs br i1 %52, label %1235, labe)` | `f610a4998b37a285dad0` |
| 1 | `conditional_select` (occ=1) | `operand-diff(CONST.i32)` | `f1304b64f6193ad257f8` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `ea59b67abaa0b80ff50c` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.f32)` | `e5a2cea7de1943f7b8cc` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v4f32)` | `f97e440b708631875df2` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(452: ; preds = %213, %599, % vs 452: ; preds = %599, %213)` | `ec0daac939f90164a7dd` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1544, labe vs br i1 %12, label %1546, labe)` | `fa414cbd9256c9e0e37e` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `e3dc2b11d3d7ce413ec7` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f4767fb997a4d1c61f98` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `e52bdc1c7fcd0dccce13` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_8.f32)` | `e3542ac517970bc2a906` |
| 1 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_126.b32)` | `fbcedc7682dde66a7a06` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `ede9e0a053fd726275ad` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v4f32)` | `f7150fa8c03090a5800e` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(op_5.f32)` | `fc7945e482c5824f4fc9` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliInvariantContract` (occ=1) | 28 |
| `MaliIncreaseAlignment` (occ=1) | 22 |
| `MaliFindBestBlockFragment` (occ=1) | 14 |
| `DummyModulePass` (occ=1) | 8 |
| `MaliIC` (occ=1) | 6 |
| `mem2reg` (occ=1) | 4 |
| `remove_dead_code` (occ=1) | 4 |
| `GVNPass` (occ=1) | 2 |
| `MaliFindBestBlock` (occ=1) | 2 |
| `cse_nodes` (occ=1) | 2 |
| `conditional_select` (occ=1) | 2 |
| `mali-simplifycfg` (occ=1) | 2 |
| `simplify_nodes` (occ=2) | 2 |
| `simplify_nodes` (occ=1) | 1 |
| `MaliPRE` (occ=1) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 4 | 0 | 4.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 4 | 0 | 4.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 8 | 0 | 8.0% | `███████░░░░░░░░░░░░░░░░░` |
| 64 | `NewPM` | `mali-simplifycfg` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 67 | `NewPM` | `GVNPass` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 68 | `NewPM` | `MaliInvariantContract` (occ=1) | 28 | 0 | 28.0% | `████████████████████████` |
| 71 | `NewPM` | `MaliIC` (occ=1) | 6 | 0 | 6.0% | `█████░░░░░░░░░░░░░░░░░░░` |
| 88 | `NewPM` | `MaliFindBestBlock` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 89 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 14 | 0 | 14.0% | `████████████░░░░░░░░░░░░` |
| 92 | `NewPM` | `MaliIncreaseAlignment` (occ=1) | 22 | 0 | 22.0% | `███████████████████░░░░░` |
| ? | `unknown` | `MaliPRE` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
