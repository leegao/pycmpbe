# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 68/100 (68.0%) | **Diffs:** 32 | **Errors:** 0 | **Elapsed:** 348.83s
**Final-Stage Exact (`all`):** 68/100 (68.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 6

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 0 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `ecbe4aa4417b3f806ef4`, `f05d0a849bba7f121691`, `f5f3002b38d0bebcd808` |
| 3 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `e607698d90786f2d97d3`, `e7744e5fedd34482e385`, `eff00a55bd55222b51bc` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `op-mismatch(call vs lshr)` | `f1304b64f6193ad257f8` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1108, labe vs br i1 %10, label %1104, labe)` | `e89a8e2db7e104016681` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1138, labe vs br i1 %10, label %1133, labe)` | `fa414cbd9256c9e0e37e` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1237, labe vs br i1 %10, label %1239, labe)` | `ff0927911dd939835d2a` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1489, labe vs br i1 %10, label %1488, labe)` | `fc7945e482c5824f4fc9` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %40, label %280, label vs br i1 %40, label %281, label)` | `ffbcf80e532f9453ce66` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %45, label %431, label vs br i1 %45, label %430, label)` | `fbcedc7682dde66a7a06` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %53, label %1069, labe vs br i1 %53, label %1074, labe)` | `eb06272332077db12365` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %8, label %507, label  vs br i1 %8, label %506, label )` | `e3dc2b11d3d7ce413ec7` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %87, label %93, label  vs br i1 %87, label %93, label )` | `e3542ac517970bc2a906` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1063, label vs br i1 %9, label %1067, label)` | `ed813059860456842932` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(select vs lshr)` | `ede9e0a053fd726275ad` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(sext vs and)` | `eb104b823a4329b01bc6` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(zext vs xor)` | `e792265685416b6aeafb` |
| 1 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(select)` | `fec8659689ad921fcf08` |
| 1 | 0 | `MaliIC` (occ=2) | `op-mismatch(fpext vs select)` | `f0d7b2d7174dfc6c8596` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(MOV_i32)` | `ec0daac939f90164a7dd` |
| 1 | 1 | `RAGreedy` (occ=1) | `ssa-id-shift(CSEL_u32)` | `ee011b5f4847e49a57b8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FNEG_f32 vs COPY)` | `ede85523f8493c72b35b` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs nsw)` | `e7aa77938f55f5f15ade` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs REG_SEQUENCE)` | `e3f815494052c40c32f4` |
| 1 | 1 | `ValhallGlobalConstProp` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_u32)` | `f97e440b708631875df2` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2322, labe vs br i1 %12, label %2324, labe)` | `fae7900a802bd0be190f` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2548, labe vs br i1 %12, label %2550, labe)` | `e48d5e58dc5ca493a4ee` |
| 1 | 0 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %91, label %1772, labe vs br i1 %91, label %1771, labe)` | `e5a2cea7de1943f7b8cc` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MaliIC` (occ=1) | 14 | 0 |
| `MaliFindBestBlockFragment` (occ=1) | 5 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 3 | 3 |
| `DummyModulePass` (occ=1) | 3 | 0 |
| `mali-simplifycfg` (occ=1) | 2 | 0 |
| `mali-simplifycfg` (occ=2) | 1 | 0 |
| `PostMachineScheduler` (occ=1) | 1 | 1 |
| `RAGreedy` (occ=1) | 1 | 1 |
| `MaliIC` (occ=2) | 1 | 0 |
| `ValhallGlobalConstProp` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 3 | 0 | 9.4% | `█████░░░░░░░░░░░░░░░░░░░` |
| 66 | `NewPM` | `mali-simplifycfg` (occ=1) | 2 | 0 | 6.2% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 14 | 0 | 43.8% | `████████████████████████` |
| 76 | `NewPM` | `mali-simplifycfg` (occ=2) | 1 | 0 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 1 | 0 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 101 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 5 | 0 | 15.6% | `█████████░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 3 | 3 | 9.4% | `█████░░░░░░░░░░░░░░░░░░░` |
| 151 | `MIR` | `ValhallGlobalConstProp` (occ=1) | 1 | 1 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 1 | 1 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 188 | `MIR` | `PostMachineScheduler` (occ=1) | 1 | 1 | 3.1% | `██░░░░░░░░░░░░░░░░░░░░░░` |
