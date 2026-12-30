# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 70/100 (70.0%) | **Diffs:** 30 | **Errors:** 0 | **Elapsed:** 360.97s
**Final-Stage Exact (`all`):** 70/100 (70.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 10

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 0 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `ecbe4aa4417b3f806ef4`, `f5f3002b38d0bebcd808`, `f610a4998b37a285dad0` |
| 2 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `e423178a95c8fd284289`, `e64eddb0af6c6a4152c5` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs nnan)` | `f0d7b2d7174dfc6c8596`, `ff0927911dd939835d2a` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `op-mismatch(call vs add)` | `f1304b64f6193ad257f8` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1138, labe vs br i1 %10, label %1133, labe)` | `fa414cbd9256c9e0e37e` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1487, labe vs br i1 %10, label %1488, labe)` | `fc7945e482c5824f4fc9` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1663, labe vs br i1 %10, label %1673, labe)` | `fae7900a802bd0be190f` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %53, label %1069, labe vs br i1 %53, label %1074, labe)` | `eb06272332077db12365` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %87, label %93, label  vs br i1 %87, label %93, label )` | `e3542ac517970bc2a906` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1063, label vs br i1 %9, label %1067, label)` | `ed813059860456842932` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %398, label  vs br i1 %9, label %397, label )` | `f209bee08ab8b50902b6` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %413, label  vs br i1 %9, label %412, label )` | `e55211def7c46274c52d` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fneg vs call)` | `f5eab889e0f432cb6110` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(select vs lshr)` | `ede9e0a053fd726275ad` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(sext vs and)` | `eb104b823a4329b01bc6` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `e3c36a7b33133267f576` |
| 1 | 0 | `MaliIC` (occ=2) | `line-diff(br i1 %9, label %1884, label vs br i1 %9, label %1883, label)` | `e48d5e58dc5ca493a4ee` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(MOV_i32)` | `ec0daac939f90164a7dd` |
| 1 | 1 | `RAGreedy` (occ=1) | `ssa-id-shift(CSEL_u32)` | `ee011b5f4847e49a57b8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FNEG_f32 vs COPY)` | `ede85523f8493c72b35b` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs nsw)` | `e7aa77938f55f5f15ade` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs REG_SEQUENCE)` | `e3f815494052c40c32f4` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `fbcedc7682dde66a7a06` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `e3dc2b11d3d7ce413ec7` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `line-diff(renamable $p24 = COPY killed vs STORE_i96 renamable $p14, 0,)` | `fec8659689ad921fcf08` |
| 1 | 0 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %91, label %1772, labe vs br i1 %91, label %1771, labe)` | `e5a2cea7de1943f7b8cc` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MaliIC` (occ=1) | 14 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 7 | 7 |
| `MaliFindBestBlockFragment` (occ=1) | 4 | 0 |
| `MaliIC` (occ=2) | 1 | 0 |
| `mali-simplifycfg` (occ=2) | 1 | 0 |
| `PostMachineScheduler` (occ=1) | 1 | 1 |
| `RAGreedy` (occ=1) | 1 | 1 |
| `VirtRegRewriter` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 75 | `NewPM` | `MaliIC` (occ=1) | 14 | 0 | 46.7% | `████████████████████████` |
| 76 | `NewPM` | `mali-simplifycfg` (occ=2) | 1 | 0 | 3.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 1 | 0 | 3.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 101 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 4 | 0 | 13.3% | `███████░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 7 | 7 | 23.3% | `████████████░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 1 | 1 | 3.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 168 | `MIR` | `VirtRegRewriter` (occ=1) | 1 | 1 | 3.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 188 | `MIR` | `PostMachineScheduler` (occ=1) | 1 | 1 | 3.3% | `██░░░░░░░░░░░░░░░░░░░░░░` |
