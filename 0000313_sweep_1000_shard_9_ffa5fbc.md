# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 99 | **Early-Exit Exact (`all`):** 77/99 (77.8%) | **Diffs:** 22 | **Errors:** 1 | **Elapsed:** 294.48s
**Final-Stage Exact (`all`):** 77/99 (77.8%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 11

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 0 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `e2f8c2535c9635b888f7`, `e7bf7515b9ca9a8d09e4`, `f1a8cb5ed2a301e7fe01` |
| 3 | 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs nnan)` | `f0d7b2d7174dfc6c8596`, `fae7900a802bd0be190f`, `ff0927911dd939835d2a` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %83, label %1846, labe vs %87 = call i16 @llvm.bifrost)` | `faa587744499ab6adb39` |
| 1 | 0 | `MaliFindBestBlockFragment` (occ=1) | `op-mismatch(call vs add)` | `f1304b64f6193ad257f8` |
| 1 | 0 | `MaliIC` (occ=2) | `line-diff(br i1 %9, label %1498, label vs br i1 %9, label %1493, label)` | `fc7945e482c5824f4fc9` |
| 1 | 0 | `MaliIC` (occ=2) | `line-diff(br i1 %9, label %1884, label vs br i1 %9, label %1883, label)` | `e48d5e58dc5ca493a4ee` |
| 1 | 0 | `MaliTripcountTracking` (occ=1) | `line-diff(br i1 %12, label %553, label vs br i1 %12, label %521, label)` | `e3dc2b11d3d7ce413ec7` |
| 1 | 0 | `MaliTripcountTracking` (occ=1) | `line-diff(br i1 %45, label %463, label vs br i1 %45, label %431, label)` | `fbcedc7682dde66a7a06` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(MOV_i32)` | `ec0daac939f90164a7dd` |
| 1 | 1 | `RAGreedy` (occ=1) | `ssa-id-shift(CSEL_u32)` | `ee011b5f4847e49a57b8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FNEG_f32 vs COPY)` | `ede85523f8493c72b35b` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs COPY)` | `e3542ac517970bc2a906` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs nsw)` | `e7aa77938f55f5f15ade` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs REG_SEQUENCE)` | `e3f815494052c40c32f4` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(AND_i32)` | `ede9e0a053fd726275ad` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `line-diff(renamable $p24 = COPY killed vs STORE_i96 renamable $p14, 0,)` | `fec8659689ad921fcf08` |
| 1 | 0 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %91, label %1772, labe vs br i1 %91, label %1771, labe)` | `e5a2cea7de1943f7b8cc` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 8 | 8 |
| `MaliFindBestBlockFragment` (occ=1) | 6 | 0 |
| `MaliTripcountTracking` (occ=1) | 2 | 0 |
| `MaliIC` (occ=2) | 2 | 0 |
| `mali-simplifycfg` (occ=2) | 1 | 0 |
| `PostMachineScheduler` (occ=1) | 1 | 1 |
| `RAGreedy` (occ=1) | 1 | 1 |
| `VirtRegRewriter` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 76 | `NewPM` | `mali-simplifycfg` (occ=2) | 1 | 0 | 4.5% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 85 | `NewPM` | `MaliTripcountTracking` (occ=1) | 2 | 0 | 9.1% | `██████░░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 2 | 0 | 9.1% | `██████░░░░░░░░░░░░░░░░░░` |
| 101 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 6 | 0 | 27.3% | `██████████████████░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 8 | 8 | 36.4% | `████████████████████████` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 1 | 1 | 4.5% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 168 | `MIR` | `VirtRegRewriter` (occ=1) | 1 | 1 | 4.5% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 188 | `MIR` | `PostMachineScheduler` (occ=1) | 1 | 1 | 4.5% | `███░░░░░░░░░░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = call i16 @llvm.bifrost.z.emit(float %N, i1` | `ecbe4aa4417b3f806ef4` |
