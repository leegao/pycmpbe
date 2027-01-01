# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 99 | **Early-Exit Exact (`all`):** 83/99 (83.8%) | **Diffs:** 16 | **Errors:** 1 | **Elapsed:** 234.13s
**Final-Stage Exact (`all`):** 83/99 (83.8%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 14

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_f32 vs nnan)` | `f0d7b2d7174dfc6c8596`, `fae7900a802bd0be190f`, `ff0927911dd939835d2a` |
| 1 | 0 | `MaliIC` (occ=2) | `line-diff(br i1 %9, label %1492, label vs br i1 %9, label %1493, label)` | `fc7945e482c5824f4fc9` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `operand-diff(MOV_i32)` | `ec0daac939f90164a7dd` |
| 1 | 1 | `RAGreedy` (occ=1) | `ssa-id-shift(CSEL_u32)` | `ee011b5f4847e49a57b8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs LD_ATTR_IMM_CO_v3f32)` | `e48d5e58dc5ca493a4ee` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FNEG_f32 vs COPY)` | `ede85523f8493c72b35b` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs COPY)` | `e3542ac517970bc2a906` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs nsw)` | `e7aa77938f55f5f15ade` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs REG_SEQUENCE)` | `e3f815494052c40c32f4` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(AND_i32)` | `ede9e0a053fd726275ad` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `fbcedc7682dde66a7a06` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `e3dc2b11d3d7ce413ec7` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `line-diff(renamable $p24 = COPY killed vs STORE_i96 renamable $p14, 0,)` | `fec8659689ad921fcf08` |
| 1 | 0 | `mali-simplifycfg` (occ=2) | `line-diff(br i1 %91, label %1772, labe vs br i1 %91, label %1771, labe)` | `e5a2cea7de1943f7b8cc` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 11 | 11 |
| `mali-simplifycfg` (occ=2) | 1 | 0 |
| `PostMachineScheduler` (occ=1) | 1 | 1 |
| `RAGreedy` (occ=1) | 1 | 1 |
| `MaliIC` (occ=2) | 1 | 0 |
| `VirtRegRewriter` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 76 | `NewPM` | `mali-simplifycfg` (occ=2) | 1 | 0 | 6.2% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 1 | 0 | 6.2% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 11 | 11 | 68.8% | `████████████████████████` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 1 | 1 | 6.2% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 168 | `MIR` | `VirtRegRewriter` (occ=1) | 1 | 1 | 6.2% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 188 | `MIR` | `PostMachineScheduler` (occ=1) | 1 | 1 | 6.2% | `██░░░░░░░░░░░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 1 | `ValhallDAGToDAGISel: unhandled LLVM instruction: %N = call i16 @llvm.bifrost.z.emit(float %N, i1` | `ecbe4aa4417b3f806ef4` |
