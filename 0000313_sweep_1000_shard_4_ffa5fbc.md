# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 73/100 (73.0%) | **Diffs:** 27 | **Errors:** 0 | **Elapsed:** 352.74s
**Final-Stage Exact (`all`):** 75/100 (75.0%) | **Benign Pre-Final Shifts:** 2 | **Final-Stage Diffs:** 20

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 3 | 0 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `6f574cdff9e2a085dafc`, `75459c1f64d548662558`, `756d645b49abc819484f` |
| 3 | 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `6cf6a57e365dcb1be983`, `7377d8e4e73e5b93c32c`, `7ca80adcd458d7252e4c` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(AND_i32 vs MOV_IMM_i32)` | `64ee6721ea82f438ef9b`, `7acccd4619f1480aaedd` |
| 2 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(COPY)` | `658a81eb84a8dbc3fdf7`, `6f84f38ede0e4547f908` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i96)` | `66401e436fee782d252d` |
| 1 | 0 | `MaliIC` (occ=2) | `operand-diff(call)` | `6d99fb38b68ff691f247` |
| 1 | 0 | `MaliTripcountTracking` (occ=1) | `line-diff(br i1 %96, label %1246, labe vs br i1 %96, label %1243, labe)` | `78b0e9f08ce9ebb2ecf2` |
| 1 | 1 | `RAGreedy` (occ=1) | `op-mismatch(12 vs 2)` | `7c4b1f5d8fb22ca60cfb` |
| 1 | 1 | `RAGreedy` (occ=1) | `ssa-id-shift(TEX_SINGLE_NOCONV_i128_i64)` | `79795090b6c688c29247` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(FCMP_AND_f32 vs nnan)` | `6f25a187ef3fb56c5aa3` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `68aed6b3c6683b91a429` |
| 1 | 0 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs COPY)` | `7c4446d08e454bd6f2a8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FNEG_f32)` | `6a9aadb8e1745c21dac1` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(CSEL_v2u16)` | `71977d1bfd05d97667a9` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(F32_TO_F16_HX)` | `77abc8e03889715dd3e8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(ICMP_s32)` | `6447f1ad7bbb8fceff46` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `6916c7f6a3ad89159f63` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 renamable $r30, 0, vs STORE_i32 renamable $r30, 0,)` | `725848a852f58e4e63e8` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(LD_PKA_i32)` | `6f9d6f474686bcdd5dc5` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(SWZ_v2i16)` | `79eadfa745aa66601b15` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_PKA_i64)` | `79e62d8fe50008400669` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 15 | 13 |
| `MaliFindBestBlockFragment` (occ=1) | 3 | 0 |
| `ValhallFinalize` (occ=1) | 3 | 3 |
| `RAGreedy` (occ=1) | 2 | 2 |
| `MachineScheduler` (occ=1) | 1 | 1 |
| `MaliIC` (occ=2) | 1 | 0 |
| `MaliTripcountTracking` (occ=1) | 1 | 0 |
| `VirtRegRewriter` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 85 | `NewPM` | `MaliTripcountTracking` (occ=1) | 1 | 0 | 3.7% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 1 | 0 | 3.7% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 101 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 3 | 0 | 11.1% | `█████░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 15 | 13 | 55.6% | `████████████████████████` |
| 166 | `MIR` | `MachineScheduler` (occ=1) | 1 | 1 | 3.7% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 2 | 2 | 7.4% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 168 | `MIR` | `VirtRegRewriter` (occ=1) | 1 | 1 | 3.7% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 195 | `MIR` | `ValhallFinalize` (occ=1) | 3 | 3 | 11.1% | `█████░░░░░░░░░░░░░░░░░░░` |
