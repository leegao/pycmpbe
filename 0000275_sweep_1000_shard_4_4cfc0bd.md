# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 59/100 (59.0%) | **Diffs:** 41 | **Errors:** 0 | **Elapsed:** 273.87s
**Final-Stage Exact (`all`):** 60/100 (60.0%) | **Benign Pre-Final Shifts:** 1 | **Final-Stage Diffs:** 16

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 0 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `656b31c1b2d0b8607951`, `6a2e8c42ddcbfbbaf249`, `6f84f38ede0e4547f908` |
| 3 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `68f683fe5d551e077fcb`, `7acccd4619f1480aaedd`, `7b0285ab71296c1069e1` |
| 2 | 0 | `MaliFindBestBlock` (occ=1) | `operand-diff(call)` | `6f25a187ef3fb56c5aa3`, `6f9d6f474686bcdd5dc5` |
| 2 | 0 | `MaliIC` (occ=1) | `operand-diff(select)` | `6cbece557f7d54cb1348`, `7ca80adcd458d7252e4c` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `79795090b6c688c29247`, `7c4b1f5d8fb22ca60cfb` |
| 2 | 2 | `ValhallFinalize` (occ=1) | `operand-diff(SWZ_v2i16)` | `641eb70b919c63d084b0`, `79eadfa745aa66601b15` |
| 1 | 0 | `JumpThreadingPass` (occ=1) | `line-diff(br i1 %9, label %1654, label vs br i1 %9, label %1653, label)` | `6c7843a5da970f34230b` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1137, labe vs br i1 %10, label %1135, labe)` | `6a57fd463f19451af5bb` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1381, labe vs br i1 %10, label %1389, labe)` | `7bded6da45674b77ca81` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %41, label %1013, labe vs br i1 %41, label %1017, labe)` | `7d56caf4213c176608c1` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fmul vs select)` | `6cf6a57e365dcb1be983` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(sub vs icmp)` | `78b0e9f08ce9ebb2ecf2` |
| 1 | 0 | `MaliIC` (occ=2) | `op-mismatch(fpext vs select)` | `77abc8e03889715dd3e8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(AND_i32 vs MOV_IMM_i32)` | `64ee6721ea82f438ef9b` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `68aed6b3c6683b91a429` |
| 1 | 0 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs COPY)` | `7c4446d08e454bd6f2a8` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(CSEL_HHHHH_v2u16)` | `6a9aadb8e1745c21dac1` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(CSEL_v2u16)` | `71977d1bfd05d97667a9` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(ICMP_s32)` | `6447f1ad7bbb8fceff46` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(REG_SEQUENCE)` | `7377d8e4e73e5b93c32c` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `6916c7f6a3ad89159f63` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `line-diff(STORE_i32 renamable $r30, 0, vs STORE_i32 renamable $r30, 0,)` | `725848a852f58e4e63e8` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(IADD_u64)` | `7d955cfe5a890973f482` |
| 1 | 1 | `ValhallFinalize` (occ=1) | `operand-diff(MOV_IMM_i32)` | `7de94da00a7a8a238823` |
| 1 | 1 | `ValhallPropagateInputModifiers` (occ=1) | `operand-diff(nnan)` | `6c28748c2adba319670a` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_PKA_i64)` | `79e62d8fe50008400669` |
| 1 | 0 | `conditional_select` (occ=1) | `op-mismatch(26 vs 27)` | `658a81eb84a8dbc3fdf7` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1652, labe vs br i1 %12, label %1654, labe)` | `71cfe3f7c0db6c60b549` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2209, labe vs br i1 %12, label %2211, labe)` | `66fd4747f472d6eb38d0` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2750, labe vs br i1 %12, label %2752, labe)` | `732afd2272525a7dd7ea` |
| 1 | 0 | `remove_dead_code` (occ=1) | `ssa-id-shift(PHI.v3f32)` | `6d99fb38b68ff691f247` |
| 1 | 0 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_5.v2f32)` | `66401e436fee782d252d` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MaliIC` (occ=1) | 11 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 10 | 9 |
| `ValhallFinalize` (occ=1) | 5 | 5 |
| `mali-simplifycfg` (occ=1) | 3 | 0 |
| `DummyModulePass` (occ=1) | 3 | 0 |
| `remove_dead_code` (occ=1) | 2 | 0 |
| `MaliFindBestBlock` (occ=1) | 2 | 0 |
| `conditional_select` (occ=1) | 1 | 0 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 |
| `JumpThreadingPass` (occ=1) | 1 | 0 |
| `MaliIC` (occ=2) | 1 | 0 |
| `VirtRegRewriter` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 2 | 0 | 4.9% | `████░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 1 | 0 | 2.4% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 3 | 0 | 7.3% | `███████░░░░░░░░░░░░░░░░░` |
| 66 | `NewPM` | `mali-simplifycfg` (occ=1) | 3 | 0 | 7.3% | `███████░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 11 | 0 | 26.8% | `████████████████████████` |
| 87 | `NewPM` | `MaliIC` (occ=2) | 1 | 0 | 2.4% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 100 | `NewPM` | `MaliFindBestBlock` (occ=1) | 2 | 0 | 4.9% | `████░░░░░░░░░░░░░░░░░░░░` |
| 108 | `NewPM` | `JumpThreadingPass` (occ=1) | 1 | 0 | 2.4% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 10 | 9 | 24.4% | `██████████████████████░░` |
| 145 | `MIR` | `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 | 2.4% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 168 | `MIR` | `VirtRegRewriter` (occ=1) | 1 | 1 | 2.4% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 195 | `MIR` | `ValhallFinalize` (occ=1) | 5 | 5 | 12.2% | `███████████░░░░░░░░░░░░░` |
