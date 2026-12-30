# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 261.47s
**Final-Stage Exact (`all`):** 0/100 (0.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 57

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 6 | 6 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v4f32)` | `65e0605af321304e89dc`, `68637cf347af121f452c`, `6c20d3a15a6c60bfd0f9` |
| 4 | 4 | `ExpandPostRA` (occ=1) | `op-mismatch(COPY vs MOV_i32)` | `68f683fe5d551e077fcb`, `6da23e40a05bcf2ef6d8`, `6fbced82a4ac2042ebe0` |
| 4 | 4 | `MachineScheduler` (occ=1) | `op-mismatch(COPY vs LEA_ATTR_IMM)` | `64d2f14ae4a29a2d2c5f`, `6f0c1875bf375e7acee7`, `725848a852f58e4e63e8` |
| 3 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `6c6a323999430bb0b91e`, `7acccd4619f1480aaedd`, `7b0285ab71296c1069e1` |
| 3 | 3 | `MachineScheduler` (occ=1) | `operand-diff(LEA_ATTR_IMM)` | `64b5c61c35961e29aa58`, `783e4856641b163c5a78`, `79e62d8fe50008400669` |
| 3 | 3 | `MachineScheduler` (occ=1) | `operand-diff(nnan)` | `6d9ffab1e4d462dd58b1`, `74c67cc8c7e85b53320d`, `7c0d0d8eea26101e8a52` |
| 3 | 0 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.f32)` | `6f84f38ede0e4547f908`, `71977d1bfd05d97667a9`, `79795090b6c688c29247` |
| 2 | 0 | `MaliIC` (occ=1) | `op-mismatch(call vs and)` | `7108b2a00f9f3b6a320c`, `7584babbb68bc1deaf8a` |
| 2 | 0 | `MaliIC` (occ=1) | `operand-diff(call)` | `6c0ef00035367ac5ebd0`, `7c5177685db9babc29fd` |
| 2 | 2 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i64)` | `634851db1101392a34c9`, `6c9ba01c9731fcf4c819` |
| 2 | 2 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i32)` | `692b0f63ee3882f47318`, `78061d30f82eb7ee95ad` |
| 2 | 2 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v2f32)` | `63f9debb1e3cdead4198`, `7d1b1cac266f08f28eab` |
| 2 | 0 | `cse_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs op_191.v4f32)` | `656b31c1b2d0b8607951`, `7c4b1f5d8fb22ca60cfb` |
| 1 | 0 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `6cbece557f7d54cb1348` |
| 1 | 0 | `DummyModulePass` (occ=1) | `operand-diff(shufflevector)` | `6a57fd463f19451af5bb` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %2006, labe vs br i1 %10, label %1986, labe)` | `7b05f36048769354fba8` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v2f32 vs COPY)` | `7e1b98085509b1c69496` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v2f32 vs nnan)` | `64ad3ee889aa1faf47f9` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs LD_ATTR_IMM_CO_v4f32)` | `70199d46c14dd865bbf0` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs LD_PKA_i64)` | `7dc4a34a600d9d94968b` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs nnan)` | `762faadcd9af4148d5f8` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LEA_ATTR_IMM vs LD_PKA_i32)` | `7088ecc5867516c21322` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_ATTR_IMM_CO_v2f32)` | `6bd345c3492badbbc99c` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_PKA_i32)` | `6a316a8516697c77e1c3` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `7550dbd0ae3f8eeec0b3` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LEA_ATTR_IMM)` | `73937e1650984c83a5b6` |
| 1 | 1 | `MachineScheduler` (occ=1) | `operand-diff(COPY)` | `7bded6da45674b77ca81` |
| 1 | 1 | `MachineScheduler` (occ=1) | `ssa-id-shift(COPY)` | `6ca555b6efa7e2e8bfc3` |
| 1 | 0 | `MaliFindBestBlock` (occ=1) | `operand-diff(call)` | `6f9d6f474686bcdd5dc5` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1110, labe vs br i1 %10, label %1109, labe)` | `68aed6b3c6683b91a429` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1119, labe vs br i1 %10, label %1120, labe)` | `77abc8e03889715dd3e8` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1222, labe vs br i1 %10, label %1217, labe)` | `6978332dbc09bdb23f11` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1380, labe vs br i1 %10, label %1379, labe)` | `7c4446d08e454bd6f2a8` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %41, label %1013, labe vs br i1 %41, label %1017, labe)` | `7d56caf4213c176608c1` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %75, label %1640, labe vs br i1 %75, label %1642, labe)` | `6d990427b069515961cd` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(select vs and)` | `6447f1ad7bbb8fceff46` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(select vs fmul)` | `6e94d979babcf8563dae` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(extractelement)` | `67aa490470dcc7618d43` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(%159:gp128regs = LD_PKA_i128 vs BRANCH %157:gpregs, 0, %bb.6)` | `77f4323bbabdb6c1f9e7` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Frame Objects:)` | `641eb70b919c63d084b0` |
| 1 | 1 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Frame Objects:)` | `6c35e7333aea9e7e633b` |
| 1 | 1 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i128)` | `76209242e221911bc0a4` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_HX_v2i16 vs LOAD_i32)` | `71d604b88e3ea5dfb11a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs LD_VAR_IMM_W_v4f32)` | `6916c7f6a3ad89159f63` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(CSEL_v2u16)` | `74fd28091db1ae37655a` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `66a8f679bea358e58940` |
| 1 | 1 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_f32)` | `667915604e494474a15a` |
| 1 | 1 | `ValhallPropagateInputModifiers` (occ=1) | `operand-diff(nnan)` | `6c28748c2adba319670a` |
| 1 | 1 | `ValhallTexCombine` (occ=1) | `op-mismatch(MOV_IMM_i32 vs TEX_SINGLE_CONV_i32_i64)` | `71d345250feb76b5417f` |
| 1 | 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i32_i64)` | `79eadfa745aa66601b15` |
| 1 | 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i64_i64)` | `6442e5f5eb97d70bb82a` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_PKA_i32)` | `756da3f439d88afdb3d5` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_v3f32)` | `679a0a5e23341ae7afcb` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_XH_f32)` | `7a56144f26ca56a1dae2` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(LD_VAR_SPECIAL_W_f32)` | `6f3132a8918f1958d80f` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(TEX_SINGLE_CONV_i128_i64)` | `75459c1f64d548662558` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(TEX_SINGLE_NOCONV_i128_i96)` | `748f6c4ad3cbac4cd57e` |
| 1 | 0 | `conditional_select` (occ=1) | `operand-diff(CONST.i32)` | `7d955cfe5a890973f482` |
| 1 | 0 | `conditional_select` (occ=1) | `ssa-id-shift(ICMP.b32)` | `732afd2272525a7dd7ea` |
| 1 | 0 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `6c7843a5da970f34230b` |
| 1 | 0 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `7de94da00a7a8a238823` |
| 1 | 0 | `cse_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `66401e436fee782d252d` |
| 1 | 0 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `7377d8e4e73e5b93c32c` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1652, labe vs br i1 %12, label %1654, labe)` | `71cfe3f7c0db6c60b549` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2209, labe vs br i1 %12, label %2211, labe)` | `66fd4747f472d6eb38d0` |
| 1 | 0 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `64ee6721ea82f438ef9b` |
| 1 | 0 | `remove_dead_code` (occ=1) | `op-mismatch(25 vs EXTRACT_0.v2f32)` | `658a81eb84a8dbc3fdf7` |
| 1 | 0 | `remove_dead_code` (occ=1) | `op-mismatch(PHI.v4f32 vs PHI.v3f32)` | `6d99fb38b68ff691f247` |
| 1 | 0 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_5.f32)` | `6a2e8c42ddcbfbbaf249` |
| 1 | 0 | `shrink_phis` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `6a9aadb8e1745c21dac1` |
| 1 | 0 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs CONST.f32)` | `6c1e80cca83d638a14ec` |
| 1 | 0 | `simplify_nodes` (occ=1) | `op-mismatch(EXTRACT_0.v4f32 vs CONST.f32)` | `6cf6a57e365dcb1be983` |
| 1 | 0 | `simplify_nodes` (occ=1) | `ssa-id-shift(AND.i32)` | `7ca80adcd458d7252e4c` |
| 1 | 0 | `simplify_nodes` (occ=1) | `ssa-id-shift(ICMP.b32)` | `78b0e9f08ce9ebb2ecf2` |
| 1 | 0 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `6f25a187ef3fb56c5aa3` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MachineScheduler` (occ=1) | 22 | 22 |
| `VirtRegRewriter` (occ=1) | 14 | 14 |
| `MaliIC` (occ=1) | 13 | 0 |
| `cse_nodes` (occ=1) | 7 | 0 |
| `RAGreedy` (occ=1) | 6 | 6 |
| `DummyModulePass` (occ=1) | 5 | 0 |
| `simplify_nodes` (occ=1) | 5 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 4 | 4 |
| `ExpandPostRA` (occ=1) | 4 | 4 |
| `ValhallTexCombine` (occ=1) | 3 | 3 |
| `remove_dead_code` (occ=1) | 3 | 0 |
| `conditional_select` (occ=1) | 3 | 0 |
| `PostMachineScheduler` (occ=1) | 2 | 2 |
| `mali-simplifycfg` (occ=1) | 2 | 0 |
| `mem2reg` (occ=1) | 1 | 0 |
| `ValhallInstructionPatcher` (occ=1) | 1 | 1 |
| `shrink_phis` (occ=1) | 1 | 0 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 |
| `MaliFindBestBlock` (occ=1) | 1 | 0 |
| `inline_functions` (occ=1) | 1 | 0 |
| `GVNPass` (occ=1) | 1 | 0 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 8 | `LIR-early` | `shrink_phis` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 5 | 0 | 5.0% | `█████░░░░░░░░░░░░░░░░░░░` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 7 | 0 | 7.0% | `████████░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 5 | 0 | 5.0% | `█████░░░░░░░░░░░░░░░░░░░` |
| 66 | `NewPM` | `mali-simplifycfg` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 70 | `NewPM` | `GVNPass` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 13 | 0 | 13.0% | `██████████████░░░░░░░░░░` |
| 100 | `NewPM` | `MaliFindBestBlock` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 4 | 4 | 4.0% | `████░░░░░░░░░░░░░░░░░░░░` |
| 138 | `MIR` | `ValhallTexCombine` (occ=1) | 3 | 3 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 145 | `MIR` | `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 166 | `MIR` | `MachineScheduler` (occ=1) | 22 | 22 | 22.0% | `████████████████████████` |
| 167 | `MIR` | `RAGreedy` (occ=1) | 6 | 6 | 6.0% | `███████░░░░░░░░░░░░░░░░░` |
| 168 | `MIR` | `VirtRegRewriter` (occ=1) | 14 | 14 | 14.0% | `███████████████░░░░░░░░░` |
| 180 | `MIR` | `ExpandPostRA` (occ=1) | 4 | 4 | 4.0% | `████░░░░░░░░░░░░░░░░░░░░` |
| 181 | `MIR` | `ValhallInstructionPatcher` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 188 | `MIR` | `PostMachineScheduler` (occ=1) | 2 | 2 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
