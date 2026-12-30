# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 162.33s
**Final-Stage Exact (`all`):** 0/100 (0.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 55

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 25 | 25 | `ExpandPostRA` (occ=1) | `op-mismatch(COPY vs MOV_i32)` | `e2f8c2535c9635b888f7`, `e44256e496ef67f8e5ae`, `e473bd978465e36f08f3` |
| 6 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `e607698d90786f2d97d3`, `e7744e5fedd34482e385`, `ecbe4aa4417b3f806ef4` |
| 6 | 6 | `PEI` (occ=1) | `operand-diff(4)` | `e3ac5fb661c5be8a46c1`, `eb5862ea5e6635e501dc`, `f476aaf4764dc68c501e` |
| 4 | 4 | `ValhallInstructionPatcher` (occ=1) | `operand-diff(LD_VAR_IMM_W_XHXX_f32)` | `e61a29569066f496f182`, `eb64b2e8f6a5c309e1a0`, `f3d7179792478d739410` |
| 3 | 3 | `MachineCopyPropagation` (occ=1) | `operand-diff(COPY)` | `fc363e29ce215dd478d3`, `fe778cd3700d60fba399`, `fe9df4207be442bec62b` |
| 3 | 0 | `remove_dead_code` (occ=1) | `ssa-id-shift(PHI.f32)` | `e48d5e58dc5ca493a4ee`, `eb104b823a4329b01bc6`, `fae7900a802bd0be190f` |
| 2 | 0 | `MaliFindBestBlockFragment` (occ=1) | `operand-diff(call)` | `f05d0a849bba7f121691`, `f610a4998b37a285dad0` |
| 1 | 0 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `f8c2007f1b6dc35f3f07` |
| 1 | 0 | `DummyModulePass` (occ=1) | `operand-diff(icmp)` | `eff00a55bd55222b51bc` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1743, labe vs br i1 %13, label %1742, labe)` | `f3637665ac69ee1651e6` |
| 1 | 0 | `GVNPass` (occ=1) | `operand-diff(call)` | `e38b21723218ae202653` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `line-diff(ST_CVT_CO_i128 killed renama vs ST_CVT_CO_i128 renamable $q2)` | `ed39256bce9a0e2e1b76` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `line-diff(renamable $r2 = COPY renamab vs ST_CVT_CO_i128 renamable $q0)` | `eb32526e8bed2632555c` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `line-diff(renamable $r3 = COPY renamab vs ST_CVT_CO_i128 renamable $q0)` | `f8a82e7a9440e434bb2e` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `op-mismatch(COPY vs TEX_SINGLE_CONV_i32_i128)` | `f920e630065ea0ae690b` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `operand-diff(LD_ATTR_IMM_CO_v3f32)` | `e501e7dc817ffa2b1149` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `operand-diff(LD_PKA_i128)` | `ed19f86a460cad81148a` |
| 1 | 1 | `MachineCopyPropagation` (occ=1) | `operand-diff(LD_PKA_i32)` | `e31c9c9a441479dd8498` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1008, labe vs br i1 %10, label %1009, labe)` | `f7e07b58f6041426a021` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1110, labe vs br i1 %10, label %1104, labe)` | `e89a8e2db7e104016681` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1238, labe vs br i1 %10, label %1236, labe)` | `e423178a95c8fd284289` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1321, labe vs br i1 %10, label %1324, labe)` | `f0d7b2d7174dfc6c8596` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1402, labe vs br i1 %10, label %1393, labe)` | `e9f456854fb90c662eaa` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %40, label %280, label vs br i1 %40, label %281, label)` | `ffbcf80e532f9453ce66` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %49, label %214, label vs br i1 %49, label %213, label)` | `f5f3002b38d0bebcd808` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %53, label %1069, labe vs br i1 %53, label %1074, labe)` | `eb06272332077db12365` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1064, label vs br i1 %9, label %1067, label)` | `ed813059860456842932` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fcmp vs fadd)` | `ee011b5f4847e49a57b8` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fmul vs and)` | `f5eab889e0f432cb6110` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(or vs and)` | `ebe45c2491a486f666d8` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `e3c36a7b33133267f576` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(zext vs xor)` | `e792265685416b6aeafb` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(call)` | `fef1d40bd9980fa9539b` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(select)` | `ff0927911dd939835d2a` |
| 1 | 1 | `PEI` (occ=1) | `operand-diff(2)` | `fcf78c0faab705a6ca24` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(CSEL_f32 vs LD_PKA_i32)` | `fe19dd0e73b034fc1b14` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v2f32 vs LD_PKA_i96)` | `f7c8e362ceeedcff0546` |
| 1 | 1 | `PostMachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_PKA_i96)` | `e5387963171f54906384` |
| 1 | 1 | `PostRAMachineSinking` (occ=1) | `operand-diff(COPY)` | `fa9a966717d337b3c550` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(ICMP_u32 vs nsw)` | `e7aa77938f55f5f15ade` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs REG_SEQUENCE)` | `e3f815494052c40c32f4` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs MOV_IMM_i32)` | `ede85523f8493c72b35b` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(nnan)` | `e64eddb0af6c6a4152c5` |
| 1 | 1 | `ValhallPropagateInputModifiers` (occ=1) | `operand-diff(nnan)` | `fec8659689ad921fcf08` |
| 1 | 0 | `conditional_select` (occ=1) | `operand-diff(CONST.i32)` | `f1304b64f6193ad257f8` |
| 1 | 0 | `conditional_select` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `ea59b67abaa0b80ff50c` |
| 1 | 0 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.f32)` | `e5a2cea7de1943f7b8cc` |
| 1 | 0 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.v4f32)` | `f97e440b708631875df2` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(452: ; preds = %213, %599, % vs 452: ; preds = %599, %213)` | `ec0daac939f90164a7dd` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1544, labe vs br i1 %12, label %1546, labe)` | `fa414cbd9256c9e0e37e` |
| 1 | 0 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `e3dc2b11d3d7ce413ec7` |
| 1 | 0 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `f4767fb997a4d1c61f98` |
| 1 | 0 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `e52bdc1c7fcd0dccce13` |
| 1 | 0 | `mem2reg` (occ=1) | `ssa-id-shift(op_8.f32)` | `e3542ac517970bc2a906` |
| 1 | 0 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_126.b32)` | `fbcedc7682dde66a7a06` |
| 1 | 0 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `ede9e0a053fd726275ad` |
| 1 | 0 | `simplify_nodes` (occ=2) | `ssa-id-shift(EXTRACT_0.v4f32)` | `f7150fa8c03090a5800e` |
| 1 | 0 | `simplify_nodes` (occ=2) | `ssa-id-shift(op_5.f32)` | `fc7945e482c5824f4fc9` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `ExpandPostRA` (occ=1) | 25 | 25 |
| `MaliIC` (occ=1) | 16 | 0 |
| `MachineCopyPropagation` (occ=1) | 10 | 10 |
| `DummyModulePass` (occ=1) | 8 | 0 |
| `PEI` (occ=1) | 7 | 7 |
| `mem2reg` (occ=1) | 4 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 4 | 4 |
| `remove_dead_code` (occ=1) | 4 | 0 |
| `ValhallInstructionPatcher` (occ=1) | 4 | 4 |
| `PostMachineScheduler` (occ=1) | 3 | 3 |
| `GVNPass` (occ=1) | 2 | 0 |
| `cse_nodes` (occ=1) | 2 | 0 |
| `conditional_select` (occ=1) | 2 | 0 |
| `mali-simplifycfg` (occ=1) | 2 | 0 |
| `MaliFindBestBlockFragment` (occ=1) | 2 | 0 |
| `simplify_nodes` (occ=2) | 2 | 0 |
| `simplify_nodes` (occ=1) | 1 | 0 |
| `PostRAMachineSinking` (occ=1) | 1 | 1 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 4 | 0 | 4.0% | `████░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 4 | 0 | 4.0% | `████░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 8 | 0 | 8.0% | `████████░░░░░░░░░░░░░░░░` |
| 66 | `NewPM` | `mali-simplifycfg` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 70 | `NewPM` | `GVNPass` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 16 | 0 | 16.0% | `███████████████░░░░░░░░░` |
| 101 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 120 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 4 | 4 | 4.0% | `████░░░░░░░░░░░░░░░░░░░░` |
| 145 | `MIR` | `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 172 | `MIR` | `PostRAMachineSinking` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 175 | `MIR` | `PEI` (occ=1) | 7 | 7 | 7.0% | `███████░░░░░░░░░░░░░░░░░` |
| 179 | `MIR` | `MachineCopyPropagation` (occ=1) | 10 | 10 | 10.0% | `██████████░░░░░░░░░░░░░░` |
| 180 | `MIR` | `ExpandPostRA` (occ=1) | 25 | 25 | 25.0% | `████████████████████████` |
| 181 | `MIR` | `ValhallInstructionPatcher` (occ=1) | 4 | 4 | 4.0% | `████░░░░░░░░░░░░░░░░░░░░` |
| 188 | `MIR` | `PostMachineScheduler` (occ=1) | 3 | 3 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
