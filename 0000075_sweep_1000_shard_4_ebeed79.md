# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 99 | **Early-Exit Exact (`all`):** 0/99 (0.0%) | **Diffs:** 99 | **Errors:** 1 | **Elapsed:** 184.95s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 26 | `MaliInvariantContract` (occ=1) | `operand-diff(call)` | `6447f1ad7bbb8fceff46`, `64b5c61c35961e29aa58`, `64d2f14ae4a29a2d2c5f` |
| 21 | `MaliIncreaseAlignment` (occ=1) | `crash(NameError: name 'fbb_changed' is not defined)` | `634851db1101392a34c9`, `63f9debb1e3cdead4198`, `641eb70b919c63d084b0` |
| 3 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `6c6a323999430bb0b91e`, `7acccd4619f1480aaedd`, `7b0285ab71296c1069e1` |
| 3 | `MaliFindBestBlock` (occ=1) | `operand-diff(call)` | `64ad3ee889aa1faf47f9`, `6f9d6f474686bcdd5dc5`, `7e1b98085509b1c69496` |
| 3 | `cse_nodes` (occ=1) | `operand-diff(EXTRACT_0.f32)` | `6f84f38ede0e4547f908`, `71977d1bfd05d97667a9`, `79795090b6c688c29247` |
| 2 | `MaliIC` (occ=1) | `operand-diff(call)` | `6c0ef00035367ac5ebd0`, `7c5177685db9babc29fd` |
| 2 | `MaliInvariantContract` (occ=1) | `operand-diff(fcmp)` | `762faadcd9af4148d5f8`, `7c0d0d8eea26101e8a52` |
| 2 | `cse_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs op_191.v4f32)` | `656b31c1b2d0b8607951`, `7c4b1f5d8fb22ca60cfb` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `6cbece557f7d54cb1348` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(shufflevector)` | `6a57fd463f19451af5bb` |
| 1 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %2006, labe vs br i1 %10, label %1986, labe)` | `7b05f36048769354fba8` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %101, label %144, labe vs %106 = call i16 @llvm.bifros)` | `6c20d3a15a6c60bfd0f9` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %15, label %33, label  vs %16 = call i16 @llvm.bifrost)` | `6da23e40a05bcf2ef6d8` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %23, label %115, label vs %27 = call i16 @llvm.bifrost)` | `75459c1f64d548662558` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %41, label %57, label  vs %42 = call i16 @llvm.bifrost)` | `79eadfa745aa66601b15` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %46, label %58, label  vs %47 = call i16 @llvm.bifrost)` | `6fbced82a4ac2042ebe0` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %53, label %76, label  vs %56 = call i16 @llvm.bifrost)` | `68637cf347af121f452c` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %68, label %117, label vs %73 = call i16 @llvm.bifrost)` | `68f683fe5d551e077fcb` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %72, label %182, label vs %77 = call i16 @llvm.bifrost)` | `756d645b49abc819484f` |
| 1 | `MaliFindBestBlockFragment` (occ=1) | `line-diff(br i1 %84, label %221, label vs %89 = call i16 @llvm.bifrost)` | `6f574cdff9e2a085dafc` |
| 1 | `MaliIC` (occ=1) | `line-diff(br i1 %41, label %1016, labe vs br i1 %41, label %1017, labe)` | `7d56caf4213c176608c1` |
| 1 | `MaliIC` (occ=1) | `op-mismatch(call vs extractelement)` | `748f6c4ad3cbac4cd57e` |
| 1 | `MaliIC` (occ=1) | `operand-diff(extractelement)` | `67aa490470dcc7618d43` |
| 1 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `6916c7f6a3ad89159f63` |
| 1 | `MaliPRE` (occ=1) | `line-diff(br i1 %88, label %2074, labe vs br i1 %88, label %2075, labe)` | `6d990427b069515961cd` |
| 1 | `conditional_select` (occ=1) | `operand-diff(CONST.i32)` | `7d955cfe5a890973f482` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(ICMP.b32)` | `732afd2272525a7dd7ea` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `6c7843a5da970f34230b` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `7de94da00a7a8a238823` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `66401e436fee782d252d` |
| 1 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `7377d8e4e73e5b93c32c` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %1652, labe vs br i1 %12, label %1654, labe)` | `71cfe3f7c0db6c60b549` |
| 1 | `mali-simplifycfg` (occ=1) | `line-diff(br i1 %12, label %2209, labe vs br i1 %12, label %2211, labe)` | `66fd4747f472d6eb38d0` |
| 1 | `mali-sink-eos-intrinsics` (occ=1) | `line-diff(call void @llvm.bifrost.blen vs %176 = call i64 @llvm.bifros)` | `76f072c78da10d1eba7b` |
| 1 | `mali-sink-eos-intrinsics` (occ=1) | `line-diff(call void @llvm.bifrost.blen vs %265 = call i64 @llvm.bifros)` | `7d1b1cac266f08f28eab` |
| 1 | `mali-sink-eos-intrinsics` (occ=1) | `line-diff(call void @llvm.bifrost.blen vs %301 = call i64 @llvm.bifros)` | `66a8f679bea358e58940` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `64ee6721ea82f438ef9b` |
| 1 | `remove_dead_code` (occ=1) | `op-mismatch(25 vs EXTRACT_0.v2f32)` | `658a81eb84a8dbc3fdf7` |
| 1 | `remove_dead_code` (occ=1) | `op-mismatch(PHI.v4f32 vs PHI.v3f32)` | `6d99fb38b68ff691f247` |
| 1 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_5.f32)` | `6a2e8c42ddcbfbbaf249` |
| 1 | `shrink_phis` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `6a9aadb8e1745c21dac1` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs CONST.f32)` | `6c1e80cca83d638a14ec` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(EXTRACT_0.v4f32 vs CONST.f32)` | `6cf6a57e365dcb1be983` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(AND.i32)` | `7ca80adcd458d7252e4c` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `6f25a187ef3fb56c5aa3` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `MaliInvariantContract` (occ=1) | 28 |
| `MaliIncreaseAlignment` (occ=1) | 21 |
| `MaliFindBestBlockFragment` (occ=1) | 9 |
| `cse_nodes` (occ=1) | 7 |
| `MaliIC` (occ=1) | 6 |
| `DummyModulePass` (occ=1) | 5 |
| `simplify_nodes` (occ=1) | 4 |
| `MaliFindBestBlock` (occ=1) | 3 |
| `remove_dead_code` (occ=1) | 3 |
| `mali-sink-eos-intrinsics` (occ=1) | 3 |
| `conditional_select` (occ=1) | 3 |
| `mali-simplifycfg` (occ=1) | 2 |
| `mem2reg` (occ=1) | 1 |
| `shrink_phis` (occ=1) | 1 |
| `MaliPRE` (occ=1) | 1 |
| `inline_functions` (occ=1) | 1 |
| `GVNPass` (occ=1) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 8 | `LIR-early` | `shrink_phis` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 4 | 0 | 4.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 7 | 0 | 7.1% | `██████░░░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 5 | 0 | 5.1% | `████░░░░░░░░░░░░░░░░░░░░` |
| 64 | `NewPM` | `mali-simplifycfg` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 67 | `NewPM` | `GVNPass` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 68 | `NewPM` | `MaliInvariantContract` (occ=1) | 28 | 0 | 28.3% | `████████████████████████` |
| 71 | `NewPM` | `MaliIC` (occ=1) | 6 | 0 | 6.1% | `█████░░░░░░░░░░░░░░░░░░░` |
| 85 | `NewPM` | `mali-sink-eos-intrinsics` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 88 | `NewPM` | `MaliFindBestBlock` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 89 | `NewPM` | `MaliFindBestBlockFragment` (occ=1) | 9 | 0 | 9.1% | `████████░░░░░░░░░░░░░░░░` |
| 92 | `NewPM` | `MaliIncreaseAlignment` (occ=1) | 21 | 0 | 21.2% | `██████████████████░░░░░░` |
| ? | `unknown` | `MaliPRE` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 1 | `N` | `78b0e9f08ce9ebb2ecf2` |
