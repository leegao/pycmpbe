# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`all`):** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 167.06s
**Final-Stage Exact (`all`):** 0/100 (0.0%) | **Benign Pre-Final Shifts:** 0 | **Final-Stage Diffs:** 50

## First-Divergence Clusters

| Count | Final-Diff | Pass (occ) | Signature | Example Shaders |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 4 | `MachineScheduler` (occ=1) | `operand-diff(nnan)` | `10ebaa532fa40d99aafd`, `14cb613f60f5879154b0`, `1638938b019d20230459` |
| 3 | 3 | `ValhallGlobalConstProp` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_f32)` | `0182716255f1b0acbad9`, `0ae5aec75c7b9f9a0a32`, `0f602884b6284ecdbb0a` |
| 2 | 0 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `0001a896bf9bd7cc3d45`, `0ec95bba7c2acdf223d4` |
| 2 | 2 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_PKA_i128)` | `05cbd8e8944d24f607fd`, `15c9cbe4870d37da7a43` |
| 2 | 2 | `MachineScheduler` (occ=1) | `op-mismatch(nuw vs CSEL_f32)` | `0fa5b48dc0514ef85f6c`, `16418fb341979adfdfe8` |
| 2 | 0 | `MaliIC` (occ=1) | `ssa-id-shift(fmul)` | `036f005422ae40a4886b`, `0ece413bc84ae608097e` |
| 2 | 2 | `RegisterCoalescer` (occ=1) | `operand-diff(nnan)` | `0a8d690f8b3ed5695fc7`, `0b03e54b990e802531af` |
| 2 | 2 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(nnan)` | `01a475a570b09f374994`, `0227b4d7912874e98ded` |
| 2 | 2 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `1523a1c87619fa579cdb`, `15439ae921f9c076f1cc` |
| 2 | 0 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `10cb9f8e834506ec9c46`, `12a64690ad37dc87c367` |
| 2 | 0 | `conditional_select` (occ=1) | `ssa-id-shift(op_8.f32)` | `086a246caf2173df8724`, `12bcfa7c71d6bbc31073` |
| 2 | 0 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `038d653e365f719b1f49`, `04f1c28aec393851bdbf` |
| 2 | 0 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs EXTRACT_0.v2f32)` | `05324f39bda8dd560825`, `078bc0d6caa87c269bb2` |
| 1 | 0 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `04270ae6af72028c1fa2` |
| 1 | 1 | `ExpandPostRA` (occ=1) | `op-mismatch(COPY vs MOV_i32)` | `0c86c0b299bd16b1cc56` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %10, label %1727, labe vs br i1 %10, label %1707, labe)` | `0b961156ffbd1aa61515` |
| 1 | 0 | `GVNPass` (occ=1) | `line-diff(br i1 %13, label %1704, labe vs br i1 %13, label %1700, labe)` | `15f1ea3341fe65c4486e` |
| 1 | 1 | `MachineScheduler` (occ=1) | `line-diff(%102:gp96regs = LD_ATTR_IMM_ vs ST_CVT_CO_i128 %97:gp128regs)` | `16892e9a65b9e60a4b0a` |
| 1 | 1 | `MachineScheduler` (occ=1) | `line-diff(VARYING_MODE_UPDATE implicit vs %8:gpregs = RSHIFT_AND_i32 %)` | `15c1269c3f3ddaad7f0a` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(CSEL_u32 vs LD_PKA_i96)` | `03df9bf7695e7900a82e` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v2f32 vs LD_PKA_i128)` | `018e9a2aa125fc57ab27` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs IADD_u32)` | `091fe95354bf369431f9` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs LD_ATTR_IMM_CO_v4f32)` | `083b1bd789afe609ef42` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs MOV_IMM_i32)` | `07b366a718805a413cd2` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v3f32 vs nnan)` | `070f6e4bb808446e42e7` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_ATTR_IMM_CO_v4f32 vs IADD_u32)` | `0f19770780a98b6e3ebc` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs IADD_IMM_i32)` | `0a3013d4f43c4d2d75e1` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i128 vs LD_PKA_i64)` | `0787b8e2839db8b23570` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_PKA_i32 vs LD_PKA_i128)` | `1344267b01137db50eaf` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs RSHIFT_AND_i32)` | `0a665214cd73557fd13a` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v3f32 vs nnan)` | `0344a11fd96161b0c874` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(LD_VAR_IMM_W_XHXX_v4f32 vs nnan)` | `0b70442291ddf7a2b8dc` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs CSEL_f32)` | `0743158fda534204291c` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(MOV_IMM_i32 vs LD_ATTR_IMM_CO_v2f32)` | `0ed0873df05d801fcc11` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(TEX_SINGLE_CONV_i32_i96 vs CSEL_f32)` | `0f747e840b354703c52d` |
| 1 | 1 | `MachineScheduler` (occ=1) | `op-mismatch(nnan vs LD_ATTR_IMM_CO_v3f32)` | `00fc9ffbfc5465e1deee` |
| 1 | 1 | `MachineScheduler` (occ=1) | `operand-diff(LD_PKA_i96)` | `006e24f2756cdbf61c69` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1129, labe vs br i1 %10, label %1127, labe)` | `09b9b5be65db9dc0f7eb` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1291, labe vs br i1 %10, label %1280, labe)` | `067f918212a30070e63b` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1441, labe vs br i1 %10, label %1440, labe)` | `127eacd2c05a179b8b0e` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1482, labe vs br i1 %10, label %1477, labe)` | `0d5d06fca776c809beb4` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1628, labe vs br i1 %10, label %1623, labe)` | `0393a23856836a3854dd` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %1978, labe vs br i1 %10, label %1974, labe)` | `08bd628237e86a55e760` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %10, label %950, label vs br i1 %10, label %945, label)` | `095f2faf3da79a656b12` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %43, label %322, label vs br i1 %43, label %311, label)` | `09ff37a9f59be26490bc` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %80, label %1877, labe vs br i1 %80, label %1876, labe)` | `0a0f5cfad6f675c19484` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %87, label %1902, labe vs br i1 %87, label %1899, labe)` | `0756c13072c5c6a9b7bb` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1337, label vs br i1 %9, label %1336, label)` | `06172451423137b7d98c` |
| 1 | 0 | `MaliIC` (occ=1) | `line-diff(br i1 %9, label %1402, label vs br i1 %9, label %1401, label)` | `06c175758483799b2a93` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(and vs shl)` | `13c584489cbc27837d6d` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(bitcast vs call)` | `00d50911306b2bf22a64` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(call vs select)` | `0fc98fee72979a7c97c4` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(extractelement vs and)` | `0fb1ab6ef676ab4639d8` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fcmp vs fadd)` | `0e9e7755b85ad4e663ad` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fmul vs select)` | `02d5c4950ea6fd5dfb3b` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(fneg vs fsub)` | `09cdd35e41fea0345b39` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(icmp vs shl)` | `053a699267dcd7b071f4` |
| 1 | 0 | `MaliIC` (occ=1) | `op-mismatch(shl vs fsub)` | `013cc416afea1f6cd4a2` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(icmp)` | `1072394ee4828c188b32` |
| 1 | 0 | `MaliIC` (occ=1) | `operand-diff(select)` | `0bf71b7c620f030f05d8` |
| 1 | 1 | `RegisterCoalescer` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `02c689b833cb07f4a2a4` |
| 1 | 1 | `RegisterCoalescer` (occ=1) | `operand-diff(MOV_IMM_i32)` | `13238c672234e1f1eb97` |
| 1 | 1 | `RegisterCoalescer` (occ=1) | `ssa-id-shift(LD_ATTR_IMM_CO_v3f32)` | `0640701481e0bc935245` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(CSEL_v2u16)` | `035b031af51ce94516ca` |
| 1 | 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(PHI)` | `0577a424a8ab3238c600` |
| 1 | 1 | `ValhallPreAntiDepSched` (occ=1) | `op-mismatch(nnan vs TEX_SINGLE_NOCONV_i96_i96)` | `13509ced2773f10f9ff2` |
| 1 | 1 | `ValhallPropagateInputModifiers` (occ=1) | `line-diff(%29:gpregs = nnan nsz contra vs DISCARD_f32 %26:gpregs, 0, %)` | `13f0464e00545d3be0f5` |
| 1 | 1 | `ValhallTexCombine` (occ=1) | `operand-diff(MOV_IMM_i32)` | `024cecbe7753791dc787` |
| 1 | 1 | `ValhallTexCombine` (occ=1) | `ssa-id-shift(TEX_SINGLE_CONV_i96_i64)` | `13972d4e27e8318cb9ed` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(CSEL_f32)` | `13ea753567b50127f6da` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(CSEL_u32)` | `077530a280849aaad80f` |
| 1 | 1 | `VirtRegRewriter` (occ=1) | `operand-diff(nnan)` | `089280a56289334e9387` |
| 1 | 0 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `0a44cb957b9a5042fb21` |
| 1 | 0 | `cse_nodes` (occ=1) | `operand-diff(op_66.v4f32)` | `01586f6ba2e8afa2ce5b` |
| 1 | 0 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `053aa2e57c8037aa844e` |
| 1 | 0 | `mali-simplifycfg` (occ=1) | `op-mismatch(select vs and)` | `11778964f9d3d2164fcf` |
| 1 | 0 | `mem2reg` (occ=2) | `ssa-id-shift(ICMP.b32)` | `02b77889269426a9cff5` |
| 1 | 0 | `mem2reg` (occ=2) | `ssa-id-shift(op_5.f32)` | `02c9d8ac00582d2cf3a6` |
| 1 | 0 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_5.f32)` | `0a0c2e11115256c0a741` |
| 1 | 0 | `simplify_nodes` (occ=1) | `operand-diff(CONST.f32)` | `0471d1b43af54aa45260` |
| 1 | 0 | `simplify_nodes` (occ=1) | `operand-diff(CONST.i32)` | `08fcf1b5ebe15ec171d9` |
| 1 | 0 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `082e94bf4d4249a3278f` |
| 1 | 0 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `162b2621c885fa431aa0` |
| 1 | 0 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.i32)` | `14c857b3e761c2516097` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count | Final-Stage Diffs |
| :--- | ---: | ---: |
| `MachineScheduler` (occ=1) | 28 | 28 |
| `MaliIC` (occ=1) | 25 | 0 |
| `RegisterCoalescer` (occ=1) | 7 | 7 |
| `simplify_nodes` (occ=1) | 6 | 0 |
| `ValhallDAGToDAGISel` (occ=1) | 4 | 4 |
| `conditional_select` (occ=1) | 4 | 0 |
| `DummyModulePass` (occ=1) | 3 | 0 |
| `ValhallGlobalConstProp` (occ=1) | 3 | 3 |
| `VirtRegRewriter` (occ=1) | 3 | 3 |
| `cse_nodes` (occ=1) | 2 | 0 |
| `ValhallTexCombine` (occ=1) | 2 | 2 |
| `mem2reg` (occ=2) | 2 | 0 |
| `mem2reg` (occ=1) | 2 | 0 |
| `GVNPass` (occ=1) | 2 | 0 |
| `inline_functions` (occ=1) | 1 | 0 |
| `remove_dead_code` (occ=1) | 1 | 0 |
| `ExpandPostRA` (occ=1) | 1 | 1 |
| `mali-simplifycfg` (occ=1) | 1 | 0 |
| `ValhallPreAntiDepSched` (occ=1) | 1 | 1 |
| `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 |
| `simplify_nodes` (occ=2) | 1 | 0 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 6 | 0 | 6.0% | `█████░░░░░░░░░░░░░░░░░░░` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 26 | `LIR-early` | `mem2reg` (occ=2) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 4 | 0 | 4.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 3 | 0 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 66 | `NewPM` | `mali-simplifycfg` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 70 | `NewPM` | `GVNPass` (occ=1) | 2 | 0 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 75 | `NewPM` | `MaliIC` (occ=1) | 25 | 0 | 25.0% | `█████████████████████░░░` |
| 114 | `MIR` | `ValhallDAGToDAGISel` (occ=1) | 4 | 4 | 4.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 132 | `MIR` | `ValhallTexCombine` (occ=1) | 2 | 2 | 2.0% | `██░░░░░░░░░░░░░░░░░░░░░░` |
| 139 | `MIR` | `ValhallPropagateInputModifiers` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 145 | `MIR` | `ValhallGlobalConstProp` (occ=1) | 3 | 3 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 158 | `MIR` | `RegisterCoalescer` (occ=1) | 7 | 7 | 7.0% | `██████░░░░░░░░░░░░░░░░░░` |
| 160 | `MIR` | `MachineScheduler` (occ=1) | 28 | 28 | 28.0% | `████████████████████████` |
| 162 | `MIR` | `VirtRegRewriter` (occ=1) | 3 | 3 | 3.0% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 174 | `MIR` | `ExpandPostRA` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 181 | `MIR` | `ValhallPreAntiDepSched` (occ=1) | 1 | 1 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
