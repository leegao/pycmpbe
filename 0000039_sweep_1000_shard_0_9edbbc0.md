# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 98 | **Early-Exit Exact (`all`):** 0/98 (0.0%) | **Diffs:** 98 | **Errors:** 2 | **Elapsed:** 128.09s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 11 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `013cc416afea1f6cd4a2`, `01a475a570b09f374994`, `0227b4d7912874e98ded` |
| 8 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs CONST.i32)` | `00d50911306b2bf22a64`, `01586f6ba2e8afa2ce5b`, `03df9bf7695e7900a82e` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `05324f39bda8dd560825`, `078bc0d6caa87c269bb2`, `089280a56289334e9387` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `0182716255f1b0acbad9`, `024cecbe7753791dc787`, `077530a280849aaad80f` |
| 6 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `02c689b833cb07f4a2a4`, `036f005422ae40a4886b`, `09cdd35e41fea0345b39` |
| 5 | `coalesce_fifo_attributes` (occ=1) | `ssa-id-shift(PHI.f32)` | `018e9a2aa125fc57ab27`, `091fe95354bf369431f9`, `0a3013d4f43c4d2d75e1` |
| 5 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `035b031af51ce94516ca`, `04270ae6af72028c1fa2`, `0471d1b43af54aa45260` |
| 4 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `02c9d8ac00582d2cf3a6`, `0577a424a8ab3238c600`, `0756c13072c5c6a9b7bb` |
| 4 | `mem2reg` (occ=1) | `ssa-id-shift(op_5.f32)` | `0393a23856836a3854dd`, `06172451423137b7d98c`, `10cb9f8e834506ec9c46` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `00fc9ffbfc5465e1deee`, `070f6e4bb808446e42e7`, `11778964f9d3d2164fcf` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `0a8d690f8b3ed5695fc7`, `0fa5b48dc0514ef85f6c`, `16418fb341979adfdfe8` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `086a246caf2173df8724`, `12bcfa7c71d6bbc31073`, `1638938b019d20230459` |
| 2 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `006e24f2756cdbf61c69`, `0ec95bba7c2acdf223d4` |
| 2 | `coalesce_fifo_attributes` (occ=1) | `operand-diff(SYMBOL.p1.ptr32)` | `0640701481e0bc935245`, `0ed0873df05d801fcc11` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `053a699267dcd7b071f4`, `0ece413bc84ae608097e` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `07b366a718805a413cd2`, `095f2faf3da79a656b12` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v4f32)` | `13238c672234e1f1eb97`, `1344267b01137db50eaf` |
| 1 | `coalesce_fifo_attributes` (occ=1) | `op-mismatch(3 vs SYMBOL.p1.ptr32)` | `083b1bd789afe609ef42` |
| 1 | `coalesce_fifo_attributes` (occ=1) | `ssa-id-shift(op_143.f32)` | `0f19770780a98b6e3ebc` |
| 1 | `conditional_select` (occ=1) | `op-mismatch(6 vs op_126.b32)` | `13509ced2773f10f9ff2` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(BITCAST.f32)` | `0f747e840b354703c52d` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_5.f32)` | `0743158fda534204291c` |
| 1 | `conditional_select` (occ=1) | `ssa-id-shift(op_8.f32)` | `13ea753567b50127f6da` |
| 1 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `053aa2e57c8037aa844e` |
| 1 | `mem2reg` (occ=1) | `op-mismatch(BITCAST.f32 vs CONST.f32)` | `067f918212a30070e63b` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs op_143.f32)` | `0fb1ab6ef676ab4639d8` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.v4f32)` | `08fcf1b5ebe15ec171d9` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.f32)` | `13972d4e27e8318cb9ed` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `0bf71b7c620f030f05d8` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(FCMP.b32)` | `02d5c4950ea6fd5dfb3b` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_129.i32)` | `15f1ea3341fe65c4486e` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `0344a11fd96161b0c874` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `0001a896bf9bd7cc3d45` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_152.f32)` | `0b70442291ddf7a2b8dc` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_166.i32)` | `04f1c28aec393851bdbf` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_191.f32)` | `14c857b3e761c2516097` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_66.v2f32)` | `06c175758483799b2a93` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 73 |
| `coalesce_fifo_attributes` (occ=1) | 9 |
| `mem2reg` (occ=1) | 9 |
| `conditional_select` (occ=1) | 4 |
| `DummyModulePass` (occ=1) | 2 |
| `inline_functions` (occ=1) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 9 | 0 | 9.2% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 73 | 0 | 74.5% | `████████████████████████` |
| 35 | `LIR-early` | `coalesce_fifo_attributes` (occ=1) | 9 | 0 | 9.2% | `███░░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 4 | 0 | 4.1% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 2 | 0 | 2.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 2 | `N` | `02b77889269426a9cff5`, `038d653e365f719b1f49` |
