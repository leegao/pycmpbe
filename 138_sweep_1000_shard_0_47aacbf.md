# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 22 | **Early-Exit Exact (`all`):** 0/22 (0.0%) | **Diffs:** 22 | **Errors:** 78 | **Elapsed:** 173.09s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 2 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `0001a896bf9bd7cc3d45`, `0ec95bba7c2acdf223d4` |
| 2 | `conditional_select` (occ=1) | `ssa-id-shift(PHI.i32)` | `10cb9f8e834506ec9c46`, `12a64690ad37dc87c367` |
| 2 | `conditional_select` (occ=1) | `ssa-id-shift(op_8.f32)` | `086a246caf2173df8724`, `12bcfa7c71d6bbc31073` |
| 2 | `mem2reg` (occ=1) | `ssa-id-shift(PHI.f32)` | `038d653e365f719b1f49`, `04f1c28aec393851bdbf` |
| 2 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs EXTRACT_0.v2f32)` | `05324f39bda8dd560825`, `078bc0d6caa87c269bb2` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `04270ae6af72028c1fa2` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(PHI.v4f32)` | `0a44cb957b9a5042fb21` |
| 1 | `cse_nodes` (occ=1) | `operand-diff(op_66.v4f32)` | `01586f6ba2e8afa2ce5b` |
| 1 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `053aa2e57c8037aa844e` |
| 1 | `mem2reg` (occ=2) | `ssa-id-shift(ICMP.b32)` | `02b77889269426a9cff5` |
| 1 | `mem2reg` (occ=2) | `ssa-id-shift(op_5.f32)` | `02c9d8ac00582d2cf3a6` |
| 1 | `remove_dead_code` (occ=1) | `ssa-id-shift(op_5.f32)` | `0a0c2e11115256c0a741` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.f32)` | `0471d1b43af54aa45260` |
| 1 | `simplify_nodes` (occ=1) | `operand-diff(CONST.i32)` | `08fcf1b5ebe15ec171d9` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `082e94bf4d4249a3278f` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `162b2621c885fa431aa0` |
| 1 | `simplify_nodes` (occ=2) | `ssa-id-shift(PHI.i32)` | `14c857b3e761c2516097` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 6 |
| `conditional_select` (occ=1) | 4 |
| `DummyModulePass` (occ=1) | 3 |
| `cse_nodes` (occ=1) | 2 |
| `mem2reg` (occ=2) | 2 |
| `mem2reg` (occ=1) | 2 |
| `inline_functions` (occ=1) | 1 |
| `remove_dead_code` (occ=1) | 1 |
| `simplify_nodes` (occ=2) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 4.5% | `████░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 2 | 0 | 9.1% | `████████░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 6 | 0 | 27.3% | `████████████████████████` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 2 | 0 | 9.1% | `████████░░░░░░░░░░░░░░░░` |
| 25 | `LIR-early` | `simplify_nodes` (occ=2) | 1 | 0 | 4.5% | `████░░░░░░░░░░░░░░░░░░░░` |
| 26 | `LIR-early` | `mem2reg` (occ=2) | 2 | 0 | 9.1% | `████████░░░░░░░░░░░░░░░░` |
| 27 | `LIR-early` | `remove_dead_code` (occ=1) | 1 | 0 | 4.5% | `████░░░░░░░░░░░░░░░░░░░░` |
| 43 | `LIR-late` | `conditional_select` (occ=1) | 4 | 0 | 18.2% | `████████████████░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 3 | 0 | 13.6% | `████████████░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 78 | `name 'fbb_changed' is not defined` | `006e24f2756cdbf61c69`, `00d50911306b2bf22a64`, `00fc9ffbfc5465e1deee` |
