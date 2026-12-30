# Early-Exit Divergence Triage (`sweep-1000`, stop-at `all`)

**Total:** 100 | **Runnable:** 99 | **Early-Exit Exact (`all`):** 0/99 (0.0%) | **Diffs:** 99 | **Errors:** 1 | **Elapsed:** 130.22s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 11 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.i32)` | `6978332dbc09bdb23f11`, `6c28748c2adba319670a`, `6cf6a57e365dcb1be983` |
| 9 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `64d2f14ae4a29a2d2c5f`, `692b0f63ee3882f47318`, `6c0ef00035367ac5ebd0` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(LD_VAR.v4f32)` | `63f9debb1e3cdead4198`, `67aa490470dcc7618d43`, `6c6a323999430bb0b91e` |
| 8 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_5.f32)` | `65e0605af321304e89dc`, `68aed6b3c6683b91a429`, `6916c7f6a3ad89159f63` |
| 7 | `coalesce_fifo_attributes` (occ=1) | `operand-diff(SYMBOL.p1.ptr32)` | `6a316a8516697c77e1c3`, `6bd345c3492badbbc99c`, `7088ecc5867516c21322` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_126.b32)` | `6d99fb38b68ff691f247`, `6f84f38ede0e4547f908`, `7108b2a00f9f3b6a320c` |
| 7 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `6c7843a5da970f34230b`, `71d604b88e3ea5dfb11a`, `732afd2272525a7dd7ea` |
| 4 | `MaliScalarizer` (occ=1) | `op-mismatch(insertelement vs extractelement)` | `667915604e494474a15a`, `68637cf347af121f452c`, `68f683fe5d551e077fcb` |
| 4 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v4f32)` | `6442e5f5eb97d70bb82a`, `658a81eb84a8dbc3fdf7`, `6a57fd463f19451af5bb` |
| 3 | `MaliScalarizer` (occ=1) | `op-mismatch(insertelement vs call)` | `641eb70b919c63d084b0`, `6c9ba01c9731fcf4c819`, `71d345250feb76b5417f` |
| 3 | `coalesce_fifo_attributes` (occ=1) | `ssa-id-shift(PHI.f32)` | `64ad3ee889aa1faf47f9`, `7c0d0d8eea26101e8a52`, `7e1b98085509b1c69496` |
| 3 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_166.i32)` | `64b5c61c35961e29aa58`, `6a2e8c42ddcbfbbaf249`, `79795090b6c688c29247` |
| 2 | `coalesce_fifo_attributes` (occ=1) | `ssa-id-shift(PHI.i32)` | `6f9d6f474686bcdd5dc5`, `762faadcd9af4148d5f8` |
| 2 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.f32 vs CONST.i32)` | `756da3f439d88afdb3d5`, `78061d30f82eb7ee95ad` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(BITCAST.i32)` | `66fd4747f472d6eb38d0`, `7c4b1f5d8fb22ca60cfb` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(FADD.f32)` | `725848a852f58e4e63e8`, `74fd28091db1ae37655a` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(IMUL.i32)` | `6447f1ad7bbb8fceff46`, `7d56caf4213c176608c1` |
| 2 | `simplify_nodes` (occ=1) | `ssa-id-shift(PHI.f32)` | `66a8f679bea358e58940`, `76f072c78da10d1eba7b` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(shufflevector)` | `634851db1101392a34c9` |
| 1 | `MaliScalarizer` (occ=1) | `line-diff(br i1 %20, label %58, label  vs br i1 %20, label %61, label )` | `6da23e40a05bcf2ef6d8` |
| 1 | `cse_nodes` (occ=1) | `ssa-id-shift(op_143.f32)` | `66401e436fee782d252d` |
| 1 | `inline_functions` (occ=1) | `ssa-id-shift(LD_BUF.i32)` | `7377d8e4e73e5b93c32c` |
| 1 | `mem2reg` (occ=1) | `ssa-id-shift(op_143.f32)` | `64ee6721ea82f438ef9b` |
| 1 | `shrink_phis` (occ=1) | `ssa-id-shift(LD_BUF_BASE.f32)` | `6a9aadb8e1745c21dac1` |
| 1 | `simplify_nodes` (occ=1) | `op-mismatch(CONST.v2f32 vs CONST.f32)` | `6c1e80cca83d638a14ec` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(EXTRACT_0.v2f32)` | `679a0a5e23341ae7afcb` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(ICMP.b32)` | `7584babbb68bc1deaf8a` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_144.f32)` | `6f25a187ef3fb56c5aa3` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_15.i32)` | `6d990427b069515961cd` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_48.f32)` | `79eadfa745aa66601b15` |
| 1 | `simplify_nodes` (occ=1) | `ssa-id-shift(op_8.f32)` | `656b31c1b2d0b8607951` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `simplify_nodes` (occ=1) | 74 |
| `coalesce_fifo_attributes` (occ=1) | 12 |
| `MaliScalarizer` (occ=1) | 8 |
| `DummyModulePass` (occ=1) | 1 |
| `mem2reg` (occ=1) | 1 |
| `cse_nodes` (occ=1) | 1 |
| `shrink_phis` (occ=1) | 1 |
| `inline_functions` (occ=1) | 1 |

## Per-Pass First-Divergence Waterfall (Topological Order)

| # | Stage | Pass (occ) | First-Diffs | Final-Diffs | % of Diffs | Waterfall |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 4 | `LIR-early` | `inline_functions` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 6 | `LIR-early` | `mem2reg` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 8 | `LIR-early` | `shrink_phis` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 10 | `LIR-early` | `simplify_nodes` (occ=1) | 74 | 0 | 74.7% | `████████████████████████` |
| 24 | `LIR-early` | `cse_nodes` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 35 | `LIR-early` | `coalesce_fifo_attributes` (occ=1) | 12 | 0 | 12.1% | `████░░░░░░░░░░░░░░░░░░░░` |
| 63 | `LLVM-bridge` | `DummyModulePass` (occ=1) | 1 | 0 | 1.0% | `█░░░░░░░░░░░░░░░░░░░░░░░` |
| 65 | `NewPM` | `MaliScalarizer` (occ=1) | 8 | 0 | 8.1% | `███░░░░░░░░░░░░░░░░░░░░░` |

## Error Breakdown

| Count | Error Signature | Example Shaders |
| ---: | :--- | :--- |
| 1 | `N` | `78b0e9f08ce9ebb2ecf2` |
