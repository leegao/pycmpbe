# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 0/100 (0.0%) | **Diffs:** 100 | **Errors:** 0 | **Elapsed:** 330.19s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 54 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d03a8d734aacb72cc79e`, `d0625ed6e74d74160a40`, `d0e74f88005266d62845` |
| 43 | `DummyModulePass` (occ=1) | `operand-diff(extractelement)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(alloca)` | `d78314fe884a13099fd0` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(shufflevector)` | `d9793c43f9f3f91b989c` |
| 1 | `simplify_nodes` (occ=2) | `op-mismatch(op_169.f32 vs CONST.f32)` | `d1a9e5ba9485c233d733` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `DummyModulePass` (occ=1) | 99 |
| `simplify_nodes` (occ=2) | 1 |
