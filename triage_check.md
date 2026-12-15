# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 100 | **LIR Exact:** 76/100 (76.0%) | **Diffs:** 24 | **Errors:** 0 | **Elapsed:** 120.08s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(COPY vs nnan)` | `d2f6b0e3de567148bf75`, `d5acb972ed425d0a1a15`, `d81ecf3e1786a799c4e4` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(nnan vs FCMP_f32)` | `d8dc896d356ab0b979c3`, `ddd2441fa924d0a8ad3f`, `df11858037b5515813ea` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(MOV_IMM_i32)` | `d3b3de2cfce30e5a7eea`, `d5f8a4f45a4e41c81201`, `d7d2e24f9273a77896e2` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h120 in  vs Function Live Ins: $h120 in )` | `d1c1ab8d7e2ee8e377dc`, `df40b355a86137389825` |
| 1 | `DummyModulePass` (occ=1) | `line-diff(br i1 %155, label %738, labe vs br i1 %155, label %754, labe)` | `db67dc3b33a7b26113be` |
| 1 | `DummyModulePass` (occ=1) | `operand-diff(call)` | `d59ce6746a6e08360aa1` |
| 1 | `ValhallAllocateFAU` (occ=1) | `operand-diff(nnan)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(%322:gpregs = MOV_IMM_i32 0, vs successors: %bb.5(0x2aaaaaab)` | `d83fa6fcd1ad533403c8` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $h123 in  vs Function Live Ins: $h123 in )` | `d3a8028f6ee6296bb24a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r57 in % vs Function Live Ins: $r57 in %)` | `d7d2b692f1100b1f5558` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `op-mismatch(MOV_IMM_i32 vs COPY)` | `dd6b215ad2f18720637a` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(COPY)` | `da91e6b05b31dbd8ad5d` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_PKA_i128)` | `d78314fe884a13099fd0` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(LD_VAR_IMM_W_v3f32)` | `dbac90337112bccea125` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `operand-diff(nnan)` | `dcf460352fb36d09f137` |
| 1 | `ValhallGlobalConstProp` (occ=1) | `operand-diff(nnan)` | `d3b66d87e23643b24c3c` |
| 1 | `ValhallSmallConstantPropagation` (occ=1) | `op-mismatch(MOV_IMM_i32 vs nnan)` | `dc598756df88c4ad60fd` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 19 |
| `DummyModulePass` (occ=1) | 2 |
| `ValhallGlobalConstProp` (occ=1) | 1 |
| `ValhallSmallConstantPropagation` (occ=1) | 1 |
| `ValhallAllocateFAU` (occ=1) | 1 |
