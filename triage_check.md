# Early-Exit Divergence Triage (`sweep-200`, stop-at `ValhallUnspiller`)

**Total:** 100 | **Runnable:** 100 | **Early-Exit Exact (`ValhallUnspiller`):** 33/100 (33.0%) | **Diffs:** 67 | **Errors:** 0 | **Elapsed:** 144.24s
**Final-Stage Exact (`ValhallUnspiller`):** 62/100 (62.0%) | **Benign Pre-Final Shifts:** 29

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 14 | `RAGreedy` (occ=1) | `ssa-id-shift(nnan)` | `d2557752eca9c972cf5e`, `d2f6b0e3de567148bf75`, `d3fcab049d73374cf7b7` |
| 11 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i32)` | `d1295a471a5f54c6fd48`, `d4834f07f807b98087dd`, `d4ff409e73047d5c3a20` |
| 8 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i128)` | `d297e6ddcc8a1bb722b6`, `d2b3a318f5cc654dcd07`, `d37114312c21d28b4565` |
| 5 | `RAGreedy` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d021cfe321515b685122`, `d1c1ab8d7e2ee8e377dc`, `d5ded472ef9ec78262d9` |
| 4 | `RAGreedy` (occ=1) | `op-mismatch(16 vs 4)` | `d2195b26a9d5b48b5d85`, `d98ec91cbe451460f744`, `d9a46f3e22bdceb5268f` |
| 4 | `RAGreedy` (occ=1) | `op-mismatch(4 vs 16)` | `d0fb34a5c15f3160138c`, `d5acb972ed425d0a1a15`, `ddd2441fa924d0a8ad3f` |
| 3 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_PKA_i96)` | `d338ddafb18151e6eb6d`, `d9ad37f4c4ea41c025bd`, `da91e6b05b31dbd8ad5d` |
| 2 | `RAGreedy` (occ=1) | `op-mismatch(12 vs 4)` | `d3e7ef59deb977ccbd6c`, `d8dc896d356ab0b979c3` |
| 2 | `RAGreedy` (occ=1) | `ssa-id-shift(COPY)` | `d114e15c6a32af13c654`, `d125b0d0946c17e79339` |
| 1 | `GVNPass` (occ=2) | `line-diff(br i1 %8, label %1940, label vs br i1 %8, label %1939, label)` | `d7d2b692f1100b1f5558` |
| 1 | `IndVarSimplifyPass` (occ=1) | `line-diff(br i1 %10, label %957, label vs br i1 %10, label %953, label)` | `df11858037b5515813ea` |
| 1 | `IndVarSimplifyPass` (occ=1) | `op-mismatch(call vs fmul)` | `d78314fe884a13099fd0` |
| 1 | `MachineCSE` (occ=2) | `ssa-id-shift(nnan)` | `d59ce6746a6e08360aa1` |
| 1 | `RAGreedy` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs fi#30: size=4, align=4, at l)` | `d7f24494f48c1e4672fd` |
| 1 | `RAGreedy` (occ=1) | `line-diff(fi#12: size=4, align=4, at l vs Function Live Ins: $r59 in %)` | `d3b3de2cfce30e5a7eea` |
| 1 | `RAGreedy` (occ=1) | `line-diff(fi#25: size=4, align=4, at l vs Function Live Ins: $r59 in %)` | `dd6b215ad2f18720637a` |
| 1 | `RAGreedy` (occ=1) | `line-diff(fi#2: size=4, align=4, at lo vs Function Live Ins: $r59 in %)` | `d7d2e24f9273a77896e2` |
| 1 | `RAGreedy` (occ=1) | `line-diff(fi#4: size=4, align=4, at lo vs Function Live Ins: $r59 in %)` | `d7da6b6ccece3ef064df` |
| 1 | `RAGreedy` (occ=1) | `op-mismatch(16 vs 12)` | `dc598756df88c4ad60fd` |
| 1 | `RAGreedy` (occ=1) | `op-mismatch(4 vs 12)` | `dbac90337112bccea125` |
| 1 | `RAGreedy` (occ=1) | `ssa-id-shift(CSEL_f32)` | `d7b05c5b0805a28195a4` |
| 1 | `RAGreedy` (occ=1) | `ssa-id-shift(LD_ATTR_IMM_CO_v4f32)` | `df0bf5428ea35ca9ce18` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `ssa-id-shift(MOV_IMM_i32)` | `d3a8028f6ee6296bb24a` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `RAGreedy` (occ=1) | 62 |
| `IndVarSimplifyPass` (occ=1) | 2 |
| `ValhallDAGToDAGISel` (occ=1) | 1 |
| `MachineCSE` (occ=2) | 1 |
| `GVNPass` (occ=2) | 1 |
