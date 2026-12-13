# LIR Early-Exit Divergence Triage (`sweep-200`)

**Total:** 100 | **Runnable:** 56 | **LIR Exact:** 0/56 (0.0%) | **Diffs:** 56 | **Errors:** 44 | **Elapsed:** 445.56s

## First-Divergence Clusters

| Count | Pass (occ) | Signature | Example Shaders |
| ---: | :--- | :--- | :--- |
| 44 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r59 in % vs Function Live Ins: $r59 in %)` | `d021cfe321515b685122`, `d0fb34a5c15f3160138c`, `d125b0d0946c17e79339` |
| 6 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(C_EOS vs %3:gpregs = MOV_IMM_i32 2, 0)` | `d03a8d734aacb72cc79e`, `d297e6ddcc8a1bb722b6`, `d37b0c0c80e966568ed9` |
| 3 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(C_EOS vs %3:gpregs = MOV_IMM_i32 6710)` | `d272acbc0b34f78373cd`, `d68b9d3cba91e9dd6497`, `deefe18d5cb15c2d08e2` |
| 2 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(C_EOS vs %3:gpregs = MOV_IMM_i32 0, 0)` | `d37114312c21d28b4565`, `de465ca42651306d74b3` |
| 1 | `ValhallDAGToDAGISel` (occ=1) | `line-diff(Function Live Ins: $r61 in % vs Function Live Ins: $r59 in %)` | `da91e6b05b31dbd8ad5d` |

## Per-Pass First-Divergence Totals

| Pass (occ) | First-Divergence Count |
| :--- | ---: |
| `ValhallDAGToDAGISel` (occ=1) | 56 |
