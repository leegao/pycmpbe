# `mali_r54p3_cmpbe` — Python Reference Model of Mali Valhall r54p3 CMPBE LIR & `lir2llvm`

Clean, modular Python reimplementation of ARM Mali's `cmpbe` mid-end LIR optimizer and `lir2llvm` (`0x1c84280`) lowering engine from `libGLES_mali.so` (`1.5 Valhall-"r54p3-00eac0"`, BuildID `6eda07814fe7df7d150afbc006c04e36d2528c21`).

## Package Layout

```text
mali_r54p3_cmpbe/
├── pyproject.toml
├── README.md
├── mali_r54p3_cmpbe/
│   ├── config.py              # Layer 0: 88-byte cmpbe_v2_options ABI (IDs 1..22) + 5-tier env precedence
│   ├── ir.py                  # Layer 1: LIRNode/Block/Function/Module, [st=2] tombstones, PURE/DCE ops
│   ├── codec.py               # Layer 1: Oracle dump parser, IEEE-754 f32 hex codec, pass extractor
│   ├── registry.py            # Layer 2: 55-pass PASS_REGISTRY with verified r54p3 RVAs
│   ├── schedules.py           # Layer 2: 4 .data.rel.ro schedule tables (SPIRV/GLES Early & Late)
│   ├── passes/                # Layer 3: Modular LIR passes grouped by compiler stage
│   │   ├── cfg_legalize.py    #   legalize_cfg, split_blocks, bb_sequences, bb_joins
│   │   ├── mem_ssa.py         #   optimize_memcpy, inline_functions, tls2alloca, mem2reg, shrink_phis, alloca2const
│   │   ├── algebraic.py       #   pre_expand_optimize, simplify_nodes, constant_fold_blocks, reassociate_nodes
│   │   ├── cse_dce.py         #   cse_nodes, remove_dead_code, remove_undefs
│   │   ├── ifconv_loops.py    #   loop_unroll, conditional_select, range_analysis
│   │   └── variants_meta.py   #   precision, robustness, GLES variant & metadata policies
│   ├── lir2llvm/              # Layer 4: Post-vectorizer LIR -> valhall---mbs2 LLVM IR
│   │   ├── types.py           #   LIR type, address-space & constant lowering
│   │   └── lowerer.py         #   Lir2LlvmLowerer (DFS CFG, PHIs, spirv_addr_alloc fold, @llvm.bifrost.*)
│   └── verify/
│       └── oracle.py          # Layer 5: Live oracle + cached corpus differential verifier
└── tests/
    ├── fixtures/probes_snapshot.json   # Offline snapshots for all 13 runnable probes
    └── test_config_and_pipeline.py     # Offline unit & EXACT-BIT / EXACT-LLVM regression suite
```

## Quick Start

```sh
# 1. Run offline unit + 13/13 EXACT-BIT LIR & 13/13 EXACT-LLVM regression tests (<0.2s)
python3 -m unittest discover -s tests -v

# 2. Run live differential verification against ddk_google_r54p3_compiler
python3 -m mali_r54p3_cmpbe.verify.oracle
```

## Verified Parity Scorecard

| Suite | Scope | LIR (`#01 -> #45`) | `lir2llvm` (`--pass lir2llvm`) |
|---|---|---|---|
| `probes/` | 13 runnable probes (incl. 2-fn `probe_12`) | **13 / 13 (100.0%) EXACT-BIT** | **13 / 13 (100.0%) EXACT-LLVM** |
| Config Matrix | `-O0`, unsafe math, 5-tier env, `ROBUSTNESS2`, GLES | **5 / 5 PASS** | &mdash; |
| `synthesized/` | 124 runnable frag/comp shaders | **57 / 124 (46.0%) EXACT-BIT** (97.6% BB-match) | Next phase |
| `samples/` | 16 unique runnable shaders | **4 / 16 (25.0%) EXACT-BIT** (81.2% BB-match) | Next phase |
| `sweep-200/` | 101 runnable frag/comp shaders | **15 / 101 (14.9%) BB-match** | Next phase |
