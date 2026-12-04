# `pycmpbe`

Python reimplementation of the r54p3 cmpbe compiler

## Quick Start

```sh
python3 -m mali_r54p3_cmpbe.cli --waterfall
```

```sh
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/synthesized/cs_fadd.spv | tee trace_shape_cs_fadd.txt
```

See https://github.com/leegao/pycmpbe/blob/main/trace_shape_cs_fadd.txt

```sh
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/sweep-200/d1295a471a5f54c6fd48093b596da70e60778b67ac2967005eddc7297b40ae4b.spv | tee d1295a47_trace.txt
python3 -m mali_r54p3_cmpbe.cli --spirv shaders/sweep-200/d1295a471a5f54c6fd48093b596da70e60778b67ac2967005eddc7297b40ae4b.spv --waterfall | tee d1295a47_waterfall.txt
```

Update the gap-analysis triage (stop at remove_undefs for now)

```sh
python3 -m mali_r54p3_cmpbe.tools.gap_finder --corpus sweep-200 --limit 100 --stop-at remove_undefs --cache-dir oracle_cache --out triage_check.md
```
