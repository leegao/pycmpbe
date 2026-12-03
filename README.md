# `pycmpbe`

Python reimplementation of the r54p3 cmpbe compiler

## Quick Start

```sh
python3 -m mali_r54p3_cmpbe.cli --waterfall
```

```sh
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/synthesized/cs_fadd.spv | tee trace_shape_cs_fadd.txt
```
