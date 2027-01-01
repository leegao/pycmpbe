# `pycmpbe`

Python reimplementation of the r54p3 cmpbe compiler

## Progress

![Sweep 1000 Current Status](https://github.com/leegao/pycmpbe/releases/download/ddk-r54p3-compiler-x86-64/sweep_1000_progress.png)

![Sweep 1000 last 50](https://github.com/leegao/pycmpbe/releases/download/ddk-r54p3-compiler-x86-64/sweep_1000_progress_history.png)

_Reports_: latest 50 [sweep_1000_reports.zip](https://github.com/leegao/pycmpbe/releases/download/ddk-r54p3-compiler-x86-64/sweep_1000_reports.zip)

---

![Sweep 300 history 3D](https://github.com/leegao/pycmpbe/releases/download/ddk-r54p3-compiler-x86-64/sweep_1000_history_3d.png)

![Sweep 300 history 2D](https://github.com/leegao/pycmpbe/releases/download/ddk-r54p3-compiler-x86-64/sweep_1000_history_2d.png)

## Quick Start

```bash
make -C mali_r54p3_cmpbe/pyllvm/cpp
```

```sh
python3 -m mali_r54p3_cmpbe.cli --waterfall
```

```sh
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/synthesized/cs_fadd.spv | tee trace_shape_cs_fadd.txt
```

See https://github.com/leegao/pycmpbe/blob/main/trace_shape_cs_fadd.txt

```sh
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/sweep-200/d3a8028f6ee6296bb24a0bbe78df963c6a401e7f7388234a97d548451cc2fd94.spv | tee d3a8028f6ee6296bb24a_trace.txt && \
python3 -m mali_r54p3_cmpbe.cli --wide --spirv shaders/sweep-200/d3a8028f6ee6296bb24a0bbe78df963c6a401e7f7388234a97d548451cc2fd94.spv --waterfall | tee d3a8028f6ee6296bb24a_waterfall.txt && \
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/sweep-200/d1c1ab8d7e2ee8e377dc*.spv | tee d1c1ab8d7e2ee8e377dc_trace.txt && \
python3 -m mali_r54p3_cmpbe.cli --wide --spirv shaders/sweep-200/d1c1ab8d7e2ee8e377dc*.spv --waterfall | tee d1c1ab8d7e2ee8e377dc_waterfall.txt && \
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/sweep-200/d1295a471a5f54c6fd48093b596da70e60778b67ac2967005eddc7297b40ae4b.spv | tee d1295a47_trace.txt && \
python3 -m mali_r54p3_cmpbe.cli --wide --spirv shaders/sweep-200/d1295a471a5f54c6fd48093b596da70e60778b67ac2967005eddc7297b40ae4b.spv --waterfall | tee d1295a47_waterfall.txt && \
python3 -m mali_r54p3_cmpbe.verify.trace_shape --spirv shaders/sweep-200/d1a9e5ba9485c233d733*.spv | tee d1a9e5ba9485c233d733_trace.txt && \
python3 -m mali_r54p3_cmpbe.cli --wide --spirv shaders/sweep-200/d1a9e5ba9485c233d733*.spv --waterfall | tee d1a9e5ba9485c233d733_waterfall.txt
```

Update the gap-analysis triage (stop at MaliSplitSelects for now)

```sh
python3 -m mali_r54p3_cmpbe.tools.gap_finder --corpus sweep-200 --limit 100 --stop-at all --cache-dir oracle_cache --out triage_check.md
```
