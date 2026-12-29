# Sweep-1000 Shard 0 — Commit #20 (`c191b1b`)

**Full SHA:** `c191b1b893e3aac4accb5bdb21f5358c805baa74` | **CMake:** `false` | **Exit Code:** `1`

No markdown report was produced by `gap_finder.py`. Log output:

```text
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/runner/work/pycmpbe/pycmpbe/mali_r54p3_cmpbe/tools/gap_finder.py", line 1117, in <module>
    raise SystemExit(main())
                     ^^^^^^
  File "/home/runner/work/pycmpbe/pycmpbe/mali_r54p3_cmpbe/tools/gap_finder.py", line 1105, in main
    md = format_triage_markdown(rep, only_final_diffs=args.only_final_diffs)
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/runner/work/pycmpbe/pycmpbe/mali_r54p3_cmpbe/tools/gap_finder.py", line 787, in format_triage_markdown
    lines.extend(format_topo_waterfall_lines(by_pass, by_pass_final_diff))
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/runner/work/pycmpbe/pycmpbe/mali_r54p3_cmpbe/tools/gap_finder.py", line 692, in format_topo_waterfall_lines
    topo_order = build_canonical_pass_order()
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/runner/work/pycmpbe/pycmpbe/mali_r54p3_cmpbe/tools/gap_finder.py", line 650, in build_canonical_pass_order
    from mali_r54p3_cmpbe.mir_passes.pipeline import DEFAULT_VALHALL_MIR_PASS_ORDER
ModuleNotFoundError: No module named 'mali_r54p3_cmpbe.mir_passes'

real	1m41.217s
user	6m5.742s
sys	0m17.998s
```
