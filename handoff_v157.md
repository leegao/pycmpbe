# pycmpbe Handoff — Checkpoint v157

## 1. Working Directory & Session Metadata

- **Session ID:** `c_f831fd0709d21e69`
- **Repository Root:** `/working_dir/c_f831fd0709d21e69/pycmpbe`
- **Git Base Commit:** `649e787` (Checkpoint v156; v157 changes are in working tree + `pycmpbe_v157.patch`)
- **Warm Oracle Cache:** `/working_dir/c_f831fd0709d21e69/artifacts/oracle_cache/` (100+ `*_all_ValhallUnspiller.json` dumps)
- **Baselines & Dossiers:** `/working_dir/c_f831fd0709d21e69/artifacts/baselines/` and `/working_dir/c_f831fd0709d21e69/artifacts/dossiers*/`
- **Prebuilts & RE Toolchain:** `third_party/prebuilts/r54p3/`, `third_party/prebuilts/ddk/libGLES_mali.so`, `third_party/prebuilts/llvm-15/`, `re_env/tools/python-site/` (capstone, pyelftools)
- **Target Stop Pass:** `ValhallUnspiller`

---

## 2. Current Baseline & Verified Parity (v157)

- **`MachineScheduler` Oracle-Cache Parity:** **`1,547 / 1,547` BBs (`100.000%`), `100 / 100` shaders** (Milestone B **CLOSED**).
- **End-to-End `MachineScheduler` Diffs (`sweep-200[:100]`):** **`0 / 100`** (`da91e6b05b31dbd8ad5d` now matches `MachineScheduler` and advances to `RAGreedy`).
- **`sweep-200[:100]` Exact (`ValhallUnspiller`):** **`45 / 100`**, **`0` errors**, **`0` `VirtRegRewriter` diffs**, **`0` `FinalizeISel` diffs**.
- **Unit Tests:** `640 / 640` passing (`python3 -m unittest discover -s tests -q`).

---

## 3. Roadmap, Milestones & Deferred/Punted Tasks

### Milestone B — `MachineScheduler` Tail (**CLOSED in v157**)
- [x] `ValhallClusterDAGMutation::apply` (`0x1f80010`) + cone collector (`0x1f80de0`) exact port (`1,547/1,547` BBs).
- [x] `!invariant.load` preservation in `lsv.py` and `isel.py` (`0/100` end-to-end `MachineScheduler` diffs).
- [ ] **Deferred:** Retire legacy Python `mi_scheduler.py` (`63 KB`) — *Reason:* `post_ra_passes.py::schedule_post_ra_and_rename` and ~15 legacy unit tests still import helpers from it; retire cleanly alongside Milestone G (`PostMachineScheduler`).

### Milestone F — Remaining Pre-RA Tail (5 diffs on `sweep-200[:100]`)
- [ ] **`MachineCSE` (occ=2) PRE-CSE Hoisting (`d59ce6746a6e08360aa1`, 1 diff):** *Deferred from v157 due to turn budget; RE is 100% complete.* See `reversing_notes/Checkpoint-v157.md` §2 (`0x2786490..0x2786c84`: `SeenInsts` + `DT->findNearestCommonDominator` + `MBFI` frequency guard + `isPotentiallyReachable` + `!mayLoad` + `isProfitableToCSE` + `TII->duplicate` before `NCD->getFirstTerminator()`, plus dead 0-use `MOV_IMM_i32` cleanup in `ProcessBlock`).
- [ ] **`IndVarSimplifyPass` (2 diffs: `df118580`, `d78314fe`), `ValhallDAGToDAGISel` (1 diff: `d3a8028f`), `mali-simplifycfg` (1 diff: `d7d2b692`):** Low-count tail; lower priority than Milestone D (`50` diffs).

### Milestone D — `ValhallRAGreedyPass` Splitting, Rematerialization & Spilling (`50 / 55` remaining diffs)
*Deferred from v157 to keep Milestone B closure rock-solid and clean.*
- [ ] **D.2 `ValhallSplitKit` (`valhall_splitkit.{h,cpp}`) + `llvm::createInlineSpiller` Integration:**
  - Currently `ValhallRAGreedyPass` handles non-splitting allocation, eviction, reassignment, `0.05f` remat spill-weight scaling, and 32→64-reg escalation, and falls back to stock LLVM 15 `RAGreedy` when splitting/spilling is needed — producing all `50` remaining `RAGreedy` diffs (`23` `LD_PKA_*` remat diffs + `27` `Frame Objects:` spill/split diffs).
  - Implement modular `SplitAnalysis` + `SplitEditor` (`valhall_splitkit.{h,cpp}`) and wire `llvm::createInlineSpiller` + Mali's `RAGreedy::selectOrSplitImpl` (`0x280501c`), `trySplit` / `tryRegionSplit` / `tryLocalSplit` / `tryBlockSplit`, and 32-reg spill-cost vs 64-reg escalation policy.
  - Reference dossiers: `v116_ragreedy_spiller.md`, `v115_ragreedy_enqueueImpl.md`, `v117_getDynamicOrder.md`, `v118_valhall_reginfo_prio.md`.
- [ ] **D.3 `StackSlotColoring` in `pyllvm`:** Wire LLVM 15 `StackSlotColoring` once spilling parity is established.

### Milestone G — Post-RA Passes (`ValhallUnspiller`, `ValhallPreAntiDepSched`, `PostMachineScheduler`)
*Deferred until Milestone D splitting/spilling closes the 50 `RAGreedy` diffs.*
- [ ] Port `ValhallUnspiller`, `ValhallPreAntiDepSched`, and `PostMachineScheduler` into `pyllvm` / clean C++ passes, then retire legacy `mi_scheduler.py`.

---

## 4. Next-Agent Checklist (With Acceptance Criteria)

1. **Commit v157 cleanly (if starting from uncommitted tree) & verify clean baseline:**
   - *Acceptance Criteria:* `git status` clean after committing v157; `python3 -m unittest discover -s tests -q` passes `640/640`.
2. **Close `MachineCSE` (occ=2) PRE-CSE Hoisting (`d59ce6746a6e08360aa1`):**
   - *Acceptance Criteria:* Implement general Mali PRE-CSE hoisting (`reversing_notes/Checkpoint-v157.md` §2) + dead 0-use `MOV_IMM_i32` cleanup in `_machine_cse` (`mali_r54p3_cmpbe/mir_passes/pre_ra_passes.py`); `d59ce6746a6e08360aa1` matches `MachineCSE (occ=2)` end-to-end; `0` regressions on `unittest` and `sweep-200[:100]`; add unit test covering PRE-CSE hoisting + dead `MOV_IMM_i32` pruning.
3. **Close `ValhallRAGreedyPass` `LD_PKA_*` Remat & Spill/Split Diffs (`50` diffs):**
   - *Acceptance Criteria:*
     - Disassemble and document Mali's `selectOrSplitImpl` (`0x280501c`), `trySplit`, and `InlineSpiller` hooks in `reversing_notes/`.
     - Implement clean, modular `valhall_splitkit.{h,cpp}` + `InlineSpiller` integration in `ValhallRAGreedyPass` (registering new `.cpp` in both `CMakeLists.txt` and direct `g++` link command).
     - Measurably close the `23` `LD_PKA_*` remat diffs first, then drive down the `27` `Frame Objects:` spill/split diffs on `sweep-200[:100]` (`--stop-at ValhallUnspiller`) with `0` `MachineVerifier` errors and `0` regressions on the existing `45` passing shaders.
     - Add targeted unit tests in `tests/test_pyllvm.py`.
4. **Full Verification & Packaging:**
   - *Acceptance Criteria:* All unit tests pass, `gap_finder --corpus sweep-200 --limit 100 --stop-at ValhallUnspiller --workers 2` shows net gain with `0` errors, `git apply --check` passes on generated patch against a clean checkout, and `Checkpoint-v158.md`, `pyllvm_migration_checklist.md`, `handoff_v158.md`, and storage report are delivered.

---

## 5. Difficulties Encountered (Not Previously Documented)

### Operational
- **`cmake` is not installed in the container:** Building `build/libpyllvm15.so` must be done by compiling modified `.cpp` files directly with `g++` into `build/obj/<name>.o` and relinking `build/libpyllvm15.so` (see §6). Remember to keep `CMakeLists.txt` in sync whenever adding new `.cpp` files like `valhall_splitkit.cpp`.
- **Host `/usr/bin/objdump` cannot disassemble AArch64 `libGLES_mali.so`:** Use Python `capstone` + `pyelftools` from `re_env/tools/python-site/` (`sys.path.insert(0, "re_env/tools/python-site")`).
- **Concurrency & Runtime Budget:** Always cap `gap_finder` at `--workers 2`; a 100-shader `sweep-200` run takes ~7 minutes (~440s). Full `unittest` takes ~3.3 minutes (~200s).

### Gotchas
- **`computeRegionMaxGP16Pressure` vs LLVM `MaxSetPressure` on `83d8c18485333fec bb.29`:** Even though Mali's `ScheduleDAGMILive::initRegPressure` (`0x27ca618`) uses a monotonic `>= 122` (`1.9 * 64`) threshold to call `RCI->enableFullRegMode()`, wiring monotonic `>= 122` to our local `computeRegionMaxGP16Pressure` overcounts on an earlier block of `83d8c18485333fec` and drops parity from `377/377` to `367/377`. Keep per-region `124u` unless replacing it with LLVM's exact `DAG.getRegPressure().MaxSetPressure`.
- **Vectorized `addrspace(1)` loads & `!invariant.load`:** `MaliLoadStoreVectorizer` (`lsv.py`) must preserve `, !invariant.load !0` when merging scalar invariant loads, and `isel.py` must emit `invariant load` on sub-naturally aligned `s96` vector loads; omitting either causes downstream `MachineScheduler` alias/order-edge divergence (`da91e6b0`).
- **Oracle `OracleMIRDump` attribute name:** In `gap_finder.py`'s `OracleDumpCache`, each MIR dump object uses `.body` (not `.text` or `.content`).

---

## 6. Build, Run & Verification Commands

### Rebuild `build/libpyllvm15.so` (Direct `g++`)
```bash
cd /working_dir/c_f831fd0709d21e69/pycmpbe
g++ -std=c++17 -O2 -g -fPIC -DNDEBUG -Wall -Wextra -Wno-unused-parameter \
  -Ithird_party/prebuilts/llvm-15/include -Imali_r54p3_cmpbe/pyllvm/cpp \
  -c mali_r54p3_cmpbe/pyllvm/cpp/pass_runner.cpp -o build/obj/pass_runner.o
g++ -shared -o build/libpyllvm15.so \
  build/obj/valhall_target.o build/obj/mir_bridge.o build/obj/valhall_ragreedy.o build/obj/pass_runner.o \
  -Lthird_party/prebuilts/llvm-15/lib -Lbuild -lLLVM-15 \
  -Wl,-rpath,'$ORIGIN:$ORIGIN/../third_party/prebuilts/llvm-15/lib'
```

### Verification Gates
```bash
# 1. Full unit test suite (~200s)
python3 -m unittest discover -s tests -q

# 2. Targeted pyllvm tests (~15s)
python3 -m unittest tests.test_pyllvm -q

# 3. 100-shader sweep-200 triage up to ValhallUnspiller (~440s)
python3 -m mali_r54p3_cmpbe.tools.gap_finder \
  --corpus sweep-200 --limit 100 \
  --cache-dir ../artifacts/oracle_cache \
  --stop-at ValhallUnspiller --timeout 20 --workers 2 \
  --out triage_check_v158.md
```
