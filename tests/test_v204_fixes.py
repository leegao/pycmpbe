"""Regression tests for Checkpoint v204 fixes.

Covers:
1. MaliAggressiveAntiDepBreaker SuperMinRC fix (64-reg RC_gpregs lookup via
   getMinimalRegClassForPhysReg instead of getMinimalPhysRegClass).
2. ScheduleDAGMIValhall $hiddenreg SDep latency override (Anti on $hiddenreg,
   Output on $hiddenreg or staging GPR, Data on staging GPR).
3. CrossLaneAncestorsTracker::propagateCrossLaneAncestors propagating across
   all non-Weak, non-Cluster SDep edges.
4. ScheduleDAGMIValhall::LastCrossLaneBlocks_ (DAG+0xb50) gating cross-lane
   tracking per-block and clearing EnableCrossLane_ after the first region with
   a cross-lane op.
5. mir_bridge.cpp / mir_adapter.py MMO stack offset and access size propagation
   (preventing false aliasing between disjoint %stack.N + K accesses).
6. ValhallFinalize SlotIndex::distance totalLength() and MergeCost comparator
   (no MaxInFlight tie-break).
"""

import hashlib
import json
import pathlib
import pytest

from mali_r54p3_cmpbe.mir_passes.post_ra_passes import (
    run_post_machine_scheduler,
    run_valhall_finalize,
)
from mali_r54p3_cmpbe.pyllvm.mir_adapter import _extract_mem_info

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "shaders" / "sweep-200"
ORACLE_CACHE = REPO_ROOT.parent / "artifacts" / "oracle_cache"


def _load_oracle_pair(prefix: str, pass_name: str):
    spvs = sorted(CORPUS_DIR.glob(f"{prefix}*.spv"))
    if not spvs:
        pytest.skip(f"Shader {prefix}* not found in {CORPUS_DIR}")
    h = hashlib.sha256(spvs[0].read_bytes()).hexdigest()[:16]
    matches = sorted(ORACLE_CACHE.glob(f"{h}_*_{pass_name}.json"))
    if not matches:
        matches = sorted(ORACLE_CACHE.glob(f"{h}_*_none.json"))
    if not matches:
        pytest.skip(f"Oracle cache missing for {prefix} ({h})")
    dumps = json.loads(matches[0].read_text())["mir_dumps"]
    idx = next(
        (i for i, d in enumerate(dumps) if d["pass_name"] == pass_name),
        None,
    )
    if idx is None or idx == 0:
        pytest.skip(f"Pass {pass_name} not found in oracle dump for {prefix}")
    return dumps[idx - 1]["body"], dumps[idx]["body"]


def test_extract_mem_info_stack_offset_and_size():
    """Verify _extract_mem_info parses stack FI, byte offset, and (sN) size."""
    fi, size, off = _extract_mem_info(
        "  $r0 = LOAD_i32 $threadlocalpointer, 0, 12, 0, 0 :: (load (s32) from %stack.9 + 12)"
    )
    assert fi == 9
    assert size == 4
    assert off == 12

    fi2, size2, off2 = _extract_mem_info(
        "  STORE_i128 $q0, 0, $threadlocalpointer, 0, 0, 0, 0 :: (store (s128) into %stack.2)"
    )
    assert fi2 == 2
    assert size2 == 16
    assert off2 == 0

    fi3, size3, off3 = _extract_mem_info(
        "  $r1 = LOAD_i32 $threadlocalpointer, 0, 0, 0, 0 :: (load (s64) from %stack.4 - 8)"
    )
    assert fi3 == 4
    assert size3 == 8
    assert off3 == -8


@pytest.mark.parametrize(
    "prefix",
    [
        "d425b9ec",  # Fix 1: SuperMinRC (RC_gpregs) anti-dep breaker
        "d18fb1bc",  # Fix 3: CrossLaneAncestors + LastCrossLaneBlocks
        "d38d2dc2",  # Fix 3: CrossLaneAncestors + LastCrossLaneBlocks
        "d5058f27",  # Fix 3: CrossLaneAncestors + LastCrossLaneBlocks
        "d125b0d0",  # Fix 4: MMO stack offset + size non-aliasing
        "d5acb972",  # Fix 4: MMO stack offset + size non-aliasing
        "dd6b215a",  # Fix 4: MMO stack offset + size non-aliasing
    ],
)
def test_v204_post_machine_scheduler_exact(prefix: str):
    """Shaders newly promoted to 100% exact in standalone PostMachineScheduler."""
    inp, exp = _load_oracle_pair(prefix, "PostMachineScheduler")
    got = run_post_machine_scheduler(inp)
    if isinstance(got, tuple):
        got = got[0]
    assert got.strip() == exp.strip()


@pytest.mark.parametrize(
    "prefix",
    [
        "d63d1e5f",  # Fix 5: ValhallFinalize totalLength() SlotIndex::distance / MergeCost
        "d8143fc3",  # Fix 5: ValhallFinalize totalLength() SlotIndex::distance / MergeCost
    ],
)
def test_v204_valhall_finalize_exact(prefix: str):
    """Shaders newly promoted to 100% exact in standalone ValhallFinalize."""
    inp, exp = _load_oracle_pair(prefix, "ValhallFinalize")
    got = run_valhall_finalize(inp, bundled=False)
    if isinstance(got, tuple):
        got = got[0]
    assert got.strip() == exp.strip()
