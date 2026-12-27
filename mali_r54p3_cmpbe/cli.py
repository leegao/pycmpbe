"""Flag-compatible CLI for mali_r54p3_cmpbe matching ddk_google_r54p3_compiler.

Also provides reusable oracle execution, per-pass trace extraction, and
side-by-side --waterfall / --stop-at diff helpers shared by verify/oracle.py.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import difflib
import os
import re
import subprocess
import sys
from typing import Optional

from mali_r54p3_cmpbe.codec import parse_oracle_lir_dump
from mali_r54p3_cmpbe.config import CompilerConfig
from mali_r54p3_cmpbe.ir import LIRModule
from mali_r54p3_cmpbe.lir2llvm import Lir2LlvmLowerer, annotate_lir_from_spirv, normalize_llvm_body
from mali_r54p3_cmpbe.llvm_passes.pipeline import NEWPM_PASS_REGISTRY, run_newpm_pipeline
from mali_r54p3_cmpbe.mir_passes.pipeline import VALHALL_MIR_PASS_REGISTRY, run_mir_pipeline
from mali_r54p3_cmpbe.registry import PASS_REGISTRY
from mali_r54p3_cmpbe.schedules import PassSnapshot, run_full_lir_pipeline
from mali_r54p3_cmpbe.spirv.parser import SpirvModule, parse_spirv_file

DEFAULT_ORACLE = "third_party/prebuilts/r54p3/ddk_google_r54p3_compiler"
DEFAULT_DDK = "third_party/prebuilts/ddk/libGLES_mali.so"
DEFAULT_LIBCPP = "third_party/prebuilts/ddk/libc++_shared.so"

CORE_TO_GPU_ID: dict[str, int] = {
    "Mali-G615": 0x001C0000,
    "Mali-G715": 0x001C0000,
    "Immortalis-G720": 0x001D0000,
}

STAGE_ALIAS: dict[str, str] = {
    "auto": "auto",
    "vertex": "vertex",
    "vert": "vertex",
    "fragment": "fragment",
    "frag": "fragment",
    "compute": "compute",
    "comp": "compute",
    "geom": "geometry",
    "geometry": "geometry",
    "tesc": "tess_ctrl",
    "tess_ctrl": "tess_ctrl",
    "tese": "tess_eval",
    "tess_eval": "tess_eval",
}

ORACLE_STAGE_NAME: dict[str, str] = {
    "vertex": "vertex",
    "fragment": "fragment",
    "compute": "compute",
    "geometry": "geom",
    "tess_ctrl": "tesc",
    "tess_eval": "tese",
}

# Exact pass catalog from ddk_google_r54p3_compiler --list-passes
ORACLE_PASS_CATALOG: dict[str, list[tuple[str, str]]] = {
    "LIR": [
        ("alloca2const", "0x02ffdbc0"),
        ("conditional_select", "0x02ffdbe0"),
        ("constant_fold_blocks", "0x02ffdc00"),
        ("cse_nodes", "0x02ffdc20"),
        ("forward_tls_const", "0x02ffdc40"),
        ("geometry_static_vertex_count", "0x02ffdc60"),
        ("inline_functions", "0x02ffdc80"),
        ("legalize_cfg", "0x02ffdca0"),
        ("loop_unroll", "0x02ffdcc0"),
        ("mem2reg", "0x02ffdce0"),
        ("mix_fast_path", "0x02ffdd00"),
        ("narrow_tl_wl", "0x02ffdd20"),
        ("cmpbep_noperspective_interpolation", "0x02ffe670"),
        ("no_index_buffer_variant", "0x02ffdd40"),
        ("optimize_basic_block_joins", "0x02ffdd80"),
        ("optimize_basic_block_sequences", "0x02ffdd60"),
        ("optimize_memcpy", "0x02ffdda0"),
        ("optimize_precision", "0x02ffddc0"),
        ("pre_expand_optimize", "0x02ffdde0"),
        ("program_metadata_pass", "0x02ffde00"),
        ("range_analysis", "0x02ffde20"),
        ("reassociate_nodes", "0x02ffde40"),
        ("remove_dead_code", "0x02ffde60"),
        ("remove_per_vertex_passthroughs", "0x02ffde80"),
        ("remove_redundant_st_tile", "0x02ffdea0"),
        ("remove_undefs", "0x02ffdec0"),
        ("rewrite_sampler_transform_variant", "0x02ffdee0"),
        ("shrink_phis", "0x02ffdf20"),
        ("simplify_nodes", "0x02ffdf40"),
        ("split_blocks", "0x02ffdf60"),
        ("tls2alloca", "0x02ffdf80"),
        ("transform_for_multiview", "0x02ffdfa0"),
        ("split_vector_combine", "0x02ffdfc0"),
        ("varying_precision", "0x02ffdfe0"),
        ("vectorizer", "0x02ffe000"),
        ("workgroup2alloca", "0x02ffe020"),
        ("spirv_addr_alloc", "0x02ffe690"),
        ("spirv_per_stage_caching", "0x02ffe6b0"),
        ("coalesce_fifo_attributes", "0x02fff298"),
        ("normalize_before_llvm", "0x02feed18"),
    ],
    "LIR2LLVM": [
        ("DummyModulePass", "0x02f72f10"),
    ],
    "NewPM(Module)": [
        ("ValhallOptimizeFunctionCall", "0x02f73010"),
        ("MaliIDVSVariants", "0x02f73610"),
        ("MaliCodeGenPrepare", "0x02f74030"),
        ("MaliPilotShader", "0x02f73590"),
        ("ValhallOptimizeFunctionCallArgs", "0x02f735d0"),
        ("MaliIndexAllocation", "0x02f73690"),
        ("mali-sink-eos-intrinsics", "0x02f736d0"),
        ("mali-expand-lib-calls", "0x02f73710"),
        ("MaliUniformAllocation", "0x02f737d0"),
        ("MaliExpandLibCallsEarly", "0x02f72f90"),
        ("MaliMemDeps", "0x02f72fd0"),
        ("MaliOptimizeBarrier", "0x02f73890"),
    ],
    "NewPM(Function)": [
        ("MaliTexGatherOptimize", "0x02f73290"),
        ("MaliOptimizeNode", "0x02f732d0"),
        ("MaliScalarizer", "0x02f73190"),
        ("mali-simplifycfg", "0x02f73110"),
        ("mali-latesimplifycfg", "0x02f738d0"),
        ("MaliIC", "0x02f73090"),
        ("mali-loop-schedule", "0x02f733d0"),
        ("MaliOptimizeDiscard", "0x02f73350"),
        ("MaliDeadVectorElementRemoval", "0x02f73650"),
        ("MaliLoadStoreVectorizer", "0x02f73810"),
        ("ValhallTexLowering", "0x02f741b0"),
        ("MaliSplitSelects", "0x02f73950"),
        ("ValhallPreISel", "0x02f74330"),
        ("MaliRemoveFastMathFlags", "0x02f73250"),
        ("MaliRangeOptimize", "0x02f73550"),
        ("MaliIncreaseAlignment", "0x02f73850"),
        ("ValhallSIMDConv", "0x02f73910"),
        ("MaliInvariantContract", "0x02f73210"),
        ("MaliFindBestBlock", "0x02f73790"),
        ("MaliFindBestBlockFragment", "0x02f73750"),
        ("JumpThreadingPass", "0x02f7b6c0"),
        ("SinkingPass", "0x02f78c38"),
        ("SimplifyCFGPass", "0x02f7b000"),
        ("MaliPRE", "0x02f731d0"),
        ("SeparateConstOffsetFromGEPPass", "0x02f78bf8"),
        ("MaliTripcountTracking", "0x02f734d0"),
        ("SROAPass", "0x02f7af80"),
        ("DSEPass", "0x02f7b940"),
        ("DCEPass", "0x02f77cb8"),
        ("GVNPass", "0x02f7b8c0"),
        ("SLPVectorizerPass", "0x02f7c480"),
        ("LoopUnrollPass", "0x02f7c380"),
        ("EarlyCSEPass", "0x02f7afc0"),
        ("ADCEPass", "0x02f7b540"),
    ],
    "NewPM(Loop)": [
        ("IndVarSimplifyPass", "0x02f7b2c0"),
        ("LICMPass", "0x02f7b180"),
        ("LoopDeletionPass", "0x02f7b300"),
    ],
    "Valhall-MIR": [
        ("ValhallDAGToDAGISel", "0x02f74660"),
        ("FinalizeISel", "0x02f8a8c0"),
        ("ValhallPilotOffset", "0x02f71a88"),
        ("ValhallQuadDivergentTex", "0x02f71f18"),
        ("MachineBlockPlacement", "0x02f8b958"),
        ("TailDuplicateBase", "0x02f8e250"),
        ("TailDuplicateBase", "0x02f8e318"),
        ("OptimizePHIs", "0x02f8cf28"),
        ("StackColoring", "0x02f8e0c0"),
        ("LocalStackSlotPass", "0x02f8b658"),
        ("DeadMachineInstructionElim", "0x02f8a5a0"),
        ("MaliVRegLiveOverLoops", "0x02f8cd98"),
        ("MachineLICMBase", "0x02f8be88"),
        ("ValhallTruncateImmediates", "0x02f75080"),
        ("MachineCSE", "0x02f8bad8"),
        ("PeepholeOptimizer", "0x02f8d0b8"),
        ("MaliRemoveKillFlag", "0x02f86a40"),
        ("ValhallTexCombine", "0x02f74f10"),
        ("ValhallMachineOptimizeNode", "0x02f71830"),
        ("MachineSinking", "0x02f8cc08"),
        ("ValhallAllocateFAU", "0x02f6f8a8"),
        ("ValhallConstCSE", "0x02f6fce0"),
        ("ValhallOptimizeRegSequence", "0x02f718f8"),
        ("ValhallPropagateOutputModifiers", "0x02f703e8"),
        ("ValhallPropagateInputModifiers", "0x02f70320"),
        ("ValhallPeepholeOptimizer", "0x02f719c0"),
        ("MaliPreRegAlloc", "0x02f87088"),
        ("ValhallSmallConstantPropagation", "0x02f72300"),
        ("ValhallProcessImplicitDefs", "0x02f71e50"),
        ("ValhallGlobalConstProp", "0x02f70258"),
        ("ValhallExpandBlend", "0x02f6ff38"),
        ("ValhallUpdateMode", "0x02f75210"),
        ("ValhallBreakLiveRange", "0x02f6fb50"),
        ("ValhallCreateImmSequence", "0x02f6fe70"),
        ("DetectDeadLanes", "0x02f8a668"),
        ("ProcessImplicitDefs", "0x02f8d318"),
        ("UnreachableMachineBlockElim", "0x02f90080"),
        ("PHIElimination", "0x02f8cff0"),
        ("TwoAddressInstructionPass", "0x02f8ff10"),
        ("LiveIntervals", "0x02f8b2a8"),
        ("RegisterCoalescer", "0x02f8d9e8"),
        ("RenameIndependentSubregs", "0x02f8dbd8"),
        ("MachineScheduler", "0x02f8c698"),
        ("MachineScheduler", "0x02f8c7a0"),
        ("RAGreedy", "0x02f8d730"),
        ("VirtRegRewriter", "0x02f90210"),
        ("StackSlotColoring", "0x02f8e188"),
        ("ValhallUnspiller", "0x02f75148"),
        ("ValhallSIMDStateSaveRestore", "0x02f71fe0"),
        ("PostRAMachineSinking", "0x02f8ccd0"),
        ("ValhallPostRALICM", "0x02f71b50"),
        ("ShrinkWrap", "0x02f8de20"),
        ("PEI", "0x02f8d4b0"),
        ("ValhallSpillVectorizer", "0x02f723c8"),
        ("TailDuplicateBase", "0x02f8e250"),
        ("TailDuplicateBase", "0x02f8e318"),
        ("MachineCopyPropagation", "0x02f8bba0"),
        ("ExpandPostRA", "0x02f8a7f8"),
        ("ValhallInstructionPatcher", "0x02f71460"),
        ("ValhallPostRAOptimizeNode", "0x02f71c18"),
        ("BranchFolderPass", "0x02f8a228"),
        ("ValhallSingleBackEdge", "0x02f72170"),
        ("ValhallConvergence", "0x02f6fda8"),
        ("ValhallLegalizeEmptyBlocks", "0x02f71768"),
        ("ValhallPreAntiDepSched", "0x02f71ce0"),
        ("PostMachineScheduler", "0x02f8c8a0"),
        ("MaliFIElimination", "0x02f8d3e0"),
        ("ValhallExpandViewportTransform", "0x02f70000"),
        ("ValhallFixedWaits", "0x02f752d8"),
        ("ValhallClauseDepAnalysis", "0x02f6fc18"),
        ("ValhallFinalize", "0x02f700c8"),
        ("ValhallStaticInstrCount", "0x02f72558"),
    ],
}

IMPLEMENTED_LIR_PASSES: set[str] = set(PASS_REGISTRY.keys())
IMPLEMENTED_LIR2LLVM_PASSES: set[str] = {"DummyModulePass", "lir2llvm"}
IMPLEMENTED_NEWPM_PASSES: set[str] = set(NEWPM_PASS_REGISTRY.keys())
ALL_MIR_PASSES: set[str] = {name for name, _ in ORACLE_PASS_CATALOG["Valhall-MIR"]}
IMPLEMENTED_MIR_PASSES: set[str] = set(VALHALL_MIR_PASS_REGISTRY.keys())
UNIMPLEMENTED_PASS_STAGE: dict[str, str] = {
    name: stage
    for stage in ("NewPM(Module)", "NewPM(Function)", "NewPM(Loop)", "Valhall-MIR")
    for name, _ in ORACLE_PASS_CATALOG[stage]
    if name not in IMPLEMENTED_NEWPM_PASSES and name not in IMPLEMENTED_MIR_PASSES
}
ALL_KNOWN_PASSES: set[str] = (
    IMPLEMENTED_LIR_PASSES
    | IMPLEMENTED_LIR2LLVM_PASSES
    | IMPLEMENTED_NEWPM_PASSES
    | IMPLEMENTED_MIR_PASSES
    | set(UNIMPLEMENTED_PASS_STAGE.keys())
)

IMPLEMENTED_EMIT_MODES: set[str] = {"lir", "lir-full", "ll", "llvm-ir"}
UNIMPLEMENTED_EMIT_MODES: set[str] = {"isa", "isa-objc", "isa-bin", "isa-ir", "bisect", "equiv-bundle", "all"}


class UnsupportedPassError(NotImplementedError):
    """Raised when a CLI request targets a pass or emit stage not yet implemented."""


@dataclass
class OraclePassDump:
    pass_num: int
    pass_name: str
    occurrence: int
    num_bbs: int
    num_nodes: int
    body: str


@dataclass
class OracleNewPMDump:
    pass_name: str
    occurrence: int
    body: str


@dataclass
class OracleMIRDump:
    pass_name: str
    occurrence: int
    changed: bool
    body: str


_MIR_HDR_RE = re.compile(
    r"^=== \[PASS: ([^\]]+)\] Valhall MachineFunction MIR \(\d+ bytes, changed=([01])\) ===$"
)


@dataclass
class OracleRunResult:
    stdout: str
    stderr: str
    returncode: int
    pass_dumps: list[OraclePassDump] = field(default_factory=list)
    llvm_ir: Optional[str] = None
    newpm_dumps: list[OracleNewPMDump] = field(default_factory=list)
    mir_dumps: list[OracleMIRDump] = field(default_factory=list)

    def legalize_dumps(self) -> list[str]:
        return [d.body for d in self.pass_dumps if d.pass_name == "legalize_cfg" and d.body.strip()]


@dataclass
class CompileResult:
    spirv_module: Optional[SpirvModule]
    config: CompilerConfig
    lir_module: LIRModule
    trace: list[PassSnapshot] = field(default_factory=list)
    llvm_ir: Optional[str] = None
    stopped_at: Optional[str] = None


@dataclass
class StageComparison:
    stage_label: str
    pass_name: str
    occurrence: int
    layer: str  # "LIR" | "LLVM-IR"
    matched: bool
    py_text: str
    oracle_text: str


@dataclass
class WaterfallReport:
    shader: str
    stage: str
    comparisons: list[StageComparison] = field(default_factory=list)
    first_divergence: Optional[StageComparison] = None
    target_comparison: Optional[StageComparison] = None

    @property
    def is_exact(self) -> bool:
        return self.first_divergence is None


_PASS_HDR_RE = re.compile(
    r"^=== \[CMPBE LIR PASS #(\d+): ([^\]]+)\] BBs=(\d+) LIRNodes=(\d+)"
)
_LLVM_ENTRY_RE = re.compile(
    r"^=== \[STAGE: lir2llvm / DummyModulePass Entry\] LLVM Module IR \(\d+ bytes\) ===\s*$"
)
_NEWPM_HDR_RE = re.compile(
    r"^=== \[NewPM PASS: ([^\]]+)\] LLVM IR \(\d+ bytes\) ===\s*$"
)


def strip_stop_occurrence(stop_at: Optional[str]) -> Optional[str]:
    if not stop_at:
        return None
    if ":" in stop_at:
        name, occ = stop_at.rsplit(":", 1)
        if occ.isdigit():
            return name
    return stop_at


def validate_requested_pipeline(emit: str, stop_at: Optional[str], pass_filter: Optional[str] = None) -> None:
    """Enforce pass-boundary gating: error cleanly on unimplemented passes or emit stages."""
    for label, pname in (("--stop-at", strip_stop_occurrence(stop_at)), ("--pass", strip_stop_occurrence(pass_filter))):
        if pname is None:
            continue
        if pname in UNIMPLEMENTED_PASS_STAGE:
            stage = UNIMPLEMENTED_PASS_STAGE[pname]
            raise UnsupportedPassError(
                f"{label} '{pname}' belongs to stage [{stage}], which is not implemented yet "
                f"(implemented stages: [LIR], [LIR2LLVM] / DummyModulePass)."
            )
        if pname not in ALL_KNOWN_PASSES:
            raise ValueError(f"Unknown pass name for {label}: '{pname}'. Use --list-passes to inspect valid names.")

    if stop_at is None and emit in UNIMPLEMENTED_EMIT_MODES:
        raise UnsupportedPassError(
            f"--emit '{emit}' requires unimplemented stages [NewPM(Module)], [NewPM(Function)], and [Valhall-MIR]. "
            f"Use --emit lir|lir-full|ll|llvm-ir or pass --stop-at <LIR_or_LIR2LLVM_pass>."
        )


def format_list_passes() -> str:
    """Format --list-passes output matching ddk_google_r54p3_compiler."""
    lines: list[str] = []
    for section, entries in ORACLE_PASS_CATALOG.items():
        lines.append("")
        lines.append(f"[{section}]")
        for name, rva in entries:
            status = "" if (name in IMPLEMENTED_LIR_PASSES or name in IMPLEMENTED_LIR2LLVM_PASSES or name in IMPLEMENTED_NEWPM_PASSES or name in IMPLEMENTED_MIR_PASSES) else " [unimplemented]"
            lines.append(f"  {name} (slot_rva={rva}){status}")
    return "\n".join(lines) + "\n"


def extract_all_oracle_newpm_dumps(stdout: str) -> list[OracleNewPMDump]:
    """Parse every === [NewPM PASS: <name>] LLVM IR === block from oracle stdout."""
    newpm_dumps: list[OracleNewPMDump] = []
    occ_counts: dict[str, int] = {}
    cur_newpm: Optional[tuple[str, int]] = None
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_newpm, cur_buf
        if cur_newpm is not None:
            pname, occ = cur_newpm
            newpm_dumps.append(OracleNewPMDump(pass_name=pname, occurrence=occ, body="\n".join(cur_buf).strip()))
            cur_newpm = None
            cur_buf = []

    for line in stdout.splitlines():
        mn = _NEWPM_HDR_RE.match(line)
        if mn:
            flush()
            pname = mn.group(1).strip()
            occ = occ_counts.get(pname, 0) + 1
            occ_counts[pname] = occ
            cur_newpm = (pname, occ)
            cur_buf = []
            continue
        if line.startswith("=== [STAGE:") or line.startswith("=== [PASS:") or line.startswith("=== [Valhall") or _PASS_HDR_RE.match(line):
            flush()
            continue
        if cur_newpm is not None:
            cur_buf.append(line)
    flush()
    return newpm_dumps


_MIR_MD_SCOPE_RE = re.compile(r", !(?:alias\.scope|noalias|tbaa) !\d+")


def normalize_mir_body(mir_text: str) -> list[str]:
    """Normalize a Valhall MachineFunction MIR dump for deterministic comparison."""
    out: list[str] = []
    for raw in mir_text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if " :: (" in line:
            head, tail = line.split(" :: (", 1)
            tail = _MIR_MD_SCOPE_RE.sub("", tail)
            if tail.startswith("invariant load "):
                tail = "load " + tail[len("invariant load "):]
            line = f"{head} :: ({tail}"
        out.append(line)
    return out


def extract_all_oracle_mir_dumps(stdout: str) -> list[OracleMIRDump]:
    """Parse every === [PASS: <name>] Valhall MachineFunction MIR === block from oracle stdout."""
    mir_dumps: list[OracleMIRDump] = []
    occ_counts: dict[str, int] = {}
    cur_mir: Optional[tuple[str, int, bool]] = None
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_mir, cur_buf
        if cur_mir is not None:
            pname, occ, chg = cur_mir
            mir_dumps.append(
                OracleMIRDump(pass_name=pname, occurrence=occ, changed=chg, body="\n".join(cur_buf).strip())
            )
            cur_mir = None
            cur_buf = []

    for line in stdout.splitlines():
        mm = _MIR_HDR_RE.match(line)
        if mm:
            flush()
            pname = mm.group(1).strip()
            chg = mm.group(2) == "1"
            occ = occ_counts.get(pname, 0) + 1
            occ_counts[pname] = occ
            cur_mir = (pname, occ, chg)
            cur_buf = []
            continue
        if line.startswith("=== ["):
            flush()
            continue
        if cur_mir is not None:
            cur_buf.append(line)
    flush()
    return mir_dumps


def extract_all_oracle_pass_dumps(
    stdout: str,
) -> tuple[list[OraclePassDump], Optional[str]]:
    """Parse every LIR pass dump, lir2llvm entry IR, and NewPM LLVM-IR pass dumps."""
    dumps: list[OraclePassDump] = []
    newpm_dumps: list[OracleNewPMDump] = []
    occ_counts: dict[str, int] = {}
    newpm_occ_counts: dict[str, int] = {}
    cur_meta: Optional[tuple[int, str, int, int, int]] = None
    cur_buf: list[str] = []

    cur_newpm: Optional[tuple[str, int]] = None
    cur_newpm_buf: list[str] = []

    llvm_lines: list[str] = []
    in_llvm = False

    def flush_lir() -> None:
        nonlocal cur_meta, cur_buf
        if cur_meta is not None:
            pnum, pname, occ, bbs, nodes = cur_meta
            dumps.append(
                OraclePassDump(
                    pass_num=pnum,
                    pass_name=pname,
                    occurrence=occ,
                    num_bbs=bbs,
                    num_nodes=nodes,
                    body="\n".join(cur_buf).strip(),
                )
            )
            cur_meta = None
            cur_buf = []

    def flush_newpm() -> None:
        nonlocal cur_newpm, cur_newpm_buf
        if cur_newpm is not None:
            pname, occ = cur_newpm
            newpm_dumps.append(
                OracleNewPMDump(
                    pass_name=pname,
                    occurrence=occ,
                    body="\n".join(cur_newpm_buf).strip(),
                )
            )
            cur_newpm = None
            cur_newpm_buf = []

    for line in stdout.splitlines():
        if _LLVM_ENTRY_RE.match(line):
            flush_lir()
            flush_newpm()
            in_llvm = True
            llvm_lines = []
            continue
        mn = _NEWPM_HDR_RE.match(line)
        if mn:
            flush_lir()
            flush_newpm()
            in_llvm = False
            pname = mn.group(1).strip()
            occ = newpm_occ_counts.get(pname, 0) + 1
            newpm_occ_counts[pname] = occ
            cur_newpm = (pname, occ)
            cur_newpm_buf = []
            continue
        if line.startswith("=== [STAGE:") or line.startswith("=== [PASS:") or line.startswith("=== [Valhall"):
            flush_lir()
            flush_newpm()
            in_llvm = False
            continue
        m = _PASS_HDR_RE.match(line)
        if m:
            flush_lir()
            flush_newpm()
            in_llvm = False
            pnum = int(m.group(1))
            pname = m.group(2)
            bbs = int(m.group(3))
            nodes = int(m.group(4))
            occ = occ_counts.get(pname, 0) + 1
            occ_counts[pname] = occ
            cur_meta = (pnum, pname, occ, bbs, nodes)
            continue
        if cur_meta is not None:
            cur_buf.append(line)
        elif cur_newpm is not None:
            cur_newpm_buf.append(line)
        elif in_llvm:
            llvm_lines.append(line)

    flush_lir()
    flush_newpm()
    llvm_ir = "\n".join(llvm_lines).strip() if llvm_lines else None
    return dumps, llvm_ir


def run_oracle(
    spirv_path: str,
    *,
    stage: str = "auto",
    entry: Optional[str] = None,
    emit: str = "lir-full",
    stop_at: Optional[str] = None,
    pass_filter: Optional[str] = None,
    core: Optional[str] = None,
    gpu_id: Optional[str] = None,
    timeout: int = 20,
    oracle_bin: str = DEFAULT_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
) -> OracleRunResult:
    """Invoke ddk_google_r54p3_compiler with pinned DDK runtime paths and parse its output."""
    env = os.environ.copy()
    env["MALI_LIR_DUMP_FULL"] = "1"
    if os.path.exists(ddk_so):
        env.setdefault("MALI_AOT_DRIVER_SO", os.path.abspath(ddk_so))
    if os.path.exists(libcpp_so):
        env.setdefault("MALI_AOT_LIBCPP_SO", os.path.abspath(libcpp_so))

    cmd = [oracle_bin, "--spirv", spirv_path, "--emit", emit, "--timeout", str(timeout)]
    if stage and stage != "auto":
        cmd.extend(["--stage", ORACLE_STAGE_NAME.get(stage, stage)])
    if entry:
        cmd.extend(["--entry", entry])
    if core:
        cmd.extend(["--core", core])
    if gpu_id:
        cmd.extend(["--gpu-id", gpu_id])
    if stop_at:
        cmd.extend(["--stop-at", strip_stop_occurrence(stop_at) or stop_at])
    if pass_filter:
        cmd.extend(["--pass", pass_filter])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout + 10)
    dumps, llvm_ir = extract_all_oracle_pass_dumps(proc.stdout)
    newpm_dumps = extract_all_oracle_newpm_dumps(proc.stdout)
    mir_dumps = extract_all_oracle_mir_dumps(proc.stdout)
    return OracleRunResult(
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
        pass_dumps=dumps,
        llvm_ir=llvm_ir,
        newpm_dumps=newpm_dumps,
        mir_dumps=mir_dumps,
    )


def build_lir_module_from_legalize_dumps(legalize_dumps: list[str]) -> LIRModule:
    """Construct a multi-function LIRModule from one or more legalize_cfg dumps."""
    if not legalize_dumps:
        raise ValueError("Cannot build LIRModule from empty legalize_dumps")
    mod = parse_oracle_lir_dump(legalize_dumps[0], name="fn_0" if len(legalize_dumps) > 1 else "__start")
    for idx, extra in enumerate(legalize_dumps[1:], 1):
        fn_name = "__start" if idx == len(legalize_dumps) - 1 else f"fn_{idx}"
        mod.functions.append(parse_oracle_lir_dump(extra, name=fn_name).functions[0])
    return mod


def compile_spirv_to_lir_and_llvm(
    spirv_path: str,
    *,
    stage: str = "auto",
    entry: Optional[str] = None,
    core: str = "Mali-G615",
    gpu_id: Optional[int] = None,
    emit: str = "lir-full",
    stop_at: Optional[str] = None,
    start_after: Optional[str] = None,
    enable_passes: Optional[set[str]] = None,
    disable_passes: Optional[set[str]] = None,
    only_passes: Optional[list[str]] = None,
    initial_lir_dumps: Optional[list[str]] = None,
    oracle_bin: str = DEFAULT_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
    timeout: int = 20,
    record_trace: bool = True,
) -> CompileResult:
    """Parse SPIR-V, run the Python LIR pipeline up to stop_at, and optionally lower to LLVM-IR."""
    validate_requested_pipeline(emit, stop_at)

    spv_mod = parse_spirv_file(spirv_path)
    resolved_stage = STAGE_ALIAS.get(stage, stage)
    if resolved_stage == "auto":
        detected = spv_mod.detect_stage(entry)
        resolved_stage = STAGE_ALIAS.get(detected or "fragment", "fragment")

    resolved_gpu_id = gpu_id if gpu_id is not None else CORE_TO_GPU_ID.get(core, 0x001C0000)
    cfg = CompilerConfig(gpu_id=resolved_gpu_id, language="spirv", stage=resolved_stage)

    if initial_lir_dumps is None:
        ores = run_oracle(
            spirv_path,
            stage=resolved_stage,
            entry=entry,
            emit="lir-full",
            stop_at="legalize_cfg",
            core=core,
            timeout=timeout,
            oracle_bin=oracle_bin,
            ddk_so=ddk_so,
            libcpp_so=libcpp_so,
        )
        initial_lir_dumps = ores.legalize_dumps()
        if not initial_lir_dumps:
            raise RuntimeError(f"Oracle produced no legalize_cfg LIR dump for {spirv_path}")

    mod = build_lir_module_from_legalize_dumps(initial_lir_dumps)
    annotate_lir_from_spirv(mod, spv_mod)

    stop_base = strip_stop_occurrence(stop_at)
    lir_stop = stop_at if (stop_base in IMPLEMENTED_LIR_PASSES) else None
    trace: list[PassSnapshot] = []
    run_full_lir_pipeline(
        mod,
        cfg,
        stop_at=lir_stop,
        start_after=start_after,
        enable_passes=enable_passes,
        disable_passes=disable_passes,
        only_passes=only_passes,
        trace=trace if record_trace else None,
    )

    llvm_ir: Optional[str] = None
    wants_llvm = (stop_base in IMPLEMENTED_LIR2LLVM_PASSES) or (
        lir_stop is None and emit in ("ll", "llvm-ir")
    )
    if wants_llvm:
        llvm_ir = Lir2LlvmLowerer(mod, cfg).lower().ir_text

    return CompileResult(
        spirv_module=spv_mod,
        config=cfg,
        lir_module=mod,
        trace=trace,
        llvm_ir=llvm_ir,
        stopped_at=stop_at,
    )


def format_side_by_side_diff(
    left_title: str,
    left_text: str,
    right_title: str,
    right_text: str,
    *,
    col_width: int = 58,
    context: int = 3,
    show_all: bool = False,
) -> str:
    """Render a clean side-by-side instruction diff between Python and Oracle IR."""
    left_lines = left_text.splitlines()
    right_lines = right_text.splitlines()
    sm = difflib.SequenceMatcher(None, left_lines, right_lines, autojunk=False)

    def trunc(s: str) -> str:
        if len(s) <= col_width:
            return s.ljust(col_width)
        return s[: col_width - 1] + "~"

    sep = "-" * (col_width + 7) + "+" + "-" * (col_width + 7)
    out = [
        f"{'LINE':>4s} | {left_title:<{col_width}s} | {'LINE':>4s} | {right_title:<{col_width}s}",
        sep,
    ]

    groups = [sm.get_opcodes()] if show_all else list(sm.get_grouped_opcodes(context))
    if not groups:
        out.append("  (identical)")
        return "\n".join(out)

    for g_idx, group in enumerate(groups):
        if g_idx > 0:
            out.append(f"{'...':>4s} | {'...':<{col_width}s} | {'...':>4s} | {'...':<{col_width}s}")
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for li, ri in zip(range(i1, i2), range(j1, j2)):
                    out.append(f"{li + 1:4d}   {trunc(left_lines[li])} | {ri + 1:4d}   {trunc(right_lines[ri])}")
            elif tag == "replace":
                n = max(i2 - i1, j2 - j1)
                for k in range(n):
                    lstr = f"{i1 + k + 1:4d} | {trunc(left_lines[i1 + k])}" if i1 + k < i2 else f"{'':4s} | {'':<{col_width}s}"
                    rstr = f"{j1 + k + 1:4d} | {trunc(right_lines[j1 + k])}" if j1 + k < j2 else f"{'':4s} | {'':<{col_width}s}"
                    out.append(f"{lstr} | {rstr}")
            elif tag == "delete":
                for li in range(i1, i2):
                    out.append(f"{li + 1:4d} < {trunc(left_lines[li])} | {'':4s}   {'':<{col_width}s}")
            elif tag == "insert":
                for ri in range(j1, j2):
                    out.append(f"{'':4s}   {'':<{col_width}s} | {ri + 1:4d} > {trunc(right_lines[ri])}")
    return "\n".join(out)


_CONST_SCALAR_INT_RE = re.compile(
    r"(CONST\.(?:(?:i|b)(8|16|32)|f(16)|v(2|3|4)(?:i|b|f)(8|16))\s+)(\d+)\s+\(0x([0-9a-fA-F]+)\)"
)


def mask_oracle_const_padding(lir_text: str) -> str:
    """Mask uninitialized upper-bit padding emitted by the C oracle's 64-bit CONST dumper.

    In libGLES_mali.so, cmpbe_build_constant_generic_broadcast (0x1da0f60) writes
    only elem_bytes (1/2/4 bytes) for scalar i8/b8/i16/b16/i32/b32 constants while
    the text dumper reads a 64-bit word. Masking to the declared scalar bitwidth
    normalizes e.g. CONST.b16 0x8000a0000 -> 0 (0x0) and CONST.i32 0x100000010 -> 16 (0x10).
    """
    def _repl(m: re.Match[str]) -> str:
        prefix = m.group(1)
        if m.group(4) and m.group(5):
            bits = int(m.group(4)) * int(m.group(5))
        else:
            bits = int(m.group(2) or m.group(3))
        hex_s = m.group(7)
        mask = (1 << bits) - 1
        val = int(hex_s, 16) & mask
        return f"{prefix}{val} ({hex(val)})"

    return _CONST_SCALAR_INT_RE.sub(_repl, lir_text)


def compare_waterfall(
    spirv_path: str,
    *,
    stage: str = "auto",
    entry: Optional[str] = None,
    core: str = "Mali-G615",
    stop_at: Optional[str] = None,
    start_from: Optional[str] = None,
    include_llvm: bool = True,
    include_newpm: bool = True,
    include_mir: bool = True,
    oracle_bin: str = DEFAULT_ORACLE,
    ddk_so: str = DEFAULT_DDK,
    libcpp_so: str = DEFAULT_LIBCPP,
    timeout: int = 20,
) -> WaterfallReport:
    """Compare Python vs Oracle at every LIR subpass (and lir2llvm) to locate the first divergence."""
    validate_requested_pipeline("lir-full", stop_at)

    spv_mod = parse_spirv_file(spirv_path)
    resolved_stage = STAGE_ALIAS.get(stage, stage)
    if resolved_stage == "auto":
        detected = spv_mod.detect_stage(entry)
        resolved_stage = STAGE_ALIAS.get(detected or "fragment", "fragment")

    stop_base = strip_stop_occurrence(stop_at)
    want_mir = (
        include_llvm
        and include_newpm
        and include_mir
        and (stop_base is None or stop_base in IMPLEMENTED_MIR_PASSES)
    )
    want_newpm = include_llvm and include_newpm and (stop_base not in IMPLEMENTED_LIR_PASSES) and (stop_base not in IMPLEMENTED_LIR2LLVM_PASSES)
    if stop_base in IMPLEMENTED_LIR_PASSES and (not stop_at or ":" not in stop_at):
        oracle_emit = "lir-full"
        oracle_stop = stop_base
    elif want_mir:
        oracle_emit = "all"
        oracle_stop = stop_base if (stop_base in IMPLEMENTED_MIR_PASSES and (not stop_at or ":" not in stop_at)) else "ValhallFinalize"
    elif want_newpm:
        oracle_emit = "all"
        oracle_stop = stop_base if (stop_base in IMPLEMENTED_NEWPM_PASSES and (not stop_at or ":" not in stop_at)) else "MaliSplitSelects"
    else:
        oracle_emit = "lir-full"
        oracle_stop = "DummyModulePass"
    ores = run_oracle(
        spirv_path,
        stage=resolved_stage,
        entry=entry,
        emit=oracle_emit,
        stop_at=oracle_stop,
        core=core,
        timeout=timeout,
        oracle_bin=oracle_bin,
        ddk_so=ddk_so,
        libcpp_so=libcpp_so,
    )

    legalize_dumps = ores.legalize_dumps()
    if not legalize_dumps:
        raise RuntimeError(f"Oracle emitted no legalize_cfg dump for {spirv_path}")

    # Optional oracle-stage seeding (--start-from <stage[:occ]>):
    # Allows isolating downstream LIR or NewPM passes by seeding from the
    # oracle's reference IR at the requested stage.
    start_base = strip_stop_occurrence(start_from) if start_from else None
    start_occ = 1
    if start_from and ":" in start_from:
        _, _occ_s = start_from.rsplit(":", 1)
        if _occ_s.isdigit():
            start_occ = int(_occ_s)

    if start_base in ("DummyModulePass", "newpm"):
        report = WaterfallReport(shader=os.path.basename(spirv_path), stage=resolved_stage)
        if ores.llvm_ir is not None and want_newpm and ores.newpm_dumps:
            newpm_seq = [d.pass_name for d in ores.newpm_dumps]
            newpm_stop = stop_at if stop_base in IMPLEMENTED_NEWPM_PASSES else None
            _, py_newpm_snaps = run_newpm_pipeline(
                ores.llvm_ir,
                pass_sequence=newpm_seq,
                stop_at=newpm_stop,
            )
            py_npm_by_key = {(sn.pass_name, sn.occurrence): sn for sn in py_newpm_snaps}
            npm_occ: dict[str, int] = {}
            for idx_npm, od_npm in enumerate(ores.newpm_dumps, 1):
                nocc = npm_occ.get(od_npm.pass_name, 0) + 1
                npm_occ[od_npm.pass_name] = nocc
                snap_npm = py_npm_by_key.get((od_npm.pass_name, nocc))
                if snap_npm is None:
                    continue
                py_body = "\n".join(normalize_llvm_body(snap_npm.ir_text))
                or_body = "\n".join(normalize_llvm_body(od_npm.body))
                comp_npm = StageComparison(
                    stage_label=f"NewPM #{idx_npm:02d}: {od_npm.pass_name} (occ={nocc})",
                    pass_name=od_npm.pass_name,
                    occurrence=nocc,
                    layer="NewPM",
                    matched=(py_body == or_body),
                    py_text=py_body,
                    oracle_text=or_body,
                )
                report.comparisons.append(comp_npm)
                if not comp_npm.matched and report.first_divergence is None:
                    report.first_divergence = comp_npm
            if want_mir and ores.mir_dumps:
                last_llvm = py_newpm_snaps[-1].ir_text if py_newpm_snaps else ores.llvm_ir
                mir_seq = [d.pass_name for d in ores.mir_dumps]
                mir_stop = stop_at if stop_base in IMPLEMENTED_MIR_PASSES else None
                _, py_mir_snaps = run_mir_pipeline(last_llvm, pass_sequence=mir_seq, stop_at=mir_stop)
                for idx_m, (msnap, mod) in enumerate(zip(py_mir_snaps, ores.mir_dumps), 1):
                    py_m = "\n".join(normalize_mir_body(msnap.mir_text))
                    or_m = "\n".join(normalize_mir_body(mod.body))
                    m_comp = StageComparison(
                        stage_label=f"MIR #{idx_m:02d}: {mod.pass_name} (occ={mod.occurrence})",
                        pass_name=mod.pass_name,
                        occurrence=mod.occurrence,
                        layer="MIR",
                        matched=(py_m == or_m),
                        py_text=py_m,
                        oracle_text=or_m,
                    )
                    report.comparisons.append(m_comp)
                    if not m_comp.matched and report.first_divergence is None:
                        report.first_divergence = m_comp
        if stop_at is not None and report.comparisons:
            report.target_comparison = report.comparisons[-1]
        return report

    if start_base == "mir":
        report = WaterfallReport(shader=os.path.basename(spirv_path), stage=resolved_stage)
        if ores.newpm_dumps and ores.mir_dumps:
            last_llvm = ores.newpm_dumps[-1].body
            mir_seq = [d.pass_name for d in ores.mir_dumps]
            mir_stop = stop_at if stop_base in IMPLEMENTED_MIR_PASSES else None
            _, py_mir_snaps = run_mir_pipeline(last_llvm, pass_sequence=mir_seq, stop_at=mir_stop)
            for idx_m, (msnap, mod) in enumerate(zip(py_mir_snaps, ores.mir_dumps), 1):
                py_m = "\n".join(normalize_mir_body(msnap.mir_text))
                or_m = "\n".join(normalize_mir_body(mod.body))
                m_comp = StageComparison(
                    stage_label=f"MIR #{idx_m:02d}: {mod.pass_name} (occ={mod.occurrence})",
                    pass_name=mod.pass_name,
                    occurrence=mod.occurrence,
                    layer="MIR",
                    matched=(py_m == or_m),
                    py_text=py_m,
                    oracle_text=or_m,
                )
                report.comparisons.append(m_comp)
                if not m_comp.matched and report.first_divergence is None:
                    report.first_divergence = m_comp
        if stop_at is not None and report.comparisons:
            report.target_comparison = report.comparisons[-1]
        return report

    seed_dumps = legalize_dumps
    lir_start_after: Optional[str] = None
    if start_base in IMPLEMENTED_LIR_PASSES:
        seen_s = 0
        matched_od = None
        for od_s in ores.pass_dumps:
            if od_s.body.strip() and od_s.pass_name == start_base:
                seen_s += 1
                if seen_s == start_occ:
                    matched_od = od_s
                    break
        if matched_od is None:
            raise RuntimeError(f"Oracle emitted no dump for --start-from {start_from}")
        seed_dumps = [matched_od.body]
        lir_start_after = f"{start_base}:{start_occ}"

    py_res = compile_spirv_to_lir_and_llvm(
        spirv_path,
        stage=resolved_stage,
        entry=entry,
        core=core,
        emit="llvm-ir" if (include_llvm and stop_base not in IMPLEMENTED_LIR_PASSES) else "lir-full",
        stop_at=stop_at if stop_base in (IMPLEMENTED_LIR_PASSES | IMPLEMENTED_LIR2LLVM_PASSES) else None,
        start_after=lir_start_after,
        initial_lir_dumps=seed_dumps,
        oracle_bin=oracle_bin,
        ddk_so=ddk_so,
        libcpp_so=libcpp_so,
        timeout=timeout,
        record_trace=True,
    )

    # Index Python snapshots by (pass_name, occurrence)
    py_by_key: dict[tuple[str, int], PassSnapshot] = {
        (snap.pass_name, snap.occurrence): snap for snap in py_res.trace
    }
    # When multiple legalize_cfg functions exist in oracle output, map oracle occurrences
    # after the initial multi-function prefix cleanly onto our post-inline entry dumps.
    non_empty_oracle = [d for d in ores.pass_dumps if d.body.strip()]
    # Count non-empty oracle dumps per pass_name (skipping helper fn dumps before inline_functions)
    oracle_occ: dict[str, int] = {}
    helper_count = max(0, len(legalize_dumps) - 1)
    pre_inline_seen: dict[str, int] = {}
    pre_inline_passes = {"legalize_cfg", "split_blocks"}

    report = WaterfallReport(shader=os.path.basename(spirv_path), stage=resolved_stage)
    for od in non_empty_oracle:
        if helper_count > 0 and od.pass_name in pre_inline_passes:
            pre_inline_seen[od.pass_name] = pre_inline_seen.get(od.pass_name, 0) + 1
            if pre_inline_seen[od.pass_name] <= helper_count:
                continue
        occ = oracle_occ.get(od.pass_name, 0) + 1
        oracle_occ[od.pass_name] = occ
        snap = py_by_key.get((od.pass_name, occ))
        if snap is None:
            continue
        py_txt = mask_oracle_const_padding(snap.dump.strip())
        raw_or = od.body.strip()
        if "-- [cmpbe_program function " in raw_or:
            parts = re.split(r"(?m)^\s*-- \[cmpbe_program function \d+/\d+\] --\s*$", raw_or)
            raw_or = parts[-1].strip()
        or_txt = mask_oracle_const_padding(raw_or)
        comp = StageComparison(
            stage_label=f"LIR #{od.pass_num:02d}: {od.pass_name} (occ={occ})",
            pass_name=od.pass_name,
            occurrence=occ,
            layer="LIR",
            matched=(py_txt == or_txt),
            py_text=py_txt,
            oracle_text=or_txt,
        )
        report.comparisons.append(comp)
        if not comp.matched and report.first_divergence is None:
            report.first_divergence = comp

    # Compare lir2llvm / DummyModulePass if requested and not stopped inside LIR
    if include_llvm and stop_base not in IMPLEMENTED_LIR_PASSES and py_res.llvm_ir is not None:
        ref_ll_raw = ores.llvm_ir
        if ref_ll_raw is None:
            ores_ll = run_oracle(
                spirv_path,
                stage=resolved_stage,
                entry=entry,
                emit="lir",
                pass_filter="lir2llvm",
                core=core,
                timeout=timeout,
                oracle_bin=oracle_bin,
                ddk_so=ddk_so,
                libcpp_so=libcpp_so,
            )
            ref_ll_raw = ores_ll.llvm_ir
        if ref_ll_raw is not None:
            py_ll = "\n".join(normalize_llvm_body(py_res.llvm_ir))
            or_ll = "\n".join(normalize_llvm_body(ref_ll_raw))
            comp = StageComparison(
                stage_label="LIR2LLVM: DummyModulePass",
                pass_name="DummyModulePass",
                occurrence=1,
                layer="LLVM-IR",
                matched=(py_ll == or_ll),
                py_text=py_ll,
                oracle_text=or_ll,
            )
            report.comparisons.append(comp)
            if not comp.matched and report.first_divergence is None:
                report.first_divergence = comp

            if want_newpm and ores.newpm_dumps:
                newpm_seq = [d.pass_name for d in ores.newpm_dumps]
                newpm_stop = stop_at if stop_base in IMPLEMENTED_NEWPM_PASSES else None
                _, py_newpm_snaps = run_newpm_pipeline(
                    py_res.llvm_ir,
                    pass_sequence=newpm_seq,
                    stop_at=newpm_stop,
                )
                for idx, (snap, od) in enumerate(zip(py_newpm_snaps, ores.newpm_dumps), 1):
                    py_np = "\n".join(normalize_llvm_body(snap.ir_text))
                    or_np = "\n".join(normalize_llvm_body(od.body))
                    np_comp = StageComparison(
                        stage_label=f"NewPM #{idx:02d}: {od.pass_name} (occ={od.occurrence})",
                        pass_name=od.pass_name,
                        occurrence=od.occurrence,
                        layer="NewPM",
                        matched=(py_np == or_np),
                        py_text=py_np,
                        oracle_text=or_np,
                    )
                    report.comparisons.append(np_comp)
                    if not np_comp.matched and report.first_divergence is None:
                        report.first_divergence = np_comp

                if want_mir and ores.mir_dumps:
                    last_llvm = py_newpm_snaps[-1].ir_text if py_newpm_snaps else py_res.llvm_ir
                    mir_seq = [d.pass_name for d in ores.mir_dumps]
                    mir_stop = stop_at if stop_base in IMPLEMENTED_MIR_PASSES else None
                    _, py_mir_snaps = run_mir_pipeline(
                        last_llvm,
                        pass_sequence=mir_seq,
                        stop_at=mir_stop,
                    )
                    for idx_m, (msnap, mod) in enumerate(zip(py_mir_snaps, ores.mir_dumps), 1):
                        py_m = "\n".join(normalize_mir_body(msnap.mir_text))
                        or_m = "\n".join(normalize_mir_body(mod.body))
                        m_comp = StageComparison(
                            stage_label=f"MIR #{idx_m:02d}: {mod.pass_name} (occ={mod.occurrence})",
                            pass_name=mod.pass_name,
                            occurrence=mod.occurrence,
                            layer="MIR",
                            matched=(py_m == or_m),
                            py_text=py_m,
                            oracle_text=or_m,
                        )
                        report.comparisons.append(m_comp)
                        if not m_comp.matched and report.first_divergence is None:
                            report.first_divergence = m_comp

    if stop_at is not None and report.comparisons:
        report.target_comparison = report.comparisons[-1]

    return report


def format_waterfall_report(report: WaterfallReport, *, stop_at: Optional[str] = None, context: int = 3, col_width: int = 58) -> str:
    """Format a WaterfallReport as a concise summary plus side-by-side instruction diff."""
    lines = [f"=== WATERFALL DIFF: {report.shader} (stage={report.stage}) ==="]
    for c in report.comparisons:
        status = "MATCH" if c.matched else "DIFF "
        lines.append(f"  [{status}] {c.stage_label}")

    focus = report.target_comparison if stop_at is not None else report.first_divergence
    if focus is None:
        lines.append(f"\nRESULT: EXACT-BIT across all {len(report.comparisons)} compared stages.")
        return "\n".join(lines)

    header = (
        f"\n--- STOP-AT VIEW: {focus.stage_label} ({'MATCH' if focus.matched else 'DIFF'}) ---"
        if stop_at is not None
        else f"\n--- FIRST DIVERGENCE: {focus.stage_label} ---"
    )
    lines.append(header)
    lines.append(
        format_side_by_side_diff(
            "Python pycmpbe",
            focus.py_text,
            "Oracle r54p3",
            focus.oracle_text,
            col_width=col_width,
            context=context,
            show_all=focus.matched,
        )
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mali_r54p3_cmpbe.cli",
        description="Flag-compatible Python CMPBE r54p3 compiler CLI (LIR + lir2llvm + waterfall diff).",
    )
    p.add_argument("positional_spirv", nargs="?", help="Input SPIR-V binary (positional form)")
    p.add_argument("--spirv", dest="spirv", help="Input SPIR-V binary")
    p.add_argument("--stage", default="auto", help="auto (default) | vertex | fragment | compute | tesc | tese | geom")
    p.add_argument("--entry", default=None, help="Override SPIR-V entry point name")
    p.add_argument("--core", default="Mali-G615", help="GPU core: Mali-G615 (default), Mali-G715, Immortalis-G720")
    p.add_argument("--gpu-id", dest="gpu_id", default=None, help="Explicit Mali GPU ID (hex, e.g. 0x1c0000)")
    p.add_argument(
        "--emit",
        default="isa",
        help="isa (default) | isa-objc | isa-bin | lir | lir-full | ll | llvm-ir | isa-ir | bisect | equiv-bundle | all",
    )
    p.add_argument("--pass", dest="pass_filter", default=None, help="Filter emitted IR to a single pass name")
    p.add_argument("--stop-at", dest="stop_at", default=None, help="Stop compilation after pass <name> and emit its IR")
    p.add_argument("--start-from", dest="start_from", default=None, help="Seed waterfall from oracle IR at <stage[:occ]> (e.g. simplify_nodes:1 or DummyModulePass)")
    p.add_argument("--enable-pass", dest="enable_pass", default=None, help="Enable specific pass(es), comma-separated")
    p.add_argument("--disable-pass", dest="disable_pass", default=None, help="Disable specific pass(es), comma-separated")
    p.add_argument("--passes", dest="only_passes", default=None, help="Run only the specified pass(es), comma-separated")
    p.add_argument("--list-passes", action="store_true", help="Print all hookable LIR/NewPM/Valhall-MIR pass names")
    p.add_argument("-o", "--out", dest="out", default=None, help="Output path")
    # Oracle compatibility flags (accepted without error)
    p.add_argument("--dump-equiv-json", dest="dump_equiv_json", default=None)
    p.add_argument("--mbs2", action="store_true")
    p.add_argument("--dump-mbs2", dest="dump_mbs2", default=None)
    p.add_argument("--no-normalize-spv", action="store_true")
    p.add_argument("--timeout", type=int, default=20, help="Oracle timeout in seconds")
    p.add_argument("--trace-out", default=None)
    p.add_argument("--trace-views", default=None)
    p.add_argument("--trace-filter", default=None)
    p.add_argument("--trace-perfetto-json", action="store_true")
    p.add_argument("--trace-flat-format", default=None)
    p.add_argument("--trace-max-events", type=int, default=2000000)
    p.add_argument("--trace-include-regex", default=None)
    p.add_argument("--dot-max-nodes", type=int, default=150)
    p.add_argument("--dot-merge-passes", action="store_true")
    # Differential debugging views
    p.add_argument(
        "--waterfall",
        action="store_true",
        help="Side-by-side diff against oracle at the FIRST diverging subpass (or at --stop-at if specified)",
    )
    p.add_argument("--no-llvm", action="store_true", help="Skip lir2llvm stage in --waterfall comparison")
    p.add_argument("--wide", action="store_true", help="Use wider columns (110 chars) in side-by-side waterfall diffs")
    p.add_argument("--context", type=int, default=3, help="Context lines in side-by-side diff")
    p.add_argument("--oracle", default=DEFAULT_ORACLE, help="Path to ddk_google_r54p3_compiler")
    p.add_argument("--ddk", default=DEFAULT_DDK, help="Path to libGLES_mali.so")
    p.add_argument("--libcpp", default=DEFAULT_LIBCPP, help="Path to libc++_shared.so")
    return p


def _split_csv(val: Optional[str]) -> Optional[list[str]]:
    if not val:
        return None
    return [x.strip() for x in val.split(",") if x.strip()]


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_passes:
        sys.stdout.write(format_list_passes())
        return 0

    spirv_path = args.spirv or args.positional_spirv
    if not spirv_path:
        parser.error("Missing input shader: provide --spirv <path> or positional <shader.spv>")

    try:
        if args.waterfall:
            report = compare_waterfall(
                spirv_path,
                stage=args.stage,
                entry=args.entry,
                core=args.core,
                stop_at=args.stop_at,
                start_from=args.start_from,
                include_llvm=not args.no_llvm,
                oracle_bin=args.oracle,
                ddk_so=args.ddk,
                libcpp_so=args.libcpp,
                timeout=args.timeout,
            )
            out_txt = format_waterfall_report(report, stop_at=args.stop_at, context=args.context, col_width=110 if args.wide else 58)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fp:
                    fp.write(out_txt + "\n")
            else:
                print(out_txt)
            return 0 if (report.is_exact if args.stop_at is None else (report.target_comparison is None or report.target_comparison.matched)) else 1

        gpu_id = int(args.gpu_id, 0) if args.gpu_id else None
        en_list = _split_csv(args.enable_pass)
        dis_list = _split_csv(args.disable_pass)
        only_list = _split_csv(args.only_passes)

        # If --stop-at is provided with default --emit isa, emit LIR or LLVM matching the stop stage
        effective_emit = args.emit
        if args.stop_at and args.emit == "isa":
            stop_base = strip_stop_occurrence(args.stop_at)
            if stop_base in IMPLEMENTED_LIR_PASSES:
                effective_emit = "lir-full"
            elif stop_base in IMPLEMENTED_LIR2LLVM_PASSES:
                effective_emit = "llvm-ir"

        res = compile_spirv_to_lir_and_llvm(
            spirv_path,
            stage=args.stage,
            entry=args.entry,
            core=args.core,
            gpu_id=gpu_id,
            emit=effective_emit,
            stop_at=args.stop_at,
            enable_passes=set(en_list) if en_list else None,
            disable_passes=set(dis_list) if dis_list else None,
            only_passes=only_list,
            oracle_bin=args.oracle,
            ddk_so=args.ddk,
            libcpp_so=args.libcpp,
            timeout=args.timeout,
            record_trace=True,
        )

        chunks: list[str] = []
        if effective_emit in ("lir", "lir-full"):
            for snap in res.trace:
                if args.pass_filter and snap.pass_name != args.pass_filter:
                    continue
                chunks.append(
                    f"=== [CMPBE LIR PASS #{snap.index:02d}: {snap.pass_name}] "
                    f"BBs={snap.num_bbs} LIRNodes={snap.num_nodes} ==="
                )
                if effective_emit == "lir-full" or args.stop_at or args.pass_filter:
                    chunks.append(snap.dump)
        elif effective_emit in ("ll", "llvm-ir"):
            if res.llvm_ir is not None:
                chunks.append(
                    f"=== [STAGE: lir2llvm / DummyModulePass Entry] LLVM Module IR ({len(res.llvm_ir)} bytes) ==="
                )
                chunks.append(res.llvm_ir)

        output_text = "\n".join(chunks)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fp:
                fp.write(output_text + "\n")
        else:
            print(output_text)
        return 0
    except UnsupportedPassError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    except Exception as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
