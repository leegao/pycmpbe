"""LLVM 15 FFI discovery, config inspection, and MIR pass registry."""

from .passes import (
    LLVM15_MIR_PASSES,
    MIRPassDescriptor,
    get_mir_pass,
    list_mir_passes,
)
from .runtime import (
    DEFAULT_INCLUDE_DIR,
    DEFAULT_LIB_DIRS,
    LLVM15Config,
    LLVM15Runtime,
    discover_llvm15_include_dir,
    discover_llvm15_lib_dir,
    read_llvm15_config,
)

__all__ = [
    "DEFAULT_INCLUDE_DIR",
    "DEFAULT_LIB_DIRS",
    "LLVM15Config",
    "LLVM15Runtime",
    "LLVM15_MIR_PASSES",
    "MIRPassDescriptor",
    "discover_llvm15_include_dir",
    "discover_llvm15_lib_dir",
    "get_mir_pass",
    "list_mir_passes",
    "read_llvm15_config",
]
