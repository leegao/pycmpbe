"""Runtime discovery and metadata inspection for the prebuilt LLVM 15 installation.

Always targets ``third_party/prebuilts/llvm-15/{include,lib}`` and
``mali_r54p3_cmpbe/pyllvm/cpp/libpyllvm15.so``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

from mali_r54p3_cmpbe.pyllvm.ffi import DEFAULT_SO_PATH as PYLLVM_SO_PATH

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_INCLUDE_DIR = _REPO_ROOT / "third_party" / "prebuilts" / "llvm-15" / "include"
DEFAULT_LIB_DIR = _REPO_ROOT / "third_party" / "prebuilts" / "llvm-15" / "lib"
DEFAULT_LIB_DIRS = (DEFAULT_LIB_DIR,)

_LIB_NAMES = (
    "libLLVM-15.so",
    "libLLVM-15.so.1",
)


@dataclass(frozen=True)
class LLVM15Config:
    """Parsed version/ABI metadata from ``llvm/Config/llvm-config.h``."""

    include_dir: Path
    version_major: int
    version_minor: int
    version_patch: int
    version_string: str


def discover_llvm15_include_dir() -> Optional[Path]:
    if (DEFAULT_INCLUDE_DIR / "llvm" / "Config" / "llvm-config.h").is_file():
        return DEFAULT_INCLUDE_DIR
    return None


def discover_llvm15_lib_dir() -> Optional[Path]:
    if DEFAULT_LIB_DIR.is_dir():
        for name in _LIB_NAMES:
            if (DEFAULT_LIB_DIR / name).is_file():
                return DEFAULT_LIB_DIR
    return None


def read_llvm15_config(include_dir: Optional[Path] = None) -> Optional[LLVM15Config]:
    inc = Path(include_dir) if include_dir is not None else discover_llvm15_include_dir()
    if inc is None:
        return None
    cfg_path = inc / "llvm" / "Config" / "llvm-config.h"
    if not cfg_path.is_file():
        return None
    text = cfg_path.read_text(encoding="utf-8", errors="replace")

    def _int(macro: str) -> int:
        m = re.search(rf"^\s*#define\s+{macro}\s+(\d+)\b", text, re.MULTILINE)
        return int(m.group(1)) if m else -1

    def _str(macro: str) -> str:
        m = re.search(rf'^\s*#define\s+{macro}\s+"([^"]*)"', text, re.MULTILINE)
        return m.group(1) if m else ""

    return LLVM15Config(
        include_dir=inc,
        version_major=_int("LLVM_VERSION_MAJOR"),
        version_minor=_int("LLVM_VERSION_MINOR"),
        version_patch=_int("LLVM_VERSION_PATCH"),
        version_string=_str("LLVM_VERSION_STRING"),
    )


class LLVM15Runtime:
    """Inspects the prebuilt LLVM 15 headers, shared library, and libpyllvm15.so."""

    def __init__(
        self,
        include_dir: Optional[Path] = None,
        lib_dir: Optional[Path] = None,
        sched_ffi_so: Optional[Path] = None,
    ) -> None:
        self.include_dir = Path(include_dir) if include_dir is not None else discover_llvm15_include_dir()
        self.lib_dir = Path(lib_dir) if lib_dir is not None else discover_llvm15_lib_dir()
        self.sched_ffi_so = Path(sched_ffi_so) if sched_ffi_so is not None else PYLLVM_SO_PATH
        self.config = read_llvm15_config(self.include_dir)
        self._lib_handle: Optional[ctypes.CDLL] = None

    @property
    def has_headers(self) -> bool:
        return self.config is not None and self.config.version_major == 15

    @property
    def has_shared_lib(self) -> bool:
        return self.find_shared_lib_path() is not None

    @property
    def has_sched_ffi(self) -> bool:
        return self.sched_ffi_so.is_file()

    def find_shared_lib_path(self) -> Optional[Path]:
        if self.lib_dir is None or not self.lib_dir.is_dir():
            return None
        for name in _LIB_NAMES:
            p = self.lib_dir / name
            if p.is_file():
                return p
        return None

    def has_header(self, rel_path: str) -> bool:
        if self.include_dir is None:
            return False
        return (self.include_dir / rel_path).is_file()

    def load_shared_lib(self) -> Optional[ctypes.CDLL]:
        if self._lib_handle is not None:
            return self._lib_handle
        path = self.find_shared_lib_path()
        if path is None:
            return None
        self._lib_handle = ctypes.CDLL(str(path))
        return self._lib_handle

    def status_summary(self) -> dict[str, object]:
        return {
            "include_dir": str(self.include_dir) if self.include_dir else None,
            "lib_dir": str(self.lib_dir) if self.lib_dir else None,
            "llvm_version": self.config.version_string if self.config else None,
            "has_headers": self.has_headers,
            "has_shared_lib": self.has_shared_lib,
            "has_sched_ffi": self.has_sched_ffi,
        }
