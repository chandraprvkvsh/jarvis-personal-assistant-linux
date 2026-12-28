"""LD_LIBRARY_PATH re-exec helper for the CUDA wheels.

CTranslate2 needs the nvidia cublas/cudnn libraries on LD_LIBRARY_PATH before Python starts.
`ensure_cuda_libs` sets it and re-executes the process once (guarded by a marker variable). The exec
function is injectable for tests.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

MARKER = "PA_CUDA_REEXEC"
_GPU_ERROR = re.compile(r"cuda|cudnn|cublas|cufft|out of memory|failed to allocate memory", re.IGNORECASE)


def is_gpu_error(e: BaseException) -> bool:
    """The error came from the GPU (memory full, driver or library), so the same call can work on the CPU. Judged by the
    message: CTranslate2 raises a plain RuntimeError and ONNX Runtime its own classes."""
    return isinstance(e, Exception) and _GPU_ERROR.search(str(e)) is not None


# cublas and cudnn for CTranslate2; the rest for onnxruntime-gpu (CUDA 12 build, optional GPU Kokoro)
_LIB_PACKAGES = (
    "nvidia.cublas",
    "nvidia.cudnn",
    "nvidia.cuda_runtime",
    "nvidia.cufft",
    "nvidia.curand",
    "nvidia.cuda_nvrtc",
    "nvidia.nvjitlink",
)


def cuda_lib_dirs() -> list[str]:
    """`lib` folders of the installed nvidia cublas and cudnn wheels (none when they are not installed)."""
    dirs: list[str] = []
    for pkg in _LIB_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            lib = Path(loc) / "lib"
            if lib.is_dir():
                dirs.append(str(lib))
    return dirs


def ensure_cuda_libs(
    *,
    environ: dict[str, str] | None = None,
    execv: Callable[..., object] = os.execv,
    argv: Sequence[str] | None = None,
    libs: Sequence[str] | None = None,
    platform: str | None = None,
) -> bool:
    """Returns True when it re-executed (only possible with a fake exec in tests).

    Does nothing off Linux, when the wheels are missing, when the paths are already set, or when the marker
    says we already re-executed.
    """
    env = os.environ if environ is None else environ
    if (platform or sys.platform) != "linux" or env.get(MARKER):
        return False
    found = list(libs) if libs is not None else cuda_lib_dirs()
    if not found:
        return False
    current = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    missing = [p for p in found if p not in current]
    if not missing:
        return False
    env["LD_LIBRARY_PATH"] = ":".join([*missing, *current])
    env[MARKER] = "1"
    # sys.orig_argv is the exact original command line (including `-m module`), so the re-exec repeats it
    args = list(argv) if argv is not None else list(sys.orig_argv)
    execv(args[0], args)
    return True


# what CTranslate2 opens at its first call on the GPU (CUDA 12 build)
_STT_LIBS = ("libcublas.so.12", "libcudnn.so.9")


def missing_libs() -> list[str]:
    """The CUDA libraries the recogniser needs that cannot be loaded here (none on a working GPU setup)."""
    import ctypes

    preload_cuda_libs()
    out = []
    for name in _STT_LIBS:
        try:
            ctypes.CDLL(name)
        except OSError:
            out.append(name)
    return out


_PRELOAD = ("cudart", "nvJitLink", "nvrtc", "cublasLt", "cublas", "cufft", "curand", "cudnn")


def preload_cuda_libs() -> list[str]:
    """Load the CUDA libraries of the nvidia-* wheels into this process (RTLD_GLOBAL), so CTranslate2 and ONNX Runtime find
    them without LD_LIBRARY_PATH and without a re-exec (a running server must never exec). Returns the files loaded."""
    import ctypes

    loaded: list[str] = []
    for name in _PRELOAD:
        pat = re.compile(rf"^lib{name}\.so\.\d+$")
        for d in cuda_lib_dirs():
            hit = next((f for f in sorted(Path(d).iterdir()) if pat.match(f.name)), None)
            if hit is None:
                continue
            try:
                ctypes.CDLL(str(hit), mode=ctypes.RTLD_GLOBAL)
                loaded.append(str(hit))
                break
            except OSError:
                continue
    return loaded
