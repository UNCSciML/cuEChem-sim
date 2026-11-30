"""Lazy JIT build of the native CPU (``cpu/*.cpp``) and CUDA (``cuda/*.cu``) extensions."""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ..driver import NativeInputs


def _extension_build_directory() -> str | None:
    path = os.environ.get("CUECHEM_NATIVE_BUILD_DIR")
    if not path:
        return None
    build_dir = Path(path).expanduser()
    build_dir.mkdir(parents=True, exist_ok=True)
    return str(build_dir)


class _ExtensionLoadOnce:
    """Thread-safe load-once (``lru_cache`` may build twice); a failed load is retried."""

    def __init__(self, load: Any) -> None:
        self._load = load
        self._lock = threading.Lock()
        self._module: Any | None = None

    def __call__(self) -> Any:
        module = self._module
        if module is not None:
            return module
        with self._lock:
            if self._module is None:
                self._module = self._load()
            return self._module


_NATIVE_DIR = Path(__file__).parent


def _header_fingerprint_flag() -> str:
    """Invalidate every object when shared declarations change, even without NVCC depfiles."""

    include = _NATIVE_DIR / "include"
    digest = hashlib.sha256()
    for path in sorted(include.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(include).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    # An unused identifier value avoids shell quoting and oversized integer literals.
    return "-DCUECHEM_NATIVE_HEADER_FINGERPRINT=h" + digest.hexdigest()


def _load_extension(name: str, pattern: str, **flags: list[str]) -> Any:
    """JIT-build extension ``name`` from every ``pattern`` source."""

    from torch.utils.cpp_extension import load

    sources = sorted(str(path) for path in _NATIVE_DIR.glob(pattern))
    if not sources:
        raise RuntimeError(f"No native sources match {_NATIVE_DIR / pattern}.")
    # Some CUDA build environments omit header dependency generation. Including
    # the digest in both compile commands also invalidates binding objects whose
    # class layouts changed, preventing stale sizeof/member-offset ABI mismatches.
    header_flag = _header_fingerprint_flag()
    compile_flags = {
        **flags,
        "extra_cflags": [*flags.get("extra_cflags", []), header_flag],
        "extra_cuda_cflags": [*flags.get("extra_cuda_cflags", []), header_flag],
    }
    return load(
        name=name,
        sources=sources,
        extra_include_paths=[str(_NATIVE_DIR / "include")],
        build_directory=_extension_build_directory(),
        verbose=bool(os.environ.get("CUECHEM_NATIVE_VERBOSE")),
        **compile_flags,
    )


def _load_cpu_extension_uncached() -> Any:
    return _load_extension("cuEChem_native_cpu", "cpu/*.cpp", extra_cflags=["-O3"])


def _load_cuda_extension_uncached() -> Any:
    return _load_extension(
        "cuEChem_native_cuda", "cuda/*.cu", extra_cuda_cflags=["-O3"]
    )


_load_cpu_extension = _ExtensionLoadOnce(_load_cpu_extension_uncached)
_load_cuda_extension = _ExtensionLoadOnce(_load_cuda_extension_uncached)


def cpu_backend_available() -> bool:
    try:
        _load_cpu_extension()
    except Exception:
        return False
    return True


def _run_native(load: Any, name: str, inputs: NativeInputs) -> tuple[torch.Tensor, ...]:
    """Call extension ``name`` with the ``inputs`` fields in order; the extension checks them."""

    values = (getattr(inputs, field.name) for field in dataclasses.fields(inputs))
    values = (
        value.contiguous() if isinstance(value, torch.Tensor) else value
        for value in values
    )
    return tuple(getattr(load(), name)(*values))


def simulate_sparse_cv_cpu(inputs: NativeInputs) -> tuple[torch.Tensor, ...]:
    """Run the sparse CV loop in the CPU extension: (currents, final_state, stats)."""

    return _run_native(_load_cpu_extension, "simulate_sparse_cv_cpu", inputs)


def simulate_sparse_cv_cpu_with_surface(inputs: NativeInputs) -> tuple[torch.Tensor, ...]:
    """Append electrode-boundary concentration history [cases, samples, species]."""
    return _run_native(_load_cpu_extension, "simulate_sparse_cv_cpu_with_surface", inputs)


def simulate_sparse_cv_cuda(inputs: NativeInputs) -> tuple[torch.Tensor, ...]:
    """Run the sparse CV loop in the CUDA extension: (currents, final_state, stats)."""

    return _run_native(_load_cuda_extension, "simulate_sparse_cv_cuda", inputs)


__all__ = [
    "cpu_backend_available",
    "simulate_sparse_cv_cpu",
    "simulate_sparse_cv_cpu_with_surface",
    "simulate_sparse_cv_cuda",
]
