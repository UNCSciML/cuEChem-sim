"""Header-only edits must invalidate native objects, including CUDA bindings."""

import pytest
import torch.utils.cpp_extension

from cuEChem.sim import native


@pytest.mark.parametrize("pattern,source", [("cpu/*.cpp", "cpu/bindings.cpp"),
                                          ("cuda/*.cu", "cuda/bindings.cu")])
def test_header_changes_update_all_compile_flags_without_mutating_callers(monkeypatch, tmp_path,
                                                                         pattern, source):
    source_path = tmp_path / source
    source_path.parent.mkdir()
    source_path.write_text("// unchanged translation unit\n")
    include = tmp_path / "include"
    include.mkdir()
    header = include / "simulation.cuh"
    header.write_text("struct Simulation { int count; };\n")
    monkeypatch.setattr(native, "_NATIVE_DIR", tmp_path)
    monkeypatch.setattr(native, "_extension_build_directory", lambda: None)
    calls = []
    module = object()

    def load(**kwargs):
        calls.append(kwargs)
        return module

    monkeypatch.setattr(torch.utils.cpp_extension, "load", load)
    flags = {"extra_cflags": ["-O3"], "extra_cuda_cflags": ["-O3"]}

    def compile_flags():
        assert native._load_extension("test_native", pattern, **flags) is module
        assert flags == {"extra_cflags": ["-O3"], "extra_cuda_cflags": ["-O3"]}
        assert calls[-1]["sources"] == [str(source_path)]
        return tuple(tuple(calls[-1][key]) for key in flags)

    original = compile_flags()
    assert compile_flags() == original
    header.write_text("struct Simulation { int count; double *workspace; };\n")
    changed = compile_flags()
    assert all(before != after for before, after in zip(original, changed))
    # Paths matter too: includes can change meaning even with identical contents.
    header.rename(include / "renamed.cuh")
    renamed = compile_flags()
    assert all(before != after for before, after in zip(changed, renamed))
    (include / "nested").mkdir()
    added = include / "nested" / "extra.h"
    added.write_text("struct Extra {};\n")
    assert compile_flags() != renamed
    added.unlink()
    assert compile_flags() == renamed


def test_extension_load_once_still_caches_success_and_retries_failure():
    attempts = []
    module = object()

    def load():
        attempts.append(None)
        if len(attempts) == 1:
            raise RuntimeError("first build failed")
        return module

    cached = native._ExtensionLoadOnce(load)
    with pytest.raises(RuntimeError, match="first build failed"):
        cached()
    assert cached() is module
    assert cached() is module
    assert len(attempts) == 2
