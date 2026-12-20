"""Check simulator entry points and the native sources needed at runtime."""
from importlib.resources import files

import cuechem.sim


def test_public_simulation_entry_points():
    assert callable(cuechem.sim.simulate_cv_graph_batch)
    assert callable(cuechem.sim.simulate_cv_graph_batch_processes)


def test_native_sources_ship_with_simulator():
    # CUDA is unavailable on CPU CI, so check its JIT sources are packaged too.
    native = files('cuechem.sim.native')
    for path in ('cpu/bindings.cpp', 'cuda/bindings.cu',
                 'include/simulation_cpu.h', 'include/simulation.cuh'):
        assert native.joinpath(path).is_file(), path
