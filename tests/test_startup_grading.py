"""Public startup controls reach both native loops without changing output times."""

from dataclasses import replace
from functools import cache
import warnings

import pytest
import torch

import cuEChem.sim as ce
from cuEChem.sim import cpu, simulate
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import build_native_inputs, simulate_cv_sparse


SETTINGS = [(1, 0), (3, 0), (2, 3), (4, 16), (4, 20), (1, 30)]
CASE_SETTINGS = [(False, *setting) for setting in SETTINGS] + [
    (True, 1, 0), (True, 3, 5), (True, 4, 16),
]
MESH = dict(grid_points=32, domain_factor=8.0, grid_growth_factor=1.03, time_substeps=2)


def _case(coupled=False):
    payload = {
        "graph": {
            "states": [
                {"id": "O", "initial": 1.0, "diffusion_m2_per_s": 1e-9},
                {"id": "R", "initial": 0.0, "diffusion_m2_per_s": 1e-9},
            ],
            "events": [{
                "id": "E", "class": "electron_transfer", "context": "electrode",
                "kinetics": "butler_volmer", "inputs": [{"state": "O"}],
                "outputs": [{"state": "R"}],
                "parameters": {"n_electrons": 1.0, "e0_volt": 0.0,
                               "k0_m_per_s": 1e-4, "alpha": 0.5},
            }],
        },
        "experiment": {"e_start_volt": 0.05, "e_vertex_volt": -0.05,
                       "scan_rate_v_per_s": 1.0, "points_per_segment": 4,
                       "cycles": 2, "rest_time_s": 0.003, "rest_dt_s": 0.001},
    }
    if coupled:
        payload["graph"]["states"].append(
            {"id": "P", "initial": 0.0, "diffusion_m2_per_s": 1e-9})
        payload["graph"]["events"].append({
            "id": "C", "class": "chemical", "context": "bulk", "kinetics": "mass_action",
            "inputs": [{"state": "R"}], "outputs": [{"state": "P"}], "reversible": True,
            "parameters": {"k_forward_per_s": 10.0, "k_backward_per_s": 1.0},
        })
    return ce.cv_graph_case_from_dict(payload)


def _batch(coupled=False):
    return CVGraphBatchBuilder().build([_case(coupled)]).to_sparse_reaction_batch()


@pytest.mark.parametrize("config_type", [ce.CudaCVRuntimeConfig, ce.CpuCVProcessConfig])
@pytest.mark.parametrize("field,value", [
    ("startup_ramps", 0), ("startup_ramps", -1), ("startup_ramps", True),
    ("startup_ramps", 2.0), ("startup_ramps", "4"),
    ("startup_ramps", 2**63 - 1),
    ("startup_grading_depth", -1), ("startup_grading_depth", 31),
    ("startup_grading_depth", True), ("startup_grading_depth", 2.0),
])
def test_startup_config_rejects_invalid_controls(config_type, field, value):
    with pytest.raises(ValueError, match=field):
        config_type(**{field: value})


@pytest.mark.parametrize("entry", [build_native_inputs, simulate_cv_sparse])
@pytest.mark.parametrize("controls", [
    {"startup_ramps": False}, {"startup_grading_depth": 31}, {"startup_ramps": 2**63 - 1},
])
def test_direct_entry_points_validate_startup_controls(entry, controls):
    with pytest.raises(ValueError, match=next(iter(controls))):
        entry(_batch(), **MESH, device=torch.device("cpu"),
              domain_length_override=None, **controls)


@pytest.mark.parametrize("config_type", [ce.CudaCVRuntimeConfig, ce.CpuCVProcessConfig])
def test_resolution_preserves_startup_controls(config_type):
    config = config_type(startup_ramps=3, startup_grading_depth=5,
                         resolution_policy=ce.ResolutionPolicy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ce.ResolutionWarning)
        _, resolved, plan = simulate._apply_resolution_policy([_case()], config)
    assert plan is not None and resolved.resolution_policy is None
    assert (resolved.startup_ramps, resolved.startup_grading_depth) == (3, 5)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_native_chunk_forwards_startup_controls(monkeypatch, backend):
    calls = []

    def native(batch, **kwargs):
        calls.append(kwargs)
        return {"simulation_loop_backend": f"native_{backend}_full"}

    module = cpu if backend == "cpu" else simulate
    monkeypatch.setattr(module, "simulate_cv_sparse", native)
    config_type = ce.CpuCVProcessConfig if backend == "cpu" else ce.CudaCVRuntimeConfig
    config = config_type(startup_ramps=3, startup_grading_depth=5)
    if backend == "cpu":
        cpu._run_native_cpu_chunk(_batch(), torch.ones(1), config)
    else:
        simulate._run_cv_sparse_cuda_native(
            _batch(), config=config, domain_length_override=torch.ones(1))
    assert len(calls) == 1
    assert calls[0]["startup_ramps"] == 3
    assert calls[0]["startup_grading_depth"] == 5


@cache
def _run(device, ramps=None, depth=None, coupled=False):
    controls = {} if ramps is None else dict(startup_ramps=ramps, startup_grading_depth=depth)
    return simulate_cv_sparse(_batch(coupled), **MESH, device=device, **controls)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("coupled", [False, True])
def test_defaults_are_exactly_the_existing_grading(device, coupled):
    for config_type in (ce.CudaCVRuntimeConfig, ce.CpuCVProcessConfig):
        config = config_type()
        assert (config.startup_ramps, config.startup_grading_depth) == (4, 16)
    implicit, explicit = _run(device, coupled=coupled), _run(device, 4, 16, coupled)
    for key in ("current_density_a_per_m2", "final_state_mol_per_m3", "times_s",
                "voltage_v", "native_full_loop_steps", "startup_ramps", "startup_grading_depth"):
        assert torch.equal(implicit[key], explicit[key])


@pytest.mark.parametrize("coupled,ramps,depth", CASE_SETTINGS)
def test_custom_grading_covers_rest_and_reversals_without_moving_outputs(device, coupled, ramps, depth):
    result = _run(device, ramps, depth, coupled)
    ungraded = _run(device, 1, 0, coupled)
    assert (int(result["startup_ramps"]), int(result["startup_grading_depth"])) == (ramps, depth)
    for key in ("times_s", "voltage_v", "rest_time_s", "rest_dt_s"):
        assert torch.equal(result[key], ungraded[key])
    assert result["times_s"].shape == (1, 17)
    assert float(result["times_s"][0, -1]) == pytest.approx(0.4)
    assert int(result["rest_steps"]) == 3
    # 16 scan intervals + 3 rest intervals, each with two nominal microsteps.
    # Five graded events: rest start, scan start and three voltage reversals.
    expected_steps = 38 + 5 * (ramps * (depth + 1) - 1)
    assert int(result["native_full_loop_steps"]) == expected_steps
    if device == "cuda" and not coupled:
        assert int(result["native_block_solve_calls"]) == expected_steps
    assert int(result["coupled_subdivision_retries"]) == 0
    assert torch.isfinite(result["current_density_a_per_m2"]).all()
    state = result["final_state_mol_per_m3"]
    assert torch.isfinite(state).all()
    # Equal diffusivities and electrode conversion conserve total concentration.
    assert float((state.sum(dim=-1) - 1.0).abs().max()) < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("coupled,ramps,depth", CASE_SETTINGS)
def test_custom_grading_cpu_cuda_agree(coupled, ramps, depth):
    reference, actual = _run("cpu", ramps, depth, coupled), _run("cuda", ramps, depth, coupled)
    for key in ("current_density_a_per_m2", "final_state_mol_per_m3"):
        expected, measured = reference[key], actual[key].cpu()
        scale = max(float(expected.abs().max()), 1e-30)
        assert float((measured - expected).abs().max()) / scale < 1e-10
    assert int(actual["native_full_loop_steps"]) == int(reference["native_full_loop_steps"])


@pytest.mark.parametrize("controls", [
    {"startup_ramps": 0}, {"startup_ramps": 2**63 - 1}, {"startup_grading_depth": 31},
])
def test_native_entry_rejects_invalid_startup_controls(device, controls):
    from cuEChem.sim import native

    inputs, _ = build_native_inputs(
        _batch(), **MESH, device=torch.device(device), domain_length_override=None)
    run = native.simulate_sparse_cv_cpu if device == "cpu" else native.simulate_sparse_cv_cuda
    with pytest.raises(RuntimeError, match=next(iter(controls))):
        run(replace(inputs, **controls))
