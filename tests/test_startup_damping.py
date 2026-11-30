"""Startup damping prevents stiff CN sign flips without loosening health gates."""
import pytest
import torch

from cuEChem.sim import cv_graph_case_from_dict
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import build_native_inputs, _NATIVE_STATS
from cuEChem.sim.native import simulate_sparse_cv_cpu, simulate_sparse_cv_cuda


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rate", [1e8, 1e14])
def test_stiff_linear_chemistry_startup(device, rate):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    case = cv_graph_case_from_dict({
        "graph": {
            "states": [
                {"id": "A", "initial": 1.0, "diffusion_m2_per_s": 1e-9},
                {"id": "B", "initial": 0.0, "diffusion_m2_per_s": 1e-9},
            ],
            "events": [{
                "id": "C", "class": "chemical", "context": "bulk",
                "kinetics": "mass_action", "inputs": [{"state": "A"}],
                "outputs": [{"state": "B"}],
                "parameters": {"k_forward_per_s": rate, "k_backward_per_s": 0.0},
            }],
        },
        "experiment": {"e_start_volt": 0.1, "e_vertex_volt": -0.1,
                       "scan_rate_v_per_s": 1.0, "points_per_segment": 2,
                       "cycles": 1, "rest_time_s": 0.001, "rest_dt_s": 0.001},
    })
    sparse = CVGraphBatchBuilder().build([case]).to_sparse_reaction_batch()
    inputs, _ = build_native_inputs(
        sparse, device=torch.device(device), grid_points=3,
        domain_factor=8.0, grid_growth_factor=1.0, time_substeps=1,
        domain_length_override=torch.tensor([1e-4], dtype=torch.float64),
    )
    run = simulate_sparse_cv_cpu if device == "cpu" else simulate_sparse_cv_cuda
    current, state, stats = run(inputs)
    counters = {name: int(stats[i]) for i, (_, name, _) in enumerate(_NATIVE_STATS)}
    assert torch.isfinite(current).all() and torch.isfinite(state).all()
    assert state.min() >= 0
    assert counters["coupled_subdivision_exhausted_case_steps"] == 0
    # A -> B conserves A+B; at this rate the interior is effectively all B.
    torch.testing.assert_close(state.sum(dim=2), torch.ones_like(state[:, :, 0]),
                               rtol=0, atol=1e-6)
    assert float(state[:, :, 0].max()) < 1e-6
