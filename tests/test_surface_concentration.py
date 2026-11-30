"""Check that optional CPU surface histories use the boundary values in the current."""

import math

import torch

from cuEChem import sim
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import simulate_cv_sparse


def _case(rate, spectator=False):
    states = [
        {"id": "Ox", "initial": 1.0, "diffusion_m2_per_s": 1e-9},
        {"id": "Red", "initial": 0.4, "diffusion_m2_per_s": 1e-9},
    ]
    if spectator:
        states.append({"id": "Z", "initial": 2.0, "diffusion_m2_per_s": 1e-9})
    return sim.cv_graph_case_from_dict({
        "graph": {
            "states": states,
            "events": [{"id": "E", "class": "electron_transfer", "context": "electrode",
                        "kinetics": "butler_volmer", "inputs": [{"state": "Ox"}],
                        "outputs": [{"state": "Red"}], "parameters": {
                            "n_electrons": 1.0, "alpha": 0.5, "k0_m_per_s": 1e-4, "e0_volt": 0.0}}],
        },
        "experiment": {"e_start_volt": 0.09, "e_vertex_volt": -0.09, "temperature_kelvin": 298.15,
                       "scan_rate_v_per_s": rate, "cycles": 2, "points_per_segment": 12,
                       "rest_time_s": 0.01, "rest_dt_s": 0.002},
    })


def test_surface_histories_align_with_current_for_all_species_rates_and_samples():
    cases = [_case(0.1), _case(0.5, spectator=True)]
    result = sim.simulate_cv_graph_batch_processes(
        cases, config=sim.CpuCVProcessConfig(grid_points=16, chunk_size=1, return_surface_concentration=True),
    )
    surface = result["surface_concentration_mol_per_m3"]
    assert surface.shape == (2, 49, 3)
    assert result["state_ids"] == (("Ox", "Red"), ("Ox", "Red", "Z"))
    assert torch.equal(surface[0, :, 2], torch.zeros(49, dtype=torch.float64))
    torch.testing.assert_close(surface[1, :, 2], torch.full((49,), 2.0, dtype=torch.float64))
    torch.testing.assert_close(surface[:, :, :2].sum(-1), torch.full((2, 49), 1.4, dtype=torch.float64))
    # Compute the electrode flux independently from the sampled concentrations.
    exponent = 0.5 * sim.FARADAY_CONSTANT * result["voltage_v"] / (sim.GAS_CONSTANT * 298.15)
    flux = 1e-4 * ((-exponent).exp() * surface[:, :, 0] - exponent.exp() * surface[:, :, 1])
    torch.testing.assert_close(flux * sim.FARADAY_CONSTANT, result["current_density_a_per_m2"],
                               rtol=2e-10, atol=1e-12)
    # The first sample includes the electrode rest. Re-run with and without
    # recording to check exact sample values and unchanged numerical work.
    batch = CVGraphBatchBuilder().build([cases[0]]).to_sparse_reaction_batch()
    with_history = simulate_cv_sparse(batch, grid_points=16, return_surface_concentration=True)
    legacy = simulate_cv_sparse(batch, grid_points=16)
    assert with_history.keys() - legacy.keys() == {"surface_concentration_mol_per_m3"}
    assert torch.equal(with_history["current_density_a_per_m2"], legacy["current_density_a_per_m2"])
    assert torch.equal(with_history["native_block_solve_calls"], legacy["native_block_solve_calls"])
    assert not math.isclose(float(surface[0, 0, 0]), 1.0, rel_tol=1e-4)
