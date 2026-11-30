"""CPU event-local chemistry remains invariant to mixed graph batching."""
from __future__ import annotations

import pytest
import torch

from cuEChem.sim import cv_graph_case_from_dict
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import simulate_cv_sparse


def _chain_case(species, rate, order, rest_time):
    states = [{"id": str(s), "initial": 1.0 if s == 0 else 0.0,
               "diffusion_m2_per_s": 1e-9} for s in range(species)]
    events = [{"id": "E", "class": "electron_transfer", "context": "electrode",
               "kinetics": "butler_volmer", "inputs": [{"state": "0"}],
               "outputs": [{"state": "1"}], "parameters": {"n_electrons": 1.,
               "e0_volt": 0., "k0_m_per_s": 1e-3, "alpha": .5}}]
    events += [{"id": f"C{s}", "class": "chemical", "context": "bulk",
                "kinetics": "mass_action", "inputs": [{"state": str(s), "order": order}],
                "outputs": [{"state": str(s + 1)}], "reversible": True,
                "parameters": {"k_forward_per_s": rate, "k_backward_per_s": .1}}
               for s in range(1, species - 1)]
    return cv_graph_case_from_dict({"graph": {"states": states, "events": events},
        "experiment": {"e_start_volt": .2, "e_vertex_volt": -.2,
                       "scan_rate_v_per_s": 1., "points_per_segment": 16, "cycles": 1,
                       "rest_time_s": rest_time, "rest_dt_s": .001}})


@pytest.mark.parametrize("rest_time", [0.0, 0.01])
def test_cpu_mixed_graph_batch_matches_individual_cases(rest_time):
    # Different topology sizes exercise CSR offsets across event/case boundaries;
    # both elementary and fractional-order rates include initially zero species.
    cases = [_chain_case(species, rate, order, rest_time)
             for species, rate, order in [(3, .2, 1.), (7, 2., 2.), (5, .1, 1.5)]]

    def solve(selected):
        sparse = CVGraphBatchBuilder().build(selected).to_sparse_reaction_batch()
        return simulate_cv_sparse(sparse, grid_points=24, device="cpu")

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        together = solve(cases)
        for lane, case in enumerate(cases):
            alone = solve([case])
            for key in ("current_density_a_per_m2", "final_state_mol_per_m3"):
                actual = together[key][lane]
                expected = alone[key][0]
                if actual.ndim == 2:
                    actual = actual[:, :expected.shape[1]]
                    # Every event exchanges one molecule for one molecule and
                    # equal diffusion preserves total concentration pointwise.
                    torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual[:, 0]),
                                               rtol=0, atol=5e-12)
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-13)
    finally:
        torch.set_num_threads(previous_threads)
