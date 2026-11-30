"""A user scan-rate panel expands to the same native rows as explicit cases."""

from dataclasses import replace
import math

import pytest
import torch

import cuEChem.sim as ce
from cuEChem.sim import cpu, simulate
from cuEChem.sim.driver import _NATIVE_STATS
from cuEChem.sim.simulate import _expand_scan_rate_panel


RATES = [3.0, 0.03, 1.0]


def _cases():
    cases = []
    for lane, (start, vertex, rest, rest_cap) in enumerate([
        (0.1, -0.15, 0.003, 0.001), (-0.2, 0.1, 0.005, 0.002),
    ]):
        cases.append(ce.cv_graph_case_from_dict({
            "name": f"base-{lane}",
            "graph": {
                "states": [
                    {"id": "A", "initial": 1.0 + lane, "diffusion_m2_per_s": 1e-9},
                    {"id": "B", "initial": 0.0, "diffusion_m2_per_s": 1.2e-9},
                ],
                "events": [{
                    "id": "E", "class": "electron_transfer", "context": "electrode",
                    "kinetics": "butler_volmer", "inputs": [{"state": "A"}],
                    "outputs": [{"state": "B"}],
                    "parameters": {"n_electrons": 1.0, "e0_volt": 0.0,
                                   "k0_m_per_s": 1e-4, "alpha": 0.5},
                }],
            },
            "experiment": {
                "e_start_volt": start, "e_vertex_volt": vertex,
                "scan_rate_v_per_s": 0.2 + lane, "points_per_segment": 3,
                "cycles": 1, "temperature_kelvin": 285.0 + 25.0 * lane,
                "rest_time_s": rest, "rest_dt_s": rest_cap,
            },
        }))
    return cases


def _waiting_cases():
    """A reversible linear reaction and a network feeding a bimolecular reaction."""
    cases = []
    for lane, case in enumerate(_cases()):
        states = tuple(case.graph.states)
        events = tuple(case.graph.events) + (ce.ReactionEvent(
            id="C1", event_class="chemical", context="bulk", kinetics="mass_action",
            inputs=(ce.EventParticipant("A"),), outputs=(ce.EventParticipant("B"),),
            parameters={"k_forward_per_s": 0.4, "k_backward_per_s": 0.1},
            reversible=True,
        ),)
        if lane:
            states += (ce.StateNode("P", initial=0.0, diffusion_m2_per_s=0.8e-9),)
            events += (ce.ReactionEvent(
                id="C2", event_class="chemical", context="bulk", kinetics="mass_action",
                inputs=(ce.EventParticipant("B", nu=2.0),),
                outputs=(ce.EventParticipant("P"),),
                parameters={"k_forward_per_s": 0.15, "k_backward_per_s": 0.03},
                reversible=True,
            ),)
        cases.append(replace(case, graph=replace(case.graph, states=states, events=events)))
    return cases


@pytest.mark.parametrize("runner", [ce.simulate_cv_graph_batch, ce.simulate_cv_graph_batch_processes])
@pytest.mark.parametrize("rates,error", [
    ([], ValueError), ([0.0], ValueError), ([-0.1], ValueError),
    ([float("nan")], ValueError), ([float("inf")], ValueError),
    ([10 ** 1000], ValueError), ([True], TypeError), (["0.1"], TypeError),
    ([1 + 0j], TypeError), ("0.1", TypeError), (True, TypeError), (0.1, TypeError),
])
def test_invalid_panel_is_rejected_before_chemical_wait(monkeypatch, runner, rates, error):
    module = simulate if runner is ce.simulate_cv_graph_batch else cpu

    def unexpected_wait(*args, **kwargs):
        pytest.fail("Invalid scan rates must be rejected before chemical waiting.")

    monkeypatch.setattr(module, "_prepare_chemical_wait", unexpected_wait)
    with pytest.raises(error, match="scan_rates_v_per_s"):
        runner(_cases(), scan_rates_v_per_s=rates, waiting_time_s=0.5)


def test_expansion_preserves_order_experiments_and_graph_identity():
    cases = _cases()
    originals = tuple(case.experiment for case in cases)
    rates = [3, 0.03, 3]  # Supplied order and repeated rates are intentional.
    expanded = _expand_scan_rate_panel(cases, rates)
    assert len(expanded) == len(cases) * len(rates)
    assert [case.experiment.scan_rate_v_per_s for case in expanded] == rates * len(cases)
    assert [case.name for case in expanded] == [case.name for case in cases for _ in rates]
    for base_index, base in enumerate(cases):
        for rate_index, rate in enumerate(rates):
            actual = expanded[base_index * len(rates) + rate_index]
            assert actual.graph is base.graph
            assert actual.experiment == replace(base.experiment, scan_rate_v_per_s=float(rate))
    assert tuple(case.experiment for case in cases) == originals
    assert all(case.experiment is original for case, original in zip(cases, originals))
    assert rates == [3, 0.03, 3]
    assert _expand_scan_rate_panel(cases, None) is cases


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_panel_is_expanded_before_resolution_planning(monkeypatch, backend):
    cases = _cases()
    module = cpu if backend == "cpu" else simulate
    runner = ce.simulate_cv_graph_batch_processes if backend == "cpu" else ce.simulate_cv_graph_batch

    class ReachedPlanner(Exception):
        pass

    def capture_planning(selected, config):
        assert len(selected) == len(cases) * len(RATES)
        for index, selected_case in enumerate(selected):
            base = cases[index // len(RATES)]
            assert selected_case.graph is base.graph
            assert selected_case.experiment == replace(
                base.experiment, scan_rate_v_per_s=RATES[index % len(RATES)])
        raise ReachedPlanner

    monkeypatch.setattr(module, "_apply_resolution_policy", capture_planning)
    with pytest.raises(ReachedPlanner):
        runner(cases, scan_rates_v_per_s=RATES)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_chemical_wait_prepares_base_cases_once_before_panel_planning(monkeypatch, backend):
    cases = _waiting_cases()
    originals = tuple(case.graph for case in cases)
    module = cpu if backend == "cpu" else simulate
    runner = ce.simulate_cv_graph_batch_processes if backend == "cpu" else ce.simulate_cv_graph_batch
    prepared = [replace(case, graph=replace(case.graph, states=tuple(
        replace(state, initial=0.75 if index == 0 else 0.25 if index == 1 else 0.0)
        for index, state in enumerate(case.graph.states)))) for case in cases]
    wait_calls = []

    class ReachedPlanner(Exception):
        pass

    def prepare_wait(selected, waiting_time_s, *, device, cache):
        assert cache is None
        wait_calls.append((tuple(selected), waiting_time_s, device))
        return prepared

    def capture_planning(selected, config):
        assert len(wait_calls) == 1
        waited, duration, device = wait_calls[0]
        assert len(waited) == len(cases)
        assert all(actual is original for actual, original in zip(waited, cases))
        assert duration == 0.5 and device == backend
        assert len(selected) == len(cases) * len(RATES)
        for index, selected_case in enumerate(selected):
            base = prepared[index // len(RATES)]
            assert selected_case.graph is base.graph
            assert selected_case.experiment == replace(
                base.experiment, scan_rate_v_per_s=RATES[index % len(RATES)])
        raise ReachedPlanner

    monkeypatch.setattr(module, "_prepare_chemical_wait", prepare_wait)
    monkeypatch.setattr(module, "_apply_resolution_policy", capture_planning)
    with pytest.raises(ReachedPlanner):
        runner(cases, scan_rates_v_per_s=RATES, waiting_time_s=0.5)
    assert all(case.graph is original for case, original in zip(cases, originals))


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("solve_limit", [None, 2])
def test_native_panel_matches_manual_expansion_through_solve_chunks(backend, solve_limit):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cases = _cases()
    originals = tuple(case.experiment for case in cases)
    explicit = [replace(case, experiment=replace(case.experiment, scan_rate_v_per_s=rate))
                for case in cases for rate in RATES]
    options = dict(grid_points=5, time_substeps=3, startup_ramps=2, startup_grading_depth=2)
    if backend == "cuda":
        runner = ce.simulate_cv_graph_batch
        config = ce.CudaCVRuntimeConfig(**options, max_cases_per_solve=solve_limit)
        count_key = "microbatch_count"
    else:
        runner = ce.simulate_cv_graph_batch_processes
        config = ce.CpuCVProcessConfig(**options, chunk_size=solve_limit or len(explicit))
        count_key = "process_chunk_count"
    actual = runner(cases, config=config, scan_rates_v_per_s=RATES)
    expected = runner(explicit, config=config)
    for key in (
        "current_density_a_per_m2", "final_state_mol_per_m3", "times_s", "voltage_v",
        "grid_x_m", "domain_length_m", "rest_time_s", "rest_dt_s", "state_finite_mask",
        *[key for _, key, _ in _NATIVE_STATS],
    ):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert bool(torch.isfinite(actual["current_density_a_per_m2"]).all())
    assert actual["current_density_a_per_m2"].shape == (len(explicit), 7)
    assert actual["case_names"] == tuple(case.name for case in explicit)
    assert int(actual[count_key]) == (1 if solve_limit is None else 3)
    assert all(case.experiment is original for case, original in zip(cases, originals))
    assert RATES == [3.0, 0.03, 1.0]


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_waited_panel_matches_independently_waited_expanded_cases(backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cases = _waiting_cases()
    original_states = tuple(tuple(state.initial for state in case.graph.states) for case in cases)
    explicit = [replace(case, experiment=replace(case.experiment, scan_rate_v_per_s=rate))
                for case in cases for rate in RATES]
    # Independently integrate every expanded row at tighter tolerances. This
    # also changes Radau batch size and species padding relative to the API.
    waited = ce.chem_step_bef_CV_batch(
        explicit, waiting_time_s=0.5, device=backend, batch_size=1,
        rtol=1e-10, atol=1e-13,
    )
    options = dict(grid_points=5, time_substeps=3, startup_ramps=2, startup_grading_depth=2)
    if backend == "cuda":
        runner = ce.simulate_cv_graph_batch
        config = ce.CudaCVRuntimeConfig(**options, max_cases_per_solve=2)
        count_key = "microbatch_count"
    else:
        runner = ce.simulate_cv_graph_batch_processes
        config = ce.CpuCVProcessConfig(**options, chunk_size=2)
        count_key = "process_chunk_count"
    cache = ce.ChemicalPreparationCache()
    actual = runner(cases, config=config, scan_rates_v_per_s=RATES, waiting_time_s=0.5,
                    chemical_cache=cache)
    cached = runner(cases, config=config, scan_rates_v_per_s=RATES, waiting_time_s=0.5,
                    chemical_cache=cache)
    assert cache.cache_info().hits == len(cases)
    assert cache.cache_info().integrations == len(cases)
    for key in ("current_density_a_per_m2", "final_state_mol_per_m3", "times_s", "grid_x_m"):
        torch.testing.assert_close(cached[key], actual[key], rtol=0, atol=0)
    expected = runner(waited, config=config)
    for key in ("current_density_a_per_m2", "final_state_mol_per_m3"):
        assert bool(torch.isfinite(actual[key]).all())
        torch.testing.assert_close(actual[key], expected[key], rtol=5e-8, atol=5e-10)
    for key in ("times_s", "voltage_v", "rest_time_s", "rest_dt_s", "grid_x_m"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    actual_initial = actual["sparse_reaction_batch"].state_initial
    expected_initial = expected["sparse_reaction_batch"].state_initial
    torch.testing.assert_close(actual_initial, expected_initial, rtol=5e-8, atol=5e-11)
    # The first network's closed-form solution verifies that the requested
    # wait is applied exactly once before its rates share the initial state.
    a = 0.2 + 0.8 * math.exp(-0.5 * 0.5)
    torch.testing.assert_close(
        actual_initial[:2 * len(RATES)].reshape(len(RATES), 2),
        torch.tensor([[a, 1.0 - a]] * len(RATES), dtype=torch.float64),
        rtol=5e-8, atol=5e-11,
    )
    assert actual["case_names"] == tuple(case.name for case in explicit)
    assert int(actual[count_key]) == 3
    assert tuple(tuple(state.initial for state in case.graph.states) for case in cases) == original_states
