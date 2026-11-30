"""Chemical result reuse must track values while preserving caller isolation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import import_module
from threading import Barrier, Event

import pytest
import torch

from cuEChem.sim.chemical_cache import ChemicalPreparationCache
from cuEChem.sim.mechanism import (
    CVExperiment, CVGraphCase, EventParticipant, MechanismGraph, ReactionEvent, StateNode,
)


chemical = import_module("cuEChem.sim.chem_step_bef_CV")


def _case(*, rate=0.4, initial=1.2):
    graph = MechanismGraph(
        states=(StateNode("A", initial=initial, diffusion_m2_per_s=1.e-9),
                StateNode("B", initial=0.2, diffusion_m2_per_s=1.e-9),
                StateNode("R", initial=0.0, diffusion_m2_per_s=1.e-9)),
        events=(
            ReactionEvent("C", "chemical", "bulk", "mass_action",
                          (EventParticipant("A", nu=2),), (EventParticipant("B"),),
                          {"k_forward_per_s": rate, "k_backward_per_s": 0.1}),
            ReactionEvent("E", "electron_transfer", "electrode", "butler_volmer",
                          (EventParticipant("A"),), (EventParticipant("R"),),
                          {"n_electrons": 1.0, "e0_volt": 0.0,
                           "k0_m_per_s": 1.e-4, "alpha": 0.5}),
        ),
    )
    return CVGraphCase(graph, CVExperiment(0.1, -0.1, 1.0), name="original")


def _initials(case):
    return tuple(state.initial for state in case.graph.states)


@pytest.fixture
def integration_calls(monkeypatch):
    calls = []

    def integrate(prepared, device, rtol, atol, max_steps):
        calls.append((tuple(prepared), str(device), rtol, atol, max_steps))
        return [[value / (1 + case.end) for value in case.initial] for case in prepared]

    monkeypatch.setattr(chemical, "_integrate_chunk", integrate)
    return calls


@pytest.mark.parametrize("capacity,error", [(0, ValueError), (-1, ValueError),
                                           (True, TypeError), (1.5, TypeError), ("2", TypeError)])
def test_cache_capacity_validation(capacity, error):
    with pytest.raises(error, match="max_entries"):
        ChemicalPreparationCache(capacity)


def test_invalid_cache_rejected_even_for_zero_wait():
    case = _case()
    with pytest.raises(TypeError, match="ChemicalPreparationCache"):
        chemical.chem_step_bef_CV_batch([case], cache={})
    with pytest.raises(TypeError, match="ChemicalPreparationCache"):
        chemical.chem_step_bef_CV(case, cache={})
    with pytest.raises(TypeError, match="ChemicalPreparationCache"):
        chemical._prepare_chemical_wait([case], 0.0, cache={})


def test_duplicate_misses_integrate_once_and_restore_order(integration_calls):
    cache = ChemicalPreparationCache()
    first, second = _case(), _case(initial=0.8)
    result = chemical.chem_step_bef_CV_batch([first, second, first], 0.5,
                                           batch_size=1, cache=cache)
    assert [row[0][0].index for row in integration_calls] == [0, 1]
    assert integration_calls[0][0][0].source_indices == (0, 2)
    assert [_initials(case)[0] for case in result] == pytest.approx([0.8, 0.8 / 1.5, 0.8])
    info = cache.cache_info()
    assert (info.hits, info.misses, info.integrations, info.currsize) == (0, 3, 2, 2)
    repeated = chemical.chem_step_bef_CV_batch([second, first], 0.5, cache=cache)
    assert [_initials(case) for case in repeated] == [_initials(result[1]), _initials(result[0])]
    assert len(integration_calls) == 2
    assert cache.cache_info().hits == 2


def test_electrode_diffusion_and_experiment_changes_hit(integration_calls):
    cache = ChemicalPreparationCache()
    case = _case()
    expected = chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    electrode = replace(case.graph.events[1], parameters={
        **case.graph.events[1].parameters, "e0_volt": -0.2, "k0_m_per_s": 1.e-3,
    })
    changed = replace(case, name="different", graph=replace(case.graph,
        states=tuple(replace(state, diffusion_m2_per_s=3.e-9) for state in case.graph.states),
        events=(case.graph.events[0], electrode)), experiment=replace(case.experiment,
        scan_rate_v_per_s=100.0, temperature_kelvin=310.0, rest_time_s=2.0))
    actual = chemical.chem_step_bef_CV(changed, 0.5, cache=cache)
    assert _initials(actual) == _initials(expected)
    assert actual.name == changed.name
    assert actual.experiment == changed.experiment
    assert actual.graph.events == changed.graph.events
    assert actual.graph.states[0].diffusion_m2_per_s == 3.e-9
    assert len(integration_calls) == 1
    assert cache.cache_info().hits == 1


@pytest.mark.parametrize("field", ["chemical_rate", "initial", "wait", "rtol", "atol",
                                  "max_steps", "order", "stoichiometry"])
def test_changed_chemical_inputs_and_numerical_settings_miss(field, integration_calls):
    cache = ChemicalPreparationCache()
    case = _case()
    chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    kwargs = {"waiting_time_s": 0.5}
    if field == "chemical_rate":
        case.graph.events[0].parameters["k_forward_per_s"] = 0.8
    elif field == "initial":
        case = replace(case, graph=replace(case.graph, states=(
            replace(case.graph.states[0], initial=1.5), *case.graph.states[1:])))
    elif field in ("order", "stoichiometry"):
        event = case.graph.events[0]
        participant = replace(event.inputs[0], **({"order": 1} if field == "order" else {"nu": 1}))
        case = replace(case, graph=replace(case.graph, events=(
            replace(event, inputs=(participant,)), case.graph.events[1])))
    else:
        kwargs[{"wait": "waiting_time_s"}.get(field, field)] = {
            "wait": 0.7, "rtol": 1.e-9, "atol": 1.e-13, "max_steps": 500,
        }[field]
    chemical.chem_step_bef_CV(case, cache=cache, **kwargs)
    assert len(integration_calls) == 2
    assert cache.cache_info().misses == 2


def test_nested_input_and_return_mutations_do_not_poison_cache(integration_calls):
    cache = ChemicalPreparationCache()
    case = _case(initial=[1.2])
    first = chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    first.graph.events[0].parameters["k_forward_per_s"] = 99.0
    repeated = chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    assert repeated.graph.events[0].parameters["k_forward_per_s"] == 0.4
    assert repeated.graph.events[0].parameters is not case.graph.events[0].parameters
    assert _initials(first) == _initials(repeated)
    case.graph.states[0].initial[0] = 2.4
    changed = chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    assert changed.graph.states[0].initial == pytest.approx(1.6)
    assert len(integration_calls) == 2


def test_cache_hits_still_validate_graphs(integration_calls):
    cache = ChemicalPreparationCache()
    case = _case()
    chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    invalid = replace(case, graph=replace(case.graph, states=(
        replace(case.graph.states[0], diffusion_m2_per_s=None), *case.graph.states[1:])))
    with pytest.raises(ValueError, match="diffusion"):
        chemical.chem_step_bef_CV(invalid, 0.5, cache=cache)
    assert cache.cache_info().hits == 0


def test_graph_and_case_share_chemical_results(integration_calls):
    cache = ChemicalPreparationCache()
    case = _case()
    graph = chemical.chem_step_bef_CV(case.graph, 0.5, cache=cache)
    waited_case = chemical.chem_step_bef_CV(case, 0.5, cache=cache)
    assert isinstance(graph, MechanismGraph)
    assert tuple(state.initial for state in graph.states) == _initials(waited_case)
    assert waited_case.experiment == case.experiment
    assert len(integration_calls) == 1


def test_zero_wait_and_inactive_chemistry_do_not_consult_cache(integration_calls):
    cache = ChemicalPreparationCache()
    case = _case()
    inactive = replace(case, graph=replace(case.graph, events=(case.graph.events[1],)))
    inputs = (case, inactive)
    result = chemical.chem_step_bef_CV_batch(inputs, (0.0, 1.0), cache=cache)
    assert result == inputs
    assert result[0] is not case
    assert chemical._prepare_chemical_wait(inputs, 0.0, cache=cache) is inputs
    assert integration_calls == []
    assert cache.cache_info().hits == cache.cache_info().misses == 0


def test_backend_and_device_keys_are_resolved(monkeypatch, integration_calls):
    cache = ChemicalPreparationCache()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    for device in (None, "cpu", "cuda", "cuda:3", "cuda:4"):
        chemical.chem_step_bef_CV(_case(), 0.5, cache=cache, device=device)
    assert [call[1] for call in integration_calls] == ["cpu", "cuda:3", "cuda:4"]
    assert cache.cache_info().hits == 2
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        chemical.chem_step_bef_CV(_case(), 0.5, cache=cache, device="cuda:3")


def test_bounded_lru_and_clear(integration_calls):
    cache = ChemicalPreparationCache(max_entries=2)
    for rate in (0.1, 0.2, 0.1, 0.3, 0.2):
        chemical.chem_step_bef_CV(_case(rate=rate), 0.5, cache=cache)
    info = cache.cache_info()
    assert (info.hits, info.misses, info.integrations, info.max_entries, info.currsize) == (1, 4, 4, 2, 2)
    cache.clear()
    info = cache.cache_info()
    assert (info.hits, info.misses, info.integrations, info.currsize) == (0, 0, 0, 0)
    chemical.chem_step_bef_CV(_case(rate=0.2), 0.5, cache=cache)
    assert len(integration_calls) == 5


def test_failed_batch_does_not_publish_partial_results(monkeypatch):
    cache = ChemicalPreparationCache()
    calls = []

    def integrate(prepared, *args):
        calls.append(prepared)
        if len(calls) == 2:
            raise chemical.ChemicalIntegrationError("test integration failure")
        return [case.initial for case in prepared]

    monkeypatch.setattr(chemical, "_integrate_chunk", integrate)
    with pytest.raises(chemical.ChemicalIntegrationError, match="test integration failure"):
        chemical.chem_step_bef_CV_batch([_case(), _case(rate=0.8)], 0.5,
                                       batch_size=1, cache=cache)
    assert cache.cache_info().currsize == cache.cache_info().integrations == 0
    chemical.chem_step_bef_CV(_case(), 0.5, cache=cache)
    assert len(calls) == 3
    assert cache.cache_info().currsize == 1


def test_deduplicated_failures_report_original_model_indices():
    cache = ChemicalPreparationCache()
    case = _case()
    with pytest.raises(chemical.ChemicalIntegrationError, match=r"Model indices: \[0, 2\]"):
        chemical.chem_step_bef_CV_batch([case, case, case], (0.5, 0.0, 0.5),
                                       max_steps=1, cache=cache)
    assert cache.cache_info().currsize == 0


def test_concurrent_calls_remain_bounded_and_independent(monkeypatch):
    cache = ChemicalPreparationCache(max_entries=1)
    barrier = Barrier(2)

    def integrate(prepared, *args):
        barrier.wait(timeout=10)
        return [case.initial for case in prepared]

    monkeypatch.setattr(chemical, "_integrate_chunk", integrate)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(chemical.chem_step_bef_CV, _case(rate=rate), 0.5, cache=cache)
                   for rate in (0.4, 0.8)]
        results = [future.result(timeout=15) for future in futures]
    assert results[0].graph.events[0].parameters["k_forward_per_s"] == 0.4
    assert results[1].graph.events[0].parameters["k_forward_per_s"] == 0.8
    assert cache.cache_info().currsize == 1
    assert cache.cache_info().integrations == 2


def test_clear_discards_inflight_publication(monkeypatch):
    cache = ChemicalPreparationCache()
    entered, proceed = Event(), Event()

    def integrate(prepared, *args):
        entered.set()
        assert proceed.wait(timeout=10)
        return [case.initial for case in prepared]

    monkeypatch.setattr(chemical, "_integrate_chunk", integrate)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(chemical.chem_step_bef_CV, _case(), 0.5, cache=cache)
        try:
            assert entered.wait(timeout=10)
            cache.clear()
        finally:
            proceed.set()
        future.result(timeout=15)
    info = cache.cache_info()
    assert (info.hits, info.misses, info.integrations, info.currsize) == (0, 0, 0, 0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cached_and_uncached_nonlinear_results_match(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cache = ChemicalPreparationCache()
    first = _case()
    second = _case(rate=0.8, initial=0.7)
    models = (first, second, first, _case(initial=0.9))
    kwargs = dict(device=device, rtol=1.e-10, atol=1.e-13, batch_size=2)
    expected = chemical.chem_step_bef_CV_batch(models, 0.7, **kwargs)
    actual = chemical.chem_step_bef_CV_batch(models, 0.7, cache=cache, **kwargs)
    repeated = chemical.chem_step_bef_CV_batch(models, 0.7, cache=cache, **kwargs)
    for reference, computed, hit in zip(expected, actual, repeated):
        torch.testing.assert_close(torch.tensor(_initials(computed), dtype=torch.float64),
                                   torch.tensor(_initials(reference), dtype=torch.float64),
                                   rtol=5.e-9, atol=5.e-11)
        assert _initials(hit) == _initials(computed)
        assert computed.graph.events == reference.graph.events
    info = cache.cache_info()
    assert (info.hits, info.misses, info.integrations, info.currsize) == (4, 4, 3, 3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_species_cache_preserves_logical_vectors_and_row_order(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    small = _case(initial=0.8)
    large = _case(rate=0.8)
    large = replace(large, graph=replace(large.graph, states=(*large.graph.states,
        StateNode("X", initial=2.0, diffusion_m2_per_s=1.e-9),
        StateNode("Y", initial=0.4, diffusion_m2_per_s=1.e-9))))
    models = (small, large, small)
    kwargs = dict(device=device, rtol=1.e-10, atol=1.e-13, batch_size=3)
    expected = chemical.chem_step_bef_CV_batch(models, 0.7, **kwargs)
    cache = ChemicalPreparationCache()
    cold = chemical.chem_step_bef_CV_batch(models, 0.7, cache=cache, **kwargs)
    hot = chemical.chem_step_bef_CV_batch((large, small), 0.7, cache=cache, **kwargs)
    pairs = (*zip(expected, cold), (expected[1], hot[0]), (expected[0], hot[1]))
    for reference, computed in pairs:
        assert len(computed.graph.states) == len(reference.graph.states)
        torch.testing.assert_close(torch.tensor(_initials(computed), dtype=torch.float64),
                                   torch.tensor(_initials(reference), dtype=torch.float64),
                                   rtol=5.e-9, atol=5.e-11)
        assert computed.graph.events == reference.graph.events
    assert _initials(hot[0]) == _initials(cold[1])
    assert _initials(hot[1]) == _initials(cold[0]) == _initials(cold[2])
    assert _initials(hot[0])[-2:] == (2.0, 0.4)
    # Cache entries must not retain another model's padded zero species.
    assert sorted(len(values) for values in cache._entries.values()) == [3, 5]
    info = cache.cache_info()
    assert (info.hits, info.misses, info.integrations, info.currsize) == (2, 3, 2, 2)
