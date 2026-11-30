"""Chemical workload ordering preserves numerical results and caller indices."""

from dataclasses import replace
from importlib import import_module

import pytest
import torch

from cuEChem import sim
from cuEChem.sim.chemical_cache import ChemicalPreparationCache


chemical = import_module("cuEChem.sim.chem_step_bef_CV")
RATES = (100., 1.e-4, 10., 1.e-3, 1., .01, 1000., .1)


def _case(rate, *, nonlinear=False):
    if nonlinear:
        names, values = "ABCD", (1.4, .8, .1, .05)
        events = (
            sim.ReactionEvent("C1", "chemical", "bulk", "mass_action",
                (sim.EventParticipant("A"), sim.EventParticipant("B")),
                (sim.EventParticipant("C"),),
                {"k_forward_per_s": 3. * rate, "k_backward_per_s": .7 * rate}),
            sim.ReactionEvent("C2", "chemical", "bulk", "mass_action",
                (sim.EventParticipant("C"),), (sim.EventParticipant("D"),),
                {"k_forward_per_s": 11. * rate, "k_backward_per_s": .05 * rate}),
        )
    else:
        names, values = "AB", (1., 0.)
        events = (sim.ReactionEvent("C1", "chemical", "bulk", "mass_action",
            (sim.EventParticipant("A"),), (sim.EventParticipant("B"),),
            {"k_forward_per_s": 2. * rate, "k_backward_per_s": rate}),)
    graph = sim.MechanismGraph(
        states=tuple(sim.StateNode(name, initial=value, diffusion_m2_per_s=1.e-9)
                     for name, value in zip(names, values)), events=events,
    )
    return sim.CVGraphCase(graph, sim.CVExperiment(.2, -.2, 1.), name=f"rate_{rate}")


@pytest.fixture
def calls(monkeypatch):
    records = []

    def integrate(prepared, *args):
        records.append(tuple(prepared))
        return [[value / (1 + case.constants[0] * case.end) for value in case.initial]
                for case in prepared]

    monkeypatch.setattr(chemical, "_integrate_chunk", integrate)
    return records


@pytest.mark.parametrize("value", [None, 0, 1, .5, "true", []])
def test_grouping_flag_requires_bool(value):
    with pytest.raises(TypeError, match="group_by_kinetics must be a bool"):
        chemical.chem_step_bef_CV_batch([], group_by_kinetics=value)


def test_grouping_stable_order_same_chunk_width_and_output_order(calls):
    rates = (1000., .001, 1000., .001, 1.)
    cases = tuple(replace(_case(rate), name=f"case_{index}") for index, rate in enumerate(rates))
    result = chemical.chem_step_bef_CV_batch(cases, 1., batch_size=2)
    assert [[case.index for case in chunk] for chunk in calls] == [[1, 3], [4, 0], [2]]
    assert tuple(case.name for case in result) == tuple(case.name for case in cases)
    assert [case.graph.states[0].initial for case in result] == pytest.approx(
        [1 / (1 + 2 * rate) for rate in rates])
    calls.clear()
    ungrouped = chemical.chem_step_bef_CV_batch(cases, 1., batch_size=2, group_by_kinetics=False)
    assert [[case.index for case in chunk] for chunk in calls] == [[0, 1], [2, 3], [4]]
    assert ungrouped == result


@pytest.mark.parametrize("guard", ["single_chunk", "narrow", "mixed_topology", "mixed_species"])
def test_guards_preserve_input_order(guard, calls):
    cases = [_case(rate) for rate in (1000., .001, 10., .1)]
    batch_size = 2
    if guard == "single_chunk":
        batch_size = len(cases)
    elif guard == "narrow":
        cases = [_case(rate) for rate in (1.3, .7, 1.1, .9)]
    elif guard == "mixed_topology":
        graph = cases[1].graph
        event = replace(graph.events[0], inputs=(sim.EventParticipant("A", nu=2),))
        cases[1] = replace(cases[1], graph=replace(graph, events=(event,)))
    else:
        graph = cases[1].graph
        cases[1] = replace(cases[1], graph=replace(graph, states=(
            *graph.states, sim.StateNode("unused", initial=0., diffusion_m2_per_s=1.e-9))))
    chemical.chem_step_bef_CV_batch(cases, 1., batch_size=batch_size)
    assert [case.index for chunk in calls for case in chunk] == list(range(len(cases)))
    assert max(map(len, calls)) <= batch_size


def test_partial_cache_hits_and_duplicate_misses_scatter_correctly(calls):
    rates = (1000., 1.e-4, 1., 10., .001, 1000., .001)
    cases = tuple(replace(_case(rate), name=f"case_{index}") for index, rate in enumerate(rates))
    cache = ChemicalPreparationCache()
    chemical.chem_step_bef_CV(cases[1], 1., cache=cache)
    calls.clear()
    result = chemical.chem_step_bef_CV_batch(cases, 1., batch_size=2, cache=cache)
    assert [[case.index for case in chunk] for chunk in calls] == [[4, 2], [3, 0]]
    assert calls[0][0].source_indices == (4, 6)
    assert calls[1][1].source_indices == (0, 5)
    assert tuple(case.name for case in result) == tuple(case.name for case in cases)
    assert [case.graph.states[0].initial for case in result] == pytest.approx(
        [1 / (1 + 2 * rate) for rate in rates])
    assert cache.cache_info().hits == 1
    assert cache.cache_info().integrations == 5


def test_cache_reduction_to_one_chunk_does_not_sort(calls):
    cache = ChemicalPreparationCache()
    cases = [_case(rate) for rate in (1000., .001, 1., 1000., .001)]
    chemical.chem_step_bef_CV(cases[2], 1., cache=cache)
    calls.clear()
    chemical.chem_step_bef_CV_batch(cases, 1., batch_size=2, cache=cache)
    assert [[case.index for case in chunk] for chunk in calls] == [[0, 1]]


def test_log_proxy_handles_extreme_finite_rates_waits_and_structure():
    def prepared(index, rate, end):
        return chemical._PreparedWait(
            index=index, initial=[1., 0.], directions=[[-1.e308, 1.e308]],
            orders=[[1.e308, 1.e308]], constants=[rate], elementary=[False],
            scale=1., end=end,
        )

    cases = [prepared(0, 1.e308, 1.e308), prepared(1, 1.e-308, 1.e-308), prepared(2, 1., 1.)]
    result = chemical._group_prepared_by_kinetics(cases, 1)
    assert [case.index for case in result] == [1, 2, 0]
    assert [case.index for case in cases] == [0, 1, 2]
    underflow = [replace(cases[0], constants=[0.]), cases[1]]
    assert chemical._group_prepared_by_kinetics(underflow, 1) is underflow


def test_grouped_failures_report_original_indices_including_duplicates():
    cases = [_case(rate) for rate in (100., 1.e-4, 10., 1.e-3, 100.)]
    cache = ChemicalPreparationCache()
    with pytest.raises(chemical.ChemicalIntegrationError, match=r"Model indices: \[0, 2, 4\]"):
        chemical.chem_step_bef_CV_batch(cases, .3, batch_size=2, max_steps=1, cache=cache)
    assert cache.cache_info().currsize == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_grouped_ungrouped_and_partial_cache_numerical_parity(device, nonlinear):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cases = tuple(_case(rate, nonlinear=nonlinear) for rate in RATES)
    initial = tuple(tuple(state.initial for state in case.graph.states) for case in cases)
    kwargs = dict(device=device, batch_size=2, rtol=1.e-9, atol=1.e-13)
    expected = chemical.chem_step_bef_CV_batch(cases, .3, group_by_kinetics=False, **kwargs)
    grouped = chemical.chem_step_bef_CV_batch(cases, .3, **kwargs)
    cache = ChemicalPreparationCache()
    chemical.chem_step_bef_CV_batch(cases[1:3], .3, cache=cache, **kwargs)
    cached = chemical.chem_step_bef_CV_batch(cases, .3, cache=cache, **kwargs)
    for reference, actual, hit in zip(expected, grouped, cached):
        reference_values = torch.tensor([state.initial for state in reference.graph.states], dtype=torch.float64)
        for result in (actual, hit):
            torch.testing.assert_close(torch.tensor([state.initial for state in result.graph.states], dtype=torch.float64),
                                       reference_values, rtol=5.e-8, atol=5.e-11)
            assert result.name == reference.name
            assert result.experiment == reference.experiment
            assert result.graph.events == reference.graph.events
    assert tuple(tuple(state.initial for state in case.graph.states) for case in cases) == initial
    assert cache.cache_info().hits == 2
