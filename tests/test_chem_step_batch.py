"""Independent chemistry lanes, numerical accuracy, and CPU/CUDA agreement."""

from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from cuEChem import sim


def reversible(*, kf=2., kb=1., initial=(1., 0.), order=1.):
    return sim.MechanismGraph(
        states=tuple(sim.StateNode(name, initial=c, diffusion_m2_per_s=1e-9)
                     for name, c in zip(("A", "B"), initial)),
        events=(sim.ReactionEvent(
            "C1", "chemical", "bulk", "mass_action",
            (sim.EventParticipant("A", order=order),),
            (sim.EventParticipant("B"),),
            {"k_forward_per_s": kf, "k_backward_per_s": kb}),),
    )


def coupled(*, kf=3., kb=.7, kc=11., kd=.05):
    """A + B <-> C <-> D has two independent conserved totals."""
    return sim.MechanismGraph(
        states=tuple(sim.StateNode(name, initial=c, diffusion_m2_per_s=1e-9)
                     for name, c in zip("ABCD", (1.4, .8, .1, .05))),
        events=(
            sim.ReactionEvent("C1", "chemical", "bulk", "mass_action",
                              (sim.EventParticipant("A"), sim.EventParticipant("B")),
                              (sim.EventParticipant("C"),),
                              {"k_forward_per_s": kf, "k_backward_per_s": kb}),
            sim.ReactionEvent("C2", "chemical", "bulk", "mass_action",
                              (sim.EventParticipant("C"),), (sim.EventParticipant("D"),),
                              {"k_forward_per_s": kc, "k_backward_per_s": kd}),
        ),
    )


def concentrations(model):
    graph = model.graph if isinstance(model, sim.CVGraphCase) else model
    return np.array([state.initial for state in graph.states])


@pytest.mark.parametrize("kc", [11., 1e5])
def test_nonlinear_coupled_network_matches_independent_radau(kc):
    scipy_integrate = pytest.importorskip("scipy.integrate")
    models = [coupled(kf=kf, kc=kc) for kf in (.2, 3., 30.)]
    waits = [.03, .6, 2.]
    results = sim.chem_step_bef_CV_batch(models, waits)
    for kf, model, time, result in zip((.2, 3., 30.), models, waits, results):
        def rhs(_time, y):
            association = kf * y[0] * y[1] - .7 * y[2]
            conversion = kc * y[2] - .05 * y[3]
            return [-association, -association, association - conversion, conversion]

        reference = scipy_integrate.solve_ivp(
            rhs, (0., time), concentrations(model), method="Radau", rtol=2e-11, atol=2e-13)
        assert reference.success
        actual = concentrations(result)
        np.testing.assert_allclose(actual, reference.y[:, -1], rtol=3e-7, atol=3e-10)
        np.testing.assert_allclose([actual[0] + actual[2] + actual[3],
                                    actual[1] + actual[2] + actual[3]],
                                   [1.55, .95], rtol=0, atol=2e-10)
        assert np.all(np.isfinite(actual)) and np.all(actual >= 0)


def test_independent_stiffness_times_and_concentration_scales():
    settings = [(0.01, 0.02, .1, 1.), (2., 1., .7, 1e-20),
                (1e6, 1., 1., 1e8), (.2, .8, 0., 3.)]
    models = [reversible(kf=kf, kb=kb, initial=(scale, 0.))
              for kf, kb, _time, scale in settings]
    results = sim.chem_step_bef_CV_batch(models, [row[2] for row in settings])
    for result, (kf, kb, time, scale) in zip(results, settings):
        a = kb / (kf + kb) + kf / (kf + kb) * math.exp(-(kf + kb) * time)
        np.testing.assert_allclose(concentrations(result) / scale, [a, 1 - a],
                                   rtol=2e-7, atol=2e-10)


def test_different_reaction_orders_in_one_batch():
    orders = (1., 2., .5)
    time, rate = .6, .2
    results = sim.chem_step_bef_CV_batch(
        [reversible(kf=rate, kb=0., order=order) for order in orders], time)
    expected = (math.exp(-rate * time), 1 / (1 + rate * time), (1 - rate * time / 2) ** 2)
    for result, a in zip(results, expected):
        np.testing.assert_allclose(concentrations(result), [a, 1 - a], atol=2e-10)


def test_shared_species_on_both_reaction_sides():
    model = sim.MechanismGraph(
        states=tuple(sim.StateNode(name, initial=c, diffusion_m2_per_s=1e-9)
                     for name, c in zip("ABC", (.7, 1.2, 0.))),
        events=(sim.ReactionEvent(
            "catalysis", "chemical", "bulk", "mass_action",
            (sim.EventParticipant("A"), sim.EventParticipant("B")),
            (sim.EventParticipant("A"), sim.EventParticipant("C")),
            {"k_forward_per_s": 1.3, "k_backward_per_s": .2}),),
    )
    times = [.01, .5, 8.]
    for time, result in zip(times, sim.chem_step_bef_CV_batch([model] * len(times), times)):
        b = 1.2 * (.2 / 1.5 + 1.3 / 1.5 * math.exp(-.7 * 1.5 * time))
        np.testing.assert_allclose(concentrations(result), [.7, b, 1.2 - b], atol=2e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_many_parallel_reactions_match_summed_reversible_rates(device):
    # Twenty distinct pathways share A and B. Their forty directed reaction
    # sides greatly outnumber the species, while the summed kinetics are exact.
    forward = [.03 * (index + 1) for index in range(20)]
    backward = [.015 * (20 - index) for index in range(20)]
    template = reversible().events[0]
    events = tuple(replace(template, id=f"C{index}", parameters={
        "k_forward_per_s": kf, "k_backward_per_s": kb})
        for index, (kf, kb) in enumerate(zip(forward, backward)))
    initial = [(1., 0.), (0., 1.3)]
    models = [replace(reversible(initial=values), events=events) for values in initial]
    times = [.07, .8]
    results = sim.chem_step_bef_CV_batch(models, times, device=device)
    kf, kb = sum(forward), sum(backward)
    for result, (a0, b0), time in zip(results, initial, times):
        total = a0 + b0
        equilibrium_a = total * kb / (kf + kb)
        a = equilibrium_a + (a0 - equilibrium_a) * math.exp(-(kf + kb) * time)
        actual = concentrations(result)
        np.testing.assert_allclose(actual, [a, total - a], rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(actual.sum(), total, rtol=0, atol=2e-11)


def test_heterogeneous_batches_chunking_and_lane_permutation():
    models = [reversible(), replace(reversible(), events=()), coupled(),
              sim.CVGraphCase(reversible(kf=.3), sim.CVExperiment(.4, -.4, 1, rest_time_s=.2)),
              reversible(initial=(0., 0.))]
    times = [0., .5, .7, .13, 2.]
    before = deepcopy(models)
    reference = [sim.chem_step_bef_CV(model, time) for model, time in zip(models, times)]
    for chunk in (1, 2, 1024):
        results = sim.chem_step_bef_CV_batch(models, times, batch_size=chunk)
        assert len(results) == len(reference)
        for actual, expected in zip(results, reference):
            assert type(actual) is type(expected)
            np.testing.assert_allclose(concentrations(actual), concentrations(expected),
                                       rtol=1e-10, atol=2e-10)
    permutation = [2, 4, 0, 3, 1]
    permuted = sim.chem_step_bef_CV_batch([models[i] for i in permutation],
                                        [times[i] for i in permutation], batch_size=2)
    for result, index in zip(permuted, permutation):
        np.testing.assert_allclose(concentrations(result), concentrations(reference[index]),
                                   rtol=1e-10, atol=2e-10)
    assert models == before
    assert results[3].experiment == models[3].experiment
    results[3].graph.events[0].parameters["k_forward_per_s"] = 99.
    assert models == before


def test_state_and_event_permutation_preserves_chemistry():
    model = coupled()
    permuted = replace(model, states=tuple(reversed(model.states)),
                       events=tuple(reversed(model.events)))
    results = sim.chem_step_bef_CV_batch([model, permuted], .7)
    np.testing.assert_allclose(concentrations(results[0]), concentrations(results[1])[::-1],
                               rtol=1e-10, atol=2e-10)


def test_empty_batch_and_scalar_time_broadcast():
    assert len(sim.chem_step_bef_CV_batch([], 1.)) == 0
    models = [reversible(kf=.2), reversible(kf=7.)]
    scalar = sim.chem_step_bef_CV_batch(models, .4)
    vector = sim.chem_step_bef_CV_batch(models, (.4, .4))
    for actual, expected in zip(scalar, vector):
        np.testing.assert_allclose(concentrations(actual), concentrations(expected), atol=1e-13)


@pytest.mark.parametrize("times", [[.2], [.2, .3, .4], [.2, -1.], [.2, math.nan],
                                    [.2, math.inf], [.2, True], "0.2", True])
def test_invalid_batch_waits(times):
    with pytest.raises((ValueError, TypeError), match="waiting_time_s"):
        sim.chem_step_bef_CV_batch([reversible(), reversible()], times)


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"batch_size": -1},
                                      {"batch_size": 1.5}, {"batch_size": True},
                                      {"max_steps": 0}, {"max_steps": 1.5},
                                      {"max_steps": True}])
def test_invalid_batch_solver_limits(options):
    with pytest.raises(ValueError):
        sim.chem_step_bef_CV_batch([reversible()], 1., **options)


def test_invalid_batch_model_is_not_silently_ignored():
    with pytest.raises(TypeError):
        sim.chem_step_bef_CV_batch([reversible(), object()], 1.)


def test_one_failed_lane_raises_for_the_batch_without_mutating_inputs():
    models = [reversible(kf=0., kb=0.), reversible(kf=1e6)]
    before = deepcopy(models)
    with pytest.raises(sim.ChemicalIntegrationError):
        sim.chem_step_bef_CV_batch(models, [0., 1.], max_steps=1)
    assert models == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cpu_cuda_parity_for_mixed_nonlinear_and_stiff_batch():
    models = [reversible(kf=1e6, initial=(1e-20, 0.)), coupled(),
              reversible(order=.5, kf=.2, kb=0.), coupled(kc=1e5)]
    times = [1., .7, .6, .2]
    cpu = sim.chem_step_bef_CV_batch(models, times, device="cpu", batch_size=2)
    cuda = sim.chem_step_bef_CV_batch(models, times, device="cuda", batch_size=2)
    for model, actual, expected in zip(models, cuda, cpu):
        scale = max(concentrations(model))
        np.testing.assert_allclose(concentrations(actual) / scale,
                                   concentrations(expected) / scale, rtol=2e-7, atol=3e-10)


def test_requested_cuda_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(sim.CudaCVUnavailableError, match="CUDA chemical waiting"):
        sim.chem_step_bef_CV_batch([reversible()], .1, device="cuda")
